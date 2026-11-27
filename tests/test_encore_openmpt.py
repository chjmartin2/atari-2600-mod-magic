from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from modmagic.convert import SampleSettings, convert, convert_optimized, save_result, write_wav
from modmagic.encore_arm.export import stage_player
from modmagic.tracker_optimize import convert_tracker
from modmagic.module import read_mod, sequence
from modmagic.openmpt_output import OpenMPTComparison, record_cartridge
from modmagic.pareto_view import OPENMPT_AXES, ParetoView
from modmagic.presets import scope96
from modmagic.z_cartridge import read_cartridge_bytes


class OpenMPTEncoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        cls.timeline=sequence(cls.mod)
        cls.options=[SampleSettings() for _ in cls.mod.samples]
        cls.cfg=replace(scope96(),end=.5,trace_depth=1)
        cls.original=convert(cls.mod,cls.timeline,cls.cfg,cls.options)
        cls.temp=TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder=Path(cls.temp.name)
        reference=cls.folder/'target.wav'
        wave48=record_cartridge(cls.original)
        write_wav(reference,np.rint(wave48*32768).clip(-32768,32767).astype(np.int16),48000)
        cls.reference=replace(cls.cfg,reference_mode='openmpt48',reference_wav=str(reference))

    def test_original_emits_separate_cue_and_full_song_pentagons(self):
        view=ParetoView(None)
        result=convert_optimized(self.mod,self.timeline,self.reference,self.options,initial=self.original,
                                 search_seconds=0,reference_cues=[(.1,.3)],on_candidate=view.update_state)
        self.assertEqual(set(view.scopes),{'song','openmpt:cues'})
        self.assertIs(view._fields(),OPENMPT_AXES)
        archive=result.report['pareto_search']
        for scope in view.scopes.values():
            self.assertEqual(scope.incumbent,archive['selected'])
            self.assertEqual(scope.metric_set,'openmpt48')
        whole=view.scopes['song'].points[archive['selected']]['values']
        self.assertEqual(whole[-1],result.report['song_zimtohrli_dtw_distance'])
        self.assertEqual(len(whole),5)
        view.reset()
        view.update_state(archive)
        self.assertEqual(view.scopes['song'].chosen,archive['selected'])

    def test_tuner_song_preview_matches_the_packed_double_rate_player(self):
        from modmagic.audio import playback_rate
        from modmagic.convert import render_result
        from modmagic.harmony2x import convert_master
        from modmagic.tuner import _mix_draft
        player=convert_master(self.original)
        audio,rate=_mix_draft(self.mod,self.timeline,self.cfg,self.cfg,self.options,self.original,524,progress=None)
        self.assertEqual(rate,round(playback_rate(player.report)))
        np.testing.assert_array_equal(audio,render_result(player))

    def test_imported_tracker_master_scores_each_physical_player_rate(self):
        cfg=replace(self.reference,cartridge_target='tracker',size_kib=64,auto_fit=False)
        tracker=convert_tracker(self.mod,self.timeline,cfg,self.options,reference_cues=[(.1,.3)])
        audit=tracker.report['openmpt48_search']
        self.assertEqual(audit['selected'],tracker.report['rom_sha256'])
        self.assertEqual(audit['output_samples_per_frame'],262)
        read_cartridge_bytes(tracker.rom,tracker.report,self.mod,self.timeline,cfg)
        master=self.folder/'tracker.cdf'
        # A previously saved extended CDF master remains readable by the physical exporter.
        with self.assertRaisesRegex(ValueError, 'Original Harmony'):
            save_result(tracker,master)
        self.assertFalse(master.exists())
        master.write_bytes(tracker.rom)
        master.with_suffix('.json').write_text(json.dumps(tracker.report),encoding='utf-8')
        recordings=[]
        def compile_stub(pack,path,spf,**kwargs):
            path.write_bytes(spf.to_bytes(2,'little'))
        for rate, count in [('0.5x',131),('1x',262),('2x',524)]:
            with self.subTest(rate=rate), patch('modmagic.encore_arm.build.build_player',side_effect=compile_stub):
                target=self.folder/f'{count}.CU'
                view=ParetoView(None)
                stage,info=stage_player(self.mod.path,target,rate,master=master,controls=cfg,
                                        reference_cues=[(.1,.3)],on_candidate=view.update_state)
                stage.publish()
                expected=record_cartridge(tracker,samples_per_frame=count,physical_encore=True)
                recordings.append(expected)
                self.assertEqual(info['openmpt48_search']['output_samples_per_frame'],count)
                self.assertEqual(info['openmpt48_search']['source_reference_sha256'],audit['source_reference_sha256'])
                self.assertEqual(info['preview_audio'],target.with_suffix('.cu.wav').name)
                self.assertEqual(view.scopes['song'].incumbent,info['pareto_search']['selected'])
                with wave.open(str(self.folder/info['preview_audio']),'rb') as out:
                    self.assertEqual(out.getparams()[:3],(1,2,48000))
                    actual=np.frombuffer(out.readframes(out.getnframes()),dtype='<i2')
                np.testing.assert_array_equal(actual,np.rint(expected*32768).clip(-32768,32767).astype(np.int16))
                with OpenMPTComparison(self.mod,self.timeline,cfg,samples_per_frame=count,
                                       physical_encore=True) as check:
                    self.assertAlmostEqual(check.measure(tracker)['z'],info['song_zimtohrli_dtw_distance'])
        for first,second in zip(recordings,recordings[1:]):
            self.assertEqual(len(first),len(second))
            self.assertFalse(np.array_equal(first,second))

    def test_double_rate_elects_after_fitting_and_skips_infeasible_master(self):
        from modmagic.harmony2x import Harmony2xCapacityError, convert_master
        from modmagic.harmony2x_export import stage_player as stage_double
        from modmagic.openmpt_banks import new_banks
        a=self.original
        _,b=next(new_banks(self.mod,self.timeline,self.cfg,a))
        c=convert(self.mod,self.timeline,self.cfg,[replace(s,bits=8) for s in self.options])
        outputs={bank.report['rom_sha256']:convert_master(bank) for bank in (a,b)}
        a_id,b_id=a.report['rom_sha256'],b.report['rom_sha256']
        target=record_cartridge(outputs[a_id])
        wav=self.folder/'double-reference.wav'
        write_wav(wav,np.rint(target*32768).clip(-32768,32767).astype(np.int16),48000)
        cfg=replace(self.reference,trace_depth=3,reference_wav=str(wav))
        with OpenMPTComparison(self.mod,self.timeline,cfg,samples_per_frame=524) as comparison:
            self.assertLess(comparison.measure(a)['z'],comparison.measure(b)['z'])
        # Simulate two legal capacity refits that reverse the pre-fit ranking.
        # The score and the preview still come from the actual packed ROMs.
        def fit(bank,progress,*,allow_refit):
            if not allow_refit:
                raise Harmony2xCapacityError('Simulated interpolation exceeds the double-rate firmware.')
            key=bank.report['rom_sha256']
            if key not in outputs:
                raise Harmony2xCapacityError('Simulated locked bank exceeds the available space.',100)
            physical=outputs[b_id if key==a_id else a_id]
            return replace(physical,report=dict(physical.report,master_rom_sha256=key))
        dest=self.folder/'double-fitted.bin'
        with patch('modmagic.openmpt_search._baseline',return_value=(c,'Infeasible starting master',None)), \
             patch('modmagic.openmpt_banks.new_banks',return_value=[('First fit',a),('Other master',b)]), \
             patch('modmagic.harmony2x_fit.fit_master',side_effect=fit):
            stage,info=stage_double(self.mod.path,dest,controls=cfg,options=self.options)
            stage.publish()
        audit=info['openmpt48_search']
        chosen=next(r for r in audit['candidates'] if r['rom_sha256']==audit['selected'])
        self.assertEqual(chosen['master_rom_sha256'],b_id)
        self.assertEqual(info['master_rom_sha256'],b_id)
        self.assertEqual(audit['selected'],info['rom_sha256'])
        self.assertEqual(info['pareto_search']['selected'],audit['selected'])
        self.assertEqual(info['song_zimtohrli_dtw_distance'],chosen['whole_z'])
        self.assertEqual(audit['infeasible_masters'][0]['master_rom_sha256'],c.report['rom_sha256'])
        self.assertEqual(len(audit['candidates']),2)
        self.assertTrue(any('Simulated interpolation' in trial.get('reason','')
                            for trial in audit['interpolation']['trials']))
        with wave.open(str(self.folder/info['preview_audio']),'rb') as preview:
            rendered=np.frombuffer(preview.readframes(preview.getnframes()),dtype='<i2')
        np.testing.assert_array_equal(rendered,np.rint(target*32768).clip(-32768,32767).astype(np.int16))

    def test_encore_rejects_the_lower_z_when_its_embedded_program_does_not_link(self):
        from modmagic.openmpt_banks import new_banks
        from modmagic.tracker import expand_seed
        native=replace(self.cfg,cartridge_target='tracker',size_kib=512,auto_fit=True)
        _,other=next(new_banks(self.mod,self.timeline,self.cfg,self.original))
        first=expand_seed(self.original,native)
        better=expand_seed(other,native)
        ref=self.folder/'encore-target.wav'
        wave48=record_cartridge(better,samples_per_frame=524,physical_encore=True)
        write_wav(ref,np.rint(wave48*32768).clip(-32768,32767).astype(np.int16),48000)
        cfg=replace(native,reference_mode='openmpt48',reference_wav=str(ref))
        with OpenMPTComparison(self.mod,self.timeline,cfg,samples_per_frame=524,physical_encore=True) as comparison:
            baseline=comparison.measure(first)
            trial=comparison.measure(better)
            self.assertFalse(trial['guard_vetoes'])
            self.assertLess(trial['z'],baseline['z'])
        rejected=better.report['rom_sha256']
        attempts=[]
        def compiler(pack,path,spf,**kwargs):
            candidate=kwargs['metrics']['master_sha256']
            attempts.append(candidate)
            if candidate==rejected:
                raise RuntimeError("ld.lld: error: section '.text' will not fit in region 'PROGRAM': overflowed by 63 bytes")
            path.write_bytes(b'usable player')
        trials=[('Baseline',first),('Lower distance',better)]
        with patch('modmagic.tracker_optimize._initial',return_value=(None,None)), \
             patch('modmagic.tracker_optimize._allocations',return_value=trials), \
             patch('modmagic.encore_arm.build.build_player',side_effect=compiler):
            out=self.folder/'rescue.cu'
            stage,info=stage_player(self.mod.path,out,'2x',options=self.options,controls=cfg,hot_kib=0)
            stage.publish()
        self.assertEqual(set(attempts),{first.report['rom_sha256'],rejected})
        self.assertEqual(out.read_bytes(),b'usable player')
        self.assertEqual(info['master_sha256'],first.report['rom_sha256'])
        self.assertEqual(info['openmpt48_search']['selected'],first.report['rom_sha256'])
        self.assertEqual(info['infeasible_masters'][0]['master_rom_sha256'],better.report['rom_sha256'])
        self.assertAlmostEqual(info['song_zimtohrli_dtw_distance'],baseline['z'])
