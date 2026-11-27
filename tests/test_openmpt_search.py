from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave
import math

import numpy as np

from modmagic.convert import SampleSettings, convert, convert_optimized, save_result
from modmagic.export_files import stage_export
from modmagic.module import read_mod, sequence
from modmagic.openmpt_banks import new_banks
from modmagic.openmpt_search import listening_pcm
from modmagic.openmpt_search import convert_openmpt48
from modmagic.openmpt_trace import RecordingReference
from modmagic.original_master import native_scoring_seed
from modmagic.presets import scope96
from modmagic.workbench_jobs import build_audio


class OpenMPTTargetTests(unittest.TestCase):
    def test_reused_recording_reference_preserves_original_block_reductions(self):
        rng=np.random.default_rng(77)
        reference=(rng.integers(-32768,32768,833913,dtype=np.int32)/32768).astype(np.float32)
        measure=RecordingReference(reference)
        for output in (reference.copy(),rng.uniform(-1.,1.,len(reference)).astype(np.float32)):
            sums=np.zeros(5)
            for i in range(0,len(output),262144):
                ref=reference[i:i+262144].astype(np.float64)
                error=ref-output[i:i+262144]
                sums+=ref.sum(),np.dot(ref,ref),error.sum(),np.dot(error,error),np.abs(error).sum()
            n=len(output)
            power=sums[1]-sums[0]**2/n
            noise=sums[3]-sums[2]**2/n
            snr=float(10*np.log10(power/noise)) if min(power,noise)>0 else None
            self.assertEqual(measure.errors(output),dict(snr_db=snr,rms=math.sqrt(sums[3]/n),mae=float(sums[4]/n)))

    def test_whole_song_election_uses_the_supplied_48k_source(self):
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        timeline=sequence(mod)
        options=[SampleSettings() for _ in mod.samples]
        cfg=scope96()
        base=convert(mod,timeline,cfg,options)
        _,other=next(new_banks(mod,timeline,cfg,base))
        # Controlled target with a known correct answer. The candidate's real
        # 48 kHz recording is rounded to signed16 and used as the fixture WAV.
        expected=listening_pcm(other)
        source_frames=round(48000*timeline.duration)
        target=np.zeros(source_frames,dtype='<i2')
        n=min(len(target),len(expected));target[:n]=expected[:n]
        with TemporaryDirectory() as folder:
            parent=Path(folder)
            reference=parent/'fixture.wav'
            with wave.open(str(reference),'wb') as out:
                out.setparams((1,2,48000,0,'NONE','not compressed'))
                out.writeframes(target.tobytes())
            ref_hash=sha256(reference.read_bytes()).hexdigest()
            settings=replace(cfg,reference_mode='openmpt48',reference_wav=str(reference),
                             reference_mod_sha256=sha256(mod.path.read_bytes()).hexdigest(),reference_wav_sha256=ref_hash)
            path=parent/'candidate.bin'
            save_result(other,path)
            updates=[]
            output,pcm=build_audio(mod,timeline,settings,options,None,base,None,False,None,True,
                                   [path],[(2,4)],progress=lambda f,msg:updates.append((f,msg)),search_seconds=0)
            fractions=[f for f,_ in updates]
            self.assertEqual(fractions,sorted(fractions))
            for stage in ('Prepare OpenMPT reference','Prepare starting cartridge',
                          'Compare candidate cartridges','Score whole-song finalists','Render audio preview'):
                self.assertTrue(any(stage in msg for _,msg in updates),stage)
            self.assertEqual(output.rom,other.rom)
            receipt=output.report['openmpt48_search']
            self.assertEqual(receipt['selected'],other.report['rom_sha256'])
            self.assertLess(receipt['candidates'][1]['whole_z'],receipt['candidates'][0]['whole_z'])
            self.assertFalse(receipt['candidates'][1]['guard_vetoes'])
            self.assertEqual(pcm.dtype,np.int16)
            np.testing.assert_array_equal(pcm,expected)
            stage_export(output,pcm,parent/'export.bin').publish()
            with wave.open(str(parent/'export.wav'),'rb') as out:
                self.assertEqual((out.getframerate(),out.getnframes()),(48000,len(expected)))
            stripped=native_scoring_seed(output)
            self.assertNotIn('openmpt48_search',stripped.report)
            self.assertNotIn('song_zimtohrli_dtw_distance',stripped.report)
            self.assertNotIn('preview_rate_hz',stripped.report)
            self.assertEqual(stripped.rom,output.rom)
            with self.assertRaises(ValueError):
                convert_optimized(mod,timeline,replace(settings,reference_wav_sha256='f'*64),options,initial=base)
            single=convert_optimized(mod,timeline,replace(settings,dual_volume=False),options,search_seconds=0)
            self.assertEqual(single.report['openmpt48_search']['comparison_samples_per_frame'],262)
            half=convert_optimized(mod,timeline,replace(settings,dual_volume=False,mixer_rate=7867,
                                   display_mode='full'),options,search_seconds=0)
            self.assertEqual(half.report['openmpt48_search']['comparison_samples_per_frame'],131)

    def test_exhaustive_scores_all_guard_eligible_refits_at_double_rate(self):
        song=read_mod(Path(__file__).resolve().parents[1]/'examples/Rhythm_is_a_dancer.mod')
        timeline=sequence(song)
        settings=replace(scope96(),trace_depth=3,reference_mode='openmpt48',end=3.)
        options=[SampleSettings(bits=8) for _ in song.samples]
        result=convert_openmpt48(song,timeline,settings,options,output_samples_per_frame=524)
        search=result.report['openmpt48_search']
        self.assertEqual(search['comparison_samples_per_frame'],524)
        permitted=[row for row in search['candidates'] if not row['guard_vetoes']]
        self.assertTrue(search['exhaustive_over_eligible_refits'])
        self.assertGreater(len(permitted),6)
        self.assertEqual(search['eligible_candidates'],len(permitted))
        self.assertEqual(search['scored_eligible_candidates'],len(permitted))
        self.assertEqual(search['selected'],min(permitted,key=lambda r:r['whole_z'])['rom_sha256'])
        self.assertNotIn('song_zimtohrli_dtw_distance',result.report)

    def test_interpolation_scores_the_packed_player_at_each_output_rate(self):
        from unittest.mock import patch
        from modmagic.harmony2x import Harmony2xCapacityError, convert_master
        from modmagic.interpolation import InterpolationBanks
        from modmagic.openmpt_output import record_cartridge
        mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        timeline=sequence(mod)
        # Only the drum may change. Give the scorer a known, playable 3× target.
        options=[SampleSettings(bits=8,locked=i!=3) for i in range(len(mod.samples))]
        for spf in (131,262,524):
            with self.subTest(samples_per_frame=spf):
                cfg=scope96() if spf!=131 else replace(scope96(),dual_volume=False,mixer_rate=7867,display_mode='full')
                base=convert(mod,timeline,cfg,options)
                three=InterpolationBanks(mod,timeline,cfg,options,base).trial({4:3})
                physical=convert_master(three) if spf==524 else three
                audio=record_cartridge(physical)
                def exact_player(bank,_progress):
                    if bank.report.get('interpolation_factors')=={'4':8}:
                        raise Harmony2xCapacityError('Controlled physical-size rejection')
                    return convert_master(bank)
                with patch('modmagic.openmpt_reference.load_reference',return_value=(audio,{})):
                    result=convert_openmpt48(mod,timeline,replace(cfg,reference_mode='openmpt48'),options,
                        initial=base,output_samples_per_frame=spf,
                        fit_player=(lambda bank,_progress:convert_master(bank)) if spf==524 else None,
                        fit_exact_player=exact_player if spf==524 else None)
                search=result.report['openmpt48_search']
                trials=search['interpolation']['trials']
                self.assertEqual([list(t['factors'].values()) for t in trials],[[f] for f in range(1,9)])
                if spf==524:
                    self.assertEqual(trials[-1]['reason'],'Controlled physical-size rejection')
                self.assertTrue(all('whole_z' in t for t in trials[:7 if spf==524 else 8]))
                self.assertEqual(trials[2]['whole_z'],0.)
                self.assertEqual(search['selected'],trials[2]['rom_sha256'])
                self.assertEqual(result.report['interpolation_factors'],{'4':3})
                np.testing.assert_array_equal(record_cartridge(result),audio)

if __name__=='__main__':
    unittest.main()
