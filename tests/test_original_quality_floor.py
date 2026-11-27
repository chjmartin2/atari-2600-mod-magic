from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from modmagic.convert import SampleSettings, convert, convert_optimized, save_result
from modmagic.module import read_mod, sequence
from modmagic.original_floor import _accepts_samples, _compatible_settings, floor_decision
from modmagic.presets import scope96
from modmagic.workbench_jobs import build_audio


class OriginalMasterFloorTests(unittest.TestCase):
    def test_better_whole_song_z_cannot_override_lost_presence_or_watched_cue(self):
        check=dict(incumbent=[1.,1.,1.,1.,.02],trial=[.9,.9,.9,.9,.01],
                   incumbent_presence=.1,trial_presence=.1,no_regression=False,equivalent_axes=False,
                   presence_preserved=True,detail_preserved=True)
        for key in ('presence_preserved','detail_preserved'):
            decision=floor_decision(dict(check,**{key:False}))
            self.assertFalse(decision['selected'])
            self.assertTrue(decision['tradeoff'])

    def test_historical_recipe_is_eligible_only_for_an_unedited_instrument(self):
        plain=SampleSettings(bits=8)
        old=replace(plain,bits=4,force_codec=True,divide=3,tail_limit=800)
        report={'samples':[asdict(old)],'encoder_requested_samples':[asdict(old)]}
        self.assertTrue(_accepts_samples(report,[plain],True))
        self.assertFalse(_accepts_samples(report,[plain],False))
        for edit in (replace(plain,bits=4),replace(plain,divide=2),replace(plain,locked=True),
                     replace(plain,gain=.75),replace(plain,tail_limit=100),replace(plain,priority=2)):
            self.assertFalse(_accepts_samples(report,[edit],True))
        for edit in (replace(old,gain=.75),replace(old,mute=True),replace(old,trim=100)):
            self.assertFalse(_accepts_samples({'samples':[asdict(edit)]},[plain],True))
        old_settings=replace(scope96(),trace_source='archived-training.bin',trace_pool_limit=2048,trace_depth=0)
        current=replace(scope96(),trace_depth=3)
        self.assertTrue(_compatible_settings(old_settings,current))
        for change in (dict(gain=.75),dict(dual_volume=False),dict(trace_source='my-training.bin'),dict(filter=False)):
            self.assertFalse(_compatible_settings(old_settings,replace(current,**change)))

    def test_worker_compares_real_last_export_and_archive_and_api_keeps_floor(self):
        song=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        timeline=sequence(song)
        settings=replace(scope96(),end=.6,output_dither=True,trace_depth=3,auto_fit=False)
        plain=[SampleSettings(bits=8) for _ in song.samples]
        # The old manifest captured the packet the encoder selected in its input list.
        precise=[replace(o,force_codec=True) for o in plain]
        old=replace(settings,trace_pool_limit=2048,trace_depth=0,trace_source='old-trace.bin')
        best=convert(song,timeline,old,precise)
        latest=convert(song,timeline,settings,[replace(o,bits=4,divide=8) for o in plain])
        with TemporaryDirectory() as d:
            master=Path(d)/'master.bin'; last=Path(d)/'last.bin'
            for file,result,requested in ((master,best,precise),(last,latest,plain)):
                result.report.update(encoder_objective='zimtohrli-presence',encoder_requested_samples=[asdict(o) for o in requested])
                save_result(result,file)
            with patch('modmagic.z_cartridge.verified_master_path',return_value=master):
                elected,_=build_audio(song,timeline,settings,plain,last,None,None,False,None,False,
                    progress=lambda *_:None,search_seconds=0)
                public=convert_optimized(song,timeline,settings,plain,search_seconds=0)
            self.assertEqual(elected.rom,best.rom)
            self.assertEqual(public.rom,best.rom)
            audit=elected.report['original_quality_floor']
            self.assertEqual(audit['selected'],audit['exported'])
            comparison=audit['comparisons'][0]
            self.assertFalse(comparison['selected'])
            self.assertLess(comparison['incumbent'][-1],comparison['trial'][-1])
            self.assertEqual(elected.report['encoder_requested_samples'],[asdict(o) for o in plain])
