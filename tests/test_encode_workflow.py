from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from modmagic.convert import SampleSettings, convert_optimized
from modmagic.encode_workflow import EncodeWorkflow
from modmagic.module import read_mod, sequence
from modmagic.optimize import optimize_sample
from modmagic.presets import scope96
from modmagic.tracker_optimize import _initial


class EncodeWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.mod=read_mod(Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod')
        self.timeline=sequence(self.mod)
        self.settings=replace(scope96(),reference_mode='openmpt48',end=.4,trace_depth=0,trace_pool_limit=512)
        self.options=[SampleSettings(bits=8,locked=i!=0) for i in range(len(self.mod.samples))]

    def test_two_pass_elects_by_whole_song_and_keeps_the_normal_finalist(self):
        args=(self.mod,self.timeline,self.settings,self.options)
        with patch('modmagic.z_cartridge.verified_master_path',side_effect=AssertionError('looked for saved cartridge')):
            standard=convert_optimized(*args,workflow=EncodeWorkflow(use_saved=False))
            events=[]
            full=convert_optimized(*args,workflow=EncodeWorkflow(fit_samples=True,use_saved=False),
                                   initial=object(),candidate_cartridges=['absent.bin'],on_candidate=events.append)
        summary=full.report['encode_workflow']
        self.assertTrue(summary['sample_pass']['fits'])
        self.assertFalse(summary['use_saved_cartridges'])
        self.assertEqual(len(full.rom),32768)
        rows=full.report['openmpt48_search']['candidates']
        self.assertIn(standard.report['rom_sha256'],[r['rom_sha256'] for r in rows if 'whole_z' in r])
        self.assertIn(summary['sample_pass']['rom_sha256'],[r['rom_sha256'] for r in rows])
        self.assertLessEqual(full.report['song_zimtohrli_dtw_distance'],standard.report['song_zimtohrli_dtw_distance'])
        self.assertTrue(any(e.get('scope')=='fit:1' and e.get('metric_set')=='openmpt48' for e in events))

    def test_source_only_skips_native_and_tracker_archives(self):
        cfg=replace(self.settings,reference_mode='native8')
        with (patch('modmagic.original_floor.original_floor',side_effect=AssertionError('read archive')),
              patch('modmagic.tracker.saved_original',side_effect=AssertionError('read archive'))):
            result=convert_optimized(self.mod,self.timeline,cfg,self.options,initial=object(),search_seconds=0,
                                     workflow=EncodeWorkflow(use_saved=False))
            self.assertFalse(result.report['encode_workflow']['use_saved_cartridges'])
            self.assertEqual(_initial(self.mod,self.timeline,cfg,self.options,object(),use_saved=False),(None,None))

    def test_single_instrument_search_uses_physical_rate_and_emits_five_measurements(self):
        events=[]
        choice=optimize_sample(self.mod,self.timeline,self.settings,self.options,0,playback_spf=524,on_candidate=events.append)
        points=[e for e in events if 'values' in e]
        self.assertTrue(points)
        self.assertTrue(all(e['metric_set']=='openmpt48' and len(e['values'])==5 for e in points))
        self.assertIn('openmpt_cue_48k',choice.quality)
        self.assertEqual(events[0]['scope'],'fit:1')
