from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from modmagic.convert import SampleSettings, Settings, plan_rom
from modmagic.dac import DUAL
from modmagic.module import read_mod, sequence
from modmagic.presets import scope96, single_scope
from modmagic.song_snr import FULL_BAND, render_plan


class DualOutputTests(unittest.TestCase):
    def test_all_steps_match_original_pcm_scale_and_survive_chunking(self):
        raw=np.tile(np.array([-17000,511,-257,64,9970,0,127],np.int32),39000)
        output=np.empty(len(raw),np.int16)
        clips=DUAL.render_levels(raw,True,output)
        carry=256
        expected_clips=0
        expected=np.empty_like(output)
        for i,value in enumerate(raw):
            level,carry=divmod(int(value)+carry,512)
            expected[i]=min(14,max(-16,level))
            expected_clips+=not -16<=level<=14
        np.testing.assert_array_equal(output,expected)
        self.assertEqual(clips,expected_clips)
        levels=np.arange(-16,15,dtype=np.int16)
        np.testing.assert_array_equal(DUAL.pcm8(levels*1750,validate=True),levels*8)

    def test_mode_persistence_and_incompatible_layout(self):
        self.assertFalse(Settings(**{'display_mode':'scope96'}).dual_volume)
        self.assertTrue(scope96().dual_volume)
        self.assertFalse(single_scope(scope96()).dual_volume)
        with self.assertRaisesRegex(ValueError,'96-point scope'):
            plan_rom(None,None,replace(scope96(),display_mode='simple'),[])

    def test_full_song_optimizer_scores_the_emitted_dual_steps(self):
        from validation.research_trace_engine import DEFAULT_OUTPUT, Research
        if not (DEFAULT_OUTPUT/'research_trace_render.dll').is_file():
            self.skipTest('Full-song optimization renderer unavailable')
        path=Path(__file__).resolve().parents[1]/'examples/Mod-Magic-Demo.mod'
        mod=read_mod(path)
        timeline=sequence(mod)
        settings=replace(scope96(),end=.33,output_dither=True)
        options=[SampleSettings(bits=8) for _ in mod.samples]
        plan=plan_rom(mod,timeline,settings,options)
        search=Research.for_converter(mod,timeline,settings,plan,None)
        preview=render_plan(timeline,settings,plan[0],plan[2],plan[3])
        np.testing.assert_array_equal(search.render(plan[0]),preview)
        self.assertTrue(np.any(preview % 3500))
        self.assertAlmostEqual(search.score(plan[0]),search.reference.score(preview,FULL_BAND))
