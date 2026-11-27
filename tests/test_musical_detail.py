import unittest
from types import SimpleNamespace

import numpy as np

from modmagic.dac import DUAL
from modmagic.convert import Settings
from modmagic.musical_detail import DetailCue, DetailWatch, compare_decoded_pcm
from modmagic.pareto_space import ParetoSpace
from modmagic.z_context import ZRenderScorer
from validation.compare_musical_detail import controlled


class MusicalDetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rate = 15734.26
        cls.audio = controlled(cls.rate)
        cls.cue = DetailCue(cls.audio['reference'],cls.rate)

    def test_known_stems_are_distinguished_at_unequal_levels(self):
        loss = {k:self.cue.losses(v) for k,v in self.audio.items()}
        self.assertEqual(loss['reference'],{'tone':0.,'attack':0.})
        self.assertGreater(loss['mute_lead']['tone'], 16.)
        self.assertLess(loss['mute_lead']['attack'],1.)
        self.assertGreater(loss['mute_drums']['attack'], 12.)
        self.assertLess(loss['half_lead']['tone'],loss['mute_lead']['tone'])
        self.assertLess(loss['half_drums']['attack'],loss['mute_drums']['attack'])
        self.assertGreater(loss['louder_mix']['tone'],1.)
        self.assertGreater(loss['louder_mix']['attack'],1.)

    def test_silence_short_inputs_and_unsupported_input(self):
        for length in (1,31,512):
            pcm = np.zeros(length,np.int8)
            weak = DetailCue(pcm,self.rate)
            self.assertEqual(weak.losses(pcm),{'tone':None,'attack':None})
            np.testing.assert_array_equal(weak.correction(pcm,'tone'),pcm)
        with self.assertRaises(ValueError):
            self.cue.losses(self.audio['reference'][:-1])
        with self.assertRaises(ValueError):
            self.cue.losses(self.audio['reference'].astype(np.float32))

    def test_seed_anchor_release_tolerance_and_no_silent_vote(self):
        original = self.audio['reference']
        watch = DetailWatch(original,original,self.rate,DUAL,{},dither=False)
        self.assertTrue(watch.preserves(original,original.copy()))
        self.assertFalse(watch.preserves(original,self.audio['mute_lead']))
        self.assertEqual(watch.vetoes[-1]['role'],'tone')
        self.assertFalse(watch.preserves(self.audio['mute_lead'],self.audio['mute_lead']))
        self.assertTrue(watch.preserves(self.audio['mute_lead'],original))
        for margins in watch.margins.values():
            for value in margins.values():
                self.assertEqual(value,.25)
        silent = np.zeros(29,np.int8)
        empty = DetailWatch(silent,silent,self.rate,DUAL,{})
        self.assertTrue(empty.preserves(silent,silent))

    def test_projection_can_recover_direction_of_removed_melody(self):
        target = self.audio['mute_lead']
        delta = self.cue.correction(target,'tone')
        self.assertEqual(delta.shape,target.shape)
        residual = self.audio['reference'].astype(float)-target
        self.assertGreater(np.corrcoef(delta,residual)[0,1],.85)

    def test_decoded_cartridge_comparison_returns_explicit_five_axis_and_role_decisions(self):
        original = self.audio['reference']
        missing = self.audio['mute_lead']
        ref = SimpleNamespace(full_mix_values=original,rate=self.rate)
        ctx = ZRenderScorer(ref,SimpleNamespace(ticks=[]),Settings(dual_volume=True))
        space = ParetoSpace(original,self.rate,ctx.presence_groups())
        try:
            wrong = compare_decoded_pcm(ctx,space,original,missing)
            self.assertFalse(wrong['no_regression'])
            self.assertEqual(wrong['worsened_axes'],['rms','mae','level_db','spectral_db','z'])
            self.assertEqual(wrong['detail_veto']['role'],'tone')
            restored = compare_decoded_pcm(ctx,space,missing,original)
            self.assertTrue(restored['no_regression'])
            self.assertEqual(restored['trial'],[0,0,0,0,0])
            self.assertFalse(restored['equivalent_axes'])
        finally:
            space.close()
            ctx.close()
