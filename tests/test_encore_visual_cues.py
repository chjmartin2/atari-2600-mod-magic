import unittest
import numpy as np

from modmagic.encore_arm.classic import ANALYZERS, filled_span, schedule
from modmagic.encore_arm.visual_cues import levels, WINDOW


class VisualCueTests(unittest.TestCase):
    def test_filled_scope_has_no_pixel_at_rest_and_respects_band_bounds(self):
        for height in range(1,17):
            start=16-height
            a,b=filled_span(16,start,height)
            self.assertEqual(a,b)
            for level in range(31):
                a,b=filled_span(level,start,height)
                self.assertTrue(start<=a<=b<=16)
                if level>16:
                    self.assertEqual(b,start+(height+1)//2)
                    self.assertLess(a,b)
                elif level<16:
                    self.assertEqual(a,start+height//2)
                    self.assertLess(a,b)
        self.assertEqual(filled_span(17,0,16),(7,8))
        self.assertEqual(filled_span(15,0,16),(8,9))

    def test_straight_bar_preserves_sync_and_uses_one_color_slot(self):
        slots=schedule(straight_bar=True)
        self.assertEqual(len(slots),262)
        self.assertEqual([(i,s) for i,s in enumerate(slots) if s!=6],[(0,0),(3,2),(40,7),(232,1)])

    def test_single_voice_and_tone_select_independent_bars(self):
        voices=np.zeros((4,WINDOW))
        for channel,bin_index in enumerate((2,10,32,80)):
            voices[:]=0
            voices[channel]=np.sin(np.arange(WINDOW)*bin_index*(2*np.pi/WINDOW))
            self.assertEqual(np.flatnonzero(levels(voices,ANALYZERS[0])).tolist(),[channel])
            self.assertEqual(levels(voices,ANALYZERS[1]).argmax(),channel)
        self.assertFalse(levels(voices*0,ANALYZERS[1]).any())
