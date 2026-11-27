"""Regression: repeat multiples and inverted analog polarity are not slowdowns."""
import unittest
import numpy as np
from validation.capture_audio import repeat_period,match_reference


class CaptureAudioTests(unittest.TestCase):
    def test_repeat_is_normalized_and_reference_disambiguates_multiples(self):
        rng=np.random.default_rng(721)
        source=rng.normal(size=800)
        capture=-np.tile(source,8)
        repeat=repeat_period(capture,800,.99,1.01)
        self.assertAlmostEqual(repeat['seconds'],1,places=6)
        self.assertAlmostEqual(repeat['correlation'],1,places=10)
        normal=match_reference(capture,source,800,1,capture_rate=800)
        slow=match_reference(capture,source,800,3,capture_rate=800)
        self.assertAlmostEqual(normal['correlation'],-1,places=10)
        self.assertLess(abs(slow['correlation']),.2)


if __name__=='__main__':unittest.main()
