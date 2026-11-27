from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.target_recording import Analysis48Scorer, pad_to_frames, record_tia48, recorded_frame


class RecordingTargetTests(unittest.TestCase):
    def test_actual_rom_boot_and_tia_writes(self):
        # First 64 music values from the executed NTSC Rhythm scope96 cartridge
        # a4910270…, including the scanline 37 delay between volume writes.
        pcm=np.array([0,0,0,-8,8,-56,8,-24,-48,40,8,40,-8,-56,-8,0,
                      -16,32,-48,16,0,0,-32,0,-8,-24,-8,-8,-24,16,-48,-16,
                      16,8,-8,-32,16,16,-16,-16,-16,8,8,-8,16,0,32,8,
                      16,-24,32,24,48,32,16,32,16,32,24,40,32,40,16,8],np.int8)
        actual=record_tia48(pcm)
        self.assertEqual(actual.shape,(196,))
        self.assertEqual(len(actual),recorded_frame(len(pcm)))
        recorded_pcm16=np.rint(actual*32768).astype('<i2')
        self.assertEqual(sha256(recorded_pcm16).hexdigest(),
                         '09a5151b59c1e5e93f593c9e3bde0257adfa7e876e44425c7c8c79074fe0613b')
        np.testing.assert_array_equal(pad_to_frames(actual,200)[196:],0)
        with self.assertRaises(ValueError):pad_to_frames(actual,195)
        with self.assertRaises(ValueError):record_tia48(np.array([1],np.int8))

    def test_stock_scorer_uses_float_detail_and_rejects_duration_changes(self):
        rng=np.random.default_rng(600)
        source=rng.uniform(-0.25,0.25,12000).astype(np.float32)
        trial=np.round(source*128)/128
        with Analysis48Scorer(source) as cached:
            self.assertEqual(cached.score(source),0.0)
            score=cached.score(trial)
            self.assertGreater(score,0.0)
            with self.assertRaisesRegex(ValueError,'duration'):cached.score(source[:-1])
            with self.assertRaises(ValueError):cached.score(np.full_like(source,np.nan))
        with self.assertRaisesRegex(RuntimeError,'closed'):cached.score(trial)
        with patch('modmagic.z_scoring._search_library',return_value=None):
            with Analysis48Scorer(source) as stock:
                self.assertEqual(stock.score(trial),score)
