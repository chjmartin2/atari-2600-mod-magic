import unittest

import numpy as np

from modmagic.presence_metric import PresenceReference


def mixed_phrase(rate=15734.26):
    """A quiet moving harmonic line mixed into a loud, repeating drum recording."""
    t = np.arange(round(rate * 2.4)) / rate
    beat_time = np.remainder(t, .4)
    bass = 43 * np.sin(2 * np.pi * (64 * t - .45 * np.exp(-beat_time / .035)))
    drum = bass * np.exp(-beat_time / .12)
    rng = np.random.default_rng(350)
    drum += 26 * np.clip(rng.normal(0, .5, len(t)), -1, 1) * np.exp(-np.remainder(t + .2, .4) / .045)
    frequency = 188 + 32 * np.sin(2*np.pi*t*.63) + 3 * np.sin(2*np.pi*t*5)
    phase = 2*np.pi*np.cumsum(frequency) / rate
    mouth = 1.7 + .5 * np.sin(2*np.pi*t*1.23)
    line = 2.5 * np.sin(phase) + 3 * mouth * np.sin(3*phase) + 2 * np.sin(7*phase)
    line *= .15 + .85*np.minimum(1, np.remainder(t+.04, .55) / .18)
    return drum, line


def pcm(x):
    return np.clip(np.rint(x), -128, 127).astype(np.int8)


class PresenceTests(unittest.TestCase):
    def test_identity_bounds_and_layout(self):
        drum, line = mixed_phrase()
        x = pcm(drum + line)
        reference = PresenceReference(x, 15734.26)
        self.assertEqual(reference.score(x), 0.)
        result = reference.components(pcm(drum))
        self.assertEqual(set(result), {'ridge', 'modulation', 'level', 'score'})
        self.assertTrue(all(0 <= value <= 1 for value in result.values()))
        self.assertGreater(result['ridge'], 0)
        self.assertGreater(result['modulation'], 0)
        with self.assertRaises(ValueError):
            reference.score(x[:-1])
        with self.assertRaises(ValueError):
            reference.score(x[:, None])
        with self.assertRaises(ValueError):
            PresenceReference(np.array([], dtype='int8'), 16000)
        with self.assertRaises(ValueError):
            PresenceReference(x, float('nan'))

    def test_retains_quiet_line_when_squared_error_prefers_drums(self):
        drum, line = mixed_phrase()
        original = pcm(drum + line)
        without_line = pcm(drum)
        quieter_drums = pcm(.45*drum + line)
        reference = PresenceReference(original, 15734.26)
        mse = lambda x: np.mean((original.astype(float) - x)**2)
        self.assertLess(mse(without_line), mse(quieter_drums))
        self.assertLess(reference.score(quieter_drums), reference.score(without_line))

    def test_loudness_and_filler_do_not_recreate_line(self):
        drum, line = mixed_phrase()
        ref = PresenceReference(pcm(drum + line), 15734.26)
        missing = ref.score(pcm(drum))
        self.assertGreater(ref.score(pcm(drum * 1.4)), missing)
        filler = np.random.default_rng(901).normal(0, np.std(line), len(line))
        self.assertLess(ref.score(pcm(drum + .8*line)), ref.score(pcm(drum + filler)))
        self.assertGreater(ref.components(pcm(1.35*(drum + line)))['level'], 0.)

    def test_silence_and_short_clips_are_finite(self):
        for n in (1, 7, 300, 2000):
            quiet = np.zeros(n, dtype='int8')
            ref = PresenceReference(quiet, 3933.5)
            self.assertEqual(ref.score(quiet), 0.)
            self.assertGreater(ref.score(np.full_like(quiet, 50)), 0.)


if __name__ == '__main__':
    unittest.main()
