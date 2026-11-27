from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from modmagic import harmonic_metric
from modmagic.harmonic_metric import HarmonicReference


def pcm(signal):
    return np.clip(np.rint(signal), -128, 127).astype(np.int8)


class HarmonicTests(unittest.TestCase):
    def test_gain_and_missing_partial_controls(self):
        rate = 16000
        t = np.arange(rate) / rate
        backing = 40*np.sin(2*np.pi*83*t) + 20*np.sin(2*np.pi*166*t)
        line = (6*np.sin(2*np.pi*481*t) + 4*np.sin(2*np.pi*962*t)) * (.6+.4*np.sin(2*np.pi*3*t))
        source = pcm(backing + line)
        reference = HarmonicReference(source, rate)
        self.assertEqual(reference.score(source), 0.)
        self.assertLess(reference.score(-source), 1e-12)
        self.assertLess(reference.score(pcm(.8*backing + line)), reference.score(pcm(backing)))
        louder = reference.components(pcm(1.5*source))
        self.assertGreater(louder['excess_level'], .1)
        self.assertGreater(louder['score'], reference.score(source))
        self.assertTrue(all(0 <= value <= 1 for value in louder.values()))

    def test_long_input_is_measured_as_bounded_cues(self):
        rate = 800
        source = pcm(40*np.sin(np.arange(8273)*.44))
        candidate = pcm(.7*source)
        spectrum = harmonic_metric._spectrum
        with patch.object(harmonic_metric, '_spectrum', wraps=spectrum) as calls:
            reference = HarmonicReference(source, rate)
            cues = list(reference.iter_cues(candidate))
        self.assertEqual([(a,b) for a,b,_ in cues], [(0,3200),(3200,6400),(6400,8273)])
        self.assertLessEqual(max(len(call.args[0]) for call in calls.mock_calls), 4*rate)
        aggregate = sum((b-a)*r['score'] for a,b,r in cues)/len(source)
        self.assertAlmostEqual(aggregate, reference.score(candidate))

    def test_silent_and_invalid_inputs(self):
        source = np.zeros(7, np.int8)
        reference = HarmonicReference(source, 3933.5)
        self.assertEqual(reference.score(source), 0.)
        self.assertGreater(reference.score(np.full_like(source,60)), 0.)
        for invalid in (np.array([], dtype=np.int8), np.zeros((7,1), np.int8), np.array([128])):
            with self.assertRaises(ValueError):
                HarmonicReference(invalid, 16000)
        with self.assertRaises(ValueError):
            reference.score(source[:-1])
        with self.assertRaises(ValueError):
            HarmonicReference(source, float('nan'))

    def test_archived_rhythm_61_second_cue(self):
        folder = Path(__file__).resolve().parents[1]/'work/metric-history/spectral/cue'
        names = ('reference','current_dual','restore4_dual','omit4_dual')
        if not all((folder/(name+'.npy')).exists() for name in names):
            self.skipTest('Historical Rhythm cue recordings are unavailable.')
        reference = HarmonicReference(np.load(folder/'reference.npy'), 15734.26)
        for name, expected in [('current_dual',.19014230768049284),('restore4_dual',.04418898093759317),
                               ('omit4_dual',.5114247308033739)]:
            with self.subTest(name=name):
                self.assertAlmostEqual(reference.score(np.load(folder/(name+'.npy'))), expected, places=11)
