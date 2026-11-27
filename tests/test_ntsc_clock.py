"""Cross-check the compiler against NTSC crystal and TIA scanline timing."""
from fractions import Fraction
import unittest

import numpy as np

from modmagic.audio import FPS, sample_rate, samples_per_frame
from modmagic.convert import Prepared, Settings, schedule_voice_events
from modmagic.module import Timeline, Voice


class NTSCTimingTests(unittest.TestCase):
    def test_scanline_clock_controls_pitch_events_and_duration(self):
        line_hz = Fraction(315_000_000, 88 * 228)
        frame_hz = line_hz / 262
        packet = Prepared(np.zeros(64, np.int16), bytes(64), 0, 8, 1)
        initial = (Voice(),) * 4
        pitch_hz = 8300
        sounding = (Voice(1, pitch_hz, 64, 1), *initial[1:])
        timeline = Timeline([(0, initial), (61, sounding)], [], 483.84, [], [], [(61, True)])

        self.assertAlmostEqual(FPS, float(frame_hz), places=10)
        for mode, lines_per_sample in ((15734, 1), (7867, 2)):
            with self.subTest(mode=mode):
                native = line_hz / lines_per_sample
                self.assertAlmostEqual(sample_rate(mode), float(native), places=9)
                self.assertEqual(samples_per_frame(mode), 262 // lines_per_sample)
                events, frames = schedule_voice_events(timeline, [packet, packet], Settings(mixer_rate=mode))
                self.assertEqual(frames, 28_993)
                frame = round(61 * frame_hz)
                self.assertEqual(dict(events)[frame][0][3], round(pitch_hz * 65536 / native))
                self.assertLessEqual(abs(frame / frame_hz - 61), 1 / (2 * frame_hz))
