"""15.734 kHz ROM audio and spectrum tests against actual emitted Thumb code."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from build_demo import AUDIO as LEGACY_AUDIO
from modmagic.audio import FPS, sample_rate, samples_per_frame
from modmagic.convert import Settings, SampleSettings, convert, render_result
from modmagic.module import Module, Sample, Voice, Timeline
from modmagic.mixer_fast import AUDIO, STATE, RAM, BUFFER_STRIDE, DISPLAY_ROWS
from modmagic.presets import single_scope
from modmagic.visualizer import HEIGHTS
from verify_demo import Arm


class FastAudioTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / 'fast-audio.mod'
        self.path.write_bytes(b'15 kHz audio and spectrum regression')
        self.blank = Sample('', np.zeros(0, dtype=np.int8), 0, 0, 0, 0)

    def tearDown(self):
        self.temporary.cleanup()

    def make_module(self):
        samples = []
        for index in range(4):
            pcm = np.rint(90 * np.sin(np.arange(1024) * 2 * np.pi / (37 + 5 * index))).astype(np.int8)
            samples.append(Sample(f'voice {index}', pcm, 64, 0, 128, 1024))
        return Module(self.path, 'fast regression', samples + [self.blank] * 27, [0], [])

    def timeline(self):
        voices = [Voice(index + 1, 3100 + index * 401, 48, 1) for index in range(4)]
        ticks = [(0, tuple(voices))]
        for frame in range(1, 12):
            channel = frame % 4
            old = voices[channel]
            # Non-power-of-two divisors, retriggers, offsets and volume changes.
            trigger = old.trigger + (frame % 3 == 0)
            voices[channel] = Voice(old.sample, 3100 + frame * 119, (0, 32, 64)[frame % 3],
                                    trigger, 17 if frame % 3 == 0 else old.offset)
            ticks.append((frame / FPS, tuple(voices)))
        return Timeline(ticks, [], 13 / FPS, [], [])

    def run_audio(self, result, mixer_rate, wrap_frames=2):
        reference = render_result(result)
        count = samples_per_frame(mixer_rate)
        self.assertEqual(len(reference), result.frames * count)
        expected = np.concatenate((reference, reference[:wrap_frames * count]))
        arm = Arm(result.rom)
        arm.run()
        address = AUDIO if mixer_rate == 15734 else LEGACY_AUDIO
        actual = []
        arm.observed_buffer_swaps = []
        prior_buffer = arm.read(STATE + 8, 4) if mixer_rate == 15734 else None
        for index, value in enumerate(expected):
            arm.run()
            output = (arm.read(address, 1) - 8) * 3500
            self.assertEqual(output, int(value), (mixer_rate, index))
            actual.append(output)
            if mixer_rate == 15734:
                current_buffer = arm.read(STATE + 8, 4)
                if current_buffer != prior_buffer:
                    arm.observed_buffer_swaps.append(index + 1)
                    prior_buffer = current_buffer
        self.assertEqual(len(result.rom), 32768)
        self.assertEqual(len(arm.ram), 8192)
        return actual, arm

    def test_emitted_arm_matches_reference_at_both_rates(self):
        mod = self.make_module()
        timeline = self.timeline()
        for rate in (7867, 15734):
            for bits in (4, 8):
                with self.subTest(rate=rate, bits=bits):
                    settings = Settings(mixer_rate=rate, filter=False, spectrum=True)
                    options = [SampleSettings(bits=bits, divide=3) for _ in range(31)]
                    result = convert(mod, timeline, settings, options)
                    self.assertEqual(result.report['output_rate'], sample_rate(rate))
                    self.run_audio(result, rate)

    def test_visual_refresh_and_spectrum_do_not_change_audio(self):
        mod = self.make_module()
        timeline = self.timeline()
        options = [SampleSettings(bits=8) for _ in range(31)]
        baseline = None
        for visual_fps, spectrum in ((15, True), (30, True), (60, True), (30, False)):
            with self.subTest(visual_fps=visual_fps, spectrum=spectrum):
                result = convert(mod, timeline, Settings(mixer_rate=15734, visual_fps=visual_fps,
                                                        spectrum=spectrum, filter=False), options)
                actual, arm = self.run_audio(result, 15734)
                effective_fps = min(30, visual_fps) if spectrum else visual_fps
                refresh_samples = 262 * (60 // effective_fps)
                self.assertEqual(arm.observed_buffer_swaps,
                                 list(range(refresh_samples, len(actual) + 1, refresh_samples)))
                self.assertAlmostEqual(result.report['visual_fps'], FPS / (60 // effective_fps))
                if baseline is None:
                    baseline = actual
                else:
                    self.assertEqual(actual, baseline)
        self.assertEqual(DISPLAY_ROWS, 192)
        self.assertGreaterEqual(BUFFER_STRIDE, 6 * DISPLAY_ROWS)
        self.assertLessEqual(RAM + 2 * BUFFER_STRIDE, AUDIO)

    def test_dither_matches_integer_feedback_through_clipping_and_song_restart(self):
        values = np.array([0, 1, 1, -1, -1, 1, 127, -128, 0], dtype=np.int8)
        sample = Sample('quiet and clipped steps', values, 64, 0, 0, len(values))
        mod = Module(self.path, 'dither regression', [sample] + [self.blank] * 30, [0], [])
        voice = Voice(1, sample_rate(), 64, 1)
        timeline = Timeline([(0, (voice,) * 4)], [], 1 / FPS, [], [])
        settings = replace(single_scope(), output_dither=True, scope_window_ms=10, filter=False, gain=2)
        result = convert(mod, timeline, settings, [SampleSettings(bits=8) for _ in mod.samples])
        raw = render_result(result, raw_mix=True)
        self.assertGreater(raw.max(), 7 * 1024)
        self.assertLess(raw.min(), -8 * 1024)
        self.assertTrue(np.any((raw != 0) & (np.abs(raw) < 512)))
        arm = Arm(result.rom)
        arm.ram[:] = b'\xa5' * len(arm.ram)
        arm.run()
        self.assertEqual(arm.read(AUDIO, 1), 8)
        error = 0
        decoded = []
        for value in np.tile(raw, 3):
            corrected = int(value) + error
            q = (corrected + 512) // 1024
            error = corrected - q * 1024
            arm.run()
            self.assertEqual(arm.read(AUDIO, 1), min(7, max(-8, q)) + 8)
            decoded.append((arm.read(AUDIO, 1) - 8) * 3500)
        np.testing.assert_array_equal(decoded[:len(raw)], render_result(result))

    def test_rom_spectrum_distinguishes_low_and_above_four_khz_tones(self):
        bins = (1, 2, 3, 5, 8, 12, 20, 28)
        pcm = np.rint(64 * np.sin(np.arange(64) * 2 * np.pi / 64)).astype(np.int8)
        sample = Sample('spectral sine', pcm, 64, 0, 0, 64)
        mod = Module(self.path, 'spectrum', [sample] + [self.blank] * 30, [0], [])
        for bin_number in (2, 8, 20, 28):
            with self.subTest(bin=bin_number):
                # Advancing bin_number source points per output produces an exact
                # DFT-bin tone, including 4.917 and 6.884 kHz in fast mode.
                voice = Voice(1, sample_rate(15734) * bin_number, 64, 1)
                timeline = Timeline([(0, (voice, Voice(), Voice(), Voice()))], [], 12 / FPS, [], [])
                result = convert(mod, timeline, Settings(mixer_rate=15734, visual_fps=30,
                                                        spectrum=True, gain=4, filter=False),
                                 [SampleSettings(bits=8) for _ in range(31)])
                arm = Arm(result.rom)
                arm.run()
                for _ in range(8 * samples_per_frame(15734)):
                    arm.run()
                heights = [arm.read(HEIGHTS + index, 1) for index in range(8)]
                self.assertTrue(all(0 <= value <= 31 for value in heights))
                self.assertEqual(int(np.argmax(heights)), bins.index(bin_number), heights)
                self.assertGreater(heights[bins.index(bin_number)], 3)
                if bin_number in (20, 28):
                    self.assertGreater(sample_rate(15734) * bin_number / 64, 4000)

    def test_silent_spectrum_stays_empty(self):
        mod = self.make_module()
        timeline = Timeline([(0, (Voice(),) * 4)], [], 10 / FPS, [], [])
        result = convert(mod, timeline, Settings(mixer_rate=15734, spectrum=True),
                         [SampleSettings() for _ in range(31)])
        _, arm = self.run_audio(result, 15734, wrap_frames=0)
        self.assertEqual([arm.read(HEIGHTS + index, 1) for index in range(8)], [0] * 8)


if __name__ == '__main__':
    unittest.main()
