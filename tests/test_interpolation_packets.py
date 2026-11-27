from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from modmagic.convert import Prepared, SampleSettings, prepare, schedule_voice_events
from modmagic.encore_arm.pack import _pack_score, _sample_bank
from modmagic.interpolation import InterpolationBanks, interpolate_packet
from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.presets import scope96
from modmagic.z_cartridge import read_cartridge_bytes
from modmagic.z_encoder import CandidateDoesNotFit
from modmagic.z_export import CartridgeBuilder


def packet(values, loop):
    pcm = np.asarray(values, np.int16)
    return Prepared(pcm, pcm.astype(np.int8).tobytes(), loop, 8, 1)


class InterpolationTests(unittest.TestCase):
    def test_every_factor_preserves_original_points_and_wraps_loop_taps(self):
        # Circular convolution of a repeated sustain must have the same phases
        # as a packet that contains only the sustain, including its boundaries.
        values = [-91, 20, 109, -31, 72, -128, 127]
        source = packet(values, 3)
        sustain = packet(values[3:], 0)
        for factor in range(2, 9):
            with self.subTest(factor=factor):
                expanded = interpolate_packet(source, factor)
                np.testing.assert_array_equal(expanded.pcm[::factor], source.pcm)
                self.assertEqual(expanded.loop_start, 3 * factor)
                np.testing.assert_array_equal(expanded.pcm[expanded.loop_start:],
                                              interpolate_packet(sustain, factor).pcm)
                self.assertEqual(expanded.pcm.astype(np.int8).tobytes(), expanded.packed)
                self.assertTrue((interpolate_packet(packet([58], 1), factor).pcm == 58).all())
                self.assertEqual(interpolate_packet(packet([58], 1), factor).loop_start, factor)
        with self.assertRaises(CandidateDoesNotFit):
            interpolate_packet(packet(np.zeros(8192), 0), 8)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = Path(tmp.name) / 'instruments.mod'
        source.write_bytes(b'source-identity')
        synth = np.tile(np.array([83, -33, -104, 127], np.int8), 169)
        samples = [Sample('loop', synth, 64, 0, 92, len(synth)),
                   Sample('one shot', synth[::-1], 47, 0, len(synth), len(synth))]
        blank = Sample('unused', np.empty(0, np.int8), 0, 0, 0, 0)
        self.mod = Module(source, 'Interpolation test', samples + [blank] * 29, [], [])
        def row(a, b):
            return (a, b, Voice(), Voice())
        self.timeline = Timeline([(0, row(Voice(1, 8810, 56, 1), Voice(2, 4321, 60, 1))),
                                  (.081, row(Voice(1, 5500, 48, 1), Voice(2, 6200, 32, 1))),
                                  (.36, row(Voice(1, 6340, 62, 2, 120), Voice(2, 7120, 16, 1)))],
                                 [], .72, [], [])
        self.settings = replace(scope96(), cartridge_target='tracker', size_kib=64)
        self.options = [SampleSettings(bits=4, divide=2, gain=.75),
                        SampleSettings(bits=4, divide=2)] + [SampleSettings()] * 29
        packets = [packet([0], 1)] + [prepare(s, o) for s, o in zip(self.mod.samples, self.options)]
        events, frames = schedule_voice_events(self.timeline, packets, self.settings)
        self.base = CartridgeBuilder(self.mod, self.timeline, self.settings).build_events(
            packets, self.options, events, frames)

    def planner(self, base=None, *, physical=False):
        return InterpolationBanks(self.mod, self.timeline, self.settings, self.options,
                                  self.base if base is None else base, physical=physical)

    def test_native_source_events_and_saved_absolute_factors(self):
        self.options[1] = replace(self.options[1], locked=True)
        planner = self.planner(physical=True)
        self.assertEqual(planner.eligible_ids, (1,))
        with self.assertRaises(CandidateDoesNotFit):
            planner.trial({2: 2})
        one = planner.trial({1: 1})
        self.assertEqual(one.prepared[1].divide, 1)
        np.testing.assert_array_equal(one.prepared[1].pcm, prepare(
            self.mod.samples[0], replace(self.options[0], bits=8, divide=1)).pcm)
        for factor in range(2, 9):
            with self.subTest(factor=factor):
                fitted = planner.trial({1: factor})
                self.assertEqual(fitted.prepared[2].packed, self.base.prepared[2].packed)
                self.assertEqual(fitted.frames, one.frames)
                for (when, row), (before, native) in zip(fitted.events, one.events, strict=True):
                    self.assertEqual(when, before)
                    for ch, (sid, gain, trigger, step, offset) in native.items():
                        scale = factor if sid == 1 else 1
                        self.assertEqual(row[ch], (sid, gain, trigger, step * scale, offset * scale))
                self.assertEqual(fitted.report['interpolation_factors'], {'1': factor})
                _sample_bank(fitted.prepared)
                _pack_score(fitted.events, fitted.frames)
        saved = read_cartridge_bytes(fitted.rom, fitted.report, self.mod, self.timeline, self.settings)
        self.assertEqual(self.planner(saved).trial({1: 3}).rom, planner.trial({1: 3}).rom)
        self.assertEqual(self.planner(saved).trial({1: 1}).rom, one.rom)

    def test_mixed_factors_preserve_previous_points_and_custom_ownership(self):
        source = self.planner()
        three = source.trial({1: 3})
        mixed = self.planner(three).trial({2: 5})
        self.assertEqual(mixed.rom, source.trial({1: 3, 2: 5}).rom)
        self.assertEqual(mixed.report['interpolation_factors'], {'1': 3, '2': 5})
        # A saved instrument-sharing rewrite may be using another slot's
        # source bytes. A partial edit must not re-author that program.
        events = [(t, row.copy()) for t, row in self.base.events]
        events[-1][1][1] = (1, 30, 1, 200, 0)
        custom = replace(self.base, events=events)
        with self.assertRaisesRegex(CandidateDoesNotFit, 'rewrote voice instructions'):
            self.planner(custom).trial({1: 2})

    def test_partial_rates_cannot_switch_instruments_using_a_carried_phase(self):
        # MODs normally retrigger on source changes. An explicit rewrite can
        # carry the phase, making relative sample scale significant.
        voice = Voice(2, 5500, 48, 1)
        self.timeline.ticks[1] = (.081, (voice, Voice(2, 6200, 32, 1), Voice(), Voice()))
        with self.assertRaisesRegex(CandidateDoesNotFit, 'carries phase'):
            self.planner().trial({1: 2, 2: 3})

    def test_sector_alignment_and_large_source_are_candidate_rejections(self):
        sample = self.mod.samples[0]
        sample.pcm = np.tile(np.array([-111, 44], np.int8), 2200)
        sample.loop_end = len(sample.pcm)
        self.settings = replace(self.settings, size_kib=32)
        with self.assertRaisesRegex(CandidateDoesNotFit, 'Sector-aligned'):
            self.planner(physical=True).trial({1: 7})
        sample.pcm = np.tile(sample.pcm, 15)
        sample.loop_end = len(sample.pcm)
        with self.assertRaisesRegex(CandidateDoesNotFit, '66,000 PCM8 points'):
            self.planner(physical=True).trial({1: 1})

