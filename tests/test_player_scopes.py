"""Check continuous scope bands, fast-fetch audio ordering and ring wrapping."""
import unittest

import numpy as np

from build_demo import INCREMENTS, POINTERS
from modmagic.convert import SampleSettings, Settings, convert, render_result
from modmagic.kernel_players import ROWS, SOLID_BANDS, TITLE_START, callback_limits, verify_timing
from modmagic.mixer_fast import BUFFER_STRIDE, RAM, STATE, VISUAL, SOLID_CAPTURE, wide_title_bitmap
from validation.verify_fast import TrackedArm
import test_fast_audio


class PlayerScopeTests(unittest.TestCase):
    def test_scope_lines_are_continuous_at_modeled_callback_deadlines(self):
        limits = tuple(value for value in callback_limits() if value)
        for variable in (False, True):
            def latency(_, call):
                if not call:
                    return 30
                limit = limits[(call - 1) % len(limits)]
                return call * 17 % (limit + 1) if variable else limit

            report = verify_timing(latency)
            self.assertEqual(report['player_scope_rows'], 46)
            self.assertEqual(report['audio_writes'], 262)

    def test_audio_survives_scope_gaps_ring_wrap_and_song_restart(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod = fixture.make_module()
        result = convert(mod, fixture.timeline(), Settings(display_mode='player-scopes'),
                         [SampleSettings(bits=8) for _ in mod.samples])
        reference = render_result(result)
        expected = np.concatenate(([0], reference, reference[:262 * 3]))
        point_count = 116
        captured = []

        class RecordingArm(TrackedArm):
            def write(self, address, value, count):
                if count == 1 and SOLID_CAPTURE <= address < SOLID_CAPTURE + point_count:
                    index = address - SOLID_CAPTURE
                    position = self.read(STATE + 4, 4) * 262 + self.read(STATE, 4)
                    voice = index // 20 + 1 if index < 80 else 0
                    values = [self.read(STATE + channel * 16 + 12, 4) for channel in range(1, 5)]
                    raw = sum(values) if voice == 0 else values[voice - 1]
                    raw = (raw + (1 << 31)) % (1 << 32) - (1 << 31)
                    center = 90 if voice == 0 else 11 + 23 * ((voice - 1) // 2)
                    radius = 25 if voice == 0 else 10
                    expected_value = max(center - radius, min(center + radius, center - (raw >> (6 if voice == 0 else 5))))
                    self_test.assertEqual(value, expected_value)
                    captured.append((index, position))
                return super().write(address, value, count)

        self_test = self
        arm = RecordingArm(result.rom, result.report['arm_bytes'])
        arm.ram[:] = b'\xa5' * len(arm.ram)
        arm.run()
        limits = callback_limits()
        rendered_rows = 0
        front = 0

        def fetch(stream):
            pointer = arm.read(POINTERS + stream * 4, 4)
            increment = arm.read(INCREMENTS + stream * 4, 4)
            value = arm.read(RAM + (pointer >> 16), 1)
            arm.write(POINTERS + stream * 4, pointer + (increment << 8), 4)
            return value

        for sample, value in enumerate(expected):
            line = sample % 262
            self.assertEqual((fetch(6) - 8) * 3500, value, sample)
            if line == 0:
                rendered_rows = 0
            if line == 39:
                front = BUFFER_STRIDE - arm.read(STATE + 8, 4)
            drawn = (any(start <= line < end for start, end in SOLID_BANDS)
                     or line in (124, 126)
                     or 136 <= line < 168 and line % 2 == 0)
            if drawn:
                for stream in range(6):
                    self.assertEqual(fetch(stream), arm.read(RAM + front + stream * ROWS + rendered_rows, 1))
                rendered_rows += 1
            if limits[line]:
                self.assertEqual(arm.read(VISUAL + 24, 4), line)
                arm.run()
                self.assertGreaterEqual(arm.read(VISUAL + 32, 4), 1)

        title = wide_title_bitmap()
        for buffer in (0, BUFFER_STRIDE):
            for plane in range(6):
                actual = bytes(arm.read(RAM + buffer + ROWS * plane + TITLE_START + row, 1)
                               for row in range(16))
                self.assertEqual(actual, title[plane * 16:(plane + 1) * 16])
        self.assertEqual(result.report['audio_buffer_bytes'], 512)
        self.assertEqual(result.report['player_scope_points'], 20)

        self.assertGreaterEqual(len(captured), point_count)
        for (old_index, old_position), (index, position) in zip(captured, captured[1:]):
            if index == 0:
                continue
            self.assertEqual(index, old_index + 1)
            self.assertEqual((position - old_position) % (result.frames * 262), 2)
