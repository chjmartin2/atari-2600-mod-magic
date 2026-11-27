"""Check continuous scope bands, fast-fetch audio ordering and ring wrapping."""
import unittest

import numpy as np

from build_demo import INCREMENTS, POINTERS
from modmagic.convert import SampleSettings, Settings, convert, render_result
from modmagic.kernel_scope96 import ROWS, TITLE_START, callback_limits, verify_timing
from modmagic.mixer_fast import BUFFER_STRIDE, RAM, STATE, VISUAL, SOLID_CAPTURE, wide_title_bitmap
from validation.verify_fast import TrackedArm
import test_fast_audio


class Scope96Tests(unittest.TestCase):
    def test_scope_lines_are_continuous_at_modeled_callback_deadlines(self):
        limits = tuple(value for value in callback_limits() if value)
        for variable in (False, True):
            def latency(_, call):
                if not call:
                    return 30
                limit = limits[(call - 1) % len(limits)]
                return call * 17 % (limit + 1) if variable else limit

            report = verify_timing(latency)
            self.assertEqual(report['scope_rows'], 80)
            self.assertEqual(report['audio_writes'], 262)

    def test_audio_survives_scope_gaps_ring_wrap_and_song_restart(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod = fixture.make_module()
        result = convert(mod, fixture.timeline(), Settings(display_mode='scope96', channel_scopes=False),
                         [SampleSettings(bits=8) for _ in mod.samples])
        reference = render_result(result)
        expected = np.concatenate(([0], reference, reference[:262 * 3]))
        point_count = 96
        captured = []

        class RecordingArm(TrackedArm):
            def write(self, address, value, count):
                if count == 1 and SOLID_CAPTURE <= address < SOLID_CAPTURE + point_count:
                    index = address - SOLID_CAPTURE
                    position = self.read(STATE + 4, 4) * 262 + self.read(STATE, 4)
                    values = [self.read(STATE + channel * 16 + 12, 4) for channel in range(1, 5)]
                    raw = sum(values)
                    raw = (raw + (1 << 31)) % (1 << 32) - (1 << 31)
                    expected_value = max(4, min(76, 40 - (raw >> 6)))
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
            if 48 <= line < 80 and line % 2 == 0:
                row = (line - 48) // 2
                for stream in range(6):
                    self.assertEqual(fetch(stream), arm.read(RAM + front + stream * 16 + row, 1))
            if 112 <= line < 192:
                phase = arm.read(VISUAL + 56, 4)
                for stream in range(6):
                    self.assertEqual(fetch(stream), arm.read(RAM + front + 96 + phase * 480 + stream * 80 + line - 112, 1))
            if limits[line]:
                self.assertEqual(arm.read(VISUAL + 24, 4), line)
                arm.run()
                self.assertGreaterEqual(arm.read(VISUAL + 32, 4), 1)

        title = wide_title_bitmap()
        for buffer in (0, BUFFER_STRIDE):
            for plane in range(6):
                actual = bytes(arm.read(RAM + buffer + 16 * plane + row, 1)
                               for row in range(16))
                self.assertEqual(actual, title[plane * 16:(plane + 1) * 16])
        self.assertEqual(result.report['audio_buffer_bytes'], 512)
        self.assertEqual(result.report['player_scope_points'], 96)

        self.assertGreaterEqual(len(captured), point_count)
        for (old_index, old_position), (index, position) in zip(captured, captured[1:]):
            if index == 0:
                continue
            self.assertEqual(index, old_index + 1)
            self.assertEqual((position - old_position) % (result.frames * 262), 2)
