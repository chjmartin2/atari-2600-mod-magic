"""Audio and picture checks for the asymmetric, paired-sample display."""
import unittest

from build_demo import INCREMENTS, POINTERS
from modmagic.convert import SampleSettings, Settings, convert, render_result
from modmagic.kernel_wide import ROWS, callback_limits, verify_timing
from modmagic.mixer_fast import BUFFER_STRIDE, RAM, STATE, WIDE_TITLE_START, scope_layout, wide_title_bitmap
from validation.verify_fast import TrackedArm
import test_fast_audio


class WideDisplayTests(unittest.TestCase):
    def test_dac_and_playfield_schedule_at_modeled_deadlines(self):
        calls = tuple(limit for limit in callback_limits() if limit)
        for variable in (False, True):
            def latency(_, call):
                if not call:
                    return 36
                limit = calls[(call - 1) % len(calls)]
                return (17 * call) % (limit + 1) if variable else limit
            info = verify_timing(latency)
            self.assertEqual((info['audio_writes'],info['callback_count']), (262,166))

    def test_title_and_scopes_have_two_playfield_columns_of_margin(self):
        def column(offset, mask):
            plane = offset // ROWS
            half, register = divmod(plane, 3)
            bit = mask.bit_length() - 1
            x = bit - 4 if register == 0 else 11 - bit if register == 1 else bit + 12
            return half * 20 + x

        for offset, mask, *_ in scope_layout(wide=True):
            self.assertIn(column(offset, mask), range(2,38))
        title = wide_title_bitmap()
        for plane in range(6):
            for row in range(16):
                value = title[plane * 16 + row]
                for bit in range(8):
                    if value & (1 << bit):
                        self.assertIn(column(plane * ROWS,1 << bit), range(2,38))

    def test_distinct_scopes_share_no_picture_columns_and_audio_keeps_its_order(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod = fixture.make_module()
        result = convert(mod, fixture.timeline(), Settings(display_mode='wide-scopes', output_dither=True),
                         [SampleSettings(bits=8) for _ in mod.samples])
        reference = render_result(result)
        self.assertFalse(result.report['spectrum'])
        self.assertEqual(result.report['active_picture_rows'], ROWS)
        arm = TrackedArm(result.rom, result.report['arm_bytes'])
        arm.ram[:] = b'\xa5' * len(arm.ram)
        arm.run()
        limits = callback_limits()

        def fetch(stream):
            pointer = arm.read(POINTERS + stream*4,4)
            increment = arm.read(INCREMENTS + stream*4,4)
            value = arm.read(RAM + (pointer >> 16),1)
            arm.write(POINTERS + stream*4, pointer + (increment << 8),4)
            return value

        for index, expected in enumerate([0, *reference]):
            line = index % 262
            self.assertEqual((fetch(6) - 8) * 3500, expected, index)
            if 40<=line<232 and line%2==0:
                front = BUFFER_STRIDE - arm.read(STATE+8,4)
                row = (line-40)//2
                for stream in range(6):
                    self.assertEqual(fetch(stream),arm.read(RAM + front + stream*ROWS + row,1))
            if limits[line]:
                arm.run()

        header = wide_title_bitmap()
        front = BUFFER_STRIDE - arm.read(STATE+8,4)
        for buffer in (0, BUFFER_STRIDE):
            for plane in range(6):
                strip = bytes(arm.read(RAM+buffer+plane*ROWS+WIDE_TITLE_START+row,1) for row in range(16))
                self.assertEqual(strip, header[16*plane:16*(plane+1)])

        channel_pixels = []
        for voice in range(5):
            pixels = [(offset,mask,center,radius)
                      for offset,mask,channel,center,_,radius,_ in scope_layout(wide=True)
                      if channel==voice]
            self.assertEqual(len(pixels),36 if voice==0 else 7)
            if voice:
                channel_pixels.extend((offset,mask) for offset,mask,_,_ in pixels)
            self.assertTrue(all(any(arm.read(RAM+front+offset+row,1)&mask
                                    for row in range(center-radius,center+radius+1))
                                for offset,mask,center,radius in pixels))
        self.assertEqual(len(set(channel_pixels)),28)
