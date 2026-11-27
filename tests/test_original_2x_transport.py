import struct
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from modmagic.original_2x_transport import DEFAULT_SLICE_TICKS, transport_image, with_slice_ticks


class OriginalTransportTests(unittest.TestCase):
    def test_double_rate_transformed_trace_can_branch_past_the_sample_decoder(self):
        from build_demo import Thumb
        from modmagic.arm_player import Player
        from modmagic.mixer_fast import STATE
        player=Player(33)
        player.trace=True
        player.trace_transforms=True
        code=Thumb()
        player.voices(code,half_phase=STATE+4,checkpoint='check_time')
        code.label('check_time')
        code.emit(0x4770)
        self.assertTrue(code.build())

    def test_song_install_cannot_replace_firmware_and_vectors(self):
        transport = transport_image({})
        boot = bytes(transport.rom)
        self.assertEqual(len(boot), 32768)
        self.assertEqual(struct.unpack_from('<III', boot, 0x17f4),
                         (0x40001fdc, 0x1801, 0xf400f400))
        tiny_song = bytes.fromhex('0120704700207047')
        for origin in (0, 0xc00, 0x17f4, 0x1800, 0x7ffc):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                transport.install_music(origin, tiny_song, 0, 4)
        transport.install_music(0x1808, tiny_song, 0, 4)
        self.assertEqual(transport.rom[0x1808:0x1810], tiny_song)
        self.assertEqual(struct.unpack_from('<II', transport.rom, transport._open_vector),
                         (0x1809, 0x180d))
        self.assertEqual(bytes(transport_image({}).rom), boot)

    def test_scope_changes_only_fixed_tables(self):
        classic = transport_image({'scope_gain': 4})
        quiet = transport_image({'scope_gain': 1})
        changed = [i for i,(a,b) in enumerate(zip(classic.rom,quiet.rom)) if a!=b]
        self.assertTrue(changed)
        self.assertLessEqual(changed[-1]-changed[0], 31)
        self.assertLess(changed[-1], 0xc00)
        self.assertEqual(quiet.free_ranges, classic.free_ranges)

    def test_adjusting_deadline_preserves_music_and_rejects_other_firmware(self):
        boot = bytes(transport_image({}).rom)
        changed = with_slice_ticks(boot, 1504)
        self.assertNotEqual(changed, boot)
        self.assertEqual(with_slice_ticks(changed, DEFAULT_SLICE_TICKS), boot)
        for ticks in (0, 1505, 100000):
            with self.assertRaises(ValueError):
                with_slice_ticks(boot, ticks)
        with self.assertRaises(ValueError):
            with_slice_ticks(bytes(32768), 1504)

    @unittest.skipUnless(sys.platform == 'win32' and struct.calcsize('P') == 8, 'Windows Stella core')
    def test_headless_preflight_measures_writes_and_resets_between_images(self):
        from modmagic.stella_original import _verify_pass, verify
        transport = transport_image({})
        # open succeeds; block fills r1 output bytes at r0 with level 16.
        song = struct.pack('<8H',0x2001,0x4770,0x2210,0x7002,0x3001,0x3901,0xd1fb,0x4770)
        transport.install_music(0x1808,song,0,4)
        with TemporaryDirectory() as directory:
            rom = Path(directory)/'SINGLE.CU'
            rom.write_bytes(transport.rom)
            first = verify(rom,16)
            rom = rom.rename(rom.with_suffix('.BIN'))
            second = verify(rom,16)
            raster = _verify_pass(rom, 16, progress=None, headless=False)
        self.assertTrue(first['passed'], first)
        self.assertEqual(first['image_extension'], '.cu')
        self.assertEqual({**first,'image_extension':'.bin'},second)
        self.assertEqual(second, raster)
        self.assertEqual(first['register_writes'], [80*524]*2)
