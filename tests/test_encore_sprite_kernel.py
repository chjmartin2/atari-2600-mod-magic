"""Verify the 2x Encore's two sprite fields against 6507 and TIA deadlines."""
import struct
import unittest
from pathlib import Path

from modmagic.encore_arm.kernel import riot_driver, riot_kernel


class EncoreSpriteTiming(unittest.TestCase):
    def run_path(self, address, graphics):
        code = riot_kernel(sprite_scope=True)
        streams = {0: iter([48]), 4: iter([16]), 12: iter(graphics),
                   13: iter([5, 6, 8, 9])}
        # The ordinary first pair retires at cycles 7/10. Its RAM JMP and
        # the ROM FASTJUMP together consume the next six cycles.
        clock, accumulator, x, y = 16, 9, 8, 255
        writes = []
        while address != 0x80:
            offset = address - 0xF400
            op, arg = code[offset:offset + 2]
            address += 2
            if op in (0xA9, 0xA2, 0xA0):
                value = next(streams[arg]) if op != 0xA0 and arg in streams else arg
                if op == 0xA9:
                    accumulator = value
                elif op == 0xA2:
                    x = value
                else:
                    y = value
                clock += 2
            elif op in (0x85, 0x86, 0x84, 0x8D, 0x8E):
                absolute = op in (0x8D, 0x8E)
                address += absolute
                clock += 3 + absolute
                value = y if op == 0x84 else x if op in (0x86, 0x8E) else accumulator
                writes.append((clock, arg, value))
                if arg == 2:
                    clock = (clock // 76 + 1) * 76
            elif op in (0xAA, 0xA8, 0xEA):
                address -= 1
                if op == 0xAA:
                    x = accumulator
                if op == 0xA8:
                    y = accumulator
                clock += 2
            elif op == 0x24:
                clock += 3
            elif op == 0x4C:
                address = struct.unpack_from('<H', code, offset + 1)[0]
                clock += 3
            else:
                self.fail(f"Unknown opcode {op:#x} at {address - 2:#x}")
        self.assertEqual(clock + 4, 76 + 32)  # Next STY CALLFN from RIOT.
        self.assertEqual([(c, r, v) for c, r, v in writes if r in (25, 26)],
                         [(45, 25, 5), (48, 26, 6), (83, 25, 8), (86, 26, 9)])
        return writes

    def test_all_96_pixels_and_both_audio_samples(self):
        for field, address in enumerate((0xF680, 0xF600)):
            writes = self.run_path(address, range(1, 7))
            for group in range(6):
                player = 27 + group % 2
                for bit in range(8):
                    color_clock = 68 + 32 + 8 * field + 16 * group + bit
                    visible = [value for cycle, reg, value in writes
                               if reg == player and 3 * cycle + 1 <= color_clock]
                    self.assertEqual(visible[-1], 1 + group, (field, group, bit))
            for player in (27, 28):
                self.assertEqual([v for c, r, v in writes if r == player][-1], 0)

    def test_position_and_factory_ldx_fast_fetch(self):
        driver = (Path(__file__).resolve().parents[1] / "cdfjplus-driver.bin").read_bytes()
        patched = riot_driver(driver, sprite_scope=True)
        self.assertEqual(struct.unpack_from("<I", patched, 0x34C)[0], 0x135200A2)
        for field, movement in enumerate(([0x10, 0], [0x90, 0x80])):
            writes = self.run_path(0xF640, movement)
            self.assertEqual([(c, r) for c, r, v in writes if r in (16, 17, 42)],
                             [(32, 16), (37, 17), (79, 42)])
            for player in range(2):
                reset = next(c for c, r, v in writes if r == 16 + player)
                motion = next(v >> 4 for c, r, v in writes if r == 32 + player)
                x = 3 * reset - 63 - (motion if motion < 8 else motion - 16)
                self.assertEqual(x, 32 + 8 * field + 16 * player)

    def test_compact_title_playfield_and_audio(self):
        writes = self.run_path(0xF6C0, range(1, 7))
        field = [(c, r, v) for c, r, v in writes if 13 <= r <= 15]
        self.assertEqual(field, [(21, 13, 1), (26, 14, 2), (31, 15, 3),
                                 (42, 13, 4), (53, 14, 5), (58, 15, 6),
                                 (67, 13, 0), (70, 14, 0), (79, 15, 0)])
        # PF0, PF1 and PF2 cover respectively four, eight and eight
        # playfield cells in each half. Include the TIA's two-clock delay.
        for x in range(160):
            local = x % 80
            third = 0 if local < 16 else (1 if local < 48 else 2)
            values = [v for c, r, v in field if r == 13 + third and 3*c + 2 <= x + 68]
            self.assertEqual(values[-1], 1 + third + 3*(x // 80), x)
