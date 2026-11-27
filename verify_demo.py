"""Execute the emitted Thumb mixer and model the 6507/TIA scanline schedule.

This is a focused instruction-level test, not a CDFJ bus emulator.
"""
from pathlib import Path
import struct
import sys
import wave
from build_demo import RAM, STATE, AUDIO, SCORE, SAMPLE_RATE, arrangement, song_data, wave_data, scope_layout
from modmagic.audio import LEGACY_SCANLINE_RATE

class Arm:
    def __init__(self, rom):
        self.rom = rom
        self.ram = bytearray(8192)

    def read(self, addr, count):
        data = self.ram[addr - 0x40000000:addr - 0x40000000 + count] if addr >= 0x40000000 else self.rom[addr:addr + count]
        assert len(data) == count, hex(addr)
        return int.from_bytes(data, "little")

    def write(self, addr, value, count):
        offset = addr - 0x40000000
        assert 0 <= offset <= len(self.ram) - count, hex(addr)
        self.ram[offset:offset + count] = (value % (1 << (8 * count))).to_bytes(count, "little")

    def run(self):
        r = [0] * 16
        r[13]=0x40001fdc; r[14]=0xfffffffc
        pc = 0x1800
        z = n = carry = False
        def flags(x):
            nonlocal z, n
            z = (x & 0xffffffff) == 0
            n = bool(x & 0x80000000)
        # Fast-mode initialization copies display/palette data once. Keep a
        # finite runaway guard without confusing its startup work with the
        # much shorter steady-state callbacks measured by the validators.
        for instructions in range(1, 10000):
            op = self.read(pc, 2)
            pc += 2
            hi, d, s, t = op & 0xf800, op & 7, (op >> 3) & 7, (op >> 6) & 7
            if op & 0xff87 == 0x4700:
                target=r[(op>>3)&15]
                if target==0xfffffffc:return instructions
                assert target&1,('Unsupported ARM-state branch',hex(target))
                pc=target&~1
                continue
            if op & 0xfe00 in (0xb400,0xbc00):
                registers=[i for i in range(8) if op&(1<<i)]
                popping=bool(op&0x0800)
                if op&0x100:registers.append(15 if popping else 14)
                if not popping:
                    r[13]-=4*len(registers)
                    for i,reg in enumerate(registers):self.write(r[13]+4*i,r[reg],4)
                else:
                    for i,reg in enumerate(registers):r[reg]=self.read(r[13]+4*i,4)
                    r[13]+=4*len(registers)
                    if 15 in registers:
                        assert r[15]!=0xfffffffc,'ARM7 return to driver requires BX, not POP PC'
                        pc=r[15]&~1
                continue
            if op & 0xf800==0xf000:
                second=self.read(pc,2);assert second&0xf800==0xf800
                pc+=2;delta=((op&0x7ff)<<11)|(second&0x7ff)
                if delta&(1<<21):delta-=1<<22
                r[14]=pc|1;pc+=2*delta
                continue
            if hi == 0x4800:
                r[(op >> 8) & 7] = self.read(((pc + 2) & ~3) + 4 * (op & 255), 4)
            elif hi == 0xa000:
                r[(op >> 8) & 7] = ((pc + 2) & ~3) + 4 * (op & 255)
            elif op & 0xfe00 == 0x5a00:
                r[d] = self.read(r[s] + r[t], 2)
            elif op & 0xffc0 == 0x4600:
                r[d] = r[s]
            elif hi == 0x8800:
                r[d] = self.read(r[s] + 2 * ((op >> 6) & 31), 2)
            elif op & 0xffc0 in (0x4080, 0x40c0, 0x4100):
                kind = op & 0xffc0
                value, count = r[d] & 0xffffffff, r[s] & 255
                if kind == 0x4100 and value & 0x80000000:
                    value -= 1 << 32
                r[d] = ((value << count) if kind == 0x4080 else (value >> count)) & 0xffffffff
                flags(r[d])
            elif hi in (0x6800, 0x6000, 0x7800, 0x7000):
                size = 1 if hi & 0x1000 else 4
                addr = r[s] + size * ((op >> 6) & 31)
                if hi & 0x0800:
                    r[d] = self.read(addr, size)
                else:
                    self.write(addr, r[d], size)
            elif op & 0xfe00 == 0x5600:
                value = self.read(r[s] + r[t], 1)
                r[d] = value - 256 if value >= 128 else value
            elif hi in (0, 0x800, 0x1000):
                value, count = r[s] & 0xffffffff, (op >> 6) & 31
                if hi == 0x1000 and value & 0x80000000:
                    value -= 1 << 32
                r[d] = ((value << count) if hi == 0 else (value >> count)) & 0xffffffff
                flags(r[d])
            elif op & 0xfe00 in (0x1800, 0x1a00):
                r[d] = (r[s] + (r[t] if op & 0x200 == 0 else -r[t])) & 0xffffffff
                flags(r[d])
            elif hi in (0x2000, 0x2800, 0x3000, 0x3800):
                dest, value = (op >> 8) & 7, op & 255
                previous = r[dest]
                out = {0x2000: value, 0x2800: previous - value, 0x3000: previous + value, 0x3800: previous - value}[hi]
                if hi != 0x2800:
                    r[dest] = out & 0xffffffff
                else:
                    carry = previous >= value
                flags(out)
            elif op & 0xffc0 in (0x4000, 0x4300, 0x4340, 0x4040, 0x4280):
                kind = op & 0xffc0
                out = {0x4000: r[d] & r[s], 0x4300: r[d] | r[s], 0x4340: r[d] * r[s],
                       0x4040: r[d] ^ r[s], 0x4280: r[d] - r[s]}[kind]
                if kind != 0x4280:
                    r[d] = out & 0xffffffff
                else:
                    carry = r[d] >= r[s]
                flags(out)
            elif hi == 0xe000 or op & 0xf000 == 0xd000:
                bits = 11 if hi == 0xe000 else 8
                cond = (op >> 8) & 15
                take = hi == 0xe000 or {0:z, 1:not z, 2:carry, 3:not carry, 10:not n, 11:n}[cond]
                if take:
                    displacement = op & ((1 << bits) - 1)
                    if displacement & (1 << (bits - 1)):
                        displacement -= 1 << bits
                    pc += 2 + displacement * 2
            else:
                raise ValueError((hex(pc - 2), hex(op)))
        raise AssertionError("Mixer failed to return")

def reference(rom, frames):
    """Independent reference mixer for comparison against the Thumb machine code."""
    phase = [0] * 4
    increment = [0] * 4
    gain = [0] * 4
    score = struct.unpack_from("<384I", rom, SCORE)
    waves = struct.unpack("<128b", wave_data())
    for frame in range(frames):
        row = frame % 768 // 8
        for i, initial in enumerate((38, 25, 16, 22)):
            step = score[4 * row + i]
            if frame % 8 == 0 and step:
                phase[i], increment[i], gain[i] = 0, step, initial
            gain[i] = max(0, gain[i] - 1)
        mix = []
        for _ in range(131):
            for i in range(4):
                phase[i] = (phase[i] + increment[i]) & 0xffffffff
            contributions = [waves[32 * i + (phase[i] >> 27)] * gain[i] for i in range(4)]
            mix.append((sum(contributions), contributions))
        yield mix

def verify_arm(rom, output):
    arm = Arm(rom)
    arm.run()
    from build_demo import TITLE_ROWS, DISPLAY_ROWS, title_bitmap
    header = title_bitmap()
    result = bytearray()
    layout = scope_layout()
    frame_images = []
    max_visible = 0
    max_instructions = 0
    for frame, samples in enumerate(reference(rom, 769)):
        expected_scope = bytearray(6 * DISPLAY_ROWS)
        for stream in range(6):
            expected_scope[stream*DISPLAY_ROWS:stream*DISPLAY_ROWS+TITLE_ROWS] = header[stream*TITLE_ROWS:(stream+1)*TITLE_ROWS]
        previous = [0] * 5
        for index, (value, contributions) in enumerate(samples):
            count = arm.run()
            max_instructions = max(max_instructions, count)
            if 36 <= index < 100:
                max_visible = max(max_visible, count)
            actual = arm.read(AUDIO, 1)
            expected = max(0, min(15, (value >> 10) + 8))
            assert expected == actual, (frame, index, expected, actual)
            if frame < 768:
                result.append(actual)
            if 24 <= index < 128:
                offset, mask, voice, center, shift, radius, first = layout[index - 24]
                amplitude = value if voice == 0 else contributions[voice - 1]
                target = max(center - radius, min(center + radius, center - (amplitude >> shift)))
                old = target if first else previous[voice]
                y = max(old - 3, min(old + 3, target))
                for row in range(min(y, old), max(y, old) + 1):
                    expected_scope[offset + row] |= mask
                previous[voice] = y
        pointer = arm.read(0x40000098, 4) >> 16
        actual_scope = bytes(arm.read(RAM + pointer + i, 1) for i in range(6 * DISPLAY_ROWS))
        assert actual_scope == expected_scope, (frame, next(i for i in range(6 * DISPLAY_ROWS) if actual_scope[i] != expected_scope[i]))
        if 280 <= frame < 340:
            frame_images.append((frame, actual_scope))
    print(f"Thumb verified: 769 frames of exact samples and five-scope pixels; peak {max_instructions} instructions, visible {max_visible}")
    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, round(SAMPLE_RATE), 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<" + "h" * len(result), *((sample - 8) * 3500 for sample in result)))
    return frame_images

def verify_kernel(rom, latency):
    """Exercise playfield timing for one callback delay.

    latency is the modeled delay after STA CALLFN, including ARM execution and
    the driver's return handshake. It must be measured in Stella/on hardware.
    """
    code = rom[0xC00:]
    pc, x, y, accumulator, clock = 0, 0, 0, 0, 0
    zero, negative = False, False
    memory = bytearray(256)
    events = []
    timer_deadline = None
    while clock < 76 * 600:
        address = pc
        op = code[pc]
        pc += 1
        if op in (0x78, 0xd8, 0x9a, 0xea):
            clock += 2
        elif op in (0xa9, 0xa2, 0xa0, 0xa5, 0xa6):
            value = code[pc] if op in (0xa9, 0xa2, 0xa0) else memory[code[pc]]
            if op in (0xa2, 0xa6):
                x = value
            elif op == 0xa0:
                y = value
            else:
                accumulator = value
            zero, negative = value == 0, bool(value & 128)
            pc += 1
            clock += 2 if op in (0xa9, 0xa2, 0xa0) else 3
        elif op == 0xb1:
            pointer = code[pc]
            pc += 1
            addr = memory[pointer] + (memory[pointer + 1] << 8) + y
            accumulator = rom[addr - 0xf000 + 0x800]
            zero, negative = accumulator == 0, bool(accumulator & 128)
            clock += 5
        elif op == 0xe6:
            pointer = code[pc]
            pc += 1
            memory[pointer] = (memory[pointer] + 1) & 255
            zero, negative = memory[pointer] == 0, bool(memory[pointer] & 128)
            clock += 5
        elif op == 0xc0:
            value = code[pc]
            pc += 1
            zero, negative = y == value, bool((y - value) & 128)
            clock += 2
        elif op in (0x4a, 0x29, 0x09):
            if op == 0x4a:
                accumulator >>= 1
            else:
                value = code[pc]
                pc += 1
                accumulator = accumulator & value if op == 0x29 else accumulator | value
            zero, negative = accumulator == 0, bool(accumulator & 128)
            clock += 2
        elif op in (0xca, 0x88):
            if op == 0xca:
                x = (x - 1) & 255
                value = x
            else:
                y = (y - 1) & 255
                value = y
            zero, negative = value == 0, bool(value & 128)
            clock += 2
        elif op in (0xd0, 0x10):
            delta = struct.unpack_from("b", code, pc)[0]
            pc += 1
            clock += 2
            if (not zero if op == 0xd0 else not negative):
                dest = pc + delta
                clock += 1 + ((pc >> 8) != (dest >> 8))
                pc = dest
        elif op == 0x4c:
            pc = struct.unpack_from("<H", code, pc)[0] - 0xf400
            clock += 3
        elif op == 0x2c:
            reg = struct.unpack_from("<H", code, pc)[0]
            pc += 2
            clock += 4
            assert reg == 0x285 and timer_deadline is not None
            negative = clock >= timer_deadline
            zero = not (accumulator & (128 if negative else 0))
        elif op in (0x85, 0x86, 0x95, 0x8d, 0x8e):
            absolute = op in (0x8d, 0x8e)
            reg = code[pc] if not absolute else struct.unpack_from("<H", code, pc)[0]
            pc += 2 if absolute else 1
            clock += {0x85:3, 0x86:3, 0x95:4, 0x8d:4, 0x8e:4}[op]
            if op != 0x95:
                value = x if op in (0x86, 0x8e) else accumulator
                if reg >= 0x80 and reg < 0x100:
                    memory[reg] = value
                events.append((clock, reg, value))
                if reg == 2:
                    clock = (clock // 76 + 1) * 76
                elif reg == 0x1ff3:
                    clock += latency
                elif reg == 0x294:
                    timer_deadline = clock + value + 1
        else:
            raise ValueError((hex(address), hex(op)))
    audio = [cycle for cycle, reg, _ in events if reg == 0x19][1:]
    assert set(b - a for a, b in zip(audio, audio[1:])) == {152}
    start = [cycle for cycle, reg, value in events if reg == 0 and value == 2]
    end = [cycle for cycle, reg, value in events if reg == 0 and value == 0]
    assert start[1] // 76 - start[0] // 76 == 262
    assert end[0] // 76 - start[0] // 76 == 3
    assert end[0] - start[0] == 3 * 76, 'VSYNC must last three complete scanlines'
    first, second = start[0] // 76, start[1] // 76
    for line in range(first + 42, first + 202):
        phases = [cycle % 76 for cycle, reg, _ in events if cycle // 76 == line and reg in (13, 14, 15)]
        if (line - first) % 2 == 0:
            assert phases == [10, 15, 20, 35, 42, 51, 66, 71], phases
            # Late stores preload the next row, after the current right half.
            assert phases[6] >= 55 and phases[7] >= 66
            phases = phases[:6]
        else:
            assert len(phases) == 4 and phases[0] == 11, phases
            # PF0/PF1 were preloaded on the preceding scanline.
            phases = [0, 0] + phases
        # Asymmetric playfield writes must preserve the preceding half.
        assert phases[0] <= 22 and phases[1] <= 28 and phases[2] <= 38
        assert 28 <= phases[3] <= 49 and 39 <= phases[4] <= 54 and 50 <= phases[5] <= 65
        assert len([1 for cycle, reg, _ in events if cycle // 76 == line and reg == 8]) == 1
    assert sum(1 for cycle, reg, _ in events if first <= cycle // 76 < second and reg == 0x1ff3) == 131
    print(f"Kernel model at callback delay {latency}: 262 lines, 131 uniform audio writes, 32 title rows and 128 consecutive scope rows")

if __name__ == "__main__":
    image = Path(sys.argv[1]).read_bytes()
    score = image[SCORE:SCORE + len(song_data())]
    assert len(image) == 32768 and score in (song_data(), song_data(LEGACY_SCANLINE_RATE / 2))
    frames = verify_arm(image, Path(sys.argv[2]))
    for delay in range(20):
        verify_kernel(image, delay)
    # Optional visual QA output requires Pillow.
    if len(sys.argv) > 3:
        from PIL import Image
        from build_demo import palette_data, DISPLAY_ROWS
        palette = palette_data()
        pictures = []
        import colorsys
        for number, bitmap in frames:
            picture = Image.new("RGB", (160, 192), (0, 0, 0))
            pixels = picture.load()
            for x in range(40):
                half, col = divmod(x, 20)
                register, bit = (0, col + 4) if col < 4 else ((1, 11 - col) if col < 12 else (2, col - 12))
                for row in range(DISPLAY_ROWS):
                    if bitmap[(half * 3 + register) * DISPLAY_ROWS + row] & (1 << bit):
                        color = palette[((number + 1) // 16 % 4) * 256 + 160 - row]
                        rgb = tuple(round(v * 255) for v in colorsys.hsv_to_rgb((color >> 4) / 16, .8, .7 + (color & 15) / 50))
                        for subpixel in range(4):
                            pixels[4 * x + subpixel, row + 2] = rgb
            pictures.append(picture.resize((640, 768), Image.Resampling.NEAREST))
        pictures[0].save(sys.argv[3], save_all=True, append_images=pictures[1:], duration=17, loop=0)
