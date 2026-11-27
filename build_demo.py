"""Build the 32 KiB Carol of the Bells cartridge with Python 3.

The ARM Thumb and 6507 emitters below assemble only the instructions used by
the demo. The upstream 48-pin CDFJ+ driver is supplied as a separate input.
"""
import hashlib
import math
from pathlib import Path
import struct
import sys
from modmagic.audio import sample_rate

ROOT = Path(__file__).resolve().parent
DRIVER_HASH = "9d1cf0fb16ed7ac7633c71a436066b2470a0bdb9b54323588793c2b1d2a95d0c"
ARM_ORIGIN = 0x1800
RAM = 0x40000800
STATE = RAM + 0x900
AUDIO = RAM + 0x800
POINTERS, INCREMENTS = 0x40000098, 0x40000124
SCORE, WAVES, MASKS = 0x2800, 0x3000, 0x3080
COLORS = 0x1000
TITLE_ROM, TITLE_ROWS, DISPLAY_ROWS = 0x3800, 32, 160
SAMPLE_RATE = sample_rate(7867)  # one sample every two scanlines
assert 7800 < SAMPLE_RATE < 7900

def words(values):
    return struct.pack("<" + "I" * len(values), *values)

def arrangement():
    """Original instrumental demo arrangement of the Shchedryk motif in E minor."""
    measures = []
    bass = [40, 40, 36, 38, 40, 43, 36, 35, 40, 38, 36, 35, 40, 36, 35, 40]
    harmony = [55, 59, 55, 57, 55, 59, 60, 59, 64, 62, 60, 59, 64, 60, 63, 64]
    bells = [
        (0, 0), (0, 0), (0, 0), (0, 0),
        (71, 67), (74, 71), (72, 67), (71, 66),
        (76, 74), (74, 71), (72, 69), (71, 66),
        (79, 76), (76, 72), (75, 71), (76, 71),
    ]
    for bar, root in enumerate(bass):
        high, answer = bells[bar]
        measures.extend([
            (67, root if bar >= 2 else 0, harmony[bar] if bar >= 4 else 0, high),
            (0, 0, 0, 0),
            (66, 0, 0, 0),
            (67, 0, harmony[bar] + 7 if bar >= 8 else 0, answer),
            (64, root + 12 if bar >= 6 else 0, 0, 0),
            (0, 0, 0, 0),
        ])
    # 96 eighth notes, eight frames each, approximately 12.8 seconds per loop.
    assert len(measures) == 96
    return measures

def song_data(rate=SAMPLE_RATE):
    def phase_step(note):
        return round(2**32 * 440 * 2**((note - 69) / 12) / rate) if note else 0
    return b"".join(words([phase_step(note) for note in row]) for row in arrangement())

def wave_data():
    waves = bytearray()
    for harmonics in ((79, 0, 24, 0, 9), (100, 20), (75, 38, 12), (75, 0, 34, 0, 11)):
        for i in range(32):
            x = 2 * math.pi * i / 32
            waves.append(round(sum(a * math.sin((n + 1) * x) for n, a in enumerate(harmonics))) & 255)
    return bytes(waves)

def scope_layout(gain=1, channel_scopes=True, master_scope=True):
    # Capture the master and each weighted voice directly from the running mix.
    # Each entry encodes the playfield column and the trace's vertical bounds.
    # Gain changes only the display scaling; audio mixing and slew limits stay put.
    if gain not in (1, 2, 4, 8):
        raise ValueError('Scope gain must be 1, 2, 4 or 8.')
    gain_shift = {1: 0, 2: 1, 4: 2, 8: 3}[gain]
    entries = []
    for voice, x_start, width, center, shift, radius in (
        (0, 0, 40, 64, 9, 23),
        (1, 2, 16, 16, 8, 15),
        (2, 22, 16, 16, 8, 15),
        (3, 2, 16, 112, 8, 15),
        (4, 22, 16, 112, 8, 15),
    ):
        if not (master_scope if voice == 0 else channel_scopes):
            continue
        for column in range(width):
            half, x = divmod(x_start + column, 20)
            if x < 4:
                register, bit = 0, x + 4
            elif x < 12:
                register, bit = 1, 11 - x
            else:
                register, bit = 2, x - 12
            entries.append((160 * (half * 3 + register) + TITLE_ROWS, 1 << bit,
                            voice, center, shift - gain_shift, radius, column == 0))
    return entries

def scope_masks(gain=1, channel_scopes=True, master_scope=True):
    return b"".join(struct.pack("<H6B", *entry) for entry in scope_layout(gain, channel_scopes, master_scope))

def title_bitmap(*, compact=False, narrow_spaces=False):
    """Rasterize the title into three or six 32-row playfield streams."""
    font = {
        " ": ("000",) * 5,
        "A": ("010", "101", "111", "101", "101"),
        "T": ("111", "010", "010", "010", "010"),
        "R": ("110", "101", "110", "101", "101"),
        "I": ("111", "010", "010", "010", "111"),
        "2": ("110", "001", "010", "100", "111"),
        "6": ("011", "100", "111", "101", "111"),
        "0": ("111", "101", "101", "101", "111"),
        "M": ("101", "111", "111", "101", "101"),
        "O": ("111", "101", "101", "101", "111"),
        "D": ("110", "101", "101", "101", "110"),
        "G": ("111", "100", "101", "101", "111"),
        "C": ("111", "100", "100", "100", "111"),
    }
    width = 20 if compact else 40
    repeat_rows = 1 if compact else 2
    lines = (("ATARI", 2), ("2600", 9), ("MOD", 16), ("MAGIC", 23)) if compact else (
        ("ATARI 2600", 4), ("MOD MAGIC", 16))
    bitmap = bytearray((width // 20) * 3 * TITLE_ROWS)
    for text, top in lines:
        advances = [2 if narrow_spaces and character == " " else 4 for character in text]
        # Remove the ordinary gap before a narrow word space as well.
        if narrow_spaces:
            for index in range(len(text) - 1):
                if text[index + 1] == " ":
                    advances[index] -= 2
        left = (width - (sum(advances) - 1)) // 2
        positions = []
        for advance in advances:
            positions.append(left)
            left += advance
        for index, character in enumerate(text):
            for glyph_y, row in enumerate(font[character]):
                for glyph_x, pixel in enumerate(row):
                    if pixel == "0":
                        continue
                    x = positions[index] + glyph_x
                    half, column = divmod(x, 20)
                    if column < 4:
                        register, bit = 0, column + 4
                    elif column < 12:
                        register, bit = 1, 11 - column
                    else:
                        register, bit = 2, column - 12
                    for repeat in range(repeat_rows):
                        y = top + glyph_y * repeat_rows + repeat
                        bitmap[(3 * half + register) * TITLE_ROWS + y] |= 1 << bit
    return bytes(bitmap)

def palette_data():
    # Four cyclic palettes. Every physical scanline has its own hue/luminance.
    hues = (0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0,
            0xC0, 0xD0, 0xE0, 0xF0, 0x20, 0x30)
    data = bytearray()
    for phase in range(4):
        page = bytearray(256)
        for y in range(256):
            hue = hues[(y // 5 + phase * 3) % len(hues)]
            page[127 - y] = hue | (10 + 2 * ((y // 2) % 3))
        data.extend(page)
    return bytes(data)

class Thumb:
    def __init__(self):
        self.ops = []
        self.labels = {}
        self.branches = []
        self.pool = []

    def emit(self, op):
        self.ops.append(op)

    def label(self, name):
        self.labels[name] = len(self.ops)

    def branch(self, name, condition=None):
        self.branches.append((len(self.ops), name, condition))
        self.emit(0)

    def call(self, name):
        self.branches.append((len(self.ops),name,'call'))
        self.emit(0);self.emit(0)

    def literal(self, reg, value):
        self.pool.append((len(self.ops), reg, value))
        self.emit(0)

    def imm(self, op, reg, value):
        assert 0 <= value < 256
        self.emit(op | reg << 8 | value)

    def mem(self, op, dest, base, offset=0):
        assert 0 <= offset < 32
        self.emit(op | offset << 6 | base << 3 | dest)

    def rr(self, op, dest, left, right):
        self.emit(op | right << 6 | left << 3 | dest)

    def shift(self, op, dest, source, count):
        self.emit(op | count << 6 | source << 3 | dest)

    def alu(self, op, dest, source):
        self.emit(op | source << 3 | dest)

    def flush_pool(self):
        """Place a branch-protected literal island within Thumb's 1 KiB reach."""
        if not self.pool: return
        after=f'literal_island_{len(self.ops)}'
        self.branch(after)
        if len(self.ops)%2: self.emit(0x46C0)
        base=len(self.ops)*2
        for n,(pos,reg,value) in enumerate(self.pool):
            delta=(base+4*n-((pos*2+4)&~3))//4
            assert 0<=delta<=255
            self.ops[pos]=0x4800|reg<<8|delta
            self.emit(value&65535); self.emit((value>>16)&65535)
        self.pool=[]
        self.label(after)

    def build(self):
        for pos, name, cond in self.branches:
            delta = self.labels[name] - pos - 2
            if cond=='call':
                assert -(1<<21)<=delta<(1<<21)
                self.ops[pos]=0xf000|((delta>>11)&0x7ff)
                self.ops[pos+1]=0xf800|(delta&0x7ff)
                continue
            bits = 11 if cond is None else 8
            assert -(1 << (bits - 1)) <= delta < (1 << (bits - 1)), (name, delta, bits)
            self.ops[pos] = (0xE000 if cond is None else 0xD000 | cond << 8) | (delta & ((1 << bits) - 1))
        if len(self.ops) % 2:
            self.emit(0x46C0)
        base = len(self.ops) * 2
        for n, (pos, reg, _) in enumerate(self.pool):
            delta = (base + 4 * n - ((pos * 2 + 4) & ~3)) // 4
            assert 0 <= delta <= 255
            self.ops[pos] = 0x4800 | reg << 8 | delta
        return struct.pack("<" + "H" * len(self.ops), *self.ops) + words([v for _, _, v in self.pool])

def mixer(tracker=None, channel_scopes=True, master_scope=True):
    t = Thumb()
    e, label, b, lit = t.emit, t.label, t.branch, t.literal
    mov = lambda r, n: t.imm(0x2000, r, n)
    cmp = lambda r, n: t.imm(0x2800, r, n)
    add = lambda r, n: t.imm(0x3000, r, n)
    sub = lambda r, n: t.imm(0x3800, r, n)
    ldr = lambda d, r, n=0: t.mem(0x6800, d, r, n)
    strw = lambda d, r, n=0: t.mem(0x6000, d, r, n)
    strb = lambda d, r: t.mem(0x7000, d, r)
    ldrb = lambda d, r, n=0: t.mem(0x7800, d, r, n)
    lsl = lambda d, r, n: t.shift(0, d, r, n)
    lsr = lambda d, r, n: t.shift(0x0800, d, r, n)
    asr = lambda d, r, n: t.shift(0x1000, d, r, n)
    plus = lambda d, a, r: t.rr(0x1800, d, a, r)
    minus = lambda d, a, r: t.rr(0x1A00, d, a, r)
    EQ, NE, HS, LO, GE, LT = 0, 1, 2, 3, 10, 11

    e(0xB5F0 if getattr(tracker,'uses_calls',False) else 0xB4F0)
    lit(5, STATE)
    ldr(0, 5, 3)
    cmp(0, 1)
    b("initialized", EQ)
    mov(0, 1)
    strw(0, 5, 3)
    mov(0, 0)
    for offset in (0, 1, *range(4, 20)):
        strw(0, 5, offset)
    if tracker:
        tracker.initialize(t)
    mov(0, 1)
    lsl(0, 0, 10)
    strw(0, 5, 2)
    # Install the immutable header in both display buffers before video starts.
    lit(0, RAM)
    lit(1, 0x2400 if tracker else TITLE_ROM)
    mov(4, 12)
    label("title_plane")
    mov(2, 8)
    label("title_word")
    ldr(3, 1)
    strw(3, 0)
    add(0, 4)
    add(1, 4)
    sub(2, 1)
    b("title_word", NE)
    add(0, 128)
    sub(4, 1)
    cmp(4, 6)
    b("title_next", NE)
    add(0, 64)  # first six streams use 960 bytes, buffer stride is 1024
    lit(1, 0x2400 if tracker else TITLE_ROM)
    label("title_next")
    cmp(4, 0)
    b("title_plane", NE)
    b("new_frame")

    label("initialized")
    if tracker:
        tracker.voices(t)
        b("mixed")
    if not tracker:
        mov(6, 0)
        lit(7, WAVES)
        add(5, 16)
        mov(4, 4)
        label("voice")
        ldr(0, 5)
        ldr(1, 5, 1)
        ldr(2, 5, 2)
        plus(0, 0, 1)
        strw(0, 5)
        lsr(0, 0, 27)
        t.rr(0x5600, 0, 7, 0)
        t.alu(0x4340, 0, 2)
        # Four contributions live in the unused fourth word of each voice record.
        strw(0, 5, 3)
        plus(6, 6, 0)
        add(7, 32)
        add(5, 16)
        sub(4, 1)
        b("voice", NE)
    label("mixed")
    lit(5, STATE)
    from modmagic.normalization import emit
    emit(t, getattr(tracker,"normalization",None))
    asr(0, 6, 10)
    add(0, 8)
    cmp(0, 0)
    b("audio_low_ok", GE)
    mov(0, 0)
    label("audio_low_ok")
    cmp(0, 16)
    b("audio_high_ok", LT)
    mov(0, 15)
    label("audio_high_ok")
    lit(1, AUDIO)
    strb(0, 1)
    ldr(4, 5)
    cmp(4, 24)
    b("capture_check", HS)

    # Clear 32 bytes per audio call, completing the 768-byte back buffer first.
    ldr(0, 5, 2)
    lit(1, RAM)
    plus(1, 1, 0)
    # Four 32-byte clears per plane skip the permanent 32-row title.
    lsr(0, 4, 2)
    lsl(0, 0, 5)
    lsl(2, 4, 5)
    plus(0, 0, 2)
    add(0, 32)
    plus(1, 1, 0)
    mov(0, 0)
    for i in range(8):
        strw(0, 1, i)
    b("advance")

    label("capture_check")
    cmp(4, 24 + len(scope_layout(1, channel_scopes, master_scope)))
    b("advance", HS)
    lsl(0, 4, 3)
    sub(0, 192)
    lit(7, 0x2000 if tracker else MASKS)
    plus(7, 7, 0)
    ldrb(0, 7, 3)
    cmp(0, 0)
    b("master_value", EQ)
    lsl(0, 0, 4)
    plus(0, 0, 5)
    ldr(6, 0, 3)
    label("master_value")
    ldrb(0, 7, 5)
    t.alu(0x4100, 6, 0)  # arithmetic variable shift
    ldrb(0, 7, 4)
    minus(6, 0, 6)
    ldrb(1, 7, 6)
    minus(2, 0, 1)
    plus(3, 0, 1)
    t.alu(0x4280, 6, 2)
    b("lower_bound", GE)
    e(0x4616)  # mov r6,r2
    label("lower_bound")
    t.alu(0x4280, 6, 3)
    b("upper_bound", LT)
    e(0x461E)  # mov r6,r3
    label("upper_bound")

    # Keep one connected trace. The visual slew limit bounds callback work
    # and suppresses large one-column jumps in the displayed waveform only.
    lit(1, STATE + 96)
    ldrb(0, 7, 3)
    lsl(0, 0, 2)
    plus(1, 1, 0)
    ldr(2, 1)
    ldrb(0, 7, 7)
    cmp(0, 0)
    b("continue_trace", EQ)
    e(0x4632)  # mov r2,r6
    label("continue_trace")
    e(0x4610)  # mov r0,r2
    sub(0, 3)
    t.alu(0x4280, 6, 0)
    b("slew_low", GE)
    e(0x4606)
    label("slew_low")
    add(0, 6)
    t.alu(0x4280, 6, 0)
    b("slew_high", LT)
    e(0x4606)
    label("slew_high")
    strw(6, 1)
    e(0x4630)  # mov r0,r6
    t.alu(0x4280, 0, 2)
    b("ordered", LT)
    e(0x4610)  # start = previous
    e(0x4632)  # end = current
    label("ordered")
    t.mem(0x8800, 1, 7)  # ldrh r1,[r7] = column stream offset
    lit(3, RAM)
    plus(1, 1, 3)
    ldr(3, 5, 2)
    plus(1, 1, 3)
    plus(1, 1, 0)
    minus(2, 2, 0)
    add(2, 1)
    ldrb(3, 7, 2)
    label("segment")
    ldrb(0, 1)
    t.alu(0x4300, 0, 3)
    strb(0, 1)
    add(1, 1)
    sub(2, 1)
    b("segment", NE)

    label("advance")
    add(4, 1)
    strw(4, 5)
    cmp(4, 131)
    b("frame_end", EQ)
    b("done")
    label("frame_end")
    mov(4, 0)
    strw(4, 5)
    ldr(0, 5, 2)
    mov(1, 1)
    lsl(1, 1, 10)
    t.alu(0x4040, 0, 1)
    strw(0, 5, 2)
    ldr(0, 5, 1)
    add(0, 1)
    lit(1, tracker.frames if tracker else 96 * 8)
    t.alu(0x4280, 0, 1)
    b("frame_in_range", LO)
    mov(0, 0)
    label("frame_in_range")
    strw(0, 5, 1)

    label("new_frame")
    ldr(0, 5, 2)
    lit(1, 0x04000000)
    lsl(0, 0, 16)
    minus(0, 1, 0)
    lit(1, POINTERS)
    lit(2, INCREMENTS)
    lit(3, DISPLAY_ROWS << 16)
    lit(4, 256)  # exactly one bitmap row per physical scanline
    for i in range(6):
        strw(0, 1, i)
        strw(4, 2, i)
        plus(0, 0, 3)
    lit(0, 2048 << 16)
    strw(0, 1, 6)
    mov(0, 0)
    strw(0, 2, 6)

    if tracker:
        tracker.sequence(t)
        b("done")

    if not tracker:
        ldr(0, 5, 1)
        lsl(1, 0, 29)
        cmp(1, 0)
        b("decay", NE)
        lsr(0, 0, 3)
        lsl(0, 0, 4)
        lit(7, SCORE)
        plus(7, 7, 0)
        for i, gain in enumerate((38, 25, 16, 22)):
            ldr(0, 7, i)
            cmp(0, 0)
            b(f"hold{i}", EQ)
            strw(0, 5, 5 + 4 * i)
            mov(0, 0)
            strw(0, 5, 4 + 4 * i)
            mov(0, gain)
            strw(0, 5, 6 + 4 * i)
            label(f"hold{i}")
        label("decay")
        for i in range(4):
            ldr(0, 5, 6 + 4 * i)
            cmp(0, 0)
            b(f"silent{i}", EQ)
            sub(0, 1)
            strw(0, 5, 6 + 4 * i)
            label(f"silent{i}")
    label("done")
    if getattr(tracker,'uses_calls',False):
        # ARM7TDMI POP {pc} cannot switch back to the driver's ARM state.
        # Restore the saved LR into a scratch register and interwork with BX.
        e(0xBCF0);e(0xBC01);e(0x4700)
    else:
        e(0xBCF0)
        e(0x4770)
    return t.build()

class Kernel:
    def __init__(self):
        self.code = bytearray()
        self.labels = {}
        self.fixups = []

    def emit(self, *values):
        self.code.extend(values)

    def label(self, name):
        self.labels[name] = 0xF400 + len(self.code)

    def target(self, op, name):
        self.emit(op)
        self.fixups.append((len(self.code), name, op))
        self.emit(0)
        if op in (0x20, 0x4C):
            self.emit(0)

    def finish(self):
        for pos, name, op in self.fixups:
            dest = self.labels[name]
            if op in (0x20, 0x4C):
                struct.pack_into("<H", self.code, pos, dest)
            else:
                delta = dest - (0xF400 + pos + 1)
                assert -128 <= delta <= 127
                self.code[pos] = delta & 255
        return self.code

def kernel():
    k = Kernel()
    e, label, target = k.emit, k.label, k.target
    def load(v): e(0xA9, v)
    def sta(reg): e(0x85, reg)
    def arm():
        load(0xFF)
        e(0x8D, 0xF3, 0x1F)
    def audio():
        load(6)
        sta(0x19)
    def line(): sta(2)
    def pairs(name, count):
        e(0xA2, count)
        label(name)
        line()
        audio()
        line()
        arm()
        e(0xCA)
        target(0xD0, name)
    def half(stream):
        for index, reg in enumerate((13, 14, 15), stream):
            load(index)
            sta(reg)
    def color():
        e(0xB1, 0x82)  # palette pointer, Y = 160..1, eight cycles including store
        sta(8)
    e(0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xA9, 0)
    label("clear")
    e(0x95, 0, 0xCA)
    target(0xD0, "clear")
    load(0xF8)
    sta(0x83)
    load(0)
    sta(9)
    load(8)
    sta(0x19)
    arm()
    e(0xA5, 0x80, 0x8D, 0xF2, 0x1F)
    label("frame")
    # Slowly rotate the palette page. This runs in overscan before WSYNC.
    e(0xE6, 0x81, 0xA5, 0x81, 0x4A, 0x4A, 0x4A, 0x4A,
      0x29, 3, 0x09, 0xF8, 0x85, 0x83)
    line()
    audio()
    e(0xA2, 2, 0x86, 1, 0x86, 0)
    line()
    arm()
    line()
    audio()
    line()
    # Match VSYNC's assertion phase (cycle 13), giving three complete lines.
    e(0xA5, 0x80, 0xEA, 0xEA)
    e(0xA6, 0x80, 0x86, 0)
    arm()
    pairs("vblank", 18)
    line()
    audio()
    e(0xA6, 0x80, 0x86, 1)
    line()
    arm()
    e(0xA0, DISPLAY_ROWS)
    label("scope")
    line()
    audio()
    half(0)
    e(*([0xEA] * 5))
    load(3)
    sta(13)                # right PF0 at cycle 35
    e(0xEA)
    load(4)
    sta(14)                # right PF1 at cycle 42
    e(0xEA, 0xEA)
    load(5)
    sta(15)                # right PF2 at cycle 51
    color()
    e(0x88)
    # Preload next row's PF0/PF1 after their right-hand pixels have passed.
    # This leaves room for both the ARM callback and a minimum-time guard.
    load(0)
    sta(13)                # cycle 66: previous right PF0 is finished
    load(1)
    sta(14)                # cycle 71: previous right PF1 is finished
    line()
    # TIM1T prevents short/zero callback delays from overwriting the left
    # playfield too early (Stella's normal mode adds zero ARM wait cycles).
    # X avoids CDFJ+'s LDA-immediate fast-fetch substitution.
    e(0xA2, 25, 0x8E, 0x94, 0x02)
    load(2)
    sta(15)
    arm()
    label("wait_right")
    e(0x2C, 0x85, 0x02)     # BIT TIMINT; N is the timer-underflow flag
    target(0x10, "wait_right")
    load(3)
    sta(13)
    load(4)
    sta(14)
    e(0xEA)
    load(5)
    sta(15)
    color()
    e(0x88)
    target(0xD0, "scope")
    line()
    audio()
    e(0xA5, 0x80)
    for reg in (13, 14, 15):
        sta(reg)
    line()
    arm()
    pairs("bottom", 14)
    line()
    audio()
    e(0xA2, 2, 0x86, 1)
    line()
    arm()
    pairs("overscan", 14)
    target(0x4C, "frame")
    return k.finish()

def build(driver_path, destination):
    driver = driver_path.read_bytes()
    assert len(driver) == 2048 and hashlib.sha256(driver).hexdigest() == DRIVER_HASH
    rom = bytearray(32768)
    rom[:len(driver)] = driver
    arm, display = mixer(), kernel()
    assert len(display) <= 0x400 and ARM_ORIGIN + len(arm) <= SCORE
    rom[0xC00:0xC00 + len(display)] = display
    rom[0x17F4:0x1800] = words([0x40001FDC, ARM_ORIGIN | 1, 0xF400F400])
    rom[ARM_ORIGIN:ARM_ORIGIN + len(arm)] = arm
    for address, data in ((SCORE, song_data()), (WAVES, wave_data()), (MASKS, scope_masks()), (COLORS, palette_data()), (TITLE_ROM, title_bitmap())):
        rom[address:address + len(data)] = data
    destination.write_bytes(rom)
    print(f"{destination.name}: {len(rom)} bytes, Thumb {len(arm)} bytes, kernel {len(display)} bytes")

if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
