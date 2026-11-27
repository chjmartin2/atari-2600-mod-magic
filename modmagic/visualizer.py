"""Bounded eight-bin spectrum analysis for the scanline-rate ARM mixer.

The input is the actual AUDV0 code (0..15), centered on code 8. Thus these bars
describe the frequency content of the written volume codes, not a calibrated
analog-voltage spectrum. A rectangular 64-sample capture is followed by a small
integer DFT. Four terms are processed per callback, finishing all eight bins in
192 callbacks including capture. No floating-point work runs on the cartridge.
"""
import math

RAM = 0x40001400
HEIGHTS = RAM + 0x10
CAPTURE = RAM + 0x40
TABLE_ROM = 0x2700
BINS = (1, 2, 3, 5, 8, 12, 20, 28)
SAMPLE_COUNT = 64
CALLBACKS = 192


def tables():
    """64 signed Q6 cosine coefficients followed by eight frequency indices."""
    return bytes([round(64 * math.cos(math.tau * n / 64)) & 255
                  for n in range(64)] + list(BINS))


class Analyzer:
    """Emit inline Thumb code; every method may clobber r0 through r7.

    emit_step() accepts r0=AUDV0. Its control words are progress, real sum and
    imaginary sum at RAM+0,+4,+8; HEIGHTS contains eight unsigned 0..31 bars.
    emit_restart() starts a new capture while retaining the preceding heights.
    The caller controls refresh cadence and draws only after CALLBACKS calls.
    """
    def __init__(self, table_rom=TABLE_ROM, ram=RAM):
        self.table_rom = table_rom
        self.ram = ram
        self.heights = ram + 0x10
        self.capture = ram + 0x40
        self._serial = 0

    def tables(self):
        return tables()

    def emit_restart(self, t):
        t.literal(7, self.ram)
        t.imm(0x2000, 0, 0)
        for offset in (0, 1, 2):
            t.mem(0x6000, 0, 7, offset)

    def emit_init(self, t):
        self.emit_restart(t)
        for offset in (4, 5):
            t.mem(0x6000, 0, 7, offset)

    def emit_step(self, t):
        prefix = f'spectrum_{self._serial}_'
        self._serial += 1
        label = lambda name: t.label(prefix + name)
        branch = lambda name, cond=None: t.branch(prefix + name, cond)
        mov = lambda r, n: t.imm(0x2000, r, n)
        cmp = lambda r, n: t.imm(0x2800, r, n)
        add = lambda r, n: t.imm(0x3000, r, n)
        sub = lambda r, n: t.imm(0x3800, r, n)
        ld = lambda d, r, n=0: t.mem(0x6800, d, r, n)
        st = lambda d, r, n=0: t.mem(0x6000, d, r, n)
        byte = lambda d, r, n=0: t.mem(0x7800, d, r, n)
        lsl = lambda d, r, n: t.shift(0, d, r, n)
        lsr = lambda d, r, n: t.shift(0x0800, d, r, n)
        asr = lambda d, r, n: t.shift(0x1000, d, r, n)
        plus = lambda d, a, b: t.rr(0x1800, d, a, b)
        minus = lambda d, a, b: t.rr(0x1A00, d, a, b)

        t.literal(7, self.ram)
        ld(4, 7)
        cmp(4, 64)
        branch('analyze', 2)  # unsigned >= 64
        sub(0, 8)
        plus(1, 7, 4)
        add(1, 64)
        t.mem(0x7000, 0, 1)
        add(4, 1)
        st(4, 7)
        branch('done')

        label('analyze')
        cmp(4, CALLBACKS)
        branch('done', 2)
        sub(4, 64)
        lsr(2, 4, 4)  # bin index, sixteen four-term callbacks per bin
        lsl(6, 4, 28)
        lsr(6, 6, 26)  # source index: (progress & 15) * 4
        t.literal(3, self.table_rom + 64)
        plus(3, 3, 2)
        byte(3, 3)  # bin frequency index k
        plus(1, 6, 6)
        lsr(1, 1, 1)  # copy source index without a high-register MOV
        t.alu(0x4340, 1, 3)  # phase = n*k
        lsl(1, 1, 26)
        lsr(1, 1, 26)
        plus(6, 6, 7)
        add(6, 64)
        ld(4, 7, 1)
        ld(5, 7, 2)
        t.literal(7, self.table_rom)

        # Unroll exactly four terms. This avoids a runtime loop/counter and
        # bounds the callback independently of the input or bin frequency.
        for offset in range(4):
            byte(0, 6, offset)
            lsl(0, 0, 24)
            asr(0, 0, 24)  # signed captured volume code
            t.rr(0x5600, 2, 7, 1)  # signed cos[phase]
            t.alu(0x4340, 2, 0)
            plus(4, 4, 2)
            add(1, 16)
            lsl(1, 1, 26)
            lsr(1, 1, 26)
            t.rr(0x5600, 2, 7, 1)  # cos[phase+16] = -sin[phase]
            t.alu(0x4340, 2, 0)
            plus(5, 5, 2)
            sub(1, 16)
            plus(1, 1, 3)
            lsl(1, 1, 26)
            lsr(1, 1, 26)

        t.literal(7, self.ram)
        ld(0, 7)
        add(0, 1)
        st(0, 7)
        lsl(1, 0, 28)
        cmp(1, 0)
        branch('store_sums', 1)

        # Bin complete. L1 magnitude avoids square roots and is phase-dependent
        # by at most sqrt(2); these are qualitative linear-height level bars.
        sub(0, 65)
        lsr(1, 0, 4)
        add(1, 16)
        plus(1, 1, 7)
        asr(0, 4, 31)
        t.alu(0x4040, 4, 0)
        minus(4, 4, 0)
        asr(0, 5, 31)
        t.alu(0x4040, 5, 0)
        minus(5, 5, 0)
        plus(0, 4, 5)
        lsr(0, 0, 7)  # 4x visual gain; does not affect the audio mix
        cmp(0, 32)
        branch('height_ready', 3)
        mov(0, 31)
        label('height_ready')
        t.mem(0x7000, 0, 1)
        mov(4, 0)
        mov(5, 0)
        label('store_sums')
        st(4, 7, 1)
        st(5, 7, 2)
        label('done')
