"""192-row asymmetric-playfield kernel with one DAC write per NTSC scanline.

Fast-fetch streams 0..5 hold six forward playfield planes; stream 6 is the
fixed audio byte and stream 7 advances through 192 palette bytes. The ARM
resets all pointers once per 262 calls. Palette generation/cycling is ARM-side.

The bounded timing model is not a cartridge-driver latency measurement.
Block-first visible callbacks allow at most 9 extra 6507 cycles; block-last
callbacks allow 11 and the six interior callbacks allow 14. Real hardware
must meet those bounds.
"""
from collections import Counter
from dataclasses import dataclass
import struct
from build_demo import Kernel

FRAME_LINES = 262
DISPLAY_START = 40
DISPLAY_ROWS = 192
BLOCK_ROWS = 8
CRITICAL_SAMPLES = tuple(range(DISPLAY_START, DISPLAY_START + DISPLAY_ROWS, BLOCK_ROWS))
CRITICAL_LATENCY = 9
BLOCK_LAST_LATENCY = 11
VISIBLE_LATENCY = 14


def _assemble():
    k = Kernel()
    e, label, branch = k.emit, k.label, k.target

    def load(value): e(0xA9, value)
    def store(register): e(0x85, register)
    def sync(): store(2)
    def audio(): load(6); store(0x19)
    def arm(name):
        label(name)
        load(0xFF)
        e(0x8D, 0xF3, 0x1F)
    def fetch(stream, register): load(stream); store(register)
    def blank_loop(name, count):
        e(0xA2, count)
        label(name)
        sync(); audio(); arm(name + '_arm')
        e(0xCA)
        branch(0xD0, name)
    def visible_line(index):
        # With the five-cycle block-count prefix, timer starts at cycle16;
        # otherwise at cycle11. Deadlines are34 except the final row31.
        # Seven-cycle
        # polling maps all allowed callback delays into a six-cycle window.
        e(0xA2, 17 if index == 0 else (19 if index == BLOCK_ROWS - 1 else 22), 0x8E, 0x94, 0x02)
        fetch(2, 15)
        arm(f'display_arm_{index}')
        label(f'wait_{index}')
        e(0x2C, 0x85, 0x02)
        branch(0x10, f'wait_{index}')
        fetch(3, 13)
        fetch(4, 14)
        fetch(7, 8)
        fetch(5, 15)
        # Current right-half PF0/PF1 have finished before these stores.
        # Each reads the NEXT line, including one harmless unused preload
        # after row191. ARM pointer resets discard that final increment.
        if index == BLOCK_ROWS - 1:
            # A relative branch cannot span the unrolled block. Jump before
            # the shared late preloads, allowing the guard to absorb its cost.
            branch(0x4C, 'block_preload')
        else:
            fetch(0, 13)
            fetch(1, 14)
            sync()

    # Start-up is outside steady-state frame accounting.
    e(0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xA9, 0)
    label('clear')
    e(0x95, 0, 0xCA)
    branch(0xD0, 'clear')
    load(8); store(0x19)
    arm('initialize_arm')
    # CDFJ+ fast-fetch mode; RAM $80 was zeroed by the start-up loop.
    e(0xA5, 0x80, 0x8D, 0xF2, 0x1F)

    label('frame')
    sync(); audio()                             # line0
    e(0xA2, 2, 0x86, 1, 0x86, 0)              # VSYNC asserted at cycle13
    arm('sync0_arm')
    sync(); audio(); arm('sync1_arm')           # line1
    sync(); audio(); arm('sync2_arm')           # line2
    sync(); audio()                            # line3
    e(0xA5, 0x80, 0xA2, 0, 0x86, 0)           # VSYNC cleared at cycle13
    arm('sync3_arm')
    blank_loop('vblank', 36)                    # lines4..39
    # No pixels occur on this last blank line. Turn blanking off and seed
    # the first row's two left registers before its first WSYNC.
    e(0xA5, 0x80); store(1)
    e(0xA0, DISPLAY_ROWS // BLOCK_ROWS + 1)
    label('block_preload')
    fetch(0, 13); fetch(1, 14)
    sync(); audio(); e(0x88)
    branch(0xD0, 'display_block')               # first prefix, taken
    branch(0x4C, 'display_end')
    label('display_block')
    for index in range(BLOCK_ROWS):
        if index:
            audio()
        visible_line(index)
    # The untaken branch follows row191, on line232. Its phase5 DAC store
    # already occurred. Clear PF before the visible part of this line.
    label('display_end')
    e(0xA5, 0x80)
    for register in (13, 14, 15): store(register)
    e(0xA2, 2, 0x86, 1)
    arm('overscan0_arm')
    blank_loop('overscan', 29)                  # lines233..261
    branch(0x4C, 'frame')
    return bytes(k.finish()), dict(k.labels)


def kernel():
    """Return bytes for ROM $0C00 / 6507 address $F400."""
    return _assemble()[0]


def callback_limits():
    """Maximum modeled callback delay, by audio-call index in a frame.

    Nonvisible calls are assigned the same conservative 14-cycle bound;
    this is sufficient for the intended ARM profiler, not their maximum.
    """
    return tuple(CRITICAL_LATENCY if i in CRITICAL_SAMPLES else
                 BLOCK_LAST_LATENCY if DISPLAY_START <= i < DISPLAY_START + DISPLAY_ROWS
                 and (i - DISPLAY_START) % BLOCK_ROWS == BLOCK_ROWS - 1 else VISIBLE_LATENCY
                 for i in range(FRAME_LINES))


def model_timing(latency=0, frames=3, assembler=None):
    """Execute emitted 6507 instructions and return trace events.

    ``latency`` can be a constant or a function(site_name, call_number).
    Each event is (CPU_cycle, register, stored_value, instruction_address).
    This models extra CALLFN stall cycles, including execution and handshake;
    it deliberately does not infer them from Thumb instruction counts.
    """
    code, labels = (assembler or _assemble)()
    sites = {address + 2: name for name, address in labels.items() if name.endswith('_arm') or name.startswith('display_arm_')}
    pc = x = y = accumulator = clock = 0
    zero = negative = False
    memory = bytearray(256)
    events = []
    timer_deadline = None
    calls = 0
    return_addresses = []
    while clock < 76 * (frames * FRAME_LINES + 80):
        address = pc
        op = code[pc]; pc += 1
        if op in (0x78, 0xD8, 0x9A, 0xEA):
            clock += 2
        elif op in (0xA9, 0xA2, 0xA0, 0xA5):
            value = memory[code[pc]] if op == 0xA5 else code[pc]
            if op == 0xA2: x = value
            elif op == 0xA0: y = value
            else: accumulator = value
            zero, negative = value == 0, bool(value & 128)
            pc += 1; clock += 3 if op == 0xA5 else 2
        elif op == 0x49:
            accumulator ^= code[pc]; pc += 1; clock += 2
            zero, negative = accumulator == 0, bool(accumulator & 128)
        elif op in (0xAA, 0xA8):
            if op == 0xAA: x = accumulator
            else: y = accumulator
            zero, negative = accumulator == 0, bool(accumulator & 128)
            clock += 2
        elif op == 0xA4:
            y = memory[code[pc]]
            pc += 1
            zero, negative = y == 0, bool(y & 128)
            clock += 3
        elif op == 0xC6:
            register = code[pc]
            pc += 1
            memory[register] = (memory[register] - 1) & 255
            zero, negative = memory[register] == 0, bool(memory[register] & 128)
            clock += 5
        elif op in (0xCA, 0x88):
            if op == 0xCA: x = (x - 1) & 255; value = x
            else: y = (y - 1) & 255; value = y
            zero, negative = value == 0, bool(value & 128)
            clock += 2
        elif op in (0xD0, 0x10):
            delta = struct.unpack_from('b', code, pc)[0]
            pc += 1; clock += 2
            if not (zero if op == 0xD0 else negative):
                dest = pc + delta
                clock += 1 + ((pc >> 8) != (dest >> 8))
                pc = dest
        elif op == 0x20:
            return_addresses.append(pc + 2)
            pc = struct.unpack_from('<H', code, pc)[0] - 0xF400
            clock += 6
        elif op == 0x60:
            pc = return_addresses.pop()
            clock += 6
        elif op == 0x4C:
            pc = struct.unpack_from('<H', code, pc)[0] - 0xF400
            clock += 3
        elif op == 0x2C:
            reg = struct.unpack_from('<H', code, pc)[0]
            pc += 2; clock += 4
            if reg != 0x285 or timer_deadline is None:
                raise AssertionError('Unexpected timer read')
            negative = clock >= timer_deadline
            zero = not (accumulator & (128 if negative else 0))
        elif op in (0x84, 0x85, 0x86, 0x95, 0x8D, 0x8E):
            absolute = op in (0x8D, 0x8E)
            reg = struct.unpack_from('<H', code, pc)[0] if absolute else code[pc]
            pc += 2 if absolute else 1
            clock += {0x84: 3, 0x85: 3, 0x86: 3, 0x95: 4, 0x8D: 4, 0x8E: 4}[op]
            value = y if op == 0x84 else x if op in (0x86, 0x8E) else accumulator
            if op == 0x95:
                memory[(reg + x) & 255] = value
                continue
            if 0x80 <= reg < 0x100: memory[reg] = value
            events.append((clock, reg, value, 0xF400 + address))
            if reg == 2:
                clock = (clock // 76 + 1) * 76
            elif reg == 0x1FF3:
                delay = latency(sites.get(0xF400 + address, 'unknown'), calls) if callable(latency) else latency
                if delay < 0: raise ValueError('Negative callback delay')
                calls += 1; clock += delay
            elif reg == 0x294:
                timer_deadline = clock + value + 1
        else:
            raise ValueError((hex(0xF400 + address), hex(op)))
    return events


def verify_timing(latency=0):
    """Assert complete frames, uniform DAC writes and safe asymmetric PF timing."""
    events = model_timing(latency)
    starts = [cycle for cycle, reg, value, _ in events if reg == 0 and value == 2]
    ends = [cycle for cycle, reg, value, _ in events if reg == 0 and value == 0]
    audio = [cycle for cycle, reg, _, _ in events if reg == 0x19][1:]
    if set(b - a for a, b in zip(audio, audio[1:])) != {76}:
        raise AssertionError(('Nonuniform audio', Counter(b - a for a, b in zip(audio, audio[1:]))))
    if set(cycle % 76 for cycle in audio) != {5}:
        raise AssertionError('Audio store phase changed')
    if set(b - a for a, b in zip(starts, starts[1:])) != {76 * FRAME_LINES}:
        raise AssertionError('Frame is not 262 lines')
    if any(end - start != 3 * 76 for start, end in zip(starts, ends)):
        raise AssertionError('VSYNC is not three complete scanlines')
    first, second = starts[0] // 76, starts[1] // 76
    frame = [event for event in events if first <= event[0] // 76 < second]
    if sum(reg == 0x19 for _, reg, _, _ in frame) != FRAME_LINES:
        raise AssertionError('Wrong audio writes per frame')
    if sum(reg == 0x1FF3 for _, reg, _, _ in frame) != FRAME_LINES:
        raise AssertionError('Wrong ARM calls per frame')
    for line in range(first + DISPLAY_START, first + DISPLAY_START + DISPLAY_ROWS):
        row = [event for event in frame if event[0] // 76 == line]
        pf = [(cycle % 76, reg, value) for cycle, reg, value, _ in row if reg in (13, 14, 15)]
        if [reg for _, reg, _ in pf] != [15, 13, 14, 15, 13, 14]:
            raise AssertionError(('Unexpected PF stores', line - first, pf))
        if [value for _, _, value in pf] != [2, 3, 4, 5, 0, 1]:
            raise AssertionError('Incorrect fast-fetch stream order')
        phases = [phase for phase, _, _ in pf]
        if not (phases[0] <= 38 and 28 <= phases[1] <= 49 and
                39 <= phases[2] <= 54 and 50 <= phases[3] <= 65 and
                phases[4] >= 55 and phases[5] >= 66):
            raise AssertionError(('Unsafe PF phase', line - first, phases))
        colors = [(cycle, value) for cycle, reg, value, _ in row if reg == 8]
        if len(colors) != 1 or colors[0][1] != 7:
            raise AssertionError('Missing fast-fetch scanline color')
    return dict(scanlines=FRAME_LINES, audio_writes=FRAME_LINES,
                callback_count=FRAME_LINES, dac_interval_cycles=76,
                visible_rows=DISPLAY_ROWS, kernel_bytes=len(kernel()))
