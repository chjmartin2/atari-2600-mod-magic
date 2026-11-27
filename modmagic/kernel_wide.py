"""Asymmetric scopes with one DAC write per line and paired picture callbacks."""
from collections import Counter

from build_demo import Kernel
from .kernel_fast import FRAME_LINES, model_timing

ROWS = 96
POINTER_RESET = 38
PAIR_START = 39
PAIR_END = PAIR_START + 2 * ROWS


def assemble():
    code = Kernel()
    emit, label, target = code.emit, code.label, code.target

    def fetch(stream, register):
        emit(0xa9, stream, 0x85, register)

    def sync_audio():
        emit(0x85, 2)
        fetch(6, 0x19)

    def callback(name):
        label(name + '_arm')
        emit(0xa9, 255, 0x8d, 0xf3, 0x1f)

    def blank_loop(name, count):
        emit(0xa2, count)
        label(name)
        sync_audio()
        callback(name)
        emit(0xca)
        target(0xd0, name)

    emit(0x78, 0xd8, 0xa2, 0xff, 0x9a, 0xa9, 0)
    label('clear')
    emit(0x95, 0, 0xca)
    target(0xd0, 'clear')
    fetch(8, 0x19)
    callback('initialize')
    emit(0xa5, 0x80, 0x8d, 0xf2, 0x1f, 0xa0, 0)

    label('frame')
    sync_audio()
    emit(0xa2, 2, 0x86, 1, 0x86, 0)
    callback('sync0')
    sync_audio()
    callback('sync1')
    sync_audio()
    callback('sync2')
    sync_audio()
    emit(0xa5, 0x80, 0xa2, 0, 0x86, 0)
    callback('sync3')
    blank_loop('vblank', 35)
    # Unblank during the preceding black line. This leaves the first
    # pair its own mostly empty line, with no display setup afterward.
    emit(0x84, 1)
    sync_audio()
    callback('first_pair')
    emit(0xa2, ROWS)

    label('picture')
    sync_audio()
    for stream, register in ((7, 8), (0, 13), (1, 14), (2, 15)):
        fetch(stream, register)
    for _ in range(7):
        emit(0xea)
    for stream, register in ((3, 13), (4, 14), (5, 15)):
        fetch(stream, register)

    sync_audio()
    emit(0x84, 8)  # STY sets black before any pixels on the separator
    callback('separator')
    emit(0xca)
    target(0xd0, 'picture')

    sync_audio()
    emit(0xa2, 2, 0x86, 1)
    callback('overscan0')
    blank_loop('overscan', 29)
    target(0x4c, 'frame')
    return bytes(code.finish()), dict(code.labels)


def kernel():
    return assemble()[0]


def callback_limits():
    """Conservative total stall bounds; zero marks lines without a call."""
    return (53, 61, 61, 51) + (49,) * 35 + (56,) + (0, 51) * ROWS + (54,) * 30


def verify_timing(latency):
    trace = model_timing(latency, assembler=assemble)
    starts = [cycle // 76 for cycle, register, value, _ in trace if register == 0 and value == 2]
    ends = [cycle // 76 for cycle, register, value, _ in trace if register == 0 and value == 0]
    assert len(starts) >= 2 and set(b - a for a, b in zip(starts, starts[1:])) == {FRAME_LINES}
    assert all(end - start == 3 for start, end in zip(starts, ends))
    audio = [cycle for cycle, register, _, _ in trace if register == 0x19][1:]
    assert set(b - a for a, b in zip(audio, audio[1:])) == {76}
    assert {cycle % 76 for cycle in audio} == {5}
    start = starts[0]
    frame = [(cycle, register, value) for cycle, register, value, _ in trace
             if start <= cycle // 76 < start + FRAME_LINES]
    calls = Counter(cycle // 76 - start for cycle, register, _ in frame if register == 0x1ff3)
    assert calls == Counter(i for i, limit in enumerate(callback_limits()) if limit)
    assert sum(register == 0x19 for _, register, _ in frame) == FRAME_LINES

    for row in range(ROWS):
        line = 40 + 2 * row
        picture = [(cycle % 76, register, value) for cycle, register, value in frame
                   if cycle // 76 == start + line and register in (13, 14, 15)]
        assert picture == [(15, 13, 0), (20, 14, 1), (25, 15, 2),
                           (44, 13, 3), (49, 14, 4), (54, 15, 5)]
        colors = [(cycle % 76, value) for cycle, register, value in frame
                  if cycle // 76 == start + line and register == 8]
        # Visible video starts at 68 color clocks, or CPU cycle 22 2/3.
        assert colors == [(10, 7)]
        separator = [(cycle % 76, value) for cycle, register, value in frame
                     if cycle // 76 == start + line + 1 and register == 8]
        assert separator == [(8, 0)]
    return {'scanlines': FRAME_LINES, 'audio_writes': FRAME_LINES, 'active_rows': ROWS,
            'callback_count': sum(calls.values()), 'dac_interval_cycles': 76}
