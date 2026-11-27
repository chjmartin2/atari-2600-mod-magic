"""Continuous scope bands with callbacks in the title and blank regions."""
from collections import Counter
from build_demo import Kernel
from .kernel_fast import FRAME_LINES, model_timing
ROWS = 128
TITLE_START = 32
POINTER_RESET = 38
SOLID_BANDS = ((94, 124), (172, 226))

def assemble():
    code = Kernel()
    emit, label, target = (code.emit, code.label, code.target)

    def fetch(stream, register):
        emit(0xa9, stream, 0x85, register)

    def sync_audio():
        emit(0x85, 2)
        fetch(6, 0x19)

    def callback(name):
        label(name + '_arm')
        emit(0xa9, 0xff, 0x8d, 0xf3, 0x1f)

    def blank_loop(name, count):
        emit(0xa2, count)
        label(name)
        sync_audio()
        emit(0x84, 8)
        callback(name)
        emit(0xca)
        target(0xd0, name)

    def picture():
        target(0x20, 'draw_picture')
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
    emit(0x84, 1)
    sync_audio()
    callback('first_picture')
    blank_loop('upper_gap', 54)
    emit(0xa2, 0xf)
    label('upper_scopes')
    sync_audio()
    picture()
    sync_audio()
    picture()
    emit(0xca)
    target(0xd0, 'upper_scopes')
    sync_audio()
    picture()
    sync_audio()
    emit(0x84, 8)
    callback('title_gap0')
    sync_audio()
    picture()
    blank_loop('title_gap1', 9)
    emit(0xa2, 0x10)
    label('title')
    sync_audio()
    picture()
    sync_audio()
    emit(0x84, 8)
    callback('title')
    emit(0xca)
    target(0xd0, 'title')
    blank_loop('middle_gap', 4)
    emit(0xa2, 0x1b)
    label('master_scope')
    sync_audio()
    picture()
    sync_audio()
    picture()
    emit(0xca)
    target(0xd0, 'master_scope')
    blank_loop('lower_gap', 6)
    sync_audio()
    emit(0xa2, 2, 0x86, 1)
    callback('overscan0')
    blank_loop('overscan', 29)
    target(0x4c, 'frame')
    label('draw_picture')
    for stream, register in ((7, 8), (0, 13), (1, 14), (2, 15)):
        fetch(stream, register)
    for _ in range(4):
        emit(0xea)
    for stream, register in ((3, 13), (4, 14), (5, 15)):
        fetch(stream, register)
    emit(0x60)
    return (bytes(code.finish()), dict(code.labels))

def kernel():
    return assemble()[0]

def callback_limits():
    limits = [45] * 262
    limits[:4] = (53, 61, 61, 51)
    limits[39] = 56
    for start, end in SOLID_BANDS:
        limits[start:end] = [0] * (end - start)
    limits[124] = limits[126] = 0
    for line in range(136, 168, 2):
        limits[line] = 0
    return tuple(limits)

def next_line(line):
    limits = callback_limits()
    line = (line + 1) % 262
    while not limits[line]:
        line = (line + 1) % 262
    return line

def verify_timing(latency):
    trace = model_timing(latency, assembler=assemble)
    starts = [cycle // 76 for cycle, reg, value, _ in trace if reg == 0 and value == 2]
    assert set((b - a for a, b in zip(starts, starts[1:]))) == {262}
    audio = [cycle for cycle, reg, _, _ in trace if reg == 25][1:]
    assert set((b - a for a, b in zip(audio, audio[1:]))) == {76}
    first = starts[0]
    frame = [event for event in trace if first <= event[0] // 76 < first + 262]
    calls = Counter((cycle // 76 - first for cycle, reg, _, _ in frame if reg == 8179))
    assert calls == Counter((line for line, limit in enumerate(callback_limits()) if limit))
    for line in range(40, 232):
        solid = any((start <= line < end for start, end in SOLID_BANDS))
        expected = solid or line in (124, 126) or (136 <= line < 168 and line % 2 == 0)
        stores = [(cycle % 76, reg, value) for cycle, reg, value, _ in frame if cycle // 76 == first + line and reg in (13, 14, 15)]
        assert bool(stores) == expected
        if expected:
            assert stores == [(21, 13, 0), (26, 14, 1), (31, 15, 2), (44, 13, 3), (49, 14, 4), (54, 15, 5)]
    return dict(scanlines=262, audio_writes=262, active_scope_rows=84, picture_rows=102, callback_count=sum(calls.values()))
