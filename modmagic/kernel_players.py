"""Two player sprites draw four detailed channel scopes in a 2x2 layout."""
from collections import Counter
from build_demo import Kernel
from .kernel_fast import model_timing
ROWS = 128
TITLE_START = 48
POINTER_RESET = 38
SOLID_BANDS = ((78, 124), (172, 226))

def assemble(show_channels=True):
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
    emit(0xa2, 0x30, 0x86, 0x24)
    emit(0x85, 2)
    emit(0xa2, 3, 0x86, 4, 0x86, 5)
    emit(0xa2, 1, 0x86, 0x25, 0x86, 0x26)
    emit(0xa9, 0x80, 0x85, 0x20, 0xa9, 0x90, 0x85, 0x21)
    for _ in range(4):
        emit(0xea)
    emit(0x85, 0x10, 0x85, 0x11)
    for _ in range(3):
        emit(0xea)
    # Keep HMP registers stable after HMOVE; clearing them immediately
    # would interrupt motion and misalign the players and ball.
    emit(0x85, 0x14, 0x85, 2, 0x85, 0x2a)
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
    blank_loop('upper_gap', 37)
    sync_audio()
    emit(0xa0, 0, 0x84, 0xd, 0x84, 0xe, 0x84, 0xf)
    emit(0xa2, 0xe, 0x86, 8, 0xa0, 2 if show_channels else 0, 0x84, 0x1f)
    emit(0xa2, 0x2e, 0x86, 0x81)
    label('upper_scopes')
    sync_audio()
    fetch(7, 6)
    emit(0x85, 7)
    fetch(0, 0x1b)
    fetch(1, 0x1c)
    fetch(2, 0x1b)
    fetch(3, 0x82)
    emit(0xa9, 4, 0xaa, 0xa9, 5, 0xa4, 0x82)
    emit(0x84, 0x1c, 0x86, 0x1b, 0x85, 0x1c, 0x85, 0x1b)
    emit(0xc6, 0x81)
    target(0xd0, 'upper_scopes')
    emit(0xa0, 0, 0x84, 0x1b, 0x84, 0x1c, 0x84, 0x1b)
    sync_audio()
    emit(0x84, 0x1f)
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

def kernel(show_channels=True):
    return assemble(show_channels)[0]

def callback_limits():
    limits = [45] * 262
    limits[:4] = (53, 61, 61, 51)
    limits[39] = 56
    for start, end in SOLID_BANDS:
        limits[start:end] = [0] * (end - start)
    limits[77] = limits[124] = limits[126] = 0
    for line in range(136, 168, 2):
        limits[line] = 0
    return tuple(limits)

def verify_timing(latency):
    trace = model_timing(latency, assembler=assemble)
    starts = [cycle // 76 for cycle, reg, value, _ in trace if reg == 0 and value == 2]
    assert set((b - a for a, b in zip(starts, starts[1:]))) == {262}
    audio = [cycle for cycle, reg, _, _ in trace if reg == 25 and cycle // 76 >= starts[0]]
    assert set((b - a for a, b in zip(audio, audio[1:]))) == {76}
    first = starts[0]
    frame = [event for event in trace if first <= event[0] // 76 < first + 262]
    calls = Counter((cycle // 76 - first for cycle, reg, _, _ in frame if reg == 8179))
    assert calls == Counter((line for line, limit in enumerate(callback_limits()) if limit))
    assert not any(reg == 0x80 for _,reg,_,_ in frame), 'Zero-page constant was overwritten'
    for line in range(78, 124):
        writes = [(cycle % 76, reg, value) for cycle, reg, value, _ in frame if cycle // 76 == first + line and reg in (27, 28)]
        assert writes[:7] == [(18, 27, 0), (23, 28, 1), (28, 27, 2), (45, 28, 3), (48, 27, 4), (51, 28, 5), (54, 27, 5)]
        current = {27: 0, 28: 0}
        delayed = dict(current)
        expected = 0
        for x in range(56, 104, 8):
            deadline = (68 + x) / 3
            for phase, reg, value in writes:
                if phase <= deadline:
                    delayed[28 if reg == 27 else 27] = current[28 if reg == 27 else 27]
                    current[reg] = value
            assert delayed[27 if expected % 2 == 0 else 28] == expected
            expected += 1
    return dict(scanlines=262, audio_writes=262, player_scope_rows=46, callback_count=sum(calls.values()))
