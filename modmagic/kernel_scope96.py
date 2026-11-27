"""96 logical columns, alternating two 48-pixel sprite fields."""
from collections import Counter
from functools import lru_cache
from build_demo import Kernel
from .kernel_fast import model_timing

ROWS = 80
TITLE_START = 0
POINTER_RESET = 38

def assemble(*, dual=False):
    code = Kernel()
    emit, label, target = code.emit, code.label, code.target
    def fetch(stream, register):
        emit(0xa9, stream, 0x85, register)
    def sync_audio(*, hmove=False):
        emit(0x85, 2)
        fetch(6, 0x19)
        if hmove:
            emit(0x85, 0x2a)
        if dual:
            # DS6 advances on each fetch. The producer interleaves the pair.
            fetch(6, 0x1a)
    def draw_title():
        for stream, reg in ((7,8),(0,13),(1,14),(2,15)): fetch(stream, reg)
        for _ in range(4): emit(0xea)
        for stream, reg in ((3,13),(4,14),(5,15)): fetch(stream, reg)
    def callback(name):
        label(name + '_arm')
        emit(0xa9, 0xff, 0x8d, 0xf3, 0x1f)
    def blank_loop(name, count, *, count_loaded=False):
        if not count_loaded:
            emit(0xa2, count)
        label(name)
        sync_audio()
        # COLUPF stays black through each gap. Only the title separator
        # needs to clear it after drawing a colored row.
        if not dual:
            emit(0x84, 8)
        callback(name)
        emit(0xca)
        target(0xd0, name)
    emit(0x78, 0xd8, 0xa2, 0xff, 0x9a, 0xa9, 0)
    label('clear')
    emit(0x95, 0, 0xca)
    target(0xd0, 'clear')
    emit(0xa2, 6, 0x86, 4, 0x86, 5)
    emit(0xa2, 1, 0x86, 0x25, 0x86, 0x26)
    # HMOVE follows the cycle-5 DAC store on line 37. At that strobe time,
    # use small leftward adjustments (1/0), or rightward ones (7/8), so
    # motion completes. Larger leftward values would clip and overlap fields.
    emit(0xa9, 0x10, 0x85, 0x83)
    fetch(8, 0x19)
    if dual:
        emit(0x85, 0x1a)  # Both volume pads idle at eight before fast fetch starts.
    callback('initialize')
    emit(0xa5, 0x80, 0x8d, 0xf2, 0x1f, 0xa0, 0)
    label('frame')
    sync_audio()
    emit(0xa2, 2, 0x86, 1, 0x86, 0)
    callback('sync0')
    sync_audio(); callback('sync1')
    sync_audio(); callback('sync2')
    sync_audio()
    if dual:
        # Y is zero. Preload the blank-line counter while preserving the
        # falling VSYNC edge exactly three lines after the rising edge.
        emit(0xa5, 0x80, 0xa2, 32, 0x84, 0)
    else:
        emit(0xa5, 0x80, 0xa2, 0, 0x86, 0)
    callback('sync3')
    blank_loop('vblank', 32, count_loaded=dual)
    sync_audio()  # line 36: fixed player positions, alternate an 8-pixel offset
    emit(0xa5, 0x83, 0x49, 0x80, 0x85, 0x83, 0x85, 0x20,
         0x49, 0x10, 0x85, 0x21)
    if dual:
        emit(0x85, 0x84)  # 3-cycle scratch store keeps RESP0/1 at cycles 32/37.
    else:
        for _ in range(4): emit(0xea)
    emit(0x85, 0x10, 0xea, 0x85, 0x11)
    sync_audio(hmove=True)  # line 37: HMOVE must remain at cycle 8.
    callback('position')
    if dual:
        sync_audio(); callback('last_vblank')
    else:
        blank_loop('last_vblank', 1)
    emit(0x84, 1)
    sync_audio(); callback('first_picture')
    blank_loop('upper_gap', 8)
    emit(0xa2, 16)
    label('title')
    sync_audio()
    if dual:
        draw_title()  # Avoid a 6-cycle JSR before the left playfield deadline.
        # Count rows in spare time on the drawn line, freeing cycles in the
        # following line for its audio callback.
        emit(0xca); target(0xd0,'more_title_rows')
        target(0x4c,'last_title_row')
        label('more_title_rows')
        sync_audio(); emit(0x84, 8); callback('title')
        target(0x4c,'title')
        label('last_title_row')
        sync_audio(); emit(0x84, 8); callback('title_end')
    else:
        target(0x20, 'draw_picture')
        sync_audio(); emit(0x84, 8); callback('title')
        emit(0xca); target(0xd0, 'title')
    blank_loop('middle_gap', 31)
    sync_audio()  # line 111
    emit(0xa0, 0, 0x84, 13, 0x84, 14, 0x84, 15)
    fetch(7, 6); emit(0x85, 7)
    emit(0xa2, ROWS, 0x86, 0x81, 0xa5, 0x83)
    target(0x10, 'field0')
    target(0x4c, 'field1')
    for phase in (0, 1):
        label(f'field{phase}')
        sync_audio()
        for stream, reg in ((0,27),(1,28),(2,27)):
            fetch(stream, reg)
        if dual:
            # Retain DS3 in Y. The scratch store and NOP align the late GRP
            # burst with the single-DAC kernel, after all eight DS3 pixels.
            emit(0xa9, 3, 0xa8, 0xa9, 4, 0xaa, 0xa9, 5, 0x86, 0x84, 0xea)
        else:
            fetch(3, 0x82)
            emit(0xa9, 4, 0xaa, 0xa9, 5, 0xa4, 0x82)
            for _ in range(3): emit(0xea)
        if phase: emit(0x86, 0x84)
        emit(0x84, 28, 0x86, 27, 0x85, 28, 0x85, 27, 0xc6, 0x81)
        target(0xd0, f'field{phase}')
        target(0x4c, 'scope_done')
    label('scope_done')
    if dual:
        emit(0xa0, 0, 0xa2, 39)  # Prepare cleanup and lower gap on the last sprite row.
    sync_audio()
    if not dual:
        emit(0xa0, 0)
    emit(0x84, 27, 0x84, 28, 0x84, 27)
    callback('scope_cleanup')
    blank_loop('lower_gap', 39, count_loaded=dual)
    sync_audio(); emit(0xa2, 2, 0x86, 1); callback('overscan0')
    blank_loop('overscan', 29)
    target(0x4c, 'frame')
    if not dual:
        label('draw_picture')
        draw_title()
        emit(0x60)
    return bytes(code.finish()), dict(code.labels)

def kernel(*, dual=False):
    return assemble(dual=dual)[0]


@lru_cache(maxsize=1)
def _dual_callback_limits():
    # A WSYNC retiring at cycle 76 would stall an entire additional scanline.
    # Compute the true spare cycles at each call site for both alternating fields.
    trace = model_timing(0, assembler=lambda: assemble(dual=True))
    starts = [c//76 for c,reg,v,_ in trace if reg==0 and v==2]
    first, end = starts[0], starts[2]
    calls = {c//76 for c,reg,_,_ in trace if reg==0x1ff3 and first<=c//76<end}
    limits = [0]*262
    for c,reg,_,_ in trace:
        if reg==2 and c//76 in calls:
            line = (c//76-first)%262
            spare = 75-c%76
            limits[line] = min(limits[line],spare) if limits[line] else spare
    return tuple(limits)


def callback_limits(*, dual=False):
    if dual:
        return _dual_callback_limits()
    limits = [45] * 262
    limits[:4] = (53,61,61,51)
    limits[36] = 0
    limits[37] = 56
    limits[39] = 56
    for line in range(48,80,2): limits[line] = 0
    limits[111:192] = [0]*81
    return tuple(limits)

def verify_timing(latency=0, *, dual=False):
    trace = model_timing(latency, assembler=lambda: assemble(dual=dual))
    starts = [c//76 for c,r,v,_ in trace if r==0 and v==2]
    assert set(b-a for a,b in zip(starts,starts[1:])) == {262}
    audio = [c for c,r,_,_ in trace if r==25 and c//76>=starts[0]]
    assert set(b-a for a,b in zip(audio,audio[1:])) == {76}
    limits = callback_limits(dual=dual)
    for first in starts[:2]:
        frame = [e for e in trace if first<=e[0]//76<first+262]
        calls = Counter(c//76-first for c,r,_,_ in frame if r==8179)
        assert calls == Counter(i for i,v in enumerate(limits) if v)
        volumes = [(c//76-first,c%76,r,v) for c,r,v,_ in frame if r in (0x19,0x1a)]
        expected = []
        for line in range(262):
            expected.append((line,5,0x19,6))
            if dual:
                expected.append((line,13 if line==37 else 10,0x1a,6))
        assert volumes == expected
        assert [(c//76-first,c%76) for c,r,_,_ in frame if r==0x2a] == [(37,8)]
        for line in range(48,80,2):
            playfield = [(c%76,r,v) for c,r,v,_ in frame
                         if c//76==first+line and r in (8,13,14,15)]
            cycles = (15,20,25,30,43,48,53) if dual else (16,21,26,31,44,49,54)
            assert playfield == list(zip(cycles,(8,13,14,15,13,14,15),(7,0,1,2,3,4,5)))
        hmp = next(v for _,r,v,_ in frame if r==0x20)
        phase = int(bool(hmp&128))
        assert hmp == (0x90 if phase else 0x10)
        positions=[]
        for player in range(2):
            reset = next(c%76 for c,r,_,_ in frame if r==0x10+player)
            motion = next(v>>4 for _,r,v,_ in frame if r==0x20+player)
            assert reset == 32+5*player
            assert motion <= 3 or motion >= 8
            positions.append(3*reset-63 + (-motion if motion<8 else 16-motion))
        assert positions == [32+8*phase,48+8*phase]
        for line in range(112,192):
            writes = [(c%76,r,v) for c,r,v,_ in frame if c//76==first+line and r in (27,28)]
            # GRP writes take effect one color clock after the 6507 write.
            # Updating the delayed pattern while a copy is shifting can alter
            # even its last pixel. Check all 48 visible bits on each field.
            for i in range(6):
                for bit in range(8):
                    pixel = 68 + 32 + phase*8 + i*16 + bit
                    current, delayed = {27:None,28:None}, {27:None,28:None}
                    for t,r,v in writes:
                        if 3*t+1 <= pixel:
                            other=55-r; delayed[other]=current[other]; current[r]=v
                    assert delayed[27+i%2] == i, (phase,line,i,bit,writes)
    return dict(scanlines=262,audio_writes=262*(2 if dual else 1),scope_rows=80,scope_points=96,
                callback_count=sum(bool(v) for v in limits))

