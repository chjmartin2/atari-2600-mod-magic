"""Scanline-locked NTSC kernels for the 131- and 262-sample modes."""
from build_demo import Kernel
from .raster import IDLE, PF0, PF1, PF2, REGISTERS, schedule
from . import classic


def lower_kernel(rate, *, sprite_scope=False, continuous=False, classic_colors=None):
    if rate not in (1, 2):
        raise ValueError("Expected half or normal rate.")
    k = Kernel()
    e, tag, jump = k.emit, k.label, k.target
    call = (0x8c, 0xf3, 0x1f)

    def fetch(ds, register):
        return (0xa9, ds, 0x85, register)

    position, after_position, sprite_row, after_sprite, playfield_row = range(8, 13)

    def pause(cycles):
        if cycles % 2:
            e(0x24, 0x80)  # BIT RIOT RAM, three cycles.
            cycles -= 3
        e(*((0xea,) * (cycles // 2)))

    def line(even, slot):
        if slot == after_position:
            # The previous line strobed HMOVE at cycle two of this line.
            if rate == 2:
                e(0x86, 0x19, 0xea, 0x85, 0x1a)  # Keep DAC at cycles 5/10.
            e(*call)
            return
        e(0x85, 2)  # WSYNC
        if rate == 2 or even:
            if slot == after_sprite:
                e(*fetch(13, 0x19), *fetch(13, 0x1a))
            else:
                e(*fetch(0, 0x19), *fetch(1, 0x1a))
        if slot == position:
            e(*fetch(12, 0x20), *fetch(12, 0x21))
            pause(9)
            e(0x85, 0x10, 0xea, 0x85, 0x11)  # RESP0/1 at 32/37.
            if rate == 2:
                e(0xa9, 13, 0xaa, 0xa9, 13)  # Next line's audio in X/A.
                pause(32)
            else:
                pause(38)
            e(0x85, 0x2a)  # Deliberately runs through horizontal blank.
            return
        if slot == sprite_row:
            # At x32 and x40 we can rewrite both players between their
            # three hardware copies without changing any in-progress copy.
            pause(7)
            e(*fetch(12, 0x1b), *fetch(12, 0x1c))  # Cycles 22 and 27.
            pause(8)
            e(*fetch(12, 0x1b))                    # 40
            for register in (0x1c, 0x1b, 0x1c):
                e(0xa9, 12, 0x8d, register, 0)  # Absolute stores at 46/52/58.
            e(0xa0, 0, 0x84, 0x1b, 0x84, 0x1c)  # Clear after each last copy.
            return
        if slot == after_sprite:
            e(0xa0, 0xff, *call)
            return
        if slot == playfield_row:
            e(*fetch(12, REGISTERS[PF0]), *fetch(13, REGISTERS[PF1]), *fetch(14, REGISTERS[PF2]))
            e(*call)
            return
        if slot != IDLE:
            if classic_colors:
                e(*fetch(classic.STREAMS[slot], classic.REGISTERS[slot]))
            else:
                e(*fetch(9, REGISTERS[slot]))
        e(*call)

    def scope_band(name, dense):
        # Each piece of the waveform covers four scanlines. At half rate
        # there's enough time to draw it again on the third scanline.
        # At normal rate the ARM enables the extra stripe when its FIFO
        # has enough queued audio at the start of the visible band.
        repeat = (sprite_row, after_sprite) if dense else (sprite_row, after_sprite, IDLE, IDLE)
        e(0xa2, 96 // len(repeat))
        tag(name)
        for i, slot in enumerate(repeat):
            line(i % 2 == 0, slot)
        e(0xca)
        jump(0xd0, name)

    e(0x78, 0xd8, 0xa2, 0xff, 0x9a, 0xa9, 0xff, 0x8d, 0xf2, 0x1f)
    e(0xa9, 0, 0xa2, 0x2c)
    tag('clear')
    e(0x95, 0x40, 0xca)
    jump(0x10, 'clear')
    e(0xa9, 2, 0x85, 1)
    if classic_colors:
        bg, trace = classic_colors
        e(0xa9, bg, 0x85, 9, 0xa9, trace, 0x85, 8)
    else:
        e(0x85, 0x0a)
    if sprite_scope:
        e(0xa2, 6, 0x86, 4, 0x86, 5)  # Triple, medium-spaced player copies.
    e(0xa9, 0, 0x8d, 0xf1, 0x1f, 0x8d, 0xf1, 0x1f)
    e(0xa9, 0xa7, 0x8d, 0xf0, 0x1f, 0xa0, 0xff, *call)
    e(0xa9, 0, 0x8d, 0xf2, 0x1f)
    tag('frame')
    slots = [entry & 7 for entry in classic.schedule()] if classic_colors else [slot for slot, _ in schedule()]
    if sprite_scope:
        slots[30:32] = (position, after_position)
    pos = 0
    while pos < len(slots):
        if continuous and pos == 116:
            e(0xa2, 48)
            tag('continuous_rows')
            line(True, playfield_row)
            line(False, playfield_row)
            e(0xca)
            jump(0xd0, 'continuous_rows')
            line(True, playfield_row)  # Clear the playfield on line 212.
            pos = 213
            continue
        if sprite_scope and pos == 116:
            if rate == 2:
                e(0xa9, 14)  # A stable one-byte datastream for this field.
                jump(0xf0, 'sparse')
            scope_band('dense_rows', True)
            if rate == 2:
                jump(0x4c, 'after_band')
                tag('sparse')
                scope_band('sparse_rows', False)
                tag('after_band')
            pos = 212
            continue
        # Reuse the repeated blank or PF0/PF1/PF2/idle pattern. Only loop
        # after an idle display line to leave enough time for the ARM return.
        span, reps = 1, 1
        # Keep a repeated blank-line pattern from straddling the entrance
        # to the frame's independently selected sprite routine.
        section = slots[:116] if (sprite_scope or continuous) and pos < 116 else slots
        for length in ((2, 4, 12) if classic_colors else (2, 4)):
            block = section[pos:pos+length]
            if len(block) != length or block[-1] != IDLE:
                continue
            count = 1
            while section[pos+count*length:pos+(count+1)*length] == block:
                count += 1
            if count >= 3 and count*length > reps*span:
                span, reps = length, count
        if reps > 1:
            name = f'lines_{pos}'
            e(0xa2, reps)
            tag(name)
        for offset in range(span):
            line((pos+offset)%2 == 0, slots[pos+offset])
        if reps > 1:
            e(0xca)
            if span == 12:
                jump(0xf0, name + '_end')
                jump(0x4c, name)
                tag(name + '_end')
            else:
                jump(0xd0, name)
        pos += span*reps
    jump(0x4c, 'frame')
    return k.finish()
