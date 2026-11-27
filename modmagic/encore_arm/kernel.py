"""Assemble the NTSC 6507 display and dual-volume sample writer."""

import hashlib
import struct

from build_demo import DRIVER_HASH, Kernel
from .raster import REGISTERS
from . import classic


def riot_driver(driver, *, sprite_scope=False, gallery=False):
    """Teach the pinned CDFJ+ dispatcher to release the bus during RAM calls."""
    if hashlib.sha256(driver).hexdigest() != DRIVER_HASH:
        raise ValueError("RIOT mode requires the pinned 2 KiB Harmony driver")
    out = bytearray(driver)

    def replace(offset, old, new):
        if struct.unpack_from("<I", out, offset)[0] != old:
            raise ValueError(f"unexpected CDFJ+ instruction at {offset:#x}")
        struct.pack_into("<I", out, offset, new)

    def branch(src, dest, cond=14):
        return (cond << 28) | 0x0A000000 | (((dest - src - 8) // 4) & 0xFFFFFF)

    if gallery:
        replace(0x350, 0x135200A9, 0x135200A0)  # LDY fast fetch
    if sprite_scope or gallery:
        # CDFJ+ reserves these comparison slots for optional LDX/LDY fast
        # fetch. Enable LDX in the first slot. This costs no extra bus clocks.
        replace(0x34C, 0x135200A9, 0x135200A2)

    # R4 is the actual address on the 6507 bus immediately after CALLFN.
    # The stock path forces A12 high and drives $EA while the ARM is busy.
    # Keep the physical A12 and tri-state the GPIO data bus for a RAM caller.
    replace(0x524, 0xE3844A01, 0xE1A00000)  # NOP
    replace(0x52C, 0xE35D0000, 0xE3140A01)  # TST R4,#$1000
    # The stock driver also injects JMP <return> after a call. A RAM caller
    # already controls its PC. Resume the normal bus watcher directly on
    # that path. Keep the original injected JMP for a cartridge ROM caller.
    replace(0x5AC, 0xE3A0304C, branch(0x5AC, 0x734))
    replace(0x734, 0xDEADC0DE, 0xE3140A01)  # TST R4,#$1000
    replace(0x738, 0xDEADC0DE, branch(0x738, 0x5BC, cond=0))
    replace(0x73C, 0xDEADC0DE, 0xE3A0304C)  # MOV R3,#$4c
    replace(0x740, 0xDEADC0DE, branch(0x740, 0x5B0))
    return bytes(out)


def riot_kernel(*, sprite_scope=False, full_playfield=False, free_padding=None, classic_colors=None, classic_cycle=False,
                straight_bar=False, aligned_rows=False, center_vu=False, reflect=False):
    """2x with 57 complete bus-idle cycles per scanline after CALLFN."""
    k = Kernel()
    emit, label, jump = k.emit, k.label, k.target
    # The complete time-critical thread lives in real RIOT RAM. Three bytes
    # are modified by the 6507, only while their instructions are inactive.
    base, packed = 0x80, 0xC0
    ram = bytearray()
    ram.extend((0x8C, 0xF3, 0x1F))  # STY CALLFN, last bus cycle at 32
    # Decode the midpoint while the ARM starts its next job. Decimal mode
    # is off. Carry from LSR supplies the upper DAC's odd-level correction.
    ram.extend((0x4A, 0xAA, 0x69, 0, 0xEA, 0xEA))  # ten cycles
    ram.extend((0x86, 0x19, 0x85, 0x1A))  # midpoint writes at 45 and 48
    midpoint_end = len(ram)
    ram.extend((0xA5, packed, 0x29, 0xE0))  # next register in high bits
    change_jump = len(ram) + 1
    ram.extend((0x85, 0))
    # The two DAC nibbles for level L are floor(L/2) and ceil(L/2).
    # LSR preserves the odd bit in carry until the ADC. Expansion takes
    # place during the ARM job, saving two cart instructions on every line.
    ram.extend((0xA5, packed, 0x29, 31, 0x4A))
    set_lo = len(ram) + 1
    ram.extend((0x85, 0, 0x69, 0, 0x85, 0, 0x85, 2))
    first = base + len(ram)
    ram.extend((0xA2, 8, 0xA9, 8))       # first pair catches the beam at 7/10
    ram.extend((0x86, 0x19, 0x85, 0x1A))
    dest = base + len(ram) + 1
    ram.extend((0x4C, 0, 0))
    ram[change_jump] = dest
    ram[set_lo] = first + 1
    ram[set_lo + 4] = first + 3

    if aligned_rows:
        # Slots 3 and 4 receive the new PF0 and PF1 one line apart. Keep
        # them in RIOT RAM until the beam has passed each register's LAST
        # pixel on the right half of the old row. Slot 5 then writes PF2
        # before its FIRST pixel on the new row. Both halves change together.
        assert base + len(ram) <= packed
        ram.extend(bytes(packed + 1 - (base + len(ram))))
        stage_line = base + len(ram)
        # Same CALLFN and midpoint sample writes as the normal RAM routine.
        ram.extend(ram[:midpoint_end])
        ram.extend((0xA5, packed, 0x29, 31, 0x4A, 0xAA))  # next low DAC in X, odd bit in carry
        staged_pf0 = base + len(ram) + 1
        ram.extend((0xA9, 0, 0x85, 13))                   # patched LDA immediate, PF0 at 62
        ram.extend((0x8A, 0x69, 0))                        # recover next high DAC in A
        staged_pf1 = base + len(ram) + 1
        ram.extend((0xA0, 0, 0x84, 14, 0x85, 2))          # patched LDY immediate, PF1 at 71, WSYNC at 74
        ram.extend((0xA0, 0xFF, 0xEA, 0x86, 25, 0x85, 26))  # first sample at 7/10
        ram.extend((0x4C, 5 << 5, 0))                     # row always ends with slot 5
        commit_page = len(ram) - 1
        assert base + len(ram) <= 0x100

    emit(0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xA9, 0xFF, 0x8D, 0xF2, 0x1F)
    emit(0xA9, 0, 0xA2, 0x2C)
    label("clear")
    emit(0x95, 0x40, 0xCA)
    jump(0x10, "clear")
    # Score mode chooses COLUP0/1 for the two playfield halves. Illuminating
    # alternate halves gives a continuous 40-column trace in two fields.
    emit(0xA9, 2, 0x85, 1)
    if classic_colors:
        bg, trace = classic_colors
        emit(0xA9, bg, 0x85, 9, 0xA9, trace, 0x85, 8)
        if reflect:emit(0xa9,0x41,0x29,1,0x85,10)
    else:
        emit(0x85, 0x0A)
    if sprite_scope:
        emit(0xA2, 6, 0x86, 4, 0x86, 5)  # Three medium-spaced copies per player.
    emit(0xA2, len(ram) - 1)
    label("copy")
    emit(0xBD)
    source_pointer = len(k.code)
    emit(0, 0, 0x95, base, 0xCA)
    jump(0x10, "copy")
    emit(0xA9, 0, 0x8D, 0xF1, 0x1F, 0x8D, 0xF1, 0x1F)
    emit(0xA9, 0xA7, 0x8D, 0xF0, 0x1F, 0xA0, 0xFF, 0x8C, 0xF3, 0x1F)
    emit(0xA9, 0, 0x8D, 0xF2, 0x1F)
    # Mount, indexed sample reads and initial mixing happen while the screen
    # is blank. These callbacks originate in ROM and use normal CDFJ+ stalls.
    label("warmup")
    emit(0x8C, 0xF3, 0x1F, 0xA9, 10)
    jump(0xF0, "warmup")
    # Synchronize after entering RAM so the very first line has steady-state
    # timing. The RAM STA preceding the first sample is the WSYNC.
    emit(0x4C, first - 2, 0)
    source = len(k.code)
    emit(*ram)
    struct.pack_into("<H", k.code, source_pointer, 0xF400 + source)

    def pad_to(end):
        # The instruction immediately preceding every padding run is an
        # unconditional jump. These bytes are available to the flash-only
        # player even though the surrounding 6507 branch targets are fixed.
        if free_padding is not None and end > len(k.code):
            free_padding.append((len(k.code), end))
        while len(k.code) < end:
            emit(0xEA)

    pad_to((len(k.code) + 255) & ~255)
    page = (0xF400 + len(k.code)) >> 8
    k.code[source + dest - base + 1] = page
    if aligned_rows:
        k.code[source + commit_page] = page
    for slot, target in enumerate(classic.REGISTERS if classic_colors else REGISTERS):
        # First cartridge access is the opcode fetch at cycle 14. Branches,
        # read-modify-writes and page-cross dummy reads are absent here.
        if sprite_scope and slot == 6:
            emit(0x4C, 0, 0)  # CDFJ+ FASTJUMP, selected on the preceding callback.
        else:
            # Full-screen artwork uses its own stream, independent of beam sync.
            stream = (6, 7)[slot] if full_playfield and slot < 2 else 9
            if classic_colors:
                stream = classic.STREAMS[slot]
                if center_vu and slot in (1,7):
                    stream,target=9,(1 if slot==1 else 10)
                if aligned_rows and slot in (3, 4):
                    target = staged_pf0 if slot == 3 else staged_pf1
                if straight_bar and slot == 6:
                    stream, target = 8, 9  # One COLUBK write before the visible pixels.
                elif classic_cycle and slot == 6:
                    stream, target = 8, 8  # DS8 delivers the ink to COLUPF in the idle slot.
            emit(0xA9, stream)
            if target is None:
                emit(0x24, base)
            else:
                emit(0x85, target)
            emit(0xA9, 0, 0x85, packed)
            emit(0xA9, 4, 0x4C, stage_line if aligned_rows and slot == 4 else base, 0)
        pad_to((len(k.code) + 31) & ~31)
    if sprite_scope:
        # Odd field, centered eight pixels to the right of the even field.
        assert 0xF400 + len(k.code) == 0xF600
        emit(0xA9, 12, 0x8D, 0x1B, 0, 0xA9, 12, 0x85, 0x1C)  # GRP0/1 at 22/27
        emit(0xA9, 13, 0xAA, 0xA9, 13, 0xA8)  # Split midpoint DAC in X and Y.
        emit(0xA9, 12, 0x85, 0x1B, 0xA9, 12)  # GRP0 at 40. Preload fourth group.
        emit(0x86, 0x19, 0x84, 0x1A, 0x85, 0x1C)  # AUDV0/1 at 45/48, GRP1 at 51.
        emit(0xA9, 12, 0x85, 0x1B, 0xA9, 12, 0x85, 0x1C)  # Final copies at 56/61.
        emit(0xA0, 0, 0x84, 0x1B, 0xA9, 13, 0x84, 0x1C, 0xAA, 0xA9, 13)
        # End cycle 75. Let the beam wrap. The next cartridge read stays
        # outside any ARM job. BIT + NOP reaches cycle four of the next line.
        emit(0x24, base, 0xEA, 0x86, 0x19, 0x85, 0x1A)
        jump(0x4C, "sprite_recover")

        pad_to(0x240)
        assert 0xF400 + len(k.code) == 0xF640
        # RESP0/1 at 32/37 and HMOVE at cycle three of the following
        # blanked line. DS12 supplies 1/0 or -7/-8 color clocks of motion.
        emit(0xA9, 12, 0x85, 0x20, 0xA9, 12, 0x85, 0x21)
        emit(0xA2, 13, 0x8E, 0x10, 0, 0xA9, 13, 0x85, 0x11, 0xA8, 0x24, base)
        emit(0x86, 0x19, 0x84, 0x1A)
        emit(0xA9, 13, 0xAA, 0xA9, 13, 0x85, 2)
        emit(0x85, 0x2A, 0x8E, 0x19, 0, 0x85, 0x1A)
        jump(0x4C, "sprite_recover")
        label("sprite_recover")
        emit(0xA0, 0xFF, 0x24, base, 0xA9, 0, 0x85, packed,
             0xA9, 4, 0x4C, base, 0)
        pad_to(0x280)
        assert 0xF400 + len(k.code) == 0xF680
        # Even field. Load the midpoint directly into X, so both central
        # graphics stores finish before the sample at cycles 45 and 48.
        emit(0xA9, 12, 0x85, 0x1B, 0xA9, 12, 0x85, 0x1C)
        emit(0xA2, 13, 0xA9, 13, 0xA8)  # C32
        emit(0xA9, 12, 0x85, 0x1B, 0xA9, 12, 0x85, 0x1C)
        emit(0x86, 0x19, 0x84, 0x1A)
        emit(0xA9, 12, 0x85, 0x1B, 0xA9, 12, 0x85, 0x1C)
        # Align both cleanup paths at cycle 61.
        emit(0x24, base)
        emit(0xA0, 0, 0x84, 0x1B, 0xA9, 13, 0x84, 0x1C, 0xAA, 0xA9, 13)
        emit(0x24, base, 0xEA, 0x86, 0x19, 0x85, 0x1A)
        jump(0x4C, "sprite_recover")
        pad_to(0x2C0)
        assert 0xF400 + len(k.code) == 0xF6C0
        # Draw an entire asymmetric playfield row. Its two halves can use
        # different bits, with PF writes at 21/26/31 and 42/53/58.
        emit(0xA9, 12, 0x85, 13, 0xA9, 12, 0x85, 14, 0xA9, 12, 0x85, 15)
        emit(0xA2, 13, 0xA9, 13, 0xA8, 0xA9, 12, 0x85, 13)
        emit(0x86, 25, 0x84, 26)
        emit(0xA9, 12, 0x85, 14, 0xA9, 12, 0x85, 15)
        # Clear each third after its last pixel. The final clear at cycle
        # three of the following line leaves the normal DAC pair at 7/10.
        emit(0xA0, 0, 0xA2, 13, 0xA9, 13, 0x84, 13, 0x84, 14, 0x85, 2)
        emit(0x84, 15, 0x8E, 25, 0, 0x85, 26)
        jump(0x4C, "sprite_recover")
    return k.finish()
