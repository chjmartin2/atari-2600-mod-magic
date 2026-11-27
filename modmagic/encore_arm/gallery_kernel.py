"""Paired 31 kHz playfield kernel with per-scanline ink and optional separate geometry."""
from itertools import product
from struct import pack_into

def assemble(background, reflect, *, separate_masks=False, row_reflection=False, scope_grid=False):
    if scope_grid:
        from .grid_kernel import assemble_grid
        return assemble_grid(background)
    ram=bytearray()
    qmid, pfirst = 0xfc, 0xfd
    def emit(*values): ram.extend(values)
    emit(0x8d,0xf3,0x1f)                    # CALLFN ends at cycle 0 of Q
    emit(0xea,0xea,0x86,25,0x84,26)         # Q audio at 7,10
    operands=[]
    for register in (8,13,14,15):
        operands.append(0x81+len(ram))
        if row_reflection and register==13:
            emit(0xa0,0,0x84,register)      # keep PF0 and its unused low bits in Y
        else:
            emit(0xa9,0,0x85,register)      # ink at 15, geometry at 20,25,30
    emit(0xa5,qmid,0x4a,0xaa,0x69,0)
    # STY CTRLPF takes the old three-cycle BIT slot before the right half.
    # PF0 bit 0 selects reflection for this pair of lines. Audio timing is identical.
    if row_reflection: emit(0x84,10)
    else: emit(0x24,0x80)
    emit(0x86,25,0x85,26)
    emit(0xa5,operands[0],0x0a,0x85,0)     # ink bit 0 carries sync through Q0
    emit(0xa5,pfirst,0x4a,0xaa,0x69,0)
    if separate_masks:
        emit(0xa8,0x4c,0,0xf5)  # Y holds the second DAC; enter ROM at Q70
    else:
        emit(0x85,2,0xea,0xea,0x86,25,0x85,26,0x4c,0,0xf5)
    heads=[(0x80,operands)]
    if separate_masks:
        # Most scope spans occupy a single PF byte. Clear all P registers in
        # RIOT as the reflected Q beam retires them, then fetch only that byte.
        late=len(ram)
        heads.append((0x80+late,[address+late for address in operands]))
        vsync=ram.index(bytes((0xa5,operands[0],0x0a,0x85,0)))
        emit(*ram[:vsync])
        emit(0xa9,0,0x85,0,0xea)                       # Q55; Q0 uses the full head
        emit(0xa5,pfirst,0x4a,0xaa,0x69,0,0xa8)         # Q66
        emit(0xa9,0,0x85,15,0x85,14,0x85,13,0x4c,0,0) # Q71, Q74, P1
        assert len(ram)<=qmid-0x80
    rom=bytearray()
    def op(*values): rom.extend(values)
    op(0x78,0xd8,0xa2,0xff,0x9a,0xa9,0xff,0x8d,0xf2,0x1f)
    op(0xa9,0,0xa2,0x2c,0x95,0x40,0xca,0x10,0xfb)
    op(0xa9,2,0x85,1,0xa9,background,0x85,9,0xa9,int(reflect),0x85,10,0xa2,len(ram)-1)
    copy=len(rom)
    op(0xbd,0,0,0x95,0x80,0xca,0x10,0xf8)
    op(0xa9,0,0x8d,0xf1,0x1f,0x8d,0xf1,0x1f,0xa9,0xa7,0x8d,0xf0,0x1f,
       0xa0,0xff,0x8c,0xf3,0x1f,0xa9,0,0x8d,0xf2,0x1f,
       0x8c,0xf3,0x1f,0xa9,10,0xf0,0xf9)
    op(0xa9,0x48,0x29,15,0xaa,0x85,2,0xea,0xea,0x86,25,0x85,26)
    if separate_masks: op(0x24,0x80,0xea,0xea)  # align first P dispatch with steady state
    op(0x4c,0,0xf5)
    bootstrap_target=len(rom)-2
    pack_into('<H',rom,copy+1,0xf400+len(rom))
    ram_image=len(rom)
    rom.extend(ram)
    rom.extend(bytes(256-len(rom)))
    if separate_masks:
        # On a reflected Q line PF2 finishes before PF1. Replace each after
        # its right-hand pixels; PF0 is installed at P20 before the left edge.
        op(0xa9,14,0x85,15,0xa9,13,0x85,14)  # Q75, P4
        op(0x86,25,0x84,26)                    # P7, P10
        op(0xa9,6,0x85,8,0xa9,12,0x85,13)     # P15 ink, P20 PF0
        pack_into('<H',rom,bootstrap_target,0xf400+len(rom))
    op(0x4c,0,0)
    if separate_masks:
        pack_into('<H',rom,ram_image+len(ram)-2,0xf400+len(rom))
        op(0x86,25,0x84,26,0x4c,0,0)   # late entry at P4; DAC P7/P10, dispatch P13
    handlers=[]
    for mode,(head,operands),reg in product(range(4 if separate_masks else 1),heads,(8,0,1)):
        if mode and reg!=8:
            handlers.append(0)  # Sync transitions always select the full head.
            continue
        handlers.append(0xf400+len(rom))
        if mode: op(0xa9,6,0x85,8,0xa9,11+mode,0x85,12+mode)
        if not separate_masks: op(0xa9,6,0x85,reg)
        for stream,dest in zip((7,8,9),operands[1:]):
            if separate_masks and reg!=8 and stream==7:
                op(0xa9,6,0x85,reg)  # border only; regular handler stages first visible PF0
            else: op(0xa9,stream,0x85,dest)
        op(0xa2,0,0xa0,1)
        if not separate_masks: op(0xea)
        op(0x86,25,0x84,26)   # P audio at 45,48
        op(0xa2,2,0xa0,3,0xa9,4,0x85,qmid,0xa9,5,0x85,pfirst)
        op(0xa9,11,0x85,operands[0],0xa9,0xff,0x4c,head,0x40)
    return bytes(rom),handlers
