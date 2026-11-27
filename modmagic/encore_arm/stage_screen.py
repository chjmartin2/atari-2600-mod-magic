"""Fixed 4 KiB NTSC 'READY' program used after the Encore stages a sample bank.

BIOS 1.06 maps the first 4 KiB of a 512 KiB .BIN as a 4K cartridge when the
3F detection signature (85 3F) occurs fewer than twice in this window.
The file packer fills bytes 0:32 with its ARM-readable song header.
"""
import struct

FONT = {
    'R': ('110','101','110','101','101'),
    'E': ('111','100','110','100','111'),
    'A': ('010','101','111','101','101'),
    'D': ('110','101','101','101','110'),
    'Y': ('101','101','010','010','010'),
}

def make_stage_page():
    page = bytearray(4096)
    entry = 0xf200
    code = bytearray()
    labels = {}
    branches = []
    def emit(*values):
        code.extend(values)
    def label(name):
        labels[name] = len(code)
    def branch(condition, destination):
        emit(condition, 0)
        branches.append((len(code)-1, destination))
    def lines(count, name):
        emit(0xa2, count)                    # LDX #line count
        label(name)
        emit(0x85, 0x02, 0xca)               # STA WSYNC / DEX
        branch(0xd0, name)                   # BNE
    def pf_off():
        emit(0xa9,0,0x85,0x0d,0x85,0x0e,0x85,0x0f)
    # No storage or mapper access occurs in this program. Init only the
    # TIA registers it uses, including sprites a previous game left on.
    emit(0x78,0xd8,0xa2,0xff,0x9a,0xa9,0)
    for reg in (0x00,0x04,0x05,0x0a,0x0d,0x0e,0x0f,0x15,0x16,0x17,0x18,
                0x19,0x1a,0x1b,0x1c,0x1d,0x1e,0x1f,0x25,0x26,0x27):
        emit(0x85,reg)
    emit(0xa9,0xc6,0x85,0x09,                # green background
         0xa9,0x0e,0x85,0x08,                # white playfield
         0xa9,2,0x85,1,0x85,2)
    label('frame')
    emit(0xa9,2,0x85,0)
    lines(3,'sync')
    emit(0xa9,0,0x85,0)
    lines(37,'vblank')
    emit(0xa9,0,0x85,1)
    pf_off()
    lines(66,'top')
    emit(0xa0,0)                              # LDY #0
    label('row')
    for n, reg in enumerate((0x0d,0x0e,0x0f)):
        address = 0xf400 + n*5
        emit(0xb9, address&255,address>>8,0x85,reg)
    lines(12,'stretch')
    emit(0xc8,0xc0,5)                         # INY / CPY #5
    branch(0xd0,'row')
    pf_off()
    lines(66,'bottom')
    emit(0xa9,2,0x85,1)
    lines(30,'overscan')
    restart = entry + labels['frame']
    emit(0x4c,restart&255,restart>>8)
    for off, destination in branches:
        distance=labels[destination]-(off+1)
        assert -128 <= distance < 128
        code[off]=distance & 255
    assert len(code) < 512
    for row in range(5):
        dots = ('0'.join(FONT[c][row] for c in 'READY')).ljust(20,'0')
        page[0x400+row]=int(dots[:4][::-1],2)<<4
        page[0x405+row]=int(dots[4:12],2)
        page[0x40a+row]=int(dots[12:20][::-1],2)
    page[0x200:0x200+len(code)] = code
    struct.pack_into('<HHH', page, 0xffa, entry, entry, entry)
    assert page[:32]==bytes(32) and page.count(b'\x85\x3f')==0
    return bytes(page)

