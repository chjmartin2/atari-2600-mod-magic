"""Random-access 768-point sections, with fixed-length Trace compatibility."""
from dataclasses import dataclass, replace
import struct
from .flex_trace import Geometry

LENGTHS=(48,96,128,192,256,384)

@dataclass(frozen=True)
class SectionGeometry(Geometry):
    @property
    def descriptor_size(self):return 32

@dataclass(frozen=True)
class SectionBook:
    pool: bytes
    fixed_points: int=0
    def __post_init__(self):
        if len(self.pool)!=2160 or self.fixed_points not in (0,*LENGTHS):
            raise ValueError('Sections require a 2,160-byte transformed Trace bank and a supported pattern length.')
    @property
    def geometry(self):return SectionGeometry(2048,self.fixed_points or 192,3)
    def descriptor(self,address):
        def division(n):return n|((65536+n-1)//n)<<16
        return struct.pack('<8I',address,division(self.fixed_points) if self.fixed_points else 0,
                           *(division(n) for n in LENGTHS))


@dataclass(frozen=True)
class CompactSectionBook(SectionBook):
    """Four page modes share a single flash offset in the double-rate decoder."""


def _page_size(mode, points):
    if mode < len(LENGTHS):
        return 3*((points+LENGTHS[mode]-1)//LENGTHS[mode])
    return (points+1)//2 if mode == 6 else points


def expand_compact_pages(data, points):
    """Read one bounded instrument from flash and restore its standard PG packet."""
    pages = (points+767)//768
    pos = 4*((pages+3)//4)
    if len(data) < pos or pages == 0:
        raise ValueError('Truncated compact section directory.')
    payload = pos
    directory = []
    for page in range(pages):
        slot = page % 4
        if slot == 0:
            offset, modes = struct.unpack_from('<HH', data, page)
            if offset != pos:
                raise ValueError('Invalid compact section group offset.')
        mode = (modes >> (4*slot)) & 15
        if mode > 7 or pos-payload >= 8192:
            raise ValueError('Invalid compact section mode or offset.')
        directory.append((mode << 13) | (pos-payload))
        pos += _page_size(mode, min(768, points-768*page))
    if pos > len(data):
        raise ValueError('Truncated compact section payload.')
    return struct.pack(f'<2sH{pages}H', b'PG', pages, *directory) + bytes(data[payload:pos])


def compact_section_packets(prepared):
    result = list(prepared)
    for sid, packet in enumerate(prepared):
        book = packet.trace_book
        if type(book) is not SectionBook or book.fixed_points:
            continue
        pages = (len(packet.pcm)+767)//768
        data = packet.packed
        if data[:4] != struct.pack('<2sH', b'PG', pages):
            raise ValueError('Invalid source section directory.')
        entries = struct.unpack_from(f'<{pages}H', data, 4)
        size = 4*((pages+3)//4)
        directory = bytearray()
        for first in range(0, pages, 4):
            modes = sum((entry >> 13) << (4*i) for i, entry in enumerate(entries[first:first+4]))
            directory.extend(struct.pack('<HH', size+(entries[first]&8191), modes))
        packed = bytes(directory) + data[4+2*pages:]
        if expand_compact_pages(packed,len(packet.pcm)) != data:
            raise ValueError('Compact section packet does not reproduce its source bytes.')
        result[sid] = replace(packet, packed=packed, trace_book=CompactSectionBook(book.pool))
    return result


def _compact_page_address(t, o):
    # On entry r0 is the page number and r7 the unaligned packet address.
    # On exit r6 holds the page mode and r7 points at its selector or PCM data.
    o.shl(4,0,30); o.shr(4,4,30)
    o.shr(0,0,2); o.shl(0,0,2); o.plus(0,0,7)
    o.byte(2,0); o.byte(6,0,1); o.shl(6,6,8); o.plus(7,7,6); o.plus(7,7,2)
    o.byte(6,0,2); o.byte(0,0,3); o.shl(0,0,8); o.plus(6,6,0)
    if len(t.ops)%2:
        t.emit(0x46c0)
    t.emit(0xa000)  # ADR r0, aligned table at PC+4. Music can link in any flash gap.
    t.branch('compact_page_lookup')
    for mode in range(8):
        t.emit(_page_size(mode,768))
    t.label('compact_page_lookup')
    o.cmp(4,0); t.branch('compact_page_ready',0)
    t.label('compact_page_skip')
    o.shl(2,6,29); o.shr(2,2,28); t.rr(0x5a00,2,0,2)  # LDRH r2,[r0,r2]
    o.plus(7,7,2); o.shr(6,6,4); o.sub(4,1); t.branch('compact_page_skip',1)
    t.label('compact_page_ready')
    o.shl(6,6,29); o.shr(6,6,29)


def emit(t,*,cache=False,compact_pages=False,checkpoint=None):
    from .arm_player import Ops
    o=Ops(t);b=t.branch;label=t.label
    mov=lambda d,s:t.emit(0x4600|s<<3|d)
    t.emit(0xB4F4)
    if cache:
        # The unused end of the first scope96 display buffer is cleared on
        # initialization. r4 counts voices 4..1, selecting $0CE0..$0C80.
        # Entry words: sample packet, descriptor, run start, run length,
        # pool index bias, signed gain, waveform pool, transform type.
        t.literal(2,0x40000c60 if cache is True else cache);o.shl(4,4,5);o.plus(2,2,4);o.ld(7,7)
        o.ld(0,2);o.compare(0,7);b('section_miss',1)
        o.ld(0,2,1);o.compare(0,3);b('section_miss',1)
        o.ld(0,2,2);o.minus(0,1,0);o.ld(4,2,3);o.compare(0,4);b('section_miss',2)
        o.ld(0,2,4);o.ld(3,2,7);o.cmp(3,13);b('section_cached_forward',1)
        o.minus(0,0,1);b('section_cached_point')
        label('section_cached_forward');o.plus(0,0,1)
        label('section_cached_point');o.ld(5,2,6);o.ld(2,2,5);b('section_scale')
        label('section_miss')
        if checkpoint:
            # A new quarter-run takes longer than a hit. Return the cartridge
            # bus before starting its page directory and transform walk.
            t.emit(0xb40f);t.call(checkpoint);t.emit(0xbc0f)
        o.st(7,2);o.st(3,2,1);o.st(1,2,7)
        o.mov(0,0);o.st(0,2,3);t.emit(0xB404)
    o.shl(3,3,2);o.shr(3,3,2);o.ld(5,3)
    if not cache:o.ld(7,7)
    o.ld(0,3,1);o.cmp(0,0);b('section_division',1)
    o.shr(0,1,8);t.literal(4,683);t.alu(0x4340,0,4);o.shr(0,0,11)
    o.shl(4,0,1);o.plus(4,4,0);o.shl(4,4,8);o.minus(1,1,4)
    if compact_pages:
        _compact_page_address(t,o)
    else:
        o.shl(0,0,1);o.plus(0,0,7);o.add(0,4)
        o.byte(2,0);o.byte(4,0,1);o.shl(4,4,8);o.plus(2,2,4)
        o.shr(6,2,13);o.shl(2,2,19);o.shr(2,2,19)
        o.byte(0,7,2);o.byte(4,7,3);o.shl(4,4,8);o.plus(0,0,4)
        o.shl(0,0,1);o.add(0,4);o.plus(7,7,0);o.plus(7,7,2)
    o.cmp(6,6);b('section_pcm',2)
    o.shl(0,6,2);o.plus(0,0,3);o.ld(0,0,2)
    label('section_division')
    o.shl(6,0,16);o.shr(6,6,16);o.shr(0,0,16)
    t.alu(0x4340,0,1);o.shr(0,0,16);mov(4,0);t.alu(0x4340,4,6)
    o.compare(1,4);b('section_quotient',2);o.sub(0,1);o.minus(4,4,6)
    label('section_quotient');o.minus(1,1,4)
    o.shl(4,0,1);o.plus(0,0,4);o.plus(0,0,7)
    o.byte(2,0);o.byte(4,0,1);o.shl(4,4,8);o.plus(2,2,4)
    o.byte(4,0,2);o.shl(4,4,16);o.plus(2,2,4)
    o.shr(3,2,20)
    if cache:t.emit(0xB408)
    o.cmp(3,13);b('section_forward',1)
    o.sub(6,1);o.minus(1,6,1);o.add(6,1)
    label('section_forward');o.shr(4,6,2)
    o.shl(0,2,21);o.shr(0,0,21);o.plus(0,0,1)
    t.literal(7,2048);o.plus(7,7,5)
    o.shl(6,3,2);o.plus(6,6,7);o.add(6,48)
    o.shr(2,2,11)
    label('section_join');o.compare(1,4);b('section_point',3)
    o.minus(1,1,4);o.add(6,1)
    o.shl(3,2,29);o.shr(3,3,28);o.plus(3,3,7);t.mem(0x8800,3,3)
    o.plus(0,0,3);o.shr(2,2,3);o.add(7,16);b('section_join')
    label('section_point')
    if cache:
        # The generic decoder now knows the actual quarter-run boundaries.
        # A forward hit maps to bias + phase, and transform 13 to bias - phase.
        # The final mask preserves wrap in the 2,048-point waveform pool.
        t.emit(0xBC08);t.emit(0xBC04);o.ld(7,2,7);o.st(3,2,7)
        o.cmp(3,13);b('section_missed_forward',1)
        o.plus(3,7,1);o.minus(3,3,4);o.add(3,1);o.st(3,2,2)
        o.plus(3,0,7);b('section_remember')
        label('section_missed_forward');o.minus(3,7,1);o.st(3,2,2);o.minus(3,0,7)
        label('section_remember');o.st(3,2,4);o.st(4,2,3);o.st(5,2,6)
        o.mov(3,0);t.rr(0x5600,3,6,3);o.st(3,2,5);mov(2,3)
    label('section_scale');o.shl(0,0,21);o.shr(0,0,21);t.rr(0x5600,0,5,0)
    if not cache:o.mov(3,0);t.rr(0x5600,2,6,3)
    t.alu(0x4340,0,2);t.shift(0x1000,0,0,4);b('section_done')
    label('section_pcm')
    if cache:t.emit(0xBC04)
    o.cmp(6,7);b('section_pcm4',1)
    t.rr(0x5600,0,7,1);b('section_done')
    label('section_pcm4');o.shr(0,1,1);o.plus(0,0,7);o.byte(0,0)
    o.shl(1,1,31);b('section_low',10);o.shr(0,0,4)
    label('section_low');o.shl(0,0,28);o.shr(0,0,28);o.sub(0,8);o.shl(0,0,4)
    label('section_done');t.emit(0xBCF4)
