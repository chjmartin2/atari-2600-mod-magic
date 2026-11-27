"""Pack random-access VQ16 banks in the original Harmony single-scope ROM."""
from dataclasses import dataclass, field, replace
import hashlib
import json
import struct

from .arm_player import EVENTS, TABLE
from .convert import Settings, SampleSettings, _build_rom, compile_events, prepare
from .event_codec import HEADER as EVENT_HEADER, TAG as EVENT_TAG, information, encode as encode_events
from .sample_codec import BLOCK, HEADER, decode
from .trace_codec import FORMAT as TRACE_FORMAT, HEADER as TRACE_HEADER
from .trace_codec import TRANSFORM_HEADER, TRACE_FORMATS
from .flex_trace import TAG as FLEX_TAG, WideGeometry
from .section_trace import SectionBook

ROM_SIZE = 32768
KERNEL_ORIGIN = 0x0c00
PALETTE_ORIGIN = 0x1000
SCOPE_TABLE_END = 0x2150  # includes the 80-byte scope-window table


class BudgetError(ValueError):
    """The payload does not fit the requested graphics reserve."""


@dataclass
class Layout:
    books: dict
    pointers: list
    blobs: list
    end: int
    reclaimed: int
    limit: int
    tagged: bool = False
    keep_title: bool = False
    flex_pools: dict = field(default_factory=dict)
    flex_descriptors: dict = field(default_factory=dict)


def layout(prepared, event_bytes, *, graphics_reserve=0, reclaim=True, allow_overflow=False,
           waveform_bank=b'', scope_table_end=SCOPE_TABLE_END, kernel_bytes=None, compact_scope96=False,
           free_ranges=None):
    from .kernel_audio import kernel
    if type(graphics_reserve) is not int or graphics_reserve < 0:
        raise ValueError('Graphics reserve must be a nonnegative byte count.')
    top = (EVENTS + event_bytes + 3) & ~3
    # Reserve from the starts of the gaps, where graphics code and tables
    # can extend into them. Keep allocations out of the other CDFJ+ areas.
    holes = [
        [KERNEL_ORIGIN + (len(kernel(simple=True)) if kernel_bytes is None else kernel_bytes), PALETTE_ORIGIN],
        [scope_table_end, TABLE],
        [TABLE + 32 * 16, EVENTS],
    ] if reclaim else []
    if compact_scope96:
        # The fixed 2 KiB CDFJ+ driver ends at $0800. Scope96's 6507 kernel
        # starts at $0c00. The four palette pages end at $1400 and the reset
        # vectors start at $17f4. Keep the final four padding bytes as well.
        holes.extend(([0x0800,0x0c00],[0x1400,0x17f0]))
    if free_ranges is not None:
        # The 2x player links its firmware independently and supplies its
        # real free flash intervals with the score and lookup table removed.
        holes=[list(interval) for interval in free_ranges]
        top=holes.pop()[0] if holes and holes[-1][1]==ROM_SIZE else ROM_SIZE
    for hole in holes:
        count = min(graphics_reserve, hole[1] - hole[0])
        hole[0] += count
        graphics_reserve -= count
    limit = ROM_SIZE - graphics_reserve
    blobs = []
    reclaimed = 0

    def store(data, alignment=1):
        nonlocal top, reclaimed
        if compact_scope96:
            # Immutable streams may be an interior slice of another sample.
            for address,blob in blobs:
                index=blob.find(data)
                while index>=0:
                    if (address+index)%alignment==0:
                        return address+index
                    index=blob.find(data,index+1)
        order=sorted(holes,key=lambda slot:slot[1]-slot[0]) if compact_scope96 else holes
        for hole in order:
            start = (hole[0] + alignment - 1) & -alignment
            if len(data) <= hole[1] - start:
                hole[0] = start + len(data)
                reclaimed += len(data)
                break
        else:
            start = (top + alignment - 1) & -alignment
            top = start + len(data)
        blobs.append((start, data))
        return start

    headers = dict.fromkeys(TRACE_FORMATS, TRANSFORM_HEADER)
    headers.update({16: HEADER, TRACE_FORMAT: TRACE_HEADER})
    flex = [p.trace_book for p in prepared if p.trace_book is not None]
    # Section decoders read halfword skip offsets after the waveform bytes.
    section_pools = {book.pool for book in flex if isinstance(book, SectionBook)}
    if compact_scope96:
        # Place containers before the objects they can share. Keep each
        # object's strongest actual read-alignment requirement.
        static={}
        for sample in prepared:
            head=headers.get(sample.bits,0)
            if head:
                data=sample.packed[:head]
                static[data]=max(static.get(data,1),2 if sample.bits in TRACE_FORMATS else 1)
            book=sample.trace_book
            if book is not None and not isinstance(book.geometry,WideGeometry):
                static[book.pool]=max(static.get(book.pool,1),2 if book.pool in section_pools else 1)
            data=sample.packed[head:]
            static[data]=max(static.get(data,1),2 if sample.bits>=256 else 1)
        if waveform_bank:
            static.setdefault(waveform_bank,1)
        for data in sorted(static,key=lambda data:(-len(data),-static[data],data)):
            store(data,static[data])
    formats = {sample.bits for sample in prepared}
    has_vq = 16 in formats
    has_native = any(bits >= 256 for bits in formats)
    # A shared VQ bank address and a native dictionary length can have the
    # same value. Tag the VQ pointer so the ARM selects the correct decoder.
    tagged = (bool(flex) or (has_vq and has_native)
              or (not formats.isdisjoint(TRACE_FORMATS) and (has_vq or has_native)))
    books = {}
    for sample in prepared:
        if sample.bits in headers:
            book = sample.packed[:headers[sample.bits]]
            if book not in books:
                books[book] = store(book, 2 if sample.bits in TRACE_FORMATS else 1)
    if waveform_bank and not any(book.startswith(waveform_bank) for book in books):
        books[waveform_bank] = store(waveform_bank)
    flex_pools = {}
    for pool in dict.fromkeys(book.pool for book in flex if not isinstance(book.geometry, WideGeometry)):
        # A flexible descriptor can share the waveform prefix of an imported
        # fixed Trace24 book in the same ROM.
        alignment = 2 if pool in section_pools else 1
        matching = next((address for old,address in books.items() if address % alignment == 0 and old.startswith(pool)),None)
        flex_pools[pool] = matching if matching is not None else store(pool,alignment)
        if matching is None:books[pool] = flex_pools[pool]
    descriptors = {book:store(book.descriptor(0 if isinstance(book.geometry, WideGeometry)
                                              else flex_pools[book.pool]),4)
                   for book in dict.fromkeys(flex)}
    # Place codes longest first, using the regions left over after the banks.
    payload = {}
    aligned = {s.packed for s in prepared if s.bits >= 256}
    for sample in sorted(prepared, key=lambda s: len(s.packed) - headers.get(s.bits, 0),
                         reverse=True):
        data = sample.packed[headers.get(sample.bits, 0):]
        if data not in payload:
            payload[data] = store(data, 2 if data in aligned else 1)
    pointers = []
    for sample in prepared:
        header = headers.get(sample.bits, 0)
        format_word = sample.bits
        if header:
            format_word = books[sample.packed[:header]]
            if tagged:
                format_word |= 1 << (30 if sample.bits == 16 else 31)
        if sample.trace_book is not None:
            format_word = descriptors[sample.trace_book] | FLEX_TAG
        pointers.append((payload[sample.packed[header:]], format_word))
    if top > limit and not allow_overflow:
        raise BudgetError(f'Payload exceeds the ROM budget by {top-limit:,} bytes with this graphics reserve.')
    return Layout(books, pointers, blobs, top, reclaimed, limit, tagged, not reclaim, flex_pools, descriptors)


def largest_bank_count(prepared, ends, event_bytes, graphics_reserve):
    """Budget distinct banks and code streams before running the optimizer."""
    active = sorted(ends)
    for banks in range(len(active), 0, -1):
        candidate = list(prepared)
        for i, sid in enumerate(active):
            # Distinct dummy codes/banks use the exact storage lengths.
            book = bytes(BLOCK) + bytes([i % banks + 1]) * (HEADER - BLOCK)
            codes = bytes([sid]) * ((ends[sid] + BLOCK - 1) // BLOCK)
            candidate[sid] = replace(candidate[sid], packed=book + codes, bits=16)
        try:
            layout(candidate, event_bytes, graphics_reserve=graphics_reserve)
        except BudgetError:
            continue
        return banks
    return 0


def compile_shared_events(timeline, prepared, settings, event_history):
    stream, events, frames = compile_events(timeline, prepared, settings)
    event_info = None
    if struct.unpack_from('<I', stream, 4)[0] & EVENT_TAG:
        # The emitter embeds the header fields. Rebase the tables so the
        # serialized copy can be omitted on the cartridge.
        origin = EVENTS - EVENT_HEADER
        relocated = encode_events(events, frames, timeline, settings, origin, window=event_history)
        if relocated is None:
            raise ValueError('Could not relocate the channel event tables.')
        event_info = information(relocated, origin)
        return relocated[EVENT_HEADER:], events, frames, event_info, len(stream)
    return stream, events, frames, event_info, len(stream)


def build_prepared(mod, timeline, settings, options, prepared, compiled, graphics_reserve):
    """Build an already prepared PCM or shared VQ16 song with the exact layout."""
    validate_settings(settings)
    stream, events, frames, event_info, _ = compiled
    shared = layout(prepared, len(stream), graphics_reserve=graphics_reserve)
    plan = (prepared, stream, events, frames, options, [], shared.end)
    result = _build_rom(mod, timeline, settings, plan, shared=shared, event_info=event_info)
    result.report['shared_vq']['graphics_reserve_bytes'] = graphics_reserve
    result.report['shared_vq']['free_after_reserve_bytes'] = shared.limit - shared.end
    result.report['event_header_bytes_saved'] = EVENT_HEADER if event_info is not None else 0
    return result


def validate_settings(settings):
    if (settings.display_mode != 'simple' or settings.channel_scopes or not settings.master_scope or
            settings.spectrum or settings.diagnostic_grid or settings.mixer_rate != 15734 or
            settings.start or settings.end or settings.scope_window_ms not in (0, *range(5, 26)) or
            settings.visual_fps not in (15, 30)):
        raise ValueError('Shared builds require a full song and the high-rate single-scope preset.')


def build(mod, timeline, folder, *, graphics_reserve=0, event_history=128):
    """Build a 32 KiB BIN from complete output of the offline optimizer."""
    report = json.loads((folder / 'report.json').read_text(encoding='utf8'))
    if hashlib.sha256(mod.path.read_bytes()).hexdigest() != report['source_sha256']:
        raise ValueError('Dictionary training output belongs to a different MOD.')
    settings = Settings(**report['settings'])
    validate_settings(settings)
    options = [SampleSettings(**item) for item in report['sample_settings']]
    if len(options) != len(mod.samples):
        raise ValueError('Expected one sample setting per instrument.')
    expected = {v.sample for _, voices in timeline.ticks for v in voices if v.sample and
                len(mod.samples[v.sample - 1].pcm) and not options[v.sample - 1].mute}
    grouped = {}
    details = folder / 'details'
    for bank, members in enumerate(report['dictionary_groups'], 1):
        book = (details / f'shared-dictionary-{bank}.dat').read_bytes()
        if len(book) != HEADER or any(book[:BLOCK]):
            raise ValueError('Invalid VQ16 dictionary.')
        for sid in members:
            if sid in grouped:
                raise ValueError(f'Sample {sid} assigned to multiple dictionaries.')
            grouped[sid] = book
    if expected != set(grouped) or sorted(expected) != report['used_instruments']:
        raise ValueError('A dictionary must be assigned to every used instrument.')
    blank = prepare(mod.samples[0], SampleSettings(mute=True))
    prepared = [blank]
    for sid, (sample, option) in enumerate(zip(mod.samples, options), 1):
        if sid not in expected:
            prepared.append(replace(blank, divide=option.divide))
            continue
        original = prepare(sample, replace(option, codec='pcm', bits=8), settings.filter)
        packed = (details / f'sample-{sid:02}.vq').read_bytes()
        if packed[:HEADER] != grouped[sid] or len(packed) <= HEADER:
            raise ValueError(f'Sample {sid} has an invalid VQ16 payload or bank assignment.')
        length = min(len(original.pcm), (len(packed) - HEADER) * BLOCK)
        if original.loop_start < len(original.pcm) and length != len(original.pcm):
            raise ValueError(f'Sample {sid} has a shortened loop.')
        if length < len(original.pcm):
            from .playback_analysis import PlaybackAnalysis
            reads = PlaybackAnalysis(mod, timeline, settings, options, sid - 1).trace(option)[2]
            if reads[length:].any():
                raise ValueError(f'Sample {sid} payload omitted audible sample points.')
        prepared.append(replace(original, pcm=decode(packed, length), packed=packed,
                                bits=16, loop_start=min(original.loop_start, length)))
    compiled = compile_shared_events(timeline, prepared, settings, event_history)
    if compiled[-1] != report['event_bytes']:
        raise ValueError('Compiled events differ in size from the optimizer report.')
    return build_prepared(mod, timeline, settings, options, prepared, compiled, graphics_reserve)
