"""Propose playable fixed-size sample edits for full-song OpenMPT scoring."""
from collections import Counter
from dataclasses import replace
from functools import partial
from hashlib import sha256
import struct

import numpy as np

from .arm_player import TABLE
from . import flex_trace, trace_codec
from .original_master import _clear_measurements
from .progress import report
from .section_trace import SectionBook
from .z_cartridge import FixedSectionLayout, _packets
from .z_encoder import _source_for_packet
from .z_refine import _feedback_pcm4, _fixed_points
from .z_section_refine import fit_selectors, section_selector_proposals


def _fixed_trace(packet):
    book = packet.trace_book
    return packet.bits in trace_codec.TRACE_FORMATS or (
        isinstance(book,flex_trace.Book) and type(book.geometry) is flex_trace.Geometry)


def _trace_header(bits):
    return trace_codec.HEADER if bits==trace_codec.FORMAT else trace_codec.TRANSFORM_HEADER


def _fixed_trace_edits(packet, source, progress):
    if packet.bits in trace_codec.TRACE_FORMATS:
        # The bank lives separately from its packed 24-bit selectors. Stride
        # and reverse semantics are specific to the actual format in the ROM.
        head = _trace_header(packet.bits)
        geometry = flex_trace.Geometry(trace_codec.POOL_SIZE,trace_codec.BLOCK,3)
        bank = packet.packed[:head]
        pool = np.frombuffer(bank,np.int8,count=trace_codec.POOL_SIZE).astype(np.int16)
        skips = np.frombuffer(bank,'<u2',count=24,offset=trace_codec.POOL_SIZE).reshape(3,8)
        gains = (np.frombuffer(bank,np.int8,offset=trace_codec.HEADER).reshape(16,4)
                 if packet.bits!=trace_codec.FORMAT else None)
        decode = partial(trace_codec.decode_blocks,pool,skips,transforms=gains,
                         extended=packet.bits==trace_codec.EXTENDED_FORMAT,
                         half_stride=packet.bits==trace_codec.HALF_STRIDE_FORMAT)
    else:
        geometry = packet.trace_book.geometry
        bank = b''
        decode = partial(flex_trace.decode_blocks,packet.trace_book)
    codes = flex_trace.read_codes(geometry,packet.packed[len(bank):])
    starts = np.arange(len(codes))*geometry.points
    fitted,gains = fit_selectors(geometry,codes,starts,source,2,decode,progress)
    changed = np.flatnonzero((codes!=fitted) & (gains>1.e-7))
    if not len(changed):
        return
    ranked = changed[np.argsort(-gains[changed],kind='stable')]
    for count in sorted({max(1,round(len(ranked)/2)),len(ranked)}):
        updated = codes.copy()
        keep = ranked[:count]
        updated[keep] = fitted[keep]
        packed = bank + flex_trace.bytes_for_codes(geometry,updated)
        pcm = decode(updated).ravel()[:len(packet.pcm)].astype(np.int16)
        yield f'Refit {count}/{len(codes)} fixed Trace selectors',replace(packet,pcm=pcm,packed=packed)


def _refits(packet, source):
    if isinstance(packet.trace_book, SectionBook):
        yield from section_selector_proposals(packet, source, 1, fractions=(.5, 1.))
    elif packet.bits in (4, 8, 16):
        yield 'source refit', _fixed_points(packet, source)
        if packet.bits == 4:
            yield 'quantization feedback', _fixed_points(packet, _feedback_pcm4(source))
        elif packet.bits == 16:
            padded = np.pad(source, 1, mode='edge')
            smooth = .25*(padded[:-2]+padded[2:]) + .5*source
            yield 'smoothed selector refit', _fixed_points(packet, smooth)


def _patch_packet(base, sid, packet, layout):
    packets = list(base.prepared)
    old = packets[sid]
    packets[sid] = packet
    if isinstance(packet.trace_book, SectionBook):
        changed = layout.try_build(packets, base.sample_settings)
        if changed is None:
            return None
    else:
        start, _, _, format_word = struct.unpack_from('<4I', base.rom, TABLE + 16*sid)
        # Split VQ16 and legacy Trace24 store the dictionary elsewhere.
        skip = 256 if old.bits == 16 and format_word != 16 else 0
        if old.bits in trace_codec.TRACE_FORMATS:
            skip = _trace_header(old.bits)
        previous, edit = old.packed[skip:], packet.packed[skip:]
        if (old.packed[:skip] != packet.packed[:skip] or len(previous) != len(edit)
                or base.rom[start:start+len(previous)] != previous):
            return None
        data = bytearray(base.rom)
        data[start:start+len(edit)] = edit
        changed = replace(base, rom=bytes(data), prepared=packets)
    # Aliased sample data can be referenced by several instruments. Verify the
    # entire decoded bank, including the instruments intentionally left alone.
    try:
        decoded = _packets(changed.rom, changed.report, base.sample_settings)
    except (ValueError,struct.error):
        # A shared byte range can also touch another stream's page directory
        # or descriptor. That proposal cannot be played by the unchanged bank.
        return None
    if any(a.packed != b.packed or not np.array_equal(a.pcm, b.pcm)
           or (b.trace_book is not None and (a.trace_book is None or a.trace_book.pool != b.trace_book.pool))
           or (isinstance(b.trace_book,flex_trace.Book) and a.trace_book != b.trace_book)
           for a, b in zip(decoded, packets, strict=True)):
        return None
    meta = _clear_measurements(changed.report)
    meta.pop('openmpt48_search', None)
    rows = [dict(row) for row in meta.get('sample_analysis', ())]
    for row in rows:
        if row['sample'] == sid:
            row.pop('snr_db', None)
            row.pop('snr_exact', None)
            row['stored_rms'] = float(np.sqrt(np.mean(packet.pcm.astype(np.float64)**2)))
    meta.update(sample_analysis=rows, rom_sha256=sha256(changed.rom).hexdigest())
    return replace(changed, report=meta)


def new_banks(mod, timeline, settings, baseline, progress=None, *, fitted_trace=False, trace_only=False):
    """Yield legal refits in order of instrument use. Choose them by rendered audio."""
    uses = Counter(v.sample for _, voices in timeline.ticks for v in voices if v.sample)
    layout = None
    for index, (sid, _) in enumerate(uses.most_common(), 1):
        option = baseline.sample_settings[sid-1]
        packet = baseline.prepared[sid]
        # The legacy refit assumes one stored point per source point/divisor.
        # Expanded source-time geometry is refined by the interpolation pass.
        if (option.locked or option.mute or len(packet.pcm) < 2
                or str(sid) in baseline.report.get('interpolation_factors', {})):
            continue
        fixed = _fixed_trace(packet)
        if (fixed and not fitted_trace) or (trace_only and not fixed):
            continue
        if isinstance(packet.trace_book, SectionBook) and layout is None:
            layout = FixedSectionLayout(baseline)
        position = f'Used slot {index} of {len(uses)} · instrument {sid}'
        report(progress, None, f'{position} · refitting for the 48 kHz comparison')
        source = _source_for_packet(mod, sid, settings, packet, option).astype(np.float32)
        seen = {packet.packed}
        proposals = _fixed_trace_edits(packet,source,progress) if fixed else _refits(packet,source)
        for label, edit in proposals:
            report(progress, None, f'{position} · checking cartridge data')
            if edit.packed in seen:
                continue
            seen.add(edit.packed)
            result = _patch_packet(baseline, sid, edit, layout)
            if result is not None:
                yield f'Instrument {sid} · {label}', result
