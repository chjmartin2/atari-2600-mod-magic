"""Fit the double-rate firmware while retaining tracker pitches, offsets and note timing."""
from dataclasses import asdict, replace
import numpy as np

from . import sample_codec
from .harmony2x import Harmony2xCapacityError, convert_master
from .progress import report
from .section_trace import SectionBook
from .vq_optimizer import waveforms
from .z_encoder import _trace_seed
from validation.trace_region_formats import pcm_bytes, pcm_decode


def _shared_vq(packet, dictionary):
    # Each old selector has only sixteen decoded points. Evaluate repeated
    # vectors once, using the exact signed integer reconstruction of the DAC mixer.
    size = len(packet.pcm)
    blocks = np.pad(packet.pcm, (0, -size % 16)).reshape(-1, 16)
    vectors, which = np.unique(blocks, axis=0, return_inverse=True)
    legal = waveforms(dictionary)
    norm = np.square(legal).sum(axis=1)
    codes = np.empty(len(vectors), dtype=np.uint8)
    for i in range(0, len(vectors), 256):
        part = vectors[i:i+256].astype(np.float32)
        codes[i:i+len(part)] = (norm - 2*(part @ legal.T)).argmin(axis=1)
    packed = dictionary + codes[which.reshape(-1)].tobytes()
    return replace(packet, bits=16, packed=packed, trace_book=None, pcm=sample_codec.decode(packed, size))


def _alternatives(master, sid, books, traces):
    old = master.prepared[sid]
    opt = master.sample_settings[sid-1]
    if opt.locked or opt.force_codec or opt.codec == 'native' or opt.mute or len(old.pcm) == 1:
        return
    n = len(old.pcm)
    if old.bits == 8:
        raw = pcm_bytes(old.pcm, 4)
        yield replace(old, bits=4, packed=raw, pcm=pcm_decode(raw, n, 4))
    if old.bits in (4, 8) and 256+(n+15)//16 < len(old.packed):
        raw = sample_codec.encode(old.pcm.astype(np.int8).tobytes())
        yield replace(old, bits=16, packed=raw, pcm=sample_codec.decode(raw, n), trace_book=None)
    if old.bits in (4, 8, 16) or old.bits >= 256:
        for book in books:
            if old.bits != 16 or not old.packed.startswith(book):
                yield _shared_vq(old, book)
    # A fixed Trace packet reuses a dictionary already resident in flash.
    if 3*((n+191)//192) < len(old.packed):
        for book in traces:
            yield _trace_seed(old, book)


def _candidate(master, changes):
    prepared = list(master.prepared)
    options = list(master.sample_settings)
    rows = {row['sample']:dict(row) for row in master.report['sample_analysis']}
    for sid, packet in changes.items():
        row = rows[sid]
        row.pop('trace', None)
        options[sid-1] = replace(options[sid-1], divide=packet.divide, vq_usage=False)
        if packet.trace_book:
            g = packet.trace_book.geometry
            options[sid-1] = replace(options[sid-1], codec='traceflex', bits=8, trace_pool=g.pool_size,
                                     trace_points=g.points, trace_width=g.width)
            row.update(codec='flexible-trace', trace=dict(pool_bytes=g.pool_size, points_per_pattern=g.points,
                selector_bytes=g.width, section_points=None, descriptor_bytes=g.descriptor_size,
                start_positions=1 << g.start_bits, skips_per_join=g.skip_count))
        elif packet.bits == 16:
            options[sid-1] = replace(options[sid-1], codec='vq16', bits=8)
            row['codec'] = 'vq16'
        else:
            options[sid-1] = replace(options[sid-1], codec='pcm', bits=4)
            row['codec'] = 'pcm4'
        row.update(stored_bytes=len(packet.packed)-(256 if packet.bits==16 else 0),
                   stored_rms=float(np.sqrt(np.mean(np.square(packet.pcm.astype(float))))))
        prepared[sid] = packet
    info = dict(master.report, sample_analysis=list(rows.values()), samples=[asdict(opt) for opt in options])
    return replace(master, prepared=prepared, sample_settings=options, report=info)


def _error(reference, candidate):
    # Equal-duration blocks get individual denominators so a quiet phrase
    # cannot disappear behind a loud one in the same instrument.
    a = reference.pcm.astype(float)
    starts = np.arange(0, len(a), 256)
    energy = np.add.reduceat(a*a, starts)
    squared = np.square(a - candidate.pcm)
    lengths = np.diff(np.append(starts, len(a)))
    return float(np.mean(np.add.reduceat(squared, starts) / np.maximum(energy, lengths*16)))


def fit_master(master, progress=None, *, allow_refit=True):
    try:
        return convert_master(master)
    except Harmony2xCapacityError as exc:
        if not allow_refit or not exc.missing_bytes:
            raise
        missing = exc.missing_bytes
    report(progress, None, f'Comparing instrument encodings to recover {missing:,} bytes for double-rate playback')
    books = list(dict.fromkeys(p.packed[:256] for p in master.prepared if p.bits == 16))
    traces = list(dict.fromkeys(p.trace_book.pool for p in master.prepared if isinstance(p.trace_book, SectionBook)))
    proposals = []
    for row in master.report['sample_analysis']:
        sid = row['sample']
        old = master.prepared[sid]
        for packet in _alternatives(master, sid, books, traces):
            proposals.append((_error(old, packet)*master.sample_settings[sid-1].priority, sid, packet))
    changes = {}
    while proposals:
        # Use the linker's actual flash deficit. Dictionary sharing and new
        # decoder code both change the size independently of packet lengths.
        best = None
        for error, sid, packet in proposals:
            trial = {**changes, sid:packet}
            try:
                result = convert_master(_candidate(master, trial))
                excess = 0
            except Harmony2xCapacityError as exc:
                if exc.missing_bytes is None:
                    continue
                excess, result = exc.missing_bytes, None
            gain = missing-excess
            if gain > 0 and (best is None or error/gain < best[0]):
                best = error/gain, sid, packet, excess, result
        if best is None:
            break
        _, sid, packet, missing, result = best
        changes[sid] = packet
        if result is not None:
            result.report['double_rate_refit'] = dict(samples=sorted(changes),
                criterion='Block-relative squared instrument error per recovered flash byte',
                score_and_playback_geometry_preserved=True)
            return result
        report(progress, None, f'Refitting instrument {sid} leaves {missing:,} bytes to recover')
        proposals = [proposal for proposal in proposals if proposal[1] != sid]
    raise Harmony2xCapacityError('The available instrument encodings cannot fit this score and its settings in 32 KiB.', missing)
