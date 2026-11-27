"""Compile independent sample regions into the existing cartridge player."""
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .convert import Prepared
from .joint_rewrite import Rewrite, _prefix, _stable_sources
from .progress import report
from .section_trace import SectionBook
from .z_encoder import _pages, _source_at, _with_pages
from .z_refine_cues import _voice_runs
from validation.trace_region_formats import PAGE, pcm_bytes, pcm_decode


def _alignment(p):
    if isinstance(p.trace_book, SectionBook):
        return p.trace_book.fixed_points or PAGE
    if p.bits in (4, 8):
        return 2 if p.bits == 4 else 1
    if p.bits == 16 or p.bits >= 256:
        return 16
    return None


def _ranges(base, runs):
    """Keep the whole phase span of each trigger, including muted and held frames."""
    all_ranges = defaultdict(list)
    spf = base.report['samples_per_frame']
    records = dict(base.events)
    for ch, track in enumerate(runs):
        interval = None
        for i, run in enumerate(track):
            record = records.get(run.start//spf, {}).get(ch)
            if record is None:
                continue
            if record[2] or interval is None or interval[0] != run.sid:
                interval = None
                if run.sid:
                    interval = [run.sid, run.phase >> 16, run.phase >> 16]
                    all_ranges[run.sid].append(interval)
            if interval is not None:
                end = track[i+1].start if i+1 < len(track) else base.frames*spf
                last = (run.phase + max(0, end-run.start-1)*run.step) >> 16
                interval[2] = max(interval[2], last+1)
    return all_ranges


def _live_sections(packet, intervals):
    block = _alignment(packet)
    length = len(packet.pcm)
    if not block or packet.loop_start != length:
        return []
    sections = []
    for _, start, end in sorted(intervals):
        begin = start//block*block
        stop = min(length, (end+block-1)//block*block)
        if begin >= stop:
            continue
        if sections and begin <= sections[-1][1]:
            sections[-1] = (sections[-1][0], max(sections[-1][1], stop))
        else:
            sections.append((begin, stop))
    return sections


def _join_sections(p, sections):
    points = np.concatenate([p.pcm[a:b] for a,b in sections])
    shortened = replace(p, pcm=points, loop_start=len(points))
    if p.bits in (4,8):
        return replace(shortened, packed=pcm_bytes(points, p.bits))
    if isinstance(p.trace_book, SectionBook) and not p.trace_book.fixed_points:
        pages = _pages(p)
        return _with_pages(shortened, [page for a,b in sections for page in pages[a//PAGE:(b+PAGE-1)//PAGE]])
    block = _alignment(p)
    header = 256 if p.bits == 16 else p.bits if p.bits >= 256 else 0
    width = 1 if p.bits == 16 else 2 if p.bits >= 256 else 3
    stream = b''.join(p.packed[header+(a//block)*width:header+((b+block-1)//block)*width]
                      for a,b in sections)
    return replace(shortened, packed=p.packed[:header]+stream)


def _compact_regions(base, live, eligible):
    bank = base.prepared.copy()
    removed, maps = 0, {}
    for sid in eligible:
        p = bank[sid]
        if any(start >= len(p.pcm) for _, start, _ in live[sid]):
            continue
        sections = _live_sections(p, live[sid])
        if not sections or sum(b-a for a,b in sections) >= len(p.pcm):
            continue
        q = _join_sections(p, sections)
        if q is None or len(q.packed) >= len(p.packed):
            continue
        bank[sid] = q
        removed += len(p.packed)-len(q.packed)
        mapping, pos = [], 0
        for a,b in sections:
            mapping.append((a,b,a-pos))
            pos += b-a
        maps[sid] = mapping
    if not maps:
        return
    events = []
    for frame, row in base.events:
        updates = row.copy()
        for ch,(sid,gain,trig,step,phase) in row.items():
            if trig and sid in maps:
                old = phase >> 16
                distance = next(d for a,b,d in maps[sid] if a <= old < b)
                updates[ch] = (sid,gain,1,step,phase-(distance << 16))
        events.append((frame,updates))
    yield Rewrite('Remove unreachable sample regions and rebase note offsets', 'unreachable regions',
                  tuple(maps), bank, events, base.sample_settings.copy(), removed, True)


def _rate_events(base, runs, sid, spare, cut, ratio):
    """Switch at video frames, carry held notes within each side, and restart the tail at its true offset."""
    spf = base.report['samples_per_frame']
    edited = dict(base.events)
    p = base.prepared[sid]
    length, loop = len(p.pcm), p.loop_start
    overlap = cut
    def write(frame, ch, rec):
        row = edited.get(frame, {}).copy()
        row[ch] = rec
        edited[frame] = row
    for ch, track in enumerate(runs):
        previous_tail = False
        for i, run in enumerate(track):
            if run.sid != sid:
                previous_tail = False
                continue
            start = run.start//spf
            stop = track[i+1].start//spf if i+1 < len(track) else base.frames
            original = edited[start][ch]
            stride = run.step*spf
            phase = run.phase
            if loop < length and phase >= length << 16:
                phase = (phase-(loop << 16)) % ((length-loop) << 16) + (loop << 16)
            wait = (max(0, (cut << 16)-phase) + stride-1)//stride if stride else (stop-start if phase < cut<<16 else 0)
            wait = min(stop-start, wait)
            if wait:
                last = (phase+(wait*spf-1)*run.step) >> 16
                overlap = max(overlap, min(length, last+1))
            if start+wait >= stop:
                previous_tail = False
                continue
            position = phase + stride*wait
            if loop < length and position >= length << 16:
                position = (position-(loop<<16)) % ((length-loop)<<16) + (loop<<16)
            trigger = int(bool(wait or original[2] or not previous_tail))
            if position >= length << 16:
                rec = (spare, 0, trigger, 0, 0)
            else:
                index = ((position >> 16) - cut)//ratio
                rec = (spare, run.gain, trigger, round(run.step/ratio), (index << 16) if trigger else 0)
            write(start+wait, ch, rec)
            previous_tail = True
    return sorted(edited.items()), overlap


def _split_offers(mod, settings, base, eligible, depth, progress):
    offers = []
    for sid in eligible:
        p = base.prepared[sid]
        n = len(p.pcm)
        if n < 256 or not _alignment(p) or p.divide >= 16:
            continue
        opt = base.sample_settings[sid-1]
        full = _source_at(mod, sid, settings, opt, divide=p.divide)
        if full is None or len(full.pcm) != n or p.loop_start != full.loop_start:
            continue
        target = full.pcm.astype(float)
        old_error = (target-p.pcm)**2
        limit = p.loop_start if p.loop_start < n else n-64
        energy = max(1., float(np.sum(target*target)))
        report(progress, None, f'Comparing attack and sustain rates for sample {sid}')
        for ratio in (2, 4):
            if p.divide*ratio > 16:
                continue
            low = _source_at(mod,sid,settings,opt,divide=p.divide*ratio)
            if low is None:
                continue
            for cut in sorted({min(limit, j*n//8)//ratio*ratio for j in (1,2,4,6,7)}):
                if cut < 16 or cut >= n-32:
                    continue
                tail = low.pcm[cut//ratio:]
                for bits in (4,8):
                    raw = pcm_bytes(tail,bits)
                    decoded = pcm_decode(raw,len(tail),bits)
                    prefix = _prefix(p,cut,cut)
                    if prefix is None:
                        continue
                    size = len(prefix.packed)+len(raw)-len(p.packed)
                    if size > base.report['free_bytes'] + 32:
                        continue
                    recon = np.repeat(decoded,ratio)[:n-cut]
                    if len(recon) != n-cut:
                        continue
                    after = target[cut:]-recon
                    difference = float((old_error[cut:].sum()-np.sum(after*after))/energy)
                    # Screen destructive rate changes before pricing an actual schedule.
                    if difference <= -.035 or (difference <= 0 and size >= -32):
                        continue
                    q = Prepared(decoded,raw,min(len(tail),max(0,low.loop_start-cut//ratio)),bits,p.divide*ratio)
                    offers.append((difference,size,sid,cut,ratio,q))
    # Retain both the most accurate splits and the splits with the highest
    # storage savings. These orders need no common quality/byte weight.
    by_quality = sorted(offers,key=lambda v:(-v[0],v[1]))
    by_bytes = sorted(offers,key=lambda v:(v[1],-v[0]))
    seen = set()
    for rows in zip(by_quality,by_bytes):
        for quality,size,sid,cut,ratio,q in rows:
            if sid in seen:
                continue
            seen.add(sid)
            yield sid,cut,ratio,q
            if len(seen) >= 2+depth:
                return


def region_proposals(mod, settings, base, *, depth=1, progress=None):
    """Propose lossless interval removal and two-rate attack/sustain encodings."""
    records, unsafe = _stable_sources(base)
    def editable(i):
        opt = base.sample_settings[i-1]
        return not (opt.locked or opt.mute or opt.force_codec or opt.trace_reuse or opt.codec=='native')
    ids = [sid for sid in sorted(records) if sid not in unsafe and editable(sid)]
    if not ids:
        return
    runs = _voice_runs(base.events, base.prepared, base.report['samples_per_frame'],
                       base.frames*base.report['samples_per_frame'])
    yield from _compact_regions(base, _ranges(base,runs), ids)
    spare = next((i for i in range(1,len(base.prepared)) if i not in records and editable(i)), None)
    if spare is None:
        return
    for sid,cut,ratio,tail in _split_offers(mod,settings,base,ids,depth,progress):
        events, overlap = _rate_events(base,runs,sid,spare,cut,ratio)
        prefix = _prefix(base.prepared[sid],overlap,overlap)
        bank, options = base.prepared.copy(), base.sample_settings.copy()
        bank[sid], bank[spare] = prefix, tail
        options[spare-1] = replace(options[sid-1], codec='pcm', divide=tail.divide, bits=tail.bits)
        delta = len(base.prepared[sid].packed)-len(prefix.packed)-len(tail.packed)
        yield Rewrite(f'Split sample {sid} at point {cut}, sustain PCM{tail.bits} /{tail.divide}',
                      'two-rate sample', (sid,), bank, events, options, delta, False)
