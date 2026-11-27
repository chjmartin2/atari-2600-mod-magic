"""Bounded host-side rewrites of the four existing voice streams and sample bank."""
from dataclasses import dataclass, replace
from itertools import combinations
import math
import struct

import numpy as np

from .convert import Prepared
from .progress import report
from .section_trace import LENGTHS, SectionBook
from .z_refine_cues import _voice_runs


@dataclass
class Rewrite:
    label: str
    kind: str
    instruments: tuple
    prepared: list
    events: list
    options: list
    estimated_saving: int
    exact: bool


@dataclass
class _Edit:
    sid: int
    donor: int
    kind: str
    packet: Prepared
    target_point: int
    donor_point: int
    speed: float
    gain: float
    error: float
    saving: int
    exact: bool


def _prefix(packet, length, loop):
    """Keep the original decoder and selector alignment while shortening a packet."""
    if not 0 <= loop <= length <= len(packet.pcm) or not length:
        return None
    if length == len(packet.pcm):
        data = packet.packed
    elif packet.bits in (4, 8):
        data = packet.packed[:(length * packet.bits + 7) // 8]
    elif packet.bits == 16:
        data = packet.packed[:256 + (length + 15) // 16]
    elif packet.trace_book is not None and getattr(packet.trace_book, "fixed_points", 0):
        block = packet.trace_book.fixed_points
        data = packet.packed[:3 * ((length + block - 1) // block)]
    elif isinstance(packet.trace_book, SectionBook):
        # Directory offsets are relative to the first payload, so shortening
        # the directory preserves all remaining offsets and selector bytes.
        from validation.trace_region_formats import PAGE
        old_count = struct.unpack_from("<H", packet.packed, 2)[0]
        count = (length + PAGE - 1) // PAGE
        last = struct.unpack_from("<H", packet.packed, 4 + 2*(count-1))[0]
        mode, start = last >> 13, last & 8191
        points = length - (count-1)*PAGE
        size = 3*((points+LENGTHS[mode]-1)//LENGTHS[mode]) if mode<6 else (points+1)//2 if mode==6 else points
        origin = 4 + 2*old_count
        data = (struct.pack("<2sH",b"PG",count) + packet.packed[4:4+2*count] +
                packet.packed[origin:origin+start+size])
    else:
        return None
    return replace(packet, pcm=packet.pcm[:length], packed=data, loop_start=loop)


def _stable_sources(base):
    """Exclude a voice that crosses a sample boundary with a carried accumulator."""
    previous = [0] * 4
    unsafe = set()
    records = {}
    for _, changes in base.events:
        for channel, record in changes.items():
            sid, _, trigger, _, _ = record
            if not trigger and previous[channel] != sid:
                unsafe.update((sid, previous[channel]))
            previous[channel] = sid
            if sid:
                records.setdefault(sid, set()).add(record)
    return records, unsafe


def _fit(target, replacement):
    """Estimate gain and normalized error using the same sampled locations."""
    energy = float(target @ target)
    other = float(replacement @ replacement)
    if min(energy, other) == 0:
        return None
    gain = float(target @ replacement) / other
    if not .25 <= gain <= 4.:
        return None
    difference = target - gain * replacement
    return gain, float(difference @ difference) / energy


def _scaled_record(record, sid, speed, gain, offset):
    _, level, trigger, step, phase = record
    return (sid, min(64, round(level * gain)), trigger, round(step * speed),
            ((round((phase >> 16) * speed) + offset) << 16) if trigger else 0)


def _legal_speed(records, packet, speed, offset):
    end = len(packet.pcm)
    span = end - packet.loop_start
    for record in records:
        _, _, trigger, step, phase = _scaled_record(record, 0, speed, 1., offset)
        if (trigger and phase >> 16 >= end) or step > 0xffffffff:
            return False
        if span and (step >= span << 16 or ((end-1) << 16) + 65535 + step > 0xffffffff):
            return False
    return True


def _alias(sid, donor, source, shared, records, offset, speed, gain, error, exact):
    length = round(len(source.pcm) * speed)
    loop = offset + round(source.loop_start * speed)
    packet = _prefix(shared, offset + length, loop)
    if packet is None or not _legal_speed(records, packet, speed, offset):
        return None
    # divide documents playback for the original slot; explicit events supply pitch.
    packet = replace(packet, divide=source.divide)
    if (packet.packed == source.packed and packet.bits == source.bits
            and offset == 0 and gain == speed == 1 and packet.loop_start == source.loop_start):
        return None
    return _Edit(sid, donor, "shared region", packet, 0, offset, speed, gain, error,
                 len(source.packed), exact)


def _matches(sid, donor, bank, records, per_frame):
    source, shared = bank[sid], bank[donor]
    a, b = source.pcm, shared.pcm
    n, m = len(a), len(b)
    # Look anywhere for an identical waveform, including a block at an unaligned
    # source offset. The packet itself still begins at the donor's codec header.
    offset = b.astype(np.int8, copy=False).tobytes().find(a.astype(np.int8, copy=False).tobytes())
    if offset >= 0:
        edit = _alias(sid, donor, source, shared, records, offset, 1., 1., 0., True)
        if edit:
            yield edit
            return

    # Share a suffix reached after a distinct attack. Both sides end naturally
    # at the same point. A join is compiled at a real video-frame boundary.
    if source.loop_start == n and shared.loop_start == m:
        common = min(n, m)
        differences = np.flatnonzero(a[-common:][::-1] != b[-common:][::-1])
        suffix = int(differences[0]) if differences.size else common
        if suffix >= 32 and suffix < n:
            cut = n - suffix
            overshoot = math.ceil(max(r[3] for r in records) * per_frame / 65536)
            length = min(n, cut + overshoot)
            attack = _prefix(source, length, length)
            if attack is not None and len(source.packed) - len(attack.packed) >= 8:
                yield _Edit(sid, donor, "split shared sustain", attack, cut, m-suffix, 1., 1.,
                            0., len(source.packed) - len(attack.packed), True)
        # Different source sounds may share a similar ending, even when their
        # original attacks or codecs differ. Compare several tail lengths and
        # retain the best bounded-error candidate using a literal frame join.
        best_tail = None
        margin = math.ceil(max(r[3] for r in records) * per_frame / 65536)
        for length in dict.fromkeys((min(n//2,m),min(n//4,m),min(2*768,n//2,m), min(768,n//2,m))):
            if length <= max(64, margin+16) or length <= suffix:
                continue
            indices = np.linspace(0,length-1,min(128,length),dtype=np.int64)
            x = a[n-length+indices].astype(float)
            y = b[m-length+indices].astype(float)
            fit = _fit(x,y)
            if fit is None or fit[1] > .35:
                continue
            tail_gain, error = fit
            cut = n-length
            attack = _prefix(source, cut+margin, cut+margin)
            if attack is None or len(source.packed)-len(attack.packed)<8:
                continue
            if best_tail is None or error < best_tail.error:
                best_tail = _Edit(sid, donor,"split shared sustain",attack,cut,m-length,
                                  1.,tail_gain,error,len(source.packed)-len(attack.packed),False)
        if best_tail:
            yield best_tail

    # Gain and transposition are cheap host transformations. Only a small
    # deterministic set of starts is inspected for approximate matches.
    points = np.linspace(0, n-1, min(128, n), dtype=np.int64)
    target = a[points].astype(np.float64)
    best = None
    for speed in (1., .5, 2.):
        length = round(n * speed)
        if not 1 <= length <= m:
            continue
        for start in dict.fromkeys((0, m-length)):
            indices = start + np.minimum((points * speed).astype(np.int64), length - 1)
            fit = _fit(target, b[indices].astype(np.float64))
            if fit is None or fit[1] > .18:
                continue
            gain, error = fit
            if best is None or error < best.error:
                best = _alias(sid, donor, source, shared, records, start, speed, gain, error, False)
    if best:
        yield best


def _sustain(sid, source, records):
    """Fit one short sustain loop, allowing a one-shot's amplitude to decay by controls."""
    a = source.pcm
    n = len(a)
    if n < 128:
        return
    looping = source.loop_start < n
    start = source.loop_start if looping else n // 3
    tail = n - start
    if tail < 96:
        return
    span = min(1024, tail)
    wave = a[start:start+span].astype(np.float64)
    if np.ptp(wave) < 8:
        return
    corr = np.correlate(wave - wave.mean(), wave - wave.mean(), "full")[span-1:]
    min_period = max(2, (max(r[3] for r in records) >> 16) + 1)
    max_period = min(span//3, 384)
    peaks = [p for p in range(min_period, max_period+1)
             if corr[p] >= max(corr[p-1], corr[p+1]) and corr[p] > .25 * corr[0]
             and (not looping or tail % p == 0)]
    if not peaks:
        return
    best = None
    for period in sorted(peaks, key=lambda p: -corr[p])[:4]:
        packet = _prefix(source, start+period, start)
        if packet is None:
            continue
        points = np.linspace(start,n-1,min(384,tail),dtype=int)
        probe = a[points].astype(float)
        pattern = a[start+(points-start)%period].astype(float)
        # Account for phrase-level amplitude decay when judging a loop fit.
        residual = 0.
        for x,y in zip(np.array_split(probe,8),np.array_split(pattern,8)):
            level = 1. if looping else np.clip((x@y) / max(1., y@y), 0., 2.)
            residual += float(np.sum((x-level*y)**2))
        error = residual / max(1.,probe@probe)
        if error < .22 and (best is None or error < best.error):
            exact = looping and np.array_equal(a[start:], np.resize(a[start:start+period],tail))
            best = _Edit(sid, sid, "loop sustain" if looping else "loop and gain envelope",
                         packet, start, start, 1., 1., error, len(source.packed)-len(packet.packed), exact)
    if best and best.saving >= 8:
        yield best


def _control_rewrites(base, runs, records, unsafe, depth):
    """Hold control values after a finished note, or thin tiny held-note changes."""
    per_frame = base.report["samples_per_frame"]
    ended = set()
    tiny = {}
    eligible = {sid for sid in records if sid not in unsafe and
                not base.sample_settings[sid-1].locked and not base.sample_settings[sid-1].mute}
    for channel, track in enumerate(runs):
        last_sid = 0
        last_gain = last_step = 0
        changes = dict(base.events)
        for run in track:
            frame = run.start // per_frame
            entry = changes.get(frame, {}).get(channel)
            if entry is None:
                continue
            sid = run.sid
            if sid == last_sid and sid in eligible and not entry[2]:
                sample = base.prepared[sid]
                if sample.loop_start == len(sample.pcm) and run.phase >= len(sample.pcm)<<16:
                    ended.add((frame, channel))
                    continue
                if (run.gain and last_gain and abs(run.gain-last_gain)<=1 and
                        abs(run.step-last_step) <= last_step * .0145):
                    tiny.setdefault(sid,set()).add((frame,channel))
                    continue
            last_sid, last_gain, last_step = sid, run.gain, run.step

    def proposal(removed, ids, exact):
        # Preserve starts and all independently scheduled global filter edges.
        fixed = {0, *dict(base.report.get("filter_events", ()))}
        ordered = []
        for frame, row in base.events:
            changes = {ch:entry for ch,entry in row.items() if (frame,ch) not in removed}
            if changes or frame in fixed:
                ordered.append((frame,changes))
        kind = "remove finished-note controls" if exact else "simplify held-note controls"
        return Rewrite(kind + " " + ", ".join(f"#{sid}" for sid in ids),kind,ids,
                       base.prepared.copy(),ordered,base.sample_settings.copy(),len(removed),exact)

    if ended:
        lookup = dict(base.events)
        ids = tuple(sorted({lookup[frame][ch][0] for frame,ch in ended}))
        yield proposal(ended,ids,True)
    for sid in sorted(tiny,key=lambda s:(-len(tiny[s]),s))[:depth]:
        yield proposal(tiny[sid],(sid,),False)


def _changed_events(base, edit, runs, per_frame, progress):
    sid = edit.sid
    events = {frame: changes.copy() for frame, changes in base.events}
    if edit.kind == "shared region":
        for changes in events.values():
            for channel, record in list(changes.items()):
                if record[0] == sid:
                    changes[channel] = _scaled_record(record, sid, edit.speed, edit.gain, edit.donor_point)
        return sorted(events.items()), edit.exact
    source = base.prepared[sid]
    exact = edit.exact
    cut = edit.target_point << 16
    end = len(source.pcm) << 16
    period = len(edit.packet.pcm) - edit.packet.loop_start
    if period:
        for changes in events.values():
            for ch,(instrument,gain,trigger,step,phase) in changes.copy().items():
                if instrument == sid and trigger and phase >> 16 >= len(edit.packet.pcm):
                    mapped = edit.target_point + ((phase >> 16)-edit.target_point)%period
                    changes[ch] = (sid,gain,trigger,step,mapped << 16)
    if edit.kind == "loop sustain":
        return sorted(events.items()), exact
    probes = np.linspace(0,per_frame-1,min(per_frame,16),dtype=np.int64)
    for channel, track in enumerate(runs):
        for index, run in enumerate(track):
            if run.sid != sid:
                continue
            first = run.start // per_frame
            stop = track[index+1].start // per_frame if index+1<len(track) else base.frames
            stride = run.step * per_frame
            if not stride and run.phase < cut:
                continue
            skip = max(0, (cut-run.phase+stride-1)//stride) if stride else 0
            join = first + skip
            if join >= stop:
                continue
            phase = run.phase + skip*stride
            if edit.kind == "split shared sustain":
                # Continuation updates keep the new accumulator. Only the first
                # update after crossing the cut (or a real retrigger) resets it.
                original = events.get(first, {}).get(channel)
                prev = track[index-1] if index else None
                switched = (prev is not None and prev.sid == sid and
                            (first-1 - prev.start//per_frame) * prev.step*per_frame + prev.phase >= cut)
                trig = int(join != first or not switched or (original and original[2]) or 0)
                pos = edit.donor_point + ((phase-cut) >> 16)
                if trig and phase >= end:
                    # Ended as a one-shot between legal frames. Force silent
                    # playback until a real trigger; keep offsets in range.
                    events.setdefault(join,{})[channel] = (edit.donor, 0, 1, 0, 0)
                    continue
                level = min(64,round(run.gain*edit.gain)) if phase < end else 0
                exact = exact and (not trig or phase % 65536 == 0)
                events.setdefault(join,{})[channel] = (edit.donor, level, trig, run.step,
                                                        (pos << 16) if trig else 0)
                continue

            # Once a one-shot has been replaced by a loop, it needs an actual
            # cut. Restore the source envelope with ordinary bounded TIA voice
            # gains, only emitting updates where the fitted integer gain changes.
            last_gain = run.gain
            for frame in range(join, stop):
                if frame % 1024 == 0:
                    report(progress,None,f"Fitting frame gain controls for sample {sid}")
                phase = run.phase + (frame-first)*stride
                if phase >= end:
                    level = 0
                else:
                    positions = (phase + probes*run.step) >> 16
                    valid = positions < len(source.pcm)
                    x = np.zeros(len(positions))
                    x[valid] = source.pcm[positions[valid]]
                    y = source.pcm[edit.target_point+(positions-edit.target_point)%period].astype(float)
                    level = int(np.clip(round(run.gain * (x@y) / max(1., y@y)), 0, 64))
                record = events.get(frame,{}).get(channel)
                if level != last_gain or record:
                    events.setdefault(frame,{})[channel] = (sid,level,record[2] if record else 0,run.step,
                                                             record[4] if record and record[2] else 0)
                last_gain = level
                if phase >= end or not stride:
                    break
    return sorted(events.items()), exact


def joint_proposals(base, *, depth=1, progress=None):
    """Yield a bounded, deterministic selection for real packing and mixed-audio scoring."""
    records, unsafe = _stable_sources(base)
    per_frame = base.report["samples_per_frame"]
    choices = []
    for sid in sorted(records):
        option = base.sample_settings[sid-1]
        if sid in unsafe or option.locked or option.mute or option.force_codec or option.codec == "native":
            continue
        source = base.prepared[sid]
        if len(source.pcm) < 32 or np.ptp(source.pcm) == 0:
            continue
        report(progress, None, f"Comparing shared regions and controls for sample {sid}")
        for donor in sorted(records):
            if donor != sid and len(base.prepared[donor].pcm) >= 32:
                choices.extend(_matches(sid,donor,base.prepared,records[sid],per_frame))
        choices.extend(_sustain(sid,source,records[sid]))
    choices.sort(key=lambda edit:(not edit.exact,edit.error,-edit.saving,edit.sid,edit.donor))
    # Give each representation a place in the shortlist. Avoid reaching a
    # self-reinforcing result by sampling only the first instrument or codec.
    selected = []
    for exact in (True, False):
        group = [e for e in choices if e.exact == exact]
        winners = {}
        for e in group:
            winners.setdefault(e.kind, e)
        for e in list(winners.values()) + group:
            if not any(e is old for old in selected):
                selected.append(e)
            if sum(e.exact == exact for e in selected) >= 2 + depth:
                break
    runs = _voice_runs(base.events, base.prepared, per_frame, base.frames*per_frame)
    controls = list(_control_rewrites(base,runs,records,unsafe,depth))
    proposals = []
    for e in selected:
        report(progress,None,f"Planning {e.kind} for sample {e.sid}")
        events, exact = _changed_events(base, e, runs, per_frame, progress)
        bank = base.prepared.copy()
        bank[e.sid] = e.packet
        name = f"{e.kind} #{e.sid}" + (f" using #{e.donor}" if e.donor != e.sid else "")
        proposals.append((e,Rewrite(name,e.kind,(e.sid,),bank,events,base.sample_settings.copy(),e.saving,exact)))
    proposals.sort(key=lambda row: (not row[1].exact, row[0].error, -row[0].saving))
    # Two independent region substitutions can share the same donor. Keeping
    # the receiving slots' IDs means each update affects exactly one voice.
    for (left, first), (right, second) in combinations(proposals, 2):
        if left.kind != "shared region" or right.kind != "shared region":
            continue
        if left.sid in (right.sid,right.donor) or right.sid == left.donor:
            continue
        bank = first.prepared.copy()
        bank[right.sid] = second.prepared[right.sid]
        second_events = dict(second.events)
        events = [(f,{ch:(second_events[f][ch] if rec[0]==right.sid else rec)
                      for ch,rec in changes.items()}) for f,changes in first.events]
        controls.append(Rewrite(first.label + " + " + second.label,"paired regions",(left.sid,right.sid),
                                bank,events,first.options,first.estimated_saving+second.estimated_saving,
                                first.exact and second.exact))
        break
    for exact in (True,False):
        for _, proposal in proposals:
            if proposal.exact == exact:
                yield proposal
        for control in controls:
            if control.exact == exact:
                yield control
