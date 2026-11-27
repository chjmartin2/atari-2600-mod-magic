"""Trade a short sequence of frame controls for one ordinary PCM sample and trigger."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil

import numpy as np

from .convert import Prepared
from .playback_analysis import advance, indices
from .progress import report


def _editable(option):
    return not (option.locked or option.mute or option.force_codec or option.codec == 'native')


def _patterns(base, depth, progress):
    tracks = [[] for _ in range(4)]
    uses = Counter()
    for frame, changes in base.events:
        for channel, record in changes.items():
            tracks[channel].append((frame, record))
            uses[record[0]] += 1
    groups = defaultdict(list)
    for channel, track in enumerate(tracks):
        triggers = [i for i, (_, r) in enumerate(track) if r[2]]
        for sequence, first in enumerate(triggers):
            if sequence % 256 == 0:
                report(progress, None, f'Finding held pitch and gain phrases on channel {channel+1}')
            stop = triggers[sequence+1] if sequence+1 < len(triggers) else len(track)
            if not 3 <= stop-first <= 32:
                continue
            start, (sid, _, _, _, offset) = track[first]
            end = track[stop][0] if stop < len(track) else base.frames
            if not sid or not _editable(base.sample_settings[sid-1]) or offset & 65535:
                continue
            if not 0 < end-start <= min(32, 8+4*depth):
                continue
            # At a loop seam the next traversal must reset the accumulator.
            if stop == len(track) and (track[0][0] != 0 or not track[0][1][2]):
                continue
            run = track[first:stop]
            if any(r[0] != sid for _, r in run):
                continue  # an untriggered instrument change carries phase into another packet
            controls = tuple((frame-start, r[1], r[3]) for frame, r in run)
            if len({(gain, step) for _, gain, step in controls}) < 2:
                continue
            groups[sid, offset, end-start, controls].append((channel, start))
    spare = next((sid for sid, option in enumerate(base.sample_settings, 1)
                  if sid <= 31 and sid not in uses and _editable(option)), None)
    candidates = []
    reclaimable = {}
    for (sid, offset, frames, controls), instances in groups.items():
        complete = len(instances)*len(controls) == uses[sid]
        target = sid if complete else spare
        if target is None:
            continue
        # Approximate record IDs and dictionary entries. The ROM packer finally
        # prices cross-channel LZ sharing, descriptors, alignment and lookup tables.
        saving = len(instances)*(len(controls)-1) + 3*(len({r[1:] for r in controls})-1)
        if target not in reclaimable:
            old = base.prepared[target].packed
            shared = any(old in base.prepared[k].packed for k in uses if k and k != target)
            reclaimable[target] = 0 if shared else len(old)
        saving += reclaimable[target]
        candidates.append((saving, sid, target, offset, frames, controls, instances))
    return sorted(candidates, key=lambda row: -row[0])[:4+2*depth]


def _render(packet, phase, frames, controls, spf):
    out = np.empty(frames*spf, dtype=np.int32)
    for i, (frame, gain, step) in enumerate(controls):
        end = controls[i+1][0] if i+1 < len(controls) else frames
        count = (end-frame)*spf
        ids, valid = indices(phase, step, count, packet)
        out[frame*spf:end*spf] = packet.pcm[ids].astype(np.int32) * gain * valid
        phase = advance(phase, step, count, packet)
    return out


def _packet(points, bits, step):
    length = len(points)
    loop = length
    # Detect a fully periodic waveform, or a constant/zero ending which no
    # subsequent note needs to address. Observe the player's minimum loop length.
    raw = points.astype(np.int8).tobytes()
    period = (raw+raw).find(raw, 1)
    if period < length and period << 16 <= step:
        period *= 2
    if 0 < period < length:
        length, loop = period, 0
    else:
        changes = np.flatnonzero(points != points[-1])
        tail = int(changes[-1]+1) if len(changes) else 0
        if points[-1] == 0:
            length = loop = max(1, tail)
        elif length-tail > 1+(step >> 16):
            length, loop = tail+1+(step >> 16), tail
    points = points[:length]
    if bits == 8:
        wire = points.astype(np.int8).tobytes()
    else:
        codes = (points//16+8).astype(np.uint8)
        if length % 2:
            codes = np.append(codes, np.uint8(8))
        wire = (codes[::2] | (codes[1::2] << 4)).tobytes()
    return Prepared(points, wire, loop, bits, 1)


def _encodings(raw, spf, budget):
    low, high = int(raw.min()), int(raw.max())
    common = int(np.gcd.reduce(np.abs(raw)))
    if not common:
        return []
    positions = np.arange(len(raw), dtype=np.int64)
    power = float(raw.astype(float) @ raw)
    choices = []
    # Choose a legal integer pitch. Evaluate the actual 16.16 read indices,
    # including sub-sample drift across frame boundaries.
    rates = {min(spf, k) for k in (1,2,3,4,8,16,32,64,128,spf)}
    steps = {(65536*k+spf-1)//spf for k in rates} | {32768,16384,8192,4096}
    for step in sorted(steps):
        ids = positions*step >> 16
        starts = np.r_[0, np.flatnonzero(np.diff(ids))+1]
        means = np.add.reduceat(raw, starts, dtype=np.int64) / np.diff(np.r_[starts,len(raw)])
        for bits, unit, qmin, qmax in ((4,16,-8,7),(8,1,-128,127)):
            minimum_gain = max(1, ceil(low/(qmin*unit)), ceil(high/(qmax*unit)))
            gain = next((g for g in range(minimum_gain,65) if common % (unit*g) == 0), min(minimum_gain,64))
            points = (np.clip(np.rint(means/(gain*unit)), qmin, qmax).astype(np.int16)*unit)
            error = raw - points[ids].astype(np.int32)*gain
            loss = float(error.astype(float) @ error) / power
            if loss > .0025:
                continue  # keep only close local matches (at most 5% relative RMS)
            packet = _packet(points, bits, step)
            if len(packet.packed) < budget:
                choices.append((loss, len(packet.packed), packet, step, gain))
    if not choices:
        return []
    closest = min(choices, key=lambda row: row[:2])
    smallest = min(choices, key=lambda row: (row[1], row[0]))
    return [closest] if closest is smallest or smallest[1] == closest[1] else [closest, smallest]


def baked_proposals(base, depth=1, progress=None):
    """Bake bounded whole trigger-to-trigger phrases. Reuse one packet across all matched occurrences."""
    from .joint_rewrite import Rewrite
    proposals = []
    spf = base.report['samples_per_frame']
    for budget, sid, target, offset, frames, controls, instances in _patterns(base, depth, progress):
        report(progress, None, f'Baking pitch and gain changes for sample {sid}')
        raw = _render(base.prepared[sid], offset, frames, controls, spf)
        for loss, size, packet, step, gain in _encodings(raw, spf, budget):
            proposals.append((loss, size-budget, sid, target, controls, instances, packet, step, gain))
    retained = {0, *(f for f, _ in base.report.get('filter_events', ()))}
    for loss, cost, sid, target, controls, instances, packet, step, gain in sorted(proposals, key=lambda row: row[:2])[:2+depth]:
        edits = defaultdict(dict)
        for channel, start in instances:
            edits[start][channel] = (target, gain, 1, step, 0)
            for at, _, _ in controls[1:]:
                edits[start+at][channel] = None
        events = []
        for frame, row in base.events:
            if frame in edits:
                row = row.copy()
                for channel, record in edits[frame].items():
                    if record is None:
                        del row[channel]
                    else:
                        row[channel] = record
            if row or frame in retained:
                events.append((frame,row))
        bank, options = base.prepared.copy(), base.sample_settings.copy()
        bank[target] = packet
        options[target-1] = replace(options[target-1], codec='pcm', bits=packet.bits, divide=1)
        label = f'Bake sample {sid} controls into PCM{packet.bits} #{target} ({len(instances)} plays)'
        yield Rewrite(label, 'baked controls', (sid,), bank, events, options, -cost, loss == 0)
