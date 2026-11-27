"""Propose small integer gain edits from the error in the actual mixed Atari output."""
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from . import led_filter
from .convert import render_result
from .dac import volume_dac
from .joint_rewrite import Rewrite
from .progress import report
from .z_refine_cues import _voice_runs


@dataclass(frozen=True)
class _GainEdit:
    channel: int
    owner: int
    start: int
    end: int
    sid: int
    gain: int
    step: int
    delta: int
    benefit: float
    fraction: float
    resets_carry: bool
    edges: int


def _anchors(reference, played, spf, groups, presence, depth):
    # Each part of the song gets a vote. Also seek large relative errors in
    # quiet passages and look inside the reference's weakest instrument cues.
    a = reference.reshape(-1, spf)[:, ::max(1, spf//12)].astype(np.float32)
    b = played.reshape(-1, spf)[:, ::max(1, spf//12)].astype(np.float32)
    absolute = np.mean((a-b)**2, axis=1)
    relative = absolute / np.maximum(36., np.mean(a*a, axis=1))
    frames = len(absolute)
    picks = set()
    boundaries = np.linspace(0, frames, min(frames, 8+2*depth)+1, dtype=int)
    def add(start, end):
        if end > start:
            picks.add(int(start + np.argmax(absolute[start:end])))
            picks.add(int(start + np.argmax(relative[start:end])))
    for start, end in zip(boundaries, boundaries[1:]):
        add(start, end)
    for sid in sorted((sid for sid in groups if sid), key=lambda i: (-presence.get(i,0.), i))[:5+depth]:
        for first, last in groups[sid]:
            add(max(0,first//spf), min(frames,(last+spf-1)//spf))
    return sorted(picks)


def _original_tracks(owners):
    tracks = [([], []) for _ in range(4)]
    for frame, changes in sorted((owners or {}).items()):
        for ch, sid in changes.items():
            tracks[ch][0].append(frame)
            tracks[ch][1].append(sid)
    return tracks


def _impulse(coefficients):
    b, a1, a2 = np.asarray(coefficients) / 4096.
    response = np.zeros(48)
    for i in range(len(response)):
        response[i] = (b*(1,2,1)[i] if i < 3 else 0.) - (a1*response[i-1] if i else 0.)
        if i > 1:
            response[i] -= a2*response[i-2]
    return response


def _fit_gain(wave, original, played, raw, carry, gain, dac, dither, impulse, filter_mask):
    if impulse is not None and np.any(filter_mask):
        # Filter state is linear apart from integer rounding. This probe is a
        # shortlist estimate. A finalist goes through the normal continuous renderer.
        wave = np.where(filter_mask, np.convolve(wave, impulse)[:len(wave)], wave)
    energy = float(wave @ wave)
    if energy == 0.:
        return None
    residual = original - played
    error = float(residual @ residual)
    if not error:
        return None
    center = int(np.rint(64*(residual @ wave)/energy))
    deltas = {max(-gain, min(64-gain, max(-5, min(5, d)))) for d in (center-1,center,center+1,-1,1)}
    best = None
    for delta in sorted(deltas - {0}):
        change = np.rint(wave * delta).astype(np.int64)
        levels, _, _ = dac.quantize(raw + change, dither, carry)
        after = original - levels.astype(np.int32)*dac.pcm8_step
        benefit = error - float(after @ after)
        if benefit <= 0:
            continue
        resets = (not dither or int(change.sum()) % (1 << dac.shift) == 0)
        rank = (benefit, resets, -abs(delta))
        if best is None or rank > best[0]:
            best = rank, delta, benefit, benefit / max(error, 4 * len(wave)), resets
    return best[1:] if best else None


def _apply(base, edits):
    schedule = dict(base.events)
    frames = base.frames
    for edit in edits:
        ch = edit.channel
        row = schedule.get(edit.start, {}).copy()
        old = row.get(ch, (edit.sid, edit.gain, 0, edit.step, 0))
        row[ch] = old[0], edit.gain + edit.delta, old[2], old[3], old[4]
        schedule[edit.start] = row
        # The next existing record sets the gain explicitly. An inserted
        # restore must hold the accumulator; frame zero handles loop reset.
        if edit.end < frames and ch not in schedule.get(edit.end, {}):
            row = schedule.get(edit.end, {}).copy()
            row[ch] = edit.sid, edit.gain, 0, edit.step, 0
            schedule[edit.end] = row
    label = ', '.join(f'voice {e.channel+1} frame {e.start} gain {e.delta:+d}' for e in edits)
    ids = tuple(sorted({e.owner for e in edits}))
    return Rewrite('Adjust ' + label, 'local gain controls', ids, base.prepared, sorted(schedule.items()),
                   base.sample_settings, -sum(e.edges for e in edits), False)


def control_upgrades(base, evaluate, *, depth=1, progress=None):
    """Find bounded frame-level gain corrections. The packer decides actual size and quality."""
    report(progress, None, 'Finding quiet and high-error mixed passages for gain controls')
    original = evaluate.original
    played = evaluate.pcm8(base)
    if np.array_equal(original, played):
        return
    owners = getattr(evaluate, '_original_owners', None)
    options = base.sample_settings
    protected = {i for i, opt in enumerate(options, 1) if opt.locked or opt.mute}
    if base.report.get('joint_event_schedule') and owners is None and protected:
        return  # No reliable way to attribute a borrowed packet to a protected original.
    original_tracks = _original_tracks(owners)
    settings = base.report['settings']
    spf, frames = base.report['samples_per_frame'], base.frames
    anchors = _anchors(original, played, spf, evaluate.presence_groups(), evaluate.presence_details(base), depth)
    runs = _voice_runs(base.events, base.prepared, spf, len(played))
    grouped = dict(base.events)
    dac = volume_dac(settings.get('dual_volume', False))
    dither = settings.get('output_dither', False)
    raw = (evaluate.render.raw(base) if hasattr(evaluate.render, 'raw') else render_result(base, raw_mix=True))
    carries = np.zeros(frames, dtype=np.int64)
    if dither:
        sums = raw.reshape(frames, spf).sum(axis=1, dtype=np.int64)
        carries[0] = dac.initial_carry
        carries[1:] = (dac.initial_carry + np.cumsum(sums[:-1])) % (1 << dac.shift)
    enabled = np.zeros(frames, dtype=bool)
    impulse = None
    if base.report.get('led_filter'):
        switches = list(base.report['filter_events']) + [(frames, False)]
        for (begin, on), (end, _) in zip(switches, switches[1:]):
            enabled[begin:end] = on
        impulse = _impulse(led_filter.playback_coefficients(base.report))
    edits = []
    for ch, track in enumerate(runs):
        report(progress, None, f'Fitting gain at mixed error peaks on voice {ch+1}')
        starts = [run.start//spf for run in track]
        owner_frames, owner_ids = original_tracks[ch]
        seen = set()
        for ordinal, anchor in enumerate(anchors):
            if ordinal % 16 == 0:
                report(progress, None, f'Checking voice {ch+1} gain around frame {anchor:,}')
            i = bisect_right(starts, anchor)-1
            run = track[i]
            if not run.sid or not run.gain or run.sid in protected:
                continue
            left, right = starts[i], starts[i+1] if i+1 < len(track) else frames
            owner = run.sid
            if owners is not None:
                oi = bisect_right(owner_frames, anchor)-1
                if oi < 0 or not owner_ids[oi] or owner_ids[oi] in protected:
                    continue
                owner = owner_ids[oi]
                left = max(left, owner_frames[oi])
                if oi+1 < len(owner_frames):
                    right = min(right, owner_frames[oi+1])
            packet = base.prepared[run.sid]
            spans = [(anchor, min(right, anchor+3))]
            if right-left <= 12:
                spans.append((left, right))
            else:
                spans.append((left, left+3) if anchor-left <= 6 else (max(left,anchor-2), min(right,anchor+4)))
            for first, last in spans:
                if (first,last) in seen:
                    continue
                seen.add((first,last))
                a, b = first*spf, last*spf
                positions = run.phase + np.arange(a-run.start,b-run.start, dtype=np.int64)*run.step
                indices = positions >> 16
                n = len(packet.pcm)
                if packet.loop_start < n:
                    indices = np.where(indices < n, indices, packet.loop_start+(indices-packet.loop_start)%(n-packet.loop_start))
                wave = packet.pcm[np.minimum(indices,n-1)].astype(np.float64) * (indices < n)
                result = _fit_gain(wave, original[a:b].astype(np.int32), played[a:b].astype(np.int32),
                                   raw[a:b], carries[first], run.gain, dac, dither, impulse,
                                   np.repeat(enabled[first:last], spf) if impulse is not None else None)
                if result:
                    delta, benefit, fraction, resets = result
                    edges = int(ch not in grouped.get(first, {})) + int(last != frames and ch not in grouped.get(last, {}))
                    edits.append(_GainEdit(ch, owner, first, last, run.sid, run.gain, run.step, delta,
                                           benefit, fraction, resets, edges))
    if not edits:
        return
    # First consider gain changes that leave the downstream DAC carry intact.
    # Include both large total improvements and improvements in quiet instruments.
    absolute = sorted(edits, key=lambda e: (not e.resets_carry, -e.benefit, e.edges))
    relative = sorted(edits, key=lambda e: (not e.resets_carry, -e.fraction, e.edges))
    cheapest = sorted(edits, key=lambda e: (e.edges, not e.resets_carry, -e.benefit))
    # Once less than a short packet fits, cheap existing event records can be
    # the only way to use the last few bytes. Widen this shortlist before
    # reporting that the remaining space has no verified use.
    free = 32768 - base.report.get('used_bytes', 0)
    limit = (16 + 4*depth) if 0 < free <= 128 else (4 + depth)
    chosen = []
    for row in zip(absolute, relative, cheapest):
        for edit in row:
            if edit in chosen:
                continue
            if any(x.channel == edit.channel and edit.start < x.end and x.start < edit.end for x in chosen):
                continue
            chosen.append(edit)
        if len(chosen) >= limit:
            break
    if len(chosen) > 1:
        yield _apply(base, chosen[:3])
    for edit in chosen:
        yield _apply(base, [edit])
