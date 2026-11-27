"""Reduce the offset vocabulary of a granular score without moving its notes."""
from collections import Counter, defaultdict

import numpy as np

from .pack import BANK_HEADER_BYTES, EncoreCapacityError, event_layout, score_payload


def footprint(events, frames, clock, *, sequential=False):
    notes, encoded, width = score_payload(events, frames, clock,sequential=sequential)
    _, commands, tables, _, _ = event_layout(encoded, width, BANK_HEADER_BYTES)
    # SongNote is a 12-byte aligned C structure; it is additional to the byte stream.
    dictionary = 12 * len(notes)
    return dict(score_bytes=len(encoded) + dictionary,
                streamed_bytes=len(commands), resident_bytes=len(tables) + dictionary)


def score_only_error(reference, trial, count):
    """Compare the two rendered DAC outputs with identical instrument packets."""
    from ..openmpt_output import record_cartridge
    before=record_cartridge(reference,samples_per_frame=count,physical_encore=True)
    after=record_cartridge(trial,samples_per_frame=count,physical_encore=True)
    mean=before.mean(dtype=np.float64)
    energy=error=0.
    for first in range(0,len(before),65536):
        a=before[first:first+65536].astype(np.float64)
        b=after[first:first+65536]
        energy+=np.sum((a-mean)**2)
        error+=np.sum((a-b)**2)
    return dict(exact_dac_match=bool(error==0),score_only_snr_db=(
        float(10*np.log10(energy/error)) if energy>0 and error>0 else None))


def offset_palettes(bank):
    """Choose nested sets of actual starts, weighted by audible use and PCM similarity.

    Keep the normal attack (offset zero) and looped instruments intact. Compare
    short waveforms in the encoded packet domain, where the player reads them.
    """
    uses = defaultdict(Counter)
    for _, changes in bank.events:
        for sid, gain, trigger, _, phase in changes.values():
            if sid and trigger and phase:
                uses[sid][phase >> 16] += gain * gain
    palettes = {}
    for sid, weights in uses.items():
        packet = bank.prepared[sid]
        if (len(weights) < 2 or bank.sample_settings[sid-1].locked
                or packet.loop_start != len(packet.pcm)):
            continue
        starts = np.array(sorted(weights))
        counts = np.array([weights[start] for start in starts], dtype=float)
        # A reference offset may be near the end. Unlooped playback then produces silence.
        span = max(1, min(2048, int(np.median(np.diff(starts)))))
        positions = starts[:, None] + np.linspace(0, span-1, min(span,128)).astype(int)
        signal = np.where(positions < len(packet.pcm),
                          packet.pcm[np.minimum(positions,len(packet.pcm)-1)], 0).astype(float)
        selected = []
        nearest = np.zeros(len(starts), dtype=int)
        distance = np.full(len(starts), np.inf)
        next_index = int(np.argmax(counts))
        levels = {}
        # Bound work on arbitrary sample-offset scores. Only one distance column
        # is needed per representative, even for a very large vocabulary.
        for n in range(1,min(len(starts),128)+1):
            selected.append(next_index)
            cost = np.mean((signal-signal[next_index])**2,axis=1)
            improved = cost < distance
            nearest[improved] = next_index
            distance = np.minimum(distance,cost)
            nearest[next_index] = next_index
            if n in (1,2,4,8,16,32,64,128):
                mapped=starts[nearest]
                levels[n] = dict(zip(starts.tolist(),mapped.tolist()))
                if n==min(32,2**(len(starts).bit_length()-1)):
                    # The gentle pass keeps the literal offset whenever a short
                    # waveform match exceeds 25% RMS error (one DAC unit floor).
                    energy=np.mean(signal**2,axis=1)
                    gentle=np.where(distance<=np.maximum(1.,energy/16),mapped,starts)
                    levels['gentle']=dict(zip(starts.tolist(),gentle.tolist()))
            priority = counts * distance
            priority[selected] = -1
            next_index = int(np.argmax(priority))
        palettes[sid] = levels
    return palettes


def variants(bank):
    clock = bank.report.get('event_codec_info')
    before = footprint(bank.events,bank.frames,clock)
    try:
        exact_literal = footprint(bank.events,bank.frames,clock,sequential='grain')
    except EncoreCapacityError:
        exact_literal = None
    palettes = offset_palettes(bank)
    previous = None
    for limit in ('gentle',128,64,32,16,8,4,2,1):
        maps = {sid: levels[limit] for sid,levels in palettes.items() if limit in levels}
        if not maps:
            continue
        schedule = []
        changed = 0
        for frame, changes in bank.events:
            rewritten = {}
            for ch, record in changes.items():
                sid, gain, trigger, step, phase = record
                if trigger and phase and sid in maps:
                    new_phase = maps[sid][phase >> 16] << 16
                    if new_phase != phase:
                        record = (sid,gain,trigger,step,new_phase)
                        changed += 1
                rewritten[ch] = record
            schedule.append((frame,rewritten))
        if not changed or schedule == previous:
            continue
        previous = schedule
        after = footprint(schedule,bank.frames,clock)
        span = footprint(schedule,bank.frames,clock,sequential=True)
        sequential = span['resident_bytes'] <= after['resident_bytes']
        if sequential:
            after = span
        try:
            literal = footprint(schedule,bank.frames,clock,sequential='grain')
        except EncoreCapacityError:
            literal = None
        if literal and (literal['resident_bytes'] < after['resident_bytes'] or
                        not sequential and literal['score_bytes'] < after['score_bytes']):
            sequential,after = 'grain',literal
        baseline_bytes = min(before['score_bytes'],exact_literal['score_bytes']) if exact_literal else before['score_bytes']
        if after['resident_bytes'] >= before['resident_bytes'] or after['score_bytes'] >= baseline_bytes:
            continue
        yield schedule, dict(method='waveform-matched grain offsets', profile=str(limit),
                             offsets_per_instrument=None if limit=='gentle' else limit,
                             changed_triggers=changed, triggers=sum(r[2] for _,cs in bank.events for r in cs.values()),
                             sequential=sequential, before=before, exact_grain_stream=exact_literal, after=after)
