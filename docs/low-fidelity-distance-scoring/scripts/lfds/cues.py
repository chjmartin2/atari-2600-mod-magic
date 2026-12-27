# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference cue selection from MOD Magic z_context.py and musical_detail.py."""
import numpy as np

from .musical_detail import DetailCue


def diverse_cues(pcm, width):
    """Select contrasting passages in the source, including detail inside a long sample."""
    length=len(pcm)
    if length <= width:
        return ((0,length),)
    starts=np.unique(np.linspace(0,length-width,min(96,2+length//width),dtype=np.int64))
    if len(starts)<=4:
        return tuple((int(s),int(s)+width) for s in starts)
    # Closely spaced spectra are averaged within each passage. Centering the
    # log-band powers makes a louder copy a poor source of novelty.
    size=min(512,width)
    taper=np.hanning(size)
    edges=np.unique(np.geomspace(1,size//2+1,15).astype(int))[:-1]
    profiles=[]
    rms=[]
    for start in starts:
        clip=pcm[start:start+width].astype(np.float32)
        blocks=np.lib.stride_tricks.sliding_window_view(clip,size)[::max(1,size//2)]
        power=np.mean(np.abs(np.fft.rfft(blocks*taper))**2,axis=0)
        bands=np.log1p(np.add.reduceat(power,edges))
        profiles.append(bands-bands.mean())
        rms.append(np.sqrt(np.mean(clip**2)))
    # Drop near-silent padding from scene selection. Tracker-triggered quiet
    # instruments still have their own independent cues.
    eligible=np.flatnonzero(np.asarray(rms)>=max(1.,.02*max(rms)))
    if not len(eligible):
        return ((0,width),)
    features=np.asarray(profiles)[eligible]
    first=int(np.argmin(np.sum((features-np.median(features,axis=0))**2,axis=1)))
    chosen=[first]
    nearest=np.full(len(features),np.inf)
    for _ in range(min(4,len(features))-1):
        nearest=np.minimum(nearest,np.sum((features-features[chosen[-1]])**2,axis=1))
        nearest[chosen]=-1
        chosen.append(int(np.argmax(nearest)))
    return tuple(sorted((int(starts[eligible[i]]),int(starts[eligible[i]])+width) for i in chosen))


def balance_presence(scores):
    voices = sorted(value for instrument, value in scores.items() if instrument)
    if not voices:
        return scores[0]
    worst = voices[3 * len(voices) // 4:]
    instrument_mean = .75 * sum(voices) / len(voices) + .25 * sum(worst) / len(worst)
    return .8 * instrument_mean + .2 * scores[0]


def _calibrated_margins(cue, original, roles, dac, dither):
    if dac == "generic" or not dither:
        return {role: .25 for role in roles}
    # Original signed mixer and error-feedback carry rules from modmagic/dac.py.
    shift, lower, upper, step = (10, -8, 7, 16) if dac == "single" else (9, -16, 14, 8)
    total = np.cumsum(original.astype(np.int32) * 64, dtype=np.int64)
    measurements = []
    for carry in (0, 1 << (shift - 1)):
        levels = np.diff((total + carry) >> shift, prepend=0)
        pcm = (np.clip(levels, lower, upper) * step).astype(np.int8)
        measurements.append(cue.losses(pcm))
    first, second = measurements
    return {role: max(.25, abs(first[role] - second[role])) for role in roles}


class FixedWatch:
    """Select tone and attack probes once, against the common starting candidate."""

    def __init__(self, reference, anchor, rate, groups, dac, dither):
        width = min(len(reference), max(1, round(rate * .75)))
        count = min(32, 1 + len(reference) // width)
        starts = set(np.linspace(0, len(reference) - width, count, dtype=int))
        starts.update(min(len(reference) - width, a) for spans in groups.values() for a, _ in spans)
        rows = []
        for start in sorted(starts):
            start = int(start)
            end = start + width
            cue = DetailCue(reference[start:end], rate)
            rows.append((start, end, cue.losses(anchor[start:end])))

        selected = {0}
        for section in np.array_split(np.arange(len(rows)), min(3, len(rows))):
            for role in ("tone", "attack"):
                active = [int(i) for i in section if rows[i][2][role] is not None]
                if active:
                    selected.add(max(active, key=lambda i: rows[i][2][role]))
        self.entries = []
        for i in sorted(selected):
            start, end, anchor_db = rows[i]
            cue = DetailCue(reference[start:end], rate)
            roles = [role for role, value in anchor_db.items() if value is not None]
            margins = _calibrated_margins(cue, reference[start:end], roles, dac, dither)
            self.entries.append((start, end, cue, anchor_db, margins))

    def measure(self, pcm, rate):
        return [dict(start_sample=a, end_sample=b, start_seconds=a/rate, end_seconds=b/rate,
                     starting_db=seed, selected_db=cue.losses(pcm[a:b]), tolerance_db=margins)
                for a, b, cue, seed, margins in self.entries]
