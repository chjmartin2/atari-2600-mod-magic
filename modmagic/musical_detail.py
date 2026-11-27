"""Reference-conditioned losses for sustained partials and percussive attacks.

Time/frequency median masks follow FitzGerald (DAFx 2010). The two losses
measure separate properties of an aligned mixed PCM8 cue. Neither identifies
a singer or attempts to reconstruct isolated instruments from the mixture.
"""
from collections import OrderedDict
from hashlib import sha256

import numpy as np

from .progress import report


def _median(x, width, axis):
    padding = [(0, 0), (0, 0)]
    padding[axis] = (width // 2, width // 2)
    view = np.lib.stride_tricks.sliding_window_view(np.pad(x, padding, mode='edge'), width, axis=axis)
    return np.median(view, axis=-1)


class DetailCue:
    """Reusable original spectrum, independent masks and equal-octave evidence."""
    def __init__(self, reference, rate, *, normalized=False):
        reference = np.asarray(reference)
        self.normalized=normalized
        if reference.dtype != (np.float32 if normalized else np.int8) or reference.ndim != 1 or not len(reference):
            raise ValueError('Musical detail requires nonempty mono audio in the selected PCM format.')
        if not np.isfinite(rate) or rate <= 160:
            raise ValueError('Musical detail needs a native sampling rate above 160 Hz.')
        self.length = len(reference)
        self.size = int(2 ** np.clip(round(np.log2(rate * .046)), 6, 11))
        self.hop = self.size // 4
        self.window = np.sqrt(np.hanning(self.size + 1)[:-1]).astype(np.float32)
        self.scale = 2. / self.window.sum()
        self.ref = self._stft(reference*128 if normalized else reference)
        mag = np.abs(self.ref)
        sustained = _median(mag, 9, 0)
        broad = _median(mag, 9, 1)
        self.tone_mask = sustained**2 / (sustained**2 + broad**2 + 1.e-8)
        self.attack_mask = 1. - self.tone_mask
        earlier = np.pad(mag, ((2, 0), (0, 0)), mode='edge')
        self.flux = np.maximum(0., mag - np.minimum(earlier[:-2], earlier[1:-1]))
        # At least half a signed-PCM8 step of sinusoidal amplitude. Requiring
        # evidence in the *reference* prevents added buzz from creating votes.
        nearby = np.pad(mag, ((0, 0), (1, 1)), mode='edge')
        nearby = np.maximum.reduce((nearby[:, :-2], nearby[:, 1:-1], nearby[:, 2:]))
        around = np.pad(nearby, ((3, 3), (0, 0)), mode='edge')
        persists = np.minimum(around[:-6], around[6:]) >= np.maximum(.5, .32*mag)
        tones = np.where((self.tone_mask > .75) & (sustained >= .5) & persists,
                         np.minimum(mag, sustained*2) * self.tone_mask, 0.)
        attacks = np.where((self.attack_mask > .55) & (self.flux >= .5),
                           self.flux * self.attack_mask, 0.)
        frequency = np.fft.rfftfreq(self.size, 1. / rate)
        self.probes = {}
        for name, strength in (('tone', tones), ('attack', attacks)):
            probes = []
            low = 70.
            while low < min(.48*rate, 7200.):
                bins = np.flatnonzero((frequency >= low) & (frequency < min(low*2, .48*rate, 7200.)))
                low *= 2.
                if not len(bins):
                    continue
                indices = bins[strength[:,bins].argmax(axis=1)]
                rows = np.nonzero(strength[np.arange(len(mag)), indices] >= .5)[0]
                if len(rows):
                    probes.append((rows, indices[rows]))
            self.probes[name] = probes

    def _stft(self, pcm):
        half = self.size // 2
        pad = np.pad(pcm.astype(np.float32), (half, half + self.hop-1))
        frames = np.lib.stride_tricks.sliding_window_view(pad, self.size)[::self.hop]
        return np.fft.rfft(frames * self.window, axis=1) * self.scale

    def _candidate(self, pcm):
        pcm = np.asarray(pcm)
        if pcm.dtype != (np.float32 if self.normalized else np.int8) or pcm.shape != (self.length,):
            raise ValueError('Musical detail requires aligned audio in the original cue format.')
        return self._stft(pcm*128 if self.normalized else pcm)

    def losses(self, pcm):
        """Absolute matched-component level error in dB, capped at 24 per probe."""
        cand = self._candidate(pcm)
        mag = np.abs(cand)
        earlier = np.pad(mag, ((2, 0), (0, 0)), mode='edge')
        flux = np.maximum(0., mag - np.minimum(earlier[:-2], earlier[1:-1]))
        losses = {}
        for role, probes in self.probes.items():
            sums = np.zeros(len(cand), np.float64)
            counts = np.zeros(len(cand), np.int32)
            for rows, bins in probes:
                if role == 'tone':
                    # Estimate the candidate component coherent with the
                    # original partial over five frames. An unrelated noise
                    # floor in the same frequency band rarely sustains phase.
                    times = np.clip(rows[:,None] + np.arange(-2,3), 0, len(cand)-1)
                    src = self.ref[times, bins[:,None]]
                    projection = np.abs(np.sum(cand[times, bins[:,None]] * src.conj(), axis=1))
                    energy = np.sum(np.abs(src)**2, axis=1)
                    ratio = (projection + .04) / (energy + .04)
                else:
                    ratio = (flux[rows,bins] + .20) / (self.flux[rows,bins] + .20)
                ratio[np.abs(ratio-1.) < 1.e-6] = 1.
                errors = np.minimum(np.abs(20*np.log10(np.maximum(ratio, 1.e-5))), 24.)
                sums[rows] += errors
                counts[rows] += 1
            active = counts > 0
            losses[role] = float(np.mean(sums[active]/counts[active])) if active.any() else None
        return losses

    def correction(self, pcm, role):
        """Return a time-domain residual suggested by one reference-defined component."""
        cand = self._candidate(pcm)
        mask = self.tone_mask if role == 'tone' else self.attack_mask
        error = (self.ref - cand) * mask**2
        # Restore original phase and amplitude only where the source has
        # evidence. This reduces a loud drum's influence on the tonal proposal.
        error *= np.minimum(np.abs(self.ref) / .5, 1.)
        frames = np.fft.irfft(error / self.scale, n=self.size, axis=1) * self.window
        output = np.zeros(self.hop*(len(frames)-1)+self.size, np.float32)
        weight = np.zeros_like(output)
        for i, frame in enumerate(frames):
            span = slice(i*self.hop, i*self.hop+self.size)
            output[span] += frame
            weight[span] += self.window**2
        keep = slice(self.size//2, self.size//2+self.length)
        return output[keep] / np.maximum(weight[keep], 1.e-5)


class DetailWatch:
    """Freeze original cue locations for one search and compare every finalist on those same cues."""
    def __init__(self, original, baseline, rate, dac, groups, progress=None, *, dither=True):
        width = min(len(original), max(1, round(rate*.75)))
        # Sample the whole duration, including long premixed instruments. Add
        # tracker-defined windows so a brief instrument has an opportunity too.
        seeds = set(np.linspace(0, len(original)-width, min(32, 1+len(original)//width), dtype=int))
        seeds.update(min(len(original)-width, a) for spans in groups.values() for a,_ in spans)
        rows = []
        for i,a in enumerate(sorted(seeds)):
            if i%8 == 0:
                report(progress, None, 'Locating exposed sustained notes and drum attacks')
            a = int(a)
            end = a+width
            cue = DetailCue(original[a:end], rate)
            losses = cue.losses(baseline[a:end])
            rows.append((a, end, losses))
        # One most damaged example of each role in each third, plus the
        # opening. A single loud or repeatedly triggered voice cannot occupy
        # the entire watch list. Exact PCM indices are saved in the report.
        selected = {0}
        for section in np.array_split(np.arange(len(rows)), min(3,len(rows))):
            for role in ('tone', 'attack'):
                active = [int(i) for i in section if rows[i][2][role] is not None]
                if active:
                    selected.add(max(active, key=lambda i: rows[i][2][role]))
        self.cues = {}
        self.baseline = {}
        self.margins = {}
        self.scouted = len(rows)
        self.vetoes = []
        self.cache = OrderedDict()
        for i in sorted(selected):
            a, b, losses = rows[i]
            cue = DetailCue(original[a:b], rate)
            span = (a,b)
            self.cues[span] = cue
            self.baseline[span] = losses
            # Measure sensitivity to one change of error-feedback phase on
            # the same original cue, at the user's actual DAC resolution.
            # The 0.25 dB minimum is an engineering tolerance, not a JND.
            raw = original[a:b].astype(np.int32)*64
            alternates = [(dac.quantize(raw, dither, c)[0]*dac.pcm8_step).astype(np.int8)
                          for c in (0, 1 << (dac.shift-1))]
            one, two = (cue.losses(x) for x in alternates)
            self.margins[span] = {role: max(.25, abs(one[role]-two[role]))
                                  for role in losses if losses[role] is not None}

    def measure(self, pcm):
        result = {}
        for span, cue in self.cues.items():
            a,b = span
            clip = pcm[a:b]
            key = (span, sha256(clip).digest())
            if key not in self.cache:
                self.cache[key] = cue.losses(clip)
                if len(self.cache)>128:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            result[span] = self.cache[key]
        return result

    def preserves(self, before, after):
        old, new = self.measure(before), self.measure(after)
        for span, margins in self.margins.items():
            for role, margin in margins.items():
                # Anchor both to the previous winner and to the starting ROM.
                # Successive small changes must not accumulate an erased lead.
                anchor = min(old[span][role], self.baseline[span][role])
                if new[span][role] > anchor + margin:
                    self.vetoes.append(dict(role=role, start_sample=span[0], end_sample=span[1],
                                            anchor_db=anchor, trial_db=new[span][role], margin_db=margin))
                    return False
        return True

    def summary(self, pcm, rate):
        measured = self.measure(pcm)
        cues = [dict(start_sample=a, end_sample=b, starting_db=self.baseline[a,b],
                     selected_db=measured[a,b], tolerance_db=self.margins[a,b]) for a,b in self.cues]
        return dict(version=1, rate_hz=rate, scouted_cues=self.scouted, cues=cues,
                    unit='dB of matched-component level error', probe_ceiling_db=24.,
                    guards=['sustained partials', 'percussive attacks'], vetoes=list(self.vetoes))


def compare_decoded_pcm(scorer, space, incumbent, trial, *, watch=None, before_z=None, after_z=None):
    """Weight-free comparison of two actual decoded PCM8 outputs on one native reference.

    Pass a shared DetailWatch to retain identical cues and an original anchor
    throughout a search. Omitting it anchors a stand-alone A/B at incumbent.
    Previously measured standard whole-song Z values can be reused.
    """
    from .pareto_space import AXES
    if watch is None:
        watch = DetailWatch(scorer.original,incumbent,scorer.rate,scorer.dac,
                            scorer.presence_groups(),scorer.progress,dither=scorer.output_dither)
    if before_z is None:
        before_z = scorer.whole_distance_pcm8(incumbent)
    if after_z is None:
        after_z = scorer.whole_distance_pcm8(trial)
    before = (*space.song_errors(incumbent)[0],before_z)
    after = (*space.song_errors(trial)[0],after_z)
    before_by = scorer.presence_details_pcm8(incumbent)
    after_by = scorer.presence_details_pcm8(trial)
    before_presence = scorer.balance_presence(before_by)
    after_presence = scorer.balance_presence(after_by)
    worse = [axis for (axis,_,_),a,b in zip(AXES,before,after) if b>a]
    detail_ok = watch.preserves(incumbent,trial)
    presence_ok = scorer.presence_accepts(after_presence,before_presence)
    return dict(reference_pcm8_sha256=space.reference_hash,axes=[name for name,_,_ in AXES],
                incumbent=list(before),trial=list(after),delta=[b-a for a,b in zip(before,after)],
                incumbent_pcm8_sha256=sha256(incumbent).hexdigest(),trial_pcm8_sha256=sha256(trial).hexdigest(),
                worsened_axes=worse,incumbent_presence=before_presence,trial_presence=after_presence,
                presence_by_instrument_delta={sid:value-before_by[sid] for sid,value in after_by.items()},
                presence_preserved=bool(presence_ok),detail_preserved=detail_ok,
                detail_veto=None if detail_ok else watch.vetoes[-1],
                equivalent_axes=before==after,
                no_regression=not worse and bool(presence_ok) and detail_ok)
