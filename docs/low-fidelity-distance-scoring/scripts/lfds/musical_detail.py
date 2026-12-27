# SPDX-License-Identifier: GPL-3.0-or-later
# Scoring portion of MOD Magic modmagic/musical_detail.py.
"""Reference-conditioned losses for sustained partials and percussive attacks.

Time/frequency median masks follow FitzGerald (DAFx 2010). The two losses
measure separate properties of an aligned mixed PCM8 cue. Neither identifies
a singer or attempts to reconstruct isolated instruments from the mixture.
"""

import numpy as np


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
