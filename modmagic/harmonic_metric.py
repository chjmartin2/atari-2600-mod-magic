"""Diagnostic for harmonic detail in aligned native-rate, signed PCM8 mixes.

Lower values indicate a closer match. The scale is unitless. Individual
instrument passages are the intended comparison. Full tracks are processed
in bounded, nonoverlapping cues so their length does not size an FFT matrix.
"""
import math

import numpy as np


MAX_CUE_SECONDS = 4.


def _pcm8(values):
    pcm = np.asarray(values)
    if (pcm.ndim != 1 or not pcm.size or pcm.dtype.kind != 'i'
            or (pcm.dtype != np.int8 and (pcm.min() < -128 or pcm.max() > 127))):
        raise ValueError('Expected a nonempty mono signal in signed PCM8 levels.')
    return pcm.astype(np.int8, copy=False)


def _spectrum(pcm, window):
    size = len(window)
    padded = np.pad(pcm.astype(np.float64), (size // 2, size // 2))
    blocks = np.lib.stride_tricks.sliding_window_view(padded, size)[::size // 4]
    return np.fft.rfft(blocks * window, axis=1) * (4 / size)


class _Cue:
    def __init__(self, pcm, rate):
        size = 1024 if rate >= 12000 else 512
        self.window = np.hanning(size)
        reference = _spectrum(pcm, self.window)
        magnitude = np.abs(reference)
        self.broadband = np.maximum(.1, np.sqrt(np.sum(magnitude**2, axis=1)))

        # Select resolved peaks from the reference. Keep peaks with a nearby
        # second/third harmonic or subharmonic to cover tonal instruments.
        peak = (magnitude >= np.roll(magnitude, 1, axis=1)) & (magnitude > np.roll(magnitude, -1, axis=1))
        flanks = sum(np.roll(magnitude, k, axis=1) for k in (-5, -4, -3, 3, 4, 5)) / 6
        peak &= (magnitude > 1.5*flanks + .2) & (magnitude > .006*self.broadband[:, None])
        lowest = max(2, round(75*size/rate)) if rate > 150 else magnitude.shape[1]
        peak[:, :lowest] = False
        peak[:, -5:] = False
        nearby = peak | np.roll(peak, 1, axis=1) | np.roll(peak, -1, axis=1)
        bins = np.arange(magnitude.shape[1])
        harmonic = np.zeros_like(peak)
        for multiple in (2, 3):
            roots = bins[bins * multiple < len(bins)]
            harmonic[:, roots] |= nearby[:, roots * multiple]
            parent = np.rint(bins / multiple).astype(int)
            harmonic |= nearby[:, parent] & (np.abs(bins - multiple * parent) <= 1)
        selected = peak & harmonic
        self.frame, self.bin = np.nonzero(selected if selected.any() else peak)

        # Give occupied octaves equal weight within each occupied frame.
        octave = np.floor(np.log2(np.maximum(1, self.bin))).astype(int)
        counts = np.bincount(self.frame*16 + octave, minlength=len(magnitude)*16).reshape(-1, 16)
        active_octaves = (counts > 0).sum(axis=1)
        weights = 1 / np.maximum(1, counts[self.frame, octave]) / np.maximum(1, active_octaves[self.frame])
        self.weights = weights / max(1., weights.sum())
        self.level = magnitude[self.frame, self.bin]
        # Retain only the five-frame neighborhoods used to calculate temporal
        # coherence. Magnitude of the complex cross-spectrum tolerates a
        # constant phase offset and a global inversion of polarity.
        self.neighbors = np.clip(self.frame[:, None] + np.arange(-2, 3), 0, len(magnitude)-1)
        partials = reference[self.neighbors, self.bin[:, None]]
        self.conjugate = partials.conj()
        self.power = np.sum(abs(partials)**2, axis=1)

    def components(self, pcm):
        candidate = _spectrum(pcm, self.window)
        magnitude = np.abs(candidate)
        broadband = np.maximum(.1, np.sqrt(np.sum(magnitude**2, axis=1)))
        gain = np.clip(broadband / self.broadband, .125, 8.)

        partials = candidate[self.neighbors, self.bin[:, None]]
        cross = np.abs(np.sum(partials * self.conjugate, axis=1))
        denominator = np.maximum(.03, np.sqrt(self.power * np.sum(abs(partials)**2, axis=1)))
        coherence = float(self.weights @ (1-np.clip(cross/denominator, 0, 1)))
        relative = (magnitude[self.frame, self.bin] / gain[self.frame] + .2) / (self.level + .2)
        shape = float(self.weights @ (np.minimum(np.abs(20*np.log10(relative)), 18)/18))
        db = 20 * np.log10(gain)
        excess = float(np.mean(np.clip(db/12, 0, 1)))
        collapse = float(np.mean(np.clip((-db-6)/12, 0, 1)))
        score = .52*coherence + .40*shape + .08*(excess + collapse)
        return dict(score=score, coherence=coherence, relative_partial_level=shape,
                    excess_level=excess, severe_attenuation=collapse)


class HarmonicReference:
    """Cache one short original cue or stream a complete song as four-second cues."""
    def __init__(self, reference_pcm8, rate):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Expected a positive finite native sample rate.')
        self.rate = rate
        self.reference = _pcm8(reference_pcm8).copy()
        self.reference.flags.writeable = False
        limit = MAX_CUE_SECONDS * rate
        # The endpoints of an aligned four-second tracker cue can round in
        # opposite directions at a nonintegral native DAC rate.
        self.width = max(1, math.ceil(limit)) if limit < self.reference.size else self.reference.size
        self._short = _Cue(self.reference, rate) if self.reference.size <= self.width else None

    def iter_cues(self, candidate_pcm8):
        """Yield (start sample, exclusive end sample, component scores) at original sample indices."""
        candidate = _pcm8(candidate_pcm8)
        if candidate.size != self.reference.size:
            raise ValueError('Harmonic comparison requires aligned, equal-duration PCM.')
        for start in range(0, len(self.reference), self.width):
            end = min(len(candidate), start + self.width)
            reference = self.reference[start:end]
            if np.array_equal(reference, candidate[start:end]):
                result = dict(score=0., coherence=0., relative_partial_level=0.,
                              excess_level=0., severe_attenuation=0.)
            else:
                cue = self._short if self._short is not None else _Cue(reference, self.rate)
                result = cue.components(candidate[start:end])
            yield start, end, result

    def components(self, candidate_pcm8):
        """Return bounded losses, all lower-is-closer, weighted by native cue lengths."""
        total = {}
        for start, end, result in self.iter_cues(candidate_pcm8):
            fraction = (end - start) / len(self.reference)
            for name, value in result.items():
                total[name] = total.get(name, 0.) + fraction * value
        return total

    def score(self, candidate_pcm8):
        return self.components(candidate_pcm8)['score']
