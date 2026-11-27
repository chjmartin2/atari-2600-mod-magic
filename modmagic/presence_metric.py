"""Compare structured detail in aligned, native-rate PCM8 mixes.

The reference is the uncompressed mix, including every voice at its original
gain. The losses are bounded engineering scores, without perceptual units.
Cache one PresenceReference per cue when comparing many candidate cartridges.
"""
import math

import numpy as np


def _pcm8(data):
    x = np.asarray(data)
    if x.ndim != 1 or not x.size or x.dtype.kind != 'i' or x.min() < -128 or x.max() > 127:
        raise ValueError('Expected a nonempty mono signal in signed PCM8 levels.')
    return x


def _db(magnitude):
    # Fixed digital full scale. The floor keeps an empty bin from defining an
    # arbitrarily large loss. It is identical for reference and candidate.
    return np.float32(20 / math.log(10)) * np.log(magnitude + np.float32(.0015))


def _prominence(magnitude):
    # Adjacent FFT bins contain the same Hann main lobe. Measure its contrast
    # against the flanks outside that lobe. A broadband transient has lower
    # contrast than a resolved partial at the same absolute level.
    padded = np.pad(magnitude, ((0, 0), (5, 5)), mode='edge')
    background = (padded[:, :-10] + padded[:, 1:-9] + padded[:, 2:-8] +
                  padded[:, 8:-2] + padded[:, 9:-1] + padded[:, 10:]) / 6
    return _db(magnitude) - _db(background)


def _frame_average(losses, weights):
    totals = weights.sum(axis=1)
    active = totals > 0
    if not active.any():
        return 0.
    frames = (losses * weights).sum(axis=1)[active] / totals[active]
    # Give a short damaged passage a vote without letting one FFT frame or a
    # single loud snare determine the entire cue score.
    cut = 3 * len(frames) // 4
    tail = np.partition(frames, cut)[cut:]
    return float(.75 * frames.mean(dtype=np.float64) + .25 * tail.mean(dtype=np.float64))


class PresenceReference:
    """Reference-conditioned ridge, modulation, and level losses for one cue."""

    def __init__(self, reference_pcm8, rate):
        ref = _pcm8(reference_pcm8)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Expected a positive, finite native sample rate.')
        self.length = ref.size
        size = 2 ** int(np.clip(round(math.log2(rate) + math.log2(.048)), 5, 12))
        self.window = np.hanning(size + 1)[:-1].astype(np.float32)
        self.window *= 2 / (128 * self.window.sum())
        self.hop = size // 4
        low, high = min(70. / rate, .05), min(7000. / rate, .48)
        self.edges = np.unique(np.clip(np.rint(np.geomspace(low, high, 18) * size),
                                       1, size // 2).astype(np.intp))
        if len(self.edges) < 2:
            self.edges = np.array([1, 2], dtype=np.intp)
        magnitude, bands, self.levels = self._spectrum(ref)
        contrast = _prominence(magnitude)

        # Choose a salient peak separately in each approximately logarithmic
        # band. Once audible, a quieter partial can carry the same weight as a
        # louder one. Favor contrast that survives into an adjacent time frame.
        strength = np.clip((contrast - 2) / 10, 0, 1) * np.clip((_db(magnitude) + 51) / 15, 0, 1)
        adjacent = np.pad(strength, ((1, 1), (0, 0)), mode='edge')
        persistent = np.minimum(strength, np.maximum(adjacent[:-2], adjacent[2:]))
        self.bins = np.column_stack([a + np.argmax(persistent[:, a:b], axis=1)
                                     for a, b in zip(self.edges, self.edges[1:])])
        self.rows = np.arange(len(magnitude))[:, None]
        self.weights = persistent[self.rows, self.bins]
        amplitude, self.ref_contrast = self._peaks(magnitude, contrast)
        self.ref_shape = amplitude - self.levels
        self.bands = _db(bands)
        # Saturating reference weights prevent a loud fundamental or repeated
        # kick from consuming all the weight in a frame.
        self.band_weights = np.clip((self.bands + 49) / 15, 0, 1)
        self.modulations = self._modulations(self.bands)

    def _spectrum(self, data):
        size = len(self.window)
        padded = np.pad(data.astype(np.float32), (size // 2, size // 2), mode='edge')
        frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::self.hop]
        magnitude = np.abs(np.fft.rfft(frames * self.window, axis=1)).astype(np.float32, copy=False)
        selected = magnitude[:, self.edges[0]:self.edges[-1]]
        power = np.add.reduceat(selected * selected, self.edges[:-1] - self.edges[0], axis=1)
        broadband = _db(np.sqrt(np.einsum('ij,ij->i', magnitude[:, 1:], magnitude[:, 1:])))
        return magnitude, np.sqrt(power), broadband[:, None]

    def _peaks(self, magnitude, contrast):
        # Allow one bin of tuning error on either side. Use the same operation
        # on both signals; identical PCM therefore always scores exactly zero.
        indices = self.bins
        for offset in (-1, 1):
            neighbor = self.bins + offset
            indices = np.where(magnitude[self.rows, neighbor] > magnitude[self.rows, indices],
                               neighbor, indices)
        return _db(magnitude[self.rows, indices]), contrast[self.rows, indices]

    @staticmethod
    def _modulations(bands):
        # Remove broadband common motion before comparing changes in individual
        # bands. Turning up a kick does not recreate a moving vocal formant.
        result = []
        for lag in (2, 6):
            if len(bands) > lag:
                delta = bands[lag:] - bands[:-lag]
                result.append((lag, delta - np.median(delta, axis=1, keepdims=True)))
        return result

    def components(self, candidate_pcm8):
        """Return each loss and their bounded composite. Zero is an exact match."""
        candidate = _pcm8(candidate_pcm8)
        if len(candidate) != self.length:
            raise ValueError('Presence comparison requires aligned, equal-duration PCM.')
        magnitude, bands, levels = self._spectrum(candidate)
        amplitude, contrast = self._peaks(magnitude, _prominence(magnitude))
        # Compare peak height relative to the local overall level. Merely
        # amplifying an entire frame cannot replace a missing relative peak.
        shape = amplitude - levels
        ridge_errors = (.5 * np.minimum(np.abs(shape - self.ref_shape), 24) +
                        .5 * np.minimum(np.abs(contrast - self.ref_contrast), 24)) / 24
        ridge = _frame_average(ridge_errors, self.weights)
        bands = _db(bands)
        band_level = _frame_average(np.minimum(np.abs(bands - self.bands) / 24, 1),
                                    .15 + .85 * self.band_weights)
        # Keep absolute gain anchored in both directions. The shape and motion
        # comparisons alone are intentionally insensitive to a common gain.
        wide_level = _frame_average(np.minimum(np.abs(levels - self.levels) / 12, 1),
                                    np.ones_like(levels))
        level = .5 * (band_level + wide_level)
        motion = []
        for (lag, reference), (_, measured) in zip(self.modulations, self._modulations(bands)):
            weights = np.maximum(self.band_weights[lag:], self.band_weights[:-lag])
            motion.append(_frame_average(np.minimum(np.abs(reference - measured) / 18, 1), weights))
        modulation = sum(motion) / len(motion) if motion else 0.
        # A silent or extremely short cue has fewer measurable components.
        ridge_weight = .50 if self.weights.any() else 0.
        motion_weight = .30 if motion and self.band_weights.any() else 0.
        score = (ridge_weight * ridge + motion_weight * modulation + .20 * level) / (
            ridge_weight + motion_weight + .20)
        return dict(ridge=ridge, modulation=modulation, level=level, score=score)

    def score(self, candidate_pcm8):
        return self.components(candidate_pcm8)['score']
