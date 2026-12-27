# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from MOD Magic's modmagic/presence_metric.py, including a bounded
# FFT-batch path that retains the original whole-cue worst-quarter pooling.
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


def _frame_scores(losses, weights):
    totals = weights.sum(axis=1)
    active = totals > 0
    return (losses * weights).sum(axis=1)[active] / totals[active]


def _frame_average(frames):
    if not frames.size:
        return 0.
    # Give a short damaged passage a vote without letting one FFT frame or a
    # single loud snare determine the entire cue score.
    cut = 3 * len(frames) // 4
    tail = np.partition(frames, cut)[cut:]
    return float(.75 * frames.mean(dtype=np.float64) + .25 * tail.mean(dtype=np.float64))


def _combine(scores, ridge_active, motion_active):
    motions = [value for (feature, _), value in scores.items() if feature == 'motion']
    modulation = sum(motions) / len(motions) if motions else 0.
    ridge = scores['ridge', 0]
    level = .5 * (scores['band', 0] + scores['wide', 0])
    ridge_weight = .50 if ridge_active else 0.
    motion_weight = .30 if motions and motion_active else 0.
    score = (ridge_weight * ridge + motion_weight * modulation + .20 * level) / (
        ridge_weight + motion_weight + .20)
    return dict(ridge=ridge, modulation=modulation, level=level, score=score)


def _fft_size(rate):
    return 2 ** int(np.clip(round(math.log2(rate) + math.log2(.048)), 5, 12))


class PresenceReference:
    """Reference-conditioned ridge, modulation, and level losses for one cue."""

    def __init__(self, reference_pcm8, rate):
        ref = _pcm8(reference_pcm8)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Expected a positive, finite native sample rate.')
        self.length = ref.size
        size = _fft_size(rate)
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

    def _errors(self, candidate_pcm8):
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
        yield 'ridge', 0, ridge_errors, self.weights
        bands = _db(bands)
        yield 'band', 0, np.minimum(np.abs(bands - self.bands) / 24, 1), .15 + .85 * self.band_weights
        # Keep absolute gain anchored in both directions. The shape and motion
        # comparisons alone are intentionally insensitive to a common gain.
        yield 'wide', 0, np.minimum(np.abs(levels - self.levels) / 12, 1), np.ones_like(levels)
        for (lag, reference), (_, measured) in zip(self.modulations, self._modulations(bands)):
            weights = np.maximum(self.band_weights[lag:], self.band_weights[:-lag])
            yield 'motion', lag, np.minimum(np.abs(reference - measured) / 18, 1), weights

    def components(self, candidate_pcm8):
        """Return each loss and their bounded composite. Zero is an exact match."""
        scores = {(key, lag): _frame_average(_frame_scores(losses, weights))
                  for key, lag, losses, weights in self._errors(candidate_pcm8)}
        return _combine(scores, self.weights.any(), self.band_weights.any())

    def score(self, candidate_pcm8):
        return self.components(candidate_pcm8)['score']


class StreamingPresenceReference:
    """Hold scalar frame losses across a long cue and bound FFT scratch space."""

    def __init__(self, reference, rate):
        self.reference = reference
        self.rate = rate
        self.hop = _fft_size(rate) // 4

    def components(self, candidate):
        if candidate.shape != self.reference.shape:
            raise ValueError('Presence comparison requires aligned, equal-duration PCM.')
        frame_count = 1 + len(candidate) // self.hop
        collected = {}
        ridge_active = motion_active = False
        for first in range(0, frame_count, 128):
            last = min(first + 128, frame_count)
            # Lags reach six frames back. Two more hops span each half-Hann
            # window, with one adjacent frame needed for ridge persistence.
            # Align both chunks on the original hop grid and discard the halo.
            left_frame = max(0, first - 10)
            samples = slice(left_frame * self.hop, min(len(candidate), (last + 10) * self.hop))
            probe = PresenceReference(self.reference[samples], self.rate)
            local_start, local_end = first - left_frame, last - left_frame
            ridge_active |= probe.weights[local_start:local_end].any()
            motion_active |= probe.band_weights[local_start:local_end].any()
            for key, lag, losses, weights in probe._errors(candidate[samples]):
                rows = slice(max(0, local_start - lag), max(0, local_end - lag))
                collected.setdefault((key, lag), []).append(_frame_scores(losses[rows], weights[rows]))
        scores = {key: _frame_average(np.concatenate(chunks)) for key, chunks in collected.items()}
        return _combine(scores, ridge_active, motion_active)


def prepare_presence(reference, rate):
    # Cache reference cues measured repeatedly by the encoder. Long annotated
    # passages keep their original boundaries and use the same pooled statistic.
    if 1 + len(reference) // (_fft_size(rate) // 4) > 160:
        return StreamingPresenceReference(reference, rate)
    return PresenceReference(reference, rate)
