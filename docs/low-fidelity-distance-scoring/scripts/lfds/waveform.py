# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU waveform and log-power measurements from MOD Magic's pareto_compute.py."""
import math

import numpy as np


FFT_SIZE = 512
HOP = 128
FLOOR_POWER = 1e-6


def waveform_errors(reference, candidate, rate):
    """RMS, MAE and mean absolute error in 32 ms window levels."""
    width = max(1, round(rate * .032))
    chunk_length = max(1, 65536 // width) * width
    squared_error = absolute_error = 0
    gaps = []
    for start in range(0, len(reference), chunk_length):
        a = reference[start:start + chunk_length].astype(np.int32)
        b = candidate[start:start + chunk_length].astype(np.int32)
        error = a - b
        squared_error += int(np.sum(error * error, dtype=np.int64))
        absolute_error += int(np.sum(np.abs(error), dtype=np.int64))
        offsets = np.arange(0, len(a), width)
        counts = np.minimum(width, len(a) - offsets)
        powers = np.column_stack([np.add.reduceat(x*x, offsets, dtype=np.int64) for x in (a, b)])
        db = 10 * np.log10(np.maximum(FLOOR_POWER, powers / (counts[:, None] * 128.**2)))
        gaps.append(np.abs(db[:, 0] - db[:, 1]))
    return (math.sqrt(squared_error / len(reference)), absolute_error / len(reference),
            float(np.mean(np.concatenate(gaps))))


class BandSpectrum:
    """Reference band powers, shared by all candidates measured in a session."""

    def __init__(self, reference, rate, spans):
        self.window = np.hanning(FFT_SIZE)
        self.normalizer = 128**2 * FFT_SIZE * np.sum(self.window**2)
        frequencies = np.fft.rfftfreq(FFT_SIZE, 1 / rate)
        edges = np.geomspace(80., min(7500., rate / 2), 17)
        bins = np.searchsorted(frequencies, edges)
        bins[-1] = np.searchsorted(frequencies, edges[-1], side="right")
        self.ranges = tuple(zip(bins[:-1], bins[1:]))
        self.reference = reference
        self.spans = tuple(spans)
        self.targets = {}
        cache_budget = 48 * 1024**2
        for span in self.spans:
            duration = span[1] - span[0]
            frame_count = 1 + max(0, math.ceil((duration - FFT_SIZE) / HOP))
            estimate = 8 * len(self.ranges) * frame_count
            if duration <= 4*rate and estimate <= cache_budget:
                self.targets[span] = tuple(self.feature_batches(reference[slice(*span)]))
                cache_budget -= estimate

    def feature_batches(self, pcm):
        if len(pcm) < FFT_SIZE:
            missing = FFT_SIZE - len(pcm)
            pcm = np.pad(pcm, (missing // 2, missing - missing // 2))
        frames = np.lib.stride_tricks.sliding_window_view(pcm, FFT_SIZE)
        last = len(frames) - 1
        for first in range(0, last + 1, 192 * HOP):
            starts = np.arange(first, min(first + 192 * HOP, last + 1), HOP)
            if first + 192 * HOP > last and starts[-1] < last:
                starts = np.append(starts, last)
            spectrum = np.fft.rfft(frames[starts] * self.window, axis=-1)
            power = spectrum.real**2 + spectrum.imag**2
            power[:, 1:-1] *= 2
            sums = np.column_stack([power[:, a:b].sum(axis=1) for a, b in self.ranges])
            yield 10 * np.log10(np.maximum(FLOOR_POWER, sums / self.normalizer))

    def losses(self, candidate):
        result = {}
        for span in self.spans:
            section = slice(*span)
            targets = self.targets.get(span)
            if targets is None:
                targets = self.feature_batches(self.reference[section])
            total = 0.
            count = 0
            for measured, target in zip(self.feature_batches(candidate[section]), targets, strict=True):
                total += np.abs(measured - target).sum()
                count += target.size
            result[span] = float(total / count)
        return result
