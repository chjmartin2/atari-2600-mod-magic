"""Native-rate PCM8 quality coordinates, with an optional NVIDIA driver fast path."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
import os

import numpy as np

from .pareto_cuda import CudaError, CudaMetrics


FFT_SIZE = 512
HOP = 128
FLOOR_POWER = 1e-6


def _pcm(values):
    values = np.asarray(values)
    if values.dtype != np.int8 or values.ndim != 1 or not values.size:
        raise ValueError("Expected nonempty mono signed PCM8.")
    return np.ascontiguousarray(values)


def _fft_plan(span):
    start, end = span
    length = end - start
    if length < FFT_SIZE:
        return np.array([[start, (FFT_SIZE - length) // 2, length, 0]], dtype=np.int32)
    last = end - FFT_SIZE
    offsets = np.arange(start, last + 1, HOP, dtype=np.int32)
    if offsets[-1] != last:
        offsets = np.append(offsets, np.int32(last))
    frames = np.zeros((len(offsets), 4), dtype=np.int32)
    frames[:, 0] = offsets
    frames[:, 2] = FFT_SIZE
    return frames


class ParetoCompute:
    """Owned by one scoring session. Calls are serialized by ParetoSpace."""

    def __init__(self, reference, rate, mode, workers):
        self.reference = _pcm(reference).copy()
        self.reference.flags.writeable = False
        if len(self.reference) > np.iinfo(np.int32).max:
            raise ValueError("PCM exceeds the supported frame index range.")
        rate = float(rate)
        if not math.isfinite(rate) or rate <= 160:
            raise ValueError("The reference sample rate must exceed 160 Hz.")
        self.width = max(1, round(rate * 0.032))
        self.window = np.hanning(FFT_SIZE)
        self.normalizer = 128 ** 2 * FFT_SIZE * np.sum(self.window ** 2)
        edges = np.geomspace(80.0, min(7500.0, rate / 2), 17)
        freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / rate)
        bins = np.searchsorted(freqs, edges)
        bins[-1] = np.searchsorted(freqs, edges[-1], side="right")
        self.ranges = np.column_stack((bins[:-1], bins[1:])).astype(np.int32)
        if mode not in ("auto", "cpu", "cuda", "serial"):
            raise ValueError("Pareto mode must be auto, cuda, cpu, or serial.")
        self.mode = mode
        self.workers = 1 if mode == "serial" else max(1, min(4, os.cpu_count() or 1,
                                                   workers if workers is not None else 4))
        self.pool = ThreadPoolExecutor(max_workers=self.workers) if self.workers > 1 else None
        self.reference_features = OrderedDict()
        self.cache_bytes = 0
        self.gpu = None
        self.fallback_reason = None
        self.wave_gpu_calls = self.wave_cpu_calls = 0
        self.spectrum_gpu_calls = self.spectrum_cpu_calls = 0
        self.last_spectral_cuda = False
        if mode in ("auto", "cuda"):
            phase = -2.0 * np.pi * np.arange(FFT_SIZE // 2) / FFT_SIZE
            roots = np.column_stack((np.cos(phase), np.sin(phase)))
            try:
                self.gpu = CudaMetrics(self.reference, self.window, roots, self.ranges)
            except (OSError, CudaError, AttributeError) as exc:
                self.fallback_reason = str(exc)

    def _check(self, pcm, spans):
        pcm = _pcm(pcm)
        if pcm.shape != self.reference.shape:
            raise ValueError("The candidate must match the reference duration.")
        if any(not 0 <= a < b <= len(pcm) for a, b in spans):
            raise ValueError("A measurement interval is outside the PCM stream.")
        return pcm

    def _parts(self, fn, tasks):
        if self.pool and len(tasks) > 1:
            return list(self.pool.map(fn, tasks))
        return [fn(task) for task in tasks]

    def _failure(self, exc):
        self.fallback_reason = str(exc)
        try:
            self.gpu.close()
        except (OSError, CudaError):
            # A lost context may reject cleanup as well as the failed operation.
            pass
        self.gpu = None

    def _wave_cpu(self, candidate, frames):
        start = frames[0, 0]
        end = int(frames[-1, 0]) + int(frames[-1, 1])
        a = self.reference[start:end].astype(np.int32)
        b = candidate[start:end].astype(np.int32)
        offsets = frames[:, 0] - start
        d = a - b
        return np.column_stack([np.add.reduceat(x, offsets, dtype=np.int64)
                                for x in (d*d, np.abs(d), a*a, b*b)])

    def waveform(self, candidate_pcm8, spans):
        spans = tuple(spans)
        candidate = self._check(candidate_pcm8, spans)
        if not spans:
            raise ValueError("Waveform measurements require at least one span.")
        plans = []
        for a, b in spans:
            first = np.arange(a, b, self.width, dtype=np.int32)
            plans.append(np.column_stack((first, np.minimum(self.width, b - first))).astype(np.int32))
        frames = np.concatenate(plans)
        counts = frames[:, 1]
        total = int(counts.sum(dtype=np.int64))
        sums = None
        if self.gpu and self.width <= 65535 and (self.mode == "cuda" or total >= 262144):
            try:
                sums = self.gpu.measure("wave", candidate, frames)
                self.wave_gpu_calls += 1
            except (OSError, CudaError) as exc:
                self._failure(exc)
        if sums is None:
            per_chunk = max(1, 65536 // self.width)
            chunks = [p[i:i + per_chunk] for p in plans for i in range(0, len(p), per_chunk)]
            result = self._parts(lambda p: self._wave_cpu(candidate, p), chunks)
            sums = np.concatenate(result)
            self.wave_cpu_calls += 1
        sse, sae = sums[:, :2].sum(axis=0, dtype=np.int64)
        power = sums[:, 2:] / (counts.astype(np.float64)[:, None] * 128**2)
        db = 10.0 * np.log10(np.maximum(FLOOR_POWER, power))
        return math.sqrt(float(sse) / total), float(sae) / total, float(np.mean(abs(db[:, 0] - db[:, 1])))

    def _db(self, powers):
        return 10.0 * np.log10(np.maximum(FLOOR_POWER, powers / self.normalizer))

    def _bands_cpu(self, pcm, plan):
        samples = np.arange(FFT_SIZE)
        offset = samples + plan[:, 0, None]
        if np.all(plan[:, 2] == FFT_SIZE):
            values = pcm[offset]
        else:
            relative = samples - plan[:, 1, None]
            valid = (relative >= 0) & (relative < plan[:, 2, None])
            offset = plan[:, 0, None] + np.minimum(np.maximum(relative, 0), plan[:, 2, None] - 1)
            values = np.where(valid, pcm[offset], 0)
        spectrum = np.fft.rfft(values * self.window, axis=-1)
        power = spectrum.real**2 + spectrum.imag**2
        power[:, 1:-1] *= 2
        return self._db(np.column_stack([power[:, a:b].sum(axis=1) for a, b in self.ranges]))

    def _cpu_features(self, pcm, frames):
        chunks = [frames[i:i + 192] for i in range(0, len(frames), 192)]
        return np.concatenate(self._parts(lambda p: self._bands_cpu(pcm, p), chunks))

    def _reference_features(self, spans, plans):
        # Always use canonical NumPy features for the reference and the exact path.
        result = {}
        missing = []
        for span in dict.fromkeys(spans):
            if span in self.reference_features:
                self.reference_features.move_to_end(span)
                result[span] = self.reference_features[span]
            else:
                missing.append(span)
        if missing:
            data = self._cpu_features(self.reference, np.concatenate([plans[s] for s in missing]))
            offset = 0
            for span in missing:
                end = offset + len(plans[span])
                features = data[offset:end].copy()
                result[span] = features
                if features.nbytes <= 48 * 1024**2:
                    self.reference_features[span] = features
                    self.cache_bytes += features.nbytes
                offset = end
            while self.cache_bytes > 48 * 1024**2:
                self.cache_bytes -= self.reference_features.popitem(last=False)[1].nbytes
        return result

    def spectral_many(self, candidate_pcm8, spans, *, exact=False):
        """Return each cue's mean absolute log-band gap; center-pad sub-FFT cues."""
        spans = tuple(spans)
        pcm = self._check(candidate_pcm8, spans)
        self.last_spectral_cuda = False
        if not spans:
            return []
        plans = {span: _fft_plan(span) for span in dict.fromkeys(spans)}
        targets = self._reference_features(spans, plans)
        frames = np.concatenate([plans[s] for s in spans])
        scores = None
        if self.gpu and not exact and (self.mode == "cuda" or len(frames) >= 96):
            try:
                # A local note can cover <1% of a song. Transfer only its PCM.
                if sum(b-a for a, b in spans) < len(pcm) // 3:
                    packed = []
                    offset = index = 0
                    for span in spans:
                        a, b = span
                        size = len(plans[span])
                        packed.append(pcm[a:b])
                        frames[index:index + size, 0] += offset - a
                        index += size
                        offset += b-a
                    signal = np.concatenate(packed) if len(packed) > 1 else packed[0]
                    scores = self._db(self.gpu.measure("bands", signal, frames))
                else:
                    scores = self._db(self.gpu.measure("bands", pcm, frames))
                self.spectrum_gpu_calls += 1
                self.last_spectral_cuda = True
            except (OSError, CudaError) as exc:
                self._failure(exc)
                frames = np.concatenate([plans[s] for s in spans])
        if scores is None:
            scores = self._cpu_features(pcm, frames)
            self.spectrum_cpu_calls += 1
        result = []
        index = 0
        for span in spans:
            end = index + len(plans[span])
            gap = float(np.mean(np.abs(scores[index:end] - targets[span])))
            if self.last_spectral_cuda and 0 < gap < 1e-9:
                start_sample, end_sample = span
                if np.array_equal(pcm[start_sample:end_sample], self.reference[start_sample:end_sample]):
                    gap = 0.0
                else:
                    exact_powers = self._cpu_features(pcm, plans[span])
                    gap = float(np.mean(np.abs(exact_powers - targets[span])))
            result.append(gap)
            index = end
        return result

    def describe(self):
        return dict(backend="CUDA" if self.gpu else "NumPy CPU", device=self.gpu.name if self.gpu else None,
                    workers=self.workers, mode=self.mode, wave_gpu_calls=self.wave_gpu_calls,
                    spectrum_gpu_calls=self.spectrum_gpu_calls, wave_cpu_calls=self.wave_cpu_calls,
                    spectrum_cpu_calls=self.spectrum_cpu_calls, fallback_reason=self.fallback_reason)

    def close(self):
        if self.pool:
            self.pool.shutdown()
            self.pool = None
        if self.gpu:
            self.gpu.close()
            self.gpu = None
        self.reference_features.clear()
        self.cache_bytes = 0


def make_backend(reference_pcm8, rate, *, mode=None, workers=None):
    """Select CUDA automatically when present; MODMAGIC_PARETO_BACKEND=cpu forces NumPy."""
    return ParetoCompute(reference_pcm8, rate, mode or os.environ.get("MODMAGIC_PARETO_BACKEND", "auto"), workers)
