"""Repeated standard time-warped Zimtohrli distances to one native PCM8 mix."""
import ctypes
from functools import lru_cache
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
import threading
import weakref

import numpy as np

from . import distance_cache
from .perceptual import ANALYSIS_RATE, _analysis_input, _check_dtw_size, _dtw_memory_budget, _library, distance_pcm8


_CACHE_MIN_SECONDS = 12


def _pcm8(samples):
    pcm = np.asarray(samples)
    if (pcm.ndim != 1 or not pcm.size or pcm.dtype.kind != 'i' or
            pcm.min() < -128 or pcm.max() > 127):
        raise ValueError('Expected nonempty mono signed 8-bit PCM levels.')
    return pcm


@lru_cache(maxsize=1)
def _search_library():
    ext = {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
    directory = Path(__file__).resolve().parents[1] / 'native' / 'zimtohrli'
    for name in ('zimtohrli_certified','zimtohrli_search'):
        try:
            lib = ctypes.CDLL(str(directory/(name+ext)))
            break
        except OSError:
            continue
    else:
        return None
    array = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS')
    lib.zim_search_reference.argtypes = [array, ctypes.c_size_t]
    lib.zim_search_reference.restype = ctypes.c_void_p
    lib.zim_search_release.argtypes = [ctypes.c_void_p]
    lib.zim_search_release.restype = None
    lib.zim_search_distance.argtypes = [
        ctypes.c_void_p, array, ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)]
    lib.zim_search_distance.restype = ctypes.c_int
    if hasattr(lib,'zim_search_distance_bounded'):
        from .dtw_cuda import BoundaryCallback
        lib.zim_search_distance_bounded.argtypes = [*lib.zim_search_distance.argtypes,
                                                    BoundaryCallback,ctypes.POINTER(ctypes.c_int)]
        lib.zim_search_distance_bounded.restype = ctypes.c_int
        lib.zim_search_cost_table.argtypes = [ctypes.c_void_p]
        lib.zim_search_cost_table.restype = None
        if hasattr(lib,'zim_search_distance_guided'):
            from .dtw_cuda import GuidedCallback
            lib.zim_search_distance_guided.argtypes = [*lib.zim_search_distance.argtypes,
                                                       GuidedCallback,ctypes.POINTER(ctypes.c_int)]
            lib.zim_search_distance_guided.restype = ctypes.c_int
    return lib


class StandardSongScorer:
    """Cache an immutable reference. All results include full, unrestricted DTW."""
    def __init__(self, reference_pcm8, rate):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('A positive native sample rate is required.')
        self.rate = rate
        self.reference = self._signal(reference_pcm8).copy()
        self.reference.flags.writeable = False
        self._lib = _search_library()
        self._release = None
        self._closed = False
        self._lock = threading.Condition()
        self._active = 0
        self._gpu = None
        self._gpu_release = None
        self.certified_scores = 0
        self.tapered_scores = 0
        self.unrestricted_cpu_scores = 0
        self.cached_scores = 0
        self._signature = None
        self._target_key = None
        if self._lib is not None:
            if self.reference.size >= rate * _CACHE_MIN_SECONDS:
                self._signature = distance_cache.scorer_signature(self._lib._name)
            if self._signature is None:
                self._prepare_reference(self._analysis(self.reference))
            else:
                self._database = distance_cache.database_path()

    def _prepare_reference(self, samples):
        self._frames = math.ceil(samples.size / 564)
        self._handle = self._lib.zim_search_reference(samples, samples.size)
        if not self._handle:
            raise RuntimeError('Zimtohrli could not analyze the reference mix.')
        self._release = weakref.finalize(self, self._lib.zim_search_release, self._handle)

    def _signal(self, pcm):
        return _pcm8(pcm).astype(np.int8, copy=False)

    def _analysis(self, signal):
        return _analysis_input(signal, self.rate)

    def _uncached_distance(self, candidate):
        return distance_pcm8(self.reference, candidate, self.rate, time_warp=True)

    def close(self):
        with self._lock:
            self._closed = True
            self._lock.wait_for(lambda: self._active == 0)
            if self._release is not None:
                self._release()
            if self._gpu_release is not None:
                self._gpu_release()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def score(self, candidate_pcm8):
        candidate = self._signal(candidate_pcm8)
        if candidate.shape != self.reference.shape:
            raise ValueError('Reference and candidate must have the same native duration.')
        # The GUI can request cancellation while ctypes has released the GIL.
        # Keep release and use of the cached native object mutually exclusive.
        with self._lock:
            if self._closed:
                raise RuntimeError('This Zimtohrli scoring session has been closed.')
            self._active += 1
        try:
            return self._score(candidate)
        finally:
            with self._lock:
                self._active -= 1
                self._lock.notify_all()

    def _score(self, candidate):
        if self._lib is None:
            value = self._uncached_distance(candidate)
            with self._lock:
                self.unrestricted_cpu_scores += 1
            return value
        key = None
        samples = None
        if self._signature is not None:
            reference = None
            with self._lock:
                if self._target_key is None:
                    reference = self._analysis(self.reference)
                    self._target_key = self._signature + sha256(reference).digest()
            samples = self._analysis(candidate)
            key = sha256(self._target_key + sha256(samples).digest()).digest()
            cached = distance_cache.lookup(self._database, key)
            if cached is not None:
                with self._lock:
                    self.cached_scores += 1
                return cached
            with self._lock:
                if self._release is None:
                    self._prepare_reference(reference if reference is not None else self._analysis(self.reference))
            del reference
        # The path stores a two-bit direction for each pair of spectrogram
        # frames, and two linear-size arrays of boundary costs.
        budget = _dtw_memory_budget()
        if budget is not None and self._frames * ((self._frames + 3) // 4) > budget:
            raise RuntimeError('Not enough available memory for the full-song Zimtohrli path.')
        if samples is None:
            samples = self._analysis(candidate)
        value = ctypes.c_float()
        radius = ctypes.c_int()
        arguments = (self._handle,samples,samples.size,ctypes.byref(value))
        if self._gpu is not None:
            method = self._lib.zim_search_distance_guided if self._gpu.guided else self._lib.zim_search_distance_bounded
            status = method(*arguments,self._gpu.callback,ctypes.byref(radius))
        else:
            status = self._lib.zim_search_distance(*arguments)
        if status or not 0 <= value.value <= 1:
            raise RuntimeError(f'Standard Zimtohrli comparison failed (status {status}).')
        if key is not None:
            distance_cache.store(self._database, key, value.value)
        with self._lock:
            if radius.value:
                self.certified_scores += 1
                if radius.value < 0:
                    self.tapered_scores += 1
            else:
                self.unrestricted_cpu_scores += 1
        return value.value


class Analysis48Scorer(StandardSongScorer):
    """Stock unrestricted Z on full-scale mono float32 already sampled at 48 kHz."""
    def __init__(self, reference):
        super().__init__(reference, ANALYSIS_RATE)
        if self._lib is not None:
            from .dtw_cuda import available_bounds
            self._gpu = available_bounds(self._lib,math.ceil(self.reference.size/564))
            if self._gpu is not None:
                self._gpu_release = weakref.finalize(self,self._gpu.close)

    @property
    def gpu_name(self):
        return self._gpu.name if self._gpu is not None else None

    @property
    def workers(self):
        if self._gpu is None:
            return 1
        # Bound in-flight recordings, spectra, certificates and worst-case CPU
        # fallback matrices by available host RAM. One GPU allocation is shared.
        frames=math.ceil(self.reference.size/564)
        per_worker=4*self.reference.nbytes + frames*(1025+2*128*4+(frames+3)//4)
        budget=_dtw_memory_budget()
        memory_workers=max(1,budget//per_worker) if budget is not None else 1
        return min(10,max(1,(os.cpu_count() or 1)//3),memory_workers)

    def _signal(self, signal):
        signal = np.asarray(signal)
        if signal.dtype != np.float32 or signal.ndim != 1 or not signal.size:
            raise ValueError('Expected nonempty mono float32 audio at 48 kHz.')
        # min/max propagate NaNs and reject infinities in the same scan.
        if not (-1 <= signal.min() and signal.max() <= 1):
            raise ValueError('Expected finite 48 kHz audio at fixed digital full scale.')
        return np.ascontiguousarray(signal)

    def _analysis(self, signal):
        return signal

    def _uncached_distance(self, candidate):
        _check_dtw_size(len(self.reference), ANALYSIS_RATE)
        result = ctypes.c_float()
        status = _library().zimtohrli_distance(self.reference, self.reference.size,
                                               candidate, candidate.size, ctypes.byref(result))
        if status or not 0 <= result.value <= 1:
            raise RuntimeError(f'Standard 48 kHz Zimtohrli comparison failed (status {status}).')
        return result.value
