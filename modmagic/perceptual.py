"""Zimtohrli distance between the original 8-bit mix and final Atari playback."""
import ctypes
from functools import lru_cache
import math
import os
from pathlib import Path
import sys

import numpy as np


ANALYSIS_RATE = 48000


def _dtw_memory_budget():
    if sys.platform == 'win32':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in ('total_ram', 'free_ram', 'total_commit',
                 'free_commit', 'total_address', 'free_address', 'extended')]

        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return min(memory.free_ram, memory.free_commit, memory.free_address) // 2
    elif hasattr(os, 'sysconf'):
        try:
            free_bytes = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            if free_bytes > 0:
                return free_bytes // 2
        except (ValueError, OSError):
            pass
    return None


def _check_dtw_size(sample_count, rate):
    # The pinned upstream model has one feature frame per 564 analysis samples
    # (48000 // 85) and stores one double per frame pair in its DTW matrix.
    analysis_samples = math.ceil(sample_count * ANALYSIS_RATE / rate)
    frames = math.ceil(analysis_samples / 564)
    matrix_bytes = 8 * frames ** 2
    budget = _dtw_memory_budget()
    if budget is not None and matrix_bytes > budget:
        raise RuntimeError(
            f'The {sample_count / rate:.1f}-second render needs an estimated '
            f'{matrix_bytes / 1024**3:.2f} GiB for the time-warp matrix. The current '
            f'allowance is {budget / 1024**3:.2f} GiB. Choose a shorter excerpt for DTW.')


@lru_cache(maxsize=1)
def _library():
    filename = {'win32': 'zimtohrli.dll', 'darwin': 'zimtohrli.dylib'}.get(
        sys.platform, 'zimtohrli.so')
    path = Path(__file__).resolve().parents[1] / 'native' / 'zimtohrli' / filename
    try:
        library = ctypes.CDLL(str(path))
        samples = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS')
        for function in (library.zimtohrli_aligned_distance, library.zimtohrli_distance):
            function.argtypes = [samples, ctypes.c_size_t, samples, ctypes.c_size_t,
                                 ctypes.POINTER(ctypes.c_float)]
            function.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f'Cannot load the Zimtohrli scorer at {path}: {exc}') from exc
    return library


def _analysis_input(pcm, rate):
    try:
        import soxr
    except ImportError as exc:
        raise RuntimeError('Install the converter dependencies with python -m pip install -r requirements.txt.') from exc
    # A fixed digital full scale preserves the level difference between renders.
    # Bound the few possible interpolation overshoots at the analyzer input.
    signal = pcm.astype(np.float32) / 128
    signal = soxr.resample(signal, rate, ANALYSIS_RATE, quality='HQ')
    return np.clip(signal, -1, 1, out=signal)


def distance_pcm8(reference, candidate, rate, *, time_warp=False):
    """Score equal-duration signed PCM8 mixes. Use DTW only when explicitly requested."""
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.ndim != 1 or candidate.shape != reference.shape or not reference.size:
        raise ValueError('Zimtohrli needs two nonempty mono renders with the same duration.')
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Zimtohrli needs a positive, finite native sample rate.')
    for pcm in (reference, candidate):
        if pcm.dtype.kind != 'i' or pcm.min() < -128 or pcm.max() > 127:
            raise ValueError('Expected signed PCM samples in the 8-bit range.')
    if time_warp:
        _check_dtw_size(reference.size, rate)
    library = _library()
    first = _analysis_input(reference, rate)
    second = _analysis_input(candidate, rate)
    function = library.zimtohrli_distance if time_warp else library.zimtohrli_aligned_distance
    distance = ctypes.c_float()
    status = function(first, first.size, second, second.size, ctypes.byref(distance))
    if status or not 0 <= distance.value <= 1:
        raise RuntimeError(f'Zimtohrli could not score this render (status {status}).')
    return distance.value


def score_render(reference, pcm, *, time_warp=False):
    """Compare the selected cartridge DAC against the uncompressed PCM8 mix."""
    from .dac import volume_dac
    levels = volume_dac(getattr(reference,'dual_volume',False)).pcm8(pcm,validate=True)
    return distance_pcm8(reference.full_mix_values, levels, reference.rate, time_warp=time_warp)
