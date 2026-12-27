"""Pinned full-song Zimtohrli with a two-bit unrestricted DTW path."""
import ctypes
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
import weakref

import numpy as np
import soxr


ANALYSIS_RATE = 48000
NATIVE_DIR = Path(__file__).resolve().parents[2] / "native"


def _available_bytes():
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in (
                    "total_ram", "free_ram", "total_commit", "free_commit",
                    "total_address", "free_address", "extended"
                )
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return min(status.free_ram, status.free_commit, status.free_address)
    elif hasattr(os, "sysconf"):
        try:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            return None
        if available > 0:
            return available
    return None


def _check_memory(length, rate):
    # Same complete grid as stock DTW, stored in two bits per frame pair.
    resampled = math.ceil(length * ANALYSIS_RATE / rate)
    steps = (resampled + 563) // 564
    path = steps * ((steps + 3) // 4)
    estimate = path + 8 * resampled + 4 * steps * 128 * 4
    available = _available_bytes()
    if available is not None and estimate > available // 2:
        raise RuntimeError(
            f"The full Zimtohrli comparison needs about {estimate / 1024**3:.2f} GiB "
            f"of workspace and {available / 1024**3:.2f} GiB is available. "
            "Select a shorter, explicitly labeled excerpt or use a machine with more memory."
        )


@lru_cache(maxsize=1)
def _library():
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = NATIVE_DIR / ("lfds_zimtohrli" + suffix)
    try:
        library = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(
            f"Unable to load the native Zimtohrli library at {path}. "
            "The package includes a Windows x64 build. See native/BUILD.md "
            f"to build for this Python platform. {exc}"
        ) from exc
    floats = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    library.zim_search_reference.argtypes = [floats, ctypes.c_size_t]
    library.zim_search_reference.restype = ctypes.c_void_p
    library.zim_search_release.argtypes = [ctypes.c_void_p]
    library.zim_search_release.restype = None
    library.zim_search_distance.argtypes = [
        ctypes.c_void_p, floats, ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)
    ]
    library.zim_search_distance.restype = ctypes.c_int
    return library


def _signal(pcm8):
    pcm8 = np.asarray(pcm8)
    if pcm8.ndim != 1 or pcm8.dtype != np.int8 or not pcm8.size:
        raise ValueError("Zimtohrli requires a nonempty mono signed PCM8 array.")
    return pcm8


def _analysis_input(pcm8, rate):
    signal = pcm8.astype(np.float32) / 128
    samples = soxr.resample(signal, rate, ANALYSIS_RATE, quality="HQ")
    if not samples.size:
        raise ValueError("The render is too short to produce a 48 kHz analysis sample.")
    return np.ascontiguousarray(np.clip(samples, -1, 1, out=samples))


class ZReference:
    """Analyze one reference once and compare candidates sequentially on its clock."""

    def __init__(self, reference_pcm8, rate):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Zimtohrli requires a finite positive sample rate.")
        reference = _signal(reference_pcm8)
        self.rate = rate
        self.length = reference.size
        _check_memory(self.length, rate)
        self._lib = _library()
        samples = _analysis_input(reference, rate)
        self._handle = self._lib.zim_search_reference(samples, samples.size)
        if not self._handle:
            raise RuntimeError("The native Zimtohrli reference analysis failed.")
        self._release = weakref.finalize(self, self._lib.zim_search_release, self._handle)

    def close(self):
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def score(self, candidate_pcm8):
        if not self._release.alive:
            raise RuntimeError("The Zimtohrli reference has been closed.")
        candidate = _signal(candidate_pcm8)
        if candidate.size != self.length:
            raise ValueError("Zimtohrli requires equal reference and candidate durations.")
        _check_memory(self.length, self.rate)
        samples = _analysis_input(candidate, self.rate)
        result = ctypes.c_float()
        status = self._lib.zim_search_distance(
            self._handle, samples, samples.size, ctypes.byref(result)
        )
        if status or not 0 <= result.value <= 1:
            raise RuntimeError(f"Unrestricted Zimtohrli comparison failed (status {status}).")
        return result.value


def distance_pcm8(reference, candidate, rate):
    """Whole-render raw Zimtohrli distance, including unrestricted DTW."""
    with ZReference(reference, rate) as analyzed:
        return analyzed.score(candidate)
