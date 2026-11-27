"""Optional host-side kernels for Trace. Selection also works with NumPy alone."""
import ctypes
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


@lru_cache(maxsize=1)
def library():
    suffix = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'
    path = Path(__file__).resolve().parents[1] / 'native' / ('trace_select' + suffix)
    try:
        kernel = ctypes.CDLL(str(path))
        p, i = ctypes.c_void_p, ctypes.c_int
        kernel.trace_join8.argtypes = [p, p, i, i, i, p, p]
        kernel.trace_circular_errors.argtypes = [p, p, p, p, i, i, i, p]
        kernel.trace_join8.restype = kernel.trace_circular_errors.restype = None
        return kernel
    except (OSError, AttributeError):
        return None


def join(tail, shifts):
    """Return minimum remaining cost and the winning link for each position."""
    rows, size = tail.shape
    best = np.empty_like(tail, order='C')
    winner = np.zeros((rows, size), np.uint8)
    kernel = library()
    if kernel is not None and tail.dtype == np.float32 and size % 8 == 0:
        extended = np.ascontiguousarray(np.concatenate((tail,tail[:,:7]),axis=1))
        kernel.trace_join8(extended.ctypes.data, shifts.ctypes.data, len(shifts), rows, size,
                          best.ctypes.data, winner.ctypes.data)
    else:
        wrapped = np.concatenate((tail, tail), axis=1)
        best[:] = wrapped[:, shifts[0]:shifts[0] + size]
        for link, shift in enumerate(shifts[1:], 1):
            candidate = wrapped[:, shift:shift + size]
            take = candidate < best
            np.copyto(best, candidate, where=take)
            np.copyto(winner, link, where=take)
    return best, winner


def beam_errors(patterns, source, mask, positions):
    rows, paths, links = positions.shape
    indices = np.ascontiguousarray(positions, dtype=np.int32)
    source = np.ascontiguousarray(source, dtype=np.int16)
    mask = np.ascontiguousarray(mask, dtype=np.int16)
    errors = np.empty((rows, paths, links), np.float32)
    library().trace_circular_errors(patterns.ctypes.data, source.ctypes.data, mask.ctypes.data,
                                indices.ctypes.data, rows, paths * links, source.shape[1],
                                errors.ctypes.data)
    return errors
