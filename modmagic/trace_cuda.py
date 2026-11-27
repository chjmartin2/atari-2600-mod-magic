"""Optional exact Trace selector backend. A missing CUDA driver leaves the CPU path available."""
import ctypes as c
from pathlib import Path
from threading import Lock

import numpy as np

from .pareto_cuda import CudaError, CudaModule


_lock = Lock()
_device = None
_unavailable = False


def _gpu():
    global _device
    if _device is None:
        ptx = Path(__file__).resolve().parents[1] / 'native' / 'pareto' / 'trace.ptx'
        _device = CudaModule(ptx, ('trace_stage', 'trace_winner'))
    return _device


def _costs(g, waves, energies, target, weights):
    # Weighted BLAS reductions can round differently on different processors.
    # Preserve the exact host operations and batch shape used by the CPU encoder.
    rows = len(target)
    x = target.reshape(rows, 4, g.run)
    w = weights.reshape(x.shape)
    costs = np.empty((4, len(g.gains), rows, g.pool_size), np.float32)
    seen = {}
    for mode, gains in enumerate(g.gains):
        reverse = mode == g.reverse_mode
        src, validity = (x[:, ::-1, ::-1], w[:, ::-1, ::-1]) if reverse else (x, w)
        for stage, gain in enumerate(gains):
            key = reverse, stage, gain
            group = costs[stage, mode]
            if key in seen:
                group[:] = seen[key]
            else:
                # Keep these two GEMMs, their dtype, and the final subtraction
                # in the same order as flex_search.scores.
                weight = validity[:, stage]
                group[:] = weight @ energies[gain].T - 2 * ((weight * src[:, stage]) @ waves[gain].T)
                seen[key] = group
    return costs


def _batch(device, book, target, weights, costs):
    g = book.geometry
    rows, modes = len(target), len(g.gains)
    states = rows * modes * g.pool_size
    with device.current():
        pool = device.upload('pool', np.frombuffer(book.pool, np.int8))
        gains = device.upload('gains', np.asarray(g.gains, np.int8))
        shifts = device.upload('shifts', (np.asarray(book.skips, np.int32) + g.run) & (g.pool_size - 1))
        unused = c.c_uint64(0)
        if costs is None:
            source = device.upload('target', np.ascontiguousarray(target, np.int8))
            valid = device.upload('valid', np.ascontiguousarray(weights, np.uint8))
            cost_ptr = unused
        else:
            source = valid = unused
            cost_ptr = device.upload('costs', costs)
        prior = device.reserve('a', states * 4)
        next_dp = device.reserve('b', states * 4)
        links = device.reserve('links', states * 3)
        for stage in (3, 2, 1, 0):
            device.launch('trace_stage', (states + 127) // 128, 128,
                          pool, source, valid, gains, shifts, cost_ptr, prior, next_dp, links,
                          *map(c.c_int, (rows, modes, g.pool_size, g.run, g.skip_count,
                                         g.reverse_mode, stage, costs is not None)))
            prior, next_dp = next_dp, prior
        errors = np.empty((modes, rows), np.float32)
        codes = np.empty((modes, rows), np.uint32)
        error_ptr = device.reserve('errors', errors.nbytes)
        code_ptr = device.reserve('codes', codes.nbytes)
        device.launch('trace_winner', modes * rows, 128, prior, links, shifts, error_ptr, code_ptr,
                      *map(c.c_int, (rows, modes, g.pool_size, g.start_shift, g.start_bits,
                                     g.skip_bits, g.mode_shift)))
        for out, pointer in ((errors, error_ptr), (codes, code_ptr)):
            device.call('cuMemcpyDtoH_v2', c.c_void_p(out.ctypes.data), pointer, c.c_size_t(out.nbytes))
    return codes[errors.argmin(axis=0), np.arange(rows)]


def assign_exact(book, target, weights, eligible, checkpoint):
    """Return the original CPU selectors on CUDA, or None to use the CPU implementation."""
    global _unavailable
    g = book.geometry
    if (_unavailable or eligible is not None or not 2048 <= g.pool_size <= 8192 or
            g.skip_count <= 1 or len(target) < 8 or
            target.shape != (len(target), g.points) or weights.shape != target.shape or
            len(book.pool) != g.pool_size or len(book.skips) != 3 or
            any(len(offsets) != g.skip_count for offsets in book.skips) or
            weights.dtype != np.float32 or target.dtype != np.float32 or
            max(abs(k) for mode in g.gains for k in mode) > 16):
        return None
    # For a <=128-point run with signed-byte inputs, every integer product, dot
    # product and subtotal in scores() fits exactly in binary32 (< 2**24).
    # Later DP sums use explicitly rounded binary32 additions on the device.
    binary = np.all((weights == 0) | (weights == 1)) and np.all(
        (target >= -128) & (target <= 127) & (target == np.trunc(target)))
    if not binary:
        # PCIe transfer of weighted costs only won consistently for wide join
        # tables. Larger sets benefit from the CPU's independent batch workers.
        if g.skip_count < 16 or len(target) > 32:
            return None
        if not (np.isfinite(target).all() and np.all((weights >= 0) & (weights <= 1)) and
                np.max(np.abs(target)) <= 128):
            return None
    with _lock:
        if _unavailable:
            return None
        try:
            device = _gpu()
        except (OSError, CudaError, AttributeError):
            _unavailable = True
            return None
    if not binary:
        pool = np.frombuffer(book.pool, np.int8).astype(np.int16)
        positions = (np.arange(g.pool_size)[:, None] + np.arange(g.run)) & (g.pool_size - 1)
        base = pool[positions]
        gains = {k for mode in g.gains for k in mode}
        waves = {k: ((base * k) >> 4).astype(np.float32) for k in gains}
        energies = {k: wave * wave for k, wave in waves.items()}
    result = np.empty(len(target), np.uint32)
    for left in range(0, len(target), 32):
        src, w = target[left:left+32], weights[left:left+32]
        costs = None if binary else _costs(g, waves, energies, src, w)
        with _lock:
            if _unavailable:
                return None
            try:
                result[left:left+len(src)] = _batch(device, book, src, w, costs)
            except (OSError, CudaError, AttributeError):
                _unavailable = True
                return None
        checkpoint(left + len(src))
    return result
