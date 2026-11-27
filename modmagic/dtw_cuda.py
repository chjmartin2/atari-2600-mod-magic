"""Unrestricted CUDA prefix-cost bounds for the native Zimtohrli path certificate."""
import ctypes as c
from pathlib import Path
from threading import Lock

import numpy as np

from .pareto_cuda import CudaError, CudaModule


BoundaryCallback = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p)
GuidedCallback = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p)


class DtwBounds(CudaModule):
    def __init__(self, lib, frames):
        path = Path(__file__).resolve().parents[1] / 'native' / 'zimtohrli' / 'bounds.ptx'
        self.guided = hasattr(lib,'zim_search_distance_guided')
        kernels = ('costs','diagonal','costs_guided','diagonal_guided') if self.guided else ('costs','diagonal')
        super().__init__(path, kernels)
        self.lock = Lock()
        self.callback = (GuidedCallback if self.guided else BoundaryCallback)(self._compute)
        try:
            with self.current():
                free, total = c.c_size_t(), c.c_size_t()
                self.call('cuMemGetInfo_v2', c.byref(free), c.byref(total))
                # Leave room for the desktop and other applications on the adapter.
                grid_budget = min(total.value // 2, free.value * 4 // 5) - 2048 * frames - 3 * 1024**2
                self.stripe_rows = grid_budget // (64 * 4 * frames) * 64
                if self.stripe_rows < 64:
                    raise CudaError('Insufficient free GPU memory for one DTW tile row.')
                table = np.empty(1 << 19, dtype=np.float32)
                lib.zim_search_cost_table(c.c_void_p(table.ctypes.data))
                self.upload('table', table)
        except BaseException:
            self.close()
            raise

    def _kernel(self, name, blocks_x, blocks_y, threads, *arguments):
        args = (c.c_void_p * len(arguments))(*(c.addressof(arg) for arg in arguments))
        self.call('cuLaunchKernel', self.functions[name], blocks_x, blocks_y, 1,
                  threads, 1, 1, 0, None, args, None)

    def _compute(self, reference, candidate, height, width, boundaries, limits=None):
        # The CPU analyzes independent candidates concurrently. GPU work shares
        # a single buffer set. Copy back only the exterior boundary strips.
        try:
            with self.lock, self.current():
                def spectrum(pointer, size):
                    return np.ctypeslib.as_array((c.c_float * (size * 128)).from_address(pointer))
                a = self.upload('reference', spectrum(reference, height + 1))
                b = self.upload('candidate', spectrum(candidate, width + 1))
                stripe = min(self.stripe_rows, height)
                costs = self.reserve('costs', 4 * stripe * width)
                columns = (width + 63) // 64
                top = self.reserve('top', columns * 65 * 8)
                left = self.reserve('left', ((stripe + 63) // 64) * 65 * 8)
                if limits:
                    array = np.ctypeslib.as_array((c.c_int * (2*(height+1))).from_address(limits))
                    edges = (self.upload('limits',array),)
                else:
                    edges = ()
                kernel = 'diagonal_guided' if limits else 'diagonal'
                cost_kernel = 'costs_guided' if limits else 'costs'
                size = (height + 1) * (9 if limits else 6) * 8
                out = self.reserve('boundaries', size)
                w, full_height = c.c_int(width), c.c_int(height)
                for start in range(0, height, stripe):
                    # Tile-aligned row strips preserve their last row of prefix
                    # costs for the next strip, so small GPUs cover the same grid.
                    count = min(stripe, height - start)
                    h, first_row = c.c_int(count), c.c_int(start)
                    source = c.c_uint64(a.value + start * 128 * 4)
                    self._kernel(cost_kernel, (width + 31) // 32, (count + 31) // 32, 256,
                                 source, b, h, w, self.buffers['table'][0], costs)
                    rows = (count + 63) // 64
                    for diagonal in range(rows + columns - 1):
                        tiles = min(diagonal, rows - 1) - max(0, diagonal - columns + 1) + 1
                        self._kernel(kernel, tiles, 1, 64, costs, h, w, c.c_int(diagonal),
                                     first_row, full_height, top, left, out, *edges)
                self.call('cuMemcpyDtoH_v2', c.c_void_p(boundaries), out, c.c_size_t(size))
            return 0
        except BaseException:
            # ctypes callbacks must return a defined failure status even on a
            # Python exception. The native side must never trust partial bounds.
            return 1  # The native scorer has its analyzed spectra ready for full tiled DTW.


def available_bounds(lib, frames):
    if not hasattr(lib, 'zim_search_distance_bounded') or frames < 1000:
        return None
    try:
        return DtwBounds(lib, frames)
    except (OSError, CudaError, MemoryError, AttributeError):
        return None
