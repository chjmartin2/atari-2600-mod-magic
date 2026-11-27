"""Optional CUDA driver backend for the converter's integer and spectral reductions."""
import ctypes as c
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np


class CudaError(RuntimeError):
    pass


class CudaModule:
    def __init__(self, path, kernels):
        self.api = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")
        self.context = c.c_void_p()
        self.module = c.c_void_p()
        self.device = c.c_int()
        self.buffers = {}
        self.functions = {}
        self.call("cuInit", 0)
        self.call("cuDeviceGet", c.byref(self.device), 0)
        name = c.create_string_buffer(128)
        self.call("cuDeviceGetName", name, len(name), self.device)
        self.name = name.value.decode(errors="replace")
        ptx = path.read_bytes()
        self.call("cuDevicePrimaryCtxRetain", c.byref(self.context), self.device)
        try:
            with self.current():
                self.call("cuModuleLoadData", c.byref(self.module), c.c_char_p(ptx))
                for kernel in kernels:
                    function = c.c_void_p()
                    self.call("cuModuleGetFunction", c.byref(function), self.module, kernel.encode())
                    self.functions[kernel] = function
        except Exception:
            self.close()
            raise

    def call(self, name, *args):
        status = getattr(self.api, name)(*args)
        if status:
            message = c.c_char_p()
            self.api.cuGetErrorName(status, c.byref(message))
            detail = message.value.decode() if message.value else str(status)
            raise CudaError(f"{name}: {detail}")

    @contextmanager
    def current(self):
        self.call("cuCtxPushCurrent_v2", self.context)
        try:
            yield
        finally:
            self.call("cuCtxPopCurrent_v2", c.byref(c.c_void_p()))

    def reserve(self, key, size):
        old = self.buffers.get(key)
        if old is not None and old[1] >= size:
            return old[0]
        if old is not None:
            self.call("cuMemFree_v2", old[0])
            del self.buffers[key]
        pointer = c.c_uint64()
        self.call("cuMemAlloc_v2", c.byref(pointer), c.c_size_t(size))
        self.buffers[key] = pointer, size
        return pointer

    def upload(self, key, array):
        pointer = self.reserve(key, array.nbytes)
        self.call("cuMemcpyHtoD_v2", pointer, c.c_void_p(array.ctypes.data), c.c_size_t(array.nbytes))
        return pointer

    def launch(self, kernel, blocks, threads, *pointers):
        args = (c.c_void_p * len(pointers))(*(c.addressof(p) for p in pointers))
        self.call("cuLaunchKernel", self.functions[kernel], blocks, 1, 1, threads, 1, 1, 0, None, args, None)

    def close(self):
        if self.context.value:
            try:
                with self.current():
                    for pointer, _ in self.buffers.values():
                        self.api.cuMemFree_v2(pointer)
                    self.buffers.clear()
                    if self.module.value:
                        self.api.cuModuleUnload(self.module)
            finally:
                release = getattr(self.api, "cuDevicePrimaryCtxRelease_v2", None)
                if release is None:
                    release = self.api.cuDevicePrimaryCtxRelease
                release(self.device)
                self.context = c.c_void_p()

class CudaMetrics(CudaModule):
    def __init__(self, reference, window, roots, bands):
        path = Path(__file__).resolve().parents[1] / "native" / "pareto" / "metrics.ptx"
        super().__init__(path, ("wave", "bands"))
        try:
            with self.current():
                for key, values in (("reference", reference), ("window", window),
                                    ("roots", roots), ("ranges", bands)):
                    self.upload(key, values)
        except Exception:
            self.close()
            raise

    def measure(self, kernel, pcm, frames):
        """Run a batched kernel and return frame-wise raw integer sums or band powers."""
        wave = kernel == "wave"
        result = np.empty((len(frames), 4 if wave else 16), np.uint32 if wave else np.float64)
        with self.current():
            source = self.upload("candidate", pcm)
            for i in range(0, len(frames), 4096):
                out = result[i:i + 4096]
                plan = self.upload("plan", frames[i:i + len(out)])
                destination = self.reserve("output", out.nbytes)
                if wave:
                    self.launch("wave", len(out), 128, self.buffers["reference"][0], source, plan, destination)
                else:
                    self.launch("bands", len(out), 256, source, plan, self.buffers["window"][0],
                                self.buffers["roots"][0], self.buffers["ranges"][0], destination)
                self.call("cuMemcpyDtoH_v2", c.c_void_p(out.ctypes.data), destination, c.c_size_t(out.nbytes))
        return result
