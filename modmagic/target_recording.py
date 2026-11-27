"""48 kHz recording of the Original Harmony NTSC dual-register scope96 signal."""
import ctypes
from fractions import Fraction
from functools import lru_cache
from operator import index
from pathlib import Path
import sys

import numpy as np

from .audio import FRAME_CLOCK, LINES_PER_FRAME
from .perceptual import ANALYSIS_RATE
from .z_scoring import Analysis48Scorer

_LINE_RATE = FRAME_CLOCK * LINES_PER_FRAME
_HOST_RATIO = 2 * _LINE_RATE / ANALYSIS_RATE
_BOOT_TAPS = 68
_BOOT_FRAMES = round(_BOOT_TAPS / _HOST_RATIO)


def recorded_frame(native_index):
    """Nearest 48 kHz boundary for an integral number of cartridge scanlines."""
    i = index(native_index)
    if i < 0:
        raise ValueError('Negative cartridge sample index.')
    return round(Fraction(i * ANALYSIS_RATE, _LINE_RATE))


def pad_to_frames(signal, frames):
    """Preserve the original duration; append digital silence for an equal-length score."""
    frames = index(frames)
    if signal.ndim != 1 or frames < len(signal):
        raise ValueError('Cannot truncate a performance to fit its reference.')
    return signal if frames == len(signal) else np.pad(signal, (0, frames-len(signal)))


@lru_cache(maxsize=1)
def _recording_library():
    ext = {'win32':'.dll','darwin':'.dylib'}.get(sys.platform,'.so')
    path = Path(__file__).resolve().parents[1] / 'native' / ('tia_record48' + ext)
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f'Cannot load the TIA recording model at {path}. Build native/tia_record48.c for this platform.') from exc
    i, ptr, f = ctypes.c_int, ctypes.c_void_p, ctypes.c_float
    lib.render_pairs.argtypes = [ptr,i,i,i,ptr]
    lib.make_resampler.argtypes = [i,i,ptr,i]
    lib.resample_capture.argtypes = [ptr,i,i,i,ptr,i,f,f,ptr,i]
    return lib


@lru_cache(maxsize=1)
def _host_filter():
    step, period = _HOST_RATIO.as_integer_ratio()
    kernel = np.empty((period,4),np.float32)
    if _recording_library().make_resampler(step,period,kernel.ctypes.data,period):
        raise RuntimeError('Could not initialize the Stella Lanczos2 phase table.')
    kernel.flags.writeable = False
    rate = np.float32(2 * float(_LINE_RATE))
    alpha = np.float32(1) / (np.float32(1) + 2*np.float32(np.pi)*np.float32(10)/rate)
    return kernel, alpha


def record_tia48(pcm8):
    """Record one continuous performance, including the measured reset filter history.

    Input is the signed logical output of the dual-volume mixer in increments of
    eight. Both TIA writes and their nonlinear sum are reconstructed in the native
    clock domain before the 10 Hz DC filter and fixed-gain host resampler.
    """
    pcm = np.asarray(pcm8)
    if pcm.dtype != np.int8 or pcm.ndim != 1 or not pcm.size:
        raise ValueError('Expected nonempty signed int8 dual-TIA cartridge output.')
    frames = recorded_frame(len(pcm))
    if frames + _BOOT_FRAMES > np.iinfo(np.int32).max:
        raise ValueError('The performance exceeds the recording model index range.')
    pcm = np.ascontiguousarray(pcm)
    # Native tap 65 catches a partial bias write. Taps 66 and 67 already have
    # both neutral volume values. The first musical pair begins at clock 7752.
    taps = np.empty(_BOOT_TAPS+2*len(pcm)+1,np.int16)
    taps[:65] = 0
    taps[65:68] = (9362,22794,22794)
    taps[-1] = 0  # Stream look-ahead after the last emitted host frame.
    lib = _recording_library()
    if lib.render_pairs(pcm.ctypes.data,len(pcm),213,1,taps[_BOOT_TAPS:].ctypes.data):
        raise ValueError('Dual-TIA levels must lie on the signed DAC grid from -128 through 112.')
    kernel, alpha = _host_filter()
    step, period = _HOST_RATIO.as_integer_ratio()
    recorded = np.empty(frames+_BOOT_FRAMES,np.float32)
    if lib.resample_capture(taps.ctypes.data,len(taps),step,period,kernel.ctypes.data,period,
                            alpha,0.,recorded.ctypes.data,len(recorded)):
        raise RuntimeError('The TIA recording ended before the last musical frame.')
    return recorded[_BOOT_FRAMES:]
