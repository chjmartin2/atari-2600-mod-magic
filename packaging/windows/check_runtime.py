"""Exercise the private Windows runtime and the converter's native entry points."""
from pathlib import Path
import sys
import tkinter

root_dir = Path(__file__).resolve().parent
if not (root_dir / "modmagic").is_dir():
    root_dir = root_dir.parents[1]
sys.path.insert(0, str(root_dir))
from PIL import Image
import numpy
import soxr
import ctypes
import os
import tempfile
from modmagic.encore_arm.build import find_zig
from modmagic.stella_original import _instance

if (root_dir.parent / "runtime").is_dir():
    from modmagic.original_playback import bundled_decoder, render_openmpt_raw
    from modmagic.openmpt_reference import _downsample, _load
    crt_path = ctypes.create_unicode_buffer(32768)
    crt = ctypes.WinDLL("msvcp140.dll")
    assert ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(crt._handle), crt_path, len(crt_path))
    assert os.path.samefile(crt_path.value, root_dir.parent / "runtime/msvcp140.dll")
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / "preview.s16"
        wav = raw.with_suffix(".wav")
        render_openmpt_raw(bundled_decoder(), root_dir / "examples/Carol of the Bells.mod",
                           2, 192000, 2, raw, None)
        _downsample(raw, wav, None)
        assert numpy.any(_load(wav, 0, 0, None))

root = tkinter.Tk()
root.withdraw()
root.update_idletasks()
root.destroy()
assert find_zig().is_file()
with _instance() as (core, _):
    assert core.retro_api_version() == 1
print("Verified Tk, NumPy, Pillow, soxr, the Encore compiler and the Stella timing core.")

