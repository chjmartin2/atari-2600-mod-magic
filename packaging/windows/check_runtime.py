"""Exercise the private Windows runtime and the converter's native entry points."""
from pathlib import Path
import sys
import tkinter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image
import numpy
import soxr
from modmagic.encore_arm.build import find_zig
from modmagic.stella_original import _instance

root = tkinter.Tk()
root.withdraw()
root.update_idletasks()
root.destroy()
assert find_zig().is_file()
with _instance() as (core, _):
    assert core.retro_api_version() == 1
print("Verified Tk, NumPy, Pillow, soxr, the Encore compiler and the Stella timing core.")
