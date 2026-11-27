"""Rebuild the shipped PTX with python compile.py /path/to/nvrtc.dll (or .so)."""
import argparse
import ctypes as c
import os
from pathlib import Path


def compile_ptx(compiler, source_file=None):
    source_file = source_file or Path(__file__).with_name('metrics.cu')
    if os.name == "nt":
        dll_path = os.add_dll_directory(str(compiler.resolve().parent))
        os.environ["PATH"] = str(compiler.resolve().parent) + os.pathsep + os.environ["PATH"]
    lib = c.CDLL(str(compiler.resolve()))
    program = c.c_void_p()
    source = source_file.read_bytes()
    rc = lib.nvrtcCreateProgram(c.byref(program), source, source_file.name.encode(), 0, None, None)
    if rc:
        raise RuntimeError(f"nvrtcCreateProgram returned {rc}")
    try:
        options = (c.c_char_p * 2)(b"--gpu-architecture=compute_52", b"--fmad=false")
        rc = lib.nvrtcCompileProgram(program, len(options), options)
        size = c.c_size_t()
        lib.nvrtcGetProgramLogSize(program, c.byref(size))
        log = c.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(program, log)
        if rc:
            raise RuntimeError(log.value.decode(errors="replace"))
        if lib.nvrtcGetPTXSize(program, c.byref(size)):
            raise RuntimeError("cannot size PTX")
        ptx = c.create_string_buffer(size.value)
        if lib.nvrtcGetPTX(program, ptx):
            raise RuntimeError("cannot retrieve PTX")
        source_file.with_suffix('.ptx').write_bytes(ptx.value.replace(b"\r\n", b"\n"))
    finally:
        lib.nvrtcDestroyProgram(c.byref(program))
        if os.name == "nt":
            dll_path.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("source", type=Path, nargs='?')
    args=parser.parse_args()
    compile_ptx(args.compiler,args.source)
