"""Build the portable LFDS ZIP using a Windows x64 Python with the audio dependencies installed."""
import argparse
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
import sys
import sysconfig
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "docs" / "low-fidelity-distance-scoring"
PACKAGES = ("numpy", "soxr", "soundfile", "cffi", "pycparser", "typing_extensions")


def runtime_members():
    home = Path(sys.base_prefix)
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    for name in ("python.exe", f"python{version}.dll", "python3.dll", "LICENSE.txt",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        yield home / name, Path(name)
    stdlib = home / "Lib"
    for file in sorted(stdlib.rglob("*")):
        relative = file.relative_to(stdlib)
        if set(relative.parts) & {"site-packages", "test", "tests", "__pycache__", "idlelib", "tkinter",
                                  "ensurepip", "turtledemo"} or file.suffix in (".pyc", ".pyo"):
            continue
        if file.is_file():
            yield file, Path("Lib") / relative
    for name in ("_ctypes.pyd", "_decimal.pyd", "_bz2.pyd", "_lzma.pyd", "_multiprocessing.pyd",
                 "_overlapped.pyd", "_queue.pyd", "_socket.pyd", "select.pyd", "unicodedata.pyd",
                 "libffi-8.dll"):
        yield home / "DLLs" / name, Path("DLLs") / name
    for name in PACKAGES:
        package = distribution(name)
        for entry in package.files:
            if ".." in entry.parts or "__pycache__" in entry.parts or entry.suffix == ".pyc":
                continue
            if entry.name in {"INSTALLER", "REQUESTED", "direct_url.json"} or "tests" in entry.parts:
                continue
            yield Path(package.locate_file(entry)), Path("Lib/site-packages") / entry


def build(output):
    if sysconfig.get_platform() != "win-amd64":
        raise ValueError("Build the Windows portable release using 64-bit CPython for Windows.")
    if not output.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {output.parent}")
    decoder_sources = ROOT / "packaging/lfds-sources"
    if not (decoder_sources / "SOURCES.md").is_file():
        raise ValueError("The decoder source bundle is missing.")
    soundfile = distribution("soundfile")
    decoder = Path(soundfile.locate_file("_soundfile_data/libsndfile_x64.dll"))
    if (soundfile.version != "0.14.0" or distribution("soxr").version != "1.1.0" or
            sha256(decoder.read_bytes()).hexdigest() != "22518c16f9d13eda5ae5adf999c4740d7d16cc2d6b178b36dd4ac2f759a38559"):
        raise ValueError("Update the matching decoder and resampler sources before packaging a new binary version.")
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        prefix = Path(SKILL.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            sources = [SKILL / f for f in ("SKILL.md", "lfds.cmd", "requirements.txt", "LICENSE")]
            for directory in ("scripts", "tests", "references", "native"):
                sources.extend(p for p in sorted((SKILL / directory).rglob("*")) if p.is_file()
                               and "__pycache__" not in p.parts and p.suffix != ".pyc")
            for file in sources:
                archive.write(file, (prefix / file.relative_to(SKILL)).as_posix())
            for file, relative in runtime_members():
                archive.write(file, (prefix / "runtime" / relative).as_posix())
            archive.write(ROOT / "packaging/lfds_sitecustomize.py",
                          (prefix / "runtime/Lib/sitecustomize.py").as_posix())
            version = f"{sys.version_info.major}{sys.version_info.minor}"
            archive.writestr((prefix / "runtime" / f"python{version}._pth").as_posix(),
                             "Lib\nDLLs\nLib/site-packages\n../scripts\nimport site\n")
            versions = [f"CPython {sys.version.split()[0]} (Windows x64)"]
            versions.extend(f"{name} {distribution(name).version}" for name in PACKAGES)
            archive.writestr((prefix / "runtime/VERSIONS.txt").as_posix(), "\n".join(versions) + "\n")
            archive.write(ROOT / "packaging/windows/soxr-1.1.0.tar.gz",
                          (prefix / "runtime/sources/soxr-1.1.0.tar.gz").as_posix())
            for file in sorted(decoder_sources.rglob("*")):
                if file.is_file():
                    archive.write(file, (prefix / "runtime/sources" / file.relative_to(decoder_sources)).as_posix())
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive integrity check failed.")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
