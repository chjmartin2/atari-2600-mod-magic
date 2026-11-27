"""Package the public 1.0 converter source and its matching native components."""
import argparse
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
ROOT_FILES = {
    "LICENSE", "README.md", "THIRD_PARTY.md", ".gitignore", "setup_cartridge.py",
    "cdfjplus-driver.bin", "package_source.py", "build_demo.py", "verify_demo.py", "requirements.txt",
    "Run-Converter.cmd", "Run-Stella.cmd", "Open Encore Studio.cmd",
    "Run-Converter-Standalone-Timing.cmd",
}
EXAMPLES = {"examples/Mod-Magic-Demo.mod", "examples/Carol of the Bells.mod"}
RELEASE_FILES = {
    "modmagic/encore_arm/preflight.py", "tests/test_encore_standalone_timing.py",
    "native/zimtohrli/highway-release-source.zip", "native/zimtohrli/zimtohrli-release-source.zip",
    "packaging/windows/Launcher.cs", "packaging/windows/build.cmd",
    "packaging/windows/check_runtime.py", "packaging/windows/requirements.lock",
}
# Superseded native fallbacks have no pinned historical build recipe.
LEGACY = {"native/research_trace_render.dll", "native/zimtohrli/zimtohrli_search.dll"}


def members():
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached"],
        cwd=ROOT,
    ).decode().split("\0")
    paths = set(ROOT_FILES | EXAMPLES | RELEASE_FILES)
    for name in names:
        if name.startswith(("modmagic/", "tests/", "validation/", "native/")) and name not in LEGACY:
            paths.add(name)
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--windows", action="store_true", help="compile and include the Windows launcher")
    args = parser.parse_args()
    paths = members()
    if args.windows:
        subprocess.run(["cmd", "/d", "/c", r"packaging\windows\build.cmd"], cwd=ROOT, check=True)
    with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=6) as output:
        for name in paths:
            output.write(ROOT / name, "MOD-Magic-1.0/" + name)
        if args.windows:
            output.write(ROOT / "MOD Magic.exe", "MOD-Magic-1.0/MOD Magic.exe")
    print(f"Packaged {len(paths)} files in {args.output}")


if __name__ == "__main__":
    main()
