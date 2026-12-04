"""Build the offline all-users installer from a managed CPython and pinned wheel environment."""
import argparse
from importlib.metadata import distributions
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-home", required=True, type=Path)
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--makensis", required=True, type=Path)
    parser.add_argument("--vc-crt", required=True, type=Path,
                        help="Visual Studio Redist x64/Microsoft.VC143.CRT directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = {"numpy": "2.5.4", "pillow": "13.0.0", "soxr": "1.1.0", "ziglang": "0.14.1"}
    installed = {d.metadata["Name"].lower(): d for d in distributions(path=[str(args.site_packages)])}
    subprocess.run(["cmd", "/d", "/c", "packaging\\windows\\build.cmd"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp) / "payload"
        app = stage / "app"
        app.mkdir(parents=True)
        import sys
        sys.path.insert(0, str(ROOT))
        from package_source import members
        for name in members():
            if name.startswith(("modmagic/", "native/", "examples/", "validation/")) or name in {
                    "build_demo.py", "cdfjplus-driver.bin", "LICENSE", "THIRD_PARTY.md"}:
                dest = app / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, dest)
        tools = ROOT / "packaging/windows"
        shutil.copy2(tools / "check_runtime.py", app)
        shutil.copy2(tools / "soxr-1.1.0.tar.gz", app)
        shutil.copy2(ROOT / "MOD Magic.exe", stage)
        runtime = stage / "runtime"
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(args.python_home, runtime, ignore=ignore)
        for required in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            if not (args.vc_crt / required).is_file():
                raise ValueError(f"Missing x64 redistributable CRT file: {required}")
        for dll in args.vc_crt.glob("*.dll"):
            shutil.copy2(dll, runtime / dll.name)
        site = runtime / "Lib/site-packages"
        for name, version in expected.items():
            dist = installed[name]
            if dist.version != version:
                raise ValueError(f"Expected {name} {version}, found {dist.version}")
            for entry in dist.files:
                if ".." in entry.parts or "__pycache__" in entry.parts or entry.suffix == ".pyc":
                    continue
                target = site / entry
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.site_packages / entry, target)
        remover = Path(temp) / "remove.nsh"
        paths = sorted(stage.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        with remover.open("w", encoding="utf-8-sig") as output:
            for p in paths:
                command = "RMDir" if p.is_dir() else "Delete"
                relative = str(p.relative_to(stage)).replace("$", "$$")
                print(f'{command} "$INSTDIR\\{relative}"', file=output)
        subprocess.run([str(args.makensis.resolve()), "/V2", "/DPAYLOAD="+str(stage),
                        "/DREMOVE_LIST="+str(remover), "/DOUTPUT="+str(args.output.resolve()),
                        str(tools / "setup.nsi")], check=True)


if __name__ == "__main__":
    main()
