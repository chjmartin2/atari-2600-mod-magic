"""Install the CDFJ+ cartridge driver from its author's pinned template."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

from build_demo import DRIVER_HASH

UPSTREAM = "https://raw.githubusercontent.com/Aganarr/CDFJplus-template/4823c5842d8d6c902fee981e5790b80099afb247/"
TARGET = Path(__file__).resolve().with_name("cdfjplus-driver.bin")


def install(parts_directory=None, target=TARGET):
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == DRIVER_HASH:
        return
    parts = []
    for index in range(1, 5):
        name = f"cdfjplus48_p{index}.bin"
        if parts_directory is None:
            with urlopen(UPSTREAM + name, timeout=30) as response:
                part = response.read(2049)
        else:
            part = (parts_directory / name).read_bytes()
        parts.append(part)
    driver = parts[0] + b"\xa9" + parts[1] + b"\xa9" + parts[2] + b"\x00" + parts[3]
    if hashlib.sha256(driver).hexdigest() != DRIVER_HASH:
        raise ValueError("The upstream files do not match the supported CDFJ+ driver.")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_bytes(driver)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-directory", type=Path, help="use four local template files for offline setup")
    args = parser.parse_args()
    install(args.parts_directory)
    print(f"Verified cartridge support at {TARGET}")
