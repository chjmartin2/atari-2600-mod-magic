"""Link a song's Thumb mixer with its rate-specific 6507 cartridge kernel."""

import hashlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from build_demo import DRIVER_HASH

from .kernel import riot_driver, riot_kernel
from .lower_kernel import lower_kernel


ROOT = Path(__file__).resolve().parents[2]
FIRMWARE = Path(__file__).with_name("firmware")


def find_zig(explicit=None):
    candidates = [explicit, os.environ.get("ENCORE_ZIG"), shutil.which("zig")]
    package = importlib.util.find_spec("ziglang")
    if package and package.origin:
        candidates.append(Path(package.origin).parent / ("zig.exe" if os.name == "nt" else "zig"))
    candidates.append(ROOT / "work/toolchains/zig-0.14.1" / ("zig.exe" if os.name == "nt" else "zig"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    raise FileNotFoundError("Encore exports need Zig 0.14.1. Install ziglang==0.14.1 or set ENCORE_ZIG to the Zig executable.")


def _object_sizes(path):
    """Read section sizes from the ELF32 little-endian Thumb object."""
    obj = path.read_bytes()
    table, = struct.unpack_from('<I', obj, 32)
    stride, count, names_index = struct.unpack_from('<HHH', obj, 46)
    strings, = struct.unpack_from('<I', obj, table + stride * names_index + 16)
    sizes = {}
    for i in range(count):
        offset = table + i * stride
        index, = struct.unpack_from('<I', obj, offset)
        size, = struct.unpack_from('<I', obj, offset + 20)
        start = strings + index
        sizes[obj[start:obj.index(b'\0', start)].decode('ascii')] = size
    return sizes


def _linker_script(work, kernel_end, *, gallery=False):
    # The ARM sees the real flash on both sides of the 6507 display program.
    # Fit read-only sections in its trailing gap before charging that space
    # against the instrument cache. Section sizes vary by song and compiler.
    available = 0x17f4 - kernel_end
    selected = []
    candidates = {'mix.o': ('.rodata.song_samples', '.rodata.hot_span', '.rodata.song_notes', '.rodata.song_vq'),
                  'disk.o': ('.text.hsd_mount', '.text.parse', '.text.command'),
                  'cart.o': ('.rodata.probe_font', '.rodata.probe_reverse', '.rodata.scene_ink', '.rodata.scene_tiles', '.rodata.scene_rows', '.rodata.scene_bytes', '.rodata.scene_map', '.rodata.scene_strips', '.rodata.scene_frame', '.rodata.scene_offsets', '.rodata.scene_bits')}
    for file, sections in candidates.items():
        sizes = _object_sizes(work / file)
        for name in sections:
            size = (sizes.get(name, 0) + 3) & ~3
            if 0 < size <= available:
                selected.append(f'*({name})')
                available -= size
    layout = (FIRMWARE / 'cart.ld').read_text().replace('/* ARM_GAP_SECTIONS */', ' '.join(selected))
    if gallery:
        # Gallery kernels leave the entire 1 KiB table window for the sector map.
        layout = layout.replace('*(.encore_tables)', '*(.encore_tables) *(.rodata.local_page)')
    script = work / 'player.ld'
    script.write_text(layout, encoding='ascii')
    return script


def _link(pack, work, spf, zig, slice_ticks, metrics=None, source_overrides=None):
    rate = {131: 1, 262: 2, 524: 4}[spf]
    assets = (pack / 'scope_assets.h').read_text(encoding='ascii')
    continuous = '#define STUDIO_CONTINUOUS 1' in assets
    calibration = '#define ENCORE_CALIBRATION 1' in assets
    full_playfield = '#define STUDIO_FULL_PLAYFIELD 1' in assets
    classic_colors = None
    if '#define ENCORE_CLASSIC 1' in assets:
        classic_colors = tuple(int(re.search(rf'^#define CLASSIC_{key} (\d+)$', assets, re.M)[1])
                               for key in ('BACKGROUND', 'TRACE'))
    sprites = not (continuous or full_playfield or classic_colors)
    if continuous and rate == 4:
        raise ValueError('Continuous drawing requires the 0.5× or 1× Encore kernel.')
    if calibration and rate != 4:
        raise ValueError('The calibration cartridge uses the 2× kernel.')
    cache = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "ModMagic/ZigCache"
    env = dict(os.environ)
    env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(cache))
    env.setdefault("ZIG_LOCAL_CACHE_DIR", str(work / "zig-cache"))
    def run(*args):
        result = subprocess.run([str(zig), *map(str, args)], cwd=work, env=env, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"Zig exited with {result.returncode}")

    flags = ["-target", "thumb-freestanding-eabi", "-mcpu=arm7tdmi", "-mthumb", "-Os",
             "-ffreestanding", "-fno-builtin", "-fno-stack-protector", "-fno-unwind-tables",
             "-fno-asynchronous-unwind-tables", "-ffunction-sections", "-fdata-sections",
             "-DHSD_COOPERATIVE", f"-DENCORE_SPRITE_SCOPE={int(sprites)}", f"-DENCORE_RATE={rate}",
             "-I", pack, "-I", FIRMWARE]
    if slice_ticks is not None:
        flags.append(f"-DPLAYER_SLICE_TICKS={int(slice_ticks)}")
        if rate==1 and '#define LOWER_SCENE ' in assets:
            flags.append('-DLOWER_EXTRA_REFILL=1')
    sources = ["cart.c", "mix.c", "switch.S", "stage.c", "disk.c", "abi.S"]
    fine='#define FINE_MODE ' in assets
    review='#define REVIEW_MODE ' in assets
    if review:flags.append('-DREVIEW_PLAYFIELD=1')
    if fine:
        flags.append('-DFINE_SPRITES=1')
    if calibration:
        flags.append('-DENCORE_CALIBRATION=1')
        sources.append('calibration_playfield.c')
    if '#define STUDIO_PF_CHANNELS 1' in assets:
        flags.append('-DSTUDIO_PF_CHANNELS=1')
        if '#define GALLERY_SCOPE_GRID 1' in assets:
            flags.append('-DGRID_VISUAL_PRECISION=1')
        slots=re.search(r'^#define WIDE_VOICE_SLOTS (32|64)$',assets,re.M)
        if slots: flags.append(f'-DWIDE_VOICE_SLOTS={slots[1]}')
    objects = []
    for source in sources:
        obj = work / (Path(source).stem + ".o")
        src = (source_overrides or {}).get(source, FIRMWARE / source)
        run("cc", *flags, "-c", src, "-o", obj)
        objects.append(obj)
    cycle = '#define CLASSIC_CYCLE ' in assets
    straight_bar = '#define CLASSIC_STRAIGHT_BAR ' in assets
    if rate != 4 and (cycle or '#define CLASSIC_BANDS ' in assets):
        raise ValueError('Custom playfield bands and palette rotation require 31.4 kHz.')
    gallery = "#define ENCORE_GALLERY 1" in assets
    raster_lighting=b''
    if '#define LOWER_SCENE ' in assets:
        from ..low_kernel import kernel
        from ..low_scenes import SCENES
        from ..themes import THEMES
        name=list(SCENES)[int(re.search(r'#define LOWER_SCENE (\d+)',assets)[1])]
        theme=list(THEMES)[int(re.search(r'#define LOWER_THEME (\d+)',assets)[1])]
        if SCENES[name]!=('encore-arm',{1:'0.5x',2:'1x',4:'2x'}[rate]):
            raise ValueError('Scene and Encore playback rate disagree.')
        code=kernel(name,theme)
        if rate==1 and not fine:
            from ..low_scenes import lighting
            raster_lighting=lighting(name,theme)
    elif gallery:
        from .gallery_kernel import assemble
        if rate != 4:
            raise ValueError("Scanline scenes require 31.4 kHz Encore playback.")
        if "#define GALLERY_SCOPE_GRID 1" in assets:
            code, _ = assemble(classic_colors[0],False,scope_grid=True)
        elif "#define GALLERY_WIDE 1" in assets:
            from .wide_gallery import assemble as assemble_wide
            code, _ = assemble_wide(classic_colors[0], "#define WIDE_TITLE " in assets)
        else:
            code, _ = assemble(classic_colors[0], "#define GALLERY_REFLECT 1" in assets,
                               separate_masks="#define GALLERY_ECHO 1" in assets,
                               row_reflection="#define GALLERY_ZERO 1" in assets)
    elif rate == 4:
        code = riot_kernel(sprite_scope=sprites, full_playfield=full_playfield, classic_colors=classic_colors,
                           classic_cycle=cycle, straight_bar=straight_bar,
                           aligned_rows='#define CLASSIC_ALIGNED_ROWS ' in assets,
                           center_vu='#define CLASSIC_CENTER_VU ' in assets)
    else:
        code = lower_kernel(rate, sprite_scope=sprites, continuous=continuous, classic_colors=classic_colors)
    kernel_end = (0xc00 + len(code) + 3) & ~3
    if kernel_end > 0x17f4:
        raise ValueError("6507 kernel overlaps its reset vectors.")
    script = _linker_script(work, kernel_end, gallery=True) if gallery else _linker_script(work, kernel_end)
    if raster_lighting:
        script.write_text(script.read_text().replace('ORIGIN = 0x800, LENGTH = 0x400','ORIGIN = 0x800, LENGTH = 0x100'),encoding='ascii')
    run("ld.lld", "--gc-sections", "-Map=cart.map", f"--defsym=__kernel_end={kernel_end}",
        "-T", script, *objects, "-o", "cart.elf")
    elf = (work / "cart.elf").read_bytes()
    driver = (ROOT / "cdfjplus-driver.bin").read_bytes()
    if len(driver) != 2048 or hashlib.sha256(driver).hexdigest() != DRIVER_HASH:
        raise ValueError("The 48-pin Encore CDFJ+ driver failed its identity check.")
    rom = bytearray(32768)
    rom[:len(driver)] = riot_driver(driver, sprite_scope=sprites, gallery=gallery or review) if rate == 4 or fine or review else driver
    rom[0x900:0x900+len(raster_lighting)] = raster_lighting
    rom[0xc00:0xc00+len(code)] = code
    pc, phoff = struct.unpack_from("<II", elf, 24)
    if pc != 0x1801:
        raise ValueError("Unexpected ARM entry address.")
    struct.pack_into("<III", rom, 0x17f4, 0x40001fdc, pc, 0xf400f400)
    entry_size, count = struct.unpack_from("<HH", elf, 42)
    program_end = 0x1800
    arm_bytes = 0
    for i in range(count):
        kind, offset, addr, _, size, _, _, _ = struct.unpack_from("<8I", elf, phoff + i * entry_size)
        if kind != 1 or not size or addr >= 0x40000000 or (addr == offset == 0 and size <= 0x200):
            continue
        # The ARM can use flash on either side of the 6507 kernel for
        # immutable tables. Keep the reset vectors at 0x17f4 untouched.
        low_tables = 0x800 <= addr and addr + size <= 0xc00
        arm_gap = kernel_end <= addr and addr + size <= 0x17f4
        if not (low_tables or arm_gap) and (addr < 0x1800 or addr + size > len(rom)):
            raise ValueError("ARM program exceeds cartridge flash.")
        rom[addr:addr+size] = elf[offset:offset+size]
        arm_bytes += size
        if addr >= 0x1800:
            program_end = max(program_end, addr+size)
    if metrics is not None:
        metrics.update(program_flash_bytes=len(rom), program_free_bytes=len(rom)-program_end,
                       player_flash_used_bytes=len(driver)+len(code)+len(raster_lighting)+12+arm_bytes)
        mapping = (work / 'cart.map').read_text()
        entry = re.compile(r'^\s*([0-9a-fA-F]+)\s+\w+\s+\w+\s+\d+\s+(played|ticks|underflows)$', re.M)
        metrics['timing_symbols'] = {name: int(address, 16) for address, name in
                                     entry.findall(mapping)}
        if calibration:
            entry = re.compile(r'^\s*([0-9a-fA-F]+)\s+\w+\s+\w+\s+\d+\s+(cal_phase|cal_field|source)$', re.M)
            metrics['calibration_symbols'] = {name: int(address, 16) for address, name in entry.findall(mapping)}
    return rom


def build_player(pack_dir, output_file, samples_per_frame, *, zig=None, build_dir=None, slice_ticks=None,
                 metrics=None, source_overrides=None):
    if samples_per_frame not in (131, 262, 524):
        raise ValueError("Choose 131, 262 or 524 samples per NTSC frame.")
    pack = Path(pack_dir).resolve()
    output = Path(output_file).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler = find_zig(zig)
    if build_dir is None:
        with tempfile.TemporaryDirectory(prefix="encore-arm-") as scratch:
            rom = _link(pack, Path(scratch), samples_per_frame, compiler, slice_ticks, metrics, source_overrides)
    else:
        work = Path(build_dir).resolve()
        work.mkdir(parents=True, exist_ok=True)
        rom = _link(pack, work, samples_per_frame, compiler, slice_ticks, metrics, source_overrides)
    output.write_bytes(rom)
    return output
