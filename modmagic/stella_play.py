"""Launch a cartridge for listening with a private, real-time Stella profile."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def original_2x_file(rom):
    """Identify the original Harmony 2× runtime by its embedded dispatcher and ARM entry point."""
    if rom.suffix.lower() not in ('.bin', '.cu') or not rom.is_file() or rom.stat().st_size != 32768:
        return False
    from .original_2x_transport import runtime_variant
    try:runtime_variant(rom.read_bytes())
    except ValueError:return False
    return True


def playback_command(executable, rom, report, profile):
    rom, profile = Path(rom), Path(profile)
    if rom.suffix.lower()=='.cu':
        matched_manifest=False
        for manifest in (rom.with_suffix('.cu.json'),rom.with_suffix('.json')):
            if not manifest.is_file():
                continue
            info=json.loads(manifest.read_text(encoding='utf-8-sig'))
            name=info.get('bank','')
            if not name or not info.get('player_sha256'):
                continue
            matched_manifest=True
            if Path(name).name!=name or info['player_sha256']!=sha256(rom.read_bytes()).hexdigest():
                continue
            bank=rom.with_name(name)
            if not bank.is_file() or sha256(bank.read_bytes()).hexdigest()!=info.get('bank_sha256'):
                raise OSError(f'The matching Encore sample bank is missing or changed: {bank}')
            return [sys.executable,'-m','modmagic.stella_original',str(rom.resolve()),'--bank',str(bank.resolve())]
        if matched_manifest:
            raise OSError('The Encore export report does not match this .CU player.')
    if rom.suffix.lower()=='.bin' and (report.get('visualizer') or {}).get('renderer') in ('music-driven reflected playfield','two-field player raster','asymmetric playfield','original Harmony native'):
        if sha256(rom.read_bytes()).hexdigest()!=report.get('rom_sha256'):
            raise OSError('The original Harmony export report does not match the player.')
        return [sys.executable,'-m','modmagic.stella_original',str(rom.resolve())]
    if original_2x_file(rom):
        return [sys.executable, '-m', 'modmagic.stella_original', str(rom.resolve())]
    if not executable:
        raise OSError('Stella was not found. For an Encore ARM player, keep its exported bank and JSON beside the .CU.')
    profile.mkdir(parents=True, exist_ok=True)
    mapper = report.get('stella_type') or {'.3f':'3F','.3e':'3E'}.get(rom.suffix.lower(), 'CDF')
    # Stella 7 stores speed as a multiplier. Its developer Time Machine can
    # serialize this ARM-heavy cartridge once per video frame.
    args = [str(executable), '-basedir', str(profile), '-speed', '1.0', '-turbo', '0',
            '-dev.timemachine', '0', '-plr.timemachine', '0', '-dev.stats', '0',
            '-saveonexit', 'none', '-format', 'NTSC', '-type', mapper]
    if mapper.upper() == 'CDF':
        factor = '1.00' if report.get('settings', {}).get('dual_volume') else '1.05'
        args.extend(['-dev.settings', '1', '-dev.thumb.chiptype', '0', '-dev.thumb.inccycles', '1',
                     '-dev.thumb.cyclefactor', factor, '-dev.thumb.mammode', '2', '-dev.thumb.trapfatal', '1'])
    return [*args, str(rom)]


def main():
    parser = argparse.ArgumentParser(description='Play a MOD Magic cartridge in Stella.')
    parser.add_argument('rom', type=Path, nargs='?')
    args = parser.parse_args()
    if args.rom is None:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        try:
            selected = filedialog.askopenfilename(parent=window, title='Open cartridge in Stella',
                                                 filetypes=[('Atari cartridges', '*.bin *.cu *.3e *.3f'),
                                                            ('All files', '*.*')])
        finally:
            window.destroy()
        if not selected:
            return 0
        args.rom = Path(selected)
    rom = args.rom.resolve()
    if not rom.is_file():
        parser.error(f'ROM does not exist: {rom}')
    executable = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Stella' / 'Stella.exe'
    if not executable.is_file():
        executable = shutil.which('Stella')
    manifest = rom.with_suffix('.json')
    report = json.loads(manifest.read_text(encoding='utf-8-sig')) if manifest.exists() else {}
    with tempfile.TemporaryDirectory(prefix='modmagic-stella-') as profile:
        try:
            return subprocess.call(playback_command(executable, rom, report, profile))
        except (OSError, ValueError) as error:
            parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
