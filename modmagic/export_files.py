"""Prepare cartridge output off the UI thread and publish a completed set on it."""
import filecmp
import json
import os
from pathlib import Path
import shutil
import tempfile
import wave

import numpy as np

from .audio import playback_rate
from .progress import report


class StagedExport:
    def __init__(self, target, *, sidecars=None, stage_root=None):
        self.target = Path(target)
        root = self.target.parent if stage_root is None else Path(stage_root)
        root.mkdir(parents=True, exist_ok=True)
        self._temp = tempfile.TemporaryDirectory(prefix='.modmagic-export-', dir=root)
        self._directory = Path(self._temp.name)
        self.staged = self._directory / self.target.name
        self._published = False
        self.sidecars = ([self.target.with_suffix(ext).name for ext in ('.json', '.wav')]
                         if sidecars is None else sidecars)

    def close(self):
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def destination_names(self, target):
        """Map staged names to their selected names, preserving the ROM's bank name."""
        target = Path(target)
        if target.suffix.lower() != self.target.suffix.lower():
            raise ValueError(f'Save this cartridge as a {self.target.suffix.upper()} file.')
        names = {}
        for name in self.sidecars:
            if Path(name).name != name:
                raise ValueError('Export files must share one directory.')
            if target == self.target or Path(name).suffix.lower() not in ('.json', '.wav'):
                names[name] = name
            elif target.suffix.lower() == '.cu' and name.lower().endswith('.json'):
                names[name] = target.stem + '.cu.json'
            elif name.startswith(self.target.stem + '.'):
                names[name] = target.stem + name[len(self.target.stem):]
            else:
                raise ValueError(f'Cannot identify the companion file {name}.')
        names[self.target.name] = target.name
        if len({name.casefold() for name in names.values()}) != len(names):
            raise ValueError('The player and its companion files need different names.')
        return names

    def publish(self, destination=None):
        """Install the auditioned files, retaining the private originals if saving fails."""
        if self._published:
            return self.target
        if self._temp is None:
            raise RuntimeError('This staged export was discarded.')
        # Install the playable image last, after its bank, report and preview.
        target = self.target if destination is None else Path(destination)
        names = self.destination_names(target)
        paths = []
        for name, renamed in names.items():
            source = self._directory / name
            dest = target.with_name(renamed)
            if not source.is_file():
                raise FileNotFoundError(source)
            if dest.is_dir():
                raise IsADirectoryError(dest)
            if (destination is not None and target.suffix.lower() == '.cu' and
                    dest.suffix.lower() == '.bin' and dest.exists() and not filecmp.cmp(source,dest,shallow=False)):
                raise FileExistsError(f'{dest.name} is a different sample bank. Choose another folder.')
            paths.append((source, dest))
        target.parent.mkdir(parents=True, exist_ok=True)
        # The audition can live on another drive. Prepare a complete destination-
        # local set before replacing anything or touching the auditioned files.
        with tempfile.TemporaryDirectory(prefix='.modmagic-save-', dir=target.parent) as tmp:
            directory = Path(tmp)
            for source, dest in paths:
                if source.suffix.lower() == '.json' and any(old != new for old,new in names.items()):
                    info = json.loads(source.read_text(encoding='utf-8-sig'))
                    for field in ('player', 'preview_audio'):
                        if info.get(field) in names:
                            info[field] = names[info[field]]
                    _write_manifest(directory / dest.name, info, None)
                else:
                    self._link_or_copy(source, directory / dest.name)
            self._install(directory, [dest for _, dest in paths])
        self.target = target
        self._published = True
        self.close()
        return self.target

    @staticmethod
    def _link_or_copy(source, dest):
        try:
            os.link(source, dest, follow_symlinks=False)
        except (OSError, NotImplementedError):
            shutil.copy2(source, dest, follow_symlinks=False)

    @staticmethod
    def _install(directory, destinations):
        backup_dir = directory / 'previous'
        backup_dir.mkdir()
        changes = []
        try:
            for dest in destinations:
                previous = backup_dir / dest.name if os.path.lexists(dest) else None
                if previous is not None:
                    StagedExport._link_or_copy(dest, previous)
                os.replace(directory / dest.name, dest)
                changes.append((dest, previous))
        except OSError as publish_error:
            recovery_errors = []
            for dest, previous in reversed(changes):
                try:
                    if previous is None:
                        dest.unlink(missing_ok=True)
                    else:
                        os.replace(previous, dest)
                except OSError as exc:
                    recovery_errors.append(str(exc))
            if recovery_errors:
                # Keep the original files available when an external I/O error
                # (for example a new sharing lock) also prevents rollback.
                recovery = directory.with_name(directory.name + '-recovery')
                directory.rename(recovery)
                raise OSError(f'Export recovery files are in {recovery}. ' + ' '.join(recovery_errors)) from publish_error
            raise


def _write_manifest(path, manifest, progress):
    with path.open('w', encoding='utf8') as out:
        chunks = []
        size = 0
        for chunk in json.JSONEncoder(indent=2).iterencode(manifest):
            chunks.append(chunk)
            size += len(chunk)
            if size >= 65536:
                report(progress, None, 'Preparing build report')
                out.write(''.join(chunks))
                chunks.clear()
                size = 0
        out.write(''.join(chunks))


def _write_set(staged, result, pcm, progress):
    staged.write_bytes(result.rom)
    _write_manifest(staged.with_suffix('.json'),result.report,progress)
    samples = np.asarray(pcm).reshape(-1)
    preview_rate=result.report.get('preview_rate_hz',round(playback_rate(result.report)))
    if result.report.get('openmpt48_search'):
        from .target_recording import recorded_frame
        expected=recorded_frame(result.frames*262)
        if len(samples)!=expected or preview_rate!=48000:
            raise ValueError('The OpenMPT comparison preview must contain the complete 48 kHz TIA recording.')
    with wave.open(str(staged.with_suffix('.wav')), 'wb') as wav:
        wav.setparams((1, 2, preview_rate, len(samples), 'NONE', 'not compressed'))
        for offset in range(0, len(samples), 262144):
            report(progress, None, 'Preparing audio preview')
            block = np.ascontiguousarray(samples[offset:offset+262144], dtype='<i2')
            wav.writeframesraw(memoryview(block).cast('B'))


def stage_export(result, pcm, target, *, progress=None, stage_root=None):
    """Prepare an Original Harmony build. The caller can audition, save or discard it."""
    if result.report.get('settings', {}).get('cartridge_target', 'harmony') != 'harmony':
        raise ValueError('Only Original Harmony builds export as standalone cartridge images.')
    export = StagedExport(target, stage_root=stage_root)
    try:
        report(progress, None, 'Preparing cartridge files')
        _write_set(export.staged, result, pcm, progress)
        report(progress, 1, 'BIN, build report and audio preview ready to save')
        return export
    except BaseException:
        export.close()
        raise
