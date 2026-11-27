"""Capacity and identity of the intermediate tracker master used by Encore."""
from dataclasses import asdict, replace
import hashlib
import json
from .storage import exports_directory
from pathlib import Path

import build_demo

APPEARANCE_FIELDS = ('visualization', 'theme', 'cycle', 'brightness', 'scope_gain')


def same_encore_master_settings(previous, settings):
    """Encore compiles the display separately from the saved music master."""
    from .convert import saved_settings_match

    return isinstance(previous, dict) and saved_settings_match(
        {**previous, **{name: getattr(settings, name) for name in APPEARANCE_FIELDS}}, settings)


def rom_budget(settings):
    if settings.cartridge_target == 'tracker':
        if type(settings.size_kib) is not int or not 32 <= settings.size_kib <= 512:
            raise ValueError('Choose a tracker ROM budget from 32 through 512 KiB.')
        return settings.size_kib * 1024
    if settings.cartridge_target != 'harmony' or settings.size_kib != 32:
        raise ValueError('The original Harmony player requires the 32 KiB target.')
    return 32768


def mark_tracker(info, settings):
    info.update(stella_type='CDF', tracker_layout='cdfjplus-four-voice-v1',
                playback_architecture='Four independent tracker voices mixed by the Thumb program at playback.',
                hardware_status='Tracker master for the Harmony Encore ARM player and external instrument bank.')


def _same_playback(previous, settings):
    from .convert import REFERENCE_FIELDS
    encoding = {*REFERENCE_FIELDS, *APPEARANCE_FIELDS, 'size_kib', 'cartridge_target', 'trace_depth', 'trace_source',
                'auto_fit', 'trace_pool_limit', 'trace_sections', 'event_codec'}
    return all(previous.get(key, value) == value for key, value in asdict(settings).items()
               if key not in encoding)


def _same_instruments(info, options):
    from .convert import SampleSettings
    stored = info['samples']
    requested = info.get('encoder_requested_samples') or stored
    if len(stored) != len(options) or len(requested) != len(options):
        return False
    for opt, final, initial in zip(options, stored, requested):
        prior = SampleSettings(**initial)
        if opt.locked or opt.force_codec:
            if opt != prior or opt != SampleSettings(**final):
                return False
        elif any(getattr(opt, key) != getattr(prior, key)
                 for key in ('gain', 'normalize', 'mute', 'trim', 'preserve_loop')):
            return False
    return True


def saved_original(mod, timeline, settings, options):
    """Find a verified Original Harmony instrument bank to seed a physical Encore build."""
    from .audio import uses_current_clock
    from .convert import Settings
    from .original_master import retime_original_seed
    from .z_cartridge import read_cartridge, verified_master_path

    folder = exports_directory()
    master = verified_master_path(mod)
    stem = ''.join(c if c.isalnum() or c in '-_' else '_' for c in mod.path.stem)
    paths = set(folder.glob(stem+'-Harmony*.bin'))
    if master.is_file():
        paths.add(master)
    prefix = stem.split('_')[0].lower()
    if len(prefix) > 2 and folder.is_dir():
        for directory in folder.iterdir():
            if directory.is_dir() and directory.name.lower().startswith(prefix):
                paths.update(directory.glob('*.bin'))
    candidates = []
    for path in paths:
        try:
            info = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
            if info.get('source_sha256') != master.stem or info.get('rom_bytes') != 32768:
                continue
            original = Settings(**info['settings'])
            if (original.cartridge_target == 'harmony' and _same_playback(info['settings'], settings)
                    and _same_instruments(info, options)):
                z = info.get('song_zimtohrli_dtw_distance')
                candidates.append((not uses_current_clock(info), 1 if z is None else z, path, original))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for legacy_clock, _, path, original in sorted(candidates, key=lambda item: item[:3]):
        try:
            seed = read_cartridge(path, mod, timeline, original)
            return retime_original_seed(seed, mod, timeline, original) if legacy_clock else seed
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    return None


def expand_seed(result, settings):
    """Keep every physical address and instruction of a verified tracker seed."""
    budget = rom_budget(settings)
    source = result.rom
    if (settings.cartridge_target != 'tracker' or len(source) > budget
            or hashlib.sha256(source[:2048]).hexdigest() != build_demo.DRIVER_HASH
            or result.report.get('rom_sha256') != hashlib.sha256(source).hexdigest()
            or result.report.get('rom_bytes') != len(source)):
        raise ValueError('A matching CDFJ+ tracker cartridge is required.')
    if not _same_playback(result.report['settings'], settings):
        raise ValueError('Tracker seed playback settings differ from the requested output.')
    image = source.ljust(budget, b'\0')
    report = dict(result.report, rom_sha256=hashlib.sha256(image).hexdigest(),
                  rom_bytes=budget, free_bytes=budget-result.report['used_bytes'],
                  settings=asdict(settings), tracker_seed_sha256=result.report['rom_sha256'])
    mark_tracker(report, settings)
    return replace(result, rom=image, report=report)
