"""Preview and time a flash-only original Harmony cartridge with the RIOT-aware Stella core."""
import argparse
from collections import Counter
from contextlib import contextmanager
import ctypes as c
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from .progress import report
from .stella_sdl import SDLPlayer


LIBRARY = Path(__file__).resolve().parents[1] / 'native/stella_overlap/stella_overlap.dll'
DISPATCH_TICKS = 200
PTR, UINT, SIZE = c.c_void_p, c.c_uint, c.c_size_t


class Variable(c.Structure):
    _fields_ = [('key', c.c_char_p), ('value', c.c_char_p)]


class Game(c.Structure):
    _fields_ = [('path', c.c_char_p), ('data', PTR), ('size', SIZE), ('meta', c.c_char_p)]


@contextmanager
def _instance():
    # The instrumented libretro core keeps counters at DLL scope. Loading a
    # private copy isolates successive conversions and concurrent previews.
    if sys.platform != 'win32' or c.sizeof(PTR) != 8:
        raise RuntimeError('The bundled Stella timing core requires 64-bit Windows.')
    from _ctypes import FreeLibrary
    with tempfile.TemporaryDirectory(prefix='modmagic-core-') as directory:
        path = Path(directory) / LIBRARY.name
        shutil.copyfile(LIBRARY, path)
        dll = c.CDLL(str(path))
        try:
            yield dll, Path(directory)
        finally:
            FreeLibrary(dll._handle)


@contextmanager
def _console(rom, video=None, batch=None, *, image=None, bank=None, disk=None):
    rom = Path(rom)
    options = {b'stella_console': b'ntsc', b'stella_stereo': b'off',
               b'stella_filter': b'disabled', b'stella_phosphor': b'off'}
    def environment(cmd, value):
        if cmd == 15:
            var = c.cast(value, c.POINTER(Variable))
            if var.contents.key not in options:
                return False
            var.contents.value = options[var.contents.key]
            return True
        if cmd == 17:
            c.cast(value, c.POINTER(c.c_bool))[0] = False
            return True
        if cmd == 10:
            return c.cast(value, c.POINTER(UINT))[0] == 1
        return cmd in (8, 11, 16, 18, 32, 35, 37)

    def audio_batch(samples, count):
        if batch and count:
            batch(samples, count)
        return count

    def audio_sample(left, right):
        pair = (c.c_int16 * 2)(left, right)
        audio_batch(c.byref(pair), 1)

    with _instance() as (core, directory):
        def api(name, result, *arguments):
            fn = getattr(core, name)
            fn.argtypes, fn.restype = arguments, result
            return fn

        media = str(Path(bank).resolve()).encode() if bank else b''
        card = str(Path(disk).resolve()).encode() if disk else b''
        if not api('encore_media', c.c_bool, c.c_char_p, c.c_char_p, UINT)(media,card,int(bool(bank))+2*int(bool(disk))):
            raise RuntimeError('Stella could not initialize the cartridge and its sample bank.')
        api('encore_overlap_enable', None, UINT)(DISPATCH_TICKS)
        errors, callbacks = [], []
        def register(name, result, argtypes, handler):
            signature = c.CFUNCTYPE(result, *argtypes)
            def guarded(*args):
                try:
                    return handler(*args)
                except Exception as exc:
                    errors.append(exc)
                    return 0 if result is not None else None
            callback = signature(guarded)
            callbacks.append(callback)
            api('retro_set_' + name, None, signature)(callback)

        register('environment', c.c_bool, (UINT, PTR), environment)
        register('video_refresh', None, (PTR, UINT, UINT, SIZE), video or (lambda *_: None))
        register('audio_sample', None, (c.c_int16, c.c_int16), audio_sample)
        register('audio_sample_batch', SIZE, (PTR, SIZE), audio_batch)
        register('input_poll', None, (), lambda: None)
        register('input_state', c.c_int16, (UINT, UINT, UINT, UINT), lambda *_: 0)
        data = c.create_string_buffer(rom.read_bytes() if image is None else image)
        # Stella 7's libretro FSNode reports every path as existing. Give its
        # per-ROM property loader an empty valid profile beside the private
        # in-memory game, isolated from user settings and capture files.
        private_name = directory / ('song' + rom.suffix)
        private_name.with_suffix('.pro').write_bytes(b'\n')
        game = Game(str(private_name).encode(), c.cast(data, PTR), len(data)-1, None)
        api('retro_init', None)()
        loaded = False
        try:
            loaded = api('retro_load_game', c.c_bool, c.POINTER(Game))(c.byref(game))
            if not loaded:
                raise RuntimeError(f'Stella could not start {rom.name}.')
            yield api, errors
        finally:
            if loaded:
                api('retro_unload_game', None)()
            api('retro_deinit', None)()


def run(rom, *, frame_limit=None, hidden=False, bank=None):
    rom = Path(rom)
    rate = round(315_000_000 / 88 / 114)
    system = 'Harmony Encore' if bank else 'Original Harmony'
    player = SDLPlayer(f'{rom.stem} · {system} · Stella · Space to pause, Esc to close',
                       rate, hidden=hidden)
    try:
        with _console(rom, player.video, player.audio,bank=bank) as (api, errors):
            frame = api('retro_run', None)
            paused = False
            played_frames = 0
            while frame_limit is None or played_frames < frame_limit:
                event = player.events()
                if event == 'quit':
                    break
                if event == 'pause':
                    paused = not paused
                    player.pause(paused)
                if paused:
                    time.sleep(0.015)
                elif player.queued_frames < rate // 15:
                    frame()
                    played_frames += 1
                    if errors:
                        raise errors[0]
                else:
                    time.sleep(0.003)
    finally:
        player.close()


def timing_core_identity():
    """Identify the emulator, counter map and verification code used by a timing receipt."""
    here = Path(__file__).parent
    digest = hashlib.sha256()
    for path in (LIBRARY, Path(__file__), here/'original_2x_transport.py', here/'stella_play.py',
                 here/'encore_arm/firmware/original32-runtime.json'):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def passes_timing(info, tracker_frames):
    song_levels = tracker_frames * 524
    target = song_levels + 64 * 524
    return (info['song_levels'] == song_levels and info['post_song_levels'] == 64 * 524
            and info['examined_levels'] == target and info['played_levels'] >= target
            and info['producer_underruns'] == info['early_bus_accesses'] == 0 and info['arm_calls'] > 0
            and info['dispatch_arm_ticks'] == DISPATCH_TICKS
            and info['external_stage_bytes'] == info['external_sd_commands'] == 0
            and info['register_writes'] == [target, target] and info['out_of_order'] == 0
            and info['audv0_color_clocks'] == info['audv1_color_clocks'] == {'114': target-1}
            and info['register_skew_color_clocks'] == {'9': target}
            and {str(k) for k in info['field_scanlines']} == {'262'}
            and all(v > 0 for v in info['field_scanlines'].values()))


class _RasterTimingRequired(Exception):
    """The running cartridge used a TIA feature that can feed back into execution."""


def verify(rom, tracker_frames, *, progress=None):
    """Time one complete song and the first 64 tracker frames after its end."""
    try:
        return _verify_pass(rom, tracker_frames, progress=progress, headless=True)
    except _RasterTimingRequired:
        report(progress, 0, 'Rechecking timing from power-on with full TIA emulation')
        return _verify_pass(rom, tracker_frames, progress=progress, headless=False)


def _verify_pass(rom, tracker_frames, *, progress, headless):
    from .original_2x_transport import _template, slice_ticks, runtime_variant
    from .stella_play import original_2x_file

    rom = Path(rom)
    if not original_2x_file(rom) or not isinstance(tracker_frames, int) or tracker_frames < 1:
        raise ValueError('Choose an original Harmony 2× cartridge and a positive tracker frame count.')
    image = rom.read_bytes()
    arm_allowance = slice_ticks(image)
    song_levels = tracker_frames * 524
    # Include the loop/restart path (or the silent tail of a stopped song).
    target = song_levels + 64 * 524
    if target >= 2**32:
        raise ValueError('Song duration exceeds the 32-bit playback counter.')
    symbols = _template(runtime_variant(image))[2]
    with _console(rom,image=image) as (api, errors):
        address = api('encore_arm_ram', PTR)()
        if not address:
            raise RuntimeError('Stella did not expose the cartridge RAM.')
        def counter(name):
            return c.c_uint32.from_address(address + symbols[name] - 0x40000000)
        played, ticks, underflows = (counter(n) for n in ('played','ticks','underflows'))
        run_frame = api('retro_run', None)
        request_headless = api('encore_headless_timing', None) if headless else None
        needs_raster = api('encore_timing_dependency', c.c_bool)
        api('encore_wire_song', None, UINT, UINT)(symbols['played']-0x40000000, target)
        field_lengths = Counter()
        previous = None
        for field in range(tracker_frames + 64 + 120):
            if request_headless and previous is not None:
                request_headless()
                request_headless = None
            run_frame()
            if needs_raster():
                raise _RasterTimingRequired
            if errors:
                raise errors[0]
            if played.value:
                if previous is not None:
                    field_lengths[ticks.value-previous] += 1
                previous = ticks.value
            if field % 64 == 0:
                report(progress, min(0.999,played.value/target),
                       f'Checking original Harmony register timing · {played.value/target:.0%}')
            if played.value >= target + 8:
                break
        sample = api('encore_wire_song_stat', c.c_uint64, UINT, UINT)
        def histogram(which):
            return {str(i): count for i in range(1024) if (count := sample(which,i))}
        overlap = api('encore_overlap_stat', c.c_int64, c.c_int, c.c_int)
        stat = api('encore_stat',c.c_uint64,c.c_int,c.c_int)
        info = dict(image_sha256=hashlib.sha256(image).hexdigest(),
                    image_bytes=len(image), image_extension=rom.suffix.lower(), song_levels=song_levels,
                    arm_slice_ticks=arm_allowance,
                    external_stage_bytes=stat(0,2), external_sd_commands=sum(stat(1,i) for i in range(64)),
                    post_song_levels=target-song_levels, examined_levels=target,
                    played_levels=played.value, producer_underruns=underflows.value,
                    early_bus_accesses=overlap(1,0), min_guarded_6507_cycles=overlap(3,0),
                    shortest_window_6507_cycles=overlap(9,0), arm_calls=overlap(0,0),
                    dispatch_arm_ticks=DISPATCH_TICKS, register_writes=[sample(3,0),sample(3,1)],
                    out_of_order=sample(4,0), audv0_color_clocks=histogram(0),
                    audv1_color_clocks=histogram(1), register_skew_color_clocks=histogram(2),
                    field_scanlines=dict(sorted(field_lengths.items())))
        info['passed'] = passes_timing(info, tracker_frames)
        info['early_cartridge_accesses'] = info['early_bus_accesses']
        report(progress, 1, 'Original Harmony timing check complete')
        return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rom', type=Path)
    parser.add_argument('--bank',type=Path,help='Mount the matched Encore sample bank.')
    parser.add_argument('--verify-frames', type=int, help='Run a headless timing audit for this song duration.')
    args = parser.parse_args()
    try:
        if args.verify_frames:
            proof = verify(args.rom, args.verify_frames)
            print(json.dumps(proof,indent=2))
            sys.exit(0 if proof['passed'] else 1)
        run(args.rom,bank=args.bank)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
