"""Build a 32 KiB single-scope cartridge from a shared VQ16 optimizer run."""
import argparse
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modmagic.convert import render_result, save_result
from modmagic import led_filter, mixer_fast
from modmagic.arm_player import TABLE
from modmagic.kernel_audio import verify_timing
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import build
from validation.optimize_vq_codebooks import read_wav
from validation.verify_fast import TrackedArm


def verify(result, seconds):
    reference = render_result(result)
    arm = TrackedArm(result.rom, result.report['arm_bytes'])
    arm.ram[:] = b'\xA5' * len(arm.ram)
    arm.run()
    palette_address = result.report['shared_vq'].get('palette_ram_address', mixer_fast.PALETTE_RAM)
    palette = bytes(arm.ram[palette_address - 0x40000000:palette_address - 0x40000000 + 1024])
    assert palette == result.rom[0x1000:0x1400]
    address = result.report['audio_address']
    assert arm.read(address, 1) == 8
    count = min(len(reference), round(seconds * result.report['output_rate']))
    peak = 0
    for index in range(count):
        arm.run()
        actual = (arm.read(address, 1) - 8) * 3500
        assert actual == reference[index], (index, actual, reference[index])
        peak = max(peak, arm.last_estimated_core_cycles)
    assert palette == bytes(arm.ram[palette_address - 0x40000000:palette_address - 0x40000000 + 1024])
    return reference, dict(samples_checked=count, peak_zero_wait_arm_cycles=peak,
                           kernel=verify_timing(result.report['minimum_callback_budget_cpu_cycles'], simple=True))


def verify_events(result):
    """Exercise the event decoder at every song frame and across restart."""
    arm = TrackedArm(result.rom, result.report['arm_bytes'])
    arm.ram[:] = b'\xA5' * len(arm.ram)
    events = dict(result.events)
    switches = dict(result.report['filter_events'])
    state = mixer_fast.STATE
    filter_on = False
    voices = [None] * 4
    peak = 0
    for frame in range(result.frames + 2):
        if frame:
            arm.write(state, 261, 4)
            for ch in range(4):
                arm.write(state + 16 + 16 * ch, 0, 4)
        arm.run()
        if frame:
            peak = max(peak, arm.last_estimated_core_cycles)
        stopped = frame >= result.frames and not result.report['playback_loop']
        at = frame % result.frames
        changes = {} if stopped else events.get(at, {})
        filter_on = False if stopped else switches.get(at, filter_on)
        for ch, voice in changes.items():
            voices[ch] = voice
        for ch, (sid, gain, trigger, step, phase) in enumerate(voices):
            voice = state + 16 + ch * 16
            assert arm.read(voice + 4, 4) == step, (frame, ch, 'pitch')
            assert arm.read(voice + 8, 4) == (0 if stopped else gain), (frame, ch, 'gain')
            expected = struct.unpack_from('<4I', result.rom, TABLE + sid * 16)
            meta = tuple(arm.read(state + 128 + ch * 16 + 4 * word, 4) for word in range(4))
            assert meta == expected, (frame, ch, 'sample metadata')
            if ch in changes and trigger:
                assert arm.read(voice, 4) == phase, (frame, ch, 'retrigger offset')
        if result.report['led_filter']:
            assert arm.read(led_filter.RAM, 4) == int(filter_on), (frame, 'LED filter')
    return dict(event_frames_checked=result.frames + 2, peak_event_callback_zero_wait_arm_cycles=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mod', type=Path)
    parser.add_argument('training', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-seconds', type=float, default=2.)
    parser.add_argument('--graphics-reserve', type=int, default=0, help='Keep this many bytes for graphics growth')
    parser.add_argument('--event-history', type=int, choices=(128, 256), default=128,
                        help='LZ history per channel, in bytes')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.bin' or not np.isfinite(args.verify_seconds) or args.verify_seconds <= 0:
        parser.error('Supply a .bin path and a positive verification duration.')
    if args.output.exists() or args.output.with_suffix('.json').exists():
        parser.error('Choose a new output path for the ROM and its report.')
    mod = read_mod(args.mod)
    result = build(mod, sequence(mod), args.training, graphics_reserve=args.graphics_reserve,
                   event_history=args.event_history)
    reference, checks = verify(result, args.verify_seconds)
    wav = args.training / '02-optimized-full.wav'
    np.testing.assert_array_equal(reference, read_wav(wav, round(result.report['output_rate'])))
    checks.update(verify_events(result))
    result.report['verification'] = dict(checks, optimizer_wav_identical=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_result(result, args.output)
    free = result.report['shared_vq']['free_after_reserve_bytes']
    print(f'{args.output}: {free:,} bytes free after graphics reserve, '
          f'{result.report["shared_vq"]["dictionary_count"]} dictionaries, '
          f'{checks["samples_checked"]:,} emitted Thumb samples checked.')


if __name__ == '__main__':
    main()
