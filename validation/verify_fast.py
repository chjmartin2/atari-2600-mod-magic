"""Verify an entire fast-mode ROM against the independent integer mixer.

Default: python validation/verify_fast.py
Quick excerpt: python validation/verify_fast.py --seconds 2
Faster full comparison: python validation/verify_fast.py --no-cycle-profile
Optional legacy comparison: python validation/verify_fast.py --mixer-rate 7867

Exports are saved only after every generated sample and the loop restart match.
Core-cycle figures are conservative instruction-cost estimates with zero-wait
memory; they exclude cartridge-driver, memory-bus and physical callback latency.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_demo import AUDIO as LEGACY_AUDIO, STATE as LEGACY_STATE, ARM_ORIGIN
from modmagic.audio import samples_per_frame
from modmagic.convert import Settings, SampleSettings, convert, render_result, save_result, write_wav
from modmagic.module import read_mod, sequence
from modmagic.mixer_fast import AUDIO, STATE
from modmagic.visualizer import RAM as SPECTRUM_BASE
from modmagic.kernel_fast import DISPLAY_START, DISPLAY_ROWS, callback_limits
from verify_demo import Arm


def opcode_core_cycles(opcode):
    """Conservative zero-wait core cost; branches taken, worst-case MUL."""
    if opcode & 0xff87 == 0x4700:
        return 3
    if opcode & 0xf800==0xf000: return 2
    if opcode & 0xf800==0xf800: return 3
    if opcode & 0xfe00 == 0xb400:  # PUSH
        return 1 + (opcode & 0x1ff).bit_count()
    if opcode & 0xfe00 == 0xbc00:  # POP
        return 2 + (opcode & 0x1ff).bit_count()
    if opcode & 0xf000 == 0xd000 or opcode & 0xf800 == 0xe000:
        return 3
    if opcode & 0xffc0 == 0x4340:  # MUL, conservative operand case
        return 4
    if opcode & 0xffc0 in (0x4080,0x40c0,0x4100):  # register-controlled shift
        return 2
    if opcode & 0xf800 in (0x4800, 0x6800, 0x7800, 0x8800) or opcode & 0xfe00 == 0x5600:
        return 3
    if opcode & 0xf800 in (0x6000, 0x7000, 0x8000):
        return 2
    return 1


# Precompute once: a full-song trace contains hundreds of millions of fetches.
CORE_CYCLES = tuple(opcode_core_cycles(opcode) for opcode in range(65536))


class TrackedArm(Arm):
    def __init__(self, rom, arm_bytes):
        super().__init__(rom)
        self.code_end = ARM_ORIGIN + arm_bytes
        self.collect = False
        self.lowest_write = 0x40002000
        self.highest_write = 0x40000000
        self.last_estimated_core_cycles = 0

    def read(self, address, count):
        value = super().read(address, count)
        if self.collect and count == 2 and ARM_ORIGIN <= address < self.code_end:
            self.last_estimated_core_cycles += CORE_CYCLES[value]
        return value

    def write(self, address, value, count):
        self.lowest_write = min(self.lowest_write, address)
        self.highest_write = max(self.highest_write, address + count)
        return super().write(address, value, count)

    def run(self):
        self.last_estimated_core_cycles = 0
        self.collect = True
        try:
            instructions = super().run()
        finally:
            self.collect = False
        return instructions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module', type=Path, default=ROOT / 'examples' / 'CHILDREN.MOD')
    parser.add_argument('--mixer-rate', type=int, choices=(7867, 15734), default=15734)
    parser.add_argument('--visual-fps', type=int, choices=(15, 30, 60), default=30)
    parser.add_argument('--start', type=float, default=0, help='Excerpt start time in seconds')
    parser.add_argument('--seconds', type=float, default=0, help='0 verifies the entire song')
    parser.add_argument('--no-spectrum', action='store_true')
    parser.add_argument('--display', choices=('full','simple','none'), default='full')
    parser.add_argument('--no-channel-scopes', action='store_true')
    parser.add_argument('--no-master-scope', action='store_true')
    parser.add_argument('--no-cycle-profile', action='store_true',
                        help='Use the plain ARM interpreter for faster complete audio comparison')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    started = time.monotonic()
    module = read_mod(args.module)
    timeline = sequence(module)
    settings = Settings(mixer_rate=args.mixer_rate, visual_fps=args.visual_fps,
                        spectrum=not args.no_spectrum,display_mode=args.display,
                        channel_scopes=not args.no_channel_scopes,master_scope=not args.no_master_scope,start=args.start,
                        end=args.start + args.seconds if args.seconds else 0)
    result = convert(module, timeline, settings, [SampleSettings() for _ in range(31)])
    reference = render_result(result)
    spf = samples_per_frame(settings)
    tail = reference[:spf*3] if result.report['playback_loop'] else np.zeros(spf*3,dtype=np.int16)
    expected = np.concatenate((reference, tail))
    address = AUDIO if args.mixer_rate == 15734 else LEGACY_AUDIO
    state = STATE if args.mixer_rate == 15734 else LEGACY_STATE
    print(f"{module.title}: {result.report['duration']:.2f}s at {result.report['output_rate']:.2f} Hz; "
          f"{result.report['used_bytes']:,}/32,768 bytes, {len(expected):,} samples including end behavior.", flush=True)
    profiling = not args.no_cycle_profile
    arm = TrackedArm(result.rom, result.report['arm_bytes']) if profiling else Arm(result.rom)
    initialization_instructions = arm.run()
    initialization_cycles = arm.last_estimated_core_cycles if profiling else None
    peak_instructions = peak_cycles = peak_spectrum_cycles = 0
    instruction_sum = core_cycle_sum = 0
    active = [0] * 4
    peak_by_position = [0] * spf
    next_progress = time.monotonic() + 30
    for index, value in enumerate(expected):
        before = arm.read(SPECTRUM_BASE, 4) if profiling and args.mixer_rate == 15734 else 0
        instructions = arm.run()
        instruction_sum += instructions
        peak_instructions = max(peak_instructions, instructions)
        if profiling:
            cycles = arm.last_estimated_core_cycles
            core_cycle_sum += cycles
            peak_cycles = max(peak_cycles, cycles)
            peak_by_position[index % spf] = max(peak_by_position[index % spf], cycles)
            if args.mixer_rate == 15734 and arm.read(SPECTRUM_BASE, 4) != before:
                peak_spectrum_cycles = max(peak_spectrum_cycles, cycles)
        actual = (arm.read(address, 1) - 8) * 3500
        if actual != int(value):
            raise AssertionError(f'ARM mismatch at output sample {index}: {actual} != {int(value)}')
        for channel in range(4):
            active[channel] += arm.read(state + 28 + 16 * channel, 4) != 0
        now = time.monotonic()
        if now >= next_progress:
            print(f'ARM verified {index + 1:,}/{len(expected):,} samples ({100 * (index + 1) / len(expected):.1f}%).', flush=True)
            next_progress = now + 30
    if len(result.rom) != 32768 or len(arm.ram) != 8192:
        raise AssertionError('Original-Harmony ROM/SRAM capacity exceeded')
    suffix = '16k' if args.mixer_rate == 15734 else '8k'
    if args.seconds or args.start:
        suffix += '-excerpt'
    if args.start:
        suffix += f'-from-{args.start:g}s'
    target = args.output or ROOT / 'exports' / f'{args.module.stem}-Harmony-{suffix}.bin'
    target.parent.mkdir(parents=True, exist_ok=True)
    save_result(result, target)
    write_wav(target.with_suffix('.wav'), reference, round(result.report['output_rate']))
    report = dict(module=str(args.module), source_start=args.start,
                  samples_checked=len(expected), duration=result.report['duration'],
                  output_rate=result.report['output_rate'], samples_per_frame=spf,
                  visual_fps=result.report['visual_fps'], requested_visual_fps=args.visual_fps,
                  spectrum=result.report['spectrum'],display_mode=result.report['display_mode'],
                  used_bytes=result.report['used_bytes'], free_bytes=result.report['free_bytes'],
                  event_bytes=result.report['event_bytes'], sample_bytes=result.report['sample_bytes'],
                  event_format=result.report['event_format'], active_samples_by_channel=active,
                  peak_thumb_instructions=peak_instructions,
                  average_thumb_instructions=instruction_sum / len(expected),
                  initialization_instructions=initialization_instructions,
                  initialization_estimated_core_cycles=initialization_cycles,
                  cycle_profiling=profiling,
                  peak_estimated_core_cycles=peak_cycles if profiling else None,
                  average_estimated_core_cycles=core_cycle_sum / len(expected) if profiling else None,
                  peak_estimated_core_cycles_with_spectrum_work=peak_spectrum_cycles if profiling else None,
                  peak_estimated_core_cycles_by_frame_sample=peak_by_position if profiling else None,
                  core_cycle_model=('Conservative zero-wait instruction model; branches charged taken, MUL=4. Excludes cartridge driver and bus waits.'
                                    if profiling else 'Not profiled; plain ARM interpreter with 8 KiB SRAM bounds checks.'),
                  ram_highest_written_address=hex(arm.highest_write - 1) if profiling else None,
                  divisors=[option.divide for option in result.sample_settings],
                  rom_sha256=hashlib.sha256(result.rom).hexdigest(),
                  elapsed_seconds=time.monotonic() - started,
                  physical_harmony_tested=False, callback_latency_measured=False)
    if profiling and args.mixer_rate == 15734:
        if args.display=='full': limits=callback_limits()
        else:
            from modmagic.kernel_audio import callback_limits as audio_limits
            limits=audio_limits(args.display=='simple')
        report['peak_estimated_core_cycles_by_visible_cpu_budget'] = {
            str(budget): max(peak_by_position[index]
                            for index in range(DISPLAY_START, DISPLAY_START + DISPLAY_ROWS)
                            if limits[index] == budget)
            for budget in sorted(set(limits[DISPLAY_START:DISPLAY_START + DISPLAY_ROWS]))}
    report_path = ROOT / 'validation' / f'{args.module.stem.lower()}-{suffix}-verification.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
    concise = {key: value for key, value in report.items() if key != 'peak_estimated_core_cycles_by_frame_sample'}
    print(json.dumps(concise, indent=2), flush=True)
    print(f'Saved verified export: {target}', flush=True)


if __name__ == '__main__':
    main()
