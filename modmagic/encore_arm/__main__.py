"""Export a Harmony Encore .CU player and its matched SD sample bank."""
import argparse
import json
from pathlib import Path
import sys
from . import DEFAULT_PLAYBACK_RATE, RATES
from .export import stage_player
from ..convert import Settings
from ..encode_workflow import EncodeWorkflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original four-channel MOD')
    source_group=parser.add_mutually_exclusive_group()
    source_group.add_argument('--master', type=Path, help='Reuse an existing legacy tracker master (.cdf and its adjacent JSON report)')
    source_group.add_argument('--source-only',action='store_true',help='Build from the MOD and skip saved cartridges')
    parser.add_argument('--optimize-samples',action='store_true',help='Fit all used samples before the cartridge search')
    parser.add_argument('--rate', choices=RATES, default=DEFAULT_PLAYBACK_RATE,
                        help='Audio samples per scanline (default: %(default)s)')
    parser.add_argument('--output', type=Path, required=True, help='Destination .CU file')
    parser.add_argument('--reference', choices=('openmpt48','native8'), default='openmpt48',
                        help='Source for audio comparison (default: 192 kHz OpenMPT render at 48 kHz)')
    parser.add_argument('--bank-name', help='Companion filename on the SD card, in uppercase 8.3 format')
    parser.add_argument('--hot-kib', type=int, default=32, help='Internal sample cache ceiling in KiB, reduced automatically to fit the player')
    parser.add_argument('--zig', type=Path, help='Path to the Zig executable used to cross-compile the LPC player')
    args = parser.parse_args()
    last = None
    def progress(fraction, message):
        nonlocal last
        if message != last:
            print(message, file=sys.stderr, flush=True)
            last = message
    controls=Settings(reference_mode=args.reference,trace_depth=3,filter=False,dual_volume=True)
    staged, details = stage_player(args.source, args.output, args.rate, master=args.master, controls=controls,
                                   workflow=EncodeWorkflow(args.optimize_samples,not args.source_only),
                                   bank_name=args.bank_name, hot_kib=args.hot_kib, zig=args.zig, progress=progress)
    try:
        staged.publish()
    finally:
        staged.close()
    print(json.dumps(details, indent=2))


if __name__ == '__main__':
    main()
