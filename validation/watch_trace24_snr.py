"""Show periodic SNR and sweep progress from a Trace24 search report."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from time import sleep, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modmagic.trace_codec import DEFAULT_SKIPS, POOL_SIZE


@dataclass(frozen=True)
class Snapshot:
    saved_at: float
    report: dict

    @classmethod
    def read(cls, path):
        with path.open(encoding='utf8') as source:
            saved_at = os.fstat(source.fileno()).st_mtime
            data = source.read()
        return cls(saved_at, json.loads(data))

    @property
    def cursor(self):
        return self.report['cursor']

    @property
    def sweep_id(self):
        return tuple(self.cursor[k] for k in ('cycle', 'stage', 'sweep'))

    @property
    def geometry(self):
        return ((1, 256), (POOL_SIZE, 256), (sum(map(len, DEFAULT_SKIPS)), POOL_SIZE),
                (self.report['audible_selector_blocks'], 1 << 24))[self.cursor['stage']]

    @property
    def swept(self):
        _, domain = self.geometry
        return self.cursor['coordinate'] * domain + self.cursor['offset']

    @property
    def tested(self):
        return sum(self.cursor['tested'])


def snr(value):
    return 'infinite dB' if value is None else f'{value:+.6f} dB'


def gain(score, base):
    if score is None and base is None:
        return '+0.000000 dB'
    if score is None:
        return '+infinite dB'
    if base is None:
        return '-infinite dB'
    return snr(score - base)


def elapsed(seconds):
    minutes = max(1, round(seconds / 60))
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    if days:
        return f'{days:,}d {hours}h'
    if hours:
        return f'{hours}h {minutes}m'
    return f'{minutes}m'


def summarize(snapshot, previous=None):
    cursor = snapshot.cursor
    report = snapshot.report
    coordinates, domain = snapshot.geometry
    total = coordinates * domain
    done = report['complete']
    status = 'Converged' if done else f'Stage {cursor["stage"]+1}/4, {report["phase"]}, sweep {cursor["sweep"]}'
    scanned = f'{100*snapshot.swept/total:.2f}%' if total else '100.00%'
    stamp = datetime.fromtimestamp(snapshot.saved_at).strftime('%Y-%m-%d %H:%M:%S')
    title = f'{stamp} | Cycle {cursor["cycle"]} | {status}'
    if not done:
        title += f' | {scanned} scanned'
    saved = report['best_snr_db']
    score = f'  Saved SNR {snr(saved)} ({gain(saved, report["initial_snr_db"])} from start)'
    if 'pending_best_snr_db' in report:
        pending = report['pending_best_snr_db']
        score += f' | Sweep best {snr(pending)} ({gain(pending, saved)} pending)'
    elif not done:
        score += ' | Pending improvement: none yet'
    detail = f'  {snapshot.tested:,} evaluated | {sum(cursor["accepted"]):,} accepted'
    if not done and coordinates:
        detail += f' | coordinate {cursor["coordinate"]+1:,}/{coordinates:,}'
    if previous is not None and not done:
        seconds = snapshot.saved_at - previous.saved_at
        tested = snapshot.tested - previous.tested
        if seconds > 0 and tested > 0:
            detail += f' | {tested/seconds:.1f} evaluations/s'
            swept = snapshot.swept - previous.swept
            if snapshot.sweep_id == previous.sweep_id and swept > 0:
                detail += f' | approx. {elapsed((total - snapshot.swept)*seconds/swept)} remaining in this sweep'
    return '\n'.join((title, score, detail))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--interval', type=float, default=60., help='Seconds between updates (default 60)')
    parser.add_argument('--once', action='store_true', help='Show the latest saved update and exit')
    args = parser.parse_args()
    if not 0 < args.interval < float('inf'):
        parser.error('Use a finite, positive update interval.')
    path = args.directory / 'report.json'
    try:
        previous = Snapshot.read(path)
    except FileNotFoundError:
        parser.error(f'No optimizer report at {path}.')
    low, high = previous.report['scoring_band_hz']
    print(f'Trace24 SNR | {low:,}-{high:,} Hz | {args.directory.name}')
    print(summarize(previous), flush=True)
    if args.once or previous.report['complete']:
        return

    stale_reported = False
    try:
        while True:
            sleep(args.interval)
            try:
                current = Snapshot.read(path)
            except FileNotFoundError:
                continue
            if current.saved_at != previous.saved_at or current.report != previous.report:
                print('\n' + summarize(current, previous), flush=True)
                if current.report['complete']:
                    return
                previous, stale_reported = current, False
            elif not stale_reported and time() - previous.saved_at >= max(90, 2*args.interval):
                print(f'\nNo new checkpoint for {elapsed(time() - previous.saved_at)}. '
                      'Waiting for the next saved update.', flush=True)
                stale_reported = True
    except KeyboardInterrupt:
        print('\nSNR view closed.', flush=True)


if __name__ == '__main__':
    main()
