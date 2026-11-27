"""Run four ordered, resumable Trace24 searches using full-song dithered band SNR."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec
from modmagic.audio import sample_rate
from modmagic.convert import Prepared, SampleSettings, prepare
from modmagic.module import read_mod, sequence
from modmagic.presets import single_scope
from modmagic.shared_vq import compile_shared_events
from validation.compare_trace_transform_menus import ADDRESS_MASK, CURRENT_TO_ALL, FLAT_MODES
from validation.optimize_trace_dither_snr import (
    HALF_STRIDE_MENU, HIGH, HOP, IntegerMix, LOW, Trial, WINDOW, band_bins, cpu_band_energy,
)
from validation.watch_trace24_snr import Snapshot, summarize


PHASES = ('first waveform byte', 'all waveform bytes', 'trained skips', 'selectors')
ALL_PHASES = (1 << len(PHASES)) - 1


@dataclass(frozen=True)
class SearchSpace:
    """Coordinates and their ordered domains. Selectors use the real ROM IDs."""

    first_byte: int
    active_rows: tuple
    mode_map: tuple
    byte_values: range = range(-128, 128)
    skip_values: range = range(codec.POOL_SIZE)
    selector_values: range = range(1 << 24)

    def coordinates(self, state, stage):
        if stage == 0:
            return (self.first_byte,)
        if stage == 1:
            return range(len(state.pool))
        if stage == 2:
            return range(state.skips.size)
        return self.active_rows

    def domain(self, stage):
        if stage < 2:
            return self.byte_values
        return self.skip_values if stage == 2 else self.selector_values

    def value_at(self, stage, offset):
        value = self.domain(stage)[offset]
        if stage == 3:
            return (value & ADDRESS_MASK) | (self.mode_map[value >> 20] << 20)
        return value


@dataclass
class Cursor:
    cycle: int = 1
    stage: int = 0
    sweep: int = 1
    coordinate: int = 0
    offset: int = 0
    improved_in_sweep: bool = False
    certified: int = 0
    best_edit: tuple | None = None
    best_error: float | None = None
    tested: list = field(default_factory=lambda: [0] * len(PHASES))
    accepted: list = field(default_factory=lambda: [0] * len(PHASES))

    @property
    def done(self):
        return self.certified == ALL_PHASES


def modify(state, stage, coordinate, value):
    if stage < 2:
        pool = state.pool.copy()
        pool[coordinate] = value
        return replace(state, pool=pool)
    if stage == 2:
        skips = state.skips.copy()
        skips.flat[coordinate] = value
        return replace(state, skips=skips)
    codes = state.codes.copy()
    codes[coordinate] = value
    return replace(state, codes=codes)


class ExhaustiveSearch:
    def __init__(self, state, error, cursor, space):
        self.state, self.error, self.cursor, self.space = state, error, cursor, space

    def _next_batch(self, coordinate, limit):
        state, position = self.state, self.cursor
        stage = position.stage
        if stage < 2:
            excluded = {int(state.pool[coordinate])}
        elif stage == 2:
            excluded = set(state.skips[coordinate//state.skips.shape[1]].tolist())
        else:
            excluded = {int(state.codes[coordinate])}
        offset = position.offset
        values = []
        while offset < len(self.space.domain(stage)) and len(values) < limit:
            value = self.space.value_at(stage, offset)
            offset += 1
            if value not in excluded:
                values.append(value)
        return values, offset

    def _accept(self):
        position = self.cursor
        if position.best_edit is None:
            return
        self.state = modify(self.state, position.stage, *position.best_edit)
        self.error = position.best_error
        position.accepted[position.stage] += 1
        position.certified = 0
        position.improved_in_sweep = True
        position.best_edit = position.best_error = None

    def _finish_coordinate(self, size):
        position = self.cursor
        stage = position.stage
        # Sweep two compares every byte against one frozen incumbent.
        # The other sweeps take the best value as each coordinate finishes.
        if stage != 1 or position.coordinate + 1 == size:
            self._accept()
        position.coordinate += 1
        position.offset = 0
        if position.coordinate < size:
            return
        position.coordinate = 0
        if position.improved_in_sweep:
            position.improved_in_sweep = False
            position.sweep += 1
            return
        position.certified |= 1 << stage
        if stage == 1:
            position.certified |= 1   # all bytes also certifies the first byte
        position.sweep = 1
        if not position.done:
            while True:
                position.stage = (position.stage + 1) % len(PHASES)
                if position.stage == 0:
                    position.cycle += 1
                if not (position.certified & (1 << position.stage)):
                    break

    def run(self, evaluate, on_batch, *, batch_size=1, max_candidates=None):
        """Keep the best strict improvement, using first-in-domain ties."""
        position = self.cursor
        remaining = max_candidates
        while not position.done and (remaining is None or remaining > 0):
            coordinates = self.space.coordinates(self.state, position.stage)
            if not coordinates:
                self._finish_coordinate(0)
                on_batch(self)
                continue
            coordinate = coordinates[position.coordinate]
            limit = batch_size if remaining is None else min(remaining, batch_size)
            values, stop = self._next_batch(coordinate, limit)
            if values:
                trials = [modify(self.state, position.stage, coordinate, value) for value in values]
                errors = list(evaluate(trials))
                if len(errors) != len(values) or any(not math.isfinite(e) or e < 0 for e in errors):
                    raise ValueError('Expected one finite, nonnegative error for each proposed edit.')
                for value, error in zip(values, errors, strict=True):
                    best_error = self.error if position.best_error is None else position.best_error
                    if error < best_error:
                        position.best_edit = (coordinate, value)
                        position.best_error = float(error)
                position.tested[position.stage] += len(values)
                if remaining is not None:
                    remaining -= len(values)
            position.offset = stop
            if stop == len(self.space.domain(position.stage)):
                self._finish_coordinate(len(coordinates))
            on_batch(self)


def initial_trial(seed, row_count, mode_map, book=None, half_stride=False):
    rng = np.random.default_rng(seed)
    if book is None:
        pool = rng.integers(-128, 128, codec.POOL_SIZE, dtype=np.int16)
        skips = np.stack([rng.choice(codec.POOL_SIZE, size=8, replace=False) for _ in range(3)])
    else:
        table = codec.HALF_STRIDE_TRANSFORMS if half_stride else codec.TRANSFORMS
        if len(book) != codec.TRANSFORM_HEADER:
            raise ValueError('A seed book must contain 2,160 Trace24 bytes.')
        pool = np.frombuffer(book, np.int8, count=codec.POOL_SIZE).astype(np.int16)
        skips = np.frombuffer(book, '<u2', count=24, offset=codec.POOL_SIZE).reshape(3, 8).copy()
        if np.any(skips >= codec.POOL_SIZE) or codec.make_book(pool.astype(np.int8).tobytes(), skips, table) != book:
            raise ValueError('The seed book does not match the selected Trace24 layout.')
    selectors = rng.integers(1 << 24, size=row_count, dtype=np.int32)
    codes = (selectors & ADDRESS_MASK) | (np.asarray(mode_map, np.int32)[selectors >> 20] << 20)
    return Trial(pool, skips, codes)


class SongObjective:
    def __init__(self, mixer, rate):
        self.mixer = mixer
        self.window = np.sin(np.pi * (np.arange(WINDOW, dtype=np.float64) + .5) / WINDOW)
        self.bins = band_bins(rate)
        self.signal = cpu_band_energy(mixer.reference, self.window, *self.bins)
        if not self.signal:
            raise ValueError('The source mix has no reference energy from 80 Hz to 5 kHz.')

    def error(self, state):
        output = np.empty(self.mixer.count, np.int16)
        self.mixer.candidate(state, output)
        return cpu_band_energy(16*output-self.mixer.reference, self.window, *self.bins)

    def snr(self, error):
        return 10*math.log10(self.signal/error) if error else None


def prepare_song(mod):
    timeline = sequence(mod)
    settings = replace(single_scope(), auto_fit=False, scope_window_ms=10, output_dither=True)
    used = sorted({voice.sample for _, voices in timeline.ticks for voice in voices
                   if voice.sample and len(mod.samples[voice.sample-1].pcm)})
    if not used:
        raise ValueError('The song does not use any sampled instruments.')
    options = [SampleSettings(bits=8) for _ in mod.samples]
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    native = [blank] + [prepare(sample, option, settings.filter) if sid in used else blank
                        for sid, (sample, option) in enumerate(zip(mod.samples, options, strict=True), 1)]
    compiled = compile_shared_events(timeline, native, settings, 256)
    return timeline, settings, options, used, native, compiled


def make_mixer(mod, library):
    timeline, settings, _, used, native, compiled = prepare_song(mod)
    _, events, frames, _, _ = compiled
    switches = led_filter.schedule(timeline, settings, frames)
    return settings, IntegerMix(library, native, used, settings, events, frames, switches)


def replace_saved_file(temp, path):
    # A Windows reader can briefly prevent replacing the destination.
    deadline = monotonic() + 2
    while True:
        try:
            temp.replace(path)
            return
        except PermissionError:
            if os.name != 'nt' or monotonic() >= deadline:
                raise
            sleep(.05)


def write_checkpoint(path, search, config, initial_error):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez(stream, pool=search.state.pool, skips=search.state.skips, codes=search.state.codes,
                 error=search.error, initial_error=initial_error,
                 config=json.dumps(config, sort_keys=True), cursor=json.dumps(asdict(search.cursor)))
    replace_saved_file(temp, path)


def read_checkpoint(path, config, space):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved['config'])) != config:
            raise ValueError('The checkpoint belongs to a different song, seed, layout, or objective.')
        state = Trial(saved['pool'], saved['skips'], saved['codes'])
        cursor = Cursor(**json.loads(str(saved['cursor'])))
        return ExhaustiveSearch(state, float(saved['error']), cursor, space), float(saved['initial_error'])


@contextmanager
def lock_directory(output):
    """An exclusive OS lock releases automatically if the search is interrupted."""
    with (output/'search.lock').open('a+b') as stream:
        try:
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f'A search already holds the lock for {output}.') from exc
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mod', type=Path, default=ROOT/'examples/Rhythm_is_a_dancer.mod')
    parser.add_argument('--renderer', type=Path, default=ROOT/'Rhythm-Trace24-Dither-SNR/trace_dither_render.dll')
    parser.add_argument('--seed', type=int, default=2600)
    parser.add_argument('--seed-book', type=Path, help='Start from a supplied 2,160-byte Trace24 book')
    parser.add_argument('--menu', choices=('current', 'half-stride'), default='current')
    parser.add_argument('--first-byte', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-candidates', type=int, help='Pause after this many scored candidates in this run')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.seed < 0 or not 0 <= args.first_byte < codec.POOL_SIZE or args.workers < 1:
        parser.error('Use a nonnegative seed, a first byte in 0–2047, and a positive worker count.')
    if args.max_candidates is not None and args.max_candidates < 1:
        parser.error('The candidate budget must be positive.')
    if not args.renderer.is_file():
        parser.error('Supply the compiled trace_dither_render.dll with --renderer.')
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output/'checkpoint.npz'
    with lock_directory(args.output):
        if checkpoint.is_file() != args.resume:
            parser.error('Choose a fresh output directory or use --resume with an existing checkpoint.')
        run(args, checkpoint)


def run(args, checkpoint):
    half_stride = args.menu == 'half-stride'
    mode_map = FLAT_MODES + HALF_STRIDE_MENU if half_stride else tuple(map(int, CURRENT_TO_ALL))
    transform_menu = [codec.EXTENDED_NAMES[code-8] for code in mode_map[12:]]
    mod = read_mod(args.mod)
    settings, mixer = make_mixer(mod, args.renderer)
    objective = SongObjective(mixer, sample_rate(settings))
    rows = int(mixer.spans[-1])
    active = mixer.active_rows(rows)
    space = SearchSpace(args.first_byte, tuple(map(int, np.flatnonzero(active))), mode_map)
    seed_book = args.seed_book.read_bytes() if args.seed_book else None
    config = dict(version=1, source_sha256=hashlib.sha256(args.mod.read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(mixer.reference).hexdigest(),
                  renderer_sha256=hashlib.sha256(args.renderer.read_bytes()).hexdigest(),
                  settings=asdict(settings), seed=args.seed, menu=args.menu,
                  seed_book_sha256=hashlib.sha256(seed_book).hexdigest() if seed_book else None,
                  first_byte=args.first_byte, rows=rows,
                  active_rows_sha256=hashlib.sha256(np.asarray(space.active_rows, dtype='<i4')).hexdigest(),
                  scoring_band_hz=[LOW, HIGH], fft_length=WINDOW, hop=HOP)
    if args.resume:
        search, initial_error = read_checkpoint(checkpoint, config, space)
        measured = objective.error(search.state)
        if measured != search.error:
            raise ValueError('The resumed incumbent score differs from its recorded value.')
    else:
        state = initial_trial(args.seed, rows, mode_map, seed_book, half_stride)
        initial_error = objective.error(state)
        search = ExhaustiveSearch(state, initial_error, Cursor(), space)

    previous_snapshot = None

    def save(current):
        nonlocal previous_snapshot
        write_checkpoint(checkpoint, current, config, initial_error)
        cursor = current.cursor
        report = dict(**config, transform_menu=transform_menu, phase=PHASES[cursor.stage],
                      complete=cursor.done, cursor=asdict(cursor), song_samples=mixer.count,
                      audible_selector_blocks=len(space.active_rows),
                      initial_snr_db=objective.snr(initial_error), best_snr_db=objective.snr(current.error),
                      tested_by_phase=dict(zip(PHASES, cursor.tested)),
                      accepted_by_phase=dict(zip(PHASES, cursor.accepted)),
                      certified=[name for i, name in enumerate(PHASES) if cursor.certified & (1 << i)])
        if cursor.best_error is not None:
            report['pending_best_snr_db'] = objective.snr(cursor.best_error)
        path = checkpoint.with_name('report.json')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
        replace_saved_file(temp, path)
        snapshot = Snapshot(path.stat().st_mtime, report)
        print(summarize(snapshot, previous_snapshot), flush=True)
        previous_snapshot = snapshot

    saved_at = monotonic()
    previous = None

    def progress(current):
        nonlocal saved_at, previous
        cursor = current.cursor
        marker = (cursor.cycle, cursor.stage, cursor.sweep, tuple(cursor.accepted), cursor.done)
        now = monotonic()
        if marker != previous or now - saved_at >= 30:
            save(current)
            previous, saved_at = marker, now

    progress(search)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            search.run(lambda trials: workers.map(objective.error, trials), progress,
                       batch_size=args.workers, max_candidates=args.max_candidates)
    except KeyboardInterrupt:
        print(f'Interrupted. Use --resume in {args.output} to continue from the last saved checkpoint.', flush=True)
        return
    save(search)
    print('Converged on all four single-edit searches.' if search.cursor.done
          else f'Paused. Resume with --resume in {args.output}.', flush=True)


if __name__ == '__main__':
    main()
