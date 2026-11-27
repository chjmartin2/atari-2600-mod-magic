"""Optimize Trace24 selectors and book bytes using the dithered song's band SNR."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec
from modmagic.audio import sample_rate, samples_per_frame
from modmagic.convert import Prepared, Result, SampleSettings, Settings, prepare, render_result
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import compile_shared_events
from validation.compare_trace_initializations import unpack_book
from validation.compare_trace_transform_menus import (
    ADDRESS_MASK, ALL_MODES, CURRENT, FLAT_MODES, remap_current,
)
from validation.optimize_vq_codebooks import read_wav
from validation.trace_exhaustive import Cuda, playback_reads
from validation.train_trace_book import NVRTC


WINDOW = 4096
HOP = WINDOW // 2
LOW, HIGH = 80, 5000
HALF_STRIDE_MENU = (8, 9, 11, codec.HALF_MODE)
BATCH = 8


@dataclass(frozen=True)
class Trial:
    pool: np.ndarray
    skips: np.ndarray
    codes: np.ndarray


def band_bins(rate):
    frequencies = np.fft.rfftfreq(WINDOW, 1/rate)
    return int(np.searchsorted(frequencies, LOW)), int(np.searchsorted(frequencies, HIGH, side='right') - 1)


def cpu_band_energy(values, window, low, high):
    frames = (len(values) + HOP - 1)//HOP + 1
    padded = np.pad(values, (HOP, frames*HOP - len(values)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    energy = 0.
    for chunk in np.array_split(windows, min(32, frames)):
        bins = np.fft.rfft(chunk * window, axis=1)[:, low:high+1]
        energy += float(np.sum(bins.real**2 + bins.imag**2))
    return energy


def load_inputs():
    saved = ROOT / 'Rhythm-Trace24-Long-Training'
    book_path = saved / 'random-pool-trained-skips-best-book.dat'
    pool, skips = unpack_book(book_path)
    codes = np.load(saved / 'random-pool-trained-skips-best-selectors.npy', allow_pickle=False)
    setup = json.loads((ROOT / 'Rhythm-Auto-Codebook-Comparison/report.json').read_text())
    mod = read_mod(ROOT / 'examples/Rhythm_is_a_dancer.mod')
    if hashlib.sha256(mod.path.read_bytes()).hexdigest() != setup['source_sha256']:
        raise ValueError('The comparison settings belong to a different source.')
    timeline = sequence(mod)
    settings = replace(Settings(**setup['settings']), output_dither=True)
    options = [replace(SampleSettings(**o), codec='pcm', bits=8, divide=1, tail_limit=0, vq_usage=False)
               for o in setup['sample_settings']]
    used = setup['used_instruments']
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    native = [blank] + [prepare(s, o, settings.filter) if sid in used else blank
                        for sid, (s, o) in enumerate(zip(mod.samples, options, strict=True), 1)]
    compiled = compile_shared_events(timeline, native, settings, 256)
    return mod, timeline, settings, options, used, native, compiled, Trial(pool, skips, remap_current(codes)), book_path


class IntegerMix:
    def __init__(self, library, native, used, settings, events, frames, switches):
        self.native, self.used = native, used
        points_per_frame = samples_per_frame(settings)
        _, self.points, self.gains = playback_reads(native, events, points_per_frame, frames)
        self.count = len(self.points)
        self.spans = np.cumsum([0] + [(len(native[sid].pcm) + codec.BLOCK - 1)//codec.BLOCK for sid in used])
        self.filter_on = np.zeros(self.count, np.uint8)
        self.filter_end = 0
        self.filter_start = self.count
        spans = list(switches.items()) + [(frames, False)]
        for (start, enabled), (stop, _) in zip(spans, spans[1:]):
            if enabled:
                self.filter_start = min(self.filter_start, start * points_per_frame)
                self.filter_end = stop * points_per_frame
                self.filter_on[start * points_per_frame:self.filter_end] = 1
        self.coeff = led_filter.coefficients(settings.mixer_rate)
        self.dll = c.CDLL(str(library.resolve()))
        self.render = self.dll.render_trace_dither
        self.render.argtypes = [c.c_void_p] * 4 + [c.c_int] * 5 + [c.c_void_p, c.c_int]
        self.render.restype = None
        self.reference = np.empty(self.count, np.int16)
        self.write(self.reference, np.concatenate([p.pcm for p in native]), True)

    def write(self, out, samples, reference=False):
        # A candidate may request a prefix. Starting at sample zero keeps the
        # exact carry and filter history through the last requested sample.
        count = len(out)
        if not 0 <= count <= self.count:
            raise ValueError('The output buffer exceeds the song length.')
        filter_end = min(count, self.filter_end) if count > self.filter_start else 0
        self.render(self.points.ctypes.data, self.gains.ctypes.data, samples.ctypes.data,
                    self.filter_on.ctypes.data, count, filter_end, *self.coeff,
                    out.ctypes.data, reference)

    def samples(self, state):
        blocks = codec.decode_blocks(state.pool, state.skips, state.codes, ALL_MODES, extended=True).astype(np.int16)
        samples = [p.pcm for p in self.native]
        for i, sid in enumerate(self.used):
            samples[sid] = blocks[self.spans[i]:self.spans[i+1]].ravel()[:len(samples[sid])]
        return samples

    def candidate(self, state, out):
        self.write(out, np.concatenate(self.samples(state)))

    def active_rows(self, rows):
        # A row whose source points are never read at audible volume cannot
        # change the objective. Counts are used solely to schedule sweeps.
        offsets = np.cumsum([0] + [len(p.pcm) for p in self.native])
        reads = np.zeros(offsets[-1], dtype=np.float64)
        for channel in range(4):
            positions = self.points[:, channel]
            reads += np.bincount(positions, self.gains[:, channel] != 0, minlength=len(reads))
        result = np.zeros(rows, np.float64)
        for i, sid in enumerate(self.used):
            values = reads[offsets[sid]:offsets[sid+1]]
            splits = np.arange(self.spans[i+1]-self.spans[i]) * codec.BLOCK
            result[self.spans[i]:self.spans[i+1]] = np.add.reduceat(values, splits)
        return result


class BandSNR(Cuda):
    def __init__(self, library, reference, rate):
        super().__init__(library, source_path=Path(__file__).with_name('trace_dither_score.cu'), entry='band_energy')
        self.reference = reference
        self.count = len(reference)
        self.frames = (self.count + HOP - 1)//HOP + 1
        self.window = np.sin(np.pi * (np.arange(WINDOW) + 0.5) / WINDOW).astype(np.float32)
        angle = -2 * np.pi * np.arange(HOP) / WINDOW
        self.roots = np.stack((np.cos(angle), np.sin(angle)), axis=1).astype(np.float32)
        self.low, self.high = band_bins(rate)
        self.output = np.empty((BATCH, self.frames), np.float64)
        self.batch = np.empty((BATCH, self.count), np.int16)

    def score(self, buffers, size, reference_only=False):
        target, audio, window, roots, out = buffers
        if not reference_only:
            self.call('cuMemcpyHtoD_v2', audio, c.c_void_p(self.batch.ctypes.data),
                      c.c_size_t(self.batch[:size].nbytes))
        self.run(self.kernel, (self.frames, size), 256,
                 [audio, target, window, roots, c.c_int(self.count), c.c_int(self.frames),
                  c.c_int(int(self.low)), c.c_int(int(self.high)), c.c_int(reference_only), out])
        self.call('cuMemcpyDtoH_v2', c.c_void_p(self.output.ctypes.data), out,
                  c.c_size_t(self.output[:size].nbytes))
        return self.output[:size].sum(axis=1)

    def cpu_energy(self, values):
        return cpu_band_energy(values, self.window, self.low, self.high)


def edit_codes(state, rows, values):
    codes = state.codes.copy()
    codes[rows] = values
    return replace(state, codes=codes)


def gain_moves(state, rows):
    modes = state.codes[rows] >> 20
    indices = np.full(len(ALL_MODES), -1, np.int32)
    indices[list(FLAT_MODES)] = np.arange(len(FLAT_MODES))
    rank = indices[modes]
    for step in (-3, -2, -1, 1, 2, 3):
        moved = np.asarray(FLAT_MODES)[np.clip(rank + step, 0, len(FLAT_MODES)-1)]
        values = (state.codes[rows] & ADDRESS_MASK) | (np.where(rank >= 0, moved, modes) << 20)
        if np.any(values != state.codes[rows]):
            yield edit_codes(state, rows, values)


def selector_moves(state, row, rng, menu, wider=False):
    code = int(state.codes[row])
    for mode in menu:
        changed = (code & ADDRESS_MASK) | (mode << 20)
        if changed != code:
            yield edit_codes(state, row, changed)
    offsets = (1, 4, 17, 32, 48, 96, 192, 384, 768) if wider else (1, 4, 17)
    for delta in (*(-step for step in offsets), *offsets):
        changed = (code & ~codec.POOL_MASK) | ((code + delta) & codec.POOL_MASK)
        yield edit_codes(state, row, changed)
    for join in range(3):
        shift = 11 + 3*join
        moves = range(1, 8) if wider else rng.choice(7, 3, replace=False) + 1
        for move in moves:
            changed = (code & ~(7 << shift)) | ((((code >> shift) + int(move)) & 7) << shift)
            yield edit_codes(state, row, changed)
    if wider:
        for changed in rng.integers(1 << 20, size=32) | (code & ~ADDRESS_MASK):
            yield edit_codes(state, row, changed)


def pool_moves(state, rng, iteration):
    # Explore directly in byte space. Every direction has the same
    # full-song score as the selector sweeps, with no waveform proxy.
    width = (codec.POOL_SIZE, 256, 64, 16, 4, 1)[iteration % 6]
    for _ in range(BATCH // 2):
        start = int(rng.integers(codec.POOL_SIZE))
        region = (start + np.arange(width)) & codec.POOL_MASK
        direction = rng.choice(np.array([-1, 1], np.int16), size=width)
        if width < 64:
            direction[:] = direction[0]
        step = (1, 2, 4, 8)[int(rng.integers(4))]
        for sign in (-1, 1):
            pool = state.pool.copy()
            pool[region] = np.clip(pool[region] + sign * step * direction, -128, 127)
            yield replace(state, pool=pool)


def skip_moves(state, iteration):
    join, slot = divmod(iteration % 24, 8)
    for delta in (-32, -7, -2, -1, 1, 2, 7, 32):
        updated = (int(state.skips[join, slot]) + delta) & codec.POOL_MASK
        if updated in state.skips[join]:
            continue
        skips = state.skips.copy()
        skips[join, slot] = updated
        yield replace(state, skips=skips)


def pool_level_moves(state, iteration):
    # Move every occurrence of a given signed codebook amplitude together.
    # Explore positive and negative regions independently.
    edge = (-128, -96, -64, -32, -16, 0, 16, 32, 64, 96, 128)
    index = iteration % (len(edge)-1)
    mask = (state.pool >= edge[index]) & (state.pool < edge[index+1])
    if mask.any():
        for delta in (-4, -2, -1, 1, 2, 4):
            pool = state.pool.copy()
            pool[mask] = np.clip(pool[mask] + delta, -128, 127)
            yield replace(state, pool=pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--renderer', type=Path, required=True)
    parser.add_argument('--nvrtc', type=Path, default=NVRTC)
    parser.add_argument('--rounds', type=int, default=32)
    parser.add_argument('--continue-from', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--menu', choices=('current', 'half-stride'), default='half-stride')
    parser.add_argument('--wider', action='store_true', help='Also sweep all skip fields and additional pool levels')
    args = parser.parse_args()
    if args.rounds < 1 or args.workers < 1:
        parser.error('Set positive round and worker counts.')
    args.output.mkdir(exist_ok=True, parents=True)
    checkpoint = args.output / 'checkpoint.npz'
    if checkpoint.exists() and args.continue_from is None:
        parser.error('Choose a fresh output directory or supply --continue-from.')
    mod, timeline, settings, _, used, native, compiled, original, book_path = load_inputs()
    _, events, frames, _, _ = compiled
    rate = sample_rate(settings)
    switches = led_filter.schedule(timeline, settings, frames)
    mixer = IntegerMix(args.renderer, native, used, settings, events, frames, switches)
    scorer = BandSNR(args.nvrtc, mixer.reference, rate)
    rng = np.random.default_rng(265000)
    report = dict(source_sha256=hashlib.sha256(mod.path.read_bytes()).hexdigest(),
                  starting_book_sha256=hashlib.sha256(book_path.read_bytes()).hexdigest(),
                  scoring_band_hz=[LOW, HIGH], fft_length=WINDOW, hop=HOP,
                  song_samples=mixer.count, round_count=args.rounds, wider_sweeps=args.wider,
                  training_objective='full-song dithered band SNR',
                  baseline={}, progress=[], proposals_tested={}, accepted={})
    started = perf_counter()
    transforms = HALF_STRIDE_MENU if args.menu == 'half-stride' else CURRENT
    menu = FLAT_MODES + transforms
    report['transform_menu'] = [codec.EXTENDED_NAMES[mode-8] for mode in transforms]
    meta = dict(settings=asdict(settings), samples_per_frame=samples_per_frame(settings),
                led_filter=any(switches.values()), filter_events=list(switches.items()))
    native_mix = render_result(Result(b'', native, events, frames, meta, []), raw_mix=True)
    np.testing.assert_array_equal(mixer.reference, np.clip(native_mix >> 6, -128, 127))
    del native_mix
    baseline_audio = np.empty(mixer.count, np.int16)
    mixer.candidate(original, baseline_audio)
    known = read_wav(ROOT/'Rhythm-TIA-Dither-Demo/Rhythm-A-B-Listening.wav', round(rate))
    lo, hi = round(76 * round(rate)), round(86 * round(rate))
    at = hi-lo + round(rate)
    np.testing.assert_array_equal(baseline_audio[lo:hi]*3500, known[at:at+hi-lo])
    print('Checked the integer mixer against the native reference and saved dithered demo.', flush=True)
    active = mixer.active_rows(len(original.codes))
    live = np.flatnonzero(active)
    high_use = live[np.argsort(-active[live], kind='stable')]

    with scorer.buffers(scorer.reference, scorer.batch, scorer.window, scorer.roots, scorer.output) as buffers, \
            ThreadPoolExecutor(max_workers=args.workers) as workers:
        signal = scorer.score(buffers, 1, True)[0]
        scorer.batch[0] = baseline_audio
        base = scorer.score(buffers, 1)[0]
        np.testing.assert_allclose(signal, scorer.cpu_energy(mixer.reference), rtol=2e-7)
        np.testing.assert_allclose(base, scorer.cpu_energy(16*baseline_audio-mixer.reference), rtol=2e-7)
        snr = lambda error: float(10 * np.log10(signal/error))
        report['baseline']['demo_original_menu_db'] = snr(base)
        print(f'Original menu and pool: {snr(base):.7f} dB', flush=True)
        del baseline_audio

        def evaluate(trials):
            for issued in (trials[i:i+BATCH] for i in range(0, len(trials), BATCH)):
                futures = [workers.submit(mixer.candidate, trial, scorer.batch[i])
                           for i, trial in enumerate(issued)]
                for future in futures:
                    future.result()
                yield from scorer.score(buffers, len(issued))

        def save(state, score, round_index):
            temp = checkpoint.with_suffix('.tmp')
            with temp.open('wb') as dest:
                np.savez(dest, pool=state.pool, skips=state.skips, codes=state.codes,
                         error=score, rounds=round_index)
            temp.replace(checkpoint)
            report['best_snr_db'] = snr(score)
            report['seconds'] = perf_counter()-started
            path = args.output / 'report.json'
            temp_report = path.with_suffix('.tmp')
            temp_report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
            temp_report.replace(path)

        # Retain the previous pool/skip entries and all unaffected selections.
        old_rise = np.flatnonzero((original.codes >> 20 == CURRENT[2]) & (active > 0))
        if args.menu == 'half-stride':
            codes = np.where(original.codes >> 20 == CURRENT[2],
                             (original.codes & ADDRESS_MASK) | (codec.HALF_MODE << 20), original.codes)
            state = replace(original, codes=codes)
            score = next(evaluate([state]))
            report['baseline']['migrated_pool_db'] = snr(score)
            print(f'New transform menu with rise remapped to half stride: {snr(score):.7f} dB', flush=True)
        else:
            state, score = original, base
        first_round = 0
        if args.continue_from:
            with np.load(args.continue_from, allow_pickle=False) as saved:
                state = Trial(saved['pool'], saved['skips'], saved['codes'])
                first_round = int(saved['rounds'])
                assert np.all(np.isin(state.codes >> 20, menu))
                score = next(evaluate([state]))
                np.testing.assert_allclose(score, float(saved['error']), rtol=2e-7)
        save(state, score, first_round)

        def sweep(kind, candidates):
            nonlocal state, score
            trials = list(candidates)
            if not trials:
                return
            results = list(evaluate(trials))
            report['proposals_tested'][kind] = report['proposals_tested'].get(kind, 0)+len(trials)
            best = int(np.argmin(results))
            if results[best] < score:
                state, score = trials[best], results[best]
                report['accepted'][kind] = report['accepted'].get(kind, 0)+1

        if first_round == 0:
            if args.menu == 'half-stride':
                sweep('selector', (edit_codes(state, old_rise, (state.codes[old_rise] & ADDRESS_MASK) | (m<<20))
                                   for m in menu if m != codec.HALF_MODE))
            sweep('waveform pool', (replace(state, pool=np.rint(state.pool*scale).clip(-128,127).astype(np.int16))
                                    for scale in np.linspace(.72, 1.34, 32) if scale != 1))
            for start, stop in zip(mixer.spans, mixer.spans[1:]):
                sweep('selector', gain_moves(state, np.arange(start, stop)))
            save(state, score, 0)
            print(f'After pool scale and instrument gain sweeps: {snr(score):.7f} dB', flush=True)

        if args.wider:
            sweep('waveform pool', (replace(state, pool=np.rint(state.pool*scale).clip(-128,127).astype(np.int16))
                                    for scale in np.linspace(.96, 1.04, 33) if scale != 1))
            for start, stop in zip(mixer.spans, mixer.spans[1:]):
                sweep('selector', gain_moves(state, np.arange(start, stop)))

        for step in range(first_round, first_round + args.rounds):
            # Including a uniformly chosen row keeps the sweep from getting
            # stuck editing only the most retriggered instrument.
            if args.menu == 'half-stride' and step % 2 and step//2 < len(old_rise):
                row = old_rise[step//2]
            else:
                rank = (step - first_round if args.wider else step) % len(high_use)
                row = high_use[rank] if step % 3 else int(rng.choice(live))
            sweep('selector', selector_moves(state, row, rng, menu, args.wider))
            sweep('waveform pool', pool_moves(state, rng, step))
            if args.wider:
                sweep('waveform pool', pool_level_moves(state, step))
            if step % 2 == 0:
                sweep('skip offsets', skip_moves(state, step//2))
            report['progress'].append(dict(round=step+1, snr_db=snr(score)))
            save(state, score, step+1)
            if step % 5 == 4 or step + 1 == first_round + args.rounds:
                print(f'Round {step+1}: {snr(score):.7f} dB ({perf_counter()-started:.1f} s)', flush=True)

        mixer.candidate(state, scorer.batch[0])
        independently_scored = scorer.cpu_energy(16*scorer.batch[0]-mixer.reference)
        np.testing.assert_allclose(score, independently_scored, rtol=2e-7)
        report['verified_cpu_snr_db'] = snr(independently_scored)
        save(state, score, first_round + args.rounds)


if __name__ == '__main__':
    main()
