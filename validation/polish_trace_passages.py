"""Polish the worst dithered passages of a sample-trained Trace24 book."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec, trace_optimizer as optimizer
from modmagic.audio import sample_rate
from modmagic.convert import save_result, write_wav
from modmagic.module import read_mod
from modmagic.shared_vq import build_prepared
from validation.build_shared_vq import verify, verify_events
from validation.compare_trace_transform_menus import (
    ADDRESS_MASK, ALL_MODES, CURRENT_TO_ALL, FLAT_MODES, first_matches, row_loss,
)
from validation.encode_trace_samples import DESIGNS
from validation.exhaustive_trace_dither_snr import SongObjective, lock_directory, prepare_song, replace_saved_file
from validation.export_trace_dither_snr import pack
from validation.optimize_trace_dither_snr import HALF_STRIDE_MENU, HOP, IntegerMix, Trial, WINDOW
from validation.trace_book_search import fit_bytes
from validation.trace_exhaustive import playback_weights
from validation.train_trace_book import NVRTC, TrainerCuda


PASSAGE_FRAMES = 8  # approximately one second at the scanline rate
TARGET_ROWS = 4
FINALISTS = 6


class PassageScorer:
    """Use the same weighted FFT bins as the full-song objective."""

    def __init__(self, objective):
        self.objective = objective
        self.reference = objective.mixer.reference
        self.frames = (len(self.reference) + HOP - 1)//HOP + 1
        self.signal = self.energies(self.reference)
        self.passages = np.arange(0, self.frames, PASSAGE_FRAMES)
        self.passage_signal = np.add.reduceat(self.signal, self.passages)
        positive = self.passage_signal[self.passage_signal > 0]
        self.audible = self.passage_signal >= .05*np.median(positive)

    def energies(self, stream):
        padded = np.pad(stream, (HOP, self.frames*HOP - len(stream)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
        return np.concatenate([self.energy(chunk) for chunk in np.array_split(windows, min(32, len(windows)))])

    def energy(self, windows):
        low, high = self.objective.bins
        bins = np.fft.rfft(windows * self.objective.window, axis=-1)[..., low:high+1]
        return np.sum(bins.real**2 + bins.imag**2, axis=-1)

    def score(self, audio, index):
        first = int(self.passages[index])
        last = min(self.frames, first + PASSAGE_FRAMES)
        start = (first-1)*HOP
        stop = (last-1)*HOP + HOP
        lo, hi = max(0, start), min(stop, len(audio))
        error = np.pad(16*audio[lo:hi] - self.reference[lo:hi], (lo-start, stop-hi))
        windows = np.lib.stride_tricks.sliding_window_view(error, WINDOW)[::HOP]
        return float(self.energy(windows).sum())

    def worst(self, frame_error, visited):
        noise = np.add.reduceat(frame_error, self.passages)
        ratios = np.divide(noise, self.passage_signal, out=np.zeros_like(noise), where=self.passage_signal > 0)
        candidates = np.flatnonzero(self.audible & ~visited)
        return int(candidates[ratios[candidates].argmax()]) if len(candidates) else None

    def bounds(self, index):
        first = int(self.passages[index])
        last = min(self.frames, first+PASSAGE_FRAMES)
        return max(0, (first-1)*HOP), min(len(self.reference), last*HOP)

    def snr(self, index, error):
        return 10*math.log10(self.passage_signal[index]/error) if error else None

    def weakest_cohort(self, before, after, count):
        initial = np.add.reduceat(before, self.passages)
        final = np.add.reduceat(after, self.passages)
        audible = np.flatnonzero(self.audible)
        initial_ratio = initial[audible] / self.passage_signal[audible]
        cohort = audible[np.argsort(-initial_ratio, kind='stable')[:count]]
        signal = self.passage_signal[cohort].sum()
        def score(error):
            return float(10*np.log10(signal/error)) if error else None
        return dict(passages=len(cohort), improved=int(np.count_nonzero(final[cohort] < initial[cohort])),
                    before_db=score(initial[cohort].sum()), after_db=score(final[cohort].sum()))


class Targets:
    def __init__(self, mixer, rows, rate):
        self.rate = rate
        offsets = np.cumsum([0] + [len(p.pcm) for p in mixer.native])
        self.points = np.full(offsets[-1], -1, np.int32)
        self.instrument = np.empty(rows, np.int32)
        self.sample_starts = np.empty(rows, np.int32)
        self.sample_lengths = np.empty(rows, np.int32)
        for i, sid in enumerate(mixer.used):
            first, last = mixer.spans[i:i+2]
            start, stop = offsets[sid:sid+2]
            self.points[start:stop] = first*codec.BLOCK + np.arange(stop-start)
            self.instrument[first:last] = sid
            starts = start + np.arange(last-first)*codec.BLOCK
            self.sample_starts[first:last] = starts
            self.sample_lengths[first:last] = np.minimum(stop-starts, codec.BLOCK)

    def selector_samples(self, baseline, state, candidate):
        changed = np.flatnonzero(state.codes != candidate.codes)
        if not len(changed):
            return baseline
        samples = baseline.copy()
        decoded = codec.decode_blocks(state.pool, state.skips, candidate.codes[changed], ALL_MODES, extended=True)
        for row, values in zip(changed, decoded, strict=True):
            start, length = self.sample_starts[row], self.sample_lengths[row]
            samples[start:start+length] = values[:length]
        return samples

    def weights(self, mixer, audio, bounds, shape):
        lo, hi = bounds
        residual = (16*audio[lo:hi] - mixer.reference[lo:hi]).astype(np.float64)
        # Project the passage residual onto the same scored band before
        # distributing its energy to the source samples read by each voice.
        spectrum = np.fft.rfft(residual)
        hz = np.fft.rfftfreq(len(residual), 1/self.rate)
        spectrum[(hz < 80) | (hz > 5000)] = 0
        importance = np.fft.irfft(spectrum, n=len(residual))**2
        points = self.points[mixer.points[lo:hi]]
        gains = mixer.gains[lo:hi].astype(np.float64)
        valid = points >= 0
        shares = importance[:, None] * gains**2
        return np.bincount(points[valid], shares[valid], minlength=math.prod(shape)).reshape(shape)


def replace_codes(state, rows, values):
    codes = state.codes.copy()
    codes[rows] = values
    return replace(state, codes=codes)


def route_choices(gpu, state, layout, focus):
    if layout == 'extended':
        return gpu.assign(focus, state.pool, state.skips, codec.EXTENDED_TRANSFORMS,
                          extended=True, separate_modes=True)
    if layout == 'current':
        codes = gpu.assign(focus, state.pool, state.skips, codec.TRANSFORMS, separate_modes=True)
        return (codes & ADDRESS_MASK) | (CURRENT_TO_ALL[codes >> 20] << 20)
    choices, _ = first_matches(gpu, focus, state.pool, state.skips)
    return np.column_stack([choices[mode] for mode in FLAT_MODES + HALF_STRIDE_MENU])


def affected_rows(state, changed, edited_skips, points):
    affected = np.isin(points, changed).any(axis=1)
    for join, slot in zip(*np.nonzero(edited_skips), strict=True):
        affected |= ((state.codes >> (11+3*join)) & 7) == slot
    return affected


def reassign_rows(gpu, data, state, design, rows):
    if not len(rows):
        return state
    subset = optimizer.Training(data.target[rows], data.weights[rows])
    return replace_codes(state, rows, design.assign(gpu, subset, state).codes)


def storage_reads(state, data):
    addresses = codec.source_addresses(state.codes, state.skips, extended=True)
    modes = state.codes >> 20
    weights = data.weights.copy()
    backwards = np.isin(modes, codec.EXTENDED_REVERSE_MODES)
    weights[backwards] = weights[backwards, ::-1]
    half_odd = (modes[:, None] == codec.HALF_MODE) & (np.arange(codec.BLOCK)%2 == 1)
    extra = (addresses[half_odd]+1) & codec.POOL_MASK
    read = np.bincount(addresses.ravel(), weights.ravel(), minlength=codec.POOL_SIZE)
    read += np.bincount(extra, weights[half_odd], minlength=codec.POOL_SIZE)
    # Preserve both taps for locating collateral paths after edits.
    neighbors = np.where(half_odd, (addresses+1)&codec.POOL_MASK, addresses)
    return np.concatenate((addresses, neighbors), axis=1), read


def graft(state, data, row, run, start, flat_code):
    """Plant one source run and reconnect it to its original neighbors."""
    anchors = codec.addresses(np.array([flat_code]), state.skips)[0, ::codec.RUN]
    anchors[run] = start
    gain = ALL_MODES[flat_code >> 20][run]
    source = data.target[row, run*codec.RUN:(run+1)*codec.RUN]
    cells = (start + np.arange(codec.RUN)) & codec.POOL_MASK
    pool = state.pool.copy()
    pool[cells] = np.rint(source*16/gain).clip(-128, 127).astype(np.int16)
    codes = state.codes.copy()
    skips = state.skips.copy()
    code = (int(flat_code) & ~codec.POOL_MASK) | int(anchors[0])
    for j in (run-1, run):
        if not 0 <= j < 3:
            continue
        offset = int(anchors[j+1]-anchors[j]-codec.RUN) & codec.POOL_MASK
        slots = np.flatnonzero(skips[j] == offset)
        shift = 11+3*j
        if len(slots):
            slot = int(slots[0])
        else:
            # Favor replacing a skip that contributes little to the song.
            visits = np.bincount((state.codes >> shift) & 7, weights=data.weights.sum(axis=1), minlength=8)
            slot = int(visits.argmin())
            skips[j, slot] = offset
        code = (code & ~(7 << shift)) | (slot << shift)
    codes[row] = code
    return Trial(pool, skips, codes)


def propose(gpu, data, design, state, focus_weights, rows, rng):
    points, use = storage_reads(state, data)
    local = focus_weights[rows].copy().astype(np.float32)
    mass = local.sum(axis=1, keepdims=True)
    local /= np.maximum(mass, np.finfo(np.float32).tiny)
    local += .10 * data.weights[rows] / np.maximum(data.weights[rows].sum(axis=1, keepdims=True), 1e-30)
    focus = optimizer.Training(data.target[rows], local)
    options = route_choices(gpu, state, design.layout, focus)
    costs = np.column_stack([row_loss(focus, state.pool, state.skips, options[:, i])
                             for i in range(options.shape[1])])
    order = np.argsort(costs, axis=1)
    choices = np.take_along_axis(options, order, axis=1)
    for index, row in enumerate(rows):
        for code in choices[index, :5]:
            yield 'route', replace_codes(state, row, code)
        old = int(state.codes[row])
        for delta in (-4, -1, 1, 4):
            yield 'nearby route', replace_codes(state, row, (old & ~codec.POOL_MASK) | ((old+delta)&codec.POOL_MASK))
    for rank in range(3):
        yield 'grouped routes', replace_codes(state, rows, choices[:, rank])

    wanted = data.weights.copy()
    wanted[rows] += local * np.maximum(data.weights[rows].sum(axis=1, keepdims=True), 1e-9) * 1.5
    fitted = fit_bytes(optimizer.Training(data.target, wanted), state.pool, state.skips,
                       state.codes, ALL_MODES, extended=True)
    cells = np.unique(points[rows])
    pool = state.pool.copy()
    pool[cells] = fitted[cells]
    revised = replace(state, pool=pool)
    yield 'targeted shared-byte refit', revised
    impacted = affected_rows(state, np.flatnonzero(pool != state.pool), np.zeros_like(state.skips), points)
    yield 'targeted refit and reassignment', reassign_rows(gpu, data, revised, design,
                                                            np.union1d(rows, np.flatnonzero(impacted)))

    decoded = codec.decode_blocks(state.pool, state.skips, state.codes[rows], ALL_MODES, extended=True)
    miss = (local*(decoded-data.target[rows])**2).reshape(-1, 4, codec.RUN).sum(axis=2)
    best_runs = np.argsort(-miss.ravel(), kind='stable')[:3]
    windows = (np.arange(codec.POOL_SIZE)[:, None]+np.arange(codec.RUN)) & codec.POOL_MASK
    placement = use[windows].sum(axis=1)
    available = np.argsort(placement, kind='stable')[:24]
    for index, (position, start) in enumerate(zip(best_runs, rng.choice(available, len(best_runs), replace=False), strict=True)):
        row_index, run_index = divmod(int(position), 4)
        row = rows[row_index]
        flat = next(int(code) for code in choices[row_index] if code >> 20 in FLAT_MODES)
        proposal = graft(state, data, row, run_index, int(start), flat)
        changed = np.flatnonzero(proposal.pool != state.pool)
        affected = affected_rows(state, changed, proposal.skips != state.skips, points)
        reassigned = reassign_rows(gpu, data, proposal, design, np.union1d(rows, np.flatnonzero(affected)))
        yield 'run graft with learned skip', proposal
        yield 'run graft and reassignment', reassigned
        # Also keep the planted route on the target while repairing other users.
        if index < 2:
            yield 'run graft with retained target route', replace_codes(reassigned, row, proposal.codes[row])


def normalized_snr(value):
    return 'infinite' if value is None else f'{value:.6f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mod', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cycles', type=int, default=50)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2600)
    parser.add_argument('--nvrtc', type=Path, default=NVRTC)
    parser.add_argument('--renderer', type=Path, default=ROOT/'Rhythm-Trace24-Dither-SNR/trace_dither_render.dll')
    args = parser.parse_args()
    if args.cycles < 1 or args.workers < 1 or args.seed < 0:
        parser.error('Use a positive cycle count, at least one worker, and a nonnegative seed.')
    if not args.renderer.is_file():
        parser.error('Supply the compiled trace_dither_render.dll with --renderer.')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'report.json'
    with lock_directory(args.output):
        if path.exists():
            parser.error('Choose a fresh output directory.')
        run(args, path)


def run(args, path):
    started = perf_counter()
    mod = read_mod(args.mod)
    timeline, settings, options, used, native, compiled = prepare_song(mod)
    _, events, frames, _, _ = compiled
    rate = sample_rate(settings)
    mixer = IntegerMix(args.renderer, native, used, settings, events, frames, led_filter.schedule(timeline, settings, frames))
    objective = SongObjective(mixer, rate)
    passages = PassageScorer(objective)
    weights = playback_weights(native, events, frames, settings)
    data = optimizer.Training.from_samples([(native[sid].pcm, weights[sid], 1.) for sid in used])
    targets = Targets(mixer, len(data.target), rate)
    source = hashlib.sha256(args.mod.read_bytes()).hexdigest()
    source_report = json.loads(args.checkpoint.with_name('report.json').read_text(encoding='utf8'))
    if source_report['source_sha256'] != source:
        raise ValueError('The checkpoint belongs to a different MOD.')
    with np.load(args.checkpoint, allow_pickle=False) as saved:
        seed = Trial(saved['pool'], saved['skips'], saved['codes'])
        design = next(d for d in DESIGNS if d.layout == str(saved['layout']))
        error = float(saved['error'])
    if len(seed.codes) != len(data.target):
        raise ValueError('The checkpoint does not match the source sample bank.')
    np.testing.assert_allclose(objective.error(seed), error, rtol=1e-12)
    state = seed
    gpu = TrainerCuda(args.nvrtc)
    rng = np.random.default_rng(args.seed)
    visited = np.zeros(len(passages.passages), dtype=bool)
    changed_in_sweep = False
    incumbent_audio = np.empty(mixer.count, np.int16)
    mixer.candidate(state, incumbent_audio)
    initial_audio = incumbent_audio.copy()
    incumbent_samples = np.concatenate(mixer.samples(state))
    frame_error = passages.energies(16*incumbent_audio - mixer.reference)
    np.testing.assert_allclose(frame_error.sum(), error, rtol=1e-12)
    initial_frame_error = frame_error
    report = dict(source_sha256=source, layout=design.layout, starting_snr_db=objective.snr(error),
                  cycle_limit=args.cycles, scoring_band_hz=[80, 5000], cycles=[])
    print(f'Sampled book starts at {normalized_snr(objective.snr(error))} dB.', flush=True)

    def save():
        report.update(best_snr_db=objective.snr(error), elapsed_seconds=perf_counter()-started)
        checkpoint = args.output/'best-checkpoint.npz'
        temp = checkpoint.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez(stream, pool=state.pool, skips=state.skips, codes=state.codes,
                     layout=design.layout, error=error, cycles=len(report['cycles']))
        replace_saved_file(temp, checkpoint)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
        replace_saved_file(temp, path)

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for cycle in range(1, args.cycles+1):
            index = passages.worst(frame_error, visited)
            if index is None:
                if not changed_in_sweep:
                    break  # a full pass over eligible passages without a gain
                visited[:] = False
                changed_in_sweep = False
                index = passages.worst(frame_error, visited)
            visited[index] = True
            bounds = passages.bounds(index)
            focus_weights = targets.weights(mixer, incumbent_audio, bounds, data.target.shape)
            priority = focus_weights.sum(axis=1)
            rows = np.flatnonzero(priority > 0)
            rows = rows[np.argsort(-priority[rows], kind='stable')[:TARGET_ROWS]]
            if not len(rows):
                continue
            prior_local = passages.score(incumbent_audio, index)
            before = objective.snr(error)
            unique = {}
            for label, trial in propose(gpu, data, design, state, focus_weights, rows, rng):
                key = (trial.pool.tobytes(), trial.skips.tobytes(), trial.codes.tobytes())
                if not (np.array_equal(trial.codes, state.codes) and np.array_equal(trial.pool, state.pool)
                        and np.array_equal(trial.skips, state.skips)):
                    unique.setdefault(key, (label, trial))

            def screen(item):
                label, trial = item
                audio = np.empty(bounds[1], np.int16)
                if trial.pool is state.pool and trial.skips is state.skips:
                    mixer.write(audio, targets.selector_samples(incumbent_samples, state, trial))
                else:
                    mixer.candidate(trial, audio)
                return passages.score(audio, index), label, trial

            screened = sorted(workers.map(screen, unique.values()), key=lambda item: item[0])
            finalists = [item for item in screened[:FINALISTS] if item[0] < prior_local]
            best = None
            finalist_errors = workers.map(objective.error, (item[2] for item in finalists))
            for (local, label, trial), candidate_error in zip(finalists, finalist_errors, strict=True):
                if candidate_error < error:
                    error = candidate_error
                    best = (local, label, trial)
            cycle_report = dict(cycle=cycle, passage_sec=[round(x/rate, 3) for x in bounds],
                                passage_index=index,
                                rows=rows.tolist(), instruments=np.unique(targets.instrument[rows]).tolist(),
                                proposals=len(screened), full_song_trials=len(finalists),
                                local_before_db=passages.snr(index, prior_local),
                                full_before_db=before, full_after_db=objective.snr(error))
            if best is not None:
                local, label, state = best
                changed_in_sweep = True
                incumbent_samples = np.concatenate(mixer.samples(state))
                mixer.candidate(state, incumbent_audio)
                frame_error = passages.energies(16*incumbent_audio - mixer.reference)
                np.testing.assert_allclose(frame_error.sum(), error, rtol=1e-12)
                cycle_report.update(accepted=label, local_after_db=passages.snr(index, local))
            report['cycles'].append(cycle_report)
            save()
            print(f'{cycle:02d}/{args.cycles} | {bounds[0]/rate:8.2f} s | '
                  f'local {normalized_snr(cycle_report["local_before_db"])} dB | '
                  f'full {normalized_snr(objective.snr(error))} dB | '
                  f'{cycle_report.get("accepted", "held")} | {perf_counter()-started:.1f} s', flush=True)

    prepared, book, codes, thumb = pack(native, used, state, design.layout == 'half',
                                        extended=design.layout == 'extended')
    cart = build_prepared(mod, timeline, settings, options, prepared, compiled, 1280)
    print('Checking the polished cartridge and all song events.', flush=True)
    wav, proof = verify(cart, 2.)
    proof.update(verify_events(cart))
    np.testing.assert_array_equal(wav, incumbent_audio*3500)
    proof.update(transform_points_checked=thumb, full_song_mixer_model_match=True)
    report.update(verification=proof, rom_bytes=len(cart.rom), book_bytes=len(book),
                  accepted_cycles=sum('accepted' in item for item in report['cycles']),
                  weakest_passages=passages.weakest_cohort(initial_frame_error, frame_error, args.cycles))
    cart.report['verification'] = proof
    cart.report['passage_polish'] = dict(cycles=len(report['cycles']), accepted_cycles=report['accepted_cycles'],
                                       starting_snr_db=report['starting_snr_db'], final_snr_db=objective.snr(error))
    save_result(cart, args.output/'Rhythm-Polished.bin')
    (args.output/'Rhythm-Polished.dat').write_bytes(book)
    np.save(args.output/'Rhythm-Polished-selectors.npy', codes, allow_pickle=False)
    improved = []
    for index in sorted({entry['passage_index'] for entry in report['cycles'] if 'accepted' in entry}):
        a = passages.score(initial_audio, index)
        b = passages.score(incumbent_audio, index)
        if b < a:
            improvement = 10*math.log10(a/b) if b else float('inf')
            improved.append((improvement, index, passages.snr(index, a), passages.snr(index, b)))
    strongest = sorted(improved, reverse=True)[:3]
    if strongest:
        audition = []
        report['audition_passages'] = []
        previous = initial_audio*3500
        for _, index, before, after in strongest:
            start, stop = passages.bounds(index)
            lo = max(0, start-round(rate))
            hi = min(len(wav), stop+round(rate))
            for audio in (previous, wav):
                audition.extend((audio[lo:hi], np.zeros(round(rate), np.int16)))
            report['audition_passages'].append(dict(
                start_sec=start/rate, stop_sec=stop/rate, before_db=before, after_db=after))
        write_wav(args.output/'Rhythm-Polish-A-B.wav', np.concatenate(audition), round(rate))
    save()
    print(f'Finished {len(report["cycles"])} cycles at {normalized_snr(objective.snr(error))} dB.', flush=True)


if __name__ == '__main__':
    main()
