"""Encode a MOD from sample-derived Trace24 motifs and verify the winning cartridge."""
import argparse
from dataclasses import dataclass, replace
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
from modmagic.trace_seed import WavePool, cluster_runs, preferred_offsets, stride_runs
from validation.build_shared_vq import verify, verify_events
from validation.compare_trace_transform_menus import ALL_MODES, CURRENT, reassign
from validation.exhaustive_trace_dither_snr import SongObjective, prepare_song
from validation.export_trace_dither_snr import pack
from validation.optimize_trace_dither_snr import HALF_STRIDE_MENU, IntegerMix, Trial
from validation.trace_book_search import fit_bytes
from validation.trace_exhaustive import playback_weights
from validation.train_trace_book import NVRTC, TrainerCuda


@dataclass(frozen=True)
class Design:
    name: str
    overlap: bool
    learned: bool
    layout: str = 'current'

    def assign(self, gpu, data, state):
        if self.layout == 'extended':
            codes = gpu.assign(data, state.pool, state.skips, codec.EXTENDED_TRANSFORMS, extended=True)
        else:
            menu = HALF_STRIDE_MENU if self.layout == 'half' else CURRENT
            codes, _ = reassign(gpu, data, state.pool, state.skips, menu)
        return replace(state, codes=codes)


DESIGNS = (
    Design('clustered-linear', False, False),
    Design('clustered-overlap', True, False),
    Design('learned-routes', True, True),
    Design('half-stride', True, True, 'half'),
    Design('interleaved-strides', True, True, 'extended'),
)


def build_seed(data, motifs, design):
    pool = WavePool()
    half_bytes = 320 if design.layout == 'half' else 224 if design.layout == 'extended' else 0
    double_bytes = 320 if design.layout == 'extended' else 0
    half_start = codec.POOL_SIZE - half_bytes - double_bytes
    double_start = codec.POOL_SIZE - double_bytes
    anchors = pool.place(motifs, 0, half_start, overlap=design.overlap, learn=design.learned)
    counts = {'direct': int(np.count_nonzero(anchors >= 0))}
    if half_bytes:
        half = stride_runs(data, half_bytes//19, half=True)
        anchors = pool.place(half, half_start, double_start)
        counts['half_stride'] = int(np.count_nonzero(anchors >= 0))
    if double_bytes:
        double = stride_runs(data, double_bytes//37, half=False)
        anchors = pool.place(double, double_start, codec.POOL_SIZE, stride=2)
        live = anchors[anchors >= 0]
        counts['double_stride'] = len(live)
        counts['interleaved_pairs'] = int(np.count_nonzero(np.isin(live[live%2 == 0] + 1, live)))
    skips = preferred_offsets(pool.joins) if design.learned else np.asarray(codec.DEFAULT_SKIPS, np.int32)
    return Trial(pool.waveform, skips, np.zeros(len(data.target), np.int32)), dict(
        pool.report(skips), placed=counts, skip_offsets=skips.tolist())


def fit_design(gpu, data, objective, design, state, error, passes):
    history = []
    for iteration in range(passes):
        proposed = fit_bytes(data, state.pool, state.skips, state.codes, ALL_MODES, extended=True)
        changed = np.flatnonzero(proposed != state.pool)
        if not len(changed):
            break
        # Test the joint refit and grouped changes from the same incumbent.
        # SNR is the acceptance criterion for the pool and assigned selectors.
        candidates = [('joint', proposed)]
        for width in (2, 4):
            for group, indices in enumerate(np.array_split(changed, width)):
                if not len(indices):
                    continue
                pool = state.pool.copy()
                pool[indices] = proposed[indices]
                candidates.append((f'{group+1}/{width} of fitted bytes', pool))
        best = None
        for label, pool in candidates:
            trial = replace(state, pool=pool)
            for moved in (trial, design.assign(gpu, data, trial)):
                measured = objective.error(moved)
                if measured < error:
                    error = measured
                    best = (label, moved)
        if best is None:
            break
        label, state = best
        history.append(dict(pass_number=iteration+1, group=label, snr_db=objective.snr(error)))
    return state, error, history


def mode_counts(state, layout, active):
    selection = state.codes[active] >> 20
    entries = codec.EXTENDED_NAMES if layout == 'extended' else (
        ('invert', 'reverse', 'fall', 'half stride') if layout == 'half' else codec.EXTENDED_NAMES[:4])
    return {label: int(np.count_nonzero(selection == codec.EXTENDED_NAMES.index(label)+8))
            for label in entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mod', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--nvrtc', type=Path, default=NVRTC)
    parser.add_argument('--renderer', type=Path, default=ROOT/'Rhythm-Trace24-Dither-SNR/trace_dither_render.dll')
    parser.add_argument('--motifs', type=int, default=72)
    parser.add_argument('--starts', type=int, default=2)
    parser.add_argument('--passes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2600)
    parser.add_argument('--verify-seconds', type=float, default=2.)
    args = parser.parse_args()
    if (args.motifs < 2 or args.starts < 1 or args.passes < 1 or args.seed < 0 or
            not math.isfinite(args.verify_seconds) or args.verify_seconds <= 0):
        parser.error('Supply at least two motifs, one start, one refit pass, and a positive verification duration.')
    if not args.renderer.is_file():
        parser.error('Supply the compiled trace_dither_render.dll with --renderer.')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'report.json'
    if path.exists():
        parser.error('Choose a fresh output directory.')

    start = perf_counter()
    mod = read_mod(args.mod)
    timeline, settings, options, used, native, compiled = prepare_song(mod)
    _, events, frames, _, _ = compiled
    rate = sample_rate(settings)
    switches = led_filter.schedule(timeline, settings, frames)
    mixer = IntegerMix(args.renderer, native, used, settings, events, frames, switches)
    objective = SongObjective(mixer, rate)
    weights = playback_weights(native, events, frames, settings)
    data = optimizer.Training.from_samples([(native[sid].pcm, weights[sid], 1.) for sid in used])
    active = data.weights.any(axis=1)
    gpu = TrainerCuda(args.nvrtc)
    rng = np.random.default_rng(args.seed)
    report = dict(
        source_sha256=hashlib.sha256(args.mod.read_bytes()).hexdigest(), sample_bank_instruments=used,
        selector_blocks=len(data.target), song_samples=mixer.count, scoring_band_hz=[80, 5000],
        pass_limit=args.passes, seed=args.seed, starts=args.starts, comparisons=[])
    winner = None

    def save_report():
        report['elapsed_seconds'] = perf_counter()-start
        path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')

    for attempt in range(args.starts):
        motifs = cluster_runs(data, args.motifs, rng)
        print(f'Start {attempt+1}: clustered {len(motifs.waves)} source motifs.', flush=True)
        for design in DESIGNS:
            seed, packing = build_seed(data, motifs, design)
            assigned = design.assign(gpu, data, seed)
            before = objective.error(assigned)
            fitted, after, history = fit_design(gpu, data, objective, design, assigned, before, args.passes)
            item = dict(design=design.name, start=attempt+1, layout=design.layout,
                        flat_gains=8 if design.layout == 'extended' else 12,
                        source_runs_clustered=len(motifs.members),
                        packing=packing, seed_snr_db=objective.snr(before),
                        snr_db=objective.snr(after), refits=history,
                        waveform_bytes_changed=int(np.count_nonzero(seed.pool != fitted.pool)),
                        transform_uses=mode_counts(fitted, design.layout, active))
            report['comparisons'].append(item)
            if winner is None or after < winner[0]:
                winner = (after, design, fitted, item)
                np.savez(args.output/'best-checkpoint.npz', pool=fitted.pool, skips=fitted.skips,
                         codes=fitted.codes, error=after, layout=design.layout)
            save_report()
            print(f'{design.name:21} {objective.snr(before):.5f} -> {objective.snr(after):.5f} dB | '
                  f'{packing["shared_bytes"]:,} shared bytes | {perf_counter()-start:.1f} s', flush=True)

    error, design, state, item = winner
    prepared, book, codes, thumb_points = pack(native, used, state, design.layout == 'half',
                                                extended=design.layout == 'extended')
    (args.output/'Trace24-Sample-Trained.dat').write_bytes(book)
    np.save(args.output/'Trace24-Sample-Trained-selectors.npy', codes, allow_pickle=False)
    report.update(winner=item, book_bytes=len(book))
    save_report()
    result = build_prepared(mod, timeline, settings, options, prepared, compiled, 1280)
    print(f'Verifying the {design.name} winner in the emitted ARM player.', flush=True)
    preview, proof = verify(result, args.verify_seconds)
    proof.update(verify_events(result))
    actual = np.empty(mixer.count, np.int16)
    mixer.candidate(state, actual)
    np.testing.assert_array_equal(preview, actual * 3500)
    assert objective.error(state) == error
    proof.update(transform_points_checked=thumb_points, full_song_mixer_model_match=True)
    report.update(verification=proof, rom_bytes=len(result.rom), arm_bytes=result.report['arm_bytes'])
    result.report['verification'] = proof
    result.report['source_trained_trace24'] = item
    file = args.output/'Trace24-Sample-Trained.bin'
    save_result(result, file)
    write_wav(args.output/'Trace24-Sample-Trained.wav', preview, round(rate))
    save_report()
    print(f'Built {file} | {item["snr_db"]:.6f} dB.', flush=True)


if __name__ == '__main__':
    main()
