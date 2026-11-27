"""Compare gain and stride choices with fixed song, rates, and bank assignments."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, vq_optimizer as vq
from modmagic.audio import sample_rate, samples_per_frame
from modmagic.convert import Prepared, SampleSettings, Settings, compile_events, prepare, write_wav
from modmagic.module import read_mod, sequence
from modmagic.playback_analysis import PlaybackAnalysis
from modmagic.sample_codec import BLOCK, HEADER, decode
from validation.optimize_vq_codebooks import ListeningPassages, montage, preview, read_wav


GAINS4 = np.array([1, 4, 8, 16], dtype=np.int32)
GAINS8 = np.array([1, 2, 3, 4, 6, 8, 12, 16], dtype=np.int32)
GAINS16 = np.arange(1, 17, dtype=np.int32)
POINTS = np.arange(BLOCK)
ALIGNED = np.arange(HEADER).reshape(-1, BLOCK)
# The last starts wrap within the 256-byte pool. All fixed paths therefore
# use the same start/stride formula and need no path descriptors.
FIXED = np.concatenate([(ALIGNED[:, :1] + step * POINTS) % HEADER for step in range(1, 5)])
SLIDING = np.concatenate([np.arange(HEADER - (BLOCK - 1) * step)[:, None] + step * POINTS
                          for step in range(1, 5)])
PROFILE = vq.EVALUATION
# Orthonormal real DFT metric on each block. DC stays in the waveform loss.
# Emphasize mid-band residuals without throwing away phase.
SPECTRAL_BIN_WEIGHTS = np.array([0., .45, 1.35, 1.6, 1.35, .95, .60, .35, .15])
SPECTRAL_METRIC = np.fft.irfft(
    SPECTRAL_BIN_WEIGHTS * np.fft.rfft(np.eye(BLOCK), axis=1), axis=1)
SPECTRAL_FEATURES = np.fft.irfft(
    np.sqrt(SPECTRAL_BIN_WEIGHTS) * np.fft.rfft(np.eye(BLOCK), axis=1), axis=1).astype(np.float32)


def decoded(pool, paths, gains):
    return ((pool[paths][:, None, :].astype(np.int32) * gains[None, :, None]) >> 4
            ).reshape(-1, BLOCK).astype(np.float32)


def distance(item, waves, frequency_weight):
    costs = item.distances(waves, PROFILE)
    if frequency_weight:
        target = item.x @ SPECTRAL_FEATURES
        actual = waves @ SPECTRAL_FEATURES
        costs += frequency_weight * item.w.mean(1)[:, None] * (
            (actual**2).sum(1) - 2 * target @ actual.T)
    return costs


def trellis(item, waves, cost, beam=16):
    """Same boundary objective as the original encoder, with wider IDs offline."""
    top = np.argpartition(cost, beam - 1, axis=1)[:, :beam]
    unary = np.take_along_axis(cost, top, axis=1)
    start = waves[top[1:], 0] - item.x[1:, :1]
    end = waves[top[:-1], -1] - item.x[:-1, -1:]
    edge = PROFILE.boundary * item.jump_weight[:, None, None] * (start[:, None] - end[:, :, None])**2
    state = unary[0]
    parents = []
    offsets = np.arange(beam)
    for i, pair in enumerate(edge, 1):
        transitions = state[:, None] + pair
        parent = transitions.argmin(0)
        parents.append(parent)
        state = unary[i] + transitions[parent, offsets]
    selected = state.argmin()
    codes = np.empty(len(top), dtype=np.int32)
    for i in range(len(top) - 1, 0, -1):
        codes[i] = top[i, selected]
        selected = parents[i - 1][selected]
    codes[0] = top[0, selected]
    item._refine_loop(codes, top, cost, waves, PROFILE.boundary)
    return codes


def select_paths(items, pool, gains, frequency_weight, path_count, candidates):
    """Greedily select paths from the allowed starts and strides."""
    waves = decoded(pool, candidates, gains)
    costs = np.concatenate([
        distance(item, waves, frequency_weight).reshape(len(item.x), -1, len(gains)).min(2)
        * item.instrument.priority
        for item in items
    ])
    chosen = [0]  # the first aligned waveform is silence
    current = costs[:, 0].copy()
    for _ in range(path_count - 1):
        improvement = np.maximum(current[:, None] - costs, 0).sum(0, dtype=np.float64)
        improvement[chosen] = -1
        index = int(improvement.argmax())
        chosen.append(index)
        current = np.minimum(current, costs[:, index])
    return candidates[chosen]


def fit_pool(items, paths, gains, codes, pool, frequency_weight):
    """Refit the shared byte array with its overlapping path constraints."""
    size = len(pool)
    normal = np.zeros((size, size))
    rhs = np.zeros(size)
    spectral_target = []
    for item, code in zip(items, codes, strict=True):
        points = paths[code // len(gains)]
        gain = gains[code % len(gains)][:, None] / 16
        weights = item.w * item.instrument.priority
        x = item.x + (1 - gain) * .5
        np.add.at(rhs, points, weights * gain * x)
        np.add.at(normal, (points, points), weights * gain**2)
        slopes = item.dw * (PROFILE.detail * item.instrument.priority)
        left, right = points[:, :-1], points[:, 1:]
        np.add.at(rhs, left, -slopes * gain * item.diff)
        np.add.at(rhs, right, slopes * gain * item.diff)
        diagonal = slopes * gain**2
        for a, b, sign in ((left, left, 1), (right, right, 1),
                           (left, right, -1), (right, left, -1)):
            np.add.at(normal, (a, b), sign * diagonal)
        if frequency_weight:
            power = frequency_weight * weights.mean(1, keepdims=True)
            np.add.at(rhs, points, power * gain * (x @ SPECTRAL_METRIC))
            spectral_target.append(np.bincount(code // len(gains), (power * gain**2).ravel(),
                                               minlength=len(paths)))
    if spectral_target:
        for points, weight in zip(paths, np.sum(spectral_target, axis=0), strict=True):
            normal[np.ix_(points, points)] += weight * SPECTRAL_METRIC
    # Keep the zero waveform and regularize unused bytes to their prior values.
    ridge = max(1e-12, float(normal.diagonal().max()) * .005)
    normal[np.diag_indices(size)] += ridge
    rhs += ridge * pool
    output = pool.copy()
    output[BLOCK:] = np.clip(np.rint(np.linalg.solve(normal[BLOCK:, BLOCK:], rhs[BLOCK:])),
                             -128, 127).astype(np.int16)
    return output


def fit_bank(items, pool, mode, gains, iterations, frequency_weight=0):
    base_paths = {'aligned': ALIGNED, 'fixed': FIXED}.get(mode)
    candidates = SLIDING[:HEADER - BLOCK + 1] if mode == 'contiguous' else SLIDING
    candidates = candidates[candidates[:, -1] < len(pool)]
    best = None
    for iteration in range(iterations + 1):
        path_count = 32 if len(gains) == 8 else 64
        paths = (base_paths if base_paths is not None else
                 select_paths(items, pool, gains, frequency_weight, path_count, candidates))
        waves = decoded(pool, paths, gains)
        costs = [distance(item, waves, frequency_weight) for item in items]
        codes = [trellis(item, waves, cost) for item, cost in zip(items, costs, strict=True)]
        loss = 0.
        for item, code in zip(items, codes, strict=True):
            y = waves[code]
            residual = (item.x - y) @ SPECTRAL_FEATURES
            spectral = (item.w.mean(1) * (residual**2).sum(1)).sum()
            loss += item.instrument.priority * (item.loss(y, PROFILE) + frequency_weight * spectral)
        if best is None or loss < best[0]:
            best = loss, waves, codes, paths
        if iteration < iterations:
            pool = fit_pool(items, paths, gains, codes, pool, frequency_weight)
    return best[1:]


def waveform_snr(reference, sample):
    x = reference.astype(np.float64)
    error = x - sample
    return float(10 * np.log10(np.sum((x - x.mean())**2) / max(np.sum(error**2), 1e-12)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mod', type=Path)
    p.add_argument('baseline', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--iterations', type=int, default=4)
    p.add_argument('--only', nargs='+', help='Run only the variants with these numeric prefixes')
    args = p.parse_args()
    if args.iterations < 0:
        p.error('Iterations must be nonnegative.')
    saved = json.loads((args.baseline / 'report.json').read_text())
    if hashlib.sha256(args.mod.read_bytes()).hexdigest() != saved['source_sha256']:
        p.error('The codebook run belongs to a different MOD.')
    mod = read_mod(args.mod)
    timeline = sequence(mod)
    settings = Settings(**saved['settings'])
    options = [SampleSettings(**o) for o in saved['sample_settings']]
    used = set(saved['used_instruments'])
    focus = set(saved['focus_instruments'])
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    reference = [blank] + [prepare(s, replace(o, codec='pcm'), settings.filter) if sid in used
                           else replace(blank, divide=o.divide)
                           for sid, (s, o) in enumerate(zip(mod.samples, options), 1)]
    baseline = list(reference)
    items = {}
    lengths = {}
    for sid in sorted(used):
        original = reference[sid]
        packed = (args.baseline / 'details' / f'sample-{sid:02}.vq').read_bytes()
        n = min(len(original.pcm), (len(packed) - HEADER) * BLOCK)
        lengths[sid] = n
        padded = packed.ljust(HEADER + (len(original.pcm) + BLOCK - 1) // BLOCK, b'\x00')
        baseline[sid] = replace(original, pcm=decode(padded, len(original.pcm)), packed=padded, bits=16)
        reads = PlaybackAnalysis(mod, timeline, settings, options, sid - 1).trace(options[sid - 1])[2]
        if reads[n:].any():
            raise ValueError(f'Baseline instrument {sid} omits points read during playback.')
        items[sid] = vq.Blocks(vq.Instrument(sid, original.pcm, reads, original.loop_start,
                                            2.6 if sid in focus else 1.), PROFILE.local)

    _, events, frames = compile_events(timeline, reference, settings)
    switches = led_filter.schedule(timeline, settings, frames)
    rate = round(sample_rate(settings))
    duration = saved['clip_seconds']
    end = frames * samples_per_frame(settings)
    def ranges(starts):
        return [(round(t * rate), min(end, round((t + duration) * rate))) for t in starts]
    clips = ranges(saved['passage_starts'])
    holdout = ranges(saved['holdout']['starts'])
    held = ListeningPassages(reference, events, frames, settings, holdout, focus, switches)
    ref_audio = preview(timeline, settings, reference, events, frames)
    args.output.mkdir(parents=True, exist_ok=False)
    write_wav(args.output / '00-same-rate-pcm.wav', montage(ref_audio, clips, rate), rate)
    report = {}
    def compare(name, prepared):
        audio = preview(timeline, settings, prepared, events, frames)
        if name == '01-current':
            np.testing.assert_array_equal(audio, read_wav(args.baseline / '02-optimized-full.wav', rate))
        write_wav(args.output / f'{name}-mix.wav', montage(audio, clips, rate), rate)
        _, voices = held.render(prepared)
        solo = np.concatenate([np.concatenate((x.astype(np.int16) * 3500, np.zeros(rate // 2, np.int16)))
                               for x in voices])
        write_wav(args.output / f'{name}-focus.wav', solo, rate)
        metrics = held.measure(prepared)
        report[name] = dict(full_song_snr_db=waveform_snr(ref_audio, audio), **metrics)
        print(name, json.dumps(report[name]), flush=True)

    variants = [
        ('02-aligned-16x16', 'aligned', GAINS16, 0., 0),
        ('03-aligned-16x4', 'aligned', GAINS4, 0., args.iterations),
        ('04-fixed-stride-64x4', 'fixed', GAINS4, 0., args.iterations),
        ('05-selected-stride-64x4', 'selected', GAINS4, 0., args.iterations),
        ('06-selected-stride-64x16', 'selected', GAINS16, 0., args.iterations),
        ('07-selected-stride-64x4-frequency', 'selected', GAINS4, 1.25, args.iterations),
        ('08-aligned-16x16-refit', 'aligned', GAINS16, 0., args.iterations),
        ('09-aligned-16x4-fixed-book', 'aligned', GAINS4, 0., 0),
        ('10-aligned-16x16-frequency', 'aligned', GAINS16, 1.25, args.iterations),
        ('11-fixed-stride-64x16', 'fixed', GAINS16, 0., args.iterations),
        ('12-selected-stride-32x8', 'selected', GAINS8, 0., args.iterations),
        ('13-selected-stride-32x8-frequency', 'selected', GAINS8, 1.25, args.iterations),
        ('14-selected-contiguous-64x4', 'contiguous', GAINS4, 0., args.iterations),
        ('15-compact-stride-64x4', 'compact', GAINS4, 0., args.iterations),
        ('16-compact-stride-32x8', 'compact', GAINS8, 0., args.iterations),
        ('17-compact-contiguous-64x4', 'compact-contiguous', GAINS4, 0., args.iterations),
    ]
    if not args.only or '01' in args.only:
        compare('01-current', baseline)
    for name, mode, gains, freq, iterations in variants:
        if args.only and name.split('-', 1)[0] not in args.only:
            continue
        print('Fitting', name, flush=True)
        candidate = list(reference)
        stride_usage = np.zeros(4, dtype=np.int64)
        for b, group in enumerate(saved['dictionary_groups'], 1):
            if not group:
                continue
            book = (args.baseline / 'details' / f'shared-dictionary-{b}.dat').read_bytes()
            pool = np.frombuffer(book, dtype=np.int8).astype(np.int16)
            if mode.startswith('compact'):
                # Leave room for 10-bit start/stride descriptors inside 256 B.
                paths_per_book = 32 if len(gains) == 8 else 64
                descriptor_bits = 8 if mode == 'compact-contiguous' else 10
                pool = pool[:HEADER - paths_per_book * descriptor_bits // 8]
            path_mode = 'contiguous' if mode == 'compact-contiguous' else mode
            waves, codes, paths = fit_bank([items[sid] for sid in group], pool, path_mode, gains, iterations, freq)
            for sid, code in zip(group, codes, strict=True):
                sample = reference[sid]
                pcm = waves[code].ravel()[:len(sample.pcm)].astype(np.int16)
                pcm[lengths[sid]:] = 0
                candidate[sid] = replace(sample, pcm=pcm)
                count = (lengths[sid] + BLOCK - 1) // BLOCK
                strides = paths[code[:count] // len(gains)]
                stride_usage += np.bincount((strides[:, 1] - strides[:, 0]) % HEADER - 1,
                                            minlength=4)
        compare(name, candidate)
        report[name]['blocks_by_stride'] = stride_usage.tolist()
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
