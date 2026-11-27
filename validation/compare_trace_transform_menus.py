"""Compare every four-transform Trace24 menu with twelve fixed flat gains."""
import argparse
from dataclasses import asdict, replace
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec, trace_optimizer as opt
from modmagic.audio import sample_rate, samples_per_frame
from modmagic.convert import Prepared, Result, SampleSettings, Settings, prepare, render_result
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import compile_shared_events
from validation.compare_trace_initializations import unpack_book
from validation.compare_trace_transforms import cpu_minima, loss
from validation.optimize_vq_codebooks import read_wav
from validation.trace_book_search import fit_bytes
from validation.trace_exhaustive import playback_reads, playback_weights
from validation.train_trace_book import NVRTC, TrainerCuda


# Internal IDs only. Put the eight transforms in their existing extended
# decoder slots, then add the four flat gains that extended mode had dropped.
# Every evaluated menu still has exactly sixteen available choices.
ALL_MODES = codec.EXTENDED_TRANSFORMS + tuple(
    gain for gain in codec.TRANSFORMS[:12] if gain not in codec.EXTENDED_TRANSFORMS[:8])
FLAT_MODES = tuple(ALL_MODES.index(gain) for gain in codec.TRANSFORMS[:12])
CURRENT_TO_ALL = np.array(FLAT_MODES + (8, 9, 10, 11), dtype=np.int32)
TRANSFORMS = tuple(range(8, 16))
CURRENT = TRANSFORMS[:4]
ADDRESS_MASK = (1 << 20) - 1


def row_loss(data, pool, skips, codes):
    residual = codec.decode_blocks(pool, skips, codes, ALL_MODES, extended=True) - data.target
    edges = np.arange(codec.RUN, codec.BLOCK, codec.RUN)
    point = np.sum(data.weights * residual**2, axis=1, dtype=np.float64)
    edge_weight = np.minimum(data.weights[:, edges], data.weights[:, edges-1])
    join = np.sum(edge_weight * (residual[:, edges] - residual[:, edges-1])**2,
                  axis=1, dtype=np.float64)
    return point + opt.JOIN_WEIGHT * join


def remap_current(codes):
    return (codes & ADDRESS_MASK) | (CURRENT_TO_ALL[codes >> 20] << 20)


def first_matches(gpu, data, pool, skips):
    """One exact path search per mode suffices to screen all fixed-book menus."""
    legacy = remap_current(gpu.assign(data, pool, skips, codec.TRANSFORMS, separate_modes=True))
    extended = gpu.assign(data, pool, skips, codec.EXTENDED_TRANSFORMS,
                          extended=True, enabled=0xff00, separate_modes=True)
    by_mode = {mode: codes for mode, codes in zip(CURRENT_TO_ALL, legacy.T, strict=True)}
    by_mode.update(zip(TRANSFORMS, extended[:, 8:].T, strict=True))
    costs = {mode: row_loss(data, pool, skips, codes) for mode, codes in by_mode.items()}
    return by_mode, costs


def reassign(gpu, data, pool, skips, menu):
    legacy_mask = 0xfff | sum(1 << (mode + 4) for mode in menu if mode in CURRENT)
    primary = remap_current(gpu.assign(data, pool, skips, codec.TRANSFORMS, enabled=legacy_mask))
    cost = row_loss(data, pool, skips, primary)
    extra_mask = sum(1 << mode for mode in menu if mode not in CURRENT)
    if extra_mask:
        alternate = gpu.assign(data, pool, skips, codec.EXTENDED_TRANSFORMS,
                               extended=True, enabled=extra_mask)
        alternative_cost = row_loss(data, pool, skips, alternate)
        better = alternative_cost < cost
        primary[better] = alternate[better]
        cost[better] = alternative_cost[better]
    return primary, float(cost.sum())


def refit(gpu, data, pool, skips, menu, codes, score, passes):
    history = [score]
    for _ in range(passes):
        fitted = fit_bytes(data, pool, skips, codes, ALL_MODES, extended=True)
        assert row_loss(data, fitted, skips, codes).sum() <= score + 1e-7
        next_codes, next_score = reassign(gpu, data, fitted, skips, menu)
        # Retain the lower double-precision loss when the GPU float costs tie.
        if next_score <= score:
            pool, codes, score = fitted, next_codes, next_score
        history.append(score)
    return pool, codes, history


class DitherPlayback:
    """Evaluate the exact 4-bit output against one original-sample 8-bit mix."""

    def __init__(self, native, used, events, settings, frames, switches):
        count = samples_per_frame(settings)
        self.offsets, self.points, self.gains = playback_reads(native, events, count, frames)
        self.switches = [(frame * count, enabled) for frame, enabled in switches.items()]
        self.filter_coefficients = led_filter.coefficients(settings.mixer_rate)
        self.spans = np.cumsum([0] + [(len(native[i].pcm) + codec.BLOCK - 1) // codec.BLOCK for i in used])
        self.used = used
        self.samples = native
        self.reference_mix = self.raw(np.concatenate([p.pcm for p in native]))
        self.reference = np.clip(self.reference_mix >> 6, -128, 127) / 16.
        self.power = np.var(self.reference)
        self.fft_size = 4096
        self.window = np.hanning(self.fft_size)
        frequency = np.fft.rfftfreq(self.fft_size, 1 / sample_rate(settings))
        self.band = (frequency >= 80) & (frequency <= 4000)
        self.band_power = self.band_energy(self.reference)

    def raw(self, samples):
        mixed = np.zeros(len(self.points), dtype=np.int32)
        for channel in range(4):
            mixed += samples[self.points[:, channel]].astype(np.int32) * self.gains[:, channel]
        if not any(enabled for _, enabled in self.switches):
            return mixed
        # Keep filter history across bypassed regions, matching the cartridge.
        # Only enabled segments need to write their filtered values back.
        spans = self.switches + [(len(mixed), False)]
        b0, a1, a2 = self.filter_coefficients
        first = second = 0
        for (start, enabled), (stop, _) in zip(spans, spans[1:]):
            if not enabled and stop == len(mixed):
                break
            src = mixed[start:stop].tolist()
            for i, value in enumerate(src):
                product = b0 * value
                output = (product + first) >> 12
                first, second = 2 * product - a1 * output + second, product - a2 * output
                if enabled:
                    src[i] = output
            if enabled:
                mixed[start:stop] = src
        return mixed

    def audio(self, pool, skips, codes):
        blocks = codec.decode_blocks(pool, skips, codes, ALL_MODES, extended=True).astype(np.int16)
        samples = list(p.pcm for p in self.samples)
        for index, sid in enumerate(self.used):
            samples[sid] = blocks[self.spans[index]:self.spans[index+1]].ravel()[:len(samples[sid])]
        raw = self.raw(np.concatenate(samples))
        rounded = (np.cumsum(raw, dtype=np.int64) + 512) >> 10
        return np.clip(np.diff(rounded, prepend=0), -8, 7).astype(np.int16)

    def band_energy(self, values):
        n = self.fft_size
        end = len(values) // n * n
        energy = 0.
        for part in np.array_split(values[:end].reshape(-1, n), 16):
            bins = np.fft.rfft(part * self.window, axis=1)[:, self.band]
            energy += float(np.sum(bins.real**2 + bins.imag**2))
        return energy

    def measure(self, audio):
        error = audio - self.reference
        return dict(snr_db=float(10 * np.log10(self.power / np.mean(error**2))),
                    snr_dc_removed_db=float(10 * np.log10(self.power / np.var(error))),
                    snr_80_4000_hz_db=float(10 * np.log10(self.band_power / self.band_energy(error))))


def names(menu):
    return [codec.EXTENDED_NAMES[mode - 8] for mode in menu]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--passes', type=int, default=12)
    parser.add_argument('--nvrtc', type=Path, default=NVRTC)
    parser.add_argument('--refit-range', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                        help='Refit these one-based screen ranks using an existing fixed-book report')
    args = parser.parse_args()
    if args.passes < 0:
        parser.error('Specify a nonnegative number of refit passes.')
    args.output.mkdir(exist_ok=True, parents=True)
    report_path = args.output / 'report.json'
    if args.refit_range:
        first, last = args.refit_range
        if not 1 <= first <= last <= 70 or not report_path.is_file():
            parser.error('Refitting a range requires a complete fixed-book report and ranks within 1–70.')
        path = args.output / f'refit-{first:02d}-{last:02d}.json'
    else:
        path = report_path
    if path.exists():
        parser.error('Choose a fresh output directory.')

    training = ROOT / 'Rhythm-Trace24-Long-Training'
    book_path = training / 'random-pool-trained-skips-best-book.dat'
    pool, skips = unpack_book(book_path)
    original = np.load(training / 'random-pool-trained-skips-best-selectors.npy', allow_pickle=False)
    setup = json.loads((ROOT / 'Rhythm-Auto-Codebook-Comparison/report.json').read_text())
    mod = read_mod(ROOT / 'examples/Rhythm_is_a_dancer.mod')
    assert hashlib.sha256(mod.path.read_bytes()).hexdigest() == setup['source_sha256']
    timeline, settings = sequence(mod), Settings(**setup['settings'])
    used, focus = setup['used_instruments'], set(setup['focus_instruments'])
    options = [replace(SampleSettings(**o), codec='pcm', bits=8, divide=1, tail_limit=0, vq_usage=False)
               for o in setup['sample_settings']]
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    native = [blank] + [prepare(s, o, settings.filter) if sid in used else blank
                        for sid, (s, o) in enumerate(zip(mod.samples, options, strict=True), 1)]
    _, events, frames, _, _ = compile_shared_events(timeline, native, settings, 256)
    switches = led_filter.schedule(timeline, settings, frames)
    weights = playback_weights(native, events, frames, settings)
    data = opt.Training.from_samples([(native[sid].pcm, weights[sid], 2.6 if sid in focus else 1.)
                                      for sid in used])
    active = data.weights.any(axis=1)
    gpu = TrainerCuda(args.nvrtc)
    picked = np.flatnonzero(active)[::997]
    probe = opt.Training(data.target[picked], data.weights[picked])
    for table, extended in ((codec.TRANSFORMS, False), (codec.EXTENDED_TRANSFORMS, True)):
        matched = gpu.assign(probe, pool, skips, table, extended=extended)
        np.testing.assert_allclose(loss(probe, pool, skips, matched, table, extended),
                                   cpu_minima(probe, pool, skips, table, extended), rtol=3e-6)
    slots, costs = first_matches(gpu, data, pool, skips)
    check_codes, check_cost = reassign(gpu, data, pool, skips, CURRENT)
    chosen_cost = np.min([costs[mode] for mode in FLAT_MODES + CURRENT], axis=0)
    np.testing.assert_allclose(row_loss(data, pool, skips, check_codes), chosen_cost, rtol=3e-6, atol=1e-14)
    np.testing.assert_allclose(check_cost, loss(data, pool, skips, original, codec.TRANSFORMS), rtol=3e-6)
    print('Exact CUDA mode searches agree with the CPU trellis and original menu.', flush=True)

    evaluator = DitherPlayback(native, used, events, settings, frames, switches)
    meta = dict(settings=asdict(settings), samples_per_frame=samples_per_frame(settings),
                led_filter=any(switches.values()), filter_events=list(switches.items()))
    np.testing.assert_array_equal(evaluator.reference_mix,
                                  render_result(Result(b'', native, events, frames, meta, []), raw_mix=True))
    control = evaluator.audio(pool, skips, remap_current(original))
    dither_demo = ROOT / 'Rhythm-TIA-Dither-Demo'
    verified = read_wav(dither_demo / 'Rhythm-A-B-Listening.wav', round(sample_rate(settings)))
    start = round(76 * round(sample_rate(settings)))
    length = round(86 * round(sample_rate(settings))) - start
    wav_start = length + round(sample_rate(settings))
    np.testing.assert_array_equal(control[start:start+length] * 3500,
                                  verified[wav_start:wav_start+length])
    report = dict(source_sha256=setup['source_sha256'],
                  starting_book_sha256=hashlib.sha256(book_path.read_bytes()).hexdigest(),
                  original=dict(transforms=names(CURRENT), **evaluator.measure(control)),
                  flat_gains=list(codec.FLAT_GAINS), refit_passes_per_menu=args.passes,
                  fixed_trained_skips=skips.tolist(), rows=len(data.target),
                  active_rows=int(active.sum()), sample_count=len(control), menus=[])
    started = perf_counter()

    def save():
        path.write_text(json.dumps(report, indent=2), encoding='utf8')

    menus = list(combinations(TRANSFORMS, 4))
    existing = None
    if args.refit_range:
        previous = json.loads(report_path.read_text(encoding='utf8'))
        for key in ('source_sha256', 'starting_book_sha256', 'fixed_trained_skips', 'refit_passes_per_menu'):
            if previous[key] != report[key]:
                raise ValueError(f'Fixed-book report differs in {key}.')
        existing = previous['menus']
        if len(existing) != len(menus):
            raise ValueError('The fixed-book screen is incomplete.')
    fixed = []
    row = np.arange(len(data.target))
    for i, menu in enumerate(menus):
        available = FLAT_MODES + menu
        cost = np.stack([costs[mode] for mode in available])
        selection = cost.argmin(axis=0)
        codes = np.stack([slots[mode] for mode in available])[selection, row]
        score = float(cost[selection, row].sum())
        if existing is None:
            initial = dict(loss=score, **evaluator.measure(evaluator.audio(pool, skips, codes)))
            item = dict(transforms=names(menu), fixed_book=initial)
        else:
            item = existing[i]
            assert item['transforms'] == names(menu)
            np.testing.assert_allclose(item['fixed_book']['loss'], score, rtol=1e-12)
        report['menus'].append(item)
        fixed.append((menu, codes, item))
        if existing is None:
            save()
            if i % 10 == 0 or i == len(menus)-1:
                print(f'Fixed book {i+1}/{len(menus)} in {perf_counter()-started:.1f} s', flush=True)

    # Work in initial score order so the strongest candidates report first.
    ranked = sorted(fixed, key=lambda row: -row[2]['fixed_book']['snr_db'])
    first, last = args.refit_range or (1, len(ranked))
    for i, (menu, original_codes, item) in enumerate(ranked[first-1:last], first):
        if 'refit' in item:
            continue
        fitted, codes, history = refit(gpu, data, pool, skips, menu, original_codes,
                                       item['fixed_book']['loss'], args.passes)
        item['refit'] = dict(loss_history=history, **evaluator.measure(evaluator.audio(fitted, skips, codes)),
                             pool_bytes_changed=int(np.count_nonzero(pool != fitted)),
                             selections={codec.EXTENDED_NAMES[m-8]: int(np.count_nonzero((codes[active]>>20)==m))
                                         for m in menu})
        save()
        print(f'Refit {i}/{len(menus)} {", ".join(names(menu))}: {item["refit"]["snr_db"]:.4f} dB '
              f'({perf_counter()-started:.1f} s)', flush=True)


if __name__ == '__main__':
    main()
