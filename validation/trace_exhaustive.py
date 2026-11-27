"""Exhaustive GPU benchmark of fixed Trace24 selectors under a masking-aware loss."""
import argparse
from contextlib import contextmanager
import ctypes as c
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, trace_codec as codec, trace_optimizer as opt
from modmagic.audio import sample_rate, samples_per_frame
from modmagic.convert import Prepared, SampleSettings, Settings, prepare, write_wav
from modmagic.module import read_mod, sequence
from modmagic.playback_analysis import advance, indices
from modmagic.shared_vq import compile_shared_events
from validation.reselect_trace import Shortlist, decode, playback_weights, quantize


CODE_COUNT = 1 << 24
BATCH = 1 << 18
TILE = 32


class Cuda:
    def __init__(self, library, *, source_path=None, entry='sweep'):
        # Resolve the matching NVRTC builtins through Windows' native loader.
        os.environ['PATH'] = str(library.parent) + os.pathsep + os.environ['PATH']
        self.dll_dir = os.add_dll_directory(str(library.parent))
        self.nvrtc = c.WinDLL(str(library))
        self.driver = c.WinDLL('nvcuda.dll')
        source = (source_path or Path(__file__).with_suffix('.cu')).read_bytes()
        program = c.c_void_p()
        self.check(self.nvrtc.nvrtcCreateProgram(c.byref(program), source, b'sweep.cu', 0, None, None))
        try:
            flags = (c.c_char_p * 1)(b'--gpu-architecture=compute_75')
            if self.nvrtc.nvrtcCompileProgram(program, 1, flags):
                size = c.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(program, c.byref(size))
                log = c.create_string_buffer(size.value)
                self.nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode())
            size = c.c_size_t()
            self.check(self.nvrtc.nvrtcGetPTXSize(program, c.byref(size)))
            ptx = c.create_string_buffer(size.value)
            self.check(self.nvrtc.nvrtcGetPTX(program, ptx))
        finally:
            self.nvrtc.nvrtcDestroyProgram(c.byref(program))
        self.call('cuInit', 0)
        device = c.c_int()
        self.call('cuDeviceGet', c.byref(device), 0)
        self.context = c.c_void_p()
        self.call('cuDevicePrimaryCtxRetain', c.byref(self.context), device)
        self.call('cuCtxSetCurrent', self.context)
        self.module = c.c_void_p()
        self.call('cuModuleLoadData', c.byref(self.module), ptx)
        self.kernel = self.function(entry)

    def function(self, name):
        kernel = c.c_void_p()
        self.call('cuModuleGetFunction', c.byref(kernel), self.module, name.encode('ascii'))
        return kernel

    def run(self, kernel, blocks, threads, args):
        params = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
        grid = (blocks, 1) if isinstance(blocks, int) else blocks
        self.call('cuLaunchKernel', kernel, *grid, 1, threads, 1, 1, 0, None, params, None)

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f'CUDA error {status}')

    def call(self, name, *args):
        status = getattr(self.driver, name)(*args)
        if status:
            raise RuntimeError(f'{name} returned CUDA error {status}')

    @contextmanager
    def buffers(self, *arrays):
        addresses = []
        try:
            for array in arrays:
                assert array.flags.c_contiguous
                addr = c.c_uint64()
                self.call('cuMemAlloc_v2', c.byref(addr), c.c_size_t(array.nbytes))
                addresses.append(addr)
                self.call('cuMemcpyHtoD_v2', addr, c.c_void_p(array.ctypes.data), c.c_size_t(array.nbytes))
            yield addresses
        finally:
            for address in addresses:
                self.call('cuMemFree_v2', address)

    def launch(self, inputs, first, codes, count, output, dest):
        args = [*inputs[:-1], c.c_int(inputs[-1]), c.c_uint(first), codes, c.c_int(count), dest]
        self.run(self.kernel, (count+3)//4, 128, args)
        self.call('cuMemcpyDtoH_v2', c.c_void_p(output.ctypes.data), dest, c.c_size_t(4*count))

    def score(self, pool, skips, playback, candidates, count=CODE_COUNT):
        tiles = playback[0].shape[0]
        output = np.empty(BATCH, np.float32)
        result = np.empty(count, np.float32)
        with self.buffers(pool, skips, *playback, candidates, output) as addresses:
            inputs, codes, dest = addresses[:-2], addresses[-2], addresses[-1]
            inputs.append(tiles)
            for first in range(0, count, BATCH):
                n = min(BATCH, count-first)
                self.launch(inputs, first, c.c_uint64(0), n, output, dest)
                result[first:first+n] = output[:n]
            self.launch(inputs, 0, codes, len(candidates), output, dest)
        return result, output[:len(candidates)].copy()


def playback_reads(reference, events, count, frame_count):
    """Full-song four-channel point and gain maps using the console phase rules."""
    points = np.zeros((frame_count*count, 4), np.int32)
    gains = np.zeros_like(points, dtype=np.int16)
    offsets = np.cumsum([0] + [len(p.pcm) for p in reference[:-1]])
    changes = dict(events)
    states = [(0, 0, 0)] * 4
    phases = [0] * 4
    for frame in range(frame_count):
        for ch, (sid, gain, trigger, step, start) in changes.get(frame, {}).items():
            states[ch] = sid, gain, step
            if trigger:
                phases[ch] = start
        part = slice(frame*count, (frame+1)*count)
        for ch, (sid, gain, step) in enumerate(states):
            sample = reference[sid]
            if gain:
                ids, valid = indices(phases[ch], step, count, sample)
                points[part, ch] = offsets[sid] + ids
                gains[part, ch] = valid*gain
            phases[ch] = advance(phases[ch], step, count, sample)
    return offsets, points, gains


def bands(signal):
    """Orthogonal Haar subbands, high to low, followed by the residual DC band."""
    result = []
    signal = signal.astype(np.float32)
    for _ in range(5):
        left, right = signal[..., ::2], signal[..., 1::2]
        result.append(left-right)
        signal = left+right
    return [*result, signal]


def masking_weights(reference, accompaniment):
    # Fixed masking thresholds from the target. The candidate cannot make its
    # own errors cheaper by adding energy. Weaker masking on the solo track
    # preserves detail even when the full mix is busy.
    lengths = np.array([2, 4, 8, 16, 32, 32], np.float32)
    importance = np.array([1.15, 1.45, 1.35, 1., .8, .3], np.float32)

    def energy(x):
        return np.stack([np.mean(b*b, axis=-1) for b in bands(x)], axis=-1) / lengths

    floor = np.array([.16, .1, .08, .12, .18, .3], np.float32)
    target, music = energy(reference), energy(accompaniment)
    mask = .10*target + .27*music
    # Adjacent broad bands can also mask error, with asymmetric spreading.
    mask[:, 1:] += .08*music[:, :-1]
    mask[:, :-1] += .16*music[:, 1:]
    return importance / (lengths*(floor + mask))


def contexts(points, gains, native, baseline, filter_on, start, length, limit):
    affected = np.any((points >= start) & (points < start+length) & (gains != 0), axis=1)
    tiles = np.unique(np.flatnonzero(affected) // TILE)
    grid = tiles[:, None]*TILE + np.arange(TILE)
    valid = (grid[:, -1] < len(points))
    filter_grid = grid[valid]
    valid[valid] &= ~filter_on[filter_grid].any(axis=1)
    grid = grid[valid]
    total_tiles, eligible_tiles = len(tiles), len(grid)
    if not eligible_tiles:
        raise ValueError('No LED-bypassed playback contexts for slice.')
    # Evenly space the retained tiles across the affected uses of the slice.
    counts = np.ones(len(grid), np.float32)
    if limit and len(grid) > limit:
        edges = np.linspace(0, len(grid), limit+1, dtype=int)
        counts = np.diff(edges).astype(np.float32)
        grid = grid[(edges[:-1]+edges[1:])//2]
    ids, vol = points[grid], gains[grid].astype(np.int32)
    select = (ids >= start) & (ids < start+length) & (vol != 0)
    addresses = np.where(select, ids-start, -1).astype(np.int32)
    native_sum = native[ids]*vol
    solo = np.sum(native_sum*select, axis=-1, dtype=np.int32)
    other = np.sum(native_sum*~select, axis=-1, dtype=np.int32)
    mix_target = quantize(solo+other).astype(np.int32)
    solo_target = quantize(solo).astype(np.int32)
    mix_fixed = np.sum(baseline[ids]*vol*~select, axis=-1, dtype=np.int32)
    solo_fixed = np.zeros_like(mix_fixed)
    mix_weights = masking_weights(mix_target, quantize(other))
    solo_weights = masking_weights(solo_target, solo_fixed)
    audibility = np.concatenate((mix_weights*counts[:, None], solo_weights*counts[:, None]*.65))
    report = dict(song_tiles=total_tiles, led_bypassed_tiles=eligible_tiles, sampled_tiles=len(grid),
                  max_sampled_channel_volume=int(vol[select].max()))
    return (np.concatenate((addresses, addresses)), np.concatenate((vol, vol)),
            np.concatenate((mix_fixed, solo_fixed)), np.concatenate((mix_target, solo_target)),
            audibility.astype(np.float32)), report


def cpu_score(codes, pool, skips, context):
    addresses, volume, fixed, target, weights = context
    valid = addresses >= 0
    waves = decode(codes, pool, skips)
    raw = fixed + np.sum(waves[:, addresses.clip(0)]*volume*valid, axis=-1)
    error = quantize(raw) - target
    loss = .10*np.sum(error**2, axis=(-2, -1), dtype=np.float64)
    for band, weight in zip(bands(error), weights.T, strict=True):
        loss += np.sum(np.sum(band**2, axis=-1)*weight, axis=-1, dtype=np.float64)
    return loss


def phrase_audio(ids, gains, native, baseline, rows, start, stop, rate, output, focus_ranges):
    region = ids[start:stop]
    volumes = gains[start:stop].astype(np.int32)
    tracks = {'mix': volumes, 'focus': volumes * focus_ranges[region]}
    rendered = {}
    for name, gain in tracks.items():
        rendered[name] = []
        take = baseline.copy()
        for label, choices in [('reference', None), ('waveform', ()),
                               ('shortlist', [(row[0], row[1]) for row in rows]),
                               ('exhaustive', [(row[0], row[2]) for row in rows])]:
            if choices is not None:
                for loc, wave in choices:
                    take[loc:loc+len(wave)] = wave
            pcm = quantize(np.sum((native if choices is None else take)[region]*gain, axis=1)).astype(np.float64)
            pcm -= pcm.mean()
            rendered[name].append((label, pcm))
        rms = [float(np.sqrt(np.mean(pcm**2))) for _, pcm in rendered[name]]
        peak_after_match = max(np.max(abs(pcm))/level for (_, pcm), level in zip(rendered[name], rms, strict=True))
        common_rms = min(4500., .88*32767/peak_after_match)
        for (label, pcm), level in zip(rendered[name], rms, strict=True):
            write_wav(output / f'{name}-{label}.wav', np.round(pcm*(common_rms/level)).astype(np.int16), rate)
        rendered[name] = dict(zip((label for label, _ in rendered[name]), rms, strict=True))
    return rendered


def benchmark(args):
    learned = args.learned
    comparison = ROOT / 'Rhythm-Trace24-Perceptual'
    setup = json.loads((ROOT / 'Rhythm-Auto-Codebook-Comparison/report.json').read_text())
    previous = json.loads((comparison / 'report.json').read_text())
    mod = read_mod(ROOT / 'examples/Rhythm_is_a_dancer.mod')
    book = (learned / 'global-trace-book.dat').read_bytes()
    if hashlib.sha256(book).hexdigest() != previous['frozen_book_sha256']:
        raise ValueError('The learned and perceptual runs must use the same codebook.')
    if hashlib.sha256(mod.path.read_bytes()).hexdigest() != previous['source_sha256']:
        raise ValueError('The source MOD differs from the archived run.')
    pool = np.frombuffer(book, np.int8, count=codec.POOL_SIZE).astype(np.int32)
    skips = np.frombuffer(book, '<u2', offset=codec.POOL_SIZE).astype(np.int32).reshape(3, 8)
    old = np.load(learned / 'selectors.npy', allow_pickle=False)
    previous64 = np.load(comparison / '02-shortlist64-selectors.npy', allow_pickle=False)
    previous256 = np.load(comparison / '03-shortlist256-selectors.npy', allow_pickle=False)
    timeline = sequence(mod)
    settings = Settings(**setup['settings'])
    used = setup['used_instruments']
    focus = set(setup['focus_instruments'])
    options = [replace(SampleSettings(**o), codec='pcm', bits=8, divide=1, tail_limit=0, vq_usage=False)
               for o in setup['sample_settings']]
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    reference = [blank] + [prepare(sample, option, settings.filter) if sid in used else blank
                           for sid, (sample, option) in enumerate(zip(mod.samples, options), 1)]
    _, events, frames, _, _ = compile_shared_events(timeline, reference, settings, 256)
    count = samples_per_frame(settings)
    offsets, ids, gains = playback_reads(reference, events, count, frames)
    switches = led_filter.schedule(timeline, settings, frames)
    filter_on = np.zeros(frames, bool)
    for frame, enabled in switches.items():
        filter_on[frame:] = enabled
    filter_on = np.repeat(filter_on, count)
    weights = playback_weights(reference, events, frames, settings)
    data = opt.Training.from_samples([(reference[sid].pcm, weights[sid], 2.6 if sid in focus else 1.)
                                      for sid in used])
    native = np.concatenate([p.pcm for p in reference]).astype(np.int32)
    baseline = native.copy()
    instrument, location, sizes = [], [], []
    for sid in used:
        length = len(reference[sid].pcm)
        for point in range(0, length, codec.BLOCK):
            instrument.append(sid)
            location.append(offsets[sid] + point)
            sizes.append(min(codec.BLOCK, length-point))
    assert len(sizes) == len(old)
    for loc, n, wave in zip(location, sizes, decode(old, pool, skips), strict=True):
        baseline[loc:loc+n] = wave[:n]
    rng = np.random.default_rng(args.seed)
    if args.phrase:
        rate = round(sample_rate(settings))
        start, stop = (round(t*rate) for t in args.phrase)
        if not 0 <= start < stop <= len(ids) or filter_on[start:stop].any():
            raise ValueError('Choose a phrase within the song with the LED filter bypassed.')
        focus_ranges = np.zeros(len(native), bool)
        for sid in focus:
            focus_ranges[offsets[sid]:offsets[sid]+len(reference[sid].pcm)] = True
        read = np.unique(ids[start:stop][gains[start:stop] != 0])
        selected = np.unique(np.searchsorted(location, read[focus_ranges[read]], side='right')-1)
        if not len(selected):
            raise ValueError('No focused instruments play in the chosen phrase.')
        takes = []
    else:
        # Random within the two groups, excluding tails that never play.
        active = np.flatnonzero(np.any(data.weights > 0, axis=1))
        focus_active = np.isin(np.asarray(instrument)[active], list(focus))
        selected = np.sort(np.concatenate((rng.choice(active[focus_active], (args.slices+1)//2, replace=False),
                                           rng.choice(active[~focus_active], args.slices//2, replace=False))))
    shortlist = Shortlist(pool, skips)
    trials = shortlist.for_batch(opt.Training(data.target[selected], data.weights[selected]), 0, len(selected),
                                 old[selected], np.asarray(sizes)[selected])
    report = dict(source_sha256=previous['source_sha256'], book_sha256=previous['frozen_book_sha256'],
                  scope='Fixed pool and skips. One replacement at a time with baseline neighbors.',
                  score='Masking-weighted decoded DAC residual in five Haar detail bands plus low band; small waveform term; mix and isolated slice.',
                  seed=args.seed, tiles_per_slice_limit=args.context_tiles, selectors_per_slice=args.selectors, slices=[])
    cuda = Cuda(args.nvrtc)
    complete = args.selectors == CODE_COUNT
    best_label = 'exhaustive' if complete else 'partial_sweep'
    print(f'Running {len(selected)} slices with {args.selectors:,} selectors each', flush=True)
    for number, (index, candidates) in enumerate(zip(selected, trials, strict=True), 1):
        start_time = time.monotonic()
        context, usage = contexts(ids, gains, native, baseline, filter_on, location[index], sizes[index], args.context_tiles)
        compare = np.asarray([old[index], previous64[index], previous256[index]], np.uint32)
        sample = rng.integers(0, args.selectors, 16, dtype=np.uint32)
        probes = np.concatenate((candidates.astype(np.uint32), compare, sample))
        scores, probed = cuda.score(pool, skips, context, probes, args.selectors)
        np.testing.assert_allclose(probed, cpu_score(probes.astype(np.int32), pool, skips, context), rtol=3e-6, atol=2e-4)
        np.testing.assert_array_equal(scores[sample], probed[-len(sample):])
        winner = int(scores.argmin())
        np.testing.assert_allclose(scores[winner], cpu_score(np.array([winner], np.int32), pool, skips, context)[0],
                                   rtol=3e-6, atol=2e-4)
        cutoff = len(candidates)
        minimum64 = int(np.argmin(probed[:min(64, cutoff)]))
        minimum256 = int(np.argmin(probed[:cutoff]))
        best = float(scores[winner])
        old_cost, last64, last256 = map(float, probed[cutoff:cutoff+3])
        values = {best_label: best, 'baseline': old_cost, 'previous64': last64, 'previous256': last256,
                  'best_of_64': float(probed[minimum64]), 'best_of_256': float(probed[minimum256])}
        row = dict(slice=int(index), instrument=instrument[index], focus=instrument[index] in focus,
                   slice_length=sizes[index], instrument_point=int(location[index]-offsets[instrument[index]]),
                   contexts=usage, loss=values, winning_selector=winner, shortlist_size=cutoff,
                   winners=dict(baseline=int(compare[0]), previous64=int(compare[1]), previous256=int(compare[2]),
                                reranked64=int(candidates[minimum64]), reranked256=int(candidates[minimum256])),
                   sweep_best_matched_by_shortlist=bool(np.isclose(best, probed[minimum256], rtol=3e-6, atol=2e-4)),
                   legal_codes_beating_shortlist=int(np.count_nonzero(scores < probed[minimum256] - 2e-4)),
                   seconds=round(time.monotonic()-start_time, 3))
        if complete:
            assert best <= min(old_cost, last64, last256, probed[minimum256]) + 2e-4
        report['slices'].append(row)
        if args.phrase:
            waves = decode(np.array([candidates[minimum256], winner], np.int32), pool, skips)[:, :sizes[index]]
            takes.append((location[index], *waves))
        if not args.phrase or number % 10 == 0 or number == len(selected):
            print(f'{number}/{len(selected)} slice {int(index)} instrument {instrument[index]}: '
                  f'{usage["sampled_tiles"]} tiles, {best_label} {best:.3f}, best of 256 {probed[minimum256]:.3f}, '
                  f'{row["legal_codes_beating_shortlist"]:,} better selectors, {row["seconds"]:.2f}s', flush=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    if complete:
        rows = report['slices']
        relative_gain = [1-r['loss']['exhaustive']/r['loss']['best_of_256'] if r['loss']['best_of_256'] else 0.
                         for r in rows]
        report['summary'] = dict(selector_evaluations=len(rows)*CODE_COUNT,
                                 slice_wins_outside_shortlist=sum(not r['sweep_best_matched_by_shortlist'] for r in rows),
                                 median_loss_reduction_percent=float(100*np.median(relative_gain)),
                                 max_loss_reduction_percent=float(100*np.max(relative_gain)),
                                 elapsed_slice_seconds=sum(r['seconds'] for r in rows))
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    if args.phrase:
        report['audition'] = dict(phrase_seconds=args.phrase, focused_instruments=sorted(focus),
                                  original_rms=phrase_audio(ids, gains, native, baseline, takes, start, stop,
                                                            rate, args.output.parent, focus_ranges))
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--learned', type=Path, default=ROOT / 'Rhythm-Trace24-Learned')
    parser.add_argument('--nvrtc', type=Path, default=Path('C:/Program Files/Blackmagic Design/DaVinci Resolve/nvrtc64_110_0.dll'))
    parser.add_argument('--slices', type=int, default=12)
    parser.add_argument('--seed', type=int, default=260309)
    parser.add_argument('--context-tiles', type=int, default=0, help='Use 0 for all LED-bypassed playback tiles')
    parser.add_argument('--phrase', nargs=2, type=float, metavar=('START', 'STOP'),
                        help='Exhaustively compare all focused slices heard in a phrase and export level-matched audio')
    parser.add_argument('--selectors', type=int, default=CODE_COUNT, help='Smaller values are for smoke tests only')
    arguments = parser.parse_args()
    if arguments.slices <= 0 or arguments.context_tiles < 0 or not 1 <= arguments.selectors <= CODE_COUNT:
        parser.error('Use a positive slice count, a nonnegative tile limit, and 1 through 2^24 selectors.')
    if arguments.phrase and arguments.selectors != CODE_COUNT:
        parser.error('A listening comparison requires a complete selector sweep.')
    benchmark(arguments)
