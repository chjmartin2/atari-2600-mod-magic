"""Compare perceptual selector searches with a frozen 24-bit trace book."""
import argparse
from dataclasses import replace
import hashlib
import heapq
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
from modmagic.convert import Prepared, SampleSettings, Settings, prepare, save_result, write_wav
from modmagic.module import read_mod, sequence
from modmagic.playback_analysis import advance, indices
from modmagic.shared_vq import build_prepared, compile_shared_events
from validation.build_shared_vq import verify, verify_events
from validation.optimize_vq_codebooks import ListeningPassages, montage, preview, read_wav
from validation.simulate_vq_strides import waveform_snr


WIDTHS = (64, 256)
BAND_EDGES = (0, 250, 500, 900, 1500, 2400, 3600, 5200, 7300)
BAND_WEIGHTS = np.array([.7, .85, 1.05, 1.15, 1.25, 1.3, 1.15, .9, .7], np.float32)
POWER_FLOOR = .015
WINDOWS = (128, 512)


def decode(codes, pool, skips):
    return (pool[codec.addresses(codes, skips)] * ((codes >> 20) + 1)[:, None] >> 4).astype(np.int16)


def playback_weights(reference, events, frames, settings):
    """Compute full-song, gain-squared point weights in one pass over the schedule."""
    weights = [np.zeros(len(p.pcm), np.float64) for p in reference]
    count = samples_per_frame(settings)
    changes = dict(events)
    states = [(0, 0, 0)] * 4
    phases = [0] * 4
    for frame in range(frames):
        for ch, (sid, gain, trigger, step, offset) in changes.get(frame, {}).items():
            states[ch] = sid, gain, step
            if trigger:
                phases[ch] = offset
        for ch, (sid, gain, step) in enumerate(states):
            sample = reference[sid]
            if gain:
                points, valid = indices(phases[ch], step, count, sample)
                np.add.at(weights[sid], points[valid], gain**2)
            phases[ch] = advance(phases[ch], step, count, sample)
    return weights


class Shortlist:
    """Traverse complete paths in cost order using exact suffix minima as bounds."""

    def __init__(self, pool, skips):
        self.pool, self.skips = pool, skips
        self.runs = opt.scaled_runs(pool).reshape(-1, codec.RUN)
        self.waves = self.runs.T.copy()
        self.square = self.waves**2
        self.destinations = []
        self.jumps = []
        src = np.arange(len(self.runs), dtype=np.int32)[:, None]
        for menu in skips:
            ends = (src & ~codec.POOL_MASK) | ((src + codec.RUN + menu) & codec.POOL_MASK)
            self.destinations.append(ends)
            self.jumps.append(self.runs[ends, 0] - self.runs[src, -1])

    def for_batch(self, data, start, stop, baseline, lengths):
        target, weight = data.target[start:stop], data.weights[start:stop]
        emission = []
        for point in range(0, codec.BLOCK, codec.RUN):
            region = slice(point, point + codec.RUN)
            w, x = weight[:, region], target[:, region]
            emission.append(w @ self.square - 2 * (w * x) @ self.waves)
        for row in range(stop - start):
            join_costs = []
            for j, jump in enumerate(self.jumps):
                point = (j + 1) * codec.RUN
                desired = target[row, point] - target[row, point - 1]
                scale = opt.JOIN_WEIGHT * min(weight[row, point], weight[row, point - 1])
                join_costs.append(scale * (jump - desired)**2)
            yield self.for_slice([run[row] for run in emission], join_costs,
                                 int(baseline[start+row]), int(lengths[start+row]))

    def for_slice(self, emission, join_costs, baseline, length):
        suffix = [None, None, None, emission[3]]
        path = [None] * 3
        for j in (2, 1, 0):
            cost = join_costs[j] + suffix[j+1][self.destinations[j]]
            path[j] = cost.argmin(1)
            suffix[j] = emission[j] + cost.min(1)

        def seed_code(root):
            position, skips = root, 0
            for j, choices in enumerate(path):
                choice = int(choices[position])
                skips |= choice << (3*j)
                position = self.destinations[j][position, choice]
            return ((root // codec.POOL_SIZE) << 20) | (skips << 11) | (root & codec.POOL_MASK)

        codes = []
        seen = set()

        def add(code):
            waveform = decode(np.array([code], np.int32), self.pool, self.skips)[0, :length].tobytes()
            if waveform not in seen:
                seen.add(waveform)
                codes.append(code)

        add(baseline)
        order = np.argsort(suffix[0], kind='stable')
        # The best complete path from each gain and each pool octant keeps the
        # initial shortlist from collapsing to variants of a single waveform.
        gain_roots = suffix[0].reshape(16, -1).argmin(1) + np.arange(16) * codec.POOL_SIZE
        octants = (order & codec.POOL_MASK) // (codec.POOL_SIZE // 8)
        _, first = np.unique(octants, return_index=True)
        for root in sorted(set(gain_roots) | set(order[first]), key=lambda p: (suffix[0][p], p)):
            add(seed_code(int(root)))

        roots = iter(order.tolist())
        root = next(roots, None)
        queue = []
        expanded = 0
        while len(codes) < max(WIDTHS) and (root is not None or queue) and expanded < 16384:
            if root is not None and (not queue or suffix[0][root] <= queue[0][0]):
                position = start = root
                j, prefix, spent = 0, 0, 0.
                root = next(roots, None)
            else:
                _, j, start, prefix, position, spent = heapq.heappop(queue)
            expanded += 1
            if j == 3:
                add(((start // codec.POOL_SIZE) << 20) | (prefix << 11) | (start & codec.POOL_MASK))
                continue
            cost = spent + float(emission[j][position])
            ends = self.destinations[j][position]
            partials = cost + join_costs[j][position].astype(np.float64)
            bounds = partials + suffix[j+1][ends]
            for k in range(8):
                heapq.heappush(queue, (bounds[k], j+1, start, prefix | (k << (3*j)),
                                       int(ends[k]), partials[k]))
        return np.asarray(codes, np.int32)


def quantize(raw):
    return ((raw >> 10).clip(-8, 7)).astype(np.int8)


class BandWindows:
    def __init__(self, length, rate):
        self.length = length
        self.hop = length // 2
        self.window = np.hanning(length).astype(np.float32)
        self.scale = 2 / (length * np.sum(self.window**2))
        self.bins = np.searchsorted(np.fft.rfftfreq(length, 1/rate), BAND_EDGES)
        self.bins[0] = 1  # Exclude the DAC's DC bin.

    def db(self, frames):
        signal = frames * self.window
        fft = np.fft.rfft(signal, axis=-1)
        power = fft.real**2 + fft.imag**2
        return 10 * np.log10(np.add.reduceat(power, self.bins, axis=-1) * self.scale + POWER_FLOOR)

    def loss(self, frames, reference_db):
        return np.sum((self.db(frames) - reference_db)**2 * BAND_WEIGHTS, axis=(-1, -2))


class PlaybackScore:
    """Score a substituted slice at every mapped use, including adjacent audio."""

    def __init__(self, clips, reference, slice_ids, slice_points):
        if any(enabled.any() for enabled in clips.filters):
            raise ValueError('Choose search and log-power measurement passages with the LED filter bypassed.')
        # Align each passage to the STFT grids and leave enough silence that
        # its filter windows never see the next passage.
        ids, gains, focus_gains = [], [], []
        self.regions = []
        offset = 0
        for points, gain, focus, warmup in zip(clips.ids, clips.gains, clips.focus_gains, clips.warmup):
            size = len(points) - warmup
            gap = (-size % 512) + 512
            self.regions.append((offset, offset + size))
            offset += size + gap
            ids.append(np.pad(points[warmup:], ((0, gap), (0, 0))))
            gains.append(np.pad(gain[warmup:], ((0, gap), (0, 0))))
            focus_gains.append(np.pad(focus[warmup:], ((0, gap), (0, 0))))
        self.ids = np.concatenate(ids)
        self.gains = np.stack([np.concatenate(gains), np.concatenate(focus_gains)])
        self.reference = self.mix(reference)
        self.rate = clips.rate
        self.windows = [BandWindows(n, clips.rate) for n in WINDOWS]
        self.ref_db = [window.db(np.lib.stride_tricks.sliding_window_view(
            self.reference, window.length, axis=1)[:, ::window.hop]) for window in self.windows]
        self.norm = np.maximum(np.mean(self.reference.astype(np.float32)**2, axis=1), .2)
        times, channels = np.nonzero(self.gains[0])
        read_ids = self.ids[times, channels]
        valid_reads = slice_ids[read_ids] >= 0
        times, channels, read_ids = (arr[valid_reads] for arr in (times, channels, read_ids))
        slices = slice_ids[read_ids]
        order = np.argsort(slices, kind='stable')
        self.times = times[order].astype(np.int32)
        self.channels = channels[order]
        self.points = slice_points[read_ids[order]]
        self.bounds = np.searchsorted(slices[order], np.arange(slice_ids.max()+2))

    def raw(self, pcm):
        return (pcm[self.ids][None] * self.gains.astype(np.int32)).sum(axis=2, dtype=np.int32)

    def mix(self, pcm):
        return quantize(self.raw(pcm))

    def metrics(self, pcm):
        actual = self.mix(pcm)
        return {track: {f'{round(n * 1000 / self.rate)}ms_log_power_rmse_db': float(np.sqrt(np.mean(
            (window.db(np.lib.stride_tricks.sliding_window_view(actual[i], n)[::window.hop]) - ref[i])**2)))
                for n, window, ref in zip(WINDOWS, self.windows, self.ref_db)}
                for i, track in enumerate(('mix', 'focus'))}

    def choose(self, raw, dac, index, candidates, incumbent):
        left, right = self.bounds[index:index+2]
        times = self.times[left:right]
        points = self.points[left:right]
        if not len(times):
            return 0
        channels = self.channels[left:right]
        gains = self.gains[:, times, channels]
        changed, inverse = np.unique(times, return_inverse=True)
        differential = (candidates[:, points] - incumbent[points]).astype(np.int32)
        # A slice can be active on multiple channels at the same scanline.
        unique = len(changed) == len(times)
        scores = np.zeros(len(candidates), np.float64)
        patches = []
        for track, track_weight in enumerate((1., 1.5)):
            if not gains[track].any():
                patches.append(None)
                continue
            delta = differential * gains[track]
            if not unique:
                accumulated = np.zeros((len(candidates), len(changed)), np.int32)
                np.add.at(accumulated, (slice(None), inverse), delta)
                delta = accumulated
            q = quantize(raw[track, changed] + delta)
            patches.append(delta)
            diff = q - dac[track, changed]
            if not diff.any():
                continue
            ref = self.reference[track]
            weight = track_weight / self.norm[track]
            scores += 3 * weight * np.sum((q - ref[changed]).astype(np.float32)**2, axis=1)
            # First-difference error includes both sides of any altered region.
            edges = np.unique(np.concatenate((changed, changed + 1)))
            edges = edges[(edges > 0) & (edges < len(ref))]
            if len(edges):
                error = (dac[track, edges] - dac[track, edges-1]) - (ref[edges] - ref[edges-1])
                joined = np.pad(diff, ((0, 0), (0, 1)))
                neighbors = np.stack((edges, edges-1))
                pos = np.searchsorted(changed, neighbors)
                pos[changed[np.minimum(pos, len(changed)-1)] != neighbors] = -1
                edge_diff = joined[:, pos[0]] - joined[:, pos[1]]
                scores += weight * np.sum((edge_diff + error).astype(np.float32)**2, axis=1)
            for window, ref_db in zip(self.windows, self.ref_db):
                starts = np.unique(np.concatenate((changed // window.hop, changed // window.hop - 1)))
                starts = starts[(starts >= 0) & (starts < ref_db.shape[1])]
                grid = starts[:, None]*window.hop + np.arange(window.length)
                loc = np.searchsorted(changed, grid)
                valid = (loc < len(changed)) & (changed[np.minimum(loc, len(changed)-1)] == grid)
                loc[~valid] = len(changed)
                reference_db = ref_db[track, starts]
                base_frames = dac[track, grid]
                diff_with_zeros = np.pad(diff, ((0, 0), (0, 1)))
                batch = max(1, 1_000_000 // max(1, grid.size))
                for beg in range(0, len(candidates), batch):
                    sl = slice(beg, beg + batch)
                    altered = base_frames + diff_with_zeros[sl, loc]
                    scores[sl] += (track_weight * window.hop / (2 * len(BAND_WEIGHTS))) * window.loss(
                        altered, reference_db)
        chosen = int(scores.argmin())
        if scores[chosen] >= scores[0] - 1e-6:
            return 0
        for track, delta in enumerate(patches):
            if delta is not None:
                raw[track, changed] += delta[chosen]
                dac[track, changed] = quantize(raw[track, changed])
        return chosen


def utilization(codes, lengths, pool, skips, ids, weights):
    addresses = codec.addresses(codes, skips)
    live = np.arange(codec.BLOCK) < lengths[:, None]
    weighted = weights > 0

    def count(values, size):
        return np.bincount(values.ravel(), minlength=size).tolist()

    def tally(selected):
        values = codes[selected]
        return dict(slices=len(values), distinct_selectors=len(np.unique(values)),
                    starts=count(values & codec.POOL_MASK, codec.POOL_SIZE),
                    gains=count(values >> 20, 16),
                    skips=[count((values >> (11+3*j)) & 7, 8) for j in range(3)],
                    skip_combinations=count((values >> 11) & 511, 512),
                    start_skip_paths=len(np.unique(values & ((1 << 20) - 1))),
                    by_instrument={str(sid): int(np.count_nonzero(selected & (ids == sid))) for sid in np.unique(ids)})

    groups = dict(stored=tally(np.ones(len(codes), bool)), played=tally(weighted.any(axis=1)))
    groups['pool_reads'] = count(addresses[live], codec.POOL_SIZE)
    groups['played_pool_points'] = count(addresses[weighted], codec.POOL_SIZE)
    groups['distinct_decoded_slices'] = len({wave[:length].tobytes() for wave, length in
                                             zip(decode(codes, pool, skips), lengths)})
    groups['per_instrument'] = {}
    for sid in np.unique(ids):
        selected = (ids == sid)
        values = codes[selected]
        groups['per_instrument'][str(sid)] = dict(
            slices=len(values), distinct_selectors=len(np.unique(values)),
            distinct_starts=len(np.unique(values & codec.POOL_MASK)),
            distinct_gains=len(np.unique(values >> 20)),
            distinct_skip_combinations=len(np.unique((values >> 11) & 511)),
            gains=count(values >> 20, 16),
            skips=[count((values >> (11+3*j)) & 7, 8) for j in range(3)])
    return groups


def run_search(score, baseline_pcm, codes, candidates, pool, skips, locations, lengths, width):
    result = codes.copy()
    changed_ranks = []
    pcm = baseline_pcm.copy()
    raw = score.raw(pcm)
    dac = quantize(raw)
    active = np.flatnonzero(np.diff(score.bounds))
    started = time.monotonic()
    for i, index in enumerate(active):
        trial = candidates[index][:width]
        region = slice(locations[index], locations[index] + lengths[index])
        waves = decode(trial, pool, skips)
        chosen = score.choose(raw, dac, index, waves, pcm[region])
        if chosen:
            pcm[region] = waves[chosen, :lengths[index]]
            result[index] = trial[chosen]
            changed_ranks.append(chosen + 1)
        if (i+1) % 100 == 0:
            print(f'{width}: scored {i+1}/{len(active)}, changed {len(changed_ranks)}, '
                  f'{time.monotonic()-started:.1f}s', flush=True)
    np.testing.assert_array_equal(raw, score.raw(pcm))
    return result, dict(active_slices=len(active), changed_slices=len(changed_ranks),
                        selected_shortlist_positions=changed_ranks,
                        elapsed_seconds=time.monotonic()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--book-run', type=Path, default=ROOT / 'Rhythm-Trace24-Learned')
    parser.add_argument('--compared-run', type=Path, default=ROOT / 'Rhythm-Auto-Codebook-Comparison')
    parser.add_argument('--mod', type=Path, default=ROOT / 'examples/Rhythm_is_a_dancer.mod')
    parser.add_argument('--verify-seconds', type=float, default=4.)
    args = parser.parse_args()
    output = args.output
    old_report = json.loads((args.book_run / 'report.json').read_text())
    setup = json.loads((args.compared_run / 'report.json').read_text())
    mod = read_mod(args.mod)
    source_hash = hashlib.sha256(args.mod.read_bytes()).hexdigest()
    if source_hash != setup['source_sha256'] or source_hash != old_report['source_sha256']:
        raise ValueError('The input MOD differs from the archived comparison.')
    output.mkdir(parents=True, exist_ok=False)
    settings = Settings(**setup['settings'])
    focus = set(setup['focus_instruments'])
    used = setup['used_instruments']
    timeline = sequence(mod)
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    options = [replace(SampleSettings(**o), codec='pcm', bits=8, divide=1, tail_limit=0, vq_usage=False)
               for o in setup['sample_settings']]
    reference = [blank] + [prepare(s, o, settings.filter) if sid in used else blank
                           for sid, (s, o) in enumerate(zip(mod.samples, options), 1)]
    compiled = compile_shared_events(timeline, reference, settings, 256)
    _, events, frames, _, _ = compiled
    switches = led_filter.schedule(timeline, settings, frames)
    rate = round(sample_rate(settings))
    end = frames * samples_per_frame(settings)

    def ranges(starts):
        return [(round(t*rate), min(end, round((t+setup['clip_seconds'])*rate))) for t in starts]

    training = ListeningPassages(reference, events, frames, settings, ranges(setup['passage_starts']), focus, switches)
    holdout = ListeningPassages(reference, events, frames, settings, ranges(setup['holdout']['starts']), focus, switches)
    reference_pcm = np.concatenate([p.pcm for p in reference])
    slice_ids = np.full(len(reference_pcm), -1, np.int32)
    slice_points = np.zeros(len(reference_pcm), np.int16)
    locations, lengths, instruments = [], [], []
    spans = {}
    for sid in used:
        offset = training.offsets[sid]
        n = len(reference[sid].pcm)
        start = len(locations)
        for point in range(0, n, codec.BLOCK):
            length = min(codec.BLOCK, n-point)
            at = offset + point
            slice_ids[at:at+length] = len(locations)
            slice_points[at:at+length] = np.arange(length)
            locations.append(at)
            lengths.append(length)
            instruments.append(sid)
        spans[sid] = slice(start, len(locations))
    lengths, instruments = np.asarray(lengths), np.asarray(instruments)
    book = (args.book_run / 'global-trace-book.dat').read_bytes()
    (output / 'global-trace-book.dat').write_bytes(book)
    pool = np.frombuffer(book, dtype=np.int8, count=codec.POOL_SIZE).astype(np.int16)
    skips = np.frombuffer(book, dtype='<u2', offset=codec.POOL_SIZE).reshape(3, 8).astype(np.int32)
    codes = np.load(args.book_run / 'selectors.npy', allow_pickle=False)
    assert len(codes) == len(lengths)

    def prepared(values):
        samples = list(reference)
        for sid, span in spans.items():
            sample = reference[sid]
            payload = book + codec.pack_codes(values[span])
            samples[sid] = replace(sample, pcm=codec.decode(payload, len(sample.pcm)),
                                   packed=payload, bits=codec.FORMAT)
        return samples

    baseline = prepared(codes)
    baseline_pcm = np.concatenate([p.pcm for p in baseline])
    search = PlaybackScore(training, reference_pcm, slice_ids, slice_points)
    held = PlaybackScore(holdout, reference_pcm, slice_ids, slice_points)
    active = np.flatnonzero(np.diff(search.bounds))
    print(f'Search passages cover {len(active)}/{len(codes)} slices', flush=True)
    weights = playback_weights(reference, events, frames, settings)
    data = opt.Training.from_samples([(p.pcm, weights[sid], 2.6 if sid in focus else 1.)
                                      for sid in used for p in [reference[sid]]])
    for mapping, clips in ((search, training), (held, holdout)):
        rendered = mapping.mix(baseline_pcm)
        for i, track in enumerate(clips.render(baseline)):
            for (a, b), expected in zip(mapping.regions, track, strict=True):
                np.testing.assert_array_equal(rendered[i, a:b], expected)

    shortlist = Shortlist(pool, skips)
    candidates = {}
    selected = opt.Training(data.target[active], data.weights[active])
    active_codes, active_lengths = codes[active], lengths[active]
    started = time.monotonic()
    for a in range(0, len(active), 16):
        b = min(a+16, len(active))
        for index, trial in zip(active[a:b], shortlist.for_batch(selected, a, b, active_codes, active_lengths), strict=True):
            candidates[index] = trial
        if (a//16+1) % 12 == 0:
            print(f'Shortlists: {b}/{len(active)} in {time.monotonic()-started:.1f}s', flush=True)
    sizes = np.asarray([len(c) for c in candidates.values()])
    report = dict(source_sha256=source_hash, frozen_book_sha256=hashlib.sha256(book).hexdigest(),
                  pool_bytes=codec.POOL_SIZE, book_bytes=len(book), selectors=len(codes), legal_selectors=1 << 24,
                  skip_menus=((skips+1024) % 2048 - 1024).tolist(), focus_instruments=sorted(focus),
                  search_starts_seconds=setup['passage_starts'], holdout_starts_seconds=setup['holdout']['starts'],
                  passage_seconds=setup['clip_seconds'], fft_lengths=list(WINDOWS), band_boundaries_hz=BAND_EDGES,
                  band_weights=BAND_WEIGHTS.tolist(), power_floor=POWER_FLOOR,
                  shortlist_actual_sizes={str(n): int(np.count_nonzero(sizes == n)) for n in np.unique(sizes)},
                  trials={})
    native = preview(timeline, settings, reference, events, frames)
    full_base = read_wav(args.book_run / '02-global-trace-full.wav', rate)
    np.testing.assert_array_equal(preview(timeline, settings, baseline, events, frames), full_base)
    write_wav(output / '00-native-holdout-mix.wav', montage(native, holdout.ranges, rate), rate)

    def focus_wav(name, group):
        buffer = [np.pad(x.astype(np.int16) * 3500, (0, rate // 2)) for x in group]
        write_wav(output / name, np.concatenate(buffer), rate)

    focus_wav('00-native-holdout-focus.wav', holdout.reference[1])
    for label, width in [('01-baseline', None), ('02-shortlist64', 64), ('03-shortlist256', 256)]:
        print(f'Running {label}', flush=True)
        choices, stats = (run_search(search, baseline_pcm, codes, candidates, pool, skips, locations, lengths, width)
                          if width else (codes, dict(changed_slices=0)))
        samples = prepared(choices)
        pcm = np.concatenate([p.pcm for p in samples])
        full = preview(timeline, settings, samples, events, frames) if width else full_base
        np.save(output / f'{label}-selectors.npy', choices, allow_pickle=False)
        write_wav(output / f'{label}-holdout-mix.wav', montage(full, holdout.ranges, rate), rate)
        write_wav(output / f'{label}-search-mix.wav', montage(full, training.ranges, rate), rate)
        focus_wav(f'{label}-holdout-focus.wav', holdout.render(samples)[1])
        focus_wav(f'{label}-search-focus.wav', training.render(samples)[1])
        write_wav(output / f'{label}-full.wav', full, rate)
        stats.update(full_song_snr_db=waveform_snr(native, full),
                     search=training.measure(samples), holdout=holdout.measure(samples),
                     search_log_power=search.metrics(pcm), holdout_log_power=held.metrics(pcm),
                     utilization=utilization(choices, lengths, pool, skips, instruments, data.weights),
                     focus_slices_changed=int(np.count_nonzero((choices != codes) & np.isin(instruments, list(focus)))))
        report['trials'][label] = stats
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        if width:
            result = build_prepared(mod, timeline, settings, options, samples, compiled,
                                    old_report['cartridge']['graphics_reserve_bytes'])
            render, checks = verify(result, args.verify_seconds)
            np.testing.assert_array_equal(render, full)
            checks.update(verify_events(result))
            stats['cartridge'] = dict(result.report['shared_vq'], used_bytes=result.report['used_bytes'],
                                      event_bytes=result.report['event_bytes'], arm_bytes=result.report['arm_bytes'],
                                      rom_bytes=len(result.rom), verification=checks)
            save_result(result, output / f'{label}-Rhythm.bin')
            (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        print(f'{label}: SNR {stats["full_song_snr_db"]:.3f}; holdout {stats["holdout_log_power"]}', flush=True)


if __name__ == '__main__':
    main()
