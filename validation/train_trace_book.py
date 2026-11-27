"""Train and compare fixed-size Trace24 books with CUDA path reassignment."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from dataclasses import replace
from modmagic import led_filter, trace_codec as codec, trace_optimizer as opt
from modmagic.audio import sample_rate, samples_per_frame
from modmagic.convert import Prepared, SampleSettings, Settings, prepare, save_result, write_wav
from modmagic.module import read_mod, sequence
from modmagic.shared_vq import build_prepared, compile_shared_events
from validation.build_shared_vq import verify, verify_events
from validation.optimize_vq_codebooks import ListeningPassages, preview
from validation.reselect_trace import Shortlist, decode, quantize, utilization
from validation.simulate_vq_strides import waveform_snr
from validation.trace_exhaustive import Cuda, playback_reads
from validation.trace_multiscale import PhraseScore, optimize_phrase
from validation.trace_book_search import search_book


NVRTC = Path('C:/Program Files/Blackmagic Design/DaVinci Resolve/nvrtc64_110_0.dll')
STATES = 16*codec.POOL_SIZE


class TrainerCuda(Cuda):
    def __init__(self, library):
        super().__init__(library, source_path=Path(__file__).with_suffix('.cu'), entry='emissions')
        self.extend = self.function('extend')
        self.best = self.function('select_best')
        self.jump = self.function('jump_cost')

    def download(self, output, device):
        self.call('cuMemcpyDtoH_v2', c.c_void_p(output.ctypes.data), device, c.c_size_t(output.nbytes))

    def upload(self, device, array):
        self.call('cuMemcpyHtoD_v2', device, c.c_void_p(array.ctypes.data), c.c_size_t(array.nbytes))

    def assign(self, data, pool, skips, transforms=None, *, extended=False, enabled=0xffff,
               separate_modes=False):
        batch = min(48, len(data.target))
        states = np.empty((batch, 4, STATES), np.float32)
        paths = np.empty((batch, 3, STATES), np.int32)
        result = np.empty((len(data.target), 16) if separate_modes else len(data.target), np.int32)
        table = (np.repeat(np.arange(1,17,dtype=np.int32)[:,None],4,axis=1) if transforms is None
                 else np.asarray(transforms,np.int32))
        reverse = c.c_int(sum(1<<mode for mode in codec.reverse_modes(extended)) if transforms is not None else 0)
        stride = c.c_int(extended)
        allowed = c.c_int(enabled)
        with self.buffers(np.empty((batch, codec.BLOCK), np.float32),
                          np.empty((batch, codec.BLOCK), np.float32), np.asarray(pool, np.int32),
                          np.asarray(skips, np.int32), table, states, paths, np.empty_like(result[:batch])) as buffers:
            target, weights, values, jumps, scales, work, route, output = buffers
            for first in range(0, len(result), batch):
                region = slice(first, first+batch)
                self.upload(target, data.target[region])
                self.upload(weights, data.weights[region])
                size = len(data.target[region])
                n = c.c_int(size)
                self.run(self.kernel, (STATES//128, size*4), 128,
                         [target, weights, values, scales, reverse, stride, allowed, n, work])
                for part in (2, 1, 0):
                    self.run(self.extend, size*STATES//256, 256,
                             [target, weights, values, jumps, scales, reverse, stride, n, c.c_int(part), work, route])
                grid = (size, 16) if separate_modes else size
                self.run(self.best, grid, 256, [work, route, c.c_int(separate_modes), output])
                self.download(result[region], output)
        return result

    def skip_costs(self, data, pool, skips, codes, join, transforms=None):
        starts = np.ascontiguousarray(codec.addresses(codes, skips)[:, ::codec.RUN], dtype=np.int32)
        modes = codes >> 20
        if transforms is None:
            gains = np.repeat((modes+1)[:, None], 4, axis=1)
        else:
            gains = np.asarray(transforms, np.int32)[modes]
            backwards = modes == codec.REVERSE_MODE
            x, w = data.target.copy(), data.weights.copy()
            x[backwards], w[backwards] = x[backwards, ::-1], w[backwards, ::-1]
            data = opt.Training(x, w)
        costs = np.empty((len(codes), codec.POOL_SIZE), np.float32)
        with self.buffers(data.target, data.weights, np.asarray(pool, np.int32), starts, gains, costs) as buffers:
            self.run(self.jump, costs.size//128, 128,
                     [*buffers[:-1], c.c_int(join), c.c_int(len(codes)), buffers[-1]])
            self.download(costs, buffers[-1])
        return costs


def pick_menu(costs, menu, sweeps=2):
    menu = list(menu)
    for _ in range(sweeps):
        best, slot, value = float(costs[:, menu].min(1).sum(dtype=np.float64)), None, None
        for index in range(8):
            others = menu[:index]+menu[index+1:]
            remaining = costs[:, others].min(1)
            options = np.minimum(remaining[:, None], costs).sum(0, dtype=np.float64)
            options[others] = np.inf
            proposed = int(options.argmin())
            if options[proposed]+1e-9 < best:
                best, slot, value = options[proposed], index, proposed
        if slot is None:
            break
        menu[slot] = value
    return tuple(menu)


def synthesized(rng):
    """Generate starts from smooth vowels, pulses, attacks, and noise."""
    time_axis = np.arange(codec.RUN, dtype=np.float64)
    harmonics = np.arange(1, 11, dtype=np.float64)[:, None]
    waves = [np.zeros(codec.RUN)]
    for index in range(codec.POOL_SIZE//codec.RUN-1):
        period = np.geomspace(6, 96, 11)[index % 11] * rng.uniform(.91, 1.09)
        phase = 2*np.pi*(time_axis/period+rng.random())
        style = index % 4
        if style == 0:
            center = rng.choice([2., 3.5, 5.])
            resonance = np.exp(-.5*((harmonics-center)/1.1)**2)
            wave = np.sum(np.sin(harmonics*phase)*(resonance+.25/harmonics), axis=0)
        elif style == 1:
            wave = np.sum(np.sin(harmonics*phase)*np.sin(harmonics*rng.uniform(.25, 1.45))/harmonics, axis=0)
        elif style == 2:
            wave = np.sin(phase*(1+time_axis*rng.uniform(-.006,.014)))*np.exp(-time_axis/rng.uniform(10, 40))
        else:
            noise = rng.normal(0, 1, codec.RUN+6)
            wave = np.convolve(noise, rng.choice(([1.,2.,3.,4.,3.,2.,1.], [-1.,-1.,0.,4.,0.,-1.,-1.])), 'valid')
        waves.append(wave*112/max(np.max(abs(wave)), 1e-6))
    return np.pad(np.rint(np.concatenate(waves)).astype(np.int16), (0, codec.POOL_SIZE % codec.RUN))


def paired_proposals(data, pool, skips, codes, rng):
    waves, _ = opt.reconstruction(data, pool, skips, codes)
    miss = np.sum(data.weights*(waves-data.target)**2, axis=1)
    difficult = np.argsort(miss)[-128:]
    for index in rng.choice(difficult, 8, replace=False):
        join = int(rng.integers(3))
        base = codec.addresses(codes[index:index+1], skips)[0, join*codec.RUN]
        # Plant a normalized run from a poor match and make it reachable
        # through a new skip from the preceding run.
        start = int(rng.integers(codec.POOL_SIZE))
        raw = data.target[index, (join+1)*codec.RUN:(join+2)*codec.RUN]
        scale = min(4., 112/max(float(np.max(abs(raw))), 1.))
        proposed = pool.copy()
        proposed[(start+np.arange(codec.RUN))&codec.POOL_MASK] = np.rint(raw*scale).clip(-128, 127)
        uses = np.bincount((codes >> (11+3*join)) & 7, minlength=8)
        slot = int(uses.argmin())
        offset = (start-int(base)-codec.RUN)&codec.POOL_MASK
        if offset in skips[join]:
            continue
        new = list(skips)
        new[join] = skips[join][:slot]+(offset,)+skips[join][slot+1:]
        yield proposed, tuple(new)


def fit(gpu, data, initial, skips, rng, name, passes, progress):
    pool = initial.copy()
    codes = gpu.assign(data, pool, skips)
    _, loss = opt.reconstruction(data, pool, skips, codes)
    progress(pool, skips, codes, loss, 'seed')
    probe = np.sort(rng.choice(np.flatnonzero(data.weights.any(1)), 896, replace=False))
    subset = opt.Training(data.target[probe], data.weights[probe])
    for i in range(passes):
        refit = opt.refit_pool(data, pool, skips, codes)
        refit = opt.refine_pool_joins(data, refit, skips, codes)
        fresh = gpu.assign(data, refit, skips)
        _, value = opt.reconstruction(data, refit, skips, fresh)
        if value < loss:
            pool, codes, loss = refit, fresh, value
        join = i % 3
        cost = gpu.skip_costs(data, pool, skips, codes, join)
        menu = pick_menu(cost, skips[join])
        if menu != skips[join]:
            new = skips[:join]+(menu,)+skips[join+1:]
            fresh = gpu.assign(data, pool, new)
            _, value = opt.reconstruction(data, pool, new, fresh)
            if value < loss:
                skips, codes, loss = new, fresh, value
        accepted = 0
        if (i+1)%3 == 0:
            candidates = []
            for p, menu in paired_proposals(data, pool, skips, codes, rng):
                guessed = gpu.assign(subset, p, menu)
                _, estimate = opt.reconstruction(subset, p, menu, guessed)
                candidates.append((estimate, p, menu))
            for _, p, menu in sorted(candidates, key=lambda x: x[0])[:3]:
                fresh = gpu.assign(data, p, menu)
                p = opt.refit_pool(data, p, menu, fresh)
                fresh = gpu.assign(data, p, menu)
                _, value = opt.reconstruction(data, p, menu, fresh)
                if value < loss:
                    pool, skips, codes, loss = p, menu, fresh, value
                    accepted += 1
        print(f'{name} pass {i+1}/{passes}: {loss:.6f}, paired proposals accepted {accepted}', flush=True)
        progress(pool, skips, codes, loss, f'pass {i+1}', accepted)
    return pool, skips, codes


def compare(args, report, save_report, books, data, mod, timeline, settings, options, used,
            focus, reference, compiled, switches, rate, offsets, ids, gains, tune_ranges, held_ranges):
    _, events, frames, _, _ = compiled
    native = np.concatenate([p.pcm for p in reference]).astype(np.int32)
    focus_ranges = np.zeros(len(native), bool)
    locations, sizes, instruments, spans = [], [], [], {}
    for sid in used:
        offset, size = offsets[sid], len(reference[sid].pcm)
        first = len(sizes)
        for point in range(0, size, codec.BLOCK):
            locations.append(offset+point)
            sizes.append(min(codec.BLOCK, size-point))
            instruments.append(sid)
        spans[sid] = slice(first, len(sizes))
        if sid in focus:
            focus_ranges[offset:offset+size] = True
    locations, sizes, instruments = map(np.asarray, (locations, sizes, instruments))

    def prepare_book(values):
        pool, skips, codes = values
        book = codec.make_book(pool.astype(np.int8).tobytes(), skips)
        prepared = list(reference)
        for sid, span in spans.items():
            p = reference[sid]
            payload = book+codec.pack_codes(codes[span])
            prepared[sid] = replace(p, pcm=codec.decode(payload, len(p.pcm)), packed=payload, bits=codec.FORMAT)
        return prepared

    samples = {name: prepare_book(book) for name, book in books.items()}
    backing = np.concatenate([p.pcm for p in samples['current']]).astype(np.int32)
    # Share the backing in the vocal audition so the only variable is the
    # pool available to the focused instruments. The ROMs use their own books.
    tune_ids = np.concatenate([np.pad(ids[a:b], ((0, 512), (0, 0))) for a,b in tune_ranges])
    tune_gain = np.concatenate([np.pad(gains[a:b], ((0, 512), (0, 0))) for a,b in tune_ranges])
    scorer = PhraseScore(tune_ids, tune_gain, focus_ranges, native, backing, rate)
    reads = np.unique(tune_ids[tune_gain != 0])
    active = np.unique(np.searchsorted(locations, reads[focus_ranges[reads]], side='right')-1)
    if not len(active):
        raise ValueError('No focused instrument reads in the tuning passages.')
    select_data = opt.Training(data.target[active], data.weights[active])
    selected_sizes = sizes[active]
    held = ListeningPassages(reference, events, frames, settings, held_ranges, focus, switches)
    native_full = preview(timeline, settings, reference, events, frames)
    auditions = {'reference': np.where(focus_ranges, native, backing)}
    for name, (pool, skips, initial) in books.items():
        print(f'{name}: same perceptual selection on {len(active)} slices', flush=True)
        lists = {}
        shortlist = Shortlist(pool, skips)
        # Reuse the full waveform trellis and identical diverse shortlist for
        # each book. The playback scorer sees the same two tuning excerpts.
        for first in range(0, len(active), 16):
            stop = min(first+16, len(active))
            for index, candidates in zip(active[first:stop], shortlist.for_batch(
                    select_data, first, stop, initial[active], selected_sizes), strict=True):
                lists[int(index)] = candidates
        initial_pcm = np.concatenate([p.pcm for p in samples[name]]).astype(np.int32)
        choices, history = optimize_phrase(scorer, np.where(focus_ranges, initial_pcm, backing),
                                           pool, skips, lists, locations, sizes,
                                           {int(i): int(initial[i]) for i in active})
        codes = initial.copy()
        for index, choice in choices.items():
            codes[index] = choice
        chosen = prepare_book((pool, skips, codes))
        pcm = np.concatenate([p.pcm for p in chosen]).astype(np.int32)
        auditions[name] = np.where(focus_ranges, pcm, backing)
        full = preview(timeline, settings, chosen, events, frames)
        rom = build_prepared(mod, timeline, settings, options, chosen, compiled, 1280)
        checked, checks = verify(rom, args.verify_seconds)
        np.testing.assert_array_equal(checked, full)
        checks.update(verify_events(rom))
        report['validation'][name] = dict(waveform_fit=opt.reconstruction(data,pool,skips,initial)[1],
                                           tune_multiscale=history, full_snr_db=waveform_snr(native_full,full),
                                           holdout=held.measure(chosen),
                                           pool_bytes_changed=int(np.count_nonzero(pool!=books['current'][0])),
                                           skip_entries_changed=int(np.count_nonzero(np.asarray(skips)!=books['current'][1])),
                                           playback=utilization(codes,sizes,pool,skips,instruments,data.weights),
                                           rom=dict(rom.report['shared_vq'], **checks, size=len(rom.rom)))
        np.save(args.output/f'{name}-selectors.npy',codes,allow_pickle=False)
        save_result(rom,args.output/f'Rhythm-{name}-Trace24.bin')
        save_report()
        print(f'{name} full SNR {report["validation"][name]["full_snr_db"]:.3f} dB', flush=True)
    # One held-out phrase with the same accompaniment in each take and in the
    # reference. Another set of mixes is available from the full ROMs.
    a,b = held_ranges[-1]
    metric = PhraseScore(ids[a:b], gains[a:b], focus_ranges, native, backing, rate)
    evaluation = {}
    for name, pcm in auditions.items():
        raw = metric.raw(pcm)
        evaluation[name] = dict(score=metric.objective(raw), parts=metric.metric(raw))
        q = quantize(raw).astype(np.float64)
        q -= q.mean(axis=-1,keepdims=True)
        for track, label in enumerate(('mix','focus')):
            scale = min(4000/np.sqrt(np.mean(q[track]**2)), 28000/np.max(abs(q[track])))
            write_wav(args.output/f'{label}-{name}.wav', np.rint(q[track]*scale).astype(np.int16), rate)
    report['same_backing_holdout'] = dict(start=held_ranges[-1][0]/rate, versions=evaluation)
    save_report()


def run(args):
    learned = ROOT / 'Rhythm-Trace24-Learned'
    setup = json.loads((ROOT / 'Rhythm-Auto-Codebook-Comparison/report.json').read_text())
    book_path = args.deep_from or learned / 'global-trace-book.dat'
    input_book = book_path.read_bytes()
    if len(input_book) != codec.HEADER:
        raise ValueError('The starting book must have the Trace24 layout.')
    old_pool = np.frombuffer(input_book, np.int8, count=codec.POOL_SIZE).astype(np.int16)
    old_skips = tuple(map(tuple, np.frombuffer(input_book, '<u2', offset=codec.POOL_SIZE).reshape(3, 8).astype(int).tolist()))
    mod = read_mod(args.mod)
    source_hash = hashlib.sha256(args.mod.read_bytes()).hexdigest()
    if source_hash != setup['source_sha256']:
        raise ValueError('The source differs from the archived comparison.')
    timeline = sequence(mod)
    settings = Settings(**setup['settings'])
    used, focus = setup['used_instruments'], set(setup['focus_instruments'])
    options = [replace(SampleSettings(**o), codec='pcm', bits=8, divide=1, tail_limit=0, vq_usage=False)
               for o in setup['sample_settings']]
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    reference = [blank] + [prepare(s, o, settings.filter) if sid in used else blank
                           for sid, (s, o) in enumerate(zip(mod.samples, options), 1)]
    compiled = compile_shared_events(timeline, reference, settings, 256)
    _, events, frames, _, _ = compiled
    count = samples_per_frame(settings)
    rate = round(sample_rate(settings))
    switches = led_filter.schedule(timeline, settings, frames)
    # Validation passages are excluded from the read counts used for fitting.
    tune_starts = (180.48, 272.64)
    held_starts = (172.8, 264.96, 380.16)
    seconds = setup['clip_seconds']
    tune_ranges = [(round(t*rate), round((t+seconds)*rate)) for t in tune_starts]
    held_ranges = [(round(t*rate), round((t+seconds)*rate)) for t in held_starts]
    offsets, ids, gains = playback_reads(reference, events, count, frames)
    filter_on = np.zeros(len(ids), bool)
    for frame, enabled in switches.items():
        filter_on[frame*count:] = enabled
    if any(filter_on[a:b].any() for a,b in (*tune_ranges, *held_ranges)):
        raise ValueError('Multiscale comparison passages must have the LED filter bypassed.')
    weights = [np.zeros(len(p.pcm), np.float64) for p in reference]
    exclusion = np.ones(len(ids), bool)
    for a, b in held_ranges:
        exclusion[a:b] = False
    by_point = np.zeros(sum(map(len, weights)), np.float64)
    for ch in range(4):
        g = gains[:, ch].astype(np.int32)
        active = exclusion & (g != 0)
        np.add.at(by_point, ids[active, ch], g[active]**2)
    for sid, weight in enumerate(weights):
        weight[:] = by_point[offsets[sid]:offsets[sid]+len(weight)]
    data = opt.Training.from_samples([(reference[sid].pcm, weights[sid], 2.6 if sid in focus else 1.)
                                      for sid in used])
    gpu = TrainerCuda(args.nvrtc)
    # Match objective values with the existing solver rather than requiring
    # identical selector bits when several paths reconstruct equal audio.
    hits = np.flatnonzero(data.weights.any(1))
    probe = opt.Training(data.target[hits[::max(len(hits)//24, 1)][:24]], data.weights[hits[::max(len(hits)//24, 1)][:24]])
    gpu_codes = gpu.assign(probe, old_pool, old_skips)
    ref_codes = opt.search(probe, old_pool, old_skips)
    np.testing.assert_allclose(opt.reconstruction(probe, old_pool, old_skips, gpu_codes)[1],
                               opt.reconstruction(probe, old_pool, old_skips, ref_codes)[1], rtol=2e-5)
    for join in range(3):
        costs = gpu.skip_costs(probe, old_pool, old_skips, gpu_codes, join)
        for shift in (0, 33, 2047):
            altered = list(old_skips)
            altered[join] = tuple(shift if k == 0 else v for k,v in enumerate(old_skips[join]))
            code = gpu_codes & ~(7 << (11+join*3))
            wave = decode(code, old_pool, altered)
            error = wave-probe.target
            point = (join+1)*codec.RUN
            cpu = np.sum(probe.weights[:, point:]*error[:, point:]**2, axis=1)
            for edge in range(point, codec.BLOCK, codec.RUN):
                cpu += opt.JOIN_WEIGHT*np.minimum(probe.weights[:, edge], probe.weights[:, edge-1])*(error[:, edge]-error[:, edge-1])**2
            np.testing.assert_allclose(costs[:, shift], cpu, rtol=2e-5, atol=1e-8)
    print('GPU assignments and jump scoring agree with CPU checks.', flush=True)
    rng = np.random.default_rng(260324)
    report = dict(source_sha256=source_hash, tune_starts=tune_starts, holdout_starts=held_starts,
                  seconds=seconds, book_bytes=len(input_book), training={}, validation={})
    path = args.output / 'report.json'

    def save_report():
        path.write_text(json.dumps(report, indent=2), encoding='utf8')

    if args.reuse_books:
        report['training'] = json.loads(path.read_text())['training']
    books = {'current': (old_pool, old_skips, gpu.assign(data, old_pool, old_skips))}
    native = np.concatenate([p.pcm for p in reference]).astype(np.int32)
    focus_points = np.zeros(len(native), bool)
    addresses, lengths = [], []
    for sid in used:
        length = len(reference[sid].pcm)
        addresses.extend(offsets[sid]+np.arange(0, length, codec.BLOCK))
        lengths.extend(min(codec.BLOCK, length-i) for i in range(0, length, codec.BLOCK))
        if sid in focus:
            focus_points[offsets[sid]:offsets[sid]+length] = True
    slice_points = np.asarray(addresses)[:,None]+np.arange(codec.BLOCK)
    live = np.arange(codec.BLOCK) < np.asarray(lengths)[:,None]

    def decoded_pcm(pool, skips, codes):
        pcm = native.copy()
        pcm[slice_points[live]] = decode(codes, pool, skips)[live]
        return pcm

    fixed = decoded_pcm(*books['current'])
    model = PhraseScore(np.concatenate([ids[a:b] for a,b in tune_ranges]),
                        np.concatenate([gains[a:b] for a,b in tune_ranges]), focus_points, native, fixed, rate)
    if args.deep_from:
        steps = report['training']['deep'] = []
        report['starting_book_sha256'] = hashlib.sha256(input_book).hexdigest()

        def assess(pool, skips, codes):
            pcm = np.where(focus_points, decoded_pcm(pool, skips, codes), fixed)
            return model.objective(model.raw(pcm))

        def checkpoint(step, pool_loss, pool, skips, codes, playback, stats, save):
            steps.append(dict(step=step, waveform_loss=pool_loss, playback_score=playback, **stats))
            if save:
                (args.output/'deep-book.dat').write_bytes(codec.make_book(pool.astype(np.int8).tobytes(), skips))
                np.save(args.output/'deep-waveform-selectors.npy', codes, allow_pickle=False)
            save_report()

        perceptual, waveform = search_book(gpu, data, old_pool, old_skips, rng, args.passes, assess, checkpoint)
        books['deep'] = perceptual
        if waveform[1] != perceptual[1] or not np.array_equal(waveform[0], perceptual[0]):
            books['deep-waveform'] = waveform
            (args.output/'deep-waveform-book.dat').write_bytes(codec.make_book(waveform[0].astype(np.int8).tobytes(), waveform[1]))
        return compare(args, report, save_report, books, data, mod, timeline, settings, options, used,
                       focus, reference, compiled, switches, rate, offsets, ids, gains, tune_ranges, held_ranges)
    for name, seed in [('warm', old_pool), ('synthesized', synthesized(rng))]:
        book_path = args.output / f'{name}-book.dat'
        codes_path = args.output / f'{name}-waveform-selectors.npy'
        if args.reuse_books:
            book = book_path.read_bytes()
            assert len(book) == codec.HEADER
            books[name] = (np.frombuffer(book, np.int8, count=codec.POOL_SIZE).astype(np.int16),
                           tuple(map(tuple, np.frombuffer(book, '<u2', offset=codec.POOL_SIZE).reshape(3, 8).astype(int).tolist())),
                           np.load(codes_path, allow_pickle=False))
            continue
        steps = []
        promoted = None
        report['training'][name] = steps

        def checkpoint(pool, skips, codes, loss, label, paired=0):
            nonlocal promoted
            row = dict(step=label, loss=loss, paired_accepted=paired, skip_menus=skips)
            steps.append(row)
            iteration = len(steps)-1
            if iteration > 0 and (iteration%3 == 0 or iteration == args.passes):
                pcm = np.where(focus_points, decoded_pcm(pool, skips, codes), fixed)
                score = model.objective(model.raw(pcm))
                row['tune_playback_score'] = score
                if promoted is None or score < promoted[0]:
                    promoted = score, pool, skips, codes
                    row['promoted'] = True
                    book_path.write_bytes(codec.make_book(pool.astype(np.int8).tobytes(), skips))
                    np.save(codes_path, codes, allow_pickle=False)
            save_report()

        fit(gpu, data, seed, old_skips, rng, name, args.passes, checkpoint)
        _, *winner = promoted
        books[name] = tuple(winner)
    return compare(args, report, save_report, books, data, mod, timeline, settings, options, used,
                   focus, reference, compiled, switches, rate, offsets, ids, gains, tune_ranges, held_ranges)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mod', type=Path, default=ROOT/'examples/Rhythm_is_a_dancer.mod')
    parser.add_argument('--nvrtc', type=Path, default=NVRTC)
    parser.add_argument('--passes', type=int, default=12)
    parser.add_argument('--verify-seconds', type=float, default=2.)
    parser.add_argument('--reuse-books', action='store_true')
    parser.add_argument('--deep-from', type=Path, help='Broaden the search from an existing Trace24 book')
    args = parser.parse_args()
    if args.deep_from and args.reuse_books:
        parser.error('Deep search requires its own output directory.')
    if args.passes < 1 or args.verify_seconds <= 0:
        parser.error('Use a positive pass count and verification duration.')
    args.output.mkdir(parents=True, exist_ok=args.reuse_books)
    run(args)
