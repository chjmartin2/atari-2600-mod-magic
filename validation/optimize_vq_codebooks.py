"""Train, render, and export reusable shared VQ16 banks for a MOD."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import wave

# These matrix products have short inner dimensions. Large BLAS thread
# pools spend more time dispatching work than multiplying.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from modmagic import led_filter, vq_optimizer
from modmagic.arm_player import EVENTS
from modmagic.audio import sample_rate, samples_per_frame
from modmagic.convert import Prepared, Result, SampleSettings, Settings, compile_events, prepare, render_result, save_result, write_wav
from modmagic.module import read_mod, sequence
from modmagic.playback_analysis import PlaybackAnalysis, advance, indices
from modmagic.presets import single_scope
from modmagic.sample_codec import HEADER, decode
from modmagic.shared_vq import BudgetError, build_prepared, compile_shared_events, largest_bank_count, validate_settings


def read_wav(path, rate):
    with wave.open(str(path), 'rb') as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, rate):
            raise ValueError(f'Unexpected preview format in {path}.')
        return np.frombuffer(source.readframes(source.getnframes()), dtype='<i2')


def preview(timeline, settings, prepared, events, frames):
    switches = led_filter.schedule(timeline, settings, frames)
    report = dict(settings=asdict(settings), samples_per_frame=samples_per_frame(settings),
                  led_filter=any(switches.values()), filter_events=list(switches.items()))
    return render_result(Result(b'', prepared, events, frames, report, []))


def montage(audio, ranges, rate):
    return np.concatenate([np.concatenate((audio[a:b], np.zeros(rate // 2, np.int16)))
                           for a, b in ranges])


def spectral_bands(signal, rate):
    """Short-time band RMS, with bands spanning bass through consonants."""
    window = 256
    signal = np.pad(np.asarray(signal, np.float32), (0, max(0, window - len(signal))))
    frames = np.lib.stride_tricks.sliding_window_view(signal, window)[::128]
    power = np.abs(np.fft.rfft(frames * np.hanning(window), axis=1))**2
    bins = np.searchsorted(np.fft.rfftfreq(window, 1 / rate),
                           [65, 250, 500, 900, 1500, 2400, 3600, 5200, 7300])
    return np.stack([np.sqrt(power[:, low:high].sum(1)) for low, high in zip(bins[:-1], bins[1:])], axis=1)


def band_error(reference, candidate):
    # Normalize each band independently with a floor so high bands are
    # represented without giving absent bands unlimited weight.
    energy = np.mean(reference**2, axis=0)
    floor = max(float(energy.max()) * .008, 1e-10)
    return float(np.mean(np.mean((reference - candidate)**2, axis=0) / np.maximum(energy, floor)))


class ListeningPassages:
    """Phase-exact read map for evaluation clips taken from the actual song."""
    def __init__(self, prepared, events, frames, settings, ranges, priority, switches):
        self.rate = round(sample_rate(settings))
        self.ranges = ranges
        self.priority = priority
        count = samples_per_frame(settings)
        self.ids = []
        self.gains = []
        self.filters = []
        self.offsets = np.cumsum([0] + [len(s.pcm) for s in prepared[:-1]])
        self.lengths = [len(s.pcm) for s in prepared]
        self.coefficients = led_filter.coefficients(settings.mixer_rate)
        events = dict(events)
        states = [(0, 0, 0)] * 4
        phases = [0] * 4
        # Warm the filter before clips. The final exports use complete
        # filter history from song start, including integer rounding.
        warmups = [max(0, a - 512) for a, _ in ranges]
        filter_enabled = False
        for start, (_, end) in zip(warmups, ranges, strict=True):
            self.ids.append(np.zeros((end - start, 4), np.int32))
            self.gains.append(np.zeros((end - start, 4), np.int16))
            self.filters.append(np.zeros(end - start, bool))
        for frame in range(frames):
            filter_enabled = switches.get(frame, filter_enabled)
            for ch, (sid, gain, trigger, step, offset) in events.get(frame, {}).items():
                states[ch] = sid, gain, step
                if trigger:
                    phases[ch] = offset
            frame_start = frame * count
            clips = [(k, max(a, frame_start), min(b, frame_start + count))
                     for k, (a, (_, b)) in enumerate(zip(warmups, ranges))
                     if a < frame_start + count and b > frame_start]
            for ch, (sid, gain, step) in enumerate(states):
                sample = prepared[sid]
                if gain and clips:
                    points, valid = indices(phases[ch], step, count, sample)
                    for k, a, b in clips:
                        target = slice(a - warmups[k], b - warmups[k])
                        source = slice(a - frame_start, b - frame_start)
                        self.ids[k][target, ch] = self.offsets[sid] + points[source]
                        self.gains[k][target, ch] = gain * valid[source]
                        self.filters[k][target] = filter_enabled
                phases[ch] = advance(phases[ch], step, count, sample)
        priority_read = np.zeros(sum(self.lengths), bool)
        for sid in priority:
            priority_read[self.offsets[sid]:self.offsets[sid] + self.lengths[sid]] = True
        self.focus_gains = [gain * priority_read[ids] for ids, gain in zip(self.ids, self.gains)]
        self.warmup = [a - w for (a, _), w in zip(ranges, warmups)]
        self.reference = self.render(prepared)
        self.ref_bands = [[spectral_bands(y, self.rate) for y in x] for x in self.reference]

    def render(self, prepared):
        data = np.concatenate([s.pcm for s in prepared]).astype(np.int32)
        mix, focus = [], []
        for ids, gain, fg, enabled, warmup in zip(self.ids, self.gains, self.focus_gains, self.filters, self.warmup):
            for out, g in ((mix, gain), (focus, fg)):
                raw = (data[ids] * g).sum(1)
                if enabled.any():
                    state = [0, 0]
                    for i, value in enumerate(raw):
                        filtered = led_filter.step(value, state, self.coefficients)
                        if enabled[i]:
                            raw[i] = filtered
                out.append((np.clip((raw[warmup:] >> 10) + 8, 0, 15) - 8).astype(np.int8))
        return mix, focus

    def measure(self, prepared, *, rendered=None):
        measured = []
        if rendered is None:
            rendered = self.render(prepared)
        for refs, bands, clips in zip(self.reference, self.ref_bands, rendered, strict=True):
            signal_energy = 0.
            error_energy = 0.
            spectral_error = []
            relative_level = []
            for ref, ref_bands, candidate in zip(refs, bands, clips):
                # Remove the DAC's DC bias from signal energy and error.
                r = ref.astype(np.float32)
                error = r - candidate
                energy = float(np.sum((r - r.mean())**2))
                if energy < 1:
                    continue
                signal_energy += energy
                error_energy += float(np.sum(error**2))
                spectral_error.append(band_error(ref_bands, spectral_bands(candidate, self.rate)))
                relative_level.append(float(np.std(candidate) / np.std(r)))
            if not spectral_error:
                measured.append(None)
            else:
                measured.append(dict(squared_error=error_energy / signal_energy,
                                     band_error=float(np.mean(spectral_error)),
                                     mean_rms_ratio=float(np.mean(relative_level)),
                                     snr_db=10 * np.log10(signal_energy / max(error_energy, 1e-12))))
        return dict(zip(('mix', 'focus'), measured, strict=True))


class DACRecoder:
    """Refit indices against TIA thresholds while keeping the books fixed."""
    def __init__(self, passages, reference, used):
        self.passages = passages
        self.reference = reference
        self.used = used
        points = sum(b - a for a, b in passages.ranges)
        stride = max(1, points // 180000)
        # LED-filtered passages are scored by the real mixer. Their IIR
        # history prevents a sample-address-local DAC cost.
        valid = [~on[::stride] for on in passages.filters]
        self.ids = np.concatenate([x[::stride][v] for x, v in zip(passages.ids, valid)])
        self.gains = np.concatenate([x[::stride][v] for x, v in zip(passages.gains, valid)])
        self.focus = np.concatenate([x[::stride][v] for x, v in zip(passages.focus_gains, valid)])
        data = np.concatenate([sample.pcm for sample in reference]).astype(np.int32)
        self.contexts = []
        for gains, weight in ((self.gains, 1.), (self.focus, .8)):
            audible = np.any(gains, axis=1)
            if audible.any():
                goal = np.clip((data[self.ids] * gains).sum(1) >> 10, -8, 7)
                self.contexts.append((self.ids[audible], gains[audible], goal[audible], weight))

    def __call__(self, source, blocks, beam, strength, rng):
        if not self.contexts:
            return source
        data = np.concatenate([s.pcm for s in self.reference]).astype(np.int32)
        codes = list(source.codes)
        waves = [vq_optimizer.waveforms(book) for book in source.books]
        for index, sid in enumerate(self.used):
            first = self.passages.offsets[sid]
            length = self.passages.lengths[sid]
            data[first:first + length] = decode(source.payload(index), length)
        mixes = [(data[ids] * gains).sum(1) for ids, gains, _, _ in self.contexts]
        for index in rng.permutation(len(self.used)):
            sid = self.used[index]
            first = self.passages.offsets[sid]
            length = self.passages.lengths[sid]
            item = blocks[index]
            book = waves[source.groups[index]]
            delta = np.zeros((len(item.x) * 16, 256), np.float32)
            affected = []
            for mix, (ids, gains, target, weight) in zip(mixes, self.contexts):
                local = ids - first
                mask = (local >= 0) & (local < length) & (gains > 0)
                rows = np.flatnonzero(mask.any(1))
                if not len(rows):
                    affected.append(None)
                    continue
                # A single instrument can play simultaneously on multiple
                # voices. Simultaneous reads of the same address share a gain.
                local = local[rows]
                matching = mask[rows]
                point = np.max(np.where(matching, local, -1), axis=1)
                unique = np.all(~matching | (local == point[:, None]), axis=1)
                rows = rows[unique]
                point = point[unique]
                gain = (gains[rows] * matching[unique]).sum(1)
                other = mix[rows] - data[first + point] * gain
                goal = target[rows]
                normalizer = max(float(np.sum(goal.astype(float)**2)), len(goal), 1.)
                # At each reachable threshold, add the change in squared
                # error. A prefix sum gives the relative cost for all 256
                # signed output values, with clipping included.
                for level in range(-7, 8):
                    threshold = -((other - level * 1024) // gain) + 128
                    valid = (threshold > 0) & (threshold < 256)
                    change = (2 * (level - goal[valid]) - 1) * (weight / normalizer)
                    np.add.at(delta, (point[valid], threshold[valid]), change)
                affected.append((ids, gains, mask))
            if not delta.any():
                continue
            np.cumsum(delta, axis=1, out=delta)
            proposal = item.encode(book, vq_optimizer.EVALUATION, beam, delta * strength)
            old = data[first:first + length].copy()
            data[first:first + length] = book[proposal].ravel()[:length]
            change = data[first:first + length] - old
            for mix, context in zip(mixes, affected):
                if context is not None:
                    ids, gains, mask = context
                    rows, cols = np.nonzero(mask)
                    np.add.at(mix, rows, change[ids[rows, cols] - first] * gains[rows, cols])
            codes[index] = proposal.tobytes()
        return replace(source, codes=tuple(codes))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mod', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--settings', type=Path, help='JSON with sample_settings (or samples) and optional settings')
    p.add_argument('--baseline', type=Path, help='Previously exported optimizer or max /4 simulation folder')
    p.add_argument('--seed-folder', type=Path, action='append', default=[], help='Import a complete candidate from another run')
    p.add_argument('--banks', default='auto', help="Number of VQ banks for a comparison, or 'auto' to fit the ROM")
    p.add_argument('--graphics-reserve', type=int, default=1280, help='ROM bytes kept for graphics in auto mode')
    p.add_argument('--event-history', type=int, choices=(128, 256), default=256)
    p.add_argument('--divide', type=int, default=4, help='Default divisor without a plan, or maximum with a plan')
    p.add_argument('--focus', type=int, nargs='+', default=[], help='Instruments to emphasize and audition separately')
    p.add_argument('--passages', type=float, nargs='+', help='Start times for comparison clips, in seconds')
    p.add_argument('--holdout', type=float, nargs='+', default=[], help='Evaluate additional clips after selection')
    p.add_argument('--clip-seconds', type=float, default=8.)
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--minutes', type=float, default=15.)
    p.add_argument('--beam', type=int, default=16)
    p.add_argument('--seed', type=int, default=260016)
    p.add_argument('--select-only', action='store_true',
                   help='Compare supplied complete candidates without training or recoding')
    p.add_argument('--fullrate-reference', action='store_true',
                   help='Export the original 8-bit /1 mix for comparison with downsampling')
    p.add_argument('--dac-recode', action=argparse.BooleanOptionalAction, default=True,
                   help='Search codes using the actual mixed TIA thresholds (default: enabled)')
    return p


def main():
    p = parser()
    args = p.parse_args()
    automatic = args.banks == 'auto'
    if not automatic:
        try:
            args.banks = int(args.banks)
        except ValueError:
            p.error('Use auto or an integer bank count.')
    if (not 1 <= args.divide <= 16 or (not automatic and not 1 <= args.banks <= 31)
            or not 0 <= args.graphics_reserve < 32768 or args.rounds < 0 or not 2 <= args.beam <= 64):
        p.error('Check divisor (1-16), banks (auto or 1-31), graphics reserve, rounds and beam (2-64).')
    if not np.isfinite(args.minutes) or args.minutes <= 0 or not np.isfinite(args.clip_seconds) or args.clip_seconds <= 0:
        p.error('Training minutes and clip duration must be finite and positive.')
    started = time.monotonic()
    folder = args.output
    details = folder / 'details'
    mod = read_mod(args.mod)
    source_hash = hashlib.sha256(args.mod.read_bytes()).hexdigest()
    timeline = sequence(mod)
    baseline_report = json.loads((args.baseline / 'report.json').read_text()) if args.baseline else {}
    if args.baseline and baseline_report['source_sha256'] != source_hash:
        raise ValueError('Baseline belongs to a different source MOD.')
    plan = json.loads(args.settings.read_text()) if args.settings else baseline_report
    settings = Settings(**plan['settings']) if 'settings' in plan else single_scope()
    settings = replace(settings, auto_fit=False)
    if automatic:
        validate_settings(settings)
    choices = plan.get('sample_settings', plan.get('samples'))
    options = [replace(SampleSettings(**x), codec='vq16', bits=8, vq_usage=True,
                       divide=min(x.get('divide', args.divide), args.divide)) for x in choices] if choices else [
        SampleSettings(codec='vq16', bits=8, vq_usage=True, divide=args.divide) for _ in mod.samples]
    if len(options) != len(mod.samples):
        raise ValueError('Expected one sample setting per instrument in the MOD.')
    used = sorted({v.sample for _, voices in timeline.ticks for v in voices
                   if v.sample and len(mod.samples[v.sample - 1].pcm) and not options[v.sample - 1].mute})
    if not used or set(args.focus) - set(used):
        raise ValueError('The song needs active instruments and all focus instruments must be in use.')
    priority = set(args.focus)
    blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
    def prepare_pcm(opts, *, reference=False):
        return [blank] + [prepare(s, replace(o, codec='pcm'), settings.filter, reference=reference)
                          if sid in used else replace(blank, divide=o.divide)
                          for sid, (s, o) in enumerate(zip(mod.samples, opts), 1)]

    if automatic and not args.select_only:
        # Try intact 8-bit, full-rate source samples before preparing any VQ.
        pcm_options = [replace(o, codec='pcm', divide=1, tail_limit=0, vq_usage=False) for o in options]
        pcm = prepare_pcm(pcm_options, reference=True)
        if all(len(s.pcm) <= 65535 for s in pcm):
            compiled = compile_shared_events(timeline, pcm, settings, args.event_history)
            try:
                result = build_prepared(mod, timeline, settings, pcm_options, pcm, compiled, args.graphics_reserve)
            except BudgetError:
                pass
            else:
                folder.mkdir(parents=True, exist_ok=False)
                result.report['encoding_selection'] = 'Full-rate PCM8 fits the graphics reserve.'
                save_result(result, folder / 'player.bin')
                write_wav(folder / '02-optimized-full.wav', render_result(result), round(sample_rate(settings)))
                print(f'Full-rate PCM8: {result.report["shared_vq"]["free_after_reserve_bytes"]:,} bytes free after graphics reserve.')
                return
    if automatic and not choices and not args.seed_folder and not args.select_only:
        # If there is enough room for one bank per instrument, spend any
        # surplus on faster samples before the quality search. This is a
        # conservative check using complete samples, before unheard-tail cuts.
        for divisor in range(1, args.divide):
            candidate = [replace(o, divide=divisor) for o in options]
            if any((len(mod.samples[sid - 1].pcm) + divisor - 1) // divisor > 65535 for sid in used):
                continue
            waves = prepare_pcm(candidate)
            try:
                commands = compile_shared_events(timeline, waves, settings, args.event_history)
            except ValueError as exc:
                if 'loop is too short' not in str(exc):
                    raise
                continue
            full_lengths = {sid: len(waves[sid].pcm) for sid in used}
            if largest_bank_count(waves, full_lengths, len(commands[0]), args.graphics_reserve) == len(used):
                options = candidate
                break
    reference = prepare_pcm(options)
    instruments = []
    ends = {}
    for sid in used:
        print(f'Mapping instrument {sid}, /{options[sid - 1].divide}', flush=True)
        analysis = PlaybackAnalysis(mod, timeline, settings, options, sid - 1)
        sm, _, reads = analysis.trace(options[sid - 1])
        original = reference[sid]
        if len(reads) != len(original.pcm) or sm.loop_start != original.loop_start:
            raise ValueError('Read map and prepared sample disagree.')
        instruments.append(vq_optimizer.Instrument(sid, original.pcm, reads, original.loop_start,
                                                  2.6 if sid in priority else 1.))
        audible = np.flatnonzero(reads)
        end = len(original.pcm)
        if original.loop_start == end and len(audible):
            end = min(end, ((int(audible[-1]) + 16) // 16) * 16)
        ends[sid] = end
    stream, events, frames = compile_events(timeline, reference, settings)
    compiled = None
    if automatic:
        geometry = [replace(s, pcm=s.pcm[:ends[sid]], loop_start=min(s.loop_start, ends[sid]))
                    if sid in ends else s for sid, s in enumerate(reference)]
        compiled = compile_shared_events(timeline, geometry, settings, args.event_history)
        args.banks = largest_bank_count(geometry, ends, len(compiled[0]), args.graphics_reserve)
        if args.banks == 0:
            raise BudgetError('No shared VQ16 bank fits at these sample rates. Increase --divide or use a smaller graphics reserve.')
        print(f'Automatic ROM budget allows {args.banks} distinct VQ16 banks at the selected sample rates.', flush=True)
    spf = samples_per_frame(settings)
    rate = round(sample_rate(settings))
    total = frames * spf
    starts = args.passages if args.passages else np.linspace(0, max(0., total / rate - args.clip_seconds), 6)
    if any(not np.isfinite(t) or not 0 <= t < total / rate for t in [*starts, *args.holdout]):
        raise ValueError('Passage starts must lie within the exported audio.')
    def clip_ranges(times):
        return [(round(t * rate), min(total, round((t + args.clip_seconds) * rate))) for t in times]
    ranges = clip_ranges(starts)
    holdout_ranges = clip_ranges(args.holdout)
    if any(a >= b for a, b in ranges + holdout_ranges):
        raise ValueError('Each listening passage must contain at least one output sample.')
    if any(a < d and b > c for a, b in ranges for c, d in holdout_ranges):
        raise ValueError('Holdout clips must not overlap the selection clips.')
    passages = ListeningPassages(reference, events, frames, settings, ranges, priority,
                                 led_filter.schedule(timeline, settings, frames))
    def load_solution(directory, manifest):
        if (manifest['source_sha256'] != source_hash or manifest['settings'] != asdict(settings) or
                manifest['sample_settings'] != [asdict(o) for o in options] or
                manifest['used_instruments'] != used or not 1 <= manifest['dictionary_count'] <= 31):
            raise ValueError(f'{directory} requires matching source, mixer, samples and divisors.')
        books = tuple((directory / 'details' / f'shared-dictionary-{k + 1}.dat').read_bytes()
                      for k in range(manifest['dictionary_count']))
        assignment = {sid: g for g, members in enumerate(manifest['dictionary_groups']) for sid in members}
        groups = tuple(assignment[sid] for sid in used)
        payloads = [(directory / 'details' / f'sample-{sid:02}.vq').read_bytes() for sid in used]
        if any(payload[:HEADER] != books[g] or len(payload) != HEADER + (ends[sid] + 15) // 16
               for sid, g, payload in zip(used, groups, payloads, strict=True)):
            raise ValueError(f'{directory} payload differs from its declared dictionary or tail length.')
        codes = tuple(payload[HEADER:].ljust((len(item.pcm) + 15) // 16, b'\x00')
                      for payload, item in zip(payloads, instruments, strict=True))
        return vq_optimizer.Solution(books, groups, codes, (), 0.)

    baseline = load_solution(args.baseline, baseline_report) if args.baseline else None
    extra_solutions = [load_solution(directory, json.loads((directory / 'report.json').read_text()))
                       for directory in args.seed_folder]

    def search_seed(candidate):
        if candidate is None or len(candidate.books) > args.banks:
            return None
        return replace(candidate, books=candidate.books + (bytes(HEADER),) * (args.banks - len(candidate.books)))

    def materialize(solution, trimmed=False):
        prepared = list(reference)
        for j, sid in enumerate(used):
            original = reference[sid]
            n = ends[sid] if trimmed else len(original.pcm)
            payload = solution.payload(j)[:HEADER + (n + 15) // 16]
            prepared[sid] = replace(original, pcm=decode(payload, n), packed=payload, bits=16,
                                    loop_start=min(n, original.loop_start))
        return prepared

    trials = []
    best_rank = float('inf')
    details.mkdir(parents=True, exist_ok=False)
    def evaluate(solution, eligible=True):
        nonlocal best_rank
        metrics = passages.measure(materialize(solution))
        mix, focus = metrics['mix'], metrics['focus']
        score = .40 * solution.score
        if mix:
            score += mix['squared_error'] + .70 * mix['band_error']
        if focus:
            score += .65 * focus['squared_error'] + .90 * focus['band_error']
        record = dict(rank=score, decoder_loss=solution.score, mix=mix, focus=focus,
                      per_instrument_loss=dict(zip(used, solution.losses)))
        trials.append(record)
        if eligible and score < best_rank:
            # Keep a reviewable checkpoint even during a long search.
            checkpoint = dict(record, source_sha256=source_hash,
                              banks=[book.hex() for book in solution.books],
                              groups=solution.groups, codes=[code.hex() for code in solution.codes])
            path = folder / 'best-checkpoint.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(checkpoint), encoding='utf8')
            temp.replace(path)
            best_rank = score
        return score

    print(f'Optimizing {args.banks} shared banks for {len(used)} instruments', flush=True)
    def score_existing(candidate, blocks):
        waves = [vq_optimizer.waveforms(book) for book in candidate.books]
        losses = tuple(block.loss(waves[group][np.frombuffer(code, dtype=np.uint8)], vq_optimizer.EVALUATION)
                       for block, group, code in zip(blocks, candidate.groups, candidate.codes, strict=True))
        score = vq_optimizer.quality(losses, [i.priority for i in instruments])
        return replace(candidate, losses=losses, score=score)

    scoring_blocks = [vq_optimizer.Blocks(i, vq_optimizer.EVALUATION.local) for i in instruments] if baseline or args.select_only else []
    if baseline is not None:
        baseline = score_existing(baseline, scoring_blocks)
        evaluate(baseline, eligible=False)
    baseline_record = trials.pop() if baseline is not None else None
    candidates = [candidate for original in ([baseline] if baseline is not None else []) + extra_solutions
                  if (candidate := search_seed(original)) is not None]
    extra_seeds = tuple(book for candidate in extra_solutions for book in candidate.books)
    recode = DACRecoder(passages, reference, used) if args.dac_recode and not args.select_only else None
    if args.select_only:
        if not candidates:
            p.error('--select-only needs a baseline or seed folder within the bank budget.')
        solution = min((score_existing(candidate, scoring_blocks) for candidate in candidates), key=evaluate)
    else:
        del scoring_blocks
        solution = vq_optimizer.optimize(instruments, args.banks,
                                         rounds=args.rounds, seconds=args.minutes * 60,
                                         beam=args.beam, seed=args.seed, on_candidate=evaluate,
                                         extra_seeds=extra_seeds, extra_solutions=candidates, recode=recode,
                                         progress=lambda message: print(message, flush=True))
    optimized = materialize(solution)
    trimmed = materialize(solution, trimmed=True)
    trim_stream, trim_events, trim_frames = compile_events(timeline, trimmed, settings)
    audio = preview(timeline, settings, trimmed, trim_events, trim_frames)
    original_geometry = preview(timeline, settings, optimized, events, frames)
    np.testing.assert_array_equal(audio, original_geometry)
    encoded = None
    if compiled is not None:
        encoded = build_prepared(mod, timeline, settings, options, trimmed, compiled, args.graphics_reserve)
        encoded.report['encoding_selection'] = f'Trained up to {args.banks} VQ16 banks within the graphics reserve.'
    reference_audio = preview(timeline, settings, reference, events, frames)
    ref_mix, ref_focus = passages.reference
    clip_differences = 0
    for (a, b), clip, enabled, warmup in zip(ranges, ref_mix, passages.filters, passages.warmup, strict=True):
        delta = reference_audio[a:b] - clip.astype(np.int16) * 3500
        np.testing.assert_array_equal(delta[~enabled[warmup:]], 0)
        clip_differences += int(np.count_nonzero(delta))
    write_wav(folder / '00-reference-comparison.wav', montage(reference_audio, ranges, rate), rate)
    write_wav(folder / '02-optimized-comparison.wav', montage(audio, ranges, rate), rate)
    write_wav(folder / '02-optimized-full.wav', audio, rate)
    if args.fullrate_reference:
        fullrate = list(reference)
        for sid in used:
            opt = replace(options[sid - 1], codec='pcm', divide=1, tail_limit=0)
            fullrate[sid] = prepare(mod.samples[sid - 1], opt, settings.filter, reference=True)
        _, full_events, full_frames = compile_events(timeline, fullrate, settings)
        full_audio = preview(timeline, settings, fullrate, full_events, full_frames)
        write_wav(folder / '00-fullrate-comparison.wav', montage(full_audio, ranges, rate), rate)
    if priority:
        focus_ranges = [(0, b - a) for a, b in ranges]
        def focus_montage(clips):
            return np.concatenate([montage(clip.astype(np.int16) * 3500, [r], rate)
                                   for clip, r in zip(clips, focus_ranges, strict=True)])
        write_wav(folder / '00-reference-focus.wav', focus_montage(ref_focus), rate)
        write_wav(folder / '02-optimized-focus.wav', focus_montage(passages.render(optimized)[1]), rate)
    baseline_audio = None
    old = None
    if args.baseline:
        old = materialize(baseline)
        baseline_audio = preview(timeline, settings, old, events, frames)
        for name in ('03-max4-four-shared-vq-full.wav', '02-optimized-full.wav'):
            if (args.baseline / name).exists():
                np.testing.assert_array_equal(baseline_audio, read_wav(args.baseline / name, rate))
                break
        write_wav(folder / '01-baseline-comparison.wav', montage(baseline_audio, ranges, rate), rate)
        if priority:
            write_wav(folder / '01-baseline-focus.wav', focus_montage(passages.render(old)[1]), rate)
    assert source_hash == hashlib.sha256(args.mod.read_bytes()).hexdigest()
    # Unused search slots and byte-identical books need no cartridge storage.
    unique_books = list(dict.fromkeys(solution.books[g] for g in solution.groups))
    packed_groups = [unique_books.index(solution.books[g]) for g in solution.groups]
    for k, book in enumerate(unique_books, 1):
        (details / f'shared-dictionary-{k}.dat').write_bytes(book)
    for sid in used:
        (details / f'sample-{sid:02}.vq').write_bytes(trimmed[sid].packed)
    block_codes = sum(len(trimmed[sid].packed) - HEADER for sid in used)
    projected = ((EVENTS + len(trim_stream) + 3) & ~3) + 1 + block_codes + len(unique_books) * HEADER
    def snr(candidate):
        r = reference_audio.astype(np.float32)
        e = r - candidate
        return float(10 * np.log10(np.sum((r - r.mean())**2, dtype=np.float64) /
                                   max(np.sum(e**2, dtype=np.float64), 1e-12)))
    result = dict(source_sha256=source_hash, settings=asdict(settings),
                  sample_settings=[asdict(o) for o in options], used_instruments=used,
                  dictionary_count=len(unique_books), dictionary_bytes=len(unique_books) * HEADER,
                  dictionary_groups=[[sid for sid, g in zip(used, packed_groups) if g == k]
                                     for k in range(len(unique_books))],
                  bank_search_limit=args.banks,
                  block_code_bytes=block_codes, event_bytes=len(trim_stream),
                  projected_trimmed_rom_bytes=projected, maximum_divisor=max(options[i - 1].divide for i in used),
                  focus_instruments=sorted(priority), passage_starts=list(map(float, starts)),
                  clip_seconds=args.clip_seconds, evaluated_candidates=len(trials),
                  seed=args.seed, rounds=args.rounds, training_minutes=args.minutes,
                  trellis_candidates=args.beam, dac_recode=recode is not None,
                  selection_only=args.select_only,
                  baseline=baseline_record, optimized=min(trials, key=lambda t: t['rank']),
                  full_song_snr_db=snr(audio), baseline_full_song_snr_db=snr(baseline_audio) if args.baseline else None,
                  reference_clip_history_differences=clip_differences,
                  verification='Existing VQ16 decoder; identical full mix with and without tail cuts; unfiltered clip map checked against full render.',
                  elapsed_seconds=time.monotonic() - started)
    if encoded is not None:
        assert encoded.events == trim_events and encoded.frames == trim_frames
        assert encoded.report['shared_vq']['dictionary_count'] == len(unique_books)
        save_result(encoded, folder / 'player.bin')
        result['cartridge'] = dict(free_bytes=encoded.report['shared_vq']['free_after_reserve_bytes'],
                                   graphics_reserve_bytes=args.graphics_reserve,
                                   event_bytes=encoded.report['event_bytes'], file='player.bin')
    if holdout_ranges:
        holdout = ListeningPassages(reference, events, frames, settings, holdout_ranges, priority,
                                    led_filter.schedule(timeline, settings, frames))
        result['holdout'] = dict(starts=args.holdout, baseline=holdout.measure(old) if old else None,
                                 optimized=holdout.measure(optimized))
        write_wav(folder / '02-optimized-holdout.wav', montage(audio, holdout_ranges, rate), rate)
        if baseline_audio is not None:
            write_wav(folder / '01-baseline-holdout.wav', montage(baseline_audio, holdout_ranges, rate), rate)
    (folder / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('settings', 'sample_settings')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
