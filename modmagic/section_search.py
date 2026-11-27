"""Allocate variable-length Trace sections and score them in the full song."""
from dataclasses import dataclass, replace
import struct

import numpy as np

from .flex_search import assign, depth_for, refit
from .flex_trace import FORMAT, Book, Geometry, bytes_for_codes, decode_blocks, read_codes
from .progress import report
from .section_trace import LENGTHS, SectionBook
from .trace_codec import TRANSFORM_FORMAT, TRANSFORM_HEADER, make_book

SECTION_POINTS = 768
PAYLOAD_LIMIT = 8192


@dataclass(frozen=True)
class SectionGeometry(Geometry):
    """A Trace geometry with the actual bank's signed gain table."""
    gain_table: tuple

    @property
    def gains(self):
        return self.gain_table


def books_for(bank):
    skips = struct.unpack_from('<24H', bank, 2048)
    skips = tuple(skips[i:i + 8] for i in range(0, 24, 8))
    gains = struct.unpack_from('<64b', bank, 2096)
    gains = tuple(gains[i:i + 4] for i in range(0, 64, 4))
    return [Book(SectionGeometry(2048, length, 3, gains), bank[:2048], skips)
            for length in LENGTHS]


def as_fixed_section(sample):
    if sample.bits == TRANSFORM_FORMAT:
        return replace(sample, bits=FORMAT, packed=sample.packed[TRANSFORM_HEADER:],
                       trace_book=SectionBook(sample.packed[:TRANSFORM_HEADER], 192))
    book = sample.trace_book
    if sample.bits == FORMAT and isinstance(book, Book) and type(book.geometry) is Geometry:
        geometry = book.geometry
        if (geometry.pool_size, geometry.width) == (2048, 3) and geometry.points in LENGTHS:
            bank = make_book(book.pool, book.skips, geometry.gains)
            return replace(sample, trace_book=SectionBook(bank, geometry.points))
    return sample


def blocks(values, length):
    return np.pad(values, (0, -len(values) % length)).reshape(-1, length).astype(np.float32)


@dataclass
class Choices:
    fixed: object
    targets: np.ndarray
    weights: np.ndarray
    codes: list
    decoded: list
    costs: np.ndarray
    errors: np.ndarray
    fixed_error: float

    def modes(self, price):
        modes = np.argmin(self.errors + price * self.costs, axis=0)
        positions = np.arange(len(modes))
        costs = self.costs[modes, positions]
        if costs.sum() > PAYLOAD_LIMIT:
            return None
        extra = costs.sum() + 4 + 2 * len(modes) - len(self.fixed.packed)
        gain = self.fixed_error - self.errors[modes, positions].sum()
        if gain <= price * extra:
            return None
        return tuple(map(int, modes))

    def encode(self, modes, bank=None):
        bank = self.fixed.trace_book.pool if bank is None else bank
        books = books_for(bank)
        directory = []
        chunks = []
        waveforms = []
        offset = 0
        for section, mode in enumerate(modes):
            length = LENGTHS[mode]
            start = section * SECTION_POINTS
            end = min(start + SECTION_POINTS, len(self.targets))
            codes = self.codes[mode][start // length:(end + length - 1) // length]
            if offset >= PAYLOAD_LIMIT:
                raise ValueError('Trace section offset exceeds 13 bits.')
            directory.append((mode << 13) | offset)
            payload = bytes_for_codes(books[mode].geometry, codes)
            chunks.append(payload)
            offset += len(payload)
            waveform = (self.decoded[mode][start:end]
                        if bank == self.fixed.trace_book.pool else
                        decode_blocks(books[mode], codes).ravel()[:end - start])
            waveforms.append(waveform)
        header = struct.pack(f'<2sH{len(modes)}H', b'PG', len(modes), *directory)
        return replace(self.fixed, pcm=np.concatenate(waveforms), packed=header + b''.join(chunks),
                       trace_book=SectionBook(bank))


def section_choices(fixed, source, weights, paths, progress):
    codes = []
    decoded = []
    costs = []
    errors = []
    starts = np.arange(0, len(source), SECTION_POINTS)
    for book in books_for(fixed.trace_book.pool):
        length = book.geometry.points
        selected = assign(book, blocks(source, length), blocks(weights, length), paths, progress)
        waveform = decode_blocks(book, selected).ravel()[:len(source)]
        codes.append(selected)
        decoded.append(waveform)
        ends = np.minimum(starts + SECTION_POINTS, len(source))
        costs.append(3 * ((ends - starts + length - 1) // length))
        errors.append(np.add.reduceat(weights * (source - waveform) ** 2, starts))
    return Choices(fixed, source, weights, codes, decoded, np.array(costs), np.array(errors),
                   float(np.sum(weights * (source - fixed.pcm) ** 2)))


def refit_banks(prepared, source_choices, selected, options):
    """Refit a bank only when all of its consumers are available for training."""
    trial = list(prepared)
    pools = {prepared[sid].trace_book.pool for sid, modes in selected}
    for pool in pools:
        members = [sid for sid, sample in enumerate(prepared)
                   if isinstance(sample.trace_book, SectionBook) and sample.trace_book.pool == pool]
        if any(sid not in source_choices or options[sid - 1].trace_reuse for sid in members):
            continue
        if any(sample.bits == TRANSFORM_FORMAT and sample.packed.startswith(pool) for sample in prepared):
            continue
        books = books_for(pool)
        selections = dict(selected)
        training = []
        for sid in members:
            choice = source_choices[sid]
            if sid in selections:
                for index, mode in enumerate(selections[sid]):
                    length = LENGTHS[mode]
                    start = index * SECTION_POINTS
                    end = min(start + SECTION_POINTS, len(choice.targets))
                    codes = choice.codes[mode][start // length:(end + length - 1) // length]
                    training.append((books[mode], codes, blocks(choice.targets[start:end], length),
                                     blocks(choice.weights[start:end], length)))
            else:
                length = prepared[sid].trace_book.fixed_points
                book = books[LENGTHS.index(length)]
                training.append((book, read_codes(book.geometry, prepared[sid].packed),
                                 blocks(choice.targets, length), blocks(choice.weights, length)))
        new_pool = refit(pool[:2048], training) + pool[2048:]
        if new_pool == pool:
            continue
        for sid in members:
            if sid in selections:
                trial[sid] = source_choices[sid].encode(selections[sid], new_pool)
            else:
                sample = prepared[sid]
                length = sample.trace_book.fixed_points
                book = replace(books[LENGTHS.index(length)], pool=new_pool[:2048])
                pcm = decode_blocks(book, read_codes(book.geometry, sample.packed)).ravel()[:len(sample.pcm)]
                trial[sid] = replace(sample, pcm=pcm, trace_book=SectionBook(new_pool, length))
    return trial


def optimize_sections(mod, timeline, settings, plan, progress=None):
    """Try whole-cartridge section allocations using the exporter's real layout."""
    from .convert import _build_rom, prepare, trace_layout
    from .playback_analysis import PlaybackAnalysis
    from .song_snr import FULL_BAND, SongReference, render_plan
    from .tracker import rom_budget

    prepared, stream, events, frames, options, changes, needed = plan
    budget=rom_budget(settings)
    if settings.mixer_rate != 15734:
        return plan
    fixed = [as_fixed_section(sample) for sample in prepared]
    if any(sample.bits == FORMAT and not isinstance(sample.trace_book, SectionBook) for sample in fixed):
        return plan
    choices = {}
    for sid, sample in enumerate(fixed[1:], 1):
        option = options[sid - 1]
        if not isinstance(sample.trace_book, SectionBook) or option.locked:
            continue
        report(progress, None, f'Evaluating Trace sections for instrument {sid}')
        source = prepare(mod.samples[sid - 1], replace(option, codec='pcm', bits=8), settings.filter)
        weights = PlaybackAnalysis(mod, timeline, settings, options, sid - 1).trace(option)[2]
        if np.any(weights):
            choices[sid] = section_choices(sample, source.pcm.astype(float),
                                           weights * option.priority, depth_for(settings.trace_depth).paths,
                                           progress)
    if not choices:
        return plan

    def candidate(samples, selected):
        shared = trace_layout(samples, stream, settings)
        if shared.end > budget:
            return None
        note = f'Variable Trace sections on {len(selected)} instrument(s)'
        proposal = (samples, stream, events, frames, options, [*changes, note], shared.end)
        try:
            _build_rom(mod, timeline, settings, proposal, shared=shared, validate_only=True)
        except ValueError as exc:
            if not str(exc).startswith('ARM code overlaps graphics tables.'):
                raise
            return None
        return proposal

    # Prices act across instruments, so increasing detail in one can be
    # paid for by cheaper sections elsewhere. Rank by weighted waveform
    # error and render only the best distinct fitting allocations.
    normalized = [float(np.max(choice.errors / choice.costs)) for choice in choices.values()]
    scale = max(1., max(normalized))
    tried = set()
    proposals = []
    for price in (0., *np.geomspace(scale * 1e-7, scale, 36)):
        selected = tuple((sid, modes) for sid, choice in choices.items()
                         if (modes := choice.modes(price)) is not None)
        if not selected or selected in tried:
            continue
        tried.add(selected)
        samples = list(fixed)
        error = sum(choice.fixed_error for choice in choices.values())
        for sid, modes in selected:
            choice = choices[sid]
            samples[sid] = choice.encode(modes)
            error += choice.errors[modes, np.arange(len(modes))].sum() - choice.fixed_error
        proposal = candidate(samples, selected)
        if proposal is not None:
            proposals.append((error, selected, proposal))
    if not proposals:
        return plan

    report(progress, None, 'Scoring Trace layouts against the full song')
    reference = SongReference(mod, timeline, settings, progress)

    def score(samples):
        pcm = render_plan(timeline, settings, samples, events, frames, progress)
        value = reference.score(pcm, FULL_BAND)
        return float('-inf') if value is None else value

    best = plan
    selected_modes = ()
    best_score = score(prepared) if needed <= budget else float('-inf')
    for _, selected, proposal in sorted(proposals, key=lambda item: item[0])[:3]:
        value = score(proposal[0])
        if value > best_score or best is plan and needed > budget:
            best, best_score, selected_modes = proposal, value, selected
    if not selected_modes:
        return plan
    polished = refit_banks(best[0], choices, selected_modes, options)
    if any(a is not b for a, b in zip(polished, best[0])):
        proposal = candidate(polished, selected_modes)
        if proposal is not None and score(polished) > best_score:
            best = proposal
    return best
