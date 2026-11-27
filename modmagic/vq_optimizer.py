"""Offline search for shared VQ16 codebooks with the existing integer decoder."""
from dataclasses import dataclass
import time

import numpy as np

from .sample_codec import BLOCK, HEADER, encode_weighted


def waveforms(book):
    """The 256 legal decoder outputs in code-byte order."""
    shape = np.frombuffer(book, dtype=np.int8).astype(np.int16).reshape(16, BLOCK)
    return ((np.arange(1, 17)[:, None, None] * shape) >> 4).reshape(256, BLOCK).astype(np.float32)


@dataclass
class Instrument:
    number: int
    pcm: np.ndarray
    reads: np.ndarray
    loop_start: int
    priority: float = 1.


@dataclass(frozen=True)
class Profile:
    local: float
    detail: float
    level: float
    boundary: float
    stretch: float
    spectrum: float = 0.


PROFILES = (
    Profile(.45, .25, .6, .55, 1.12),
    Profile(.75, .45, 1.1, .85, 1.28),
    Profile(.30, .15, 1.6, .45, 1.34),
    Profile(.80, .70, .75, 1.15, 1.16),
    Profile(.55, .45, 2.1, .65, 1.45),
    Profile(.60, .15, 1.0, .75, 1.15, .35),
    Profile(.55, .12, 1.8, .70, 1.20, .65),
    Profile(.40, .22, .20, .50, 1.02),
    Profile(.15, .08, .12, .35, 1.02),
    Profile(.72, .25, 2.2, .60, 1.72, .60),
)
EVALUATION = Profile(.55, .32, 1.15, .7, 1., .30)
_WINDOW = np.hanning(BLOCK + 2)[1:-1].astype(np.float32)
_BANDS = (slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 9))


def block_bands(blocks):
    spectrum = np.abs(np.fft.rfft(blocks * _WINDOW, axis=1))**2
    return np.stack([np.sqrt(spectrum[:, bins].sum(1) / BLOCK) for bins in _BANDS], axis=1)


class Blocks:
    def __init__(self, instrument, local):
        self.instrument = instrument
        pcm = instrument.pcm
        padding = (-len(pcm)) % BLOCK
        self.x = np.pad(pcm, (0, padding)).reshape(-1, BLOCK).astype(np.float32)
        raw = np.pad(instrument.reads, (0, padding)).reshape(self.x.shape).astype(np.float64)
        # Blend whole-instrument error with local error, giving quiet syllables
        # their own share of the objective. The floor limits near-silence boost.
        energy = (raw * self.x**2).sum()
        global_power = energy / max(1., raw.sum())
        block_energy = (raw * self.x**2).sum(axis=1)
        smoothed = np.convolve(np.pad(block_energy, (3, 3), mode='edge'),
                               np.ones(7) / 7, mode='valid')
        local_gain = np.clip((block_energy + global_power * raw.sum(1)) /
                             np.maximum(2 * smoothed, 1.), .35, 6.)
        # Normalize by local weighted power; low-level active passages matter
        # without amplifying inaudible samples or partial-block padding.
        local_power = smoothed / np.maximum(
            np.convolve(np.pad(raw.sum(1), (3, 3), mode='edge'), np.ones(7) / 7, mode='valid'), 1.)
        local_gain = np.clip(global_power / np.maximum(local_power, 1.), .25, 8.) * local_gain**.25
        raw *= ((1 - local) + local * local_gain)[:, None]
        self.w = (raw / max(1., (raw * self.x**2).sum(), raw.sum())).astype(np.float32)
        self.w_x = self.w * self.x
        self.power = (self.w_x * self.x).sum(1)
        self.diff = np.diff(self.x, axis=1)
        self.dw = np.minimum(self.w[:, 1:], self.w[:, :-1])
        self.dw_x = self.dw * self.diff
        self.spectral = block_bands(self.x)
        self.sw = self.w.mean(1)[:, None] / 4
        # Compare the reconstructed jump with the original jump, including
        # real transients. Using per-point weights preserves unused tails.
        self.jump_weight = np.minimum(self.w[1:, 0], self.w[:-1, -1])

    def distances(self, waves, profile):
        power = self.w @ (waves * waves).T
        costs = power - (2 * profile.stretch) * (self.w_x @ waves.T)
        if profile.level:
            # Amplitude shrinkage is common with an MSE-only codebook.
            # Penalize block RMS mismatch, normalized by the same read weights.
            costs += profile.level * (np.sqrt(power) - np.sqrt(self.power[:, None]))**2
        if profile.detail:
            delta = np.diff(waves, axis=1)
            costs += profile.detail * (self.dw @ (delta * delta).T - 2 * (self.dw_x @ delta.T))
        if profile.spectrum:
            bands = block_bands(waves)
            spectral = (bands**2).sum(1) - 2 * self.spectral @ bands.T
            costs += profile.spectrum * self.sw * spectral
        return costs

    def loss(self, y, profile):
        error = self.x - y
        power = (self.w * y**2).sum(1)
        level = ((np.sqrt(self.power) - np.sqrt(power))**2).sum()
        detail = (self.dw * np.diff(error, axis=1)**2).sum()
        jumps = (self.jump_weight * (error[1:, 0] - error[:-1, -1])**2).sum()
        loop = self.instrument.loop_start
        if loop < len(self.instrument.pcm):
            end = len(self.instrument.pcm) - 1
            flat = error.ravel()
            weights = self.w.ravel()
            jumps += min(weights[end], weights[loop]) * (flat[end] - flat[loop])**2
        spectrum = (self.sw * (self.spectral - block_bands(y))**2).sum() if profile.spectrum else 0.
        return float((self.w * error**2).sum() + profile.detail * detail +
                     profile.level * level + profile.boundary * jumps + profile.spectrum * spectrum)

    def encode(self, waves, profile, beam=1, dac_cost=None):
        cost = self.distances(waves, profile)
        if dac_cost is not None:
            # Sum the exact DAC-domain costs of the legal signed values
            # selected by each candidate at each sample address.
            values = (waves + 128).astype(np.intp)
            for point in range(BLOCK):
                cost += dac_cost[point::BLOCK][:, values[:, point]]
        if beam == 1 or not profile.boundary:
            return cost.argmin(axis=1).astype(np.uint8)
        top = np.argpartition(cost, beam - 1, axis=1)[:, :beam]
        unary = np.take_along_axis(cost, top, axis=1)
        first = waves[top[1:], 0] - self.x[1:, :1]
        last = waves[top[:-1], -1] - self.x[:-1, -1:]
        edge = profile.boundary * self.jump_weight[:, None, None] * (first[:, None] - last[:, :, None])**2
        parents = np.empty(top.shape, dtype=np.uint8)
        choices = np.arange(beam)
        previous = unary[0]
        for row, pair in enumerate(edge, 1):
            transitions = previous[:, None] + pair
            parent = transitions.argmin(axis=0)
            parents[row] = parent
            previous = unary[row] + transitions[parent, choices]
        code = np.empty(len(top), dtype=np.uint8)
        chosen = previous.argmin()
        for row in range(len(top) - 1, 0, -1):
            code[row] = top[row, chosen]
            chosen = parents[row, chosen]
        code[0] = top[0, chosen]
        self._refine_loop(code, top, cost, waves, profile.boundary)
        return code

    def _refine_loop(self, codes, top, costs, waves, boundary):
        # The loop adds an edge outside the linear trellis. Update its two
        # endpoint blocks while including the ordinary edges they touch.
        loop = self.instrument.loop_start
        end = len(self.instrument.pcm) - 1
        if loop > end:
            return
        start_block, start_point = divmod(loop, BLOCK)
        end_block, end_point = divmod(end, BLOCK)
        edge_weight = min(self.w[start_block, start_point], self.w[end_block, end_point])
        for row in (start_block, end_block) if start_block != end_block else (start_block,):
            choices = top[row]
            err = waves[choices] - self.x[row]
            distance = costs[row, choices].copy()
            if row > 0:
                prev = waves[codes[row - 1], -1] - self.x[row - 1, -1]
                distance += boundary * self.jump_weight[row - 1] * (prev - err[:, 0])**2
            if row + 1 < len(codes):
                nxt = waves[codes[row + 1], 0] - self.x[row + 1, 0]
                distance += boundary * self.jump_weight[row] * (nxt - err[:, -1])**2
            a = err[:, start_point] if row == start_block else (
                waves[codes[start_block], start_point] - self.x[start_block, start_point])
            b = err[:, end_point] if row == end_block else (
                waves[codes[end_block], end_point] - self.x[end_block, end_point])
            distance += boundary * edge_weight * (a - b)**2
            codes[row] = choices[distance.argmin()]


@dataclass(frozen=True)
class Solution:
    books: tuple
    groups: tuple
    codes: tuple
    losses: tuple
    score: float

    def payload(self, index):
        return self.books[self.groups[index]] + self.codes[index]


def quality(losses, priorities):
    losses = np.asarray(losses)
    return float(np.average(losses, weights=priorities) + .20 * np.quantile(losses, .90))


def _matrix(items, books, profile):
    columns = []
    for book in books:
        waves = waveforms(book)
        columns.append([item.loss(waves[item.encode(waves, profile)], profile) for item in items])
    return np.array(columns).T


def _pooled_seed(items, rng):
    """Diverse waveform seeds, with instrument and playback weights."""
    blocks = np.concatenate([item.x for item in items])
    weights = np.concatenate([item.w * item.instrument.priority for item in items])
    peaks = np.max(np.abs(blocks), axis=1)
    shapes = np.zeros((16, BLOCK), dtype=np.float32)
    normalized = blocks * (125 / np.maximum(1, peaks))[:, None]
    # Each seed needs to account for the gain its normalized shape requires.
    weights *= (peaks[:, None] / 125)**2
    distance = (weights * normalized**2).sum(1)
    for k in range(1, 16):
        if distance.sum() <= 0:
            break
        probabilities = distance.astype(np.float64)
        probabilities /= probabilities.sum()
        shapes[k] = normalized[rng.choice(len(distance), p=probabilities)]
        distance = np.minimum(distance, (weights * (normalized - shapes[k])**2).sum(1))
    return np.rint(shapes).astype(np.int8).tobytes()


def _shape_fit(items, book, profile, rng, reseed, beam=1):
    """Decoder-aware assignment, followed by gain-weighted shape updates."""
    waves = waveforms(book)
    shapes = np.frombuffer(book, dtype=np.int8).astype(np.float64).reshape(16, BLOCK)
    numerator = np.zeros_like(shapes)
    denominator = np.zeros_like(shapes)
    dnum = np.zeros((16, BLOCK - 1))
    dden = np.zeros_like(dnum)
    seed_blocks = []
    seed_errors = []
    for item in items:
        codes = item.encode(waves, profile, beam)
        decoded = waves[codes]
        shape_id = codes & 15
        gains = ((codes >> 4).astype(float) + 1)[:, None] / 16
        priority = item.instrument.priority
        # Push towards the original block RMS while bounding the boost.
        power = (item.w * decoded**2).sum(1)
        ratio = np.sqrt(item.power / np.maximum(power, 1e-12))
        boost = np.clip(1 + .38 * profile.level * (ratio - 1), .85, profile.stretch + .4)
        targets = item.x * (boost * profile.stretch)[:, None]
        weights = item.w * priority
        np.add.at(numerator, shape_id, weights * gains * (targets + (1 - gains) * .5))
        np.add.at(denominator, shape_id, weights * gains**2)
        if beam > 1:
            # Solve each shape against the current decoded neighbors. The
            # following pass reassigns codes and updates the neighbors again.
            jump_weight = profile.boundary * item.jump_weight * priority
            residual = decoded - item.x
            np.add.at(numerator[:, 0], shape_id[1:],
                      jump_weight * gains[1:, 0] * (item.x[1:, 0] + residual[:-1, -1]))
            np.add.at(numerator[:, -1], shape_id[:-1],
                      jump_weight * gains[:-1, 0] * (item.x[:-1, -1] + residual[1:, 0]))
            np.add.at(denominator[:, 0], shape_id[1:], jump_weight * gains[1:, 0]**2)
            np.add.at(denominator[:, -1], shape_id[:-1], jump_weight * gains[:-1, 0]**2)
        np.add.at(dnum, shape_id, item.dw * priority * gains * item.diff)
        np.add.at(dden, shape_id, item.dw * priority * gains**2)
        error = (item.w * (item.x - decoded)**2).sum(1) * priority
        index = np.argsort(error)[-min(40, len(error)):]
        seed_blocks.append(item.x[index])
        seed_errors.append(error[index])
    diff = np.diff(np.eye(BLOCK), axis=0)
    for k in range(1, 16):
        a = np.diag(denominator[k]) + profile.detail * (diff.T * dden[k]) @ diff
        b = numerator[k] + profile.detail * diff.T @ dnum[k]
        ridge = max(1e-12, float(np.max(denominator[k])) * .002)
        fitted = np.linalg.solve(a + ridge * np.eye(BLOCK), b + ridge * shapes[k])
        shapes[k] = .28 * shapes[k] + .72 * fitted
    if reseed:
        # Recycle a lightly used shape or split a hard cluster with one of
        # its high-residual source blocks, sometimes allowing both polarities.
        counts = denominator[1:].sum(1)
        k = int(rng.choice(np.argsort(counts)[:5])) + 1
        scores = np.concatenate(seed_errors)
        if scores.sum() > 0:
            vector = np.concatenate(seed_blocks)[rng.choice(len(scores), p=scores / scores.sum())]
            shapes[k] = vector * (125 / max(1, np.max(np.abs(vector))))
    return np.clip(np.rint(shapes), -128, 127).astype(np.int8).tobytes()


def _polish(items, book, codes, profile, rng):
    """Search all signed byte values at one coordinate with fixed codes.

    With the neighboring decoded points fixed, waveform and first-difference
    errors are quadratic in the point being updated. Aggregate by code byte
    so the cost of evaluating 256 byte values is independent of song length.
    """
    shapes = np.frombuffer(book, dtype=np.int8).reshape(16, BLOCK).copy()
    signed = np.arange(-128, 128, dtype=np.int32)
    decoded_options = (np.arange(1, 17)[:, None] * signed) >> 4
    code_ids = [np.frombuffer(code, dtype=np.uint8) for code in codes]
    residuals = [waveforms(book)[ids] - item.x for ids, item in zip(code_ids, items)]
    for point in rng.permutation(BLOCK):
        quadratic = np.zeros(256)
        linear = np.zeros(256)
        for item, ids, residual in zip(items, code_ids, residuals):
            weights = item.w[:, point].copy()
            targets = weights * item.x[:, point] * profile.stretch
            if point:
                weight = profile.detail * item.dw[:, point - 1]
                weights += weight
                targets += weight * (item.x[:, point] + residual[:, point - 1])
            if point + 1 < BLOCK:
                weight = profile.detail * item.dw[:, point]
                weights += weight
                targets += weight * (item.x[:, point] + residual[:, point + 1])
            if point == 0:
                weight = profile.boundary * item.jump_weight
                weights[1:] += weight
                targets[1:] += weight * (item.x[1:, point] + residual[:-1, -1])
            if point == BLOCK - 1:
                weight = profile.boundary * item.jump_weight
                weights[:-1] += weight
                targets[:-1] += weight * (item.x[:-1, point] + residual[1:, 0])
            quadratic += item.instrument.priority * np.bincount(ids, weights, minlength=256)
            linear += item.instrument.priority * np.bincount(ids, targets, minlength=256)
        q = quadratic.reshape(16, 16).T
        l = linear.reshape(16, 16).T
        cost = q @ (decoded_options**2) - 2 * (l @ decoded_options)
        previous = shapes[1:, point].astype(int)
        best = cost[1:].argmin(1)
        keep = cost[1:, :][np.arange(15), previous + 128] <= cost[1:, :][np.arange(15), best]
        shapes[1:, point] = np.where(keep, previous, signed[best])
        for item, ids, residual in zip(items, code_ids, residuals):
            values = (shapes[ids & 15, point].astype(np.int16) * ((ids >> 4) + 1)) >> 4
            residual[:, point] = values - item.x[:, point]
    return shapes.tobytes()


def optimize(instruments, banks=4, *, initial_books=(), baseline_codes=(), baseline_groups=(),
             rounds=80, seconds=None, beam=16, seed=260016, on_candidate=None,
             recode=None, extra_seeds=(), extra_solutions=(), progress=None):
    """Train and select legal shared codebooks for any prepared instrument bank.

    Optional baseline payloads enter the same evaluation and can win. The
    search budget limits training; preparing input and evaluating a finalist
    may take additional time. The callback may reject or rank a candidate
    using the rendered song, while the search keeps an independent loss rank.
    """
    if (not instruments or not 1 <= banks <= 31 or not 2 <= beam <= 64 or rounds < 0 or
            (seconds is not None and (not np.isfinite(seconds) or seconds <= 0))):
        raise ValueError('Require instruments, 1–31 banks, beam 2–64 and nonnegative rounds.')
    for i in instruments:
        if (not len(i.pcm) or i.pcm.ndim != 1 or i.pcm.dtype.kind != 'i' or
                i.pcm.min() < -128 or i.pcm.max() > 127 or i.reads.shape != i.pcm.shape or
                not np.all(np.isfinite(i.reads)) or np.any(i.reads < 0) or
                not 0 <= i.loop_start <= len(i.pcm) or
                not np.isfinite(i.priority) or i.priority <= 0):
            raise ValueError(f'Invalid waveform, read weights, loop or priority for sample {i.number}.')
    if initial_books and (len(initial_books) != banks or
                          any(len(b) != HEADER or any(b[:BLOCK]) for b in initial_books)):
        raise ValueError('Supply one 256-byte book per bank with an all-zero first shape.')
    if any(len(b) != HEADER or any(b[:BLOCK]) for b in extra_seeds):
        raise ValueError('Extra seeds must be 256-byte books with an all-zero first shape.')
    rng = np.random.default_rng(seed)
    deadline = time.monotonic() + seconds if seconds is not None else float('inf')
    evaluation = [Blocks(i, EVALUATION.local) for i in instruments]
    priorities = [i.priority for i in instruments]
    training = [[Blocks(i, p.local) for i in instruments] for p in PROFILES]
    pool = [encode_weighted(i.pcm.astype(np.int8).tobytes(), i.reads.astype('<f4').tobytes())[:HEADER]
            for i in instruments]
    seeds = list(pool)
    pool = list(dict.fromkeys(seeds + list(initial_books) + list(extra_seeds)))
    base_costs = _matrix(evaluation, pool, EVALUATION)
    best = None
    best_rank = float('inf')
    leaders = []

    def consider(books, groups, codes):
        nonlocal best, best_rank
        waves = [waveforms(book) for book in books]
        losses = tuple(item.loss(waves[g][np.frombuffer(code, dtype=np.uint8)], EVALUATION)
                       for item, g, code in zip(evaluation, groups, codes, strict=True))
        solution = Solution(tuple(books), tuple(map(int, groups)), tuple(codes), losses,
                            quality(losses, priorities))
        if any(solution == other for other in leaders):
            return
        leaders.append(solution)
        leaders.sort(key=lambda other: other.score)
        del leaders[8:]
        rank = on_candidate(solution) if on_candidate else solution.score
        if rank < best_rank:
            best, best_rank = solution, rank
            if progress:
                progress(f'New best: selection {rank:.5f}, decoder loss {solution.score:.5f}')

    def finalist(books, profile):
        waves = [waveforms(b) for b in books]
        # Pick each instrument's best book and trellis objective using the
        # fixed evaluator. Shortlist two books by their greedy costs first.
        greedy = _matrix(evaluation, books, EVALUATION)
        groups = []
        codes = []
        for row, item in enumerate(evaluation):
            choice = None
            for bank in np.argsort(greedy[row])[:2]:
                for encoding in dict.fromkeys((EVALUATION, profile)):
                    code = item.encode(waves[bank], encoding, beam)
                    loss = item.loss(waves[bank][code], EVALUATION)
                    if choice is None or loss < choice[0]:
                        choice = (loss, bank, code.tobytes())
            _, bank, code = choice
            groups.append(bank)
            codes.append(code)
        consider(books, groups, codes)

    def validate_codes(books, groups, codes):
        if (len(books) != banks or len(codes) != len(instruments) or
                len(groups) != len(instruments) or any(not 0 <= g < banks for g in groups) or
                any(len(c) != len(b.x) for c, b in zip(codes, evaluation))):
            raise ValueError('A seed solution requires a valid bank and complete codes for every instrument.')

    if baseline_codes:
        validate_codes(initial_books, baseline_groups, baseline_codes)
        consider(initial_books, baseline_groups, baseline_codes)
    if initial_books:
        finalist(list(initial_books), EVALUATION)
    for candidate in extra_solutions:
        validate_codes(candidate.books, candidate.groups, candidate.codes)
        consider(candidate.books, candidate.groups, candidate.codes)
    if extra_seeds:
        for offset in range(0, len(extra_seeds) - banks + 1, banks):
            finalist(extra_seeds[offset:offset + banks], EVALUATION)
    for trial in range(rounds + 1):
        if trial and time.monotonic() >= deadline:
            break
        profile = PROFILES[trial % len(PROFILES)]
        items = training[trial % len(PROFILES)]
        if leaders and trial % 4 != 0:
            parent = best if trial % 4 == 1 else leaders[int(rng.integers(len(leaders)))]
            books = list(parent.books)
            if trial % 4 == 3:
                worst = int(np.argmax(np.array(parent.losses) * priorities))
                bank = parent.groups[worst]
                donor = seeds[worst] if trial % 3 else pool[int(rng.integers(len(pool)))]
                if trial % 8 == 3:
                    # Partial crossover preserves the bank's useful shapes.
                    target_shapes = rng.choice(np.arange(1, 16), size=4, replace=False)
                    source_shapes = rng.choice(np.arange(1, 16), size=4, replace=False)
                    mixed = bytearray(books[bank])
                    for target, source in zip(target_shapes, source_shapes):
                        mixed[target*BLOCK:(target+1)*BLOCK] = donor[source*BLOCK:(source+1)*BLOCK]
                    books[bank] = bytes(mixed)
                else:
                    books[bank] = donor
        else:
            available = base_costs.copy()
            best_cost = np.full(len(items), np.inf)
            books = []
            for bank in range(banks):
                scores = [quality(np.minimum(best_cost, c), priorities) for c in available.T]
                # Diversify starting group partitions over repeated trials.
                shortlist = np.argsort(scores)[:min(4, len(scores))]
                index = int(rng.choice(shortlist)) if trial else int(shortlist[0])
                books.append(pool[index])
                best_cost = np.minimum(best_cost, base_costs[:, index])
                available[:, index] = np.inf
        if trial % 8 == 4:
            groups = _matrix(items, books, profile).argmin(1)
            books = [_pooled_seed([item for item, g in zip(items, groups) if g == bank], rng)
                     if bank in groups else book for bank, book in enumerate(books)]
        local_best = None
        for step in range(14):
            costs = _matrix(items, books, profile)
            groups = costs.argmin(1)
            score = quality(costs.min(1), priorities)
            if local_best is None or score < local_best[0]:
                local_best = (score, list(books))
            if time.monotonic() >= deadline:
                break
            updated = []
            for bank, book in enumerate(books):
                members = [item for item, g in zip(items, groups) if g == bank]
                if members:
                    updated.append(_shape_fit(members, book, profile, rng, reseed=step in (0, 4, 8),
                                              beam=8 if trial % 5 == 2 and step >= 7 else 1))
                else:
                    worst = int(np.argmax(costs.min(1) * priorities))
                    updated.append(seeds[worst] if seeds[worst] not in books else pool[int(rng.integers(len(pool)))])
            if updated == books:
                break
            books = updated
        if progress:
            progress(f'Search {trial + 1}/{rounds + 1}, training loss {local_best[0]:.5f}')
        finalist(local_best[1], profile)
        if trial % 5 == 2 and time.monotonic() < deadline:
            finalist(books, profile)
    if rounds:
        if progress:
            progress('Polishing signed codebook values with exact decoder arithmetic')
        for parent in dict.fromkeys([best, *leaders[:2]]):
            for stretch in (1., 1.16, 1.32):
                source = parent
                profile = Profile(EVALUATION.local, EVALUATION.detail, EVALUATION.level,
                                  EVALUATION.boundary, stretch, EVALUATION.spectrum)
                for _ in range(3):
                    books = list(source.books)
                    codes = list(source.codes)
                    for bank, book in enumerate(books):
                        members = [i for i, group in enumerate(source.groups) if group == bank]
                        if not members:
                            continue
                        books[bank] = _polish([evaluation[i] for i in members], book,
                                              [codes[i] for i in members], profile, rng)
                        waves = waveforms(books[bank])
                        for i in members:
                            codes[i] = evaluation[i].encode(waves, profile, beam).tobytes()
                    consider(books, source.groups, codes)
                    if tuple(books) == source.books and tuple(codes) == source.codes:
                        break
                    source = Solution(tuple(books), source.groups, tuple(codes), (), 0.)
    if recode:
        if progress:
            progress('Refitting finalist codes against TIA output thresholds')
        # Compare perceptual trellis results with candidates recoded against
        # the song's quantized mix. Include the leading decoder-loss solutions
        # because the mix and isolated sample objectives can rank books differently.
        for parent in dict.fromkeys([best, *leaders[:3]]):
            for strength in (.20, .55, 1.1):
                source = parent
                for _ in range(2):
                    updated = recode(source, evaluation, beam, strength, rng)
                    consider(updated.books, updated.groups, updated.codes)
                    if updated.codes == source.codes:
                        break
                    source = updated
    return best
