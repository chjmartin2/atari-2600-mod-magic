"""Joint waveform-pool and skip-menu search for the global trace codec."""
from dataclasses import dataclass

import numpy as np

from .trace_codec import BLOCK, RUN, POOL_SIZE, POOL_MASK, DEFAULT_SKIPS, addresses

GAIN = np.arange(1, 17, dtype=np.int32)
START = np.arange(POOL_SIZE, dtype=np.int32)
SIGNED = np.arange(-128, 128, dtype=np.int32)
GAIN_VALUES = (GAIN[:, None] * SIGNED) >> 4
JOIN_WEIGHT = .5


@dataclass
class Training:
    target: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_samples(cls, samples, local=.4):
        targets, weights = [], []
        for pcm, reads, priority in samples:
            pad = (-len(pcm)) % BLOCK
            x = np.pad(pcm, (0, pad)).reshape(-1, BLOCK).astype(np.float32)
            w = np.pad(reads, (0, pad)).reshape(x.shape).astype(np.float64)
            power = (w * x**2).sum() / max(w.sum(), 1.)
            w *= (1 - local) + local * np.clip(power / np.maximum(
                (w * x**2).sum(1) / np.maximum(w.sum(1), 1.), 1.), .25, 6.)[:, None]
            w *= priority / max((w * x**2).sum(), w.sum(), 1.)
            targets.append(x)
            weights.append(w.astype(np.float32))
        return cls(np.concatenate(targets), np.concatenate(weights))


def scaled_runs(pool, width=RUN):
    index = (START[:, None] + np.arange(width)) & POOL_MASK
    return ((GAIN[:, None, None] * pool[index]) >> 4).astype(np.float32)


def search(data, pool, skips, batch_size=32, *, boundary_context=None):
    """Exact minimum over all 16,777,216 selectors for each weighted slice.

    A suffix state is indexed by its start and the whole slice's gain.
    Every edge adds the distortion at its join, so the recurrence accounts
    for both adjacent runs without enumerating full waveforms.
    """
    runs = scaled_runs(pool)
    waves = runs.reshape(-1, RUN).T.copy()
    square = waves**2
    edges = []
    for row in skips:
        transitions = (START + RUN + np.asarray(row)[:, None]) & POOL_MASK
        jumps = [runs[:, slots, 0] - runs[:, :, -1] for slots in transitions]
        edges.append((transitions, jumps))
    codes = []
    if boundary_context is not None:
        left_error, left_weight, right_error, right_weight = boundary_context
    for left in range(0, len(data.target), batch_size):
        x = data.target[left:left + batch_size]
        w = data.weights[left:left + batch_size]
        shape = (len(x), 16, POOL_SIZE)
        costs = [(w[:, j:j+RUN] @ square - 2 * (w[:, j:j+RUN] * x[:, j:j+RUN]) @ waves
                  ).reshape(shape) for j in range(0, BLOCK, RUN)]
        if boundary_context is not None:
            a = slice(left, left + len(x))
            costs[0] += left_weight[a, None, None] * (
                runs[None, :, :, 0] - x[:, None, :1] - left_error[a, None, None])**2
            costs[-1] += right_weight[a, None, None] * (
                runs[None, :, :, -1] - x[:, None, -1:] - right_error[a, None, None])**2
        suffix = costs[-1]
        paths = [None] * 3
        for j in (2, 1, 0):
            point = (j + 1) * RUN
            weight = (JOIN_WEIGHT * np.minimum(w[:, point], w[:, point - 1]))[:, None, None]
            desired_jump = (x[:, point] - x[:, point - 1])[:, None, None]
            transitions, jumps = edges[j]
            best = np.full(shape, np.inf, np.float32)
            best_path = np.zeros(shape, np.uint8)
            for k, (slots, jump) in enumerate(zip(transitions, jumps, strict=True)):
                cost = np.take(suffix, slots, axis=2) + weight * (jump - desired_jump)**2
                mask = cost < best
                np.copyto(best, cost, where=mask)
                np.copyto(best_path, k, where=mask)
            suffix = costs[j] + best
            paths[j] = best_path
        ids = suffix.reshape(len(x), -1).argmin(1)
        gain, start = ids // POOL_SIZE, ids & POOL_MASK
        pos = start
        picks = np.zeros(len(ids), np.int32)
        for j, path in enumerate(paths):
            pick = path[np.arange(len(x)), gain, pos].astype(np.int32)
            picks |= pick << (3 * j)
            pos = edges[j][0][pick, pos]
        codes.append(((ids // POOL_SIZE) << 20) | (picks << 11) | (ids & POOL_MASK))
    return np.concatenate(codes).astype(np.int32)


def refine_boundaries(data, lengths, pool, skips, codes):
    """Reselect alternating slices against fixed neighbors, preserving geometry."""
    result = codes.copy()
    count = len(codes)
    previous = np.arange(count, dtype=int) - 1
    following = np.arange(count, dtype=int) + 1
    offset = 0
    for length in lengths:
        n = (length + BLOCK - 1) // BLOCK
        previous[offset] = offset
        following[offset + n - 1] = offset + n - 1
        offset += n
    if offset != count:
        raise ValueError('Instrument lengths do not match the trace selectors.')
    left_weight = JOIN_WEIGHT * np.minimum(data.weights[:, 0], data.weights[previous, -1])
    right_weight = JOIN_WEIGHT * np.minimum(data.weights[:, -1], data.weights[following, 0])
    left_weight[previous == np.arange(count)] = 0
    right_weight[following == np.arange(count)] = 0
    for parity in range(2):
        ids = np.arange(parity, count, 2)
        decoded, _ = reconstruction(data, pool, skips, result)
        error = decoded - data.target
        context = (error[previous[ids], -1], left_weight[ids],
                   error[following[ids], 0], right_weight[ids])
        result[ids] = search(Training(data.target[ids], data.weights[ids]), pool, skips, boundary_context=context)
    return result


def reconstruction(data, pool, skips, codes):
    points = addresses(codes, skips)
    y = ((pool[points].astype(np.int32) * ((codes >> 20) + 1)[:, None]) >> 4)
    residual = y - data.target
    joints = np.arange(RUN, BLOCK, RUN)
    point_cost = np.sum(data.weights * residual**2, dtype=np.float64)
    joint_cost = np.sum(np.minimum(data.weights[:, joints], data.weights[:, joints - 1]) *
                        (residual[:, joints] - residual[:, joints - 1])**2, dtype=np.float64)
    return y, float(point_cost + JOIN_WEIGHT * joint_cost)


def refit_pool(data, pool, skips, codes):
    """For assigned traces, optimize each stored byte over all 256 values."""
    index = ((codes >> 20)[:, None] * POOL_SIZE + addresses(codes, skips)).ravel()
    size = 16 * POOL_SIZE
    weight = np.bincount(index, data.weights.ravel(), minlength=size).reshape(16, POOL_SIZE)
    target = np.bincount(index, (data.weights * data.target).ravel(), minlength=size).reshape(weight.shape)
    objective = weight.T @ (GAIN_VALUES**2) - 2 * target.T @ GAIN_VALUES
    current = pool.astype(int) + 128
    best = objective.argmin(1)
    improvement = objective[START, current] - objective[START, best]
    return np.where(improvement > 1e-12, SIGNED[best], pool).astype(np.int16)


def refine_pool_joins(data, pool, skips, codes):
    """Also account for join errors when updating heavily shared pool bytes."""
    points = addresses(codes, skips)
    level = codes >> 20
    joints = np.arange(RUN, BLOCK, RUN)
    left, right = points[:, joints - 1], points[:, joints]
    desired = data.target[:, joints] - data.target[:, joints - 1]
    weight = JOIN_WEIGHT * np.minimum(data.weights[:, joints], data.weights[:, joints - 1])
    gain = np.broadcast_to(level[:, None], left.shape)
    # A join reading the same address twice always has zero decoded jump.
    live = left != right
    a, b, g = left[live], right[live], gain[live]
    target, w = desired[live], weight[live]
    n = 16 * POOL_SIZE
    index = (level[:, None] * POOL_SIZE + points).ravel()
    aa, bb = g * POOL_SIZE + a, g * POOL_SIZE + b
    point_w = np.bincount(index, data.weights.ravel(), minlength=n)
    point_target = np.bincount(index, (data.weights * data.target).ravel(), minlength=n)
    total_w = point_w + np.bincount(aa, w, minlength=n) + np.bincount(bb, w, minlength=n)
    fixed_square = total_w.reshape(16, POOL_SIZE).T @ (GAIN_VALUES**2)
    best_pool = pool.copy()
    _, best_loss = reconstruction(data, pool, skips, codes)
    for _ in range(3):
        xa, xb = GAIN_VALUES[g, best_pool[a] + 128], GAIN_VALUES[g, best_pool[b] + 128]
        total_target = point_target + np.bincount(aa, w * (xb - target), minlength=n)
        total_target += np.bincount(bb, w * (xa + target), minlength=n)
        objective = fixed_square - 2 * (total_target.reshape(16, POOL_SIZE).T @ GAIN_VALUES)
        ids = objective.argmin(1)
        current = best_pool.astype(int) + 128
        improvement = objective[START, current] - objective[START, ids]
        proposal = np.where(improvement > 1e-12, SIGNED[ids], best_pool).astype(np.int16)
        _, loss = reconstruction(data, proposal, skips, codes)
        if loss >= best_loss - 1e-12:
            break
        best_pool, best_loss = proposal, loss
    return best_pool


def learn_menu(data, pool, skips, codes, join):
    """Optimize one join's eight alternatives across all possible jump values.

    Hold each slice's prefix, gain and later skips fixed. A candidate jump
    shifts every remaining run, so its value depends on the trained pool,
    the other two joins, and the points actually used by the song.
    """
    runs = scaled_runs(pool)
    points = addresses(codes, skips)[:, ::RUN]
    gain = codes >> 20
    costs = []
    for left in range(0, len(codes), 64):
        indices = slice(left, left + 64)
        x, w, g = data.target[indices], data.weights[indices], gain[indices]
        starts = points[indices]
        # Index columns by the new skip, not relative to the old skip.
        base = (starts[:, join] + RUN) & POOL_MASK
        candidate = (base[:, None] + START) & POOL_MASK
        previous = runs[g, starts[:, join], -1][:, None]
        cost = np.zeros(candidate.shape, np.float32)
        for j in range(join + 1, 4):
            if j > join + 1:
                delta = (starts[:, j] - starts[:, j - 1]) & POOL_MASK
                candidate = (candidate + delta[:, None]) & POOL_MASK
            a = j * RUN
            y = runs[g[:, None], candidate]
            residual = y - x[:, None, a:a+RUN]
            cost += np.einsum('bij,bj,bij->bi', residual, w[:, a:a+RUN], residual, optimize=False)
            edge_error = (y[:, :, 0] - previous) - (x[:, a] - x[:, a-1])[:, None]
            cost += (JOIN_WEIGHT * np.minimum(w[:, a], w[:, a-1]))[:, None] * edge_error**2
            previous = y[:, :, -1]
        costs.append(cost)
    costs = np.concatenate(costs)
    # Exchange one slot at a time; test every replacement for every slot.
    menu = list(skips[join])
    for _ in range(3):
        best = (float(costs[:, menu].min(1).sum(dtype=np.float64)), None, None)
        for slot in range(8):
            others = menu[:slot] + menu[slot+1:]
            remaining = costs[:, others].min(1)
            totals = np.minimum(remaining[:, None], costs).sum(0, dtype=np.float64)
            totals[others] = np.inf
            pick = int(totals.argmin())
            if totals[pick] + 1e-10 < best[0]:
                best = (totals[pick], slot, pick)
        if best[1] is None:
            break
        menu[best[1]] = best[2]
    updated = list(skips)
    updated[join] = tuple(menu)
    return tuple(updated)


def seed_pool(data, rng):
    """Seed with diverse source runs, including quiet but audible material."""
    x = data.target.reshape(-1, RUN)
    weights = data.weights.reshape(x.shape).sum(1)
    peak = np.max(abs(x), axis=1)
    eligible = np.flatnonzero((weights > 0) & (peak >= 3))
    if not len(eligible):
        return np.zeros(POOL_SIZE, np.int16)
    ids = rng.choice(eligible, min(4096, len(eligible)), replace=False)
    candidates = x[ids] * (112 / peak[ids, None])
    priority = np.sqrt(weights[ids]) * np.minimum(peak[ids], 54)
    error = np.sum(candidates**2, axis=1)
    pool = [np.zeros(RUN, np.float32)]
    for _ in range(POOL_SIZE // RUN - 1):
        chance = (error * priority).astype(np.float64)
        pick = rng.choice(len(ids), p=chance / chance.sum()) if chance.sum() else rng.integers(len(ids))
        wave = candidates[pick]
        pool.append(wave)
        error = np.minimum(error, np.sum((candidates - wave)**2, axis=1))
    return np.pad(np.rint(np.concatenate(pool)).astype(np.int16), (0, POOL_SIZE % RUN))


def train(data, initial_pools, passes=6, progress=print, checkpoint=None, *,
          initial_skips=DEFAULT_SKIPS, learn=True, join_refit=False):
    """Alternate exact code selection, integer pool refits and skip learning."""
    if passes < 1 or not initial_pools:
        raise ValueError('Supply initial pools and at least one training pass.')
    winner = None
    history = []
    for i, seed in enumerate(initial_pools):
        pool, skips = seed.copy(), initial_skips
        codes = search(data, pool, skips)
        _, loss = reconstruction(data, pool, skips, codes)
        for p in range(passes + 1):
            history.append(dict(seed=i, iteration=p, loss=loss, skips=skips))
            progress(f'Seed {i + 1}, pass {p}: loss {loss:.6f}, skips {skips}')
            if winner is None or loss < winner[0]:
                winner = loss, pool, skips, codes
                if checkpoint is not None:
                    checkpoint(winner, history)
            if p == passes:
                break
            # Test the menu proposal on the refitted pool and current paths.
            # Keeping an incumbent permits monotone updates under the full loss.
            proposed_pool = refit_pool(data, pool, skips, codes)
            if join_refit:
                proposed_pool = refine_pool_joins(data, proposed_pool, skips, codes)
            new_codes = search(data, proposed_pool, skips)
            _, new_loss = reconstruction(data, proposed_pool, skips, new_codes)
            if new_loss <= loss:
                pool, codes, loss = proposed_pool, new_codes, new_loss
            proposed = learn_menu(data, pool, skips, codes, p % 3) if learn else skips
            if proposed != skips:
                new_codes = search(data, pool, proposed)
                _, new_loss = reconstruction(data, pool, proposed, new_codes)
                if new_loss < loss:
                    skips, codes, loss = proposed, new_codes, new_loss
            if learn and p >= 3:
                # An unused jump in the current assignments can still unlock
                # better paths after the prefix and gain are searched again.
                # Try one exploratory swap against the full selector space.
                join = p % 3
                counts = np.bincount((codes >> (11 + 3 * join)) & 7, minlength=8)
                least = int(counts.argmin())
                old = skips[join]
                delta = (old[(least + 1) % 8] - old[least]) & POOL_MASK
                alternatives = ((old[least] + delta // 2) & POOL_MASK,
                                (old[least] + 257 + p * 113) & POOL_MASK)
                new = next((value for value in alternatives if value not in old), None)
                if new is not None:
                    proposal = list(skips)
                    proposal[join] = old[:least] + (new,) + old[least+1:]
                    new_codes = search(data, pool, proposal)
                    _, new_loss = reconstruction(data, pool, proposal, new_codes)
                    if new_loss < loss:
                        skips, codes, loss = tuple(proposal), new_codes, new_loss
    return winner, history
