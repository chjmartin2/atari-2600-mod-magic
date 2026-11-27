"""Build per-song Trace24 seeds with shared, overlapping waveform routes."""
from dataclasses import dataclass

import numpy as np

from . import trace_codec as codec


@dataclass
class Motifs:
    waves: np.ndarray
    members: np.ndarray
    weight: np.ndarray
    edges: np.ndarray


def source_runs(data):
    return data.target.reshape(-1, codec.RUN), data.weights.reshape(-1, codec.RUN)


def transition_counts(labels, weights, size):
    routes = labels.reshape(-1, 4)
    use = weights.reshape(-1, 4)
    edges = np.zeros((3, size, size), np.float64)
    for join, menu in enumerate(edges):
        np.add.at(menu, (routes[:, join], routes[:, join+1]), np.minimum(use[:, join], use[:, join+1]))
    return edges


def fit_labels(target, weights, waves, part, *, table):
    """Nearest stored run under the decoder's enabled gain and direction rules."""
    gains = np.asarray(table)[:, part]
    models = np.broadcast_to(waves[:, None], (len(waves), len(gains), codec.RUN)).copy()
    models[:, codec.REVERSE_MODE] = waves[:, ::-1]
    decoded = ((models.astype(np.int32) * gains[None, :, None]) >> 4).reshape(-1, codec.RUN)
    basis = np.ascontiguousarray(decoded.T, dtype=np.float32)
    basis_sq = basis**2
    winners = []
    for first in range(0, len(target), 256):
        x, w = target[first:first+256], weights[first:first+256]
        ranks = w @ basis_sq - 2*(w*x) @ basis
        winners.append(ranks.argmin(axis=1))
    return np.concatenate(winners) if winners else np.empty(0, np.int32)


def cluster_runs(data, limit, rng, iterations=3):
    """Find real sample representatives after alignment by legal transforms."""
    target, weights = source_runs(data)
    # Preserve the source shape while making quiet and loud versions
    # comparable. Assignment below applies actual discrete playback gains.
    peak = np.maximum(np.max(np.abs(target), axis=1, keepdims=True), 1)
    normalized = np.rint(target * (127/peak)).astype(np.int16)
    energy = np.sum(weights * target**2, axis=1, dtype=np.float64)
    live = np.flatnonzero(energy > 0)
    if not len(live):
        waves = np.zeros((1, codec.RUN), np.int16)
        labels = np.zeros(len(target), np.int32)
        return Motifs(waves, labels, energy[:1], transition_counts(labels, energy, 1))
    count = min(limit, len(live))
    mass = energy[live] ** .65
    picked = rng.choice(live, size=count, replace=False, p=mass/mass.sum())
    waves = normalized[picked].copy()
    waves[0] = 0
    source_id = np.arange(len(target))
    labels = np.empty(len(target), np.int32)
    modes = np.empty(len(target), np.int32)
    table = codec.TRANSFORMS
    for iteration in range(iterations+1):
        for part in range(4):
            span = slice(part, None, 4)
            picks = fit_labels(target[span], weights[span], waves, part, table=table)
            labels[span], modes[span] = np.divmod(picks, len(table))
        if iteration == iterations:
            break
        aligned = normalized.copy()
        reversed_rows = modes == codec.REVERSE_MODE
        aligned[reversed_rows] = aligned[reversed_rows, ::-1]
        aligned[modes == 12] *= -1
        for label in range(1, count):
            rows = source_id[(labels == label) & (energy > 0)]
            if not len(rows):
                continue
            unit = aligned[rows].astype(np.float32)
            mean = np.average(unit, weights=energy[rows], axis=0)
            distance = np.sum((unit-mean)**2, axis=1)
            waves[label] = aligned[rows[distance.argmin()]]
    importance = np.bincount(labels, energy, minlength=count)
    # Keep silent routes from dominating placement even in a sparse song.
    edges = transition_counts(labels, energy, count)
    return Motifs(waves, labels, importance, edges)


def stride_runs(data, count, *, half):
    """Pick source-derived runs that survive the stride mode's fixed gain."""
    target, weights = source_runs(data)
    if half:
        absolute = np.arange(codec.RUN)
        knots = np.zeros((codec.RUN, codec.RUN//2+1))
        knots[absolute, absolute//2] = 1 - .5*(absolute%2)
        knots[absolute[1::2], absolute[1::2]//2+1] = .5
        shape = target @ np.linalg.pinv(knots).T
        encoded = np.rint(shape * (16/5)).clip(-128, 127).astype(np.int16)
        decoded = np.empty_like(target)
        decoded[:, ::2] = (encoded[:, :-1]*5) >> 4
        decoded[:, 1::2] = (((encoded[:, :-1]+encoded[:, 1:]) >> 1)*5) >> 4
    else:
        encoded = np.rint(target * (16/5)).clip(-128, 127).astype(np.int16)
        decoded = (encoded*5) >> 4
    energy = np.sum(weights*target**2, axis=1, dtype=np.float64)
    error = np.sum(weights*(target-decoded)**2, axis=1, dtype=np.float64)
    suitability = np.maximum(energy - 4*error, 0)
    ranked = np.argsort(-suitability, kind='stable')
    if not np.any(suitability):
        ranked = np.argsort(-energy, kind='stable')
    # Keep several distinct runs rather than spending the lane on copies
    # of a frequently repeated quiet waveform.
    distinct = {}
    for row in ranked:
        if energy[row] > 0:
            distinct.setdefault(encoded[row].tobytes(), row)
        if len(distinct) >= count:
            break
    if not distinct:
        distinct[encoded[ranked[0]].tobytes()] = ranked[0]
    representatives = np.array(list(distinct.values()))
    waves = encoded[representatives]
    examples = np.asarray(decoded[representatives], np.float32)
    labels = (weights @ (examples**2).T - 2*(weights*target) @ examples.T).argmin(axis=1)
    # An individual block can use these routes only in a single stride mode.
    block_weight = suitability.reshape(-1, 4).min(axis=1)
    coverage = np.repeat(block_weight, 4)
    importance = np.bincount(labels, suitability, minlength=len(waves))
    return Motifs(waves, labels, importance, transition_counts(labels, coverage, len(waves)))


def preferred_offsets(histogram):
    """Choose exactly eight distinct offsets per join, using legal defaults for ties."""
    menus = []
    for observed, fallback in zip(histogram, codec.DEFAULT_SKIPS, strict=True):
        choices = np.flatnonzero(observed > 0)
        ranked = choices[np.argsort(-observed[choices], kind='stable')]
        menu = list(dict.fromkeys([*map(int, ranked[:8]), *fallback]))
        menus.append(menu[:8])
    return np.asarray(menus, np.int32)


def add_edges(histogram, edges, anchors, label, position):
    known = np.flatnonzero(anchors >= 0)
    following = (anchors[known]-position-codec.RUN) & codec.POOL_MASK
    preceding = (position-anchors[known]-codec.RUN) & codec.POOL_MASK
    for j in range(3):
        np.add.at(histogram[j], following, edges[j, label, known])
        np.add.at(histogram[j], preceding, edges[j, known, label])
        histogram[j, (-codec.RUN) & codec.POOL_MASK] += edges[j, label, label]


class WavePool:
    def __init__(self):
        self.sums = np.zeros(codec.POOL_SIZE)
        self.weight = np.zeros(codec.POOL_SIZE)
        self.layers = np.zeros(codec.POOL_SIZE, dtype=np.int16)
        self.joins = np.zeros((3, codec.POOL_SIZE))

    @property
    def waveform(self):
        return np.rint(self.sums/np.maximum(self.weight, 1e-30)).astype(np.int16)

    def place(self, motifs, low, high, *, overlap=True, learn=True, stride=1):
        """Pack motifs, valuing both shared bytes and routes through common skips."""
        weights = motifs.weight
        order = np.argsort(-weights, kind='stable')
        relative = np.arange(motifs.waves.shape[1])*stride
        possible = np.arange(low, high-relative[-1])
        all_points = possible[:, None] + relative
        anchors = np.full(len(weights), -1, np.int32)
        for index, label in enumerate(order):
            occupied = self.layers[all_points] > 0
            legal = ~np.isin(possible, anchors)
            if stride == 2 and index < 2:
                legal &= possible == low + index  # seed both interleaved lanes
            if not overlap:
                legal &= ~occupied.any(axis=1)
            slots = np.flatnonzero(legal)
            if not len(slots):
                break
            points = all_points[slots]
            reused = occupied[slots]
            wave = motifs.waves[label]
            mismatch = (self.waveform[points]-wave).astype(np.float64)**2
            cost = np.sum(reused * (mismatch-180.), axis=1) / len(wave)
            if learn:
                known = np.flatnonzero(anchors >= 0)
                if len(known):
                    menus = preferred_offsets(self.joins)
                    outgoing = (anchors[known, None] - possible[slots] - codec.RUN)&codec.POOL_MASK
                    incoming = (possible[slots] - anchors[known, None] - codec.RUN)&codec.POOL_MASK
                    reward = np.zeros(len(slots), np.float64)
                    link_weight = 0.
                    for join in range(3):
                        out = motifs.edges[join, label, known]
                        inc = motifs.edges[join, known, label]
                        reward += out @ np.isin(outgoing, menus[join])
                        reward += inc @ np.isin(incoming, menus[join])
                        link_weight += out.sum() + inc.sum()
                    if link_weight:
                        cost -= 120 * reward/link_weight
            winner = slots[np.argmin(cost)]
            start, cells = int(possible[winner]), all_points[winner]
            if learn:
                add_edges(self.joins, motifs.edges, anchors, label, start)
            anchors[label] = start
            importance = max(float(weights[label]), 1e-9)
            self.sums[cells] += wave * importance
            self.weight[cells] += importance
            self.layers[cells] += 1
        if not learn:
            # Candidate metrics can still report how many planned edges
            # the fixed menus happen to reach.
            for label in np.flatnonzero(anchors >= 0):
                previous = anchors.copy()
                previous[label:] = -1
                add_edges(self.joins, motifs.edges, previous, label, anchors[label])
        return anchors

    def report(self, skips):
        covered = np.take_along_axis(self.joins, skips, axis=1)
        return dict(bytes_used=int(np.count_nonzero(self.layers)), shared_bytes=int(np.count_nonzero(self.layers>1)),
                    reused_reads=int(np.maximum(self.layers-1, 0).sum()),
                    planned_join_coverage=float(covered.sum()/max(self.joins.sum(), 1e-30)),
                    supported_offsets=np.count_nonzero(covered, axis=1).tolist())
