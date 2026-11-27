"""Measure and retain the separately comparable five-dimensional cartridge trials."""
from collections import OrderedDict
import hashlib
import math
import operator
from threading import RLock

import numpy as np


AXES = (
    ("rms", "RMS waveform error", "PCM8 counts"),
    ("mae", "Mean absolute waveform error", "PCM8 counts"),
    ("level_db", "Local level gap", "dB"),
    ("spectral_db", "Worst instrument-cue spectral error", "dB"),
    ("z", "Zimtohrli distance", "Z"),
)


def dominates(left, right):
    """Exactly no worse everywhere and strictly better on at least one coordinate."""
    pairs = tuple(zip(left, right, strict=True))
    return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)


def _spans(intervals, length, *, merge=False):
    unique = set()
    for start, end in intervals:
        start, end = operator.index(start), operator.index(end)
        if not 0 <= start < end <= length:
            raise ValueError("Pareto measurement interval is outside the PCM8 stream.")
        unique.add((start, end))
    ordered = sorted(unique)
    if not merge:
        return tuple(ordered)
    result = []
    for start, end in ordered:
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return tuple(result)


def update_frontier(front, identifier, vector):
    if any(dominates(other, vector) for other in front.values()):
        return False, []
    removed = [key for key, other in front.items() if dominates(vector, other)]
    for key in removed:
        del front[key]
    front[identifier] = vector
    return True, removed


class _Scope:
    """One comparable search space, with a fixed measurement and byte-cost policy."""

    def __init__(self, spans, groups, preserve_cost):
        self.spans = spans
        self.groups = groups
        self.preserve_cost = preserve_cost
        self.rows = {}
        self.front = {}

    def add(self, row):
        vector = row["values"] + ((row["bytes"],) if self.preserve_cost else ())
        identifier = row["id"]
        self.rows[identifier] = row
        return update_frontier(self.front, identifier, vector)

    def within_budget(self, budget):
        # A quality/cost-dominated point cannot newly become a quality minimum,
        # except a byte-heavier point identical to a cheaper point on all five
        # sound coordinates. Return all those exact ties when the budget admits them.
        qualified = [r for r in self.rows.values() if r["bytes"] <= budget]
        best = []
        for row in qualified:
            v = row["values"]
            if any(dominates(other["values"], v) for other in best):
                continue
            best = [other for other in best if not dominates(v, other["values"])]
            best.append(row)
        return [r["id"] for r in best]


class ParetoSpace:
    """Observe feasible renders against one fixed native-rate uncompressed PCM8 mix.

    Local Z is supplied for the same instrument set and mixed excerpts used by
    the caller. Waveform and level errors use the union of those excerpts.
    Spectral loss averages the fixed cue appearances for each instrument, then
    takes the worst instrument. An empty instrument catalog falls back to the
    scored mixed excerpts. All five coordinates are minimized independently.
    """

    def __init__(self, reference_pcm8, rate, instrument_groups, *, backend=None, budget_bytes=32768):
        source = np.asarray(reference_pcm8)
        if source.ndim != 1 or source.dtype != np.int8 or not source.size:
            raise ValueError("The Pareto reference must be a nonempty mono signed PCM8 mix.")
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("A positive finite native sampling rate is required.")
        self.budget_bytes = operator.index(budget_bytes)
        self.rate = float(rate)
        self.frames = len(source)
        self.reference_hash = hashlib.sha256(np.ascontiguousarray(source)).hexdigest()
        self.groups = {}
        for key, ranges in instrument_groups.items():
            sid = int(key)
            if sid > 0 and (cues := _spans(ranges, self.frames)):
                self.groups[sid] = cues
        if backend is None:
            from .pareto_compute import make_backend
            backend = make_backend(source, rate)  # Backend retains a private reference snapshot.
        self._backend = backend
        self._closed_backend = None
        self._scopes = {}
        self._records = []
        self._spectra = OrderedDict()
        self._song_errors = OrderedDict()
        self._lock = RLock()

    def _scope(self, instruments, spans):
        local = bool(instruments)
        name = ("sample:" + ",".join(map(str, instruments))) if local else "song"
        if local:
            if spans is None:
                raise ValueError("Local Pareto scores need the excerpt intervals used for Z.")
            spans = _spans(spans, self.frames, merge=True)
            if not spans:
                raise ValueError("Local Pareto scores need the excerpt intervals used for Z.")
        else:
            full = ((0, self.frames),)
            if spans is not None and _spans(spans, self.frames, merge=True) != full:
                raise ValueError("Whole-song Pareto scores require the complete mix.")
            spans = full
        if name in self._scopes and self._scopes[name].spans != spans:
            # A different note selection is a different optimization problem.
            digest = hashlib.sha256(repr(spans).encode("ascii")).hexdigest()
            name += "@" + digest
        if name not in self._scopes:
            ids = instruments if local else sorted(self.groups)
            groups = tuple((sid, self.groups[sid]) for sid in ids if sid in self.groups)
            self._scopes[name] = _Scope(spans, groups or ((None, spans),), preserve_cost=local)
        return name, self._scopes[name]

    def _spectral(self, pcm, groups):
        losses = {}
        missing = []
        for span in dict.fromkeys(span for _, cues in groups for span in cues):
            start, end = span
            key = (span, hashlib.sha256(memoryview(pcm)[start:end]).digest())
            if key not in self._spectra:
                missing.append((span, key))
            else:
                losses[span] = self._spectra[key]
                self._spectra.move_to_end(key)
        if missing:
            values = self._backend.spectral_many(pcm, tuple(span for span, _ in missing))
            for (span, key), value in zip(missing, values, strict=True):
                value = float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid band-spectrum measurement.")
                self._spectra[key] = losses[span] = value
            # Shared cues frequently have identical PCM across alternatives.
            # Only their scalar errors and hashes are retained in this cache.
            while len(self._spectra) > 4096:
                self._spectra.popitem(last=False)
        means = ((sum(losses[s] for s in cues) / len(cues), sid) for sid, cues in groups)
        return max(means, key=lambda item: item[0])

    @staticmethod
    def _event(row, scope, fresh, removed):
        return {**row, "values": list(row["values"]), "instruments": list(row["instruments"]),
                "frontier": list(scope.front), "on_frontier": row["id"] in scope.front,
                "removed": removed, "fresh": fresh}

    def _pcm(self, pcm8):
        pcm = np.asarray(pcm8)
        if pcm.dtype != np.int8 or pcm.shape != (self.frames,):
            raise ValueError("Candidate must be mono signed PCM8 on the full reference clock.")
        return np.ascontiguousarray(pcm)

    def _errors(self, pcm, scope):
        digest = None if scope.preserve_cost else hashlib.sha256(pcm).digest()
        if digest in self._song_errors:
            self._song_errors.move_to_end(digest)
            return self._song_errors[digest]
        waveform = tuple(float(x) for x in self._backend.waveform(pcm, scope.spans))
        if len(waveform) != 3 or not all(math.isfinite(x) and x >= 0 for x in waveform):
            raise ValueError("Invalid PCM8 waveform or level-gap measurement.")
        spectral_db, worst = self._spectral(pcm, scope.groups)
        result = ((*waveform, spectral_db), worst)
        if digest is not None:
            self._song_errors[digest] = result
            if len(self._song_errors) > 128:
                self._song_errors.popitem(last=False)
        return result

    def song_errors(self, pcm8):
        """Exact four whole-mix coordinates and worst cue. No Z or frontier point is implied."""
        pcm = self._pcm(pcm8)
        with self._lock:
            if self._backend is None:
                raise RuntimeError("Pareto measurements are closed.")
            _, scope = self._scope((), None)
            return self._errors(pcm, scope)

    def observe(self, pcm8, z, *, candidate_id, occupied_bytes, stage, instruments=(), spans=None):
        """Measure a real candidate, then update only its matching scope's Pareto set."""
        pcm = self._pcm(pcm8)
        occupied = operator.index(occupied_bytes)
        if not 0 <= occupied <= self.budget_bytes:
            raise ValueError(f"Only size-legal {self.budget_bytes//1024} KiB candidates belong to this search.")
        z = float(z)
        if not math.isfinite(z) or not 0 <= z <= 1:
            raise ValueError("Expected a finite stock Zimtohrli distance from zero to one.")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("A stable candidate identifier is required.")
        instruments = tuple(sorted({operator.index(i) for i in instruments}))
        if any(i < 1 for i in instruments):
            raise ValueError("Tracker instrument identifiers begin at 1.")
        with self._lock:
            if self._backend is None:
                raise RuntimeError("Pareto measurements are closed.")
            label, scope = self._scope(instruments, spans)
            prior = scope.rows.get(candidate_id)
            if prior is not None:
                if prior["bytes"] != occupied or prior["values"][-1] != z:
                    raise ValueError("One candidate ID was reused for conflicting measurements.")
                return self._event(prior, scope, False, [])
            errors, worst_cue_instrument = self._errors(pcm, scope)
            vector = (*errors, z)
            row = dict(id=candidate_id, scope=label, stage=str(stage), instruments=instruments,
                       bytes=occupied, values=vector, worst_cue_instrument=worst_cue_instrument,
                       sequence=len(self._records) + 1)
            _, removed = scope.add(row)
            self._records.append(row)
            return self._event(row, scope, True, removed)

    def frontier(self, scope="song", *, max_bytes=None):
        """Current frontier IDs, or five-axis minima among points fitting a byte budget."""
        with self._lock:
            if scope not in self._scopes:
                return []
            archive = self._scopes[scope]
            if max_bytes is None:
                return list(archive.front)
            return archive.within_budget(operator.index(max_bytes))

    def summary(self):
        with self._lock:
            backend = self._closed_backend if self._backend is None else self._backend.describe()
            return dict(version=1, axes=[dict(key=k, label=l, unit=u) for k, l, u in AXES],
                        reference_pcm8_sha256=self.reference_hash, rate_hz=self.rate, frames=self.frames,
                        backend=dict(backend),
                        points=[{**r, "values": list(r["values"]), "instruments": list(r["instruments"]),
                                 "on_frontier": r["id"] in self._scopes[r["scope"]].front}
                                for r in self._records],
                        frontiers={key: list(s.front) for key, s in self._scopes.items()},
                        intervals={key: list(s.spans) for key, s in self._scopes.items()},
                        instrument_cues={str(i): list(ranges) for i, ranges in self.groups.items()},
                        metrics={
                            "rms": "Square root of mean squared signed PCM8 error.",
                            "mae": "Mean absolute signed PCM8 error.",
                            "level_db": "Mean absolute level difference across 32 ms windows, floored at -60 dBFS.",
                            "spectral_db": "Worst active instrument's mean log-power error over its mixed cues. "
                                           "Each cue uses 16 log-frequency bands, a 512-sample Hann window, "
                                           "128-sample hops and a -60 dBFS floor.",
                            "z": "Stock Zimtohrli DTW distance, full mix for songs and mixed excerpts for sample edits.",
                        },
                        local_byte_cost="Retain alternatives undominated in quality and occupied ROM bytes.",
                        song_byte_limit=self.budget_bytes)

    def close(self):
        with self._lock:
            if self._backend is not None:
                self._closed_backend = dict(self._backend.describe())
                self._backend.close()
                self._backend = None
                self._spectra.clear()
                self._song_errors.clear()
