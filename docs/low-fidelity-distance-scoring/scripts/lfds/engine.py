# SPDX-License-Identifier: GPL-3.0-or-later
"""LFDS PCM8 measurements and native-style no-regression decisions.

Algorithms adapted from MOD Magic's pareto_space, z_context and musical_detail.
Z is supplied by the caller on exactly these PCM8 signals and the shared clock.
"""
import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .cues import FixedWatch, balance_presence, diverse_cues
from .presence_metric import prepare_presence
from .waveform import BandSpectrum, waveform_errors


AXES = (
    ("rms", "RMS waveform error", "PCM8 counts"),
    ("mae", "Mean absolute waveform error", "PCM8 counts"),
    ("level_db", "Local level gap", "dB"),
    ("spectral_db", "Worst instrument-cue spectral error", "dB"),
    ("z", "Zimtohrli distance", "Z"),
)


def _pcm(values):
    pcm = np.asarray(values)
    if pcm.ndim != 1 or not pcm.size or pcm.dtype != np.int8:
        raise ValueError("LFDS requires a nonempty mono signed PCM8 signal.")
    return np.ascontiguousarray(pcm)


def _instrument_groups(groups, length):
    result = {}
    if groups is None:
        return result
    if not isinstance(groups, Mapping):
        raise ValueError("Expected an object mapping positive instrument IDs to lists of sample intervals.")
    for key, intervals in groups.items():
        if isinstance(key, str) and key.isdecimal():
            key = int(key)
        if isinstance(key, (bool, np.bool_)) or not isinstance(key, Integral):
            raise ValueError(f"Instrument ID {key!r} must be a positive integer.")
        instrument = int(key)
        if instrument < 1 or instrument in result:
            raise ValueError("Instrument IDs must be unique positive integers; 0 designates scene cues.")
        if not isinstance(intervals, (list, tuple)):
            raise ValueError(f"Instrument {instrument} needs a list of [start, end) sample intervals.")
        spans = set()
        for interval in intervals:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError(f"Each interval for instrument {instrument} must have two sample indices.")
            if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in interval):
                raise ValueError(f"Sample indices for instrument {instrument} must be integers.")
            start, end = map(int, interval)
            if not 0 <= start < end <= length:
                raise ValueError(f"Invalid sample interval for instrument {instrument}: [{start}, {end}).")
            spans.add((start, end))
        if not spans:
            raise ValueError(f"Instrument {instrument} needs at least one cue.")
        result[instrument] = tuple(sorted(spans))
    return dict(sorted(result.items()))


class ScoringSession:
    """Measure aligned outputs using a fixed reference and shared seed for the watch cues."""

    def __init__(self, reference_pcm8, anchor_pcm8, rate_hz, dac="generic", dither=False,
                 instrument_groups=None):
        self.reference = _pcm(reference_pcm8).copy()
        self.reference.flags.writeable = False
        self.rate = float(rate_hz)
        self.dac = dac
        self.dither = bool(dither)
        if not math.isfinite(self.rate) or self.rate <= 160:
            raise ValueError("The native spectral scorer needs a sampling rate above 160 Hz.")
        if dac not in ("single", "dual", "generic"):
            raise ValueError("Guard calibration must be generic, single or dual.")
        if dac == "generic" and dither:
            raise ValueError("Dither calibration requires the single or dual DAC model.")
        anchor = self._aligned(anchor_pcm8)
        self.reference_hash = hashlib.sha256(self.reference).hexdigest()
        self.seed_hash = hashlib.sha256(anchor).hexdigest()
        self.instruments = _instrument_groups(instrument_groups, len(self.reference))
        scenes = diverse_cues(self.reference, max(1, round(self.rate)))
        self.groups = {**self.instruments, 0: scenes}
        configuration = json.dumps([self.rate, self.dac, self.dither, self.groups], sort_keys=True)
        self.configuration_hash = hashlib.sha256(configuration.encode("utf-8")).hexdigest()
        self.cue_groups = {}
        for group, spans in sorted(self.groups.items()):
            for span in spans:
                self.cue_groups.setdefault(span, []).append(group)
        self.presence_probes = {span: prepare_presence(self.reference[slice(*span)], self.rate)
                                for span in self.cue_groups}
        self.spectral_groups = self.instruments or {None: ((0, len(self.reference)),)}
        spectral_spans = dict.fromkeys(span for spans in self.spectral_groups.values() for span in spans)
        self.spectrum = BandSpectrum(self.reference, self.rate, spectral_spans)
        self.watch = FixedWatch(self.reference, anchor, self.rate, self.groups, dac, dither)

    def _aligned(self, values):
        pcm = _pcm(values)
        if pcm.shape != self.reference.shape:
            raise ValueError("All signals must cover the same sample indices on the same clock.")
        return pcm

    def measure(self, candidate_pcm8, z):
        """Return all five coordinates and the inputs to the cue guard decisions."""
        pcm = self._aligned(candidate_pcm8)
        z = float(z)
        if not math.isfinite(z) or not 0 <= z <= 1:
            raise ValueError("Expected a finite stock DTW Zimtohrli score between zero and one.")
        spectral = self.spectrum.losses(pcm)
        means = [(sum(spectral[span] for span in spans) / len(spans), instrument)
                 for instrument, spans in self.spectral_groups.items()]
        worst, owner = max(means, key=lambda item: item[0])
        values = [*waveform_errors(self.reference, pcm, self.rate), worst, z]
        presence_cues = []
        cue_scores = {}
        for (start, end), probe in self.presence_probes.items():
            components = probe.components(pcm[start:end])
            cue_scores[start, end] = components["score"]
            presence_cues.append(dict(start_sample=start, end_sample=end,
                                      start_seconds=start / self.rate, end_seconds=end / self.rate,
                                      groups=self.cue_groups[start, end], components=components))
        by_instrument = {sid: sum(cue_scores[s] for s in spans) / len(spans)
                         for sid, spans in sorted(self.groups.items())}
        return dict(reference_pcm8_sha256=self.reference_hash, watch_seed_pcm8_sha256=self.seed_hash,
                    configuration_sha256=self.configuration_hash,
                    pcm8_sha256=hashlib.sha256(pcm).hexdigest(), values=values,
                    worst_cue_instrument=owner, presence=balance_presence(by_instrument),
                    presence_by_instrument=by_instrument, presence_cues=presence_cues,
                    role_cues=self.watch.measure(pcm, self.rate))

    def compare(self, anchor, trial, protected_ids=()):
        """Apply all five coordinates, presence and anchored role guards to two measurements."""
        for row in (anchor, trial):
            if (row["reference_pcm8_sha256"] != self.reference_hash
                    or row["watch_seed_pcm8_sha256"] != self.seed_hash
                    or row["configuration_sha256"] != self.configuration_hash):
                raise ValueError("Both measurements must share the reference, rate, cues and guard calibration.")
        before, after = anchor["values"], trial["values"]
        delta = [b - a for a, b in zip(before, after, strict=True)]
        worse = [name for (name, _, _), difference in zip(AXES, delta, strict=True) if difference > 0]

        regressed_instruments = []
        for sid in protected_ids:
            if sid not in self.instruments:
                raise ValueError(f"No supplied instrument cues for protected ID {sid}.")
            if trial["presence_by_instrument"][sid] > anchor["presence_by_instrument"][sid] + 1e-9:
                regressed_instruments.append(sid)
        aggregate_ok = trial["presence"] <= anchor["presence"] + 1e-9
        presence_ok = aggregate_ok and not regressed_instruments
        vetoes = []
        for old, new in zip(anchor["role_cues"], trial["role_cues"], strict=True):
            for role, margin in new["tolerance_db"].items():
                limit = min(old["selected_db"][role], old["starting_db"][role])
                loss = new["selected_db"][role]
                if loss > limit + margin:
                    vetoes.append(dict(role=role, start_sample=new["start_sample"], end_sample=new["end_sample"],
                                       start_seconds=new["start_seconds"], end_seconds=new["end_seconds"],
                                       anchor_db=limit, trial_db=loss, margin_db=margin))
        no_regression = not worse and presence_ok and not vetoes
        tied = before == after
        decision = "keep_anchor"
        if no_regression:
            decision = "quality_tie" if tied else "challenger_improves"
        presence_cues = []
        for old, new in zip(anchor["presence_cues"], trial["presence_cues"], strict=True):
            entry = {key: value for key, value in new.items() if key != "components"}
            presence_cues.append(dict(**entry, anchor=old["components"], challenger=new["components"]))
        differences = {sid: value - anchor["presence_by_instrument"][sid]
                       for sid, value in trial["presence_by_instrument"].items()}
        return dict(quality_decision=decision, reference_pcm8_sha256=self.reference_hash,
                    axes=[name for name, _, _ in AXES], axis_units={name: unit for name, _, unit in AXES},
                    incumbent=before, trial=after, delta=delta, incumbent_pcm8_sha256=anchor["pcm8_sha256"],
                    trial_pcm8_sha256=trial["pcm8_sha256"], worsened_axes=worse,
                    incumbent_presence=anchor["presence"], trial_presence=trial["presence"],
                    presence_by_instrument_delta=differences, worsened_protected_instruments=regressed_instruments,
                    aggregate_presence_preserved=aggregate_ok, presence_preserved=presence_ok,
                    detail_preserved=not vetoes, detail_veto=vetoes[0] if vetoes else None, detail_vetoes=vetoes,
                    equivalent_axes=tied, no_regression=no_regression,
                    presence_cues=presence_cues, role_cues=trial["role_cues"])
