"""Compile source PCM and interpolated PCM into ordinary tracker packets and events."""
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .convert import Prepared, prepare, schedule_voice_events
from .packed_events import canonical
from .playback_analysis import playback_option
from .progress import report
from .tracker import rom_budget
from .z_encoder import CandidateDoesNotFit
from .z_export import CartridgeBuilder


@lru_cache(maxsize=7)
def _kernel(factor):
    offsets = np.arange(-7, 9)
    distance = np.arange(1, factor)[:, None] / factor - offsets
    weights = np.sinc(distance) * np.sinc(distance / 8)
    return offsets, weights / weights.sum(axis=1, keepdims=True)


def interpolate_packet(native, factor):
    """Interpolate signed PCM8 /1 with a centered, 16-tap Lanczos filter."""
    if type(factor) is not int or not 1 <= factor <= 8:
        raise ValueError('A sample interpolation factor must be an integer from 1 through 8.')
    if native.bits != 8 or native.divide != 1:
        raise ValueError('Interpolation requires original PCM8 at divisor one.')
    values = native.pcm
    length = len(values)
    if length * factor > 65535:
        raise CandidateDoesNotFit(f'{length * factor:,} sample points exceed the 65,535-point limit.')
    if factor == 1:
        return native
    offsets, weights = _kernel(factor)
    centers = np.arange(length)[:, None]
    locations = centers + offsets
    loop = native.loop_start
    if loop < length:
        # The attack can look forward into the loop. Its last points wrap to
        # the start of the sustain, which also supplies the left history of
        # a repeating loop independently of its first traversal.
        wraps = (locations >= length) | ((centers >= loop) & (locations < loop))
        locations = np.where(wraps, loop + (locations - loop) % (length - loop), locations)
    neighbors = values[np.clip(locations, 0, length - 1)]
    samples = np.empty((length, factor), dtype=np.int16)
    samples[:, 0] = values
    # Keep summation in tap order, independent of the machine's BLAS settings.
    for phase, coefficients in enumerate(weights, start=1):
        between = np.sum(neighbors * coefficients, axis=1)
        samples[:, phase] = np.clip(np.rint(between), -128, 127)
    pcm = samples.reshape(-1)
    return Prepared(pcm, pcm.astype(np.int8).tobytes(), loop * factor, 8, 1)


def _scaled_events(events, factors, geometry):
    """Scale already rounded native pitch and trigger offsets at the authored clock."""
    scaled = []
    previous = [0] * 4
    for frame, changes in events:
        row = {}
        for channel, (sid, gain, trigger, step, phase) in changes.items():
            multiple = factors.get(sid, 1)
            earlier = previous[channel]
            if (not trigger and sid != earlier and
                    multiple * geometry[earlier].divide != factors.get(earlier, 1) * geometry[sid].divide):
                raise CandidateDoesNotFit('A voice carries phase between differently interpolated instruments.')
            previous[channel] = sid
            row[channel] = sid, gain, trigger, step * multiple, phase * multiple if trigger else 0
        scaled.append((frame, row))
    return scaled


class InterpolationBanks:
    """A family of absolute, source-relative proposals sharing one anchor cartridge."""
    def __init__(self, mod, timeline, settings, options, base, progress=None, *, physical=False):
        self.base, self.progress = base, progress
        self.settings, self.physical = settings, physical
        self.builder = CartridgeBuilder(mod, timeline, settings, compact=True)
        profile = base.report.get('event_approximation', {}).get('profile')
        if profile:
            self.builder.set_event_profile(profile)
        self.tracks = self.builder.scheduling_timeline
        start = settings.start
        end = settings.end or timeline.duration
        prior = next((v for t, v in reversed(self.tracks.ticks) if t < start), ())
        used = {v.sample for t, voices in self.tracks.ticks if start <= t < end for v in voices}
        used.update(v.sample for v in prior)
        self.used = used - {0}
        self.controls = {}
        self.source = {}
        self._packets = {}
        for sid in sorted(self.used):
            opt = options[sid - 1]
            sample = mod.samples[sid - 1]
            if opt.locked or opt.force_codec or opt.mute or opt.codec == 'native' or not len(sample.pcm):
                continue
            control = replace(playback_option(opt, settings), codec='pcm', bits=8, divide=1, vq_usage=False)
            self.controls[sid] = control
            self.source[sid] = prepare(sample, control, settings.filter, reference=True)
        self.eligible_ids = tuple(self.source)
        self._prior = {int(k): v for k, v in base.report.get('interpolation_factors', {}).items()}
        self._geometry = list(base.prepared)
        for sid, k in self._prior.items():
            packet = self._geometry[sid]
            if type(k) is not int or not 2 <= k <= 8 or len(packet.pcm) % k or packet.loop_start % k:
                raise ValueError('Saved sample interpolation metadata disagrees with the cartridge geometry.')
            # Only the loop, divisor and point count enter the scheduler.
            self._geometry[sid] = replace(packet, pcm=packet.pcm[::k], loop_start=packet.loop_start // k)
        self._last_ids = self._last_schedule = self._last_geometry = None
        self._source_order = None

    def _schedule(self, selection):
        if selection != self._last_ids:
            packets = self._geometry.copy()
            for sid in selection:
                packets[sid] = self.source[sid]
            try:
                events, frames = schedule_voice_events(self.tracks, packets, self.settings, self.progress)
            except ValueError as exc:
                if (str(exc).endswith('loop is too short for this pitch/downsampling setting.')
                        or str(exc) == 'Pitch increment exceeds player range.'):
                    raise CandidateDoesNotFit(str(exc)) from exc
                raise
            if frames != self.base.frames:
                raise CandidateDoesNotFit('The source schedule differs in length from the starting cartridge.')
            self._last_ids, self._last_schedule, self._last_geometry = selection, events, packets
        return self._last_schedule

    def trial(self, factors):
        """Replace only named packets. Factor 1 installs their original PCM8 /1."""
        if not factors:
            return self.base
        if not factors.keys() <= self.source.keys():
            raise CandidateDoesNotFit('A locked, muted, unused or fixed-codec instrument cannot be interpolated.')
        packets = self.base.prepared.copy()
        controls = self.base.sample_settings.copy()
        installed = self._prior.copy()
        selection = frozenset(factors)
        for sid, factor in factors.items():
            if type(factor) is not int or not 1 <= factor <= 8:
                raise ValueError('A sample interpolation factor must be an integer from 1 through 8.')
            n = len(self.source[sid].pcm) * factor
            if n > 65535 or n > rom_budget(self.settings):
                raise CandidateDoesNotFit(f'Instrument {sid} needs {n:,} PCM8 points at {factor}×.')
        if self.physical:
            from .encore_arm.pack import BANK_HEADER_BYTES, PAGE, external_packet_bytes
            used = BANK_HEADER_BYTES + sum(external_packet_bytes(p) for i, p in enumerate(packets)
                                           if i not in selection)
            for sid, factor in factors.items():
                src = self.source[sid]
                n = len(src.pcm) * factor
                if n > 1 or src.pcm[0]:
                    used += (n + PAGE - 1) // PAGE * PAGE
            if used > rom_budget(self.settings):
                raise CandidateDoesNotFit(f'Sector-aligned sample bank needs {used:,} bytes.')
        if self.used - selection and self.base.report.get('joint_event_schedule'):
            # Split/aliased instruments in custom programs can have different
            # owners. Require source-order playback before editing a subset.
            if self._source_order is None:
                nominal = self._schedule(frozenset())
                self._source_order = canonical(_scaled_events(nominal, self._prior, self._geometry)) == canonical(self.base.events)
            if not self._source_order:
                raise CandidateDoesNotFit('The starting cartridge rewrote voice instructions outside the selected instruments.')
        for sid, factor in factors.items():
            report(self.progress, None, f'Preparing instrument {sid} at {factor}×')
            key = sid, factor
            if key not in self._packets:
                self._packets[key] = interpolate_packet(self.source[sid], factor)
            packets[sid] = self._packets[key]
            controls[sid - 1] = self.controls[sid]
            if factor == 1:
                installed.pop(sid, None)
            else:
                installed[sid] = factor
        nominal = self._schedule(selection)
        events = _scaled_events(nominal, installed, self._last_geometry)
        result = self.builder.build_events(packets, controls, events, self.base.frames)
        result.report['interpolation_factors'] = {str(sid): k for sid, k in sorted(installed.items())}
        for row in result.report['sample_analysis']:
            if row['sample'] in installed:
                row['interpolation_factor'] = installed[row['sample']]
        if self.physical:
            from .encore_arm.fit import check_layout
            from .encore_arm.pack import EncoreCapacityError
            try:
                check_layout(result)
            except EncoreCapacityError as exc:
                raise CandidateDoesNotFit(str(exc)) from exc
        return result
