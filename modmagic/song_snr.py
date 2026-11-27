"""Measure Atari output against the full-rate 8-bit source mix."""
from dataclasses import asdict, replace
from functools import cached_property
import math

import numpy as np

from . import led_filter
from .audio import sample_rate, samples_per_frame
from .dac import volume_dac
from .convert import Prepared, Result, SampleSettings, prepare, render_result, schedule_voice_events
from .progress import report

LOW_HZ = 80
HIGH_HZ = 5000
WINDOW = 4096
HOP = WINDOW // 2
FULL_BAND = 'full'
AUDIBLE_BAND = 'audible'
OBJECTIVES = {
    FULL_BAND: 'Maximize total SNR',
    AUDIBLE_BAND: 'Maximize audible-band SNR (80 Hz to 5 kHz)',
}


def snr_db(signal, error):
    if signal <= 0:
        return None
    return 10 * math.log10(signal / error) if error > 0 else math.inf


def format_snr(value):
    if value is None:
        return '—'
    return f'{value:.2f} dB' if math.isfinite(value) else 'Exact'


def render_plan(timeline, settings, prepared, events, frames, progress=None, *, raw=False):
    switches = led_filter.schedule(timeline, settings, frames)
    model = dict(samples_per_frame=samples_per_frame(settings), settings=asdict(settings),
                 filter_events=list(switches.items()), led_filter=any(switches.values()))
    result=Result(b'', prepared, events, frames, model, [])
    from .z_render import make_renderer
    renderer=make_renderer()
    if hasattr(renderer,'raw'):
        report(progress,None,'Rendering continuous four-channel mix')
        return renderer.raw(result) if raw else renderer(result)
    return render_result(result,progress,raw_mix=raw)


def band_energy(values, rate, low=LOW_HZ, high=HIGH_HZ):
    frequencies = np.fft.rfftfreq(WINDOW, 1 / rate)
    bins = slice(frequencies.searchsorted(low), frequencies.searchsorted(high, side='right'))
    frames = (len(values) + HOP - 1) // HOP + 1
    padded = np.pad(values, (HOP, frames * HOP - len(values)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    window = np.sin(np.pi * (np.arange(WINDOW) + .5) / WINDOW)
    energy = 0.
    for start in range(0, len(windows), 128):
        spectrum = np.fft.rfft(windows[start:start + 128] * window, axis=1)[:, bins]
        energy += float(np.sum(spectrum.real**2 + spectrum.imag**2))
    return energy


def ac_energy(values):
    centered = values.astype(np.float64) - values.mean()
    return float(np.sum(centered * centered))


class SongReference:
    """Keep a fixed reference when changing instrument controls in the tuner."""
    def __init__(self, mod, timeline, settings, progress=None):
        self.dual_volume=settings.dual_volume
        report(progress, None, 'Rendering the full-rate 8-bit reference')
        original = replace(settings, output_dither=False)
        option = SampleSettings(bits=8)
        blank = Prepared(np.zeros(1, dtype=np.int16), b'\x00', 1, 8, 1)
        used = {v.sample for _, voices in timeline.ticks for v in voices if v.sample}
        prepared = [blank] + [prepare(sample, option, original.filter, reference=True)
                              if sid in used else blank for sid, sample in enumerate(mod.samples, 1)]
        self._excerpt = (timeline, original, prepared) if original.start else None
        events, frames = schedule_voice_events(timeline, prepared, original, progress)
        # Keep only the original tracker owner of each channel. Rewritten
        # cartridges may address an entirely different packet during that note.
        self.voice_owners = {}
        owners = [0] * 4
        for frame, updates in events:
            changed = {ch: rec[0] for ch, rec in updates.items() if rec[0] != owners[ch]}
            if changed:
                self.voice_owners[frame] = changed
                for ch, sid in changed.items():
                    owners[ch] = sid
        raw = render_plan(timeline, original, prepared, events, frames, progress, raw=True)
        self.values = np.clip(raw >> 6, -128, 127)
        self.rate = sample_rate(settings)

    @cached_property
    def energy(self):
        return band_energy(self.full_mix_values,self.rate)

    @cached_property
    def full_energy(self):
        return ac_energy(self.full_mix_values)

    @cached_property
    def full_mix_values(self):
        """The corresponding interval of the continuous, uncompressed four-voice mix."""
        if self._excerpt is None:
            return self.values
        timeline, settings, prepared = self._excerpt
        continuous = replace(settings, start=0., end=0.)
        events, frames = schedule_voice_events(timeline, prepared, continuous)
        raw = render_plan(timeline, continuous, prepared, events, frames, raw=True)
        # The cartridge excerpt has a whole number of video frames. At the end of
        # the song, keep that duration within the original recording.
        start = min(round(settings.start * self.rate), len(raw) - len(self.values))
        return np.clip(raw[start:start + len(self.values)] >> 6, -128, 127)

    def error(self, pcm):
        if len(pcm) != len(self.values):
            raise ValueError('Song SNR requires the same output duration for both renders.')
        return volume_dac(self.dual_volume).pcm8(pcm).astype(np.int32) - self.full_mix_values

    def score(self, pcm, objective=AUDIBLE_BAND):
        error = self.error(pcm)
        if objective == FULL_BAND:
            return snr_db(self.full_energy, ac_energy(error))
        if objective == AUDIBLE_BAND:
            return snr_db(self.energy, band_energy(error, self.rate))
        raise ValueError('Unknown song SNR objective.')

    def scores(self, pcm):
        error = self.error(pcm)
        return {
            AUDIBLE_BAND: snr_db(self.energy, band_energy(error, self.rate)),
            FULL_BAND: snr_db(self.full_energy, ac_energy(error)),
        }
