"""Lower-rate held-note controls for songs whose exact events exceed the cartridge."""
from dataclasses import replace
from functools import lru_cache
import math

from .module import CLOCK


# All profiles retain every note trigger, instrument, offset and mute boundary.
# Cents and volume steps apply only to the intervening control updates.
PROFILES = {
    'tick-25c': ('tick', 25, 4),
    'row-exact': ('row', 0, 1),
    'row-25c': ('row', 25, 4),
    'row-50c': ('row', 50, 8),
    'row-100c': ('row', 100, 16),
    'note-onsets': ('note', 0, 1),
}


def apply_profile(timeline, profile):
    cadence, cents, volume_step = PROFILES[profile]
    row_starts = {time for time, *_ in timeline.rows}
    previous = [None] * 4
    ticks = []
    reference_pitch = CLOCK / 428

    @lru_cache(maxsize=None)
    def snap(frequency):
        if cents == 0 or frequency == 0:
            return frequency
        step = round(1200 * math.log2(frequency / reference_pitch) / cents)
        return reference_pitch * 2 ** (step * cents / 1200)

    for time, voices in timeline.ticks:
        update = cadence == 'tick' or (cadence == 'row' and time in row_starts)
        row = []
        for channel, voice in enumerate(voices):
            before = previous[channel]
            onset = before is None or (before.sample, before.trigger) != (voice.sample, voice.trigger)
            if onset:
                selected = voice
            else:
                frequency = snap(voice.frequency) if update else before.frequency
                if not voice.volume or not before.volume:
                    volume = voice.volume
                elif update:
                    # Do not introduce an extra note cut by rounding a quiet control.
                    volume = max(1, round(voice.volume / volume_step) * volume_step)
                else:
                    volume = before.volume
                selected = (voice if (frequency, volume) == (voice.frequency, voice.volume)
                            else replace(voice, frequency=frequency, volume=volume))
            row.append(selected)
            previous[channel] = selected
        ticks.append((time, tuple(row)))
    return replace(timeline, ticks=ticks)
