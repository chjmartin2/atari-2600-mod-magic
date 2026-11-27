"""Bounded Q12 approximation of the switched Amiga LED low-pass filter.

Two-pole Butterworth, 3275 Hz, applied to the mono sum before TIA quantization.
This is a digital approximation, not a component-level Amiga analog model.
Filter history runs while bypassed and resets at song restart/excerpt start.
"""
import math
from .audio import FPS, LEGACY_SCANLINE_RATE, sample_rate, samples_per_frame

RAM = 0x40001480  # flag, transposed biquad state 1, state 2 (12 bytes)


def coefficients(rate):
    return coefficients_at_hz(sample_rate(rate))


def coefficients_at_hz(hz):
    k = math.tan(math.pi * 3275 / hz)
    norm = 1 / (1 + math.sqrt(2)*k + k*k)
    return (round(k*k*norm*4096), round(2*(k*k-1)*norm*4096),
            round((1-math.sqrt(2)*k+k*k)*norm*4096))


def playback_coefficients(report):
    """Use the three Q12 integers actually compiled into this player."""
    stored = report.get('led_filter_coefficients')
    if stored is not None:
        b0, a1, a2 = stored
        return b0, a1, a2
    options = report.get('settings', {})
    if report.get('timing_diagnostic'):
        # The 2026 timing-only comparison retained the original filter in its ARM.
        return coefficients_at_hz(LEGACY_SCANLINE_RATE * samples_per_frame(options.get('mixer_rate',15734)) / 262)
    return coefficients_at_hz(report.get('output_rate', sample_rate(options.get('mixer_rate',15734))))


def schedule(timeline, settings, frames, *, frame_rate=FPS):
    """Project global switches using the same frame rounding as voice events."""
    switches = {0: False}
    end = settings.end or timeline.duration
    for tm, enabled in timeline.filter_events:
        if tm <= settings.start:
            switches[0] = enabled
        elif tm < end:
            frame = min(frames-1, max(0, round((tm-settings.start)*frame_rate)))
            switches[frame] = enabled
    result = {}
    previous = None
    for frame, enabled in sorted(switches.items()):
        if enabled != previous:
            result[frame] = enabled
            previous = enabled
    return result


def step(value, state, coefficients):
    b0, a1, a2 = coefficients
    product = b0*int(value)
    output = (product+state[0]) >> 12
    state[:] = [2*product-a1*output+state[1], product-a2*output]
    return output


def emit_reset(t):
    t.literal(1, RAM)
    t.imm(0x2000, 0, 0)
    for index in range(3): t.mem(0x6000, 0, 1, index)


def emit_mix(t, rate, *, taps=None):
    # r6 contains the unquantized mono sum; other low registers are scratch.
    from .arm_player import Ops
    o = Ops(t)
    b0, a1, a2 = coefficients(rate) if taps is None else taps
    t.literal(7, RAM)
    t.literal(0, b0); t.alu(0x4340, 0, 6)
    o.ld(1, 7, 1); o.plus(1, 1, 0); t.shift(0x1000, 1, 1, 12)
    o.shl(2, 0, 1); o.ld(3, 7, 2); o.plus(2, 2, 3)
    t.literal(3, a1 & 0xffffffff); t.alu(0x4340, 3, 1)
    o.minus(2, 2, 3); o.st(2, 7, 1)
    t.literal(3, a2); t.alu(0x4340, 3, 1)
    o.minus(0, 0, 3); o.st(0, 7, 2)
    o.ld(0, 7); o.cmp(0, 0); t.branch('led_bypass', 0)
    t.emit(0x4600 | (1 << 3) | 6)  # mov r6,r1
    t.label('led_bypass')
