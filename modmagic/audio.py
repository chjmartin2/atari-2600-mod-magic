"""NTSC console clocks. The two integers stored in projects are kernel mode IDs."""
from fractions import Fraction
from math import isclose

LINES_PER_FRAME = 262
FRAME_CLOCK = Fraction(315_000_000, 88 * 228 * LINES_PER_FRAME)
SCANLINE_RATE = float(FRAME_CLOCK * LINES_PER_FRAME)
FPS = float(FRAME_CLOCK)
LEGACY_SCANLINE_RATE = 15734.26
MIXER_RATES = (7867, 15734)


def rate_key(settings_or_rate=15734):
    value = getattr(settings_or_rate, 'mixer_rate', settings_or_rate)
    if type(value) is not int or value not in MIXER_RATES:
        raise ValueError('Choose the half-scanline-rate or full-scanline-rate mixer.')
    return value


def sample_rate(settings_or_rate=15734):
    return SCANLINE_RATE if rate_key(settings_or_rate) == 15734 else SCANLINE_RATE / 2


def samples_per_frame(settings_or_rate=15734):
    return 262 if rate_key(settings_or_rate) == 15734 else 131


def playback_phase_bits(master_spf, playback_spf):
    """Fractional position bits for a pitch word authored at the master's clock."""
    if master_spf == 131 and playback_spf == 131:
        return 16
    if master_spf == 262 and playback_spf in (131, 262, 524):
        return {131: 15, 262: 16, 524: 17}[playback_spf]
    raise ValueError(f'Unsupported pitch clock and playback cadence: {master_spf} to {playback_spf} updates per frame.')


def playback_rate(report):
    """DAC samples per second on the console for an already compiled cartridge."""
    count = report.get('samples_per_frame', 0)
    return count * FPS if count > 0 else report['output_rate']


def uses_current_clock(report):
    """The authoring rate lives in the export manifest, independently of its mode ID."""
    count = report.get('samples_per_frame', 0)
    return count > 0 and isclose(report.get('output_rate', 0), count * FPS, rel_tol=1e-10)
