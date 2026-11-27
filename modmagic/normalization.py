"""Song-wide fixed-point amplitude mapping shared by cartridge emitters and previews."""
def parameters(result):
    from . import dac
    from .z_render import make_renderer
    from .convert import render_result
    renderer = make_renderer()
    raw = renderer.raw(result) if hasattr(renderer, 'raw') else render_result(result, raw_mix=True)
    if not len(raw):
        return None
    low, high = int(raw.min()), int(raw.max())
    if low == high:
        return None
    grid = dac.volume_dac(result.report['settings'].get('dual_volume', False))
    # Target the centers of the extreme DAC bins so rounding the constants
    # cannot lose an endpoint. Keep the intermediate within a signed ARM word.
    unit = 1 << grid.shift
    # Error-feedback dithering can round either way. Give it a small margin
    # inside the outer levels rather than driving it into the output limiter.
    dither = result.report['settings'].get('output_dither', False)
    bottom = grid.minimum * unit + (unit // 32 if dither else unit // 2)
    top = grid.maximum * unit + (-unit // 32 if dither else unit // 2)
    span = top - bottom
    for shift in range(16, -1, -1):
        multiplier = round((span << shift) / (high - low))
        bias = (bottom << shift) - low * multiplier
        if abs(bias) + max(32768, abs(low), abs(high)) * multiplier < 2**31:
            return dict(input_min=low, input_max=high, multiplier=multiplier, bias=bias, shift=shift)
    raise ValueError('Cannot represent the track normalization on the cartridge.')


def apply(raw, mapping):
    if not mapping:
        return raw
    return (raw * mapping['multiplier'] + mapping['bias']) >> mapping['shift']


def emit(t, mapping):
    """Normalize signed mix r6, with r0 as scratch; preserve voice state."""
    if mapping:
        t.literal(0, mapping['multiplier'])
        t.alu(0x4340, 6, 0)
        t.literal(0, mapping['bias'] & 0xffffffff)
        t.emit(0x1836)  # adds r6, r6, r0
        if mapping['shift']:
            t.shift(0x1000, 6, 6, mapping['shift'])
