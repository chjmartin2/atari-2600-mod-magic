"""Title and Encore sprite assets used by the cartridge exporters."""
from functools import lru_cache

from .visual_recipe import Recipe, STAMP_EFFECTS, zone_slots

FONT = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -.!?/',
                ('25755', '65656', '74447', '65556', '74647', '74644', '74557',
                 '55755', '72227', '11157', '55655', '44447', '57755', '57555',
                 '75557', '75744', '75573', '65655', '74617', '72222', '55557',
                 '55552', '55775', '55255', '55222', '71247', '75557', '26227',
                 '61247', '71216', '55711', '74617', '34657', '71122', '75757',
                 '75716', '00000', '00700', '00002', '22202', '71202', '11244')))


def title_lines(recipe):
    if not recipe.show_title:
        return []
    return [part.upper().strip() for part in ('ATARI 2600' if recipe.atari else '', recipe.title, recipe.subtitle)
            if part.strip()]


def _text_width(line):
    return sum(2 if ch == ' ' else 4 for ch in line) - 1


def title_issue(recipe):
    if len(title_lines(recipe)) > 2:
        return 'The cartridge title has two lines. Use ATARI 2600 and one title, or turn branding off to use a subtitle.'
    for line in title_lines(recipe):
        if any(ch not in FONT for ch in line):
            return 'The cartridge title supports A–Z, digits, spaces and -.!?/.'
        if _text_width(line) > 40:
            return 'The cartridge title needs to fit in 40 playfield pixels per line.'
    return None


def title_bitmap(data, *, compact=False, wide=False):
    from build_demo import title_bitmap as classic_bitmap
    recipe = Recipe.read(data)
    if recipe.show_title and recipe.atari and recipe.title == 'MOD MAGIC' and not recipe.subtitle:
        classic = classic_bitmap(compact=compact, narrow_spaces=wide)
        return classic[::2] if wide else classic
    issue = title_issue(recipe)
    if issue:
        raise ValueError(issue)
    width, rows = (20, 32) if compact else (40, 16 if wide else 32)
    repeat = 1 if compact or wide else 2
    lines = title_lines(recipe)
    if compact:
        words = [word for line in lines for word in line.split()]
        lines = []
        for word in words:
            while _text_width(word) > width:
                lines.append(word[:5])
                word = word[5:]
            if lines and _text_width(lines[-1] + ' ' + word) <= width:
                lines[-1] += ' ' + word
            elif word:
                lines.append(word)
        if len(lines) > 4:
            raise ValueError('The narrow cartridge title cannot fit this text.')
        starts = (2, 9, 16, 23)
    else:
        starts = (2, 8) if wide else (4, 16)
    data = bytearray(width//20*3*rows)
    for text, top in zip(lines, starts):
        x = (width - _text_width(text)) // 2
        for char in text:
            for row, mask in enumerate(FONT[char]):
                for column in range(3):
                    if not int(mask) & (4 >> column):
                        continue
                    half, pixel = divmod(x+column, 20)
                    register, bit = (0, pixel+4) if pixel < 4 else (1, 11-pixel) if pixel < 12 else (2, pixel-12)
                    for offset in range(repeat):
                        data[(half*3+register)*rows+top+row*repeat+offset] |= 1 << bit
            x += 2 if char == ' ' else 4
    return bytes(data)


@lru_cache(maxsize=8)
def sprite_frames(layers, continuous=False):
    """Eight peak levels, two alternating fields, six GRP bytes per scanline."""
    import numpy as np
    from .visual_render import stamp
    if any(layer.effect not in STAMP_EFFECTS for layer in layers):
        raise ValueError('No cartridge sprite frames for this effect.')
    output = bytearray()
    columns = 20 if continuous else 96
    for level in range(8):
        pixels = np.zeros((24, columns), dtype=bool)
        for layer in layers:
            width, height = max(2, columns*layer.size//100), max(2, 24*layer.size//100)
            x, y = (columns-width)//2+round(layer.x*columns/160), (24-height)//2+round(layer.y*24/192)
            x0, y0, x1, y1 = max(0, x), max(0, y), min(columns, x+width), min(24, y+height)
            if x0 < x1 and y0 < y1:
                bitmap = stamp(layer.effect, level/7, layer.filled, width, height)
                pixels[y0:y1, x0:x1] |= bitmap[y0-y:y1-y, x0-x:x1-x]
        if continuous:
            output.extend(_playfield_rows(pixels))
            continue
        output.extend(_sprite_fields(pixels))
    return bytes(output)


def _sprite_fields(pixels):
    import numpy as np
    groups = pixels.reshape(24, 6, 2, 8)
    return b''.join(np.packbits(groups[:, :, field, :].reshape(24, 48), axis=1).tobytes() + bytes(6)
                    for field in range(2))


def _playfield_rows(pixels):
    import numpy as np
    packed = np.zeros((25, 3, 2), dtype='u1')
    for x in range(20):
        register, bit = (0, x+4) if x < 4 else (1, 11-x) if x < 12 else (2, x-12)
        packed[:24, register, 0] |= pixels[:, x].astype('u1') << bit
    return packed.tobytes()


def zone_stamp_pixels(recipe, level):
    import numpy as np
    from .visual_render import stamp

    columns = 20 if recipe.zone_renderer == 'playfield' else 96
    pixels = np.zeros((24, columns), dtype=bool)
    for (_, x, y, width, height), zone in zone_slots(recipe):
        if zone.enabled and zone.effect in STAMP_EFFECTS:
            x, width = x*columns//96, width*columns//96
            pixels[y:y+height, x:x+width] = stamp(zone.effect, level, zone.filled, width, height)
    return pixels


@lru_cache(maxsize=8)
def zone_sprite_frames(recipe):
    pack = _playfield_rows if recipe.zone_renderer == 'playfield' else _sprite_fields
    return b''.join(pack(zone_stamp_pixels(recipe, level/7)) for level in range(8))
