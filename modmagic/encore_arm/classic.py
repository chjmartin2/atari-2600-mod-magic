"""The original Encore waveform's register order and beam geometry."""
from dataclasses import dataclass
from ..audio import FPS
from ..themes import THEMES

CLASSIC_GREEN = 'Classic green'
PALETTES = (CLASSIC_GREEN, *THEMES)
ROWS, COLUMNS, SAMPLE_STRIDE = 16, 20, 4
ANALYZERS = ('Four channel meters','Four-band spectrum')
EFFECTS = ('Line scope', 'Dot scope', 'Filled scope', 'VU meter', 'Beat bar', *ANALYZERS, 'Off')
BACKGROUNDS = {'Palette': None, 'Black': 0x00, 'Navy': 0x82, 'Plum': 0x62,
               'Forest': 0xc2, 'Classic green': 0xc6}


@dataclass(frozen=True)
class Design:
    top: str = 'Line scope'
    bottom: str = 'VU meter'
    top_rows: int = ROWS
    window_ms: int = 0  # Original scope spans 76 sample intervals.
    background: str = 'Palette'
    rotate: bool = False

    scene: str = ''
    marquee: str = 'PULSE'
    grid_filled: bool = True

    def __post_init__(self):
        from .gallery import SCENES
        if self.scene and self.scene not in SCENES:
            raise ValueError("Unknown Encore scene.")
        if type(self.grid_filled) is not bool:
            raise ValueError("Choose whether to fill the five scopes.")
        if not isinstance(self.marquee,str) or len(self.marquee)>18:
            raise ValueError("The marquee holds up to 18 characters.")
        if self.scene=='Pulse Type':
            from ..visual_assets import FONT
            if any(c not in FONT for c in self.marquee.upper()):
                raise ValueError("Use letters, numbers, spaces or -.!?/ in the marquee.")
        if self.top not in EFFECTS or self.bottom not in EFFECTS or self.background not in BACKGROUNDS:
            raise ValueError('Unknown Encore effect or background.')
        if type(self.top_rows) is not int or not 1 <= self.top_rows <= ROWS:
            raise ValueError('Choose 1 through 16 rows for the top band.')
        if type(self.window_ms) is not int or not 0 <= self.window_ms <= 20 or type(self.rotate) is not bool:
            raise ValueError('Choose a scope window of up to 20 ms and a valid palette switch.')

    @property
    def stride(self):
        return max(1, round(self.window_ms*FPS*524/19000)) if self.window_ms else SAMPLE_STRIDE

    def bands(self):
        return [(self.top, 0, self.top_rows)] + (
            [(self.bottom, self.top_rows, ROWS-self.top_rows)] if self.top_rows < ROWS else [])

    @property
    def hold_fields(self):
        effects=[effect for effect,_,_ in self.bands()]
        return 4 if self.scene or 'Filled scope' in effects or all(e in ANALYZERS for e in effects) else 1

    @property
    def ink_fields(self):
        # Palette changes happen only when a new picture is captured.
        hold = self.hold_fields
        return ((8 + hold - 1) // hold) * hold


def ordinate(level, start, height):
    return start + min(15,max(0,23-level)) * height // 16


def filled_span(level,start,height):
    """Half-open lit rows, with silence at the boundary between the two halves."""
    positive_end=start+(height+1)//2
    negative_start=start+height//2
    if level==16:
        return negative_start,negative_start
    depth=(min(8,abs(level-16))*((height+1)//2)+7)//8
    if level>16:
        return positive_end-depth,positive_end
    return negative_start,negative_start+depth


def meter_columns(peak):
    return (peak*COLUMNS+8)//16


def beat_row(peak, start, height):
    return start + height - 1 - (peak*(height-1)+8)//16


def bar_palette(name):
    # Keep luminance high through the rotation. Start both comparisons on
    # the palette's brightest hue and coalesce duplicate adjusted colors.
    _,first=colors(name)
    source=THEMES.get(name,[first,0xca,0xce,0x0e])
    return tuple(dict.fromkeys((c & 0xf0) | 14 for c in (first,*source)))


def ink(recipe, field=0):
    bg, trace = colors(recipe.classic_palette)
    custom = BACKGROUNDS[recipe.design.background]
    if recipe.design.bands()==[('Beat bar',0,ROWS)]:
        sequence=bar_palette(recipe.classic_palette)
        return bg if custom is None else custom, sequence[(field//30)%len(sequence) if recipe.design.rotate else 0]
    sequence = THEMES.get(recipe.classic_palette, [trace, 0xca, 0xce, 0x0e])
    return bg if custom is None else custom, sequence[(field//recipe.design.ink_fields)%len(sequence)] if recipe.design.rotate else trace


def colors(name):
    if name == CLASSIC_GREEN:
        return 0xc6, 0x0a
    theme = THEMES[name]
    # Keep a dark background even when a palette contains only bright colors.
    return theme[0] & 0xf0, max(theme, key=lambda color: color & 14)


# Slots 0/2 turn VSYNC on/off, 1/7 turn VBLANK on/off. Constants have
# their own streams so a playfield write cannot leak into a sync register.
REGISTERS = (0, 1, 0, 13, 14, 15, None, 1)
STREAMS = (6, 6, 7, 9, 9, 9, 9, 7)


def schedule(*, straight_bar=False, design=None):
    slots = [6] * 262
    slots[0], slots[3], slots[40], slots[232] = 0, 2, 7, 1
    if straight_bar:
        return slots
    for row in range(ROWS):
        start = 37 if row == 0 else 38 + 12 * row
        slots[start:start + 3] = [(row << 3) | reg for reg in (3, 4, 5)]
    if design and any(e=='VU meter' for e,_,_ in design.bands()):
        # Both VBLANK transitions share handler 1. Slot 7 now latches CTRLPF.
        slots[40]=1
        for effect,start,_ in design.bands():
            slots[35 if not start else 37+12*start]=7 | (8 if effect=='VU meter' else 0)
    return slots

def analyzer_colors(palette):
    base=THEMES.get(palette,(0xc6,0xca,0x0e))
    return tuple((c&240)|max(c&14,6) for c in base)


def column_bit(x):
    # TIA displays PF0 and PF2 least significant bit first, PF1 reversed.
    return 1 << (x + 4 if x < 4 else 19 - x if x < 12 else x + 4)
