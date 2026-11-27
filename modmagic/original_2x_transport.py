"""Build the fixed portion of a standalone 32 KiB, 2× original Harmony tracker."""
from dataclasses import asdict, dataclass, is_dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

from .encore_arm.kernel import riot_driver, riot_kernel
from .encore_arm.pack import scope_colors


MIN_SLICE_TICKS = 960
MAX_SLICE_TICKS = 2280
SLICE_STEP = 8
DEFAULT_SLICE_TICKS = 2040


@lru_cache(maxsize=2)
def _template(playfield=False):
    directory = Path(__file__).with_name('encore_arm') / 'firmware'
    stem='original32-playfield' if playfield else 'original32-runtime'
    code = (directory / (stem+'.bin')).read_bytes()
    info = json.loads((directory / (stem+'.json')).read_text(encoding='ascii'))
    if hashlib.sha256(code).hexdigest() != info['sha256']:
        raise ValueError('Original Harmony 2× ARM runtime failed its identity check.')
    driver = (directory.parents[2] / 'cdfjplus-driver.bin').read_bytes()
    padding = []
    from . import original_playfield
    kernel = original_playfield.kernel(padding) if playfield else riot_kernel(sprite_scope=True, free_padding=padding)
    image = bytearray(32768)
    occupied = []

    def write(address, data):
        end = address + len(data)
        if address < 0 or end > len(image) or any(address < b and a < end for a, b in occupied):
            raise ValueError('Original Harmony 2× firmware sections overlap or exceed 32 KiB.')
        image[address:end] = data
        occupied.append((address, end))

    write(0, riot_driver(driver, sprite_scope=not playfield))
    # The raster initializer and short sample fragments can live after the
    # unconditional jumps that align independently addressed 6507 kernels.
    start = 0
    for lo, hi in padding:
        write(0xc00 + start, kernel[start:lo])
        start = hi
    write(0xc00 + start, kernel[start:])
    write(0x17f4, struct.pack('<III', 0x40001fdc, 0x1801, 0xf400f400))
    p = 0
    for address, size in info['segments']:
        write(address, code[p:p+size])
        p += size
    if p != len(code):
        raise ValueError('Original Harmony 2× firmware section length is inconsistent.')
    free = []
    after = 0
    for begin, end in sorted(occupied):
        if begin > after:
            free.append((after, begin))
        after = end
    if after < len(image):
        free.append((after, len(image)))
    return bytes(image), tuple(free), info['symbols']


def runtime_variant(rom):
    for playfield in (False,True):
        template=_template(playfield)[0]
        if rom[:2048]==template[:2048] and rom[0x1800:0x1808]==template[0x1800:0x1808]:
            return playfield
    raise ValueError('Unknown original Harmony runtime.')

def _slice_pointer(rom):
    from . import original_playfield
    playfield=runtime_variant(rom)
    template, _, symbols = _template(playfield)
    pointer = symbols['original_slice_ticks']
    code_start = (0xc00 + len(original_playfield.kernel() if playfield else riot_kernel(sprite_scope=True)) + 3) & ~3
    if (len(rom) != len(template) or rom[:2048] != template[:2048]
        or rom[0x1800:0x1808] != template[0x1800:0x1808]
        or rom[code_start:symbols['original_open_pointer']] != template[code_start:symbols['original_open_pointer']]):
        raise ValueError('The cartridge uses a different original Harmony runtime.')
    if struct.unpack_from('<I',template,pointer)[0] != DEFAULT_SLICE_TICKS:
        raise ValueError('The converter and ARM firmware use different default deadlines.')
    return pointer


def slice_ticks(rom):
    return struct.unpack_from('<I', rom, _slice_pointer(rom))[0]


def with_slice_ticks(rom, ticks):
    """Retune only the mixer deadline of a current 32 KiB player."""
    if type(ticks) is not int or not MIN_SLICE_TICKS <= ticks <= MAX_SLICE_TICKS or ticks % SLICE_STEP:
        raise ValueError(f'Choose an ARM allowance from {MIN_SLICE_TICKS} to {MAX_SLICE_TICKS} in {SLICE_STEP}-tick increments.')
    pointer = _slice_pointer(rom)
    updated = bytearray(rom)
    struct.pack_into('<I', updated, pointer, ticks)
    return bytes(updated)


@dataclass
class Transport:
    rom: bytearray
    free_ranges: tuple
    checkpoint_address: int
    _open_vector: int
    _block_vector: int

    def install_music(self, address, blob, open_offset, block_offset):
        end = address + len(blob)
        if address & 3 or not any(lo <= address < end <= hi for lo, hi in self.free_ranges):
            raise ValueError('The original Harmony tracker code does not fit in the cartridge.')
        for entry in (open_offset, block_offset):
            if entry & 1 or not 0 <= entry <= len(blob)-2:
                raise ValueError('Invalid aligned Thumb function offset in original Harmony tracker.')
        self.rom[address:end] = blob
        struct.pack_into('<I', self.rom, self._open_vector, (address + open_offset) | 1)
        struct.pack_into('<I', self.rom, self._block_vector, (address + block_offset) | 1)


def transport_image(settings):
    """Return a fresh 32 KiB image with room for the optimized score and instruments."""
    if is_dataclass(settings):
        settings = asdict(settings)
    from . import original_playfield
    scene=(settings.get('visualization') or {}).get('mode')
    playfield=scene in original_playfield.SCENES
    template, free, symbols = _template(playfield)
    rom = bytearray(template)
    if playfield:
        from .themes import THEMES
        colors=THEMES[settings.get('theme','Rainbow')]
        data=original_playfield.tables(scene)
        ptr=symbols['pf_span'];rom[ptr:ptr+len(data)]=data
        ptr=symbols['pf_controls'];rom[ptr:ptr+2]=bytes((scene in ('Pulse Diamond','Center VU'),int(settings.get('cycle',True))))
        ptr=symbols['pf_palette'];rom[ptr:ptr+32]=bytes(colors[(i%16)*len(colors)//16] for i in range(32))
        return Transport(rom,free,symbols['hsd_checkpoint']|1,symbols['original_open_pointer'],symbols['original_block_pointer'])
    gain = settings.get('scope_gain',4)
    if gain not in (1,2,4,8):
        raise ValueError('Scope gain must be 1, 2, 4 or 8.')
    colors = bytes(v for page in scope_colors(settings) for v in page)
    where = symbols['encore_colors']
    rom[where:where+len(colors)] = colors
    heights = bytes(max(0,min(23,12+(((16-level)*5*gain)>>3))) for level in range(32))
    where = symbols['level_height']
    rom[where:where+32] = heights
    if settings.get('visualization'):
        from .mixer_fast import wide_title_bitmap
        from .visual_assets import title_bitmap
        classic = wide_title_bitmap()
        where = template.index(classic, 0x800, 0xc00)
        rom[where:where+len(classic)] = title_bitmap(settings['visualization'], wide=True)
    return Transport(rom, free, symbols['hsd_checkpoint'] | 1,
                     symbols['original_open_pointer'], symbols['original_block_pointer'])
