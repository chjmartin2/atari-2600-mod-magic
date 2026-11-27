"""Visualization recipes, preset storage, and cartridge compatibility."""
from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .audio import FPS
from .themes import THEMES
from . import low_scenes
from . import original_playfield
from .encore_arm.classic import CLASSIC_GREEN, PALETTES, Design

EFFECTS = {
    'scope': 'Foreground scope', 'background': 'Background scope',
    'circle': 'Exploding circle', 'lightning': 'Lightning bolt', 'vu': 'VU meters',
    'spectrum': 'Spectrum analyzer', 'spectrogram': 'Scrolling spectrogram',
    'grid': 'Four-channel grid', 'tracks': 'Four stacked scopes', 'beat': 'Beat bar',
    'flower': 'Radial waveform', 'ripples': 'Beat ripples', 'fountain': 'Particle fountain',
    'peaks': 'Bouncing peak trails', 'tunnel': 'Mirrored pulse tunnel', 'stars': 'Channel starfield',
}
LEGACY = {
    'native': 'Current cartridge display', 'scope96': '96-point mixed scope (High Resolution)',
    'simple': 'Single scope + colors', 'stacked': 'Four horizontal scopes',
    'wide-scopes': 'Wide scopes', 'solid-scopes': 'Solid scopes',
    'player-scopes': 'Four small player scopes', 'full': 'Scopes and spectrum',
    'dashboard': 'Waveforms and spectrum',
    'zones': 'Screen zones',
    'playfield': 'Playfield',
    'classic': 'Classic playfield scope',
    'spectrum': 'Standalone 8-bin spectrum', 'none': 'Audio only',
}
LEGACY.update({name:low_scenes.label(name) for name in low_scenes.SCENES})
LEGACY.update({name:name for name in original_playfield.SCENES})
STAMP_EFFECTS = ('circle', 'lightning', 'vu')
FLASH = 32768
ZONE_LAYOUTS = {
    'full': ('Full band', (('Main', 0, 0, 96, 24),)),
    'stacked': ('Two stacked zones', (('Top', 0, 0, 96, 12), ('Bottom', 0, 12, 96, 12))),
    'split': ('Two side-by-side zones', (('Left', 0, 0, 48, 24), ('Right', 48, 0, 48, 24))),
    'feature': ('One wide, two small', (('Top', 0, 0, 96, 12), ('Lower left', 0, 12, 48, 12),
                                      ('Lower right', 48, 12, 48, 12))),
    'triple': ('Three stacked zones', (('Top', 0, 0, 96, 8), ('Middle', 0, 8, 96, 8),
                                      ('Bottom', 0, 16, 96, 8))),
    'overview': ('Large top, two lower bands', (('Top',0,0,96,12),('Middle',0,12,96,6),('Bottom',0,18,96,6))),
}
ZONE_RENDERERS = {'sprites': '96-point sprites', 'playfield': 'Playfield'}
PLAYFIELD_LAYOUTS = ('full', 'stacked', 'triple', 'overview')
PLAYFIELD_EFFECTS = ('scope', 'grid', 'tracks', 'beat', 'vu', 'spectrum')


@dataclass(frozen=True)
class ZoneEffect:
    effect: str = 'scope'
    enabled: bool = True
    filled: bool = False

    def __post_init__(self):
        if self.effect not in (*PLAYFIELD_EFFECTS, *STAMP_EFFECTS):
            raise ValueError('Choose a supported cartridge effect.')
        if type(self.enabled) is not bool or type(self.filled) is not bool:
            raise ValueError('Zone switches must be on or off.')


@dataclass(frozen=True)
class Layer:
    effect: str = 'scope'
    layout: str = 'Mixed'
    channels: str = '1234'
    theme: str = 'Rainbow'
    filled: bool = False
    window_ms: int = 12
    points: int = 96
    x: int = 0
    y: int = 0
    size: int = 100

    def __post_init__(self):
        if self.effect not in EFFECTS or self.layout not in ('Mixed', 'Small', 'Horizontal'):
            raise ValueError('Choose an effect and a channel layout.')
        if self.theme not in THEMES or not isinstance(self.channels, str) or any(c not in '1234' for c in self.channels):
            raise ValueError('Choose a palette and channels 1 through 4.')
        if type(self.filled) is not bool:
            raise ValueError('Fill must be on or off.')
        for name, limits in {'window_ms': (1, 2000), 'points': (8, 512), 'x': (-100, 100),
                             'y': (-100, 100), 'size': (10, 200)}.items():
            value = getattr(self, name)
            if type(value) is not int or not limits[0] <= value <= limits[1]:
                raise ValueError(f'{name} must be between {limits[0]} and {limits[1]}.')


@dataclass(frozen=True)
class Recipe:
    mode: str = 'native'
    title: str = 'MOD MAGIC'
    subtitle: str = ''
    atari: bool = True
    show_title: bool = True
    cycle: bool = True
    brightness: int = 0
    fps: int = 30
    continuous: bool = False
    layers: tuple = field(default_factory=lambda: (Layer(),))
    zone_layout: str = 'feature'
    zone_renderer: str = 'sprites'
    zones: tuple = ()
    classic_palette: str = CLASSIC_GREEN
    design: Design = field(default_factory=Design)

    def __post_init__(self):
        if self.classic_palette not in PALETTES:
            raise ValueError('Choose a classic scope palette.')
        if self.mode not in (*LEGACY, 'custom'):
            raise ValueError('Unknown cartridge display mode.')
        if any(not isinstance(s, str) or len(s) > 48 for s in (self.title, self.subtitle)):
            raise ValueError('Titles must be text, up to 48 characters.')
        if any(type(flag) is not bool for flag in (self.atari,self.show_title,self.cycle,self.continuous)):
            raise ValueError('Title branding and palette cycling must be on or off.')
        if type(self.brightness) is not int or not -7 <= self.brightness <= 7 or self.fps not in (10, 15, 30, 60):
            raise ValueError('Choose brightness from -7 to 7 and a supported refresh rate.')
        if len(self.layers) > 32:
            raise ValueError('A visualization can have up to 32 layers.')
        if self.zone_layout not in ZONE_LAYOUTS:
            raise ValueError('Unknown screen zone layout.')
        if self.zone_renderer not in ZONE_RENDERERS:
            raise ValueError('Unknown zone renderer.')
        if self.mode in ('zones', 'playfield') and len(self.zones) != len(ZONE_LAYOUTS[self.zone_layout][1]):
            raise ValueError('The number of zone settings must match the screen layout.')

    @classmethod
    def read(cls, data):
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError('Expected a visualization recipe.')
        try:
            values = dict(data)
            if values.get('mode') == 'classic':
                design=values.get('design', {})
                if isinstance(design,dict) and design.get('scene')=='Five Scopes':
                    design={'grid_filled':False,**design}  # Original saved grid used dots.
                return replace(classic_recipe(), classic_palette=values.get('classic_palette', CLASSIC_GREEN),
                               design=Design(**design))
            if 'layers' in values:
                values['layers'] = tuple(Layer(**layer) for layer in values['layers'])
            if 'zones' in values:
                values['zones'] = tuple(ZoneEffect(**zone) for zone in values['zones'])
            return cls(**values)
        except TypeError as exc:
            raise ValueError('Invalid visualization recipe fields.') from exc

    def data(self):
        if self.mode == 'classic':
            data = {'mode': 'classic', 'classic_palette': self.classic_palette}
            if self.design != Design():
                data['design'] = asdict(self.design)
                if self.design.scene!='Five Scopes' and self.design.grid_filled:
                    data['design'].pop('grid_filled')
            return data
        value = asdict(self)
        value.pop('classic_palette')
        value.pop('design')
        value['layers'] = list(value['layers'])
        value['zones'] = list(value['zones'])
        return value


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2)
            stream.write('\n')
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def preset_path():
    return Path(os.getenv('LOCALAPPDATA') or Path.home() / '.config') / 'ModMagic' / 'visualizations.json'


class Presets:
    def __init__(self, path=None):
        self.path = Path(path) if path else preset_path()
        self.items = {}
        self.default = None
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding='utf-8-sig'))
            if data.get('version') != 1:
                raise ValueError('Unsupported visualization preset library version.')
            self.items = {name: Recipe.read(value) for name, value in data['presets'].items()}
            self.default = data['default']

    def save(self, name, recipe, *, default=False):
        name = name.strip()
        if not name:
            raise ValueError('Enter a preset name.')
        items = {**self.items, name: recipe}
        selected = name if default else self.default
        _atomic_json(self.path, dict(version=1, default=selected,
                                     presets={key: value.data() for key, value in items.items()}))
        self.items, self.default = items, selected

    @staticmethod
    def export(path, recipe):
        _atomic_json(Path(path), dict(version=1, visualization=recipe.data()))

    @staticmethod
    def import_recipe(path):
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if data.get('version') != 1 or 'visualization' not in data:
            raise ValueError('This file is not a version 1 visualization preset.')
        return Recipe.read(data['visualization'])


def default_recipe():
    try:
        presets = Presets()
        return presets.items.get(presets.default, Recipe())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return Recipe()


def scope_lines(layer):
    return round(layer.window_ms * 262 * FPS / 1000)


def available_modes(target, rate):
    if target in ('encore-arm', 'tracker'):
        return ('classic', *(s for s in low_scenes.GROUPS.get(('encore-arm',rate),()) if s!='Quartz Cathedral'))
    if rate == '2x':
        return ('native', 'scope96', *original_playfield.SCENES)
    if rate == '0.5x':
        return ('native', 'full', 'simple', 'none', *low_scenes.GROUPS[('harmony',rate)])
    return ('dashboard', 'native', 'scope96', 'stacked', 'player-scopes',
            'simple', 'spectrum', 'wide-scopes', 'solid-scopes', 'full', 'none', *low_scenes.GROUPS[('harmony',rate)])


def classic_recipe(previous=None, theme=None):
    if previous and (previous.mode == 'classic' or previous.mode in low_scenes.SCENES):
        return previous
    if previous and previous != Recipe() and previous.layers:
        theme = previous.layers[0].theme
    elif theme == 'Rainbow':
        theme = None
    return Recipe(mode='classic', classic_palette=theme or CLASSIC_GREEN, layers=(), fps=60,
                  title='', atari=False, show_title=False, cycle=False)


def playfield_recipe(previous=None):
    """Open Encore 2× in the full-screen editor, carrying over editable content."""
    previous = previous or Recipe()
    if previous.mode == 'playfield':
        return previous
    if previous.mode == 'zones' and previous.zone_layout in PLAYFIELD_LAYOUTS:
        layout = previous.zone_layout
        zones = tuple(zone if zone.effect in PLAYFIELD_EFFECTS else replace(zone,effect='beat')
                      for zone in previous.zones)
    else:
        layout = 'overview'
        zones = (ZoneEffect('grid'),ZoneEffect('scope'),ZoneEffect('spectrum'))
    layer = previous.layers[0] if previous.layers else Layer()
    if not 7 <= layer.window_ms <= 14:
        layer = replace(layer, window_ms=12)
    return replace(previous,mode='playfield',continuous=False,zone_layout=layout,
                   zone_renderer='playfield',zones=zones,layers=(replace(layer, points=20),))


def playfield_slots(recipe):
    from .visual_assets import title_lines
    top = 9 if title_lines(recipe) else 0
    height = 48-top
    slots = ZONE_LAYOUTS[recipe.zone_layout][1]
    return tuple((name,0,top+start*height//24,20,(start+span)*height//24-start*height//24)
                 for name,_,start,_,span in slots)


def zone_slots(recipe):
    return tuple(zip(ZONE_LAYOUTS[recipe.zone_layout][1], recipe.zones, strict=True))


def zone_defaults(layout):
    count = len(ZONE_LAYOUTS[layout][1])
    return (ZoneEffect(), ZoneEffect('circle'), ZoneEffect('vu'))[:count]


def dashboard_geometry(recipe):
    """Coordinates in the full playfield kernel's 192 visible scanlines."""
    layers = {layer.effect: layer for layer in recipe.layers}
    channels = layers.get('scope')
    master = layers.get('background')
    spectrum = layers.get('spectrum')
    scope_bands = {}
    if channels:
        for voice, center in enumerate((48, 48, 144, 144), 1):
            if str(voice) in channels.channels:
                scope_bands[voice] = (center + channels.y, 10)
    if master:
        scope_bands[0] = (96 + master.y, 17)
    return scope_bands, 160 + spectrum.y if spectrum else None


def dashboard_issue(recipe):
    bands, spectrum = dashboard_geometry(recipe)
    scopes = [(center-radius, center+radius) for center, radius in bands.values()]
    if any(top < 32 or bottom >= 160 for top, bottom in scopes):
        return 'Waveforms must stay between visible lines 32 and 159.'
    if spectrum is not None:
        if not 32 <= spectrum <= 160:
            return 'The spectrum needs 32 visible lines below the title.'
        if any(top < spectrum+32 and bottom >= spectrum for top, bottom in scopes):
            return 'Move the spectrum away from the waveforms so it does not erase them.'
    return None


def output_issue(recipe, target, rate):
    """Return a reason a recipe cannot currently be compiled for this output."""
    if recipe.mode in original_playfield.SCENES:
        return None if (target,rate)==('harmony','2x') else 'This playfield requires Original Harmony at 31.4 kHz.'
    if recipe.mode in low_scenes.SCENES:
        expected=low_scenes.SCENES[recipe.mode]
        return None if (('encore-arm' if target=='tracker' else target),rate)==expected else 'Choose a scene for the selected playback rate and cartridge.' 
    if target in ('encore-arm', 'tracker'):
        if recipe.mode == 'classic' and recipe.design != Design() and rate != '2x':
            return 'The custom playfield bands require 31.4 kHz Encore playback.'
        return None if recipe.mode == 'classic' else 'Harmony Encore uses the classic playfield scope.'
    if recipe.mode == 'classic':
        return 'The classic playfield scope requires Harmony Encore.'
    if recipe == Recipe():
        return None
    if recipe.continuous:
        return 'Choose a display layout available for this cartridge and playback rate.'
    if recipe.mode not in available_modes(target, rate):
        return 'Choose a display layout available for this cartridge and playback rate.'
    from .visual_assets import title_issue
    issue = title_issue(recipe)
    if issue and recipe.mode != 'none':
        return issue
    if recipe.mode == 'native':
        return None
    if recipe.mode == 'dashboard':
        return dashboard_issue(recipe)
    if recipe.mode == 'stacked':
        from .visual_assets import title_bitmap
        try:
            title_bitmap(recipe.data(), compact=True)
        except ValueError as exc:
            return str(exc)
    return None


def apply_controls(settings, recipe, target, rate):
    if target in ('encore-arm', 'tracker'):
        recipe = classic_recipe(recipe)
    if recipe == Recipe():
        return settings
    theme = recipe.layers[-1].theme if recipe.layers else settings.theme
    settings = replace(settings, theme=theme, cycle=recipe.cycle, brightness=recipe.brightness,
                       visualization=recipe.data())
    if recipe.mode in low_scenes.SCENES and target=='harmony':
        return replace(settings,display_mode='none',spectrum=False,master_scope=False,channel_scopes=False,
                       dual_volume=False,scope_window_ms=0,diagnostic_grid=False,mixer_rate=7867 if rate=='0.5x' else 15734)
    if target in ('encore-arm', 'tracker') or rate == '2x' or recipe.mode in ('native', 'custom', 'zones', 'playfield'):
        return settings
    mode = recipe.mode
    fps = recipe.fps if recipe.fps in (15, 30, 60) else 30
    window = recipe.layers[0].window_ms if recipe.layers else 10
    window = window if mode == 'simple' and rate == '1x' and 5 <= window <= 25 else 0
    if mode == 'dashboard':
        bands, spectrum = dashboard_geometry(recipe)
        return replace(settings, display_mode='full', visual_fps=min(fps, 30) if spectrum is not None else fps,
                       diagnostic_grid=False, spectrum=spectrum is not None, master_scope=0 in bands,
                       channel_scopes=any(voice for voice in bands), dual_volume=False, scope_window_ms=0)
    return replace(settings, display_mode='full' if mode == 'spectrum' else mode,
                   visual_fps=min(fps, 30) if window else fps, diagnostic_grid=False,
                   spectrum=rate == '1x' and mode in ('full', 'spectrum'),
                   channel_scopes=mode not in ('none', 'simple', 'scope96', 'spectrum'),
                   master_scope=mode not in ('none', 'stacked', 'player-scopes', 'spectrum'),
                   dual_volume=settings.dual_volume and mode == 'scope96',
                   scope_window_ms=window)
