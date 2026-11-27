"""Approximate the live signals inside the selected cartridge's raster layout."""
import numpy as np

from .themes import palette
from .visual_assets import title_bitmap, title_issue, title_lines, zone_stamp_pixels
from .visual_recipe import Layer, dashboard_geometry, playfield_slots, zone_slots
from .visual_render import HEIGHT, RGB, WIDTH, draw_effect, stamp
from .visual_render import RATE
from .audio import FPS
from .encore_arm import RATES, classic
from .visual_recipe import classic_recipe


def _title_pixels(asset, rows, columns):
    planes = np.frombuffer(asset, dtype='u1').reshape(-1, rows)
    pixels = np.zeros((rows, columns), dtype=bool)
    for column in range(columns):
        half, x = divmod(column, 20)
        register, bit = (0, x+4) if x < 4 else (1, 11-x) if x < 12 else (2, x-12)
        pixels[:, column] = (planes[half*3+register] & (1 << bit)) != 0
    return np.repeat(pixels, WIDTH//columns, axis=1)


def _place(mask, pixels, x, y):
    top, left = max(0, y), max(0, x)
    bottom, right = min(HEIGHT, y+len(pixels)), min(WIDTH, x+pixels.shape[1])
    if top < bottom and left < right:
        mask[top:bottom, left:right] |= pixels[top-y:bottom-y, left-x:right-x]


def _playfield(mask, recipe, mode, analysis, rate):
    if mode == 'dashboard':
        bands, spectrum = dashboard_geometry(recipe)
    else:
        bands = {0: (96, 23), 1: (48, 15), 2: (48, 15), 3: (144, 15), 4: (144, 15)}
        spectrum = 160 if rate == '1x' and mode in ('full', 'spectrum') else None
        if mode == 'spectrum':
            bands = {}
    for voice, (center, radius) in bands.items():
        x, width = ((0, 40) if voice == 0 else (2 if voice in (1, 3) else 22, 16))
        channels = list(range(4)) if voice == 0 else [voice-1]
        layer = Layer(points=width)
        trace = draw_effect(layer, analysis, channels, width, radius*2+1)
        _place(mask, np.repeat(trace, 4, axis=1), x*4, center-radius)
    if spectrum is not None:
        bars = analysis.spectrum(list(range(4)), 20, 8)
        for i, amount in enumerate(bars):
            height = round(amount*31)
            left = 20*i
            mask[max(0,spectrum+32-height):min(HEIGHT,spectrum+32), left:left+16] = True


def _sprite_band(mask, mode, recipe, analysis, field, physical, rate):
    layer = recipe.layers[0] if recipe.layers else Layer()
    channels = list(range(4))
    playfield_zones = mode == 'zones' and recipe.zone_renderer == 'playfield'
    columns = 20 if recipe.continuous or playfield_zones else 96
    if mode == 'zones':
        peak = min(1., float(np.max(abs(analysis.window(channels, layer.window_ms)))) * 1.5)
        pixels = zone_stamp_pixels(recipe, round(peak*7)/7)
        for (_, x, y, width, height), zone in zone_slots(recipe):
            if zone.enabled and zone.effect == 'scope':
                x,width=x*columns//96,width*columns//96
                scope = Layer(points=width, window_ms=layer.window_ms, filled=zone.filled)
                pixels[y:y+height, x:x+width] = draw_effect(scope, analysis, channels, width, height)
    elif mode == 'custom' and layer.effect != 'scope':
        peak = min(1., float(np.max(abs(analysis.window(channels, layer.window_ms)))) * 1.5)
        peak = round(peak * 7) / 7
        pixels = np.zeros((24, columns), dtype=bool)
        for item in recipe.layers:
            width, height = max(2, columns*item.size//100), max(2, 24*item.size//100)
            x = (columns-width)//2+round(item.x*columns/160)
            y = (24-height)//2+round(item.y*24/192)
            x0, y0, x1, y1 = max(0, x), max(0, y), min(columns, x+width), min(24, y+height)
            if x0 < x1 and y0 < y1:
                bitmap = stamp(item.effect, peak, item.filled, width, height)
                pixels[y0:y1, x0:x1] |= bitmap[y0-y:y1-y, x0-x:x1-x]
    else:
        height = 24 if physical else 80
        scope = layer if mode == 'custom' else Layer()
        pixels = draw_effect(scope, analysis, channels, columns, height)
        offset = round(scope.y*24/192) if physical else 0
        if offset:
            pixels = np.roll(pixels, offset, axis=0)
            if offset > 0:
                pixels[:offset] = False
            else:
                pixels[offset:] = False
    if recipe.continuous or playfield_zones:
        pixels = np.repeat(np.repeat(pixels, 4, axis=0), 4, axis=1)
        _place(mask, np.tile(pixels, (1, 2)), 0, 73 if playfield_zones else 76)
        if playfield_zones:
            return 'Playfield · about 30 picture updates/s · every scanline · 20 columns repeated across both halves.'
        return 'Continuous playfield: every scanline draws the effect. The 20 columns repeat across both halves.'
    if field is not None:
        pixels[:, (np.arange(96)//8) % 2 != field] = False
    if physical:
        pixels = np.repeat(pixels, 4, axis=0)
        if field is not None:
            if rate == '2x':
                # Two adjacent lines with a full FIFO. One or zero when the player needs the cycles.
                pixels[2::4] = pixels[3::4] = False
            else:
                pixels[1::2] = False
        _place(mask, pixels, 32, 76)
        return ('Sprites · about 10 picture updates/s. Two lit scanlines out of four with a full audio buffer; '
                'the kernel can drop to one or zero.' if rate == '2x' else
                'Sprite band: the gaps are skipped scanlines. At 1× the player can skip an extra stripe '
                'when its audio buffer runs low.' if rate == '1x' else
                'Sprite band: every other scanline is skipped.')
    _place(mask, pixels, 32, 72)
    return 'Alternate fields draw different 8-pixel groups. The title draws on alternate scanlines.'


def _full_playfield(mask, recipe, analysis):
    layer = recipe.layers[0] if recipe.layers else Layer()
    channels = list(range(4))
    raster_rows = np.zeros((48, 20), dtype=bool)
    for (_, _, top, _, height), zone in zip(playfield_slots(recipe), recipe.zones, strict=True):
        if not zone.enabled:
            continue
        pixels = np.zeros((height, 20), dtype=bool)
        scope = Layer(points=20, window_ms=layer.window_ms, filled=zone.filled)
        if zone.effect == 'scope':
            pixels = draw_effect(scope, analysis, channels, 20, height)
        elif zone.effect == 'grid':
            middle = height//2
            for voice in channels:
                y0, y1 = (0, middle) if voice < 2 else (middle, height)
                x = (voice % 2)*11
                pixels[y0:y1, x:x+9] = draw_effect(scope, analysis, [voice], 9, y1-y0)
        elif zone.effect == 'tracks':
            band = height//4
            for voice in channels:
                y0, y1 = voice*band, (voice+1)*band if voice < 3 else height
                pixels[y0:y1] = draw_effect(scope, analysis, [voice], 20, y1-y0)
        elif zone.effect == 'beat':
            level = max(np.max(np.abs(analysis.window(channels, 8, age/30))) - age*3/16
                        for age in range(6))
            bottom = height-1-int(min(1, level)*max(0, height-3))
            pixels[max(0, bottom-2):bottom+1] = True
        elif zone.effect == 'vu':
            for voice in channels:
                peak = np.max(np.abs(analysis.window([voice], layer.window_ms)))
                rows = int(np.ceil(min(1, peak)*height))
                pixels[height-rows:, voice*5:voice*5+4] = True
        elif zone.effect == 'spectrum':
            signal = analysis.window(channels, 128/15.7)[::2]
            powers = np.fft.rfft(signal)
            for x, frequency in zip((0, 2, 5, 7, 10, 12, 15, 17), (1, 2, 3, 5, 8, 12, 19, 28)):
                value = powers[frequency]
                rows = int(np.ceil(min(1, (abs(value.real)+abs(value.imag))/16)*height))
                pixels[height-rows:, x:x+2] = True
        raster_rows[top:top+height] = pixels
    scanlines = np.repeat(raster_rows, 4, axis=0)
    # PF0, PF1 and PF2 update on successive scanlines and retain their last bits.
    scanlines[4::4, 4:] = raster_rows[:-1, 4:]
    scanlines[5::4, 12:] = raster_rows[:-1, 12:]
    mask[:] = np.repeat(np.tile(scanlines, (1, 2)), 4, axis=1)


def _straight_bar_height(analysis):
    # Replay the recent peak envelopes when previewing or scrubbing the demo.
    # Even a full-height peak takes at most 16 releases to reach silence.
    update=int(analysis.seconds*FPS)//3
    groups=np.arange(max(0,update-32),update)
    height=hold=0
    if len(groups):
        starts=np.rint(groups*3*RATE/FPS).astype(int)
        ends=np.rint((groups+1)*3*RATE/FPS).astype(int)
        times=np.arange(starts[0],ends[-1])%analysis.audio.shape[1]
        mix=analysis.audio[:,times].mean(axis=0)
        peaks=np.maximum.reduceat(np.clip(abs(np.floor(mix*16)),0,15),starts-starts[0])
        for peak in peaks:
            if peak>=height:
                height,hold=int(peak),1
            elif hold:
                hold=0
            else:
                height-=1
    return height


def cartridge_picture(recipe, mode, target, rate, analysis, field):
    from . import low_scenes
    from . import original_playfield
    if recipe.mode in original_playfield.SCENES:
        return original_playfield.preview(recipe,analysis)
    if recipe.mode in low_scenes.SCENES:
        return low_scenes.preview(recipe,analysis)
    if target in ('encore-arm', 'tracker'):
        recipe = classic_recipe(recipe)
        if recipe.design.scene:
            from .encore_arm.gallery import preview
            return preview(recipe,analysis)
        background, trace = classic.ink(recipe,int(analysis.seconds*FPS))
        if recipe.design.bands()==[('Beat bar',0,classic.ROWS)]:
            mask=np.zeros((HEIGHT,WIDTH),dtype=bool)
            top=2+(15-_straight_bar_height(analysis))*12
            mask[top:top+8]=True
            return RGB[np.where(mask,trace>>1,background>>1)], 'Straight beat bar · 20 motion updates/s.'
        # Sample the demo mix at the physical player's spacing. Replay the
        # register schedule used by this layout.
        sample_offsets = np.arange(classic.COLUMNS) * recipe.design.stride
        capture_field = int(analysis.seconds * FPS)
        sample_start = analysis.end
        if recipe.design.hold_fields > 1:
            capture_field -= capture_field % recipe.design.hold_fields
            sample_start = round(capture_field * RATE / FPS)
        indices = sample_start + np.rint(sample_offsets * RATE / (FPS * RATES[rate])).astype(int)
        samples = analysis.audio[:, indices % analysis.audio.shape[1]].mean(axis=0)
        levels = np.clip(np.floor(samples * 16) + 16, 0, 30).astype(int)
        peak=int(np.max(abs(levels-16)))
        pixels=np.zeros((classic.ROWS,classic.COLUMNS),dtype=bool)
        for effect,start,height in recipe.design.bands():
            if effect=='Filled scope':
                for x,level in enumerate(levels):
                    first,stop=classic.filled_span(level,start,height)
                    pixels[first:stop,x]=True
            elif effect.endswith('scope'):
                ys=np.array([classic.ordinate(level,start,height) for level in levels])
                other=np.r_[ys[0],ys[:-1]] if effect=='Line scope' else ys
                rows=np.arange(start,start+height)[:,None]
                pixels[start:start+height]=(rows>=np.minimum(ys,other)) & (rows<=np.maximum(ys,other))
            elif effect=='VU meter':
                pixels[start:start+height,classic.COLUMNS-classic.meter_columns(peak):]=True
            elif effect=='Beat bar':
                pixels[classic.beat_row(peak,start,height)]=True
            elif effect in classic.ANALYZERS:
                from .encore_arm.visual_cues import levels as cue_levels, PERIOD, WINDOW
                cue=capture_field//PERIOD*PERIOD
                times=(cue/FPS+np.arange(WINDOW)/(FPS*262))*RATE
                source=analysis.audio[:,np.rint(times).astype(int)%analysis.audio.shape[1]]
                for i,value in enumerate(cue_levels(source,effect)):
                    count=height if value==15 else int(value)*(height+1)//16
                    pixels[start+height-count:start+height,i*5:i*5+4]=True
        half = np.zeros((HEIGHT, classic.COLUMNS), dtype=bool)
        registers = np.zeros(classic.COLUMNS, dtype=bool)
        spans = (slice(0, 4), slice(4, 12), slice(12, 20))
        bands=recipe.design.bands()
        centered=any(e=='VU meter' for e,_,_ in bands)
        aligned = any(effect in ('Filled scope','VU meter',*classic.ANALYZERS) for effect, _, _ in bands)
        reflect=False
        right=np.zeros_like(half)
        for line, entry in enumerate(classic.schedule(design=recipe.design)[:232]):
            reg = entry & 7
            if centered and reg==7:reflect=bool(entry>>3)
            if aligned and reg == 5:
                registers[:] = pixels[entry >> 3]
            elif not aligned and 3 <= reg <= 5:
                cols = spans[reg - 3]
                registers[cols] = pixels[entry >> 3, cols]
            if line >= 40:
                half[line - 40] = registers
                right[line-40]=registers[::-1] if reflect else registers
        mask = np.concatenate((half,right),axis=1).repeat(4,axis=1)
        if any(e in classic.ANALYZERS for e,_,_ in bands):
            inks=classic.analyzer_colors(recipe.classic_palette)
            phase=capture_field//8 if recipe.design.rotate else 0
            trace=np.array([inks[(phase+(start+h-1-y)*len(inks)//h)%len(inks)] for _,start,h in bands for y in range(start,start+h)]).repeat(12)[:,None]
        names=' + '.join(effect for effect,_,_ in recipe.design.bands())
        note=f'{names} · 20 columns repeated · 16 rows.'
        if recipe.design.hold_fields > 1:
            note+=f' Each picture holds for at least {recipe.design.hold_fields} fields.'
        if any(effect in classic.ANALYZERS for effect,_,_ in recipe.design.bands()):
            note+=' Analyzer levels update every four fields.'
        return RGB[np.where(mask, trace >> 1, background >> 1)], note
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    physical = target in ('encore-arm', 'tracker') or rate == '2x'
    sprite = physical or mode in ('scope96', 'custom')
    layer = recipe.layers[0] if recipe.layers else Layer()
    wide = sprite or mode in ('wide-scopes', 'solid-scopes', 'player-scopes')
    compact = mode == 'stacked'
    note = 'Playfield preview uses all visible scanlines.'
    if mode == 'playfield':
        _full_playfield(mask, recipe, analysis)
        note = 'Playfield · 20 columns repeat across both halves · animation holds when audio needs time.'
    elif sprite:
        note = _sprite_band(mask, mode, recipe, analysis, field, physical, rate)
    elif mode in ('dashboard', 'full', 'spectrum'):
        _playfield(mask, recipe, mode, analysis, rate)
    elif mode == 'simple':
        trace = draw_effect(Layer(points=20, window_ms=layer.window_ms), analysis, list(range(4)), 20, 41)
        _place(mask, np.tile(np.repeat(trace, 4, axis=1), (1, 2)), 0, 65)
    elif compact:
        for voice, center in enumerate((44, 73, 143, 172)):
            trace = draw_effect(Layer(points=20), analysis, [voice], 20, 21)
            _place(mask, np.tile(np.repeat(trace, 4, axis=1), (1, 2)), 0, center-10)
    elif mode != 'none':
        _playfield(mask, recipe, 'full', analysis, rate)
        note = 'Waveform motion is approximate for this legacy layout.'
    phase = (int(analysis.seconds*60)//16 % 4) if recipe.cycle else 0
    colors = np.frombuffer(palette(layer.theme, recipe.cycle, recipe.brightness), dtype='u1')
    colors = colors[phase*256:(phase+1)*256]
    codes = colors[:HEIGHT].copy()
    if mode == 'playfield':
        codes[:] = colors[176]
        if title_lines(recipe):
            codes[:36] = colors[186]
    elif sprite:
        codes[72:172] = codes[72]
    if recipe.show_title and mode not in ('none', 'simple') and not title_issue(recipe):
        try:
            title = _title_pixels(title_bitmap(recipe.data(), compact=compact, wide=wide), 16 if wide else 32,
                                  20 if compact else 40)
            if mode == 'playfield':
                title = np.repeat(title[2:13], 3, axis=0)
                if field is not None:
                    title[:, 80*(1-field):80*(2-field)] = False
            elif wide:
                if sprite and field is not None:
                    rows = np.zeros((32, WIDTH), dtype=bool)
                    rows[::2] = title
                    if physical and rate == '2x':
                        # 2× draws complementary title rows in alternate fields.
                        for row in range(16):
                            if row == 7 or ((row & 1) ^ (row >= 8)) != field:
                                rows[row*2] = False
                    title = rows
                else:
                    title = np.repeat(title, 2, axis=0)
            _place(mask, title, 40 if compact else 0,
                   0 if mode == 'playfield' else 8 if sprite else 48 if wide else 0)
        except ValueError:
            # A narrow title may need editing before its cartridge can be built.
            pass
    return RGB[np.where(mask, (codes >> 1)[:, None], 0)], note
