"""Audio analysis and scanline compositor for the studio preview."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .module import read_mod, sequence
from .themes import STELLA_NTSC, palette

WIDTH, HEIGHT = 160, 192
DEMO = Path(__file__).resolve().parents[1] / 'examples' / 'Mod-Magic-Demo.mod'
RATE = 15700
RGB = np.array([[(color >> shift) & 255 for shift in (16, 8, 0)] for color in STELLA_NTSC], dtype='u1')


@lru_cache(maxsize=1)
def demo_channels():
    module = read_mod(DEMO)
    timeline = sequence(module, max_seconds=15)
    audio = np.zeros((4, round(timeline.duration * RATE)), dtype=np.float32)
    ends = [round(when * RATE) for when, _ in timeline.ticks] + [audio.shape[1]]
    phases = [0.] * 4
    previous = [None] * 4
    for tick, (_, voices) in enumerate(timeline.ticks):
        start, end = ends[tick:tick+2]
        for channel, voice in enumerate(voices):
            identity = (voice.sample, voice.trigger)
            if identity != previous[channel]:
                phases[channel] = voice.offset
                previous[channel] = identity
            if not voice.sample or end <= start:
                continue
            sample = module.samples[voice.sample - 1]
            if not len(sample.pcm):
                continue
            step = voice.frequency / RATE
            positions = (phases[channel] + np.arange(end - start) * step).astype(int)
            phases[channel] += (end - start) * step
            if sample.loop_end > sample.loop_start:
                positions = np.where(positions < sample.loop_end, positions, sample.loop_start +
                                     (positions - sample.loop_start) % (sample.loop_end - sample.loop_start))
            valid = positions < len(sample.pcm)
            audio[channel, start:end][valid] = sample.pcm[positions[valid]] * (voice.volume / 8192)
    audio.flags.writeable = False
    return audio


class Analysis:
    def __init__(self, audio, seconds):
        self.audio = audio
        self.seconds = seconds
        self.end = round(seconds * RATE)

    def window(self, channels, ms, delay=0):
        length = max(2, round(ms * RATE / 1000))
        end = self.end - round(delay * RATE)
        indices = np.arange(end - length, end) % self.audio.shape[1]
        if not channels:
            return np.zeros(length)
        return self.audio[np.ix_(channels, indices)].mean(axis=0)

    def spectrum(self, channels, ms, bins, delay=0):
        signal = self.window(channels, max(20, ms), delay)
        weights = np.hanning(len(signal))
        power = np.abs(np.fft.rfft(signal * weights)) / max(1, weights.sum() / 2)
        edges = np.geomspace(1, len(power), bins + 1).astype(int)
        bars = [power[lo:max(lo+1, hi)].max() for lo, hi in zip(edges[:-1], edges[1:])]
        return np.clip(np.log1p(40 * np.array(bars)) / 3.4, 0, 1)


def line(mask, x0, y0, x1, y1):
    steps = max(abs(x1 - x0), abs(y1 - y0)) + 1
    x = np.rint(np.linspace(x0, x1, steps)).astype(int)
    y = np.rint(np.linspace(y0, y1, steps)).astype(int)
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    mask[y[valid], x[valid]] = True


def polyline(mask, xs, ys, center=None):
    if center is not None:
        for i, x in enumerate(xs):
            lo, hi = sorted((center, ys[i]))
            mask[lo:hi+1, x] = True
    for i in range(1, len(xs)):
        line(mask, xs[i-1], ys[i-1], xs[i], ys[i])


def ellipse(mask, cx, cy, rx, ry, filled):
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    outer = ((xx-cx)/max(rx, 1))**2 + ((yy-cy)/max(ry, 1))**2 <= 1
    if not filled:
        inner = ((xx-cx)/max(rx-1.5, 1))**2 + ((yy-cy)/max(ry-1.5, 1))**2 < 1
        outer &= ~inner
    mask |= outer


def stamp(effect, level, filled, width=96, height=24):
    """Shared bitmap for the sprite ROM and the preview."""
    mask = np.zeros((height, width), dtype=bool)
    cx, cy = width // 2, height // 2
    if effect == 'circle':
        ry = 1 + round((cy-2)*level)
        ellipse(mask, cx, cy, ry * 1.5, ry, filled)
        for direction in range(8):
            angle = direction * math.tau / 8
            x = cx + round((ry+2)*1.6 * math.cos(angle))
            y = cy + round((ry+2) * math.sin(angle))
            if level > .2 and 0 <= y < height and 0 <= x < width:
                mask[y, x] = True
    elif effect == 'lightning':
        if level:
            span = round((width-8)*level)
            xs = np.linspace(cx-span//2, cx+span//2, 7).astype(int)
            ys = np.clip(cy + (np.array([0, -9, 5, -6, 7, -4, 0]) * level * height / 24).astype(int), 0, height-1)
            polyline(mask, xs, ys)
            if level > .4:
                line(mask, xs[3], ys[3], xs[4], max(0, ys[3]-height//5))
    elif effect == 'vu':
        for segment in range(round(level*12)):
            left, right = segment*width//12, (segment+1)*width//12
            mask[cy-height//5:cy+height//5+1, left:max(left+1, right-2)] = True
    return mask


def draw_effect(layer, analysis, channels, width, height):
    mask = np.zeros((height, width), dtype=bool)
    signal = analysis.window(channels, layer.window_ms)
    level = min(1., float(np.max(np.abs(signal))) * 1.5)
    time = analysis.seconds
    center, middle = width//2, height//2
    effect = layer.effect
    if effect in ('scope', 'background'):
        points = min(width, layer.points)
        xs = np.rint(np.linspace(0, width-1, points)).astype(int)
        values = np.interp(np.linspace(0, len(signal)-1, points), np.arange(len(signal)), signal)
        ys = np.clip(middle - np.rint(values * height * .8).astype(int), 0, height-1)
        polyline(mask, xs, ys, middle if layer.filled else None)
    elif effect in ('circle', 'lightning', 'vu'):
        mask = stamp(effect, level, layer.filled, width, height)
    elif effect == 'spectrum':
        bars = min(24, width, layer.points)
        for index, value in enumerate(analysis.spectrum(channels, layer.window_ms, bars)):
            left, right = index * width//bars, (index+1) * width//bars
            mask[height-round(value*height):, left:max(left+1, right-1)] = True
    elif effect == 'spectrogram':
        columns, bins = min(40, width), min(24, height)
        for index in range(columns):
            spectrum = analysis.spectrum(channels, layer.window_ms, bins, (columns-index-1)/20)
            for band, value in enumerate(spectrum):
                if value > .21:
                    top, bottom = (bins-band-1)*height//bins, (bins-band)*height//bins
                    left, right = index*width//columns, (index+1)*width//columns
                    yy, xx = np.ogrid[top:bottom, left:right]
                    mask[top:bottom, left:right] = ((xx+2*yy)%7) < round(value*7)
    elif effect == 'flower':
        values = np.interp(np.linspace(0, len(signal)-1, 65), np.arange(len(signal)), signal)
        angle = np.linspace(0, math.tau, len(values))
        radius = np.clip(.52 + values*.65, .15, .94)
        polyline(mask, (center + np.cos(angle)*radius*(center-1)).astype(int),
                 (middle + np.sin(angle)*radius*(middle-1)).astype(int))
    elif effect in ('ripples', 'tunnel'):
        for index in range(5):
            strength = np.max(np.abs(analysis.window(channels, 20, index*.07)))
            radius = (index + 1 + time*2 % 1) / 6
            rx = (center-1)*radius
            ry = (middle-1)*radius
            if strength < .015:
                continue
            if effect == 'ripples':
                ellipse(mask, center, middle, rx, ry, False)
            else:
                left, right = int(center-rx), int(center+rx)
                top, bottom = int(middle-ry), int(middle+ry)
                mask[[top, bottom], left:right+1] = True
                mask[top:bottom+1, [left, right]] = True
    elif effect in ('fountain', 'stars', 'peaks'):
        for index in range(32 if effect != 'peaks' else 18):
            life = (time * 1.7 + index*.137) % 1
            strength = min(1., np.max(np.abs(analysis.window(channels, 18, life*.36)))*2)
            if strength < .03:
                continue
            direction = math.sin(index * 2.399)
            if effect == 'fountain':
                x = center + direction*center*life
                y = height-1 - (height-1)*strength*4*life*(1-life)
            elif effect == 'stars':
                x = center + direction*center*life
                y = middle + math.cos(index*2.399)*middle*life
            else:
                x = index * (width-1)/17
                y = height-1 - (height-1)*strength*abs(math.sin(time*6-index*.29))
            mask[int(y), int(x)] = True
    return mask


def compose(layers, analysis, cycle, brightness, top):
    pixels = np.zeros((HEIGHT, WIDTH), dtype=bool)
    colors = np.zeros(HEIGHT, dtype='u1')
    conflicts = np.zeros(HEIGHT, dtype=bool)
    phase = (int(analysis.seconds * 60) // 16 % 4) if cycle else 0
    for layer in layers:
        active = [i for i in range(4) if str(i+1) in layer.channels]
        if not active:
            continue
        layer_mask = np.zeros_like(pixels)
        if layer.layout == 'Mixed':
            cells = [(0, top, WIDTH, HEIGHT-top, active)]
        elif layer.layout == 'Small':
            cells = [(i%2*80, top+i//2*((HEIGHT-top)//2), 80, (HEIGHT-top)//2, [i]) for i in active]
        else:
            cells = [(0, top+i*((HEIGHT-top)//4), WIDTH, (HEIGHT-top)//4, [i]) for i in active]
        for x, y, w, h, channels in cells:
            width, height = max(2, w*layer.size//100-4), max(2, h*layer.size//100-4)
            x += (w-width)//2 + layer.x
            y += (h-height)//2 + layer.y
            bitmap = draw_effect(layer, analysis, channels, width, height)
            x0, y0, x1, y1 = max(0, x), max(top, y), min(WIDTH, x+width), min(HEIGHT, y+height)
            if x0 < x1 and y0 < y1:
                layer_mask[y0:y1, x0:x1] |= bitmap[y0-y:y1-y, x0-x:x1-x]
        used = layer_mask.any(axis=1)
        requested = np.frombuffer(palette(layer.theme, cycle, brightness), dtype='u1')[phase*256:phase*256+HEIGHT] >> 1
        conflicts |= used & pixels.any(axis=1) & (colors != requested)
        colors[used] = requested[used]
        pixels |= layer_mask
    return RGB[np.where(pixels, colors[:, None], 0)], int(conflicts.sum())
