"""Serialize a four-voice tracker master into LPC flash tables and an Encore bank."""
from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import struct
from types import SimpleNamespace
import zlib

import numpy as np

from ..audio import uses_current_clock
from ..mixer_fast import wide_title_bitmap
from ..playback_analysis import indices
from ..progress import report
from ..themes import palette
from ..z_refine_cues import _voice_runs
from .stage_screen import make_stage_page


BANK_SIZE = 512 * 1024
PLAYER_IMAGE_BYTES = 32 * 1024
PAGE = 512
BANK_HEADER_BYTES = 4096
SCORE_HISTORY = 32


class EncoreCapacityError(ValueError):
    """A well-formed tracker bank exceeds the physical cartridge layout."""


def external_packet_bytes(sample):
    n=len(sample.pcm)
    if n==1 and sample.pcm[0]==0:
        return 0
    used=(n+15)//16 if sample.bits==16 else (n+1)//2 if sample.bits==4 else n
    return (used+PAGE-1)//PAGE*PAGE


def bank_filename(name):
    name = name.upper()
    if not re.fullmatch(r'[A-Z0-9_]{1,8}\.BIN', name):
        raise ValueError('Choose a bank name of one through eight letters, digits or underscores followed by .BIN.')
    return name


def _array(name, data, signed=False):
    values = list(data) or [0]
    lines = [', '.join(map(str, values[i:i + 24])) for i in range(0, len(values), 24)]
    return f'static const {"int8_t" if signed else "uint8_t"} {name}[] = {{\n    ' + ',\n    '.join(lines) + '\n};\n'


def _rows(items):
    return ',\n    '.join('{' + ', '.join(map(str, row)) + '}' for row in items)


def scope_colors(settings):
    colors = palette(settings.get('theme', 'Rainbow'), settings.get('cycle', True),
                     settings.get('brightness', 0))
    # The 96-point kernel consumes sixteen colors for its title, followed by
    # one color for the entire trace. Its palette pages start at raster 192.
    return [[colors[phase * 256 + 192 - row] for row in range(17)] for phase in range(4)]


def _write_scope_assets(out, settings):
    """Keep the classic title, title gradient, and trace hue in the internal ROM."""
    phases = scope_colors(settings)
    recipe_data = settings.get('visualization')
    extra = ''
    if recipe_data:
        from ..visual_assets import sprite_frames, title_bitmap
        from ..visual_recipe import Recipe, scope_lines
        recipe = Recipe.read(recipe_data)
        title = title_bitmap(recipe_data, wide=True)
        if recipe.mode == 'playfield':
            extra = _full_playfield_assets(recipe)
        elif recipe.mode == 'zones':
            extra = _write_zone_assets(recipe)
        elif recipe.mode == 'custom':
            layer = recipe.layers[0]
            points = 20 if recipe.continuous else 96
            offsets = [round(point * scope_lines(layer) / (points-1)) for point in range(points)]
            extra = '#define STUDIO_CONTINUOUS 1\n' if recipe.continuous else ''
            extra += '#define STUDIO_SCOPE_WINDOW 1\n'
            extra += _array('studio_scope_steps', [b-a for a,b in zip(offsets, offsets[1:])] + [0])
            if layer.effect == 'scope':
                extra += f'#define STUDIO_SCOPE_FILL {int(layer.filled)}\n'
                extra += f'#define STUDIO_SCOPE_CENTER {12+round(layer.y*24/192)}\n'
            else:
                extra += '#define STUDIO_SPRITE_EFFECT 1\n' + _array(
                    'studio_sprite_frames', sprite_frames(recipe.layers, recipe.continuous))
    else:
        title = wide_title_bitmap()
    section = '__attribute__((section(".encore_tables")))'
    gain = settings.get('scope_gain', 4)
    if gain not in (1, 2, 4, 8):
        raise ValueError('Scope gain must be 1, 2, 4 or 8.')
    text = ('#ifndef ENCORE_SCOPE_ASSETS_H\n#define ENCORE_SCOPE_ASSETS_H\n#include <stdint.h>\n'
            f'#define ENCORE_SCOPE_GAIN {gain}\n'
            f'static const uint8_t encore_title[{len(title)}] {section} = {{\n    '
            + ',\n    '.join(', '.join(map(str, title[i:i+16])) for i in range(0, len(title), 16))
            + '\n};\n' + f'static const uint8_t encore_colors[4][17] {section} = {{\n    '
            + _rows(phases) + '\n};\n' + extra + '#endif\n')
    (out / 'scope_assets.h').write_text(text, encoding='ascii')


def _write_classic_assets(out, settings, tracker=None):
    from ..visual_recipe import Recipe, classic_recipe
    from . import classic
    from .classic import COLUMNS, ROWS, column_bit, schedule
    recipe = classic_recipe(Recipe.read(settings.get('visualization')), settings.get('theme'))
    design = recipe.design
    from ..low_scenes import SCENES
    if recipe.mode in SCENES:
        from ..themes import THEMES
        scene=list(SCENES).index(recipe.mode)
        theme=list(THEMES).index(recipe.layers[0].theme if recipe.layers else 'Rainbow')
        from ..low_scenes import FINE
        from ..fine_scope import kind
        fine=(f'#define FINE_MODE {kind(recipe.mode)}\n' if recipe.mode in FINE else '')
        from .. import review_playfield as review
        if recipe.mode in review.MODES:
            fine=review.header(recipe.mode,list(THEMES)[theme])
        (out/'scope_assets.h').write_text(f'#define ENCORE_CLASSIC 1\n#define CLASSIC_BACKGROUND 0\n#define CLASSIC_TRACE 14\n#define LOWER_SCENE {scene}\n#define LOWER_THEME {theme}\n'+fine,encoding='ascii')
        return
    if design.scene:
        from .gallery import assets
        (out / "scope_assets.h").write_text(assets(design,recipe.classic_palette),encoding="ascii")
        return
    background, trace = classic.ink(recipe)
    bits = ', '.join(hex(column_bit(x)) for x in range(COLUMNS))
    straight_bar = design.bands()==[('Beat bar',0,ROWS)]
    effects=[e for e,_,_ in design.bands()]
    analyzers=set(effects).intersection(classic.ANALYZERS)
    slots = ', '.join(map(str, schedule(straight_bar=straight_bar,design=design)))
    text = (f'#define ENCORE_CLASSIC 1\n#define CLASSIC_ROWS {ROWS}\n'
            f'#define CLASSIC_COLUMNS {COLUMNS}\n#define CLASSIC_STRIDE {design.stride}\n'
            f'#define CLASSIC_BACKGROUND {background}\n#define CLASSIC_TRACE {trace}\n'
            f'static const uint32_t classic_bits[] __attribute__((section(".encore_tables"))) = {{{bits}}};\n'
            f'static const uint8_t classic_slots[] __attribute__((section(".encore_tables"))) = {{{slots}}};\n')
    if straight_bar:
        inks=classic.bar_palette(recipe.classic_palette)
        text += '#define CLASSIC_STRAIGHT_BAR 1\n'
        # Keep the fixed and rotating versions cycle-identical for A/B playback.
        if not design.rotate:
            inks=(inks[0],)*len(inks)
        text += (f'#define CLASSIC_CYCLE {len(inks)}\n'
                 'static const volatile uint8_t classic_inks[] __attribute__((section(".rodata.classic_inks"))) = {'
                 + ', '.join(map(str,inks)) + '};\n')
    elif analyzers:
        inks=classic.analyzer_colors(recipe.classic_palette)
        text+=f'#define CLASSIC_CYCLE {len(inks)}\n#define CLASSIC_ROW_INKS {int(design.rotate)}\n'
        text+=_array('classic_inks',list(inks)*2)
        text+=_array('classic_row_color',[((start+height-1-y)*len(inks)//height) for _,start,height in design.bands() for y in range(start,start+height)])
    elif design.rotate:
        from ..themes import THEMES
        length = len(THEMES.get(recipe.classic_palette, (0,1,2,3)))
        text += f'#define CLASSIC_CYCLE {length}\n'
        text += _array('classic_inks',[classic.ink(recipe,i*design.ink_fields)[1] for i in range(length)])
    if design.bands() != classic.Design().bands():
        text += '#define CLASSIC_BANDS 1\n'
        if analyzers or 'Filled scope' in effects or 'VU meter' in effects:
            text += '#define CLASSIC_ALIGNED_ROWS 1\n'
            text += f'#define CLASSIC_HOLD_FIELDS {design.hold_fields}\n'
        for i,(effect,start,height) in enumerate(design.bands()):
            prefix=f'BAND{i}'
            text += f'#define {prefix}_START {start}\n#define {prefix}_HEIGHT {height}\n'
            if effect.endswith('scope'):
                if effect=='Filled scope':
                    # Store only the moving edge. The edge at zero is fixed for each sign.
                    spans=[classic.filled_span(level,start,height) for level in range(31)]
                    table=[a if level>16 else b for level,(a,b) in enumerate(spans)]
                else:
                    table=[classic.ordinate(level,start,height) for level in range(31)]
                text += _array(f'band{i}_y',table)
                text += f'#define {prefix}_SCOPE {classic.EFFECTS.index(effect)+1}\n'
            elif effect=='Beat bar':
                text += f'#define {prefix}_BEAT 1\n'
                text += _array(f'band{i}_beat',[classic.beat_row(p,start,height) for p in range(17)])
            elif effect=='VU meter':
                text += f'#define {prefix}_VU 1\n'
        if analyzers:
            from .visual_cues import compile_cues, PERIOD
            cues=compile_cues(tracker,analyzers)
            text += (f'#define CLASSIC_CUE_COUNT {(tracker.frames+PERIOD-1)//PERIOD}u\n'
                     f'#define CLASSIC_CUE_SAMPLES {PERIOD*524}u\n'
                     f'#define CLASSIC_LAST_SAMPLES {((tracker.frames-1)%PERIOD+1)*524}u\n')
            masks=[sum(column_bit(x) for x in range(i*5,i*5+4)) for i in range(4)]
            text += 'static const uint32_t cue_masks[] = {'+', '.join(map(hex,masks))+'};\n'
            for kind in sorted(analyzers):
                name='classic_cues_'+str(classic.ANALYZERS.index(kind))
                values=cues[kind]
                text += 'static const uint16_t '+name+'[] = {\n'+',\n'.join(
                    ','.join(map(str,values[i:i+24])) for i in range(0,len(values),24))+'};\n'
                for i,band in enumerate(effects):
                    if band==kind:
                        text += f'#define BAND{i}_CUES {name}\n'
        if 'Beat bar' in effects or 'VU meter' in effects:
            text += '#define CLASSIC_PEAK 1\n'
        if 'VU meter' in effects:
            text+='#define CLASSIC_CENTER_VU 1\n'
            masks=[sum(column_bit(x) for x in range(COLUMNS-classic.meter_columns(p),COLUMNS)) for p in range(17)]
            text += 'static const uint32_t vu_masks[] = {'+', '.join(map(hex,masks))+'};\n'
    (out / 'scope_assets.h').write_text(text, encoding='ascii')


def _write_zone_assets(recipe):
    from ..visual_assets import zone_sprite_frames
    from ..visual_recipe import STAMP_EFFECTS, scope_lines, zone_slots

    slots = zone_slots(recipe)
    live = [(bounds, zone) for bounds, zone in slots if zone.enabled and zone.effect == 'scope']
    if len(live) > 1:
        raise ValueError('Only one zone can use the live waveform.')
    stamps = any(zone.enabled and zone.effect in STAMP_EFFECTS for _, zone in slots)
    playfield = recipe.zone_renderer == 'playfield'
    text = '#define STUDIO_PLAYFIELD_ZONES 1\n' if playfield else ''
    if not live and not stamps:
        return text + '#define STUDIO_EMPTY_BAND 1\n'
    points = 20 if playfield else live[0][0][3] if live else 96
    offsets = [round(point*scope_lines(recipe.layers[0])/(points-1)) for point in range(points)]
    text += '#define STUDIO_ZONED 1\n#define STUDIO_SCOPE_WINDOW 1\n'
    text += _array('studio_scope_steps', [b-a for a,b in zip(offsets, offsets[1:])] + [0])
    if live:
        (_, x, y, width, height), zone = live[0]
        if playfield:
            width = 20
        text += (f'#define STUDIO_SCOPE_COLUMNS {width}\n#define STUDIO_SCOPE_X {x}\n'
                 f'#define STUDIO_SCOPE_FIRST_ROW {y}\n#define STUDIO_SCOPE_LAST_ROW {y+height-1}\n'
                 f'#define STUDIO_SCOPE_CENTER {y+height//2}\n#define STUDIO_SCOPE_FILL {int(zone.filled)}\n')
    if stamps:
        text += '#define STUDIO_ZONE_STAMPS 1\n' if live else '#define STUDIO_SPRITE_EFFECT 1\n'
        text += _array('studio_sprite_frames', zone_sprite_frames(recipe))
    return text


def _full_playfield_assets(recipe):
    import math
    from ..visual_assets import title_lines
    from ..visual_recipe import PLAYFIELD_EFFECTS,playfield_slots,scope_lines

    rows = [(0,0,1,0)]*48
    scopes = []
    enabled = {zone.effect for zone in recipe.zones if zone.enabled}
    for (_, _, top, _, height), zone in zip(playfield_slots(recipe),recipe.zones):
        if zone.enabled:
            effect = PLAYFIELD_EFFECTS.index(zone.effect)+1
            for offset in range(height):
                rows[top+offset] = (effect,offset,height,int(zone.filled))
            if zone.effect == 'scope':
                scopes.append((top,height,4,0,20,int(zone.filled)))
            elif zone.effect == 'grid':
                middle = height//2
                scopes.extend((top+(middle if voice>=2 else 0),height-middle if voice>=2 else middle,
                               voice,11*(voice%2),9,int(zone.filled)) for voice in range(4))
            elif zone.effect == 'tracks':
                band = height//4
                scopes.extend((top+voice*band,height-3*band if voice==3 else band,
                               voice,0,20,int(zone.filled)) for voice in range(4))
    text = '#define STUDIO_FULL_PLAYFIELD 1\n'
    text += f'#define STUDIO_PF_TITLE {int(bool(title_lines(recipe)))}\n'
    for effect,label in (({'grid','tracks','vu'},'CHANNELS'),({'spectrum'},'SPECTRUM')):
        if effect & enabled:
            text += f'#define STUDIO_PF_{label} 1\n'
    if not enabled:
        text += '#define STUDIO_PF_EMPTY 1\n'
    text += 'static const uint8_t studio_pf_rows[48][4] = {\n'+_rows(rows)+'\n};\n'
    text += f'#define STUDIO_PF_SCOPES {len(scopes)}\n'
    if scopes:
        text += 'static const uint8_t studio_pf_scopes[][6] = {\n'+_rows(scopes)+'\n};\n'
    total = 2*scope_lines(recipe.layers[0])
    offsets = [round(i*total/19) for i in range(20)]
    text += 'static const uint16_t studio_pf_offsets[20] = {'+', '.join(map(str, offsets))+'};\n'
    if enabled & {'grid', 'tracks', 'vu'}:
        text += _array('studio_pf_channel_offsets', [offset//16 for offset in offsets])
    if 'spectrum' in enabled:
        text += _array('studio_pf_cos',[round(32*math.cos(math.tau*i/64)) for i in range(64)],signed=True)
    return text


def _pack_score(events, frames):
    records = list(events)
    if not records or records[0][0] > 0:
        records.insert(0, (0, {}))
    notes = {}
    spans = []
    for i, (start, changes) in enumerate(records):
        stop = records[i + 1][0] if i + 1 < len(records) else frames
        duration = int(stop - start)
        if start < 0 or duration <= 0 or stop > frames:
            raise ValueError('The score contains overlapping events or a duration outside the song.')
        mask = 0
        ids = []
        for channel, (sid, gain, trigger, step, phase) in sorted(changes.items()):
            if not (0 <= channel < 4 and 0 <= sid < 32 and 0 <= gain <= 255
                    and 0 <= step <= 0xffffffff and trigger in (0, 1)
                    and 0 <= phase <= 0xffffffff and phase % 65536 == 0):
                raise ValueError('A voice event exceeds the Encore player representation.')
            note = tuple(map(int, (step, phase >> 16, sid, gain, trigger)))
            ids.append(notes.setdefault(note, len(notes)))
            mask |= 1 << channel
        while duration:
            run = min(255, duration)
            spans.append((run, mask, ids))
            duration -= run
            mask, ids = 0, []
    width = 1 if len(notes) <= 256 else 2
    if len(notes) > 65536:
        raise EncoreCapacityError('The score exceeds the Encore note dictionary capacity.')
    data = bytearray()
    for run, mask, ids in spans:
        data.extend((run, mask))
        for note_id in ids:
            data.extend(note_id.to_bytes(width, 'little'))
    data.append(0)
    return list(notes), bytes(data), width


@lru_cache(maxsize=16)
def _channel_score(records, frames, clock_spec):
    """Reuse the verified tracker clock when it exactly represents these events."""
    from .. import event_codec

    events = [(frame, dict(changes)) for frame, changes in records]
    timeline = SimpleNamespace(ticks=(), duration=frames/60, filter_events=())
    settings = SimpleNamespace(start=0, end=0)
    numerator, denominator, units = clock_spec
    timing = None
    if 0 < denominator < numerator and (units*numerator + denominator//2)//denominator == frames:
        mapping = {frame: (frame*denominator + numerator//2)//numerator for frame, _ in events}
        if all((unit*numerator + denominator//2)//denominator == frame for frame, unit in mapping.items()):
            # Bound the exact calculation in the Thumb decoder for every channel wait.
            longest_wait = 0
            for channel in range(4):
                updates = [mapping[frame] for frame, changes in events if channel in changes] + [units]
                longest_wait = max(longest_wait, max((b-a for a, b in zip(updates, updates[1:])), default=0))
            longest_phase = longest_wait*numerator+denominator-1
            if longest_phase <= 0xffffffff and longest_phase//denominator <= 65535:
                timing = (numerator, denominator, units, mapping)
    return event_codec.encode(events, frames, timeline, settings, 0, window=SCORE_HISTORY, verified_clock=timing)


def score_payload(events, frames, codec_info=None, *, sequential=False):
    notes, raw, width = _pack_score(events, frames)
    if sequential == 'inline':
        # Common voice updates cost one byte. Less frequent updates carry all
        # their operands inline, keeping the resident dictionary bounded.
        spans = []
        counts = Counter()
        pos = 0
        while raw[pos]:
            duration, mask = raw[pos:pos+2]
            pos += 2
            ids = []
            for _ in range(mask.bit_count()):
                note = int.from_bytes(raw[pos:pos+width], 'little')
                pos += width
                ids.append(note)
            counts.update(ids)
            spans.append((duration, mask, ids))
        common = {note: i for i, (note, _) in enumerate(counts.most_common(255))}
        data = bytearray()
        for duration, mask, ids in spans:
            data.extend((duration, mask))
            for note in ids:
                data.append(common.get(note, 255))
                if note not in common:
                    step, offset, sid, gain, trigger = notes[note]
                    data.extend(struct.pack('<IHBB', step, offset, sid | (trigger << 7), gain))
        data.append(0)
        return [notes[i] for i in common], bytes(data), 1
    if sequential == 'grain':
        from .grain_stream import encode
        result=encode(events,frames)
        if result is None:
            raise EncoreCapacityError('More than 256 voice templates need literal grain offsets.')
        return result
    if sequential:
        return notes, raw, width
    if len(raw) + 12*len(notes) >= 8192 and all(note[3] <= 127 for note in notes):
        records = tuple((frame, tuple(sorted(changes.items()))) for frame, changes in events)
        codec_info = codec_info or {}
        clock_spec = tuple(codec_info.get(key, 0) for key in ('numerator', 'denominator', 'units'))
        packed = _channel_score(records, frames, clock_spec)
        if packed and len(packed) + 1024 < len(raw) + 12*len(notes):
            return [], packed, 0
    return notes, raw, width


def event_layout(events, width, sample_end, *, allow_header=True):
    """Place sequential commands in the bank and keep random-access tables in flash."""
    stream = events
    tables = b''
    tracks = []
    if not width:
        from ..event_codec import information
        descriptors = information(events, 0)['descriptors']
        commands, compact = bytearray(), bytearray()
        end = 0
        for root, length, records, _, waits, _ in descriptors:
            removed = end - len(compact)
            compact.extend(events[end:root])
            tracks.append((len(commands), records-removed, waits))
            commands.extend(events[root:root+length])
            end = root+length
        stream, tables = bytes(commands), bytes(compact)
    # Reserve the READY program, glyphs and vectors, including a final cache line.
    padded = (len(stream)+63)//64*64
    if allow_header and padded <= 0xffa-0x500 and stream.count(b'\x85\x3f') < 2:
        return 0x500, stream, tables, tracks, sample_end
    if sample_end+padded <= BANK_SIZE:
        return sample_end, stream, tables, tracks, sample_end+padded
    # Preserve previously fitting songs when the instrument bank is full.
    return None, b'', events, [], sample_end


def physical_scores(tracker, sample_end):
    """Rank exact score layouts for this instrument bank, honoring pinned trials."""
    clock=tracker.report.get('event_codec_info')
    choice=tracker.report.get('encore_sequential_score')
    notes,score,width=score_payload(tracker.events,tracker.frames,clock,sequential=choice)
    classic=(notes,score,width,choice if choice is not None else False)
    if choice is not None:
        return [classic]
    from .grain_stream import encode
    compact=encode(tracker.events,tracker.frames) if any(
        voice[2] and voice[4] for _,cs in tracker.events for voice in cs.values()) else None

    def rank(candidate):
        notes,data,width,_=candidate
        _,_,tables,_,_=event_layout(data,width,sample_end)
        resident=len(tables)+12*len(notes)
        return resident>0x6800, len(data)+12*len(notes)

    # Stable ordering keeps the established decoder on equal footprints.
    layouts = sorted([classic, (*compact,'grain')],key=rank) if compact else [classic]
    if width == 0 or (len(notes) > 255 and not compact):
        layouts.append((*score_payload(tracker.events,tracker.frames,sequential='inline'),'inline'))
    return layouts


def _song_event_defines(events, width, tracks):
    if width:
        return ''
    from ..event_codec import information

    info = information(events, 0)
    fields = ('pitch_address', 'pitch_bytes', 'mode_address', 'mode_bytes', 'wide', 'wide_ids',
              'packed20', 'packed24', 'pitch_bits', 'mode_bits', 'numerator', 'denominator')
    return (f'#define SCORE_HISTORY {SCORE_HISTORY}u\n'
            + ''.join(f'#define SCORE_{key.upper()} {int(info[key])}u\n' for key in fields)
            + 'static const uint32_t score_tracks[4][3] = {\n'
            + _rows(tracks or [(root, records, waits) for root, _, records, _, waits, _ in info['descriptors']])
            + '\n};\n')


def _sample_bank(prepared):
    bank = bytearray(BANK_SIZE)
    bank[:BANK_HEADER_BYTES] = make_stage_page()
    used = BANK_HEADER_BYTES
    descriptors, payloads, books = [], [], {}
    for sample in prepared:
        n, loop = len(sample.pcm), int(sample.loop_start)
        if not 0 <= loop <= n <= 65535 or n == 0:
            raise ValueError('An Encore instrument must have between 1 and 65,535 sample points and a valid loop.')
        fmt, data, book = sample.bits, bytes(sample.packed), 0
        if n == 1 and sample.pcm[0] == 0:
            descriptors.append((0, n, loop, 0, 0))
            payloads.append(b'')
            continue
        if fmt == 16:
            book = books.setdefault(data[:256], len(books))
            data = data[256:]
        elif fmt not in (4, 8):
            # Trace and native dictionaries are expanded once by the converter.
            # Reuse the exact decoded points and keep the event phase/divisor.
            fmt, data = 8, sample.pcm.astype(np.int8).tobytes()
        expected = (n + 15)//16 if fmt == 16 else (n + 1)//2 if fmt == 4 else n
        if len(data) != expected:
            raise ValueError('A tracker instrument has inconsistent packed length.')
        if used + len(data) > BANK_SIZE:
            raise EncoreCapacityError('The sector-aligned instrument packets exceed the 512 KiB Encore bank. '
                             'Fit the tracker master to a smaller budget and export it again.')
        descriptors.append((used, n, loop, fmt, book))
        payloads.append(data)
        bank[used:used + len(data)] = data
        used += external_packet_bytes(sample)
    payload = memoryview(bank)[PAGE:used]
    header = struct.pack('<8sII16s', b'NESBANK1', BANK_SIZE, zlib.crc32(payload),
                         hashlib.sha256(payload).digest()[:16])
    bank[:len(header)] = header
    if bank[:4096].count(b'\x85\x3f') >= 2:
        raise ValueError('Instrument header collides with the Encore BIOS mapper signature.')
    return bank, used, header, descriptors, payloads, b''.join(books)


def _hot_prefixes(tracker, descriptors, payloads, max_bytes, progress):
    """Spend spare internal flash on the most frequently accessed instrument prefixes."""
    if max_bytes < PAGE:
        return [(0, 0)] * len(payloads), bytearray()
    spans = Counter()
    end = tracker.frames * 262
    for voice in _voice_runs(tracker.events, tracker.prepared, 262, end):
        for i, run in enumerate(voice):
            if run.sid and run.gain:
                stop = voice[i + 1].start if i + 1 < len(voice) else end
                spans[run.sid, run.phase, run.step, stop - run.start] += 1
    bins = [np.zeros((len(data) + PAGE - 1)//PAGE, dtype=np.int64) for data in payloads]
    for i, ((sid, phase, step, count), repeats) in enumerate(spans.items()):
        if i % 128 == 0:
            report(progress, None, 'Counting instrument page accesses for the onboard cache')
        if not len(bins[sid]):
            continue
        points_per_page = PAGE * {4: 2, 8: 1, 16: 16}[descriptors[sid][3]]
        for start in range(0, count, 65536):
            ids, valid = indices(phase + step * start, step, min(count - start, 65536), tracker.prepared[sid])
            bins[sid] += repeats * np.bincount(ids[valid] // points_per_page, minlength=len(bins[sid]))
    pages = [0] * len(payloads)
    for _ in range(max_bytes // PAGE):
        best = max(((hist[n], sid) for sid, (hist, n) in enumerate(zip(bins, pages)) if n < len(hist)),
                   default=(0, 0))
        if best[0] == 0:
            break
        pages[best[1]] += 1
    hot = bytearray()
    offsets = []
    for data, n in zip(payloads, pages):
        part = data[:n * PAGE]
        offsets.append((len(hot), len(part)))
        hot.extend(part)
    return offsets, hot


def _split_packets(bank, descriptors, payloads, order):
    """Place identical 128-byte fragments once and interleave first-use neighbors."""
    first = BANK_HEADER_BYTES // 128
    chunks = {}
    for descriptor, data in zip(descriptors, payloads, strict=True):
        for offset in range(0, len(data), 128):
            chunks[(descriptor[0] + offset) // 128] = data[offset:offset+128].ljust(128, b'\0')
    mapping = [0] * (max(chunks, default=first) - first + 1)
    destinations = {}
    bank[BANK_HEADER_BYTES:] = bytes(BANK_SIZE - BANK_HEADER_BYTES)
    for address in dict.fromkeys((*order, *chunks)):
        data = chunks[address]
        if data not in destinations:
            tile = first + len(destinations)
            destinations[data] = tile
            bank[tile*128:(tile+1)*128] = data
        mapping[address-first] = destinations[data]
    used = (BANK_HEADER_BYTES + len(destinations)*128 + PAGE-1)//PAGE*PAGE
    return used, mapping


def pack_tracker(tracker, out, bank_name=None, *, hot_bytes=8192, progress=None, appearance=None,
                 allow_source_led_filter=False, calibration=False, embed_score=False, tile_order=None):
    out = Path(out)
    info = tracker.report
    settings = info.get('settings', {})
    if (len(tracker.prepared) != 32 or info.get('tracker_layout') != 'cdfjplus-four-voice-v1'
            or info.get('samples_per_frame') != 262 or not uses_current_clock(info)
            or (info.get('led_filter') and not allow_source_led_filter)
            or settings.get('output_dither') or not settings.get('dual_volume')):
        raise ValueError('Use a current-clock four-voice tracker master at one update per line, '
                         'with dual TIA volume, dither off and no switched LED filter.')
    if not 0 <= hot_bytes <= 32768:
        raise ValueError('The internal sample cache must be 0 through 32,768 bytes.')
    bank, used, head, samples, payloads, books = _sample_bank(tracker.prepared)
    if tile_order is not None:
        if hot_bytes:
            raise ValueError('Split sample packets require the sector-map player.')
        used, tile_map = _split_packets(bank, samples, payloads, tile_order)
        payload = memoryview(bank)[PAGE:used]
        head = struct.pack('<8sII16s', b'NESBANK1', BANK_SIZE, zlib.crc32(payload),
                           hashlib.sha256(payload).digest()[:16])
        bank[:32] = head
    notes, events, width, score_format = physical_scores(tracker,used)[0]
    sample_end = used
    for allow_header in (True, False):
        offset, stream, tables, tracks, used = event_layout(events, width, sample_end, allow_header=allow_header)
        if offset is None:
            break
        bank[offset:offset+len(stream)] = stream
        payload = memoryview(bank)[PAGE:used]
        candidate = struct.pack('<8sII16s', b'NESBANK1', BANK_SIZE, zlib.crc32(payload),
                                hashlib.sha256(payload).digest()[:16])
        if (candidate+bank[32:4096]).count(b'\x85\x3f') < 2:
            head = candidate
            bank[:32] = head
            break
        bank[offset:offset+len(stream)] = bytes(len(stream))
    else:
        offset, stream, tables, tracks, used = None, b'', events, [], sample_end
    bank_hash = hashlib.sha256(bank).hexdigest()
    if embed_score:
        # Keep the bank's content identity across placement candidates. The
        # embedded decoder uses the original offsets within the whole score.
        offset, stream, tables, tracks = None, b'', events, []
    name = bank_filename(bank_name) if bank_name else bank_hash[:8].upper() + '.BIN'
    hot_spans, hot = _hot_prefixes(tracker, samples, payloads, hot_bytes, progress)
    out.mkdir(exist_ok=True, parents=True)
    visual_settings = {**settings, **(appearance or {})}
    if calibration:
        _write_scope_assets(out,visual_settings)
    else:
        _write_classic_assets(out,visual_settings,tracker)
    (out / name).write_bytes(bank)
    fat_name = name[:-4].ljust(8) + 'BIN'
    song = f'''#ifndef MOD_MAGIC_SONG_H
#define MOD_MAGIC_SONG_H
#include <stdint.h>
#define SONG_FRAMES {tracker.frames}u
#define SONG_CUE_FRAME 0u
#define SONG_CUE_EVENT 0u
#define SONG_USED_BYTES {used}u
#define SONG_FILE_SIZE {BANK_SIZE}u
#define SONG_FAT_NAME "{fat_name}"
#define SONG_EVENT_BYTES {len(events)}u
#define SONG_NOTES {len(notes)}u
#define SONG_NOTE_ID_BYTES {width}
#define SONG_VQ_BOOKS {len(books)//256}
#define SONG_SPF 262u
typedef struct {{ uint32_t offset; uint16_t points, loop; uint8_t format, book; }} SongSample;
typedef struct {{ uint32_t step; uint16_t offset; uint8_t sid, gain, trigger; }} SongNote;
'''
    normalization = info.get('normalization')
    if normalization:
        song += (f"#define NORMALIZE_GAIN {normalization['multiplier']}\n"
                 f"#define NORMALIZE_BIAS ({normalization['bias']})\n"
                 f"#define NORMALIZE_SHIFT {normalization['shift']}\n")
    song += _array('song_header', head)
    if tile_order is not None:
        song += (f'#define SONG_FIRST_TILE {BANK_HEADER_BYTES//128}u\n'
                 + 'static const uint16_t song_tiles[] = {\n'
                 + ',\n'.join(', '.join(map(str, tile_map[i:i+24])) for i in range(0,len(tile_map),24))
                 + '\n};\n')
    song += 'static const SongSample song_samples[32] = {\n    ' + _rows(samples) + '\n};\n'
    if width:
        song += 'static const SongNote song_notes[] = {\n    ' + _rows(notes or [(0, 0, 0, 0, 0)]) + '\n};\n'
    if score_format=='grain':
        song += '#define SONG_GRAIN_OFFSETS 1\n'
    elif score_format=='inline':
        song += '#define SONG_INLINE_NOTES 1\n'
    if offset is not None:
        song += f'#define SONG_EVENT_BANK_OFFSET {offset}u\n'
    song += _song_event_defines(events, width, tracks)
    song += _array('song_events', tables) + _array('song_vq', np.frombuffer(books, np.int8), True) + '#endif\n'
    (out / 'song.h').write_text(song, encoding='ascii')
    hot_header = 'static const uint16_t hot_span[32][2] = {\n    ' + _rows(hot_spans) + '\n};\n'
    (out / 'hot.h').write_text(hot_header + _array('hot_data', hot), encoding='ascii')
    from ..low_scenes import SCENES
    visual=({**settings, **(appearance or {})}.get('visualization') or {})
    from ..low_scenes import FINE
    from .. import review_playfield as review
    return dict(normalization=normalization,review_raster=visual.get('mode') in review.MODES,lower_scene=visual.get('mode') in SCENES,fine_raster=visual.get('mode') in FINE,bank=name, bank_bytes=len(bank), bank_used_bytes=used, bank_sha256=bank_hash,
                custom_playfield=bool(({**settings, **(appearance or {})}.get('visualization') or {}).get('design')),
                sample_layout='playback-ordered 128-byte fragments' if tile_order is not None else 'linear',
                frames=tracker.frames, notes=len(notes), event_bytes=len(events), note_id_bytes=width,
                score_total_bytes=len(events)+12*len(notes), score_resident_bytes=len(tables)+12*len(notes),
                event_format=('grain-span' if score_format=='grain'
                              else 'inline-span' if score_format=='inline'
                              else 'encore-span' if width else 'channel-lz-v3'),
                event_storage='bank' if offset is not None else 'embedded', streamed_event_bytes=len(stream),
                source_led_filter=bool(info.get('led_filter')), led_filter=False,
                vq_books=len(books)//256, hot_bytes=len(hot), master_sha256=info['rom_sha256'])
