"""Train and encode a shared Trace24 bank for ordinary converter projects."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from . import trace_codec as codec
from .convert import SampleSettings, prepare
from .arm_player import TABLE
from .progress import report
from .trace_optimizer import Training, seed_pool
from .trace_seed import WavePool, cluster_runs, preferred_offsets

BEAM = 16


@lru_cache(maxsize=4)
def train_book(source_bank):
    samples = []
    for source in source_bank:
        pcm = np.frombuffer(source, dtype=np.int8)
        if len(pcm):
            samples.append((pcm, np.ones(len(pcm)), 1.))
    if not samples:
        return codec.make_book(bytes(codec.POOL_SIZE), codec.DEFAULT_SKIPS, codec.TRANSFORMS)
    data = Training.from_samples(samples)
    rng = np.random.default_rng(0)
    seed = seed_pool(data, rng)
    routed = WavePool()
    routed.place(cluster_runs(data, 64, rng, iterations=2), 0, codec.POOL_SIZE)
    # Score competing starts and least-squares refits on the same source runs.
    candidates = [(seed, codec.DEFAULT_SKIPS), (routed.waveform, preferred_offsets(routed.joins))]
    indices = np.linspace(0, len(data.target)-1, min(512, len(data.target)), dtype=int)
    target, weights = data.target[indices], data.weights[indices]
    source = target.astype(np.int8).tobytes()
    best = float('inf')
    for pool, skips in candidates:
        for iteration in range(3):
            book = codec.make_book(pool.astype(np.int8).tobytes(), skips, codec.TRANSFORMS)
            raw = np.frombuffer(encode(book, source, codec.TRANSFORM_FORMAT), np.uint8).reshape(-1, 3)
            codes = raw.astype(np.int32) @ [1, 256, 65536]
            decoded = codec.decode_blocks(pool, skips, codes, codec.TRANSFORMS)
            loss = float(np.sum(weights * (target - decoded)**2))
            if loss < best:
                best, winner = loss, book
            if iteration == 2:
                break
            pool = refit(pool, skips, codes, target, weights)
    return winner


def refit(pool, skips, codes, target, weights):
    """Adapt shared source bytes to every selected transform that uses them."""
    addresses = codec.addresses(codes, skips)
    modes = codes >> 20
    gains = np.repeat(np.asarray(codec.TRANSFORMS)[modes], codec.RUN, axis=1) / 16.
    target, weights = target.copy(), weights.copy()
    reverse = modes == codec.REVERSE_MODE
    target[reverse] = target[reverse, ::-1]
    weights[reverse] = weights[reverse, ::-1]
    floor_bias = (gains != 1) * .5
    affected = addresses.ravel()
    count = np.bincount(affected, (weights * gains**2).ravel(), minlength=codec.POOL_SIZE)
    total = np.bincount(affected, (weights * gains * (target+floor_bias)).ravel(),
                        minlength=codec.POOL_SIZE)
    updated = np.divide(total, count, out=np.asarray(pool, dtype=float).copy(), where=count != 0)
    return np.clip(np.rint(updated), -128, 127).astype(np.int16)


def song_book(mod, timeline, progress=None):
    used = {voice.sample for _, voices in timeline.ticks for voice in voices if voice.sample}
    report(progress, None, 'Preparing the shared Trace24 book')
    return train_book(tuple(prepare(sample, SampleSettings(bits=8), reference=True).packed
                            for sid, sample in enumerate(mod.samples, 1) if sid in used))


@lru_cache(maxsize=160)
def encode(book, source, format_id):
    """Screen every start for each mode, then keep 16 paths per join and mode."""
    length = len(source)
    target = np.pad(np.frombuffer(source, dtype=np.int8), (0, -length % codec.BLOCK))
    target = target.reshape(-1, 4, codec.RUN).astype(np.float32)
    pool = np.frombuffer(book, dtype=np.int8, count=codec.POOL_SIZE).astype(np.int16)
    skips = np.frombuffer(book, dtype='<u2', offset=codec.POOL_SIZE, count=24).reshape(3, 8)
    gains = (np.broadcast_to(np.arange(1, 17, dtype=np.int8)[:, None], (16, 4))
             if format_id == codec.FORMAT else
             np.frombuffer(book, dtype=np.int8, offset=codec.HEADER).reshape(16, 4))
    starts = np.arange(codec.POOL_SIZE)
    points = (starts[:, None] + np.arange(codec.RUN)) & codec.POOL_MASK
    scaled = {int(g): ((pool[points] * np.int16(g)) >> 4).astype(np.float32)
              for g in np.unique(gains)}
    extended = format_id == codec.EXTENDED_FORMAT
    half_stride = extended or format_id == codec.HALF_STRIDE_FORMAT
    reverse = () if format_id == codec.FORMAT else codec.reverse_modes(extended)
    strided = {}
    if half_stride:
        points = (starts[:, None] + np.arange(codec.RUN) // 2) & codec.POOL_MASK
        wave = codec.pool_points(pool, points, codec.HALF_MODE, True)
        strided[codec.HALF_MODE] = tuple(((wave * int(g)) >> 4).astype(np.float32)
                                         for g in gains[codec.HALF_MODE])
    if extended:
        points = (starts[:, None] + 2 * np.arange(codec.RUN)) & codec.POOL_MASK
        strided[codec.DOUBLE_MODE] = tuple(((pool[points] * int(g)) >> 4).astype(np.float32)
                                           for g in gains[codec.DOUBLE_MODE])
    best = np.full(len(target), np.inf)
    selectors = np.zeros(len(target), np.int32)
    rows = np.arange(len(target))[:, None]
    for mode, mode_gains in enumerate(gains):
        runs = target[:, ::-1, ::-1] if mode in reverse else target
        basis = strided.get(mode)
        if basis is None:
            basis = tuple(scaled[gain] for gain in mode_gains)
        first = basis[0]
        energy = np.sum(first * first, axis=1)
        cost = energy - 2 * (runs[:, 0] @ first.T)
        path = np.argpartition(cost, BEAM - 1, axis=1)[:, :BEAM]
        cost = cost[rows, path] + np.sum(runs[:, 0]**2, axis=1)[:, None]
        position = path
        for join in range(3):
            next_pos = (position[:, :, None] + codec.RUN + skips[join]) & codec.POOL_MASK
            waves = basis[join + 1][next_pos]
            delta = waves - runs[:, join + 1, None, None, :]
            next_cost = np.sum(delta * delta, axis=-1) + cost[:, :, None]
            next_cost = next_cost.reshape(len(target), -1)
            keep = np.argpartition(next_cost, BEAM - 1, axis=1)[:, :BEAM]
            position = next_pos.reshape(len(target), -1)[rows, keep]
            path = path[rows, keep // 8] | ((keep % 8) << (11 + 3 * join))
            cost = next_cost[rows, keep]
        pick = cost.argmin(axis=1)
        score = cost[rows[:, 0], pick]
        better = score < best
        selectors[better] = path[rows[:, 0], pick][better] | (mode << 20)
        best[better] = score[better]
    return codec.pack_codes(selectors)


@lru_cache(maxsize=4)
def load_training(rom_path, rom_stamp, report_stamp):
    path = Path(rom_path)
    rom = path.read_bytes()
    manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if len(rom) != 32768 or hashlib.sha256(rom).hexdigest() != manifest['rom_sha256']:
        raise ValueError('The Trace24 ROM and its build report do not match.')
    formats = dict(zip(('global-trace192', 'global-trace192-transforms',
                        'global-trace192-extended', 'global-trace192-half-stride'),
                       codec.TRACE_FORMATS, strict=True))
    streams = {}
    books = set()
    for entry in manifest['sample_analysis']:
        format_id = formats.get(entry['codec'])
        trace_info = entry.get('trace', {})
        section = entry['codec'] == 'section-trace' or 'section_points' in trace_info
        if format_id is None and not section:
            continue
        sid = entry['sample']
        if not 1 <= sid <= 31:
            raise ValueError('The Trace24 ROM has an invalid instrument number.')
        start, end, loop, address = struct.unpack_from('<4I', rom, TABLE + sid * 16)
        address &= (1 << 30) - 1
        if section:
            if not 0xc00 <= address <= len(rom) - 32:
                raise ValueError('The section Trace ROM has an invalid descriptor.')
            address, fixed = struct.unpack_from('<2I', rom, address)
            if not 0xc00 <= address <= len(rom) - codec.TRANSFORM_HEADER:
                raise ValueError('The section Trace ROM has an invalid shared bank.')
            books.add((codec.TRANSFORM_FORMAT, rom[address:address + codec.TRANSFORM_HEADER]))
            if (fixed & 0xffff) != codec.BLOCK:
                continue
            format_id = codec.TRANSFORM_FORMAT
        header = codec.HEADER if format_id == codec.FORMAT else codec.TRANSFORM_HEADER
        count = 3 * ((entry['stored_points'] + codec.BLOCK - 1) // codec.BLOCK)
        if (end != entry['stored_points'] << 16 or
                not 0 <= loop <= end or not 0xc00 <= start <= len(rom) - count or
                not 0xc00 <= address <= len(rom) - header):
            raise ValueError('The Trace24 ROM has invalid sample metadata.')
        books.add((format_id, rom[address:address+header]))
        streams[sid] = (manifest['samples'][sid-1], entry['stored_points'], rom[start:start+count])
    if len(books) != 1:
        raise ValueError('Choose a training ROM that contains one shared Trace24 book.')
    format_id, book = books.pop()
    return manifest['source_sha256'], format_id, book, streams, manifest['settings'].get('filter', True)


def training_for_song(mod, path):
    path = Path(path)
    expected, format_id, book, streams, filtered = load_training(
        path, path.stat().st_mtime_ns, path.with_suffix('.json').stat().st_mtime_ns)
    if hashlib.sha256(mod.path.read_bytes()).hexdigest() != expected:
        raise ValueError('The Trace24 training ROM belongs to a different MOD.')
    return format_id, book, streams, filtered


def selector_prefix(saved, option, points, source_filter, current_filter):
    if saved and (option.divide==1 or source_filter==current_filter) and points<=saved[1] and all(
            getattr(option,field)==saved[0].get(field,getattr(SampleSettings(),field))
            for field in ('divide','gain','normalize','preserve_loop')):
        count = 3 * ((points + codec.BLOCK - 1) // codec.BLOCK)
        return saved[2][:count]
    return None


def prepare_trace(mod, timeline, settings, index, option, progress=None):
    pcm = prepare(mod.samples[index], replace(option, codec='pcm', bits=8), settings.filter)
    if option.mute or not len(mod.samples[index].pcm) or (
            not option.force_codec and len(pcm.pcm) <= (len(pcm.pcm) + codec.BLOCK - 1) // codec.BLOCK * 3):
        return pcm
    format_id = codec.TRANSFORM_FORMAT
    saved = None
    if settings.trace_source:
        format_id, book, streams, filtered = training_for_song(mod, settings.trace_source)
        saved = streams.get(index+1)
    else:
        book = song_book(mod, timeline, progress)
    selectors = selector_prefix(saved,option,len(pcm.pcm),filtered,settings.filter) if saved else None
    if selectors is None:
        report(progress, None, f'Encoding instrument {index + 1} with Trace24')
        selectors = encode(book, pcm.packed, format_id)
    packed = book + selectors
    return replace(pcm, packed=packed, bits=format_id,
                   pcm=codec.decode(packed, len(pcm.pcm), transformed=format_id != codec.FORMAT,
                                    extended=format_id == codec.EXTENDED_FORMAT,
                                    half_stride=format_id == codec.HALF_STRIDE_FORMAT))
