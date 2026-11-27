"""Rate-independent training and selector search for flexible Trace banks."""
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, replace
from functools import lru_cache
import struct
from threading import Lock

import numpy as np

from . import trace_parallel, trace_selector_native
from .flex_trace import FORMAT, Book, Geometry, bytes_for_codes, decode, decode_blocks, route_addresses, seed_skips
from .progress import WorkUnits, report


@dataclass(frozen=True)
class Depth:
    name: str
    rounds: int
    starts: int
    training_blocks: int
    paths: int  # zero searches every state by dynamic programming
    mix_trials: int


DEPTHS = (
    Depth('Quick', 1, 1, 96, 6, 0),
    Depth('Balanced', 3, 2, 192, 12, 4),
    Depth('Deep', 6, 2, 384, 32, 10),
    Depth('Exhaustive paths', 8, 3, 512, 0, 20),
)


def depth_for(index):
    if type(index) is not int or not 0 <= index < len(DEPTHS):
        raise ValueError('Select a Trace search depth from Quick through Exhaustive paths.')
    return DEPTHS[index]


def blocks_for(raw, geometry, limit=None):
    values = np.frombuffer(raw, np.int8)
    size = geometry.points
    pad = -len(values) % size
    target = np.pad(values, (0, pad)).reshape(-1, size)
    chosen = np.arange(len(target))
    if limit and len(chosen) > limit:
        # Cover the whole instrument, including the attack and final pattern.
        chosen = np.linspace(0, len(target)-1, limit, dtype=int)
    valid = chosen[:, None]*size + np.arange(size) < len(values)
    return target[chosen].astype(np.float32), valid.astype(np.float32)


def scores(target, weights, waves):
    """Squared distance with the constant target energy omitted."""
    return weights @ (waves*waves).T - 2*((weights*target) @ waves.T)


def _binary_scores(target, weights, waves):
    # In signed-byte screening the two products and each subtotal are exact
    # float32 integers. Most rows cover the full run and share its energy.
    costs = (target * weights) @ waves.T
    costs *= -2
    energy = np.einsum('ij,ij->i',waves,waves)
    full = weights.all(axis=1)
    if full.all():
        costs += energy
    else:
        costs[full] += energy
        costs[~full] += weights[~full] @ (waves*waves).T
    return costs


def assign(book, target, weights, paths, progress=None, *, eligible=None):
    """Find a selector per pattern. Zero paths minimizes error over all legal codes."""
    g = book.geometry
    mask, run = g.pool_size-1, g.run
    def checkpoint(completed):
        if progress is not None:
            text = f'Searching Trace selectors ({completed}/{len(target)} blocks, {g.pool_size:,}-byte pool)'
            progress(None, WorkUnits(text, completed, len(target), 'selector blocks'))
    checkpoint(0)
    pool = np.frombuffer(book.pool, np.int8).astype(np.int16)
    start = np.arange(1 << g.start_bits) << g.start_shift
    if eligible is not None and (eligible.shape != (g.pool_size,) or g.skip_count == 1):
        raise ValueError('Eligibility masking requires a pool-sized mask and a join table.')
    if paths == 0 and g.skip_count > 1:
        from . import trace_cuda
        selected = trace_cuda.assign_exact(book, target, weights, eligible, checkpoint)
        if selected is not None:
            return selected
    if g.skip_count==1:
        # One-byte layouts have a fixed route. Compare the complete pattern
        # at all legal starts so early runs cannot prune better matches.
        coords = route_addresses(g,book.skips,np.arange(len(start),dtype=np.uint32))
        base = pool[coords]
        costs = []
        for gains in g.gains:
            wave = ((base*np.repeat(gains,run))>>4).astype(np.float32)
            costs.append(scores(target,weights,wave))
        winner = np.concatenate(costs,axis=1).argmin(axis=1)
        checkpoint(len(target))
        return winner.astype(np.uint32)
    coords = (np.arange(g.pool_size)[:, None]+np.arange(run)) & mask
    legal = eligible[coords].all(axis=1) if eligible is not None else None
    if legal is not None:
        start = start[legal[start]]
        if not len(start):
            raise ValueError('No legal Trace starting run.')
    gains_used = {k for mode in g.gains for k in mode}
    base = pool[coords]
    wave = {k: ((base*k) >> 4).astype(np.float32) for k in gains_used}
    shifts = [np.asarray([(run+k) & mask for k in row], dtype=np.int32) for row in book.skips]
    transitions = [(np.arange(g.pool_size, dtype=np.int32)[:, None]+row) & mask for row in shifts]
    codes = np.empty(len(target), np.uint32)
    beam = min(paths, len(start))
    all_starts = len(start) == g.pool_size
    binary = (beam and max(map(abs,gains_used)) <= 16 and
              np.all((weights == 0) | (weights == 1)) and
              np.all((target >= -128) & (target <= 127) & (target == np.trunc(target))))
    integer_beam = binary and beam*g.skip_count < g.pool_size//3 and trace_selector_native.library() is not None
    wrapped = np.concatenate((pool,pool[:run-1]))
    int_wave = {k:(wrapped*k) >> 4 for k in gains_used} if integer_beam else {}
    beam_scores = _binary_scores if binary else scores

    def select_batch(left):
        x = target[left:left+32].reshape(-1, 4, run)
        w = weights[left:left+32].reshape(x.shape)
        rows = np.arange(len(x))
        best = np.full(len(x), np.inf, np.float32)
        result = np.zeros(len(x), np.uint32)
        for mode, gains in enumerate(g.gains):
            targets, ws = (x[:, ::-1, ::-1], w[:, ::-1, ::-1]) if mode==g.reverse_mode else (x,w)
            if beam:
                first_wave = wave[gains[0]] if all_starts else wave[gains[0]][start]
                cost = beam_scores(targets[:,0],ws[:,0],first_wave)
                path = np.argpartition(cost, beam-1, axis=1)[:, :beam]
                position = start[path]
                cost = cost[rows[:, None], path]
                path = position >> g.start_shift
                for join in range(3):
                    positions = transitions[join][position]
                    patterns = wave[gains[join+1]]
                    src, weight = targets[:,join+1], ws[:,join+1]
                    if beam*g.skip_count >= g.pool_size//3:
                        errors = beam_scores(src,weight,patterns)[rows[:,None,None],positions]
                    elif integer_beam:
                        errors = trace_selector_native.beam_errors(int_wave[gains[join+1]],src,weight,positions)
                    else:
                        # The target-energy constant must match scores().
                        v = patterns[positions]
                        errors = np.sum(v*(v-2*src[:,None,None,:])*weight[:,None,None,:],axis=-1)
                    if legal is not None:
                        errors = np.where(legal[positions],errors,np.inf)
                    ranked = (errors+cost[:,:,None]).reshape(len(x),-1)
                    pick = np.argpartition(ranked,beam-1,axis=1)[:, :beam]
                    path = path[rows[:,None],pick//g.skip_count] | (pick%g.skip_count << (g.start_bits+g.skip_bits*join))
                    position = positions.reshape(len(x),-1)[rows[:,None],pick]
                    cost = ranked[rows[:,None],pick]
                champion = cost.argmin(1)
                selector, error = path[rows,champion], cost[rows,champion]
            else:
                costs = [scores(targets[:,i],ws[:,i],wave[k]) for i,k in enumerate(gains)]
                if legal is not None:
                    for cost in costs:cost[:,~legal]=np.inf
                history = []
                error = costs[3]
                for join in (2,1,0):
                    added, winners = trace_selector_native.join(error,shifts[join])
                    history.append(winners)
                    error = costs[join] + added
                position = start[error[:,start].argmin(1)]
                selector = position >> g.start_shift
                error = error[rows,position]
                for join,history_row in enumerate(reversed(history)):
                    links = history_row[rows,position]
                    selector |= links.astype(np.int32) << (g.start_bits+g.skip_bits*join)
                    position = transitions[join][position,links]
            improve = error < best
            best[improve] = error[improve]
            result[improve] = selector[improve].astype(np.uint32) | np.uint32(mode << g.mode_shift)
        if not np.isfinite(best).all():
            raise ValueError('No legal complete Trace route for a slice.')
        return left, result

    batches = range(0, len(target), 32)
    # All costs and histories are private to a batch. Preserve matrix shapes
    # (including the short final batch) and deliver progress on the caller.
    workers = trace_parallel.worker_count() if not beam and g.pool_size >= 1024 else 1
    with closing(trace_parallel.ordered_work(select_batch, batches, workers)) as completed:
        for left, result in completed:
            codes[left:left+len(result)] = result
            checkpoint(left+len(result))
    return codes


def initial_pool(entries, size, seed):
    """Place diverse source motifs across a fixed-size circular waveform pool."""
    rng = np.random.default_rng(seed)
    runs, weights = [], []
    for raw, priority in entries:
        sample = np.frombuffer(raw,np.int8)
        if len(sample) < 2:
            continue
        block = 32 if seed % 2 == 0 else 48
        positions = np.linspace(0,max(0,len(sample)-block),min(384,len(sample)),dtype=int)
        matrix = np.pad(sample,(0,max(0,block-len(sample))))[positions[:,None]+np.arange(block)].astype(np.float32)
        peaks = np.max(np.abs(matrix),axis=1)
        runs.append(matrix*(112/np.maximum(48,peaks[:,None])))
        weights.extend(priority*peaks / max(len(positions),1))
    if not runs or not any(weights):
        return bytes(size)
    motifs = np.concatenate(runs)
    weights = np.asarray(weights)
    pool = np.zeros(size,np.int8)
    error = np.sum(motifs**2,axis=1)
    for offset in range(block,size,block):
        probabilities = weights*error
        index = int(rng.choice(len(motifs),p=probabilities/probabilities.sum())) if probabilities.any() else 0
        run = motifs[index]
        span = min(block,size-offset)
        pool[offset:offset+span] = np.rint(run[:span]).astype(np.int8)
        error = np.minimum(error,np.sum((motifs-run)**2,axis=1))
    return pool.tobytes()


@lru_cache(maxsize=12)
def starting_pool(entries, size):
    return initial_pool(entries,size,0)


def orient(g, codes, target, weights):
    mode = codes >> g.mode_shift
    reverse = mode == g.reverse_mode
    target, weights = target.copy(), weights.copy()
    target[reverse] = target[reverse,::-1]
    weights[reverse] = weights[reverse,::-1]
    return target, weights, np.asarray(g.gains)[mode]


def refit(pool, inputs, *, extra=()):
    """Jointly update bytes used by patterns of different lengths and selector widths."""
    count = np.zeros(len(pool))
    total = np.zeros(len(pool))
    def accumulate(locations, x, w, gains):
        a = gains/16.
        count[:] += np.bincount(locations.ravel(),(w*a*a).ravel(),minlength=len(pool))
        total[:] += np.bincount(locations.ravel(),(w*a*(x+.5*(a!=1))).ravel(),minlength=len(pool))
    for book, codes, target, weights in inputs:
        g = book.geometry
        x, w, gains = orient(g,codes,target,weights)
        accumulate(route_addresses(g,book.skips,codes),x,w,np.repeat(gains,g.run,axis=1))
    for locations,x,w,gains in extra:
        accumulate(locations,x,w,gains)
    updated = np.frombuffer(pool,np.int8).astype(float)
    np.divide(total,count,out=updated,where=count>0)
    return np.clip(np.rint(updated),-128,127).astype(np.int8).tobytes()


def refit_skips(book,codes,target,weights):
    """Propose routes connecting selected runs to better independent matches."""
    g = book.geometry
    if g.skip_count == 1:
        return book.skips
    x,w,gains = orient(g,codes,target,weights)
    pool = np.frombuffer(book.pool,np.int8).astype(np.int16)
    mask,run = g.pool_size-1,g.run
    starts = route_addresses(g,book.skips,codes)[:,::run]
    coords = (np.arange(g.pool_size)[:,None]+np.arange(run)) & mask
    menus = []
    for join,row in enumerate(book.skips):
        span = slice((join+1)*run,(join+2)*run)
        demand = w[:,span].sum(axis=1)
        current = (starts[:,join+1]-starts[:,join]-run) & mask
        usage = np.bincount(current,demand,minlength=g.pool_size)
        proposed = np.zeros(g.pool_size)
        for gain in np.unique(gains[:,join+1]):
            take = gains[:,join+1]==gain
            wave = ((pool[coords]*gain)>>4).astype(np.float32)
            best = scores(x[take,span],w[take,span],wave).argmin(axis=1)
            offsets = (best-starts[take,join]-run) & mask
            proposed += np.bincount(offsets,demand[take],minlength=g.pool_size)
        # Retain the well-used incumbent routes and reserve slots for proposals.
        keep = sorted(row,key=lambda n: -usage[n])[:max(1,g.skip_count//2)]
        candidates = np.argsort(-proposed,kind='stable')
        menus.append(tuple(dict.fromkeys((*keep,*map(int,candidates))))[:g.skip_count])
    return tuple(menus)


_books = OrderedDict()
_book_lock = Lock()


def train(entries, size, depth, progress=None, *, warm=None, frozen=False):
    """Alternate selector search, waveform refits and route proposals."""
    key = entries,size,depth,warm,frozen
    with _book_lock:
        cached = _books.get(key)
        if cached is not None:
            _books.move_to_end(key)
            return cached
    tier = depth_for(depth)
    sources = tuple((raw,priority) for _,raw,priority in entries)
    datasets = {}
    for g,raw,priority in entries:
        target,weights = blocks_for(raw,g,max(8,tier.training_blocks//len(entries)))
        # Normalize across instruments while keeping a floor for near-silence.
        scale = priority/max(float(np.sum(weights*target**2)),64*float(weights.sum()),1.)
        datasets.setdefault(g,[]).append((target,weights*scale))
    data = {g:tuple(np.concatenate(rows) for rows in zip(*parts)) for g,parts in datasets.items()}

    def evaluate(books, previous=()):
        prior = {item[0].geometry:item for item in previous}
        selected = []
        error = 0.
        for g,(x,w) in data.items():
            book = books[g]
            old = prior.get(g)
            codes = old[1] if old is not None and old[0] == book else assign(book,x,w,tier.paths,progress)
            error += float(np.sum(w*(x-decode_blocks(book,codes))**2))
            selected.append((book,codes,x,w))
        return error,selected

    best_loss,best_books = float('inf'),None
    seeds = [] if frozen else [(starting_pool(sources,size) if seed==0 else initial_pool(sources,size,seed),None)
                              for seed in range(tier.starts)]
    if warm is not None:seeds.insert(0,warm)
    for seed,(pool,routes) in enumerate(seeds):
        books = {g:Book(g,pool,routes if routes and g.skip_count==len(routes[0]) else seed_skips(g))
                 for g in data}
        loss,selected = evaluate(books)
        for iteration in range(tier.rounds):
            report(progress,None,f'Training {size:,}-byte Trace pool, seed {seed+1}/{len(seeds)}, pass {iteration+1}/{tier.rounds}')
            previous_loss = loss
            if not frozen:
                pool = refit(next(iter(books.values())).pool,selected)
                update = {g:replace(book,pool=pool) for g,book in books.items()}
                error,choices = evaluate(update,selected)
                if error < loss:
                    loss,selected,books = error,choices,update
            update = {}
            for book,codes,x,w in selected:
                g = book.geometry
                update[g] = book if frozen and g==Geometry(2048,192,3) else replace(
                    book,skips=refit_skips(book,codes,x,w))
            if update != books:
                error,choices = evaluate(update,selected)
                if error < loss:
                    loss,selected,books = error,choices,update
            if loss == previous_loss:break
        if loss < best_loss:
            best_loss,best_books = loss,books
    with _book_lock:
        _books[key] = best_books
        while len(_books)>16:
            _books.popitem(last=False)
    return best_books


def encode(book, raw, depth, progress=None):
    target,weights = blocks_for(raw,book.geometry)
    beam = depth_for(depth).paths
    if beam and book.geometry.width>=3:
        beam = max(beam,16)
    codes = assign(book,target,weights,beam,progress)
    selectors = bytes_for_codes(book.geometry,codes)
    return selectors,decode(book,selectors,len(raw))


def geometry_for(option):
    return Geometry(option.trace_pool,option.trace_points,option.trace_width)


def imported_seed(mod, settings, size):
    if not settings.trace_source or size!=2048:
        return None
    from .mixed_trace import training_for_song
    from .trace_codec import TRANSFORM_FORMAT
    format_id,book,_,_ = training_for_song(mod,settings.trace_source)
    if format_id!=TRANSFORM_FORMAT:
        return None
    offsets = struct.unpack_from('<24H',book,size)
    return book[:size],tuple(offsets[i:i+8] for i in (0,8,16))


def _play_strength(ticks, duration):
    strength = np.zeros(32)
    for (time,voices), end in zip(ticks, (*[t for t,_ in ticks[1:]],duration)):
        for voice in voices:
            strength[voice.sample] += voice.volume**2 * max(0.,end-time)
    return strength


def prepare_flexible(mod,timeline,settings,options,index,option,progress=None):
    from .convert import prepare
    from .playback_analysis import playback_option
    geometry = geometry_for(option)
    warm = imported_seed(mod,settings,geometry.pool_size)
    if not settings.trace_source and (option.trace_reuse or any(o.trace_reuse for o in options)):
        # A source-only audition can reopen controls that previously used a saved
        # book. Train the same geometry from the MOD as the source-only export does.
        options=[replace(o,trace_reuse=False) if o.trace_reuse else o for o in options]
        option=replace(option,trace_reuse=False)
    if option.trace_reuse and warm is None:
        raise ValueError('Reusing the waveform pool requires a matching imported 2,048-byte transformed Trace24 book.')

    def source(i,opt):
        return prepare(mod.samples[i],replace(playback_option(opt,settings),codec='pcm',bits=8),settings.filter)

    original = source(index,option)
    if option.mute or not len(mod.samples[index].pcm) or (
            not option.force_codec and geometry.stream_size(len(original.pcm)) >= len(original.pcm)):
        return original
    used = {voice.sample-1 for _,voices in timeline.ticks for voice in voices if voice.sample}
    strength = _play_strength(timeline.ticks,timeline.duration)
    max_strength = max(1.,max(strength[1:]))
    entries = []
    for i in sorted(used | {index}):
        opt = option if i==index else options[i]
        if (opt.codec!='traceflex' or opt.mute or opt.trace_pool!=geometry.pool_size
                or opt.locked!=option.locked or opt.trace_reuse!=option.trace_reuse):
            continue
        g = geometry_for(opt)
        pcm = original if i==index else source(i,opt)
        if len(mod.samples[i].pcm) and (opt.force_codec or g.stream_size(len(pcm.pcm)) < len(pcm.pcm)):
            if not np.isfinite(opt.priority) or not .25<=opt.priority<=4.:
                raise ValueError('Instrument priority must be between 0.25 and 4.')
            weight = opt.priority*(.25+(strength[i+1]/max_strength)**.5)
            entries.append((g,pcm.packed,weight))
    books = train(tuple(entries),geometry.pool_size,settings.trace_depth,progress,
                  warm=warm,frozen=option.trace_reuse)
    report(progress,None,f'Encoding instrument {index+1} with {geometry.points}-point Trace patterns')
    book = books[geometry]
    packed = None
    if option.trace_reuse and geometry==Geometry(2048,192,3):
        from .mixed_trace import selector_prefix, training_for_song
        _,_,streams,filtered = training_for_song(mod,settings.trace_source)
        packed = selector_prefix(streams.get(index+1),option,len(original.pcm),filtered,settings.filter)
    if packed is None:
        packed, pcm = encode_cached(book,original.packed,settings.trace_depth,progress)
    else:
        pcm = decode(book,packed,len(original.pcm))
    return replace(original,packed=packed,pcm=pcm,bits=FORMAT,trace_book=book)


_encodes = OrderedDict()
_encode_lock = Lock()


def encode_cached(book, raw, depth, progress=None):
    # The callback belongs to the current fit. Only complete encodes are cached.
    key = book,raw,depth
    with _encode_lock:
        cached = _encodes.get(key)
        if cached is not None:
            _encodes.move_to_end(key)
            return cached
    value = encode(book,raw,depth,progress)
    with _encode_lock:
        _encodes[key] = value
        if len(_encodes)>96:
            _encodes.popitem(last=False)
    return value
