"""Screen flexible Trace geometries before spending time encoding whole instruments."""
from collections import OrderedDict
from contextlib import closing
from dataclasses import replace
import math
from threading import Lock

import numpy as np

from . import trace_parallel, trace_screen_cache
from .audio import sample_rate
from .convert import prepare
from .flex_search import assign, blocks_for, encode_cached, imported_seed, starting_pool
from .flex_trace import FORMAT, POOL_SIZES, Book, Geometry, decode_blocks, seed_skips
from .progress import WorkUnits, report


# More expensive searches explore more ROM-rate points and retain more of the
# Pareto frontier for full instrument encoding.
QUICK = ((32,1),(48,2),(96,2),(128,3),(192,3),(256,4))
BALANCED = QUICK + ((24,1),(64,1),(32,2),(64,2),(96,3),(144,3),(256,3),(128,4))
DEEP = BALANCED + ((16,1),(80,1),(128,1),(24,2),(72,2),(128,2),(192,2),(320,2),
                   (48,3),(64,3),(112,3),(160,3),(320,3),(64,4),(96,4),(192,4),(384,4))
PROFILES = (QUICK,BALANCED,DEEP,tuple((p,w) for w in (1,2,3,4)
                                    for p in (*range(16,257,8),288,320,384,448,512)))
POOL_SEARCH = ((512,2048),(256,1024,2048,4096),POOL_SIZES,POOL_SIZES)


def pool_sizes(settings):
    if settings.trace_pool_limit:
        if settings.trace_pool_limit not in POOL_SIZES:
            raise ValueError('Automatic Trace pool size must be zero or a supported power of two.')
        return (settings.trace_pool_limit,)
    return POOL_SEARCH[settings.trace_depth]


def screen_divisors(depth,max_divide,extra_divides=()):
    divisions = (1,) if depth==0 else (1,2) if depth==1 else (1,2,4)
    return tuple(sorted({d for d in (*divisions,*extra_divides) if d<=max_divide}))


def sources_for(mod, settings, options, used):
    entries = []
    for sid in used:
        option = options[sid-1]
        if option.mute or not len(mod.samples[sid-1].pcm):
            continue
        raw = prepare(mod.samples[sid-1],replace(option,codec='pcm',bits=8,divide=1),
                      settings.filter,reference=True).packed
        entries.append((raw,option.priority))
    return tuple(entries)


_screens = OrderedDict()
_screen_lock = Lock()


def _screen_layouts(raw,pool,routes,depth,force_codec,progress):
    # Keep compact screening scores so the tuner and conversion can share a
    # completed search. Song/reference-dependent fidelity is measured by fit.
    key = raw,pool,routes,depth,force_codec
    with _screen_lock:
        cached = _screens.get(key)
        if cached is not None:
            _screens.move_to_end(key)
    profiles = PROFILES[depth]
    if cached is not None:
        progress(len(profiles))
        return cached
    layouts = []
    for number,(points,width) in enumerate(profiles,1):
        g = Geometry(len(pool),points,width)
        cost = g.stream_size(len(raw))
        if force_codec or cost < len(raw):
            book = Book(g,pool,routes if routes and g.skip_count==len(routes[0]) else seed_skips(g))
            layouts.append((number,cost,book))
    disk_key = trace_screen_cache.cache_key(*key,profiles) if depth==3 else None
    saved = trace_screen_cache.lookup(disk_key,len(layouts))
    if saved is not None:
        ranked = [(cost,float(loss),book) for (_,cost,book),loss in zip(layouts,saved,strict=True)]
    else:
        ranked = []
        blocks = {}
        for _,_,book in layouts:
            g = book.geometry
            if g.points not in blocks:
                blocks[g.points] = blocks_for(raw,g,(8,12,16,24)[depth])

        def screen(layout):
            number,cost,book = layout
            target,weights = blocks[book.geometry.points]
            selectors = assign(book,target,weights,4)
            error = float(np.sum(weights*(target-decode_blocks(book,selectors))**2))
            signal = float(np.sum(weights*target**2))
            return number,(cost,math.sqrt(error/max(signal,float(weights.sum()),1.)),book)

        workers = trace_parallel.worker_count() if depth==3 and len(pool)>=1024 else 1
        with closing(trace_parallel.ordered_work(screen, layouts, workers)) as completed:
            for number,record in completed:
                ranked.append(record)
                progress(number)
        trace_screen_cache.store(disk_key,[row[1] for row in ranked])
    progress(len(profiles))
    with _screen_lock:
        _screens[key] = ranked
        if len(_screens)>64:
            _screens.popitem(last=False)
    return ranked


def candidates_for(analysis, original, size, sources, max_frequency, progress, *,
                   max_divide=16, force_codec=False, extra_divides=()):
    """Return a small set of complete encodes likely to help allocation."""
    settings = analysis.settings
    depth = settings.trace_depth
    warm = imported_seed(analysis.mod,settings,size)
    pool = warm[0] if warm else starting_pool(sources,size)
    profiles = PROFILES[depth]
    divisions = screen_divisors(depth,max_divide,extra_divides)
    total = len(profiles)*len(divisions)
    task = f'layouts for instrument {analysis.sid}, {size:,}-byte pool'
    def screened(done):
        if progress is not None:
            text = f'Screening Trace {task} ({done}/{total})'
            progress(.9*done/total,WorkUnits(text,done,total,task))
    ranked = []
    for index,divide in enumerate(divisions):
        screened(index*len(profiles))
        pcm_option = replace(original,codec='pcm',bits=8,divide=divide)
        try:
            pcm = prepare(analysis.source,pcm_option,settings.filter)
        except ValueError as error:
            if '65,535' not in str(error):raise
            continue
        loop = len(pcm.pcm)-pcm.loop_start
        if loop and round(max_frequency/divide/sample_rate(settings)*65536)>=loop*65536:
            continue
        scores = _screen_layouts(pcm.packed,pool,warm[1] if warm else None,depth,force_codec,
                                 lambda done: screened(index*len(profiles)+done))
        penalty = .10*math.log2(divide)
        ranked.extend((cost,loss+penalty,book,pcm,divide) for cost,loss,book in scores)
    if not ranked:
        report(progress,1.,f'Finished screening Trace {task}')
        return
    frontier = []
    best = float('inf')
    for item in sorted(ranked,key=lambda v:v[:2]):
        if item[1] < best:
            best = item[1]
            frontier.append(item)
    # Preserve both ends of the rate/distortion curve.
    count = (2,3,4,6)[depth]
    distinct = {int(i) for i in np.linspace(0,len(frontier)-1,min(len(frontier),count),dtype=int)}
    for number,i in enumerate(sorted(distinct)):
        _,_,book,pcm,divide = frontier[i]
        g = book.geometry
        option = replace(original,codec='traceflex',bits=8,divide=divide,vq_usage=False,
                         trace_pool=size,trace_points=g.points,trace_width=g.width,
                         trace_reuse=warm is not None,force_codec=force_codec)
        def encoding(_,message):
            fraction = message.completed/max(1,message.total) if isinstance(message,WorkUnits) else 0.
            report(progress,.9+.1*(number+fraction)/len(distinct),message)
        packed, decoded = encode_cached(book,pcm.packed,0,encoding if progress is not None else None)
        candidate = replace(pcm,packed=packed,pcm=decoded,bits=FORMAT,trace_book=book)
        report(progress,.9+.1*(number+1)/len(distinct),
               f'Encoded Trace finalist {number+1}/{len(distinct)} for instrument {analysis.sid}, {size:,}-byte pool')
        yield option,candidate
