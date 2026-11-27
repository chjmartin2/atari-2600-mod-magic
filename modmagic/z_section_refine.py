"""Propose same-width Trace selectors using source shape and envelope detail.

This inexpensive sample-domain fit only proposes codewords. The encoder
compares emitted cartridges against the complete original PCM8 mix before
accepting one. The pool, page directory, selector widths and player stay fixed.
"""
from collections import defaultdict

import numpy as np

from .flex_trace import bytes_for_codes, decode_blocks, read_codes
from .progress import report
from .section_search import SECTION_POINTS, as_fixed_section
from .section_trace import LENGTHS, SectionBook
from .z_encoder import _books, _pages, _with_pages


def _features(wave, window, edges):
    # A small numerical floor in source PCM8 units avoids amplifying an
    # inaudible empty band. Equal-band log errors preserve weak components.
    power = np.abs(np.fft.rfft(wave * window, axis=-1))**2
    bands = np.log1p(np.sqrt(np.add.reduceat(power, edges, axis=-1)))
    quarters = wave.reshape(*wave.shape[:-1], 4, wave.shape[-1]//4)
    envelope = np.log1p(np.sqrt(np.mean(quarters * quarters, axis=-1)))
    return bands, envelope


def _neighbors(codes, geometry):
    start_mask = (1 << geometry.start_bits) - 1
    gain_mask = (1 << geometry.mode_shift) - 1
    alternatives = [codes]
    for shift in (-8, -3, -1, 1, 3, 8):
        starts = (codes & start_mask).astype(np.int32)
        alternatives.append((codes & np.uint32(~start_mask & 0xffffffff)) |
                            ((starts + shift) & start_mask).astype(np.uint32))
    for join in range(3):
        shift = geometry.start_bits + join*geometry.skip_bits
        cleared = codes & np.uint32(~((geometry.skip_count-1) << shift) & 0xffffffff)
        alternatives.extend(cleared | np.uint32(i << shift) for i in range(geometry.skip_count))
    alternatives.extend((codes & gain_mask) | np.uint32(i << geometry.mode_shift)
                        for i in range(len(geometry.gains)))
    return np.stack(alternatives, axis=1)


def _fit_codes(book, incumbent, starts, source, rounds):
    return fit_selectors(book.geometry,incumbent,starts,source,rounds,lambda codes:decode_blocks(book,codes))


def fit_selectors(geometry, incumbent, starts, source, rounds, decode, progress=None):
    """Search same-width neighbors using the cartridge format's actual decoder."""
    n = geometry.points
    window = (np.hanning(n+1)[:-1] * (4/n)).astype(np.float32)
    edges = np.unique(np.r_[0, np.geomspace(1, n//2, 9).round().astype(int)])
    pos = starts[:,None] + np.arange(n)
    target = np.zeros(pos.shape, dtype=np.float32)
    valid = pos < len(source)
    target[valid] = source[pos[valid]]
    target_bands, target_envelope = _features(target, window, edges)
    energy = np.mean(target*target, axis=1) + 16.
    current = incumbent.copy()
    gain = np.zeros(len(current), dtype=np.float32)
    for iteration in range(rounds):
        # The arrays scale with the local candidate count and block length;
        # never construct the 2^24-codeword dictionary.
        for a in range(0, len(current), 24):
            if progress is not None:
                report(progress,None,f'Refitting Trace selectors ({a}/{len(current)} blocks, pass {iteration+1}/{rounds})')
            sl = slice(a, a+24)
            codes = _neighbors(current[sl], geometry)
            waves = decode(codes.ravel()).reshape(*codes.shape,n).astype(np.float32)
            waves *= valid[sl,None,:]
            bands, envelope = _features(waves, window, edges)
            waveform = np.mean((waves-target[sl,None,:])**2, axis=-1) / energy[sl,None]
            cost = (.40*np.log1p(waveform)
                    + .45*np.mean(np.abs(bands-target_bands[sl,None,:]),axis=-1)
                    + .15*np.mean(np.abs(envelope-target_envelope[sl,None,:]),axis=-1))
            idx = np.argmin(cost,axis=1)
            rows = np.arange(len(idx))
            gain[sl] += cost[:,0] - cost[rows,idx]
            current[sl] = codes[rows,idx]
    return current, gain


def section_selector_proposals(sample, source, depth=1, *, fractions=(.25, .5, 1.), stats=None):
    """Yield selective packets, preserving byte width and attached dictionary.

    `source` is the original instrument at the current division, trim and
    gain. `fractions` controls the number of fitted selectors applied at once.
    """
    if type(depth) is not int or not 1 <= depth <= 4:
        raise ValueError('Trace selector depth must range from 1 through 4.')
    if any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError('A selector edit fraction must be in (0, 1].')
    sample = as_fixed_section(sample)
    if not isinstance(sample.trace_book, SectionBook):
        return
    source = np.asarray(source, dtype=np.float32)
    if source.ndim != 1 or len(source) < len(sample.pcm):
        raise ValueError('Trace selector fitting needs an aligned instrument at its prepared resolution.')
    source = source[:len(sample.pcm)]
    pages = _pages(sample)
    groups = defaultdict(list)
    books = _books(sample.trace_book.pool)
    for i,(mode,raw) in enumerate(pages):
        if mode < len(LENGTHS):
            groups[mode].append((i,read_codes(books[LENGTHS[mode]].geometry,raw)))
    changes = []
    total = 0
    evaluated = 0
    rounds = min(1+depth, 4)
    for mode, group in groups.items():
        book = books[LENGTHS[mode]]
        ids = np.concatenate([np.full(len(c), i, dtype=int) for i,c in group])
        positions = np.concatenate([np.arange(len(c)) for _,c in group])
        codes = np.concatenate([c for _,c in group])
        starts = ids * SECTION_POINTS + positions*book.geometry.points
        fitted, gains = _fit_codes(book, codes, starts, source, rounds)
        total += len(codes)
        evaluated += len(codes)*rounds*(7 + 3*book.geometry.skip_count + len(book.geometry.gains))
        changes.extend((float(gains[k]), int(ids[k]), int(positions[k]), int(fitted[k]))
                       for k in np.nonzero(fitted!=codes)[0] if gains[k]>1.e-7)
    if stats is not None:
        stats.update(trace_pages=sum(map(len, groups.values())), literal_pages=len(pages)-sum(map(len, groups.values())),
                     selectors=total, rounds=rounds, codeword_evaluations=evaluated, improved_selectors=len(changes),
                     packet_bytes=len(sample.packed))
    if not changes:
        return
    changes.sort(reverse=True)
    counts = sorted({max(1,min(len(changes),round(len(changes)*f))) for f in fractions})
    for count in counts:
        codes_by_page = {}
        for _, i, pos, code in changes[:count]:
            mode,raw = pages[i]
            if i not in codes_by_page:
                codes_by_page[i] = read_codes(books[LENGTHS[mode]].geometry,raw).copy()
            codes_by_page[i][pos] = code
        updated = pages.copy()
        for i,codes in codes_by_page.items():
            mode = pages[i][0]
            updated[i] = (mode, bytes_for_codes(books[LENGTHS[mode]].geometry,codes))
        candidate = _with_pages(sample,updated)
        if candidate is not None and len(candidate.packed)==len(sample.packed):
            yield f'Refit {count} of {total} Trace selectors across {len(codes_by_page)} pages', candidate
