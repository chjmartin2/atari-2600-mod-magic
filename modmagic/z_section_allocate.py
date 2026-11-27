"""Allocate an existing Trace sample's page budget using its mixed tracker occurrences."""
from dataclasses import replace
import hashlib
import time

import numpy as np

from .flex_search import assign
from .flex_trace import bytes_for_codes, decode_blocks
from .presence_metric import PresenceReference
from .progress import report
from .section_search import PAYLOAD_LIMIT, SECTION_POINTS, blocks, books_for
from .section_trace import SectionBook
from .z_encoder import _pages, _with_pages, pcm_bytes
from .z_refine_cues import CueMix, _voice_runs, _wrap
from .z_scoring import StandardSongScorer
from .z_section_refine import _fit_codes, section_selector_proposals
from validation.trace_region_formats import pcm_decode


def _occurrence_windows(result, sid, duration, rate, occurrences):
    """Cover each played page at multiple pitches and positions in the song."""
    sample = result.prepared[sid]
    pages = (len(sample.pcm) + SECTION_POINTS - 1) // SECTION_POINTS
    centers = [[] for _ in range(pages)]
    half = max(1, min(duration // 2, round(.113 * rate)))
    voices = _voice_runs(result.events, result.prepared, result.report['samples_per_frame'], duration)
    end_phase = len(sample.pcm) << 16
    loop = sample.loop_start << 16
    for voice in voices:
        for k, run in enumerate(voice):
            if run.sid != sid or not run.gain or run.step <= 0:
                continue
            end = voice[k+1].start if k+1 < len(voice) else duration
            count = end - run.start
            if end_phase == loop:
                count = min(count, max(0, (end_phase - run.phase + run.step - 1) // run.step))
            # Very long looped notes need bounded temporary phase arrays.
            for offset in range(0, count, 32768):
                pos = run.phase + np.arange(offset, min(count, offset+32768), dtype=np.int64) * run.step
                if loop < end_phase:
                    pos = _wrap(pos, end_phase, loop)
                page = pos // (SECTION_POINTS << 16)
                edges = np.r_[0, np.flatnonzero(page[1:] != page[:-1]) + 1, len(page)]
                for a, b in zip(edges, edges[1:]):
                    if b-a >= 8:
                        middle = int(run.start + offset + (a+b)//2)
                        centers[int(page[a])].append(middle)
    windows = []
    width = min(duration, 2*half)
    for page, seen in enumerate(centers):
        # Keep distinct occurrences rather than multiple windows from a single
        # event split by a tracker gain command.
        distinct = []
        for mid in sorted(seen):
            start = max(0, min(mid - half, duration - width))
            if not distinct or start - distinct[-1] > width:
                distinct.append(start)
        if distinct:
            chosen = np.unique(np.rint(np.linspace(0,len(distinct)-1,occurrences)).astype(int))
            windows.extend((distinct[j], distinct[j]+width, page) for j in chosen)
    return sorted(windows)


def _page_options(sample, source, depth, progress):
    pages = _pages(sample)
    groups = [[] for _ in pages]
    def add(i, packet, wave):
        if all(packet != existing for existing, _ in groups[i]):
            groups[i].append((packet, wave))
    for i, packet in enumerate(pages):
        add(i, packet, sample.pcm[i*SECTION_POINTS:(i+1)*SECTION_POINTS])
    for _, revised in section_selector_proposals(sample, source, depth, fractions=(.25,)):
        for i, packet in enumerate(_pages(revised)):
            add(i, packet, revised.pcm[i*SECTION_POINTS:(i+1)*SECTION_POINTS])

    for mode, book in enumerate(books_for(sample.trace_book.pool)):
        n = book.geometry.points
        report(progress, None, f'Fitting {n}-point Trace blocks to the original instrument')
        target = blocks(source, n)
        weights = blocks(np.ones(len(source),np.float32), n)
        selectors = assign(book, target, weights, 2+2*depth, progress)
        starts = np.arange(len(selectors)) * n
        shaped, _ = _fit_codes(book, selectors, starts, source, min(1+depth, 4))
        for codes in (selectors, shaped):
            wave = decode_blocks(book,codes).ravel()[:len(source)]
            for i, start in enumerate(range(0, len(source), SECTION_POINTS)):
                end = min(start + SECTION_POINTS, len(source))
                raw = bytes_for_codes(book.geometry,codes[start//n:(end+n-1)//n])
                add(i, (mode,raw), wave[start:end])
    for i in range(len(groups)):
        wave = source[i*SECTION_POINTS:(i+1)*SECTION_POINTS]
        for mode,bits in ((6,4),(7,8)):
            raw = pcm_bytes(wave,bits)
            add(i,(mode,raw),pcm_decode(raw,len(wave),bits))
    return groups


def _page_losses(groups, windows, sample, mixed, original, rate, progress):
    """Each occurrence votes independently on one changed page in the full mix."""
    by_page = [[] for _ in groups]
    for j, (_, _, page) in enumerate(windows):
        by_page[page].append(j)
    losses = []
    scratch = replace(sample, pcm=sample.pcm.copy())
    # Keep only the short reference spectra for one page alive at a time.
    for page, (options, selected) in enumerate(zip(groups, by_page)):
        if not selected:
            losses.append(np.zeros((len(options),2)))
            continue
        if page % 8 == 0:
            report(progress, None, f'Scoring mixed occurrences of Trace page {page+1}/{len(groups)}')
        presence, z = [], []
        section = slice(page * SECTION_POINTS, (page+1) * SECTION_POINTS)
        try:
            for j in selected:
                a, b, _ = windows[j]
                presence.append(PresenceReference(original[a:b],rate))
                z.append(StandardSongScorer(original[a:b],rate))
            values = []
            for _, wave in options:
                scratch.pcm[section] = wave
                clips = mixed.pcm8(scratch, indices=selected)
                values.append([(p.score(c), s.score(c)) for p,s,c in zip(presence,z,clips)])
            # Cap the leverage of near-perfect windows. Preserve each page's
            # worst occurrence as well as its mean across the selected notes.
            values = np.asarray(values)
            deltas = (values - values[:1]) / np.maximum(values[:1], [.045,.004])
            losses.append(.75*deltas.mean(axis=1) + .25*deltas.max(axis=1))
        finally:
            scratch.pcm[section] = sample.pcm[section]
            for scorer in z:
                scorer.close()
    return losses


def _select_pages(costs, scores, budget):
    """Solve the multiple-choice byte allocation exactly, including the last partial page."""
    best = np.full(budget+1,np.inf)
    best[0] = 0.
    back = []
    for sizes, values in zip(costs, scores):
        new = np.full_like(best,np.inf)
        choices = np.zeros(len(new),np.uint8)
        for option, (size, value) in enumerate(zip(sizes, values)):
            if size > budget:
                continue
            proposal = best[:len(best)-size] + value
            wins = proposal < new[size:]
            np.copyto(new[size:], proposal, where=wins)
            np.copyto(choices[size:], option, where=wins)
        best = new
        back.append(choices)
    at = int(np.argmin(best))
    if not np.isfinite(best[at]):
        return None
    result = [0]*len(back)
    for i in range(len(back)-1,-1,-1):
        choice = int(back[i][at])
        result[i] = choice
        at -= costs[i][choice]
    return result


def _guarded_curve(sample, groups, costs, losses, played):
    """Price extra page detail and retain the gains achievable at the current size."""
    packet_size = len(sample.packed)
    directory = 4 + 2*len(groups)
    scores = [.70*v[:,0] + .30*v[:,1] for v in losses]
    options = [(sample, 0.)]
    seen = {sample.packed}
    for scale in (.90,.95,1.,1.05,1.10,1.22,1.40):
        cap = min(PAYLOAD_LIMIT, int(packet_size*scale) - directory)
        if cap < 1:
            continue
        chosen = _select_pages(costs,scores,cap)
        if chosen is None:
            continue
        candidate = _with_pages(sample,[group[j][0] for group,j in zip(groups,chosen)])
        if candidate is None or candidate.packed in seen:
            continue
        seen.add(candidate.packed)
        values = np.array([scores[i][chosen[i]] for i in played])
        worst = np.sort(values)[int(.75*len(values)):]
        loss = float(.75*values.mean() + .25*worst.mean())
        options.append((candidate,loss))
    anchor = min(v for sm,v in options if len(sm.packed)<=packet_size)
    # The original packet is always an available fallback. A smaller refit
    # must preserve the measured same-size improvement on played source pages.
    threshold = anchor + .01*max(.10,abs(anchor))
    kept = [(sm,loss) for sm,loss in options if sm is sample or loss<=threshold]
    return dict(original=sample, options=kept, played_pages=len(played))


def combine_section_curves(curves, *, reserve_bytes=0, available_bytes=0):
    """Return a joint proposal within the samples' current storage plus unused ROM.

    Curves contain Prepared objects for the current conversion only. The
    cartridge packer checks descriptor costs, sharing and bank placement.
    """
    if any(type(count) is not int or count < 0 for count in (reserve_bytes, available_bytes)):
        raise ValueError('Trace byte budgets must be nonnegative integers.')
    ids = sorted(i for i,curve in curves.items() if curve.get('options'))
    if len(ids)<2:
        return {}
    budget = sum(len(curves[i]['original'].packed) for i in ids) + available_bytes - reserve_bytes
    if budget<=0:
        return {}
    costs = [[len(sm.packed) for sm,_ in curves[i]['options']] for i in ids]
    # Compromise between equal instrument votes and equal page votes. Neither
    # the waveform amplitude nor repeated tracker triggers buy extra weight.
    scores = [[loss*np.sqrt(curves[i]['played_pages']) for _,loss in curves[i]['options']] for i in ids]
    selected = _select_pages(costs,scores,budget)
    if selected is None:
        return {}
    result = {}
    for sid,j in zip(ids,selected):
        curve = curves[sid]
        sample = curve['options'][j][0]
        if sample is not curve['original']:
            result[sid] = sample
    return result


def section_context_proposals(sample, source, sid, result, settings, original_pcm8, rate, depth=1,
                              *, stats=None, progress=None, rate_curve=None):
    """Yield page allocations scored in tracker context before exact packing and whole-song scoring.

    Every proposal reuses the incumbent dictionary. One allocation may use
    existing free cartridge bytes. Scores on cue windows are screening estimates.
    """
    if not isinstance(sample.trace_book,SectionBook):
        return
    if type(depth) is not int or not 1 <= depth <= 4:
        raise ValueError('Trace page depth must range from 1 through 4.')
    source = np.asarray(source)
    if source.ndim != 1 or len(source) < len(sample.pcm):
        raise ValueError('Trace page fitting needs the aligned original instrument.')
    source = source[:len(sample.pcm)]
    started = time.monotonic()
    windows = _occurrence_windows(result,sid,len(original_pcm8),rate,min(2+depth,5))
    if not windows:
        return
    groups = _page_options(sample,source,depth,progress)
    directory = 4 + 2*len(groups)
    slack = max(0,32768 - result.report['used_bytes'])
    cap = min(PAYLOAD_LIMIT, len(sample.packed) - directory)
    larger = min(PAYLOAD_LIMIT, len(sample.packed) - directory + slack)
    if larger < 1:
        return
    spans = [(a,b) for a,b,_ in windows]
    mix = CueMix(sid,result.prepared,result.events,spans,result,settings)
    losses = _page_losses(groups,windows,sample,mix,original_pcm8,rate,progress)
    costs = [[len(packet[1]) for packet,_ in choices] for choices in groups]
    profiles = [(cap,.35),(cap,.70),(larger,.70 if larger>cap else .50)]
    if depth>1:
        profiles.extend([(larger,.35),(cap,.85)])
    seen = {sample.packed}
    played = sorted({i for _,_,i in windows})
    if rate_curve is not None:
        rate_curve.update(_guarded_curve(sample,groups,costs,losses,played))
    if stats is not None:
        stats.update(pages=len(groups), options=sum(map(len,groups)), mixed_windows=len(windows),
                     unseen_pages=len(groups)-len(played), byte_profiles=len(profiles),
                     elapsed_s=round(time.monotonic()-started,3), proposals={})
    original_pages = _pages(sample)
    for budget,weight in profiles:
        if budget < 1:
            continue
        scores = [weight*x[:,0] + (1-weight)*x[:,1] for x in losses]
        selected = _select_pages(costs,scores,budget)
        if selected is None:
            continue
        pages = [choices[j][0] for choices,j in zip(groups,selected)]
        candidate = _with_pages(sample,pages)
        if candidate is None or candidate.packed in seen or len(candidate.packed) > len(sample.packed)+slack:
            continue
        seen.add(candidate.packed)
        changed = sum(a!=b for a,b in zip(original_pages,pages))
        if stats is not None:
            # Fair across packet sizes and rate profiles. Every played page
            # votes, and the most damaged quartile can offset improvements
            # elsewhere. Totals do not increase simply by making a song longer.
            improvements = np.array([-losses[i][selected[i]] for i in played])
            weak_count = max(1,(len(played)+3)//4)
            weak = np.sort(improvements,axis=0)[:weak_count]
            gains = .75*improvements.mean(axis=0) + .25*weak.mean(axis=0)
            fingerprint = hashlib.sha256(candidate.packed).hexdigest()
            stats['proposals'][fingerprint] = dict(
                predicted_gain=float(gains.mean()), presence_gain=float(gains[0]), z_gain=float(gains[1]),
                changed_pages=changed, played_pages=len(played), byte_delta=len(candidate.packed)-len(sample.packed),
                presence_weight=weight)
        yield f'Reallocated {changed}/{len(pages)} Trace pages across {len(windows)} mixed windows',candidate
