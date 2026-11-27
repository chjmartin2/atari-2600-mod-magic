"""Refit existing sample selectors to sustained or attack residuals read by the tracker."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .flex_trace import bytes_for_codes, decode_blocks, read_codes
from .joint_rewrite import Rewrite
from .musical_detail import DetailCue
from .progress import report
from .section_search import SECTION_POINTS
from .section_trace import LENGTHS, SectionBook
from .z_encoder import _books, _pages, _source_for_packet, _with_pages
from .z_refine import _fixed_points
from .z_refine_cues import CueMix, _voice_runs
from .z_section_refine import _neighbors


def _trace_refit(sample, delta, depth, *, original=None):
    """Fit only the most affected selector blocks, keeping pool and page placement."""
    books = _books(sample.trace_book.pool)
    pages = _pages(sample)
    modes = defaultdict(list)
    originals = {}
    changes = []
    for i, (mode, raw) in enumerate(pages):
        if mode >= len(LENGTHS):
            continue
        book = books[LENGTHS[mode]]
        codes = read_codes(book.geometry, raw)
        originals[i] = codes
        starts = i*SECTION_POINTS + np.arange(len(codes))*book.geometry.points
        for pos, start in enumerate(starts):
            chunk = delta[start:start+book.geometry.points]
            if len(chunk) and np.any(chunk):
                changes.append((float(np.dot(chunk, chunk)), mode, i, pos, start))
    for _, mode, i, pos, start in sorted(changes, reverse=True)[:24*depth]:
        modes[mode].append((i,pos,start))
    destination = np.clip(sample.pcm.astype(np.float64) + delta, -128, 127)
    accepted = []
    for mode, group in modes.items():
        book = books[LENGTHS[mode]]
        count = book.geometry.points
        starts = np.array([row[2] for row in group])
        indices = starts[:,None] + np.arange(count)
        valid = indices < len(destination)
        target = destination[np.minimum(indices, len(destination)-1)]
        if original is not None:
            clean = original[np.minimum(indices,len(original)-1)].astype(np.float64)
        incumbent = np.array([originals[i][pos] for i,pos,_ in group], np.uint32)
        fitted = incumbent.copy()
        rows = np.arange(len(group))
        for iteration in range(min(1+depth, 3)):
            choices = _neighbors(fitted, book.geometry)
            waves = decode_blocks(book, choices.ravel()).reshape(len(rows),-1,count)
            errors = np.sum(np.square(waves-target[:,None,:])*valid[:,None,:], axis=-1)
            if original is not None:
                residual = (waves-clean[:,None,:])*valid[:,None,:]
                squared = np.sum(residual**2,axis=-1)
                absolute = np.sum(np.abs(residual),axis=-1)
                # Each legal step also retains or improves both source
                # waveform errors. The zero-index incumbent is always legal.
                errors[(squared>squared[:,0,None]) | (absolute>absolute[:,0,None])] = np.inf
            if iteration == 0:
                before = errors[:,0]
            best = errors.argmin(axis=1)
            fitted = choices[rows,best]
        for (i,pos,_), old, new, gain in zip(group, incumbent, fitted, before-errors[rows,best]):
            if new != old and gain > .01:
                accepted.append((gain, i, pos, new))
    accepted.sort(reverse=True)
    if not accepted:
        return
    for amount in sorted({1, min(8,len(accepted)), len(accepted)}):
        revisions = {}
        for _, i, pos, code in accepted[:amount]:
            if i not in revisions:
                revisions[i] = originals[i].copy()
            revisions[i][pos] = code
        revised = pages.copy()
        for i,codes in revisions.items():
            mode = pages[i][0]
            revised[i] = mode, bytes_for_codes(books[LENGTHS[mode]].geometry, codes)
        packet = _with_pages(sample, revised)
        if packet is not None and len(packet.packed) == len(sample.packed):
            yield packet


def _project(mixed, residuals, length):
    """Adjoint of the tracker reads, with a small ridge for weakly observed addresses."""
    numer = np.zeros(length, np.float64)
    denom = np.zeros(length, np.float64)
    for (_,reads,offset,mask), residual in zip(mixed.slots, residuals):
        if mask is not None and mask[offset:].any():
            # Backpropagate through the linear model used for local screening.
            filtered = np.where(mask[offset:], residual, 0)
            tail = len(mixed.filter)-1
            adjoint = np.convolve(filtered, mixed.filter[::-1], 'full')[tail:tail+len(filtered)]
            residual = np.where(mask[offset:], 0, residual) + adjoint
        residual = np.pad(residual, (offset,0))
        for target, indices, gain in reads:
            skip = max(0, offset-target.start)
            used = indices[skip:]
            if len(used):
                numer += np.bincount(used, weights=64*gain*residual[target][skip:], minlength=length)
                denom += np.bincount(used, minlength=length)*(gain**2)
    return numer/(denom + 32.**2)


def detail_proposals(base, settings, evaluate, depth, progress=None):
    """Audition bounded, same-footprint edits on frozen mixed reference cues."""
    if getattr(evaluate, 'detail_seed', None) is None:
        return
    watch = evaluate.detail_watch()
    spans = sorted(watch.cues)
    pcm = evaluate.pcm8(base)
    runs = _voice_runs(base.events, base.prepared, base.report['samples_per_frame'], spans[-1][1])
    residuals = {role:[watch.cues[a,b].correction(pcm[a:b],role) for a,b in spans]
                 for role in ('tone','attack')}
    # Prioritize candidates by actual reconstructible energy in the reference-
    # conditioned residual. A large packet is not necessarily the culprit.
    projected = defaultdict(list)
    for sid, (packet, option) in enumerate(zip(base.prepared[1:],base.sample_settings),1):
        if (option.locked or option.mute or option.force_codec or option.trace_reuse
                or option.codec == 'native' or not len(packet.pcm)
                or not (isinstance(packet.trace_book, SectionBook) or packet.bits in (4,8,16))):
            continue
        if base.report.get('joint_event_schedule') and any(base.sample_settings[i-1].locked
                for i in evaluate.rewrite_cue_owners(base,base,(sid,))):
            continue
        report(progress,None,f'Tracing sample {sid} in the mixed musical-detail cues')
        mixed = CueMix(sid, base.prepared, base.events, spans, base, settings, runs=runs)
        if not any(reads for _,reads,_,_ in mixed.slots):
            continue
        for role, residual in residuals.items():
            delta = _project(mixed,residual,len(packet.pcm))
            power = float(np.dot(delta, delta))
            if power:
                projected[role].append((power,sid,delta,mixed))
    finalists = defaultdict(list)
    for role, entries in projected.items():
        for _, sid, delta, mixed in sorted(entries,key=lambda r:-r[0])[:2*depth+1]:
            packet = base.prepared[sid]
            report(progress,None,f'Refitting sample {sid} to the {role} residual')
            active = [i for i,(_,reads,_,_) in enumerate(mixed.slots)
                      if reads and watch.baseline[spans[i]][role] is not None]
            if not active:
                continue
            def score(candidate):
                clips = mixed.pcm8(candidate,indices=active)
                return np.mean([watch.cues[spans[i]].losses(clip)[role] for i,clip in zip(active,clips)])
            original_loss = score(packet)
            if isinstance(packet.trace_book,SectionBook):
                trials = _trace_refit(packet, delta, depth)
            else:
                trials = (_fixed_points(packet,packet.pcm + scale*delta) for scale in (.5,1.))
            for candidate in trials:
                if candidate.packed == packet.packed:
                    continue
                improvement = original_loss-score(candidate)
                if improvement > 0.:
                    finalists[role].append((improvement,sid,candidate))
    seen = set()
    ordered = [sorted(finalists[role],key=lambda r:-r[0])[:3*depth] for role in ('tone','attack')]
    for i in range(max(map(len,ordered))):
        for role, rows in zip(('tone','attack'),ordered):
            if i >= len(rows):
                continue
            _, sid, packet = rows[i]
            key = sid, packet.packed
            if key not in seen:
                seen.add(key)
                bank = base.prepared.copy()
                bank[sid] = packet
                yield Rewrite(f'Refit sample {sid} to mixed {role} detail', 'musical_detail', (sid,),
                              bank,base.events,base.sample_settings,0,False)


def excerpt_proposals(mod, base, settings, evaluate, depth, progress=None):
    """Refit frequently used long excerpt packets under local waveform-error constraints."""
    if getattr(evaluate, 'detail_seed', None) is None or base.report.get('joint_event_schedule'):
        # A virtual packet with changed start/division need not align with the
        # original MOD header slot. The in-mix adjoint above handles those.
        return
    stop = len(evaluate.original)
    runs = _voice_runs(base.events,base.prepared,base.report['samples_per_frame'],stop)
    exposure = np.zeros(len(base.prepared))
    for voice in runs:
        ends = [v.start for v in voice[1:]] + [stop]
        for v,end in zip(voice,ends):
            if v.gain and v.step:
                sample = base.prepared[v.sid]
                audible = end-v.start
                if sample.loop_start == len(sample.pcm):
                    audible = min(audible,max(0,((len(sample.pcm)<<16)-v.phase+v.step-1)//v.step))
                exposure[v.sid] += audible
    eligible = [sid for sid,packet in enumerate(base.prepared) if sid and exposure[sid]
                and isinstance(packet.trace_book,SectionBook) and len(packet.pcm)>=4096
                and not any((base.sample_settings[sid-1].locked,base.sample_settings[sid-1].mute,
                             base.sample_settings[sid-1].force_codec,base.sample_settings[sid-1].trace_reuse))]
    for sid in sorted(eligible,key=lambda i:-exposure[i])[:2*depth+1]:
        packet = base.prepared[sid]
        report(progress,None,f'Fitting sustained detail in long sample {sid}')
        clean = _source_for_packet(mod,sid,settings,packet,base.sample_settings[sid-1]).astype(np.int8)
        current = packet.pcm.astype(np.int8)
        # The reference is in original sample-point order. Use its actual
        # tracker playback rate on the longest held part to place FFT bands.
        notes = [(v.step,end-v.start) for voice in runs for v,end in
                 zip(voice,[q.start for q in voice[1:]]+[stop]) if v.sid==sid and v.gain and v.step]
        step = max(notes,key=lambda row:row[1])[0]
        cue = DetailCue(clean,max(161.,evaluate.rate*step/(1<<16)))
        old = cue.losses(current)
        for role in ('tone','attack'):
            if old[role] is None:
                continue
            delta = cue.correction(current,role)
            ranked = []
            for trial in _trace_refit(packet,delta,depth,original=clean):
                losses = cue.losses(trial.pcm.astype(np.int8))
                if losses[role] < old[role]:
                    ranked.append((losses[role],trial))
            if ranked:
                bank = base.prepared.copy()
                bank[sid] = min(ranked,key=lambda row:row[0])[1]
                yield Rewrite(f'Refit sample {sid} {role} selectors with source error bounds','musical_detail',
                              (sid,),bank,base.events,base.sample_settings,0,False)


def complementary_proposals(base, singles, before, depth):
    """Predict complementary error changes, then let the complete render test each bundle."""
    original = np.asarray(before,dtype=float)
    measured = [(move,np.asarray(errors)-original) for move,errors in singles]
    if len(measured)<2:
        return
    # Each axis is on a different physical scale. Candidate order uses
    # empirical relative ranks per axis. The acceptance test uses all raw axes.
    candidates = []
    for count in (2,3):
        for group in combinations(measured,count):
            moves,changes = zip(*group)
            owners = [m.instruments[0] for m in moves]
            if len(set(owners)) != count:
                continue
            changes = np.asarray(changes)
            if np.any((changes>0).all(axis=0)):
                continue
            candidates.append((moves,changes.sum(axis=0)))
    if not candidates:
        return
    predictions = np.stack([err for _,err in candidates])
    ranks = np.stack([np.searchsorted(np.sort(col),col) for col in predictions.T],axis=1)
    by_merit = sorted(range(len(candidates)),key=lambda i:(int(np.count_nonzero(predictions[i]>0)),
                      int(ranks[i].max()), len(candidates[i][0])))
    for i in by_merit[:5*depth]:
        moves, _ = candidates[i]
        bank = base.prepared.copy()
        owners = tuple(m.instruments[0] for m in moves)
        for sid,move in zip(owners,moves):
            bank[sid] = move.prepared[sid]
        yield Rewrite('Pair musical refits ' + ', '.join(str(i) for i in owners),
                      'musical_detail',owners,bank,base.events,base.sample_settings,0,False)
