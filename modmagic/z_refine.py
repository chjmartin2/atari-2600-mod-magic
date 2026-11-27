"""Fit sample rate, precision and gain together using instrument-balanced mix cues.

Only the shortlist uses short cues. Every retained edit is packed, rendered with
continuous DAC history, and compared with the full original mix by standard Z.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
from itertools import chain
import math
import os
import time

import numpy as np

from .convert import Prepared, SampleSettings, prepare, schedule_voice_events
from . import sample_codec
from .presence_metric import PresenceReference
from .progress import report
from .z_encoder import CandidateDoesNotFit, _source_for_packet
from .z_refine_cues import CueMix, changed_ticks, cue_spans
from .z_scoring import StandardSongScorer


@dataclass(eq=False)
class Edit:
    sid: int
    option: SampleSettings
    sample: Prepared
    extra: int
    presence: float = 0.
    local_z: float = 0.
    rank: float = 0.
    method: str = 'rate/precision/gain'
    layout_neutral: bool = False
    page_allocation: bool = False
    page_gain: float = 0.

    def describe(self):
        result=dict(instrument=self.sid,codec=self.option.codec,bits=self.option.bits,
                    divide=self.sample.divide,gain=self.option.gain,estimated_byte_change=self.extra,
                    method=self.method)
        if self.page_allocation:
            result['estimated_page_gain']=self.page_gain
        return result


def _power(x):
    return float(np.mean(np.square(x,dtype=np.float64))) if len(x) else 0.


def _proposals(mod, timeline, settings, base, sid, weak, depth, progress):
    current = base.prepared[sid]
    opt = base.sample_settings[sid-1]
    source = mod.samples[sid-1]
    # Prefer real adjacent divisors: /5 and /6 can have very different
    # stop bands when their outputs feed a four-bit sample quantizer.
    divisors = {1, 2, current.divide, max(1,current.divide-1), min(16,current.divide+1),
                max(1,current.divide//2), min(16,2*current.divide)}
    if depth>1:
        divisors.update((3,4,max(1,current.divide-2),min(16,current.divide+2)))
    if depth>2:
        divisors.update(range(1,17))
    seen={(current.bits,current.divide,current.loop_start,len(current.pcm),current.packed)}
    for d in sorted(divisors):
        for codec,bits in (('pcm',4),('pcm',8),('vq16',8)):
            if opt.force_codec and opt.codec != codec:
                continue
            gains = (1.,)
            if d==1 and codec=='pcm' and bits==4 and weak:
                gains=(1.,1.125,.5,.75,1.25,.875,.25)
            elif d in (1,current.divide) and (bits==current.bits or weak or depth>1):
                gains=(1.,.875,1.125)
            for scale in gains:
                option=replace(opt,codec=codec,bits=bits,divide=d,gain=min(4.,opt.gain*scale))
                try:
                    if codec=='vq16' and option.vq_usage:
                        from .playback_analysis import prepare_for_song
                        sample=prepare_for_song(mod,timeline,settings,base.sample_settings,sid-1,option,progress)
                    else:
                        sample=prepare(source,option,settings.filter)
                except ValueError as exc:
                    if '65,535 points' in str(exc):
                        continue
                    raise
                if len(sample.packed)>32768:
                    continue
                key=(sample.bits,sample.divide,sample.loop_start,len(sample.pcm),sample.packed)
                if key in seen:
                    continue
                seen.add(key)
                if option.codec=='vq16' and sample.bits==8:
                    option=replace(option,codec='pcm',bits=8)
                yield Edit(sid,option,sample,len(sample.packed)-len(current.packed))


def _shape(sample):
    return len(sample.pcm),sample.loop_start,sample.divide


def _feedback_pcm4(source):
    """Carry part of the sample quantization error into the following stored point."""
    levels=np.clip(np.asarray(source,dtype=np.float64)/16,-8,7)
    quantized=np.empty(len(levels),np.int16)
    error=0.
    for i,point in enumerate(levels.tolist()):
        value=point+.65*error
        code=max(-8,min(7,math.floor(value+.5)))
        quantized[i]=16*code
        error=value-code
    return quantized


def _fixed_points(current, target):
    """Keep the exact ROM sample geometry. VQ reuses its existing shared dictionary."""
    n=len(current.pcm)
    if current.bits==8:
        pcm=np.clip(np.rint(target),-128,127).astype(np.int8)
        return replace(current,pcm=pcm.astype(np.int16),packed=pcm.tobytes())
    if current.bits==4:
        code=np.clip(np.rint(target/16.)+8,0,15).astype(np.uint8)
        pcm=(code.astype(np.int16)-8)*16
        if n%2:code=np.append(code,np.uint8(8))
        return replace(current,pcm=pcm,packed=(code[::2]|(code[1::2]<<4)).tobytes())
    shapes=np.frombuffer(current.packed[:256],np.int8).astype(np.int16).reshape(16,16)
    dictionary=((shapes[None,:,:]*np.arange(1,17)[:,None,None])>>4).reshape(256,16).astype(np.float64)
    blocks=np.pad(target,(0,-n%16)).reshape(-1,16)
    codes=np.frombuffer(current.packed[256:],np.uint8).copy()
    norms=np.sum(dictionary**2,axis=1)
    for i in range(0,len(codes),256):
        part=blocks[i:i+256]
        errors=norms[None,:]-2*part@dictionary.T
        if n%16 and i+len(part)==len(codes):
            # The suffix of the last block is never read by the cartridge.
            tail=dictionary[:,:n%16]
            errors[-1]=np.sum(tail**2,axis=1)-2*part[-1,:n%16]@tail.T
        best=errors.argmin(axis=1)
        idx=np.arange(len(part))
        old=codes[i:i+len(part)]
        # Keep existing selector bytes on exact ties (especially silence).
        codes[i:i+len(part)]=np.where(errors[idx,best]<errors[idx,old],best,old)
    packed=current.packed[:256]+codes.tobytes()
    return replace(current,packed=packed,pcm=sample_codec.decode(packed,n))


def _fixed_edits(mod,settings,base,sid,mixed,original,rate,depth,stats,progress,section_curves):
    sm=base.prepared[sid]
    from .section_trace import SectionBook
    if isinstance(sm.trace_book,SectionBook):
        if not settings.trace_sections:
            return
        from .z_section_refine import section_selector_proposals
        from .z_section_allocate import section_context_proposals
        option=base.sample_settings[sid-1]
        source=_source_for_packet(mod,sid,settings,sm,option)
        for label,revised in section_selector_proposals(sm,source,depth):
            yield Edit(sid,option,revised,0,method=label,layout_neutral=True)
        allocation_stats={}
        curve={}
        for label,revised in section_context_proposals(sm,source,sid,base,settings,original,rate,
                                                       depth,stats=allocation_stats,progress=progress,rate_curve=curve):
            change=len(revised.packed)-len(sm.packed)
            yield Edit(sid,option,revised,change,method=label,layout_neutral=change==0,page_allocation=True)
        if allocation_stats:
            stats.setdefault('section_allocations',{})[sid]=allocation_stats
        if curve:
            section_curves[sid]=curve
        return
    if sm.bits not in (4,8,16):
        return
    option=base.sample_settings[sid-1]
    points=sm.pcm.astype(np.float64)
    correction=mixed.correction(sm,original)
    targets=[('mixed residual 0.45',points+.45*correction),('mixed residual 0.95',points+.95*correction)]
    if sm.bits in (4,16):
        clean=_source_for_packet(mod,sid,settings,sm,option).astype(np.float64)
    if sm.bits==4:
        targets.append(('PCM4 sample error feedback',_feedback_pcm4(clean)))
    if sm.bits==16:
        # A retrained VQ bank often costs 256 extra bytes when other voices use
        # the old bank. Refitting selectors alone preserves shared placement.
        for factor in (.875,1.,1.125):
            targets.append((f'fixed dictionary ×{factor:g}',clean*factor))
        shared=any(i!=sid and p.bits==16 and p.packed[:256]==sm.packed[:256]
                   for i,p in enumerate(base.prepared))
        if not shared:
            from .z_refine_vq import refit_shapes
            for label,revised in refit_shapes(sm,clean):
                yield Edit(sid,option,revised,0,method=label,layout_neutral=True)
    for label,target in targets:
        revised=_fixed_points(sm,target)
        if revised.packed!=sm.packed:
            yield Edit(sid,option,revised,0,method=label,layout_neutral=True)


def _estimated_delta(base, sid, proposed):
    """Account for VQ dictionaries already shared by other instruments."""
    current=base.prepared[sid]
    current_bank=current.packed[:256] if current.bits==16 else None
    proposed_bank=proposed.packed[:256] if proposed.bits==16 else None
    extra=len(proposed.packed)-len(current.packed)
    if current_bank!=proposed_bank:
        held={p.packed[:256] for i,p in enumerate(base.prepared) if i!=sid and p.bits==16}
        if current_bank in held:extra+=256
        if proposed_bank in held:extra-=256
    return extra


def _balanced(values):
    # Each cue has a vote. Longer and louder notes do not receive more votes.
    return .75*float(np.mean(values))+.25*float(max(values))


def _screen(mod, timeline, settings, base, evaluate, sid, spans, weak, depth, stats, progress, section_curves=None):
    current=base.prepared[sid]
    cues=[PresenceReference(evaluate.original[a:b],evaluate.rate) for a,b in spans]
    zcues=[StandardSongScorer(evaluate.original[a:b],evaluate.rate) for a,b in spans]
    maps={}
    def make_map(sample):
        key=_shape(sample)
        if key not in maps:
            prepared=base.prepared.copy()
            prepared[sid]=sample
            events=base.events if key==_shape(current) else schedule_voice_events(timeline,prepared,settings)[0]
            maps[key]=CueMix(sid,prepared,events,spans,base,settings)
        return maps[key]
    # Each cue owns its native reference. Submitting only short, independent
    # cues keeps the long DTW comparison free to use its own OpenMP workers.
    workers = min(len(spans), 4, os.cpu_count() or 1)
    pool = ThreadPoolExecutor(workers, thread_name_prefix='mod-cue') if workers > 1 else None
    def scores(scorers,clips):
        if pool is None:
            return _balanced([s.score(c) for s,c in zip(scorers,clips)])
        jobs = [pool.submit(s.score, clip) for s, clip in zip(scorers, clips)]
        return _balanced([job.result() for job in jobs])
    try:
        base_clips=make_map(current).pcm8(current)
        base_presence=scores(cues,base_clips)
        base_z=scores(zcues,base_clips)
        proposals=[]
        fixed=_fixed_edits(mod,settings,base,sid,make_map(current),evaluate.original,evaluate.rate,
                           depth,stats,progress,section_curves if section_curves is not None else {})
        edits=chain(fixed,_proposals(mod,timeline,settings,base,sid,weak,depth,progress))
        seen={(current.bits,current.divide,len(current.pcm),current.packed)}
        for edit in edits:
            signature=(edit.sample.bits,edit.sample.divide,len(edit.sample.pcm),edit.sample.packed)
            if signature in seen:continue
            seen.add(signature)
            edit.extra=_estimated_delta(base,sid,edit.sample)
            edit.layout_neutral=(edit.layout_neutral or (edit.extra==0 and current.bits==edit.sample.bits
                                 and _shape(current)==_shape(edit.sample) and
                                 (current.bits!=16 or current.packed[:256]==edit.sample.packed[:256])))
            try:
                clips=make_map(edit.sample).pcm8(edit.sample)
            except ValueError as exc:
                if str(exc).endswith('loop is too short for this pitch/downsampling setting.'):
                    continue
                raise
            edit.presence=scores(cues,clips)
            proposals.append(edit)
        stats['presence_proposals']+=len(proposals)
        stats['presence_cue_scores']+=len(cues)*(1+len(proposals))
        stats['cue_geometries']+=len(maps)
        if not proposals:
            return [],[]
        # Keep low-cost options for exchanging bytes between instruments and
        # near-native reconstructions that may fix a missing instrument. This
        # prevents a single ranking from eliminating an entire codec family.
        by_presence=sorted(proposals,key=lambda e:(e.presence,e.extra))
        preselected=by_presence[:4+depth]
        preselected += [e for e in by_presence if e.layout_neutral][:3+depth]
        free=32768-base.report['used_bytes']
        preselected += [e for e in by_presence if e.extra<=free][:3+depth]
        low_cost=sorted((e for e in proposals if e.extra<0),
                        key=lambda e:((e.presence-base_presence)/-e.extra,e.extra))
        preselected+=low_cost[:2]
        for typ in (4,8,16):
            family=[e for e in by_presence if e.sample.bits==typ]
            if family:preselected.append(family[0])
        # Each page allocation was already compared across many different
        # occurrences inside the sample. A few note-onset cues alone may
        # overlook a voice buried in a sustained, sampled passage.
        pages=stats.get('section_allocations',{}).get(sid,{}).get('proposals',{})
        for e in proposals:
            if e.page_allocation:
                predicted=pages.get(hashlib.sha256(e.sample.packed).hexdigest(),{})
                e.page_gain=predicted.get('predicted_gain',0.)
                preselected.append(e)
        # Native-rate PCM4 at unity and ±1/8 can restore a formerly absent
        # voice even if dither or section context obscures its local ranking.
        if weak:
            preselected += [e for e in proposals if e.sample.bits==4 and e.sample.divide==1
                            and e.option.gain in (base.sample_settings[sid-1].gain,
                                                 min(4.,base.sample_settings[sid-1].gain*1.125))]
        if len(evaluate.original)/evaluate.rate<80:
            preselected += [e for e in proposals if e.option.gain==base.sample_settings[sid-1].gain
                            and e.sample.divide in (1,2)]
        candidates=list(dict.fromkeys(preselected))
        for edit in candidates:
            clips=make_map(edit.sample).pcm8(edit.sample)
            edit.local_z=scores(zcues,clips)
            # Fractions express changes within this instrument's own cues.
            p=(edit.presence-base_presence)/max(.035,base_presence)
            z=(edit.local_z-base_z)/max(.004,base_z)
            edit.rank=.55*p+.45*z
        stats['local_z_proposals']+=len(candidates)
        stats['local_z_cue_scores']+=len(zcues)*(1+len(candidates))
        donors=sorted((e for e in candidates if e.extra<0),key=lambda e:(e.rank/-e.extra,e.extra))
        return sorted(candidates,key=lambda e:(e.rank,e.extra)),donors[:2]
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        for z in zcues:z.close()


def _assemble(base, edits, build):
    prepared=base.prepared.copy()
    options=base.sample_settings.copy()
    for edit in edits:
        prepared[edit.sid]=edit.sample
        options[edit.sid-1]=edit.option
    result=build(prepared,options)
    if len(result.rom)!=32768 or result.report['used_bytes']>32768:
        raise ValueError('Refinement requires a valid 32 KiB cartridge.')
    return result


def _whole_limit(seconds, depth):
    # The unrestricted whole-song DTW cost grows quadratically in duration.
    # Short songs can afford direct checks across more instruments and codecs.
    return round((7+40*min(1.,75/max(seconds,1.))**1.4)*(1+.65*(depth-1)))


def _fidelity_branch(mod, incoming, incumbent, candidates, build, evaluate, stats, progress, depth, on_incumbent=None):
    """Retain several quality/byte tradeoffs while allocating a short song."""
    initial_z=stats['starting_distance']
    initial_presence=stats['starting_presence']
    lanes=[(incoming,initial_z,initial_presence)]
    limit=min(140,9*len(candidates)*depth)
    whole=0
    visited={}
    best=incumbent

    def audition(start,edit,stage):
        nonlocal best,whole
        stats['build_attempts']+=1
        report(progress,None,f'Testing {stage} · instrument {edit.sid}')
        try:
            trial=_assemble(start,[edit],build)
        except CandidateDoesNotFit:
            stats['infeasible_builds']+=1
            return None
        digest=hashlib.sha256(trial.rom).digest()
        if digest in visited:
            return visited[digest]
        visited[digest]=None
        presence=float(evaluate.presence(trial))
        log=dict(stage=stage,edits=[edit.describe()],presence=presence,
                 used_bytes=trial.report['used_bytes'])
        stats['trials'].append(log)
        if not evaluate.presence_accepts(presence,initial_presence) or not evaluate.preserves(incoming,trial):
            stats['presence_vetoes']+=1
            log['veto']='cue preservation or active-instrument silence'
            return None
        z=float(evaluate(trial,stage,()))
        if not math.isfinite(z) or not 0<=z<=1:
            raise ValueError('Invalid full-song Zimtohrli score.')
        whole+=1
        stats['whole_proposals']+=1
        log['distance']=z
        state=(trial,z,presence)
        if ((z,presence,trial.report['used_bytes']) < (best[1],best[2],best[0].report['used_bytes'])
                and evaluate.preserves(best[0],trial)):
            best=state
            if on_incumbent:on_incumbent(trial)
            stats['accepted'].append(log)
        if z<=initial_z*1.035:
            visited[digest]=state
        return visited[digest]

    by_instrument={}
    for sid in candidates:
        opts=incoming.sample_settings[sid-1]
        rows=[e for e in candidates[sid] if e.method=='rate/precision/gain' and e.option.gain==opts.gain and
              ((e.sample.divide==1 and e.sample.bits in (4,8,16)) or
               (e.sample.divide==2 and e.sample.bits==8))]
        # The codec, precision and rate define a branch. Multiple source
        # fits for the same branch were already auditioned in the main path.
        choices={(e.sample.bits,e.sample.divide):e for e in rows}
        by_instrument[sid]=tuple(choices.values())

    # Consider the largest instruments first so that retaining/surrendering a
    # large sample budget is an explicit choice early in each allocation path.
    size_limit=min(limit,6*len(candidates)*depth)
    for sid in sorted(candidates,key=lambda i:-len(mod.samples[i-1].pcm)):
        if whole>=size_limit:break
        states=lanes.copy()
        for start,_,_ in lanes:
            for edit in by_instrument[sid]:
                if whole>=size_limit:break
                state=audition(start,edit,'alternative allocation')
                if state is not None:
                    states.append(state)
        quality=min(states,key=lambda s:(s[1],s[2],s[0].report['used_bytes']))
        thrift=min(states,key=lambda s:(s[0].report['used_bytes'],s[1],s[2]))
        # Preserve two middle points on the quality/size frontier. This gives
        # a sample that saves 1 KiB a chance against an option with only a tiny
        # immediate Z advantage. These weights choose what to explore; they
        # never modify the objective or the final acceptance rules.
        lanes=[quality]
        for slope in (.125,.5):
            def cost(state):
                byte_fraction=state[0].report['used_bytes']/32768
                return (state[1]+slope*initial_z*byte_fraction,state[2])
            balanced=min(states,key=cost)
            if all(balanced is not s for s in lanes):
                lanes.append(balanced)
        if all(thrift is not s for s in lanes):
            lanes.append(thrift)
    # Revisit the same native choices in tracker-opportunity order. An early,
    # tiny change in one short sound can rule out a better later combination.
    # This path delays such changes; its final global promotion has no margin.
    if len(candidates)>=3:
        path=(incoming,initial_z,initial_presence)
        def opportunity(sid):
            return math.log1p(len(mod.samples[sid-1].pcm))*math.log1p(len(evaluate._segments[sid]))
        for sid in sorted(candidates,key=opportunity,reverse=True):
            if whole>=limit:break
            next_path=path
            for edit in by_instrument[sid]:
                if whole>=limit:break
                state=audition(path[0],edit,'tracker opportunity allocation')
                if state is not None and state[1]<next_path[1]:
                    next_path=state
            if next_path[1]<path[1]-.001*initial_z:
                path=next_path
    stats['whole_proposal_limit']+=limit
    stats['alternative_allocation_whole']=whole
    return best


def refine_z(mod, timeline, settings, champion, *, build, evaluate, progress=None, depth=1, on_incumbent=None):
    """Search a legal incumbent. Never promote worse whole-song Z or cue preservation."""
    if not 1<=depth<=4 or len(champion.rom)!=32768 or champion.report['used_bytes']>32768:
        raise ValueError('Expected a 32 KiB incumbent and depth from 1 to 4.')
    started=time.monotonic()
    incoming=champion
    start_whole_calls=getattr(evaluate,'whole_evaluations',None)
    initial_z=best_z=float(evaluate(champion,'refinement baseline',()))
    initial_presence=best_presence=float(evaluate.presence(champion))
    seconds=len(evaluate.original)/evaluate.rate
    limit=_whole_limit(seconds,depth)
    stats=dict(starting_distance=initial_z,starting_presence=initial_presence,
               presence_proposals=0,local_z_proposals=0,cue_geometries=0,build_attempts=0,
               presence_cue_scores=0,local_z_cue_scores=0,
               infeasible_builds=0,whole_proposals=0,presence_vetoes=0,duplicate_roms=0,
               whole_proposal_limit=limit,accepted=[],trials=[])
    segments=evaluate._segments
    candidates={}
    section_curves={}
    donors=[]
    weak=set()
    silent=set()
    source_timeline=getattr(build,'timeline',timeline)
    profile_timeline=changed_ticks(source_timeline)
    if hasattr(profile_timeline,'ticks'):
        stats['original_tracker_ticks']=len(source_timeline.ticks)
        stats['distinct_tracker_ticks']=len(profile_timeline.ticks)
    for sid,option in enumerate(champion.sample_settings,1):
        if option.locked or option.mute or option.trace_reuse or not segments.get(sid):
            continue
        sample=champion.prepared[sid]
        if option.force_codec and option.codec not in ('pcm','vq16') and sample.trace_book is None:
            continue
        source=mod.samples[sid-1]
        if option.gain==0 or not len(source.pcm) or not np.any(source.pcm):
            continue
        source_end=source.loop_end if option.preserve_loop and source.loop_end>source.loop_start else len(source.pcm)
        source_end=min(source_end,option.trim or source_end,option.tail_limit or source_end)
        if _power(sample.pcm)<.35*_power(source.pcm[:source_end])*option.gain**2:
            weak.add(sid)
            if not np.any(sample.pcm):
                silent.add(sid)
        spans=cue_spans(segments[sid],len(evaluate.original),evaluate.rate,
                        limit=6 if sid in weak else min(5,2+depth))
        report(progress,None,f'Screening instrument {sid} at {len(spans)} mixed cues')
        edits,compact=_screen(mod,profile_timeline,settings,champion,evaluate,sid,spans,
                              sid in weak,depth,stats,progress,section_curves)
        if edits:candidates[sid]=edits
        donors.extend(compact)
    stats['screen_seconds']=round(time.monotonic()-started,3)
    stats['attenuated_instruments']=sorted(weak)
    stats['silent_instruments']=sorted(silent)
    seen={hashlib.sha256(champion.rom).digest()}

    def challenge(edits,stage):
        nonlocal champion,best_z,best_presence
        if stats['whole_proposals']>=limit or stats['build_attempts']>=4*limit+len(candidates):
            return 'limit'
        stats['build_attempts']+=1
        report(progress,None,f'Packing {stage} · instruments '+','.join(str(e.sid) for e in edits))
        try:
            trial=_assemble(champion,edits,build)
        except CandidateDoesNotFit:
            stats['infeasible_builds']+=1
            return 'overflow'
        key=hashlib.sha256(trial.rom).digest()
        if key in seen:
            stats['duplicate_roms']+=1
            return 'duplicate'
        seen.add(key)
        presence=float(evaluate.presence(trial))
        log=dict(stage=stage,edits=[e.describe() for e in edits],presence=presence,
                 used_bytes=trial.report['used_bytes'])
        stats['trials'].append(log)
        if not evaluate.presence_accepts(presence,initial_presence) or not evaluate.preserves(champion,trial):
            stats['presence_vetoes']+=1
            log['veto']='cue preservation or active-instrument silence'
            return 'presence'
        distance=float(evaluate(trial,'full-song refinement',()))
        if not math.isfinite(distance) or not 0<=distance<=1:
            raise ValueError('Invalid full-song Zimtohrli score.')
        stats['whole_proposals']+=1
        log.update(distance=distance)
        if (distance,presence,trial.report['used_bytes']) >= (best_z,best_presence,champion.report['used_bytes']):
            return 'declined'
        champion,best_z,best_presence=trial,distance,presence
        if on_incumbent:on_incumbent(champion)
        stats['accepted'].append(log)
        return 'accepted'

    # Start with packets that currently contribute no sound at all. Otherwise a
    # joint, marginal improvement elsewhere can spend the space or change the
    # mix before a genuinely missing voice has a chance to be heard at full rate.
    for sid in sorted(silent,key=lambda i:candidates[i][0].rank if i in candidates else math.inf):
        gain=incoming.sample_settings[sid-1].gain
        for factor in (1.125,1.):
            native=next((e for e in candidates.get(sid,()) if e.sample.bits==4 and e.sample.divide==1
                         and e.option.gain==min(4.,gain*factor)),None)
            if native is not None:
                challenge([native],'restore silent instrument')
    if len(section_curves)>1:
        from .z_section_allocate import combine_section_curves
        # Keep each donor near its own same-size mixed-page improvement. A
        # single global byte budget otherwise tends to favor the most active
        # passages at the expense of a quieter voice in another sampled clip.
        free = 32768 - incoming.report['used_bytes']
        for available, reserve in dict.fromkeys(((free, 0), (0, 0), (0, 64))):
            revised=combine_section_curves(section_curves, reserve_bytes=reserve, available_bytes=available)
            bundle=[Edit(sid,incoming.sample_settings[sid-1],sm,_estimated_delta(incoming,sid,sm),
                         method='protected shared section allocation')
                    for sid,sm in sorted(revised.items())]
            outcome = challenge(bundle,'shared section allocation') if bundle else 'empty'
            if outcome in ('accepted', 'limit') or (not available and outcome != 'overflow'):
                break
    # A Trace packet may contain an entire premixed passage. Reserve whole
    # comparisons for the packet occupying the largest part of the ROM and for
    # the biggest predicted recoveries across other played pages.
    page_edits={i:[e for e in rows if e.page_allocation] for i,rows in candidates.items()}
    page_edits={i:rows for i,rows in page_edits.items() if rows}
    if page_edits:
        largest=max(page_edits,key=lambda i:len(incoming.prepared[i].packed))
        top=lambda rows:min(rows,key=lambda e:(-e.page_gain,e.rank,e.extra))
        preferred=top(page_edits[largest])
        priority=[preferred]
        alternates=[e for e in page_edits[largest] if e is not preferred]
        if alternates:
            priority.append(min(alternates,key=lambda e:e.rank))
        priority.extend(sorted((top(rows) for rows in page_edits.values()),key=lambda e:(-e.page_gain,e.rank)))
        for edit in list(dict.fromkeys(priority))[:max(3,limit//3)]:
            challenge([edit],'mixed page allocation')
    # A few joint candidates permit complementary edits to beat an incumbent
    # even when neither edit would survive a greedy individual challenge.
    free=32768-champion.report['used_bytes']
    first=sorted((rows[0] for rows in candidates.values()),key=lambda e:e.rank)
    if len(first)>1:
        challenge(first[:2],'joint')
    if len(first)>3:
        challenge(first[:4],'joint')
    # Explicitly audition recovered at-rate waveforms before spending the
    # remaining expensive whole comparisons on precision/rate adjustments.
    queue=[]
    for sid in sorted(weak,key=lambda i:candidates[i][0].rank if i in candidates else math.inf):
        rows=candidates.get(sid,())
        gain=incoming.sample_settings[sid-1].gain
        for factor in (1.125,1.):
            queue.extend(e for e in rows if e.sample.bits==4 and e.sample.divide==1
                         and e.option.gain==min(4.,gain*factor))
    # Spend some early auditions on feasible, same-size variants. Otherwise
    # a nearly full ROM can exhaust its build budget on larger dictionaries
    # before a single legal selector refit ever reaches the full scorer.
    neutral=[next((e for e in rows if e.layout_neutral),None) for rows in candidates.values()]
    queue.extend(sorted((e for e in neutral if e is not None),key=lambda e:e.rank)[:max(4,limit//3)])
    viable=[next((e for e in rows if e.extra<=free),None) for rows in candidates.values()]
    queue.extend(sorted((e for e in viable if e is not None),key=lambda e:e.rank))
    # First opportunity for every instrument, then the next-ranked option.
    for rank in range(max(map(len,candidates.values()),default=0)):
        row=sorted((items[rank] for items in candidates.values() if len(items)>rank),
                   key=lambda e:(e.rank,e.extra))
        queue.extend(row)
    donors.sort(key=lambda e:(e.rank/max(1,-e.extra),e.extra))
    for edit in dict.fromkeys(queue):
        if stats['whole_proposals']>=limit or stats['build_attempts']>=4*limit+len(candidates):
            break
        state=challenge([edit],'instrument')
        if state=='overflow' and edit.extra>0:
            # Rebuild real pairs, since shared dictionaries, decoder changes
            # and reclaimed ROM gaps can invalidate payload-only arithmetic.
            choices=[e for e in donors if e.sid!=edit.sid and e.extra<0]
            choices.sort(key=lambda e:(e.extra+edit.extra>32768-champion.report['used_bytes'],
                                       e.rank/-e.extra))
            for donor in choices[:1+depth]:
                if challenge([edit,donor],'byte exchange')!='overflow':
                    break
    if seconds<=90 and len(candidates)>=3:
        champion,best_z,best_presence=_fidelity_branch(mod,incoming,(champion,best_z,best_presence),
                                                        candidates,build,evaluate,stats,progress,depth,on_incumbent)
    stats.update(starting_distance=initial_z,distance=best_z,starting_presence=initial_presence,
                 presence=best_presence,starting_bytes=incoming.report['used_bytes'],
                 occupied_bytes=champion.report['used_bytes'],seconds=round(time.monotonic()-started,3))
    if start_whole_calls is not None:
        stats['uncached_whole_distances']=evaluate.whole_evaluations-start_whole_calls
    audit=dict(incoming.report.get('z_optimization',{}),distance=best_z,
               occupied_bytes=champion.report['used_bytes'])
    return replace(champion,report={**champion.report,'z_optimization':audit,'z_refinement':stats,
                                   'song_zimtohrli_dtw_distance':best_z})
