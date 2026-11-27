"""Select instrument encodings under a cartridge budget and compare their mixed playback.

The fidelity limits use scheduled source-sample reads. OpenMPT mode measures each
decoded packet inside a fixed four-voice cue, then measures complete fitted mixes.
"""
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math
from weakref import WeakKeyDictionary
import numpy as np
from .arm_player import EVENTS
from .convert import _build_rom, plan_rom, prepare, trace_layout
from .optimize import quality_metrics
from .audio import sample_rate
from .progress import WorkUnits, report
from .playback_analysis import PlaybackAnalysis, metadata, playback_option
from .sample_codec import FORMAT as VQ16_FORMAT
from .song_snr import AUDIBLE_BAND, FULL_BAND, OBJECTIVES, SongReference, render_plan
from .trace_codec import TRACE_FORMATS, TRANSFORM_HEADER
from .flex_search import depth_for
from .tracker import rom_budget

LIMITS={
    'strict':dict(level=.8,error=.45,spectrum=.4),
    'balanced':dict(level=.6,error=.8,spectrum=.65),
    'aggressive':dict(level=.35,error=1.1,spectrum=.95),
    'best fit':dict(level=0.,error=math.inf,spectrum=math.inf),
}

FORMAT_CHOICES = {
    'PCM 8-bit': ('pcm', 8), 'PCM 4-bit': ('pcm', 4), 'VQ16 shapes': ('vq16', 8),
    'Native /1': ('native', 8), 'Trace24': ('trace24', 8), 'Flexible Trace': ('traceflex', 8),
}

ZIMTOHRLI = 'zimtohrli'
PRESENCE_Z = 'zimtohrli-presence'
FIT_OBJECTIVES = {PRESENCE_Z:'Minimize whole-song Z and protect instrument presence',
                  **OBJECTIVES, ZIMTOHRLI:'Minimize whole-mix Zimtohrli distance'}


def usage_profiles(timeline,settings):
    """Time-weighted actual pitch/gain contexts, including excerpt boundaries."""
    contexts=defaultdict(lambda:defaultdict(float));end=settings.end or timeline.duration
    for index,(time,voices) in enumerate(timeline.ticks):
        following=timeline.ticks[index+1][0] if index+1<len(timeline.ticks) else timeline.duration
        duration=max(0,min(end,following)-max(settings.start,time))
        if not duration:continue
        for voice in voices:
            if voice.sample and voice.frequency and voice.volume:
                gain=min(64,max(0,round(voice.volume*settings.gain/4)))
                contexts[voice.sample][(round(voice.frequency,2),gain)]+=duration
    return {sid:sorted(((freq,gain,duration) for (freq,gain),duration in values.items()),
                       key=lambda x:x[2],reverse=True)[:3] for sid,values in contexts.items()}


def _signal(prepared,frequency,rate,count,start=0):
    step=round(frequency/prepared.divide/rate*65536)
    positions=(np.arange(start,start+count,dtype=np.int64)*step)>>16
    n=len(prepared.pcm);loop=prepared.loop_start
    if loop<n:positions=np.where(positions>=n,(positions-loop)%(n-loop)+loop,positions)
    return prepared.pcm[np.minimum(positions,n-1)].astype(float)*(positions<n)


def fidelity(reference,candidate,contexts=(),rate=sample_rate()):
    q=quality_metrics(reference,candidate)
    errors=[];spectra=[];levels=[];dac_errors=[];weights=[]
    for frequency,gain,duration in contexts:
        length=max(64,math.ceil(len(reference.pcm)*reference.divide/frequency*rate))
        count=min(2048,length)
        for start in sorted({0,max(0,(length-count)//2),max(0,length-count)}):
            a=_signal(reference,frequency,rate,count,start)*gain
            b=_signal(candidate,frequency,rate,count,start)*gain
            ac=a-a.mean();bc=b-b.mean();energy=float(np.mean(ac*ac))
            if energy<1:continue
            rms=math.sqrt(energy);levels.append(math.sqrt(float(np.mean(bc*bc)))/rms)
            errors.append(float(np.sqrt(np.mean((a-b)**2)))/rms)
            window=np.hanning(count);fa=np.abs(np.fft.rfft(ac*window));fb=np.abs(np.fft.rfft(bc*window))
            spectra.append(float(np.linalg.norm(fa-fb)/max(1,np.linalg.norm(fa))))
            # Probe several sub-LSB contributions of other voices. This is not
            # full-song mixing, but avoids judging quiet voices at one threshold.
            dac=0.
            for bias in (0,256,512,768):
                qa=np.clip(np.floor((a+bias)/1024)+8,0,15)
                qb=np.clip(np.floor((b+bias)/1024)+8,0,15)
                dac+=float(np.mean((qa-qb)**2))*1024**2/max(energy,1024**2)/4
            dac_errors.append(math.sqrt(dac));weights.append(duration)
    if weights:
        played_error=float(np.average(errors,weights=weights));spectrum=float(np.average(spectra,weights=weights))
        level=min(levels);dac_error=float(np.average(dac_errors,weights=weights))
    else:
        played_error=q['signal_error'];spectrum=q['spectral_error'];level=q['rms_ratio'];dac_error=0.
    level=min(level,q['rms_ratio']) if q['reference_rms']>=1 else 1.
    score=(q['signal_error']+q['attack_error']+q['spectral_error']+
           2*played_error+2*spectrum+dac_error+4*max(0,1-level))
    return dict(score=float(score),level_ratio=float(level),level_db=20*math.log10(max(level,1e-6)),
                signal_error=q['signal_error'],attack_error=q['attack_error'],
                played_error=played_error,spectral_error=spectrum,dac_error=dac_error)


def acceptable(metrics,quality='balanced'):
    limits=LIMITS[quality]
    return (metrics['level_ratio']>=limits['level'] and
            metrics['played_error']<=limits['error'] and
            metrics['spectral_error']<=limits['spectrum'])


@dataclass
class Candidate:
    option: object
    size: int
    metrics: dict
    trace: bool = False


def candidate_for(option, prepared, metrics):
    trace=prepared.bits in TRACE_FORMATS
    flex=prepared.trace_book
    extra=flex.geometry.descriptor_size if flex else 0
    return Candidate(option,len(prepared.packed)-(TRANSFORM_HEADER if trace else 0)+extra,metrics,trace or flex is not None)


def frontier(candidates):
    if any(c.metrics.get('openmpt_values') is not None for c in candidates):
        from .pareto_space import update_frontier
        # A smaller packet may be the only way to fit the ROM. Veto loss of a
        # watched role only when a guard-passing alternative is already affordable.
        def shared_cost(c):
            if not c.trace:
                return None
            o=c.option
            return (o.codec,o.trace_pool,o.locked,o.trace_reuse)
        safe_sizes={}
        for c in candidates:
            if not c.metrics.get('cue_guard_vetoes'):
                group=shared_cost(c)
                safe_sizes[group]=min(c.size,safe_sizes.get(group,math.inf))
        front={}
        seen=set()
        for i,c in enumerate(candidates):
            if c.metrics.get('cue_guard_vetoes') and c.size>=safe_sizes.get(shared_cost(c),math.inf):
                continue
            vector=(*c.metrics['openmpt_values'],c.metrics['score'],c.size)
            if vector not in seen:
                update_frontier(front,i,vector)
                seen.add(vector)
        return [candidates[i] for i in front]
    result=[];best=float('inf')
    for candidate in sorted(candidates,key=lambda c:(c.size,c.metrics['score'])):
        if candidate.metrics['score']<best-1e-9:
            result.append(candidate);best=candidate.metrics['score']
    return result


def allocate(groups,weights,budget):
    """Minimum proxy cost within rounded additive payload costs (8-byte units)."""
    units=max(0,int(budget)//8);dp=np.full(units+1,np.inf);dp[0]=0.;history=[]
    for group,weight in zip(groups,weights):
        following=np.full_like(dp,np.inf);choices=np.full(units+1,-1,dtype=np.int16)
        for j,candidate in enumerate(group):
            size=(candidate.size+7)//8
            if size>units:continue
            values=dp[:units+1-size]+candidate.metrics['score']*weight
            target=following[size:];better=values<target
            target[better]=values[better];choices[size:][better]=j
        history.append(choices);dp=following
    if not np.any(np.isfinite(dp)):return None
    position=int(np.argmin(dp));selected=[]
    for group,choices in zip(reversed(groups),reversed(history)):
        index=int(choices[position]);selected.append(group[index])
        position-=(group[index].size+7)//8
    return list(reversed(selected))


def fit_cartridge(mod,timeline,settings,options,progress=None,quality='balanced',*,
                  formats=None,max_divide=16,objective=PRESENCE_Z,on_candidate=None,
                  playback_spf=None,reference_cues=(),return_bank=False):
    with ExitStack() as resources:
        return _fit_cartridge(mod,timeline,settings,options,progress,quality,formats,max_divide,objective,
                              resources,on_candidate,playback_spf,reference_cues,return_bank)


def _fit_cartridge(mod,timeline,settings,options,progress,quality,formats,max_divide,objective,resources,on_candidate,
                   playback_spf,reference_cues,return_bank):
    if quality not in LIMITS:raise ValueError('Unknown fidelity limit.')
    if objective not in FIT_OBJECTIVES:raise ValueError('Unknown song fitting objective.')
    if type(max_divide) is not int or not 1<=max_divide<=16:
        raise ValueError('Maximum sample reduction must be /1 through /16.')
    constrained=formats is not None or max_divide!=16
    allowed=set(FORMAT_CHOICES.values() if formats is None else formats)
    if not allowed or not allowed.issubset(FORMAT_CHOICES.values()):
        raise ValueError('Select at least one supported sample format.')
    notify=progress
    phase=''
    def overall(fraction,message):
        nonlocal phase
        phase=message
        report(notify,fraction,message)

    def detail(fraction,message):
        text=f'{phase} · {message}'
        if isinstance(message,WorkUnits):
            text=WorkUnits(text,message.completed,message.total,(phase,message.task))
        elif isinstance(phase,WorkUnits):
            text=WorkUnits(text,phase.completed,phase.total,phase.task)
        report(notify,fraction,text)

    if notify is not None:
        # Nested builds restart their fractions at each sample and event pack.
        # Only explicitly scoped counts advance the overall gauge.
        progress=lambda _,message:detail(None,message)
    report(overall,0,'Checking the current cartridge')
    exact=replace(settings,auto_fit=False)
    capacity=rom_budget(settings)
    tier=depth_for(settings.trace_depth)
    profiles=usage_profiles(timeline,settings)
    frequencies=defaultdict(float)
    for _,voices in timeline.ticks:
        for voice in voices:
            if voice.sample:
                frequencies[voice.sample]=max(frequencies[voice.sample],voice.frequency)
    used=sorted(frequencies)
    rate=sample_rate(settings)
    def playable(sid,option):
        sm=metadata(mod.samples[sid-1],playback_option(option,settings))
        loop=len(sm.pcm)-sm.loop_start
        return len(sm.pcm)<=65535 and (not loop or round(frequencies[sid]/option.divide/rate*65536)<loop*65536)

    initial=list(options)
    diagnostics=[]
    for sid in used:
        option=initial[sid-1]
        if option.codec=='auto' and not option.locked:
            option=replace(option,codec='pcm')
        if not option.locked and not playable(sid,option):
            for divide in range(1,17):
                seed=replace(option,codec='pcm',bits=8,divide=divide,force_codec=False)
                if playable(sid,seed):
                    option=seed
                    diagnostics.append(f'Instrument {sid} needed a playable starting rate.')
                    break
        initial[sid-1]=option
    baseline=plan_rom(mod,timeline,exact,initial,True,progress,sections=False)
    comparison=None
    if settings.reference_mode=='openmpt48':
        from .openmpt_output import OpenMPTComparison
        from .openmpt_fit import SamplePassages
        comparison=resources.enter_context(OpenMPTComparison(mod,timeline,settings,progress,
            reference_cues=reference_cues,samples_per_frame=playback_spf,physical_encore=settings.cartridge_target=='tracker'))
        passages=SamplePassages(comparison,timeline,exact,baseline,objective)
        resources.callback(passages.close)

    measured_packets=WeakKeyDictionary()
    def measure(analysis,option,packet):
        signature=(packet.divide,packet.loop_start,sha256(packet.pcm).digest())
        measured=measured_packets.setdefault(analysis,{})
        if signature in measured:
            return measured[signature]
        metrics=analysis.fidelity(option,packet,progress)
        if comparison is not None:
            local=passages.measure(analysis.sid,packet)
            vetoes=[]
            if objective==PRESENCE_Z and local['openmpt_cue_48k'] is not None:
                starting=passages.measure(analysis.sid,baseline[0][analysis.sid])
                for axis,role in ((2,'tone'),(3,'attack')):
                    increase=local['openmpt_values'][axis]-starting['openmpt_values'][axis]
                    if axis not in local['missing_axes'] and increase>.25+1.e-7:
                        vetoes.append(dict(role=role,increase_db=increase))
            metrics={**metrics,**local,'cue_guard_vetoes':vetoes}
        measured[signature]=metrics
        return metrics

    screen_fronts={}
    seen_packets={}
    screening_best={}
    def show_packet(sid,candidate,packet,eligible):
        if on_candidate is None:
            return
        from .pareto_space import update_frontier
        m=candidate.metrics
        if comparison is not None and m['openmpt_cue_48k'] is None:
            return
        values=tuple(m['openmpt_values']) if comparison else (
            abs(m['level_db']),m['attack_error'],m['played_error'],m['spectral_error'],m['dac_error'])
        opt=candidate.option
        label=f'{opt.codec} {opt.bits}-bit /{opt.divide}'
        # Different books can share selector bytes; use the decoded signal, loop
        # and occupied size as well when identifying equivalent measurements.
        identity=(sid,label,packet.loop_start,candidate.size,values,sha256(packet.pcm).digest())
        scope=f'fit:{sid}'
        key=seen_packets.get(identity)
        if key is None:
            key=f'fit-{sid}-{len(seen_packets)+1}'
            seen_packets[identity]=key
            front=screen_fronts.setdefault(sid,{})
            included,removed=update_frontier(front,key,(*values,candidate.size))
            fields=(dict(metric_set='openmpt48',missing_axes=m['missing_axes'],cue_48k=m['openmpt_cue_48k'],
                         guard_vetoes=m['cue_guard_vetoes'])
                    if comparison else {})
            on_candidate(dict(id=key,scope=scope,stage=label,instruments=[sid],bytes=candidate.size,**fields,
                              values=list(values),frontier=list(front),on_frontier=included,removed=removed))
        # Display the best eligible packet by the fitter's existing local cost.
        # Allocation under the shared ROM budget happens after all screens.
        rank=(bool(m['cue_guard_vetoes']),m['score'],*values,candidate.size) if comparison else (m['score'],candidate.size)
        if eligible and (sid not in screening_best or rank<screening_best[sid]):
            screening_best[sid]=rank
            on_candidate(dict(scope=scope,incumbent=key))
        return key

    def fixed(sid,option):
        return option.locked or option.mute or not len(mod.samples[sid-1].pcm)

    def permitted(sid,option,prepared):
        if fixed(sid,option):
            return True
        forced=options[sid-1]
        if forced.force_codec and (forced.codec,forced.bits)!=(option.codec,option.bits):
            return False
        if option.divide>max_divide or (option.codec,option.bits) not in allowed:
            return False
        if ('pcm',8) in allowed:
            return True
        if option.codec=='vq16':
            return prepared.bits==VQ16_FORMAT
        if option.codec=='trace24':
            return prepared.bits in TRACE_FORMATS
        if option.codec=='traceflex':
            return prepared.trace_book is not None
        return True

    def admissible(sid,option,prepared,metrics):
        return permitted(sid,option,prepared) and (fixed(sid,option) or acceptable(metrics,quality))

    groups=[];weights=[];originals=[];trained=[];trained_valid=[]
    full_rate=all(o.locked or o.mute or (o.codec=='pcm' and o.bits==8 and o.divide==1 and ('pcm',8) in allowed)
                  for o in (baseline[4][sid-1] for sid in used))
    keep_pcm=full_rate and baseline[-1]<=capacity and not constrained and comparison is None
    from .flex_candidates import PROFILES, candidates_for, pool_sizes, screen_divisors, sources_for
    sizes=pool_sizes(settings) if ('traceflex',8) in allowed and not keep_pcm else ()
    flexible={size:[] for size in sizes}
    flex_sources=sources_for(mod,settings,baseline[4],used) if sizes else ()
    allow_pcm_fallback=('pcm',8) in allowed
    extended_rates=(max_divide,) if constrained or quality=='best fit' else ()
    longest=max((sum(x[2] for x in c) for c in profiles.values()),default=1)
    for number,sid in enumerate(used):
        original=baseline[4][sid-1];source=mod.samples[sid-1];context=profiles.get(sid,())
        start=.08+.58*number/max(1,len(used))
        span=.58/max(1,len(used))
        report(overall,start,f'Comparing instrument {sid}: {source.name} ({number+1}/{len(used)})')
        analysis=PlaybackAnalysis(mod,timeline,settings,baseline[4],sid-1)
        current=baseline[0][sid];current_quality=measure(analysis,original,current)
        originals.append(candidate_for(original,current,current_quality))
        show_packet(sid,originals[-1],current,keep_pcm or admissible(sid,original,current,current_quality))
        imported=originals[-1]
        if fixed(sid,original) or keep_pcm:
            groups.append([originals[-1]])
            if not original.mute and not acceptable(current_quality,quality):
                diagnostics.append(f'Instrument {sid} is protected but already below the {quality} fidelity limits.')
            for rows in flexible.values():rows.append([])
        else:
            choices=[];seen=set();candidates=[original]
            # Full-rate PCM is evaluated before rate reductions. Formats are
            # chosen separately per instrument rather than globally per song.
            for divide in range(1,max_divide+1):
                for codec,bits in (('pcm',8),('pcm',4),('vq16',8)):
                    if (codec,bits) not in allowed:continue
                    candidates.append(replace(original,codec=codec,bits=bits,divide=divide,vq_usage=codec=='vq16',
                                              force_codec=codec=='vq16' and not allow_pcm_fallback))
                    if codec=='vq16':
                        # Weighted training is another candidate, not a promise
                        # that iterative clustering always beats the old book.
                        candidates.append(replace(candidates[-1],vq_usage=False))
            if ('native',8) in allowed:
                targets={12,18,original.quality_db}
                if constrained or quality=='best fit':targets.add(6)
                for db in sorted(targets):
                    candidates.append(replace(original,codec='native',bits=8,divide=1,quality_db=db,force_codec=False))
            if ('trace24',8) in allowed:
                for divide in sorted({d for d in (1,2,4,*extended_rates) if d<=max_divide}):
                    candidates.append(replace(original,codec='trace24',bits=8,divide=divide,vq_usage=False,
                                              force_codec=not allow_pcm_fallback))
            layouts=len(PROFILES[settings.trace_depth])*len(screen_divisors(settings.trace_depth,max_divide,extended_rates))
            pools=len(flexible) if not original.force_codec or original.codec=='traceflex' else 0
            work_items=len(candidates)+pools*layouts
            for index,option in enumerate(candidates):
                if option.divide>max_divide or (option.codec,option.bits) not in allowed:continue
                if original.force_codec:
                    if (option.codec,option.bits)!=(original.codec,original.bits):continue
                    option=replace(option,force_codec=True)
                key=tuple(asdict(option).values())
                if key in seen:continue
                seen.add(key)
                report(overall,start+span*index/work_items,
                       f'Instrument {sid} ({number+1}/{len(used)}): {option.codec} {option.bits}-bit /{option.divide}')
                if not playable(sid,option):continue
                prepared=current if option==original else analysis.prepared(option,progress)
                metrics=current_quality if option==original else measure(analysis,option,prepared)
                candidate=candidate_for(option,prepared,metrics)
                eligible=admissible(sid,option,prepared,metrics)
                show_packet(sid,candidate,prepared,eligible)
                if settings.trace_source and prepared.bits in TRACE_FORMATS and option.divide==1 and (
                        not constrained or eligible):
                    imported=candidate
                if eligible:choices.append(candidate)
            if not choices and not constrained:
                choices.append(originals[-1])
                show_packet(sid,originals[-1],current,True)
                diagnostics.append(f'Instrument {sid} retained its settings because no candidate passed the fidelity limits.')
            groups.append(frontier([c for c in choices if not c.trace]) +
                          frontier([c for c in choices if c.trace]))
            for index,(size,rows) in enumerate(flexible.items()):
                if original.force_codec and original.codec!='traceflex':
                    rows.append([]);continue
                pool_start=start+span*(len(candidates)+index*layouts)/work_items
                report(overall,pool_start,
                       f'Instrument {sid} ({number+1}/{len(used)}): testing {size:,}-byte Trace pool')
                fresh=[]
                def pool_progress(fraction,message):
                    mapped=None if fraction is None else pool_start+span*layouts/work_items*fraction
                    detail(mapped,message)
                for option,prepared in candidates_for(analysis,original,size,flex_sources,frequencies[sid],
                                                      pool_progress if notify is not None else None,
                                                      max_divide=max_divide,force_codec=original.force_codec or not allow_pcm_fallback,
                                                      extra_divides=extended_rates):
                    metrics=measure(analysis,option,prepared)
                    fresh_candidate=candidate_for(option,prepared,metrics)
                    # The seed is only a screen. The fully trained finalist
                    # has to pass the selected fidelity limits below.
                    eligible=metrics['level_ratio']>=LIMITS[quality]['level']*.75
                    show_packet(sid,fresh_candidate,prepared,eligible)
                    if eligible:
                        fresh.append(fresh_candidate)
                rows.append(frontier(fresh))
        weights.append(original.priority*(.25+math.sqrt(sum(x[2] for x in context)/max(1,longest))))
        trained.append(imported)
        trained_valid.append(permitted(sid,imported.option,current) and acceptable(imported.metrics,quality)
                             if imported is originals[-1] and not fixed(sid,original) else True)
    from functools import lru_cache
    @lru_cache(maxsize=12)
    def assemble(selection):
        opts=[replace(o) for o in baseline[4]]
        for sid,fields in zip(used,selection):opts[sid-1]=type(opts[sid-1])(*fields)
        return plan_rom(mod,timeline,exact,opts,True,progress,sections=False)

    starting_options=tuple(tuple(asdict(baseline[4][sid-1]).values()) for sid in used)
    def build(selected):
        selection=tuple(tuple(asdict(c.option).values()) for c in selected)
        return baseline if selection==starting_options else assemble(selection)

    def validate(selected,trial):
        try:
            if settings.cartridge_target=='tracker':
                from .convert import Result
                from .encore_arm.fit import check_layout
                check_layout(Result(b'',trial[0],trial[2],trial[3],{},trial[4]))
            _build_rom(mod,timeline,exact,trial,progress,shared=trace_layout(trial[0],trial[1],exact),
                       validate_only=True)
        except (ValueError,AssertionError) as error:
            diagnostics.append(f'Candidate could not build: {error}')
            return None
        assessed=[]
        for sid,candidate in zip(used,selected):
            if trial[0][sid].trace_book is not None:
                analysis=PlaybackAnalysis(mod,timeline,exact,trial[4],sid-1)
                option=trial[4][sid-1]
                metrics=measure(analysis,option,trial[0][sid])
                if trial is not baseline and not fixed(sid,option) and not acceptable(metrics,quality):
                    return None
                candidate=candidate_for(option,trial[0][sid],metrics)
            if constrained and not admissible(sid,trial[4][sid-1],trial[0][sid],candidate.metrics):
                return None
            assessed.append(candidate)
        return assessed
    baseline_allowed=not constrained or all(admissible(sid,c.option,baseline[0][sid],c.metrics)
                                            for sid,c in zip(used,originals))
    plans=[(originals,baseline)] if baseline_allowed else []
    families=[[[c for c in g if not c.trace] for g in groups],groups]
    use_trained=(settings.trace_source and any(c.option.codec=='trace24' for c in trained) and
                 (not constrained or all(trained_valid)))
    if use_trained:
        # Treat the user's imported training as a viable starting mix, even
        # where a broadband sample limit rejects some of its reconstructions.
        report(overall,.66,'Building the imported Trace layout')
        plans.append((trained,build(trained)))
        families.append([[*group, choice] for group,choice in zip(groups,trained)])
    for size,rows in flexible.items():
        if any(rows):
            families.append([[*(c for c in group if not c.trace or c.option.locked),*extra]
                             for group,extra in zip(groups,rows)])
            if use_trained and size==2048:
                families.append([[*group,choice,*extra]
                                 for group,choice,extra in zip(groups,trained,rows)])
    for index,family in enumerate(families):
        report(overall,.66+.10*index/len(families),f'Allocating ROM space ({index+1}/{len(families)})')
        frontiers=[frontier(group) for group in family]
        if any(not group for group in frontiers):continue
        smallest=[min(group,key=lambda c:c.size) for group in frontiers]
        minimum=build(smallest)
        plans.append((smallest,minimum))
        available=[c for group in frontiers for c in group if c.trace]
        has_trace24=any(c.option.codec=='trace24' for c in available)
        flex_pools={(c.option.trace_pool,c.option.locked,c.option.trace_reuse) for c in available
                    if c.option.codec=='traceflex' and not (has_trace24 and c.option.trace_reuse)}
        reserve=sum(size for size,_,_ in flex_pools)
        reserve+=TRANSFORM_HEADER if has_trace24 else 0
        budget=capacity-EVENTS-len(minimum[1])-reserve-8
        best=None
        for attempt in range(5):
            report(overall,.66+.10*(index+(1+attempt)/6)/len(families),
                   f'Allocating ROM space ({index+1}/{len(families)}) · budget trial {attempt+1} of up to 5')
            selected=allocate(frontiers,weights,budget)
            if selected is None:break
            trial=build(selected)
            if trial[-1]<=capacity:
                cost=sum(c.metrics['score']*w for c,w in zip(selected,weights))
                if best is None or cost<best[0]:best=(cost,selected,trial)
            delta=capacity-trial[-1]
            if 0<=delta<8:break
            budget+=delta if delta<0 else min(delta,512)
        if best is not None:plans.append(best[1:])
    fitting=[]
    validated=set()
    for index,(selected,trial) in enumerate(plans):
        report(overall,.76+.06*index/len(plans),f'Checking cartridge layouts ({index+1}/{len(plans)})')
        if trial[-1]>capacity:continue
        key=tuple(tuple(asdict(o).values()) for o in trial[4])
        if key in validated:continue
        validated.add(key)
        assessed=validate(selected,trial)
        if assessed is not None:fitting.append((assessed,trial))
    song_scores={}
    distance_trials=[]
    fits=bool(fitting)
    if fitting:
        if comparison is not None:
            # Keep a playable draft as the guard baseline. If it overflows,
            # protect the best feasible cue allocation before testing leaner ones.
            fitting.sort(key=lambda item: (item[1] is not baseline,
                sum(c.metrics['score']*w for c,w in zip(item[0],weights))))
        report(overall,.82,'Preparing whole-song recording comparisons')
        reference=None if comparison else SongReference(mod,timeline,settings,progress)

        if comparison is None and (objective==PRESENCE_Z or on_candidate is not None):
            from .z_context import ZRenderScorer
            protected=ZRenderScorer(reference,timeline,settings)
            resources.callback(protected.close)
        measured_song=None
        shown_song=None
        can_map_mix=on_candidate is not None
        if comparison is None and on_candidate is not None:
            from .pareto_space import ParetoSpace
            space=ParetoSpace(protected.original,protected.rate,protected.presence_groups(),budget_bytes=capacity)
            resources.callback(space.close)
            on_candidate(space.summary())

        song_band=None
        def evaluate_mix(trial,stage):
            nonlocal measured_song,song_band
            if comparison is None:
                pcm=render_plan(timeline,settings,trial[0],trial[2],trial[3],progress)
                scores=reference.scores(pcm)
                return rank_mix(pcm,trial,stage,scores),scores
            from .openmpt_fit import RecordingSNR, aligned_z, plan_bank
            from .openmpt_output import record_cartridge
            from .target_recording import pad_to_frames
            bank=plan_bank(timeline,exact,trial[0],trial[2],trial[3])
            comparison.measured_count=playback_spf or bank.report['samples_per_frame']
            audio=record_cartridge(bank,comparison.renderer,samples_per_frame=playback_spf,
                                   physical_encore=comparison.physical_encore)
            score=comparison.measure_recording(audio)
            audio=pad_to_frames(audio,len(comparison.reference))
            if song_band is None:
                song_band=RecordingSNR(comparison.reference)
            scores={FULL_BAND:song_band.full_snr(score), AUDIBLE_BAND:song_band.band_snr(audio)}
            distance=aligned_z(comparison.reference,audio) if objective==ZIMTOHRLI else score['z']
            vetoes=score['guard_vetoes'] if objective==PRESENCE_Z else []
            row=dict(stage=stage,used_bytes=trial[-1],distance=distance,selected=False,
                     rms=score['rms'],mae=score['mae'],cues=score['cues'],guard_vetoes=vetoes,
                     z=score['z'],snr_db=scores[FULL_BAND])
            distance_trials.append(row)
            if on_candidate is not None:
                measured_song='fit-mix-'+str(len(distance_trials))+'-'+sha256(audio).hexdigest()[:16]
                comparison.trace.callback=on_candidate
                comparison.trace.add(measured_song,'Fit '+stage,trial[-1],score,score['cues'],score['z'],vetoes,
                                     auto_leader=False)
            rank=scores[objective] if objective in OBJECTIVES else -distance
            # Break exact objective ties with measured dimensions before allocation cost.
            losses=[max((v[k] for v in score['cues'] if v[k] is not None),default=0.) for k in ('tone','attack')]
            return (rank if rank is not None else -math.inf,-score['rms'],-score['mae'],
                    -losses[0],-losses[1],-score['z']),scores

        def rank_mix(pcm,trial,stage,scores=None):
            nonlocal can_map_mix,measured_song
            measured_song=None
            if objective==PRESENCE_Z or on_candidate is not None:
                candidate=protected.dac.pcm8(pcm,validate=True)
            if objective==PRESENCE_Z:
                distance,presence=protected.measure_pcm8(candidate)
                activity={sid:protected.packet_activity(trial[0][sid].pcm) for sid in protected._segments}
                distance_trials.append(dict(stage=stage,used_bytes=trial[-1],distance=distance,
                                            presence_distance=presence,instrument_activity=activity,selected=False))
            if can_map_mix:
                try:
                    dtw=distance if objective==PRESENCE_Z else protected.whole_distance_pcm8(candidate)
                except RuntimeError as exc:
                    # An SNR or aligned-Z fit can still rank its candidates if
                    # the optional time-warped map coordinate is unavailable.
                    can_map_mix=False
                    diagnostics.append(f'Whole-song map unavailable: {exc}')
                    report(progress,None,diagnostics[-1])
            if can_map_mix:
                rom=_build_rom(mod,timeline,exact,trial,shared=trace_layout(trial[0],trial[1],exact))
                key=rom.report['rom_sha256']
                measured_song=key
                event=space.observe(candidate,dtw,candidate_id=key,occupied_bytes=rom.report['used_bytes'],
                                    stage=f'Fit {stage}')
                if event['fresh']:on_candidate(event)
            if objective==PRESENCE_Z:return -distance
            if objective==ZIMTOHRLI:
                from .perceptual import score_render
                distance=score_render(reference,pcm)
                distance_trials.append(dict(stage=stage,used_bytes=trial[-1],distance=distance,selected=False))
                # The fitter chooses the largest rank. Keep the raw distance in the report.
                return -distance
            return scores[objective] if scores is not None else reference.score(pcm,objective)

        def preserves(previous,next_index):
            if objective!=PRESENCE_Z:
                return True
            if comparison is not None:
                return not distance_trials[next_index]['guard_vetoes']
            before,after=distance_trials[previous],distance_trials[next_index]
            return (protected.presence_accepts(after['presence_distance'],before['presence_distance'])
                    and all(after['instrument_activity'][sid]>=activity
                            for sid,activity in before['instrument_activity'].items()))

        winning=None
        def show_winner():
            nonlocal shown_song
            if measured_song!=shown_song:
                shown_song=measured_song
                on_candidate(dict(scope='song',incumbent=shown_song or ''))
        finish=.93 if tier.mix_trials else .99
        for index,(selected,trial) in enumerate(fitting):
            status=f'Scoring song mix {index+1} of {len(fitting)}'
            report(overall,.84+(finish-.84)*index/len(fitting),WorkUnits(status,index,len(fitting),'song mixes'))
            cost=sum(c.metrics['score']*w for c,w in zip(selected,weights))
            rank,scores=evaluate_mix(trial,'finalist')
            challenger=(rank if rank is not None else -math.inf,-cost,selected,trial,scores,index)
            if winning is None or (challenger[:2]>winning[:2] and preserves(winning[-1],challenger[-1])):
                winning=challenger
                show_winner()
        best_rank,_,chosen,plan,song_scores,winner_index=winning
        if tier.mix_trials and best_rank!=-math.inf:
            moves=[]
            for i,old in enumerate(chosen):
                if old.option.locked or old.option.mute:continue
                choices=groups[i]+[candidate for rows in flexible.values() for candidate in rows[i]]
                seen=set()
                for candidate in choices:
                    key=tuple(asdict(candidate.option).values())
                    if key in seen or candidate.option==old.option:continue
                    seen.add(key)
                    if candidate.size-old.size>capacity-plan[-1]+256:continue
                    improvement=weights[i]*(old.metrics['score']-candidate.metrics['score'])
                    moves.append((improvement,i,candidate))
            shortlist=sorted(moves,key=lambda item:item[0],reverse=True)[:tier.mix_trials]
            for step,(_,i,candidate) in enumerate(shortlist,1):
                if chosen[i].option==candidate.option:continue
                report(overall,.93+.06*(step-1)/len(shortlist),
                       f'Checking full-song refinement ({step}/{len(shortlist)})')
                selected=list(chosen)
                selected[i]=candidate
                trial=build(selected)
                if trial[-1]>capacity:continue
                assessed=validate(selected,trial)
                if assessed is None:continue
                rank,scores=evaluate_mix(trial,'refinement')
                if rank is not None and rank>best_rank and preserves(winner_index,len(distance_trials)-1):
                    best_rank=rank
                    winner_index=len(distance_trials)-1
                    chosen,plan,song_scores=assessed,trial,scores
                    show_winner()
    else:
        overflow=[(s,p) for s,p in plans if p[-1]>capacity]
        chosen,plan=min(overflow or [(originals,baseline)],key=lambda item:item[1][-1])
    changes=[dict(sample=i,before=asdict(a),after=asdict(b))
             for i,(a,b) in enumerate(zip(options,plan[4]),1) if a!=b]
    retained=[]
    if settings.trace_source:
        retained=[sid for sid,c in zip(used,chosen) if c.option.codec=='trace24' and not acceptable(c.metrics,quality)]
        diagnostics.extend(f'Instrument {sid} keeps the imported training below the {quality} fidelity limits.'
                           for sid in retained)
    tradeoffs=[sid for sid,c in zip(used,chosen) if not c.option.mute and not acceptable(c.metrics)
               ] if quality=='best fit' else []
    diagnostics.extend(f'Instrument {sid} falls below the balanced fidelity limits.' for sid in tradeoffs)
    if fits:
        if comparison is not None and on_candidate is not None:
            for sid,candidate in zip(used,chosen):
                key=show_packet(sid,candidate,plan[0][sid],True)
                if key:
                    on_candidate(dict(points=[],selected=key,selected_scope=f'fit:{sid}'))
        if shown_song:
            on_candidate(dict(points=[],selected=shown_song))
        if retained:
            note='Fits. The build retains imported Trace24 instruments outside the selected fidelity limits.'
        elif tradeoffs:
            note=f'Fits. {len(tradeoffs)} instruments fall below the balanced fidelity limits.'
        elif quality=='best fit':
            note='Fits. No fidelity minimum was enforced.'
        else:
            note='Fits within the selected fidelity limits. Audition before exporting.'
    else:
        note=f'No valid {capacity//1024} KiB fit found with these settings.'
        if overflow:
            note+=f' Smallest over-budget candidate needs {plan[-1]:,} bytes ({plan[-1]-capacity:,} over).'
        if any(o.locked for o in options):
            note+=' Protected instruments were held fixed.'
    perceptual_report={}
    if distance_trials:
        winner=distance_trials[winner_index]
        winner['selected']=True
        field='song_zimtohrli_distance' if objective==ZIMTOHRLI else 'song_zimtohrli_dtw_distance'
        perceptual_report={field:winner['distance'],'zimtohrli_trials':distance_trials}
        if comparison is not None:
            perceptual_report['openmpt48_fit']=dict(comparison.info(),
                sample_screen='Fixed four-voice passage per sounding instrument, with the other packets at their starting settings',
                sample_cue_frames=30,output_warmup_frames=12,whole_mix_guard=(objective==PRESENCE_Z),
                guard_source='First valid fitting allocation',allocation_objective=objective)
        elif objective==PRESENCE_Z:
            perceptual_report['song_presence_distance']=winner['presence_distance']
        note+=f" Whole-mix Zimtohrli distance {winner['distance']:.6f} (lower is better)."
    fit_report=dict(requested_bytes=baseline[-1],used_bytes=plan[-1],free_bytes=capacity-plan[-1],fits=fits,
        strategy='Per-instrument PCM / VQ16 / Native / Trace',quality_limit=quality,changes=changes,
        trace_depth=tier.name,max_divide=max_divide,
        allowed_formats=[label for label,key in FORMAT_CHOICES.items() if key in allowed],
        optimization_objective=objective,snr_objective=objective if objective in OBJECTIVES else None,
        song_snr_db=song_scores.get(AUDIBLE_BAND),**perceptual_report,
        song_total_snr_db=song_scores.get(FULL_BAND),
        instruments=[dict(sample=sid,bytes=c.size,**c.metrics) for sid,c in zip(used,chosen)],warnings=diagnostics,
        note=note)
    result=(plan[4],fit_report)
    if return_bank:
        bank=None
        if fits:
            report(overall,.995,'Preparing the selected cartridge bank')
            bank=_build_rom(mod,timeline,exact,plan,progress,shared=trace_layout(plan[0],plan[1],exact))
        result=(*result,bank)
    report(overall,1,'Optimization complete' if fits else 'No fitting plan found')
    return result
