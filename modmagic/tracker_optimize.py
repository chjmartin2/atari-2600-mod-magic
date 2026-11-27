"""Fit reusable instruments to a larger CDFJ+ tracker, then score its four-voice mix."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import math
import time

import numpy as np

from .audio import sample_rate, samples_per_frame, uses_current_clock
from .arm_player import EVENTS
from .convert import Prepared, SampleSettings, pack_voice_events, prepare, schedule_voice_events
from .fit import Candidate, allocate, frontier
from .playback_analysis import indices, playback_option
from .progress import report
from .z_encoder import CandidateDoesNotFit
from .z_export import CartridgeBuilder
from .z_refine_cues import _voice_runs, changed_ticks


def _blank():
    return Prepared(np.zeros(1, dtype=np.int16), b'\x88', 1, 4, 1)


def _read_weights(events, frames, bank, settings, progress):
    """Count only actual source reads. Repeated notes share one index histogram."""
    spf = samples_per_frame(settings)
    stop = frames * spf
    runs = _voice_runs(events, bank, spf, stop)
    histogram = [np.zeros(len(p.pcm), np.float64) for p in bank]
    ranges = Counter()
    for voice in runs:
        for index, run in enumerate(voice):
            if run.sid and run.gain:
                end = voice[index+1].start if index+1 < len(voice) else stop
                ranges[run.sid,run.phase,run.step,end-run.start] += run.gain**2
    for index, ((sid,phase,step,length), gain_sq) in enumerate(ranges.items()):
        if index%256==0:
            report(progress,None,'Mapping tracker note offsets, pitches and instrument reads')
        for start in range(0,length,65536):
            locations, valid = indices(phase+start*step,step,min(length-start,65536),bank[sid])
            np.add.at(histogram[sid],locations[valid],gain_sq)
    return histogram


@dataclass
class PacketMenu:
    sid: int
    packets: list
    options: list
    costs: list
    energy: float


def _packet_options(option, depth):
    if option.locked or option.force_codec or option.mute or option.codec=='native':
        yield option
        return
    divisors=(1,2,4,8,16) if depth==0 else (1,2,3,4,6,8,12,16)
    for divide in sorted(set((*divisors,option.divide))):
        for codec,bits in (('pcm',8),('pcm',4),('vq16',8)):
            yield replace(option, codec=codec, bits=bits, divide=divide, vq_usage=False)


def _menu(mod, timeline, settings, options, sid, original, weights, max_pitch, progress):
    source=mod.samples[sid-1]
    option=options[sid-1]
    recipes=_packet_options(option,settings.trace_depth) if settings.auto_fit else (option,)
    candidates=[]; controls=[]; costs=[]
    reference=original.pcm.astype(np.float64)
    # Silent or unplayed portions are free to share their cheapest encoding.
    live=np.flatnonzero(weights)
    target=reference[live]
    weighted=weights[live]
    energy=float(np.dot(weighted,target*target))
    for recipe in recipes:
        report(progress,None,f'Fitting instrument {sid}: {recipe.codec} at divisor {recipe.divide}')
        if recipe.codec in ('trace24','traceflex') or (recipe.codec=='vq16' and recipe.vq_usage):
            from .playback_analysis import prepare_for_song
            packet=prepare_for_song(mod,timeline,settings,options,sid-1,recipe,progress)
        else:
            # The existing ARM phase accumulator supports 16 integer index bits.
            from .playback_analysis import metadata
            if len(metadata(source,recipe).pcm)>65535:
                continue
            packet=prepare(source,recipe,settings.filter)
        loop=len(packet.pcm)-packet.loop_start
        if loop and round(max_pitch/packet.divide/sample_rate(settings)*65536)>=loop*65536:
            continue
        error=target-packet.pcm[np.minimum(live//packet.divide,len(packet.pcm)-1)]
        cost=float(np.dot(weighted,error*error))
        candidates.append(packet); controls.append(recipe); costs.append(cost)
    if not candidates:
        raise ValueError(f'No playable sample encoding for instrument {sid}. Check its length, loop and locked rate.')
    return PacketMenu(sid,candidates,controls,costs,energy)


def _allocate(menus,budget,model,physical=False):
    from .encore_arm.pack import external_packet_bytes
    groups=[]
    for menu in menus:
        group=[]
        for j,(packet,cost) in enumerate(zip(menu.packets,menu.costs)):
            # The two proposal families choose points on different rate/distortion
            # curves. Neither proxy is used to promote a finished cartridge.
            error=cost/max(1.,menu.energy) if model=='instrument' else cost
            if model=='pcm' and packet.bits==16 and any(p.bits!=16 for p in menu.packets):
                continue
            size=external_packet_bytes(packet) if physical else len(packet.packed)
            group.append(Candidate(j,size,{'score':error}))
        groups.append(frontier(group))
    winners=allocate(groups,[1.]*len(groups),budget)
    return None if winners is None else [p.option for p in winners]


def _build_allocation(builder,timeline,settings,options,menus,indices_,progress):
    bank=[_blank() for _ in range(1+len(options))]
    controls=list(options)
    for menu,j in zip(menus,indices_,strict=True):
        bank[menu.sid]=menu.packets[j]; controls[menu.sid-1]=menu.options[j]
    events,frames=schedule_voice_events(timeline,bank,settings,progress)
    result=builder.build_events(bank,controls,events,frames)
    result.report['tracker_source_packets']=True
    return result


def _allocations(mod,timeline,settings,options,progress,capacity,physical=False,physical_fit=None):
    plans = _sample_allocations(mod,timeline,settings,options,progress,capacity,physical,physical_fit)
    if not physical_fit or not settings.auto_fit:
        yield from plans
        return
    from .encore_arm.score_fit import score_only_error, variants
    candidates = []
    exact_fit = False
    for label, bank in plans:
        yield label,bank
        key = bank.report['rom_sha256']
        if key not in physical_fit.rejections:
            exact_fit = True
        if physical_fit.compare_grain_scores or key in physical_fit.rejections:
            candidates.append(bank)
    if (exact_fit and not physical_fit.compare_grain_scores) or not candidates:
        return
    builder = CartridgeBuilder(mod,timeline,settings,compact=True)
    # Prefer a near-miss on the real read model. Coalescing a few grain starts
    # can recover that margin while retaining more instrument detail.
    def placement_cost(bank):
        attempt=physical_fit.rate_candidates.get(bank.report['rom_sha256'],{})
        return attempt.get('slow_missed_pairs',float('inf'))
    candidates.sort(key=placement_cost)
    for number,bank in enumerate(candidates,1):
        measured=0
        smallest=None
        limit=min(3,1+settings.trace_depth) if physical_fit.compare_grain_scores else 1
        for schedule, audit in variants(bank):
            if audit['after']['resident_bytes'] > 0x6800:
                continue
            if smallest is not None and audit['after']['score_bytes']>=smallest:
                continue
            purpose='Comparing lossy scores' if exact_fit else 'Exact-score candidates failed; trying lossy scores'
            report(progress,None,f"{purpose} · instrument bank {number}/{len(candidates)}, "
                                 f"profile {audit['profile']}, {audit['after']['score_bytes']:,} bytes")
            try:
                trial = builder.build_events(bank.prepared,bank.sample_settings,schedule,bank.frames)
            except CandidateDoesNotFit:
                continue
            trial.report['score_compression'] = audit
            trial.report['encore_sequential_score'] = audit['sequential']
            trial.report['tracker_source_packets'] = True
            if physical_fit.accepts(trial,progress,link=True):
                audit.update(score_only_error(bank,trial,physical_fit.count))
                physical_fit.score_trials.append(dict(audit,master_sha256=trial.report['rom_sha256']))
                yield 'Lossy score: waveform-matched grain offsets',trial
                smallest=audit['after']['score_bytes']
                measured+=1
                if measured>=limit:
                    return
        if measured:
            return


def _sample_allocations(mod,timeline,settings,options,progress,capacity,physical=False,physical_fit=None):
    """Budget the exact event table before sending a real ROM to the quality gates."""
    tracks=changed_ticks(timeline)
    pitches={}
    for _,voices in tracks.ticks:
        for voice in voices:
            if voice.sample:
                pitches[voice.sample]=max(pitches.get(voice.sample,0),voice.frequency)
    options=[playback_option(opt,settings) for opt in options]
    source=[_blank()]
    for sid,sample in enumerate(mod.samples,1):
        lossless=replace(options[sid-1],bits=8,divide=1,codec='pcm')
        source.append(prepare(sample,lossless,settings.filter,reference=True) if sid in pitches else _blank())
    events,frames=schedule_voice_events(tracks,source,settings,progress)
    if (pitches and physical_fit and physical_fit.enforce_timing is True and settings.auto_fit
            and settings.trace_depth in (0,1,2) and not physical_fit.compare_grain_scores):
        from .encore_arm.pack import BANK_SIZE,BANK_HEADER_BYTES,external_packet_bytes
        native_options=[replace(o,bits=8,divide=1,codec='pcm',vq_usage=False) for o in options]
        allowed=all(not (o.locked or o.force_codec or o.codec=='native') or o.mute or
                    (o.codec=='pcm' and o.divide==1 and o.bits==8) for i,o in enumerate(options,1) if i in pitches)
        if (allowed and all(len(p.pcm)<=65535 for p in source)
                and BANK_HEADER_BYTES+sum(map(external_packet_bytes,source))<=min(capacity,BANK_SIZE)):
            try:
                native=CartridgeBuilder(mod,timeline,settings,compact=True).build_events(
                    source,native_options,events,frames)
            except CandidateDoesNotFit:
                pass
            else:
                native.report['tracker_source_packets']=True
                yield 'Full-rate PCM8 · check before fitting smaller instruments',native
                key=native.report['rom_sha256']
                if key==physical_fit.selected and key in physical_fit.sustained:
                    proof=physical_fit.check_timing(native,progress)
                    if proof.get('passed') and proof.get('direct_sd',{}).get('passed'):
                        report(progress,None,'Full-rate instruments passed both playback checks; skipping lossy allocations')
                        return
    if not pitches:
        builder=CartridgeBuilder(mod,timeline,settings,compact=True)
        yield 'Silent tracker schedule', builder.build_events(source,options,events,frames)
        return
    weights=_read_weights(events,frames,source,settings,progress)
    menus=[_menu(mod,timeline,settings,options,sid,source[sid],weights[sid],pitches[sid],progress)
           for sid in sorted(pitches)]
    stream,_=pack_voice_events(timeline,settings,events,frames,progress,share_channels=True)
    builder=CartridgeBuilder(mod,timeline,settings,compact=True)
    # Packing can reclaim data gaps and share strings. Retry against the actual
    # schedule at the selected sample rates when the first allocation overflows.
    seen=set()
    models=('instrument','mix') if settings.trace_depth else ('instrument',)
    if physical:
        from .encore_arm.pack import BANK_SIZE, BANK_HEADER_BYTES, external_packet_bytes
        # A book-free proposal can rescue a crowded embedded program. Locked
        # VQ packets remain in the menu; their book still counts in the link.
        models+=('pcm',)
    for model in models:
        budget=BANK_SIZE-BANK_HEADER_BYTES if physical else capacity-((EVENTS+len(stream)+3)&~3)-1
        for _ in range(6):
            winners=_allocate(menus,budget,model,physical)
            if winners is None:
                if seen: break
                # Try the actual minimum packet set: a shared payload or dictionary
                # may still fit when additive byte accounting rejects the set.
                winners=[min(range(len(m.packets)),key=lambda j:external_packet_bytes(m.packets[j])
                             if physical else len(m.packets[j].packed)) for m in menus]
            selected=tuple(winners)
            if selected in seen: break
            try:
                result=_build_allocation(builder,tracks,settings,options,menus,winners,progress)
            except CandidateDoesNotFit as exc:
                if 'Candidate uses ' not in str(exc):
                    raise
                used=int(str(exc).split('uses ')[1].split(' ')[0].replace(',',''))
                budget-=max(256,used-capacity)
                continue
            seen.add(selected)
            yield f'Tracker sample allocation ({model})',result
            if not settings.auto_fit: return
            if physical: break  # External sector costs are exact and cannot share flash slots.
            # The knapsack rounded costs and charged each instrument for its own
            # data. Reinvest any recovered bytes against actual ROM occupancy.
            spare=result.report['free_bytes']
            if spare<16: break
            budget+=spare
    if not seen:
        raise CandidateDoesNotFit(f'The tracker instruments and event schedule do not fit {capacity//1024} KiB.')
    if (physical_fit is None or physical_fit.enforce_timing is not True or not settings.auto_fit
            or not physical_fit.rejections):
        return
    # Smaller VQ packets can occupy more player flash (codebooks) and take
    # longer to mix than PCM. Price native 8-bit reads as a timing alternative.
    if not physical_fit.sustained:
        for divide in (2,4,8,16):
            indices=[]
            for menu in menus:
                choices=[i for i,p in enumerate(menu.packets) if p.bits==8 and p.divide==divide]
                if not choices and len(menu.packets)!=1:
                    break
                indices.append(choices[0] if choices else 0)
            if len(indices)!=len(menus) or tuple(indices) in seen:
                continue
            seen.add(tuple(indices))
            try:
                result=_build_allocation(builder,tracks,settings,options,menus,indices,progress)
            except CandidateDoesNotFit:
                continue
            yield f'Native PCM timing trial · divisor {divide}', result
            if result.report['rom_sha256'] in physical_fit.sustained:
                break
    # Use the actual audio footprint as the starting point. An almost-empty
    # bank can still miss deadlines when four voices change sectors together.
    def occupied(selection):
        return sum(external_packet_bytes(m.packets[i]) for m,i in zip(menus,selection,strict=True))

    smallest = [min(range(len(m.packets)), key=lambda i:external_packet_bytes(m.packets[i]))
                for m in menus]
    floor = occupied(smallest)
    budget = max(map(occupied,seen))
    def proposal(budget):
        winners = _allocate(menus,budget,'mix',physical=True)
        if winners is None or tuple(winners) in seen:
            return None
        seen.add(tuple(winners))
        report(progress,None,f'Repacking instruments and rebuilding note steps for 31.4 kHz · {budget:,} bytes')
        try:
            result = _build_allocation(builder,tracks,settings,options,menus,winners,progress)
        except CandidateDoesNotFit:
            return None
        result.report['encore_packet_budget'] = budget
        return f'31.4 kHz instrument repack ({occupied(winners):,} bytes)',result

    yield from _repack_budgets(budget,floor,settings.trace_depth,proposal,physical_fit.sustained)


def _repack_budgets(budget, floor, depth, proposal, sustained):
    """Try packet budgets and observe which candidates passed the caller's timing check."""
    budgets=[budget]
    while budgets[-1]>floor:
        budgets.append(max(floor,budgets[-1]*2//3//512*512))
    def find_fit(indices):
        for index in indices:
            trial=proposal(budgets[index])
            if trial is not None:
                yield trial
                if trial[1].report['rom_sha256'] in sustained:
                    return index
        return None

    indices=range(1,len(budgets))
    if depth==0 and len(indices)>3:
        # Bracket the timing limit before testing neighboring instrument banks.
        # Revisit skipped budgets if even the smallest proposal fails. Sector
        # locality means playability is not always monotonic in packet size.
        # Search the last few budgets in quality order. Otherwise a very small
        # bank can become the reference for cue guards before a better one runs.
        coarse=[*indices[:-4][2::3],*indices[-4:]]
        passed=yield from find_fit(coarse)
        if passed is None:
            remaining=(i for i in indices if i not in coarse)
        else:
            previous_probe=max((i for i in coarse if i<passed),default=0)
            remaining=range(previous_probe+1,passed)
        closer=yield from find_fit(remaining)
        if closer is not None:
            passed=closer
    else:
        passed=yield from find_fit(indices)
    if passed is None:
        return
    budget,previous=budgets[passed],budgets[passed-1]
    for _ in range(1+min(2,depth)):
        middle=(previous+budget)//1024*512
        if not budget<middle<previous:
            break
        trial=proposal(middle)
        if trial is None:
            break
        yield trial
        if trial[1].report['rom_sha256'] in sustained:
            budget=middle
        else:
            previous=middle


def _initial(mod,timeline,settings,options,initial,*,use_saved=True):
    from .convert import Settings
    from .tracker import expand_seed, saved_original
    from .z_cartridge import read_cartridge_bytes
    if not use_saved:
        return None,None
    if initial is not None:
        fields=initial.report.get('encoder_requested_samples',initial.report.get('samples',[]))
        if fields!=[asdict(o) for o in options] and initial.sample_settings!=list(options):
            raise ValueError('Starting tracker cartridge uses different sample controls.')
        prior=Settings(**initial.report['settings'])
        if prior.cartridge_target not in ('harmony','tracker'):
            raise ValueError('The starting cartridge must decode four tracker voices.')
        verified=read_cartridge_bytes(initial.rom,initial.report,mod,timeline,prior)
        if not uses_current_clock(verified.report):
            from .original_master import retime_original_seed
            verified=retime_original_seed(verified,mod,timeline,prior)
        return expand_seed(verified,settings),'Reopened tracker cartridge'
    if not settings.auto_fit:
        return None,None
    seed=saved_original(mod,timeline,settings,options)
    if seed is not None:
        return expand_seed(seed,settings),'Verified original tracker master'
    return None,None


def _encore_precision_trials(mod,timeline,settings,options,current,checkpoint):
    """Restore one instrument's bandwidth at a time against the current playable mix."""
    from .packed_events import canonical
    from .playback_analysis import metadata
    seed=current()
    if (not seed.report.get('tracker_source_packets') or seed.report.get('score_compression')
            or seed.report.get('interpolation_factors')):
        return
    tracks=changed_ticks(timeline)
    events,frames=schedule_voice_events(tracks,seed.prepared,settings)
    if frames!=seed.frames or canonical(events)!=canonical(seed.events):
        return
    builder=CartridgeBuilder(mod,timeline,settings,compact=True)
    uses=Counter(sid for _,changes in events for sid,gain,trigger,_,_ in changes.values()
                 if sid and gain and trigger)
    for sid,_ in uses.most_common():
        option=playback_option(options[sid-1],settings)
        if option.locked or option.force_codec or option.mute or option.codec=='native':
            continue
        for codec,bits,divisor in (('vq16',8,1),('pcm',4,2),('pcm',4,1)):
            best=current()
            old=best.prepared[sid]
            format_id=16 if codec=='vq16' else bits
            if old.divide<divisor or (old.divide==divisor and old.bits in (8,format_id)):
                continue
            control=replace(option,codec=codec,bits=bits,divide=divisor,vq_usage=False)
            if len(metadata(mod.samples[sid-1],control).pcm)>65535:
                continue
            label=f'Instrument {sid} at {codec.upper()}{bits if codec=="pcm" else ""} /{divisor}'
            checkpoint(None,'Restoring sample detail · '+label)
            packets=best.prepared.copy()
            controls=best.sample_settings.copy()
            packets[sid]=prepare(mod.samples[sid-1],control,settings.filter)
            controls[sid-1]=control
            try:
                schedule,length=schedule_voice_events(tracks,packets,settings)
            except ValueError as exc:
                if str(exc).endswith('loop is too short for this pitch/downsampling setting.') or str(exc)=='Pitch increment exceeds player range.':
                    continue
                raise
            try:
                candidate=builder.build_events(packets,controls,schedule,length)
            except CandidateDoesNotFit:
                continue
            candidate.report['tracker_source_packets']=True
            yield label,candidate


def _restore_packets(mod,timeline,settings,seed,options,progress):
    """Spend the new capacity on source precision at the retained tracker geometry."""
    from .joint_rewrite import _prefix
    builder=CartridgeBuilder(mod,timeline,settings,compact=True)
    weights=_read_weights(seed.events,seed.frames,seed.prepared,settings,progress)
    menus=[]; versions={}
    for sid,old in enumerate(seed.prepared[1:],1):
        opt=seed.sample_settings[sid-1]
        if (options[sid-1].locked or options[sid-1].force_codec or opt.mute or
                old.bits==8 or not np.any(weights[sid])):
            continue
        source=mod.samples[sid-1]
        proposed=[]
        for bits in (8,4):
            control=replace(opt,codec='pcm',bits=bits,divide=old.divide,vq_usage=False)
            from .playback_analysis import metadata
            if len(metadata(source,control).pcm)>65535: continue
            packet=prepare(source,control,settings.filter)
            if packet.loop_start<len(packet.pcm) and packet.loop_start!=old.loop_start: continue
            packet=_prefix(packet,len(old.pcm),old.loop_start)
            if packet is not None: proposed.append((control,packet))
        if not proposed or proposed[0][1].bits!=8: continue
        target=proposed[0][1].pcm.astype(np.float64)
        weight=weights[sid]
        def cost(q):
            delta=target-q.pcm
            return float(np.dot(weight,delta*delta))
        menu=[(opt,old,cost(old),0)]
        for control,packet in proposed:
            error=cost(packet)
            if error<menu[0][2]:
                menu.append((control,packet,error,len(packet.packed)))
        if len(menu)>1:
            versions[sid]=menu
            energy=max(1.,float(np.dot(weight,target*target)))
            menus.append((sid,energy))
    free=seed.report['free_bytes']
    if not menus or free<1:return
    all_choices=[]
    for model in ('instrument','mix'):
        groups=[]
        for sid,energy in menus:
            groups.append([Candidate(j,size,{'score':err/energy if model=='instrument' else err})
                           for j,(_,_,err,size) in enumerate(versions[sid])])
        picks=allocate(groups,[1.]*len(groups),free)
        if picks is not None:
            all_choices.append((f'{model} allocation',
                tuple((sid,c.option) for (sid,_),c in zip(menus,picks) if c.option)))
    # Audition high-impact single packets as well. One instrument can benefit
    # without introducing another instrument's cue veto from the bundle.
    solo=[]
    for sid,_ in menus:
        for j,(_,_,err,size) in enumerate(versions[sid][1:],1):
            if size<=free:
                solo.append((versions[sid][0][2]-err,sid,j))
    picked=set()
    for _,sid,j in sorted(solo,reverse=True):
        if sid in picked:continue
        all_choices.append((f'instrument {sid}',((sid,j),)))
        picked.add(sid)
        if len(picked)>=4:break
    seen=set()
    for name,choice in all_choices:
        if not choice or choice in seen:continue
        seen.add(choice)
        bank=seed.prepared.copy()
        controls=seed.sample_settings.copy()
        for sid,j in choice:
            controls[sid-1],bank[sid],_,_=versions[sid][j]
        report(progress,None,f'Restoring original sample precision: {name}')
        try:
            result=builder.build_events(bank,controls,seed.events,seed.frames)
        except CandidateDoesNotFit:continue
        result.report['tracker_restored_instruments']=[sid for sid,_ in choice]
        for key in ('score_compression','encore_sequential_score'):
            if key in seed.report:
                result.report[key]=seed.report[key]
        result.report['tracker_source_packets']=bool(seed.report.get('tracker_source_packets')
                                                   or not seed.report.get('joint_event_schedule'))
        if seed.report.get('interpolation_factors'):
            # Only non-PCM8 packets were restored; expanded PCM8 and its
            # source-relative pitch words are carried across byte for byte.
            factors = seed.report['interpolation_factors']
            result.report['interpolation_factors'] = dict(factors)
            for row in result.report['sample_analysis']:
                if str(row['sample']) in factors:
                    row['interpolation_factor'] = factors[str(row['sample'])]
        yield 'Retained tracker instructions, '+name,result


def _cue_packets(candidate,veto,settings):
    """Source packets sounding across the exact failed observation window."""
    spf=samples_per_frame(settings)
    tracked=_voice_runs(candidate.events,candidate.prepared,spf,candidate.frames*spf)
    start,end=veto['start_sample'],veto['end_sample']
    packets=set()
    for voice in tracked:
        for index,run in enumerate(voice):
            stop=voice[index+1].start if index+1<len(voice) else candidate.frames*spf
            if run.start>=end or stop<=start or not run.sid or not run.gain:
                continue
            packet=candidate.prepared[run.sid]
            phase_at_cue=run.phase+max(0,start-run.start)*run.step
            if packet.loop_start<len(packet.pcm) or phase_at_cue<len(packet.pcm)<<16:
                packets.add(run.sid)
    return packets


def _guarded_bank(mod,timeline,settings,base,proposal,preserved,progress):
    """Retain whole source instruments selected by a failed listening cue."""
    if not proposal.report.get('tracker_source_packets'):return None
    if base.report.get('interpolation_factors') or proposal.report.get('interpolation_factors'):
        # This legacy repair schedules fresh, unscaled source MOD pitch words.
        # Expanded banks have their own source-aware refit pass.
        return None
    if (base.report.get('joint_event_schedule') and not base.report.get('tracker_source_packets')
            and not base.report.get('tracker_restored_instruments')):
        return None
    bank=proposal.prepared.copy()
    options=proposal.sample_settings.copy()
    for sid in preserved:
        bank[sid]=base.prepared[sid];options[sid-1]=base.sample_settings[sid-1]
    builder=CartridgeBuilder(mod,timeline,settings,compact=True)
    order=sorted((len(bank[sid].packed)-len(base.prepared[sid].packed),sid)
                 for sid in range(1,len(bank)) if sid not in preserved)
    while True:
        events,frames=schedule_voice_events(timeline,bank,settings,progress)
        try:
            result=builder.build_events(bank,options,events,frames)
        except CandidateDoesNotFit:
            if not order or order[-1][0]<=0:return None
            _,sid=order.pop()
            bank[sid]=base.prepared[sid];options[sid-1]=base.sample_settings[sid-1]
            continue
        result.report['tracker_source_packets']=True
        result.report['tracker_guarded_instruments']=sorted(preserved)
        return result


def _timed_interpolation_winner(planner, audit, rows, originals, physical_fit, progress, *,
                                fallback=None, link_limit=None, link_deadline=None):
    """Try the best sounding banks in order until the compiled Encore sustains its rate."""
    from .interpolation_search import NATIVE_LABEL
    native = next((r.get('rom_sha256') for r in audit['trials'] if r['name']==NATIVE_LABEL),None)
    proposals = {trial['rom_sha256']:trial['factors'] for trial in audit['trials']
                 if 'rom_sha256' in trial}
    ranked = sorted((row for row in rows.values() if not row['guard_vetoes']),
                    key=lambda r:(r['whole_z'], r['rom_sha256'] != native))
    attempts = []
    audit['physical_timing'] = attempts
    unavailable = False
    new_links=0
    for row in ranked:
        key = row['rom_sha256']
        if fallback is not None and key==fallback[0].report['rom_sha256']:
            physical_fit.selected,physical_fit.artifacts=key,fallback[2]
            row['timing_status']='passed'
            attempts.append(dict(physical_fit.check_timing(fallback[0],progress),rom_sha256=key,
                                 retained_verified_anchor=True))
            return fallback[:2]
        if (fallback is not None and link_limit is not None and key not in physical_fit.sustained
                and key not in physical_fit.rejections):
            if new_links>=link_limit:
                audit['timing_probe_limit_reached']=True
                continue
            if link_deadline is not None and time.monotonic()>=link_deadline:
                audit['timing_deadline_reached']=True
                continue
            new_links+=1
        if unavailable and key not in originals and key != native:
            continue
        bank = originals.get(key)
        if bank is None:
            bank = planner.trial(proposals[key])
        if key != bank.report['rom_sha256']:
            raise ValueError('The rebuilt interpolation trial differs from the scored tracker.')
        if unavailable and bank.report.get('interpolation_factors'):
            continue
        if not physical_fit.accepts(bank,progress,link=True):
            attempts.append(dict(rom_sha256=key,status='link failed',reason=physical_fit.rejections.get(key)))
            continue
        report(progress,None,f"Checking Encore timing · {row['name']}")
        proof = physical_fit.check_timing(bank,progress)
        attempts.append(dict(proof,rom_sha256=key))
        if proof.get('passed') is False:
            row['timing_status'] = 'failed'
            continue
        if proof.get('passed') is True:
            row['timing_status'] = 'passed'
            return bank,row
        unavailable = True
        # Keep a previously supported unexpanded rendition when this host
        # cannot verify whether denser sample reads meet physical deadlines.
        if not bank.report.get('interpolation_factors'):
            row['timing_status'] = 'unverified'
            return bank,row
    if unavailable:
        raise ValueError('Encore timing verification is unavailable and no unexpanded candidate fits the selected settings.')
    raise ValueError('No guard-passing Encore candidate sustained the selected playback rate in Stella. '
                     'Try a lower playback rate.')


def _openmpt_tracker(mod, timeline, settings, options, progress, *, initial, search_seconds, capacity,
                     playback_spf, physical_encore, reference_cues, on_candidate,physical_fit,workflow):
    from .interpolation import InterpolationBanks
    from .interpolation_search import NATIVE_LABEL, search_interpolations
    from .joint_optimize import SearchTimeUp, until
    from .openmpt_output import OpenMPTComparison
    from .openmpt_search import _native_pcm
    from .original_master import _clear_measurements
    from .z_render import make_renderer

    # Build packets and events on the tracker's authored clock; the physical
    # export's mixer can consume those events at a different scanline rate.
    controls = replace(settings, reference_mode='native8', reference_wav='',
                       reference_mod_sha256='', reference_wav_sha256='')
    seed, seed_label = _initial(mod, timeline, controls, options, initial,use_saved=workflow.use_saved)
    fitted,fit_audit=workflow.sample_pass(mod,timeline,settings,options,progress,playback_spf,reference_cues,on_candidate)
    best = winner = deadline = None
    rows = {}
    baseline_key = None
    near_miss = None
    exhaustive = settings.trace_depth == 3 and search_seconds is None
    physical_search = physical_fit is not None and settings.auto_fit and search_seconds != 0
    originals = {}
    interpolating = False

    def checkpoint(fraction, message):
        until(progress, deadline)(fraction, message)

    with OpenMPTComparison(mod, timeline, settings, progress, reference_cues=reference_cues,
                           samples_per_frame=playback_spf or samples_per_frame(controls),
                           physical_encore=physical_encore) as comparison:
        fit_reference=(fit_audit or {}).get('openmpt48_fit',{}).get('source_reference_sha256')
        if fit_reference and fit_reference!=comparison.provenance['normalized_pcm_sha256']:
            raise ValueError('The comparison audio changed during the sample pass. Reopen the source and convert again.')
        comparison.trace.callback=on_candidate or comparison.trace.callback
        def elect(bank, row, label):
            nonlocal best, winner
            if row['guard_vetoes']:
                return True
            better = winner is None or row['whole_z'] < winner['whole_z']
            native_tie = label == NATIVE_LABEL and winner is not None and row['whole_z'] == winner['whole_z']
            if better or native_tie:
                if physical_fit and not interpolating and not physical_fit.accepts(bank,progress,link=True):
                    return False
                best, winner = bank, row
            return True

        def measure(bank, label, score=None):
            nonlocal near_miss, deadline, baseline_key
            key = bank.report['rom_sha256']
            if key in rows:
                return rows[key] if elect(bank,rows[key],label) else None
            if hashlib.sha256(bank.rom).hexdigest() != key:
                raise ValueError('Tracker candidate differs from its reported ROM identity.')
            # The baseline must be playable before freezing its cue guards.
            if physical_fit and not physical_fit.accepts(bank,progress,link=best is None):
                return None
            report(progress, None, f'Comparing tracker cartridge {len(rows)+1} with OpenMPT · {label}')
            if score is None:
                score = comparison.measure(bank)
            row = dict(name=label, rom_sha256=key, whole_z=score['z'], whole_snr_db=score['snr_db'],
                       cues=score['cues'], guard_vetoes=score['guard_vetoes'])
            if physical_fit:
                from .encore_arm.pack import BANK_HEADER_BYTES, external_packet_bytes
                row['bank_used_bytes'] = BANK_HEADER_BYTES + sum(external_packet_bytes(p) for p in bank.prepared)
            rows[key] = row
            if not elect(bank,row,label):
                rows.pop(key)
                return None
            if physical_search and not interpolating and not row['guard_vetoes']:
                originals[key] = bank
            if (row['guard_vetoes'] and bank.report.get('tracker_source_packets') and
                    (near_miss is None or row['whole_z'] < near_miss[0]['whole_z'])):
                near_miss = row, bank
            comparison.observe(key,label,row.get('bank_used_bytes',bank.report['used_bytes']),score)
            if baseline_key is None:
                baseline_key = key
                if search_seconds is not None:
                    deadline = time.monotonic() + search_seconds
            return row

        if seed is not None:
            measure(seed, seed_label)
        try:
            checkpoint(None, 'Pricing tracker instruments')
            for label, bank in _allocations(mod, timeline, controls, options, checkpoint, capacity,
                                            physical=bool(physical_fit),physical_fit=physical_fit):
                measure(bank, label)
                checkpoint(None, 'Checking tracker candidates')
            if best is not None and physical_search and settings.trace_depth>=2:
                for label,bank in _encore_precision_trials(mod,timeline,controls,options,lambda:best,checkpoint):
                    measure(bank,label)
            if seed is not None and settings.trace_depth and settings.auto_fit and (best is seed or exhaustive):
                if near_miss:
                    rejected, proposal = near_miss
                    windows = comparison.info()['guard_windows_48k']
                    protected = set()
                    while rejected and rejected['guard_vetoes']:
                        a, b = windows[rejected['guard_vetoes'][0]['cue']]
                        failed = dict(start_sample=math.floor(a * sample_rate(controls)/48000),
                                      end_sample=math.ceil(b * sample_rate(controls)/48000))
                        affected = _cue_packets(proposal, failed, controls)
                        if affected <= protected:
                            break
                        protected.update(affected)
                        repair = _guarded_bank(mod, timeline, controls, seed, proposal, protected, checkpoint)
                        if repair is None:
                            break
                        rejected = measure(repair, 'Restore tracker instruments at protected cues')
                        checkpoint(None, 'Checking protected tracker cues')
                if best is seed or exhaustive:
                    for label, bank in _restore_packets(mod, timeline, controls, seed, options, checkpoint):
                        measure(bank, label)
                        checkpoint(None, 'Checking restored tracker instruments')
        except (SearchTimeUp, CandidateDoesNotFit):
            if best is None and fitted is None:
                raise
        if fitted is not None:
            measure(fitted,'Optimized sample bank')
            for label,bank in _restore_packets(mod,timeline,controls,fitted,options,progress):
                measure(bank,'Optimized bank · '+label)
        if best is None:
            if physical_fit and physical_fit.rejections:
                raise ValueError('No proposed tracker bank fit the physical Encore player. '
                                 +physical_fit.failure_reason())
            raise ValueError('No playable tracker encoding passed the OpenMPT reference checks.')
        search = dict(comparison.info(), baseline=baseline_key, selected=winner['rom_sha256'],
                      candidates=list(rows.values()))
        timing=getattr(physical_fit,'rate_candidates',{}).get(winner['rom_sha256'],{})
        if settings.trace_depth==0 and timing.get('verified_slice_ticks'):
            reason='Quick finished at the verified ARM callback limit; Balanced can audition interpolation.'
            report(progress,None,reason)
            search['interpolation']=dict(complete=False,trials=[],reason=reason,
                                         selected_factors=best.report.get('interpolation_factors',{}))
        elif settings.auto_fit and search_seconds != 0:
            planner = InterpolationBanks(mod,timeline,controls,options,best,progress,physical=bool(physical_fit))
            interpolating = True
            fallback=None
            mode_deadline=None
            bounded=(physical_search and len(planner.eligible_ids)>1 and
                     getattr(physical_fit,'enforce_timing',False) is True and settings.trace_depth in (0,1,2))
            if bounded:
                from .encore_search import search as search_encore
                key=best.report['rom_sha256']
                if key==physical_fit.selected and key in physical_fit.sustained:
                    proof=physical_fit.check_timing(best,progress)
                    if proof.get('passed') and proof.get('direct_sd',{}).get('passed'):
                        fallback=(best,winner,physical_fit.artifacts)
                        mode_deadline=time.monotonic()+(30,90,180)[settings.trace_depth]
                audit=search_encore(planner,comparison,lambda bank:physical_fit.accepts(bank,progress),
                                    rows,measure,winner['whole_z'],settings.trace_depth,until(checkpoint,mode_deadline))
                if mode_deadline is not None:
                    audit['optional_search_seconds']=(30,90,180)[settings.trace_depth]
            else:
                audit = search_interpolations(planner,measure,progress,checkpoint=checkpoint,anchor_z=winner['whole_z'],
                                              individual_native=physical_search and settings.trace_depth>=2)
            if physical_search and audit['trials']:
                best,winner = _timed_interpolation_winner(planner,audit,rows,originals,physical_fit,progress,
                                fallback=fallback,link_limit=(1,3,6)[settings.trace_depth] if bounded else None,
                                link_deadline=mode_deadline)
            audit['selected_factors'] = best.report.get('interpolation_factors', {})
            search.update(interpolation=audit, selected=winner['rom_sha256'], candidates=list(rows.values()))
    manifest = _clear_measurements(best.report)
    manifest.update(settings=asdict(settings), encoder_requested_samples=[asdict(o) for o in options],
                    encode_workflow=workflow.summary(fit_audit),
                    digital_pcm8_sha256=hashlib.sha256(_native_pcm(best,make_renderer())).hexdigest(),
                    encoder_objective='openmpt48', song_zimtohrli_dtw_distance=winner['whole_z'],
                    song_total_snr_db=winner['whole_snr_db'], preview_rate_hz=48000, openmpt48_search=search,
                    pareto_search=comparison.trace.summary(winner['rom_sha256']),
                    tracker_search=dict(selected=winner['rom_sha256'], tested=len(rows),
                                        starting_rom=seed.report['rom_sha256'] if seed else None,
                                        budget_seconds=search_seconds, reference_mode='openmpt48'))
    return replace(best, report=manifest)


def convert_tracker(mod,timeline,settings,options,progress=None,*,initial=None,search_seconds=None,
                    export_scores=False,on_candidate=None,objective='zimtohrli',playback_spf=None,
                    physical_encore=False,reference_cues=(),physical_fit=None,workflow=None):
    """Search legal CDFJ+ instruments. The 6507/Thumb program mixes voices at runtime."""
    from .dac import volume_dac
    from .joint_optimize import SearchTimeUp,until
    from .musical_detail import DetailWatch,compare_decoded_pcm
    from .pareto_space import ParetoSpace
    from .song_snr import SongReference
    from .tracker import rom_budget
    from .z_context import ZRenderScorer
    from .z_render import make_renderer
    from .encode_workflow import EncodeWorkflow
    workflow=workflow or EncodeWorkflow()
    settings,options=workflow.inputs(settings,options)
    if objective not in ('zimtohrli','zimtohrli-only','snr'):
        raise ValueError('Unknown tracker search objective.')
    if search_seconds is not None and (not math.isfinite(search_seconds) or search_seconds<0):
        raise ValueError('The optional search time must be a finite nonnegative value.')
    if len(options)!=len(mod.samples): raise ValueError('A tracker build needs one setting per source sample.')
    capacity=rom_budget(settings)
    if settings.reference_mode=='openmpt48':
        if objective=='snr':
            raise ValueError('OpenMPT tracker selection uses whole-song Zimtohrli and musical cue guards.')
        return _openmpt_tracker(mod,timeline,settings,options,progress,initial=initial,
                                search_seconds=search_seconds,capacity=capacity,playback_spf=playback_spf,
                                physical_encore=physical_encore,reference_cues=reference_cues,on_candidate=on_candidate,
                                physical_fit=physical_fit,workflow=workflow)
    seed,label=_initial(mod,timeline,settings,options,initial,use_saved=workflow.use_saved)
    fitted,fit_audit=workflow.sample_pass(mod,timeline,settings,options,progress,playback_spf,reference_cues,on_candidate)
    reference=SongReference(mod,timeline,settings,progress)
    scorer=ZRenderScorer(reference,timeline,settings,render=make_renderer(),progress=progress)
    space=ParetoSpace(scorer.original,scorer.rate,scorer.presence_groups(),budget_bytes=capacity)
    history=[]; comparisons=[]; repairs=[]; seen=set()
    best=None; pcm=None; z=None; watch=None; deadline=None
    near_miss=None
    measured={}
    if seed is not None:
        previous=seed.report.get('pareto_search',{})
        if previous.get('reference_pcm8_sha256')==space.reference_hash:
            for point in previous.get('points',()):
                values=point.get('values',())
                if point.get('scope')=='song' and len(values)==5 and 0<=values[-1]<=1:
                    measured[point['id']]=values[-1]
            seed_z=seed.report.get('song_zimtohrli_dtw_distance')
            if seed_z is not None and 0<=seed_z<=1:
                measured[seed.report['rom_sha256']]=seed_z
    def checkpoint(fraction,message):
        until(progress,deadline)(fraction,message)
    def consider(candidate,label):
        nonlocal best,pcm,z,watch,deadline,near_miss
        key=candidate.report['rom_sha256']
        if key in seen: return
        seen.add(key)
        if physical_fit and not physical_fit.accepts(candidate,progress,link=best is None):
            return
        report(progress,None,f'Scoring decoded four-voice mix: {label}')
        trial=scorer.pcm8(candidate)
        trial_z=measured[key] if key in measured else scorer.whole_distance_pcm8(trial)
        point=space.observe(trial,trial_z,candidate_id=key,occupied_bytes=candidate.report['used_bytes'],stage=label)
        if on_candidate: on_candidate(point)
        if best is not None:
            check=compare_decoded_pcm(scorer,space,pcm,trial,watch=watch,before_z=z,after_z=trial_z)
            if objective=='zimtohrli':
                take=check['no_regression'] and not check['equivalent_axes']
            elif objective=='snr':
                take=check['trial'][0]<check['incumbent'][0]
            else:
                take=trial_z<z
            if take and physical_fit and not physical_fit.accepts(candidate,progress,link=True):
                take=False
            comparisons.append(dict(check,selected=take,trial_rom=key,stage=label))
            if not take:
                if (not check['worsened_axes'] and check['presence_preserved'] and check['detail_veto']
                        and candidate.report.get('tracker_source_packets')
                        and (near_miss is None or trial_z<near_miss[0])):
                    near_miss=(trial_z,candidate,check['detail_veto'])
                return check['detail_veto']
        else:
            watch=DetailWatch(scorer.original,trial,scorer.rate,scorer.dac,scorer.presence_groups(),
                              progress,dither=settings.output_dither)
            if search_seconds is not None: deadline=time.monotonic()+search_seconds
        best,pcm,z=candidate,trial,trial_z
        history.append(dict(after=point['sequence'],scope='song',incumbent=key))
        if on_candidate: on_candidate(history[-1])
    try:
        if seed is not None: consider(seed,label)
        try:
            checkpoint(None,'Pricing larger tracker instruments')
            for label,candidate in _allocations(mod,timeline,settings,options,checkpoint,capacity,
                                               physical=bool(physical_fit),physical_fit=physical_fit):
                consider(candidate,label)
                checkpoint(None,'Checking remaining tracker sample budget')
            if seed is not None and best is seed and settings.trace_depth and settings.auto_fit:
                if near_miss:
                    _,proposal,veto=near_miss
                    protected=set()
                    for _ in range(len(watch.cues)+1):
                        affected=_cue_packets(proposal,veto,settings)
                        if affected<=protected:break
                        protected.update(affected)
                        repaired=_guarded_bank(mod,timeline,settings,best,proposal,protected,checkpoint)
                        if repaired is None:break
                        decoded=scorer.pcm8(repaired)
                        passes=watch.preserves(pcm,decoded)
                        repairs.append(dict(rom_sha256=repaired.report['rom_sha256'],
                                            protected_instruments=sorted(protected),
                                            failed_cue=None if passes else watch.vetoes[-1]))
                        if passes:
                            consider(repaired,'Restore tracker packets at protected cues')
                            break
                        veto=watch.vetoes[-1]
                        checkpoint(None,'Checking preserved tracker cues')
                if best is seed:
                    for label,candidate in _restore_packets(mod,timeline,settings,seed,options,checkpoint):
                        consider(candidate,label)
                        checkpoint(None,'Checking remaining tracker sample budget')
        except SearchTimeUp:
            if best is None and fitted is None: raise
        except CandidateDoesNotFit:
            if best is None and fitted is None: raise
        if fitted is not None:
            consider(fitted,'Optimized sample bank')
            for label,candidate in _restore_packets(mod,timeline,settings,fitted,options,progress):
                consider(candidate,'Optimized bank · '+label)
        if best is None:
            reason=physical_fit.failure_reason() if physical_fit else ''
            raise ValueError('No playable tracker encoding fit the request. '+reason)
        dac=volume_dac(settings.dual_volume)
        scores=reference.scores((pcm//dac.pcm8_step).astype(np.int16)*dac.preview_step)
        manifest=dict(best.report)
        manifest.update(settings=asdict(settings),encoder_requested_samples=[asdict(o) for o in options],
                        encode_workflow=workflow.summary(fit_audit),
                        digital_pcm8_sha256=hashlib.sha256(pcm).hexdigest(),song_total_snr_db=scores['full'],
                        song_snr_db=scores['audible'],song_zimtohrli_dtw_distance=z,
                        song_presence_distance=scorer.balance_presence(scorer.presence_details_pcm8(pcm)),
                        presence_by_instrument=scorer.presence_details_pcm8(pcm),
                        tracker_search=dict(selected=history[-1]['incumbent'],tested=len(seen),comparisons=comparisons,
                                            starting_rom=seed.report['rom_sha256'] if seed else None,
                                            budget_seconds=search_seconds,packet_repairs=repairs),
                        pareto_search=dict(space.summary(),selected=history[-1]['incumbent'],
                                           incumbents={'song':history[-1]['incumbent']},incumbent_history=history),
                        musical_detail=watch.summary(pcm,scorer.rate))
        if export_scores:
            from .perceptual import distance_pcm8
            manifest['song_zimtohrli_distance']=distance_pcm8(scorer.original,pcm,scorer.rate)
        return replace(best,report=manifest)
    finally:
        space.close()
        scorer.close()
