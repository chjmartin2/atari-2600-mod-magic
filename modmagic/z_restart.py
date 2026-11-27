"""Bound an alternate cold allocation and repair donors that lose their mixed detail."""
from dataclasses import replace

from .convert import SampleSettings
from .progress import report
from .z_encoder import CandidateDoesNotFit


def restart_options(initial,settings,seconds,start_z,final_z):
    """Try one independent start on short songs and stalled held-control layouts."""
    prior=initial.report.get('z_restart',{})
    if prior.get('attempted') and prior.get('depth',0)>=settings.trace_depth+1:
        return None
    approximate=initial.report.get('event_approximation',{}).get('profile')
    stalled=start_z>0 and start_z-final_z<.035*start_z
    if seconds>90 and not (approximate and stalled):
        return None
    # A trained Trace bank or external compact layout has its own sample
    # search. Preserve explicitly protected options in the remaining cases.
    if initial.report.get('event_compaction') or any(o.codec in ('trace24','traceflex') for o in initial.sample_settings):
        return None
    active={row['sample'] for row in initial.report['sample_analysis'] if row.get('stored_points',0)>1}
    if not any(initial.prepared[i].bits!=8 or initial.prepared[i].divide!=1 for i in active):
        return None
    raw=initial.report.get('encoder_requested_samples',())
    starting=[SampleSettings(**o) for o in raw] if len(raw)==len(initial.sample_settings) else initial.sample_settings
    options=[]
    for requested,current in zip(starting,initial.sample_settings):
        if current.locked or current.mute or current.force_codec or current.trace_reuse or current.codec=='native':
            options.append(current)
        else:
            options.append(replace(requested,codec='pcm',bits=8,divide=1,vq_usage=False))
    return options


def compare_restart(incumbent,alternate,build,score,progress=None,on_incumbent=None):
    """Compare both complete ROMs and a few feasible mixtures at their real schedules."""
    before=score.presence_details(incumbent)
    after=score.presence_details(alternate)
    ids=[i for i in before if i and (incumbent.prepared[i].packed!=alternate.prepared[i].packed or
                                      incumbent.prepared[i].trace_book!=alternate.prepared[i].trace_book)]
    donors={i for i in ids if (len(alternate.prepared[i].packed)<len(incumbent.prepared[i].packed) and
                                not score.presence_accepts(after[i],before[i])) or
                              score.packet_activity(alternate.prepared[i].pcm)<score.packet_activity(incumbent.prepared[i].pcm)}
    mixes=[('fresh allocation',None)]
    if donors:
        mixes.append(('restore instrument donors',set(ids)-donors))
    beneficiaries=sorted((i for i in ids if after[i]<before[i] and i not in donors),key=lambda i:after[i]-before[i])
    for count in (2,4):
        if beneficiaries:
            mixes.append((f'{min(count,len(beneficiaries))} strongest instrument improvements',set(beneficiaries[:count])))
    champion=incumbent
    values=[]
    seen={incumbent.report['rom_sha256']}
    top=(float(score(incumbent,'restart incumbent',())),score.balance_presence(before),incumbent.report['used_bytes'])
    try:
        for label,changes in mixes:
            entry={'proposal':label,'accepted':False}
            values.append(entry)
            if changes is None:
                result=alternate
            else:
                prepared=incumbent.prepared.copy()
                options=incumbent.sample_settings.copy()
                for i in changes:
                    prepared[i],options[i-1]=alternate.prepared[i],alternate.sample_settings[i-1]
                profile_source=alternate if label=='restore instrument donors' else incumbent
                build.set_event_profile(profile_source.report.get('event_approximation',{}).get('profile'))
                try:
                    result=build(prepared,options)
                except CandidateDoesNotFit:
                    entry['reason']='exceeds cartridge layout'
                    continue
            digest=result.report['rom_sha256']
            if digest in seen:
                entry['reason']='duplicate cartridge'
                continue
            seen.add(digest)
            if not score.preserves(champion,result) or not score.preserves(incumbent,result):
                entry['reason']='instrument preservation'
                continue
            report(progress,None,'Comparing alternate allocation with the entire song')
            rank=(float(score(result,'independent allocation',())),score.presence(result),result.report['used_bytes'])
            entry.update(distance=rank[0],presence=rank[1],occupied_bytes=rank[2])
            if rank<top:
                top,champion=rank,result
                if on_incumbent:on_incumbent(champion)
                entry['accepted']=True
    finally:
        build.set_event_profile(champion.report.get('event_approximation',{}).get('profile'))
    return champion,top,values
