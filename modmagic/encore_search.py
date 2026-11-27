"""Bound speculative Encore interpolation after the initial cartridge has been fitted."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import local

import numpy as np

from .encore_arm.pack import BANK_HEADER_BYTES, BANK_SIZE, external_packet_bytes
from .interpolation_search import NATIVE_LABEL
from .joint_optimize import SearchTimeUp
from .openmpt_output import record_cartridge
from .progress import WorkUnits, report
from .z_encoder import CandidateDoesNotFit
from .z_render import make_renderer


def ranked_instruments(planner):
    """Estimate audible contribution from scheduled duration, gain and source energy."""
    weights=Counter()
    previous={}
    for frame,changes in [*planner.base.events,(planner.base.frames,dict.fromkeys(range(4)))]:
        for ch,note in changes.items():
            if ch in previous:
                start,sid,gain=previous[ch]
                weights[sid]+=(frame-start)*gain*gain
            if note is not None:
                previous[ch]=(frame,note[0],note[1])
    def priority(sid):
        pcm=planner.source[sid].pcm.astype(np.float64)
        return weights[sid]*float(np.mean(pcm*pcm))
    return sorted(planner.eligible_ids,key=lambda sid:(-priority(sid),sid))


def search(planner,comparison,accept,known,commit,anchor_z,depth,checkpoint):
    # Each mode has a finite number of independent probes and follow-ups.
    # A disappointing low factor is a heuristic, never a proof about all factors.
    names=('Quick','Balanced','Deep')
    probes,followups,combinations=((4,1,1),(10,4,3),(31,10,6))[depth]
    probe_factors=((2,),(2,),(1,2,4))[depth]
    extra_factors=((4,),(3,4),(3,5,6,8))[depth]
    max_workers=min((2,3,4)[depth],comparison.scorer.workers)
    audit=dict(mode=names[depth],instruments=list(planner.eligible_ids),factors=list(range(1,9)),
               trials=[],complete=False,pruned={},workers=max_workers,gpu=comparison.scorer.gpu_name)
    worker=local()
    seen=set()
    best_solos={}
    bank_base=BANK_HEADER_BYTES+sum(external_packet_bytes(p) for p in planner.base.prepared)
    def fits(factors):
        used=bank_base
        for sid,factor in factors.items():
            src=planner.source[sid]
            n=len(src.pcm)*factor
            if n>65535: return False
            used+=(((n+511)//512)*512 if n>1 or src.pcm[0] else 0)-external_packet_bytes(planner.base.prepared[sid])
        return used<=BANK_SIZE
    def score(bank):
        if not hasattr(worker,'renderer'): worker.renderer=make_renderer()
        audio=record_cartridge(bank,worker.renderer,samples_per_frame=comparison.count,
                               physical_encore=comparison.physical_encore)
        return comparison.measure_recording(audio,stop_on_veto=True)
    def prune(reason):
        audit['pruned'][reason]=audit['pruned'].get(reason,0)+1
    def batch(pool,proposals):
        jobs=[]
        def finish():
            factors,label,bank,future=jobs.pop(0)
            key=bank.report['rom_sha256']
            # The planner, user callbacks, Pareto trace and physical fitter all
            # stay on this thread. Workers only read the initialized comparison.
            row=known.get(key)
            if row is None:
                value=future.result()
                if value['guard_vetoes']:
                    row=dict(whole_z=None,guard_vetoes=value['guard_vetoes'])
                    prune('failed cue guard before whole-song scoring')
                else: row=commit(bank,label,value)
            if row is None: return
            passed=not row['guard_vetoes']
            entry=dict(name=label,factors=dict(factors),rom_sha256=key,whole_z=row['whole_z'],
                       status='scored' if passed else 'guard veto')
            audit['trials'].append(entry)
            if passed and len(factors)==1 and row['whole_z']<anchor_z:
                sid,factor=next(iter(factors.items()))
                current=best_solos.get(sid)
                if current is None or row['whole_z']<current[0]:
                    best_solos[sid]=(row['whole_z'],factor)
            if label==NATIVE_LABEL: audit['native_z']=row['whole_z']
        for factors,label in proposals:
            identity=tuple(sorted(factors.items()))
            if identity in seen: continue
            seen.add(identity)
            try:
                report(checkpoint,None,WorkUnits(f'{names[depth]} · {label}',len(seen)-1,limit,'candidate limit'))
            except SearchTimeUp:
                while jobs: finish()
                raise
            if not fits(factors):
                prune('sample or sector capacity');continue
            try: bank=planner.trial(factors)
            except CandidateDoesNotFit:
                prune('infeasible geometry or score');continue
            if not accept(bank):
                prune('physical layout');continue
            key=bank.report['rom_sha256']
            future=None if key in known else pool.submit(score,bank)
            jobs.append((factors,label,bank,future))
            if len(jobs)>=max_workers: finish()
        while jobs: finish()
    def solo(sid,k): return ({sid:k},f'Interpolation · instrument {sid} at {k}×')
    ids=ranked_instruments(planner)
    eligible=[sid for sid in ids if any(fits({sid:k}) for k in probe_factors)]
    chosen=eligible[:probes]
    audit['pruned']['instruments outside probe capacity']=len(ids)-len(eligible)
    audit['pruned']['instruments outside mode budget']=len(eligible)-len(chosen)
    limit=1+len(chosen)*len(probe_factors)+followups*len(extra_factors)+combinations
    audit['proposal_limit']=limit
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            if ids: batch(pool,[(dict.fromkeys(ids,1),NATIVE_LABEL)])
            batch(pool,[solo(sid,k) for sid in chosen for k in probe_factors])
            winners=sorted(best_solos,key=lambda s:best_solos[s][0])[:followups]
            batch(pool,[solo(sid,k) for sid in winners for k in extra_factors])
            winners=sorted(best_solos,key=lambda s:best_solos[s][0])
            if len(winners)>1:
                retained={winners[0]:best_solos[winners[0]][1]}
                best=best_solos[winners[0]][0]
                for sid in winners[1:1+combinations]:
                    proposal={**retained,sid:best_solos[sid][1]}
                    start=len(audit['trials'])
                    batch(pool,[(proposal,'Interpolation · combined '+', '.join(f'#{s} {k}×' for s,k in proposal.items()))])
                    if len(audit['trials'])>start:
                        row=audit['trials'][-1]
                        if row['status']=='scored' and row['whole_z']<best:
                            retained,best=proposal,row['whole_z']
        audit['complete']=True
    except SearchTimeUp:
        audit['reason']='Search time limit reached'
    return audit
