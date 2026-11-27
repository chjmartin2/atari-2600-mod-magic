"""Select playable Original Harmony banks against a signed-16-bit OpenMPT source."""
from contextlib import ExitStack
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import numpy as np

from .audio import uses_current_clock
from .convert import SampleSettings, Settings
from .dac import volume_dac
from .encode_workflow import EncodeWorkflow
from .musical_detail import DetailCue
from .openmpt_trace import OpenMPTTrace, RecordingReference
from .progress import BuildStep, report

RATE=48000


def _native_pcm(result, renderer):
    if hasattr(renderer,'pcm8'):
        return renderer.pcm8(result)
    return volume_dac(result.report['settings'].get('dual_volume',False)).pcm8(renderer(result),validate=True)


def listening_pcm(result):
    """Round the scored physical-clock recording to signed16 for listening."""
    from .openmpt_output import record_cartridge
    from .z_render import make_renderer
    waveform=record_cartridge(result,make_renderer())
    return np.clip(np.rint(waveform*32768),-32768,32767).astype(np.int16)


def _read_bank(path,mod,timeline,cfg,options,*,archive=False):
    from .z_cartridge import read_cartridge
    path=Path(path)
    info=json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    seed=read_cartridge(path,mod,timeline,Settings(**info['settings']))
    return _compatible_bank(seed,mod,timeline,cfg,options,archive=archive)


def _compatible_bank(seed,mod,timeline,cfg,options,*,archive=False):
    from .original_floor import _accepts_samples, _compatible_settings, _adapt
    info=seed.report
    old=Settings(**info['settings'])
    default_bits=4 if all(o==SampleSettings() for o in options) else 8
    if (len(seed.rom)!=32768 or old.cartridge_target!='harmony' or not _compatible_settings(old,cfg)
            or (not archive and old.output_dither!=cfg.output_dither)
            or not _accepts_samples(info,options,archive,fresh_bits=default_bits)):
        raise ValueError('The candidate must match the Original Harmony mode, playback controls and instrument edits.')
    if not archive and not uses_current_clock(info):
        raise ValueError('An explicit candidate must use the NTSC console clock.')
    return _adapt(seed,mod,timeline,cfg)


def _baseline(mod,timeline,cfg,options,initial,progress,*,use_saved=True):
    from .z_cartridge import read_cartridge_bytes, verified_master_path
    from .z_export import CartridgeBuilder, _starting_builds
    if use_saved and initial is not None:
        seed=read_cartridge_bytes(initial.rom,initial.report,mod,timeline,Settings(**initial.report['settings']))
        return _compatible_bank(seed,mod,timeline,cfg,options,archive=True),'Starting cartridge',None
    path=verified_master_path(mod) if use_saved else None
    skipped=None
    if path is not None and path.is_file():
        try:
            return _read_bank(path,mod,timeline,cfg,options,archive=True),'Verified master',None
        except (OSError,ValueError,KeyError) as exc:
            skipped=str(exc)
    build=CartridgeBuilder(mod,timeline,cfg,compact=True)
    seed,label=next(_starting_builds(mod,timeline,cfg,options,build,progress))
    return seed,label,skipped


def _cue_windows(reference,baseline,extra):
    """Watch the opening, requested musical cues, and exposed tones/attacks in each third."""
    limit=len(reference)
    width=min(limit,round(.75*RATE))
    spans={(0,min(4*RATE,limit))}
    for start,stop in extra:
        if not math.isfinite(start) or not math.isfinite(stop) or not 0<=start<stop:
            raise ValueError('A reference cue needs a finite, increasing time interval in seconds.')
        a,b=round(start*RATE),min(limit,round(stop*RATE))
        if a>=b:
            raise ValueError('A reference cue starts outside the selected passage.')
        spans.add((a,b))
    scout=np.unique(np.linspace(0,limit-width,min(24,1+limit//width),dtype=int))
    for indices in np.array_split(scout,min(len(scout),3)):
        exposed=[]
        for start in indices:
            a=int(start); b=a+width
            cue=DetailCue(reference[a:b],RATE,normalized=True)
            exposed.append(((a,b),cue.losses(baseline[a:b])))
        for role in ('tone','attack'):
            present=[(s,values[role]) for s,values in exposed if values[role] is not None]
            if present:spans.add(max(present,key=lambda item:item[1])[0])
    return sorted(spans)


def convert_openmpt48(mod,timeline,settings,options,progress=None,*,initial=None,candidate_cartridges=(),
                      reference_cues=(),search_seconds=None,output_samples_per_frame=None,on_candidate=None,
                      fit_player=None,fit_exact_player=None,on_incumbent=None,workflow=EncodeWorkflow()):
    started=time.monotonic()
    from .openmpt_banks import new_banks
    from .openmpt_reference import load_reference
    from .target_recording import Analysis48Scorer, pad_to_frames
    from .openmpt_output import record_cartridge
    from .z_render import make_renderer
    if settings.cartridge_target!='harmony' or settings.size_kib!=32 or settings.mixer_rate not in (7867,15734):
        raise ValueError('OpenMPT cartridge scoring needs a 32 KiB Original Harmony kernel.')
    if search_seconds is not None and (not math.isfinite(search_seconds) or search_seconds<0):
        raise ValueError('Search time must be finite and nonnegative.')
    settings,options=workflow.inputs(settings,options)
    cfg=replace(settings,reference_mode='native8',reference_wav='',reference_wav_sha256='',reference_mod_sha256='')
    notify=progress
    event_sink=on_candidate or getattr(notify,'candidate',None)
    stages=5 if workflow.fit_samples else 4
    fitted=sample_audit=None
    if workflow.fit_samples:
        progress=BuildStep(notify,1,stages,'Optimize all used samples against OpenMPT')
        fitted,sample_audit=workflow.sample_pass(mod,timeline,settings,options,progress,
                                                 output_samples_per_frame,reference_cues,event_sink)
    progress=BuildStep(notify,stages-3,stages,'Prepare starting cartridge')
    try:
        base,label,skipped=_baseline(mod,timeline,cfg,options,initial,progress,use_saved=workflow.use_saved)
    except ValueError as exc:
        if fitted is None or not str(exc).startswith('Could not pack a starting cartridge'):
            raise
        base,label,skipped=fitted,'Optimized sample bank',None
    renderer=make_renderer()
    def recording(bank):
        if not uses_current_clock(bank.report) or bank.frames!=base.frames:
            raise ValueError('A contender differs from the complete console-clock playback schedule.')
        return record_cartridge(bank,renderer,samples_per_frame=output_samples_per_frame)

    proposals_complete=True
    until=None
    def source_banks():
        nonlocal proposals_complete,until
        yield base,label,'baseline',True
        for path in candidate_cartridges if workflow.use_saved else ():
            yield _read_bank(path,mod,timeline,cfg,options),Path(path).name,'project',True
        parents=[(base,'sample refit',{})]
        if fitted is not None:
            yield fitted,'Optimized sample bank','sample optimizer',True
            same_fitted=fitted.report['rom_sha256']==base.report['rom_sha256']
            parents.append((fitted,'optimized bank refit',dict(fitted_trace=True,trace_only=same_fitted)))
        # Explicit challengers always get a complete comparison. Only
        # generating additional refits is subject to an optional time limit.
        until=None if search_seconds is None else time.monotonic()+search_seconds
        if search_seconds==0:
            proposals_complete=False
            return
        # An infeasible starting image can make this generator span both the
        # initial packing stage and the later candidate-comparison stage.
        for parent,group,extra in parents:
            for name,bank in new_banks(mod,timeline,cfg,parent,lambda f,msg:progress(f,msg),**extra):
                yield bank,(f'Optimized bank · {name}' if extra else name),group,False
                if until is not None and time.monotonic()>=until and banks:
                    proposals_complete=False
                    return

    banks={}
    infeasible=[]
    def playable_banks():
        from .harmony2x import Harmony2xCapacityError
        fitted={}
        for bank,name,group,full in source_banks():
            if fit_player is not None:
                master_key=bank.report['rom_sha256']
                if master_key not in fitted:
                    report(progress,None,f'Packing double-rate candidate · {name}')
                    try:
                        fitted[master_key]=fit_player(bank,progress)
                    except Harmony2xCapacityError as exc:
                        fitted[master_key]=None
                        infeasible.append(dict(name=name,master_rom_sha256=master_key,reason=str(exc)))
                bank=fitted[master_key]
                if bank is None:
                    continue
            yield bank,name,group,full

    proposals=playable_banks()
    first=next(proposals,None)
    if first is None:
        from .harmony2x import Harmony2xCapacityError
        raise Harmony2xCapacityError('None of the tested instrument banks fit the double-rate cartridge. '
                                    + (infeasible[0]['reason'] if infeasible else ''))
    initial_bank,initial_label,initial_group,_=first
    if on_incumbent:
        on_incumbent(initial_bank)
    # A full-song timing check can start as soon as an image exists. Its CPU
    # emulation is independent of the 192 kHz source render and resampling.
    progress=BuildStep(notify,stages-2,stages,'Prepare OpenMPT reference')
    source,provenance=load_reference(mod,timeline,settings,progress)
    fit_reference=(sample_audit or {}).get('openmpt48_fit',{}).get('source_reference_sha256')
    if fit_reference and fit_reference!=provenance['normalized_pcm_sha256']:
        raise ValueError('The comparison audio changed during the sample pass. Reopen the source and convert again.')
    if source.dtype!=np.float32 or source.ndim!=1 or not len(source):
        raise ValueError('Expected a signed16-derived, normalized mono 48 kHz OpenMPT reference.')
    progress=BuildStep(notify,stages-1,stages,'Compare candidate cartridges')
    initial_audio=recording(initial_bank)
    n=max(len(source),len(initial_audio))
    reference=pad_to_frames(source,n)
    windows=_cue_windows(source,pad_to_frames(initial_audio,n),reference_cues)
    margin=.25
    report(progress,None,'Measuring tone and attack guards against the OpenMPT reference')
    rows=[]
    short={}
    trace=OpenMPTTrace(on_candidate or getattr(notify,'candidate',None))
    exhaustive=settings.trace_depth==3
    with ExitStack() as stack:
        clips=[(a,b,DetailCue(reference[a:b],RATE,normalized=True),RecordingReference(reference[a:b]),
                stack.enter_context(Analysis48Scorer(reference[a:b]))) for a,b in windows]
        whole=stack.enter_context(Analysis48Scorer(reference))
        whole_reference=RecordingReference(reference)
        workers=whole.workers if exhaustive and search_seconds is None else 1
        if on_incumbent is not None:
            # The simultaneous full-song Stella preflight also needs CPU time.
            workers=min(workers,6)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=workers)) if workers>1 else None
        pending=deque()
        def full_metrics(x):
            return whole.score(x),whole_reference.errors(x)
        incumbent = None
        def whole_result(row, bank, metrics):
            nonlocal incumbent
            row['whole_z'],errors=metrics
            row['whole_snr_db']=errors['snr_db']
            if on_incumbent and not row['guard_vetoes']:
                rank=(row['whole_z'],banks[row['rom_sha256']][1])
                if incumbent is None or rank < incumbent:
                    incumbent=rank
                    on_incumbent(bank)
            trace.add(row['rom_sha256'],row['name'],bank.report['used_bytes'],errors,row['cues'],
                      row['whole_z'],row['guard_vetoes'])
        def finish_one():
            row,bank,future=pending.popleft()
            whole_result(row,bank,future.result())
        def measure(bank,name,group,*,audio=None,full=False):
            key=bank.report['rom_sha256']
            if key!=sha256(bank.rom).hexdigest():
                raise ValueError('Candidate ROM and manifest have different hashes.')
            if key in banks:
                original_row=rows[banks[key][1]]
                original_row['also_proposed_by'].append(name)
                if fit_player is not None and bank.report['master_rom_sha256']!=original_row['master_rom_sha256']:
                    original_row.setdefault('also_proposed_masters',[]).append(bank.report['master_rom_sha256'])
                if full and 'whole_z' not in original_row:
                    x=pad_to_frames(recording(bank),n)
                    whole_result(original_row,bank,full_metrics(x))
                return original_row
            report(progress,None,f'Candidate {len(rows)+1} · {name}')
            x=pad_to_frames(recording(bank) if audio is None else audio,n)
            cues=[];veto=[]
            for i,(a,b,detail,cue_reference,scorer) in enumerate(clips):
                clip=x[a:b]
                cache_key=(i,sha256(clip).digest())
                if cache_key not in short:
                    errors=cue_reference.errors(clip)
                    short[cache_key]=dict(z=scorer.score(clip),rms=errors['rms'],mae=errors['mae'],**detail.losses(clip))
                metrics=short[cache_key]
                cues.append(metrics)
                if rows:
                    for part in ('tone','attack'):
                        baseline=rows[0]['cues'][i][part]
                        if baseline is not None and metrics[part]>baseline+margin+1e-7:
                            veto.append(dict(cue=i,role=part,increase_db=metrics[part]-baseline))
            row=dict(name=name,source=group,rom_sha256=key,cues=cues,guard_vetoes=veto,
                     mean_cue_z=float(np.mean([c['z'] for c in cues])),also_proposed_by=[])
            if fit_player is not None:
                row.update(master_rom_sha256=bank.report['master_rom_sha256'],
                           refitted_instruments=bank.report.get('double_rate_refit',{}).get('samples',[]))
            banks[key]=(bank,len(rows));rows.append(row)
            errors=dict(rms=math.sqrt(sum(m['rms']**2 for m in cues)/len(cues)),
                        mae=sum(m['mae'] for m in cues)/len(cues))
            trace.add(key,name,bank.report['used_bytes'],errors,cues,row['mean_cue_z'],veto,'openmpt:cues')
            if full:
                whole_result(row,bank,full_metrics(x))
            elif exhaustive and search_seconds is None and not veto:
                if pool is None:
                    whole_result(row,bank,full_metrics(x))
                else:
                    if len(pending)>=workers:
                        finish_one()
                    pending.append((row,bank,pool.submit(full_metrics,x)))
            return row
        measure(initial_bank,initial_label,initial_group,audio=initial_audio,full=True)
        del initial_audio
        for bank,name,group,full in proposals:
            measure(bank,name,group,full=full)
        progress=BuildStep(notify,stages,stages,'Score whole-song finalists')
        remaining=len(pending)
        for i in range(remaining):
            BuildStep(progress,i+1,remaining,f'Finishing whole-song comparison {i+1} of {remaining}')
            finish_one()
        eligible=sorted((r for r in rows if 'whole_z' not in r and not r['guard_vetoes']),
                        key=lambda r:r['mean_cue_z'])
        if exhaustive:
            finalists=eligible
        else:
            # Give each starting layout its own shortlist. Adding the sample pass
            # must preserve the ordinary cartridge search's whole-song finalists.
            finalists=[row for group in ('sample refit','optimized bank refit')
                       for row in [r for r in eligible if r['source']==group][:2+max(0,settings.trace_depth)]]
        for index,row in enumerate(finalists,1):
            BuildStep(progress,index,len(finalists),f"Finalist {index} of {len(finalists)} · {row['name']}")
            x=pad_to_frames(recording(banks[row['rom_sha256']][0]),n)
            whole_result(row,banks[row['rom_sha256']][0],full_metrics(x))
        def eligible_winner(native_key=None):
            return min((r for r in rows if not r['guard_vetoes'] and 'whole_z' in r),
                       key=lambda r:(r['whole_z'], r['rom_sha256']!=native_key))

        winner=eligible_winner()
        interpolation=None
        if settings.auto_fit and search_seconds!=0:
            from .interpolation import InterpolationBanks
            from .interpolation_search import search_interpolations
            from .harmony2x import Harmony2xCapacityError
            from .joint_optimize import SearchTimeUp
            from .z_encoder import CandidateDoesNotFit
            anchor=banks[winner['rom_sha256']][0]
            planner=InterpolationBanks(mod,timeline,cfg,options,anchor,progress)
            def checkpoint(fraction,message):
                if until is not None and time.monotonic()>=until:
                    raise SearchTimeUp()
                report(progress,fraction,message)
            def score_interpolation(bank,name):
                if fit_player is not None:
                    # Capacity repairs can change instruments. An interpolation
                    # trial must fit intact in the double-rate firmware.
                    try:
                        bank=(fit_exact_player or fit_player)(bank,progress)
                    except Harmony2xCapacityError as exc:
                        raise CandidateDoesNotFit(str(exc)) from exc
                    if bank.report.get('double_rate_refit',{}).get('samples'):
                        raise CandidateDoesNotFit('The double-rate player needs to change instrument encodings.')
                row=measure(bank,name,'sample interpolation',full=True)
                row['bank_used_bytes']=bank.report['used_bytes']
                return row
            interpolation=search_interpolations(planner,score_interpolation,progress,
                                                checkpoint=checkpoint,anchor_z=winner['whole_z'])
            native=next(iter(interpolation['trials']),{})
            winner=eligible_winner(native.get('rom_sha256'))
    selected=banks[winner['rom_sha256']][0]
    count=output_samples_per_frame or initial_bank.report['samples_per_frame']
    reference_endpoint=('Stella 7.0 mono TIA, console crystal clock, fixed gain, continuous from reset'
                        if count==262 and settings.dual_volume and settings.display_mode=='scope96' else
                        'Modeled cartridge mono volume output on the NTSC clock, fixed gain')
    search=dict(reference=provenance,endpoint=reference_endpoint,search_elapsed_seconds=time.monotonic()-started,
                rate_hz=RATE,source_frames=len(source),scored_frames=n,scope='Whole-song Z after fixed-window tone and attack guards',
                guard_margin_db=margin,guard_source='Starting cartridge',guard_windows_48k=windows,
                source_reference_sha256=sha256(source).hexdigest(),baseline=initial_bank.report['rom_sha256'],
                selected=winner['rom_sha256'],candidates=rows,
                comparison_samples_per_frame=count,
                candidate_family='Starting bank, supplied cartridges and supported single-instrument refits of the starting bank',
                proposal_search_complete=proposals_complete,
                eligible_candidates=sum(not r['guard_vetoes'] for r in rows),
                scored_eligible_candidates=sum(not r['guard_vetoes'] and 'whole_z' in r for r in rows),
                full_song_scoring=dict(workers=workers,gpu=whole.gpu_name,cuda_certified=whole.certified_scores,
                                       tapered_certificates=whole.tapered_scores,
                                       unrestricted_cpu=whole.unrestricted_cpu_scores,cache_hits=whole.cached_scores),
                exhaustive_over_eligible_refits=exhaustive and proposals_complete)
    if fit_player is not None:
        search.update(candidate_family='Physically packed double-rate players from the starting bank, supplied cartridges '
                      'and supported single-instrument refits',infeasible_masters=infeasible,
                      guard_source='First playable double-rate candidate',
                      baseline_master_sha256=initial_bank.report['master_rom_sha256'])
    if interpolation is not None:
        interpolation['selected_factors']=selected.report.get('interpolation_factors',{})
        search['interpolation']=interpolation
        search['candidate_family']+=', native PCM and band-limited sample interpolation through 8×'
    if skipped:search['unavailable_verified_master']=skipped
    if workflow.fit_samples:
        search['candidate_family']+='; optimized sample bank and its single-instrument refits'
    from .original_master import _clear_measurements
    manifest=_clear_measurements(selected.report)
    manifest.update(settings=asdict(settings),encoder_requested_samples=[asdict(o) for o in options],
                    encode_workflow=workflow.summary(sample_audit),
                    encoder_objective='openmpt48',digital_pcm8_sha256=sha256(_native_pcm(selected,renderer)).hexdigest(),
                    openmpt48_search=search,preview_rate_hz=RATE,pareto_search=trace.summary(winner['rom_sha256']))
    if count==selected.report['samples_per_frame']:
        manifest.update(song_zimtohrli_dtw_distance=winner['whole_z'],song_total_snr_db=winner['whole_snr_db'])
    return replace(selected,report=manifest)
