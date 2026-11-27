"""Build complete cartridges and compare their final DAC output against the original mix."""
from collections import OrderedDict
from dataclasses import asdict, replace
import hashlib
import math
import time

from .arm_player import EVENTS
from .convert import _build_rom, compile_events, pack_voice_events, payload_layout, plan_rom, seed_settings_match, trace_layout
from .event_detail import PROFILES, apply_profile
from .progress import report
from .shared_vq import BudgetError
from .song_snr import SongReference
from .z_context import ZRenderScorer
from .z_encoder import CandidateDoesNotFit, _vq_seed
from .z_render import make_renderer
from .z_refine_cues import changed_ticks


def _layout_rejection(error):
    message = str(error)
    return isinstance(error, BudgetError) or message.startswith((
        'ARM code overlaps graphics tables.', 'Section playback requires adapting',
        'A cartridge must use one Trace24 selector layout.',
        'The current player supports at most 65,535 points',
    )) or message.endswith('loop is too short for this pitch/downsampling setting.')


class CartridgeBuilder:
    def __init__(self, mod, timeline, settings, *, compact=False):
        self.mod, self.timeline, self.settings = mod, timeline, settings
        self.original_timeline = timeline
        self.event_profile = None
        self.compiled = OrderedDict()
        self.legacy_bytes={}
        self.scheduling_timeline=changed_ticks(timeline)
        self.compact = compact and settings.mixer_rate==15734 and settings.display_mode=='scope96'
        self.fixed_sections = None

    def set_event_profile(self, profile):
        if profile != self.event_profile:
            self.timeline = apply_profile(self.original_timeline, profile) if profile else self.original_timeline
            self.event_profile = profile
            self.compiled.clear()
            self.legacy_bytes.clear()
            self.scheduling_timeline=changed_ticks(self.timeline)

    def remember_events(self, prepared, stream, events, frames):
        if self.compact:
            from .event_sharing import share_event_tables
            stream = share_event_tables(stream, EVENTS)
        shape=tuple((len(p.pcm),p.loop_start,p.divide) for p in prepared)
        self.compiled[shape]=stream,events,frames
        self.compiled.move_to_end(shape)
        if len(self.compiled)>16:
            key,_=self.compiled.popitem(last=False)
            self.legacy_bytes.pop(key,None)

    def __call__(self, prepared, options):
        # Playback instructions depend on geometry. Editing waveform or dictionary
        # bytes at fixed geometry reuses exactly the same serialized event stream.
        shape = tuple((len(p.pcm),p.loop_start,p.divide) for p in prepared)
        if shape not in self.compiled:
            try:
                self.remember_events(prepared,*compile_events(self.timeline,prepared,self.settings,
                                     scheduling_timeline=self.scheduling_timeline))
            except ValueError as error:
                if _layout_rejection(error):
                    raise CandidateDoesNotFit(str(error)) from error
                raise
        self.compiled.move_to_end(shape)
        stream, events, frames = self.compiled[shape]
        result = self._pack(prepared, options, stream, events, frames,
                            self.legacy_bytes.get(shape), self.fixed_sections)
        self.legacy_bytes[shape] = result.report['legacy_event_bytes']
        return result

    def build_events(self, prepared, options, events, frames):
        """Pack the proposed instructions and verify them from the emitted ROM."""
        from . import led_filter, packed_events
        switches = led_filter.schedule(self.timeline, self.settings, frames)
        packed_events.validate_voices(events, prepared, frames)
        scheduled = dict(events)
        for frame in switches:
            scheduled.setdefault(frame, {})
        ordered = sorted(scheduled.items())
        stream, legacy = pack_voice_events(self.timeline, self.settings, ordered, frames, share_channels=True)
        # A fixed-layout fallback retains its old event stream, so it cannot
        # represent an explicit schedule even when the sample geometries match.
        result = self._pack(prepared, options, stream, ordered, frames, legacy, None)
        decoded = packed_events.read_rewrite(result.rom, result.report)
        if decoded != (packed_events.canonical(ordered), packed_events.filter_changes(switches), frames):
            raise ValueError('Packed rewrite differs from its proposed playback instructions.')
        from .z_cartridge import _packets
        import numpy as np
        playback = _packets(result.rom, result.report, options)
        for actual, expected in zip(playback, prepared, strict=True):
            if (actual.loop_start != expected.loop_start or actual.bits != expected.bits
                    or not np.array_equal(actual.pcm, expected.pcm)):
                raise ValueError('Packed rewrite differs from its proposed sample playback.')
        result.events = decoded[0]
        result.report['joint_event_schedule'] = 1
        return result

    def _pack(self, prepared, options, stream, events, frames, legacy_bytes, fallback_layout):
        capacity = 32768
        if self.settings.cartridge_target == 'tracker':
            from .tracker import rom_budget
            capacity = rom_budget(self.settings)
        try:
            shared = trace_layout(prepared,stream,self.settings)
            occupied = (shared.end if shared else
                        payload_layout(prepared,(EVENTS+len(stream)+3)&~3)[2])
            if shared is None and occupied > capacity:
                shared = trace_layout(prepared,stream,self.settings,reclaim_pcm_vq=True)
                if shared is not None:
                    occupied = shared.end
            compact_layout=False
            if self.compact:
                candidate=trace_layout(prepared,stream,self.settings,compact_scope96=True)
                if candidate is not None and candidate.end<occupied:
                    shared,occupied=candidate,candidate.end
                    compact_layout=True
            if occupied > capacity:
                if fallback_layout is not None:
                    fallback=fallback_layout.try_build(prepared,options)
                    if fallback is not None:
                        return fallback
                raise CandidateDoesNotFit(f'Candidate uses {occupied:,} bytes.')
            plan = (prepared,stream,events,frames,options,[],occupied)
            result = _build_rom(self.mod,self.timeline,self.settings,plan,shared=shared,
                                legacy_bytes=legacy_bytes)
            if compact_layout:
                result.report['sample_packing']='Overlapping immutable packets in scope96 cartridge gaps'
        except ValueError as error:
            if _layout_rejection(error):
                raise CandidateDoesNotFit(str(error)) from error
            raise
        if len(result.rom)!=capacity or result.report['used_bytes']>capacity:
            raise AssertionError('Packed cartridge exceeds the selected tracker capacity.')
        if self.event_profile:
            cadence, cents, step = PROFILES[self.event_profile]
            result.report['event_approximation'] = dict(profile=self.event_profile,
                held_control_cadence=cadence, held_pitch_grid_cents=cents,
                held_volume_step=step, original_note_onsets=True)
        return result


def _seed_builds(mod, timeline, settings, options, build, progress):
    # Preserve a fitting requested preparation. If it overflows, present every
    # distinct, legal rescue layout to the complete-song perceptual comparison.
    source_settings=replace(settings,auto_fit=False)
    used={v.sample for _,voices in timeline.ticks for v in voices if v.sample}
    last_reason='no feasible sample layout'
    seen=set()
    for divider in (None,1,2,4,8,12,16):
        proposed = [replace(opt,codec='pcm') if opt.codec=='auto' and not opt.locked else opt
                    for opt in options]
        seed_vq = set()
        if divider is not None:
            for sid in sorted(used):
                opt=options[sid-1]
                if opt.locked or opt.mute or opt.codec=='native':
                    continue
                if opt.force_codec:
                    proposed[sid-1]=replace(opt,divide=max(divider,opt.divide))
                else:
                    proposed[sid-1]=replace(opt,codec='pcm',bits=8,divide=max(divider,opt.divide))
                    seed_vq.add(sid)
        label='requested instrument settings' if divider is None else f'feasibility seed /{divider}'
        if build.event_profile:
            label += f' (event profile {build.event_profile})'
        report(progress,None,f'Packing {label}')
        try:
            plan=plan_rom(mod,timeline,source_settings,proposed,allow_overflow=True,
                          progress=progress,sections=False)
            prepared, resolved = plan[0], plan[4]
            build.remember_events(prepared,*plan[1:4])
            for sid in sorted(seed_vq):
                sample = prepared[sid]
                if 256+(len(sample.pcm)+15)//16 < len(sample.packed):
                    prepared[sid] = _vq_seed(sample)
                    resolved[sid-1] = replace(resolved[sid-1],codec='vq16')
            result=build(prepared,resolved)
            digest=hashlib.sha256(result.rom).digest()
            if digest not in seen:
                seen.add(digest)
                yield result,label
            if divider is None:
                return
        except ValueError as error:
            if not isinstance(error,CandidateDoesNotFit) and not _layout_rejection(error):
                raise
            last_reason=str(error)
    return None if seen else last_reason


def harmonic_cue_report(reference, candidate, rate, groups):
    """Measure the selected playback on the same mixed cues used to audit instruments."""
    from .harmonic_metric import HarmonicReference
    instruments = {}
    for instrument, spans in groups.items():
        for start, end in spans:
            ids = instruments.setdefault((start, end), set())
            if int(instrument) > 0:
                ids.add(int(instrument))
    cues = []
    for (start, end), ids in sorted(instruments.items()):
        metric = HarmonicReference(reference[start:end], rate)
        cues.append(dict(start_sample=start, end_sample=end, instruments=sorted(ids),
                         distance=metric.score(candidate[start:end])))
    return dict(version=1, rate_hz=rate, range=[0, 1], lower_is_better=True, cues=cues,
                use='Per-cue harmonic-coherence diagnostic measured after cartridge selection.')


def _starting_builds(mod, timeline, settings, options, build, progress):
    build.set_event_profile(None)
    reason = yield from _seed_builds(mod, timeline, settings, options, build, progress)
    if reason is None:
        return
    # Try reduced held-note automation only if the exact schedule cannot fit
    # any of the standard legal sample layouts. Retain the untouched original
    # timeline in SongReference for every candidate, including resumed builds.
    feasible_profiles = 0
    for profile in PROFILES:
        build.set_event_profile(profile)
        result = yield from _seed_builds(mod, build.timeline, settings, options, build, progress)
        if result is None:
            feasible_profiles += 1
            if feasible_profiles == 2:
                break
        else:
            reason = result
    build.set_event_profile(None)
    if not feasible_profiles:
        raise ValueError(f'Could not pack a starting cartridge with these instrument constraints ({reason}).')


def _improve_bank(build, initial, seeds, origin, options, evaluate, seed_scores, progress,
                  *, protect_detail, on_incumbent, search):
    from .z_encoder import optimize_z
    mod, timeline, settings = build.mod, build.original_timeline, build.settings
    supplied = initial if origin == 'previously built cartridge' else None
    seen_seeds = {initial.report['rom_sha256']}
    best = (seed_scores[0]['distance'], initial.report['used_bytes'])

    def seed_rank(result, label):
        distance = evaluate(result, 'starting cartridge', ())
        occupied = result.report['used_bytes']
        seen_seeds.add(result.report['rom_sha256'])
        seed_scores.append(dict(seed=label, distance=distance, occupied_bytes=occupied))
        return distance, occupied

    if protect_detail and origin=='previously built cartridge' and build.compact:
        build.set_event_profile(initial.report.get('event_approximation',{}).get('profile'))
        try:
            repacked=build(initial.prepared,initial.sample_settings)
        except CandidateDoesNotFit:
            repacked=None
        if repacked is not None and repacked.report['used_bytes']<best[1]:
            import numpy as np
            if np.array_equal(evaluate.pcm8(repacked),evaluate.pcm8(initial)):
                if 'z_optimization' in initial.report:
                    repacked.report['z_optimization']=dict(initial.report['z_optimization'])
                seed_scores.append(dict(seed='Lossless sample repack',distance=best[0],
                                        occupied_bytes=repacked.report['used_bytes']))
                initial=repacked
                best=best[0],repacked.report['used_bytes']
                if on_incumbent:
                    evaluate(initial,'lossless sample repack',())
                    on_incumbent(initial)
    for candidate,label in seeds:
        rank=seed_rank(candidate,label)
        if rank<best and (not protect_detail or evaluate.preserves(initial,candidate)):
            best,initial,origin=rank,candidate,label
            if on_incumbent:on_incumbent(initial)
    if protect_detail and origin!='previously built cartridge':
        from .z_seeds import trained_starts
        for candidate,label in trained_starts(mod,timeline,settings,options,initial,build,progress):
            if candidate.report['rom_sha256'] in seen_seeds:
                continue
            rank=seed_rank(candidate,label)
            if rank<best and evaluate.preserves(initial,candidate):
                best,initial,origin=rank,candidate,label
                if on_incumbent:on_incumbent(initial)
    build.set_event_profile(initial.report.get('event_approximation', {}).get('profile'))
    depth=settings.trace_depth+1
    prior=initial.report.get('z_optimization',{})
    reference_hash=hashlib.sha256(evaluate.original).hexdigest()
    resume=bool(protect_detail and origin=='previously built cartridge'
                and prior.get('depth',0)>=depth
                and prior.get('scoring',{}).get('reference_pcm8_sha256')==reference_hash)
    if resume:
        result=replace(initial,report={**initial.report,'z_optimization':dict(prior)})
    else:
        result=optimize_z(mod,timeline,settings,initial,build=build,evaluate=evaluate,
                          progress=progress,depth=depth,
                          preserve=evaluate.preserves if protect_detail else None,on_incumbent=on_incumbent)
    if protect_detail:
        from .z_refine import refine_z
        result=refine_z(mod,timeline,settings,result,build=build,evaluate=evaluate,
                        progress=progress,depth=depth,on_incumbent=on_incumbent)
        if resume and supplied is not None:
            from .z_restart import restart_options,compare_restart
            alternate_options=restart_options(supplied,settings,len(evaluate.original)/evaluate.rate,
                                               best[0],result.report['z_optimization']['distance'])
            if alternate_options is not None:
                report(progress,None,'Trying an independent sample allocation')
                restart={'attempted':True,'depth':depth,'from_distance':result.report['z_optimization']['distance']}
                try:
                    alternate=convert_standard_z(mod,timeline,settings,alternate_options,progress,_search=search)
                except ValueError as exc:
                    if not (isinstance(exc,CandidateDoesNotFit) or str(exc).startswith('Could not pack a starting cartridge')):
                        raise
                    restart['reason']=str(exc)
                else:
                    previous=result
                    result,rank,trials=compare_restart(previous,alternate,build,evaluate,progress,on_incumbent)
                    restart.update(alternate_distance=alternate.report['z_optimization']['distance'],distance=rank[0],
                                   presence=rank[1],trials=trials,accepted=result is not previous)
                    result=replace(result,report={**result.report,'z_refinement':previous.report['z_refinement'],
                        'z_optimization':dict(previous.report['z_optimization'],distance=rank[0],occupied_bytes=rank[2])})
                result.report['z_restart']=restart
            elif supplied.report.get('z_restart',{}).get('attempted'):
                result.report['z_restart']=supplied.report['z_restart']
    return result, origin, resume


def convert_standard_z(mod, timeline, settings, options, progress=None, *, initial=None, protect_detail=True,
                       export_scores=False, on_candidate=None, _search=None, search_seconds=None,
                       sample_challenger=None):
    from .joint_optimize import SearchTimeUp, finish_search, until
    if search_seconds is not None and (not math.isfinite(search_seconds) or search_seconds < 0):
        raise ValueError('The search budget must be a finite nonnegative number of seconds.')
    supplied=initial
    build=CartridgeBuilder(mod,timeline,settings,compact=protect_detail)
    if initial is None:
        seeds=_starting_builds(mod,timeline,settings,options,build,progress)
        initial,origin=next(seeds)
    else:
        if (initial.report.get('source_sha256')!=hashlib.sha256(mod.path.read_bytes()).hexdigest()
                or not seed_settings_match(initial.report.get('settings'),settings)
                or initial.sample_settings!=list(options)
                or initial.report.get('rom_sha256')!=hashlib.sha256(initial.rom).hexdigest()
                or len(initial.rom)!=32768):
            raise ValueError('The existing cartridge must match the source, settings and sample options.')
        from .original_master import retime_original_seed
        initial=retime_original_seed(initial,mod,timeline,settings)
        supplied=initial
        initial=replace(initial,report=dict(initial.report,settings=asdict(settings)))
        if protect_detail and initial.report.get('event_compaction'):
            from .z_cartridge import FixedSectionLayout
            build.fixed_sections=FixedSectionLayout(initial)
        origin='previously built cartridge'
        seeds=()
    extra_bank=(sample_challenger is not None and
                sample_challenger.report['rom_sha256']!=initial.report['rom_sha256'])
    if extra_bank:
        from itertools import chain
        seeds=chain(((sample_challenger,'Optimized sample bank'),),seeds)
    reference=SongReference(mod,timeline,settings,progress)
    evaluate=ZRenderScorer(reference,timeline,settings,
                           render=make_renderer(),progress=progress)
    if protect_detail:
        evaluate.detail_seed = initial
    owns_search = protect_detail and _search is None
    try:
        if owns_search:
            from .pareto_search import ParetoSearch
            _search = ParetoSearch(evaluate, on_candidate)
        on_incumbent=None
        if _search is not None:
            evaluate.on_measurement = _search.record
            def on_incumbent(result,instruments=()):
                # During a restart, show the active local comparison. Its song
                # remains a challenger until the outer search accepts it.
                if instruments or owns_search:
                    _search.promote(result,instruments)
        seed_start=time.monotonic()
        best = (evaluate(initial, 'starting cartridge', ()), initial.report['used_bytes'])
        seed_scores = [dict(seed=origin, distance=best[0], occupied_bytes=best[1])]
        if on_incumbent:on_incumbent(initial)
        resume = False
        bank_timed_out = False
        deadline = None
        if owns_search:
            # The clock starts once a legal fully scored fallback exists.
            limit = search_seconds if search_seconds is not None else (60, 120, 240, 480)[settings.trace_depth]
            started = time.monotonic()
            deadline = started + limit
            # A four-second cue has cheap final comparisons. Reserving a fixed
            # fraction would discard its established bank improvements early.
            score_allowance = 4 if initial.report['free_bytes'] >= 32 else 2
            reserve = min(limit * .4, max(.15, score_allowance * (started - seed_start)))
            bank_progress = until(progress, deadline - reserve)
        else:
            bank_progress = progress
        prior = initial.report.get('z_optimization', {})
        reused = (owns_search and supplied is not None and not extra_bank and
                  (initial.report.get('joint_event_schedule') or
                   (settings.trace_depth == 0 and prior.get('depth', 0) >= 1 and
                    initial.report.get('encoder_objective') == 'zimtohrli-presence' and
                    bool(initial.report.get('z_refinement')) and
                    prior.get('scoring', {}).get('reference_pcm8_sha256') ==
                    hashlib.sha256(evaluate.original).hexdigest())))
        if reused:
            result = replace(initial, report=dict(initial.report))
            resume = True
        else:
            try:
                evaluate.progress = bank_progress
                report(bank_progress, None, 'Comparing instrument banks within the search budget')
                result, origin, resume = _improve_bank(build, initial, seeds, origin, options, evaluate,
                                                      seed_scores, bank_progress, protect_detail=protect_detail,
                                                      on_incumbent=on_incumbent, search=_search)
            except SearchTimeUp:
                if not owns_search:
                    raise
                bank_timed_out = True
                result = _search.selected_result
            finally:
                evaluate.progress = progress
        if protect_detail:
            if owns_search:
                if 'z_optimization' not in result.report or bank_timed_out:
                    key = result.report['rom_sha256']
                    data = dict(result.report)
                    data['z_optimization'] = dict(metric='Google Zimtohrli Distance with dynamic time warping',
                                                  depth=0, starting_distance=best[0],
                                                  starting_bytes=best[1], distance=_search.song_rows[key][-1],
                                                  occupied_bytes=data['used_bytes'])
                    result = replace(result, report=data)
                result = finish_search(mod, timeline, settings, result, build, evaluate,
                                       _search, progress, deadline=deadline)
                floor=initial.report.get('original_quality_floor')
                if floor is not None:
                    floor=dict(floor)
                    seed_hash=initial.report['rom_sha256']
                    final_hash=result.report['rom_sha256']
                    floor['search_trial']=final_hash
                    floor['starting_z']=_search.song_rows[seed_hash][-1]
                    if final_hash!=seed_hash:
                        from .musical_detail import compare_decoded_pcm
                        from .original_floor import floor_decision
                        check=compare_decoded_pcm(evaluate,_search.space,evaluate.pcm8(initial),evaluate.pcm8(result),
                            watch=evaluate.detail_watch(),before_z=floor['starting_z'],after_z=_search.song_rows[final_hash][-1])
                        choice=floor_decision(check,initial.report['used_bytes'],result.report['used_bytes'])
                        floor['final_comparison']=dict(check,**choice)
                        if not choice['selected']:
                            from .joint_optimize import _restore_history
                            _search.promote(initial)
                            fallback=_restore_history(initial,result,_search)
                            fallback.report['joint_search']=result.report['joint_search']
                            result=fallback
                    floor['exported']=result.report['rom_sha256']
                    result.report['original_quality_floor']=floor
                result.report['joint_search'].update(budget_seconds=limit, bank_budget_expired=bank_timed_out,
                                                     reused_bank=bool(reused),
                                                     reserved_final_seconds=reserve,
                                                     total_search_seconds=time.monotonic()-started)
                result.report['pareto_search'] = _search.summary(result)
            result.report['song_presence_distance']=evaluate.presence(result)
            result.report['presence_by_instrument']=evaluate.presence_details(result)
            result.report['presence_metric']={'version':1,'range':[0,1],'lower_is_better':True,
                'cue_components':{'spectral_peak_prominence':.50,'band_modulation':.30,'level_error':.20},
                'aggregation':'80% instrument-balanced mixed cues, 20% source-diverse mixed cues',
                'instrument_balance':'75% instrument mean, 25% worst-quartile mean'}
        result=replace(result,report=result.report.copy())
        result.report.pop('harmonic_cues',None)
        if not owns_search:
            result.report.pop('pareto_search',None)
        result.report['encoder_objective']='zimtohrli-presence' if protect_detail else 'zimtohrli-only'
        pcm8=evaluate.pcm8(result)
        result.report.pop('musical_detail', None)
        if protect_detail and (evaluate._detail_watch is not None or export_scores):
            watch = evaluate.detail_watch()
            result.report['musical_detail'] = watch.summary(pcm8, reference.rate)
        result.report['digital_pcm8_sha256']=hashlib.sha256(pcm8).hexdigest()
        if export_scores:
            from .perceptual import distance_pcm8
            from .song_snr import AUDIBLE_BAND,FULL_BAND,HIGH_HZ,LOW_HZ
            import numpy as np
            report(progress,None,'Measuring SNR and aligned Z on the selected cartridge')
            dac=evaluate.dac
            pcm=(pcm8//dac.pcm8_step).astype(np.int16)*dac.preview_step
            snr=reference.scores(pcm)
            result.report.update(song_snr_db=snr[AUDIBLE_BAND],song_total_snr_db=snr[FULL_BAND],
                                 song_snr_band_hz=[LOW_HZ,min(HIGH_HZ,int(reference.rate/2))])
            if protect_detail:
                report(progress,None,'Checking harmonic detail at instrument cues in the selected cartridge')
                result.report['harmonic_cues']=harmonic_cue_report(evaluate.original,pcm8,reference.rate,
                                                                  evaluate.presence_groups())
            try:
                result.report['song_zimtohrli_distance']=distance_pcm8(evaluate.original,pcm8,reference.rate)
                result.report['zimtohrli_alignment']='sample-synchronous'
            except RuntimeError as error:
                result.report['song_zimtohrli_distance']=None
                result.report['warnings']=[*result.report['warnings'],str(error)]
        if protect_detail:
            result.report['encoder_requested_samples']=[asdict(o) for o in options]
        result.report['z_optimization'].update(seed=origin,seeds=seed_scores,
                                              resumed_sample_search=resume,scoring=evaluate.measurements())
        result.report['song_zimtohrli_dtw_distance']=result.report['z_optimization']['distance']
        return result
    finally:
        evaluate.close()
        if owns_search and _search is not None:
            _search.close()
