"""CPU-intensive workbench jobs. Each entry can run in a separate process."""
from dataclasses import asdict
import math

from .convert import SampleSettings, Settings, convert, render_result, seed_settings_match
from .module import read_mod, sequence
from .song_snr import AUDIBLE_BAND, FULL_BAND, HIGH_HZ, LOW_HZ, SongReference
from .audio import sample_rate
from .presets import single_scope
from .original_floor import original_floor
from .progress import BuildStep


def read_song(path, *, progress):
    mod = read_mod(path)
    return mod, sequence(mod)


def openmpt_listening_reference(mod,timeline,settings,*,progress):
    import numpy as np
    from .openmpt_reference import load_reference
    source,_=load_reference(mod,timeline,settings,progress)
    return np.clip(np.rint(source*32768),-32768,32767).astype(np.int16)


def read_tracker_project(path, project, *, progress):
    """Reopen the cartridge's own data before enabling the Studio transports."""
    from pathlib import Path
    from .z_cartridge import read_cartridge
    from .z_render import make_renderer
    mod,timeline=read_song(path,progress=progress)
    settings=Settings(**project['settings'])
    cartridge=Path(project['starting_cartridge'])
    progress(None,'Verifying the saved tracker cartridge and rendering its audio')
    try:
        result=read_cartridge(cartridge,mod,timeline,settings)
        if project['samples'] not in (result.report.get('samples'),result.report.get('encoder_requested_samples')):
            raise ValueError('Instrument settings differ from the saved project.')
        if result.report.get('openmpt48_search'):
            from .openmpt_search import listening_pcm
            pcm=listening_pcm(result)
        else:
            pcm=make_renderer()(result)
    except (FileNotFoundError,ValueError,KeyError) as exc:
        return (mod,timeline),None,f'Project opened. Build to refresh the starting cartridge ({exc}).'
    return (mod,timeline),(result,pcm,cartridge),''


def scope_demo(path, *, progress):
    mod = read_mod(path)
    result = convert(mod, sequence(mod), single_scope(), [SampleSettings(bits=8) for _ in mod.samples], progress=progress)
    return render_result(result, progress=progress, raw_mix=True)


def fit_song(mod, timeline, settings, options, playback_spf=None, reference_cues=(), *, progress):
    from .fit import fit_cartridge
    return fit_cartridge(mod, timeline, settings, options, progress, quality='best fit',
                         on_candidate=progress.candidate,playback_spf=playback_spf,reference_cues=reference_cues)


def optimize_instrument(mod, timeline, settings, options, index, playback_spf=None, reference_cues=(), *, progress):
    from .optimize import optimize_sample
    return optimize_sample(mod, timeline, settings, options, index, playback_spf=playback_spf,
                           reference_cues=reference_cues,progress=progress,on_candidate=getattr(progress,'candidate',None))


def build_audio(mod, timeline, settings, options, target, previous, profile_seed, full_song,
                standard_z, measure_dtw, candidate_cartridges=(),reference_cues=(), workflow=None, *, progress, search_seconds=None):
    from .encode_workflow import EncodeWorkflow
    workflow=workflow or EncodeWorkflow()
    if not workflow.use_saved:
        previous=profile_seed=None
    notify = progress
    progress = BuildStep(notify, 1, 3, 'Encode cartridge')
    if settings.reference_mode=='openmpt48':
        from .convert import convert_optimized
        from .openmpt_search import listening_pcm
        from .z_cartridge import read_cartridge
        if full_song or standard_z is False:
            raise ValueError('Use Convert to optimize against the OpenMPT reference.')
        if (previous is None and profile_seed and seed_settings_match(profile_seed[1],settings)
                and profile_seed[2]==[asdict(o) for o in options]):
            previous=read_cartridge(profile_seed[0],mod,timeline,settings)
        result=convert_optimized(mod,timeline,settings,options,progress,initial=previous,
                                 candidate_cartridges=candidate_cartridges,reference_cues=reference_cues,
                                 search_seconds=search_seconds,on_candidate=getattr(progress,'candidate',None),workflow=workflow)
        BuildStep(notify, 2, 3, 'Render audio preview')
        return result,listening_pcm(result)
    optimize_z = not full_song and standard_z is not False
    requested = [asdict(o) for o in options]
    if optimize_z:
        from .convert import convert_optimized
        objective='zimtohrli-only' if standard_z else 'zimtohrli'
        seed=previous
        audit={}
        if standard_z is None and workflow.use_saved:
            seed,audit=original_floor(mod,timeline,settings,options,target,previous,profile_seed,progress)
        result=convert_optimized(mod,timeline,settings,options,
                                 progress=progress,objective=objective,initial=seed,export_scores=True,
                                 on_candidate=getattr(progress,'candidate',None) if standard_z is None else None,
                                 search_seconds=search_seconds,_original_floor_checked=standard_z is None,
                                 workflow=workflow,reference_cues=reference_cues)
        if standard_z is None:
            result.report['encoder_requested_samples']=requested
            if seed is None and audit.get('unavailable'):
                result.report['original_quality_floor']=dict(audit,selected=None,exported=result.report['rom_sha256'])
    elif full_song:
        from .convert import convert_optimized
        result=convert_optimized(mod,timeline,settings,options,progress=progress,objective='snr')
    else:
        result=convert(mod,timeline,settings,options,progress=progress)
    progress = BuildStep(notify, 2, 3, 'Render and measure audio preview')
    if optimize_z:
        from .z_render import make_renderer
        progress(None,'Rendering selected cartridge audio preview')
        pcm=make_renderer()(result)
    else:
        pcm=render_result(result,progress=progress)
        reference=SongReference(mod,timeline,settings,progress)
        scores=reference.scores(pcm)
        result.report['song_snr_db']=scores[AUDIBLE_BAND]
        result.report['song_total_snr_db']=scores[FULL_BAND]
        result.report['song_snr_band_hz']=[LOW_HZ,min(HIGH_HZ,int(sample_rate(settings)/2))]
        from .perceptual import score_render
        progress(None,'Measuring Zimtohrli against the full 8-bit mix')
        try:
            result.report['song_zimtohrli_distance']=score_render(reference,pcm)
            result.report['zimtohrli_alignment']='sample-synchronous'
        except RuntimeError as exc:
            result.report['song_zimtohrli_distance']=None
            result.report['warnings'].append(str(exc))
    if measure_dtw and not optimize_z:
        progress(None,'Measuring time-warped Zimtohrli against the full 8-bit mix')
        try:
            result.report['song_zimtohrli_dtw_distance']=score_render(reference,pcm,time_warp=True)
        except RuntimeError as exc:
            result.report['song_zimtohrli_dtw_distance']=None
            result.report['warnings'].append(f'Time-warped Zimtohrli unavailable. {exc}')
    from .playback_analysis import PlaybackAnalysis, rewritten_sample_snr
    used={voice.sample for _,voices in timeline.ticks for voice in voices if voice.sample}
    rewritten = None
    if result.report.get('joint_event_schedule'):
        rewritten = rewritten_sample_snr(mod, timeline, settings, options, result, progress)
        result.report['sample_snr_method'] = 'Per-channel pre-DAC energy by original tracker instrument versus decoded rewritten events and packets'
    for stats in result.report['sample_analysis']:
        sid=stats['sample']
        if sid not in used: continue
        if rewritten is None:
            analysis=PlaybackAnalysis(mod,timeline,settings,result.sample_settings,sid-1)
            score=analysis.fidelity(result.sample_settings[sid-1],result.prepared[sid],progress)['snr_db']
        else:
            score=rewritten[sid]
        stats['snr_db']=score if score is not None and math.isfinite(score) else None
        stats['snr_exact']=score==math.inf
    return result, pcm
