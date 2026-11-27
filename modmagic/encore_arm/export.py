"""Build a physical Encore player from the source MOD or its verified tracker master."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

from ..audio import FPS
from ..convert import REFERENCE_FIELDS, SampleSettings, Settings
from ..export_files import StagedExport
from ..module import read_mod, sequence
from ..presets import scope96
from ..progress import BuildStep, report
from ..encode_workflow import EncodeWorkflow
from ..z_cartridge import read_cartridge
from . import RATES
from .pack import bank_filename
from . import classic


def default_player_name(source, rate):
    path = Path(source)
    prefix = re.sub('[^A-Z0-9]', '', path.stem.upper())[:6] or 'MOD'
    return prefix + {'0.5x':'HF', '1x':'1X', '2x':'2X'}[rate] + '.CU'


def can_export_master(info):
    from ..audio import uses_current_clock
    settings = info.get('settings', {})
    return (info.get('tracker_layout') == 'cdfjplus-four-voice-v1'
            and uses_current_clock(info) and info.get('samples_per_frame') == 262
            and settings.get('dual_volume') and not settings.get('output_dither') and not info.get('led_filter'))


def _prepare_master(source, master, options, controls, progress, *, samples_per_frame=262, reference_cues=(),
                    physical_fit=None,workflow=EncodeWorkflow()):
    mod = read_mod(source)
    timeline = sequence(mod)
    tracker=None
    if master is not None and workflow.use_saved:
        master = Path(master)
        report(progress, None, 'Checking the tracker cartridge, source module and audio signature')
        info = json.loads(master.with_suffix('.json').read_text(encoding='utf-8-sig'))
        if not can_export_master(info):
            raise ValueError('The selected master must use the extended dual-volume ARM tracker at scanline rate '
                             'with dither off and no switched LED filter.')
        settings = Settings(**info['settings'])
        tracker = read_cartridge(master, mod, timeline, settings)
        if controls is not None:
            tracker = replace(tracker,report=dict(tracker.report,settings=dict(
                tracker.report['settings'],normalize_mod=controls.normalize_mod)))
        optimize_master = controls is not None and controls.reference_mode == 'openmpt48' and controls.auto_fit
        if not workflow.fit_samples and not optimize_master and controls is not None and controls.reference_mode == 'openmpt48':
            from ..openmpt_output import OpenMPTComparison
            settings = replace(settings, **{key:getattr(controls,key) for key in REFERENCE_FIELDS})
            with OpenMPTComparison(mod, timeline, settings, progress, samples_per_frame=samples_per_frame,
                                   reference_cues=reference_cues, physical_encore=True) as comparison:
                score = comparison.measure(tracker)
                comparison.observe(info['rom_sha256'],'Saved tracker master',info['used_bytes'],score)
                row = dict(name='Saved tracker master', rom_sha256=info['rom_sha256'], whole_z=score['z'],
                           whole_snr_db=score['snr_db'], cues=score['cues'], guard_vetoes=score['guard_vetoes'])
                audit = dict(comparison.info(), baseline=info['rom_sha256'], selected=info['rom_sha256'],
                             candidates=[row])
            tracker = replace(tracker, report=dict(tracker.report, openmpt48_search=audit,
                              pareto_search=comparison.trace.summary(info['rom_sha256']),
                              song_zimtohrli_dtw_distance=row['whole_z'], song_total_snr_db=row['whole_snr_db']))
        if (not workflow.fit_samples and not optimize_master and not workflow.compare_grain_scores
                and (physical_fit is None or not physical_fit.enforce_timing
                     or physical_fit.accepts(tracker,progress,link=True))):
            tracker.report['encode_workflow']=workflow.summary()
            return tracker
    settings = replace(scope96(controls), cartridge_target='tracker', size_kib=512,
                       loop=True, dual_volume=True, output_dither=False)
    if tracker is not None and controls is not None:
        # An imported master owns the song/excerpt and playback settings it was
        # compiled with. Refit at the requested effort against the chosen master WAV.
        settings = replace(Settings(**tracker.report['settings']),cartridge_target='tracker',size_kib=512,
                           auto_fit=controls.auto_fit,trace_depth=controls.trace_depth,normalize_mod=controls.normalize_mod,
                           **{key:getattr(controls,key) for key in REFERENCE_FIELDS})
    if options is None:
        if tracker is None:
            options = [SampleSettings(bits=8) for _ in mod.samples]
        elif 'encoder_requested_samples' in tracker.report:
            options = [SampleSettings(**row) for row in tracker.report['encoder_requested_samples']]
        else:
            options = tracker.sample_settings
    report(progress, None, 'Fitting four tracker voices and reusable instrument packets to the Encore bank')
    from ..tracker_optimize import convert_tracker
    return convert_tracker(mod,timeline,settings,options,progress,playback_spf=samples_per_frame,
                           physical_encore=True,reference_cues=reference_cues,physical_fit=physical_fit,
                           on_candidate=getattr(progress,'candidate',None),workflow=workflow,initial=tracker)


def build_to_stage(source, master, options, controls, staged_cu, rate, bank_name, hot_kib, zig,
                   manifest_name, reference_cues=(), workflow=EncodeWorkflow(), *, progress=None):
    """Worker entry point. All output stays in the caller's private staging directory."""
    from .fit import PhysicalFit
    if rate not in RATES:
        raise ValueError('Choose Encore playback at 0.5x, 1x or 2x.')
    from ..visual_recipe import Recipe, classic_recipe, output_issue
    appearance = None
    if controls is not None:
        recipe = classic_recipe(Recipe.read(controls.visualization), controls.theme)
        issue = output_issue(recipe,'encore-arm',rate)
        if issue:
            raise ValueError(issue)
        appearance = {'visualization': recipe.data()}
    if not isinstance(hot_kib, int) or not 0 <= hot_kib <= 32:
        raise ValueError('The internal sample cache must be 0 through 32 KiB.')
    staged_cu = Path(staged_cu)
    if staged_cu.suffix.upper() != '.CU':
        raise ValueError('Choose an output file ending in .CU.')
    name = bank_filename(bank_name) if bank_name else None
    physical_fit=PhysicalFit(staged_cu.parent,rate,RATES[rate],name,hot_kib,zig,appearance)
    physical_fit.compare_grain_scores=workflow.compare_grain_scores
    physical_fit.enforce_timing = rate=='2x' and (controls is None or controls.auto_fit)
    notify = progress
    progress = BuildStep(notify, 1, 3, 'Load tracker master' if master else 'Fit 512 KiB tracker instruments')
    tracker = _prepare_master(source, master, options, controls, progress, samples_per_frame=RATES[rate],
                              reference_cues=reference_cues,physical_fit=physical_fit,workflow=workflow)
    progress = BuildStep(notify, 2, 3, 'Pack sample bank and compile Encore player')
    report(progress, None, 'Packing the four-voice score and aligned sample pages')
    details=physical_fit.save(tracker,staged_cu,progress)
    if 'score_compression' in tracker.report:
        details['score_compression']=tracker.report['score_compression']
    if physical_fit.enforce_timing:
        from dataclasses import asdict
        details['rate_optimization'].update(packet_budget=tracker.report.get('encore_packet_budget'),
                                            sample_settings=[asdict(opt) for opt in tracker.sample_settings])
    symbols = details.pop('timing_symbols', {})
    if 'timing_preflight' not in details:
        from .preflight import preflight
        try:
            details['timing_preflight'] = preflight(staged_cu, staged_cu.with_name(details['bank']),
                                                             symbols, tracker.frames, RATES[rate], details, progress)
        except (OSError, RuntimeError, ValueError) as exc:
            details['timing_preflight'] = {'status': f'Encore timing preflight unavailable: {exc}'}
    BuildStep(notify, 3, 3, 'Check Encore files and save build report')
    details.update(player=staged_cu.name, player_bytes=staged_cu.stat().st_size,
                   player_sha256=hashlib.sha256(staged_cu.read_bytes()).hexdigest(),
                   source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                   playback_rate=rate, samples_per_frame=RATES[rate], output_rate_hz=FPS*RATES[rate],
                   duration_seconds=tracker.frames/FPS)
    if controls is not None and controls.reference_mode=='openmpt48':
        details.update(reference_mode='openmpt48', openmpt48_search=tracker.report['openmpt48_search'],
                       song_zimtohrli_dtw_distance=tracker.report['song_zimtohrli_dtw_distance'],
                       song_total_snr_db=tracker.report['song_total_snr_db'])
    if controls is not None and tracker.report.get('pareto_search'):
        details['pareto_search']=tracker.report['pareto_search']
    details['encode_workflow']=tracker.report.get('encode_workflow',workflow.summary())
    if controls is not None:
        import numpy as np
        from ..convert import write_wav
        from ..openmpt_output import record_cartridge
        preview = staged_cu.with_suffix('.cu.wav')
        signal = record_cartridge(tracker, samples_per_frame=RATES[rate], physical_encore=True)
        pcm = np.clip(np.rint(signal * 32768),-32768,32767).astype(np.int16)
        write_wav(preview, pcm, 48000)
        details.update(preview_audio=preview.name, preview_rate_hz=48000,
                       preview_start_seconds=tracker.report['settings']['start'],
                       preview_end_seconds=tracker.report['settings']['end'])
    appearance = {**tracker.report['settings'], **(appearance or {})}
    recipe = classic_recipe(Recipe.read(appearance.get('visualization')), appearance.get('theme'))
    from .. import low_scenes
    if recipe.mode in low_scenes.SCENES:
        details['visualizer']=low_scenes.description(recipe.mode,recipe.layers[0].theme if recipe.layers else 'Rainbow')
    elif recipe.design.scene:
        from .gallery import description
        details['visualizer']=description(recipe)
    else:
        background, trace = classic.ink(recipe)
        details['visualizer'] = dict(renderer='classic', horizontal_points=classic.COLUMNS,
                                    amplitude_rows=classic.ROWS, repeat_halves=True,
                                    skipped_scope_lines=False, waveform_updates_per_second=FPS,
                                    sample_stride=recipe.design.stride, theme=recipe.classic_palette,
                                    background_tia=background, trace_tia=trace, recipe=recipe.data())
    staged_cu.with_name(manifest_name).write_text(json.dumps(details, indent=2) + '\n', encoding='utf-8')
    report(notify, 1, 'Encore player and sample bank built')
    return details


def stage_player(source, output, rate, *, master=None, bank_name=None, options=None, controls=None,
                 hot_kib=32, zig=None, progress=None, isolated=False, reference_cues=(),on_candidate=None,
                 stage_root=None,workflow=EncodeWorkflow()):
    if not workflow.use_saved:
        master=None
    output = Path(output)
    if output.suffix.upper() != '.CU':
        raise ValueError('Choose an output file ending in .CU.')
    inputs = {Path(source).resolve()}
    if master is not None:
        inputs.update((Path(master).resolve(), Path(master).with_suffix('.json').resolve()))
    manifest = output.with_suffix('.json')
    if manifest.resolve() in inputs:
        manifest = output.with_suffix('.cu.json')
    elif manifest.is_file():
        # Other cartridge formats put their own master manifest beside the ROM.
        try:
            previous = json.loads(manifest.read_text(encoding='utf-8-sig'))
        except (ValueError, UnicodeError):
            previous = None
        if not isinstance(previous, dict) or 'player_sha256' not in previous:
            manifest = output.with_suffix('.cu.json')
    if inputs.intersection((output.resolve(), manifest.resolve())):
        raise ValueError('Choose a player filename that keeps the module and its tracker master intact.')
    name = bank_filename(bank_name) if bank_name else None
    staged = StagedExport(output, stage_root=stage_root)
    args = (source, master, options, controls, staged.staged, rate, name, hot_kib, zig, manifest.name,
            tuple(reference_cues),workflow)
    try:
        if isolated or on_candidate is not None:
            from ..worker_process import run_isolated
            details = run_isolated(build_to_stage, args, progress,on_candidate=on_candidate)
        else:
            details = build_to_stage(*args, progress=progress)
        if output.with_name(details['bank']).resolve() in inputs:
            raise ValueError('Choose a different companion bank name to keep the source files intact.')
        staged.sidecars = [details['bank'], manifest.name]
        if details.get('preview_audio'):
            staged.sidecars.append(details['preview_audio'])
        return staged, details
    except BaseException:
        staged.close()
        raise
