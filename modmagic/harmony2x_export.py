"""Export a self-contained Original Harmony 32 KiB double-rate cartridge."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from threading import Event
import numpy as np

from .audio import uses_current_clock
from .convert import SampleSettings, Settings, convert_optimized
from .export_files import StagedExport
from .encode_workflow import EncodeWorkflow
from .module import read_mod, sequence
from .presets import scope96
from .progress import BuildStep, Cancelled, report
from .z_cartridge import _packets, read_cartridge


def compatible_master(info):
    return (info.get('settings', {}).get('cartridge_target', 'harmony') == 'harmony'
            and info.get('rom_bytes') == 32768 and info.get('samples_per_frame') == 262
            and uses_current_clock(info))


def default_name(source):
    stem = re.sub('[^A-Z0-9]', '', Path(source).stem.upper())[:6] or 'MOD'
    return stem + '2X.BIN'


def _report_path(image):
    return image.with_suffix(image.suffix.lower() + '.json')


def _previous_timing(output, player, verifier_id):
    """A previous full run is transferable only to the exact tuned image and frame count."""
    from .original_2x_transport import MIN_SLICE_TICKS, MAX_SLICE_TICKS, SLICE_STEP, with_slice_ticks
    from .stella_original import passes_timing
    try:
        previous = json.loads(_report_path(output).read_text(encoding='utf-8'))
        proof = previous['timing_preflight']
        ticks = proof['arm_slice_ticks']
        if (type(ticks) is not int or not MIN_SLICE_TICKS <= ticks <= MAX_SLICE_TICKS or ticks % SLICE_STEP
                or previous['timing_verifier_sha256'] != verifier_id or proof['passed'] is not True
                or proof['image_bytes'] != len(player.rom) or proof['image_extension'] != output.suffix.lower()
                or proof['early_cartridge_accesses'] != 0 or not passes_timing(proof, player.frames)):
            return None
        image = with_slice_ticks(player.rom, ticks)
        if sha256(image).hexdigest() == proof['image_sha256'] == previous['rom_sha256'] and image == output.read_bytes():
            return image, proof
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def _time_player(staged, player, progress, previous_output=None):
    from .original_2x_transport import DEFAULT_SLICE_TICKS, MIN_SLICE_TICKS, MAX_SLICE_TICKS, SLICE_STEP, with_slice_ticks
    info = player.report
    info['arm_slice_ticks'] = DEFAULT_SLICE_TICKS
    if sys.platform != 'win32' or struct.calcsize('P') != 8:
        staged.write_bytes(player.rom)
        info['timing_preflight'] = dict(status='Unverified on this host. The bundled Stella timing core requires 64-bit Windows.')
        return
    from .stella_original import verify, timing_core_identity
    info['timing_verifier_sha256'] = timing_core_identity()
    prior = _previous_timing(previous_output, player, info['timing_verifier_sha256']) if previous_output else None
    if prior:
        image, proof = prior
        report(progress, None, 'Reusing the complete Stella timing check for this identical cartridge')
        staged.write_bytes(image)
        info.update(timing_preflight=proof, arm_slice_ticks=proof['arm_slice_ticks'],
                    rom_sha256=proof['image_sha256'], timing_preflight_reused=True)
        return
    info['timing_preflight_reused'] = False
    ticks = DEFAULT_SLICE_TICKS
    lo, hi = MIN_SLICE_TICKS, MAX_SLICE_TICKS
    tried = []
    while lo <= ticks <= hi:
        image = with_slice_ticks(player.rom,ticks)
        staged.write_bytes(image)
        report(progress,None,f'Testing the entire double-rate song in Stella with a {ticks:,}-tick ARM allowance')
        proof = verify(staged,player.frames,progress=progress)
        if proof['image_sha256'] != sha256(image).hexdigest():
            raise ValueError('The Stella timing result belongs to a different image.')
        if proof['passed']:
            info.update(timing_preflight=proof, arm_slice_ticks=ticks, rom_sha256=proof['image_sha256'])
            if tried:
                info['timing_trials'] = tried
            return
        late, empty = proof['early_cartridge_accesses'], proof['producer_underruns']
        tried.append(dict(ticks=ticks, late_cartridge_accesses=late, underruns=empty))
        if bool(late) == bool(empty):
            break
        # A late bus return needs a shorter slice. An empty audio buffer needs
        # more mixer time. Bracket the boundary and test each complete image.
        if late:
            hi = ticks-SLICE_STEP
        else:
            lo = ticks+SLICE_STEP
        middle = ((hi+lo)//(2*SLICE_STEP))*SLICE_STEP
        if len(tried) == 1:
            ticks = max(middle,ticks-64) if late else min(middle,ticks+64)
        else:
            ticks = middle
    raise ValueError(f'The full-song 2× timing test failed at {tried[-1]["ticks"]} ARM ticks '
                     f'({late:,} early cartridge accesses, {empty:,} audio underruns). '
                     'The build was not published. The scanline-rate .BIN export remains available.')


class _BackgroundTiming:
    """Run at most one complete timing test while the search scores competing ROMs."""
    def __init__(self, staged, previous_output=None):
        from .stella_original import timing_core_identity
        self.staged = staged
        self.previous_output = previous_output if previous_output and previous_output.is_file() else None
        self.verifier_id = timing_core_identity() if self.previous_output else None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='stella-timing')
        self.future = self.stop = self.key = None

    def consider(self, player):
        image = bytes(player.rom)
        key = (image, player.frames)
        if key == self.key:
            return
        if self.future is not None:
            self.stop.set()
            self.future.cancel()
        self.key = key
        self.future = None
        if self.previous_output and _previous_timing(self.previous_output, player, self.verifier_id):
            # The final foreground export rechecks the receipt before publishing.
            return
        self.stop = Event()
        self.state = (0, 'Checking the selected cartridge in Stella')
        self.future = self.pool.submit(self._measure, replace(player, rom=image, report={}), self.stop)

    def _measure(self, player, stop):
        def progress(fraction, message):
            if stop.is_set():
                raise Cancelled()
            self.state = fraction, message
        with TemporaryDirectory(dir=self.staged.parent, prefix='timing-') as directory:
            candidate = Path(directory) / self.staged.name
            _time_player(candidate, player, progress)
            return candidate.read_bytes(), player.report

    def finish(self, player, progress):
        from .original_2x_transport import with_slice_ticks
        from .stella_original import passes_timing, timing_core_identity
        if self.future is None or (bytes(player.rom), player.frames) != self.key:
            return False
        while not wait([self.future], timeout=.15).done:
            report(progress, *self.state)
        try:
            image, info = self.future.result()
        except Exception:
            # The foreground verifier can retry a provisional failure from reset.
            return False
        proof = info['timing_preflight']
        if (not proof['passed'] or info['timing_verifier_sha256'] != timing_core_identity()
                or proof['image_extension'] != self.staged.suffix.lower() or proof['image_bytes'] != len(image)
                or image != with_slice_ticks(player.rom, proof['arm_slice_ticks'])
                or sha256(image).hexdigest() != proof['image_sha256']
                or not passes_timing(proof, player.frames)):
            return False
        self.staged.write_bytes(image)
        player.report.update(info, timing_overlapped_search=True)
        return True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.stop is not None:
            self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)


def _build(source, master, controls, options, staged, exact_master, candidate_cartridges, reference_cues,
           previous_output, workflow=EncodeWorkflow(), *, progress):
    from .harmony2x_fit import fit_master
    from .visual_recipe import Recipe, output_issue
    if controls is not None:
        issue = output_issue(Recipe.read(controls.visualization), 'harmony', '2x')
        if issue:
            raise ValueError(issue)
    preview_requested = controls is not None
    notify = progress
    progress = BuildStep(notify, 1, 4, 'Load saved master' if master is not None else 'Prepare tracker instruments')
    mod = read_mod(source)
    timeline = sequence(mod)
    base=None
    if master is not None:
        report(progress, None, 'Verifying the saved 32 KiB instruments, score and source MOD')
        manifest = json.loads(master.with_suffix('.json').read_text(encoding='utf-8-sig'))
        if not compatible_master(manifest):
            raise ValueError('Choose an Original Harmony 32 KiB scanline-rate master and its adjacent build report.')
        base = read_cartridge(master, mod, timeline, Settings(**manifest['settings']))
        if preview_requested:
            controls = replace(controls,start=manifest['settings']['start'],end=manifest['settings']['end'])
            base = replace(base, report=dict(base.report, settings=dict(
                base.report['settings'], normalize_mod=controls.normalize_mod)))
            if controls.visualization:
                appearance = {key: getattr(controls, key) for key in
                              ('visualization', 'theme', 'cycle', 'brightness', 'scope_gain')}
                base.report['settings'] = {**base.report['settings'], **appearance}
    else:
        controls = replace(scope96(controls), cartridge_target='harmony', size_kib=32, dual_volume=True)
    if options is None:
        options = base.sample_settings if base else [SampleSettings(bits=8) for _ in mod.samples]
    search_players=controls is not None and controls.reference_mode=='openmpt48' and (base is None or not exact_master)
    if not search_players and (base is None or (workflow.fit_samples and not exact_master)):
        report(progress,None,'Fitting tracker instruments and instructions for Original Harmony')
        base=convert_optimized(mod,timeline,controls,options,progress,initial=base,candidate_cartridges=candidate_cartridges,
                               reference_cues=reference_cues,on_candidate=getattr(progress,'candidate',None),
                               workflow=workflow,playback_spf=524)
    progress = BuildStep(notify, 2, 4, 'Fit double-rate tracker and scope')
    overlap = (search_players and controls.trace_depth == 3
               and sys.platform == 'win32' and struct.calcsize('P') == 8)
    timing_session = _BackgroundTiming(staged, previous_output) if overlap else nullcontext()
    with timing_session as timing_worker:
        if search_players:
            from .openmpt_search import convert_openmpt48
            from functools import partial
            player=convert_openmpt48(mod,timeline,controls,options,progress,initial=base,
                                     candidate_cartridges=candidate_cartridges,reference_cues=reference_cues,
                                     workflow=workflow,
                                     output_samples_per_frame=524,on_incumbent=timing_worker.consider if timing_worker else None,
                                     fit_player=partial(fit_master,allow_refit=not exact_master),
                                     fit_exact_player=partial(fit_master,allow_refit=False))
        else:
            player=fit_master(base,progress,allow_refit=not exact_master)
            player.report['encode_workflow']=base.report.get('encode_workflow',workflow.summary())
        info = player.report
        if len(player.rom) != 32768 or info['samples_per_frame'] != 524 or sha256(player.rom).hexdigest() != info['rom_sha256']:
            raise ValueError('Original Harmony player failed its image identity or output-rate check.')
        for sid, (actual, expected) in enumerate(zip(_packets(player.rom, info, player.sample_settings),
                                                       player.prepared, strict=True)):
            if actual.loop_start != expected.loop_start or not np.array_equal(actual.pcm, expected.pcm):
                raise ValueError(f'Instrument {sid} in the exported double-rate cartridge differs from its decoded master.')
        timing = BuildStep(notify, 3, 4, 'Verify playback timing')
        measured_key=info['rom_sha256']
        timing_ready = timing_worker is not None and timing_worker.finish(player, timing)
    if not timing_ready:
        _time_player(staged, player, timing, previous_output)
    final_check=BuildStep(notify, 4, 4, 'Check driver and save build report')
    # Harmony NTSC HBIOS 1.06 tests this little-endian word before generic
    # .BIN bankswitch detection, then its loadable stub reads the ARM entry.
    with staged.open('rb') as stream:
        stream.seek(0x20)
        tag, _, entry = struct.unpack('<III', stream.read(12))
    if tag != 0x10adab1e or entry != 0x4000013c:
        raise ValueError('The exported ROM lacks the original Harmony player’s loadable driver header.')
    info['harmony_sd_loader'] = dict(file_extension=staged.suffix.lower(), mapper='embedded ARM driver',
        signature_hex=f'{tag:08X}', arm_entry_hex=f'{entry:08X}')
    if preview_requested:
        from .convert import write_wav
        from .openmpt_output import OpenMPTComparison, record_cartridge
        waveform=record_cartridge(player)
        preview=staged.with_suffix(staged.suffix.lower()+'.wav')
        write_wav(preview,np.clip(np.rint(waveform*32768),-32768,32767).astype(np.int16),48000)
        info.update(preview_audio=preview.name,preview_rate_hz=48000,
                    preview_start_seconds=base.report['settings']['start'] if master is not None else controls.start,
                    preview_end_seconds=base.report['settings']['end'] if master is not None else controls.end)
        if search_players:
            # Timing tuning changes only the callback slice allowance. The
            # score, sample packets, phase steps and DAC sequence stay identical.
            final_key=info['rom_sha256']
            audit=info['openmpt48_search']
            row=next(r for r in audit['candidates'] if r['rom_sha256']==measured_key)
            if measured_key!=final_key:
                row.update(pre_timing_rom_sha256=measured_key,rom_sha256=final_key)
                audit['selected']=final_key
                if audit['baseline']==measured_key:
                    audit['baseline']=final_key
                for trial in audit.get('interpolation',{}).get('trials',()):
                    if trial.get('rom_sha256')==measured_key:
                        trial.update(pre_timing_rom_sha256=measured_key,rom_sha256=final_key)
            from .openmpt_trace import OpenMPTTrace
            archive=info['pareto_search']
            point=next(p for p in archive['points'] if p['scope']=='song' and p['id']==measured_key)
            trace=OpenMPTTrace(getattr(notify,'candidate',None))
            trace.add(final_key,'Exported double-rate player',info['used_bytes'],
                      dict(rms=point['values'][0],mae=point['values'][1]),row['cues'],row['whole_z'],
                      row['guard_vetoes'],'openmpt:output')
            info['pareto_search']=trace.summary(final_key,'openmpt:output',archive)
        elif controls.reference_mode=='openmpt48':
            with OpenMPTComparison(mod,timeline,controls,final_check,samples_per_frame=524,reference_cues=reference_cues) as comparison:
                measured=comparison.measure_recording(waveform)
                key=info['rom_sha256']
                comparison.observe(key,'Exported double-rate player',info['used_bytes'],measured,'openmpt:output')
                candidate=dict(rom_sha256=info['rom_sha256'],whole_z=measured['z'],**measured)
                audit=dict(comparison.info(),selected=info['rom_sha256'],candidates=[candidate])
            info.update(openmpt48_search=audit,song_zimtohrli_dtw_distance=measured['z'],
                        song_total_snr_db=measured['snr_db'],pareto_search=comparison.trace.summary(key,'openmpt:output'))
    _report_path(staged).write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    report(notify, 1, 'Original Harmony 2× cartridge built')
    return info


def stage_player(source, output, *, master=None, controls=None, options=None, exact_master=False,
                 candidate_cartridges=(), reference_cues=(), progress=None, isolated=False,on_candidate=None,
                 stage_root=None,workflow=EncodeWorkflow()):
    if not workflow.use_saved:
        if exact_master:
            raise ValueError('Exact-master export requires a saved cartridge.')
        master=None
    source = Path(source).resolve()
    output = Path(output)
    master = Path(master).resolve() if master is not None else None
    if output.suffix.lower() not in ('.bin', '.cu'):
        raise ValueError('Save the Original Harmony double-rate player as a .BIN file.')
    if output.resolve() in (source, master):
        raise ValueError('Choose a player filename that preserves the source and master.')
    stage = StagedExport(output, sidecars=[_report_path(output).name], stage_root=stage_root)
    args = (source, master, controls, options, stage.staged, exact_master, candidate_cartridges, reference_cues,
            output.resolve(),workflow)
    try:
        if isolated or on_candidate is not None:
            from .worker_process import run_isolated
            info = run_isolated(_build, args, progress,on_candidate=on_candidate)
        else:
            info = _build(*args, progress=progress)
        if info.get('preview_audio'):
            stage.sidecars.append(info['preview_audio'])
        return stage, info
    except BaseException:
        stage.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Source four-channel MOD')
    parser.add_argument('--output', type=Path, required=True, help='Destination .BIN for the original Harmony SD menu')
    source_group=parser.add_mutually_exclusive_group()
    source_group.add_argument('--master', type=Path, help='Existing 32 KiB single-rate tracker ROM with its JSON report')
    source_group.add_argument('--source-only',action='store_true',help='Build from the MOD and skip saved cartridges')
    parser.add_argument('--optimize-samples',action='store_true',help='Fit all used samples before the cartridge search')
    parser.add_argument('--exact-master', action='store_true', help='Require every decoded instrument to remain identical')
    parser.add_argument('--reference', choices=('openmpt48','native8'), default='openmpt48',
                        help='Source for audio comparison (default: 192 kHz OpenMPT render at 48 kHz)')
    args = parser.parse_args()
    if args.exact_master and (args.source_only or args.optimize_samples):
        parser.error('--exact-master requires retaining the master packets')
    controls=scope96(Settings(reference_mode=args.reference,trace_depth=3,dual_volume=True,output_dither=True))
    stage, info = stage_player(args.source, args.output, master=args.master, controls=controls, exact_master=args.exact_master,
                               workflow=EncodeWorkflow(args.optimize_samples,not args.source_only),
                               progress=lambda fraction, msg: print(msg, file=sys.stderr, flush=True))
    try:
        stage.publish()
    finally:
        stage.close()
    print(f"{args.output} · {info['rom_bytes']:,} bytes · {info['output_rate']:,.2f} samples/s")


if __name__ == '__main__':
    main()
