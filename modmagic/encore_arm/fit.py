"""Validate a contender's physical bank and retain its successfully linked player."""
from copy import copy
from pathlib import Path
from hashlib import sha256
import re
import tempfile

from ..progress import report
from .pack import (BANK_HEADER_BYTES, BANK_SIZE, PLAYER_IMAGE_BYTES, EncoreCapacityError,
                   physical_scores, event_layout, external_packet_bytes, pack_tracker)


class _LateBusReturn(EncoreCapacityError):
    """Audio kept up, but an ARM callback returned too late for the 6507."""


def check_layout(bank, *, allow_split=False):
    used=BANK_HEADER_BYTES+sum(external_packet_bytes(p) for p in bank.prepared)
    if used>BANK_SIZE:
        raise EncoreCapacityError(f'Sector-aligned instrument packets use {used:,} of {BANK_SIZE:,} bytes.')
    residents=[]
    for notes,score,width,_ in physical_scores(bank,used):
        _,_,tables,_,bank_end=event_layout(score,width,used)
        if allow_split and len(tables)+12*len(notes)>0x6800:
            # Fragment deduplication can leave room for the command stream.
            _,_,tables,_,_=event_layout(score,width,BANK_HEADER_BYTES)
        resident=len(tables)+12*len(notes)
        if resident<=0x6800:
            return bank_end
        residents.append(resident)
    raise EncoreCapacityError(f'The {min(residents):,}-byte embedded score exceeds the 26,624-byte ARM region.')


class PhysicalFit:
    def __init__(self, directory, rate, count, bank_name, hot_kib, zig, appearance=None):
        self.directory=directory
        self.rate=rate
        self.count=count
        self.bank_name=bank_name
        self.cache_budget=hot_kib*1024
        self.zig=zig
        self.appearance=appearance
        self.rejections={}
        self.checked=set()
        self.selected=None
        self.artifacts=None
        self.timing={}
        self.enforce_timing=False
        self.compare_grain_scores=False
        self.score_trials=[]
        self.rate_candidates={}
        self.sustained=set()

    def accepts(self,bank,progress,*,link=False):
        key=bank.report['rom_sha256']
        if key in self.rejections:
            return False

        try:
            if key not in self.checked:
                check_layout(bank,allow_split=self.enforce_timing)
                self.checked.add(key)
            if link:
                if self.selected!=key:
                    self.sustained.discard(key)
                    self.compile(bank,progress)
                if self.enforce_timing and key not in self.sustained:
                    self._verify_rate(bank,progress)
            return True
        except EncoreCapacityError as exc:
            self.rejections[key]=str(exc)
            report(progress,None,f'Encore candidate rejected · {exc}')
            return False

    def _verify_rate(self,bank,progress,*,require_measurement=False):
        key=bank.report['rom_sha256']
        details=self.artifacts[0]
        plan=details.get('placement')
        if plan is None:
            raise EncoreCapacityError('No direct-SD timing estimate fits this player.')
        nominal=plan['nominal']['missed_pairs']
        slow=plan['slow_card']['missed_pairs']
        attempt=dict(sample_layout=details['sample_layout'], nominal_missed_pairs=nominal,
                     slow_missed_pairs=slow)
        self.rate_candidates[key]=attempt
        if nominal or slow:
            raise EncoreCapacityError(f'31.4 kHz predicts {nominal:,} missed pairs '
                                      f'({slow:,} with slower sector reads).')
        proof=self.check_timing(bank,progress)
        attempt['standalone_timing' if proof.get('method')=='standalone-v1' else 'staged_verification']=proof.get('status')
        if proof.get('method')=='standalone-v1' and proof.get('passed') is False:
            raise EncoreCapacityError(proof['status'])
        if proof.get('passed') is False:
            if proof.get('early_bus_accesses') and proof.get('audio_underruns')==0:
                raise _LateBusReturn(f'Staged playback recorded {proof["early_bus_accesses"]:,} early bus accesses.')
            raise EncoreCapacityError('The staged Encore timing run failed '
                                      f'({proof.get("audio_underruns",0):,} audio underruns).')
        if 'direct_sd' in proof:
            direct=proof['direct_sd']
            attempt['direct_sd_verification']=direct.get('status')
            if direct.get('passed') is False:
                if direct.get('early_bus_accesses') and direct.get('audio_underruns')==0:
                    raise _LateBusReturn(f'Direct-SD playback recorded {direct["early_bus_accesses"]:,} early bus accesses.')
                raise EncoreCapacityError('Direct-SD timing failed '
                    f'({direct["early_bus_accesses"]:,} early bus accesses, '
                    f'{direct["audio_underruns"]:,} audio underruns).')
        if require_measurement and (proof.get('passed') is not True or
                ('direct_sd' in proof and proof['direct_sd'].get('passed') is not True)):
            raise EncoreCapacityError('The shorter ARM callback could not be verified in Stella.')
        if 'player_slice_ticks' in details:
            attempt['player_slice_ticks']=details['player_slice_ticks']
            if proof.get('passed') is True:
                attempt['verified_slice_ticks']=details['player_slice_ticks']
        self.sustained.add(key)

    def failure_reason(self):
        if self.enforce_timing and self.rate_candidates:
            closest=min(self.rate_candidates,key=lambda key:(
                self.rate_candidates[key]['nominal_missed_pairs'],self.rate_candidates[key]['slow_missed_pairs']))
            if closest in self.rejections:
                return ('No tested instrument encoding sustained the 31.4 kHz target. '
                        +self.rejections[closest])
        return next(iter(self.rejections.values()),'')

    def compile(self,bank,progress):
        sample_end=BANK_HEADER_BYTES+sum(external_packet_bytes(p) for p in bank.prepared)
        candidates=physical_scores(bank,sample_end)
        # Even removing every sample cannot stream the random-access dictionary.
        # Exclude impossible alternate decoders before compiling or replaying them.
        if len(candidates)>1:
            viable=[]
            for candidate in candidates:
                notes,score,width,_=candidate
                _,_,tables,_,_=event_layout(score,width,BANK_HEADER_BYTES)
                if len(tables)+12*len(notes)<=PLAYER_IMAGE_BYTES:
                    viable.append(candidate)
            if not viable:
                raise EncoreCapacityError('The resident score tables exceed the entire 32 KiB player in both layouts.')
            candidates=viable
        incumbent=self.selected,self.artifacts
        for index,(_,_,_,mode) in enumerate(candidates):
            trial=copy(bank)
            trial.report=dict(bank.report,encore_sequential_score=mode)
            try:
                if (mode=='inline' and self.count==524 and self.appearance
                        and not (self.appearance.get('visualization') or {}).get('design')):
                    self._compile_score(trial,progress,slice_ticks=1000)
                else:
                    self._compile_score(trial,progress)
                if self.enforce_timing:
                    try:
                        self._verify_rate(trial,progress)
                    except _LateBusReturn:
                        if self.artifacts[0].get('custom_playfield',True):
                            raise
                        report(progress,None,'Retesting the same score and instruments with a shorter ARM callback')
                        self._compile_score(trial,progress,slice_ticks=840)
                        self._verify_rate(trial,progress,require_measurement=True)
                return
            except EncoreCapacityError as exc:
                self.selected,self.artifacts=incumbent
                if index+1==len(candidates):
                    raise
                report(progress,None,f'Trying the alternate lossless score layout - {exc}')

    def _compile_score(self,bank,progress,*,slice_ticks=None):
        if bank.report.get('settings',{}).get('normalize_mod'):
            from ..openmpt_output import at_playback_rate
            physical = at_playback_rate(bank, self.count, physical_encore=True)
            bank = copy(bank)
            bank.report = dict(bank.report, normalization=physical.report['normalization'])
        from .build import build_player
        with tempfile.TemporaryDirectory(prefix='encore-pack-',dir=self.directory) as tmp:
            pack=Path(tmp)
            if self.count==524 and (self.cache_budget>0 or self.enforce_timing):
                from .placement import select_placement
                try:
                    self.artifacts=select_placement(self,bank,pack,progress,slice_ticks=slice_ticks)
                except EncoreCapacityError:
                    if self.enforce_timing:
                        raise
                    # Old exports at the flash/SRAM limit may only fit without
                    # the shared-sector lookup. Retain that fitting path.
                    report(progress,None,'Checking the compact Encore player layout')
                else:
                    self.selected=bank.report['rom_sha256']
                    return
            player=pack/'player.cu'
            budget=self.cache_budget
            while True:
                # The physical Encore reference and mixer both play the voice
                # schedule without the source tracker's Amiga LED filter.
                details=pack_tracker(bank,pack,self.bank_name,hot_bytes=budget,progress=progress,
                                     appearance=self.appearance,allow_source_led_filter=True)
                report(progress,None,f'Compiling the {self.rate} Encore player and its event decoder')
                try:
                    timing_flags={} if slice_ticks is None else {'slice_ticks':slice_ticks}
                    build_player(pack,player,self.count,zig=self.zig,metrics=details,**timing_flags)
                    if slice_ticks is not None:
                        details['player_slice_ticks']=slice_ticks
                    break
                except RuntimeError as exc:
                    match=re.search(r"region ['`]?PROGRAM['`]?:?\s+overflowed by (\d+) bytes",str(exc),re.I)
                    if not match:
                        if (re.search(r"region ['`]?(USER_RAM|ARM_GAP|TABLES)['`]?:?\s+overflowed",str(exc),re.I)
                                or 'CDFJ main stack reservation exceeded' in str(exc)):
                            raise EncoreCapacityError(str(exc)) from exc
                        raise
                    if not details['hot_bytes']:
                        raise EncoreCapacityError(str(exc)) from exc
                    budget=max(0,(details['hot_bytes']-max(1,int(match.group(1))))//512*512)
                except ValueError as exc:
                    if str(exc)=='ARM program exceeds cartridge flash.':
                        raise EncoreCapacityError(str(exc)) from exc
                    raise
            # A failed trial must not overwrite the last proved-good output.
            self.artifacts=(details,player.read_bytes(),(pack/details['bank']).read_bytes())
            self.selected=bank.report['rom_sha256']

    def check_timing(self,bank,progress):
        """Test the exact linked player and bank, including all their staged serial reads."""
        from .preflight import preflight
        if self.selected!=bank.report['rom_sha256']:
            self.compile(bank,progress)
        details,program,samples=self.artifacts
        image_hash,bank_hash=sha256(program).hexdigest(),sha256(samples).hexdigest()
        symbols=details.get('timing_symbols',{})
        key=(image_hash,bank_hash,bank.frames,self.count,tuple(sorted(symbols.items())))
        if key not in self.timing:
            with tempfile.TemporaryDirectory(prefix='encore-timing-',dir=self.directory) as directory:
                path=Path(directory)/'player.cu'
                media=path.with_name(details['bank'])
                path.write_bytes(program)
                media.write_bytes(samples)
                try:
                    proof=preflight(path,media,symbols,bank.frames,self.count,details,progress,fail_fast=True)
                except (OSError,RuntimeError,ValueError) as exc:
                    proof=dict(status=f'Encore timing preflight unavailable: {exc}')
            self.timing[key]=dict(proof,image_sha256=image_hash,bank_sha256=bank_hash,
                                  tracker_frames=bank.frames,samples_per_frame=self.count)
        details['timing_preflight']=self.timing[key]
        return self.timing[key]

    def _check_raster_refill(self,tracker,progress):
        """Choose a measured refill budget without changing the song or artwork."""
        limits=(620,850) if self.count==131 else (1300,1050,850)
        if self.artifacts and self.artifacts[0].get('fine_raster'):
            limits=(1550,1250,1750,950,2200)
        if self.artifacts and self.artifacts[0].get('review_raster'):
            limits=(1550,1700,1825,1950,1250,2350,1150)
        retried=False
        for limit in (*limits,None):
            proof=self.check_timing(tracker,progress)
            if proof.get('method')=='standalone-v1':
                if proof.get('passed') is False:
                    raise EncoreCapacityError(proof['status'])
                return
            receipts=(proof,proof.get('direct_sd',{}))
            failure=next((p for p in receipts if p.get('passed') is False),None)
            if failure is None:
                if retried and not all(p.get('passed') is True for p in receipts):
                    raise EncoreCapacityError('Stella could not verify the alternate raster refill budget.')
                return
            if limit is None:
                raise EncoreCapacityError(
                    f"The raster player missed audio timing on {failure['media_path']} playback "
                    f"({failure['audio_underruns']:,} underruns, DAC intervals "
                    f"{failure.get('dac_interval_color_clocks',{})}).")
            report(progress,None,f'Retesting raster playback with a {limit}-tick ARM refill budget')
            self._compile_score(tracker,progress,slice_ticks=limit)
            retried=True

    def save(self,tracker,staged,progress):
        if self.enforce_timing and not self.accepts(tracker,progress,link=True):
            raise EncoreCapacityError(self.rejections[tracker.report['rom_sha256']])
        if self.selected!=tracker.report['rom_sha256']:
            self.compile(tracker,progress)
        if self.artifacts[0].get('lower_scene'):
            self._check_raster_refill(tracker,progress)
        details,player,bank=self.artifacts
        details=dict(details)
        if self.score_trials:
            details['score_fit_comparisons']=[
                dict(trial,selected=trial['master_sha256']==tracker.report['rom_sha256'])
                for trial in self.score_trials]
        if self.enforce_timing:
            details['rate_optimization']=dict(samples_per_frame=self.count,selected=self.selected,
                                              candidates=self.rate_candidates)
        key=(sha256(player).hexdigest(),sha256(bank).hexdigest(),tracker.frames,self.count,
             tuple(sorted(details.get('timing_symbols',{}).items())))
        if key in self.timing:
            details['timing_preflight']=self.timing[key]
        staged.write_bytes(player)
        staged.with_name(details['bank']).write_bytes(bank)
        if self.rejections:
            details['infeasible_masters']=[dict(master_rom_sha256=k,reason=v) for k,v in self.rejections.items()]
        return details
