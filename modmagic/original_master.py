"""Reassemble the player in a previously packed Original Harmony cartridge."""
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
import struct
from types import SimpleNamespace

import build_demo

from .arm_player import EVENTS, TABLE
from .convert import Settings, _build_rom
from .dac import volume_dac
from .z_cartridge import read_cartridge_bytes
from .z_render import make_renderer


def _clear_measurements(report):
    stale={'digital_pcm8_sha256','clipped_output_percent','pareto_search','joint_search','z_optimization',
           'z_refinement','harmonic_cues','presence_metric','presence_by_instrument','musical_detail',
           'zimtohrli_alignment','original_quality_floor','z_restart','master_retarget','experimental_48k_search',
           'timing_diagnostic','tracker_search','openmpt48_search','preview_rate_hz'}
    return {k:v for k,v in report.items() if k not in stale and not k.startswith(('song_','cue_61_65_'))}


def native_scoring_seed(seed):
    """Keep the verified cartridge signal and retire measurements on a different source."""
    if seed is None or not seed.report.get('openmpt48_search'):return seed
    clean=_clear_measurements(seed.report)
    clean['digital_pcm8_sha256']=seed.report['digital_pcm8_sha256']
    clean.pop('encoder_objective',None)
    return replace(seed,report=clean)


def _retime_folded(seed,mod,timeline,settings):
    """Retain the packed tracker instructions, dictionaries and sample bank in place."""
    from . import event_codec, led_filter
    from .audio import FPS, FRAME_CLOCK, sample_rate
    from .event_detail import apply_profile
    from .packed_events import canonical, filter_changes
    from .convert import schedule_voice_events
    report=seed.report
    old_rate=report['output_rate']
    rate=sample_rate(settings)
    info=dict(report['event_codec_info'])
    old_ratio=Fraction(info['numerator'],info['denominator'])
    old_frame_rate=Fraction(str(old_rate))/report['samples_per_frame']
    ratio=(old_ratio*FRAME_CLOCK/old_frame_rate).limit_denominator(1000000)
    if not 1<=ratio<=8 or ratio.numerator+8*ratio.denominator>=2**32:
        return None  # Frame-based waits must be repacked to another whole-frame grid.
    stream=bytearray(seed.rom[EVENTS:EVENTS+report['event_bytes']])
    header=stream[:4]==struct.pack('<I',event_codec.MAGIC)
    profile=report.get('event_approximation',{}).get('profile')
    source=apply_profile(timeline,profile) if profile else timeline
    source_pitches={}
    for _,voices in source.ticks:
        for voice in voices:
            hz=voice.frequency/seed.prepared[voice.sample].divide
            source_pitches.setdefault(round(hz/old_rate*65536),set()).add(round(hz/rate*65536))
    pitches=[]
    for old in event_codec.pitch_table(stream,EVENTS,info):
        candidates=source_pitches.get(old,())
        # An explicitly optimized pitch may have no unique source MOD frequency.
        new=next(iter(candidates)) if len(candidates)==1 else round(old*old_rate/rate)
        pitches.append(new)
    narrow='first_high_pitch' in info
    width=2 if narrow else info['pitch_bytes']
    if narrow:
        first=sum(p<65536 for p in pitches)
        if pitches!=sorted(pitches) or max(pitches,default=0)>=131072 or first>255:return None
        info['first_high_pitch']=first
    elif max(pitches,default=0)>=1<<(width*8):return None
    position=info['pitch_address']-EVENTS
    mask=(1<<(8*width))-1
    stream[position:position+width*len(pitches)]=b''.join((p&mask).to_bytes(width,'little') for p in pitches)
    info.update(numerator=ratio.numerator,denominator=ratio.denominator)
    if header:struct.pack_into('<II',stream,8,ratio.numerator,ratio.denominator)
    events,switches,frames=event_codec.decode(stream,EVENTS,embedded_info=None if header else info)
    nominal,expected_frames=schedule_voice_events(source,seed.prepared,settings)
    if frames!=expected_frames:return None
    if filter_changes(switches)!=led_filter.schedule(source,settings,frames):return None
    if not report.get('joint_event_schedule') and canonical(events)!=canonical(nominal):return None
    old_arm,_=_program(seed,mod,timeline,Settings(**report['settings']))
    address=build_demo.ARM_ORIGIN
    if len(old_arm)!=report['arm_bytes'] or seed.rom[address:address+len(old_arm)]!=old_arm:
        # Earlier emitters can have different code layout. Rebuild from the
        # decoded instruments, rather than overwriting part of an unknown player.
        return None
    rom=bytearray(seed.rom)
    rom[EVENTS:EVENTS+len(stream)]=stream
    meta=_clear_measurements(report)
    meta.update(event_codec_info=info,frames=frames,duration=frames/FPS,output_rate=rate,
                filter_events=list(filter_changes(switches).items()),settings=asdict(settings),
                led_filter_coefficients=led_filter.coefficients(settings))
    for field in ('visual_fps','scope_field_refresh_hz'):
        if field in meta:meta[field]=meta[field]*rate/old_rate
    updated=replace(seed,rom=bytes(rom),events=events,frames=frames,report=meta)
    arm,_=_program(updated,mod,timeline,settings)
    if len(arm)!=len(old_arm):return None
    rom[address:address+len(arm)]=arm
    meta['rom_sha256']=sha256(rom).hexdigest()
    return read_cartridge_bytes(bytes(rom),meta,mod,timeline,settings)


def retime_original_seed(seed,mod,timeline,settings):
    """Migrate a saved bank before comparing, resuming, or exporting a new ROM."""
    from .audio import uses_current_clock
    if uses_current_clock(seed.report) and not seed.report.get('timing_diagnostic'):
        return seed
    if settings.cartridge_target not in ('harmony','tracker'):
        raise ValueError('Clock migration requires a CDFJ+ tracker bank.')
    if seed.report.get('stella_type') not in (None,'CDF'):
        raise ValueError('Clock migration requires a CDFJ+ cartridge.')
    updated=_retime_folded(seed,mod,timeline,settings) if seed.report.get('event_codec_info') else None
    method='retimed packed instructions and pitches'
    if updated is None:
        from .z_export import CartridgeBuilder
        builder=CartridgeBuilder(mod,timeline,settings,compact=True)
        builder.set_event_profile(seed.report.get('event_approximation',{}).get('profile'))
        if seed.report.get('joint_event_schedule'):
            # Preserve intentional edits to tracker controls and triggering. Time
            # is only known to the old frame boundary in an unfolded instruction.
            from .audio import sample_rate
            from .convert import schedule_voice_events
            from .packed_events import canonical
            old_rate=seed.report['output_rate']
            change=sample_rate(settings)/old_rate
            _,frames=schedule_voice_events(builder.timeline,seed.prepared,settings)
            mapped={}
            for old_frame,changes in canonical(seed.events):
                frame=min(frames-1,round(old_frame*change))
                out=mapped.setdefault(frame,{})
                for chan,(sid,gain,trigger,step,offset) in changes.items():
                    previous=out.get(chan)
                    if previous and previous[2] and not trigger:
                        trigger,offset=1,previous[4]
                    out[chan]=(sid,gain,trigger,round(step/change),offset)
            updated=builder.build_events(seed.prepared,seed.sample_settings,sorted(mapped.items()),frames)
        else:
            updated=builder(seed.prepared,seed.sample_settings)
        method='repacked instructions using original sample bank'
    for field in ('encoder_objective','encoder_requested_samples'):
        if field in seed.report:updated.report[field]=seed.report[field]
    updated.report['clock_migration']=dict(source_rom_sha256=seed.report['rom_sha256'],method=method,
                                          source_output_rate=seed.report['output_rate'],source_frames=seed.frames)
    updated.report['digital_pcm8_sha256']=sha256(volume_dac(settings.dual_volume).pcm8(
        make_renderer()(updated),validate=True)).hexdigest()
    return updated


def _program(seed, mod, timeline, settings):
    report=seed.report
    stream=seed.rom[EVENTS:EVENTS+report['event_bytes']]
    plan=(seed.prepared,stream,seed.events,seed.frames,seed.sample_settings,[],report['used_bytes'])
    shared=None
    if 'shared_vq' in report:
        tagged=any(struct.unpack_from('<I',seed.rom,TABLE+16*i+12)[0]>>30 for i in range(len(seed.prepared)))
        shared=SimpleNamespace(tagged=tagged)
    info=report.get('event_codec_info')
    # An omitted header places the first pitch at the event-region origin.
    omitted=info and (info.get('pitch_address')==EVENTS or report.get('event_compaction') or report.get('event_header_bytes_saved'))
    embedded=info if omitted else None
    from .led_filter import playback_coefficients
    return _build_rom(mod,timeline,settings,plan,shared=shared,event_info=embedded,player_only=True,
                      filter_coefficients=playback_coefficients(report))


def retarget_original_seed(seed, mod, timeline, settings):
    """Recover the exact packed bank and events, and compile the requested DAC code."""
    previous=Settings(**seed.report['settings'])
    if (settings.cartridge_target!='harmony' or settings.size_kib!=32
            or previous.cartridge_target!='harmony' or previous.size_kib!=32
            or sha256(seed.rom[:2048]).hexdigest()!=build_demo.DRIVER_HASH):
        raise ValueError('Program reassembly requires an Original Harmony CDFJ+ cartridge.')
    from .convert import REFERENCE_FIELDS
    search_fields={'trace_depth','trace_source','trace_pool_limit','trace_sections','auto_fit','event_codec','output_dither',*REFERENCE_FIELDS}
    if any(value!=getattr(previous,key) for key,value in asdict(settings).items() if key not in search_fields):
        raise ValueError('The retained player has different playback or display settings.')
    seed=read_cartridge_bytes(seed.rom,dict(seed.report),mod,timeline,previous)
    address=build_demo.ARM_ORIGIN
    old,_=_program(seed,mod,timeline,previous)
    if len(old)!=seed.report['arm_bytes'] or seed.rom[address:address+len(old)]!=old:
        raise ValueError('The current assembler could not reproduce the retained ARM program exactly.')
    new,cache=_program(seed,mod,timeline,settings)
    previous_adaptation=seed.report.get('master_retarget',{})
    if len(new)>len(old):
        # Only restore into a prior verified player's original range if doing
        # so reconstructs the original cartridge bit for bit.
        restored=seed.rom[:address]+new+seed.rom[address+len(new):]
        if sha256(restored).hexdigest()!=previous_adaptation.get('source_rom_sha256'):
            raise ValueError('The reassembled ARM player exceeds the verified program allocation.')
    end=address+max(len(old),len(new))
    rom=seed.rom[:address]+new+bytes(max(0,len(old)-len(new)))+seed.rom[end:]
    if previous.output_dither!=settings.output_dither and old==new:
        raise ValueError('The reassembled program did not change its requested output quantizer.')
    stale={'digital_pcm8_sha256','clipped_output_percent','pareto_search','joint_search','z_optimization',
           'z_refinement','harmonic_cues','presence_metric','presence_by_instrument','musical_detail',
           'zimtohrli_alignment','original_quality_floor','z_restart'}
    report={k:v for k,v in seed.report.items() if k not in stale and not k.startswith(('song_','cue_61_65_'))}
    report.update(settings=asdict(settings),arm_bytes=len(new),rom_sha256=sha256(rom).hexdigest(),
                  section_decode_cache=cache,master_retarget=dict(source_rom_sha256=seed.report['rom_sha256'],
                  source_pcm8_sha256=seed.report.get('digital_pcm8_sha256'),arm_start=address,
                  previous_arm_bytes=len(old),arm_bytes=len(new),source_arm_sha256=sha256(old).hexdigest(),
                  arm_sha256=sha256(new).hexdigest(),previous_output_dither=previous.output_dither,
                  output_dither=settings.output_dither))
    if len(new)!=len(old) and report.get('event_compaction'):
        compaction=dict(report['event_compaction'])
        packing=dict(compaction.get('packing',{}))
        # Preserve the established packing order. Change only the recorded
        # gap bordering the player or add the known-unused suffix.
        ranges=[]
        bordering=False
        for low,high in packing.get('hole_ranges',[]):
            if low==address+len(old):
                low=address+len(new)
                bordering=True
            if low<high:
                ranges.append([low,high])
        if not bordering and len(new)<len(old):
            ranges.append([address+len(new),address+len(old)])
        compaction['packing']=dict(packing,hole_ranges=ranges)
        report['event_compaction']=compaction
    result=read_cartridge_bytes(rom,report,mod,timeline,settings)
    pcm=volume_dac(settings.dual_volume).pcm8(make_renderer()(result),validate=True)
    result.report['digital_pcm8_sha256']=sha256(pcm).hexdigest()
    return result
