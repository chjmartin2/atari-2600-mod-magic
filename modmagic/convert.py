"""Sample preparation, ROM budgeting and reproducible original-Harmony exports."""
from dataclasses import dataclass, asdict, replace
from collections import Counter
from .storage import exports_directory
from pathlib import Path
import hashlib, json, math, struct, wave
import numpy as np
import build_demo as demo
from .arm_player import Player, TABLE, EVENTS
from .themes import palette
from .audio import FPS, sample_rate, samples_per_frame
from .dac import volume_dac
from . import led_filter
from .progress import report as progress_report
from .tracker import rom_budget
from .encode_workflow import EncodeWorkflow


@dataclass
class SampleSettings:
    bits: int=4
    divide: int=1
    gain: float=1.0
    normalize: bool=False
    mute: bool=False
    trim: int=0  # source samples; zero retains original length
    preserve_loop: bool=True
    locked: bool=False
    tail_limit: int=0  # optimized source-point endpoint, applied AFTER filtering
    codec: str='pcm'  # native preserves /1; auto/vq16 retain legacy fitting
    quality_db: float=12.0  # native codec minimum whole-instrument SNR
    vq_usage: bool=False  # train VQ against actual song reads; legacy files keep old dictionaries
    trace_pool: int=2048
    trace_points: int=192
    trace_width: int=3
    trace_reuse: bool=False
    priority: float=1.0  # relative fidelity weight in allocation and Trace training
    force_codec: bool=False  # keep an explicitly required codec for tiny samples too

@dataclass
class Settings:
    theme: str='Rainbow'
    cycle: bool=True
    brightness: int=0
    gain: float=1.0
    start: float=0.
    end: float=0.
    auto_fit: bool=True
    filter: bool=True
    loop: bool=True
    scope_gain: int=4
    mixer_rate: int=15734
    spectrum: bool=True
    channel_scopes: bool=True
    master_scope: bool=True
    display_mode: str='full'  # full, simple (20 columns repeated), none (audio only)
    visual_fps: int=30
    event_codec: str='auto'
    diagnostic_grid: bool=False  # hardware tests: simple display, no channel scopes
    scope_window_ms: int=0  # 0 preserves legacy projects; GUI defaults to 10 ms
    output_dither: bool=False  # first-order error feedback at the final TIA volume write
    trace_source: str=''  # optional existing Trace24 ROM and its adjacent build report
    trace_depth: int=0
    trace_pool_limit: int=0  # zero searches several pool sizes
    trace_sections: bool=True
    dual_volume: bool=False  # scope96 writes balanced register pairs every scanline
    cartridge_target: str='harmony'
    size_kib: int=32
    reference_mode: str='native8'
    reference_wav: str=''
    reference_wav_sha256: str=''
    reference_mod_sha256: str=''
    normalize_mod: bool=False  # historical project/API behavior; Studio defaults new projects on
    visualization: dict | None=None


REFERENCE_FIELDS=('reference_mode','reference_wav','reference_wav_sha256','reference_mod_sha256')

def saved_settings_match(fields, settings):
    """Apply only the behavior of features that did not exist in older projects."""
    historical={'normalize_mod':False,'channel_scopes':True,'master_scope':True,'display_mode':'full','diagnostic_grid':False,
                'scope_window_ms':0,'output_dither':False,'trace_source':'','trace_depth':0,
                'trace_pool_limit':0,'trace_sections':True,'dual_volume':False,
                'cartridge_target':'harmony','size_kib':32,'reference_mode':'native8','reference_wav':'',
                'reference_wav_sha256':'','reference_mod_sha256':'','visualization':None}
    return isinstance(fields,dict) and {**historical,**fields}==asdict(settings)


def seed_settings_match(fields, settings):
    """A new search effort can refine a verified cartridge with identical playback settings."""
    return isinstance(fields,dict) and saved_settings_match(
        {**fields,'trace_depth':settings.trace_depth,**{k:getattr(settings,k) for k in REFERENCE_FIELDS}},settings)

@dataclass
class Prepared:
    pcm: np.ndarray
    packed: bytes
    loop_start: int
    bits: int
    divide: int
    trace_book: object=None

@dataclass
class Result:
    rom: bytes
    prepared: list
    events: list
    frames: int
    report: dict
    sample_settings: list

def prepare(sample,opt,filtered=True,usage_weights=None,*,reference=False):
    if reference and (opt.codec!='pcm' or opt.bits!=8 or opt.divide!=1):
        raise ValueError('Analysis references must be original 8-bit /1 PCM.')
    if opt.codec not in ('native','auto','pcm','vq16'): raise ValueError('Sample codec must be native, auto, pcm or vq16.')
    if opt.codec=='native' and (opt.divide!=1 or opt.bits!=8):
        raise ValueError('Native compression requires 8-bit precision and divisor /1. It never downsamples.')
    if not math.isfinite(opt.quality_db) or not 6<=opt.quality_db<=30:
        raise ValueError('Native quality must be between 6 and 30 dB.')
    if opt.bits not in (4,8) or type(opt.divide) is not int or not 1<=opt.divide<=16: raise ValueError('Sample divisor must be an integer from 1 to 16; precision must be 4 or 8 bits.')
    if not 0<=opt.gain<=4: raise ValueError('Sample gain must be between 0 and 4.')
    if opt.trim<0: raise ValueError('Trim length cannot be negative.')
    if type(opt.tail_limit) is not int or opt.tail_limit<0: raise ValueError('Optimized tail length must be a nonnegative integer.')
    if opt.mute or not len(sample.pcm): return Prepared(np.zeros(1,dtype=np.int16),b'\x88' if opt.bits==4 else b'\x00',1,opt.bits,opt.divide)
    end=min(len(sample.pcm),opt.trim) if opt.trim else len(sample.pcm)
    looping=opt.preserve_loop and sample.loop_start<sample.loop_end
    if looping:
        if end<sample.loop_end: raise ValueError('Trim would cut the preserved loop. Disable loop preservation or retain its end.')
        end=sample.loop_end  # unreachable tail can be removed losslessly
    raw=sample.pcm[:end].astype(float)
    if opt.normalize and np.max(np.abs(raw))>0: raw*=127/np.max(np.abs(raw))
    raw*=opt.gain
    if filtered and opt.divide>1:
        # Windowed-sinc lowpass before decimation; don't wrap one-shot edges.
        half=8*opt.divide; x=np.arange(-half,half+1); cutoff=.45/opt.divide
        h=2*cutoff*np.sinc(2*cutoff*x)*np.hamming(len(x)); h/=h.sum()
        raw=np.convolve(np.pad(raw,(half,half),mode='edge'),h,mode='valid')
    raw=raw[::opt.divide]
    vq_training=raw  # keep dictionary stable when removing a known-unheard tail
    if opt.tail_limit and not looping:
        raw=raw[:max(1,(opt.tail_limit+opt.divide-1)//opt.divide)]
    if len(raw)>65535 and not reference: raise ValueError('The current player supports at most 65,535 points per instrument. Native mode cannot export this instrument without explicit trimming or a player-format extension.')
    loop_start=min(len(raw)-1,round(sample.loop_start/opt.divide)) if looping else len(raw)
    if opt.codec=='native':
        from .native_codec import encode,decode
        source=np.clip(np.rint(raw),-128,127).astype(np.int8).tobytes()
        # As with VQ16, a proven-unheard tail must not retrain the dictionary
        # and accidentally change the audible prefix.
        training=np.clip(np.rint(vq_training),-128,127).astype(np.int8).tobytes()
        format_id,packed=encode(training,opt.quality_db)
        if format_id==8:
            return Prepared(np.frombuffer(source,dtype=np.int8).astype(np.int16),source,loop_start,8,1)
        packed=packed[:format_id+2*((len(raw)+15)//16)]
        return Prepared(decode(packed,len(raw),format_id),packed,loop_start,format_id,1)
    if opt.codec=='vq16':
        from .sample_codec import encode,decode,FORMAT
        pcm=np.clip(np.rint(raw),-128,127).astype(np.int16)
        source=pcm.astype(np.int8).tobytes()
        # Short samples cost less as literal PCM. Count the dictionary too.
        training=np.clip(np.rint(vq_training),-128,127).astype(np.int8).tobytes()
        if opt.force_codec or 256+(len(training)+15)//16<len(training):
            if opt.vq_usage and usage_weights is not None:
                from .sample_codec import encode_weighted
                weights=np.zeros(len(training),dtype='<f4')
                weights[:min(len(weights),len(usage_weights))]=usage_weights[:len(weights)]
                packed=encode_weighted(training,weights.tobytes())[:256+(len(pcm)+15)//16]
            else:packed=encode(training)[:256+(len(pcm)+15)//16]
            return Prepared(decode(packed,len(pcm)),packed,loop_start,FORMAT,opt.divide)
        return Prepared(pcm,source,loop_start,8,opt.divide)
    if opt.bits==4:
        q=np.clip(np.rint(raw/16)+8,0,15).astype(np.uint8)
        pcm=(q.astype(np.int16)-8)*16
        if len(q)%2: q=np.append(q,np.uint8(8))
        packed=bytes(q[::2] | (q[1::2]<<4))
    else:
        pcm=np.clip(np.rint(raw),-128,127).astype(np.int16); packed=pcm.astype(np.int8).tobytes()
    return Prepared(pcm,packed,loop_start,opt.bits,opt.divide)

def schedule_voice_events(timeline,prepared,settings,progress=None,*,authored_rate=None):
    progress_report(progress,0,'Scheduling song events')
    if timeline.unsupported: raise ValueError('Unsupported effects prevent export: '+', '.join(timeline.unsupported))
    end=settings.end or timeline.duration
    immediate_stop=timeline.stopped and timeline.duration==0 and settings.start==0 and end==0
    if not immediate_stop and not 0<=settings.start<end<=timeline.duration+.001: raise ValueError('Excerpt must lie within the song and have positive duration.')
    rate=sample_rate(settings) if authored_rate is None else authored_rate
    frame_rate=rate/samples_per_frame(settings)
    frames=max(1,round((end-settings.start)*frame_rate)); events={}; previous=[None]*4
    # Excerpts start with current instruments retriggered; no false phase-continuity claim.
    selected=[(t,v) for t,v in timeline.ticks if settings.start<=t<end]
    prior=[(t,v) for t,v in timeline.ticks if t<settings.start]
    if prior: selected.insert(0,(settings.start,prior[-1][1]))
    for tick_index,(tm,voices) in enumerate(selected):
        if tick_index%256==0:
            progress_report(progress,tick_index/max(1,len(selected)),f'Scheduling song events: {tick_index:,}/{len(selected):,} ticks')
        frame=min(frames-1,max(0,round((tm-settings.start)*frame_rate)))
        for ch,v in enumerate(voices):
            sm=prepared[v.sample] if v.sample else prepared[0]
            step=round(v.frequency/sm.divide/rate*65536)
            if step>=max(1,len(sm.pcm)-sm.loop_start)*65536 and sm.loop_start<len(sm.pcm):
                raise ValueError(f'Sample {v.sample}: loop is too short for this pitch/downsampling setting.')
            if step>0xffffffff: raise ValueError('Pitch increment exceeds player range.')
            gain=min(64,max(0,round(v.volume*settings.gain/4)))
            phase=min(0xffffffff,round(v.offset/sm.divide)*65536)
            if phase >= len(sm.pcm)<<16: phase=0; gain=0
            state=(v.sample,gain,step,v.trigger,phase)
            prev=previous[ch]
            if state!=prev:
                trigger=int(prev is None or v.trigger!=prev[3])
                # Preserve a retrigger when multiple tracker ticks merge into one video frame.
                prior_event=events.setdefault(frame,{}).get(ch)
                if prior_event and prior_event[2]: trigger=1; phase=prior_event[4]
                events[frame][ch]=(v.sample,gain,trigger,step,phase)
                previous[ch]=state
    events.setdefault(0,{})
    # At wrap reset all voices deterministically, even when the first row is empty.
    for ch in range(4): events[0].setdefault(ch,(0,0,1,0,0))
    switches=led_filter.schedule(timeline,settings,frames,frame_rate=frame_rate)
    for frame in switches: events.setdefault(frame,{})
    return sorted(events.items()),frames


def compile_events(timeline,prepared,settings,progress=None,*,scheduling_timeline=None):
    ordered,frames=schedule_voice_events(scheduling_timeline or timeline,prepared,settings,progress)
    stream,_=pack_voice_events(timeline,settings,ordered,frames,progress)
    return stream,ordered,frames


def pack_voice_events(timeline,settings,ordered,frames,progress=None,*,share_channels=False):
    """Encode an explicit frame schedule. Return the winning stream and its legacy size."""
    switches=led_filter.schedule(timeline,settings,frames)
    def mask(frame,changes):
        enabled=False
        for at,state in switches.items():
            if at>frame: break
            enabled=state
        return sum(1<<c for c in changes) | (16 if enabled else 0)
    stream=bytearray(); expanded=[]
    for i,(frame,changes) in enumerate(ordered):
        duration=(ordered[i+1][0] if i+1<len(ordered) else frames)-frame
        if duration<=0: duration=65535
        while duration>65535:
            expanded.append((frame,65535,changes)); duration-=65535; frame+=65535; changes={}
        expanded.append((frame,duration,changes))
    # Store each distinct 16.16 pitch once. Updates carry a 16-bit index;
    # unlike raw words this stays compact for slides and repeated patterns.
    pitches=sorted({record[3] for _,cs in ordered for record in cs.values()})
    if len(pitches)>65536: raise ValueError('Too many distinct pitches for the compact event table.')
    pitch_ids={step:i for i,step in enumerate(pitches)}
    stream=bytearray(struct.pack('<II',EVENTS+8+4*len(pitches),len(pitches)))
    for pitch in pitches: stream.extend(struct.pack('<I',pitch))
    prior_states=[None]*4
    for packet_index,(frame,duration,changes) in enumerate(expanded):
        if packet_index%256==0: progress_report(progress,packet_index/max(1,len(expanded)),'Packing song events')
        stream.append(min(duration,255))
        if duration>=255: stream.extend(struct.pack('<H',duration))
        stream.append(mask(frame,changes))
        for c in sorted(changes):
            sid,gain,trig,step,phase=changes[c]; previous=prior_states[c]
            flags=(1 if previous is None or sid!=previous[0] else 0)
            flags|=2 if previous is None or gain!=previous[1] else 0
            flags|=4 if previous is None or step!=previous[2] else 0
            flags|=8 if trig else 0
            flags|=16 if trig and phase else 0
            stream.append(flags)
            if flags&1: stream.append(sid)
            if flags&2: stream.append(gain)
            if flags&4: stream.extend(struct.pack('<B' if len(pitches)<=256 else '<H',pitch_ids[step]))
            if flags&16:
                if phase&65535: raise ValueError('Sample offset must be an integer point.')
                stream.extend(struct.pack('<H',phase>>16))
            prior_states[c]=(sid,gain,step)
    stream.append(0)  # End marker: restart or stop, according to the player policy.
    # Common full voice updates are reusable across channels and patterns.
    # Four-byte dictionary entries are aligned: sample, gain/retrigger, pitch ID.
    # Offsets use literal escapes so every dictionary entry has bounded decode cost.
    def record(rec):
        sid,gain,trig,step,phase=rec
        offset=phase>>16 if trig else 0
        if trig and phase&65535: raise ValueError('Sample offset must be an integer point.')
        data=struct.pack('<BBH',sid|(128 if offset else 0),gain|(128 if trig else 0),pitch_ids[step])
        return data+(struct.pack('<H',offset) if offset else b'')
    records={r:record(r) for _,cs in ordered for r in cs.values()}
    frequency=Counter(records[r] for _,cs in ordered for r in cs.values() if len(records[r])==4)
    hot=[r for r,count in frequency.most_common(255) if count>1]
    ids={r:i for i,r in enumerate(hot)}
    dictionary=bytearray(struct.pack('<II',EVENTS+8+4*(len(pitches)+len(hot)),0x80000000|len(pitches)))
    for pitch in pitches: dictionary.extend(struct.pack('<I',pitch))
    dictionary.extend(b''.join(hot))
    for packet_index,(frame,duration,changes) in enumerate(expanded):
        if packet_index%256==0: progress_report(progress,packet_index/max(1,len(expanded)),'Building shared event dictionary')
        dictionary.append(min(duration,255))
        if duration>=255: dictionary.extend(struct.pack('<H',duration))
        dictionary.append(mask(frame,changes))
        for c in sorted(changes):
            data=records[changes[c]]
            if data in ids: dictionary.append(ids[data])
            else: dictionary.append(255); dictionary.extend(data)
    dictionary.append(0)
    legacy=bytes(dictionary if len(dictionary)<len(stream) else stream)
    if settings.event_codec not in ('auto','legacy','channel-lz'):
        raise ValueError('Unknown event codec.')
    if settings.event_codec!='legacy':
        from .event_codec import encode
        packed=encode(ordered,frames,timeline,settings,EVENTS,progress=progress)
        if share_channels and packed is not None:
            from .event_sharing import share_event_tables
            packed = share_event_tables(packed, EVENTS)
        if packed is not None and (len(packed)<len(legacy) or settings.event_codec=='channel-lz'):
            return packed,len(legacy)
    return legacy,len(legacy)

def payload_layout(prepared,offset):
    """The ROM and estimator share deduplication and halfword alignment."""
    aligned={p.packed for p in prepared if p.bits>=256}
    addresses={};padding=0
    for p in prepared:
        if p.packed in addresses: continue
        if p.packed in aligned and offset&1:
            offset+=1; padding+=1
        addresses[p.packed]=offset
        offset+=len(p.packed)
    return addresses,padding,offset


def trace_layout(prepared, stream, settings, *, reclaim_pcm_vq=False,compact_scope96=False):
    from .trace_codec import TRACE_FORMATS
    from .flex_trace import FORMAT as FLEX_FORMAT,WideGeometry
    has_trace=any(p.bits in (*TRACE_FORMATS,FLEX_FORMAT) for p in prepared)
    use_gaps=(reclaim_pcm_vq and settings.display_mode=='scope96' and
              settings.mixer_rate==15734 and not settings.diagnostic_grid and
              all(p.bits in (4,8,16) for p in prepared))
    compact_scope96=(compact_scope96 and settings.display_mode=='scope96' and settings.mixer_rate==15734
                     and not settings.diagnostic_grid and not any(
                         isinstance(p.trace_book.geometry,WideGeometry) for p in prepared if p.trace_book))
    if not (has_trace or use_gaps or compact_scope96):
        return None
    from .shared_vq import SCOPE_TABLE_END, layout
    stacked = settings.display_mode == 'stacked'
    wide = settings.display_mode in ('wide-scopes','solid-scopes','player-scopes','scope96')
    interlace = settings.display_mode == 'scope96'
    players = settings.display_mode == 'player-scopes'
    solid = settings.display_mode in ('solid-scopes','player-scopes','scope96')
    from .low_scenes import SCENES
    reclaim = ((settings.visualization or {}).get('mode') not in SCENES and settings.mixer_rate == 15734 and settings.display_mode != 'full'
               and (stacked or wide or not settings.channel_scopes) and not settings.diagnostic_grid)
    scope_end = SCOPE_TABLE_END
    kernel_bytes = None
    if stacked or wide:
        from .mixer_fast import stacked_title_address, wide_title_address
        title_address = wide_title_address if wide else stacked_title_address
        scope_end = (title_address(settings.channel_scopes, settings.master_scope, solid=solid, players=players, interlace=interlace)
                     if wide else title_address(settings.channel_scopes, settings.master_scope)) + 3 * demo.TITLE_ROWS
        if wide:
            if interlace:
                from .kernel_scope96 import kernel
            elif players:
                from .kernel_players import kernel
            elif solid:
                from .kernel_solid import kernel
            else:
                from .kernel_wide import kernel
            kernel_bytes = len(kernel(dual=True) if interlace and settings.dual_volume else kernel())
    return layout(prepared, len(stream), reclaim=reclaim, allow_overflow=True,
                  scope_table_end=scope_end, kernel_bytes=kernel_bytes,compact_scope96=compact_scope96)


def sample_storage(prepared, shared):
    """Per-instrument storage excludes any separately billed song dictionary."""
    if shared is None:
        return [len(p.packed) for p in prepared]
    from .sample_codec import HEADER as VQ_HEADER
    from .trace_codec import FORMAT,HEADER,TRACE_FORMATS,TRANSFORM_HEADER
    headers={kind:TRANSFORM_HEADER for kind in TRACE_FORMATS}
    headers.update({FORMAT:HEADER,16:VQ_HEADER})
    return [len(sample.packed)-headers.get(sample.bits,0) for sample in prepared]


def _validate_volume_mode(settings):
    if settings.dual_volume and (settings.mixer_rate != 15734 or settings.display_mode != 'scope96'):
        raise ValueError('Dual TIA volume output requires the full scanline-rate 96-point scope.')


def plan_rom(mod,timeline,settings,options,allow_overflow=False,progress=None,*,sections=True):
    _validate_volume_mode(settings)
    budget=rom_budget(settings)
    progress_report(progress,None,'Analyzing song and sample usage')
    if not .1<=settings.gain<=4: raise ValueError('Master gain must be 0.1–4.0.')
    if settings.scope_gain not in (1,2,4,8): raise ValueError('Scope gain must be 1, 2, 4 or 8.')
    if settings.display_mode not in ('full','simple','stacked','wide-scopes','solid-scopes','player-scopes','scope96','none'): raise ValueError('Unknown display mode.')
    if settings.display_mode in ('stacked','wide-scopes','solid-scopes','player-scopes','scope96') and settings.mixer_rate != 15734:
        raise ValueError('This scope mode requires the full scanline-rate mixer.')
    if settings.scope_window_ms:
        if settings.scope_window_ms not in range(5,26) or settings.mixer_rate!=15734 or settings.display_mode!='simple' or settings.channel_scopes or not settings.master_scope or settings.spectrum or settings.diagnostic_grid:
            raise ValueError('A 5-25 ms window requires the full scanline-rate simple master-only scope, no spectrum or diagnostic grid.')
        if settings.visual_fps not in (15,30):
            raise ValueError('Windowed scopes require 15 or 30 Hz visual refresh.')
    sample_rate(settings)
    if settings.visual_fps not in (15,30,60): raise ValueError('Visualizer refresh must be 15, 30 or 60 Hz.')
    opts=[SampleSettings(**asdict(x)) for x in options]
    if any(not math.isfinite(option.priority) or not .25<=option.priority<=4 for option in opts):
        raise ValueError('Instrument priority must be between 0.25 and 4.')
    used={v.sample for _,vs in timeline.ticks for v in vs if v.sample}
    max_frequency={i:0. for i in used}
    for _,voices in timeline.ticks:
        for voice in voices:
            if voice.sample: max_frequency[voice.sample]=max(max_frequency[voice.sample],voice.frequency)
    changes=[]; cache={}; quality_cache={}; references={}
    if settings.start or settings.end:
        for i,opt in enumerate(opts,1):
            if opt.tail_limit:
                opt.tail_limit=0
                changes.append(f'Sample {i}: restored optimized tail for excerpt playback')
    def cached(i,o):
        key=(i,tuple(asdict(o).values()))
        if key not in cache:
            if o.codec in ('trace24','traceflex') or (o.codec=='vq16' and o.vq_usage):
                from .playback_analysis import prepare_for_song
                cache[key]=prepare_for_song(mod,timeline,settings,opts,i-1,o,progress)
            else:cache[key]=prepare(mod.samples[i-1],o,settings.filter)
        return cache[key]
    for attempt in range(512):
        def pass_progress(fraction,message):
            progress_report(progress,None if attempt else fraction,
                            f'Auto-fit pass {attempt+1}: {message}' if attempt else message)
        prepared=[Prepared(np.zeros(1,dtype=np.int16),b'\x88',1,4,1)]
        for i,o in enumerate(opts,1):
            action=('Compressing native /1 sample' if o.codec=='native' else 'Compressing VQ16 sample') if o.codec in ('native','vq16') and i in used else 'Preparing sample'
            pass_progress((i-1)/max(1,len(opts)),f'{action} {i}/{len(opts)}')
            prepared.append(cached(i,o) if i in used else Prepared(np.zeros(1,dtype=np.int16),b'\x88',1,4,1))
        if not references: references={i:prepared[i] for i in used}
        stream,events,frames=compile_events(timeline,prepared,settings,progress=pass_progress)
        offset=(EVENTS+len(stream)+3)&~3
        shared=trace_layout(prepared,stream,settings)
        needed=shared.end if shared is not None else payload_layout(prepared,offset)[2]
        if sections and settings.trace_sections and shared is not None and (attempt == 0 or needed <= budget):
            from .section_search import optimize_sections
            plan = (prepared, stream, events, frames, opts, changes, needed)
            improved = optimize_sections(mod, timeline, settings, plan, progress)
            if improved is not plan:
                prepared, stream, events, frames, opts, changes, needed = improved
        if needed<=budget: break
        automatic=[i for i in used if opts[i-1].codec=='auto' and not opts[i-1].locked and not opts[i-1].mute]
        if automatic:
            # Compression selection precedes divisor fitting. Restart the same
            # quality search used by explicit VQ16, without stale PCM entries.
            for i in sorted(automatic):
                opts[i-1].codec='vq16'; opts[i-1].bits=8
                changes.append(f'Sample {i}: automatic VQ16 compression')
            references={}; quality_cache.clear()
            progress_report(progress,None,'Enabling sample compression to fit the cartridge')
            continue
        if allow_overflow and not settings.auto_fit: break
        if not settings.auto_fit:
            if any(opts[i-1].codec=='native' for i in used):
                raise ValueError(f'Native /1 plan needs {needed:,} bytes ({needed-budget:,} over {budget//1024} KiB). No divisor was increased. Adjust the explicit quality target, optimize unheard tails, or select an excerpt.')
            raise ValueError(f'ROM needs {needed:,} bytes; {needed-budget:,} over budget. Increase downsampling, reduce precision or shorten the excerpt.')
        candidates=[i for i in used if opts[i-1].codec not in ('native','traceflex') and not opts[i-1].locked and not opts[i-1].mute and opts[i-1].divide<16 and len(prepared[i].pcm)>16]
        if not candidates:
            if any(opts[i-1].codec=='native' for i in used):
                raise ValueError(f'Native /1 plan needs {needed:,} bytes ({needed-budget:,} over {budget//1024} KiB). Quality limits were preserved; no divisor was increased. Sample payload {needed-offset:,}; events {len(stream):,}. Audition a lower native quality target, optimize unheard tails, or choose an excerpt.')
            raise ValueError(f'Cannot fit within the /16 limit ({needed:,} bytes). Event data uses {len(stream):,} bytes. Enable Auto/VQ16 compression for PCM samples, optimize tails, unlock samples or select an excerpt.')
        scored=[]
        for candidate_index,i in enumerate(candidates):
            progress_report(progress,None,
                f'Auto-fit pass {attempt+1}: {needed-budget:,} bytes over; comparing sample {candidate_index+1}/{len(candidates)}')
            candidate=SampleSettings(**asdict(opts[i-1])); candidate.divide+=1
            smaller=cached(i,candidate); current=prepared[i]
            loop_points=len(smaller.pcm)-smaller.loop_start
            if loop_points and round(max_frequency[i]/candidate.divide/sample_rate(settings)*65536)>=loop_points*65536:
                continue
            saved=len(current.packed)-len(smaller.packed)
            old_rms=float(np.sqrt(np.mean(current.pcm.astype(float)**2)))
            new_rms=float(np.sqrt(np.mean(smaller.pcm.astype(float)**2)))
            if saved<=0 or (old_rms>0 and new_rms==0): continue
            # Level alone can miss severe timbre changes. Compare each candidate
            # with the requested preparation, including its attack and spectrum.
            from .optimize import quality_metrics
            key=(i,candidate.divide)
            if key not in quality_cache: quality_cache[key]=quality_metrics(references[i],smaller)
            quality=quality_cache[key]
            damage=quality['signal_error']+2*quality['attack_error']+2*quality['spectral_error']
            retention=min(1.,new_rms/max(old_rms,1e-9))
            scored.append((saved*retention**4/(1+damage),-i,i))
        if not scored: raise ValueError(f'Cannot fit without silencing samples ({needed:,} bytes). Optimize sample tails or adjust individual sample settings.')
        i=max(scored)[2]; opts[i-1].divide+=1
        changes.append(f'Sample {i}: downsample /{opts[i-1].divide}')
    else: raise ValueError('Auto-fit iteration limit reached.')
    progress_report(progress,1,f'ROM plan ready: {needed:,}/{budget:,} bytes')
    return prepared,stream,events,frames,opts,changes,needed


def estimate_size(mod,timeline,settings,options,progress=None):
    """Price the instrument and event layout without emitting a ROM."""
    budget=rom_budget(settings)
    requested=Settings(**asdict(settings)); requested.auto_fit=False
    prepared,stream,_,_,_,changes,needed=plan_rom(mod,timeline,requested,options,True,progress=progress)
    def storage(prepared,stream,needed,changes):
        shared=trace_layout(prepared,stream,settings)
        sample_bytes=(sum(len(data) for _,data in shared.blobs) if shared
                      else sum(len(x) for x in {p.packed for p in prepared}))
        fixed_bytes=EVENTS-(shared.reclaimed if shared else 0)
        return dict(used_bytes=needed,free_bytes=budget-needed,event_bytes=len(stream),
                    sample_bytes=sample_bytes,fixed_bytes=fixed_bytes,
                    alignment_bytes=needed-fixed_bytes-len(stream)-sample_bytes,
                    sample_sizes=sample_storage(prepared,shared)[1:],auto_fit_changes=changes)
    result=dict(requested_bytes=needed,error=None,**storage(prepared,stream,needed,changes))
    if needed>budget and settings.auto_fit:
        try:
            prepared,stream,_,_,_,changes,needed=plan_rom(mod,timeline,settings,options,progress=progress)
            result.update(storage(prepared,stream,needed,changes))
        except ValueError as e: result['error']=str(e)
    legacy,_,_=compile_events(timeline,prepared,replace(settings,event_codec='legacy'),progress=progress)
    result['legacy_event_bytes']=len(legacy)
    result['event_bytes_saved']=len(legacy)-len(stream)
    result['compressed_samples']=sum(p.bits==16 for p in prepared[1:])
    result['native_samples']=sum(o.codec=='native' for o in options)
    result['native_dictionary_samples']=sum(p.bits>=256 for p in prepared[1:])
    from .trace_codec import TRACE_FORMATS
    result['trace_samples']=sum(p.bits in TRACE_FORMATS for p in prepared[1:])
    result['flex_trace_samples']=sum(p.trace_book is not None for p in prepared[1:])
    progress_report(progress,1,'ROM size calculated')
    return result


def convert(mod,timeline,settings,options,progress=None):
    if settings.reference_mode!='native8':
        return convert_optimized(mod,timeline,settings,options,progress)
    if settings.cartridge_target!='harmony' or settings.size_kib!=32:
        raise ValueError('The original Harmony player requires the 32 KiB target.')
    plan=plan_rom(mod,timeline,settings,options,progress=progress)
    return _build_rom(mod,timeline,settings,plan,progress,shared=trace_layout(plan[0],plan[1],settings))


def convert_optimized(mod, timeline, settings, options, progress=None, *, objective='zimtohrli', initial=None,
                      export_scores=False, on_candidate=None, search_seconds=None,_original_floor_checked=False,
                      candidate_cartridges=(), reference_cues=(), workflow=EncodeWorkflow(), playback_spf=None):
    """Build a quality-optimized cartridge. The default protects mixed instrument detail."""
    settings,options=workflow.inputs(settings,options)
    if settings.reference_mode=='openmpt48' and settings.cartridge_target=='harmony':
        from .openmpt_search import convert_openmpt48
        if objective not in ('zimtohrli','zimtohrli-only'):
            raise ValueError('The OpenMPT reference target uses whole-song Zimtohrli.')
        return convert_openmpt48(mod,timeline,settings,options,progress,initial=initial,
                                 candidate_cartridges=candidate_cartridges,reference_cues=reference_cues,
                                 search_seconds=search_seconds,on_candidate=on_candidate,workflow=workflow,
                                 output_samples_per_frame=playback_spf)
    if settings.reference_mode not in ('native8','openmpt48'):
        raise ValueError(f'Unknown source reference {settings.reference_mode!r}.')
    if not workflow.use_saved:
        initial=None
    if settings.reference_mode=='native8' and initial is not None and initial.report.get('openmpt48_search'):
        from .original_master import native_scoring_seed
        initial=native_scoring_seed(initial)
    if settings.cartridge_target!='harmony' or settings.size_kib!=32:
        raise ValueError('The original Harmony player requires the 32 KiB target.')
    if search_seconds is not None and objective != 'zimtohrli':
        raise ValueError('A search time budget applies only to the default instrument-preserving objective.')
    if objective in ('zimtohrli','zimtohrli-only'):
        from .z_export import convert_standard_z
        requested=options
        audit=None
        if objective=='zimtohrli' and not _original_floor_checked and workflow.use_saved:
            from .original_floor import original_floor
            if initial is not None:
                if not seed_settings_match(initial.report.get('settings'),settings) or initial.sample_settings!=list(options):
                    raise ValueError('The existing cartridge must match the source, settings and sample options.')
            stem=''.join(c if c.isalnum() or c in '-_' else '_' for c in mod.path.stem)
            filename=stem+('-Harmony-Dual.bin' if settings.dual_volume else '-Harmony.bin')
            target=exports_directory()/filename
            fresh_bits=4 if all(o==SampleSettings() for o in options) else 8
            initial,audit=original_floor(mod,timeline,settings,options,target,initial,None,progress,
                                         fresh_bits=fresh_bits,strict_previous=initial is not None)
            if initial is not None:options=initial.sample_settings
        elif _original_floor_checked and initial is not None:
            options=initial.sample_settings
        fitted,fit_report=workflow.sample_pass(mod,timeline,settings,requested,progress,playback_spf,
                                               reference_cues,on_candidate)
        result=convert_standard_z(mod,timeline,settings,options,progress,initial=initial,sample_challenger=fitted,
                                  protect_detail=objective=='zimtohrli',export_scores=export_scores,
                                  on_candidate=on_candidate, search_seconds=search_seconds)
        result.report['encode_workflow']=workflow.summary(fit_report)
        if objective=='zimtohrli':result.report['encoder_requested_samples']=[asdict(o) for o in requested]
        if initial is None and audit and audit.get('unavailable'):
            result.report['original_quality_floor']=dict(audit,selected=None,exported=result.report['rom_sha256'])
        return result
    if objective!='snr' or initial is not None:
        raise ValueError('Choose zimtohrli, zimtohrli-only or snr. Only Zimtohrli supports a starting cartridge.')
    from .full_song_encoder import convert_full_song
    return convert_full_song(mod, timeline, settings, options, progress)


def configure_sample_decoder(player,prepared,shared):
    from .trace_codec import FORMAT as TRACE_FORMAT, EXTENDED_FORMAT, HALF_STRIDE_FORMAT, TRACE_FORMATS
    from .flex_trace import FORMAT as FLEX_FORMAT
    player.vq=any(p.bits==16 for p in prepared)
    trace_layouts={p.bits for p in prepared if p.bits in TRACE_FORMATS}
    player.trace=bool(trace_layouts)
    player.flex_trace=any(p.bits==FLEX_FORMAT for p in prepared)
    from .section_trace import SectionBook
    player.section_trace=any(isinstance(p.trace_book,SectionBook) for p in prepared)
    if player.section_trace and any(p.bits==FLEX_FORMAT and not isinstance(p.trace_book,SectionBook) for p in prepared):
        raise ValueError('Section playback requires adapting all flexible Trace descriptors.')
    player.flex_single_byte=player.flex_trace and all(
        p.trace_book.geometry.width==1 for p in prepared if p.bits==FLEX_FORMAT)
    player.trace_extended=EXTENDED_FORMAT in trace_layouts
    player.trace_half_stride=HALF_STRIDE_FORMAT in trace_layouts
    player.trace_transforms=bool(trace_layouts-{TRACE_FORMAT})
    if len(trace_layouts)>1:
        raise ValueError('A cartridge must use one Trace24 selector layout.')
    if (player.trace or player.flex_trace) and shared is None:
        raise ValueError('Trace needs a shared waveform book.')
    player.shared_vq=shared is not None and player.vq
    player.tagged_sample_formats=shared is not None and shared.tagged
    player.native=any(p.bits>=256 for p in prepared)


def _build_rom(mod,timeline,settings,plan,progress=None,*,shared=None,event_info=None,validate_only=False,legacy_bytes=None,player_only=False,filter_coefficients=None):
    _validate_volume_mode(settings)
    budget=rom_budget(settings)
    from .trace_codec import FORMAT as TRACE_FORMAT, TRANSFORM_FORMAT, EXTENDED_FORMAT, HALF_STRIDE_FORMAT, TRACE_FORMATS
    from .flex_trace import FORMAT as FLEX_FORMAT
    if settings.output_dither and settings.mixer_rate!=15734:
        raise ValueError('TIA output dithering requires the full scanline-rate mixer.')
    prepared,stream,events,frames,opts,changes,_=plan
    progress_report(progress,None,'Building cartridge player and graphics')
    offset=(EVENTS+len(stream)+3)&~3
    rom=bytearray(budget); driver=(demo.ROOT/'cdfjplus-driver.bin').read_bytes()
    if hashlib.sha256(driver).hexdigest()!=demo.DRIVER_HASH: raise ValueError('CDFJ+ driver hash mismatch.')
    rom[:2048]=driver
    header=struct.unpack_from('<I',stream,4)[0]; pitch_count=header&0x3fffffff
    switches=led_filter.schedule(timeline,settings,frames)
    led=any(switches.values())
    stop_reached=timeline.stopped and (not settings.end or settings.end>=timeline.duration)
    playback_loop=settings.loop and not stop_reached
    codec_info=None
    if event_info is not None or header&0x40000000:
        from .event_codec import information
        from .event_player import ChannelPlayer
        codec_info=event_info if event_info is not None else information(stream,EVENTS)
        player=ChannelPlayer(frames,event_info=codec_info,led=led,mixer_rate=settings.mixer_rate,loop=playback_loop)
        if event_info is not None and event_info['history_bytes']==1024:
            from .event_codec import RAM as EVENT_RAM
            player.palette_ram=EVENT_RAM+event_info['ram_bytes']
    else:
        player=Player(frames,1 if pitch_count<=256 else 2,bool(header&0x80000000),pitch_count,
                      led=led,mixer_rate=settings.mixer_rate,loop=playback_loop)
    if filter_coefficients is not None:
        player.filter_coefficients=filter_coefficients
    player.normalization = None
    if settings.normalize_mod and validate_only:
        # Count the maximum size of the scaling instructions and literal pool.
        player.normalization = dict(multiplier=12345, bias=654321, shift=12)
    elif settings.normalize_mod:
        from .normalization import parameters
        # Use the fitted instruments, actual note schedule and filter for this cartridge.
        view = Result(b'', prepared, events, frames, dict(settings=asdict(settings),
            samples_per_frame=samples_per_frame(settings), led_filter=led,
            filter_events=list(switches.items()), led_filter_coefficients=player.filter_coefficients), opts)
        player.normalization = parameters(view)
    configure_sample_decoder(player,prepared,shared)
    player.omit_event_header=event_info is not None
    from .section_trace import LENGTHS, SectionBook
    from .low_scenes import FINE
    fine=(settings.visualization or {}).get('mode')
    if fine not in FINE or settings.cartridge_target!='harmony':fine=None
    if settings.mixer_rate==15734 or fine:
        from . import mixer_fast as fast
        from .kernel_fast import kernel
        player.meta=fast.STATE+128
        if fine:
            from .encore_arm.kernel import riot_driver
            rom[:2048]=riot_driver(driver)
            from .fine_scope import kind
            player.fine_raster=kind(fine)
        player.scope_gain=settings.scope_gain
        if settings.visualization and settings.visualization.get('mode')=='dashboard':
            from .visual_recipe import Recipe, dashboard_geometry, dashboard_issue
            recipe=Recipe.read(settings.visualization)
            if issue:=dashboard_issue(recipe):
                raise ValueError(issue)
            player.studio_bands, player.studio_spectrum_row=dashboard_geometry(recipe)
        arm=fast.mixer(player,settings.visual_fps,settings.spectrum,settings.channel_scopes,
                       settings.master_scope,settings.display_mode,settings.diagnostic_grid,settings.scope_window_ms,
                       output_dither=settings.output_dither,**({'dual_volume':True} if settings.dual_volume else {}))
        if settings.display_mode=='full':
            kernel=kernel()
        elif settings.display_mode in ('wide-scopes','solid-scopes','player-scopes','scope96'):
            if settings.display_mode=='scope96':
                from .kernel_scope96 import kernel
            elif settings.display_mode=='player-scopes':
                from .kernel_players import kernel
            elif settings.display_mode=='solid-scopes':
                from .kernel_solid import kernel
            else:
                from .kernel_wide import kernel
            if settings.dual_volume:
                kernel=kernel(dual=True)
            elif settings.display_mode=='player-scopes':
                kernel=kernel(show_channels=settings.channel_scopes)
            else:
                kernel=kernel()
        else:
            from .kernel_audio import kernel
            kernel=kernel(settings.display_mode in ('simple','stacked'))
    else:
        arm=demo.mixer(player,settings.channel_scopes,settings.master_scope); kernel=demo.kernel()
    from .low_scenes import SCENES
    scene=(settings.visualization or {}).get('mode')
    raster_scene=scene in SCENES and settings.cartridge_target=='harmony'
    if raster_scene:
        from .low_kernel import kernel as scene_kernel
        rate_name={15734:'1x',7867:'0.5x'}.get(settings.mixer_rate)
        if SCENES[scene]!=('harmony',rate_name):
            raise ValueError('Scene and original Harmony playback rate disagree.')
        kernel=scene_kernel(scene,settings.theme)
        if fine:
            from .review_playfield import original_meters
            meter=original_meters(fine)
            runtime=(Path(__file__).parent/'encore_arm/firmware'/('meter-original.bin' if meter else 'fine-original.bin')).read_bytes()
            if len(kernel)>0x300 or len(runtime)>0x8f4:raise ValueError('Sprite raster exceeds its flash window.')
            if meter:
                if len(kernel)>0x2c0:raise ValueError('Playfield kernel overlaps the meter palette.')
                from .themes import THEMES
                inks=THEMES[settings.theme]
                rom[0xec0:0xee0]=bytes((inks[i%len(inks)]&240)|max(4,inks[i%len(inks)]&14) for i in range(32))
            rom[0xf00:0xf00+len(runtime)]=runtime
        elif settings.mixer_rate==7867:
            from .low_scenes import lighting
            rom[0x900:0xc00]=lighting(scene,settings.theme)
        first_asset=0x900 if rate_name=='0.5x' and not fine else 0xc00
        end_asset=0xf00+len(runtime) if fine else 0xc00+len(kernel)
        if shared and any(addr<end_asset and addr+len(blob)>first_asset for addr,blob in shared.blobs):
            raise ValueError('Instrument data overlaps the reserved raster artwork.')
    if len(arm)>(0x980 if settings.display_mode=='scope96' else 0x900 if settings.display_mode=='player-scopes' else 0x860 if settings.display_mode=='solid-scopes' else 0x800):
        hint=' Try Single scope + colors or Audio only.' if player.trace or player.flex_trace else ''
        raise ValueError('ARM code overlaps graphics tables.'+hint)
    if player_only:
        return bytes(arm),bool(getattr(player,'section_cache_enabled',False))
    rom[0xc00:0xc00+len(kernel)]=kernel
    rom[demo.ARM_ORIGIN:demo.ARM_ORIGIN+len(arm)]=arm
    rom[0x17f4:0x1800]=demo.words([0x40001fdc,0x1801,0xf400f400])
    colors=palette(settings.theme,settings.cycle,settings.brightness)
    if settings.mixer_rate==15734:
        colors=bytes(colors[page*256+(192-row)%256] for page in range(4) for row in range(256))
    if not raster_scene:
        rom[demo.COLORS:demo.COLORS+1024]=colors
    if settings.diagnostic_grid:
        if settings.mixer_rate!=15734:
            raise ValueError('Diagnostic grid requires the full scanline-rate simple kernel.')
        # A constant white display makes displacement independent of color cycling.
        rom[demo.COLORS:demo.COLORS+1024]=bytes([0x0e])*1024
        grid=fast.diagnostic_grid()
        rom[fast.DIAGNOSTIC_GRID_ROM:fast.DIAGNOSTIC_GRID_ROM+len(grid)]=grid
    stacked = settings.display_mode == 'stacked'
    wide = settings.display_mode in ('wide-scopes','solid-scopes','player-scopes','scope96')
    interlace = settings.display_mode == 'scope96'
    players = settings.display_mode == 'player-scopes'
    solid = settings.display_mode in ('solid-scopes','player-scopes','scope96')
    masks=(fast.scope_masks(settings.scope_gain,settings.channel_scopes,settings.master_scope,
                            settings.display_mode in ('simple','stacked','wide-scopes','solid-scopes','player-scopes','scope96'),
                            stacked=stacked,wide=wide,solid=solid,players=players,interlace=interlace)
           if settings.mixer_rate==15734 else demo.scope_masks(settings.scope_gain,settings.channel_scopes,settings.master_scope))
    masks_address=fast.PLAYER_MASKS if players else fast.SOLID_MASKS if solid else 0x2000
    if hasattr(player,'studio_bands'):
        adjusted=bytearray(masks)
        for index in range(0,len(adjusted),8):
            voice=adjusted[index+3]
            if voice in player.studio_bands:
                center,radius=player.studio_bands[voice]
                adjusted[index+4]=center-32
                adjusted[index+6]=radius
            else:
                adjusted[index+2]=0
        masks=adjusted
    rom[masks_address:masks_address+len(masks)]=masks
    if stacked or wide:
        if settings.visualization:
            from .visual_assets import title_bitmap
            title = title_bitmap(settings.visualization, compact=not wide, wide=wide)
        else:
            title = fast.wide_title_bitmap() if wide else demo.title_bitmap(compact=True)
        title_address = fast.wide_title_address if wide else fast.stacked_title_address
        start = (title_address(settings.channel_scopes, settings.master_scope, solid=solid, players=players, interlace=interlace)
                 if wide else title_address(settings.channel_scopes, settings.master_scope))
        rom[start:start+len(title)] = title
    elif shared is None or shared.keep_title or hasattr(player,'studio_bands'):
        if settings.visualization and settings.display_mode!='none':
            from .visual_assets import title_bitmap
            title = title_bitmap(settings.visualization)
        else:
            title = demo.title_bitmap()
        rom[0x2400:0x2400+len(title)]=title
    if settings.scope_window_ms:
        from . import scope_window
        data=scope_window.tables(settings.scope_window_ms)
        rom[scope_window.TABLE:scope_window.TABLE+len(data)]=data
    if settings.mixer_rate==15734:
        for address,data in fast.tables(settings.spectrum and settings.display_mode=='full'): rom[address:address+len(data)]=data
    rom[EVENTS:EVENTS+len(stream)]=stream
    if shared is None:
        payloads,sample_padding,offset=payload_layout(prepared,offset)
        sample_bytes=sum(len(p) for p in payloads)
        for payload,address in payloads.items(): rom[address:address+len(payload)]=payload
        pointers=[(payloads[p.packed],p.bits) for p in prepared]
    else:
        pointers=shared.pointers
        sample_bytes=sum(len(data) for _,data in shared.blobs)
        sample_padding=shared.end-offset-sample_bytes+shared.reclaimed
        offset=shared.end
        for address,data in shared.blobs:
            rom[address:address+len(data)]=data
    for i,(p,(pointer,format_word)) in enumerate(zip(prepared,pointers,strict=True)):
        progress_report(progress,i/len(prepared),'Writing samples into ROM')
        struct.pack_into('<IIII',rom,TABLE+16*i,pointer,len(p.pcm)<<16,p.loop_start<<16,format_word)
    if len(rom)!=budget or offset>budget:
        raise ValueError(f'Tracker sample and instruction data exceed the {budget//1024} KiB budget.')
    if validate_only:
        return
    quality=[]; sample_stats=[]
    for i,(source,p,opt,stored_bytes) in enumerate(zip(mod.samples,prepared[1:],opts,sample_storage(prepared,shared)[1:]),1):
        if not len(source.pcm): continue
        source_rms=float(np.sqrt(np.mean(source.pcm.astype(float)**2)))
        stored_rms=float(np.sqrt(np.mean(p.pcm.astype(float)**2)))
        from .native_codec import name as codec_name,quality as native_quality
        item=dict(sample=i,source_points=len(source.pcm),stored_points=len(p.pcm),
                                 divide=opt.divide,stored_divide=p.divide,source_rms=source_rms,stored_rms=stored_rms,
                                 codec={TRACE_FORMAT:'global-trace192', TRANSFORM_FORMAT:'global-trace192-transforms',
                                        EXTENDED_FORMAT:'global-trace192-extended',
                                        HALF_STRIDE_FORMAT:'global-trace192-half-stride',
                                        FLEX_FORMAT:'flexible-trace'}.get(
                                     p.bits, codec_name(p.bits)),
                                 stored_bytes=stored_bytes)
        if p.trace_book is not None:
            g=p.trace_book.geometry
            item['trace']=dict(pool_bytes=g.pool_size, points_per_pattern=g.points,
                               selector_bytes=g.width, descriptor_bytes=g.descriptor_size,
                               start_positions=1<<g.start_bits, skips_per_join=g.skip_count)
            if isinstance(p.trace_book,SectionBook):
                item['trace']['section_points']=768 if not p.trace_book.fixed_points else None
                item['trace']['points_per_pattern']=p.trace_book.fixed_points or None
                item['trace']['section_pattern_lengths']=list(LENGTHS)
                if not p.trace_book.fixed_points:
                    item['codec']='section-trace'
                    count=struct.unpack_from('<H',p.packed,2)[0]
                    directory=struct.unpack_from(f'<{count}H',p.packed,4)
                    names=(*map(str,LENGTHS),'pcm4','pcm8')
                    item['trace']['section_modes']=dict(Counter(names[entry>>13] for entry in directory))
                item['trace']['section_pcm_bits']=[4,8]
        if opt.codec=='native' and not opt.mute and i in {v.sample for _,vs in timeline.ticks for v in vs}:
            reference=prepare(source,replace(opt,codec='pcm'),settings.filter)
            item['native_quality']=native_quality(reference.pcm,p.pcm)
            item['quality_target_db']=opt.quality_db
        sample_stats.append(item)
        if not opt.mute and source_rms and stored_rms<source_rms*.15:
            quality.append(f'Sample {i} ({source.name}): prepared signal is '+('silent.' if stored_rms==0 else 'strongly attenuated; audition it or reduce downsampling.'))
    report=dict(normalization=player.normalization,title=mod.title,source_sha256=hashlib.sha256(mod.path.read_bytes()).hexdigest(),
                rom_sha256=hashlib.sha256(rom).hexdigest(),rom_bytes=budget,used_bytes=offset,
                free_bytes=budget-offset,event_bytes=len(stream),sample_bytes=sample_bytes,
                alignment_bytes=(-len(stream))%4+sample_padding,
                arm_bytes=len(arm),kernel_bytes=len(kernel),duration=frames/FPS,
                output_rate=sample_rate(settings),samples_per_frame=samples_per_frame(settings),frames=frames,theme=settings.theme,
                audio_volume_registers=['AUDV0','AUDV1'] if settings.dual_volume else ['AUDV0'],
                audio_output_levels=31 if settings.dual_volume else 16,
                audio_output_model='nominal TIA register sum',
                section_decode_cache=bool(getattr(player,'section_cache_enabled',False)),
                audio_address=fast.AUDIO if settings.mixer_rate==15734 else demo.AUDIO,
                state_address=fast.STATE if settings.mixer_rate==15734 else demo.STATE,
                display_rows=(0 if settings.display_mode=='none' else 192) if settings.mixer_rate==15734 else 160,
                visual_fps=(0 if settings.display_mode=='none' else FPS/6 if interlace else FPS/15 if players else FPS/4 if stacked or wide else FPS/(60//(min(settings.visual_fps,30) if settings.spectrum and settings.display_mode=='full' else settings.visual_fps))) if settings.mixer_rate==15734 else FPS,
                spectrum=bool(settings.spectrum and settings.mixer_rate==15734 and settings.display_mode=='full'),
                channel_scopes=bool(settings.channel_scopes and (settings.mixer_rate!=15734 or settings.display_mode!='none')),
                master_scope=bool(settings.master_scope and (settings.mixer_rate!=15734 or settings.display_mode!='none')),
                display_mode=settings.display_mode if settings.mixer_rate==15734 else 'full',
                playback_loop=playback_loop,stopped_by_f00=stop_reached,
                led_filter=led,filter_events=list(switches.items()),led_filter_coefficients=player.filter_coefficients,
                led_filter_model='3275 Hz two-pole Q12 Butterworth approximation' if led else None,
                event_format=codec_info['format'] if codec_info else ('voice-dictionary-v2' if header&0x80000000 else 'field-delta-pitch-table-v1'),
                event_codec_info=codec_info,
                scope_gain=settings.scope_gain,
                sample_analysis=sample_stats,auto_fit_changes=changes,warnings=timeline.warnings+quality+(['Excerpt begins with retriggered samples.'] if settings.start else []),
                hardware_status=('2026-11-14 correction: reference matching shows near-nominal playback in HarmModTest2.avi and harmmodtest4.avi, including Stress; the previous one-third-speed Stress claim was a repeat-period analysis error. Static-grid and single-scope test borders remain fixed in measured capture windows. Original full-display hardware problems remain unresolved. This export is not individually hardware-validated.'),
                settings=asdict(settings),samples=[asdict(x) for x in opts])
    if settings.cartridge_target=='tracker':
        from .tracker import mark_tracker
        mark_tracker(report,settings)
    if settings.dual_volume and player.section_trace and not report['section_decode_cache']:
        report['warnings'].append('The dual-volume player uses uncached section decoding to fit the ARM code area. Check timing for this ROM.')
    if shared is not None:
        report['shared_vq']=dict(dictionary_count=len(shared.books),dictionary_bytes=sum(map(len,shared.books)),
                                 dictionary_addresses=list(shared.books.values()),
                                 reclaimed_bytes=shared.reclaimed)
        if shared.flex_descriptors:
            report['flex_trace']=dict(pools=[dict(address=address,bytes=len(pool))
                                            for pool,address in shared.flex_pools.items()],
                                      descriptor_bytes=sum(book.geometry.descriptor_size
                                                           for book in shared.flex_descriptors))
        if hasattr(player,'palette_ram'):
            report['shared_vq']['palette_ram_address']=player.palette_ram
    if legacy_bytes is None:
        legacy,_,_=compile_events(timeline,prepared,replace(settings,event_codec='legacy'),progress=progress)
        legacy_bytes=len(legacy)
    report['legacy_event_bytes']=legacy_bytes
    report['event_bytes_saved']=legacy_bytes-len(stream)
    if raster_scene:
        from .low_scenes import description
        report.update(visualizer=description(scene,settings.theme),display_rows=192,display_mode=scene,visual_fps=FPS)
    elif settings.mixer_rate==15734:
        if settings.display_mode=='full':
            from .kernel_fast import callback_limits
            limits=callback_limits()
        elif interlace:
            from .kernel_scope96 import callback_limits
            limits=callback_limits(dual=True) if settings.dual_volume else callback_limits()
            report.update(player_scope_points=96,player_scope_amplitude_rows=73,
                          player_scope_layout='single mixed scope below title',
                          scope_renderer='two alternating 48-pixel sprite fields',
                          scope_field_refresh_hz=FPS/2,audio_buffer_bytes=512,
                          audio_register_writes_per_line=2 if settings.dual_volume else 1,
                          audio_ring_samples=128 if settings.dual_volume else 256,
                          audio_address=fast.SOLID_AUDIO,
                          scope_capture_stride_samples=2,
                          visual_refresh_policy='10 Hz target; swap after drawing completes')
        elif players:
            from .kernel_players import callback_limits
            limits=callback_limits()
            report['player_scope_points']=20
            report['player_scope_amplitude_rows']=21
            report['player_scope_layout']='2x2'
            report['scope_renderer']='two multiplexed players with ball divider' 
            report['audio_buffer_bytes']=512
            report['scope_capture_stride_samples']=2
            report['visual_refresh_policy']='4 Hz target; swap after drawing completes'
        elif solid:
            from .kernel_solid import callback_limits
            limits=callback_limits()
            report['active_picture_rows']=102
            report['solid_scope_scanlines']=84
            report['audio_buffer_bytes']=512
            report['scope_vertical_resolution']='one raster line per scope row'
            report['visual_refresh_policy']='15 Hz target; swap after drawing completes'
        elif wide:
            from .kernel_wide import PAIR_START, PAIR_END, ROWS, callback_limits
            limits=callback_limits()
            report['active_picture_rows']=ROWS
            report['callback_budget_by_work_cpu_cycles'] = {
                'first_sample_pair': limits[PAIR_START],
                'remaining_sample_pairs': min(limits[PAIR_START+2:PAIR_END:2]),
                'end_of_frame_events': limits[-1],
            }
        else:
            from .kernel_audio import callback_limits
            limits=callback_limits(settings.display_mode in ('simple','stacked'), stacked=stacked)
            if stacked:
                report['callback_budget_by_work_cpu_cycles'] = {
                    'scope_drawing_in_vblank': min(limits[fast.STACKED_FIRST_DRAW:fast.STACKED_POINTER_RESET]),
                    'display_pointer_reset_in_vblank': limits[fast.STACKED_POINTER_RESET],
                    'visible_lines': min(limits[40:232]),
                    'end_of_frame_events': limits[-1],
                }
        minimum = min(limit for limit in limits if limit)
        report['minimum_callback_budget_cpu_cycles']=minimum
        report['minimum_callback_budget_us']=minimum/(3579545/3/1e6)
        report['callback_budget_scope']='Maximum modeled total extra CALLFN stall; includes driver, ARM work and memory waits. Hardware compliance unverified.'
    progress_report(progress,1,'ROM built')
    return Result(bytes(rom),prepared,events,frames,report,opts)

def render_result(result,progress=None,raw_mix=False):
    """Independent integer mixer; mirrors the exported sample/event semantics."""
    phase=[0]*4; states=[(0,0,0)]*4; events=dict(result.events)
    count=result.report.get('samples_per_frame',131)
    # Double-rate cartridges retain the master's Q16 pitch words. One extra
    # fractional bit advances the voice half as far on each of the 524 writes.
    phase_bits = result.report.get('phase_bits',17 if result.report.get('tracker_layout') == 'original-harmony-dual-2x-v1' else 16)
    out=np.empty(result.frames*count,dtype=np.int32 if raw_mix else np.int16); clipped=0
    switches=dict(result.report.get('filter_events',[])); enabled=False
    settings=result.report.get('settings',{})
    filter_state=[0,0]; filter_coefficients=led_filter.playback_coefficients(result.report)
    dither=settings.get('output_dither',False)
    dac=volume_dac(settings.get('dual_volume',False))
    carry=dac.initial_carry
    for f in range(result.frames):
        if f%32==0:
            progress_report(progress,f/max(1,result.frames),f'Rendering Atari audio preview: {f:,}/{result.frames:,} frames')
        enabled=switches.get(f,enabled)
        for c,(sid,gain,trig,step,offset) in events.get(f,{}).items():
            states[c]=(sid,gain,step)
            if trig: phase[c]=(offset << phase_bits) >> 16
        mixed=np.zeros(count,dtype=np.int64)
        for c,(sid,gain,step) in enumerate(states):
            sm=result.prepared[sid]; n=len(sm.pcm); loop=sm.loop_start
            positions=phase[c]+np.arange(count,dtype=np.int64)*step
            end=n<<phase_bits
            if loop<n:
                loop_phase=loop<<phase_bits
                positions=np.where(positions>=end,(positions-loop_phase)%(end-loop_phase)+loop_phase,positions)
                idx=positions>>phase_bits; phase[c]=int(positions[-1])+step
                mixed+=sm.pcm[idx]*gain
            else:
                valid=positions<end; idx=np.minimum(positions>>phase_bits,n-1)
                mixed+=sm.pcm[idx]*gain*valid; phase[c]=min(int(positions[-1])+step,end)
        if result.report.get('led_filter',False):
            for index,value in enumerate(mixed):
                filtered=led_filter.step(value,filter_state,filter_coefficients)
                if enabled: mixed[index]=filtered
        if not raw_mix and result.report.get("normalization"):
            from .normalization import apply
            mixed=apply(mixed,result.report["normalization"])
        levels,carry,clip_count=dac.quantize(mixed,dither,carry)
        clipped+=clip_count
        out[f*count:(f+1)*count]=mixed if raw_mix else levels*dac.preview_step
    result.report['clipped_output_percent']=100*clipped/max(1,len(out))
    progress_report(progress,1,'Atari audio preview rendered')
    return out

def write_wav(path,pcm,rate=round(sample_rate())):
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,rate,0,'NONE','not compressed')); f.writeframes(np.asarray(pcm,dtype='<i2').tobytes())

def save_result(result,path):
    if result.report['settings'].get('cartridge_target','harmony')!='harmony':
        raise ValueError('Standalone cartridge export requires an Original Harmony build.')
    path=Path(path); path.write_bytes(result.rom)
    path.with_suffix('.json').write_text(json.dumps(result.report,indent=2),encoding='utf8')
