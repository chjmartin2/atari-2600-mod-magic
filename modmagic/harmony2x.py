"""Run an original 32 KiB tracker's packed score and instruments at two samples per line."""
from dataclasses import replace
import hashlib
import struct

from build_demo import Thumb
from . import led_filter
from .arm_player import EVENTS, TABLE, Ops, Player
from .audio import FPS
from .convert import configure_sample_decoder
from .event_player import ChannelPlayer
from .mixer_fast import STATE
from .section_trace import CompactSectionBook, compact_section_packets
from .shared_vq import BudgetError, layout


SAMPLES_PER_FRAME = 524
ROM_BYTES = 32768
LAYOUT = 'original-harmony-dual-2x-v1'
CACHE = 0x40001a00


class Harmony2xCapacityError(BudgetError):
    """The tracker cannot fit the current score and instruments in 32 KiB."""

    def __init__(self, message, missing_bytes=None):
        super().__init__(message)
        self.missing_bytes = missing_bytes


def _music(master, stream, shared, checkpoint, vq_zero_tail=False, compact_pages=False):
    """Emit two position-independent Thumb entry points for the transport."""
    info = master.report
    metadata = info.get('event_codec_info')
    if metadata is None:
        from . import event_codec
        if stream[:4]==struct.pack('<I',event_codec.MAGIC):
            metadata = event_codec.information(stream,EVENTS)
    loop = info.get('playback_loop',info['settings'].get('loop',True) and not info.get('stopped_by_f00'))
    kwargs = dict(led=bool(info.get('led_filter')), loop=loop)
    if metadata:
        player = ChannelPlayer(master.frames, event_info=metadata, **kwargs)
        player.omit_event_header = True
    else:
        tag = struct.unpack_from('<I', stream, 4)[0]
        pitches = tag & 0x3fffffff
        player = Player(master.frames, 1 if pitches <= 256 else 2, bool(tag & 0x80000000), pitches, **kwargs)
    configure_sample_decoder(player, master.prepared, shared)
    player.vq_zero_tail = vq_zero_tail
    player.compact_section_pages = compact_pages
    player.meta = STATE + 128
    player.filter_coefficients = led_filter.coefficients_at_hz(FPS * SAMPLES_PER_FRAME)
    dither = bool(info['settings'].get('output_dither'))
    t = Thumb()
    o = Ops(t)

    # music_open(): the reset mailbox precedes the first timed scanline.
    t.label('music_open')
    t.emit(0xb5f8)  # PUSH {r3-r7,lr}; keep the EABI stack aligned.
    t.literal(5, STATE)
    o.mov(0, 0)
    o.mov(1, 48)
    t.emit(0x462a)  # MOV r2,r5
    t.label('clear_music')
    o.st(0,2); o.add(2,4); o.sub(1,1); t.branch('clear_music',1)
    if player.section_trace:
        t.literal(2, CACHE)
        for _ in range(4):
            o.st(0,2); o.add(2,32)
    player.initialize(t)
    if dither:
        t.literal(1,256); o.st(1,5,2)
    o.mov(0,1); t.emit(0xbdf8)
    t.flush_pool()

    # music_block(uint8_t *dst, unsigned count). Stack slots survive both
    # voice/score decoding and cooperative suspension by the cartridge.
    t.label('music_block')
    t.emit(0xb5f8); t.emit(0xb403)
    o.cmp(1,0); t.branch('block_active',1); t.branch('block_done')
    t.label('block_active')
    t.literal(5,STATE); o.ld(0,5)
    o.cmp(0,0); t.branch('have_frame',1)
    t.call('music_events')
    t.literal(5,STATE); t.literal(2,STATE+16+192); o.mov(0,0); t.emit(0x43c0)
    for word in (0,4,8,12): o.st(0,2,word)
    t.literal(0,SAMPLES_PER_FRAME)
    t.label('have_frame')
    o.shl(1,0,31); o.shr(1,1,31); o.st(1,5,1)
    o.sub(0,1); o.st(0,5)
    # CACHE contains four 32-byte per-voice entries; the old emitter
    # indexes them with a reverse 4..1 counter.
    player.voices(t,half_phase=STATE+4,section_cache=CACHE-32 if player.section_trace else False,
                  checkpoint='check_time')
    t.literal(5,STATE)
    from .normalization import emit
    emit(t, info.get("normalization"))
    if dither:
        o.ld(2,5,2); o.plus(2,2,6); t.shift(0x1000,0,2,9)
        o.shl(2,2,23); o.shr(2,2,23); o.st(2,5,2)
    else:
        t.shift(0x1000,0,6,9)
    o.add(0,16); o.cmp(0,0); t.branch('nonnegative',10); o.mov(0,0)
    t.label('nonnegative'); o.cmp(0,31); t.branch('output',11); o.mov(0,30)
    t.label('output')
    t.emit(0x9900); t.mem(0x7000,0,1); o.add(1,1); t.emit(0x9100)
    t.emit(0x9901); o.sub(1,1); t.emit(0x9101)
    t.branch('block_done',0); t.branch('block_active')
    t.label('block_done'); t.emit(0xb002); t.emit(0xbdf8)
    t.flush_pool()

    t.label('music_events'); t.emit(0xb508)  # PUSH {r3,lr}
    player.sequence(t,checkpoint='check_time')
    t.emit(0xbd08)
    t.label('check_time'); t.literal(3,checkpoint); t.emit(0x4718)  # BX r3
    return t.build(), 2*t.labels['music_open'], 2*t.labels['music_block']


def _without(ranges, start, end):
    """Subtract an occupied half-open interval from ordered flash ranges."""
    spans = []
    for lo,hi in ranges:
        if end<=lo or hi<=start:
            spans.append((lo,hi))
            continue
        if lo<start: spans.append((lo,start))
        if end<hi: spans.append((end,hi))
    return spans


def convert_master(master):
    """Pack a full-rate Original Harmony master in one standalone 32 KiB ROM."""
    from .original_2x_transport import transport_image
    info = master.report
    if (len(master.rom)!=ROM_BYTES or info.get('samples_per_frame')!=262 or len(master.prepared)!=32
            or info.get('settings',{}).get('cartridge_target','harmony') != 'harmony'
            or hashlib.sha256(master.rom).hexdigest()!=info.get('rom_sha256')):
        raise ValueError('Choose a verified original 32 KiB Harmony master at one sample per scanline.')
    settings = dict(info['settings'], display_mode='scope96', dual_volume=True, master_scope=True,
                    channel_scopes=False, spectrum=False)
    if settings.get('normalize_mod'):
        from .openmpt_output import at_playback_rate
        view = at_playback_rate(replace(master, report=dict(info, settings=settings)), SAMPLES_PER_FRAME)
        info = dict(info, normalization=view.report['normalization'])
        master = replace(master, report=info)
    elif info.get('normalization'):
        info = dict(info, normalization=None)
        master = replace(master, report=info)
    transport = transport_image(settings)
    if not 8<=info.get('event_bytes',0)<=ROM_BYTES-EVENTS:
        raise ValueError('Invalid original tracker score length.')
    stream = master.rom[EVENTS:EVENTS+info['event_bytes']]
    top = EVENTS+len(stream)
    if not any(a<=TABLE and top<=b for a,b in transport.free_ranges):
        raise Harmony2xCapacityError('The original score and instrument table overlap the cartridge firmware.')
    available = _without(_without(transport.free_ranges,TABLE,TABLE+32*16),EVENTS,top)
    kwargs=dict(compact_scope96=True,reclaim=True)
    def packet_variants():
        # Each representation expands to the same instruments. Prefer the
        # cheapest decoder, and attempt the compact forms only if necessary.
        for compact_pages in (False,True):
            bank = compact_section_packets(master.prepared) if compact_pages else master.prepared
            if compact_pages and not any(isinstance(p.trace_book,CompactSectionBook) for p in bank):
                continue
            yield bank,False,compact_pages,0
            trimmed = [replace(p,packed=p.packed[:256]+p.packed[256:].rstrip(b'\x00')) if p.bits==16 else p
                       for p in bank]
            saved = sum(len(p.packed)-len(q.packed) for p,q in zip(bank,trimmed))
            if saved>32:
                yield trimmed,True,compact_pages,saved

    best_excess = None
    seed = layout(master.prepared,len(stream),allow_overflow=True,free_ranges=available,**kwargs)
    for prepared,zero_tail,compact_pages,saved in packet_variants():
        music,open_offset,block_offset = _music(master,stream,seed,transport.checkpoint_address,zero_tail,compact_pages)
        for lo,hi in sorted(available,key=lambda x:x[1]-x[0]):
            start = (lo+3)&~3
            if start+len(music)>hi:
                continue
            remaining = _without(available,start,start+len(music))
            shared = layout(prepared,len(stream),allow_overflow=True,free_ranges=remaining,**kwargs)
            excess = shared.end-ROM_BYTES
            if excess<=0:
                break
            best_excess = excess if best_excess is None else min(excess,best_excess)
        else:
            continue
        break
    else:
        reason = (f' needs {best_excess:,} fewer packed bytes' if best_excess is not None
                  else ' has no contiguous space for the tracker decoder')
        raise Harmony2xCapacityError('This 2× Original Harmony layout'+reason+' to fit 32 KiB.',best_excess)
    transport.install_music(start,music,open_offset,block_offset)
    rom = transport.rom
    rom[EVENTS:top] = stream
    for address,data in shared.blobs:
        rom[address:address+len(data)] = data
    for sid,(pkt,(base,fmt)) in enumerate(zip(prepared,shared.pointers,strict=True)):
        if pkt.bits==16 and zero_tail:
            fmt |= (len(pkt.packed)-256)<<16
        struct.pack_into('<4I',rom,TABLE+16*sid,base,len(pkt.pcm)<<16,pkt.loop_start<<16,fmt)
    if len(rom)!=ROM_BYTES:
        raise ValueError('Original Harmony cartridge exceeds 32 KiB.')
    free_bytes = sum(b-a for a,b in remaining) - sum(len(data) for _,data in shared.blobs)
    # Retain tracker playback metadata used for reopening and independent
    # audio rendering. Prior-generation quality/timing scores describe the
    # 1x audio and cannot serve as measurements of this binary.
    keys = ('normalization','title','source_sha256','frames','duration','event_bytes','event_format','event_codec_info',
            'event_approximation','joint_event_schedule','playback_loop','stopped_by_f00','auto_fit_changes',
            'led_filter','filter_events','sample_analysis','samples','interpolation_factors','warnings')
    report = {k:info[k] for k in keys if k in info}
    report.setdefault('playback_loop',settings.get('loop',True) and not info.get('stopped_by_f00'))
    if zero_tail:
        report['sample_analysis'] = [dict(row,vq_stored_codes=len(prepared[row['sample']].packed)-256)
                                     if prepared[row['sample']].bits==16 else row for row in info['sample_analysis']]
        report['implicit_zero_vq_bytes'] = saved
    if compact_pages:
        report['compact_section_pages'] = True
        report['sample_analysis'] = [dict(row,compact_section_pages=True)
            if isinstance(prepared[row['sample']].trace_book,CompactSectionBook) else row
            for row in report['sample_analysis']]
    report.update(rom_sha256=hashlib.sha256(rom).hexdigest(),rom_bytes=ROM_BYTES,
                  used_bytes=ROM_BYTES-free_bytes,free_bytes=free_bytes,
                  sample_bytes=sum(len(data) for _,data in shared.blobs),
                  tracker_layout=LAYOUT,original_harmony_rate='2x',master_rom_sha256=info['rom_sha256'],
                  settings=settings,output_rate=SAMPLES_PER_FRAME*FPS,samples_per_frame=SAMPLES_PER_FRAME,
                  audio_volume_registers=['AUDV0','AUDV1'],audio_output_levels=31,
                  audio_register_writes_per_line=4,display_mode='scope96',player_scope_points=96,
                  player_scope_amplitude_rows=24,scope_field_refresh_hz=FPS/2,visual_fps=FPS/6,
                  section_decode_cache=any(getattr(p.trace_book,'fixed_points',None) is not None for p in master.prepared),
                  state_address=STATE,theme=settings.get('theme','Rainbow'),stella_type='CDF',
                  led_filter_coefficients=led_filter.coefficients_at_hz(SAMPLES_PER_FRAME*FPS))
    from .original_playfield import SCENES
    scene=(settings.get('visualization') or {}).get('mode')
    if scene in SCENES:
        report.update(display_mode='playfield',player_scope_points=20,player_scope_amplitude_rows=16,
                      visual_fps=FPS,scope_field_refresh_hz=FPS,
                      visualizer=dict(scene=scene,theme=settings.get('theme','Rainbow'),renderer='original Harmony playfield'))
        settings['display_mode']='playfield'
    return replace(master,rom=bytes(rom),report=report)
