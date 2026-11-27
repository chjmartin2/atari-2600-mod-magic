"""One-update-per-scanline mixer with amortized display and spectrum work."""
import struct
from build_demo import Thumb, POINTERS, INCREMENTS, TITLE_ROWS, scope_layout as original_scope_layout
from .visualizer import Analyzer, HEIGHTS
from . import kernel_wide, kernel_solid, kernel_players

RAM=0x40000800
BUFFER_STRIDE=0x500
AUDIO=0x40001200
STATE=0x40001300
VISUAL=0x400013c0
DITHER_CARRY_WORD=5  # in the mixer workspace at VISUAL, past the scope state
PALETTE_RAM=0x40001800
DISPLAY_ROWS=192
BAR_MASKS=0x2780
DIAGNOSTIC_GRID_ROM=0x2100  # after the single master scope's 160-byte mask table
STACKED_FPS = 15
STACKED_FIRST_DRAW = 4
STACKED_POINTER_RESET = 39
WIDE_TITLE_START = 48
SOLID_AUDIO = 0x40001c00
SOLID_MASKS = 0x2060
SOLID_CAPTURE = 0x40001e00
PLAYER_MASKS = 0x2100
PLAYER_DESCRIPTOR = VISUAL + 48


def diagnostic_grid():
    """Immutable registration marks for the simple-kernel hardware tests."""
    grid=bytearray(3*DISPLAY_ROWS)
    def pixel(x,y):
        reg,bit=(0,x+4) if x<4 else ((1,11-x) if x<12 else (2,x-12))
        grid[reg*DISPLAY_ROWS+y] |= 1<<bit
    for y in range(12,180):
        for x in (0,19): pixel(x,y)
    for y in (12,13,179):
        for x in range(20): pixel(x,y)
    for y in (48,86,124):
        for x in (0,1,2,17,18,19): pixel(x,y)
    return bytes(grid)


def scope_layout(gain=4, channel_scopes=True, master_scope=True, simple=False, *, stacked=False, wide=False, solid=False, players=False, interlace=False):
    if interlace: return []
    if players:
        return [(offset,bit,voice,center+16,shift,radius,first)
                for offset,bit,voice,center,shift,radius,first in
                scope_layout(gain,False,master_scope,wide=True,solid=True)]
    if wide:
        gain_shift = {1:0,2:1,4:2,8:3}[gain]
        entries = []
        lanes = ((1,2,7,15,14,7),(2,11,7,15,14,7),(3,22,7,15,14,7),
                 (4,31,7,15,14,7),(0,2,36,74,25,8)) if solid else (
            (1,2,7,34,7,8),(2,11,7,34,7,8),(3,22,7,34,7,8),(4,31,7,34,7,8),(0,2,36,79,13,9))
        for voice,start,width,center,radius,shift in lanes:
            if not (master_scope if voice==0 else channel_scopes):
                continue
            for column in range(start,start+width):
                half,x = divmod(column,20)
                reg,bit = (0,x+4) if x<4 else ((1,11-x) if x<12 else (2,x-12))
                entries.append(((3*half+reg)*(kernel_solid.ROWS if solid else kernel_wide.ROWS),1<<bit,voice,center,
                                shift-gain_shift,radius,column==start))
        return entries
    if not simple:
        return [(offset//160*192 + offset%160, bit, voice, center, shift, radius, first)
                for offset,bit,voice,center,shift,radius,first in original_scope_layout(gain, channel_scopes, master_scope)]
    # Five vertically separated traces, each 20 columns wide, repeated by TIA.
    shift_adjust={1:0,2:1,4:2,8:3}[gain]
    entries=[]
    lanes = ((1,44,10,8),(2,73,10,8),(0,108,16,9),(3,143,10,8),(4,172,10,8)) if stacked else (
        (1,18,12,8),(2,48,12,8),(0,86,20,9),(3,128,12,8),(4,158,12,8))
    for voice,center,radius,shift in lanes:
        if not (master_scope if voice==0 else channel_scopes): continue
        for x in range(20):
            reg,bit=(0,x+4) if x<4 else ((1,11-x) if x<12 else (2,x-12))
            entries.append((reg*192,1<<bit,voice,center,shift-shift_adjust,radius,x==0))
    return entries


def scope_masks(gain=4, channel_scopes=True, master_scope=True, simple=False, *, stacked=False, wide=False, solid=False, players=False, interlace=False):
    entries = scope_layout(gain, channel_scopes, master_scope, simple, stacked=stacked, wide=wide, solid=solid, players=players, interlace=interlace)
    return b''.join(struct.pack('<H6B', *entry) for entry in entries)


def stacked_title_address(channel_scopes, master_scope):
    return 0x2000 + len(scope_layout(4, channel_scopes, master_scope, True, stacked=True)) * 8


def wide_title_address(channel_scopes, master_scope, *, solid=False, players=False, interlace=False):
    if interlace: return 0x2180
    if players:
        return PLAYER_MASKS + len(scope_layout(4,False,master_scope,wide=True,solid=True)) * 8
    return (SOLID_MASKS if solid else 0x2000) + len(scope_layout(4, channel_scopes, master_scope, wide=True)) * 8


def wide_title_bitmap():
    from build_demo import title_bitmap
    return title_bitmap(narrow_spaces=True)[::2]


def tables(spectrum=True):
    masks=[]
    for bar in range(8):
        value=0
        for x in range((bar%4)*5,(bar%4)*5+4):
            register,bit=(0,x+4) if x<4 else ((1,11-x) if x<12 else (2,x-12))
            value |= 1 << (8*register+bit)
        masks.append(value)
    return [(0x2700,Analyzer().tables()),(BAR_MASKS,struct.pack('<8I',*masks))] if spectrum else []


def mixer(tracker, visual_fps=30, spectrum=True, channel_scopes=True, master_scope=True, display_mode='full', diagnostic_grid=False, scope_window_ms=0, *, output_dither=False, dual_volume=False):
    args=(tracker,visual_fps,spectrum,channel_scopes,master_scope,display_mode,diagnostic_grid,scope_window_ms)
    use_cache=dual_volume and display_mode=='scope96' and getattr(tracker,'section_trace',False)
    arm=_mixer(*args,output_dither=output_dither,dual_volume=dual_volume,section_cache=use_cache)
    if use_cache:
        # Scope96 graphics start at $2180, and ARM code starts at $1800.
        # Retry only this optional decoder if it crosses that physical boundary.
        if len(arm)>0x980:
            arm=_mixer(*args,output_dither=output_dither,dual_volume=True,section_cache=False)
            use_cache=False
        tracker.section_cache_enabled=use_cache
    return arm


def _mixer(tracker, visual_fps, spectrum, channel_scopes, master_scope, display_mode, diagnostic_grid, scope_window_ms, *, output_dither, dual_volume, section_cache):
    from . import scope_window
    window_samples=sum(scope_window.counts(scope_window_ms)) if scope_window_ms else 0
    palette_ram=getattr(tracker,'palette_ram',PALETTE_RAM)
    if diagnostic_grid and (display_mode!='simple' or channel_scopes):
        raise ValueError('Diagnostic grid requires simple display with channel scopes disabled.')
    if display_mode!='full': spectrum=False
    if display_mode=='none': channel_scopes=master_scope=False
    stacked=display_mode=='stacked'
    interlace=display_mode=='scope96'
    if dual_volume and not interlace:
        raise ValueError('Two-volume playback requires the 96-point scope kernel.')
    players=display_mode=='player-scopes'
    solid=display_mode in ('solid-scopes','player-scopes','scope96')
    wide=display_mode in ('wide-scopes','solid-scopes','player-scopes','scope96')
    wide_rows=kernel_solid.ROWS if solid else kernel_wide.ROWS
    wide_title_start=kernel_players.TITLE_START if players else kernel_solid.TITLE_START if solid else WIDE_TITLE_START
    blanking_draw=stacked or wide
    pointer_reset=kernel_wide.POINTER_RESET if wide else STACKED_POINTER_RESET
    simple=display_mode in ('simple','stacked','wide-scopes','solid-scopes','player-scopes','scope96')
    if blanking_draw:
        visual_fps=10 if interlace else 4 if players else STACKED_FPS
    # The flickering scope owns two six-plane 80-row fields after its header.
    scope_count=96 if interlace else (80 + (36 if master_scope else 0)) if players else len(
        scope_layout(4,channel_scopes,master_scope,simple,stacked=stacked,wide=wide,solid=solid))
    has_visuals=bool(scope_count or spectrum or solid)
    clear_steps=(30 if interlace else 42 if solid else 30) if wide else (15 if stacked else (18 if simple else 24))
    scope_end=clear_steps+scope_count
    visual_end=scope_end+(32 if spectrum else 0)
    analyzer=Analyzer()
    refresh_samples=262*(60//(min(visual_fps,30) if spectrum else visual_fps))
    t = Thumb()
    e, label, b, lit = t.emit, t.label, t.branch, t.literal
    mov = lambda r, n: t.imm(0x2000, r, n)
    cmp = lambda r, n: t.imm(0x2800, r, n)
    add = lambda r, n: t.imm(0x3000, r, n)
    sub = lambda r, n: t.imm(0x3800, r, n)
    ldr = lambda d, r, n=0: t.mem(0x6800, d, r, n)
    strw = lambda d, r, n=0: t.mem(0x6000, d, r, n)
    strb = lambda d, r: t.mem(0x7000, d, r)
    ldrb = lambda d, r, n=0: t.mem(0x7800, d, r, n)
    lsl = lambda d, r, n: t.shift(0, d, r, n)
    lsr = lambda d, r, n: t.shift(0x0800, d, r, n)
    asr = lambda d, r, n: t.shift(0x1000, d, r, n)
    plus = lambda d, a, r: t.rr(0x1800, d, a, r)
    minus = lambda d, a, r: t.rr(0x1A00, d, a, r)
    EQ, NE, HS, LO, GE, LT = 0, 1, 2, 3, 10, 11


    def display_pointers(scope=False):
        ldr(0, 5, 2)
        lit(1, BUFFER_STRIDE << 16)
        lsl(0, 0, 16)
        minus(0, 1, 0)
        if interlace and scope:
            lit(1,VISUAL); ldr(2,1,14); mov(3,240); t.alu(0x4340,2,3); lsl(2,2,17)
            plus(0,0,2); lit(2,96<<16); plus(0,0,2)
        lit(1, POINTERS)
        lit(2, INCREMENTS)
        rows = (80 if scope else 16) if interlace else wide_rows if wide else DISPLAY_ROWS
        lit(3, rows << 16)
        lit(4, 256)
        for i in range(3 if simple and not wide else 6):
            strw(0, 1, i)
            strw(4, 2, i)
            plus(0, 0, 3)

    def palette_pointer():
        ldr(0, 5, 1)
        lsr(0, 0, 4); lsl(0, 0, 30); lsr(0, 0, 22)
        lit(3, palette_ram-RAM); plus(0, 0, 3); lsl(0, 0, 16)
        if wide and not solid:
            lsl(4,4,1)
        strw(0, 1, 7); strw(4, 2, 7)

    fine=getattr(tracker,'fine_raster',None)
    paired=fine is not None and tracker.mixer_rate==15734
    save_lr=getattr(tracker,'uses_calls',False) or fine is not None
    e(0xB5F0 if save_lr else 0xB4F0)
    lit(5, STATE)
    ldr(0, 5, 3)
    cmp(0, 1)
    if tracker and (solid or tracker.led or getattr(tracker,'uses_calls',False)):
        b("initialize", NE); b("initialized"); label("initialize")
    else:
        b("initialized", EQ)
    mov(0, 1)
    strw(0, 5, 3)
    mov(0, 0)
    for offset in (0, 1, *range(4, 20)):
        strw(0, 5, offset)
    if tracker:
        tracker.initialize(t)
    if fine is not None:
        mov(0,fine);mov(3,0);sub(3,1);t.call('fine_trampoline');mov(0,0)
    lit(1, VISUAL)
    strw(0, 1)
    strw(0, 1, 1)
    strw(0, 1, 3)
    if output_dither:
        mov(2, 128)
        lsl(2, 2, 1 if dual_volume else 2)
        strw(2, 1, DITHER_CARRY_WORD)  # half a DAC step rounds the first sample
    if scope_window_ms: scope_window.emit_reset(t)
    if display_mode!='full' and not solid:
        lit(1, AUDIO); mov(2, 8); strb(2, 1)
    lit(0, BUFFER_STRIDE)
    strw(0, 5, 2)
    if display_mode!='none':
        # SRAM power-up contents are unspecified on a physical Harmony cartridge.
        # Clear both complete buffers before displaying the first front buffer.
        lit(1, RAM); mov(2, 0); mov(4, 160)
        label("clear_buffers")
        for offset in range(4): strw(2, 1, offset)
        add(1, 16); sub(4, 1); b("clear_buffers", NE)
        if diagnostic_grid:
            # Install identical immutable marks in both buffers before display.
            for buffer in range(2):
                lit(0,DIAGNOSTIC_GRID_ROM);lit(1,RAM+buffer*BUFFER_STRIDE);mov(4,144)
                label(f'grid_init_{buffer}')
                ldr(2,0);strw(2,1);add(0,4);add(1,4);sub(4,1);b(f'grid_init_{buffer}',NE)
        if not simple or blanking_draw:
            # Install the immutable header in both display buffers before video starts.
            planes = 3 if stacked else 6
            title_size = TITLE_ROWS//2 if wide else TITLE_ROWS
            row_count = wide_rows if wide else DISPLAY_ROWS
            if wide:
                title_address = wide_title_address(channel_scopes,master_scope,solid=solid,players=players)
            else:
                title_address = (stacked_title_address(channel_scopes, master_scope) if stacked else
                                 (0x2400 if tracker else TITLE_ROM))
            if interlace: row_count=title_size
            title_row = 0 if interlace else wide_title_start if wide else 0
            lit(0, RAM + title_row)
            lit(1, title_address)
            mov(4, 2 * planes)
            label("title_plane")
            mov(2, title_size//4)
            label("title_word")
            ldr(3, 1)
            strw(3, 0)
            add(0, 4)
            add(1, 4)
            sub(2, 1)
            b("title_word", NE)
            add(0, row_count-title_size)
            sub(4, 1)
            cmp(4, planes)
            b("title_next", NE)
            if blanking_draw:
                lit(0, RAM + BUFFER_STRIDE + title_row)
            else:
                add(0, 128)  # six 192-byte planes, 1280-byte buffer stride
            lit(1, title_address)
            label("title_next")
            cmp(4, 0)
            b("title_plane", NE)
        # Fast-fetch palette occupies a separate 1 KiB SRAM area.
        lit(0, palette_ram)
        lit(1, 0x1000)
        mov(4, 128)
        label("copy_palette")
        ldr(2, 1); strw(2, 0)
        ldr(2, 1, 1); strw(2, 0, 1)
        add(0, 8); add(1, 8); sub(4, 1)
        b("copy_palette", NE)
    if spectrum: analyzer.emit_init(t)
    if solid:
        # Queue metadata uses free mixer workspace after the dither word.
        # A mirrored 256-byte audio ring occupies $1C00-$1DFF, above the
        # palette and below the cartridge-driver stack.
        lit(1,VISUAL); mov(0,0); sub(0,1); strw(0,1,6)
        mov(0,2 if dual_volume else 1); strw(0,1,7)
        if dual_volume: mov(0,1)  # cursor counts bytes; fill counts samples
        strw(0,1,8); strw(0,1,10)
        mov(0,17 if players or interlace else 1); strw(0,1,9)
        mov(0,0); strw(0,1,11)
        if interlace: strw(0,1,14)
        lit(1,SOLID_AUDIO); mov(0,8); strb(0,1)
        if dual_volume: t.mem(0x7000,0,1,1)
        lit(1,POINTERS); lit(2,INCREMENTS); lit(0,(SOLID_AUDIO-RAM)<<16); strw(0,1,6)
        mov(0,1); lsl(0,0,8); strw(0,2,6)
    lit(5, STATE)
    b("new_frame")

    t.flush_pool()
    label("initialized")
    if solid:
        lit(1,VISUAL)
        ldr(0,1,11); ldr(2,1,10)
        if dual_volume: lsl(2,2,1)
        plus(0,0,2); lsl(0,0,24); lsr(0,0,24)
        strw(0,1,11); lit(2,SOLID_AUDIO-RAM); plus(0,0,2); lsl(0,0,16)
        lit(2,POINTERS); strw(0,2,6)
        ldr(0,1,6); cmp(0,pointer_reset); b("solid_no_pointers",NE)
        ldr(0,1,3); cmp(0,scope_end); b("solid_keep_front",LO)
        ldr(0,1); lit(2,refresh_samples); t.alu(0x4280,0,2); b("solid_keep_front",LO)
        mov(0,0); strw(0,1); strw(0,1,3)
        ldr(0,5,2); lit(2,BUFFER_STRIDE); t.alu(0x4040,0,2); strw(0,5,2)
        label("solid_keep_front")
        if interlace:
            ldr(0,1,14); mov(2,1); t.alu(0x4040,0,2); strw(0,1,14)
        display_pointers(); palette_pointer()
        label("solid_no_pointers")
        if interlace:
            lit(1,VISUAL); ldr(0,1,6); cmp(0,110); b("scope96_keep_pointers",NE)
            display_pointers(scope=True)
            label("scope96_keep_pointers")
        lit(5,STATE); lit(1,VISUAL)
        ldr(0,1,8); ldr(2,1,10); minus(0,0,2); strw(0,1,8)
        # Dual output may add two sample pairs; stop at 95 or 96 queued.
        cmp(0,95 if dual_volume else 96); b("solid_need_audio",LO); b("solid_visual_only")
        label("solid_need_audio")
        mov(2,2); ldr(0,5); lit(3,260); t.alu(0x4280,0,3); b("solid_quota_ready",LO)
        mov(2,1)
        label("solid_quota_ready"); strw(2,1,9)
        label("solid_mix")
        lit(5,STATE)
    if tracker:
        if section_cache:
            tracker.voices(t,section_cache=True)
        else:
            tracker.voices(t)
        b("mixed")
    label("mixed")
    lit(5, STATE)
    from .normalization import emit
    emit(t, getattr(tracker,"normalization",None))
    quant_shift=9 if dual_volume else 10
    if output_dither:
        # Feed back the discarded fraction. Keep it bounded even when the
        # integer output clips, so the next quiet sample can recover at once.
        lit(1, VISUAL)
        ldr(2, 1, DITHER_CARRY_WORD)
        plus(2, 2, 6)
        asr(0, 2, quant_shift)
        lsl(2, 2, 32-quant_shift)
        lsr(2, 2, 32-quant_shift)
        strw(2, 1, DITHER_CARRY_WORD)
    else:
        asr(0, 6, quant_shift)
    add(0, 16 if dual_volume else 8)
    cmp(0, 0)
    b("audio_low_ok", GE)
    mov(0, 0)
    label("audio_low_ok")
    cmp(0, 31 if dual_volume else 16)
    b("audio_high_ok", LT)
    mov(0, 30 if dual_volume else 15)
    label("audio_high_ok")
    lit(1, SOLID_AUDIO if solid else AUDIO)
    if solid:
        # Mirror writes so a callback-free scope band can cross the ring
        # boundary. Each callback repositions the fast-fetch read pointer.
        lit(2,VISUAL); ldr(3,2,7); plus(1,1,3)
        if dual_volume:
            # Split 0..30 into neighboring DAC codes. Register 6 retains the
            # signed pre-quantization mix for the oscilloscope.
            lsr(4,0,1); minus(0,0,4)
            strb(4,1); t.mem(0x7000,0,1,1)
            add(1,255); add(1,1)
            strb(4,1); t.mem(0x7000,0,1,1)
            add(3,2)
        else:
            strb(0,1)
            mov(3,1); lsl(3,3,8); plus(1,1,3); strb(0,1); ldr(3,2,7)
            add(3,1)
        lsl(3,3,24); lsr(3,3,24); strw(3,2,7)
        ldr(0,2,8); add(0,1); strw(0,2,8)
    elif wide:
        # Pair callbacks start on the odd separator line. The subsequent
        # two DAC reads consume the adjacent bytes in chronological order.
        ldr(2,5); sub(2,kernel_wide.PAIR_START)
        cmp(2,2*kernel_wide.ROWS); b("wide_audio_single",HS)
        lsl(2,2,31); b("wide_audio_first",EQ)
        add(1,1); strb(0,1); b("wide_audio_ready")
        label("wide_audio_first")
        strb(0,1); mov(3,1); lsl(3,3,8); b("wide_audio_stream")
        label("wide_audio_single")
        strb(0,1)
        cmp(2,2*kernel_wide.ROWS); b("wide_audio_ready",NE)
        mov(3,0)
        label("wide_audio_stream")
        lit(1,POINTERS); lit(2,INCREMENTS); lit(0,(AUDIO-RAM)<<16)
        strw(0,1,6); strw(3,2,6)
        label("wide_audio_ready")
    else:
        if paired:
            ldr(2,5);lsl(2,2,31);lsr(2,2,31);plus(1,1,2)
        strb(0, 1)
        if fine is not None:
            e(0x4601);mov(0,fine+(8 if paired else 0));e(0x462a);ldr(3,5);t.call('fine_trampoline')
    if scope_window_ms: scope_window.emit_capture(t)
    if interlace:
        lit(1,VISUAL); ldr(0,1); cmp(0,192); b("scope96_capture_done",HS)
        lsl(2,0,31); b("scope96_capture_done",NE); lsr(4,0,1)
        asr(6,6,8-{1:0,2:1,4:2,8:3}[getattr(tracker,'scope_gain',4)])
        mov(3,40); minus(6,3,6); cmp(6,4); b("scope96_capture_low",GE); mov(6,4)
        label("scope96_capture_low"); cmp(6,77); b("scope96_capture_high",LT); mov(6,76)
        label("scope96_capture_high"); lit(1,SOLID_CAPTURE); plus(1,1,4); strb(6,1)
        label("scope96_capture_done")
    elif players:
        lit(1,VISUAL); ldr(0,1); cmp(0,scope_count*2); b("player_capture_done",HS)
        lsl(2,0,31); b("player_capture_done",NE)
        lsr(4,0,1); cmp(4,80); b("player_capture_master",HS)
        mov(2,205); t.alu(0x4340,2,4); lsr(2,2,12)
        lsr(3,2,1); mov(0,23); t.alu(0x4340,3,0); add(3,11)
        add(2,1); lsl(2,2,4); plus(2,2,5); ldr(6,2,3)
        asr(6,6,7-{1:0,2:1,4:2,8:3}[getattr(tracker,'scope_gain',4)])
        mov(7,10); b("player_capture_bounds")
        label("player_capture_master")
        mov(3,90); mov(7,25)
        asr(6,6,8-{1:0,2:1,4:2,8:3}[getattr(tracker,'scope_gain',4)])
        label("player_capture_bounds")
        minus(6,3,6); minus(0,3,7); plus(2,3,7)
        t.alu(0x4280,6,0); b("player_capture_low",GE); e(0x4606)
        label("player_capture_low")
        t.alu(0x4280,6,2); b("player_capture_high",LT); e(0x4616)
        label("player_capture_high")
        lit(1,SOLID_CAPTURE); plus(1,1,4); strb(6,1)
        label("player_capture_done")
    elif solid:
        # Capture one plot entry every two generated audio samples.
        # The complete snapshot is frozen before its columns are drawn.
        lit(1,VISUAL); ldr(0,1); cmp(0,scope_count*2); b("solid_capture_done",HS)
        lsl(2,0,31); b("solid_capture_done",NE)
        lsr(0,0,1); lsl(2,0,3); lit(3,SOLID_MASKS+3); plus(2,2,3); ldrb(2,2)
        e(0x4633)  # mov r3,r6: the combined mix
        cmp(2,0); b("solid_capture_value",EQ)
        lsl(2,2,4); plus(2,2,5); ldr(3,2,3)
        label("solid_capture_value")
        lsl(0,0,2); lit(2,SOLID_CAPTURE); plus(0,0,2); strw(3,0)
        label("solid_capture_done")
    if has_visuals:
        lit(1, VISUAL)
        if solid:
            b("visual_advance")
        if not simple:
            strw(6, 1, 1)
            # Full display has uneven callback slots. Simple display uses the
            # uniform early-CALLFN kernel and needs no per-sample slot checks.
            mov(2, 0)
            ldr(3, 5)
            sub(3, 40)
            cmp(3, 192); b("budget_ready", HS)
            lsl(3, 3, 29); lsr(3, 3, 29)
            cmp(3, 0); b("budget_tight", EQ)
            cmp(3, 7); b("budget_ready", NE)
            label("budget_tight"); mov(2, 1)
            label("budget_ready"); strw(2, 1, 4)
        if spectrum:
            if getattr(tracker,'vq',False) or getattr(tracker,'native',False):
                # Capture a consecutive 64-point window across overscan/vblank.
                # This keeps capture work out of the tight nine-cycle PF slots.
                # A 30 Hz refresh still has time for all DFT terms and bar rows.
                cmp(2,0); b('analysis_slot',EQ); b('analysis_deferred')
                label('analysis_slot')
            lit(3, analyzer.ram); ldr(3, 3); cmp(3, 64)
            if getattr(tracker,'vq',False) or getattr(tracker,'native',False):
                cmp(3,0); b('capture_started',NE)
                ldr(3,5); cmp(3,232); b('capture_begin',EQ); b('analysis_deferred')
                label('capture_begin')
                mov(3,0)
                label('capture_started'); cmp(3,64)
            b("analyzer_allowed", LO)  # capture never skips an audio sample
            cmp(3, 192); b("analysis_deferred", HS)
            cmp(2, 0); b("analysis_deferred", NE)
            # Complete scope drawing before doing the more expensive DFT work.
            ldr(3, 1, 3); cmp(3, scope_end); b("analysis_deferred", LO)
            mov(2, 1); strw(2, 1, 4)  # no graphics on an analysis callback
            label("analyzer_allowed")
            analyzer.emit_step(t)
            label("analysis_deferred")
        t.flush_pool()
        if not simple:
            lit(5, STATE)
            lit(1, VISUAL)
            ldr(0, 1, 4); cmp(0, 0); b("visual_work", EQ)
            b("visual_advance")
        if solid:
            label("solid_visual_only")
            lit(5,STATE); lit(1,VISUAL)
        elif blanking_draw:
            ldr(0,5); sub(0,STACKED_FIRST_DRAW); cmp(0,pointer_reset-STACKED_FIRST_DRAW)
            b("visual_work",LO); b("visual_advance")
        label("visual_work")
        ldr(4, 1, 3)
        cmp(4, visual_end); b("visual_active", LO)
        b("solid_return" if solid else "visual_advance")
        label("visual_active")
        if not simple: ldr(6, 1, 1)
        cmp(4, clear_steps)
        b("capture_check", HS)

        # Clear 32 bytes per call: simple has 576 bytes, full preserves its title.
        ldr(0, 5, 2)
        lit(1, RAM)
        plus(1, 1, 0)
        if interlace:
            lsl(0,4,5); add(0,96)
        elif solid:
            # floor(i/7) = (37*i)>>8 for 0<=i<42.
            mov(0,37); t.alu(0x4340,0,4); lsr(0,0,8)
            lsl(2,0,3); minus(2,2,0); minus(2,4,2)
            plus(0,0,4); cmp(2,wide_title_start//16); b("solid_clear_address",LO)
            add(0,1)
            label("solid_clear_address"); lsl(0,0,4)
        elif wide:
            # Clear five 16-row blocks per 96-row plane, skipping block
            # 3 (the static title). floor(i/5) equals (13*i)>>6 here.
            mov(0,13); t.alu(0x4340,0,4); lsr(0,0,6)
            lsl(2,0,2); plus(2,2,0); minus(2,4,2)
            plus(0,0,4); cmp(2,WIDE_TITLE_START//16); b("wide_clear_address",LO)
            add(0,1)
            label("wide_clear_address")
            lsl(0,0,4)
        elif simple:
            lsl(0,4,5)
            if stacked:
                # Five clears per plane leave the first 32 title rows intact.
                add(0,TITLE_ROWS)
                cmp(4,5); b("stacked_clear_address", LO)
                add(0,TITLE_ROWS)
                cmp(4,10); b("stacked_clear_address", LO)
                add(0,TITLE_ROWS)
                label("stacked_clear_address")
        else:
            # Four 32-byte clears per plane skip the permanent title.
            lsr(0,4,2); lsl(0,0,6); lsl(2,4,5); plus(0,0,2); add(0,32)
        plus(1, 1, 0)
        if diagnostic_grid:
            lit(2,DIAGNOSTIC_GRID_ROM);plus(2,2,0)
            for i in range(8):
                ldr(0,2,i);strw(0,1,i)
        else:
            mov(0, 0)
            for i in range(8 if interlace else 4 if wide else 8):
                strw(0, 1, i)
        b("advance")

        label("capture_check")
        if scope_window_ms:
            # Finish the capture on its own callback before any trace drawing.
            # Clearing may run during capture; the completed buffer swaps only
            # at the existing visual refresh boundary.
            lit(1,VISUAL);ldr(0,1);lit(2,window_samples)
            t.alu(0x4280,0,2);b('window_ready',HS);b('visual_advance')
            label('window_ready')
            e(0x4620)  # mov r0,r4
            sub(0,clear_steps);lsl(0,0,2);lit(1,scope_window.VALUES)
            plus(1,1,0);ldr(6,1)
        cmp(4, scope_end)
        b("spectrum_row", HS)
        if interlace:
            lit(1,VISUAL); ldr(0,1); cmp(0,192); b("scope96_snapshot_ready",HS); b("solid_return")
            label("scope96_snapshot_ready")
            e(0x4620); sub(0,clear_steps); lit(1,SOLID_CAPTURE); plus(1,1,0); ldrb(6,1)
            lit(7,PLAYER_DESCRIPTOR)
            mov(1,0); cmp(0,0); b("scope96_first",NE); mov(1,1)
            label("scope96_first"); lsl(1,1,24); strw(1,7,1)
            lsr(1,0,4); mov(2,80); t.alu(0x4340,1,2); add(1,96)
            lsl(2,0,28); lsr(2,2,31); mov(3,240); t.alu(0x4340,2,3); lsl(2,2,1); plus(1,1,2)
            lsl(0,0,29); lsr(0,0,29); mov(2,128); t.alu(0x40c0,2,0)
            lsl(2,2,16); t.alu(0x4300,1,2); strw(1,7)
        elif players:
            lit(1,VISUAL); ldr(0,1); cmp(0,scope_count*2); b("player_snapshot_ready",HS)
            b("solid_return")
            label("player_snapshot_ready")
            e(0x4620); sub(0,clear_steps); lit(1,SOLID_CAPTURE); plus(1,1,0); ldrb(6,1)
            cmp(0,80); b("player_master_descriptor",HS)
            if not channel_scopes:
                b("advance")
            lit(7,PLAYER_DESCRIPTOR)
            mov(3,205); t.alu(0x4340,3,0); lsr(3,3,12)
            mov(2,20); t.alu(0x4340,2,3); minus(0,0,2)
            mov(1,0); cmp(0,0); b("player_first_column",NE); mov(1,1)
            label("player_first_column")
            lsl(1,1,24); strw(1,7,1)
            lsl(2,3,31); lsr(2,2,31); mov(1,24); t.alu(0x4340,2,1)
            plus(0,0,2); add(0,2)
            lsr(1,0,3); lsl(1,1,7)
            lsl(0,0,29); lsr(0,0,29); mov(2,128); t.alu(0x40c0,2,0)
            add(3,1); lsl(3,3,24); lsl(2,2,16); t.alu(0x4300,1,2); t.alu(0x4300,1,3); strw(1,7)
            b("player_pixel_ready")
            label("player_master_descriptor")
            sub(0,80); lsl(0,0,3); lit(7,PLAYER_MASKS); plus(7,7,0)
            label("player_pixel_ready")
        else:
            lsl(0, 4, 3)
            if simple:
                if solid:
                    lit(2,clear_steps*8); minus(0,0,2)
                else:
                    sub(0,clear_steps*8)
            else:
                sub(0, 192)
            lit(7, SOLID_MASKS if solid else (0x2000 if tracker else MASKS))
            plus(7, 7, 0)
            if solid:
                lit(1,VISUAL); ldr(0,1); cmp(0,scope_count*2); b("solid_snapshot_ready",HS)
                b("solid_return")
                label("solid_snapshot_ready")
                e(0x4620)  # mov r0,r4
                sub(0,clear_steps); lsl(0,0,2); lit(1,SOLID_CAPTURE); plus(0,0,1); ldr(6,0)
            else:
                ldrb(0, 7, 3)
                cmp(0, 0)
                b("master_value", EQ)
                lsl(0, 0, 4)
                plus(0, 0, 5)
                ldr(6, 0, 3)
                label("master_value")
            ldrb(0, 7, 5)
            t.alu(0x4100, 6, 0)  # arithmetic variable shift
            ldrb(0, 7, 4)
            minus(6, 0, 6)
            ldrb(1, 7, 6)
            minus(2, 0, 1)
            plus(3, 0, 1)
            t.alu(0x4280, 6, 2)
            b("lower_bound", GE)
            e(0x4616)  # mov r6,r2
            label("lower_bound")
            t.alu(0x4280, 6, 3)
            b("upper_bound", LT)
            e(0x461E)  # mov r6,r3
            label("upper_bound")
    
        # Keep one connected trace. The visual slew limit bounds callback work
        # and suppresses large one-column jumps in the displayed waveform only.
        lit(1, STATE + 96)
        ldrb(0, 7, 3)
        lsl(0, 0, 2)
        plus(1, 1, 0)
        ldr(2, 1)
        ldrb(0, 7, 7)
        cmp(0, 0)
        b("continue_trace", EQ)
        e(0x4632)  # mov r2,r6
        label("continue_trace")
        if not solid:
            e(0x4610)  # mov r0,r2
            sub(0, 3)
            t.alu(0x4280, 6, 0)
            b("slew_low", GE)
            e(0x4606)
            label("slew_low")
            add(0, 6)
            t.alu(0x4280, 6, 0)
            b("slew_high", LT)
            e(0x4606)
            label("slew_high")
        strw(6, 1)
        e(0x4630)  # mov r0,r6
        t.alu(0x4280, 0, 2)
        b("ordered", LT)
        e(0x4610)  # start = previous
        e(0x4632)  # end = current
        label("ordered")
        t.mem(0x8800, 1, 7)  # ldrh r1,[r7] = column stream offset
        lit(3, RAM)
        plus(1, 1, 3)
        ldr(3, 5, 2)
        plus(1, 1, 3)
        plus(1, 1, 0)
        minus(2, 2, 0)
        add(2, 1)
        ldrb(3, 7, 2)
        label("segment")
        ldrb(0, 1)
        t.alu(0x4300, 0, 3)
        strb(0, 1)
        add(1, 1)
        sub(2, 1)
        b("segment", NE)

        b("advance")
        if solid:
            label("spectrum_row"); b("visual_advance")
        else:
            label("spectrum_row")
            # Wait for every bin, then draw all 32 bottom rows into the back buffer.
            if spectrum:
                lit(0, analyzer.ram); ldr(0, 0); cmp(0, 192)
                b("visual_advance", LO)
            lit(1, VISUAL); strw(4, 1, 2)
            sub(4, scope_end)
            row=getattr(tracker,'studio_spectrum_row',None)
            ldr(0, 5, 2); lit(1, RAM+(160 if row is None else row)); plus(0, 0, 1)
            plus(0, 0, 4)
            mov(6, 32); minus(6, 6, 4)  # minimum bar height for this row
            if spectrum:
                lit(7, HEIGHTS)
                lit(5, BAR_MASKS)
            mov(1, 2)  # two playfield halves
            label("bar_half")
            mov(3, 0)
            if spectrum:
                mov(4, 4)
                label("bar_column")
                ldrb(2, 7); add(7, 1)
                t.alu(0x4280, 2, 6); b("bar_skip", LO)
                ldr(2, 5); t.alu(0x4300, 3, 2)
                label("bar_skip")
                add(5, 4); sub(4, 1); b("bar_column", NE)
            strb(3, 0); add(0, DISPLAY_ROWS); lsr(3, 3, 8)
            strb(3, 0); add(0, DISPLAY_ROWS); lsr(3, 3, 8)
            strb(3, 0); add(0, DISPLAY_ROWS)
            sub(1, 1); b("bar_half", NE)
            lit(5, STATE); lit(1, VISUAL); ldr(4, 1, 2)
    

        label("advance")
        add(4, 1)
        lit(1, VISUAL)
        strw(4, 1, 3)
        if solid:
            b("solid_return")
        label("visual_advance")
        lit(1, VISUAL)
        ldr(4, 1); add(4, 1); strw(4, 1)
        if not solid:
            lit(0, refresh_samples)
            t.alu(0x4280, 4, 0); b("visual_wait", LO)
            mov(0, 0); strw(0, 1); strw(0, 1, 3)
            ldr(0, 5, 2); lit(1, BUFFER_STRIDE)
            t.alu(0x4040, 0, 1); strw(0, 5, 2)
            if scope_window_ms: scope_window.emit_reset(t)
            if spectrum:
                analyzer.emit_restart(t)
                lit(5, STATE)
        label("visual_wait")
    if blanking_draw and not solid:
        # Match the front buffer immediately before the picture, on a
        # different callback from the event decoder at the frame boundary.
        ldr(0,5); cmp(0,pointer_reset); b("stacked_pointers_done",NE)
        display_pointers()
        palette_pointer()
        label("stacked_pointers_done")
    ldr(4, 5); add(4, 1); strw(4, 5)
    if wide and not solid:
        # Only the first sample of a pair advances to an even index in
        # [40, 230]. Mix once more using the same saved driver registers.
        e(0x4620)  # mov r0,r4
        sub(0,kernel_wide.PAIR_START+1)
        cmp(0,2*kernel_wide.ROWS); b("wide_pair_done",HS)
        lsl(0,0,31); b("wide_pair_done",NE)
        b("initialized")
        label("wide_pair_done")
    lit(0, 131 if fine is not None and not paired else 262); t.alu(0x4280, 4, 0)
    b("frame_end", EQ); b("done")
    label("frame_end")
    mov(4, 0)
    strw(4, 5)
    ldr(0, 5, 1)
    add(0, 1)
    lit(1, tracker.frames if tracker else 96 * 8)
    t.alu(0x4280, 0, 1)
    b("frame_in_range", LO)
    mov(0, 0)
    label("frame_in_range")
    strw(0, 5, 1)

    label("new_frame")
    if display_mode!='none' and not blanking_draw:
        display_pointers()
    else:
        lit(1, POINTERS); lit(2, INCREMENTS)
    if not solid:
        lit(0, (AUDIO-RAM) << 16)
        strw(0, 1, 6)
        mov(0, 0)
        strw(0, 2, 6)
        if paired:
            lit(0,(AUDIO+1-RAM)<<16);strw(0,1,7);mov(0,0);strw(0,2,7)
    if display_mode!='none' and not blanking_draw:
        palette_pointer()

    if tracker:
        tracker.sequence(t)
        b("done")

    label("done")
    if solid:
        lit(1,VISUAL); ldr(0,1,9); sub(0,1); strw(0,1,9)
        cmp(0,0); b("solid_batch_done",EQ); b("solid_mix")
        label("solid_batch_done")
        label("solid_return")
        lit(1,VISUAL); ldr(0,1,6); add(0,1); mov(2,1)
        if interlace:
            cmp(0,36); b("solid_skip_one",EQ)
            cmp(0,111); b("scope96_skip_band",EQ)
            e(0x4603); sub(3,48); cmp(3,32); b("solid_next_frame",HS)
            lsl(3,3,31); b("solid_next_frame",NE)
            label("solid_skip_one"); add(0,1); add(2,1); b("solid_next_frame")
            label("scope96_skip_band"); mov(0,192); mov(2,82)
        else:
            cmp(0,77 if players else 94); b("solid_skip_upper",EQ)
            cmp(0,172); b("solid_skip_master",EQ)
            cmp(0,126); b("solid_skip_one",EQ)
            e(0x4603); sub(3,136); cmp(3,32); b("solid_next_frame",HS)
            lsl(3,3,31); b("solid_next_frame",NE)
            label("solid_skip_one"); add(0,1); add(2,1); b("solid_next_frame")
            label("solid_skip_upper"); mov(0,125); mov(2,49 if players else 32); b("solid_next_frame")
            label("solid_skip_master"); mov(0,226); mov(2,55)
        label("solid_next_frame")
        lit(3,262); t.alu(0x4280,0,3); b("solid_store_line",LO); mov(0,0)
        label("solid_store_line"); strw(0,1,6); strw(2,1,10)
    if paired:
        lit(5,STATE);ldr(0,5);lsl(0,0,31);b('fine_return',EQ);b('initialized');label('fine_return')
    if save_lr:
        # The driver can call Thumb from ARM state: POP PC is not interworking
        # on ARMv4T. BX the saved return address instead.
        e(0xBCF0);e(0xBC01);e(0x4700)
    else:
        e(0xBCF0)
        e(0x4770)
    if fine is not None:
        label('fine_trampoline');lit(7,0xf01);e(0x4738)
    return t.build()
