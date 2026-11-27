"""Emit original-Harmony Thumb sample playback and frame event decoder."""
from build_demo import STATE

TABLE=0x2500
EVENTS=0x2800
META=STATE+128

class Ops:
    def __init__(self,t): self.t=t
    def mov(self,r,v): self.t.imm(0x2000,r,v)
    def cmp(self,r,v): self.t.imm(0x2800,r,v)
    def add(self,r,v): self.t.imm(0x3000,r,v)
    def sub(self,r,v): self.t.imm(0x3800,r,v)
    def ld(self,d,r,n=0): self.t.mem(0x6800,d,r,n)
    def st(self,d,r,n=0): self.t.mem(0x6000,d,r,n)
    def byte(self,d,r,n=0): self.t.mem(0x7800,d,r,n)
    def shl(self,d,r,n): self.t.shift(0,d,r,n)
    def shr(self,d,r,n): self.t.shift(0x0800,d,r,n)
    def plus(self,d,a,b): self.t.rr(0x1800,d,a,b)
    def minus(self,d,a,b): self.t.rr(0x1a00,d,a,b)
    def compare(self,a,b): self.t.alu(0x4280,a,b)

class Player:
    def __init__(self,frames,pitch_bytes=1,dictionary=False,pitch_count=0,led=False,mixer_rate=15734,loop=True):
        self.frames=frames; self.pitch_bytes=pitch_bytes
        self.dictionary=dictionary; self.pitch_count=pitch_count
        self.meta=META
        self.led=led; self.mixer_rate=mixer_rate; self.loop=loop
        from .led_filter import coefficients
        self.filter_coefficients=coefficients(mixer_rate)
        self.vq=False
        self.trace=False
        self.flex_trace=False
        self.section_trace=False
        self.flex_single_byte=False
        self.trace_transforms=False
        self.trace_extended=False
        self.trace_half_stride=False
        self.shared_vq=False
        self.vq_zero_tail=False
        self.tagged_sample_formats=False
        self.omit_event_header=False
        self.native=False
    def initialize(self,t):
        o=Ops(t)
        o.st(0,5,20)  # countdown
        if not self.omit_event_header:
            t.literal(1,EVENTS); o.ld(1,1); o.st(1,5,21)
        t.literal(1,self.meta)
        for n in range(16): o.st(0,1,n)
        if self.led:
            from .led_filter import emit_reset
            emit_reset(t)

    def voices(self,t,*,section_cache=False,half_phase=None,checkpoint=None):
        o=Ops(t); b=t.branch; label=t.label
        o.mov(6,0); t.literal(7,self.meta); o.add(5,16); o.mov(4,4)
        label('mod_voice')
        o.ld(2,5,2)  # Zero volume must not freeze sample playback.
        o.ld(0,5); o.ld(1,7,1); o.compare(0,1); b('mod_in_range',3)
        o.ld(3,7,2); o.compare(3,1)
        # The 2× sample cache and positioning code also put the transformed
        # Trace decoder's end-of-sample target beyond a Thumb short branch.
        if self.trace_extended or self.trace_half_stride or self.tagged_sample_formats or (
                self.trace_transforms and half_phase is not None):
            b('mod_loop_wrap',3); b('mod_stop'); label('mod_loop_wrap')
        else:
            b('mod_stop',2)
        o.minus(0,0,1); o.plus(0,0,3); o.st(0,5)
        label('mod_in_range')
        if half_phase is not None:
            # Muted voices still advance. Avoid reading and decoding their
            # instrument until a later volume event makes it audible again.
            o.cmp(2,0); b('mod_audible',1); o.st(2,5,3); b('mod_advance'); label('mod_audible')
        o.shr(1,0,16)
        if half_phase is not None:
            # One sample index and raw amplitude per voice. The 2x scheduler
            # invalidates these entries before any new frame's tracker events.
            t.emit(0x462b); o.add(3,192); o.ld(0,3); o.compare(0,1)
            b('mod_sample_miss',1); o.ld(0,3,1); b('mod_scale'); label('mod_sample_miss'); o.st(1,3)
        o.ld(3,7,3); o.cmp(3,8); b('mod_eight',0)
        if self.tagged_sample_formats:
            o.shr(0,3,30)
            if self.flex_trace:
                o.cmp(0,3); b('mod_not_flex_trace',1)
                b('mod_flex_trace'); label('mod_not_flex_trace')
            if self.trace:
                o.cmp(0,2); b('mod_not_trace',1)
                b('mod_trace'); label('mod_not_trace')
            if self.vq:
                o.cmp(0,1); b('mod_vq',0)
            if self.native:
                o.shr(0,3,8); o.cmp(0,0); b('mod_not_native',0)
                b('mod_native'); label('mod_not_native')
        elif self.native:
            o.cmp(3,17); b('mod_native',2)  # unsigned >=17: dictionary byte count
        if self.vq and not self.tagged_sample_formats:
            o.cmp(3,16); b('mod_vq',2 if self.shared_vq else 0)
        if self.trace and not self.tagged_sample_formats:
            o.cmp(3,16); b('mod_trace',2)
        o.shr(0,1,1); o.ld(3,7); o.plus(0,0,3); o.byte(0,0)
        o.shl(1,1,31); o.cmp(1,0); b('mod_low_nibble',0)
        o.shr(0,0,4)
        label('mod_low_nibble')
        o.shl(0,0,28); o.shr(0,0,28); o.sub(0,8); o.shl(0,0,4)
        b('mod_amplitude')
        label('mod_eight'); o.ld(3,7); t.rr(0x5600,0,3,1)
        if self.vq:
            b('mod_amplitude')
            label('mod_vq')
            o.shr(0,1,4)
            if self.vq_zero_tail:
                # Bits 16..28 keep the physically present code count. The
                # remaining blocks have exactly the same zero code as before.
                o.shl(3,3,3); o.shr(3,3,19); o.compare(0,3); b('mod_vq_stored',3)
                o.mov(0,0); b('mod_vq_code'); label('mod_vq_stored')
            o.ld(3,7); o.plus(0,0,3)
            if not self.shared_vq:
                o.add(0,255); o.add(0,1)
            o.byte(0,0)
            label('mod_vq_code')
            o.shr(3,0,4); o.add(3,1)  # gain 1..16
            o.shl(0,0,28); o.shr(0,0,24)  # shape index * 16
            o.shl(1,1,28); o.shr(1,1,28); o.plus(0,0,1)
            # In a shared build the format word holds the dictionary
            # address. The first word points directly at block codes.
            o.ld(1,7,3 if self.shared_vq else 0)
            if self.vq_zero_tail:
                o.shl(1,1,16); o.shr(1,1,16)
            elif self.tagged_sample_formats:
                o.shl(1,1,2); o.shr(1,1,2)
            t.rr(0x5600,0,1,0)
            t.alu(0x4340,0,3); t.shift(0x1000,0,0,4)
        if self.trace:
            b('mod_amplitude')
            label('mod_trace')
            self.trace_point(t,self.trace_transforms,self.trace_extended,half_stride=self.trace_half_stride,
                             tagged=self.tagged_sample_formats)
        if self.flex_trace:
            b('mod_amplitude')
            label('mod_flex_trace')
            if self.section_trace:
                from .section_trace import emit
                emit(t,cache=section_cache,compact_pages=getattr(self,'compact_section_pages',False),checkpoint=checkpoint)
            else:self.flex_trace_point(t,self.flex_single_byte)
        if self.native:
            b('mod_amplitude')
            label('mod_native')
            # r3 is dictionary length, r1 is the original source-point index.
            # An aligned halfword selects sixteen full-rate waveform points,
            # including literal escape blocks, without a conditional slow path.
            o.shr(0,1,4); o.shl(0,0,1); o.plus(0,0,3); o.ld(3,7); o.plus(0,0,3); t.mem(0x8800,0,0)
            o.shl(1,1,28); o.shr(1,1,28); o.plus(0,0,1)
            t.rr(0x5600,0,3,0)
        label('mod_amplitude')
        if half_phase is not None:
            t.emit(0x462b); o.add(3,192); o.st(0,3,1)
        label('mod_scale')
        t.alu(0x4340,0,2); o.st(0,5,3); o.plus(6,6,0)
        o.ld(0,5); label('mod_advance'); o.ld(1,5,1)
        if half_phase is not None:
            # Even and odd samples advance floor(step/2) and ceil(step/2).
            # Every frame starts on an even sample, including note changes.
            o.shr(1,1,1); b('mod_half_ready',3)
            t.literal(2,half_phase); o.ld(2,2); o.plus(1,1,2)
            label('mod_half_ready')
        o.plus(0,0,1)
        if half_phase is not None:
            # A sample near 65535 points can cross the Q16 address limit.
            b('mod_phase_ready',3); o.ld(1,7,1); o.ld(2,7,2)
            o.compare(2,1); b('mod_stop',2)
            o.minus(0,0,1); o.plus(0,0,2)
            label('mod_phase_ready')
        o.st(0,5); b('mod_next')
        label('mod_stop'); o.st(1,5)  # Clamp ended phase; retain requested volume.
        label('mod_silent'); o.mov(0,0); o.st(0,5,3)
        label('mod_next')
        if checkpoint:
            # Two voice pairs per sample retain a bounded return to the bus
            # dispatcher while halving MMIO reads in the inner loop.
            o.shl(0,4,31); b('mod_pair_done',0); t.call(checkpoint); label('mod_pair_done')
        o.add(5,16); o.add(7,16); o.sub(4,1)
        if self.trace_transforms or self.tagged_sample_formats:
            b('mod_voices_done',0); b('mod_voice'); label('mod_voices_done')
        else:
            b('mod_voice',1)
        if self.led:
            from .led_filter import emit_mix
            emit_mix(t,self.mixer_rate,taps=self.filter_coefficients)

    @staticmethod
    def flex_trace_point(t,single_byte=False):
        """Read an arbitrary point using the instrument's waveform descriptor."""
        o=Ops(t); b=t.branch; label=t.label
        mov = lambda d,s: t.emit(0x4600 | s << 3 | d)
        t.emit(0xB434 if single_byte else 0xB4F4)
        o.shl(5,3,2); o.shr(5,5,2)
        # For 16-bit phases this reciprocal estimate can only be exact or one
        # high. The correction gives exact division for every supported length.
        o.ld(0,5,2); t.alu(0x4340,0,1); o.shr(0,0,16)
        o.ld(3,5,1); mov(4,0); t.alu(0x4340,4,3)
        o.compare(1,4); b('flex_quotient',2)
        o.sub(0,1); o.minus(4,4,3)
        label('flex_quotient'); o.minus(1,1,4)
        if single_byte:
            # One-byte selectors always have a six-bit start, four flat
            # gains and a contiguous route. No join tables are needed here.
            o.ld(3,7); o.plus(3,3,0); o.byte(2,3)
            o.shl(0,2,26); o.shr(0,0,26)
            o.byte(4,5,21); t.alu(0x4080,0,4); o.plus(0,0,1)
            o.ld(4,5,4); t.alu(0x4000,0,4)
            o.ld(3,5); t.rr(0x5600,0,3,0)
            o.shr(2,2,6); o.add(2,1); o.shl(2,2,2)
            t.alu(0x4340,0,2); t.shift(0x1000,0,0,4)
            t.emit(0xBC34)
            return
        o.byte(4,5,20); t.alu(0x4340,0,4)
        o.ld(3,7); o.plus(3,3,0)
        o.byte(2,3); o.cmp(4,1); b('flex_selector',0)
        for i in range(1,4):
            o.byte(0,3,i); o.shl(0,0,8*i); t.alu(0x4300,2,0)
            if i < 3:
                o.cmp(4,i+1); b('flex_selector',0)
        label('flex_selector')
        mov(6,2); o.byte(4,5,25); t.alu(0x40c0,6,4)
        o.shl(6,6,2); o.plus(6,6,5); o.add(6,28)
        o.byte(4,6); o.shl(4,4,25); b('flex_forward',10)
        o.ld(4,5,1); o.sub(4,1); o.minus(1,4,1)
        label('flex_forward')
        o.ld(0,5,3); t.alu(0x4000,0,2)
        o.byte(4,5,21); t.alu(0x4080,0,4); o.plus(0,0,1)
        o.byte(4,5,22); t.alu(0x40c0,2,4)
        o.byte(7,5,27); o.plus(7,7,5)
        label('flex_join')
        o.byte(4,5,26); o.compare(1,4); b('flex_point',3)
        o.minus(1,1,4); o.add(6,1)
        o.byte(4,5,24); mov(3,4); t.alu(0x4000,3,2)
        o.shl(3,3,1); o.plus(3,3,7); t.mem(0x8800,3,3)
        o.plus(0,0,3)
        o.byte(3,5,23); t.alu(0x40c0,2,3)
        o.add(4,1); o.shl(4,4,1); o.plus(7,7,4); b('flex_join')
        label('flex_point')
        o.ld(4,5,4); t.alu(0x4000,0,4)
        o.ld(3,5); t.rr(0x5600,0,3,0)
        o.byte(2,6); o.shl(2,2,26); t.shift(0x1000,2,2,26)
        t.alu(0x4340,0,2); t.shift(0x1000,0,0,4)
        t.emit(0xBCF4)

    @staticmethod
    def trace_point(t,transforms=False,extended=False,*,half_stride=False,tagged=False):
        """Read one random-access point from a three-byte global selector."""
        o=Ops(t)
        strided=extended or half_stride
        t.emit(0xB414)  # preserve mixer gain (r2) and voice counter (r4)
        o.shr(0,1,6)
        t.literal(4,683)
        t.alu(0x4340,0,4)
        o.shr(0,0,11)  # floor(floor(index/64) / 3) for 16-bit index
        o.shl(4,0,1); o.plus(0,4,0)  # three bytes per selector
        o.shl(4,0,6); o.minus(1,1,4)  # index within 192-point slice
        o.ld(4,7); o.plus(0,0,4)
        o.byte(2,0,1); o.shl(2,2,8)
        o.byte(4,0,2); o.shl(4,4,16); o.plus(2,2,4)
        o.byte(0,0); o.plus(2,2,0)
        if transforms:
            from .trace_codec import reverse_modes
            modes=reverse_modes(extended)
            o.shr(4,2,20)
            for mode in modes[:-1]:
                o.cmp(4,mode); t.branch('trace_reverse',0)
            o.cmp(4,modes[-1]); t.branch('trace_forward',1)
            t.label('trace_reverse')
            o.mov(0,191); o.minus(1,0,1)
            t.label('trace_forward')
        o.shl(0,2,21); o.shr(0,0,21); o.plus(0,0,1)
        if tagged:
            o.shl(3,3,2); o.shr(3,3,2)
        t.literal(4,2048); o.plus(3,3,4)  # r3 points at aligned skip tables
        for j in range(3):
            o.cmp(1,48*(j+1)); t.branch(f'trace_run_{j}' if transforms else 'trace_address_ready',3)
            o.shl(4,2,18-3*j); o.shr(4,4,29); o.shl(4,4,1)
            o.plus(4,4,3); t.mem(0x8800,4,4,j*8)
            o.plus(0,0,4)
        if transforms:
            for j in (3,0,1,2):
                t.label(f'trace_run_{j}')
                if strided:
                    o.mov(4,j)
                    if j: o.sub(1,j*48)
                else:
                    o.mov(1,j)
                t.branch('trace_address_ready')
        t.label('trace_address_ready')
        o.shr(2,2,20)
        if strided:
            from .trace_codec import DOUBLE_MODE, HALF_MODE
            o.shl(2,2,2); o.plus(2,2,4)
            o.cmp(2,4*HALF_MODE); t.branch('trace_half',2)
            if extended:
                o.cmp(2,4*DOUBLE_MODE); t.branch('trace_direct',3)
                o.plus(0,0,1)
                t.label('trace_direct')
            o.mov(1,0); t.branch('trace_pool_read')
            t.label('trace_half')
            o.mov(4,1); o.plus(4,1,4); o.shr(4,4,1); o.minus(0,0,4)
            o.shl(1,1,31)
            t.label('trace_pool_read')
        o.shl(0,0,21); o.shr(0,0,21)  # circular waveform pool
        o.ld(3,7,3)
        if tagged:
            o.shl(3,3,2); o.shr(3,3,2)
        if strided:
            o.cmp(1,0); t.branch('trace_single_point',0)
            o.mov(4,1); o.plus(4,0,4); o.shl(4,4,21); o.shr(4,4,21)
            t.rr(0x5600,4,3,4); t.rr(0x5600,0,3,0)
            o.plus(0,0,4); t.shift(0x1000,0,0,1); t.branch('trace_scaled')
            t.label('trace_single_point')
        t.rr(0x5600,0,3,0)
        if transforms:
            from .trace_codec import HEADER
            if strided: t.label('trace_scaled')
            else: o.shl(2,2,2); o.plus(2,2,1)
            t.literal(4,HEADER); o.plus(4,4,3); t.rr(0x5600,2,4,2)
        else:
            o.add(2,1)
        t.alu(0x4340,0,2); t.shift(0x1000,0,0,4)
        t.emit(0xBC14)

    def sequence(self,t,*,checkpoint=None):
        t.flush_pool()
        o=Ops(t); b=t.branch; label=t.label
        def half(d):
            # Event records are byte packed, so never perform unaligned ARM loads.
            o.byte(d,7); o.byte(3,7,1); o.shl(3,3,8); o.plus(d,d,3); o.add(7,2)
        def flag(bit,skip):
            o.shl(0,6,31-bit); o.shr(0,0,31); o.cmp(0,0); b(skip,0)
        o.ld(0,5,20); o.cmp(0,0); b('event_load',0)
        o.sub(0,1); o.st(0,5,20); b('event_done')
        label('event_load'); o.ld(7,5,21)
        o.byte(0,7); o.cmp(0,0); b('event_ready',1)
        if not self.loop:
            # The zero terminator remains under the cursor forever. Video and
            # scopes continue, but no sample or event can restart after F00.
            for i in range(4): o.st(0,5,6+4*i)
            if self.led:
                from .led_filter import emit_reset
                emit_reset(t)
            b('event_done')
        elif self.led:
            from .led_filter import emit_reset
            emit_reset(t)
        t.literal(7,EVENTS); o.ld(7,7); o.byte(0,7)
        label('event_ready'); o.add(7,1); o.cmp(0,255); b('event_duration',1)
        half(0)
        label('event_duration'); o.sub(0,1); o.st(0,5,20)
        o.byte(4,7); o.add(7,1)
        if self.led:
            from .led_filter import RAM
            o.shl(0,4,27); o.shr(0,0,31); t.literal(1,RAM); o.st(0,1)
        for i in range(4):
            o.shl(0,4,31-i); o.shr(0,0,31); o.cmp(0,0); b(f'event_skip{i}',0)
            if self.dictionary:
                o.byte(6,7); o.add(7,1); o.cmp(6,255); b(f'event_literal{i}',0)
                o.shl(0,6,2); t.literal(1,EVENTS+8+4*self.pitch_count)
                o.plus(0,0,1); o.ld(6,0); b(f'event_record{i}')
                label(f'event_literal{i}')
                # Literal records need byte loads: packet positions are unaligned.
                o.byte(6,7)
                for j in range(1,4):
                    o.byte(0,7,j); o.shl(0,0,8*j); o.plus(6,6,0)
                o.add(7,4)
                label(f'event_record{i}')
                o.shl(0,6,27); o.shr(0,0,27); o.shl(0,0,4)
                t.literal(1,TABLE); o.plus(0,0,1); t.literal(1,self.meta+16*i)
                for j in range(4): o.ld(2,0,j); o.st(2,1,j)
                o.shl(0,6,17); o.shr(0,0,25); o.st(0,5,6+4*i)
                o.shr(0,6,16); o.shl(0,0,2); t.literal(1,EVENTS+8)
                o.plus(0,0,1); o.ld(0,0); o.st(0,5,5+4*i)
                # Bit 15 retriggers; bit 7 adds a 16-bit integer phase offset.
                flag(15,f'event_skip{i}'); o.mov(1,0)
                flag(7,f'event_phase{i}'); half(1); o.shl(1,1,16)
                label(f'event_phase{i}'); o.st(1,5,4+4*i)
                label(f'event_skip{i}')
                if checkpoint: t.call(checkpoint)
                continue
            o.byte(6,7); o.add(7,1)
            flag(0,f'event_gain{i}')
            o.byte(0,7); o.add(7,1); o.shl(0,0,4); t.literal(1,TABLE); o.plus(0,0,1)
            t.literal(1,self.meta+16*i)
            for j in range(4): o.ld(2,0,j); o.st(2,1,j)
            label(f'event_gain{i}'); flag(1,f'event_pitch{i}')
            o.byte(0,7); o.add(7,1); o.st(0,5,6+4*i)
            label(f'event_pitch{i}'); flag(2,f'event_trigger{i}')
            if self.pitch_bytes==1: o.byte(0,7); o.add(7,1)
            else: half(0)
            o.shl(0,0,2); t.literal(1,EVENTS+8); o.plus(0,0,1)
            o.ld(0,0); o.st(0,5,5+4*i)
            label(f'event_trigger{i}'); flag(3,f'event_skip{i}')
            o.mov(1,0); flag(4,f'event_phase{i}')
            half(1); o.shl(1,1,16)
            label(f'event_phase{i}'); o.st(1,5,4+4*i)
            label(f'event_skip{i}')
            if checkpoint: t.call(checkpoint)
        o.st(7,5,21); label('event_done')
