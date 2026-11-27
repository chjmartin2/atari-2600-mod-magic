"""Thumb streaming decoder for channel-lz-v3; no decompressed song buffer."""
from .arm_player import Player,Ops,TABLE
from .event_codec import RAM


class ChannelPlayer(Player):
    uses_calls=True

    def __init__(self,*args,event_info,**kwargs):
        super().__init__(*args,**kwargs)
        self.info=event_info
        self.history_shift=24 if event_info['history_bytes']==1024 else 25
        self.event_context=event_info['ram_bytes']//4
        self.history_offset=32 if 'phrase_address' in event_info else 28

    def initialize(self,t):
        super().initialize(t)
        o=Ops(t);o.mov(0,0)
        # State words 24..28 belong to the five scopes' previous positions.
        # Keep filter cursor/countdown and wide-ID scratch in words 29..31.
        for word in (20,21,22,23,29,30):o.st(0,5,word)

    def sequence(self,t,*,checkpoint=None):
        t.flush_pool()
        o=Ops(t);b=t.branch;label=t.label;lit=t.literal;info=self.info
        # r5 points at mixer state. Each channel has a separate bounded LZ
        # context (r6) and voice state (r4); the byte helper preserves r4-r6.
        o.ld(0,5,20);o.cmp(0,0);b('evc_due',0)
        o.sub(0,1);o.st(0,5,20);b('evc_done')
        label('evc_due');o.ld(0,5,21);o.cmp(0,0);b('evc_have_units',1)
        if not self.loop:
            o.ld(0,5,23);o.cmp(0,0);b('evc_restart',0)
            o.mov(0,0)
            for ch in range(4):o.st(0,5,6+4*ch)
            if self.led:
                from .led_filter import emit_reset
                emit_reset(t)
            b('evc_done')
        label('evc_restart')
        o.mov(0,1);o.st(0,5,23)
        lit(0,info['units']);o.st(0,5,21)
        lit(0,info['denominator']//2);o.st(0,5,22)
        lit(0,info['filter_address']);o.st(0,5,29)
        o.mov(0,0);o.st(0,5,30)
        for ch,descriptor in enumerate(info['descriptors']):
            lit(6,RAM+self.event_context*ch)
            for word in (1,2,3,4):o.st(0,6,word)
            for word,value in ((0,descriptor[0]),(5,descriptor[2]),(6,descriptor[4])):
                lit(1,value);o.st(1,6,word)
        if self.led:
            from .led_filter import emit_reset
            emit_reset(t)
        label('evc_have_units')
        o.ld(0,5,21);o.sub(0,1);o.st(0,5,21)
        if self.led:
            from .led_filter import RAM as FILTER_RAM
            o.ld(0,5,30);o.cmp(0,0);b('evc_filter_load',0)
            o.sub(0,1);o.st(0,5,30);b('evc_filter_done')
            label('evc_filter_load');o.ld(1,5,29);t.mem(0x8800,0,1)
            o.add(1,2);o.st(1,5,29);o.shr(2,0,15);lit(1,FILTER_RAM);o.st(2,1)
            o.shl(0,0,17);o.shr(0,0,17);o.sub(0,1);o.st(0,5,30)
            label('evc_filter_done')
        t.flush_pool()
        lit(4,self.meta-112);lit(6,RAM)
        label('evc_channel')
        if checkpoint: t.call(checkpoint)
        o.ld(0,6,4);o.cmp(0,0);b('evc_channel_load',0)
        o.sub(0,1);o.st(0,6,4);b('evc_channel_next')
        label('evc_channel_load');t.call('evc_byte')
        if info['wide_ids']:
            # The helper may destroy r0-r3/r7; save the low ID byte in a spare
            # mixer word, outside channel state and metadata.
            o.st(0,5,31);t.call('evc_byte');o.shl(0,0,8);o.ld(1,5,31);o.plus(0,0,1)
        o.ld(7,6,5)
        if info['packed20']:
            o.shl(3,0,31)  # low ID bit selects the high nibble
            o.shl(1,0,2);o.plus(0,0,1);o.shr(0,0,1);o.plus(7,7,0)
            o.byte(0,7);o.byte(1,7,1);o.shl(1,1,8);o.plus(0,0,1)
            o.byte(1,7,2);o.shl(1,1,16);o.plus(0,0,1)
            o.cmp(3,0);b('evc_low_record',0);o.shr(0,0,4)
            label('evc_low_record')
            o.shr(2,0,15);o.shl(2,2,27);o.shr(2,2,27)
            o.shr(1,0,8);o.shl(1,1,25);o.shr(1,1,25)
            o.shl(0,0,24);o.shr(0,0,24)
        elif info['packed24']:
            o.shl(1,0,1);o.plus(0,0,1);o.plus(7,7,0)
            o.byte(0,7);o.byte(1,7,1);o.shl(1,1,8);o.plus(0,0,1)
            o.byte(1,7,2);o.shl(1,1,16);o.plus(0,0,1)
            pb,mb=info.get('pitch_bits',10),info.get('mode_bits',8)
            o.shr(2,0,pb+mb);o.shr(1,0,pb);o.shl(1,1,32-mb);o.shr(1,1,32-mb)
            o.shl(0,0,32-pb);o.shr(0,0,32-pb)
        else:
            o.shl(1,0,1);o.plus(0,0,1)
            if info['wide']:o.shl(0,0,1)
            o.plus(7,7,0)
            for reg in range(3):
                if info['wide']:t.mem(0x8800,reg,7,reg)
                else:o.byte(reg,7,reg)
        # Save pitch increment. 24-bit entries avoid wasting an entire byte on
        # the zero upper byte of the usual 16.16 pitch range.
        if 'first_high_pitch' in info:
            # Sorted 17-bit pitches share a high bit starting at this ID.
            o.shl(3,0,1);lit(7,info['pitch_address']);o.plus(7,7,3)
            o.cmp(0,info['first_high_pitch']);t.mem(0x8800,0,7)
            b('evc_pitch_ready',3)
            o.mov(7,1);o.shl(7,7,16);o.plus(0,0,7)
            label('evc_pitch_ready')
        elif info['pitch_bytes']==3:
            o.shl(3,0,1);o.plus(0,0,3);lit(3,info['pitch_address']);o.plus(3,3,0)
            o.byte(0,3);o.byte(7,3,1);o.shl(7,7,8);o.plus(0,0,7)
            o.byte(7,3,2);o.shl(7,7,16);o.plus(0,0,7)
        else:
            o.shl(0,0,2);lit(3,info['pitch_address']);o.plus(3,3,0);o.ld(0,3)
        o.st(0,4,1)
        o.ld(3,6,6);o.shl(2,2,1);o.plus(3,3,2);t.mem(0x8800,0,3)
        o.sub(0,1);o.st(0,6,4)
        o.shl(1,1,2 if info['mode_bytes']==4 else 1)
        lit(3,info['mode_address']);o.plus(3,3,1)
        if info['mode_bytes']==4:o.ld(7,3)
        else:t.mem(0x8800,7,3)
        o.shr(0,7,5);o.shl(0,0,25);o.shr(0,0,25);o.st(0,4,2)
        o.shl(0,7,27);o.shr(0,0,27);o.shl(0,0,4);lit(1,TABLE);o.plus(0,0,1)
        t.emit(0x4600|(4<<3)|1);o.add(1,112)
        for word in range(4):o.ld(2,0,word);o.st(2,1,word)
        o.shl(0,7,19);o.shr(0,0,31);o.cmp(0,0);b('evc_channel_next',0)
        o.shr(0,7,13);o.shl(0,0,16);o.st(0,4)
        label('evc_channel_next');o.add(4,16);o.add(6,min(255,self.event_context))
        if self.event_context>255:o.add(6,self.event_context-255)
        lit(0,self.meta-48);o.compare(4,0);b('evc_channels_done',0);b('evc_channel')
        label('evc_channels_done')
        o.ld(0,5,22);lit(1,info['numerator']);o.plus(0,0,1)
        lit(2,info['denominator']);o.mov(1,0)
        label('evc_clock');o.compare(0,2);b('evc_clock_done',3)
        o.minus(0,0,2);o.add(1,1);b('evc_clock')
        label('evc_clock_done');o.st(0,5,22);o.sub(1,1);o.st(1,5,20)
        b('evc_done')
        t.flush_pool()
        label('evc_byte')
        o.ld(0,6,1);o.cmp(0,0);b('evc_byte_active',1)
        o.ld(7,6)
        if 'phrase_address' in info:
            # FE returns from a phrase, FF calls one. Phrases contain only
            # original LZ commands, so each channel needs one return address.
            label('evc_opcode');o.byte(3,7);o.add(7,1);o.cmp(3,254);b('evc_normal',3);b('evc_resume',0)
            o.byte(0,7);o.add(7,1);o.st(7,6,7)
            o.shl(0,0,1);lit(1,info['phrase_address']);o.plus(1,1,0);t.mem(0x8800,7,1)
            o.byte(3,7);o.add(7,1);b('evc_normal')
            label('evc_resume');o.ld(7,6,7);b('evc_opcode')
            label('evc_normal')
        else:
            o.byte(3,7);o.add(7,1)
        o.cmp(3,128);b('evc_byte_literal',3)
        o.sub(3,128);o.add(3,3);o.byte(1,7);o.add(1,1);o.add(7,1);b('evc_byte_command')
        label('evc_byte_literal');o.add(3,1);o.mov(1,0)
        label('evc_byte_command');o.st(7,6);o.st(1,6,2)
        t.emit(0x4600|(3<<3)|0)
        label('evc_byte_active');o.sub(0,1);o.st(0,6,1)
        o.ld(2,6,3);o.ld(1,6,2);o.cmp(1,0);b('evc_byte_copy',1)
        o.ld(7,6);o.byte(0,7);o.add(7,1);o.st(7,6);b('evc_byte_store')
        label('evc_byte_copy');o.minus(1,2,1);o.shl(1,1,self.history_shift);o.shr(1,1,self.history_shift)
        o.plus(7,6,1);o.add(7,self.history_offset);o.byte(0,7)
        label('evc_byte_store');o.plus(7,6,2);o.add(7,self.history_offset);t.mem(0x7000,0,7)
        o.add(2,1);o.shl(2,2,self.history_shift);o.shr(2,2,self.history_shift);o.st(2,6,3)
        t.emit(0x4770)
        label('evc_done')
