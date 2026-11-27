/* Encore 2x full-screen compositor. Three PF bytes per four scanlines.
   Analysis and row generation are incremental. With a low audio queue, the
   last complete image remains visible and audio receives the callback time. */
#ifndef ENCORE_STUDIO_PLAYFIELD_H
#define ENCORE_STUDIO_PLAYFIELD_H

enum { PF_ROWS=48, PF_COLUMNS=20, PF_CAPTURE=64, PF_WATER=384 };
enum { PF_IDLE, PF_CAPTURE_STATE, PF_DFT, PF_CLEAR, PF_TRACE, PF_PAINT, PF_READY };
static uint8_t pf_image[2][PF_ROWS][3];
static unsigned pf_front, pf_index, pf_start, pf_anchor;
/* Keep the state dispatch as Thumb branches in the timed callback. */
static volatile unsigned pf_state;
#if STUDIO_PF_SCOPES
static unsigned pf_scope, pf_column, pf_previous;
#endif
static uint8_t scope_field, scope_color_phase, scope_color_frames;
static int8_t pf_wave[20];
static uint8_t pf_peak, pf_envelope;
#ifdef STUDIO_PF_CHANNELS
volatile int8_t studio_channels[32][4];
volatile uint8_t studio_channel_cursor;
volatile uint8_t studio_channel_record;
static int8_t pf_track[20][4];
static uint8_t pf_channel_anchor, pf_channel_peak[4];
#endif
#ifdef STUDIO_PF_SPECTRUM
static int8_t pf_signal[PF_CAPTURE];
static uint8_t pf_spectrum[8];
static unsigned pf_bin;
static int pf_real,pf_imag;
static const uint8_t pf_bins[8]={1,2,3,5,8,12,19,28};
#endif
static const uint32_t pf_pixels[20]={
    0x10,0x20,0x40,0x80,0x8000,0x4000,0x2000,0x1000,0x0800,0x0400,
    0x0200,0x0100,0x010000,0x020000,0x040000,0x080000,0x100000,0x200000,0x400000,0x800000
};

static void scope_initialize(void) { pf_state=PF_IDLE; }

static void scope_frame_boundary(void) {
    scope_field^=1u;
    if (++scope_color_frames==16) {
        scope_color_frames=0;
        scope_color_phase=(scope_color_phase+1u)&3u;
    }
    if(pf_state==PF_READY) {
        pf_front^=1u;
        pf_state=PF_IDLE;
    }
    if(!scope_field && pf_state==PF_IDLE) pf_start=1;
}

static unsigned pf_abs(int value) { return (unsigned)(value<0?-value:value); }

/* Toggle only the two ends of a vertical stroke. The paint pass expands
   those deltas once per row, even when multiple scopes share the row. */
#if STUDIO_PF_SCOPES
static void pf_trace_column(void) {
    const uint8_t *scope=studio_pf_scopes[pf_scope];
    unsigned top=scope[0], height=scope[1], channel=scope[2], width=scope[4];
    unsigned col=pf_column++, point=width==20u?col:col*2u;
    int value=pf_wave[point];
#ifdef STUDIO_PF_CHANNELS
    if(channel<4u) value=pf_track[point][channel];
#else
    (void)channel;
#endif
    unsigned next=(unsigned)(16-value)*(height-1u)>>5;
    unsigned from=scope[5]?(height>>1):col?pf_previous:next;
    unsigned lo=top+(from<next?from:next), end=top+1u+(from>next?from:next);
    unsigned x=scope[3]+col, reg=x<4u?0u:x<12u?1u:2u;
    uint8_t bit=(uint8_t)(pf_pixels[x]>>(8u*reg));
    pf_image[pf_front^1u][lo][reg]^=bit;
    if(end<PF_ROWS && studio_pf_rows[end][1]) pf_image[pf_front^1u][end][reg]^=bit;
    pf_previous=next;
    if(pf_column==width) {
        pf_column=0;
        if(++pf_scope==STUDIO_PF_SCOPES) pf_state=PF_PAINT;
    }
}
#endif

static uint32_t pf_meter_row(unsigned row) {
    const uint8_t *layout=studio_pf_rows[row];
    unsigned effect=layout[0], local=layout[1], height=layout[2];
    uint32_t bits=0;
#ifdef STUDIO_PF_CHANNELS
    if(effect==5) {
        for(unsigned channel=0;channel<4u;++channel)
            if ((height-1u-local)*16u < (unsigned)pf_channel_peak[channel]*height)
                for(unsigned col=0;col<4u;++col) bits|=pf_pixels[5u*channel+col];
    }
#endif
    if(effect==4) {
        unsigned shift=((unsigned)pf_envelope*(height>3?height-3:0))>>4;
        unsigned bottom=height-1u-shift;
        return local<=bottom && local+2u>=bottom ? 0xfffff0u : 0;
    }
#ifdef STUDIO_PF_SPECTRUM
    if(effect==6) {
        static const uint8_t cols[8]={0,2,5,7,10,12,15,17};
        for(unsigned i=0;i<8u;++i)
            if((height-1u-local)*32u < (unsigned)pf_spectrum[i]*height)
                bits|=pf_pixels[cols[i]]|pf_pixels[cols[i]+1u];
    }
#endif
    return bits;
}

static __attribute__((noinline)) void scope_build(unsigned line,unsigned sample_index,unsigned fill) {
#ifdef STUDIO_PF_EMPTY
    (void)line; (void)sample_index; (void)fill;
    return;
#endif
    if(line<8u || line>=258u) return;
    if(!active || fill<PF_WATER) {
#ifdef STUDIO_PF_CHANNELS
        studio_channel_record=0;
#endif
        /* A half-read capture must not outlive the audio data it refers to. */
        if(pf_state==PF_CAPTURE_STATE) { pf_state=PF_IDLE; pf_start=0; }
        return;
    }
#ifdef STUDIO_PF_CHANNELS
    studio_channel_record=1;
#endif
    if(pf_state==PF_IDLE && pf_start) {
        /* The entire window must already be in the FIFO. Once captured, the
           spectrum and drawing steps can run with less audio in reserve. */
        if(fill<studio_pf_offsets[19]+2u) return;
        pf_anchor=sample_index;
        pf_index=pf_peak=0;
        pf_start=0;
#ifdef STUDIO_PF_CHANNELS
        pf_channel_anchor=(studio_channel_cursor-1u-studio_pf_channel_offsets[19])&31u;
        for(unsigned c=0;c<4u;++c) pf_channel_peak[c]=0;
#endif
        pf_state=PF_CAPTURE_STATE;
    }
    if(pf_state==PF_CAPTURE_STATE) {
        unsigned i=pf_index;
        int value=(int)ring[(pf_anchor+i*4u)&(RING-1)]-16;
        unsigned magnitude=pf_abs(value);
        if(magnitude>pf_peak) pf_peak=(uint8_t)magnitude;
#ifdef STUDIO_PF_SPECTRUM
        pf_signal[i]=(int8_t)value;
#endif
        if(i<20u) {
            pf_wave[i]=(int8_t)((int)ring[(pf_anchor+studio_pf_offsets[i])&(RING-1)]-16);
#ifdef STUDIO_PF_CHANNELS
            for(unsigned c=0;c<4u;++c) {
                value=studio_channels[(pf_channel_anchor+studio_pf_channel_offsets[i])&31u][c];
                pf_track[i][c]=(int8_t)value;
                magnitude=pf_abs(value);
                if(magnitude>pf_channel_peak[c]) pf_channel_peak[c]=(uint8_t)magnitude;
            }
#endif
        }
        if(++pf_index==PF_CAPTURE) {
            if(pf_peak>=pf_envelope) pf_envelope=pf_peak;
            else if(pf_envelope>=3u) pf_envelope-=3u;
            else pf_envelope=0;
            pf_index=0;
#ifdef STUDIO_PF_SPECTRUM
            pf_bin=0; pf_real=pf_imag=0; pf_state=PF_DFT;
#else
            pf_state=PF_CLEAR;
#endif
        }
        return;
    }
#ifdef STUDIO_PF_SPECTRUM
    if(pf_state==PF_DFT) {
        for(unsigned n=0;n<2u;++n) {
            unsigned angle=(pf_index*pf_bins[pf_bin])&63u;
            int value=pf_signal[pf_index++];
            pf_real+=value*studio_pf_cos[angle];
            pf_imag+=value*studio_pf_cos[(angle+16u)&63u];
        }
        if(pf_index==PF_CAPTURE) {
            unsigned amp=(pf_abs(pf_real)+pf_abs(pf_imag))>>8;
            pf_spectrum[pf_bin++]=(uint8_t)(amp>32u?32u:amp);
            pf_index=0; pf_real=pf_imag=0;
            if(pf_bin==8u) pf_state=PF_CLEAR;
        }
        return;
    }
#endif
    if(pf_state==PF_CLEAR) {
        uint32_t bits=pf_meter_row(pf_index);
        uint8_t *dest=pf_image[pf_front^1u][pf_index++];
        dest[0]=(uint8_t)bits;
        dest[1]=(uint8_t)(bits>>8);
        dest[2]=(uint8_t)(bits>>16);
        if(pf_index==PF_ROWS) {
            pf_index=0;
#if STUDIO_PF_SCOPES
            pf_scope=pf_column=0;
            pf_state=PF_TRACE;
#else
            pf_state=PF_READY;
#endif
        }
        return;
    }
#if STUDIO_PF_SCOPES
    if(pf_state==PF_TRACE) {
        pf_trace_column();
        return;
    }
    if(pf_state==PF_PAINT) {
        unsigned row=pf_index++;
        unsigned effect=studio_pf_rows[row][0];
        if(effect>=1u && effect<=3u && studio_pf_rows[row][1]) {
            uint8_t (*image)[3]=pf_image[pf_front^1u];
            for(unsigned reg=0;reg<3u;++reg) image[row][reg]^=image[row-1u][reg];
        }
        if(pf_index==PF_ROWS) pf_state=PF_READY;
    }
#endif
}
#endif
