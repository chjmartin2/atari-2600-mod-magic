/* Connected waveform sampled from the audio that the TIA is about to play. */
#ifndef ENCORE_SCOPE_H
#define ENCORE_SCOPE_H

#include <stdint.h>
#include "scope_assets.h"

#ifndef ENCORE_SCOPE_GAIN
#define ENCORE_SCOPE_GAIN 4
#endif
#ifndef STUDIO_SCOPE_CENTER
#define STUDIO_SCOPE_CENTER 12
#endif
#ifndef STUDIO_SCOPE_COLUMNS
#define STUDIO_SCOPE_COLUMNS 96
#define STUDIO_SCOPE_X 0
#define STUDIO_SCOPE_FIRST_ROW 0
#define STUDIO_SCOPE_LAST_ROW 23
#endif
#if defined(STUDIO_CONTINUOUS) || defined(STUDIO_PLAYFIELD_ZONES)
enum { SCOPE_POINTS=20, SCOPE_ROWS=24, SCOPE_WORDS=(SCOPE_ROWS+1)*3 };
#elif ENCORE_SPRITE_SCOPE
enum { SCOPE_POINTS=STUDIO_SCOPE_COLUMNS, SCOPE_ROWS=24, SCOPE_WORDS=(SCOPE_ROWS+1)*6 };
#else
enum { SCOPE_POINTS=40, SCOPE_ROWS=24, SCOPE_WORDS=(SCOPE_ROWS+1)*3 };
#endif
#ifdef ENCORE_CALIBRATION
extern uint16_t cal_scope_storage[300];
#define SCOPE_IMAGE(i) (cal_scope_storage+(i)*SCOPE_WORDS)
#else
#ifdef STUDIO_PLAYFIELD_ZONES
static uint16_t scope_images[3][SCOPE_WORDS];
#else
static uint16_t scope_images[2][SCOPE_WORDS];
#endif
#define SCOPE_IMAGE(i) scope_images[i]
#endif
#ifdef STUDIO_PLAYFIELD_ZONES
static uint16_t *spare_scope;
#endif
static uint16_t *shown_scope, *drawing_scope;
static uint8_t scope_phase, scope_field, scope_color_phase, scope_color_frames;
static uint8_t captured_points, capture_line, previous_height, trigger_level;
#if defined(STUDIO_SPRITE_EFFECT) || defined(STUDIO_ZONE_STAMPS)
static uint8_t studio_peak;
#endif
#if !ENCORE_SPRITE_SCOPE || defined(STUDIO_PLAYFIELD_ZONES)
static const uint8_t pf_bit[20] __attribute__((section(".encore_tables"))) = {
    16,32,64,128,128,64,32,16,8,4,2,1,1,2,4,8,16,32,64,128
};
#endif

/* At the original scope gain of four, ten nominal DAC steps span the
   display. Lower gains retain the headroom of the source project. */
#define HEIGHT(v) (STUDIO_SCOPE_CENTER+(((16-(v))*5*ENCORE_SCOPE_GAIN)>>3))
#define CLIPPED(v) (HEIGHT(v)<STUDIO_SCOPE_FIRST_ROW?STUDIO_SCOPE_FIRST_ROW:HEIGHT(v)>STUDIO_SCOPE_LAST_ROW?STUDIO_SCOPE_LAST_ROW:HEIGHT(v))
static const uint8_t level_height[32] __attribute__((section(".encore_tables"))) = {
    CLIPPED(0),CLIPPED(1),CLIPPED(2),CLIPPED(3),CLIPPED(4),CLIPPED(5),CLIPPED(6),CLIPPED(7),
    CLIPPED(8),CLIPPED(9),CLIPPED(10),CLIPPED(11),CLIPPED(12),CLIPPED(13),CLIPPED(14),CLIPPED(15),
    CLIPPED(16),CLIPPED(17),CLIPPED(18),CLIPPED(19),CLIPPED(20),CLIPPED(21),CLIPPED(22),CLIPPED(23),
    CLIPPED(24),CLIPPED(25),CLIPPED(26),CLIPPED(27),CLIPPED(28),CLIPPED(29),CLIPPED(30),CLIPPED(31)
};
#undef HEIGHT
#undef CLIPPED

static void scope_initialize(void) {
    shown_scope=SCOPE_IMAGE(0);
    drawing_scope=SCOPE_IMAGE(1);
#if defined(STUDIO_ZONED) || defined(STUDIO_EMPTY_BAND)
    /* The first finished image supplies the zone contents. */
#elif ENCORE_SPRITE_SCOPE
    for (unsigned field=0;field<2;field++) {
        unsigned at=(field*(SCOPE_ROWS+1)+12)*3;
        shown_scope[at]=shown_scope[at+1]=shown_scope[at+2]=0xffff;
    }
#else
    shown_scope[12*3]=0xf0f0;
    shown_scope[12*3+1]=shown_scope[12*3+2]=0xffff;
#endif
#ifdef STUDIO_PLAYFIELD_ZONES
    spare_scope=SCOPE_IMAGE(2);
    scope_phase=1;
#else
    scope_phase=5;
#endif
    captured_points=255;
}

#if ENCORE_SPRITE_SCOPE && !defined(STUDIO_PLAYFIELD_ZONES)
/* DS12 streams six adjacent GRP bytes. Rows are kept contiguous in each
   field so the 6507 does not need an address calculation in the kernel. */
static inline const uint8_t *scope_sprite_row(unsigned row) {
    return (const uint8_t *)shown_scope+(scope_field*(SCOPE_ROWS+1)+row)*6;
}
#endif

static void scope_frame_boundary(void) {
    scope_field^=1;
    if (++scope_color_frames==16) {
        scope_color_frames=0;
        scope_color_phase=(scope_color_phase+1)&3;
    }
#ifdef STUDIO_PLAYFIELD_ZONES
    scope_phase^=1;
    if (!scope_phase) {
        uint16_t *reusable=drawing_scope;
        if (captured_points==SCOPE_POINTS) {
            reusable=shown_scope;
            shown_scope=drawing_scope;
        }
        drawing_scope=spare_scope;
        spare_scope=reusable;
        captured_points=0;
        trigger_level=16;
#if defined(STUDIO_SPRITE_EFFECT) || defined(STUDIO_ZONE_STAMPS)
        studio_peak=0;
#endif
    }
#else
    if (++scope_phase==6) {
        scope_phase=0;
        captured_points=0;
        trigger_level=16;
#if defined(STUDIO_SPRITE_EFFECT) || defined(STUDIO_ZONE_STAMPS)
        studio_peak=0;
#endif
    } else if (scope_phase==
#ifdef STUDIO_ZONE_STAMPS
               3
#else
               2
#endif
               && captured_points==SCOPE_POINTS) {
        uint16_t *previous=shown_scope;
        shown_scope=drawing_scope;
        drawing_scope=previous;
    }
#endif
}

/* Work on the spare picture. Every capture point comes from the live
   playhead. A rising midpoint crossing stabilizes sustained tones; a quiet
   passage starts unconditionally after 32 lines. The final point is taken
   190 scanlines after the first at all three audio rates (~12.1 ms NTSC). */
static void scope_build(unsigned line, unsigned sample_index, unsigned fill) {
#ifdef STUDIO_EMPTY_BAND
    return;
#endif
#if defined(STUDIO_PLAYFIELD_ZONES)
    if (!scope_phase && line<SCOPE_WORDS)
        spare_scope[line]=0;
    if (scope_phase) {
#ifdef STUDIO_SPRITE_EFFECT
        if (line<SCOPE_WORDS) {
            const uint8_t *word=studio_sprite_frames+(studio_peak>>1)*SCOPE_WORDS*2+line*2;
            drawing_scope[line]=(uint16_t)(word[0] | (word[1]<<8));
        }
#else
        enum { PREFIX_WORDS=(SCOPE_ROWS-1)*3 };
        if(line<PREFIX_WORDS)
            drawing_scope[line+3]^=drawing_scope[line];
#ifdef STUDIO_ZONE_STAMPS
        else if (line-PREFIX_WORDS<SCOPE_WORDS) {
            unsigned index=line-PREFIX_WORDS;
            const uint8_t *word=studio_sprite_frames+(studio_peak>>1)*SCOPE_WORDS*2+index*2;
            drawing_scope[index]|=(uint16_t)(word[0] | (word[1]<<8));
        }
#endif
#endif
        return;
    }
    if (captured_points<SCOPE_POINTS) {
#else
#ifdef STUDIO_ZONE_STAMPS
    if (scope_phase==2 && line<SCOPE_WORDS) {
        const uint8_t *row=studio_sprite_frames+(studio_peak>>1)*SCOPE_WORDS*2+line*2;
        drawing_scope[line]|=(uint16_t)(row[0] | (row[1]<<8));
        return;
    }
#endif
    if (scope_phase==5) {
        if(line<SCOPE_WORDS) drawing_scope[line]=0;
    } else if (scope_phase==1) {
#ifdef STUDIO_SPRITE_EFFECT
        if (line<SCOPE_WORDS) {
            const uint8_t *row=studio_sprite_frames+(studio_peak>>1)*SCOPE_WORDS*2+line*2;
            drawing_scope[line]=(uint16_t)(row[0] | (row[1]<<8));
        }
#elif ENCORE_SPRITE_SCOPE
        /* Prefix the vertical XOR deltas for the two spatial fields. Skip
           the sentinel row and first row at the boundary between fields. */
        if(line<(SCOPE_ROWS-1)*6) {
            unsigned word=line+(line>=(SCOPE_ROWS-1)*3?6:0);
            drawing_scope[word+3]^=drawing_scope[word];
        }
#else
        if(line<(SCOPE_ROWS-1)*3)
            drawing_scope[line+3]^=drawing_scope[line];
#endif
    } else if (!scope_phase && captured_points<SCOPE_POINTS) {
#endif
        unsigned x=captured_points;
        if(x && line!=capture_line) return;
        if(!active || !fill) {
            captured_points=255; /* Keep the last complete trace. */
            return;
        }
        unsigned level=ring[sample_index&(RING-1)];
        if(!x && line<32 && !(trigger_level<16 && level>=16)) {
            trigger_level=level;
            return;
        }
#if defined(STUDIO_SPRITE_EFFECT) || defined(STUDIO_ZONE_STAMPS)
        unsigned peak=level>=16?level-16:16-level;
        if(peak>15) peak=15;
        if(peak>studio_peak) studio_peak=peak;
#endif
#ifdef STUDIO_SPRITE_EFFECT
        capture_line=line+studio_scope_steps[x];
#else
        unsigned y=level_height[level], old=x?previous_height:y;
#if defined(STUDIO_SCOPE_FILL) && STUDIO_SCOPE_FILL
        old=STUDIO_SCOPE_CENTER;
#endif
        unsigned low=old<y?old:y, high=old>y?old:y;
#if ENCORE_SPRITE_SCOPE && !defined(STUDIO_PLAYFIELD_ZONES)
        /* Position each group of eight bits in alternating display fields.
           Example: GRP byte zero supplies columns 0..7 or 8..15. */
        unsigned column=x+STUDIO_SCOPE_X;
        unsigned field=(column>>3)&1;
        unsigned byte=field*(SCOPE_ROWS+1)*6+(column>>4);
        uint8_t *pixels=(uint8_t *)drawing_scope+byte;
        unsigned mask=128u>>(column&7);
        pixels[low*6]^=mask;
        pixels[(high+1)*6]^=mask;
#ifdef STUDIO_SCOPE_WINDOW
        capture_line=line+studio_scope_steps[x];
#else
        capture_line=line+2;
#endif
#else
        unsigned column=x<20?x:x-20;
        unsigned reg=column<4 ? 0 : (column<12?1:2);
        unsigned mask=(unsigned)pf_bit[column]<<(x<20?0:8);
        drawing_scope[low*3+reg]^=mask;
        drawing_scope[(high+1)*3+reg]^=mask;
#ifdef STUDIO_SCOPE_WINDOW
        capture_line=line+studio_scope_steps[x];
#else
        capture_line=line+5-((x&7)==0);
#endif
#endif
        previous_height=y;
#endif
        captured_points=x+1;
    }
}
#endif
