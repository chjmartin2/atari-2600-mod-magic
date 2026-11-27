#include <stdint.h>
#include "raster.h"

extern int music_open(void);
#ifdef ORIGINAL_HARMONY_FLASH
/* The complete original-Harmony song is already in cartridge flash. */
static inline unsigned music_error(void) { return 0; }
#else
extern unsigned music_next(void),music_source(void),music_error(void);
#endif
extern void music_block(uint8_t *out,unsigned count);
extern void switch_task(uint32_t **out,uint32_t **in);
#define DISPLAY ((volatile uint8_t*)0x40000800)
#define POINTER ((volatile uint32_t*)0x40000098)
#define INCREMENT ((volatile uint32_t*)0x40000124)
#ifndef ENCORE_SPRITE_SCOPE
#define ENCORE_SPRITE_SCOPE 0
#endif
#if defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
enum { RING=512, WATER=400 };
#else
enum { RING=1024, WATER=832 };
#endif
#ifdef ENCORE_CALIBRATION
uint8_t ring[RING];
uint32_t active;
uint16_t cal_scope_storage[300];
#else
static uint8_t ring[RING];
#endif
static volatile uint32_t produced,played;
#ifdef ENCORE_CALIBRATION
static uint32_t ticks,line_no;
#else
static uint32_t ticks,active,line_no;
#endif
#include "scope_assets.h"
#ifdef REVIEW_PLAYFIELD
uint32_t review_taps[64];
#include "review_playfield.h"
#endif
#ifdef FINE_SPRITES
#include "fine_raster.h"
static FineRaster fine_screen;
uint32_t fine_taps[RING/16];
#endif
#ifdef GALLERY_SCOPE_GRID
#include "scope_grid.h"
#elif defined(GALLERY_WIDE)
#include "wide_gallery.h"
#elif defined(ENCORE_GALLERY)
#include "gallery.h"
#elif defined(LOWER_SCENE)
/* At the lower rates the 6507 reads its artwork directly from program flash. */
static inline void classic_line(unsigned line) { (void)line; }
#elif defined(ORIGINAL_PLAYFIELD)
#include "original_playfield.h"
#elif defined(ENCORE_CLASSIC)
#include "classic_scope.h"
#elif defined(STUDIO_FULL_PLAYFIELD)
#include "studio_playfield.h"
#else
#include "scope.h"
#endif
#ifdef ENCORE_CALIBRATION
#include "calibration_plan.h"
static unsigned cal_phase,cal_field,cal_clear_words;
void cal_pf_init(void);
void cal_pf_frame(void);
void cal_pf_build(unsigned line,unsigned start,unsigned fill);
unsigned cal_pf_read(unsigned row,unsigned reg);
unsigned calibration_voices(void) { return cal_voices[cal_phase]; }
#endif
static volatile uint32_t underflows;
static uint32_t slice_start, checkpoints, slice_limit;
#ifdef GALLERY_ECHO
static uint32_t echo_short_limit, echo_long_limit;
#endif
#define MMIO(a) (*(volatile uint32_t *)(a))
#define TIMER1_TC MMIO(0xe0008008u)
#ifndef PLAYER_SLICE_TICKS
#if defined(ORIGINAL_HARMONY_FLASH)
extern const unsigned original_slice_ticks;
#define PLAYER_SLICE_TICKS original_slice_ticks
#elif defined(LOWER_SCENE)
/* Leave the final visible callback time for the horizontal-blank wait. */
#ifdef REVIEW_PLAYFIELD
#define PLAYER_SLICE_TICKS 1400u
#elif defined(FINE_SPRITES)
#define PLAYER_SLICE_TICKS 2000u
#else
#define PLAYER_SLICE_TICKS 620u
#endif
#elif defined(GALLERY_SCOPE_GRID)
/* Blank pairs stay in RIOT through P24 while the next band is prepared. */
#define PLAYER_SLICE_TICKS 3700u
#elif defined(GALLERY_ECHO)
/* The two-mask kernel reads the next PF2 in late Q to set up the scope line. */
#define PLAYER_SLICE_TICKS 2210u
#define ECHO_LATE_SLICE_TICKS 2700u
#elif defined(GALLERY_SCOPE) || defined(GALLERY_ROAD)
/* Budget the live scope capture and edge accumulator on its busiest pair. */
#define PLAYER_SLICE_TICKS 2580u
#elif defined(ENCORE_GALLERY)
#define PLAYER_SLICE_TICKS 2770u
#elif defined(CLASSIC_CUE_COUNT)
/* Allow the four-bar updates and the return to the bus watcher to finish. */
#define PLAYER_SLICE_TICKS 840u
#elif ENCORE_RATE == 4
#define PLAYER_SLICE_TICKS 1090u
#else
#define PLAYER_SLICE_TICKS 1050u
#endif
#endif
static uint32_t *kernel_sp,*music_sp;
#if ENCORE_SPRITE_SCOPE
static uint16_t sprite_jump;
#if ENCORE_RATE == 4
static uint8_t title_bytes[16][6];
#endif
static uint8_t sprite_motion[2], draw_stripes;
static inline uint32_t stream_at(const void *p) {
    return ((uint32_t)(uintptr_t)p-(uint32_t)(uintptr_t)DISPLAY)<<16;
}
static inline unsigned special_line(unsigned line) {
#if ENCORE_RATE == 4
    /* Alternate full-width glyph rows in the two fields. The second word
       changes parity so both fields cost exactly five drawing callbacks. */
    unsigned title=line-52u<=20u && !(line&1u) && line!=62 &&
                   (((line>>1)&1u) ^ (line>=64))==scope_field;
#ifdef ENCORE_CALIBRATION
    return title || (cal_mode[cal_phase]==CAL_SPRITE &&
                     (line==30 || (line-116u<=94u && !(line&1u) &&
                        (draw_stripes==2 || (draw_stripes && !(line&3u))))));
#elif defined(STUDIO_PLAYFIELD_ZONES)
    return title;
#else
    return title || line==30 || (line-116u<=94u && !(line&1u) &&
                        (draw_stripes==2 || (draw_stripes && !(line&3u))));
#endif
#elif ENCORE_RATE == 2
    return line==30 || (line-116u<=94u && !(line&1u) &&
                        (draw_stripes || !(line&3u)));
#else
    return line==30 || (line-116u<=94u && !(line&1u));
#endif
}
#endif
enum { MUSIC_STACK_BYTES=704 };
static uint32_t music_stack[MUSIC_STACK_BYTES/sizeof(uint32_t)] __attribute__((aligned(8)));
extern uint32_t bss_begin,bss_end;

static void pause_task(void) { switch_task(&music_sp,&kernel_sp); }
#ifdef ENCORE_REFILL_PROBE
#include "encore_refill_probe.h"
#endif
void hsd_checkpoint(void) {
    /* Timer 0 belongs to the CDFJ+ dispatcher. Timer 1 measures work
       inside this callback. The counter limit also bounds a stopped timer. */
    if (TIMER1_TC-slice_start >= slice_limit || ++checkpoints >= 16u) {
#ifdef ENCORE_REFILL_PROBE
        ++refill_counts[refill_activity];
        if(checkpoints>=16u) ++refill_counts[REFILL_QUOTA];
#endif
        pause_task();
    }
}

static void produce(void) {
    if(music_open()) {
        for (;;) {
            if (produced-played>RING-16) { pause_task(); continue; }
            /* Aligned 16-sample writes never straddle this power-of-two ring.
               Publish a block only when every voice contributed its samples. */
            music_block(&ring[produced&(RING-1)],16);
            if(music_error()) break;
            produced+=16;
            hsd_checkpoint();
        }
    }
    for(;;) pause_task();
}

static void initialize(void) {
    /* Reset is explicit. The 6507 writes the mailbox before the first call. */
    for (unsigned i=0;i<11;i++) { POINTER[i]=(i+1)<<16; INCREMENT[i]=0; }
    /* All large arrays are written before use. No multi-KiB clear during
       a timed scanline. The first callback takes place before VSYNC starts. */
    for (uint32_t *p=&bss_begin;p<&bss_end;p++) *p=0;
    MMIO(0xe01fc0c4u) |= 1u<<2; /* Timer 1 peripheral clock */
    MMIO(0xe0008004u)=2; MMIO(0xe000800cu)=0;
    MMIO(0xe0008014u)=0; MMIO(0xe0008070u)=0;
    TIMER1_TC=0; MMIO(0xe0008004u)=1;
    unsigned apb=MMIO(0xe01fc100u)&3u;
    slice_limit=PLAYER_SLICE_TICKS>>(apb==1?0:apb==2?1:2);
#ifdef GALLERY_ECHO
    echo_short_limit=slice_limit;
#ifdef ECHO_LATE_SLICE_TICKS
    echo_long_limit=ECHO_LATE_SLICE_TICKS>>(apb==1?0:apb==2?1:2);
#else
    echo_long_limit=slice_limit; /* Respect an explicit physical-fit retry budget. */
#endif
#endif
    uint32_t *top=music_stack+sizeof(music_stack)/sizeof(*music_stack);
    music_sp=top-9;
    music_sp[8]=(uint32_t)(uintptr_t)produce;
    DISPLAY[0]=0; DISPLAY[1]=8; DISPLAY[2]=8; DISPLAY[3]=0x84; DISPLAY[4]=0;
    DISPLAY[5]=8; DISPLAY[6]=8;
#ifdef STUDIO_FULL_PLAYFIELD
    DISPLAY[7]=2; DISPLAY[8]=0;
#endif
    DISPLAY[10]=2; /* VSYNC on the first scanline */
#ifdef REVIEW_PLAYFIELD
    reset_streams();
#endif
#ifdef ENCORE_CLASSIC
    DISPLAY[7]=2; DISPLAY[8]=0;
#else
    scope_initialize();
#endif
#ifdef ENCORE_CALIBRATION
    cal_pf_init();
    cal_field=~0u;
#endif
#ifdef STUDIO_CONTINUOUS
    for (unsigned stream=12; stream<=14; stream++) {
        POINTER[stream]=stream<<16;
        INCREMENT[stream]=0;
    }
#endif
#if defined(ORIGINAL_HARMONY_FLASH) && !defined(ORIGINAL_PLAYFIELD)
    raster_initialize();
#endif
#if ENCORE_SPRITE_SCOPE && ENCORE_RATE == 4
    /* DS12 streams a complete left/right row in the order the beam needs. */
    for(unsigned r=0;r<16;++r)
        for(unsigned i=0;i<6;++i) title_bytes[r][i]=encore_title[16*i+r];
#endif
#if ENCORE_SPRITE_SCOPE
    INCREMENT[12]=INCREMENT[13]=0x100;
    draw_stripes=1;
#if ENCORE_RATE == 2
    POINTER[14]=stream_at(&draw_stripes);
    INCREMENT[14]=0;
#endif
#endif
#if ENCORE_RATE == 4
#if ENCORE_SPRITE_SCOPE || defined(STUDIO_FULL_PLAYFIELD) || defined(ENCORE_CLASSIC)
    DISPLAY[1]=(RASTER_VSYNC<<5)|16;
#else
    DISPLAY[1]=(RASTER_IDLE<<5)|16;
#endif
    DISPLAY[5]=16;
    DISPLAY[11]=0;
#ifdef ENCORE_GALLERY
    gallery_init();
#endif
#endif
}
#ifndef ENCORE_CLASSIC
#ifdef ENCORE_CALIBRATION
/* A bold phase number on both fields. Cameras that keep only one field still
   record a readable phase ID. Its PF1 byte is held for four scanlines. */
static unsigned cal_badge_line(unsigned line) { return line-80u<=20u && !(line&3u); }
static unsigned display_slot(unsigned line,unsigned *row) {
    if(cal_badge_line(line)) return RASTER_PF1;
    return raster_slot(line,row);
}
#elif defined(STUDIO_FULL_PLAYFIELD)
enum { PF_COLOR_LINE=STUDIO_PF_TITLE?75:34, PF_FIRST_LINE=41+36*STUDIO_PF_TITLE };
static unsigned display_slot(unsigned line,unsigned *row) {
    if(STUDIO_PF_TITLE && line-41u<33u) {
        if(row) *row=(line-41u)/3u+2u;
        return RASTER_PF0+(line-41u)%3u;
    }
    if(line-PF_COLOR_LINE<2u) return line==PF_COLOR_LINE?RASTER_COLOR_LEFT:RASTER_COLOR_RIGHT;
    if(line-36u<3u) return RASTER_PF0+(line-36u);
    if(line>=PF_FIRST_LINE && line<232u) {
        unsigned reg=(line-41u)&3u;
        return reg<3u?RASTER_PF0+reg:RASTER_IDLE;
    }
    if(line==0 || line==3) return RASTER_VSYNC;
    if(line==40 || line==232) return RASTER_VBLANK;
    if(STUDIO_PF_TITLE && line-34u<2u) return line==34?RASTER_COLOR_LEFT:RASTER_COLOR_RIGHT;
    return RASTER_IDLE;
}
#else
#define display_slot raster_slot
#endif
static void raster_value(unsigned line) {
#ifdef STUDIO_FULL_PLAYFIELD
    DISPLAY[7]=line<3u?2:0;
    DISPLAY[8]=line>=232u || line<40u?2:0;
    if(STUDIO_PF_TITLE && line-34u<2u) {
        DISPLAY[10]=line-34u==scope_field?encore_colors[scope_color_phase][6]:0;
        return;
    }
    if(line-PF_COLOR_LINE<2u) {
        DISPLAY[10]=music_error()?0x46:encore_colors[scope_color_phase][16];
        return;
    }
    if(line-36u<3u) { DISPLAY[10]=0; return; }
    if(line>=PF_FIRST_LINE && line<232u) {
        unsigned row=(line-41u)>>2, reg=(line-41u)&3u;
        DISPLAY[10]=reg<3u?pf_image[pf_front][row][reg]:0;
        return;
    }
    unsigned row, slot=display_slot(line,&row);
    if(slot>=RASTER_PF0 && slot<=RASTER_PF2) {
        unsigned reg=slot-RASTER_PF0;
        DISPLAY[10]=encore_title[(scope_field*3u+reg)*16u+row];
    }
#else
#ifdef ENCORE_CALIBRATION
    if(cal_badge_line(line)) {
        DISPLAY[10]=line==100u ? 0 : cal_badges[cal_phase][(line-80u)>>2];
        return;
    }
#endif
#ifdef STUDIO_CONTINUOUS
    if (line-116u <= 96u) {
        unsigned offset=((line-116u)>>2)*3;
        DISPLAY[12]=(uint8_t)shown_scope[offset];
        DISPLAY[13]=(uint8_t)shown_scope[offset+1];
        DISPLAY[14]=(uint8_t)shown_scope[offset+2];
        return;
    }
#endif
    unsigned row, slot=raster_slot(line,&row);
    if(slot>=RASTER_PF0 && slot<=RASTER_PF2) {
        unsigned reg=slot-RASTER_PF0, value=0;
        if(row<RASTER_SCOPE_BASE)
            value=encore_title[(scope_field*3+reg)*16+row];
#if !ENCORE_SPRITE_SCOPE
        else if(row<RASTER_CLEAR)
            value=shown_scope[(row-RASTER_SCOPE_BASE)*3+reg]>>(scope_field*8);
#elif defined(STUDIO_FULL_PLAYFIELD)
        /* Any unused legacy raster slots before the full-screen picture are blank. */
#elif defined(STUDIO_PLAYFIELD_ZONES)
        else if(row<RASTER_CLEAR)
            value=(uint8_t)shown_scope[(row-RASTER_SCOPE_BASE)*3+reg];
#elif defined(ENCORE_CALIBRATION)
        else if(row<RASTER_CLEAR && cal_mode[cal_phase]==CAL_PLAYFIELD)
            value=cal_pf_read(row-RASTER_SCOPE_BASE,reg);
#endif
        DISPLAY[10]=(uint8_t)value;
    } else if(slot==RASTER_COLOR_LEFT || slot==RASTER_COLOR_RIGHT) {
#if !ENCORE_SPRITE_SCOPE || ENCORE_RATE != 4
        unsigned field=(slot==RASTER_COLOR_RIGHT);
#endif
        unsigned color=encore_colors[scope_color_phase][row];
        if(music_error()) color=0x46;
#ifdef ENCORE_CALIBRATION
        else color=cal_colors[cal_phase];
#endif
#if ENCORE_SPRITE_SCOPE && ENCORE_RATE == 4
        DISPLAY[10]=(uint8_t)color;
#else
        DISPLAY[10]=(field==scope_field || (ENCORE_SPRITE_SCOPE && row==RASTER_SCOPE_BASE)
#ifdef STUDIO_CONTINUOUS
                     || row==RASTER_SCOPE_BASE
#endif
                    )?(uint8_t)color:0;
#endif
    } else if(slot==RASTER_VSYNC || slot==RASTER_VBLANK) {
        DISPLAY[10]=slot==RASTER_VSYNC?(line==0?2:0):(uint8_t)row;
#if ENCORE_SPRITE_SCOPE && ENCORE_RATE == 4
    } else {
        /* In sprite mode tag six jumps to ROM. An ordinary idle line repeats
           the current VSYNC state to leave the picture and the DAC alone. */
        DISPLAY[10]=line<3?2:0;
#endif
    }
#endif
}
#endif /* legacy raster */
static inline void dac(unsigned slot,unsigned level) {
    DISPLAY[slot]=(uint8_t)(level>>1);
    DISPLAY[slot+1]=(uint8_t)((level+1)>>1);
}
#if ENCORE_SPRITE_SCOPE
static void sprite_streams(unsigned line) {
    if(line==30) {
        sprite_motion[0]=scope_field?0x90:0x10;
        sprite_motion[1]=scope_field?0x80:0x00;
        POINTER[12]=stream_at(sprite_motion);
        sprite_jump=0xf640;
#if ENCORE_RATE == 4
    } else if(line<80) {
        POINTER[12]=stream_at(title_bytes[(line-48)>>1]);
        sprite_jump=0xf6c0;
#endif
    }
#ifndef STUDIO_PLAYFIELD_ZONES
    else {
        POINTER[12]=stream_at(scope_sprite_row((line-116u)>>2));
        sprite_jump=scope_field?0xf600:0xf680;
    }
#endif
    POINTER[13]=12u<<16;
#if ENCORE_RATE == 4
    POINTER[33]=stream_at(&sprite_jump);
#endif
}
#endif
static inline void service_music(void) {
    checkpoints=0;
    slice_start=TIMER1_TC;
    switch_task(&kernel_sp,&music_sp);
}
#ifdef ENCORE_DEADLINE_PROBE
#include "deadline_probe.h"
#endif
__attribute__((section(".entry"),used))
void cart_entry(void) {
#ifdef ENCORE_DEADLINE_PROBE
    uint32_t probe_start=TIMER1_TC;
#endif
#if defined(ORIGINAL_HARMONY_FLASH) || defined(ENCORE_CALIBRATION) || defined(STUDIO_FULL_PLAYFIELD) || defined(CLASSIC_CUE_COUNT) || defined(ENCORE_GALLERY) || defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
    /* Count all variable display work in the same deadline as decoding. */
    uint32_t callback_start=TIMER1_TC;
#endif
    if (DISPLAY[0]==0xA7) { initialize(); return; }
#if ENCORE_RATE == 4 || defined(LOWER_SCENE)
    /* FAT discovery and the initial cache fill can take longer than a
       half-line. The 6507 uses ordinary cartridge calls until DS10 is set. */
    if (!DISPLAY[11]) {
#ifdef ENCORE_DEADLINE_PROBE
        if(cartridge_selected()) pin_check |= 1;
#endif
        service_music();
        if (produced>=WATER || music_error()) DISPLAY[11]=1;
#ifdef ENCORE_REFILL_PROBE
        if(DISPLAY[11]) refill_reset_window();
#endif
        return;
    }
#endif
#if defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
    ticks+=2;
    unsigned line=line_no+2;
    if(line>=262u)line-=262;
    enum { used=ENCORE_RATE };
#elif defined(ENCORE_GALLERY)
    ticks+=2;
    unsigned line=line_no+2;
    if(line>=262u) line-=262;
#ifdef GALLERY_SCOPE_GRID
    unsigned streamed=grid_burst(line);
    unsigned used=4+streamed;
    ticks+=streamed/2;
#else
    enum { used=4, streamed=0 };
#endif
#else
    ++ticks;
    unsigned line=line_no+1;
    if(line==262u) line=0;
    unsigned used=ENCORE_RATE==4?2u:ENCORE_RATE==2?1u:!(line&1);
#endif
    line_no=line;
    unsigned start=played, fill=produced-start;
#ifdef GALLERY_SCOPE_GRID
    line_no+=streamed/2;
    if(streamed) grid_audio(start+1,active && fill>=used);
#endif
#ifdef ENCORE_REFILL_PROBE
    if(refill_done) {
        DISPLAY[5]=16;
        DISPLAY[1]=(uint8_t)(16 | ((classic_slots[line==261?0:line+1]&7u)<<5));
        refill_display(line);
        if(!line) refill_field_boundary();
        return;
    }
    if(fill<refill_low) refill_low=fill;
#endif
#ifdef ENCORE_DEADLINE_PROBE
    probe_begin(line,probe_start);
    if(probe_phase!=1) {
        /* Isolated pilot and known Thumb work; keep the real two-sample DAC and beam schedule. */
        DISPLAY[5]=(ticks&16u)?24:8;
        DISPLAY[1]=(uint8_t)(((ticks&8u)?22:10) | ((classic_slots[line==261?0:line+1]&7u)<<5));
        probe_display(line);
        probe_end(line,probe_start);
        return;
    }
#endif
    if (!active && fill>=WATER) active=1;
#if ENCORE_SPRITE_SCOPE
    /* A sprite/setup line runs entirely in cartridge ROM. Queue its audio
       and the following recovery line during the one preceding ARM call. */
    unsigned special=special_line(line);
#if ENCORE_RATE == 4 && !defined(ORIGINAL_HARMONY_FLASH)
    unsigned visual_start=special?TIMER1_TC:0;
#endif
    unsigned extra=(ENCORE_RATE==4?2u:ENCORE_RATE==2?1u:0u)*special;
    if(special) {
        sprite_streams(line);
#if ENCORE_RATE == 4
        unsigned ready=active && fill>=4;
        dac(12,ready?ring[start&(RING-1)]:16);
        dac(14,ready?ring[(start+1)&(RING-1)]:16);
#elif ENCORE_RATE == 2
        dac(12,active && fill>=2?ring[(start+1)&(RING-1)]:16);
#endif
    }
#else
    enum { extra=0 };
#endif
    if (active && fill>=used+extra) {
#if ENCORE_RATE == 4
        /* RIOT plays the queued midpoint first, then the following line's
           first pair while the cartridge computes its next samples. */
#ifdef ENCORE_GALLERY
        unsigned mid=ring[start&(RING-1)], first=ring[(start+streamed+1)&(RING-1)];
        DISPLAY[1]=mid>>1; DISPLAY[2]=(mid+1)>>1;
        DISPLAY[3]=first>>1; DISPLAY[4]=(first+1)>>1;
        DISPLAY[5]=ring[(start+streamed+2)&(RING-1)]; DISPLAY[6]=ring[(start+streamed+3)&(RING-1)];
#else
        DISPLAY[5]=ring[(start+extra)&(RING-1)];
        DISPLAY[1]=ring[(start+extra+1)&(RING-1)];
#endif
#else
        if(used) dac(1,ring[start&(RING-1)]);
#if (defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)) && ENCORE_RATE==2
        dac(3,ring[(start+1)&(RING-1)]);
#endif
#endif
        played=start+used+extra;
    } else if(active) ++underflows;
#ifdef ENCORE_GALLERY
    gallery_line(line);
#elif defined(ENCORE_CLASSIC)
    classic_line(line);
#ifdef ENCORE_REFILL_PROBE
    refill_display(line);
#endif
#ifdef ENCORE_DEADLINE_PROBE
    probe_display(line);
#endif
#else
#ifdef STUDIO_FULL_PLAYFIELD
    /* Publish only after the visible picture, away from the sync edge. */
    if(line==238u) scope_frame_boundary();
#else
    if(!line) {
        scope_frame_boundary();
#ifdef ENCORE_CALIBRATION
        if (++cal_field==CAL_PHASE_FRAMES && cal_phase+1<CAL_PHASES) {
            cal_field=0;
            ++cal_phase;
            cal_clear_words=0;
            if (cal_mode[cal_phase]==CAL_PLAYFIELD) cal_pf_init();
            else if (cal_mode[cal_phase]==CAL_SPRITE) scope_initialize();
        }
        if (cal_mode[cal_phase]==CAL_PLAYFIELD) cal_pf_frame();
#endif
    }
#endif
#ifdef ENCORE_CALIBRATION
    if (!cal_field && line-1u<16u)
        for(unsigned col=0;col<6;++col) title_bytes[line-1][col]=cal_titles[cal_phase][(line-1)*6+col];
    if (!cal_field) {
        for(unsigned i=0;i<4 && cal_clear_words<300u;++i)
            cal_scope_storage[cal_clear_words++]=0;
    } else if (cal_mode[cal_phase]==CAL_PLAYFIELD) cal_pf_build(line,start,fill);
    else if (cal_mode[cal_phase]==CAL_SPRITE) scope_build(line,start,fill);
#else
    scope_build(line,start,fill);
#endif
#if ENCORE_SPRITE_SCOPE
    if(special) {
        line_no=++line;
        ++ticks;
#ifdef ENCORE_CALIBRATION
        if (cal_field && cal_mode[cal_phase]==CAL_PLAYFIELD) cal_pf_build(line,start+used,fill>=used?fill-used:0);
        else if (cal_field && cal_mode[cal_phase]==CAL_SPRITE) scope_build(line,start+used,fill>=used?fill-used:0);
#else
        scope_build(line,start+used,fill>=used?fill-used:0);
#endif
    }
#if ENCORE_RATE == 4
    /* Two lit lines per row with a full audio FIFO, one while recovering,
       or all stripe callbacks back to the mixer during a slow SD read. */
#if defined(ENCORE_CALIBRATION)
    if(line==114) draw_stripes=cal_dense[cal_phase]?2u:fill>=640 ? 1u+(fill>=960) : 0u;
#elif defined(STUDIO_EMPTY_BAND) || defined(STUDIO_PLAYFIELD_ZONES)
    draw_stripes=0;
#else
    if(line==114) draw_stripes=fill>=640 ? 1u+(fill>=960) : 0u;
#endif
#elif ENCORE_RATE == 2
    if(line==114) draw_stripes=fill>=960;
#endif
#endif
    raster_value(line);
#endif /* ENCORE_CLASSIC */
#if ENCORE_RATE == 4 && !defined(ENCORE_GALLERY)
    unsigned next=(line==261)?0:line+1;
#ifdef ENCORE_CLASSIC
    unsigned tag=classic_slots[next]&7u;
#else
    unsigned tag=display_slot(next,0);
#if ENCORE_SPRITE_SCOPE
    if(special_line(next)) tag=RASTER_IDLE;
    else if(tag==RASTER_IDLE) tag=RASTER_VSYNC;
#endif
#endif
    DISPLAY[1]=(DISPLAY[1]&31u)|(tag<<5);
#endif
#ifdef LOWER_SCENE
    /* line counts the callback after the current DAC write. The longest
       visible row setup never shares its remaining cycles with an SD read. */
#ifdef REVIEW_PLAYFIELD
    review_line(line,start,fill);
    unsigned budget=slice_limit;
    if(line<42 || line>232){
        if(line<6 || line>=258 || (line>=36 && line<=40) || line==234)return;
        budget=3350; /* Overscan and vertical blank execute from RIOT across two lines. */
    }
    if(fill<RING-16 && !music_error() && TIMER1_TC-callback_start<budget){
        unsigned full=slice_limit;slice_limit=budget;
        checkpoints=0;slice_start=callback_start;switch_task(&kernel_sp,&music_sp);
        slice_limit=full;
    }
    return;
#elif defined(FINE_SPRITES)
    if(line==2)fine_streams(&fine_screen);
    /* The image kernel executes from RIOT during visible calls. Setup and sync
       calls still execute from ROM and have shorter bus deadlines. */
    if(line>=60 && line<=218){
        fine_step(&fine_screen,FINE_MODE,(int)ring[start&(RING-1)]-16,fine_taps[(start&(RING-1))>>4]);
    }else{
        /* Ordinary blank pairs call from cartridge ROM. Avoid entry, position,
           and loop-exit lines, and budget their shorter synchronous interval. */
        if(line<8 || (line>=34 && line<=40) || (line>=54 && line<=60) ||
           (line>=218 && line<=222) || (line>=232 && line<=238) || line>=258)return;
        if(fill<RING-16 && !music_error()) {
            unsigned visible_limit=slice_limit;
            slice_limit=visible_limit>>1;
            checkpoints=0;slice_start=callback_start;switch_task(&kernel_sp,&music_sp);
            slice_limit=visible_limit;
        }
        return;
    }
    if(fill<RING-16 && !music_error() && TIMER1_TC-callback_start<slice_limit){
        checkpoints=0;slice_start=callback_start;switch_task(&kernel_sp,&music_sp);
    }
    return;
#else
    unsigned visible=line-41u;
#ifdef LOWER_EXTRA_REFILL
        /* The 7.85 kHz color-only line can host a second short producer slice. */
    if(visible<192u && !(6u & (1u<<(visible%4u)))) return;
    if(line<13 || line==233) return;
#else
    if(visible<192u) {
        if(ENCORE_RATE==1 ? (visible&3u)!=2u : (visible%6u!=3u && visible%6u!=4u)) return;
    } else if(line<13 || line==233) return;
#endif
#endif
#endif
    if(fill<RING-16 && !music_error()) {
#if (ENCORE_SPRITE_SCOPE && ENCORE_RATE == 4) || defined(STUDIO_FULL_PLAYFIELD) || defined(CLASSIC_CUE_COUNT) || defined(ENCORE_GALLERY)
        /* Charge variable display setup to the same timer slice as the ensuing mix. */
        checkpoints=0;
#ifdef GALLERY_ECHO
        slice_limit=echo_late_bus?echo_long_limit:echo_short_limit;
#endif
#if defined(STUDIO_FULL_PLAYFIELD)
        /* Once the picture is held, let the audio producer use its full slice. */
        slice_start=fill>=PF_WATER?callback_start:TIMER1_TC;
#elif defined(ORIGINAL_HARMONY_FLASH) || defined(CLASSIC_CUE_COUNT) || defined(ENCORE_GALLERY)
        slice_start=callback_start;
#else
        slice_start=special?visual_start:TIMER1_TC;
#endif
        switch_task(&kernel_sp,&music_sp);
#else
        service_music();
#endif
    }
#ifdef ENCORE_DEADLINE_PROBE
    probe_end(line,probe_start);
#endif
#ifdef ENCORE_REFILL_PROBE
    if(!line) refill_field_boundary();
#endif
#ifdef ENCORE_CALIBRATION
    /* Probe ordinary and sprite callbacks on three scanlines per fourth field.
       The load includes work already done by this callback. Sparse probes keep
       the reference tone and phase labels usable even above the bus deadline. */
    unsigned target=cal_wait[cal_phase];
    if(target && !(cal_field&3u) && (line==100u || line==147u || line==197u)) {
        for(unsigned n=0;n<1024u && TIMER1_TC-callback_start<target;++n) {}
    }
#endif
}
