/* One callback feeds two scanlines. The 6507 writes both DACs twice per
   line while executing from RIOT. Art, scanline ink and score stay local. */
static uint16_t scene_pc;
static unsigned scene_tick, scene_pose, scene_speed, ink_origin, scene_base;
static unsigned block_peak, level, held, hold_age;
#ifdef GALLERY_SCOPE
static uint32_t edge[97], outline;
static uint8_t saved_levels[20];
static unsigned sample_origin, sample_ready, last_y;
#if GALLERY_SCOPE == 1
static unsigned first_y;
#endif

static inline void scope_segment(unsigned x,unsigned y,unsigned prev,unsigned thickness) {
    edge[y<prev?y:prev]^=scene_bits[x];
    edge[(y>prev?y:prev)+thickness]^=scene_bits[x];
}

static inline void scope_capture(unsigned x) {
    unsigned s=sample_ready ? ring[(sample_origin+scene_offsets[x])&(RING-1)] : saved_levels[x];
    saved_levels[x]=s;
    int a=(int)s-16;
    unsigned depth=scene_gain[a<0?-a:a];
#if GALLERY_SCOPE == 1
    unsigned y=a<0?48+depth:48-depth;
    if(x) scope_segment(x,y,last_y,1);
    else first_y=y;
#else
    unsigned y=a<0?48+depth/3:48-depth/3;
    scope_segment(x,y,x?last_y:y,2);
#endif
    last_y=y;
}
#endif
#if GALLERY_METER == 1 || GALLERY_METER == 3
/* A 64-sample Goertzel window at 7.85 kHz, one coefficient per field.
   Stage all four bands and publish them together at the picture boundary. */
static int resonator_a,resonator_b;
static uint8_t spectral_band[8], meter_rows[2][16];
static unsigned meter_front;
static inline void spectrum_pair(unsigned p) {
    unsigned count=GALLERY_METER==3 ? 8 : 4;
    unsigned band=(scene_tick-1)&(count-1);
    if(p==39) {
        resonator_a=resonator_b=0;
        if(!(band&3)) meter_front^=1;
    } else if(p-41u<128) {
        int sample=(int)DISPLAY[5]-16;
        int next=sample+((spectral_coef[band]*resonator_a)>>8)-resonator_b;
        resonator_b=resonator_a; resonator_a=next;
    } else if(p==169) {
        int a=resonator_a,b=resonator_b;
        int power=a*a+b*b-((spectral_coef[band]*a)>>8)*b;
#if GALLERY_METER == 1
        static const unsigned char gain_shift[4]=PEAK_GAIN_SHIFTS;
        unsigned bucket=power>0?(unsigned)power>>gain_shift[band]:0;
#else
        unsigned bucket=power>0?(unsigned)power>>8:0;
#endif
        spectral_band[band]=spectral_level[bucket>255?255:bucket];
    } else if((band&3)==3 && p-183u<32) {
        unsigned height=(p-183)>>1, key=0;
        for(unsigned k=0;k<count;++k)
            if(height<spectral_band[k]) key|=1u<<k;
        meter_rows[meter_front^1][height]=key;
    }
}
#endif
#if defined(GALLERY_GRAVITY) || defined(GALLERY_ROAD) || defined(GALLERY_REACTIVE)
#include "bass_detector.h"
#endif
#ifdef GALLERY_GRAVITY
static unsigned gravity_activity, gravity_phase;
/* Integrate the audible mix over four fields. The triangle moves the
   rings between bass attacks, even for a mostly treble arrangement. */
static inline void gravity_picture(void) {
    unsigned speed=gravity_activity>>7;
    gravity_activity=0;
    scene_pose=(scene_pose*2)/3;
    if(speed) {
        gravity_phase=(gravity_phase+4+(speed>24?24:speed))&255;
        unsigned triangle=gravity_phase<=128?gravity_phase:256-gravity_phase;
        unsigned radius=(triangle+8)>>4;
        if(radius>scene_pose) scene_pose=radius;
    }
    if(bass_hit) {
        if(bass_hit>scene_pose) scene_pose=bass_hit;
#if GALLERY_ROTATE
        ink_origin=(ink_origin+6)%192;
#endif
        bass_hit=0;
    }
}
#endif
#ifdef GALLERY_REACTIVE
#include "reactive.h"
#endif
#ifdef GALLERY_ROAD
static uint32_t road_edges[10], road_lines[9], road_profiles[2][ROAD_SPANS];
static unsigned road_front, road_valid, road_origin, road_last, road_power;
static int road_average, road_lift;

static inline void road_picture(void) {
    /* Relative power, in steps of one quarter of the running mean. */
    int power=(int)(road_power>>5), delta=power-road_average;
    int unit=8+(road_average>>2), difference=delta<0?-delta:delta;
    int steps=0;
    if(difference>=4*unit) { steps=4; difference-=4*unit; }
    if(difference>=2*unit) { steps+=2; difference-=2*unit; }
    if(difference>=unit) ++steps;
    road_lift=delta<0 ? -(steps>2?2:steps) : (steps>6?6:steps);
    road_average+=(power-road_average)>>3;
    road_power=0;
    if(road_valid) { road_front^=1; road_valid=0; }

}

static inline void road_build(unsigned p) {
    if(scene_tick&3) return;
    if(p-41u<20) {
        road_edges[(p-41)>>1]=0;
        if(p==59) {
            road_origin=played+80;
            road_valid=active && produced-played>80u+road_offsets[19];
        }
    } else if(road_valid && p-61u<40) {
        unsigned x=(p-61)>>1;
        int s=(int)ring[(road_origin+road_offsets[x])&(RING-1)]-16;
        int y=4-(s>>1);
        unsigned end=y<0?0:y>8?8:(unsigned)y;
        unsigned start=x?road_last:end;
        road_last=end;
        road_edges[start<end?start:end]^=road_bits[x];
        road_edges[1+(start>end?start:end)]^=road_bits[x];
    } else if(road_valid && p-101u<18) {
        unsigned y=(p-101)>>1;
        road_lines[y]=road_edges[y]^(y?road_lines[y-1]:0);
    } else if(road_valid && p-119u<2*ROAD_SPANS) {
        unsigned n=(p-119)>>1, span=road_span[n];
        uint32_t bits=0;
        for(unsigned i=span>>4;i<(span&15);++i) bits|=road_lines[i];
        road_profiles[road_front^1][n]=bits;
    }
}
#endif

static inline unsigned gallery_ink(unsigned line) {
#ifdef GALLERY_ROAD
    if(line<SUN_FIRST || line>=SUN_STOP) return scene_ink[line];
#endif
#ifdef GALLERY_REACTIVE
    if(!GALLERY_ROTATE || !CYCLE_LINE(line)) return scene_ink[line];
#ifdef GALLERY_IRIS
    if(flash && IRIS_FLASH_LINE(line)) return BEAT_INK;
#elif !defined(GALLERY_ROAD) && !defined(GALLERY_ECHO)
    if(flash) return BEAT_INK;
#endif
#endif
    unsigned i=line+ink_origin;
    return scene_ink[i>=192?i-192:i];
}
#ifdef GALLERY_ECHO
/* Q shows the vault with the foreground cut out. The following P line
   paints that foreground at the same row coordinates every field. */
static uint32_t echo_p_word;
static unsigned echo_p_ink;
static unsigned echo_next_mode, echo_late_bus;
static unsigned echo_run, echo_run_end;
static uint32_t echo_vault;
#endif
static inline void gallery_line(unsigned p) {
    unsigned q=p==261?0:p+1;
    unsigned handler=0, pi=0, qi=q==0;
    unsigned word=0;
    if(p==261) { handler=1; pi=2; }
    if(p==37 || p==233) { handler=2; pi=p==233?2:0; }
#if defined(GALLERY_GRAVITY) || defined(GALLERY_ROAD) || defined(GALLERY_REACTIVE)
    unsigned signal=DISPLAY[5];
    bass_sample(signal,p);
#ifdef GALLERY_GRAVITY
    gravity_activity+=signal>16?signal-16:16-signal;
#endif
#ifdef GALLERY_ECHO
    echo_sample(p,(int)signal-16);
#elif defined(GALLERY_REACTIVE)
    unsigned magnitude=signal>16?signal-16:16-signal;
    if(magnitude>block_peak) block_peak=magnitude;
#endif
#ifdef GALLERY_ZERO
    if(signal>16 && magnitude>positive) positive=magnitude;
    if(signal<16 && magnitude>negative) negative=magnitude;
#endif
#ifdef GALLERY_PRISM
    prism_sample((int)signal-16);
    if(!(scene_tick&3)) {
        for(unsigned k=0;k<3;++k) {
            unsigned first=139+40*k;
            if(p-first<24u) prism_row(k*12+((p-first)>>1));
        }
    }
#endif
#ifdef GALLERY_RAIN
    int centered=(int)signal-16;
    int delta=centered-rain_last;
    rain_change+=delta<0?-delta:delta;
    rain_last=centered;
    if(p==79) {
        unsigned x=(rain_x+(scene_tick&3)*5+(signal>>1))%20;
        for(unsigned i=0;i<5;i++) drops[rain_head][i]|=rain_bits[x+i];
    }
#endif
#ifdef GALLERY_ROAD
    int sample=(int)signal-16;
    road_power+=sample*sample;
#endif
#else
    unsigned a=DISPLAY[5];
    a=a>16?a-16:16-a;
    if(a>block_peak) block_peak=a;
#endif
    if(p==39) {
        if(!(scene_tick&3)) {
#ifdef GALLERY_REACTIVE
            reactive_picture();
#endif
#ifdef GALLERY_ROAD
            road_picture();
#elif defined(GALLERY_GRAVITY)
            gravity_picture();
#elif !defined(GALLERY_ECHO)
            level=block_peak>15?15:block_peak;
            scene_speed+=level;
            block_peak=0;
#ifdef GALLERY_METER
            level=meter_gain[level];
#endif
            if(level>=held) {held=level; hold_age=5;}
            else if(hold_age) --hold_age;
            else if(held) --held;
            scene_pose=(scene_pose+1+(scene_speed>>4))&31;
            scene_speed&=15;
#ifdef GALLERY_IRIS
            scene_pose=pulse;
#endif
#if GALLERY_ROTATE && !defined(GALLERY_REACTIVE)
            if(!(scene_tick&15)) { ink_origin+=2; if(ink_origin==192) ink_origin=0; }
#endif
#endif
#ifdef GALLERY_ECHO
            scene_base=echo_run_starts[scene_frame[scene_pose]];
#else
            scene_base=scene_frame[scene_pose]*96;
#endif
        }
        ++scene_tick;
#ifdef GALLERY_ECHO
        echo_run=scene_base;
        echo_run_end=0;
#endif
#ifdef GALLERY_SCOPE
        outline=0;
#endif
    }
#if GALLERY_METER == 1 || GALLERY_METER == 3
    spectrum_pair(p);
#endif
    if(p-41u<192) {
#ifdef GALLERY_ECHO
        pi=echo_p_ink;
#else
        pi=gallery_ink(p-40);
#endif
    }
#ifdef GALLERY_ECHO
    DISPLAY[13]=echo_p_word; DISPLAY[14]=echo_p_word>>8; DISPLAY[15]=echo_p_word>>16;
    echo_p_word=0;
#endif
    if(q-40u<192) {
        qi=gallery_ink(q-40);
        unsigned y=(q-40)>>1;
#ifdef GALLERY_ECHO
        if(y==echo_run_end) {
            echo_vault=scene_tiles[echo_runs[2*echo_run]];
            echo_run_end=echo_runs[2*echo_run+1];
            ++echo_run;
        }
        word=echo_vault;
        unsigned legs=reactive_word(y);
        echo_p_word=legs?legs:word;
        echo_p_ink=legs?(y>=20 && y<76?ECHO_WHITE:ECHO_LIGHT_BLUE):gallery_ink(q-39);
        word&=~legs;
#else
        word=SCENE_WORD(scene_base+y);
#ifdef GALLERY_REACTIVE
        word|=reactive_word(y);
#endif
#endif
#ifdef GALLERY_ROAD
        if(y>=46) {
            unsigned entry=road_rows[(int)y+road_lift];
            word|=road_profiles[road_front][entry>>3]&road_width[entry&7];
        }
#endif
#ifdef GALLERY_SCOPE
        word|=outline^=edge[y];
        if(!(scene_tick&3)) edge[y]=0;
#endif
#ifdef GALLERY_METER
#if GALLERY_METER == 1 || GALLERY_METER == 3
#if GALLERY_METER == 3
        unsigned d=95-y;
        unsigned key=meter_rows[meter_front][d/6];
        if(d%6<5) word|=band_mask0[key&15]|band_mask1[key>>4];
#else
        unsigned d=86-y, step=5;
        if(d<80) {
            word|=spectral_mask[meter_rows[meter_front][d/step]];
            if(d<level*step || d==held*step) word|=METER_MASK;
        }
#endif
#else
        unsigned d=76-y, step=2;
        if(d<16*step && ((d<level*step && d%step<step-1) || d==held*step))
            word|=METER_MASK;
#endif
#endif
    }
#ifdef GALLERY_SCOPE
    if(!(scene_tick&3)) {
        if(p==233) {
            sample_origin=played+80;
            sample_ready=active && produced-played>80u+scene_offsets[19];
        }
        if(p>=233) scope_capture((p-233)>>1);
        else if(p<11) scope_capture(15+(p>>1));
#if GALLERY_SCOPE == 1
        /* Join the repeated halves using both endpoints of this picture. */
        else if(p==11) scope_segment(0,first_y,last_y,1);
#endif
    }
#endif
#ifdef GALLERY_ROAD
    road_build(p);
#endif
    DISPLAY[7]=pi; DISPLAY[8]=word; DISPLAY[9]=word>>8;
    DISPLAY[10]=word>>16; DISPLAY[12]=qi;
#ifdef GALLERY_ECHO
    unsigned current_mode=echo_next_mode;
    echo_late_bus=current_mode!=0;
    unsigned next=echo_p_word;
    /* The sparse path clears all PF registers, then restores the one byte
       the stroke uses. Sync transitions take the general path. */
    if(!q || q==36 || q==232 || q==260) echo_next_mode=0;
    /* The sparse PF0 write lands during the first left cell. Use it only
       when that cell is blank and both subsequent registers are empty. */
    else if(!(next&0xffff10u)) echo_next_mode=1;
    else if(!(next&0xff00ffu)) echo_next_mode=2;
    else if(!(next&0x00ffffu)) echo_next_mode=3;
    else echo_next_mode=0;
    handler+=3*((echo_next_mode!=0)+2*current_mode);
#endif
    scene_pc=scene_jump[handler];
    POINTER[33]=((uint32_t)(uintptr_t)&scene_pc-(uint32_t)(uintptr_t)DISPLAY)<<16;
}
static void gallery_init(void) {
    line_no=261;
    POINTER[11]=12u<<16; INCREMENT[11]=0;
#ifdef GALLERY_ECHO
    for(unsigned s=12;s<=14;++s) { POINTER[s]=(s+1u)<<16; INCREMENT[s]=0; }
#endif
    DISPLAY[1]=DISPLAY[2]=DISPLAY[3]=DISPLAY[4]=8;
    DISPLAY[5]=DISPLAY[6]=16;
#ifdef GALLERY_SCOPE
    for(unsigned i=0;i<20;++i) saved_levels[i]=16;
#endif
#ifdef GALLERY_ROAD
    for(unsigned n=0;n<ROAD_SPANS;++n) {
        unsigned span=road_span[n];
        if((span>>4)<=4 && (span&15)>4) road_profiles[0][n]=~0u;
    }
#endif
    gallery_line(261);
}
