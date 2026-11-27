/* Picture state advances at a four-field boundary. A flash lasts the full
   picture, even when the onset falls between pictures. */
static unsigned flash, pulse;
#ifdef GALLERY_ECHO
/* One signed mixed-output sample per scanline pair. The longest 20 ms
   window plus the 43 callbacks used to read it fits in 256 entries. */
static int8_t echo_history[256];
static uint8_t echo_cursor, echo_start;
static uint32_t echo_trace[2][43];
static unsigned echo_front, echo_ready, echo_visible, echo_previous, echo_boost;
static inline void echo_sample(unsigned p,int sample) {
    echo_history[echo_cursor++]=(int8_t)sample;
    if((scene_tick&3) || p-41u>=86) return;
    unsigned d=(p-41)>>1;
    if(!d) echo_start=(uint8_t)(echo_cursor-1-echo_offsets[42]);
    int x=echo_baseline[d];
    if(d) x+=echo_history[(uint8_t)(echo_start+echo_offsets[d])]>>1;
    unsigned col=x<0?0:x>19?19:(unsigned)x;
    unsigned last=d?echo_previous:col;
    unsigned low=last<col?last:col,high=last>col?last:col;
    echo_trace[echo_front^1][d]=echo_prefix[high+1]^echo_prefix[low];
    echo_previous=col;
    if(d==42) echo_ready=1;
}
#endif
#ifdef GALLERY_ZERO
static unsigned positive, negative, top_bar, bottom_bar;
#endif
#ifdef GALLERY_PRISM
static int prism_fast;
static unsigned band_peak[3], previous_height[3];
static uint32_t trail[3][12];
static inline void prism_sample(int sample) {
    int scaled=sample*256;
    prism_fast+=(scaled-prism_fast)>>1;
    int bands[3]={scaled-prism_fast,prism_fast-bass_smooth,bass_smooth};
    for(unsigned k=0;k<3;++k) {
        unsigned a=bands[k]<0?-bands[k]:bands[k];
        if(a>band_peak[k]) band_peak[k]=a;
    }
}
static inline void prism_row(unsigned i) {
    unsigned band=i/12, h=i%12;
    unsigned depth=band_peak[band]>>(band==2?7:8);
    if(depth>11) depth=11;
    unsigned old=previous_height[band];
    unsigned bit=(old<=h && h<=depth) || (depth<=h && h<=old);
    trail[band][h]=((trail[band][h]<<1)|bit)&0xfffff;
    if(h==11) {previous_height[band]=depth; band_peak[band]=0;}
}
#endif
#ifdef GALLERY_RAIN
/* Five clipped positions of each cohort, baked when its drops are born.
   The hot scanline path only selects a mask for the local gust. */
static uint32_t drops[16][5];
static unsigned rain_head, rain_x, pool_site, pool_age[3], pool_size[3];
static int rain_last, rain_change, rain_average, rain_wind[4];
static unsigned rain_direction, rain_hold;
static inline void rain_picture(void) {
    int rise=rain_change-rain_average;
    int wind=rain_wind[0];
    for(unsigned i=3;i;i--) rain_wind[i]=rain_wind[i-1];
    if(!rain_hold && rise>16+(rain_average>>3)) {
        rain_direction^=1;
        wind=rise>32+(rain_average>>2)?2:1;
        if(!rain_direction) wind=-wind;
        rain_hold=3;
    } else {
        if(rain_hold) --rain_hold;
        if(rain_hold<2) wind+=(wind<0)-(wind>0);
    }
    rain_wind[0]=wind;
    rain_average+=rise>>2;
    rain_change=0;
}
#endif
static inline void reactive_picture(void) {
    flash=bass_hit;
    pulse=(pulse*2)/3;
    if(bass_hit>pulse) pulse=bass_hit;
#if GALLERY_ROTATE
    ink_origin+=5;
#ifdef GALLERY_ROAD
    if(bass_hit) ink_origin+=ROAD_KICK_STEP;
#endif
#ifdef GALLERY_ECHO
    if(bass_hit) ink_origin+=ECHO_KICK_STEP;
#endif
    if(ink_origin>=192) ink_origin-=192;
#endif
#ifdef GALLERY_ZERO
    top_bar=positive; bottom_bar=negative; positive=negative=0;
#endif
#ifdef GALLERY_RAIN
    rain_head=(rain_head+1)&15;
    for(unsigned i=0;i<5;i++) drops[rain_head][i]=0;
    rain_x=(rain_x+3)%20;
    rain_picture();
    for(unsigned k=0;k<3;++k) if(pool_age[k]) ++pool_age[k];
    if(bass_hit) {
        pool_site=(pool_site+1)%3;
        pool_size[pool_site]=2+(bass_hit>>1);
        pool_age[pool_site]=1;
    }
#endif
#ifdef GALLERY_ECHO
    if(echo_ready) {echo_front^=1; echo_visible=1; echo_ready=0;}
    if(bass_hit) echo_boost=3;
    else if(echo_boost) --echo_boost;
    scene_pose=(scene_pose+1+echo_boost)&31;
#endif
    bass_hit=0;
}
static inline uint32_t reactive_word(unsigned y) {
#ifdef GALLERY_ECHO
    if(y<43 || y>=53) {
        unsigned d=y<43?42-y:y-53;
        if(echo_visible) return echo_trace[echo_front][d];
        unsigned x=echo_baseline[d];
        return echo_prefix[x+1]^echo_prefix[x];
    }
#elif defined(GALLERY_ZERO)
    if(y-3u<3) return bar_length[top_bar];
    if(y-90u<3) return bar_length[bottom_bar];
#elif defined(GALLERY_RAIN)
    if(y<64 && y%4<2) return drops[(rain_head-1-(y>>2))&15][2+rain_wind[y>>4]];
    if(y>=75) {
        unsigned site=(y-75)/7, row=(y-75)%7, age=pool_age[site];
        if(age && age<=pool_size[site]) {
            unsigned radius=(age-1)+(pool_size[site]>6);
            if(radius>7) radius=7;
            return pool_words[(site*8+radius)*7+row];
        }
    }
#elif defined(GALLERY_PRISM)
    if(y>=36) {
        unsigned band=(y-36)/20, depth=(y-36)%20;
        if(depth<12) {
            uint32_t bits=trail[band][11-depth];
            return prism_bits0[bits&255]|prism_bits1[(bits>>8)&255]|prism_bits2[bits>>16];
        }
    }
#endif
    return 0;
}

