/* A 32-line streaming window moves within each 64-line pane. Quiet
   pictures stay centered and persistent. Wider excursions use alternating
   overlapping windows, retaining the same 96 streamed lines per field. */
enum { GRID_LINES=32,GRID_SAMPLES=64 };
volatile int8_t studio_channels[WIDE_VOICE_SLOTS][4];
volatile uint8_t studio_channel_cursor,studio_channel_record;
static uint8_t grid_y[3][40],grid_raster[32][6],grid_pcm[64],grid_colors[4];
static unsigned grid_field,grid_color,grid_clock,voice_origin,mix_origin,have_mix;
static unsigned extent_low,extent_high,window_y=0;
static uint16_t grid_pc;
#ifndef GRID_VISUAL_INPUT
#define GRID_VISUAL_INPUT(channel,level) (level)
#endif
static inline unsigned grid_burst(unsigned p) {
    unsigned first=39+window_y;
    return (p==first || p==first+64 || p==first+128)?64:0;
}
static inline uint32_t grid_pointer(const void *ptr){
    return ((uint32_t)(uintptr_t)ptr-(uint32_t)(uintptr_t)DISPLAY)<<16;
}
static void grid_audio(unsigned start,unsigned ready){
    for(unsigned i=0;i<64;++i)grid_pcm[i]=ready?ring[(start+i)&(RING-1)]:16;
    POINTER[13]=grid_pointer(grid_pcm);
}
static inline void grid_capture(unsigned p){
    if(p==235){
        ++grid_field;
        studio_channel_record=(grid_field&3)==2 || (grid_field&3)==3;
        if(!(grid_field&3)){
            voice_origin=studio_channel_cursor-1-voice_offsets[19];
            mix_origin=played+16;have_mix=active && produced-played>16u+wide_offsets[39];
            extent_low=extent_high=32;
            if(WIDE_ROTATE && ++grid_clock==5){
                grid_clock=0;if(++grid_color==WIDE_COLORS)grid_color=0;
            }
        }
    }
    unsigned n=p>=237?p-237:p+25;
    if(!(grid_field&3) && n<40){
        for(unsigned x=n;x<n+2;++x){
            unsigned half=x>=20,col=x-half*20;
            unsigned cursor=(voice_origin+voice_offsets[col])&(WIDE_VOICE_SLOTS-1);
            for(unsigned pane=0;pane<3;++pane){
                int v;
                if(pane<2)v=studio_channels[cursor][2*pane+half];
                else{
                    unsigned level=have_mix?ring[(mix_origin+wide_offsets[x])&(RING-1)]:16;
                    v=4*((int)(level&31)-16)+(int)(level>>5);
                }
                v=GRID_VISUAL_INPUT(pane==2?4:pane*2+half,v);
                unsigned y=v>=32?0:v<=-31?63:32-v;
                grid_y[pane][x]=y;
                if(y<extent_low)extent_low=y;
                if(y>extent_high)extent_high=y;
            }
        }
    }
    if(p==235){
        unsigned lo=extent_low<16?extent_low:16,hi=extent_high>47?extent_high-31:16;
        /* Start on a scanline pair; the pair-boundary audio never moves. */
        window_y=((grid_field&1)?lo:hi)&~1u;
    }
}
static inline void grid_prepare(unsigned pane,unsigned slot){
    unsigned center=32-window_y;
    if(slot<4){
        uint8_t *dst=(uint8_t*)grid_raster+slot*48;
        for(unsigned i=0;i<48;++i)dst[i]=0;
        grid_colors[slot]=grid_ink[grid_color*12+4*pane+slot];
    }else if(slot<9){
        for(unsigned x=8*(slot-4);x<8*(slot-3);++x){
            if(pane!=2 && (x==19 || x==20))continue;
            unsigned tip=grid_y[pane][x],y=tip-window_y;
#if GRID_FILLED
            if(tip==32)continue;
            if(tip<window_y)y=0;
            else if(y>31)y=31;
#else
            if(y>31)continue;
#endif
            grid_raster[y][grid_reg[x]]|=grid_bit[x];
        }
    }
#if GRID_FILLED
    else if(slot<15){
        unsigned reg=slot-9;
        uint8_t above=0,below=0;
        for(unsigned y=0;y<center;++y){above|=grid_raster[y][reg];grid_raster[y][reg]=above;}
        for(int y=31;y>(int)center;--y){below|=grid_raster[y][reg];grid_raster[y][reg]=below;}
        if(center<32)grid_raster[center][reg]|=above|below;
    }
#endif
}
static inline void gallery_line(unsigned p){
    grid_capture(p);
    unsigned handler=0,value=CLASSIC_BACKGROUND;
    unsigned n=p-(9+window_y);
    if(n<160 && (n&63)<32){
        unsigned pane=n>>6,slot=(n&63)>>1;
        grid_prepare(pane,slot);
        if(slot==15){
            handler=3;value=grid_colors[0];POINTER[12]=grid_pointer(grid_raster);POINTER[14]=grid_pointer(grid_colors);
        }
    }
    if(p==261){handler=1;value=2;}
    else if(p==37 || p==233){handler=2;value=p==233?2:0;}
    DISPLAY[5]=(DISPLAY[5]&31u)|(p==261?128u:0u);
    DISPLAY[7]=value;grid_pc=grid_handlers[handler];POINTER[33]=grid_pointer(&grid_pc);
}
static void gallery_init(void){
    line_no=261;window_y=16;extent_low=extent_high=32;
    for(unsigned pane=0;pane<3;++pane)for(unsigned x=0;x<40;++x)grid_y[pane][x]=32;
    INCREMENT[12]=INCREMENT[13]=0x100;INCREMENT[14]=0x20;
    DISPLAY[1]=DISPLAY[2]=DISPLAY[3]=DISPLAY[4]=8;DISPLAY[5]=DISPLAY[6]=16;
    gallery_line(261);
}
