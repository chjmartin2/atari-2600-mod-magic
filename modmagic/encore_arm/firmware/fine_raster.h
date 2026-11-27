/* Two interlocking 48-pixel player fields. Each byte is eight independent TIA pixels. */
#ifndef FINE_RASTER_H
#define FINE_RASTER_H
#include <stdint.h>
enum { FINE_ROWS=80, FINE_WIDTH=96, FINE_BANDS=8 };
typedef struct {
    uint8_t image[2][FINE_ROWS][6], previous[5][96], envelope[8], meters[4], bar_y[8], old_left[5];
    int16_t low[8];
    unsigned tick,old_age,old_seed,burst,power,peak,seed;
} FineRaster;

static void dot(FineRaster *s,unsigned x,unsigned y,int on) {
    uint8_t *p=&s->image[(x>>3)&1][y][x>>4];
    unsigned mask=128u>>(x&7);
    if(on) *p|=mask; else *p&=~mask;
}
static int clamp(int n,int lo,int hi) {return n<lo?lo:n>hi?hi:n;}
static void stroke(FineRaster *s,unsigned x,int a,int b,int on) {
    int step=a>b?-1:1;
    uint8_t *p=&s->image[(x>>3)&1][a][x>>4];
    unsigned mask=128u>>(x&7);
    for(int i=0;i<4;i++){
        if(on)*p|=mask;else *p&=~mask;
        if(a==b)break;
        a+=step;p+=step*6;
    }
}
static void trace(FineRaster *s,unsigned pane,unsigned x,int sample,int center,int radius,int first) {
    int old=s->previous[pane][x], y=center-clamp(sample,-radius,radius);
    int left=first?y:s->previous[pane][x-1];
    if(!first)y=clamp(y,left-3,left+3);
    stroke(s,x,old,first?old:s->old_left[pane],0);
    stroke(s,x,y,left,1);
    s->previous[pane][x]=y;s->old_left[pane]=old;
}
static void meter(FineRaster *s,unsigned band,unsigned bands,unsigned level,unsigned top) {
    unsigned width=bands==4?24:12, x=band*width;
    unsigned y=79-clamp(level,0,79-top), old=79-s->bar_y[band];
    /* One horizontal row per call bounds the cost of a sudden full-scale attack. */
    if(y!=old){
        unsigned row=y<old?old:old+1;
        for(unsigned i=1;i<width-1;i++) dot(s,x+i,row,y<old);
        s->bar_y[band]=79-(y<old?old-1:old+1);
    }
}
static void spark(FineRaster *s,unsigned particle,unsigned age,int on,unsigned seed) {
    static const int8_t vx[16]={0,6,11,15,16,15,11,6,0,-6,-11,-15,-16,-15,-11,-6};
    unsigned ray=particle&15, shell=(particle>>4)&1,second=particle>>5;
    int speed=shell?3:2,t=(int)age;
    if(second){t+=17;if(t>34)t-=34;}
    int cx=(second?65:25)+(int)((seed>>8)&15);
    int cy=(second?45:23)+(int)((seed>>16)&7);
    for(int n=0;n<3 && t>0;n++,t--){
        int x=cx+((vx[ray]*t*speed)>>5);
        int y=cy+((vx[(ray+4)&15]*t*speed)>>5)+(t*t>>6);
        if((unsigned)x<96 && (unsigned)y<80)dot(s,x,y,on);
    }
}
static void fine_step(FineRaster *s,unsigned mode,int mix,uint32_t voices) {
    unsigned t=s->tick++,slot=t&127, x=slot;
    unsigned amplitude=mix<0?-mix:mix;
    if(amplitude>s->peak)s->peak=amplitude;
    if(mode==0){
        /* Erase and advance both rings a ray at a time. Quiet music gets an occasional shell. */
        if(slot==0){
            s->old_age=s->burst;s->old_seed=s->seed;
            if(++s->burst>34 || (s->burst>13 && s->peak>s->power+4)){
                s->burst=1;s->seed=s->seed*1664525u+1013904223u;
            }
            s->power=(s->power*3+s->peak)>>2;s->peak=0;
        }
        if(slot<64)spark(s,slot,s->old_age,0,s->old_seed);
        else spark(s,slot-64,s->burst,1,s->seed);
        return;
    }
    if((mode==1 && !(t&3)) || (mode==4 && !(t&1))){
        int input=mix*64,prev=input;
        /* Eight octave-spaced one-pole crossovers on the signed master signal. */
        for(unsigned i=0;i<8;i++){
            int lp=s->low[i]+((input-s->low[i])>>(i+1));
            s->low[i]=lp;
            int v=prev-lp;prev=lp;
            unsigned energy=clamp((v<0?-v:v)>>3,0,79);
            if(energy>s->envelope[7-i])s->envelope[7-i]=energy;
        }
        return;
    }
    if((mode==1 && (t&3)==1) || (mode==4 && (t&1))){
        unsigned b=(t>>(mode==1?2:1))&7;
        meter(s,b,8,mode==1?s->envelope[b]>>2:s->envelope[b],mode==1?63:0);
        if(!(t&64))s->envelope[b]-=s->envelope[b]!=0;
        return;
    }
    if(mode==4)return;
    if(mode==5){
        unsigned ch=t&3;int v=(int8_t)(voices>>(ch*8));if(v<0)v=-v;
        if(v*4>s->meters[ch])s->meters[ch]=v*4;
        meter(s,ch,4,s->meters[ch],0);
        if(!(t&63))for(unsigned i=0;i<4;i++)s->meters[i]-=s->meters[i]!=0;
        return;
    }
    if(mode==1){
        unsigned position=t>>2;
        if((t&3)==2){
            unsigned ch=(position>>6)&3,col=position&63;
            if(col<48)trace(s,ch,col+48*(ch&1),(int8_t)(voices>>(ch*8)),10+20*(ch>>1),9,col==0);
        }else if((position&127)<96){
            x=position&127;trace(s,4,x,mix,51,10,x==0);
        }
        return;
    }
    if(x>=96)return;
    if(mode==3){
        /* Select a new channel capture in each block, sampling consecutive mixer outputs. */
        unsigned ch=(t>>7)&3;
        int v=(int8_t)(voices>>(ch*8));
        trace(s,ch,x,v,ch*20+10,9,x==0);
    }
    if(mode==2)trace(s,0,x,mix*2,40,38,x==0);
}
static void fine_streams(FineRaster *s) {
    volatile uint32_t *ptr=(void*)0x40000098,*inc=(void*)0x40000124;
    for(unsigned i=0;i<2;i++){
        ptr[12+i]=((uintptr_t)s->image[i]-0x40000800u)<<16;
        inc[12+i]=256;
    }
}
#endif
