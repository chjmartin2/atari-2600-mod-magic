#include <stdint.h>
/* Flash at $ec0 holds the encoder-selected palette. Both halves of each
   meter are scheduled on every visible scanline by the 6507. */
typedef struct {
    uint8_t image[2][7][48],h[8],peak[8];int16_t filters[8];
    unsigned front,row,clock;
} Meter;
static inline int absolute(int x){return x<0?-x:x;}
__attribute__((section(".entry"),used))
void fine_original(unsigned mode,unsigned sample,int *voices,unsigned at){
    Meter *s=(void*)0x40000800;
    if(at==0xffffffffu){for(unsigned i=0;i<sizeof(*s);++i)((uint8_t*)s)[i]=0;return;}
    if(!(at&1))return;
    at>>=1;mode&=7;
    if(!at){
        if(s->row==48){s->front^=1;s->row=0;}
        for(unsigned i=0;i<7;++i){
            ((volatile uint32_t*)0x40000098)[12+i]=((uintptr_t)s->image[s->front][i]-0x40000800u)<<16;
            ((volatile uint32_t*)0x40000124)[12+i]=128;
        }
        ++s->clock;
        for(unsigned i=0;i<8;++i){unsigned v=s->peak[i];s->h[i]=v>s->h[i]?v:(3*s->h[i]+v)>>2;s->peak[i]=0;}
    }
    if(at<23 || at>114)return;
    if((at&3)==0){
        int v=((int)sample-8)*128,prev=v;
        for(unsigned i=0;i<(mode==4?8:4);++i){
            unsigned h;
            if(mode==4){int next=s->filters[i]+((v-s->filters[i])>>(i+1));s->filters[i]=next;
                h=absolute(prev-next)>>1;prev=next;}
            else h=absolute(voices[7+4*i])>>6;
            if(h>48)h=48;if(h>s->peak[mode==4?7-i:i])s->peak[mode==4?7-i:i]=h;
        }
    }
    if(s->row>=48 || (at&1))return;
    unsigned y=s->row++,back=s->front^1,level=48-y;
    static const uint8_t masks[2][8][6]={{{224, 248, 0, 0, 0, 0}, {0, 1, 127, 0, 0, 0}, {0, 0, 0, 224, 248, 0}, {0, 0, 0, 0, 1, 127}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}}, {{0, 0, 112, 0, 0, 0}, {0, 0, 0, 224, 0, 0}, {0, 1, 3, 0, 0, 0}, {0, 0, 0, 0, 56, 0}, {0, 56, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 3}, {224, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 112}}};
    for(unsigned r=0;r<6;++r){
        unsigned byte=0;
        for(unsigned i=0;i<(mode==4?8:4);++i)
            if(s->h[i]>=level)byte|=masks[mode==4][i][r];
        s->image[back][r][y]=byte;
    }
    s->image[back][6][y]=((const volatile uint8_t*)0xec0)[((s->clock>>3)+(y>>2))&31];
}
