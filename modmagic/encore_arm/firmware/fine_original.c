#include "fine_raster.h"
/* Called by the original Harmony Thumb mixer. Its audio and tracker state live above $1200. */
__attribute__((section(".entry"),used)) void fine_original(unsigned mode,unsigned sample,int *voices,unsigned at) {
    FineRaster *s=(void*)0x40000800;
    if(at==0xffffffffu){
        for(unsigned i=0;i<sizeof(*s);i++)((uint8_t*)s)[i]=0;
        fine_streams(s);
        return;
    }
    if(!at)fine_streams(s);
    /* 15.7 kHz mixes two samples per callback. Use the later sample for visualization. */
    if(mode&8){if(!(at&1))return;at>>=1;mode&=7;}
    if(at<29 || at>108)return;
    uint32_t packed=0;
    for(unsigned c=0;c<4;c++)packed|=(uint32_t)(uint8_t)clamp(voices[7+4*c]>>8,-32,31)<<(8*c);
    fine_step(s,mode,((int)sample-8)*2,packed);
}
