/* Use the shipping four-voice mixer, fixed-size block and cooperative checks.
   The diagnostic supplies controlled voice states and bypasses score parsing. */
#include "mix.c"
#include "cost_fixture.h"

static uint8_t output[16];
static uint32_t last_sector[4], resident[4];
static unsigned demands, voices_on;
extern unsigned cost_error;

int cost_open(void) {
    int err=hsd_open(&disk,"COSTBANKBIN");
    if(err) return 0x10u+err;
    return disk.size==524288u ? 0 : 0x20;
}

static unsigned sector_number(unsigned phase,unsigned trial,unsigned voice) {
    unsigned base=trial*23u+17u;
    unsigned stride=phase==17 ? 1u : phase==18 ? 0u : 193u;
    return (base+stride*voice)&1023u;
}

void cost_prepare(unsigned phase,unsigned trial) {
    demands=phase>=13 && phase<=19 ? (phase<=16 ? phase-12 : 4) : 0;
    voices_on=phase<=4 ? phase : phase<=8 ? phase-4 : 4;
    if(phase==9 || phase==10 || phase==23) voices_on=2;
    if(phase==20) voices_on=0;
    for(unsigned c=0;c<4;++c) {
        last_sector[c]=sector_number(phase,trial,c);
        resident[c]=c==0 ? last_sector[0] : ~0u;
        /* Both policies use the identical resident SRAM data and mixer path.
           Poison the destinations so a missed copy changes the mixed output. */
        if(!demands) {
            for(unsigned i=0;i<512;++i) {
                cache[c][i]=(c && phase>=9 && phase<=12) ? 0 : cost_fixture[i];
                if((i&31u)==31u) hsd_checkpoint();
            }
        }
        Voice *v=&voices[c];
        v->point=(trial+c*7)&31u;
        v->fraction=0;
        v->step=1u<<PHASE_BITS;
        v->end=512;
        v->loop_span=0;
        v->gain=c<voices_on ? (unsigned)(12+c) : 0;
        v->format=(phase>=5 && phase<=8) || phase==22 ? 4 : 8;
        v->hot=(phase==21 || phase==22) ? cost_fixture : cache[c];
        v->hot_bytes=512;
    }
    source=CARD;
    remaining=1024;
}

void cost_run(unsigned phase) {
    if(!phase) return;
    if(demands) {
        for(unsigned c=0;c<demands;++c) {
            hsd_checkpoint();
            int err=hsd_block(&disk,last_sector[c],cache[c]);
            if(err) { cost_error=0x30u+err; return; }
            hsd_checkpoint();
        }
        return;
    }
    if(phase>=9 && phase<=12) {
        for(unsigned c=1;c<voices_on;++c) {
            unsigned donor=0;
            /* Search from the requesting voice so the measured path includes
               failed tag probes as well as the eventual resident hit. */
            for(unsigned j=0;j<4;++j) {
                donor=(c+j)&3u;
                if(resident[donor]==last_sector[0]) break;
            }
            if(resident[donor]!=last_sector[0]) { cost_error=0x40; return; }
            if(phase==10 || phase==12) {
                for(unsigned i=0;i<512;i+=16) {
                    for(unsigned j=0;j<16;++j) cache[c][i+j]=cache[donor][i+j];
                    hsd_checkpoint();
                }
                voices[c].hot=cache[c];
            } else {
                voices[c].hot=cache[donor];
            }
        }
    }
    unsigned blocks=(phase>=9 && phase<=12) || phase>=23 ? 1u : 16u;
    for(unsigned i=0;i<blocks;++i) {
        music_block(output,16);
        /* Keep every computed block observable, including earlier batches. */
        __asm__ volatile("" : : "r"(output) : "memory");
    }
}

unsigned cost_verify(unsigned phase) {
    if(demands) {
        unsigned signature=0;
        for(unsigned c=0;c<demands;++c) {
            unsigned sector=last_sector[c];
            for(unsigned i=0;i<512;++i) {
                unsigned expected=(sector*29u+(sector>>8)*101u+i*7u+(i>>3))&255u;
                if(i==0) expected=sector&255u;
                if(i==1) expected=sector>>8;
                if(cache[c][i]!=expected) { cost_error=0x50+c; return 0; }
                if((i&15u)==15u) hsd_checkpoint();
            }
            signature=signature*33+sector;
        }
        return signature;
    }
    if(!phase) return 0;
    unsigned signature=0;
    for(unsigned i=0;i<16;++i) signature=signature*33+output[i];
    return signature;
}
