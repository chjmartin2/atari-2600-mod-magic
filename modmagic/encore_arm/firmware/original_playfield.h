/* Fold the live mix into 20 column spans during vertical blank. Each
   scanline consumes the same two DAC values as the original tracker. */
static const volatile uint8_t pf_span[640] __attribute__((section(".encore_tables")))={0};
static const volatile uint8_t pf_palette[32] __attribute__((section(".encore_tables")))={14};
static const volatile uint8_t pf_controls[2] __attribute__((section(".encore_tables")))={0};
static uint32_t edges[17],mask,origin;
static unsigned phase,hold,peak,last_peak,ready;
static inline void classic_line(unsigned line){
    if(line==0){
        origin=played+40;ready=active && produced-played>40+19*8;
        last_peak=peak;peak=0;mask=0;
        if(++hold==16){hold=0;if(pf_controls[1])phase=(phase+1)&15;}
        edges[0]=0;
    }else if(line<=16)edges[line]=0;
    else if(line<=36){
        unsigned x=line-17;
        unsigned sample=ready?ring[(origin+8*x)&(RING-1)]:16;
        if(pf_controls[0])sample=16+last_peak;
        unsigned span=pf_span[32*x+sample],a=span>>4,b=span&15;
        if(a<=b){edges[a]^=classic_bits[x];edges[b+1]^=classic_bits[x];}
    }
    unsigned level=DISPLAY[5]&31;
    unsigned v=level>16?level-16:16-level;
    if(v>peak)peak=v>15?15:v;
    unsigned entry=classic_slots[line],reg=entry&7;
    if(reg>=3 && reg<=5){
        if(reg==3){mask^=edges[entry>>3];DISPLAY[9]=pf_palette[phase+(entry>>3)];}
        DISPLAY[10]=mask>>((reg-3)*8);
    }
}
