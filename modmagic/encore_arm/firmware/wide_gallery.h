/* The right-half triplets start staging before the first visible line.
   Publish at the start of overscan, after the last visible pair. */
#ifdef WIDE_TITLE
static uint32_t pictures[2][17][2];
#else
/* Row 16 holds blank PF bytes and the VSYNC register operand. Rows 17
   and 18 hold the following picture's raster inks. */
static uint32_t pictures[2][19][2];
#endif
static uint16_t wide_pc;
static unsigned wide_front, wide_field, wide_color, color_clock;
#ifdef WIDE_TITLE
static unsigned scroll;
#else
static int8_t window[64];
static uint8_t heights[SPECTRUM_BANDS];
static unsigned bin,sample_index;
static int resonator_a,resonator_b;

/* Analyze exactly the same audio for every band. Two Goertzel steps per
   callback finish all ten bins before the next four-field picture swap. */
static inline void spectrum_measure(unsigned p) {
    if(!(wide_field&3) && p-41u<128) {
        window[(p-41)>>1]=(int)DISPLAY[5]-16;
        return;
    }
    if(!(wide_field&3) && p==169) bin=sample_index=0;
    if(bin==SPECTRUM_BANDS) return;
    int coef=spectrum_coef[bin],a=resonator_a,b=resonator_b;
    for(unsigned i=0;i<2;++i) {
        int next=window[sample_index+i]+((coef*a+2048)>>12)-b;
        b=a; a=next;
    }
    sample_index+=2;
    if(sample_index==64) {
        int power=a*a+b*b-((coef*a+2048)>>12)*b;
        unsigned bucket=power>0?(unsigned)power>>SPECTRUM_POWER_SHIFT:0;
        heights[bin++]=spectrum_level[bucket>255?255:bucket];
        sample_index=0;
        a=b=0;
    }
    resonator_a=a; resonator_b=b;
}
#endif
static inline void wide_build(unsigned p) {
    uint32_t (*back)[2]=pictures[wide_front^1];
#ifdef SPECTRUM_ROWS
    spectrum_measure(p);
#endif
    if(p==233) {
        if((wide_field&3)==3) {
            wide_front^=1;
            if(WIDE_ROTATE && ++color_clock==5) {
                color_clock=0;
                if(++wide_color==WIDE_COLORS) wide_color=0;
            }
        }
        ++wide_field;
        return;
    }
    if((wide_field&3)!=3) return;
#ifdef WIDE_TITLE
    if(p-41u<4*TITLE_ROWS) {
        unsigned slot=(p-41)>>1, row=slot>>1, half=slot&1;
        unsigned x=scroll+20*half;
        const uint8_t *src=title_strip+row*TITLE_STRIDE+(x>>3);
        uint32_t bits=(src[0]|((uint32_t)src[1]<<8)|((uint32_t)src[2]<<16)|
                       ((uint32_t)src[3]<<24))>>(x&7);
        back[TITLE_ROW+row][half]=((bits&15)<<4)|(title_reverse[(bits>>4)&255]<<8)|
                                  ((bits&0xff000)<<4);
    }
    if(p==41+4*TITLE_ROWS && ++scroll==WIDE_TITLE) scroll=0;
#else
    if(p-165u<2*SPECTRUM_ROWS) {
        unsigned y=(p-165)>>1;
        uint32_t left=0,right=0;
        for(unsigned b=0;b<SPECTRUM_BANDS;++b) {
            if(heights[b]>=SPECTRUM_ROWS-y) {
                left|=spectrum_left[b];
                right|=spectrum_right[b];
            }
        }
        back[y][0]=left; back[y][1]=right;
        ((uint8_t*)back)[136+y]=spectrum_inks[wide_color*SPECTRUM_ROWS+y];
    }
#endif
}
static inline void gallery_line(unsigned p) {
    wide_build(p);
    const WideSlot *s=&wide_slots[p>>1];
    const uint8_t *image=(const uint8_t*)pictures[wide_front], *row=image+s->row;
    unsigned value=s->override;
    if(value==255) value=row[4];
#ifdef WIDE_TITLE
    else if(value>=252) value=title_inks[wide_color*3+(value-252)];
#else
    else if(value==254) value=0;
#endif
    DISPLAY[7]=row[2]; DISPLAY[8]=value;
    DISPLAY[9]=row[5]; DISPLAY[10]=row[6]; DISPLAY[12]=image[s->stage];
    wide_pc=s->pc;
    POINTER[33]=((uint32_t)(uintptr_t)&wide_pc-(uint32_t)(uintptr_t)DISPLAY)<<16;
}
static void gallery_init(void) {
    line_no=261;
#ifdef SPECTRUM_ROWS
    bin=SPECTRUM_BANDS;
#endif
    POINTER[11]=12u<<16; INCREMENT[11]=0;
    ((uint8_t*)pictures[0])[129]=((uint8_t*)pictures[1])[129]=13;
#ifdef WIDE_TITLE
    for(unsigned i=0;i<2;i++) {
        pictures[i][RULE_ONE][0]=pictures[i][RULE_ONE][1]=0xfffff0;
        pictures[i][RULE_TWO][0]=pictures[i][RULE_TWO][1]=0xfffff0;
    }
#endif
    DISPLAY[1]=DISPLAY[2]=DISPLAY[3]=DISPLAY[4]=8;
    DISPLAY[5]=DISPLAY[6]=16;
    gallery_line(261);
}

