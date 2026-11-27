/* One byte of the next 40 x 48 picture per mixer callback. Both scanlines
   of a pair use identical pixels, and all six PF bytes are independent. */
static uint8_t pics[2][7][48];
static int8_t wave[5][40];
static unsigned front,row,reg,phase,fieldno,step,origin,ink,flash,frame_pose,frame_flash;
static unsigned energy,floor_energy,cooldown,attack,levels[8],held[8];
static int bass,filters[8];
extern uint32_t review_taps[64];
static inline int magnitude(int n){return n<0?-n:n;}
static inline int limit(int n,int low,int high){return n<low?low:n>high?high:n;}
static inline void reset_streams(void){
    for(unsigned i=0;i<7;++i){
        POINTER[12+i]=((uintptr_t)pics[front][i]-(uintptr_t)DISPLAY)<<16;
        INCREMENT[12+i]=128; /* Each stored row appears in two scanline pairs. */
    }
}
static inline void review_audio(int s,uint32_t taps){
    bass+=((s*16-bass)>>3);
    unsigned pulse=magnitude(bass);
    if(pulse>energy)energy=pulse;
#if REVIEW_MODE==10 || REVIEW_MODE==8
    int v=s*64,prev=v;
    for(unsigned i=0;i<8;++i){
        int next=filters[i]+((v-filters[i])>>(i+1));filters[i]=next;
        unsigned a=magnitude(prev-next);prev=next;
        if(a>levels[7-i])levels[7-i]=a;
    }
#elif REVIEW_MODE==11
    for(unsigned i=0;i<4;++i){
        unsigned a=magnitude((int8_t)(taps>>(8*i)))*22u;
        if(a>levels[i])levels[i]=a;
    }
#endif
}
static inline unsigned lit(unsigned x,unsigned y,unsigned base){
    int m=wave[4][x],u=x<20?x:39-x;
#if REVIEW_MODE==0
    int h=22+wave[4][(x+frame_pose)&31]/2;
    return base || magnitude((int)y-h)<=1;
#elif REVIEW_MODE==1 || REVIEW_MODE==4
    return base;
#elif REVIEW_MODE==2
    return base || magnitude((int)y-10-m/2)<=1;
#elif REVIEW_MODE==3
    unsigned i=y*20+u;
    int d=review_radius[i]+wave[4][review_angle[i]]/2-(int)(frame_pose&15);
    return (d&15)<3;
#elif REVIEW_MODE==5
    int a=wave[0][x]+wave[1][x],b=wave[2][x]+wave[3][x];
    return base || magnitude((int)y-12-limit(a/3,-9,9))<=1 ||
                   magnitude((int)y-26+limit(b/3,-8,8))<=1;
#elif REVIEW_MODE==6
    return base;
#elif REVIEW_MODE==7
    if(y<29)return base;
    return magnitude((int)y-wave[0][x])<=1 ||
           magnitude((int)y-wave[1][(x+9)&31])<=1;
#elif REVIEW_MODE==8 || REVIEW_MODE==9
    unsigned pane,center,radius;int value;
#if REVIEW_MODE==8
    if(y>=36){
        unsigned bar=x/5;
        return x-bar*5<4 && 48-y<=held[bar];
    }
    if(y>=24){center=29;radius=5;value=m;}
    else{pane=(y>=12)*2+(x>=20);center=y>=12?17:5;radius=5;value=wave[pane][(x-(x>=20?20:0))*2];}
#else
    pane=y<9?0:y<18?1:y<30?4:y<39?2:3;
    center=pane==0?4:pane==1?13:pane==4?24:pane==2?34:43;
    radius=pane==4?5:4;value=wave[pane][x];
#endif
    int d=limit(value/2,-(int)radius,(int)radius);
    return (int)y>=(int)center+(d<0?d:0) && (int)y<=(int)center+(d>0?d:0);
#else
    /* Two balanced halves. Each bar has a matching outside margin and a
       two-cell gutter. Spectrum frequencies climb outward from the center. */
#if REVIEW_MODE==11
    unsigned bar=x/10,local=x-bar*10;
    return local>=1 && local<=8 && 48-y<=held[bar];
#else
    unsigned bar=x/5,local=x-bar*5;
    return local>=1 && local<=3 && 48-y<=held[bar<4?6-2*bar:2*(bar-4)+1];
#endif
#endif
}
static inline void review_line(unsigned line,unsigned start,unsigned fill){
    if(line==232){reset_streams();return;}
    if(line==230){
        ++fieldno;
        if(cooldown)--cooldown;
        unsigned threshold=floor_energy+(floor_energy>>3)+2;
        if(energy>threshold && !cooldown){attack+=3+((energy-floor_energy)>>3);flash=5;cooldown=5;}
        else if(flash)--flash;
        floor_energy=(3*floor_energy+energy)>>2;energy=0;
        if((fieldno&3)==1 && (step==0 || row==48)){
            if(row==48)front^=1;
            step=1;row=reg=0;origin=start;ink=(fieldno>>3)&31;
            phase+=(REVIEW_MODE==5?0:1)+attack*(REVIEW_MODE==6?3:1);frame_pose=phase&15;frame_flash=flash;
            attack>>=1;
            for(unsigned i=0;i<8;++i){
                unsigned h=levels[i]>>(REVIEW_MODE==8?3:2);
                unsigned ceiling=REVIEW_MODE==8?12:48;
                if(h>ceiling)h=ceiling;
                held[i]=h>=held[i]?h:(3*held[i]+h)>>2;levels[i]=0;
            }
        }
        return;
    }
    if(line<42 || line>232)return;
    uint32_t taps=review_taps[(start>>4)&63];
    if(!(line&15))review_audio((int)ring[start&(RING-1)]-16,taps);
    if(step==0 || row>=48)return;
    if(step<=40){
        unsigned x=step++-1;
        /* Read behind the playhead. The complete window is already mixed. */
        unsigned at=origin+8*x;
        uint32_t voices=review_taps[(at>>4)&63];
        wave[4][x]=(int)ring[at&(RING-1)]-16;
#if REVIEW_MODE==7
        wave[0][x]=36+wave[4][x]/3;
        wave[1][x]=43+wave[4][x]/4;
#else
        for(unsigned c=0;c<4;++c)wave[c][x]=(int8_t)(voices>>(8*c));
#endif
        return;
    }
    unsigned half=reg>=3,sub=reg-(half?3:0),width=sub?8:4;
    unsigned first=half*20+(sub==0?0:sub==1?4:12);
    unsigned bits=0;
#if REVIEW_MODE<8 && REVIEW_MODE!=3
    unsigned pose=review_pose[frame_pose*32+((row*171)>>8)];
#else
    unsigned pose=0;
#endif
#if REVIEW_MODE==8 || REVIEW_MODE==10 || REVIEW_MODE==11
    if(REVIEW_MODE!=8 || row>=36){
        for(unsigned i=0;i<(REVIEW_MODE==11?4:8);++i)
            if(48-row<=held[i])bits|=review_bars[6*i+reg];
    }else
#endif
    for(unsigned i=0;i<width;++i){
        unsigned x=first+i,u=x<20?x:39-x;
        if(lit(x,row,(pose>>u)&1))bits|=1u<<(sub==0?4+i:sub==1?7-i:i);
    }
#if REVIEW_MODE==8
    /* Leave a two-column gutter between the channel panes, even at silence.
       Column 19 is left PF2 bit 7. Column 20 is right PF0 bit 4. */
    if(row<24){
        if(reg==2)bits&=~0x80u;
        if(reg==3)bits&=~0x10u;
    }
#endif
    pics[front^1][reg][row]=bits;
    if(++reg==6){
        reg=0;
        unsigned color=review_colors[(ink+(row>>2))&31];
#if REVIEW_MODE==1
        if(frame_flash && row>=20 && row<=27)color=REVIEW_WHITE;
#elif REVIEW_MODE==9
        if(row>=18 && row<30)color=REVIEW_WHITE;
        else color=review_secondary[(ink+(row>>2))&31];
#endif
        pics[front^1][6][row++]=color;
    }
}
