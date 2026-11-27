#include "disk.h"
#ifndef HSD_PROFILE_PHASE
#define HSD_PROFILE_PHASE(n) ((void)0)
#endif
#ifdef HSD_COOPERATIVE
extern void hsd_checkpoint(void);
#define YIELD_CPU() hsd_checkpoint()
#else
#define YIELD_CPU() ((void)0)
#endif
#ifdef HSD_HOST
/* Native test or host integration supplies a sector device. */
extern int hsd_backend_init(Hsd *s);
extern int hsd_backend_sector(Hsd *s,uint32_t lba,uint8_t *dst);
#else
#define REG(a) (*(volatile uint32_t *)(a))
#define FDIR REG(0x3fffc000u)
#define FMASK REG(0x3fffc010u)
#define FPIN REG(0x3fffc014u)
#define FSET REG(0x3fffc018u)
#define FCLR REG(0x3fffc01cu)
#define PINSEL0 REG(0xe002c000u)
#define SCS REG(0xe01fc1a0u)
#define PCONP REG(0xe01fc0c4u)
#define APBDIV REG(0xe01fc100u)
#define SPCR REG(0xe0020000u)
#define SPSR REG(0xe0020004u)
#define SPDR REG(0xe0020008u)
#define SPCCR REG(0xe002000cu)
#define SD_CS (1u<<29)
#define EE_CS (1u<<7)
#define CS (SD_CS|EE_CS)
typedef struct { uint32_t mux,scs,dir,mask,cs,cr,ccr,power; unsigned quota,step,fault; } SpiState;
/* Board wiring verified in the released Harmony eeloader_ntsc.bin, SD
   command sender at file offset 0x2e00. P0.7 is EEPROM; keep it deselected
   during SD transfers. Restore previous pin mux, SPI and fast GPIO state. */
static void claim(SpiState *p,unsigned divisor) {
    /* PCLK = CCLK, CCLK/2 or CCLK/4. Four, two or one fast bytes
       span ~4.6 us on the nominal 70 MHz cart. The divider belongs to
       CDFJ and is read here only. */
    unsigned apb=APBDIV&3u;
    p->step=divisor>10?1:apb==1?4:apb==2?2:1;
    p->quota=p->step;p->fault=0;
    p->power=PCONP; PCONP=p->power|(1u<<8);
    p->scs=SCS; SCS=p->scs|1u;
    p->mux=PINSEL0; p->dir=FDIR; p->mask=FMASK;
    p->cr=SPCR; p->ccr=SPCCR;
    FMASK=p->mask & ~CS;
    p->cs=FPIN & CS;
    FSET=CS; FDIR=p->dir|CS;
    PINSEL0=(p->mux & ~0xff00u)|0x1500u;
    SPCCR=divisor; SPCR=0x820;
    (void)SPSR; (void)SPDR;
}
static void release(const SpiState *p) {
    FSET=CS;
    SPCR=p->cr; SPCCR=p->ccr;
    PINSEL0=p->mux;
    /* A sector can span the transition from a ROM boot call to a RIOT
       audio call. Only restore the chip selects owned by this transfer. */
    FDIR=(FDIR & ~CS) | (p->dir & CS);
    FCLR=(p->dir & CS) & ~p->cs;
    FMASK=p->mask; SCS=p->scs; PCONP=p->power;
}
/* Every byte, R1 wait, token wait and idle transition has an upper bound. */
static void spi_yield(SpiState *p) {
#ifdef HSD_COOPERATIVE
    /* An in-flight card command keeps CS asserted. Normal mapper accesses
       are confined to the Atari bus, with both CS lines masked off. */
    FMASK=p->mask;
    hsd_checkpoint();
    p->mask=FMASK;
    FMASK=p->mask & ~CS;
#else
    (void)p;
#endif
}
static int byte(SpiState *p,unsigned out) {
    if(p->fault)return -1;
    SPDR=out;
    for (unsigned wait=4096;wait;--wait) {
        unsigned sr=SPSR;
        if (sr & 0x78u) { (void)SPDR;p->fault=1;return -1; }
        if (sr & 0x80u) {
            int data=(int)(SPDR & 255u);
            if (!--p->quota){p->quota=p->step;spi_yield(p);}
            return data;
        }
        if ((wait & 31u)==1u) spi_yield(p);
    }
    p->fault=1;return -1;
}
static void finish(SpiState *p) { FSET=SD_CS; if(!p->fault)(void)byte(p,0xff); }
static int command(SpiState *p,unsigned cmd,uint32_t arg,unsigned crc) {
    FCLR=SD_CS;
    if (byte(p,0xff)<0 || byte(p,0x40|cmd)<0) return -1;
    for (int shift=24;shift>=0;shift-=8)
        if (byte(p,(arg>>shift)&255u)<0) return -1;
    if (byte(p,crc)<0) return -1;
    for (unsigned n=0;n<64;n++) {
        int r=byte(p,0xff);
        if (r<0 || !(r&0x80)) return r;
    }
    return -1;
}
static int simple(SpiState *p,unsigned cmd,uint32_t arg,unsigned crc) {
    int r=command(p,cmd,arg,crc); finish(p); return r;
}
static int word32(SpiState *p,uint32_t *value) {
    uint32_t v=0;
    for (unsigned n=0;n<4;n++) {
        int r=byte(p,0xff); if (r<0) return 0; v=(v<<8)|(unsigned)r;
    }
    *value=v; return 1;
}
static int hsd_backend_init(Hsd *s) {
    SpiState saved; uint32_t ext=0;
    int ok=0;
    claim(&saved,176);
    for (unsigned n=0;n<12;n++) if (byte(&saved,0xff)<0) goto done;
    for (unsigned retry=0;retry<12;retry++){
        if (simple(&saved,0,0,0x95)==1) { ok=1; break; }
    }
    if (!ok) goto done;
    ok=0;
    int r=command(&saved,8,0x1aa,0x87);
    int v2=r==1;
    if (v2) {
        if (!word32(&saved,&ext) || (ext&0xfffu)!=0x1aa) goto done;
    } else if(r!=5) goto done;
    finish(&saved);
    unsigned tries;
    for (tries=0;tries<1500;tries++) {
        if (simple(&saved,55,0,1)!=1) goto done;
        r=simple(&saved,41,v2?0x40000000u:0,1);
        if (r==0) break;
        if (r!=1) goto done;
    }
    if (tries==1500) goto done;
    if (command(&saved,58,0,1)!=0 || !word32(&saved,&ext)) goto done;
    finish(&saved);
    if (!(ext & 0x80000000u)) goto done;
    s->high_capacity=(uint8_t)(v2 && (ext & 0x40000000u));
    if (!s->high_capacity && simple(&saved,16,512,1)!=0) goto done;
    ok=1;
done:
    finish(&saved); release(&saved);
    return ok?HSD_OK:HSD_CARD;
}
/* Poll one already launched transfer. Data-phase polling runs with the normal
   mapper GPIO mask restored. It can yield while the SPI shifter keeps going. */
static int completed(void) {
    for (unsigned batches=128;batches;--batches) {
        unsigned spins=16;
        do {
            unsigned sr=SPSR;
            if (sr&0xf8u) {
                int data=(int)(SPDR&255u);
                return sr&0x78u?-1:data;
            }
        } while(--spins);
        YIELD_CPU();
    }
    return -1;
}
static int payload(SpiState *p,uint8_t *dst) {
    int result=HSD_IO;
    /* CS stays low; data-phase GPIO writes are unnecessary. Starting the
       next clock train before the store and checkpoint overlaps that work
       (or a complete 6507 callback) with shifting the next incoming byte. */
    FMASK=p->mask;
    SPDR=0xff;
    YIELD_CPU();
    uint8_t *end=dst+512;
    while (dst!=end) {
        for (unsigned i=p->step;i;--i) {
            int data=completed(); if(data<0)goto done;
            SPDR=0xff;
            *dst++=(uint8_t)data;
        }
        YIELD_CPU();
    }
    /* The transfer launched after the last data byte is already CRC byte 1. */
    if(completed()<0)goto done;
    SPDR=0xff;
    if(completed()>=0)result=HSD_OK;
done:
    if(result!=HSD_OK)p->fault=1;
    p->mask=FMASK; FMASK=p->mask & ~CS;
    return result;
}
static int hsd_backend_sector(Hsd *s,uint32_t lba,uint8_t *dst) {
    SpiState saved;
    if (!s->high_capacity && lba>0x7fffffu) return HSD_IO;
    /* LPC2103 S0SPCCR accepts even dividers from 8 upward. After card
       initialization this is at most 8.75 MHz at a 70 MHz peripheral clock. */
#if ENCORE_RATE == 4
    claim(&saved,8);
#else
    claim(&saved,10);
#endif
    int result=HSD_IO;
    HSD_PROFILE_PHASE(1);
    if(command(&saved,17,s->high_capacity?lba:lba<<9,1)!=0) goto done;
    HSD_PROFILE_PHASE(2);
    for(unsigned n=0;n<24000;n++) {
        int token=byte(&saved,0xff);
        if(token==0xfe) { HSD_PROFILE_PHASE(3); result=payload(&saved,dst); break; }
        if(token!=0xff) break;
    }
done:
    HSD_PROFILE_PHASE(0);
    finish(&saved); release(&saved);
    return result;
}
#endif

static uint16_t le16(const uint8_t *p){ return (uint16_t)(p[0]|((uint16_t)p[1]<<8)); }
static uint32_t le32(const uint8_t *p){ return le16(p)|((uint32_t)le16(p+2)<<16); }
static int sector(Hsd *s,uint32_t n) {
    if (s->cached && s->cached_lba==n) return HSD_OK;
    s->cached=0;
    if (hsd_backend_sector(s,n,s->buf)) return HSD_IO;
    s->cached_lba=n;s->cached=1;return HSD_OK;
}
static int valid(const Hsd *s,uint32_t c) {return c>=2 && c-2<s->clusters;}
static int parse(Hsd *s,uint32_t base,uint32_t limit){
    const uint8_t *b=s->buf;
    unsigned spc=b[13], fats=b[16],reserved=le16(b+14),roots=le16(b+17);
    if(le16(b+510)!=0xaa55 || le16(b+11)!=512 || !spc || spc>128 ||
       (spc&(spc-1u)) || !reserved || !fats || fats>4) return HSD_FS;
    uint32_t total=le16(b+19); if(!total) total=le32(b+32);
    uint32_t fsz=le16(b+22); if(!fsz) fsz=le32(b+36);
    if(!total || total>limit || base>0xffffffffu-total || !fsz ||
       fsz>(total>>2) || reserved>=total) return HSD_FS;
    uint32_t fixed=((uint32_t)roots+15u)>>4;
    uint32_t start=reserved+fsz*fats;
    if(start<reserved || start>=total || fixed>=total-start) return HSD_FS;
    uint32_t data=start+fixed;
    unsigned shift=0;
    while((1u<<shift)!=spc) ++shift;
    uint32_t clusters=(total-data)>>shift;
    if(!clusters || clusters>0x0fffffedu) return HSD_FS;
    s->fat_type=(uint8_t)(clusters<4085?12:clusters<65525?16:32);
    if((s->fat_type==32 && (roots!=0 || le16(b+22)!=0)) ||
       (s->fat_type!=32 && !roots)) return HSD_FS;
    uint32_t active=0;
    if(s->fat_type==32 && (le16(b+40)&0x80u)){
        active=le16(b+40)&15u; if(active>=fats) return HSD_FS;
    }
    s->fat=base+reserved+active*fsz; s->fat_sectors=fsz;
    s->root_sector=base+start; s->root_sectors=fixed; s->root_entries=roots;
    s->data=base+data;s->vol=base;s->spc=(uint8_t)spc;s->clusters=clusters;
    s->root_cluster=s->fat_type==32?le32(b+44)&0xfffffffu:0;
    if(s->fat_type==32 && !valid(s,s->root_cluster)) return HSD_FS;
    return HSD_OK;
}
int hsd_mount(Hsd *s){
    uint32_t parts[4],sizes[4]; unsigned count=0;
    s->cached=0;s->fat_type=0;
    if(hsd_backend_init(s)) return HSD_CARD;
    if(sector(s,0)) return HSD_IO;
    if(!parse(s,0,0xffffffffu)) return HSD_OK;
    if(le16(s->buf+510)!=0xaa55) return HSD_FS;
    for(unsigned i=0;i<4;i++){
        const uint8_t *p=s->buf+446+16*i;
        if(p[4] && le32(p+8) && le32(p+12)){
            parts[count]=le32(p+8);sizes[count]=le32(p+12);++count;
        }
    }
    for(unsigned i=0;i<count;i++){
        if(sector(s,parts[i])) continue;
        if(!parse(s,parts[i],sizes[i])) return HSD_OK;
    }
    return HSD_FS;
}
static int next_cluster(Hsd *s,uint32_t c,uint32_t *next){
    if(!valid(s,c)) return HSD_CHAIN;
    uint32_t off=s->fat_type==12?c+(c>>1):s->fat_type==16?c<<1:c<<2;
    uint32_t sec=off>>9;
    if(sec>=s->fat_sectors) return HSD_CHAIN;
    if(sector(s,s->fat+sec)) return HSD_IO;
    unsigned idx=off&511u;
    uint32_t v;
    if(s->fat_type==12){
        unsigned a=s->buf[idx];
        if(idx==511){
            if(sec+1>=s->fat_sectors) return HSD_CHAIN;
            if(sector(s,s->fat+sec+1)) return HSD_IO;
        }
        v=a|((unsigned)s->buf[(idx+1)&511u]<<8);
        v=(c&1u)?v>>4:v&0xfffu;
        if(v>=0xff8u) v=0;
    }else if(s->fat_type==16){
        v=le16(s->buf+idx); if(v>=0xfff8u)v=0;
    }else{
        v=le32(s->buf+idx)&0xfffffffu;if(v>=0xffffff8u)v=0;
    }
    if(v && (!valid(s,v)||v==c)) return HSD_CHAIN;
    *next=v;return HSD_OK;
}
static int slot(Hsd *s,const uint8_t *p,const char name[11]){
    if(!p[0])return -1;
    if(p[0]==0xe5 || (p[11]&0x18u) || p[11]==0x0f) return 0;
    for(unsigned i=0;i<11;i++){
        unsigned a=p[i],b=(unsigned char)name[i];
        if(a>='a'&&a<='z')a-=32;
        if(b>='a'&&b<='z')b-=32;
        if(a!=b)return 0;
    }
    s->file_cluster=le16(p+26);
    if(s->fat_type==32) s->file_cluster|=(uint32_t)(le16(p+20)&0xfffu)<<16;
    s->size=le32(p+28);
    hsd_rewind(s);
    return 1;
}
static uint32_t first(const Hsd *s,uint32_t c){return s->data+(c-2)*s->spc;}
static int index_file(Hsd *s);
int hsd_fopen(Hsd *s,const char name[11]){
    uint32_t c=s->root_cluster;
    /* A 16 MiB FAT32 root-directory search ceiling also bounds broken loops. */
    unsigned budget=32768;
    do{
        uint32_t lba=c?first(s,c):s->root_sector;
        unsigned sectors=c?s->spc:s->root_sectors;
        for(unsigned i=0;i<sectors;i++){
            if(!budget--) return HSD_CHAIN;
            if(sector(s,lba+i))return HSD_IO;
            for(unsigned j=0;j<16;j++){
                YIELD_CPU();
                int m=slot(s,s->buf+32*j,name);
                if(m<0)return HSD_NOT_FOUND;
                if(m>0)return index_file(s);
            }
        }
        if(!c) break;
        int err=next_cluster(s,c,&c);if(err)return err;
    }while(c);
    return HSD_NOT_FOUND;
}
int hsd_open(Hsd *s,const char name[11]){
    int err=hsd_mount(s);return err?err:hsd_fopen(s,name);
}
void hsd_rewind(Hsd *s){s->pos=0;s->cluster_index=0;s->cluster=s->file_cluster;}
int hsd_read(Hsd *s,uint8_t *dst,unsigned count){
    if(s->pos>s->size || count>s->size-s->pos) return HSD_EOF;
    unsigned chunk=(unsigned)s->spc<<9;
    while(count){
        if(!valid(s,s->cluster))return HSD_CHAIN;
        unsigned local=s->pos&(chunk-1u);
        if(!local && s->pos && s->cluster_index*chunk!=s->pos){
            uint32_t n;int err=next_cluster(s,s->cluster,&n);
            if(err || !n)return err?err:HSD_CHAIN;
            s->cluster=n;++s->cluster_index;
        }
        if(sector(s,first(s,s->cluster)+(local>>9)))return HSD_IO;
        unsigned skip=local&511u,take=512u-skip;
        if(take>count)take=count;
        for(unsigned j=0;j<take;j++){dst[j]=s->buf[skip+j]; if((j&31u)==31u)YIELD_CPU();}
        dst+=take;count-=take;s->pos+=take;
    }
    return HSD_OK;
}

/* Cache up to eight contiguous runs and sixteen evenly spaced anchors when
   opening. Typical contiguous SD files require zero FAT reads while playing.
   Fallback seeks on fragmented files begin at the closest cached anchor. */
static int index_file(Hsd *s){
    s->ext_count=0;s->anchors_n=0;s->prefix=0;s->stride_log2=0;
    if(!s->size)return HSD_OK;
    if(!valid(s,s->file_cluster))return HSD_CHAIN;
    unsigned cluster_shift=9;
    for(unsigned n=1;n<s->spc;n<<=1)++cluster_shift;
    uint32_t count=1u+((s->size-1)>>cluster_shift);
    if(count>s->clusters)return HSD_CHAIN;
    while(((count-1)>>s->stride_log2)>=16)++s->stride_log2;
    uint32_t stride=1u<<s->stride_log2,c=s->file_cluster,prev=0;
    for(uint32_t i=0;i<count;i++){
        YIELD_CPU();
        if(!(i&(stride-1u)))s->anchors[s->anchors_n++]=c;
        if(s->prefix==i){
            if(!i||c!=prev+1){
                if(s->ext_count<8){
                    s->ext_start[s->ext_count]=i;
                    s->ext_cluster[s->ext_count++]=c;
                    ++s->prefix;
                }
            }else ++s->prefix;
        }
        prev=c;
        uint32_t n;int err=next_cluster(s,c,&n);
        if(err || (i+1<count ? !n : n!=0))return HSD_CHAIN;
        c=n;
    }
    return HSD_OK;
}
int hsd_block(Hsd *s,uint32_t block,uint8_t *dst){
    if(!s->size || block>((s->size-1)>>9))return HSD_EOF;
    unsigned shift=0;
    while((1u<<shift)!=s->spc)++shift;
    uint32_t idx=block>>shift,c;
    if(idx<s->prefix){
        unsigned e=s->ext_count-1;
        while(s->ext_start[e]>idx)--e;
        c=s->ext_cluster[e]+idx-s->ext_start[e];
    }else{
        unsigned anchor=idx>>s->stride_log2;
        uint32_t i=(uint32_t)anchor<<s->stride_log2;
        c=s->anchors[anchor];
        if(s->cluster_index>=i && s->cluster_index<=idx && valid(s,s->cluster)){
            i=s->cluster_index;c=s->cluster;
        }
        while(i<idx){
            YIELD_CPU();
            uint32_t next;int err=next_cluster(s,c,&next);
            if(err || !next)return err?err:HSD_CHAIN;
            ++i;c=next;
        }
    }
    uint32_t lba=first(s,c)+(block&(s->spc-1u));
    /* The voice owns its destination cache. Keep the filesystem metadata
       cache intact between voice misses, including for fragmented files. */
    if(dst==s->buf){
        if(sector(s,lba))return HSD_IO;
    }else if(hsd_backend_sector(s,lba,dst))return HSD_IO;
    uint32_t left=s->size-(block<<9);
    if(left<512){
        for(unsigned j=(unsigned)left;j<512;j++){
            dst[j]=0;
            if((j&31u)==31u)YIELD_CPU();
        }
        if(dst==s->buf)s->cached=0;
    }
    return HSD_OK;
}
