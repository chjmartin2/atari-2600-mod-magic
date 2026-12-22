#include <stdint.h>
#include "disk.h"
#include "stage.h"
#include "performance.h"
#ifdef STUDIO_PF_CHANNELS
extern volatile int8_t studio_channels[WIDE_VOICE_SLOTS][4];
extern volatile uint8_t studio_channel_cursor, studio_channel_record;
#endif
extern void hsd_checkpoint(void);
static Hsd disk;
static unsigned staged,failure;
static uint8_t caches[4][512], sb[64];
static unsigned tags[4],scoretag,cp,block,next,opcode;
typedef struct {unsigned page,phase,step,vol;} Voice;
static Voice voices[4];
unsigned music_error(void){return failure;}
static unsigned scorebyte(void){
 unsigned tag=cp>>6;
 if(tag!=scoretag){
   hsd_checkpoint();
   if(staged){if(!stage_read(tag<<6,sb,64))failure=5;}
   else{
    if(hsd_block(&disk,cp>>9,disk.buf))failure=6;
    for(unsigned i=0;i<64;i++){sb[i]=disk.buf[(cp&448)+i];if((i&15)==15)hsd_checkpoint();}
   }
   scoretag=tag;hsd_checkpoint();
 }
 return sb[cp++&63];
}
static unsigned operand(const uint32_t *tab){
 unsigned b=scorebyte(); if(b!=255)return tab[b];
 b=scorebyte();unsigned k=scorebyte();return b+(k<<8)+(scorebyte()<<16);
}
static void advance(void){
 if(cp>=SCORE_END){next=SONG_BLOCKS;return;}
 opcode=scorebyte();unsigned dt=opcode>>5;
 if(dt==7){unsigned shift=0,b;do{b=scorebyte();dt+=(b&127)<<shift;shift+=7;}while(b&128);}
 next+=dt;
}
static void reset(void){
 cp=SCORE_START;scoretag=~0u;block=next=0;
 for(unsigned c=0;c<4;c++){voices[c]=(Voice){0};tags[c]=~0u;}
 advance();
}
int music_open(void){
 uint8_t h[32];failure=0;staged=1;
 for(unsigned i=0;i<32;i+=8){
  if(!stage_read(i,h+i,8)){staged=0;break;}
  for(unsigned j=i;j<i+8;j++)if(h[j]!=signature[j])staged=0;
  if(!staged)break;hsd_checkpoint();
 }
 if(!staged){
  if(hsd_open(&disk,SCORE_FAT_NAME)||hsd_size(&disk)!=524288||hsd_read(&disk,h,32)){failure=1;return 0;}
  for(unsigned i=0;i<32;i++)if(h[i]!=signature[i]){failure=2;return 0;}
 }
 reset();return 1;
}
static const uint8_t* packet(unsigned pos,unsigned c){
 unsigned addr=AUDIO_BASE+(pos<<6),shift=staged?7:9,tag=addr>>shift;
 unsigned local=local_page[addr>>9];if(local)return local_pcm+((local-1)<<9)+(addr&511);
 if(tags[c]!=tag){
  hsd_checkpoint();
  if(staged){if(!stage_read(tag<<7,caches[c],128))failure=3;}
  else if(hsd_block(&disk,tag,caches[c]))failure=4;
  tags[c]=tag;hsd_checkpoint();
 }
 return caches[c]+(addr&((1u<<shift)-1));
}
static void mix(unsigned c,int *acc,unsigned n){
 Voice *v=&voices[c];if(!v->vol)return;
 unsigned page=v->page, ph=v->phase,step=v->step;
 unsigned i=0;
 while(i<n && page<CHUNKS){
  const uint8_t *data=packet(page,c);const int8_t *book=books+16u*classes[page];
  while(i<n && ph<(128u<<16)){
   unsigned j=ph>>16, q=data[j>>1],a=(q>>(4*(j&1)))&15;
   unsigned k=j+(j!=127),b=(data[k>>1]>>(4*(k&1)))&15;
   int x=book[a],y=book[b];
   acc[i++]+=(x*16+((y-x)*(int)((ph>>12)&15)))*(int)v->vol;
   ph+=step;
   if((i&3)==0)hsd_checkpoint();
  }
  page+=ph>>23;ph&=(1u<<23)-1;
 }
 v->phase=ph;v->page=page;
}
void music_block(uint8_t *out,unsigned n){
 if(block>=SONG_BLOCKS)reset();
 while(block==next && cp<=SCORE_END){
  Voice *v=&voices[opcode&3];
  if(opcode&4)v->vol=scorebyte();
  if(opcode&8){unsigned pos=operand(addresses);v->page=pos>>9;v->phase=(pos&511)<<14;}
  if(opcode&16)v->step=operand(steps);
  hsd_checkpoint();advance();
 }
 int acc[16]={0};
#ifdef STUDIO_PF_CHANNELS
 unsigned cursor=studio_channel_cursor;
 for(unsigned c=0;c<4;c++){
  int prior=acc[0];
  mix(c,acc,n);
  if(studio_channel_record){
   int level=(acc[0]-prior)>>12;
   studio_channels[cursor][c]=(int8_t)(level<-31?-31:level>32?32:level);
  }
 }
 if(studio_channel_record)studio_channel_cursor=(cursor+1)&(WIDE_VOICE_SLOTS-1);
#else
 for(unsigned c=0;c<4;c++)mix(c,acc,n);
#endif
 for(unsigned i=0;i<n;i++){
  int v=15+(((acc[i]>>4)*(int)GAIN+32768)>>16);
  out[i]=v<0?0:v>30?30:v;
 }
 block++;
}
