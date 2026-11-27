/* Native sample-equivalence check. Timing is verified independently. */
#include <stdio.h>
#include <string.h>
#include "mix.c"

static unsigned char fixture[524288];
static int staged;
void hsd_checkpoint(void) {}
int hsd_open(Hsd *s,const char name[11]) { (void)name;s->size=sizeof fixture;return 0; }
int hsd_read(Hsd *s,uint8_t *dst,unsigned n) { (void)s;memcpy(dst,fixture,n);return 0; }
int hsd_block(Hsd *s,uint32_t sector,uint8_t *dst) {
    (void)s;
    if(sector>=1024) return 1;
    memcpy(dst,fixture+sector*512,512);
    return 0;
}
int stage_read(unsigned offset,uint8_t *dst,unsigned n) {
    if(!staged || offset>sizeof fixture || n>sizeof fixture-offset) return 0;
    memcpy(dst,fixture+offset,n);
    return 1;
}
int main(int argc,char **argv) {
    if(argc!=4) return 2;
    FILE *bank=fopen(argv[1],"rb"),*audio=fopen(argv[3],"wb");
    if(!bank || !audio || fread(fixture,1,sizeof fixture,bank)!=sizeof fixture) return 2;
    fclose(bank);
    staged=strcmp(argv[2],"staged")==0;
    if(!music_open() || music_source()!=(staged ? STAGED : CARD)) return 2;
    for(uint64_t sample=0;sample<(uint64_t)SONG_FRAMES*524+1024;sample+=16) {
        uint8_t out[16];
        music_block(out,16);
        if(music_error() || fwrite(out,1,sizeof out,audio)!=sizeof out) return 1;
    }
    return fclose(audio)!=0;
}
