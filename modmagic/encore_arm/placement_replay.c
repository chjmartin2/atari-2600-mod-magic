/* Host-only planner. The compiled song decoder and mixer produce the access
   trace, including loops, retriggers, packet formats and crossings within a
   block. Only the storage backend and the passage of time are simulated. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct {
    size_t start;
    unsigned segments, events, score_reads, score_calls, reset_after;
} Block;
static Block current;
static uint16_t *accesses;
/* Optional histogram for the host's single-threaded deadline-recovery pass. */
static uint64_t *miss_focus;
static size_t length, capacity;
static int trace_tiles;
static uint8_t seen_tiles[4096];
/* One block mixes at most 16 sample points from each of four voices. */
static unsigned group[64], previous_group[64], group_size, previous_size;
static void trace_tile(unsigned tile) {
    if(tile>=4096) exit(2);
    if(trace_tiles==2) {
        for(unsigned i=0;i<group_size;++i) if(group[i]==tile) return;
        if(group_size==64) exit(2);
        group[group_size++]=tile;
        return;
    }
    if(!seen_tiles[tile]) { printf("%u\n",tile); seen_tiles[tile]=1; }
}
static void flush_group(void) {
    /* An unchanged group is already in the sector cache. Count arrivals. */
    if(group_size!=previous_size || memcmp(group,previous_group,group_size*sizeof(*group))) {
        for(unsigned i=0;i<group_size;++i) printf("%u ",group[i]);
        putchar('\n');
        memcpy(previous_group,group,group_size*sizeof(*group));
        previous_size=group_size;
    }
    group_size=0;
}
#define ENCORE_TRACE_TILE(tile) trace_tile(tile)
static void trace_access(unsigned voice,unsigned sector) {
    if(trace_tiles) return;
    if(sector>=1024) { fputs("Instrument sector outside bank\n",stderr); exit(2); }
    if(length==capacity) {
        capacity=capacity ? capacity*2 : 4096;
        uint16_t *next=realloc(accesses,capacity*sizeof(*next));
        if(!next) { fputs("Out of memory tracing mixer\n",stderr); exit(2); }
        accesses=next;
    }
    accesses[length++]=(uint16_t)(sector | voice<<10);
    ++current.segments;
}
#define ENCORE_TRACE_EVENTS() (++current.events)
#define ENCORE_TRACE_RESET() (current.reset_after=current.segments+1)
#define ENCORE_TRACE_ACCESS(c,p) trace_access(c,p)
#include "mix.c"

static uint8_t bank[524288];
static unsigned metadata_sector=~0u;
int hsd_open(Hsd *s,const char name[11]) { (void)name; s->size=sizeof bank; return 0; }
int hsd_read(Hsd *s,uint8_t *dst,unsigned n) { (void)s; memcpy(dst,bank,n); return 0; }
int stage_read(unsigned pos,uint8_t *dst,unsigned n) { (void)pos;(void)dst;(void)n;return 0; }
void hsd_checkpoint(void) {}
int hsd_block(Hsd *s,uint32_t sector,uint8_t *dst) {
    if(sector>=1024) return 1;
    if(dst==s->buf) {
        ++current.score_calls;
        current.score_reads+=metadata_sector!=sector;
        metadata_sector=sector;
    }
    memcpy(dst,bank+sector*512,512);
    return 0;
}

typedef struct { uint64_t misses, reads, first_miss, minimum_at; unsigned minimum; uint64_t score_reads; } Estimate;
/* One service opportunity per scanline, two samples consumed per line, a
   publication every 16 samples. A full ring withholds the next service. */
static Estimate replay_until(const Block *blocks,size_t count,const uint8_t local[1024],
                             int embedded,double read_cost,double weights[1024],int protect_fifo,
                             uint64_t miss_limit) {
    Estimate out={.minimum=832};
    unsigned tags[4]={~0u,~0u,~0u,~0u}, preferred_slot[4]={0,1,2,3};
    size_t stamps[4]={0};
    unsigned fill=832;
    double credit=0;
    uint64_t played=0;
    for(size_t i=0;i<count;++i) {
        Block b=blocks[i];
        double work=0.9932+0.9837*b.segments+0.7053*b.events;
#ifdef SONG_FIRST_TILE
        /* Conservative allowance for the additional flash address translation.
           Separate from the measured cost of a linear mixer segment. */
        work+=0.25*b.segments;
#endif
        if(!embedded) {
            work+=read_cost*b.score_reads+1.5*b.score_calls;
            out.score_reads+=b.score_reads;
        }
        /* Give greater weight to misses that occur with little audio left.
           Repeat the search using simple frequency as an independent seed. */
        double deficit=fill<832 ? (832-fill)/128.0 : 0.0;
        double weight=1+(protect_fifo ? deficit*deficit : 0);
        for(size_t j=b.start;j<=b.start+b.segments;++j) {
            if(b.reset_after==j-b.start+1) {
                for(unsigned c=0;c<4;++c) { tags[c]=~0u; preferred_slot[c]=c; stamps[c]=0; }
            }
            if(j==b.start+b.segments) break;
            unsigned ref=accesses[j],sector=ref&1023,c=ref>>10;
            if(local[sector]) continue;
            unsigned slot=preferred_slot[c];
            if(tags[slot]!=sector) {
                for(slot=0;slot<4 && tags[slot]!=sector;++slot) {}
                if(slot==4) {
                    slot=0;
                    for(unsigned k=1;k<4;++k) if(stamps[k]<stamps[slot]) slot=k;
                    tags[slot]=sector;
                    work+=read_cost;
                    if(weights) weights[sector]+=weight;
                    ++out.reads;
                } else work+=1.0/3.0;
                preferred_slot[c]=slot;
            }
            stamps[slot]=j+1;
        }
        if(i<52) continue; /* Startup prefill warms the same resident pages. */
        if(fill>=1008) {
            unsigned idle=(fill-1008)/2+1;
            fill-=2*idle;
            played+=2*idle;
        }
        double needed=work-credit;
        unsigned lines=needed>0 ? (unsigned)needed+(needed>(unsigned)needed) : 0;
        unsigned demand=lines*2;
        if(demand>fill) {
            if(!out.misses) out.first_miss=played+fill;
            out.misses+=(demand-fill)/2;
            if(miss_focus) {
                /* Include the few frames of reads that depleted the FIFO.
                   Repeated references identify pages shared by those bursts. */
                for(size_t h=i>110?i-110:0;h<=i;++h) {
                    Block b=blocks[h];
                    for(size_t p=b.start;p<b.start+b.segments;++p) {
                        unsigned sector=accesses[p]&1023;
                        if(!local[sector]) miss_focus[sector]+=demand-fill;
                    }
                }
            }
            /* Misses can only accumulate. Partial estimates are consumed only
               by losing exchange trials, never by the report or page weights. */
            if(out.misses>miss_limit) return out;
            demand=fill;
        }
        fill-=demand;
        played+=demand;
        if(fill<out.minimum) { out.minimum=fill; out.minimum_at=played; }
        fill+=16;
        credit=fill>1008 ? 0 : lines-needed;
    }
    return out;
}

static Estimate replay(const Block *blocks,size_t count,const uint8_t local[1024],
                       int embedded,double read_cost,double weights[1024],int protect_fifo) {
    return replay_until(blocks,count,local,embedded,read_cost,weights,protect_fifo,UINT64_MAX);
}

static void print_estimate(Estimate r) {
    printf(" %llu %u %llu %llu %llu %llu",(unsigned long long)r.misses,r.minimum,
           (unsigned long long)r.first_miss,(unsigned long long)r.reads,
           (unsigned long long)r.score_reads,(unsigned long long)r.minimum_at);
}

static int improves(Estimate n, Estimate s, Estimate best_n, Estimate best_s) {
    if(n.misses!=best_n.misses) return n.misses<best_n.misses;
    if(s.misses!=best_s.misses) return s.misses<best_s.misses;
    if(s.minimum!=best_s.minimum) return s.minimum>best_s.minimum;
    if(n.minimum!=best_n.minimum) return n.minimum>best_n.minimum;
    return n.reads<best_n.reads;
}

/* At the actually linked budget, test exchanges that the greedy allocations
   cannot reach. Only accept a change after replaying the entire trace. */
static void recover_deadlines(const Block *blocks,size_t count,uint8_t local[1024],int embedded,
                              Estimate *nominal,Estimate *slow) {
    for(unsigned round=0;round<6 && (nominal->misses || slow->misses);++round) {
        uint64_t focus[1024]={0};
        miss_focus=focus;
        replay(blocks,count,local,embedded,69.484375,NULL,0);
        replay(blocks,count,local,embedded,71.25,NULL,0);
        miss_focus=NULL;
        unsigned add=1024,drop=1024;
        for(unsigned k=0;k<16;++k) {
            unsigned fresh=0;
            for(unsigned j=1;j<1024;++j) if(focus[j]>focus[fresh]) fresh=j;
            if(!focus[fresh]) break;
            focus[fresh]=0;
            local[fresh]=1;
            for(unsigned old=0;old<1024;++old) {
                if(old==fresh || !local[old]) continue;
                local[old]=0;
                uint64_t limit=nominal->misses+slow->misses;
                Estimate s=replay_until(blocks,count,local,embedded,71.25,NULL,0,limit);
                if(s.misses<=limit) {
                    Estimate n=replay_until(blocks,count,local,embedded,69.484375,NULL,0,limit-s.misses);
                    uint64_t total=n.misses+s.misses;
                    if(total<limit || (total==limit && (n.misses<nominal->misses ||
                        (n.misses==nominal->misses && s.minimum>slow->minimum)))) {
                        *nominal=n; *slow=s; add=fresh; drop=old;
                    }
                }
                local[old]=1;
            }
            local[fresh]=0;
            if(!nominal->misses && !slow->misses) break;
        }
        if(add==1024) break;
        local[drop]=0; local[add]=1;
    }
}

static void refine(const Block *blocks,size_t count,uint8_t local[1024],int embedded) {
    Estimate nominal=replay(blocks,count,local,embedded,69.484375,NULL,0);
    Estimate slow=replay(blocks,count,local,embedded,71.25,NULL,0);
    for(unsigned round=0;round<2 && (slow.misses || nominal.misses);++round) {
        double weights[1024]={0};
        replay(blocks,count,local,embedded,71.25,weights,1);
        unsigned add=0,drop=0;
        for(unsigned candidate=0;candidate<2;++candidate) {
            unsigned fresh=0;
            for(unsigned k=1;k<1024;++k) if(weights[k]>weights[fresh]) fresh=k;
            if(!weights[fresh]) break;
            weights[fresh]=0;
            local[fresh]=1;
            for(unsigned old=0;old<1024;++old) {
                if(!local[old] || old==fresh) continue;
                local[old]=0;
                Estimate n=replay_until(blocks,count,local,embedded,69.484375,NULL,0,nominal.misses);
                if(n.misses<=nominal.misses) {
                    uint64_t limit=n.misses==nominal.misses ? slow.misses : UINT64_MAX;
                    Estimate s=replay_until(blocks,count,local,embedded,71.25,NULL,0,limit);
                    if(improves(n,s,nominal,slow)) {
                        nominal=n;slow=s;add=fresh;drop=old;
                    }
                }
                local[old]=1;
            }
            local[fresh]=0;
        }
        if(add==drop) break;
        local[add]=1;local[drop]=0;
    }
    if(slow.misses<=2048 && (slow.misses || nominal.misses)) {
        uint8_t trial_pages[1024];
        memcpy(trial_pages,local,sizeof trial_pages);
        Estimate n=nominal,s=slow;
        recover_deadlines(blocks,count,trial_pages,embedded,&n,&s);
        if(improves(n,s,nominal,slow)) {
            memcpy(local,trial_pages,sizeof trial_pages);
            nominal=n; slow=s;
        }
    }
    print_estimate(nominal);
    print_estimate(slow);
    for(unsigned k=0;k<1024;++k) if(local[k]) printf(" %u",k);
    putchar('\n');
}

int main(int argc,char **argv) {
    if(argc<4) return 1;
    FILE *f=fopen(argv[1],"rb");
    if(!f || fread(bank,1,sizeof bank,f)!=sizeof bank) return 1;
    fclose(f);
    unsigned budget=(unsigned)atoi(argv[2]);
    trace_tiles=strcmp(argv[3],"groups")==0 ? 2 : strcmp(argv[3],"tiles")==0;
    if(budget>64 || !music_open()) return 1;
    /* Include the song-to-loop transition to cover consumption of the last
       buffered samples. This also exercises the initial row after repeat. */
    size_t count=((uint64_t)SONG_FRAMES*524+1024+15)/16;
    Block *blocks=calloc(count,sizeof(*blocks));
    if(!blocks) return 2;
    uint8_t output[16];
    for(size_t i=0;i<count;++i) {
        current=(Block){.start=length};
        music_block(output,16);
        if(music_error()) return 2;
        if(trace_tiles==2) flush_group();
        blocks[i]=current;
    }
    if(trace_tiles) { free(blocks); return 0; }
    int embedded=atoi(argv[3]);
    if(argc>=5 && strcmp(argv[4],"compare")==0) {
        uint8_t local[1024]={0};
        for(int i=5;i<argc;++i) {
            unsigned sector=(unsigned)atoi(argv[i]);
            if(sector>=1024) return 1;
            local[sector]=1;
        }
        /* COST31 four spaced sectors: 180.01 Stella scanlines versus
           277.98 on the recorded card. Keep all other costs identical. */
        print_estimate(replay(blocks,count,local,embedded,180.01/4,NULL,0));
        putchar('\n');
    } else if(argc>4) {
        uint8_t local[1024]={0};
        for(int i=4;i<argc;++i) {
            unsigned sector=(unsigned)atoi(argv[i]);
            if(sector>=1024) return 1;
            local[sector]=1;
        }
        refine(blocks,count,local,embedded);
    } else for(unsigned strategy=0;strategy<2;++strategy) {
        uint8_t local[1024]={0};
        int added=-1;
        for(unsigned n=0;n<=budget;++n) {
            double weights[1024]={0};
            Estimate stress=replay(blocks,count,local,embedded,71.25,weights,strategy);
            Estimate nominal=replay(blocks,count,local,embedded,69.484375,NULL,0);
            printf("%u %d",strategy,added);
            print_estimate(nominal);
            print_estimate(stress);
            putchar('\n');
            unsigned best=0;
            for(unsigned k=1;k<1024;++k) if(weights[k]>weights[best]) best=k;
            if(!weights[best]) break;
            local[best]=1;
            added=(int)best;
        }
    }
    free(blocks);
    free(accesses);
    return 0;
}
