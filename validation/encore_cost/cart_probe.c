#include <stdint.h>
#include "scope_assets.h"
#define REG(a) (*(volatile uint32_t *)(a))
#define TIMER REG(0xe0008008u)
#define DISPLAY ((volatile uint8_t*)0x40000800)
#define POINTER ((volatile uint32_t*)0x40000098)
#define INCREMENT ((volatile uint32_t*)0x40000124)
enum { CASES=25, METRICS=15, TRIALS=32 };
extern uint32_t bss_begin,bss_end;
extern void switch_task(uint32_t **out,uint32_t **in);
extern int cost_open(void);
extern void cost_prepare(unsigned phase,unsigned trial),cost_run(unsigned phase);
extern unsigned cost_verify(unsigned phase);

static uint32_t stack[192] __attribute__((aligned(8)));
static uint32_t *main_sp,*worker_sp;
static unsigned slice_start,limit,checks,suspended,yields,measuring;
static unsigned phase,ready,done,clock_reference,line_no,awake,reference_start;
unsigned cost_error;
static unsigned durations[3],io_mark,io_start,token_peak,commands;
static unsigned results[CASES][METRICS],mean_remainders[6];
static unsigned screen_words[3],display_field,report_page,reported;
#include "encore_probe_digits.h"

static void task_yield(void) { switch_task(&worker_sp,&main_sp); }
void hsd_checkpoint(void) {
    if(TIMER-slice_start>=limit || ++checks>=16) {
        unsigned start=TIMER;
        task_yield();
        suspended+=TIMER-start;
        ++yields;
    }
}

void cost_io_phase(unsigned next) {
    if(!measuring || phase==19) return;
    unsigned now=TIMER;
    if(io_mark) {
        unsigned delta=now-io_start;
        durations[io_mark-1]+=delta;
        if(io_mark==2 && delta>token_peak) token_peak=delta;
    }
    if(next==1) ++commands;
    io_start=now;
    io_mark=next;
}

static void peak(unsigned *record,unsigned value) {
    if(value>*record) *record=value;
}
/* Accumulate a mean without wrapping a 32-bit sum of long SD waits. */
static void mean(unsigned *record,unsigned slot,unsigned value) {
    unsigned remainder=mean_remainders[slot]+(value&31u);
    *record+=(value>>5)+(remainder>>5);
    mean_remainders[slot]=remainder&31u;
}

static void worker(void) {
    cost_error=cost_open();
    ready=1;
    task_yield();
    for(phase=0;phase<CASES && !cost_error;++phase) {
        unsigned *r=results[phase];
        for(unsigned i=0;i<6;++i) mean_remainders[i]=0;
        for(unsigned trial=0;trial<TRIALS && !cost_error;++trial) {
            cost_prepare(phase,trial);
            for(unsigned i=0;i<3;++i) durations[i]=0;
            io_mark=token_peak=commands=suspended=yields=0;
            task_yield(); /* Every trial starts in a fresh producer slice. */
            measuring=1;
            unsigned start=TIMER;
            cost_run(phase);
            unsigned wall=TIMER-start;
            measuring=0;
            unsigned active=wall-suspended;
            task_yield();
            mean(r+0,0,active);
            peak(r+1,active);
            mean(r+2,1,wall);
            if(wall>=r[4]) { r[3]=r[4]; r[4]=wall; }
            else peak(r+3,wall);
            r[5]+=yields;
            peak(r+6,yields);
            mean(r+7,2,durations[0]);
            mean(r+8,3,durations[1]);
            peak(r+9,token_peak);
            mean(r+10,4,durations[2]);
            r[14]+=commands;
            hsd_checkpoint();
            if(!cost_error) r[13]=r[13]*33u+cost_verify(phase);
            task_yield();
        }
        if(cost_error) break;
        if((phase==10 && r[13]!=results[9][13]) ||
           (phase==12 && r[13]!=results[11][13]) ||
           (phase==23 && r[13]!=results[9][13]) ||
           (phase==24 && r[13]!=results[11][13])) { cost_error=0x60; break; }
        task_yield();
    }
    done=1;
    for(;;) task_yield();
}

static void initialize(void) {
    for(unsigned i=0;i<11;++i) { POINTER[i]=(i+1)<<16; INCREMENT[i]=0; }
    for(uint32_t *p=&bss_begin;p<&bss_end;++p) *p=0;
    REG(0xe01fc0c4u)|=1u<<2;
    REG(0xe0008004u)=2; REG(0xe000800cu)=0; REG(0xe0008014u)=0; REG(0xe0008070u)=0;
    TIMER=0; REG(0xe0008004u)=1;
    unsigned apb=REG(0xe01fc100u)&3u;
    limit=1090u>>(apb==1 ? 0 : apb==2 ? 1 : 2);
    worker_sp=stack+192-9;
    worker_sp[8]=(uint32_t)(uintptr_t)worker;
    DISPLAY[0]=0; DISPLAY[1]=16; DISPLAY[2]=8; DISPLAY[3]=0x84; DISPLAY[4]=0;
    DISPLAY[5]=16; DISPLAY[6]=8; DISPLAY[7]=2; DISPLAY[8]=0;
    DISPLAY[10]=2; DISPLAY[11]=0;
    screen_words[0]=0xc000;
}

static void service(void) {
    checks=0; slice_start=TIMER;
    switch_task(&main_sp,&worker_sp);
}

static void display_next(void) {
    if(cost_error) {
        screen_words[0]=0xe000|phase;
        screen_words[1]=0; screen_words[2]=cost_error;
    } else if(!done) {
        screen_words[0]=0xc000|phase;
        screen_words[1]=0; screen_words[2]=clock_reference;
    } else if(!display_field) {
        if(report_page==CASES*16) {
            screen_words[0]=0xf00d; screen_words[1]=CASES; screen_words[2]=clock_reference;
            reported=1;
        } else {
            unsigned p=report_page>>4,metric=report_page&15u;
            unsigned value=metric==15 ? TRIALS : results[p][metric];
            screen_words[0]=0xa000|report_page;
            screen_words[1]=value>>16; screen_words[2]=value&65535;
        }
    }
    if(done && !cost_error) {
        if(++display_field>=(report_page==CASES*16 ? 180u : 10u)) {
            display_field=0;
            if(++report_page>CASES*16) report_page=0;
        }
    }
}

__attribute__((section(".entry"),used))
void cart_entry(void) {
    unsigned entry=TIMER;
    if(DISPLAY[0]==0xa7) { initialize(); return; }
    if(!DISPLAY[11]) {
        service();
        if(ready) DISPLAY[11]=1;
        return;
    }
    unsigned line=line_no+1;
    if(line==262) line=0;
    line_no=line;
    /* Stable two-sample pilot, same tag and DAC cadence as the classic kernel. */
    unsigned next=line==261 ? 0 : line+1;
    DISPLAY[5]=(line&8)?23:9;
    DISPLAY[1]=(uint8_t)(((line&8)?23:9)|(classic_slots[next]&7u)<<5);
    probe_display(line);
    if(!awake) {
        if(line==1) reference_start=entry;
        if(line==129) { clock_reference=(entry-reference_start+64)>>7; awake=1; }
    }
    if(!line) display_next();
    if(awake && !done && !cost_error) {
        unsigned p=phase;
        service();
        if(p<CASES) {
            unsigned *r=results[p];
            if(REG(0x3fffc014u)&(1u<<28)) ++r[12];
            peak(r+11,TIMER-entry);
        }
    }
}
