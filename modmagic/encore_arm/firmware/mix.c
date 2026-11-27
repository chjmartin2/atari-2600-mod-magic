#include <stdint.h>
#include "song.h"
#include "hot.h"
#include "disk.h"
#include "stage.h"
#ifdef STUDIO_PF_CHANNELS
#ifdef WIDE_VOICE_SLOTS
#define CHANNEL_SLOTS WIDE_VOICE_SLOTS
#else
#define CHANNEL_SLOTS 32
#endif
extern volatile int8_t studio_channels[CHANNEL_SLOTS][4];
extern volatile uint8_t studio_channel_cursor;
extern volatile uint8_t studio_channel_record;
#endif

#ifndef SONG_FAT_NAME
#define SONG_FAT_NAME "NESBANK BIN"
#endif
#ifndef ENCORE_RATE
#define ENCORE_RATE 2
#endif
#if ENCORE_RATE == 1
#define PHASE_BITS 15
#elif ENCORE_RATE == 2
#define PHASE_BITS 16
#elif ENCORE_RATE == 4
#define PHASE_BITS 17
#else
#error "ENCORE_RATE must be 1 (half), 2 (full), or 4 (double)"
#endif
#define FRACTION_MASK ((1u << PHASE_BITS) - 1u)

/* In source order. Keeping one cache per DMA voice avoids eviction by the
   other three voices, including simultaneous notes of unrelated pitch. */
typedef struct {
    uint32_t point, fraction, step, end, loop_span, base;
    const uint8_t *hot;
#if SONG_VQ_BOOKS > 1
    const int8_t *book;
#endif
    uint16_t hot_bytes;
    uint8_t format, gain;
} Voice;
static Voice voices[4];
#if defined(FINE_SPRITES)
enum { CACHE_SLOTS=2 };
#else
enum { CACHE_SLOTS=4 };
#endif
static uint8_t cache[CACHE_SLOTS][512];
#ifdef FINE_SPRITES
extern uint32_t fine_taps[32];
static unsigned tap_cursor;
#endif
#ifdef REVIEW_PLAYFIELD
extern uint32_t review_taps[64];
static unsigned review_cursor;
#endif
static uint32_t page[4];
#ifdef ENCORE_PAGE_MAP
static uint8_t preferred[4];
static uint32_t touched[4], sequence;
#endif
static unsigned remaining, source, failure;
static Hsd disk;
enum { CARD = 1, STAGED = 2 };
extern void hsd_checkpoint(void);

#ifdef SONG_EVENT_BANK_OFFSET
enum { EVENT_WINDOW = 64 };
#if SONG_NOTE_ID_BYTES
static uint8_t event_buffer[1][EVENT_WINDOW];
static unsigned event_tag[1];
#endif
static unsigned event_at(unsigned channel, unsigned pos) {
    unsigned address=SONG_EVENT_BANK_OFFSET+pos;
    unsigned tag=1u+address/EVENT_WINDOW;
#if SONG_NOTE_ID_BYTES
    if (event_tag[channel]!=tag) {
#ifdef ENCORE_REFILL_PROBE
        refill_activity=REFILL_EVENT_IO;
        ++refill_counts[REFILL_EVENT_READS];
#endif
        if (source==STAGED) {
            if (!stage_read(address&~(EVENT_WINDOW-1u),event_buffer[channel],EVENT_WINDOW)) { failure=6; return 0; }
        } else {
            if (hsd_block(&disk,address>>9,disk.buf)) { failure=6; return 0; }
            const uint8_t *start=disk.buf+(address&(512u-EVENT_WINDOW));
            for (unsigned i=0;i<EVENT_WINDOW;++i) {
                event_buffer[channel][i]=start[i];
                if ((i&15u)==15u) hsd_checkpoint();
            }
        }
        event_tag[channel]=tag;
        hsd_checkpoint();
#ifdef ENCORE_REFILL_PROBE
        refill_activity=REFILL_EVENT;
#endif
    }
    return event_buffer[channel][address&(EVENT_WINDOW-1u)];
#else
    /* Staged instrument reads use only the first 128 bytes of each voice's
       512-byte SD sector. Keep its LZ cursor window in the spare space. */
    if (source==STAGED) {
#if defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
        uint8_t *window=cache[channel&1]+128+(channel>>1)*72;
#else
        uint8_t *window=cache[channel]+128;
#endif
        uint8_t *stamp=window+EVENT_WINDOW;
        if ((stamp[0]|((unsigned)stamp[1]<<8))!=tag) {
            if (!stage_read(address&~(EVENT_WINDOW-1u),window,EVENT_WINDOW)) { failure=6; return 0; }
            stamp[0]=(uint8_t)tag;
            stamp[1]=(uint8_t)(tag>>8);
            hsd_checkpoint();
        }
        return window[address&(EVENT_WINDOW-1u)];
    }
#if ENCORE_RATE == 4
    /* A streamed LZ command can request several bytes before apply_note.
       Bound both the filesystem lookup and the following decoder work even
       when the sector is already cached and SPI never yields. */
    hsd_checkpoint();
#endif
    if (hsd_block(&disk,address>>9,disk.buf)) { failure=6; return 0; }
#if ENCORE_RATE == 4
    hsd_checkpoint();
#endif
    return disk.buf[address&511u];
#endif
}
#else
#define event_at(channel,pos) song_events[(pos)]
#endif
#if SONG_NOTE_ID_BYTES
static uint32_t event_pos;
#else
#include "score.h"
#endif
void music_reset(int vocal) {
#ifdef ENCORE_TRACE_RESET
    ENCORE_TRACE_RESET();
#endif
    for (unsigned c = 0; c < 4; c++) {
        voices[c] = (Voice){0};
        page[c] = ~0u;
#ifdef ENCORE_PAGE_MAP
        preferred[c]=c&(CACHE_SLOTS-1);
        touched[c]=0;
#endif
    }
#ifdef ENCORE_PAGE_MAP
    sequence=0;
#endif
#if SONG_NOTE_ID_BYTES
    event_pos = vocal ? SONG_CUE_EVENT : 0;
#else
    (void)vocal;
    score_reset();
#endif
    remaining = 0;
}
unsigned music_error(void) { return failure; }
unsigned music_source(void) { return source; }
static int matches(const uint8_t *p) {
    for (unsigned i = 0; i < sizeof(song_header); i++)
        if (p[i] != song_header[i])
            return 0;
    return 1;
}
int music_open(void) {
    uint8_t h[32];
    source = failure = 0;
    /* CPU-local serial reads are bounded bursts. If the BIOS staged
       this exact pack previously its immutable content ID selects it. */
    for (unsigned k = 0; k < sizeof h; k += 8) {
        if (!stage_read(k, h + k, 8))
            break;
        hsd_checkpoint();
        if (k == 0 && h[0] != song_header[0])
            break;
        if (k + 8 == sizeof h && matches(h))
            source = STAGED;
    }
    if (!source) {
        int err = hsd_open(&disk, SONG_FAT_NAME);
        if (err) {
            failure = err == HSD_NOT_FOUND ? 2 : 1;
            return 0;
        }
        if (hsd_size(&disk) != SONG_FILE_SIZE || hsd_read(&disk, h, sizeof h) || !matches(h)) {
            failure = 3;
            return 0;
        }
        source = CARD;
    }
    music_reset(0);
    return 1;
}
static void load_page(unsigned c, unsigned base) {
    if (base != page[c]) {
#ifdef ENCORE_REFILL_PROBE
        refill_activity=REFILL_SAMPLE_IO;
        ++refill_counts[REFILL_SAMPLE_READS];
#endif
        hsd_checkpoint();
        int valid = source == CARD ? !hsd_block(&disk, base, cache[c])
                                   : stage_read(base << 7, cache[c], 128);
        if (!valid) {
            failure = 4;
            return;
        }
        page[c] = base;
        hsd_checkpoint();
#ifdef ENCORE_REFILL_PROBE
        refill_activity=REFILL_MIX;
#endif
    }
}
static void apply_note(unsigned c, unsigned sid, unsigned step, unsigned gain,
                       unsigned trigger, unsigned offset) {
    Voice *v = &voices[c];
    const SongSample *s = &song_samples[sid];
    v->step = step;
    v->gain = gain;
    v->format = s->format;
    v->end = s->points;
    v->loop_span = s->points - s->loop;
    v->base = s->offset;
#ifndef ENCORE_PAGE_MAP
    v->hot = hot_data + hot_span[sid][0];
    v->hot_bytes = hot_span[sid][1];
#endif
#if SONG_VQ_BOOKS > 1
    v->book = song_vq + 256u * s->book;
#endif
    if (trigger) {
        v->point = offset;
        v->fraction = 0;
    }
#if ENCORE_RATE == 4
    hsd_checkpoint();
#endif
}

static void next_events(void) {
#ifdef ENCORE_TRACE_EVENTS
    ENCORE_TRACE_EVENTS();
#endif
#if SONG_NOTE_ID_BYTES
    if (event_pos == SONG_EVENT_BYTES - 1) {
        /* Same playback schedule and initial trigger identities on repeat. */
        music_reset(0);
    }
    unsigned duration = event_at(0,event_pos++);
    unsigned mask = event_at(0,event_pos++);
    for (unsigned c = 0; c < 4; c++)
        if (mask & (1u << c)) {
            unsigned id = event_at(0,event_pos++);
#ifdef SONG_INLINE_NOTES
            if (id == 255) {
                unsigned step = 0, offset = 0;
                for (unsigned i = 0; i < 4; ++i)
                    step |= (uint32_t)event_at(0,event_pos++) << (8*i);
                hsd_checkpoint();
                offset = event_at(0,event_pos++);
                offset |= (unsigned)event_at(0,event_pos++) << 8;
                unsigned flags = event_at(0,event_pos++);
                unsigned gain = event_at(0,event_pos++);
                apply_note(c, flags & 31u, step, gain, flags >> 7, offset);
                continue;
            }
#endif
#if SONG_NOTE_ID_BYTES == 2
            id |= (unsigned)event_at(0,event_pos++) << 8;
#endif
            const SongNote *n = &song_notes[id];
#ifdef SONG_GRAIN_OFFSETS
            unsigned offset=n->offset;
            if(n->trigger==2) offset*=event_at(0,event_pos++);
            else if(n->trigger==3) {
                offset=event_at(0,event_pos++);
                offset|=event_at(0,event_pos++)<<8;
            }
            apply_note(c, n->sid, n->step, n->gain, n->trigger!=0, offset);
#else
            apply_note(c, n->sid, n->step, n->gain, n->trigger, n->offset);
#endif
        }
#else
    if (score_frame == SONG_FRAMES)
        music_reset(0);
    unsigned duration = SONG_FRAMES - score_frame;
    for (unsigned c = 0; c < 4; c++) {
        ScoreTrack *track = &score_state[c];
        if (!track->wait) {
            unsigned step, mode;
            score_note(c, &step, &mode);
            apply_note(c, mode & 31u, step, (mode >> 5) & 127u, mode & 4096u, mode >> 13);
        }
        if (track->wait < duration)
            duration = track->wait;
    }
    score_frame += duration;
    for (unsigned c = 0; c < 4; c++)
        score_state[c].wait -= duration;
#endif
    remaining = duration * (131u * ENCORE_RATE);
}
/* Resolve the packet and its cache page once for the entire contiguous run.
   Check the ARM deadline every four audible points, even on long cache hits. */
static void mix_voice(unsigned c, int *mix, unsigned length) {
    Voice *v = &voices[c];
    unsigned point = v->point, fraction = v->fraction, step = v->step, end = v->end;
    unsigned gain = v->gain, fmt = v->format;
    unsigned storage_shift = source == CARD ? 9u : 7u;
    unsigned shift = storage_shift;
#ifdef SONG_FIRST_TILE
    shift = 7;
#elif defined(ENCORE_TRACE_TILE)
    if (trace_tiles) shift = 7;
#endif
    const unsigned pack_shift = fmt == 4 ? 1u : fmt == 16 ? 4u : 0u;
    while (length) {
        if (point >= end) {
            if (!v->loop_span) {
                point = end;
                fraction = 0;
                break;
            }
            point -= v->loop_span;
            if (point >= end)
                point = end - v->loop_span + (point - end) % v->loop_span;
        }
        unsigned count = length;
        /* The local origin is also a sector boundary for every supported
           format. At 2x a full sample needs 33 phase bits; localizing phase
           here keeps all four per-point inner loops native 32-bit. */
        unsigned origin = point & ~8191u;
        unsigned phase = ((point - origin) << PHASE_BITS) | fraction;
        if (step >= 0x04000000u)
            count = 1;
        unsigned last = phase + (count - 1) * step;
        while (count > 1 && origin + (last >> PHASE_BITS) >= end) {
            --count;
            last -= step;
        }
        unsigned first_byte = point >> pack_shift;
        unsigned last_byte = (origin + (last >> PHASE_BITS)) >> pack_shift;
        if (gain && fmt) {
            const uint8_t *data;
#ifndef ENCORE_PAGE_MAP
            if (last_byte < v->hot_bytes) {
                data = v->hot + (origin >> pack_shift);
            } else
#endif
            {
                const unsigned pg = first_byte >> shift;
                while ((last_byte >> shift) != pg && count > 1) {
                    --count;
                    last -= step;
                    last_byte = (origin + (last >> PHASE_BITS)) >> pack_shift;
                }
#ifdef ENCORE_PAGE_MAP
                unsigned position = v->base + (pg << shift);
#ifdef ENCORE_TRACE_TILE
                if (trace_tiles) ENCORE_TRACE_TILE(position >> 7);
#endif
#ifdef SONG_FIRST_TILE
                position = (unsigned)song_tiles[(position >> 7) - SONG_FIRST_TILE] << 7;
#endif
                const unsigned address = position >> storage_shift;
                unsigned sector=position>>9;
#ifdef ENCORE_TRACE_ACCESS
                ENCORE_TRACE_ACCESS(c,sector);
#endif
                unsigned local=local_page[sector];
                if(local) {
                    data=hot_data+((local-1u)<<9)+(position&511u);
                } else {
                    unsigned slot=preferred[c];
                    if(page[slot]!=address) {
                        for(slot=0;slot<CACHE_SLOTS && page[slot]!=address;++slot) {}
                        if(slot==CACHE_SLOTS) {
                            slot=0;
                            for(unsigned j=1;j<CACHE_SLOTS;++j)
                                if(sequence-touched[j]>sequence-touched[slot]) slot=j;
                            load_page(slot,address);
                            if(failure) return;
                        }
                        preferred[c]=slot;
                    }
                    touched[slot]=++sequence;
                    data=cache[slot];
#if defined(SONG_FIRST_TILE) || defined(ENCORE_TRACE_TILE)
                    data+=position&((1u<<storage_shift)-1u);
#endif
                }
#else
                const unsigned address = (v->base >> shift) + pg;
                unsigned slot=c&(CACHE_SLOTS-1);
                if (page[slot] != address)
                    load_page(slot, address);
                if (failure)
                    return;
                data = cache[slot];
#endif
                /* Localize phase to this page. A native PCM read in the
                   inner loop is then a shift and a single indexed load. */
                origin = pg << (shift + pack_shift);
                phase = ((point - origin) << PHASE_BITS) | fraction;
            }
            unsigned done = 0;
            do {
                unsigned stop = count - done > 4u ? done + 4u : count;
                if (fmt == 8) {
                    const int8_t *pcm = (const int8_t *)data;
                    for (unsigned i = done; i < stop; ++i, phase += step)
                        mix[i] += pcm[phase >> PHASE_BITS] * (int)gain;
                } else if (fmt == 4) {
                    for (unsigned i = done; i < stop; ++i, phase += step) {
                        unsigned p = phase >> PHASE_BITS, n = data[p >> 1];
                        mix[i] += ((int)((n >> (4 * (p & 1))) & 15) - 8) * (int)(gain << 4);
                    }
                } else {
                    for (unsigned i = done; i < stop; ++i, phase += step) {
                        unsigned p = phase >> PHASE_BITS, n = data[p >> 4];
#if SONG_VQ_BOOKS > 1
                        int value = v->book[((n & 15) << 4) | (p & 15)] * (int)((n >> 4) + 1);
#else
                        int value = song_vq[((n & 15) << 4) | (p & 15)] * (int)((n >> 4) + 1);
#endif
                        mix[i] += (value >> 4) * (int)gain;
                    }
                }
                hsd_checkpoint();
                done = stop;
            } while (done < count);
        } else
            phase += step * count;
        if (step >= 0x04000000u) {
            unsigned f = fraction + (step & FRACTION_MASK);
            point += (step >> PHASE_BITS) + (f >> PHASE_BITS);
            fraction = f & FRACTION_MASK;
        } else {
            point = origin + (phase >> PHASE_BITS);
            fraction = phase & FRACTION_MASK;
        }
        mix += count;
        length -= count;
    }
    v->point = point;
    v->fraction = fraction;
}

void music_block(uint8_t *dest, unsigned count) {
    while (count) {
        if (!remaining) {
#ifdef ENCORE_REFILL_PROBE
            refill_activity=REFILL_EVENT;
#endif
            next_events();
#ifdef ENCORE_REFILL_PROBE
            refill_activity=REFILL_MIX;
#endif
        }
        if (failure) return;
        unsigned span = count > 16 ? 16 : count;
        if (span > remaining)
            span = remaining;
        int mix[16] = {0};
#ifdef ENCORE_CALIBRATION
        extern unsigned calibration_voices(void);
        unsigned audible_voices=calibration_voices();
#else
        enum { audible_voices=4 };
#endif
#ifdef STUDIO_PF_CHANNELS
        if (studio_channel_record
#ifdef WIDE_VOICE_SLOTS
            && count==16  /* Timestamp one tap per 16 output samples, including split tracker spans. */
#endif
        ) {
            unsigned cursor=studio_channel_cursor;
            for (unsigned c=0;c<audible_voices;++c) {
                int previous=mix[0];
                mix_voice(c,mix,span);
#ifdef GRID_VISUAL_PRECISION
                int value=(mix[0]-previous)>>6;
#else
                int value=(mix[0]-previous)>>8;
#endif
                #ifdef GRID_VISUAL_PRECISION
                studio_channels[cursor][c]=(int8_t)(value<-31?-31:value>32?32:value);
#else
                studio_channels[cursor][c]=(int8_t)(value<-16?-16:value>15?15:value);
#endif
            }
            studio_channel_cursor=(cursor+1u)&(CHANNEL_SLOTS-1);
        } else
#endif
        {
#if defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
            uint32_t taps=0;
#endif
            for (unsigned c = 0; c < audible_voices; ++c) {
#if defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
                int prior=mix[0];
#endif
                mix_voice(c, mix, span);
#if defined(FINE_SPRITES) || defined(REVIEW_PLAYFIELD)
                taps|=(uint32_t)(uint8_t)((mix[0]-prior)>>8)<<(8*c);
#endif
            }
#ifdef REVIEW_PLAYFIELD
            if(count==16)review_taps[review_cursor++&63]=taps;
#elif defined(FINE_SPRITES)
            if(count==16)fine_taps[tap_cursor++&31]=taps;
#endif
        }
        for (unsigned i = 0; i < span; ++i) {
            int output = mix[i];
#ifdef NORMALIZE_GAIN
            output = (output * NORMALIZE_GAIN + NORMALIZE_BIAS) >> NORMALIZE_SHIFT;
#endif
            int level = (output >> 9) + 16;
            dest[i] = (uint8_t)(level < 0 ? 0 : level > 30 ? 30 : level);
#if defined(SONG_INLINE_NOTES) && defined(NORMALIZE_GAIN) && ENCORE_RATE == 4
            if (i == 7) hsd_checkpoint();
#endif
#ifdef GRID_VISUAL_PRECISION
            /* The original five DAC bits remain in bits 0..4. Keep the
               half-step for the master trace above the TIA volume bits. */
            dest[i]|=(uint8_t)(((uint32_t)mix[i]>>7&3u)<<5);
#endif
        }
        remaining -= span;
        dest += span;
        count -= span;
        hsd_checkpoint();
    }
}

unsigned music_next(void) {
    uint8_t value;
    music_block(&value, 1);
    return value;
}
