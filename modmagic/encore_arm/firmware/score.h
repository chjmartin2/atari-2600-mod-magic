/* Streaming channel-lz-v3 with the same rounded tracker clock as Harmony.
   The encoder shares the Original Harmony dictionaries and LZ command format.
   Only four bounded histories live in RAM. Instrument playback stays in mix.c. */
#ifndef ENCORE_SCORE_H
#define ENCORE_SCORE_H

typedef struct {
    unsigned next;
    uint16_t wait;
    uint8_t write, copy, count, matching;
    uint8_t history[SCORE_HISTORY];
#if SCORE_NUMERATOR != SCORE_DENOMINATOR
    uint32_t phase;
#endif
} ScoreTrack;

static ScoreTrack score_state[4];
static unsigned score_frame;

static void score_reset(void) {
    score_frame = 0;
    for (unsigned c = 0; c < 4; c++) {
        ScoreTrack *track = &score_state[c];
        track->next = score_tracks[c][0];
        track->wait = track->write = track->count = 0;
#if SCORE_NUMERATOR != SCORE_DENOMINATOR
        track->phase = SCORE_DENOMINATOR / 2;
#endif
        /* Every match follows the literals it references, including at loop reset. */
    }
}

static unsigned score_byte(unsigned channel, ScoreTrack *track) {
    if (!track->count) {
        unsigned command = event_at(channel,track->next++);
        track->matching = command >> 7;
        track->count = (command & 127) + (track->matching ? 3 : 1);
        if (track->matching)
            track->copy = (track->write - event_at(channel,track->next++) - 1u) & (SCORE_HISTORY - 1u);
    }
    unsigned value;
    if (track->matching) {
        value = track->history[track->copy];
        track->copy = (track->copy + 1u) & (SCORE_HISTORY - 1u);
    } else {
        value = event_at(channel,track->next++);
    }
    track->count--;
    track->history[track->write] = value;
    track->write = (track->write + 1u) & (SCORE_HISTORY - 1u);
    return value;
}

static inline unsigned score_read(const uint8_t *p, unsigned bytes) {
    unsigned result = p[0] | ((unsigned)p[1] << 8);
    if (bytes >= 3)
        result |= (unsigned)p[2] << 16;
    if (bytes == 4)
        result |= (unsigned)p[3] << 24;
    return result;
}

static void score_note(unsigned c, unsigned *step, unsigned *mode) {
    ScoreTrack *track = &score_state[c];
    unsigned id = score_byte(c,track);
#if SCORE_WIDE_IDS
    id |= score_byte(c,track) << 8;
#endif
    if (failure) { *step=0; *mode=0; return; }
    const uint8_t *records = song_events + score_tracks[c][1];
    unsigned pitch, configuration, wait;
#if SCORE_PACKED20
    unsigned word = score_read(records + (id*5u >> 1), 3) >> ((id & 1u)*4u);
    pitch = word & 255u;
    configuration = (word >> 8) & 127u;
    wait = (word >> 15) & 31u;
#elif SCORE_PACKED24
    unsigned word = score_read(records + id*3u, 3);
    pitch = word & ((1u << SCORE_PITCH_BITS) - 1u);
    configuration = (word >> SCORE_PITCH_BITS) & ((1u << SCORE_MODE_BITS) - 1u);
    wait = word >> (SCORE_PITCH_BITS + SCORE_MODE_BITS);
#elif SCORE_WIDE
    records += id*6u;
    pitch = score_read(records, 2);
    configuration = score_read(records + 2, 2);
    wait = score_read(records + 4, 2);
#else
    records += id*3u;
    pitch = records[0];
    configuration = records[1];
    wait = records[2];
#endif
    *step = score_read(song_events + SCORE_PITCH_ADDRESS + pitch*SCORE_PITCH_BYTES, SCORE_PITCH_BYTES);
    *mode = score_read(song_events + SCORE_MODE_ADDRESS + configuration*SCORE_MODE_BYTES, SCORE_MODE_BYTES);
    unsigned units = score_read(song_events + score_tracks[c][2] + wait*2u, 2);
#if SCORE_NUMERATOR != SCORE_DENOMINATOR
    unsigned phase = track->phase + units * SCORE_NUMERATOR;
#if ENCORE_RATE == 4
    hsd_checkpoint();
#endif
    unsigned frames = phase / SCORE_DENOMINATOR;
    track->phase = phase - frames * SCORE_DENOMINATOR;
    track->wait = frames;
#else
    track->wait = units;
#endif
}
#endif
