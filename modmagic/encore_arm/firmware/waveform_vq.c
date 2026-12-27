/* Sequential whole-mix decoder for the Encore audio producer. Its outputs are
   the same 0..30 dual-TIA volume sums consumed by the live tracker kernel. */
#include "disk.h"
#include "stage.h"
#include "waveform_song.h"

extern void hsd_checkpoint(void);
enum { CARD = 1, STAGED = 2, STAGE_PAGE = 128 };
static Hsd disk;
static unsigned source, failure, cursor, valid_until, stream_bits, stream_word;
static unsigned played_in_song, vector_left, literal, book_bit;

unsigned music_error(void) { return failure; }

static void restart(void) {
    cursor = WAVE_STREAM_OFFSET;
    valid_until = stream_bits = stream_word = 0;
    played_in_song = vector_left = 0;
}

int music_open(void) {
    uint8_t header[sizeof(wave_header)];
    source = failure = 0;
    unsigned matched = 0;
    for (unsigned offset = 0; offset < sizeof(header); offset += 8) {
        if (!stage_read(offset, header + offset, 8)) break;
        while (matched < offset + 8 && header[matched] == wave_header[matched])
            ++matched;
        if (matched < offset + 8) break;
        hsd_checkpoint();
    }
    if (matched == sizeof(header)) {
        source = STAGED;
    } else {
        if (hsd_open(&disk, WAVE_FAT_NAME) ||
            hsd_size(&disk) != 524288 || hsd_read(&disk, header, sizeof(header))) {
            failure = 1;
            return 0;
        }
        for (unsigned i = 0; i < sizeof(header); ++i)
            if (header[i] != wave_header[i]) { failure = 2; return 0; }
        source = CARD;
    }
    restart();
    return 1;
}

static unsigned stream_byte(void) {
    unsigned page = source == STAGED ? STAGE_PAGE : 512;
    if (cursor >= valid_until) {
        unsigned base = cursor & ~(page - 1);
        if (cursor >= WAVE_STREAM_END ||
            (source == STAGED ? !stage_read(base, disk.buf, page)
                              : hsd_block(&disk, base >> 9, disk.buf) != HSD_OK)) {
            failure = 3;
            return 0;
        }
        valid_until = base + page;
        if (valid_until > WAVE_STREAM_END) valid_until = WAVE_STREAM_END;
        hsd_checkpoint();
    }
    return disk.buf[cursor++ & (page - 1)];
}

static unsigned bits(unsigned width) {
    while (stream_bits < width) {
        stream_word |= stream_byte() << stream_bits;
        stream_bits += 8;
    }
    unsigned value = stream_word & ((1u << width) - 1u);
    stream_word >>= width;
    stream_bits -= width;
    return value;
}

void music_block(uint8_t *out, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        if (played_in_song == WAVE_SAMPLES) restart();
        if (!vector_left) {
            unsigned id = bits(WAVE_ID_BITS);
            literal = id == (1u << WAVE_ID_BITS) - 1u;
            if (!literal && id >= WAVE_CODES) { failure = 4; return; }
            book_bit = id * (WAVE_POINTS * 5u);
            vector_left = WAVE_POINTS;
        }
        if (literal) {
            out[i] = bits(5);
        } else {
            /* One guard byte after the densely packed flash dictionary also
               makes the final cross-byte extraction a valid two-byte read. */
            unsigned byte = book_bit >> 3;
            unsigned pair = wave_book[byte] | ((unsigned)wave_book[byte + 1] << 8);
            out[i] = (pair >> (book_bit & 7u)) & 31u;
            book_bit += 5;
        }
        --vector_left;
        ++played_in_song;
        if ((i & 3u) == 3u) hsd_checkpoint();
    }
}
