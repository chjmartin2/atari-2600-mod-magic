/* Twenty connected points, sixteen amplitude rows. Build one column per
   blanked scanline. Each column toggles its bit at the top and bottom of
   the segment; a running XOR yields the three TIA bytes for each row. */
#ifdef CLASSIC_STRAIGHT_BAR
/* Latch the bar during blanking. The 6507 writes a single background color
   before the left edge; no three-register transition is visible. */
static unsigned peak_row, bar_height, motion_fields, hold, bar_start;
#ifdef CLASSIC_CYCLE
static unsigned palette_fields, palette_index;
#endif
static inline void classic_line(unsigned line) {
    /* The kernel has already selected this scanline's two actual DAC levels. */
    unsigned a=DISPLAY[1], b=DISPLAY[5];
    a=a>16 ? a-16 : 16-a;
    b=b>16 ? b-16 : 16-b;
    unsigned peak=a>b?a:b;
    if(peak>15) peak=15;
    if(peak>peak_row) peak_row=peak;
    if(!line) {
        if(++motion_fields==3) {
            if(peak_row>=bar_height) { bar_height=peak_row; hold=1; }
            else if(hold) --hold;
            else --bar_height;
            peak_row=motion_fields=0;
        }
        bar_start=42+(15-bar_height)*12;
#ifdef CLASSIC_CYCLE
        if(++palette_fields==30) {
            palette_fields=0;
            if(++palette_index==CLASSIC_CYCLE) palette_index=0;
        }
#endif
    }
#ifdef CLASSIC_CYCLE
    unsigned ink=classic_inks[palette_index];
#else
    unsigned ink=CLASSIC_TRACE;
#endif
    DISPLAY[9]=(line-bar_start<8u) ? ink : CLASSIC_BACKGROUND;
}
#else
static uint32_t edges[CLASSIC_ROWS + 1], row_bits, scope_base;
static unsigned previous_y, scope_ready;
#ifndef CLASSIC_HOLD_FIELDS
#define CLASSIC_HOLD_FIELDS 1
#endif
#if CLASSIC_HOLD_FIELDS > 1
static unsigned repeats_left;
#endif
#ifdef CLASSIC_BANDS
static unsigned last_y[2];
static uint32_t band_bits;
static inline void filled_column(unsigned x,unsigned level,unsigned edge,unsigned start,unsigned height) {
    if (level==16) return;
    unsigned zero_edge=start+(height+(level>16))/2;
    edges[edge]^=classic_bits[x];
    edges[zero_edge]^=classic_bits[x];
}
static inline void scope_column(unsigned band,unsigned style,unsigned x,unsigned y) {
    unsigned other = style == 2 || !x ? y : last_y[band];
    last_y[band] = y;
    edges[y < other ? y : other] ^= classic_bits[x];
    edges[(y > other ? y : other)+1] ^= classic_bits[x];
}
#endif
#ifdef CLASSIC_PEAK
static unsigned field_peak;
#endif
#ifdef CLASSIC_CUE_COUNT
static unsigned cue_start,cue_index;
static inline void cue_bar(unsigned group,unsigned word,unsigned start,unsigned height) {
    /* Leave one clear column between bars. All four heights come from
       two flash bytes; no sample-bank reads or Fourier work at playback. */
    unsigned level=(word>>(group*4))&15u;
    unsigned rows=level==15 ? height : (level*(height+1))>>4;
    if (rows) {
        edges[start+height-rows]^=cue_masks[group];
        edges[start+height]^=cue_masks[group];
    }
}
#endif
#ifdef CLASSIC_CYCLE
static unsigned ink_field, ink_index;
#endif

static inline void classic_line(unsigned line) {
#ifdef CLASSIC_CENTER_VU
    unsigned control=classic_slots[line];
    if((control&7)==7) DISPLAY[10]=control>>3;
    if((control&7)==1) DISPLAY[10]=line==232?2:0;
#endif
    if (!line) {
#ifdef CLASSIC_CUE_COUNT
        unsigned interval=cue_index+1==CLASSIC_CUE_COUNT ? CLASSIC_LAST_SAMPLES : CLASSIC_CUE_SAMPLES;
        if (played-cue_start>=interval) {
            cue_start+=interval;
            if (++cue_index==CLASSIC_CUE_COUNT) cue_index=0;
        }
#endif
        /* Replay the edge table from row zero even when this field reuses it. */
        row_bits = 0;
#if CLASSIC_HOLD_FIELDS > 1
        if (repeats_left) {
            --repeats_left;
            scope_ready = 0;
            return;
        }
#endif
        /* Keep the captured samples ahead of the consumer through line 17. */
        scope_base = played + (ENCORE_RATE * 17 + 1) / 2;
        scope_ready = active && produced - played >=
            (ENCORE_RATE * 17 + 1) / 2 + (CLASSIC_COLUMNS - 1) * CLASSIC_STRIDE + 1;
#if CLASSIC_HOLD_FIELDS > 1
        if (!scope_ready) return;  /* Keep drawing the last complete picture. */
        repeats_left = CLASSIC_HOLD_FIELDS - 1;
#endif
#ifdef CLASSIC_PEAK
        field_peak = 0;
#endif
#ifdef CLASSIC_CYCLE
        DISPLAY[9] = classic_inks[ink_index];
        ink_field += CLASSIC_HOLD_FIELDS;
        if (ink_field >= 8) {
            ink_field=0;
            if (++ink_index == CLASSIC_CYCLE) ink_index=0;
        }
#endif
        edges[0] = 0;
#if CLASSIC_HOLD_FIELDS > 1
    } else if (!scope_ready && line <= CLASSIC_ROWS + CLASSIC_COLUMNS) {
        return;
#endif
    } else if (line <= CLASSIC_ROWS) {
        edges[line] = 0;
    } else if (line <= CLASSIC_ROWS + CLASSIC_COLUMNS) {
        unsigned x = line - CLASSIC_ROWS - 1;
        unsigned level = scope_ready ? ring[(scope_base + x * CLASSIC_STRIDE) & (RING - 1)] : 16;
#ifdef CLASSIC_BANDS
#ifdef CLASSIC_PEAK
        unsigned amplitude=level>=16 ? level-16 : 16-level;
        if (amplitude>field_peak) field_peak=amplitude;
#endif
#if BAND0_SCOPE == 3
        filled_column(x,level,band0_y[level],BAND0_START,BAND0_HEIGHT);
#elif defined(BAND0_SCOPE)
        scope_column(0,BAND0_SCOPE,x,band0_y[level]);
#endif
#if BAND1_SCOPE == 3
        filled_column(x,level,band1_y[level],BAND1_START,BAND1_HEIGHT);
#elif defined(BAND1_SCOPE)
        scope_column(1,BAND1_SCOPE,x,band1_y[level]);
#endif
#ifdef BAND0_CUES
        if (x<4) cue_bar(x,BAND0_CUES[cue_index],0,BAND0_HEIGHT);
#endif
#ifdef BAND1_CUES
        if (x-4u<4) cue_bar(x-4u,BAND1_CUES[cue_index],BAND1_START,BAND1_HEIGHT);
#endif
#else
        unsigned y = level >= 23 ? 0 : level <= 8 ? 15 : 23 - level;
        unsigned previous = x ? previous_y : y;
        uint32_t bit = classic_bits[x];
        edges[y < previous ? y : previous] ^= bit;
        edges[(y > previous ? y : previous) + 1] ^= bit;
        previous_y = y;
#endif
    }
    unsigned entry = classic_slots[line], reg = entry & 7;
    if (reg >= 3 && reg <= 5) {
#ifdef CLASSIC_BANDS
        if (reg==3) {
            unsigned row=entry>>3;
#ifdef CLASSIC_ROW_INKS
            DISPLAY[9]=classic_inks[CLASSIC_ROW_INKS*ink_index+classic_row_color[row]];
#endif
            row_bits ^= edges[row];
            band_bits=row_bits;
#ifdef BAND0_VU
            if (row<BAND0_HEIGHT) band_bits=vu_masks[field_peak];
#endif
#ifdef BAND1_VU
            if (row>=BAND1_START) band_bits=vu_masks[field_peak];
#endif
#ifdef BAND0_BEAT
            if (row<BAND0_HEIGHT) band_bits=row==band0_beat[field_peak] ? ~0u : 0;
#endif
#ifdef BAND1_BEAT
            if (row>=BAND1_START) band_bits=row==band1_beat[field_peak] ? ~0u : 0;
#endif
        }
        DISPLAY[10]=(uint8_t)(band_bits >> ((reg-3)*8));
#else
        if (reg == 3) row_bits ^= edges[entry >> 3];
        DISPLAY[10] = (uint8_t)(row_bits >> ((reg - 3) * 8));
#endif
    }
}
#endif
