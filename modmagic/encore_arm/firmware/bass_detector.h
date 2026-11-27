/* Two low-pass stages at the pair rate emphasize kick and bass attacks.
   Each field measures their energy. Latch the strongest onset until the
   next four-field picture boundary, including attacks between pictures. */
static int bass_low, bass_smooth, bass_floor, bass_previous;
static unsigned bass_sum, bass_lockout, bass_hit;
#ifdef GALLERY_GRAVITY
static unsigned gravity_energy_old,gravity_energy_previous;
/* An accepted soft attack must clear the eight-step between-beat motion. */
#define BASS_MARGIN(floor) (3+((floor)>>4))
#define BASS_MIN_STEP 1
#define BASS_STRENGTH(rise) (10+((unsigned)(rise)>>3))
#define BASS_LOCK_FIELDS 6
#else
#define BASS_MARGIN(floor) (8+((floor)>>3))
#define BASS_MIN_STEP 3
#define BASS_STRENGTH(rise) (6+((unsigned)(rise)>>4))
#define BASS_LOCK_FIELDS 7
#endif
static inline void bass_sample(unsigned sample, unsigned p) {
    bass_low+=(((int)sample-16)*256-bass_low)>>3;
    bass_smooth+=(bass_low-bass_smooth)>>3;
    bass_sum+=(unsigned)(bass_smooth<0?-bass_smooth:bass_smooth);
    if(p!=39) return;
    int energy=(int)(bass_sum>>8);
#ifdef GALLERY_GRAVITY
    unsigned raw=(unsigned)energy;
    energy=(int)((gravity_energy_old+gravity_energy_previous+raw+1)/3u);
    gravity_energy_old=gravity_energy_previous;
    gravity_energy_previous=raw;
#endif
    int rise=energy-bass_floor;
    bass_sum=0;
    if(bass_lockout) --bass_lockout;
    /* Quantized quiet mixes can have field energy below the old absolute
       threshold. Use a smaller noise margin and a relative rise. */
    else if(rise>BASS_MARGIN(bass_floor) && energy>bass_previous+BASS_MIN_STEP) {
        unsigned hit=BASS_STRENGTH(rise);
        if(hit>15) hit=15;
        if(hit>bass_hit) bass_hit=hit;
        bass_lockout=BASS_LOCK_FIELDS;
    }
    /* Let the baseline catch a sustained note during the onset lockout. */
    bass_floor+=(energy-bass_floor)>>(bass_lockout && rise>0 ? 1 : 3);
    bass_previous=energy;
}
