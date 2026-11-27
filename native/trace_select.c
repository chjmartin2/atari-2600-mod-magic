/* Host-side acceleration for the flexible Trace encoder. The cartridge decoder
   does not use this library. Build with: zig cc -O3 -shared trace_select.c
   -o trace_select.dll (or cc -O3 -fPIC -shared ... -o trace_select.so). */
#include <stdint.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* The caller appends the first seven costs to each row. This permits SIMD
   comparisons across eight consecutive positions even when a skip wraps.
   Strict improvement keeps the first link on ties, including all infinities. */
API void trace_join8(const float *restrict tail, const int32_t *restrict shifts, int links,
                     int rows, int size, float *restrict best, uint8_t *restrict winner) {
    for (int r = 0; r < rows; ++r) {
        for (int p = 0; p < size; p += 8) {
            float low[8];
            int32_t choice[8] = {0};
            int first = (p + shifts[0]) & (size - 1);
            for (int k = 0; k < 8; ++k)
                low[k] = tail[first + k];
            for (int link = 1; link < links; ++link) {
                int start = (p + shifts[link]) & (size - 1);
                for (int k = 0; k < 8; ++k) {
                    float c = tail[start + k];
                    int better = c < low[k];
                    low[k] = better ? c : low[k];
                    choice[k] = better ? link : choice[k];
                }
            }
            for (int k = 0; k < 8; ++k) {
                best[p+k] = low[k];
                winner[p+k] = (uint8_t)choice[k];
            }
        }
        tail += size + 7;
        best += size;
        winner += size;
    }
}

/* Beam screening uses signed 8-bit PCM and a binary padding mask. Each sum
   is exactly representable both in int32 and float32 (run <= 128). */
API void trace_circular_errors(const int16_t *patterns, const int16_t *source,
                           const int16_t *mask, const int32_t *positions,
                           int rows, int trials, int run, float *errors) {
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < trials; ++i) {
            const int16_t *wave = patterns + positions[i];
            int cost = 0;
            for (int k = 0; k < run; ++k)
                cost += mask[k] * wave[k] * (wave[k] - 2 * source[k]);
            errors[i] = (float)cost;
        }
        positions += trials;
        errors += trials;
        source += run;
        mask += run;
    }
}
