/* Host-side audition of the cartridge's fixed-point mixer and volume registers.
   Build in an x64 MSVC developer prompt: cl /O2 /LD /MT dac_pcm8.c */
#include <stdint.h>

#ifdef _WIN32
#define DAC_EXPORT __declspec(dllexport)
#else
#define DAC_EXPORT
#endif

DAC_EXPORT int modmagic_dac_pcm8(const int32_t *points, const int16_t *gains,
                                const int16_t *samples, const uint8_t *filter_on,
                                int count, int filter_end, int b0, int a1, int a2,
                                int shift, int low, int high, int pcm_step,
                                int dither, int8_t *output)
{
    int64_t first = 0, second = 0;
    const int mask = (1 << shift) - 1;
    int carry = dither ? (1 << (shift - 1)) : 0;
    int clipped = 0;
    for (int i = 0; i < count; ++i, points += 4, gains += 4) {
        int mixed = samples[points[0]] * gains[0] + samples[points[1]] * gains[1]
                  + samples[points[2]] * gains[2] + samples[points[3]] * gains[3];
        if (i < filter_end) {
            /* Advance filter history through bypassed passages. */
            const int64_t product = (int64_t)b0 * mixed;
            const int filtered = (int)((product + first) >> 12);
            first = 2 * product - (int64_t)a1 * filtered + second;
            second = product - (int64_t)a2 * filtered;
            if (filter_on[i]) mixed = filtered;
        }
        const int sum = mixed + carry;
        int level = sum >> shift;
        if (dither) carry = sum & mask;
        if (level < low) { level = low; ++clipped; }
        if (level > high) { level = high; ++clipped; }
        output[i] = (int8_t)(level * pcm_step);
    }
    return clipped;
}
