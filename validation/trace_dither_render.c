/* Exact integer mixer used by the offline Trace24 SNR search. */
#include <stdint.h>

__declspec(dllexport) void render_trace_dither(
    const int32_t *points, const int16_t *gains, const int16_t *samples,
    const uint8_t *filter_on, int count, int filter_end, int b0, int a1, int a2,
    int16_t *output, int reference)
{
    int64_t first = 0, second = 0;
    int carry = 512;
    for (int i = 0; i < count; ++i, points += 4, gains += 4) {
        int mixed = samples[points[0]] * gains[0] + samples[points[1]] * gains[1]
                  + samples[points[2]] * gains[2] + samples[points[3]] * gains[3];
        if (i < filter_end) {
            int64_t product = (int64_t)b0 * mixed;
            int filtered = (int)((product + first) >> 12);
            first = 2 * product - (int64_t)a1 * filtered + second;
            second = product - (int64_t)a2 * filtered;
            if (filter_on[i]) mixed = filtered;
        }
        if (reference) {
            int level = mixed >> 6;
            output[i] = (int16_t)(level < -128 ? -128 : level > 127 ? 127 : level);
        } else {
            int sum = mixed + carry;
            int level = sum >> 10;
            carry = sum & 1023;
            output[i] = (int16_t)(level < -8 ? -8 : level > 7 ? 7 : level);
        }
    }
}
