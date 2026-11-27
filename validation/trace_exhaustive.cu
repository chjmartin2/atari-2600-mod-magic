// A warp scores one legal selector against every retained playback tile.
extern "C" __global__ void sweep(
    const int *pool, const int *skips, const int *reads, const int *gains,
    const int *fixed, const int *target, const float *weights, int tiles,
    unsigned int first, const unsigned int *selectors, int count, float *scores)
{
    const int lane = threadIdx.x & 31;
    const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (index >= count) return;
    const unsigned int code = selectors ? selectors[index] : first + index;
    const int start = code & 2047;
    const int gain = (code >> 20) + 1;
    const int s1 = start + skips[(code >> 11) & 7];
    const int s2 = s1 + skips[8 + ((code >> 14) & 7)];
    const int s3 = s2 + skips[16 + ((code >> 17) & 7)];
    float loss = 0.f;
    for (int t = 0; t < tiles; ++t) {
        const int at = t * 32 + lane;
        int value = fixed[at];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int p = reads[at*4+ch];
            if (p >= 0) {
                const int offset = p < 48 ? start : p < 96 ? s1 : p < 144 ? s2 : s3;
                value += ((pool[(p+offset)&2047]*gain) >> 4) * gains[at*4+ch];
            }
        }
        const int q = max(-8, min(7, value >> 10));
        float error = static_cast<float>(q-target[at]);
        loss += .10f * error * error;
        #pragma unroll
        for (int level = 0; level < 5; ++level) {
            float other = __shfl_xor_sync(0xffffffff, error, 1 << level);
            if ((lane & ((2 << level)-1)) == 0) {
                const float detail = error - other;
                loss += detail * detail * weights[t*6+level];
            }
            error += other;
        }
        if (lane == 0) loss += error * error * weights[t*6+5];
    }
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        loss += __shfl_down_sync(0xffffffff, loss, offset);
    if (lane == 0) scores[index] = loss;
}
