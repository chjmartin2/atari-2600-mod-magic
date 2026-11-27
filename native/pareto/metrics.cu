// One block per envelope window. All four reductions are exact integer sums.
extern "C" __global__ void wave(const signed char *reference, const signed char *candidate,
                                const int2 *frames, unsigned int *output) {
    const int t = threadIdx.x;
    const int2 frame = frames[blockIdx.x];
    unsigned int sse = 0, sae = 0, reference_power = 0, candidate_power = 0;
    for (int i = t; i < frame.y; i += blockDim.x) {
        const int a = reference[frame.x + i], b = candidate[frame.x + i], diff = a - b;
        sse += diff * diff;
        sae += diff < 0 ? -diff : diff;
        reference_power += a * a;
        candidate_power += b * b;
    }
    __shared__ unsigned int sums[4][128];
    sums[0][t] = sse; sums[1][t] = sae; sums[2][t] = reference_power; sums[3][t] = candidate_power;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (t < stride) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) sums[s][t] += sums[s][t + stride];
        }
        __syncthreads();
    }
    if (t < 4) output[4 * blockIdx.x + t] = sums[t][0];
}

// A 512-point real-input FFT. Each thread runs one butterfly per stage. The
// host supplies the same double-precision Hann and roots of unity on every GPU.
// Frames contain (first source sample, zero-pad offset, valid length, reserved).
extern "C" __global__ void bands(const signed char *pcm, const int4 *frames,
                                 const double *window, const double2 *roots,
                                 const int2 *ranges, double *output) {
    const int t = threadIdx.x;
    const int4 frame = frames[blockIdx.x];
    __shared__ double real[512], imag[512];
    #pragma unroll
    for (int i = t; i < 512; i += 256) {
        const int input = i - frame.y;
        const int reversed = __brev((unsigned int)i) >> 23;
        real[reversed] = input >= 0 && input < frame.z ? pcm[frame.x + input] * window[i] : 0.0;
        imag[reversed] = 0.0;
    }
    __syncthreads();
    #pragma unroll
    for (int half = 1; half < 512; half *= 2) {
        const int j = t & (half - 1), a = (t / half) * (2 * half) + j, b = a + half;
        const double2 root = roots[j * (256 / half)];
        const double ar = real[a], ai = imag[a], br = real[b], bi = imag[b];
        const double vr = root.x * br - root.y * bi, vi = root.y * br + root.x * bi;
        real[a] = ar + vr; imag[a] = ai + vi;
        real[b] = ar - vr; imag[b] = ai - vi;
        __syncthreads();
    }
    // Single-sided energy, except DC and Nyquist.
    real[t] = (t ? 2.0 : 1.0) * (real[t] * real[t] + imag[t] * imag[t]);
    if (t == 0) real[256] = real[256] * real[256] + imag[256] * imag[256];
    __syncthreads();
    if (t < 16) {
        const int2 bins = ranges[t];
        double sum = 0;
        for (int k = bins.x; k < bins.y; ++k) sum += real[k];
        output[16 * blockIdx.x + t] = sum;
    }
}
