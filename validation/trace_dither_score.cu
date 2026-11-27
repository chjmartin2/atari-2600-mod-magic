enum { fft_size = 4096, half = fft_size / 2, threads = 256 };

extern "C" __global__ void band_energy(
    const short *audio, const short *reference, const float *window,
    const float2 *roots, int count, int frames, int low, int high,
    int reference_only, double *energies)
{
    __shared__ float2 data[fft_size];
    __shared__ double sum[threads];
    int frame = blockIdx.x;
    int candidate = blockIdx.y;
    int lane = threadIdx.x;
    int start = (frame - 1) * half;
    for (int i = lane; i < fft_size; i += threads) {
        int at = start + i;
        int value = 0;
        if (at >= 0 && at < count)
            value = reference_only ? reference[at] : 16 * audio[candidate * count + at] - reference[at];
        data[__brev(i) >> 20] = make_float2(value * window[i], 0.f);
    }
    __syncthreads();
    for (int stage = 0; stage < 12; ++stage) {
        int stride = 1 << stage;
        for (int i = lane; i < half; i += threads) {
            int k = i & (stride - 1);
            int a = ((i >> stage) << (stage + 1)) + k;
            int b = a + stride;
            float2 x = data[a], y = data[b];
            float2 root = roots[k << (11 - stage)];
            float real = root.x * y.x - root.y * y.y;
            float imag = root.x * y.y + root.y * y.x;
            data[a] = make_float2(x.x + real, x.y + imag);
            data[b] = make_float2(x.x - real, x.y - imag);
        }
        __syncthreads();
    }
    double energy = 0.;
    for (int i = low + lane; i <= high; i += threads) {
        double x = data[i].x, y = data[i].y;
        energy += x*x + y*y;
    }
    sum[lane] = energy;
    __syncthreads();
    for (int step = threads/2; step > 0; step /= 2) {
        if (lane < step) sum[lane] += sum[lane+step];
        __syncthreads();
    }
    if (lane == 0) energies[candidate * frames + frame] = sum[0];
}
