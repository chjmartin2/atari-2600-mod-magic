// Backwards dynamic programming over the same circular routes as flex_search.assign.
// One thread per (mode, source block, pool address). Adjacent threads read adjacent addresses.
extern "C" __global__ void trace_stage(
    const signed char *pool, const signed char *target, const unsigned char *valid,
    const signed char *gains, const int *shifts, const float *costs,
    const float *prior, float *next, unsigned char *links,
    int rows, int modes, int size, int run, int choices, int reversed, int stage, int weighted)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = rows * modes * size;
    if (index >= stride) return;
    int pos = index & (size - 1);
    float cost;
    if (weighted) {
        cost = costs[stage * stride + index];
    } else {
        int group = index / size;
        int mode = group / rows;
        int row = group % rows;
        int gain = gains[4 * mode + stage];
        int first = mode == reversed ? (4 - stage) * run - 1 : stage * run;
        int dir = mode == reversed ? -1 : 1;
        int sum = 0;
        for (int k = 0; k < run; ++k) {
            int wave = ((int)pool[(pos + k) & (size - 1)] * gain) >> 4;
            int source = row * (4 * run) + first + dir * k;
            sum += valid[source] * wave * (wave - 2 * (int)target[source]);
        }
        cost = (float)sum;
    }
    if (stage < 3) {
        int base = index - pos;
        const int *offset = shifts + stage * choices;
        float best = prior[base + ((pos + offset[0]) & (size - 1))];
        int winner = 0;
        for (int link = 1; link < choices; ++link) {
            float test = prior[base + ((pos + offset[link]) & (size - 1))];
            if (test < best) { best = test; winner = link; }
        }
        links[stage * stride + index] = (unsigned char)winner;
        cost = __fadd_rn(cost, best);
    }
    next[index] = cost;
}

extern "C" __global__ void trace_winner(
    const float *errors, const unsigned char *links, const int *shifts,
    float *out_error, unsigned int *out_code,
    int rows, int modes, int size, int start_shift, int start_bits, int skip_bits, int mode_shift)
{
    // Lexicographic (error, start) reduction reproduces np.argmin on equal costs.
    __shared__ float score[128];
    __shared__ int address[128];
    int lane = threadIdx.x, group = blockIdx.x, choices = 1 << skip_bits;
    int base = group * size, stride = rows * modes * size;
    float best = __int_as_float(0x7f800000);
    int pos = 0x7fffffff;
    for (int start = lane; start < (1 << start_bits); start += blockDim.x) {
        int addr = start << start_shift;
        float value = errors[base + addr];
        if (value < best || (value == best && addr < pos)) { best = value; pos = addr; }
    }
    score[lane] = best;
    address[lane] = pos;
    __syncthreads();
    for (int offset = 64; offset; offset >>= 1) {
        if (lane < offset && (score[lane + offset] < score[lane] ||
            (score[lane + offset] == score[lane] && address[lane + offset] < address[lane]))) {
            score[lane] = score[lane + offset];
            address[lane] = address[lane + offset];
        }
        __syncthreads();
    }
    if (lane == 0) {
        pos = address[0];
        unsigned int code = ((unsigned int)(group / rows) << mode_shift) | (pos >> start_shift);
        for (int stage = 0; stage < 3; ++stage) {
            unsigned int link = links[stage * stride + base + pos];
            code |= link << (start_bits + stage * skip_bits);
            pos = (pos + shifts[stage * choices + link]) & (size - 1);
        }
        out_error[group] = score[0];
        out_code[group] = code;
    }
}
