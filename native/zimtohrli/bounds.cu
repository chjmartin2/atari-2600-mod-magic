// The exact scorer uses this unrestricted grid only as a LOWER bound. Keep
// --fmad=false for its binary64 recurrence and CUDA's default -ftz=false.
template<bool interpolate> __device__ float cost_lower_bound(float squared, const float* power_table) {
    // Match the CPU's binary32 subtraction. For normal positive sums, 128
    // fused binary32 multiply/adds have relative error < 2^-16. The original
    // accumulates in binary64. The larger margin covers the final multiply
    // and any subnormal products. Tiny sums are safely bounded by zero.
    const float lower = squared < 1e-30f ? 0.f : squared * .99997f;
    const unsigned bits = __float_as_uint(lower);
    const unsigned bin = bits >> 12;
    const float first = power_table[bin];
    if (!interpolate) return first;
    const float next = power_table[bin+1];
    // x^p is concave for this 0<p<1. The chord joining two downward
    // rounded endpoints also bounds the curve. Round the chord down.
    const float fraction = (bits & 4095u) * (1.f/4096.f);
    return __fmaf_rd(fraction,__fsub_rd(next,first),first);
}

// All 32x32 pairs in a tile use the same 64 spectral frames. Shared arrays
// are transposed so adjacent threads read adjacent frames for each channel.
template<bool interpolate> __device__ void cost_tile(const float* a, const float* b, int height, int width,
                                 const float* power_table, float* output) {
    const int thread = threadIdx.x;
    const int top = blockIdx.y * 32, left = blockIdx.x * 32;
    __shared__ float tile_a[128][33], tile_b[128][33];
    for (int position = thread; position < 32*128; position += 256) {
        const int frame = position / 128, channel = position % 128;
        tile_a[channel][frame] = top+frame < height ? a[(top+frame+1)*128+channel] : 0.f;
        tile_b[channel][frame] = left+frame < width ? b[(left+frame+1)*128+channel] : 0.f;
    }
    __syncthreads();
    const int y = thread / 16, x = thread % 16;
    float sums[2][2] = {};
    #pragma unroll 8
    for (int channel = 0; channel < 128; ++channel) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float delta = tile_a[channel][y+j*16] - tile_b[channel][x+i*16];
                sums[j][i] = fmaf(delta, delta, sums[j][i]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = top+y+j*16, column = left+x+i*16;
            if (row < height && column < width) {
                output[(unsigned long long)row*width+column] = cost_lower_bound<interpolate>(sums[j][i], power_table);
            }
        }
    }
}

extern "C" __global__ void costs(const float* a, const float* b, int height, int width,
                                 const float* table, float* output) {
    cost_tile<false>(a,b,height,width,table,output);
}

extern "C" __global__ void costs_guided(const float* a, const float* b, int height, int width,
                                        const float* table, float* output) {
    cost_tile<true>(a,b,height,width,table,output);
}

// One launch per tile anti-diagonal orders all cross-block dependencies.
// Each block needs only the last three anti-diagonals of its own tile.
template<bool guided> __device__ void prefix_tile(const float* costs, int height, int width, int diagonal_index,
                                    int first_row, int full_height,
                                    double* top_edges, double* left_edges, double* boundaries, const int* limits) {
    const int size = 64, thread = threadIdx.x;
    const int columns = (width+size-1)/size;
    const int tile_y = max(0, diagonal_index-columns+1) + (int)blockIdx.x;
    const int tile_x = diagonal_index - tile_y;
    const int h = min(size, height-tile_y*size), w = min(size, width-tile_x*size);
    __shared__ float local[size*size];
    __shared__ double strips[3][size], top[size+1], left[size+1];
    for (int p = thread; p < h*w; p += size) {
        const int row=p/w, column=p%w;
        local[row*size+column] = costs[(unsigned long long)(tile_y*size+row)*width+tile_x*size+column];
    }
    const double infinity = 1.7976931348623157e308;
    double* up = top_edges + tile_x*(size+1);
    double* side = left_edges + tile_y*(size+1);
    if (thread < w) top[thread+1] = (tile_y || first_row) ? up[thread+1] : infinity;
    if (thread < h) left[thread+1] = tile_x ? side[thread+1] : infinity;
    if (thread == 0) top[0] = (tile_y || first_row) ? up[0] : (tile_x ? infinity : 0.);
    __syncthreads();
    for (int k = 0; k < h+w-1; ++k) {
        const int y = thread, x = k-y;
        if (y < h && x >= 0 && x < w) {
            const double c = local[y*size+x];
            const double center = y ? (x ? strips[(k+1)%3][y-1] : left[y]) : top[x];
            const double above = y ? strips[(k+2)%3][y-1] : top[x+1];
            const double previous = x ? strips[(k+2)%3][y] : left[y+1];
            const double value = fmin(center + 0.90394786214451761*c, fmin(above,previous)+c);
            strips[k%3][y] = value;
            if (y == h-1) up[x+1] = value;
            if (x == w-1) side[y+1] = value;
            const int row=first_row+tile_y*size+y+1, offset=tile_x*size+x+1-row;
            const int distance=abs(offset);
            const int band=distance==33 ? 0 : distance==129 ? 1 : distance==513 ? 2 : -1;
            if (band>=0) boundaries[(2*band+(offset>0))*(full_height+1)+row]=value;
            if (guided) {
                const int col=tile_x*size+x+1;
                const int before=col-limits[2*row], after=col-limits[2*row+1];
                const int edge=before==-1 ? 0 : (after==1 || after==2 ? after : -1);
                if (edge>=0) boundaries[(6+edge)*(full_height+1)+row]=value;
            }
        }
        __syncthreads();
    }
    if (thread == 0) {
        up[0] = left[h];
        side[0] = top[w];
    }
}

extern "C" __global__ void diagonal(const float* costs, int height, int width, int diagonal_index,
                                    int first_row, int full_height, double* top, double* left, double* bounds) {
    prefix_tile<false>(costs,height,width,diagonal_index,first_row,full_height,top,left,bounds,0);
}

extern "C" __global__ void diagonal_guided(const float* costs, int height, int width, int diagonal_index,
                                    int first_row, int full_height, double* top, double* left, double* bounds,
                                    const int* limits) {
    prefix_tile<true>(costs,height,width,diagonal_index,first_row,full_height,top,left,bounds,limits);
}
