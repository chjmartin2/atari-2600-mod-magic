enum { positions = 2048, states = 16 * positions, run = 48 };

__device__ __forceinline__ int pool_value(const int *pool, int start, int point, int stride) {
    if (stride == 2) return pool[(start+2*point)&(positions-1)];
    if (stride != 0) return pool[(start+point)&(positions-1)];
    int at = start+(point>>1);
    int value = pool[at&(positions-1)];
    return (point&1) ? (value+pool[(at+1)&(positions-1)])>>1 : value;
}

extern "C" __global__ void emissions(const float *target, const float *weight, const int *pool,
                                     const int *gains, int reverse, int extended, int enabled, int rows, float *costs)
{
    int state = blockIdx.x * blockDim.x + threadIdx.x;
    int part = blockIdx.y;
    if (part >= rows*4 || state >= states) return;
    int mode = state / positions;
    if (!(enabled & (1<<mode))) { costs[part*states+state] = 1e20f; return; }
    int gain = gains[mode*4+part%4];
    bool backwards = (reverse&(1<<mode))!=0;
    int stride = extended && mode>=14 ? (mode==14 ? 2 : 0) : 1;
    int first = backwards ? (part/4*4+4-part%4)*run-1 : part*run;
    int direction = backwards ? -1 : 1;
    int point = state & (positions-1);
    float loss = 0.f;
    #pragma unroll
    for (int j = 0; j < run; ++j) {
        int at = first+direction*j;
        float residual = ((pool_value(pool, point, j, stride)*gain)>>4) - target[at];
        loss += weight[at]*residual*residual;
    }
    costs[part*states+state] = loss;
}

extern "C" __global__ void extend(const float *target, const float *weight, const int *pool,
                                  const int *skips, const int *gains, int reverse, int extended,
                                  int rows, int part, float *costs, int *paths)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows*states) return;
    int row = index/states, state = index%states;
    int point = state & (positions-1), mode = state/positions;
    int gain = gains[mode*4+part], next_gain = gains[mode*4+part+1];
    int a = (part+1)*run-1, b=a+1;
    if (reverse&(1<<mode)) { a=run*4-1-a; b=run*4-1-b; }
    a+=row*run*4; b+=row*run*4;
    float wanted = target[b] - target[a];
    float importance = .5f*fminf(weight[a],weight[b]);
    int stride = extended && mode>=14 ? (mode==14 ? 2 : 0) : 1;
    int last = (pool_value(pool, point, run-1, stride)*gain)>>4;
    int here = (row*4+part)*states+state;
    float best = 1e30f;
    int path = 0;
    #pragma unroll
    for (int k=0; k<8; ++k) {
        int next = (point + run + skips[part*8+k])&(positions-1);
        int next_state = state-point+next;
        float jump_error = ((pool[next]*next_gain)>>4) - last - wanted;
        int suffix = here+states-point+next;
        float loss = costs[suffix]+importance*jump_error*jump_error;
        if (loss < best) {
            best = loss;
            path = k | (part==2 ? 0 : (paths[(row*3+part+1)*states+next_state]<<3));
        }
    }
    costs[here] += best;
    paths[(row*3+part)*states+state] = path;
}

extern "C" __global__ void select_best(const float *costs, const int *paths,
                                        int separate_modes, int *selectors)
{
    __shared__ float loss[256];
    __shared__ int state[256];
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int first = separate_modes ? blockIdx.y * positions : 0;
    const int stop = first + (separate_modes ? positions : states);
    int best_state = first + lane;
    float best = 1e30f;
    for (int i=first+lane; i<stop; i+=blockDim.x) {
        float value = costs[row*4*states+i];
        if (value < best) { best = value; best_state = i; }
    }
    loss[lane]=best;
    state[lane]=best_state;
    __syncthreads();
    for (int offset=blockDim.x/2; offset>0; offset/=2) {
        if (lane < offset && (loss[lane+offset]<loss[lane] ||
            (loss[lane+offset]==loss[lane] && state[lane+offset]<state[lane]))) {
            loss[lane]=loss[lane+offset];
            state[lane]=state[lane+offset];
        }
        __syncthreads();
    }
    if (lane==0) {
        int winner=state[0];
        int output = separate_modes ? row*16+blockIdx.y : row;
        selectors[output] = (winner/positions)<<20 | (paths[row*3*states+winner]<<11) | (winner&(positions-1));
    }
}

extern "C" __global__ void jump_cost(const float *target, const float *weight, const int *pool,
                                     const int *starts, const int *gains, int join, int rows, float *out)
{
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=rows*positions) return;
    int row=index/positions, skip=index%positions;
    int original=starts[row*4+join+1];
    int shift=starts[row*4+join]+run+skip-original;
    int prior=(pool[(starts[row*4+join]+run-1)&(positions-1)]*gains[row*4+join])>>4;
    float loss=0.f;
    for (int part=join+1; part<4; ++part) {
        int gain=gains[row*4+part];
        int at=row*run*4+part*run;
        int point=starts[row*4+part]+shift;
        int head=(pool[point&(positions-1)]*gain)>>4;
        float edge=head-prior-target[at]+target[at-1];
        loss += .5f*fminf(weight[at],weight[at-1])*edge*edge;
        #pragma unroll
        for (int j=0; j<run; ++j) {
            prior=(pool[(point+j)&(positions-1)]*gain)>>4;
            float error=prior-target[at+j];
            loss += weight[at+j]*error*error;
        }
    }
    out[index]=loss;
}
