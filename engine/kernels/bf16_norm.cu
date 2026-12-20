// Match the vectorized FP32 mean reduction of the torch 2.11 CUDA path.
// One row per CTA, four independent sums per thread. Compile with --fmad=false.
using bf = unsigned short;
__device__ float unpack_bf(bf x) { return __uint_as_float(unsigned(x) << 16); }
__device__ bf round_bf(float x) {
    bf y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

extern "C" __global__ void norm1536(const bf *x, const bf *weight, bf *out) {
    const int t = threadIdx.x;
    x += blockIdx.x * 1536;
    out += blockIdx.x * 1536;
    float acc[4] = {};
    for (int i = t * 4; i < 1536; i += blockDim.x * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = unpack_bf(x[i+j]);
            acc[j] += a * a;
        }
    }
    __shared__ float sums[256];
    float a = acc[0] + acc[1] + acc[2] + acc[3];
    sums[t] = a;
    for (int d = blockDim.x / 2; d >= 32; d /= 2) {
        __syncthreads();
        if (t < d) {
            a += sums[t+d];
            sums[t] = a;
        }
    }
    if (t < 32) {
        #pragma unroll
        for (int d = 16; d; d /= 2) a += __shfl_down_sync(0xffffffff, a, d);
        if (!t) sums[0] = rsqrtf(a * (1.f/1536.f) + 1.e-6f);
    }
    __syncthreads();
    for (int i = t; i < 1536; i += blockDim.x) {
        bf scaled = round_bf(unpack_bf(x[i]) * sums[0]);
        out[i] = round_bf(unpack_bf(scaled) * unpack_bf(weight[i]));
    }
}
