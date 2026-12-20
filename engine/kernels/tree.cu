// Additional kernels compiled with bf16_norm.cu.
using idx = long long;

// One thread per head dimension, with no cross-thread dependencies.
extern "C" __global__ void compact(bf **kv, const idx *packet, int capacity) {
    const int i = threadIdx.x;
    const int n = packet[5*W+1];
    if (n < 2 || packet[5*W] < 0) return;
    bf *p = kv[blockIdx.x/2] + ((blockIdx.x%2)*capacity + packet[5*W])*128;
    // Selected nodes are strictly increasing, so walking forward is safe.
    for (int j=1; j<n; ++j) {
        int src=packet[4*W+j];
        if (src!=j) p[j*128+i]=p[src*128+i];
    }
}

extern "C" __global__ void residual_norm(const bf *x, bf *residual, const bf *weight, bf *out) {
    const int t=threadIdx.x;
    const int base=blockIdx.x*1536;
    float sum=0;
    bf vals[6];
    #pragma unroll
    for (int j=0;j<6;++j) {
        int i=base+t+j*256;
        vals[j]=round_bf(unpack_bf(x[i])+unpack_bf(residual[i]));
        residual[i]=vals[j];
        float v=unpack_bf(vals[j]);
        sum+=v*v;
    }
    __shared__ float totals[8];
    for (int d=16; d; d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if (!(t%32)) totals[t/32]=sum;
    __syncthreads();
    if (t<32) {
        sum=t<8 ? totals[t] : 0;
        for (int d=4; d; d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d);
        if (!t) totals[0]=rsqrtf(sum*(1.f/1536.f)+1.e-6f);
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<6;++j) {
        int i=t+j*256;
        out[base+i]=round_bf(unpack_bf(round_bf(unpack_bf(vals[j])*totals[0]))*unpack_bf(weight[i]));
    }
}

extern "C" __global__ void swiglu(const bf *gu, bf *out) {
    int i=blockIdx.x*256+threadIdx.x;
    int src=i+(i/4608)*4608;
    float x=unpack_bf(gu[src]);
    out[i]=round_bf(unpack_bf(round_bf(x/(1.f+expf(-x))))*unpack_bf(gu[src+4608]));
}

// Exact BF16 ordering. Equal values, including signed zeros, prefer lower IDs.
// Each CTA scans 1024 entries of one of the 16 vocabulary rows.
using Key = unsigned long long;
__device__ __forceinline__ unsigned winner(bf raw, int i) {
    unsigned x = raw;
    if (x==0x8000) x=0;
    unsigned order = (x & 0x8000) ? (x ^ 0xffff) : (x ^ 0x8000);
    if ((x & 0x7fff)>0x7f80) order=65535;
    return (order<<10) | (1023u-(i&1023));
}
template<typename T> __device__ __forceinline__ T block_best(T a) {
    __shared__ T partial[8];
    int t=threadIdx.x;
    #pragma unroll
    for (int d=16;d;d>>=1) a=max(a,__shfl_down_sync(0xffffffff,a,d));
    if ((t&31)==0) partial[t>>5]=a;
    __syncthreads();
    if (t<32) {
        a=t<blockDim.x/32 ? partial[t] : 0;
        #pragma unroll
        for (int d=4;d;d>>=1) a=max(a,__shfl_down_sync(0xffffffff,a,d));
    }
    return a;
}
extern "C" __global__ void vocab_blocks(const bf *x,Key *scratch) {
    int row=blockIdx.y, i=blockIdx.x*1024+threadIdx.x*4;
    unsigned a=0;
    if (i<130560) {
        ushort4 v=reinterpret_cast<const ushort4*>(x+row*130560)[i/4];
        a=max(max(winner(v.x,i),winner(v.y,i+1)),max(winner(v.z,i+2),winner(v.w,i+3)));
    }
    a=block_best(a);
    if (!threadIdx.x) {
        // Restore the global token id only after reducing the 10-bit local ids.
        unsigned id=blockIdx.x*1024+(1023-(a&1023));
        scratch[row*128+blockIdx.x]=(Key(a>>10)<<32) | (0xffffffffu-id);
    }
}
extern "C" __global__ void vocab_finish(const Key *scratch,idx *out) {
    Key a=block_best(scratch[blockIdx.x*128+threadIdx.x]);
    if (!threadIdx.x) out[blockIdx.x]=0xffffffffu-unsigned(a);
}

// QKV projection is [rows, 20, 128]. Each thread rotates a pair once,
// emitting both halves. K and V never pass through separate temporary tensors.
extern "C" __global__ void rope_cache(const bf *proj, const bf *cosine, const bf *sine,
    const idx *slots, bf *q, bf *keys, bf *values, int capacity, int rows) {
    const int t=blockIdx.y;
    const int h=blockIdx.x*2+(threadIdx.x>>6);
    const int d=threadIdx.x&63;
    const int src=t*2560+h*128+d;
    const float a=unpack_bf(proj[src]), b=unpack_bf(proj[src+64]);
    const float c=unpack_bf(cosine[t*128+d]), s=unpack_bf(sine[t*128+d]);
    const bf lo=round_bf(unpack_bf(round_bf(a*c))-unpack_bf(round_bf(b*s)));
    const bf hi=round_bf(unpack_bf(round_bf(b*c))+unpack_bf(round_bf(a*s)));
    if (h<16) {
        const int dst=(h*rows+t)*128+d;
        q[dst]=lo;
        q[dst+64]=hi;
    } else {
        const int dst=((h-16)*capacity+int(slots[t]))*128+d;
        keys[dst]=lo;
        keys[dst+64]=hi;
        values[dst]=proj[src+256];
        values[dst+64]=proj[src+320];
    }
}
