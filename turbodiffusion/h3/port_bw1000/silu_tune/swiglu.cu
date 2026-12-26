// Portions adapted from Hygon humming-das csrc/hip/silu_quant.cu and
// csrc/hip/megamoe/megamoe_decode_n32.cu, Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Specialize BF16 gate/up [M,2*14336] and keep both BF16 round points.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int width = 14336;
using Vec = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float via_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    return __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u);
}
template<int Method>
__device__ __forceinline__ float silu(unsigned key, const void* table) {
    if constexpr (Method==1) return static_cast<const float*>(table)[key];
    if constexpr (Method==2) return __uint_as_float(unsigned(static_cast<const uint16_t*>(table)[key])<<16);
    float x=__uint_as_float(key<<16);
    return via_bf16(__fdividef(x, 1.0f + __builtin_amdgcn_exp2f(-x*1.4426950408889634f)));
}

__device__ __forceinline__ unsigned encode4(const float* x, float inv) {
    // At this exponent, the low byte holds the signed RNE value. Disable FP
    // contraction in build.sh so multiplication rounds before the addition.
    unsigned a=__float_as_uint(x[0]*inv+0x1.8p23f);
    unsigned b=__float_as_uint(x[1]*inv+0x1.8p23f);
    unsigned c=__float_as_uint(x[2]*inv+0x1.8p23f);
    unsigned d=__float_as_uint(x[3]*inv+0x1.8p23f);
    unsigned ab=__builtin_amdgcn_perm(b,a,0x04000400u);
    unsigned cd=__builtin_amdgcn_perm(d,c,0x04000400u);
    return __builtin_amdgcn_perm(cd,ab,0x05040100u);
}

template<int Threads,int Method>
__global__ __launch_bounds__(Threads) void fused(const Vec* __restrict__ x,
        uint2* __restrict__ q, float* __restrict__ scales, const void* __restrict__ table) {
    static_assert(width % (Threads*8)==0 && Threads%64==0);
    constexpr int chunks = width / (Threads*8);
    const int tid=threadIdx.x;
    const int row=blockIdx.x;
    const Vec* gate=x+row*(width/4);
    const Vec* up=gate+width/8;
    Vec g[chunks],u[chunks];
    #pragma unroll
    for(int i=0;i<chunks;++i){
        g[i]=gate[tid+i*Threads];
        u[i]=up[tid+i*Threads];
    }
    float values[chunks][8], peaks[4]={};
    #pragma unroll
    for(int i=0;i<chunks;++i){
        #pragma unroll
        for(int j=0;j<4;++j){
            const unsigned gate_word=g[i][j],up_word=u[i][j];
            const float lo=via_bf16(silu<Method>(gate_word&65535,table)*__uint_as_float(up_word<<16));
            const float hi=via_bf16(silu<Method>(gate_word>>16,table)*__uint_as_float(up_word&0xffff0000u));
            values[i][j*2]=lo;
            values[i][j*2+1]=hi;
            peaks[j]=fmaxf(peaks[j],fmaxf(fabsf(lo),fabsf(hi)));
        }
    }
    float m=fmaxf(fmaxf(peaks[0],peaks[1]),fmaxf(peaks[2],peaks[3]));
    #pragma unroll
    for(int s=32;s;s>>=1) m=fmaxf(m,__shfl_xor(m,s,64));
    __shared__ float partials[Threads/64];
    if((tid&63)==0) partials[tid>>6]=m;
    __syncthreads();
    m=partials[0];
    #pragma unroll
    for(int i=1;i<Threads/64;++i) m=fmaxf(m,partials[i]);
    if(!tid) scales[row]=__fdiv_rn(m,127.f);
    const float inv=127.f/(m==0.f?1.f:m);
    #pragma unroll
    for(int i=0;i<chunks;++i)
        q[row*(width/8)+tid+i*Threads]=make_uint2(encode4(values[i],inv),encode4(values[i]+4,inv));
}
}

extern "C" int h3_swiglu(const Vec* x,uint2* q,float* s,const void* lut,int rows,int version,hipStream_t stream) {
    if(rows<1 || rows>65535 || !x || !q || !s || (version>=3 && !lut)) return hipErrorInvalidValue;
    switch(version) {
#define LAUNCH(I,B,M) case I: fused<B,M><<<rows,B,0,stream>>>(x,q,s,lut);break
        LAUNCH(0,256,0); LAUNCH(1,448,0); LAUNCH(2,896,0);
        LAUNCH(3,256,1); LAUNCH(4,448,1); LAUNCH(5,896,1);
        LAUNCH(6,256,2); LAUNCH(7,448,2); LAUNCH(8,896,2);
#undef LAUNCH
        default:return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
