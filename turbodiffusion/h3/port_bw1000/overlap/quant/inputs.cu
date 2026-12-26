// TurboH3, gfx936. Adaptive modulation goes directly to each W8A8 projection's
// row codes and scales. Keep all three BF16 intermediate rounding points.
// Rounding and INT8 byte packing mirror silu_tune/swiglu.cu.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int K=5376;
using V2 = unsigned __attribute__((ext_vector_type(2)));
using V4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16(float a){
    unsigned u=__float_as_uint(a);
    return __uint_as_float((u+0x7fff+((u>>16)&1u))&0xffff0000u);
}
__device__ __forceinline__ float mod(float x,float a,float b){
    return bf16(bf16(x*bf16(1.f+a))+b);
}
__device__ __forceinline__ unsigned pack4(const float *v,float inv){
    unsigned p=__float_as_uint(v[0]*inv+0x1.8p23f);
    unsigned q=__float_as_uint(v[1]*inv+0x1.8p23f);
    unsigned r=__float_as_uint(v[2]*inv+0x1.8p23f);
    unsigned s=__float_as_uint(v[3]*inv+0x1.8p23f);
    unsigned pq=__builtin_amdgcn_perm(q,p,0x04000400u);
    unsigned rs=__builtin_amdgcn_perm(s,r,0x04000400u);
    return __builtin_amdgcn_perm(rs,pq,0x05040100u);
}

template<int THREADS,typename Vec>
__global__ __launch_bounds__(THREADS)
void kernel(const unsigned short* __restrict__ X,const unsigned short* __restrict__ A,
            const unsigned short* __restrict__ B,const void* __restrict__ IDX,
            unsigned* __restrict__ Q,float* __restrict__ S,
            int rows,int table_rows,int sx,int sa,int sb,int ib,int si,int exact) {
    constexpr int W=sizeof(Vec)/2, V=K/W, C=(V+THREADS-1)/THREADS;
    const int tid=threadIdx.x,row=blockIdx.x;
    if (row>=rows) {
        for(int i=tid;i<K/4;i+=THREADS) Q[row*(K/4)+i]=0;
        if(!tid) S[row]=exact ? __fdiv_rn(1.e-8f,127.f) : 1.e-8f*(1.f/127.f);
        return;
    }
    const int idx=ib==8 ? int(static_cast<const int64_t*>(IDX)[row*si]) : static_cast<const int32_t*>(IDX)[row*si];
    if(unsigned(idx)>=unsigned(table_rows)) __builtin_trap();
    const auto x=reinterpret_cast<const Vec*>(X+row*sx);
    const auto a=reinterpret_cast<const Vec*>(A+idx*sa);
    const auto b=reinterpret_cast<const Vec*>(B+idx*sb);
    Vec xv[C]={},av[C]={},bv[C]={};
#pragma unroll
    for(int i=0;i<C;++i) {
        const int c=i*THREADS+tid;
        if(c<V) {
            xv[i]=x[c]; av[i]=a[c]; bv[i]=b[c];
        }
    }
    float outputs[C][W],peak[2]={};
#pragma unroll
    for(int i=0;i<C;++i) {
#pragma unroll
        for(int j=0;j<W/2;++j){
            unsigned u=xv[i][j],v=av[i][j],w=bv[i][j];
            const float lo=mod(__uint_as_float(u<<16),__uint_as_float(v<<16),__uint_as_float(w<<16));
            const float hi=mod(__uint_as_float(u&0xffff0000u),__uint_as_float(v&0xffff0000u),__uint_as_float(w&0xffff0000u));
            outputs[i][2*j]=lo; outputs[i][2*j+1]=hi;
            peak[j&1]=fmaxf(peak[j&1],fmaxf(fabsf(lo),fabsf(hi)));
        }
    }
    float m=fmaxf(peak[0],peak[1]);
#pragma unroll
    for(int d=32;d;d>>=1)m=fmaxf(m,__shfl_xor(m,d,64));
    __shared__ float partial[THREADS/64];
    if((tid&63)==0)partial[tid>>6]=m;
    __syncthreads();
    m=1.e-8f;
#pragma unroll
    for(int i=0;i<THREADS/64;++i)m=fmaxf(m,partial[i]);
    if(!tid)S[row]=exact ? __fdiv_rn(m,127.f) : m*(1.f/127.f);
    const float inv=__fdiv_rn(127.f,m);
#pragma unroll
    for(int i=0;i<C;++i){
        const int c=i*THREADS+tid;
        if(c<V){
            const float *values=outputs[i];
            if constexpr(W==4) Q[row*(K/4)+c]=pack4(values,inv);
            else reinterpret_cast<uint2*>(Q)[row*(K/8)+c]=make_uint2(pack4(values,inv),pack4(values+4,inv));
        }
    }
}
}
extern "C" int h3_inputs(const unsigned short *x,const unsigned short *a,const unsigned short *b,
                           const void *idx,unsigned *q,float *s,int m,int out,int d,
                           int sx,int sa,int sb,int ib,int si,int version,int exact,hipStream_t stream) {
    if (!x || !a || !b || !idx || !q || !s || !m || out<m || out>65535 || d<1 ||
        sx<K || sa<K || sb<K || ((sx|sa|sb)&7) || si<=0 || (ib!=4 && ib!=8))
        return hipErrorInvalidValue;
#define GO(I,T,V) case I:kernel<T,V><<<out,T,0,stream>>>(x,a,b,idx,q,s,m,d,sx,sa,sb,ib,si,exact);break
    switch(version) {
        GO(0,192,V2);GO(1,448,V2);GO(2,256,V2);
        GO(3,128,V4);GO(4,192,V4);GO(5,256,V4);GO(6,384,V4);GO(7,704,V4);
        default:return hipErrorInvalidValue;
    }
#undef GO
    return hipGetLastError();
}
