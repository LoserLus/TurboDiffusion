// H3 VAE BF16 channel-scaled residual. Keep the explicit BF16 product rounding.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
using U2 = unsigned __attribute__((ext_vector_type(2)));
using U4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ unsigned round_bf16(float x) {
    const unsigned u=__float_as_uint(x);
    // For finite BF16 inputs the RNE tie is resolved with bit 16.
    if ((u & 0x7fffffffu)>0x7f800000u) return 0xffff0000u;
    return (u + 0x7fffu + ((u>>16)&1u)) & 0xffff0000u;
}

__device__ __forceinline__ unsigned pair(unsigned x,unsigned y,unsigned s) {
    const float xl=__uint_as_float(x<<16), xh=__uint_as_float(x&0xffff0000u);
    const float yl=__uint_as_float(y<<16), yh=__uint_as_float(y&0xffff0000u);
    const float sl=__uint_as_float(s<<16), sh=__uint_as_float(s&0xffff0000u);
    const float pl=__uint_as_float(round_bf16(yl*sl)), ph=__uint_as_float(round_bf16(yh*sh));
    const unsigned lo=round_bf16(xl+pl), hi=round_bf16(xh+ph);
    return (lo>>16)|hi;
}

template<class V,int T,int R>
__global__ __launch_bounds__(T)
void add_scaled(const V* __restrict__ x,const V* __restrict__ y,const V* __restrict__ s,
                V* __restrict__ out,int n) {
    constexpr int stride=4096/sizeof(V);
    static_assert(stride%T==0,"whole row required");
    const int col=(blockIdx.x%(stride/T))*T+threadIdx.x;
    const int row=(blockIdx.x/(stride/T))*R;
    const V sv=s[col];
    V xv[R],yv[R];
#pragma unroll
    for(int r=0;r<R;++r) {
        if (R==1 || row+r<n) {
            xv[r]=x[(row+r)*stride+col];
            yv[r]=y[(row+r)*stride+col];
        }
    }
#pragma unroll
    for(int r=0;r<R;++r) {
        if (R==1 || row+r<n) {
            V z;
#pragma unroll
            for(int j=0;j<int(sizeof(V)/sizeof(unsigned));++j)
                z[j]=pair(xv[r][j],yv[r][j],sv[j]);
            out[(row+r)*stride+col]=z;
        }
    }
}
}

extern "C" int h3_vae_add_scaled(const void* x,const void* y,const void* s,void* out,
                                 int m,int version,hipStream_t stream) {
    if (!x || !y || !s || !out || (m!=2805 && m!=5610) ||
        ((uintptr_t(x)|uintptr_t(y)|uintptr_t(s)|uintptr_t(out))&15u))
        return hipErrorInvalidValue;
#define GO(I,V,T,R) case I:add_scaled<V,T,R><<<((m+R-1)/R)*(4096/sizeof(V)/T),T,0,stream>>>( \
        static_cast<const V*>(x),static_cast<const V*>(y),static_cast<const V*>(s),static_cast<V*>(out),m);break
    switch(version) {
        GO(0,U4,256,1);GO(1,U4,128,1);GO(2,U4,64,1);
        GO(3,U2,256,1);GO(4,U2,128,1);GO(5,U4,256,2);
        GO(6,U4,128,2);GO(7,U2,256,2);GO(8,U4,128,4);
        default:return hipErrorInvalidValue;
    }
#undef GO
    return hipGetLastError();
}
