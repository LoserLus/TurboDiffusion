// H3 SP8 gate -> RMSNorm2 -> AdaLN -> per row INT8. 
// Preserves BF16 gate product, BF16 residual, and the input projection reduction tree.
#include <hip/hip_runtime.h>
#include <cstdint>
namespace {
constexpr int K=5376, N=K/4;
using V2 = unsigned __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float bf16(float a){
    unsigned u=__float_as_uint(a);
    return __uint_as_float((u+0x7fff+((u>>16)&1u))&0xffff0000u);
}
__device__ __forceinline__ float value(V2 x,int j){
    const unsigned v=x[j>>1];
    return __uint_as_float(j&1?v&0xffff0000u:v<<16);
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
template<int Mode>
__global__ __launch_bounds__(256)
void gate(const V2* __restrict__ X,const V2* __restrict__ H,const V2* __restrict__ G,
          const V2* __restrict__ W,const V2* __restrict__ A,const V2* __restrict__ B,
          const void* __restrict__ Idx,V2* __restrict__ O,unsigned* __restrict__ Q,float* __restrict__ S,
          int tables,int sg,int sa,int sb,int ib,int si,float eps) {
    const int t=threadIdx.x,row=blockIdx.x;
    const int idx=ib==4?static_cast<const int*>(Idx)[row*si]:int(static_cast<const int64_t*>(Idx)[row*si]);
    if(unsigned(idx)>=unsigned(tables))__builtin_trap();
    __shared__ float red[4];
    V2 x[6]{},h[6]{},g[6]{},w[6]{},a[6]{},b[6]{};
#pragma unroll
    for(int i=0;i<6;i++) {
        const int j=t+i*256;
        if(j<N) {
            x[i]=X[row*N+j];h[i]=H[row*N+j];g[i]=G[idx*sg+j];
            if constexpr(Mode==1)w[i]=W[j];
        }
    }
    float s=0.f;
#pragma unroll
    for(int i=0;i<6;i++){
        const int j=t+i*256;
        V2 y{};
#pragma unroll
        for(int z=0;z<4;z++){
            const float v=bf16(value(x[i],z)+bf16(value(h[i],z)*value(g[i],z)));
            s+=v*v;
            y[z>>1] |= (__float_as_uint(v)>>16)<<((z&1)*16);
        }
        if(j<N) {
            O[row*N+j]=y;
            if constexpr(Mode==2)w[i]=W[j];
        }
        x[i]=y;
    }
#pragma unroll
    for(int d=32;d;d/=2)s+=__shfl_xor(s,d,64);
    if((t&63)==0)red[t>>6]=s;
    __syncthreads();
    const float sum=(red[0]+red[2])+(red[1]+red[3]);
    const float inv=rsqrtf(__fdiv_rn(sum,5376.f)+eps);
#pragma unroll
    for(int i=0;i<6;i++){
        const int j=t+i*256;
        if(j<N){
            if constexpr(Mode==0)w[i]=W[j];
            a[i]=A[idx*sa+j];b[i]=B[idx*sb+j];
        }
    }
    float peak=1.e-8f,values[6][4];
#pragma unroll
    for(int i=0;i<6;i++){
#pragma unroll
        for(int z=0;z<4;z++){
            const float xw=bf16((value(x[i],z)*inv)*value(w[i],z));
            const float v=bf16(bf16(xw*bf16(1.f+value(a[i],z)))+value(b[i],z));
            values[i][z]=v;
            peak=fmaxf(peak,fabsf(v));
        }
    }
#pragma unroll
    for(int d=32;d;d/=2)peak=fmaxf(peak,__shfl_xor(peak,d,64));
    __syncthreads();
    if((t&63)==0)red[t>>6]=peak;
    __syncthreads();
    const float m=fmaxf(fmaxf(red[0],red[2]),fmaxf(red[1],red[3]));
    if(!t)S[row]=__fdiv_rn(m,127.f);
    const float scale=__fdiv_rn(127.f,m);
#pragma unroll
    for(int i=0;i<6;i++){
        const int j=t+i*256;
        if(j<N)Q[row*N+j]=pack4(values[i],scale);
    }
}
}
extern "C" int h3_gate(const V2* x,const V2* h,const V2* g,const V2* w,const V2* a,const V2* b,
    const void* idx,V2* y,unsigned* q,float* s,int m,int tables,int sg,int sa,int sb,int ib,int si,
    float eps,int ver,hipStream_t stream) {
    if(!x||!h||!g||!w||!a||!b||!idx||!y||!q||!s||m<=0||m>16384||tables<1||
        sg<K||sa<K||sb<K||((sg|sa|sb)&3)||si<1||(ib!=4&&ib!=8))return hipErrorInvalidValue;
#define GO(I) case I:gate<I><<<m,256,0,stream>>>(x,h,g,w,a,b,idx,y,q,s,tables,sg/4,sa/4,sb/4,ib,si,eps);break
    switch(ver){GO(0);GO(1);GO(2);default:return hipErrorInvalidValue;}
    return hipGetLastError();
}
