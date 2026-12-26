// H3 folded RMSNorm, modulation and quantization. Same BF16 rounding as ATen.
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

using BF=unsigned short;
__device__ __forceinline__ float value(V2 x,int j){
  const unsigned v=x[j>>1];
  return __uint_as_float(j&1?v&0xffff0000u:v<<16);
}
template<int Mode>
__global__ __launch_bounds__(256)
void rms(const V2 * __restrict__ X,const V2 * __restrict__ W,const V2 * __restrict__ A,const V2 * __restrict__ B,
         const void * __restrict__ Idx, unsigned * __restrict__ Q,float * __restrict__ S,float * __restrict__ R,
         int rows,int tables,int sa,int sb,int ibytes,int is,float eps,int algo) {
    int t=threadIdx.x,row=blockIdx.x;
    constexpr int N=K/4;
    __shared__ float red[4];
    if(row>=rows) {
      for(int j=t;j<N;j+=256)Q[row*N+j]=0;
      if(!t)S[row]=__fdiv_rn(1.e-8f,127.f);
      return;
    }
    int idx=ibytes==4?static_cast<const int*>(Idx)[row*is]:int(static_cast<const int64_t*>(Idx)[row*is]);
    if(unsigned(idx)>=unsigned(tables))__builtin_trap();
    V2 x[6]{},w[6]{},a[6]{},b[6]{};
#pragma unroll
    for(int i=0;i<6;i++){
        int j=t+i*256;
        if(j<N){
          x[i]=X[row*N+j];
          if constexpr(Mode==1)w[i]=W[j];
        }
    }
    float s=0.f;
#pragma unroll
    for(int i=0;i<6;i++){
        if constexpr(Mode==2){int j=t+256*i;if(j<N)w[i]=W[j];}
#pragma unroll
        for(int z=0;z<4;z++){float y=value(x[i],z);s+=y*y;}
    }
#pragma unroll
    for(int d=32;d;d/=2)s+=__shfl_xor(s,d,64);
    if((t&63)==0)red[t>>6]=s;
    __syncthreads();
    float sum=(red[0]+red[2])+(red[1]+red[3]);
    float mean;
    if((algo&3)==0)mean=__fdiv_rn(sum,5376.f)+eps;
    else if((algo&3)==1)mean=sum*(1.f/5376)+eps;
    else if((algo&3)==2)mean=fmaf(sum,1.f/5376,eps);
    else mean=__fdiv_rn(fmaf(5376.f,eps,sum),5376.f);
    float inv=rsqrtf(mean);
    if((algo&12)==4)inv=__builtin_amdgcn_rsqf(mean);
    if((algo&12)==8)inv=__fdiv_rn(1.f,sqrtf(mean));
    if((algo&12)==12)inv=float(rsqrt(double(mean)));
    if(R!=nullptr&&!t)R[row]=inv;
#pragma unroll
    for(int i=0;i<6;i++){
        int j=t+i*256;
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
          float xw=bf16((value(x[i],z)*inv)*value(w[i],z));
          float v=mod(xw,value(a[i],z),value(b[i],z));
          values[i][z]=v;
          peak=fmaxf(peak,fabsf(v));
       }
    }
#pragma unroll
    for(int d=32;d;d/=2)peak=fmaxf(peak,__shfl_xor(peak,d,64));
    __syncthreads();
    if((t&63)==0)red[t>>6]=peak;
    __syncthreads();
    float m=fmaxf(fmaxf(red[0],red[2]),fmaxf(red[1],red[3]));
    if(!t)S[row]=__fdiv_rn(m,127.f);
    const float scale=__fdiv_rn(127.f,m);
#pragma unroll
    for(int i=0;i<6;i++){
       int j=t+i*256;
       if(j<N)Q[row*N+j]=pack4(values[i],scale);
    }
}
}
extern "C" int h3_rms(const V2* x,const V2* w,const V2 *a,const V2* b,const void *idx,unsigned* q,float* s,
                      float* r,int m,int out,int d,int sa,int sb,int ib,int si,float eps,int algo,int ver,hipStream_t stream) {
    if (!x || !w || !a || !b || !idx || !q || !s || m<=0 || out<m || out>65535 || d<1 ||
        sa<K || sb<K || ((sa|sb)&3) || si<=0 || (ib!=4 && ib!=8))return hipErrorInvalidValue;
#define GO(I) case I:rms<I><<<out,256,0,stream>>>(x,w,a,b,idx,q,s,r,m,d,sa/4,sb/4,ib,si,eps,algo);break
    switch(ver) {
       GO(0);GO(1);GO(2);default:return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
