// SP8 H3 projection to RCCL packet. Each wave64 processes two independent
// 128-element rows. Preserve all intermediate BF16 round-to-nearest boundaries.
#include <hip/hip_runtime.h>
#include <cstdint>
namespace {
using V2 = unsigned __attribute__((ext_vector_type(2)));
using BF = unsigned short;

__device__ __forceinline__ float rn(float x){
    const unsigned u=__float_as_uint(x);
    return __uint_as_float((u+0x7fff+((u>>16)&1u))&0xffff0000u);
}
__device__ __forceinline__ void unpack(V2 in,float* f) {
#pragma unroll
    for(int i=0;i<2;i++){
        f[2*i]=__uint_as_float(in[i]<<16);
        f[2*i+1]=__uint_as_float(in[i]&0xffff0000u);
    }
}
__device__ __forceinline__ unsigned quant(const float *f,float inv){
    // Add 1.5 x 2^23 to round each signed value to nearest-even, then
    // interleave the low bytes. The maxima-bound input is within [-127,127].
    const unsigned p=__float_as_uint(f[0]*inv+0x1.8p23f);
    const unsigned q=__float_as_uint(f[1]*inv+0x1.8p23f);
    const unsigned r=__float_as_uint(f[2]*inv+0x1.8p23f);
    const unsigned s=__float_as_uint(f[3]*inv+0x1.8p23f);
    const unsigned pq=__builtin_amdgcn_perm(q,p,0x04000400u);
    const unsigned rs=__builtin_amdgcn_perm(s,r,0x04000400u);
    return __builtin_amdgcn_perm(rs,pq,0x05040100u);
}
template<int Threads,int Order>
__global__ __launch_bounds__(Threads)
void packet(const BF* __restrict__ q,const BF* __restrict__ k,const BF* __restrict__ v,
            const BF* __restrict__ cos,const BF* __restrict__ sin,
            const BF* __restrict__ wq,const BF* __restrict__ wk,unsigned* __restrict__ out,
            int t,int xs,int cs,int ss,float eq,float ek,int math) {
    constexpr int R=Threads/32;
    const int lane=threadIdx.x&31;
    const int index=blockIdx.x*R+(threadIdx.x>>5);
    int token,head,peer,slot;
    if constexpr(Order==1){
        if(index>=t*7)return;
        token=index/7;
        peer=blockIdx.z;
        head=peer*7+index%7;
        slot=index;
    }else{
        if(index>=t*56)return;
        token=index/56;
        head=index%56;
        peer=head/7;
        slot=token*7+head%7;
    }
    const int kind=blockIdx.y;
    const int offset=token*xs+head*128+lane*4;
    const BF *inp=kind==0?q:kind==1?k:v;
    const V2 bf=*reinterpret_cast<const V2*>(inp+offset);
    float f[4];unpack(bf,f);
    if(kind!=2){
        const V2 wf=*reinterpret_cast<const V2*>((kind==0?wq:wk)+4*lane);
        // Lanes 24:32 correspond to the non-rotary tail. Avoid reading outside the table.
        const int r=lane<24?lane:lane-24;
        const V2 cf=*reinterpret_cast<const V2*>(cos+token*cs+r*4);
        const V2 sf=*reinterpret_cast<const V2*>(sin+token*ss+r*4);
        float w[4],c[4],s[4];unpack(wf,w);unpack(cf,c);unpack(sf,s);
        float sum=((f[0]*f[0]+f[1]*f[1])+f[2]*f[2])+f[3]*f[3];
#pragma unroll
        for(int i=16;i>0;i>>=1) sum+=__shfl_xor(sum,i,32);
        const float mean=sum*(1.f/128.f)+(kind==0?eq:ek);
        float inv;
#if __has_builtin(__builtin_amdgcn_rsqf)
        inv=__builtin_amdgcn_rsqf(mean);
#else
        asm("v_rsq_f32 %0, %1" : "=v"(inv) : "v"(mean));
#endif
        if(math&2)inv=rsqrtf(mean);
#pragma unroll
        for(int i=0;i<4;i++) f[i]=rn((f[i]*inv)*w[i]);
        // RoPE pairs are 48 channels apart. Use the normalized values already in VGPRs.
        const int partner=lane<12?lane+12:lane-12;
        float rot[4];
        if constexpr(Order==2){
#pragma unroll
            for(int i=0;i<4;i++)rot[i]=__shfl(f[i],partner,32);
        }else{
            V2 pair;
#pragma unroll
            for(int i=0;i<2;i++){
                const unsigned x=(__float_as_uint(f[2*i])>>16)|__float_as_uint(f[2*i+1]);
                pair[i]=__shfl(x,partner,32);
            }
            unpack(pair,rot);
        }
#pragma unroll
        for(int i=0;i<4;i++){
            const float left=rn(f[i]*c[i]);
            const float right=rn((lane<12?-rot[i]:rot[i])*s[i]);
            f[i]=lane<24?rn(left+right):f[i];
        }
    }
    float peak=fmaxf(fmaxf(fabsf(f[0]),fabsf(f[1])),fmaxf(fabsf(f[2]),fabsf(f[3])));
#pragma unroll
    for(int i=16;i>0;i>>=1) peak=fmaxf(peak,__shfl_xor(peak,i,32));
    const float rec=(math&1)?__builtin_amdgcn_rcpf(peak):__fdiv_rn(1.f,peak);
    const float scale=peak>0.f?rec*127.f:0.f;
    const int row=kind*(t*7)+slot;
    unsigned *dst=out+peer*t*(21*33);
    dst[row*32+lane]=quant(f,scale);
    if(!lane)dst[t*(21*32)+row]=__float_as_uint(peak*(1.f/127.f));
}
#include "wide.cuh"
}
extern "C" int h3_qpack(const BF* q,const BF* k,const BF* v,const BF* c,const BF* s,
                        const BF* wq,const BF* wk,unsigned* out,int t,int xs,int cs,int ss,
                        float eq,float ek,int version,hipStream_t stream) {
    if(!q||!k||!v||!c||!s||!wq||!wk||!out||t<1||t>32768||xs<7168||cs<96||ss<96||
       ((xs|cs|ss)&3)||version<0||version>=82)return hipErrorInvalidValue;
    if(version>=64){
#define WIDE(I,A,B,T) case I: { constexpr int R=T*A*B/32;const dim3 grid((t*7+R-1)/R,3,8); wide_packet<A,B,T><<<grid,T,0,stream>>>(q,k,v,c,s,wq,wk,out,t,xs,cs,ss,eq,ek);break;}
        switch(version){
            WIDE(64,1,2,128) WIDE(65,1,2,256) WIDE(66,1,2,512)
            WIDE(67,2,1,128) WIDE(68,2,1,256) WIDE(69,2,1,512)
            WIDE(70,2,2,128) WIDE(71,2,2,256) WIDE(72,2,2,512)
            WIDE(73,4,1,128) WIDE(74,4,1,256) WIDE(75,4,1,512)
            WIDE(76,4,2,128) WIDE(77,4,2,256) WIDE(78,4,2,512)
            WIDE(79,8,1,128) WIDE(80,8,1,256) WIDE(81,8,1,512)
            default:return hipErrorInvalidValue;
        }
#undef WIDE
        return hipGetLastError();
    }
    const int math=version>>4;
#define GO(I,T,O) case I: {constexpr int R=T/32;const dim3 grid((t*(O==1?7:56)+R-1)/R,3,O==1?8:1); \
    packet<T,O><<<grid,T,0,stream>>>(q,k,v,c,s,wq,wk,out,t,xs,cs,ss,eq,ek,math);break;}
    switch(version&15){
        GO(0,128,0) GO(1,256,0) GO(2,320,0) GO(3,512,0)
        GO(4,128,1) GO(5,256,1) GO(6,320,1) GO(7,512,1)
        GO(8,128,2) GO(9,256,2) GO(10,320,2) GO(11,512,2)
        default:return hipErrorInvalidValue;
    }
#undef GO
    return hipGetLastError();
}
