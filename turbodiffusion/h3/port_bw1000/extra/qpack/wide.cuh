// Additional candidates use 4 to 16 lanes per RMS group. Each lane processes
// P strips of W consecutive four-BF16 vectors, preserving the original order
// (((x0*x0+x1*x1)+x2*x2)+x3*x3), xor-16, xor-8, xor-4, xor-2, xor-1.
using V4 = unsigned __attribute__((ext_vector_type(4)));
template<int W> struct Word;
template<> struct Word<1>{using type=V2;};
template<> struct Word<2>{using type=V4;};

template<int P,int W,int Threads>
__global__ __launch_bounds__(Threads)
void wide_packet(const BF* __restrict__ q,const BF* __restrict__ k,const BF* __restrict__ v,
                 const BF* __restrict__ cos,const BF* __restrict__ sin,
                 const BF* __restrict__ wq,const BF* __restrict__ wk,unsigned* __restrict__ out,
                 int t,int xs,int cs,int ss,float eq,float ek){
    constexpr int L=32/(P*W),R=Threads/L,D=4*W,B=L*D,C=P>=4?P*3/4:P;
    using WordT=typename Word<W>::type;
    const int lane=threadIdx.x%L;
    const int index=blockIdx.x*R+threadIdx.x/L;
    if(index>=t*7)return;
    const int token=index/7,peer=blockIdx.z,kind=blockIdx.y;
    const int head=peer*7+index%7;
    const BF *inp=kind==0?q:kind==1?k:v;
    WordT bf[P];
#pragma unroll
    for(int g=0;g<P;g++)
        bf[g]=*reinterpret_cast<const WordT*>(inp+token*xs+head*128+lane*D+g*B);
    float f[P][D];
#pragma unroll
    for(int g=0;g<P;g++){
#pragma unroll
        for(int j=0;j<D/2;j++){
            f[g][2*j]=__uint_as_float(bf[g][j]<<16);
            f[g][2*j+1]=__uint_as_float(bf[g][j]&0xffff0000u);
        }
    }
    if(kind!=2){
        WordT wf[P],cf[C],sf[C];
#pragma unroll
        for(int g=0;g<P;g++)
            wf[g]=*reinterpret_cast<const WordT*>((kind==0?wq:wk)+lane*D+g*B);
#pragma unroll
        for(int g=0;g<C;g++){
            const int col=lane*D+g*B;
            const int pos=P>=4?col:(col<96?col:col-96);
            cf[g]=*reinterpret_cast<const WordT*>(cos+token*cs+pos);
            sf[g]=*reinterpret_cast<const WordT*>(sin+token*ss+pos);
        }
        float sum[P][W];
#pragma unroll
        for(int g=0;g<P;g++){
#pragma unroll
            for(int h=0;h<W;h++){
                float *x=&f[g][h*4];
                sum[g][h]=((x[0]*x[0]+x[1]*x[1])+x[2]*x[2])+x[3]*x[3];
            }
        }
#pragma unroll
        for(int d=P/2;d>0;d>>=1){
#pragma unroll
            for(int g=0;g<d;g++){
#pragma unroll
                for(int h=0;h<W;h++)sum[g][h]+=sum[g+d][h];
            }
        }
#pragma unroll
        for(int i=L/2;i>0;i>>=1){
#pragma unroll
            for(int h=0;h<W;h++)sum[0][h]+=__shfl_xor(sum[0][h],i,L);
        }
        float total=sum[0][0];
        if constexpr(W==2)total+=sum[0][1];
        const float mean=total*(1.f/128.f)+(kind==0?eq:ek);
        float inv;
#if __has_builtin(__builtin_amdgcn_rsqf)
        inv=__builtin_amdgcn_rsqf(mean);
#else
        asm("v_rsq_f32 %0, %1" : "=v"(inv) : "v"(mean));
#endif
#pragma unroll
        for(int g=0;g<P;g++){
#pragma unroll
            for(int j=0;j<D;j++){
                const float w=__uint_as_float((j%2)?(wf[g][j/2]&0xffff0000u):wf[g][j/2]<<16);
                f[g][j]=rn((f[g][j]*inv)*w);
            }
        }
        // Process one channel from all strips together. For P=8 the rotated
        // channel is on the same lane. Otherwise permute the reduced BF16 values.
#pragma unroll
        for(int j=0;j<D;j++){
            float r[C];
            if constexpr(P==8){
#pragma unroll
                for(int g=0;g<C;g++)r[g]=f[(g+3)%6][j];
            }else if constexpr(P==4){
                const float a=__shfl_xor(f[0][j],L/2,L);
                const float b=__shfl_xor(f[1][j],L/2,L);
                const float u=__shfl_xor(f[2][j],L/2,L);
                r[0]=lane<L/2?b:u;
                r[1]=lane<L/2?u:a;
                r[2]=lane<L/2?a:b;
            }else if constexpr(P==2){
                const int target=lane<3*L/4?(lane+3*L/4)%L:lane-3*L/4;
                const float a=__shfl(f[0][j],target,L);
                const float b=__shfl(f[1][j],target,L);
                r[0]=(lane<L/4||lane>=3*L/4)?a:b;
                r[1]=__shfl(f[0][j],(lane+L/4)%L,L);
            }else{
                r[0]=__shfl(f[0][j],lane<3*L/8?lane+3*L/8:lane-3*L/8,L);
            }
#pragma unroll
            for(int g=0;g<C;g++){
                const int start=lane*D+g*B;
                const float c=__uint_as_float((j%2)?(cf[g][j/2]&0xffff0000u):cf[g][j/2]<<16);
                const float s=__uint_as_float((j%2)?(sf[g][j/2]&0xffff0000u):sf[g][j/2]<<16);
                const float left=rn(f[g][j]*c);
                const float right=rn((start<48?-r[g]:r[g])*s);
                f[g][j]=start<96?rn(left+right):f[g][j];
            }
        }
    }
    float peak=0.f;
#pragma unroll
    for(int g=0;g<P;g++){
#pragma unroll
        for(int j=0;j<D;j++)peak=fmaxf(peak,fabsf(f[g][j]));
    }
#pragma unroll
    for(int i=L/2;i>0;i>>=1)peak=fmaxf(peak,__shfl_xor(peak,i,L));
    const float scale=peak>0.f?__fdiv_rn(1.f,peak)*127.f:0.f;
    const int row=kind*(t*7)+index;
    unsigned *dst=out+peer*t*(21*33);
#pragma unroll
    for(int g=0;g<P;g++){
        unsigned *p=dst+row*32+(g*L+lane)*W;
        if constexpr(W==1)*p=quant(f[g],scale);
        else *reinterpret_cast<V2*>(p)=V2{quant(f[g],scale),quant(f[g]+4,scale)};
    }
    if(!lane)dst[t*(21*32)+row]=__float_as_uint(peak*(1.f/127.f));
}
