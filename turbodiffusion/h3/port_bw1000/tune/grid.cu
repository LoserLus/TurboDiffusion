// Additional dense launch configurations for Humming W8A8 N32 (gfx936).
// Appended to the first part of Humming's Apache-2.0 w8a8_n32.cu.
template<int MODE, int H, uint32_t FLAGS, int N=0, int K=0>
__global__ __launch_bounds__(MODE==2?256:512, MODE==2?4:2)
void turbo_tile(const uint8_t* a,const N32Word* b,const float* sa,const float* sb,
                hip_bfloat16* out,int m,int n,int k,int mapping) {
  extern __shared__ uint8_t lds[];
  if constexpr(N) n=N;
  if constexpr(K) k=K;
  constexpr int BM=MODE==1?256:128;
  constexpr int BN=MODE==0 || MODE==3?512:256;
  const int mt=mapping>=0 ? blockIdx.z*gridDim.x+blockIdx.x : blockIdx.y;
  const int nt=mapping>=0 ? blockIdx.y : blockIdx.z*gridDim.x+blockIdx.x;
  if(mt*BM>=m || nt*BN>=n) return;
  const int start=mt*BM,live=min(m-start,BM);
  if constexpr (MODE==0) {
    const int bid=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    const bool later=mapping==2 ? ((bid/80)&1)!=0 : bid>=(gridDim.x*gridDim.y*gridDim.z+1)/2;
    compute_w8a8_nw8_bk128<0,hip_bfloat16,FLAGS,true,H>(
        a,b,sa,sb,out,0,start,live,nt,n,k,lds,later);
  } else if constexpr (MODE==1) {
    compute_bm256_2x4_w8<0,hip_bfloat16,FLAGS,true>(a,b,sa,sb,out,0,start,live,nt,n,k,lds);
  } else {
    compute_w8a8_tile<0,hip_bfloat16,MODE==2?4:8,8,2,FLAGS,true>(a,b,sa,sb,out,0,start,live,nt,n,k,lds);
  }
}

extern "C" int turbo_launch(const uint8_t* a,const N32Word* b,const float* sa,const float* sb,
                            hip_bfloat16* out,int m,int n,int k,int mode,int group,
                            int hand,int stream_b,int alternate,int restrict_lds,hipStream_t stream) {
  if (!a || !b || !sa || !sb || !out || m<1 || n<256 || n%256 || k<1024 || k%256 ||
       group==0 || group>256 || group< -256 || mode<0 || mode>3 || (mode==3 && n%512))
    return hipErrorInvalidValue;
  int bm=mode==1?256:128, bn=(mode==0||mode==3)?512:256;
  int mb=(m+bm-1)/bm, nb=(n+bn-1)/bn;
  int x=abs(group), y=group>0?nb:mb, z=((group>0?mb:nb)+x-1)/x;
  dim3 grid(x,y,z);
  int dyn=restrict_lds?49152:(mode<2?32768:16384);
  int mapping=group<0?-1:(alternate?2:1);
#define RUN(M,H,F,N,K) turbo_tile<M,H,F,N,K><<<grid,M==2?256:512,dyn,stream>>>(a,b,sa,sb,out,m,n,k,mapping)
#define CASE(M,H) case M*100+H: if (stream_b) { RUN(M,H,0x00800000u,0,0); } else { RUN(M,H,0,0,0); } break
  switch(mode*100+hand) {
    CASE(0,0); CASE(0,1); CASE(0,3); CASE(0,5); CASE(0,7); CASE(0,9);
    CASE(1,0); CASE(2,0); CASE(3,0);
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
}
} // namespace humming::hip
