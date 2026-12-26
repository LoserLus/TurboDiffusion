// IDs retain Humming's inner-loop flags. Tune the grid stripe width separately.
template<int SID>
__global__ __launch_bounds__(SID<30 ? 256 : 512, SID==10 ? 4 : 2)
void vae_bias_kernel(const uint8_t* a, const N32Word* b, const float* sa,
                     const float* sb, const hip_bfloat16* bias, hip_bfloat16* out,
                     int m, int n, int k) {
  extern __shared__ uint8_t lds[];
  const int idx = int(blockIdx.z * gridDim.x + blockIdx.x);
  const int mt = SID==35 ? idx : int(blockIdx.y);
  const int nt = SID==35 ? int(blockIdx.y) : idx;
  constexpr int BN = SID<30 ? 256 : 512;
  if (mt*128 >= m || nt*BN >= n) return;
  const int start = mt*128, live = min(128,m-start);
  if constexpr (SID==10 || SID==24) {
    compute_w8a8_tile<0,hip_bfloat16,4,8,2,SID==24 ? 0x00800000u : 0u,true>(
       a,b,sa,sb,out,0,start,live,nt,n,k,lds,bias);
  } else {
    const int bid = int((blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x);
    const bool later = bid >= int((gridDim.x*gridDim.y*gridDim.z + 1)/2);
    compute_w8a8_nw8_bk128<0,hip_bfloat16,0u,true,SID==35 ? 5 : 0>(
       a,b,sa,sb,out,0,start,live,nt,n,k,lds,bias,later);
  }
}

extern "C" int humming_h3_vae_bias(const uint8_t* a, const N32Word* b, const float* sa,
    const float* sb, const hip_bfloat16* bias, hip_bfloat16* out,
    int m,int n,int k,int sid,int group,hipStream_t stream) {
  if (!a || !b || !sa || !sb || !bias || !out ||
      (m!=2805 && m!=5610) || !((n==2048 && (k==2048 || k==8192)) || (n==6144 && k==2048)) ||
      group<1 || group>64) return hipErrorInvalidValue;
  const int mb=(m+127)/128, nb=n/(sid<30?256:512);
  const dim3 grid(group, sid==35?nb:mb, ((sid==35?mb:nb)+group-1)/group);
#define VAE_RUN(S) case S: vae_bias_kernel<S><<<grid,S<30?256:512,S<30?16384:32768,stream>>>(a,b,sa,sb,bias,out,m,n,k); break
  switch (sid) {
    VAE_RUN(10); VAE_RUN(24); VAE_RUN(34); VAE_RUN(35);
    default: return hipErrorInvalidValue;
  }
#undef VAE_RUN
  return hipGetLastError();
}
} // namespace humming::hip
