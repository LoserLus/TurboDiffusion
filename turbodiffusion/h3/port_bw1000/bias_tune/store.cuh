// TurboH3 VAE: BF16(BF16(acc * (sa * sb)) + bias), preserving the standalone
// BF16 GEMM rounding, even at ties or when adding a near-cancelling bias.
__device__ __forceinline__ float vae_rne_bf16(float v) {
  uint32_t bits = __builtin_bit_cast(uint32_t, v);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return __builtin_bit_cast(float, bits & 0xffff0000u);
}

template <typename Acc>
__device__ __forceinline__ void vae_bias_store(
    Acc (&acc)[8][4], const float* sa, const float* sb, const hip_bfloat16* bias,
    hip_bfloat16* out, int start, int live, int base, int n, int row, int cg) {
  // n is an exact multiple of BN. Hardware bounds-check only the trailing rows.
  const N32Word cr = w8_rsrc_c(out + int64_t(start) * n, uint32_t(live * n * 2));
  W8F32x2 scales[2][4];
  N32Word offsets[2];
#pragma unroll
  for (int panel = 0; panel < 2; ++panel) {
    const int c = base + panel*32 + cg*8;
    __builtin_memcpy(scales[panel], sb + c, 32);
    __builtin_memcpy(&offsets[panel], bias + c, 16);
  }
  float sx[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    sx[i] = sa[start + min(i * 16 + row, live - 1)];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const W8F32x2 ax = {sx[i], sx[i]};
#pragma unroll
    for (int panel = 0; panel < 2; ++panel) {
      N32Word result;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const W8F32x2 v = {float(acc[i][panel*2][j]), float(acc[i][panel*2+1][j])};
        const W8F32x2 p = w8_pk_mul_f32(v, w8_pk_mul_f32(ax, scales[panel][j]));
        const uint32_t bv = offsets[panel][j];
        const float lo = __builtin_bit_cast(float, bv << 16);
        const float hi = __builtin_bit_cast(float, bv & 0xffff0000u);
        result[j] = pack_out_pair_w8<hip_bfloat16>(vae_rne_bf16(p[0]) + lo,
                                                   vae_rne_bf16(p[1]) + hi);
      }
      const uint32_t offset = ((i*16 + row)*n + base + panel*32 + cg*8) * 2u;
      asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                   : : "v"(result), "v"(offset), "s"(cr) : "memory");
    }
  }
}
