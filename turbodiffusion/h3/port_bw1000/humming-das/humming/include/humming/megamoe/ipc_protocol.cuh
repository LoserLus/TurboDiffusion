// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Humming Native MegaMoE v3 — Generic Symmetric HIP IPC Protocol (v2).
// - Supports single-node XGMI EP in {2, 4, 8}
// - Runtime byte-offset IpcLayout (64B aligned, 64-bit checked arithmetic)
// - 192B 3-cache-line header (Phase-0 flags, Phase-1 flags, local epoch)
// - Shared Arena slot_stride support (safe multi-shape Main/MTP coexistence)
// - Compact 4B RowMeta32, 8B JobHeader, 8B WeightedRef, 8B TileDesc

#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace humming::megamoe {

constexpr uint32_t kProtocolVersion = 2u;
constexpr int kMaxRanks = 8;
constexpr int kMaxExperts = 1024;
constexpr int kMaxLocalExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kMaxCapacity = 8192;
constexpr int kInt8Block = 256;
constexpr uint16_t kInvalidExpert = 0xffffu;

// 192-byte IPC header:
//   [0x000..0x03f] uint32_t phase0_flags[8]  (indices 0..7)
//   [0x040..0x07f] uint32_t phase1_flags[8]  (indices 16..23)
//   [0x080..0x0bf] uint32_t local_epoch      (index 32, strictly isolated from peer writes)
//                  uint32_t retire_counters  (indices 36..38, zero-init local CTA retire counters)
constexpr int64_t kIpcHeaderBytes = 192;
constexpr int kPhase0FlagBase = 0;
constexpr int kPhase1FlagBase = 16;
constexpr int kEpochWordIdx = 32;
constexpr int kRetireStageWordIdx = 36;
constexpr int kRetireW2WordIdx = 37;
constexpr int kRetireCombWordIdx = 38;

// Shape family enum for compile-time hot-path specialization
constexpr int kShape4096_2048 = 0;  // Spark-X3, DeepSeek-V4-Flash
constexpr int kShape5120_2304 = 1;  // DeepSeek-V4.1-Flash (Main + DSpark)
constexpr int kShapeGeneric   = 2;  // Arbitrary H % 512 == 0, I % 256 == 0

__host__ __device__ __forceinline__ int select_shape_tag(int hidden, int inter) {
  if (hidden == 4096 && inter == 2048) return kShape4096_2048;
  if (hidden == 5120 && inter == 2304) return kShape5120_2304;
  return kShapeGeneric;
}

__host__ __device__ __forceinline__ int64_t align64(int64_t x) {
  return (x + 63) & ~int64_t(63);
}

__host__ __device__ __forceinline__ int calc_expert_bits(int local_experts) {
  int bits = 1;
  while ((1 << bits) < local_experts) ++bits;
  return bits;
}

constexpr int kMaxHidden = 65536;   // Ensures K*127*128 <= 1.06e9 < INT32_MAX (no INT32 dot overflow)
constexpr int kMaxInter = 65536;
constexpr int64_t kMaxSlotStride = (INT64_MAX - kIpcHeaderBytes) / 2;

__host__ __device__ __forceinline__ bool hm_validate_gemm_dims(
    int local_experts, int hidden, int inter) {
  if (local_experts < 1 || local_experts > kMaxLocalExperts) return false;
  if (hidden < 512 || hidden > kMaxHidden || (hidden % 512) != 0) return false;
  if (inter < 256 || inter > kMaxInter || (inter % 256) != 0) return false;
  // Per-expert W13 byte size is (2 * inter) * (hidden / 2) = inter * hidden; must fit 32-bit buffer rsrc.
  if (int64_t(inter) * int64_t(hidden) > INT32_MAX) return false;
  return true;
}

__host__ __device__ __forceinline__ bool hm_validate_spec(
    int ep_size, int num_experts, int topk, int hidden, int inter, int capacity) {
  if (ep_size != 2 && ep_size != 4 && ep_size != 8) return false;
  if (num_experts < ep_size || num_experts > kMaxExperts || (num_experts % ep_size) != 0) {
    return false;
  }
  const int local_e = num_experts / ep_size;
  if (!hm_validate_gemm_dims(local_e, hidden, inter)) return false;
  if (topk < 1 || topk > kMaxTopK) return false;
  if (capacity < 1 || capacity > kMaxCapacity) return false;
  return true;
}

__host__ __device__ __forceinline__ bool hm_validate_slot_stride(
    int64_t own_slot_bytes, int64_t arena_slot_stride) {
  if (own_slot_bytes <= 0 || own_slot_bytes > kMaxSlotStride) return false;
  if (arena_slot_stride < 0 || arena_slot_stride > kMaxSlotStride) return false;
  if (arena_slot_stride > 0 &&
      (arena_slot_stride < own_slot_bytes || (arena_slot_stride & 63) != 0)) {
    return false;
  }
  return true;
}

// Compact 4-byte decode row metadata:
//   [19:16] topk_slot   (0..15)
//   [15:13] origin_rank (0..7)
//   [12:0]  token_idx   (0..8191)
struct RowMeta32 {
  uint32_t packed;

  __host__ __device__ __forceinline__ static RowMeta32 make(int origin, int token, int slot) {
    return {(uint32_t(slot & 0xf) << 16) | (uint32_t(origin & 0x7) << 13) |
            uint32_t(token & 0x1fff)};
  }
  __host__ __device__ __forceinline__ int origin() const { return int((packed >> 13) & 0x7u); }
  __host__ __device__ __forceinline__ int token() const { return int(packed & 0x1fffu); }
  __host__ __device__ __forceinline__ int slot() const { return int((packed >> 16) & 0xfu); }
};
static_assert(sizeof(RowMeta32) == 4, "RowMeta32 must be 4 bytes");

// Compact 8-byte unique-token job header (shared by P and D).
// Supports TopK up to 16 via flat row_refs / weighted_refs arrays.
struct alignas(8) JobHeader {
  uint16_t origin_token;  // [15:13]=origin_rank (0..7), [12:0]=token_idx (0..8191)
  uint16_t nrows;         // 1..16
  uint32_t row_begin;     // start offset into flat row_refs[] / weighted_refs[]

  __host__ __device__ __forceinline__ static JobHeader make(
      int origin, int token, int nrows_, uint32_t begin) {
    return {
        static_cast<uint16_t>((uint32_t(origin & 0x7) << 13) | uint32_t(token & 0x1fff)),
        static_cast<uint16_t>(nrows_),
        begin};
  }
  __host__ __device__ __forceinline__ int origin() const { return int(origin_token >> 13); }
  __host__ __device__ __forceinline__ int token() const { return int(origin_token & 0x1fffu); }
};
static_assert(sizeof(JobHeader) == 8, "JobHeader must be 8 bytes");

// Compact 8-byte P-side weighted CSR row reference.
struct alignas(8) WeightedRef {
  uint32_t row;
  float weight;
};
static_assert(sizeof(WeightedRef) == 8, "WeightedRef must be 8 bytes");

// Decode adaptive TileDesc modes encoded in m_valid[15:14] (0 preserves raw m_valid for P-side).
constexpr uint16_t kTileModeBM32 = 0u;
constexpr uint16_t kTileModeBM64Half0 = 1u;
constexpr uint16_t kTileModeBM64Half1 = 2u;
constexpr uint16_t kTileModeBM16 = 3u;

// Precomputed 8-byte GEMM tile descriptor (eliminates per-CTA expert scan, supports any L <= 512).
struct alignas(8) TileDesc {
  uint16_t expert;     // local expert index (0..511)
  uint16_t m_valid;    // [13:0] live rows in this tile (1..128); [15:14] adaptive decode tile mode
  uint32_t row_start;  // CSR start row

  __host__ __device__ __forceinline__ static TileDesc make(
      int expert_, int rows_, uint32_t row_start_, uint16_t mode_ = 0u) {
    return {
        static_cast<uint16_t>(expert_),
        static_cast<uint16_t>((uint16_t(rows_) & 0x3fffu) | ((mode_ & 0x3u) << 14)),
        row_start_};
  }
  __host__ __device__ __forceinline__ int rows() const { return int(m_valid & 0x3fffu); }
  __host__ __device__ __forceinline__ int mode() const { return int((m_valid >> 14) & 0x3u); }
};
static_assert(sizeof(TileDesc) == 8, "TileDesc must be 8 bytes");

// Runtime symmetric IPC layout descriptor (passed by value to stage/gather/push/combine kernels).
struct IpcLayout {
  int ep_size;
  int num_experts;
  int local_experts;
  int topk;
  int hidden;
  int inter;
  int capacity;
  int h_blocks;          // hidden / 256
  int64_t own_slot_bytes;
  int64_t slot_stride;   // >= own_slot_bytes; shared across multi-shape Arena!
  int64_t off_n_valid;
  int64_t off_ids;       // uint16_t[cap * topk]
  int64_t off_weights;   // P: float[cap * topk]; D: 0 (no remote weights!)
  int64_t off_scales;    // float[cap]
  int64_t off_payload;   // int8_t[cap * hidden]
  int64_t off_combine;   // P: int8_t[ep_size * cap * hidden]; D: uint16_t[cap * topk * hidden]
  int64_t off_combine_scale;  // P: float[ep_size * cap * h_blocks]; D: 0

  __host__ __device__ __forceinline__ static IpcLayout make_prefill(
      int ep_size, int num_experts, int topk, int hidden, int inter, int cap,
      int64_t arena_slot_stride = 0) {
    IpcLayout L{};
    L.ep_size = ep_size;
    L.num_experts = num_experts;
    L.local_experts = num_experts / ep_size;
    L.topk = topk;
    L.hidden = hidden;
    L.inter = inter;
    L.capacity = cap;
    L.h_blocks = hidden / kInt8Block;
    int64_t cur = 0;
    L.off_n_valid = cur;       cur = align64(cur + 64);
    L.off_ids = cur;           cur = align64(cur + int64_t(cap) * topk * int64_t(sizeof(uint16_t)));
    L.off_weights = cur;       cur = align64(cur + int64_t(cap) * topk * int64_t(sizeof(float)));
    L.off_scales = cur;        cur = align64(cur + int64_t(cap) * int64_t(sizeof(float)));
    L.off_payload = cur;       cur = align64(cur + int64_t(cap) * hidden);
    L.off_combine = cur;       cur = align64(cur + int64_t(ep_size) * cap * hidden);
    L.off_combine_scale = cur; cur = align64(cur + int64_t(ep_size) * cap * L.h_blocks * int64_t(sizeof(float)));
    L.own_slot_bytes = cur;
    L.slot_stride = (arena_slot_stride > 0) ? arena_slot_stride : cur;
    return L;
  }

  __host__ __device__ __forceinline__ static IpcLayout make_decode(
      int ep_size, int num_experts, int topk, int hidden, int inter, int cap,
      int64_t arena_slot_stride = 0) {
    IpcLayout L{};
    L.ep_size = ep_size;
    L.num_experts = num_experts;
    L.local_experts = num_experts / ep_size;
    L.topk = topk;
    L.hidden = hidden;
    L.inter = inter;
    L.capacity = cap;
    L.h_blocks = hidden / kInt8Block;
    int64_t cur = 0;
    L.off_n_valid = cur;       cur = align64(cur + 64);
    L.off_ids = cur;           cur = align64(cur + int64_t(cap) * topk * int64_t(sizeof(uint16_t)));
    L.off_weights = 0;         // D-side keeps topk_weights strictly local!
    L.off_scales = cur;        cur = align64(cur + int64_t(cap) * int64_t(sizeof(float)));
    L.off_payload = cur;       cur = align64(cur + int64_t(cap) * hidden);
    L.off_combine = cur;       cur = align64(cur + int64_t(cap) * topk * hidden * int64_t(sizeof(uint16_t)));
    L.off_combine_scale = 0;
    L.own_slot_bytes = cur;
    L.slot_stride = (arena_slot_stride > 0) ? arena_slot_stride : cur;
    return L;
  }

  __host__ __device__ __forceinline__ int64_t total_bytes() const {
    return kIpcHeaderBytes + 2 * slot_stride;
  }

  __device__ __forceinline__ uint8_t* slot_ptr(uint8_t* base, uint32_t slot_idx) const {
    return base + kIpcHeaderBytes + int64_t(slot_idx) * slot_stride;
  }
  __device__ __forceinline__ const uint8_t* slot_ptr(const uint8_t* base, uint32_t slot_idx) const {
    return base + kIpcHeaderBytes + int64_t(slot_idx) * slot_stride;
  }
};

// Exact BF16 rounding helpers matching LightOp / Humming bit-for-bit.
__device__ __forceinline__ uint16_t hm_f32_to_bf16_bits(float v) {
  uint32_t bits = __float_as_uint(v);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t{0x7fc0u};
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float hm_bf16_bits_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void hm_invalidate_l1_vol() {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx942__) || defined(__gfx90a__)
  asm volatile("buffer_wbinvl1_vol" ::: "memory");
#endif
}

// Unified single-wave system-scope symmetric IPC barrier for EP in {2, 4, 8}.
template <int Phase>
__global__ __launch_bounds__(64) void hm_ipc_v2_barrier_kernel(
    const int64_t* __restrict__ peer_bases,
    uint32_t* __restrict__ local_base,
    int rank,
    int ep_size) {
  const int tid = int(threadIdx.x);
  constexpr int kFlagBase = (Phase == 0) ? kPhase0FlagBase : kPhase1FlagBase;
  const uint32_t epoch = local_base[kEpochWordIdx];
  const uint32_t sig = epoch + 1u;

  if (tid < ep_size) {
    auto* peer_flags = reinterpret_cast<uint32_t*>(peer_bases[tid]);
    __hip_atomic_store(
        &peer_flags[kFlagBase + rank], sig, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    uint32_t observed;
    do {
      observed = __hip_atomic_load(
          &local_base[kFlagBase + tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    } while (static_cast<int32_t>(observed - sig) < 0);
  }
  __syncthreads();
  if constexpr (Phase == 1) {
    if (tid == 0) {
      local_base[kEpochWordIdx] = sig;
    }
  }
  hm_invalidate_l1_vol();
}

// Non-blocking Phase-0 arrival signal (enables split-phase overlap with shared_experts).
__global__ __launch_bounds__(64) void hm_ipc_v2_signal_phase0_kernel(
    const int64_t* __restrict__ peer_bases,
    const uint32_t* __restrict__ local_base,
    int rank,
    int ep_size) {
  const int tid = int(threadIdx.x);
  if (tid < ep_size) {
    const uint32_t sig = local_base[kEpochWordIdx] + 1u;
    auto* peer_flags = reinterpret_cast<uint32_t*>(peer_bases[tid]);
    __hip_atomic_store(
        &peer_flags[kPhase0FlagBase + rank], sig, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// Standalone Phase-0 wait (used by P-side split-phase before multi-CTA route scan).
__global__ __launch_bounds__(64) void hm_ipc_v2_wait_phase0_kernel(
    const uint32_t* __restrict__ local_base,
    int ep_size) {
  const int tid = int(threadIdx.x);
  if (tid < ep_size) {
    const uint32_t sig = local_base[kEpochWordIdx] + 1u;
    uint32_t observed;
    do {
      observed = __hip_atomic_load(
          &local_base[kPhase0FlagBase + tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    } while (static_cast<int32_t>(observed - sig) < 0);
  }
  __syncthreads();
  hm_invalidate_l1_vol();
}

}  // namespace humming::megamoe
