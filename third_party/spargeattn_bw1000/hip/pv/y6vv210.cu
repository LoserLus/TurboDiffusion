// BW1000 sparse attention with INT8 or INT4 QK and BF16 PV (gfx936).
// Compile with the earlier BF16 .cu in the same directory. Reuse its
// stream ABI, BF16 matrix instruction, softmax primitives, and V layout.
#include "bw_sparse_hip.cu"

namespace {
using IntReg4 = int __attribute__((vector_size(16)));

constexpr int kThreads = 256;
constexpr int kQueryRows = 128;
constexpr int kKeyFragments = kKeys / kMatrix;

enum LdsLayout {
    kLegacyLayout = 0,
    kRotateKey = 1,
    kRotateValue = 2,
    kHalfRowRotation = 4,
    kVectorKeyWrites = 8,
    kFragmentMajorKey = 16,
};

enum PrefetchPolicy {
    kNoPrefetch,
    kRegisterPrefetch,
    kDoubleLds,
    kKeyPrefetch,
    kValuePrefetch,
};

enum DirectLoadPolicy {
    kDirectNone = 0,
    kDirectKey = 1,
    kDirectValue = 2,
    kOverlapDirectKey = 4,
    kDirectRawValue = 8,
    kReadPairRawValue = 16,
};

enum ForwardTune {
    kPackedRescale = 1,
    kPackedScore = 2,
    kNativeMaximum = 4,
    kConstantShuffle = 8,
    kGlobalKey = 16,
    kGlobalValue = 32,
    kPackedScaleLds = 64,
    kMaxTree = 128,
    kInterleaveProb = 256,
    kSkipMaxRepeat = 512,
    kFirstScaleMul = 1024,
    kUniformTail = 2048,
    kBoundedDma = 4096,
    kInt4WholeScale = 8192,
    kLongFirst = 16384,
    kPreSwizzledKey = 32768,
    kTransposeRawValue = 65536,
    kBlockKeyScale = 131072,
    kPaddedKey = 262144,
    kReadValuePairs = 524288,
    kProbabilityAddThree = 1048576,
    kIntegerLogitMax = 2097152,
    kValueRotateFour = 4194304,
    kValueRotateEight = 8388608,
    kCombinedKV = 16777216,
    kPackedLogitShift = 67108864,
    kStationarySoftmax = 134217728,
    kPackedLocalDenom = 268435456,
    kSplitLocalDenom = 536870912,
    kProbabilityHalfUp = 1073741824,
};

using FloatPair = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ FloatPair multiply_pair(FloatPair a, FloatPair b) {
    FloatPair out;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ FloatPair multiply_add_pair(FloatPair a, FloatPair b, FloatPair c) {
    FloatPair out;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ FloatPair add_pair(FloatPair a, FloatPair b) {
    FloatPair out;
    asm("v_pk_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ float max_three(float a, float b, float c) {
    float out;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ int max_three_int(int a, int b, int c) {
    int out;
    asm("v_max3_i32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

template<bool Constant>
__device__ __forceinline__ float shuffle_group_pair(float value, int lane) {
    if constexpr (Constant) {
        // Swap the two groups of 16 lanes within each half-wave.
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(value), 0x401f));
    } else {
        return shuffle(value, lane ^ 16);
    }
}

template<bool PackedScaleLds, bool FirstScaleMul, int Groups, int Queries>
__device__ __forceinline__ void add_scaled_dots(Fragment (&score)[Queries][kKeyFragments],
                                                 const IntReg4 (&dot)[Queries], int fragment, int group,
                                                 int scale_group, const float* key_scale,
                                                 const float (&query_scale)[Queries][Groups]) {
    const float* scales = key_scale + (PackedScaleLds ?
        ((fragment * Groups + scale_group) * 4 + group) * 4 :
        (fragment * kMatrix + group) * Groups + scale_group);
    #pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const FloatPair k = PackedScaleLds ? *reinterpret_cast<const FloatPair*>(scales + i) :
            FloatPair{scales[i * 4 * Groups], scales[(i + 1) * 4 * Groups]};
        #pragma unroll
        for (int r = 0; r < Queries; ++r) {
            const float q = query_scale[r][scale_group];
            const auto product = multiply_pair(k, FloatPair{q, q});
            const FloatPair converted{float(dot[r][i]), float(dot[r][i + 1])};
            const FloatPair prior{score[r][fragment][i], score[r][fragment][i + 1]};
            const auto next = FirstScaleMul && scale_group == 0 ?
                multiply_pair(converted, product) : multiply_add_pair(converted, product, prior);
            score[r][fragment][i] = next[0];
            score[r][fragment][i + 1] = next[1];
        }
    }
}

template<bool IntegerMax, bool Biased, int Queries>
__device__ __forceinline__ void save_tile_dots(Fragment (&score)[Queries][kKeyFragments],
    const IntReg4 (&dot)[Queries], int fragment, const float (&scale)[Queries],
    int (&tile_maximum)[Queries], const float (&anchor)[Queries]) {
    #pragma unroll
    for (int r = 0; r < Queries; ++r) {
        if constexpr (IntegerMax) {
            const IntReg4 s = dot[r];
            tile_maximum[r] = max_three_int(max_three_int(s[0], s[1], s[2]), s[3], tile_maximum[r]);
            score[r][fragment] = __builtin_bit_cast(Fragment, s);
        } else if constexpr (Biased) {
            const auto biased = __builtin_bit_cast(Fragment, dot[r]);
            const FloatPair factor{scale[r], scale[r]};
            const float offset = fmaf(-0x1.8p23f, scale[r], -anchor[r]);
            const FloatPair sub{offset, offset};
            const auto lo = multiply_add_pair(biased.lo, factor, sub);
            const auto hi = multiply_add_pair(biased.hi, factor, sub);
            score[r][fragment] = Fragment{lo[0], lo[1], hi[0], hi[1]};
        } else {
            const FloatPair factor{scale[r], scale[r]};
            const auto lo = multiply_pair(FloatPair{float(dot[r][0]), float(dot[r][1])}, factor);
            const auto hi = multiply_pair(FloatPair{float(dot[r][2]), float(dot[r][3])}, factor);
            score[r][fragment] = Fragment{lo[0], lo[1], hi[0], hi[1]};
        }
    }
}

template<int Bits>
__device__ __forceinline__ IntReg4 integer_mmac(uint64_t a, uint64_t b, IntReg4 acc) {
    const auto av = __builtin_bit_cast(long, a);
    const auto bv = __builtin_bit_cast(long, b);
    if constexpr (Bits == 8) return __builtin_hcu_mmac_i32_16x16x32i8(av, bv, acc);
    return __builtin_hcu_mmac_i32_16x16x64i4(av, bv, acc);
}

__device__ __forceinline__ float float_from_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// INT8 uses a scale per token/head; INT4 uses two 64-channel scales per
// token/head. A scale group matches the K dimension of one INT4 instruction.
template<int Bits>
__global__ void quantize_qk(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                            uint8_t* __restrict__ q_data, uint8_t* __restrict__ k_data,
                            float* __restrict__ q_scales, float* __restrict__ k_scales, Shape s) {
    constexpr int kGroups = Bits == 8 ? 1 : 2;
    constexpr int kLanesPerScale = 16 / kGroups;
    constexpr int kBytes = kWidth * Bits / 8;
    constexpr int kLimit = (1 << (Bits - 1)) - 1;
    const bool is_key = blockIdx.z != 0;
    const auto* source = is_key ? k : q;
    auto* data = is_key ? k_data : q_data;
    auto* scales = is_key ? k_scales : q_scales;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 16 + tid / 16;
    const int chunk = tid % 16;
    const int stride = is_key ? s.k_stride : s.q_stride;
    const int stride_h = is_key ? s.k_head : s.q_head;
    if (row >= s.length) return;
    const auto* input = reinterpret_cast<const uint4*>(source + row * stride + head * stride_h + chunk * 8);
    const PackedPair loaded = __builtin_bit_cast(PackedPair, *input);
    float fragment[8];
    float maximum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        fragment[i] = float_from_bf16(static_cast<uint16_t>(loaded[i / 4] >> (16 * (i % 4))));
        maximum = maximum_of(maximum, fabsf(fragment[i]));
    }
    const int lane = tid % kWave;
    #pragma unroll
    for (int bit = 1; bit < kLanesPerScale; bit *= 2) {
        maximum = maximum_of(maximum, shuffle(maximum, lane ^ bit));
    }
    const float inverse = maximum > 0.0f ? kLimit / maximum : 0.0f;
    const int output_row = head * s.length + row;
    if (chunk % kLanesPerScale == 0) {
        scales[output_row * kGroups + chunk / kLanesPerScale] = maximum / kLimit;
    }
    uint64_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int x = __float2int_rn(fragment[i] * inverse);
        packed |= uint64_t(uint32_t(x) & ((1u << Bits) - 1)) << (Bits * i);
    }
    if constexpr (Bits == 8) {
        reinterpret_cast<uint64_t*>(data + output_row * kBytes)[chunk] = packed;
    } else {
        reinterpret_cast<uint32_t*>(data + output_row * kBytes)[chunk] = static_cast<uint32_t>(packed);
    }
    return;
}

// Vector writes and reads use the same per-token XOR permutation in LDS.
template<int Bytes>
__device__ __forceinline__ int key_lds(int row, int byte) {
    constexpr int kPhases = Bytes >= 128 ? 8 : Bytes / 16;
    return row * Bytes + (byte ^ ((row & (kPhases - 1)) * 16));
}

// A wave reads 16 tokens at fixed fragment positions. Rotate at the
// 64-bit operand granularity so each token can occupy a different bank pair.
template<int Bytes, int Layout>
__device__ __forceinline__ int staged_key(int row, int byte) {
    if constexpr (Layout & kFragmentMajorKey) {
        const int fragment = byte / 32;
        return (fragment * kKeys + row) * 32 + ((byte % 32) ^ (((row / 4) % 4) * 8));
    }
    if constexpr (Layout & kRotateKey) {
        const int rotation = (Layout & kHalfRowRotation) && Bytes == 64 ? row / 2 : row;
        return row * Bytes + (byte ^ ((rotation & (Bytes / 8 - 1)) * 8));
    }
    return key_lds<Bytes>(row, byte);
}

template<int Layout>
__device__ __forceinline__ int staged_value(int word) {
    if constexpr (Layout & kRotateValue) {
        return word ^ (((word / kWidth) & 3) * 8);
    }
    return word;
}

template<int Width, int TileBytes, int Threads, int KeyRowBytes = 0, int Layout = kLegacyLayout,
         int ValueColumns = kWidth>
__device__ __forceinline__ void copy_to_lds(const void* source, void* tile, int tid, int first_col = 0,
                                            uint32_t key_bytes = TileBytes) {
    using Resource = uint32_t __attribute__((ext_vector_type(4)));
    using LdsInt = __attribute__((address_space(3))) int;
    static_assert(TileBytes % (Threads * Width) == 0);
    static_assert(KeyRowBytes == 0 || ((Layout & kRotateKey) && !(Layout & kFragmentMajorKey)));
    const auto address = reinterpret_cast<uintptr_t>(source);
    constexpr int source_size = ValueColumns == kWidth ? TileBytes : kKeys * kWidth * sizeof(uint16_t);
    const Resource resource = {uint32_t(address), uint32_t(address >> 32),
                               KeyRowBytes != 0 ? key_bytes : source_size, 0x20000};
    const int wave = tid / kWave, lane = tid % kWave;
    #pragma unroll
    for (int strip = 0; strip < TileBytes / (Threads * Width); ++strip) {
        const int wave_byte = (strip * Threads + wave * kWave) * Width;
        const int byte = wave_byte + lane * Width;
        int source_byte = byte;
        if constexpr (KeyRowBytes != 0) {
            // The row-local XOR is its own inverse.
            source_byte = staged_key<KeyRowBytes, Layout>(byte / KeyRowBytes, byte % KeyRowBytes);
        }
        if constexpr (ValueColumns != kWidth) {
            constexpr int feature_bytes = 4 * sizeof(uint16_t);
            constexpr int packed_row = ValueColumns * feature_bytes;
            source_byte = (byte / packed_row * kWidth + first_col) * feature_bytes + byte % packed_row;
        }
        auto* lds = (LdsInt*) (static_cast<uint8_t*>(tile) + wave_byte);
        __builtin_amdgcn_raw_buffer_load_lds(resource, lds, Width, source_byte, 0, 0, 0);
    }
}


// gfx936: K and V have disjoint 8 KiB LDS storage. The compiler normally
// retires both DMA stores before the first LDS read, even when that read
// targets the opposite tile. Move the VMEM wait up to the publishing
// barrier instead. The caller MUST retire the transfer before that barrier.
template<int TileBytes, int Threads>
__device__ __forceinline__ void copy_independent_lds(
    const void* source, void* tile, int tid, int source_offset, uint32_t head_bytes
) {
    using Resource = uint32_t __attribute__((ext_vector_type(4)));
    using LdsInt = __attribute__((address_space(3))) int;
    static_assert(TileBytes == 8192 && Threads == 256 && kWave == 64);
    const auto address = reinterpret_cast<uintptr_t>(source);
    const Resource resource = {uint32_t(address), uint32_t(address >> 32), head_bytes, 0x20000};
    const uint32_t lane_byte = (tid % kWave) * 16;
    const uint32_t wave_byte = __builtin_amdgcn_readfirstlane(tid / kWave) * kWave * 16;
    const uint32_t lds0 = uint32_t(reinterpret_cast<uintptr_t>((LdsInt*)tile)) + wave_byte;
    const uint32_t src0 = uint32_t(source_offset) + wave_byte;
    asm volatile("s_mov_b32 m0, %0\n\t"
                 "s_nop 0\n\t"
                 "buffer_load_dwordx4 %2, %3, %4 offen lds\n\t"
                 "s_mov_b32 m0, %1\n\t"
                 "s_nop 0\n\t"
                 "buffer_load_dwordx4 %2, %3, %5 offen lds"
                 :: "s"(lds0), "s"(lds0+4096), "v"(lane_byte), "s"(resource),
                    "s"(src0), "s"(src0+4096) : "m0", "memory");
}

template<int TileBytes, int Threads>
__device__ __forceinline__ void copy_packed_head_to_lds(
    const void* source, void* tile, int tid, int source_offset, uint32_t head_bytes
) {
    using Resource = uint32_t __attribute__((ext_vector_type(4)));
    using LdsInt = __attribute__((address_space(3))) int;
    constexpr int width = 16;
    static_assert(TileBytes % (Threads * width) == 0);
    const auto address = reinterpret_cast<uintptr_t>(source);
    const Resource resource = {uint32_t(address), uint32_t(address >> 32), head_bytes, 0x20000};
    const int lane_byte = (tid % kWave) * width;
    const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    #pragma unroll
    for (int strip = 0; strip < TileBytes / (Threads * width); ++strip) {
        const int wave_byte = (strip * Threads + wave * kWave) * width;
        auto* lds = (LdsInt*)(static_cast<uint8_t*>(tile) + wave_byte);
        __builtin_amdgcn_raw_buffer_load_lds(resource, lds, width, lane_byte, source_offset + wave_byte, 0, 0);
    }
}

template<int Threads>
__device__ __forceinline__ void copy_raw_v_to_lds(const uint16_t* source, uint16_t* values,
                                                 int stride, int tid) {
    using Resource = uint32_t __attribute__((ext_vector_type(4)));
    using LdsInt = __attribute__((address_space(3))) int;
    constexpr int kWidthBytes = kWidth * sizeof(uint16_t);
    constexpr int kLoadBytes = 16;
    static_assert(kKeys * kWidthBytes % (Threads * kLoadBytes) == 0);
    const auto address = reinterpret_cast<uintptr_t>(source);
    const uint32_t bounds = ((kKeys - 1) * stride + kWidth) * sizeof(uint16_t);
    const Resource resource = {uint32_t(address), uint32_t(address >> 32), bounds, 0x20000};
    const int wave = tid / kWave, lane = tid % kWave;
    #pragma unroll
    for (int strip = 0; strip < kKeys * kWidthBytes / (Threads * kLoadBytes); ++strip) {
        const int wave_byte = (strip * Threads + wave * kWave) * kLoadBytes;
        const int byte = wave_byte + lane * kLoadBytes;
        const int row = byte / kWidthBytes;
        const int feature = (byte % kWidthBytes) ^ ((row & 3) * 32);
        auto* lds = (LdsInt*) (values + wave_byte / sizeof(uint16_t));
        __builtin_amdgcn_raw_buffer_load_lds(resource, lds, kLoadBytes, row * stride * 2 + feature, 0, 0, 0);
    }
}

template<int Bits, int Layout, int Threads, bool DirectKey, bool DirectValue, bool RawValue,
         int ValueColumns = kWidth, bool PreSwizzledKey = false>
__device__ __forceinline__ void copy_kv_to_lds(const uint8_t* k, const uint16_t* v, int start, int tid, int v_stride,
                                               uint8_t* keys, uint16_t* values, int first_col = 0,
                                               int key_rows = kKeys) {
    constexpr int kRowBytes = kWidth * Bits / 8;
    if constexpr (DirectKey) {
        if constexpr (PreSwizzledKey) {
            copy_to_lds<16, kKeys * kRowBytes, Threads>(k + start * kRowBytes, keys, tid);
        } else {
            copy_to_lds<8, kKeys * kRowBytes, Threads, kRowBytes, Layout>(
                k + start * kRowBytes, keys, tid, 0, key_rows * kRowBytes);
        }
    }
    if constexpr (DirectValue) {
        static_assert(!(Layout & kRotateValue));
        if constexpr (RawValue) {
            copy_raw_v_to_lds<Threads>(v + start * v_stride, values, v_stride, tid);
        } else {
            copy_to_lds<16, kKeys * ValueColumns * sizeof(uint16_t), Threads, 0, kLegacyLayout, ValueColumns>(
                v + start * kWidth, values, tid, first_col);
        }
    }
}

template<bool ReadPair>
__device__ __forceinline__ uint64_t read_raw_v(const uint16_t* values, int row, int col) {
    const int column = col ^ ((row & 3) * 16);
    const auto* words = reinterpret_cast<const uint32_t*>(values + row * kWidth + (column & ~1));
    uint32_t a, b, c, d;
    if constexpr (ReadPair) {
        using Reg2 = uint32_t __attribute__((ext_vector_type(2)));
        Reg2 ab, cd;
        const uint32_t address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(words));
        asm volatile(
            "ds_read2st64_b32 %0, %2 offset0:0 offset1:4\n\t"
            "ds_read2st64_b32 %1, %2 offset0:8 offset1:12\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(ab), "=&v"(cd) : "v"(address) : "memory");
        a = ab[0];
        b = ab[1];
        c = cd[0];
        d = cd[1];
    } else {
        a = words[0];
        b = words[2 * kWidth];
        c = words[4 * kWidth];
        d = words[6 * kWidth];
    }
    const uint32_t perm = col & 1 ? 0x07060302 : 0x05040100;
    const uint32_t lo = __builtin_amdgcn_perm(b, a, perm);
    const uint32_t hi = __builtin_amdgcn_perm(d, c, perm);
    return uint64_t{lo} | (uint64_t{hi} << 32);
}

__device__ __forceinline__ PackedPair read_packed_v_pair(const uint16_t* values) {
    PackedPair words;
    const uint32_t address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(values));
    // The adjacent 16-channel fragments are separated by sixteen packed BF16 words.
    asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:16\n\t"
                 "s_waitcnt lgkmcnt(0)" : "=&v"(words) : "v"(address) : "memory");
    return words;
}

__device__ __forceinline__ uint32_t shuffle_bits(uint32_t value, int lane) {
    return __builtin_amdgcn_ds_bpermute(lane * 4, value);
}

__device__ __forceinline__ uint32_t rounded_bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits + 0x7fffu + ((bits >> 16) & 1u);
}

__device__ __forceinline__ uint32_t rounded_probability_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    uint32_t rounded;
    asm("v_add3_u32 %0, %1, %2, %3" : "=v"(rounded) : "v"(bits), "v"(0x7fffu), "v"((bits >> 16) & 1u));
    return rounded;
}

template<bool Permute, bool AddThree = false, bool HalfUp = false>
__device__ __forceinline__ uint64_t pack_probability(Fragment p) {
    if constexpr (!Permute) return pack(p);
    // The high 16 bits contain rounded BF16. Pack two of them in one
    // byte-permute instruction while preserving the software RNE result.
    constexpr uint32_t kHighHalfwords = 0x07060302;
    const auto b0 = HalfUp ? __float_as_uint(p[0]) + 0x8000u :
        AddThree ? rounded_probability_bits(p[0]) : rounded_bf16_bits(p[0]);
    const auto b1 = HalfUp ? __float_as_uint(p[1]) + 0x8000u :
        AddThree ? rounded_probability_bits(p[1]) : rounded_bf16_bits(p[1]);
    const auto b2 = HalfUp ? __float_as_uint(p[2]) + 0x8000u :
        AddThree ? rounded_probability_bits(p[2]) : rounded_bf16_bits(p[2]);
    const auto b3 = HalfUp ? __float_as_uint(p[3]) + 0x8000u :
        AddThree ? rounded_probability_bits(p[3]) : rounded_bf16_bits(p[3]);
    const uint32_t lo = __builtin_amdgcn_perm(b1, b0, kHighHalfwords);
    const uint32_t hi = __builtin_amdgcn_perm(b3, b2, kHighHalfwords);
    return uint64_t{lo} | (uint64_t{hi} << 32);
}

__device__ __forceinline__ uint64_t pack_fp16_probability(Fragment p) {
    uint32_t lo, hi;
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(lo) : "v"(p[0]), "v"(p[1]));
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(hi) : "v"(p[2]), "v"(p[3]));
    return uint64_t{lo} | (uint64_t{hi} << 32);
}

template<bool HalfPv>
__device__ __forceinline__ Fragment value_mmac(uint64_t p, uint64_t v, Fragment acc) {
    if constexpr (HalfPv) {
        using HalfBits = _Float16 __attribute__((vector_size(8)));
        return __builtin_hcu_mmac_f32_16x16x16f16(
            __builtin_bit_cast(HalfBits, p), __builtin_bit_cast(HalfBits, v), acc);
    } else {
        return mmac(p, v, acc);
    }
}

template<bool Partial, bool Native, bool Tree>
__device__ __forceinline__ float max_logit(Fragment (&scores)[kKeyFragments], float high,
                                          int start, int length, int group) {
    float fragment_max[kKeyFragments];
    #pragma unroll
    for (int j = 0; j < kKeyFragments; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float score = scores[j][i];
            if (Partial && start + j * kMatrix + group + 4 * i >= length) score = -INFINITY;
            scores[j][i] = score;
            if constexpr (!Native) high = maximum_of(high, score);
        }
        if constexpr (Native) {
            const Fragment f = scores[j];
            if constexpr (Tree) {
                fragment_max[j] = max_three(max_three(f[0], f[1], f[2]), f[3], -INFINITY);
            } else {
                high = max_three(max_three(high, f[0], f[1]), f[2], f[3]);
            }
        }
    }
    if constexpr (Tree) {
        static_assert(Native && kKeyFragments == 4);
        high = max_three(max_three(high, fragment_max[0], fragment_max[1]), fragment_max[2], fragment_max[3]);
    }
    return high;
}

template<bool Partial, int Tune, int TailTokens = 0>
__device__ __forceinline__ float tile_max(Fragment (&scores)[kKeyFragments], float high,
                                          int start, int length, int group) {
    constexpr bool native = (Tune & kNativeMaximum) != 0;
    constexpr bool tree = (Tune & kMaxTree) != 0;
    if constexpr (TailTokens != 0) {
        static_assert(Partial && TailTokens > 0 && TailTokens < kKeys);
        if (start + kKeys > length) {
            if constexpr (TailTokens % kMatrix != 0) {
                constexpr int fragment = TailTokens / kMatrix;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (group + 4 * i >= TailTokens % kMatrix) scores[fragment][i] = -INFINITY;
                }
            }
            #pragma unroll
            for (int j = (TailTokens + kMatrix - 1) / kMatrix; j < kKeyFragments; ++j) {
                scores[j] = Fragment{-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            }
        }
        return max_logit<false, native, tree>(scores, high, start, length, group);
    } else if constexpr (Partial && (Tune & kUniformTail)) {
        if (start + kKeys <= length) return max_logit<false, native, tree>(scores, high, start, length, group);
    }
    return max_logit<Partial, native, tree>(scores, high, start, length, group);
}

template<int OutputPacking>
__device__ __forceinline__ void store_output(uint16_t* dst, Fragment acc, float inverse, int group, int lane) {
    const uint32_t a = bf16_rne(acc[0] * inverse);
    const uint32_t b = bf16_rne(acc[1] * inverse);
    const uint32_t c = bf16_rne(acc[2] * inverse);
    const uint32_t d = bf16_rne(acc[3] * inverse);
    if constexpr (OutputPacking == 0) {
        dst[group] = a;
        dst[group + 4] = b;
        dst[group + 8] = c;
        dst[group + 12] = d;
    } else if constexpr (OutputPacking == 1) {
        // Neighbouring groups own alternating 16-bit columns. Make two
        // contiguous words before emitting the output stores.
        const uint32_t ab = a | (b << 16);
        const uint32_t cd = c | (d << 16);
        const uint32_t xy = shuffle_bits(ab, lane ^ 16);
        const uint32_t zw = shuffle_bits(cd, lane ^ 16);
        const bool odd = group & 1;
        const int column = (group & 2) + (odd ? 4 : 0);
        *reinterpret_cast<uint32_t*>(dst + column) =
            odd ? (xy >> 16) | (ab & 0xffff0000u) : (ab & 0xffffu) | (xy << 16);
        *reinterpret_cast<uint32_t*>(dst + column + 8) =
            odd ? (zw >> 16) | (cd & 0xffff0000u) : (cd & 0xffffu) | (zw << 16);
    } else {
        // Transpose the four MMAC lane groups against the four register
        // positions with two butterfly exchanges, then store one 64-bit word.
        const uint32_t even = a | (c << 16);
        const uint32_t odd = b | (d << 16);
        const bool low_bit = group & 1;
        const bool high_bit = group & 2;
        const uint32_t keep_low = low_bit ? odd : even;
        const uint32_t peer_low = shuffle_bits(low_bit ? even : odd, lane ^ 16);
        const uint32_t left = low_bit ? peer_low : keep_low;
        const uint32_t right = low_bit ? keep_low : peer_low;
        const uint32_t lo = (left & 0xffffu) | (right << 16);
        const uint32_t hi = (left >> 16) | (right & 0xffff0000u);
        const uint32_t keep_high = high_bit ? hi : lo;
        const uint32_t peer_high = shuffle_bits(high_bit ? lo : hi, lane ^ 32);
        const uint32_t low_word = high_bit ? peer_high : keep_high;
        const uint32_t high_word = high_bit ? keep_high : peer_high;
        *reinterpret_cast<uint64_t*>(dst + group * 4) = uint64_t{low_word} | (uint64_t{high_word} << 32);
    }
}

constexpr float kAnchorHeadroom = 48.0f;
constexpr float kHalfAnchorHeadroom = 13.0f;

template<int Tune, int Queries>
__device__ __forceinline__ void lane_maxima(
    Fragment (&scores)[Queries][kKeyFragments], float (&maxima)[Queries], int group
) {
    #pragma unroll
    for (int r = 0; r < Queries; ++r)
        maxima[r] = tile_max<false,Tune>(scores[r], -INFINITY, 0, 0, group);
}

template<bool Half = false, int Queries, int Values>
__device__ __forceinline__ bool update_anchor(
    const float (&maxima)[Queries], float (&anchor)[Queries], Fragment (&acc)[Queries][Values],
    FloatPair& local_denom, int lane, bool initialize
) {
    bool changed = false;
    #pragma unroll
    for (int r = 0; r < Queries; ++r) {
        float high = maximum_of(maxima[r], shuffle_group_pair<true>(maxima[r], lane));
        high = maximum_of(high, shuffle(high, lane ^ 32));
        constexpr float headroom = Half ? kHalfAnchorHeadroom : kAnchorHeadroom;
        if (initialize || high > anchor[r] + headroom) {
            const float next = ceilf(high) - (Half ? 8.0f : 0.0f);
            if (!initialize) {
                const float scale = exp2_value<true>(anchor[r] - next);
                local_denom[r] *= scale;
                #pragma unroll
                for (int f = 0; f < Values; ++f) acc[r][f] *= scale;
            }
            anchor[r] = next;
            changed = true;
        }
    }
    return __any(changed);
}

template<bool KeepTerms = false, int Queries, typename Output>
__device__ __forceinline__ FloatPair adaptive_probabilities(
    const Fragment (&scores)[Queries][kKeyFragments], const float (&anchor)[Queries],
    Output (&probability)[Queries][kKeyFragments], FloatPair total
) {
    static_assert(Queries == 2);
    #pragma unroll
    for (int j = 0; j < kKeyFragments; ++j) {
        Fragment p[Queries];
        #pragma unroll
        for (int r = 0; r < Queries; ++r) {
            const FloatPair shift{-anchor[r], -anchor[r]};
            const auto lo = add_pair(scores[r][j].lo, shift);
            const auto hi = add_pair(scores[r][j].hi, shift);
            p[r] = Fragment{exp2_value<true>(lo[0]), exp2_value<true>(lo[1]),
                            exp2_value<true>(hi[0]), exp2_value<true>(hi[1])};
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) total = add_pair(total, FloatPair{p[0][i], p[1][i]});
        #pragma unroll
        for (int r = 0; r < Queries; ++r) {
            if constexpr (KeepTerms) probability[r][j] = p[r];
            else probability[r][j] = pack_probability<true,false,true>(p[r]);
        }
    }
    return total;
}

template<int Bits, bool IntegerPV, int Threads, int ValueColumns = kWidth, int ScaleGroups = Bits == 8 ? 1 : 2>
struct PrefetchedTile {
    static constexpr int Bytes = kWidth * Bits / 8;
    static constexpr int Groups = ScaleGroups;
    static constexpr int KeyVectors = kKeys * Bytes / 16;
    static constexpr int ValueVectors = kKeys * ValueColumns / (IntegerPV ? 16 : 8);
    static constexpr int KeysPerThread = (KeyVectors + Threads - 1) / Threads;
    static constexpr int ValuesPerThread = (ValueVectors + Threads - 1) / Threads;
    uint4 keys[KeysPerThread];
    uint4 values[ValuesPerThread];
    float key_scale;
    float value_scale;

    template<bool Partial, bool ReadKey = true, bool ReadValue = true, bool ReadKeyBytes = ReadKey,
             bool TransposeValue = false>
    __device__ __forceinline__ void load(const uint8_t* key, const uint16_t* value,
        const float* key_scales, const float* value_scales, int start, int length, int tid, int first_col = 0,
        int value_stride = 0) {
        if constexpr (ReadKeyBytes) {
            #pragma unroll
            for (int i = 0; i < KeysPerThread; ++i) {
                const int slot = tid + i * Threads;
                const int row = start + slot / (Bytes / 16);
                const int byte = slot % (Bytes / 16) * 16;
                keys[i] = {};
                if ((KeyVectors % Threads == 0 || slot < KeyVectors) && (!Partial || row < length)) {
                    keys[i] = *reinterpret_cast<const uint4*>(key + row * Bytes + byte);
                }
            }
        }
        if constexpr (ReadKey) {
            key_scale = 0.0f;
            if (tid < kKeys * Groups) {
                const int index = start * Groups + tid;
                if (!Partial || index < length * Groups) key_scale = key_scales[index];
            }
        }
        if constexpr (ReadValue) {
          if constexpr (TransposeValue) {
            static_assert(Threads == 256 && ValueColumns == kWidth && ValuesPerThread == 4 && !IntegerPV);
            const int group = tid / 16;
            const int feature = (tid % 16) * 8;
            const int first = start + (group / 4) * 16 + (group % 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = first + i * 4;
                values[i] = {};
                if (!Partial || token < length) {
                    values[i] = *reinterpret_cast<const uint4*>(value + token * value_stride + feature);
                }
            }
          } else {
            #pragma unroll
            for (int i = 0; i < ValuesPerThread; ++i) {
                const int slot = tid + i * Threads;
                if (ValueVectors % Threads == 0 || slot < ValueVectors) {
                    if constexpr (ValueColumns == kWidth) {
                        values[i] = reinterpret_cast<const uint4*>(value)[start / kKeys * ValueVectors + slot];
                    } else {
                        constexpr int pairs = ValueColumns / 2;
                        const int source = start / kKeys * (kKeys * kWidth / 8) +
                            slot / pairs * (kWidth / 2) + first_col / 2 + slot % pairs;
                        values[i] = reinterpret_cast<const uint4*>(value)[source];
                    }
                }
            }
            if constexpr (IntegerPV) value_scale = value_scales[start / 32 * kWidth + tid];
          }
        }
    }

    template<int Layout, bool WriteKey = true, bool WriteValue = true, bool WriteKeyScale = true,
             bool PackedScaleLds = false, bool PreSwizzledKey = false, bool TransposeValue = false>
    __device__ __forceinline__ void publish(uint8_t* key, uint16_t* value, float* key_scales,
                                            float* value_scales, int tid) const {
        if constexpr (WriteKey) {
            #pragma unroll
            for (int i = 0; i < KeysPerThread; ++i) {
                const int slot = tid + i * Threads;
                if (KeyVectors % Threads && slot >= KeyVectors) continue;
                const int row = slot / (Bytes / 16);
                const int byte = slot % (Bytes / 16) * 16;
                if constexpr (PreSwizzledKey) {
                    reinterpret_cast<uint4*>(key)[slot] = keys[i];
                } else if constexpr (Layout & kVectorKeyWrites) {
                    const int at = staged_key<Bytes, Layout>(row, byte);
                    const uint4 f = keys[i];
                    const uint4 ordered = (at & 8) ? uint4{f.z, f.w, f.x, f.y} : f;
                    *reinterpret_cast<uint4*>(key + (at & ~15)) = ordered;
                } else if constexpr (Layout & (kRotateKey | kFragmentMajorKey)) {
                    const PackedPair halves = __builtin_bit_cast(PackedPair, keys[i]);
                    *reinterpret_cast<uint64_t*>(key + staged_key<Bytes, Layout>(row, byte)) = halves[0];
                    *reinterpret_cast<uint64_t*>(key + staged_key<Bytes, Layout>(row, byte + 8)) = halves[1];
                } else {
                    *reinterpret_cast<uint4*>(key + staged_key<Bytes, Layout>(row, byte)) = keys[i];
                }
            }
        }
        if constexpr (WriteValue) {
          if constexpr (TransposeValue) {
            using Words = uint32_t __attribute__((ext_vector_type(4)));
            const auto a = __builtin_bit_cast(Words, values[0]);
            const auto b = __builtin_bit_cast(Words, values[1]);
            const auto c = __builtin_bit_cast(Words, values[2]);
            const auto d = __builtin_bit_cast(Words, values[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 packed{
                    __builtin_amdgcn_perm(b[i], a[i], 0x05040100),
                    __builtin_amdgcn_perm(d[i], c[i], 0x05040100),
                    __builtin_amdgcn_perm(b[i], a[i], 0x07060302),
                    __builtin_amdgcn_perm(d[i], c[i], 0x07060302)};
                reinterpret_cast<uint4*>(value)[tid * 4 + i] = packed;
            }
          } else {
            #pragma unroll
            for (int i = 0; i < ValuesPerThread; ++i) {
                const int slot = tid + i * Threads;
                if (ValueVectors % Threads == 0 || slot < ValueVectors) {
                    reinterpret_cast<uint4*>(value)[staged_value<Layout>(slot * 2) / 2] = values[i];
                }
            }
            if constexpr (IntegerPV) value_scales[tid] = value_scale;
          }
        }
        if constexpr (WriteKeyScale) {
            if (tid < kKeys * Groups) {
                // Group together the four K scales consumed by the same dot-product lane.
                constexpr int fragment_stride = 16 * Groups;
                const int row = tid / Groups;
                const int slot = PackedScaleLds ?
                    (tid / fragment_stride) * fragment_stride + (tid % Groups) * 16 +
                    (row % 4) * 4 + (row % 16) / 4 : tid;
                key_scales[slot] = key_scale;
            }
        }
    }
};

template<bool Partial, bool Uniform, bool ReadKey, bool ReadValue, bool ReadBytes, bool TransposeValue, typename Tile>
__device__ __forceinline__ void load_register_tile(Tile& tile, const uint8_t* key, const uint16_t* value,
    const float* key_scales, const float* value_scales, int start, int length, int tid, int first_col, int value_stride) {
    if constexpr (Partial && Uniform) {
        if (start + kKeys <= length) {
            tile.template load<false, ReadKey, ReadValue, ReadBytes, TransposeValue>(
                key, value, key_scales, value_scales, start, length, tid, first_col, value_stride);
            return;
        }
    }
    tile.template load<Partial, ReadKey, ReadValue, ReadBytes, TransposeValue>(
        key, value, key_scales, value_scales, start, length, tid, first_col, value_stride);
}

template<bool HeadFirst>
__global__ void pack_bf16_values_vector(const uint16_t* __restrict__ source,
                                        uint16_t* __restrict__ destination, Shape shape) {
    const int head = HeadFirst ? blockIdx.x : blockIdx.y;
    const int block = HeadFirst ? blockIdx.y : blockIdx.x;
    const int group = threadIdx.x / 16;
    const int feature = (threadIdx.x % 16) * 8;
    const int first = block * kKeys + (group / 4) * 16 + group % 4;
    PackedPair rows[4]{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = first + k * 4;
        if (row < shape.length) {
            const auto* src = reinterpret_cast<const uint4*>(source + row * shape.v_stride + head * shape.v_head + feature);
            rows[k] = __builtin_bit_cast(PackedPair, *src);
        }
    }
    const int blocks = (shape.length + kKeys - 1) / kKeys;
    auto* out = reinterpret_cast<PackedPair*>(destination) +
                ((head * blocks + block) * 16 + group) * (kWidth / 2) + feature / 2;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        PackedPair pair;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int shift = ((2 * p + i) % 4) * 16;
            const int chunk = p / 2;
            pair[i] = pack(static_cast<uint16_t>(rows[0][chunk] >> shift),
                           static_cast<uint16_t>(rows[1][chunk] >> shift),
                           static_cast<uint16_t>(rows[2][chunk] >> shift),
                           static_cast<uint16_t>(rows[3][chunk] >> shift));
        }
        out[p] = pair;
    }
    return;
}

// Pack V per 32-key group and output channel to match the signed INT8 MMAC.
__global__ void pack_int8_values(const uint16_t* __restrict__ v,
                                uint8_t* __restrict__ packed, float* __restrict__ scales, Shape s) {
    const int head = blockIdx.y;
    const int key_group = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int token_lane = lane / 16;
    const int first_col = (tid / kWave) * 16 + lane % 16;
    const int block = head * gridDim.x + key_group;
    v += head * s.v_head;
    #pragma unroll
    for (int offset = 0; offset < kWidth; offset += 64) {
        const int col = first_col + offset;
        float values[8];
        float high = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = key_group*32 + token_lane + i*4;
            values[i] = token < s.length ? float_from_bf16(v[token * s.v_stride + col]) : 0.0f;
            high = maximum_of(high, fabsf(values[i]));
        }
        high = maximum_of(maximum_of(high, shuffle(high, lane ^ 16)),
                          maximum_of(shuffle(high, lane ^ 32), shuffle(high, lane ^ 48)));
        if (token_lane == 0) scales[block*kWidth + col] = high / 127.0f;
        const float inverse = high > 0.0f ? 127.0f / high : 0.0f;
        uint64_t word = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            word |= uint64_t(uint8_t(__float2int_rn(values[i] * inverse))) << (i * 8);
        }
        reinterpret_cast<uint64_t*>(packed)[(block*4 + token_lane)*kWidth + col] = word;
    }
    return;
}


// Probabilities share a query-specific power-of-two scale. The same
// packed INT8 probabilities contribute to the numerator and denominator.
template<bool Adjust, int Queries>
__device__ __forceinline__ void int8_stationary_probabilities(
    const Fragment (&scores)[Queries][kKeyFragments], const float (&anchor)[Queries],
    uint64_t (&packed)[Queries][2], uint32_t (&flags)[Queries], float phase,
    const uint32_t (&prior)[Queries], uint32_t (&next_sum)[Queries]
) {
    static_assert(Queries == 2);
    uint32_t sums[Queries]{prior[0],prior[1]};

    if constexpr (Adjust) {
        // Do not regroup the two rows across waves. Their ballot is shared.
        const FloatPair l{phase,-phase}, h{-phase,phase};
        Fragment changed[2][4];
        {
            const FloatPair sh0{-anchor[0],-anchor[0]};
            changed[0][0].lo = add_pair(scores[0][0].lo,sh0);
            changed[0][0].hi = add_pair(scores[0][0].hi,sh0);
            changed[0][1].lo = add_pair(scores[0][1].lo,sh0);
            changed[0][1].hi = add_pair(scores[0][1].hi,sh0);
            changed[0][2].lo = add_pair(scores[0][2].lo,sh0);
            changed[0][2].hi = add_pair(scores[0][2].hi,sh0);
            changed[0][3].lo = add_pair(scores[0][3].lo,sh0);
            changed[0][3].hi = add_pair(scores[0][3].hi,sh0);
            asm volatile("" : "+v"(changed[0][0]), "+v"(changed[0][1]), "+v"(changed[0][2]), "+v"(changed[0][3]));
            float e[8];
            {
                e[0] = exp2_value<true>(changed[0][0][0]);
                e[1] = exp2_value<true>(changed[0][0][1]);
                e[2] = exp2_value<true>(changed[0][0][2]);
                e[3] = exp2_value<true>(changed[0][0][3]);
                e[4] = exp2_value<true>(changed[0][1][0]);
                e[5] = exp2_value<true>(changed[0][1][1]);
                e[6] = exp2_value<true>(changed[0][1][2]);
                e[7] = exp2_value<true>(changed[0][1][3]);
                const auto p00=add_pair(FloatPair{e[0],e[1]},l);
                const auto p01=add_pair(FloatPair{e[2],e[3]},h);
                const auto p10=add_pair(FloatPair{e[4],e[5]},h);
                const auto p11=add_pair(FloatPair{e[6],e[7]},l);
                uint32_t w0,w1;
                e[0] = changed[0][2][0];
                e[1] = changed[0][2][1];
                e[2] = changed[0][2][2];
                e[3] = changed[0][2][3];
                e[4] = changed[0][3][0];
                e[5] = changed[0][3][1];
                e[6] = changed[0][3][2];
                e[7] = changed[0][3][3];
                asm("v_exp_f32 %2, %2\n\tv_cvt_pk_u8_f32 %0, %10, 0, 0\n\tv_exp_f32 %3, %3\n\tv_cvt_pk_u8_f32 %1, %14, 0, 0\n\tv_exp_f32 %4, %4\n\tv_cvt_pk_u8_f32 %0, %11, 1, %0\n\tv_exp_f32 %5, %5\n\tv_cvt_pk_u8_f32 %1, %15, 1, %1\n\tv_exp_f32 %6, %6\n\tv_cvt_pk_u8_f32 %0, %12, 2, %0\n\tv_exp_f32 %7, %7\n\tv_cvt_pk_u8_f32 %1, %16, 2, %1\n\tv_exp_f32 %8, %8\n\tv_cvt_pk_u8_f32 %0, %13, 3, %0\n\tv_exp_f32 %9, %9\n\tv_cvt_pk_u8_f32 %1, %17, 3, %1"
                    : "=&v"(w0), "=&v"(w1), "+&v"(e[0]), "+&v"(e[1]), "+&v"(e[2]), "+&v"(e[3]), "+&v"(e[4]), "+&v"(e[5]), "+&v"(e[6]), "+&v"(e[7])
                    : "v"(p00[0]), "v"(p00[1]), "v"(p01[0]), "v"(p01[1]), "v"(p10[0]), "v"(p10[1]), "v"(p11[0]), "v"(p11[1]));
                sums[0] = __builtin_amdgcn_sad_u8(w0,0,sums[0]);
                flags[0] |= w0;
                packed[0][0] = w0;
                sums[0] = __builtin_amdgcn_sad_u8(w1,0,sums[0]);
                flags[0] |= w1;
                packed[0][0] |= uint64_t{w1} << 32;
            }
            {
                const auto p00=add_pair(FloatPair{e[0],e[1]},l);
                const auto p01=add_pair(FloatPair{e[2],e[3]},h);
                const auto p10=add_pair(FloatPair{e[4],e[5]},h);
                const auto p11=add_pair(FloatPair{e[6],e[7]},l);
                uint32_t w0,w1;
                asm("v_cvt_pk_u8_f32 %0, %2, 0, 0\n\tv_cvt_pk_u8_f32 %1, %6, 0, 0\n\tv_cvt_pk_u8_f32 %0, %3, 1, %0\n\tv_cvt_pk_u8_f32 %1, %7, 1, %1\n\tv_cvt_pk_u8_f32 %0, %4, 2, %0\n\tv_cvt_pk_u8_f32 %1, %8, 2, %1\n\tv_cvt_pk_u8_f32 %0, %5, 3, %0\n\tv_cvt_pk_u8_f32 %1, %9, 3, %1"
                    : "=&v"(w0), "=&v"(w1)
                    : "v"(p00[0]), "v"(p00[1]), "v"(p01[0]), "v"(p01[1]), "v"(p10[0]), "v"(p10[1]), "v"(p11[0]), "v"(p11[1]));
                sums[0] = __builtin_amdgcn_sad_u8(w0,0,sums[0]);
                flags[0] |= w0;
                packed[0][1] = w0;
                sums[0] = __builtin_amdgcn_sad_u8(w1,0,sums[0]);
                flags[0] |= w1;
                packed[0][1] |= uint64_t{w1} << 32;
            }
        }
        {
            const FloatPair sh1{-anchor[1],-anchor[1]};
            changed[1][0].lo = add_pair(scores[1][0].lo,sh1);
            changed[1][0].hi = add_pair(scores[1][0].hi,sh1);
            changed[1][1].lo = add_pair(scores[1][1].lo,sh1);
            changed[1][1].hi = add_pair(scores[1][1].hi,sh1);
            changed[1][2].lo = add_pair(scores[1][2].lo,sh1);
            changed[1][2].hi = add_pair(scores[1][2].hi,sh1);
            changed[1][3].lo = add_pair(scores[1][3].lo,sh1);
            changed[1][3].hi = add_pair(scores[1][3].hi,sh1);
            asm volatile("" : "+v"(changed[1][0]), "+v"(changed[1][1]), "+v"(changed[1][2]), "+v"(changed[1][3]));
            float e[8];
            {
                e[0] = exp2_value<true>(changed[1][0][0]);
                e[1] = exp2_value<true>(changed[1][0][1]);
                e[2] = exp2_value<true>(changed[1][0][2]);
                e[3] = exp2_value<true>(changed[1][0][3]);
                e[4] = exp2_value<true>(changed[1][1][0]);
                e[5] = exp2_value<true>(changed[1][1][1]);
                e[6] = exp2_value<true>(changed[1][1][2]);
                e[7] = exp2_value<true>(changed[1][1][3]);
                const auto p00=add_pair(FloatPair{e[0],e[1]},l);
                const auto p01=add_pair(FloatPair{e[2],e[3]},h);
                const auto p10=add_pair(FloatPair{e[4],e[5]},h);
                const auto p11=add_pair(FloatPair{e[6],e[7]},l);
                uint32_t w0,w1;
                e[0] = changed[1][2][0];
                e[1] = changed[1][2][1];
                e[2] = changed[1][2][2];
                e[3] = changed[1][2][3];
                e[4] = changed[1][3][0];
                e[5] = changed[1][3][1];
                e[6] = changed[1][3][2];
                e[7] = changed[1][3][3];
                asm("v_exp_f32 %2, %2\n\tv_cvt_pk_u8_f32 %0, %10, 0, 0\n\tv_exp_f32 %3, %3\n\tv_cvt_pk_u8_f32 %1, %14, 0, 0\n\tv_exp_f32 %4, %4\n\tv_cvt_pk_u8_f32 %0, %11, 1, %0\n\tv_exp_f32 %5, %5\n\tv_cvt_pk_u8_f32 %1, %15, 1, %1\n\tv_exp_f32 %6, %6\n\tv_cvt_pk_u8_f32 %0, %12, 2, %0\n\tv_exp_f32 %7, %7\n\tv_cvt_pk_u8_f32 %1, %16, 2, %1\n\tv_exp_f32 %8, %8\n\tv_cvt_pk_u8_f32 %0, %13, 3, %0\n\tv_exp_f32 %9, %9\n\tv_cvt_pk_u8_f32 %1, %17, 3, %1"
                    : "=&v"(w0), "=&v"(w1), "+&v"(e[0]), "+&v"(e[1]), "+&v"(e[2]), "+&v"(e[3]), "+&v"(e[4]), "+&v"(e[5]), "+&v"(e[6]), "+&v"(e[7])
                    : "v"(p00[0]), "v"(p00[1]), "v"(p01[0]), "v"(p01[1]), "v"(p10[0]), "v"(p10[1]), "v"(p11[0]), "v"(p11[1]));
                sums[1] = __builtin_amdgcn_sad_u8(w0,0,sums[1]);
                flags[1] |= w0;
                packed[1][0] = w0;
                sums[1] = __builtin_amdgcn_sad_u8(w1,0,sums[1]);
                flags[1] |= w1;
                packed[1][0] |= uint64_t{w1} << 32;
            }
            {
                const auto p00=add_pair(FloatPair{e[0],e[1]},l);
                const auto p01=add_pair(FloatPair{e[2],e[3]},h);
                const auto p10=add_pair(FloatPair{e[4],e[5]},h);
                const auto p11=add_pair(FloatPair{e[6],e[7]},l);
                uint32_t w0,w1;
                asm("v_cvt_pk_u8_f32 %0, %2, 0, 0\n\tv_cvt_pk_u8_f32 %1, %6, 0, 0\n\tv_cvt_pk_u8_f32 %0, %3, 1, %0\n\tv_cvt_pk_u8_f32 %1, %7, 1, %1\n\tv_cvt_pk_u8_f32 %0, %4, 2, %0\n\tv_cvt_pk_u8_f32 %1, %8, 2, %1\n\tv_cvt_pk_u8_f32 %0, %5, 3, %0\n\tv_cvt_pk_u8_f32 %1, %9, 3, %1"
                    : "=&v"(w0), "=&v"(w1)
                    : "v"(p00[0]), "v"(p00[1]), "v"(p01[0]), "v"(p01[1]), "v"(p10[0]), "v"(p10[1]), "v"(p11[0]), "v"(p11[1]));
                sums[1] = __builtin_amdgcn_sad_u8(w0,0,sums[1]);
                flags[1] |= w0;
                packed[1][1] = w0;
                sums[1] = __builtin_amdgcn_sad_u8(w1,0,sums[1]);
                flags[1] |= w1;
                packed[1][1] |= uint64_t{w1} << 32;
            }
        }
        next_sum[0]=sums[0]; next_sum[1]=sums[1];
        return;
    }
    if constexpr (!Adjust) {
        // Two-row ballot, all 32 native exponentials, signed phases and SAD bytes preserved.
        // Order x2, issue ECAECECAEC, EXP→ADD 1, ADD→CVT 1 windows.
        const FloatPair left{phase,-phase};
        float ex[2][4][2][2];
        FloatPair adjusted[2][4][2];
        uint32_t words[2][4];
        asm("v_exp_f32 %0, %4\n\tv_exp_f32 %1, %5\n\tv_exp_f32 %2, %6\n\tv_exp_f32 %3, %7"
            : "=&v"(ex[0][0][0][0]), "=&v"(ex[0][0][0][1]), "=&v"(ex[1][0][0][0]), "=&v"(ex[1][0][0][1])
            : "v"(scores[0][0][0]), "v"(scores[0][0][1]), "v"(scores[1][0][0]), "v"(scores[1][0][1]));
        asm("v_exp_f32 %0, %6\n\tv_pk_add_f32 %4, %10, %11\n\tv_exp_f32 %1, %7\n\tv_exp_f32 %2, %8\n\tv_pk_add_f32 %5, %12, %11\n\tv_exp_f32 %3, %9"
            : "=&v"(ex[0][1][0][0]), "=&v"(ex[0][1][0][1]), "=&v"(ex[1][1][0][0]), "=&v"(ex[1][1][0][1]), "=&v"(adjusted[0][0][0]), "=&v"(adjusted[1][0][0])
            : "v"(scores[0][1][1]), "v"(scores[0][1][0]), "v"(scores[1][1][1]), "v"(scores[1][1][0]), "v"((FloatPair{ex[0][0][0][0],ex[0][0][0][1]})), "v"(left), "v"((FloatPair{ex[1][0][0][0],ex[1][0][0][1]})));
        asm("v_exp_f32 %0, %8\n\tv_cvt_pk_u8_f32 %6, %15, 0, 0\n\tv_pk_add_f32 %4, %12, %13\n\tv_exp_f32 %1, %9\n\tv_cvt_pk_u8_f32 %7, %17, 0, 0\n\tv_exp_f32 %2, %10\n\tv_cvt_pk_u8_f32 %6, %16, 1, %6\n\tv_pk_add_f32 %5, %14, %13\n\tv_exp_f32 %3, %11\n\tv_cvt_pk_u8_f32 %7, %18, 1, %7"
            : "=&v"(ex[0][0][1][0]), "=&v"(ex[0][0][1][1]), "=&v"(ex[1][0][1][0]), "=&v"(ex[1][0][1][1]), "=&v"(adjusted[0][1][0]), "=&v"(adjusted[1][1][0]), "=&v"(words[0][0]), "=&v"(words[1][0])
            : "v"(scores[0][0][3]), "v"(scores[0][0][2]), "v"(scores[1][0][3]), "v"(scores[1][0][2]), "v"((FloatPair{ex[0][1][0][0],ex[0][1][0][1]})), "v"(left), "v"((FloatPair{ex[1][1][0][0],ex[1][1][0][1]})), "v"(adjusted[0][0][0][0]), "v"(adjusted[0][0][0][1]), "v"(adjusted[1][0][0][0]), "v"(adjusted[1][0][0][1]));
        asm("v_exp_f32 %0, %8\n\tv_cvt_pk_u8_f32 %6, %15, 0, 0\n\tv_pk_add_f32 %4, %12, %13\n\tv_exp_f32 %1, %9\n\tv_cvt_pk_u8_f32 %7, %17, 0, 0\n\tv_exp_f32 %2, %10\n\tv_cvt_pk_u8_f32 %6, %16, 1, %6\n\tv_pk_add_f32 %5, %14, %13\n\tv_exp_f32 %3, %11\n\tv_cvt_pk_u8_f32 %7, %18, 1, %7"
            : "=&v"(ex[0][1][1][0]), "=&v"(ex[0][1][1][1]), "=&v"(ex[1][1][1][0]), "=&v"(ex[1][1][1][1]), "=&v"(adjusted[0][0][1]), "=&v"(adjusted[1][0][1]), "=&v"(words[0][1]), "=&v"(words[1][1])
            : "v"(scores[0][1][2]), "v"(scores[0][1][3]), "v"(scores[1][1][2]), "v"(scores[1][1][3]), "v"((FloatPair{ex[0][0][1][0],ex[0][0][1][1]})), "v"(left), "v"((FloatPair{ex[1][0][1][0],ex[1][0][1][1]})), "v"(adjusted[0][1][0][1]), "v"(adjusted[0][1][0][0]), "v"(adjusted[1][1][0][1]), "v"(adjusted[1][1][0][0]));
        asm("v_exp_f32 %0, %8\n\tv_cvt_pk_u8_f32 %6, %15, 2, %6\n\tv_pk_add_f32 %4, %12, %13\n\tv_exp_f32 %1, %9\n\tv_cvt_pk_u8_f32 %7, %17, 2, %7\n\tv_exp_f32 %2, %10\n\tv_cvt_pk_u8_f32 %6, %16, 3, %6\n\tv_pk_add_f32 %5, %14, %13\n\tv_exp_f32 %3, %11\n\tv_cvt_pk_u8_f32 %7, %18, 3, %7"
            : "=&v"(ex[0][2][0][0]), "=&v"(ex[0][2][0][1]), "=&v"(ex[1][2][0][0]), "=&v"(ex[1][2][0][1]), "=&v"(adjusted[0][1][1]), "=&v"(adjusted[1][1][1]), "+&v"(words[0][0]), "+&v"(words[1][0])
            : "v"(scores[0][2][0]), "v"(scores[0][2][1]), "v"(scores[1][2][0]), "v"(scores[1][2][1]), "v"((FloatPair{ex[0][1][1][0],ex[0][1][1][1]})), "v"(left), "v"((FloatPair{ex[1][1][1][0],ex[1][1][1][1]})), "v"(adjusted[0][0][1][1]), "v"(adjusted[0][0][1][0]), "v"(adjusted[1][0][1][1]), "v"(adjusted[1][0][1][0]));
        sums[0] = __builtin_amdgcn_sad_u8(words[0][0],0,sums[0]);
        flags[0] |= words[0][0];
        packed[0][0] = words[0][0];
        sums[1] = __builtin_amdgcn_sad_u8(words[1][0],0,sums[1]);
        flags[1] |= words[1][0];
        packed[1][0] = words[1][0];
        asm("v_exp_f32 %0, %8\n\tv_cvt_pk_u8_f32 %6, %15, 2, %6\n\tv_pk_add_f32 %4, %12, %13\n\tv_exp_f32 %1, %9\n\tv_cvt_pk_u8_f32 %7, %17, 2, %7\n\tv_exp_f32 %2, %10\n\tv_cvt_pk_u8_f32 %6, %16, 3, %6\n\tv_pk_add_f32 %5, %14, %13\n\tv_exp_f32 %3, %11\n\tv_cvt_pk_u8_f32 %7, %18, 3, %7"
            : "=&v"(ex[0][3][0][0]), "=&v"(ex[0][3][0][1]), "=&v"(ex[1][3][0][0]), "=&v"(ex[1][3][0][1]), "=&v"(adjusted[0][2][0]), "=&v"(adjusted[1][2][0]), "+&v"(words[0][1]), "+&v"(words[1][1])
            : "v"(scores[0][3][1]), "v"(scores[0][3][0]), "v"(scores[1][3][1]), "v"(scores[1][3][0]), "v"((FloatPair{ex[0][2][0][0],ex[0][2][0][1]})), "v"(left), "v"((FloatPair{ex[1][2][0][0],ex[1][2][0][1]})), "v"(adjusted[0][1][1][0]), "v"(adjusted[0][1][1][1]), "v"(adjusted[1][1][1][0]), "v"(adjusted[1][1][1][1]));
        sums[0] = __builtin_amdgcn_sad_u8(words[0][1],0,sums[0]);
        flags[0] |= words[0][1];
        packed[0][0] |= uint64_t{words[0][1]} << 32;
        sums[1] = __builtin_amdgcn_sad_u8(words[1][1],0,sums[1]);
        flags[1] |= words[1][1];
        packed[1][0] |= uint64_t{words[1][1]} << 32;
        asm("v_exp_f32 %0, %8\n\tv_cvt_pk_u8_f32 %6, %15, 0, 0\n\tv_pk_add_f32 %4, %12, %13\n\tv_exp_f32 %1, %9\n\tv_cvt_pk_u8_f32 %7, %17, 0, 0\n\tv_exp_f32 %2, %10\n\tv_cvt_pk_u8_f32 %6, %16, 1, %6\n\tv_pk_add_f32 %5, %14, %13\n\tv_exp_f32 %3, %11\n\tv_cvt_pk_u8_f32 %7, %18, 1, %7"
            : "=&v"(ex[0][2][1][0]), "=&v"(ex[0][2][1][1]), "=&v"(ex[1][2][1][0]), "=&v"(ex[1][2][1][1]), "=&v"(adjusted[0][3][0]), "=&v"(adjusted[1][3][0]), "=&v"(words[0][2]), "=&v"(words[1][2])
            : "v"(scores[0][2][3]), "v"(scores[0][2][2]), "v"(scores[1][2][3]), "v"(scores[1][2][2]), "v"((FloatPair{ex[0][3][0][0],ex[0][3][0][1]})), "v"(left), "v"((FloatPair{ex[1][3][0][0],ex[1][3][0][1]})), "v"(adjusted[0][2][0][0]), "v"(adjusted[0][2][0][1]), "v"(adjusted[1][2][0][0]), "v"(adjusted[1][2][0][1]));
        asm("v_exp_f32 %0, %8\n\tv_cvt_pk_u8_f32 %6, %15, 0, 0\n\tv_pk_add_f32 %4, %12, %13\n\tv_exp_f32 %1, %9\n\tv_cvt_pk_u8_f32 %7, %17, 0, 0\n\tv_exp_f32 %2, %10\n\tv_cvt_pk_u8_f32 %6, %16, 1, %6\n\tv_pk_add_f32 %5, %14, %13\n\tv_exp_f32 %3, %11\n\tv_cvt_pk_u8_f32 %7, %18, 1, %7"
            : "=&v"(ex[0][3][1][0]), "=&v"(ex[0][3][1][1]), "=&v"(ex[1][3][1][0]), "=&v"(ex[1][3][1][1]), "=&v"(adjusted[0][2][1]), "=&v"(adjusted[1][2][1]), "=&v"(words[0][3]), "=&v"(words[1][3])
            : "v"(scores[0][3][2]), "v"(scores[0][3][3]), "v"(scores[1][3][2]), "v"(scores[1][3][3]), "v"((FloatPair{ex[0][2][1][0],ex[0][2][1][1]})), "v"(left), "v"((FloatPair{ex[1][2][1][0],ex[1][2][1][1]})), "v"(adjusted[0][3][0][1]), "v"(adjusted[0][3][0][0]), "v"(adjusted[1][3][0][1]), "v"(adjusted[1][3][0][0]));
        asm("v_cvt_pk_u8_f32 %2, %7, 2, %2\n\tv_pk_add_f32 %0, %4, %5\n\tv_cvt_pk_u8_f32 %3, %9, 2, %3\n\tv_cvt_pk_u8_f32 %2, %8, 3, %2\n\tv_pk_add_f32 %1, %6, %5\n\tv_cvt_pk_u8_f32 %3, %10, 3, %3"
            : "=&v"(adjusted[0][3][1]), "=&v"(adjusted[1][3][1]), "+&v"(words[0][2]), "+&v"(words[1][2])
            : "v"((FloatPair{ex[0][3][1][0],ex[0][3][1][1]})), "v"(left), "v"((FloatPair{ex[1][3][1][0],ex[1][3][1][1]})), "v"(adjusted[0][2][1][1]), "v"(adjusted[0][2][1][0]), "v"(adjusted[1][2][1][1]), "v"(adjusted[1][2][1][0]));
        sums[0] = __builtin_amdgcn_sad_u8(words[0][2],0,sums[0]);
        flags[0] |= words[0][2];
        packed[0][1] = words[0][2];
        sums[1] = __builtin_amdgcn_sad_u8(words[1][2],0,sums[1]);
        flags[1] |= words[1][2];
        packed[1][1] = words[1][2];
        asm("v_cvt_pk_u8_f32 %0, %2, 2, %0\n\tv_cvt_pk_u8_f32 %1, %4, 2, %1\n\tv_cvt_pk_u8_f32 %0, %3, 3, %0\n\tv_cvt_pk_u8_f32 %1, %5, 3, %1"
            : "+&v"(words[0][3]), "+&v"(words[1][3])
            : "v"(adjusted[0][3][1][0]), "v"(adjusted[0][3][1][1]), "v"(adjusted[1][3][1][0]), "v"(adjusted[1][3][1][1]));
        sums[0] = __builtin_amdgcn_sad_u8(words[0][3],0,sums[0]);
        flags[0] |= words[0][3];
        packed[0][1] |= uint64_t{words[0][3]} << 32;
        sums[1] = __builtin_amdgcn_sad_u8(words[1][3],0,sums[1]);
        flags[1] |= words[1][3];
        packed[1][1] |= uint64_t{words[1][3]} << 32;
    }
    #pragma unroll
    for (int r = 0; r < Queries; ++r) next_sum[r] = sums[r];
}

// Round a signed running dot to the new power-of-two unit. Each rebase
// adds at most half of one INT32 unit of error per output component.
__device__ __forceinline__ int rebase_int32(int value, int shift) {
    if (shift >= 32) return 0;
    const unsigned half = 1u << (shift - 1);
    const unsigned fraction = unsigned(value) & (half + (half - 1u));
    return (value >> shift) + int(fraction >= half);
}

template<int Bits, bool Partial, bool IntegerPV, int Layout = kLegacyLayout, int Prefetch = kNoPrefetch,
         bool Butterfly = false, int Waves = 4, bool SkipUnitRescale = false,
         int OutputPacking = 0, bool PermuteProbability = false, int Direct = kDirectNone,
         int QueryTile = kQueryRows, bool HeadFirst = false, bool CompactQK = false,
         int ValueChunk = kFragments, int Tune = 0, int ValueColumns = kWidth, int TailTokens = 0,
         bool ReuseKvLds = false, int MinimumWaves = 1, bool HalfPv = false, int GuardMode = 0,
         int AdaptivePolicy = 0>
__global__ __launch_bounds__(Waves * kWave, MinimumWaves) void sparse_int(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ k,
    const float* __restrict__ q_scales, const float* __restrict__ k_scales,
    const uint16_t* __restrict__ v, const float* __restrict__ v_scales, const int* __restrict__ offsets,
    const int* __restrict__ counts, uint16_t* __restrict__ output, Shape s,
    int* __restrict__ repair = nullptr, unsigned int* __restrict__ wave_updates = nullptr
) {
    constexpr int kGroups = Bits == 8 || (Tune & kInt4WholeScale) ? 1 : 2;
    constexpr int kBytes = kWidth * Bits / 8;
    constexpr int kIntFragments = kBytes / 32;
    constexpr int kWorkgroup = Waves * kWave;
    static_assert(kQueryRows % QueryTile == 0 && QueryTile % (Waves * kMatrix) == 0);
    constexpr int kQueriesPerWave = QueryTile / (Waves * kMatrix);
    static_assert(kWidth % ValueColumns == 0 && ValueColumns % kMatrix == 0);
    constexpr int kValueFragments = ValueColumns / kMatrix;
    using StagedTile = PrefetchedTile<Bits, IntegerPV, kWorkgroup, ValueColumns, kGroups>;
    constexpr bool kBlockInt8Pv = IntegerPV && (Tune & kBlockKeyScale);
    static_assert(Direct == kDirectNone || (!Partial || (Tune & (kBoundedDma | kPaddedKey))) &&
                  (!IntegerPV || kBlockInt8Pv) &&
                  (Prefetch == kNoPrefetch || Prefetch == kRegisterPrefetch || Prefetch == kDoubleLds));
    constexpr bool kUniform = (Tune & kUniformTail) != 0;
    constexpr bool kBoundKey = Partial && (Tune & kBoundedDma);
    constexpr bool kDmaKey = Direct & kDirectKey;
    constexpr bool kDmaValue = Direct & kDirectValue;
    constexpr bool kDmaKeyOverlap = Direct & kOverlapDirectKey;
    constexpr bool kEarlyKey = kDmaKeyOverlap && Prefetch == kNoPrefetch;
    constexpr bool kRawValue = Direct & kDirectRawValue;
    constexpr bool kTransposeValue = (Tune & kTransposeRawValue) != 0;
    constexpr bool kKeyInGlobal = (Tune & kGlobalKey) != 0;
    constexpr bool kValInGlobal = (Tune & kGlobalValue) != 0;
    constexpr bool kKeyIsSwizzled = (Tune & kPreSwizzledKey) != 0;
    constexpr bool kBlockScaled = (Tune & kBlockKeyScale) != 0;
    constexpr bool kOneKvRecord = (Tune & kCombinedKV) != 0;
    static_assert(!ReuseKvLds || (kBlockScaled && kKeyIsSwizzled && kDmaKey && kDmaValue &&
                                  !kRawValue && !kOneKvRecord && !kDmaKeyOverlap &&
                                  Prefetch == kNoPrefetch && ValueColumns == kWidth));
    constexpr int kKeyTileBytes = kKeys * kBytes;
    constexpr int kValueTileBytes = kKeys * kWidth * sizeof(uint16_t);
    constexpr int kJoinedTileBytes = kKeyTileBytes + kValueTileBytes;
    static_assert(!kOneKvRecord || (kBlockScaled && kDmaKey && kDmaValue && !kDmaKeyOverlap &&
                                    Prefetch == kNoPrefetch && ValueColumns == kWidth));
    constexpr bool kIntegerMax = (Tune & kIntegerLogitMax) != 0;
    constexpr bool kFixedSoftmax = (Tune & kStationarySoftmax) != 0;
    constexpr bool kPairDenom = (Tune & kPackedLocalDenom) != 0;
    constexpr bool kSplitDenom = (Tune & kSplitLocalDenom) != 0;
    static_assert(!kFixedSoftmax || ((Tune & kInterleaveProb) && !(Tune & kPackedLogitShift) && !kIntegerMax));
    static_assert(!kPairDenom || (kFixedSoftmax && kQueriesPerWave == 2));
    static_assert(!kSplitDenom || kPairDenom);
    static_assert(!HalfPv || kFixedSoftmax);
    static_assert(GuardMode >= 0 && GuardMode <= 2);
    static_assert(!GuardMode || (QueryTile == kQueryRows && ValueColumns == kWidth));
    static_assert(GuardMode != 1 || (AdaptivePolicy && kFixedSoftmax && kPairDenom));
    static_assert(!AdaptivePolicy || GuardMode == 1);
    static_assert(!HalfPv || AdaptivePolicy == 2);
    static_assert(GuardMode != 2 || (!kFixedSoftmax && !HalfPv));
    static_assert(!kIntegerMax || (kBlockScaled && !Partial && (Tune & kInterleaveProb)));
    constexpr bool kKeyPadded = (Tune & kPaddedKey) != 0;
    static_assert(!kKeyPadded || (kKeyIsSwizzled && kBlockScaled && kDmaKey && !kBoundKey));
    static_assert(!kBlockScaled || (Bits == 8 && !kKeyInGlobal &&
                                   (Prefetch == kNoPrefetch || Prefetch == kRegisterPrefetch)));
    static_assert(!kKeyIsSwizzled || ((!Partial || kKeyPadded) && !kKeyInGlobal && Bits == 8 && (Layout & kRotateKey) &&
                                     !(Layout & kFragmentMajorKey) && (!kDmaKeyOverlap || kEarlyKey)));
    constexpr bool kNeedsLds = !kKeyInGlobal || !kValInGlobal;
    constexpr bool kScaleInPairs = (Tune & kPackedScaleLds) != 0;
    static_assert(!kScaleInPairs || (!kKeyInGlobal && (Tune & kPackedScore)));
    static_assert(kKeyInGlobal || kWorkgroup >= kKeys * kGroups);
    static_assert(!(kKeyInGlobal || kValInGlobal) || (!Partial && !IntegerPV && Prefetch == kNoPrefetch &&
                  Layout != kLegacyLayout && !(kKeyInGlobal && kDmaKey) && !(kValInGlobal && kDmaValue)));
    static_assert(!kRawValue || kDmaValue);
    static_assert(!kTransposeValue || (!kDmaValue && !kValInGlobal && !(Layout & kRotateValue) &&
                                       (Prefetch == kNoPrefetch || Prefetch == kRegisterPrefetch)));
    static_assert(ValueColumns == kWidth ||
                  (!IntegerPV && !kRawValue && !kValInGlobal && Layout != kLegacyLayout && !(Layout & kRotateValue)));
    static_assert(!kDmaKeyOverlap || (kDmaKey && (Prefetch == kRegisterPrefetch || kEarlyKey)));
    constexpr int kBuffers = Prefetch == kDoubleLds ? 2 : 1;
    __shared__ __align__(16) uint8_t key_buffers[kDmaKeyOverlap ? 2 : kBuffers]
        [kOneKvRecord ? kJoinedTileBytes : ((kKeyInGlobal || ReuseKvLds) ? 1 : kKeyTileBytes)];
    __shared__ __align__(16) float key_scale_buffers[kBuffers][(kKeyInGlobal || kBlockScaled) ? 1 : kKeys * kGroups];
    __shared__ __align__(16) uint16_t value_buffers[kBuffers]
        [(kValInGlobal || kOneKvRecord) ? 1 : kKeys * ValueColumns / (IntegerPV ? 2 : 1)];
    __shared__ float value_scale_buffers[kBuffers][IntegerPV && !kBlockInt8Pv ? 2 * kWidth : 1];

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int lane_row = lane % kMatrix;
    const int group = lane / kMatrix;
    // Swap the long query prefix of heads 1..6 with disjoint body
    // ranges of head 0. Only the dispatch order changes, never the KV plan.
    constexpr int lead = TailTokens == 52 ? 12 : 18;
    int head = blockIdx.y;
    int tile = blockIdx.x;
    if (s.heads==7 && ((TailTokens==52 && s.length==38772) || (TailTokens==44 && s.length==110124) || (TailTokens==16 && s.length==74448))) {
        if (tile<lead && head>0) { tile+=head*lead; head=0; }
        else if (head==0 && tile>=lead && tile<7*lead) { head=tile/lead; tile=tile%lead; }
    }
    if constexpr (Tune & kLongFirst) {
        static_assert(QueryTile == 128);
        constexpr int image_tiles = 4096 / QueryTile;
        if (s.q_rows > image_tiles) {
            tile += image_tiles;
            if (tile >= s.q_rows) tile -= s.q_rows;
        }
    }
    const int index=int(blockIdx.y)*s.q_rows+int(blockIdx.x);
    const bool prioritize=(s.heads==7 && (s.length==38772 || s.length==74448 || s.length==110124) && (index >= s.q_rows*s.heads-800));
    if (prioritize) asm volatile("s_setprio 1" ::: "memory");
    const int first_col = ValueColumns == kWidth ? 0 : blockIdx.z * ValueColumns;
    const int first_q = tile * QueryTile + (tid / kWave) * kMatrix + lane_row;
    const int plan_row = head * s.q_rows + tile / (kQueryRows / QueryTile);
    if constexpr (GuardMode != 0 || kBlockInt8Pv) {
        const bool flagged = repair[plan_row] != 0;
        if (((GuardMode == 1 || kBlockInt8Pv) && flagged) || (GuardMode == 2 && !flagged)) return;
    }
    offsets += plan_row * s.slots;
    const int nblocks = counts[plan_row];
    if constexpr (kBlockInt8Pv) {
        static_assert(kQueriesPerWave == 2);
        // Maximum absolute signed dot with N selected keys is N*127*127.
        if (s.length > 2147483647 / (127 * 127) || nblocks > (s.length + kKeys - 1) / kKeys) {
            if (tid == 0) atomicOr(reinterpret_cast<unsigned int*>(repair + plan_row), 1u);
            return;
        }
    }
    const int padded_blocks = (s.length + kKeys - 1) / kKeys;
    q += head * s.length * kBytes;
    k += head * (kOneKvRecord ? padded_blocks * kJoinedTileBytes :
                              (kKeyPadded ? padded_blocks * kKeys : s.length) * kBytes);
    q_scales += head * s.length * kGroups;
    k_scales += head * (kBlockScaled ? padded_blocks : s.length * kGroups);
    v += head * ((kRawValue || kTransposeValue) ? s.v_head : padded_blocks * kKeys * kWidth / (IntegerPV ? 2 : 1));
    if constexpr (IntegerPV)
        v_scales += head * (kBlockInt8Pv ? 1 : padded_blocks * 2) * kWidth;

    if constexpr (Prefetch != kNoPrefetch) {
        if (nblocks > 0) {
            const int start = offsets[0];
            copy_kv_to_lds<Bits, Layout, kWorkgroup, kDmaKey, kDmaValue, kRawValue, ValueColumns, kKeyIsSwizzled>(
                k, v, start, tid, s.v_stride, key_buffers[0], value_buffers[0], first_col,
                kBoundKey ? min(kKeys, s.length - start) : kKeys);
            StagedTile first;
            load_register_tile<Partial, kUniform, !kBlockScaled, !kDmaValue, !kDmaKey, kTransposeValue>(
                first, k, v, k_scales, v_scales, start, s.length, tid, first_col, s.v_stride);
            first.template publish<Layout, !kDmaKey, !kDmaValue, !kBlockScaled,
                                   kScaleInPairs, kKeyIsSwizzled, kTransposeValue>(
                key_buffers[0], value_buffers[0], key_scale_buffers[0], value_scale_buffers[0], tid);
        }
    }

    static_assert(!kBlockInt8Pv || (Bits == 8 && kGroups == 1 &&
                                      kWidth * 128 * 128 < (1 << 22)));
    constexpr int bias_i = 0x4b400000;
    IntReg4 qk_bias{bias_i, bias_i, bias_i, bias_i};
    if constexpr (kBlockInt8Pv) asm volatile("" : "+v"(qk_bias));
    uint64_t query[kQueriesPerWave][kIntFragments]{};
    float query_scale[kQueriesPerWave][kGroups]{};
    Fragment acc[kQueriesPerWave][kValueFragments]{};
    IntReg4 int_acc[kQueriesPerWave][kValueFragments]{};
    uint32_t int_denom[kQueriesPerWave]{};
    uint32_t bad_probability = 0;
    float maximum[kQueriesPerWave];
    float denom[kQueriesPerWave]{};
    FloatPair local_denom{};
    float anchor[kQueriesPerWave]{};
    unsigned int updated_blocks = 0;
    FloatPair split_denom[4]{};
    #pragma unroll
    for (int r = 0; r < kQueriesPerWave; ++r) {
        maximum[r] = -INFINITY;
        const int row = first_q + r * Waves * kMatrix;
        if (row < s.length) {
            #pragma unroll
            for (int f = 0; f < kIntFragments; ++f) {
                query[r][f] = *reinterpret_cast<const uint64_t*>(q + row * kBytes + f*32 + group*8);
            }
            #pragma unroll
            for (int g = 0; g < kGroups; ++g) query_scale[r][g] = q_scales[row*kGroups + g] * kLog2Scale;
        }
    }
    FloatPair query_pair[kQueriesPerWave], negative_anchor[kQueriesPerWave];
    #pragma unroll
    for (int r=0; r<kQueriesPerWave; ++r) {
        query_pair[r]=FloatPair{query_scale[r][0],query_scale[r][0]};
        negative_anchor[r]=FloatPair{-0.0f,-0.0f};
        
    }
    int next_id = nblocks ? offsets[nblocks-1] : 0;
    float next_scale = nblocks ? k_scales[unsigned(next_id)/kKeys] : 0;
    // Specialize the 16/44/52 tail paths.
    constexpr bool kPipelineKV = kBlockInt8Pv && (TailTokens == 16 || TailTokens == 44 || TailTokens == 52);
    static_assert(!kPipelineKV || (kBuffers == 1 && !CompactQK && !ReuseKvLds &&
                                  Prefetch == kNoPrefetch && kGroups == 1 && !kDmaKeyOverlap));
    if constexpr (kPipelineKV) {
        if (nblocks > 0) {
            copy_packed_head_to_lds<kKeys * kBytes, kWorkgroup>(
                k, key_buffers[0], tid, next_id * kBytes, padded_blocks * kKeys * kBytes);
            __syncthreads();
        }
    }
    int pending_id = nblocks ? offsets[max(nblocks-2,0)] : 0;
    // Exact 4096-point lattice with a half-step offset. No accumulated drift.
    const unsigned init_phase = (unsigned(lane_row)*1493u + unsigned(group)*1024u) & 4095u;
    float phase_state = float(2u*init_phase+1u) * 0x1p-13f - 0.5f;
    for (int block = 0; block < nblocks; ++block) {
        const int start = next_id;
        const float score_scale = next_scale;
        next_id = pending_id;
        const int slot_index = kBuffers == 2 ? block % 2 : 0;
        const int key_index = kDmaKeyOverlap ? block % 2 : slot_index;
        auto* keys = ReuseKvLds ? reinterpret_cast<uint8_t*>(value_buffers[slot_index]) : key_buffers[key_index];
        auto* values = kOneKvRecord ? reinterpret_cast<uint16_t*>(keys + kKeyTileBytes) : value_buffers[slot_index];
        auto* key_scales = key_scale_buffers[slot_index];
        const float* active_key_scales = kKeyInGlobal ? k_scales + start * kGroups : key_scales;
        auto* value_scales = value_scale_buffers[slot_index];
        if constexpr (kBlockInt8Pv) {
            if constexpr (!kPipelineKV) {
                copy_packed_head_to_lds<kKeys * kBytes, kWorkgroup>(
                    k, keys, tid, start * kBytes, padded_blocks * kKeys * kBytes);
            }
            if constexpr (kPipelineKV) {
            copy_independent_lds<kKeys * kWidth, kWorkgroup>(
                v, values, tid, start * kWidth, padded_blocks * kKeys * kWidth);
            } else {
            copy_packed_head_to_lds<kKeys * kWidth, kWorkgroup>(
                v, values, tid, start * kWidth, padded_blocks * kKeys * kWidth);
            }
        } else if constexpr (ReuseKvLds) {
            copy_packed_head_to_lds<kKeyTileBytes, kWorkgroup>(
                k, keys, tid, start * kBytes, padded_blocks * kKeyTileBytes);
        } else if constexpr (kOneKvRecord) {
            copy_to_lds<16, kJoinedTileBytes, kWorkgroup>(
                k + (static_cast<unsigned>(start) / kKeys) * kJoinedTileBytes, keys, tid);
        } else if constexpr (Prefetch == kNoPrefetch && Layout != kLegacyLayout) {
            if constexpr (kEarlyKey) {
                if (block == 0) {
                    copy_kv_to_lds<Bits, Layout, kWorkgroup, true, false, false, ValueColumns, kKeyIsSwizzled>(
                        k, v, start, tid, s.v_stride, keys, values, first_col,
                        kBoundKey ? min(kKeys, s.length - start) : kKeys);
                }
            }
            copy_kv_to_lds<Bits, Layout, kWorkgroup, kDmaKey && !kEarlyKey, kDmaValue, kRawValue, ValueColumns, kKeyIsSwizzled>(
                k, v, start, tid, s.v_stride, keys, values, first_col,
                kBoundKey ? min(kKeys, s.length - start) : kKeys);
            StagedTile tile_data;
            load_register_tile<Partial, kUniform, !kKeyInGlobal && !kBlockScaled, !kDmaValue && !kValInGlobal,
                               !kDmaKey && !kKeyInGlobal, kTransposeValue>(
                tile_data, k, v, k_scales, v_scales, start, s.length, tid, first_col, s.v_stride);
            tile_data.template publish<Layout, !kDmaKey && !kKeyInGlobal, !kDmaValue && !kValInGlobal,
                                       !kKeyInGlobal && !kBlockScaled, kScaleInPairs, kKeyIsSwizzled, kTransposeValue>(
                keys, values, key_scales, value_scales, tid);
        } else if constexpr (Prefetch == kNoPrefetch) {
            // Keep the original load schedule for the legacy integer PV path.
            #pragma unroll
            for (int slot = tid; slot < kKeys * (kBytes / 16); slot += kWorkgroup) {
                const int token = slot / (kBytes / 16);
                const int byte = (slot % (kBytes / 16)) * 16;
                const int key_row = start + token;
                uint4 fragment{};
                if (!Partial || key_row < s.length) {
                    fragment = *reinterpret_cast<const uint4*>(k + key_row * kBytes + byte);
                }
                *reinterpret_cast<uint4*>(keys + key_lds<kBytes>(token, byte)) = fragment;
            }
            if (tid < kKeys * kGroups) {
                const int index = start * kGroups + tid;
                key_scales[tid] = !Partial || index < s.length * kGroups ? k_scales[index] : 0.0f;
            }
            #pragma unroll
            for (int slot = tid; slot < kKeys * kWidth / (IntegerPV ? 16 : 8); slot += kWorkgroup) {
                constexpr int kValueVectors = kKeys * kWidth / (IntegerPV ? 16 : 8);
                reinterpret_cast<uint4*>(values)[slot] = reinterpret_cast<const uint4*>(v)[start / kKeys * kValueVectors + slot];
            }
            if constexpr (IntegerPV) value_scales[tid] = v_scales[start / 32 * kWidth + tid];
        }
        if constexpr (kNeedsLds && !kPipelineKV) __syncthreads();

        if constexpr (kEarlyKey) {
            if (block + 1 < nblocks) {
                const int next_start = offsets[block + 1];
                copy_kv_to_lds<Bits, Layout, kWorkgroup, true, false, false, ValueColumns, kKeyIsSwizzled>(
                    k, v, next_start, tid, s.v_stride, key_buffers[key_index ^ 1], values, first_col,
                    kBoundKey ? min(kKeys, s.length - next_start) : kKeys);
            }
        }

        StagedTile next;
        // Issue the next tile's global loads while this tile occupies LDS.
        if constexpr (Prefetch != kNoPrefetch) {
            if (block + 1 < nblocks) {
                const int next_start = offsets[block + 1];
                if constexpr (kDmaKeyOverlap) {
                    copy_kv_to_lds<Bits, Layout, kWorkgroup, true, false, kRawValue>(
                        k, v, next_start, tid, s.v_stride, key_buffers[key_index ^ 1], values, first_col,
                        kBoundKey ? min(kKeys, s.length - next_start) : kKeys);
                } else if constexpr (kBuffers == 2 && (kDmaKey || kDmaValue)) {
                    const int other = slot_index ^ 1;
                    copy_kv_to_lds<Bits, Layout, kWorkgroup, kDmaKey, kDmaValue, kRawValue, ValueColumns, kKeyIsSwizzled>(
                        k, v, next_start, tid, s.v_stride, key_buffers[other], value_buffers[other], first_col,
                        kBoundKey ? min(kKeys, s.length - next_start) : kKeys);
                }
                load_register_tile<Partial, kUniform, Prefetch != kValuePrefetch && !kBlockScaled,
                                   Prefetch != kKeyPrefetch && !kDmaValue, Prefetch != kValuePrefetch && !kDmaKey,
                                   kTransposeValue>(next, k, v, k_scales, v_scales, next_start, s.length, tid,
                                                    first_col, s.v_stride);
                asm volatile("" ::: "memory");
            }
        }

        next_scale = k_scales[unsigned(next_id)/kKeys];
        Fragment scores[kQueriesPerWave][kKeyFragments]{};
        int integer_maximum[kQueriesPerWave];
        FloatPair duplicate_factor[kQueriesPerWave], duplicate_sub[kQueriesPerWave];
        float block_query_scale[kQueriesPerWave];
        if constexpr (kBlockScaled) {
            const float scale = score_scale;
            #pragma unroll
            for (int r = 0; r < kQueriesPerWave; ++r) {
                block_query_scale[r] = scale * query_scale[r][0];
                if constexpr (kPipelineKV) {
                    const FloatPair ks{scale,scale};
                    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(duplicate_factor[r]) : "v"(ks), "v"(query_pair[r]));
                    const FloatPair bias{-0x1.8p23f,-0x1.8p23f};
                    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(duplicate_sub[r]) : "v"(bias), "v"(duplicate_factor[r]), "v"(negative_anchor[r]));
                }
                if constexpr (kIntegerMax) integer_maximum[r] = (-2147483647 - 1);
            }
        }
        if constexpr (CompactQK) {
            // Dequantize each key fragment as soon as its dot product finishes.
            // The dot and scale order for an individual logit stays the same.
            #pragma unroll
            for (int j = 0; j < kKeyFragments; ++j) {
                #pragma unroll
                for (int g = 0; g < kGroups; ++g) {
                    IntReg4 dots[kQueriesPerWave]{};
                    if constexpr (kBlockInt8Pv) {
                        #pragma unroll
                        for (int r = 0; r < kQueriesPerWave; ++r) dots[r] = qk_bias;
                    }
                    #pragma unroll
                    for (int f = 0; f < kIntFragments / kGroups; ++f) {
                        const int feature = g * (kIntFragments / kGroups) + f;
                        const int row = j*kMatrix + lane_row;
                        const int byte = feature*32 + group*8;
                        const uint64_t key = *reinterpret_cast<const uint64_t*>(kKeyInGlobal ?
                            k + (start + row) * kBytes + byte : keys + staged_key<kBytes, Layout>(row, byte));
                        #pragma unroll
                        for (int r = 0; r < kQueriesPerWave; ++r)
                            dots[r] = integer_mmac<Bits>(query[r][feature], key, dots[r]);
                    }
                    if constexpr (kBlockScaled) {
                        save_tile_dots<kIntegerMax,kBlockInt8Pv>(scores, dots, j, block_query_scale, integer_maximum, anchor);
                    } else if constexpr (Tune & kPackedScore) {
                        add_scaled_dots<kScaleInPairs, (Tune & kFirstScaleMul) != 0>(
                            scores, dots, j, group, g, active_key_scales, query_scale);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float scale = active_key_scales[(j*kMatrix + group + 4*i)*kGroups + g];
                            #pragma unroll
                            for (int r = 0; r < kQueriesPerWave; ++r)
                                scores[r][j][i] += float(dots[r][i]) * (scale * query_scale[r][g]);
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                IntReg4 dots[kQueriesPerWave][kKeyFragments]{};
                if constexpr (kBlockInt8Pv) {
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r) {
                        #pragma unroll
                        for (int j = 0; j < kKeyFragments; ++j) dots[r][j] = qk_bias;
                    }
                }
                #pragma unroll
                for (int f = 0; f < kIntFragments / kGroups; ++f) {
                    const int feature = g * (kIntFragments / kGroups) + f;
                    #pragma unroll
                    for (int j = 0; j < kKeyFragments; ++j) {
                        const int row = j*kMatrix + lane_row;
                        const int byte = feature*32 + group*8;
                        const uint64_t key = *reinterpret_cast<const uint64_t*>(kKeyInGlobal ?
                            k + (start + row) * kBytes + byte : keys + staged_key<kBytes, Layout>(row, byte));
                        #pragma unroll
                        for (int r = 0; r < kQueriesPerWave; ++r)
                            {
                            if ((TailTokens==16 || TailTokens==44 || TailTokens==52) && feature == 0) {
                                IntReg4 first;
                                asm("v_mmac_i32_16x16x32_i8 %0, %1, %2, %3"
                                    : "=&v"(first) : "v"(query[r][feature]), "v"(key), "v"(qk_bias));
                                dots[r][j] = first;
                            } else dots[r][j] = integer_mmac<Bits>(query[r][feature], key, dots[r][j]);
                        }
                    }
                }
                #pragma unroll
                for (int j = 0; j < kKeyFragments; ++j) {
                    if constexpr (Tune & kPackedScore) {
                        IntReg4 by_query[kQueriesPerWave];
                        #pragma unroll
                        for (int r = 0; r < kQueriesPerWave; ++r)
                            by_query[r] = dots[r][j];
                        if constexpr (kBlockScaled) {
                            if constexpr(kPipelineKV) {
                                #pragma unroll
                                for(int r=0;r<kQueriesPerWave;++r){
                                    const auto biased=__builtin_bit_cast(Fragment,by_query[r]);
                                    const auto lo=multiply_add_pair(biased.lo,duplicate_factor[r],duplicate_sub[r]);
                                    const auto hi=multiply_add_pair(biased.hi,duplicate_factor[r],duplicate_sub[r]);
                                    scores[r][j]=Fragment{lo[0],lo[1],hi[0],hi[1]};
                                }
                            }else
                                save_tile_dots<kIntegerMax,kBlockInt8Pv>(scores, by_query, j, block_query_scale, integer_maximum, anchor);
                        } else {
                            add_scaled_dots<kScaleInPairs, (Tune & kFirstScaleMul) != 0>(
                                scores, by_query, j, group, g, active_key_scales, query_scale);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float scale = active_key_scales[(j*kMatrix + group + 4*i)*kGroups + g];
                            #pragma unroll
                            for (int r = 0; r < kQueriesPerWave; ++r)
                                scores[r][j][i] += float(dots[r][j][i]) * (scale * query_scale[r][g]);
                        }
                    }
                }
            }
        }

        if constexpr (ReuseKvLds) {
            // QK has read K from LDS. Fill the same buffer with V during softmax.
            __syncthreads();
            copy_packed_head_to_lds<kValueTileBytes, kWorkgroup>(
                v, values, tid, start * kWidth * sizeof(uint16_t), padded_blocks * kValueTileBytes);
        }

        if constexpr (kBlockInt8Pv) {
            if constexpr (kPipelineKV) {
                // All waves have consumed K. V for the current PV becomes visible.
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
                __syncthreads();
                copy_packed_head_to_lds<kKeys * kBytes, kWorkgroup>(
                    k, keys, tid, next_id * kBytes, padded_blocks * kKeys * kBytes);
            }
        pending_id = offsets[max(nblocks - block - 3,0)];
            uint64_t packed_p[kQueriesPerWave][2];
            // For a dynamic tail mask invalid columns before both packs.
            // Only compile-time tails may defer masking to the first replay.
            if constexpr (Partial && TailTokens == 0) {
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r)
                    (void)tile_max<true,Tune,TailTokens>(scores[r], -INFINITY, start, s.length, group);
            }
            const bool initialize = block == 0;
            // 4096 midpoint strata in [-0.5,0.5), with a quarter-period
            // offset per group of 16 lanes. Use the same phase upon replay.
            const float phase = phase_state;
            phase_state += phase_state < -483.0f/4096.0f ? 2531.0f/4096.0f : -1565.0f/4096.0f;
            uint32_t flags[kQueriesPerWave]{};
            uint32_t next_sum[kQueriesPerWave];
            int8_stationary_probabilities<false>(scores, anchor, packed_p, flags, phase, int_denom, next_sum);
            const bool overflow = ((flags[0] | flags[1]) & 0x80808080u) != 0;
            if (initialize || __builtin_amdgcn_ballot_w64(overflow)) {
                // The first partial KV row must be masked before
                // both the anchor reduction and the final pack.
                if constexpr (Partial && TailTokens != 0) if (initialize) {
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r)
                        (void)tile_max<true,Tune,TailTokens>(scores[r], -INFINITY, start, s.length, group);
                }
                float jump[kQueriesPerWave]{};
                float maxima[kQueriesPerWave];
                #pragma unroll
                for (int r=0; r<kQueriesPerWave; ++r) {
                    const auto& f = scores[r];
                    const float h0 = max_three(f[0][0],f[0][1],f[0][2]);
                    const float h1 = max_three(f[1][0],f[1][1],f[1][2]);
                    const float h2 = max_three(f[2][0],f[2][1],f[2][2]);
                    const float h3 = max_three(f[3][0],f[3][1],f[3][2]);
                    const float t0 = max_three(h0,h1,f[0][3]);
                    const float t1 = max_three(h2,h3,f[1][3]);
                    const float t2 = max_three(f[2][3],f[3][3],-INFINITY);
                    maxima[r] = max_three(t0,t1,t2);
                }
                static_assert(kQueriesPerWave == 2);
                float half_peak[2], full_peak[2], left[2], right[2];
                #pragma unroll
                for (int r=0; r<2; ++r)
                    left[r] = shuffle_group_pair<true>(maxima[r], lane);
                
                #pragma unroll
                for (int r=0; r<2; ++r) {
                    half_peak[r] = max_three(maxima[r], left[r], -INFINITY);
                    right[r] = shuffle(half_peak[r], lane ^ 32);
                }
                
                #pragma unroll
                for (int r=0; r<2; ++r)
                    full_peak[r] = max_three(half_peak[r], right[r], -INFINITY);
                asm volatile("" : "+v"(full_peak[0]), "+v"(full_peak[1]));
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r) {
                    const float next = ceilf(full_peak[r]) - 6.0f;
                    jump[r] = initialize ? next : fmaxf(next, 0.0f);
                    if (!initialize && __builtin_amdgcn_ballot_w64(jump[r] > 0.0f)) {
                        // Shape guard bounds N at floor(INT_MAX/127^2).
                        // Even 255 per padded key keeps the unsigned denominator
                        // below 2^30. Both shifts 31 and 32 round it to zero.
                        // For shift 0 the half-unit is also zero.
                        const int shift = int(fminf(jump[r],31.0f));
                        const uint32_t half_unit = (1u << shift) >> 1;
                        int_denom[r] = (int_denom[r] + half_unit) >> shift;
                        #pragma unroll
                        for (int f=0; f<kValueFragments; ++f) {
                            #pragma unroll
                            for (int i=0; i<4; ++i) int_acc[r][f][i] >>= shift;
                        }
                    }
                    anchor[r] += jump[r];
                    if constexpr (kPipelineKV) {
                        negative_anchor[r]=add_pair(negative_anchor[r],FloatPair{-jump[r],-jump[r]});
                    }
                    flags[r] = 0;
                }
                int8_stationary_probabilities<true>(scores, jump, packed_p, flags, phase, int_denom, next_sum);
                bad_probability |= flags[0] | flags[1];
            }
            // PV and denominator use the identical winning pack.
            #pragma unroll
            for (int r = 0; r < kQueriesPerWave; ++r) int_denom[r] = next_sum[r];
            const auto* packed_v = reinterpret_cast<const uint64_t*>(values);
            #pragma unroll
            for (int f = 0; f < kValueFragments; ++f) {
                const int col = f * kMatrix + lane_row;
                // The V packer puts both 32-token operands for
                // each output column into one aligned 128-bit LDS word.
                using PackedVPair = uint64_t __attribute__((ext_vector_type(2)));
                const auto pair = reinterpret_cast<const PackedVPair*>(packed_v)[group * kWidth + col];
                const uint64_t first = pair[0];
                const uint64_t second = pair[1];
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r) {
                    auto dot = integer_mmac<8>(packed_p[r][0], first, int_acc[r][f]);
                    int_acc[r][f] = integer_mmac<8>(packed_p[r][1], second, dot);
                }
            }
        } else {
        uint64_t probability[kQueriesPerWave][kKeyFragments];
        float p_scale[kQueriesPerWave];
        if constexpr (AdaptivePolicy) {
            // Mask a partial KV block once. Full blocks need no masking.
            if constexpr (Partial) {
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r)
                    (void)tile_max<true,Tune,TailTokens>(scores[r], -INFINITY, start, s.length, group);
            }
            const bool initialize = block == 0;
            float local_max[kQueriesPerWave];
            if constexpr (HalfPv) {
                if (initialize) {
                    lane_maxima<Tune>(scores, local_max, group);
                    update_anchor<true>(local_max, anchor, acc, local_denom, lane, true);
                }
                Fragment terms[kQueriesPerWave][kKeyFragments];
                FloatPair block_sum = adaptive_probabilities<true>(scores, anchor, terms, FloatPair{});
                if (!initialize && __any(!(block_sum[0] <= 0x1p13f && block_sum[1] <= 0x1p13f))) {
                    lane_maxima<Tune>(scores, local_max, group);
                    if (update_anchor<true>(local_max, anchor, acc, local_denom, lane, false)) {
                        if (wave_updates) ++updated_blocks;
                        block_sum = adaptive_probabilities<true>(scores, anchor, terms, FloatPair{});
                    }
                }
                // Keep the FP32 terms until the screen and any replay finish.
                // A finite score exceeds neither the old headroom nor the new
                // anchor's maximum at 2^8.
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r) {
                    #pragma unroll
                    for (int j = 0; j < kKeyFragments; ++j) {
                        probability[r][j] = pack_fp16_probability(terms[r][j]);
                    }
                }
                local_denom = add_pair(local_denom, block_sum);
            } else if constexpr (AdaptivePolicy == 1) {
                lane_maxima<Tune>(scores, local_max, group);
                bool outside = false;
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r)
                    outside |= local_max[r] > anchor[r] + kAnchorHeadroom;
                if (initialize || __any(outside)) {
                    const bool changed = update_anchor(local_max, anchor, acc, local_denom, lane, initialize);
                    if (wave_updates && changed && !initialize) ++updated_blocks;
                }
                local_denom = adaptive_probabilities(scores, anchor, probability, local_denom);
            } else {
                if (initialize) {
                    lane_maxima<Tune>(scores, local_max, group);
                    update_anchor(local_max, anchor, acc, local_denom, lane, true);
                }
                FloatPair block_sum = adaptive_probabilities(scores, anchor, probability, FloatPair{});
                // A positive sum below the threshold bounds each constituent.
                // Only suspicious waves pay for the max and possible replay.
                if (!initialize && __any(!(block_sum[0] <= 0x1p48f && block_sum[1] <= 0x1p48f))) {
                    lane_maxima<Tune>(scores, local_max, group);
                    if (update_anchor(local_max, anchor, acc, local_denom, lane, false)) {
                        if (wave_updates) ++updated_blocks;
                        block_sum = adaptive_probabilities(scores, anchor, probability, FloatPair{});
                    }
                }
                local_denom = add_pair(local_denom, block_sum);
            }
        } else if constexpr (kFixedSoftmax) {
            // Shift stays zero for the entire row. Reduce the FP32 denominator
            // across lanes once, after all retained blocks.
            if constexpr (Partial) {
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r)
                    (void)tile_max<Partial, Tune, TailTokens>(scores[r], -INFINITY, start, s.length, group);
            }
            #pragma unroll
            for (int j = 0; j < kKeyFragments; ++j) {
                Fragment p[kQueriesPerWave];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r) {
                        p[r][i] = exp2_value<true>(scores[r][j][i]);
                        if constexpr (!kPairDenom) denom[r] += p[r][i];
                    }
                    if constexpr (kSplitDenom)
                        split_denom[i] = add_pair(split_denom[i], FloatPair{p[0][i], p[1][i]});
                    else if constexpr (kPairDenom)
                        local_denom = add_pair(local_denom, FloatPair{p[0][i], p[1][i]});
                }
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r) {
                    if constexpr (HalfPv)
                        probability[r][j] = pack_fp16_probability(p[r]);
                    else
                        probability[r][j] = pack_probability<PermuteProbability, (Tune & kProbabilityAddThree) != 0,
                                                              (Tune & kProbabilityHalfUp) != 0>(p[r]);
                }
            }
        } else if constexpr (Tune & kInterleaveProb) {
            static_assert(!IntegerPV && Butterfly);
            float high[kQueriesPerWave];
            float prior_weight[kQueriesPerWave];
            float sum[kQueriesPerWave]{};
            #pragma unroll
            for (int r = 0; r < kQueriesPerWave; ++r) {
                float m;
                if constexpr (kIntegerMax)
                    m = maximum_of(maximum[r], float(integer_maximum[r]) * block_query_scale[r]);
                else
                    m = tile_max<Partial, Tune, TailTokens>(scores[r], maximum[r], start, s.length, group);
                m = maximum_of(m, shuffle_group_pair<(Tune & kConstantShuffle) != 0>(m, lane));
                m = maximum_of(m, shuffle(m, lane ^ 32));
                high[r] = m;
                const float new_max = Tune & kSkipMaxRepeat ? m : maximum_of(maximum[r], m);
                prior_weight[r] = exp2_value<true>(maximum[r] - new_max);
                maximum[r] = new_max;
            }
            #pragma unroll
            for (int j = 0; j < kKeyFragments; ++j) {
                Fragment p[kQueriesPerWave];
                if constexpr (kIntegerMax) {
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r) {
                        const IntReg4 d = __builtin_bit_cast(IntReg4, scores[r][j]);
                        const FloatPair scale{block_query_scale[r], block_query_scale[r]};
                        const auto lo = multiply_pair(FloatPair{float(d[0]), float(d[1])}, scale);
                        const auto hi = multiply_pair(FloatPair{float(d[2]), float(d[3])}, scale);
                        scores[r][j] = Fragment{lo[0], lo[1], hi[0], hi[1]};
                    }
                }
                if constexpr (Tune & kPackedLogitShift) {
                    // Keep the original per-element FP32 shift and sum order.
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r) {
                        const FloatPair negative_max{-high[r], -high[r]};
                        const auto lo = add_pair(scores[r][j].lo, negative_max);
                        const auto hi = add_pair(scores[r][j].hi, negative_max);
                        scores[r][j] = Fragment{lo[0], lo[1], hi[0], hi[1]};
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r) {
                        const float shifted = Tune & kPackedLogitShift ? scores[r][j][i] : scores[r][j][i] - high[r];
                        p[r][i] = exp2_value<true>(shifted);
                        sum[r] += p[r][i];
                    }
                }
                #pragma unroll
                for (int r = 0; r < kQueriesPerWave; ++r) {
                    probability[r][j] = pack_probability<PermuteProbability, (Tune & kProbabilityAddThree) != 0>(p[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < kQueriesPerWave; ++r) {
                sum[r] += shuffle_group_pair<(Tune & kConstantShuffle) != 0>(sum[r], lane);
                sum[r] += shuffle(sum[r], lane ^ 32);
                denom[r] = fmaf(denom[r], prior_weight[r], sum[r]);
                #pragma unroll
                for (int f = 0; f < kValueFragments; ++f) {
                    if constexpr (Tune & kPackedRescale) {
                        const FloatPair weight{prior_weight[r], prior_weight[r]};
                        const auto lo = multiply_pair(acc[r][f].lo, weight);
                        const auto hi = multiply_pair(acc[r][f].hi, weight);
                        acc[r][f] = Fragment{lo[0], lo[1], hi[0], hi[1]};
                    } else {
                        acc[r][f] *= prior_weight[r];
                    }
                }
            }
        } else {
        #pragma unroll
        for (int r = 0; r < kQueriesPerWave; ++r) {
            float high = tile_max<Partial, Tune, TailTokens>(
                scores[r], IntegerPV ? -INFINITY : maximum[r], start, s.length, group);
            if constexpr (Butterfly) {
                high = maximum_of(high, shuffle_group_pair<(Tune & kConstantShuffle) != 0>(high, lane));
                high = maximum_of(high, shuffle(high, lane ^ 32));
            } else {
                high = maximum_of(maximum_of(high, shuffle(high, lane ^ 16)),
                                  maximum_of(shuffle(high, lane ^ 32), shuffle(high, lane ^ 48)));
            }
            const float new_max = !IntegerPV && (Tune & kSkipMaxRepeat) ?
                high : maximum_of(maximum[r], high);
            const float weight = exp2_value<true>(maximum[r] - new_max);
            const float block_weight = IntegerPV ? exp2_value<true>(high - new_max) : 1.0f;
            maximum[r] = new_max;
            if constexpr (IntegerPV) p_scale[r] = block_weight / 127.0f;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < kKeyFragments; ++j) {
                Fragment p;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p[i] = exp2_value<true>(scores[r][j][i] - high);
                    sum += p[i];
                }
                if constexpr (IntegerPV) {
                    uint32_t encoded = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float scaled = p[i] * 127.0f;
                        // scaled is in [0,127]. Biasing rounds to nearest-even
                        // in the mantissa, with the result in the low byte.
                        const uint32_t rounded = kBlockInt8Pv ?
                            __float_as_uint(scaled + 0x1.8p23f) : uint32_t(__float2int_rn(scaled));
                        encoded |= (rounded & 255u) << (8 * i);
                    }
                    probability[r][j] = encoded;
                } else {
                    probability[r][j] = pack_probability<PermuteProbability>(p);
                }
            }
            if constexpr (Butterfly) {
                sum += shuffle_group_pair<(Tune & kConstantShuffle) != 0>(sum, lane);
                sum += shuffle(sum, lane ^ 32);
            } else {
                sum = (sum + shuffle(sum, lane ^ 16)) + (shuffle(sum, lane ^ 32) + shuffle(sum, lane ^ 48));
            }
            denom[r] = fmaf(denom[r], weight, sum * block_weight);
            if (!SkipUnitRescale || __any(weight != 1.0f)) {
                #pragma unroll
                for (int f = 0; f < kValueFragments; ++f) {
                    if constexpr (Tune & kPackedRescale) {
                        const auto lo = multiply_pair(acc[r][f].lo, FloatPair{weight, weight});
                        const auto hi = multiply_pair(acc[r][f].hi, FloatPair{weight, weight});
                        acc[r][f] = Fragment{lo[0], lo[1], hi[0], hi[1]};
                    } else {
                        acc[r][f] *= weight;
                    }
                }
            }
        }
        }
        if constexpr (ReuseKvLds) __syncthreads();
        if constexpr (IntegerPV) {
            #pragma unroll
            for (int k_group = 0; k_group < 2; ++k_group) {
                #pragma unroll
                for (int f = 0; f < kFragments; ++f) {
                    const uint64_t val = reinterpret_cast<const uint64_t*>(values)[staged_value<Layout>((k_group*4+group)*kWidth + f*kMatrix + lane_row)];
                    #pragma unroll
                    for (int r = 0; r < kQueriesPerWave; ++r) {
                        const uint64_t prob = probability[r][2*k_group] | (probability[r][2*k_group+1] << 32);
                        const auto dot = integer_mmac<8>(prob, val, IntReg4{});
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float scale = value_scales[k_group*kWidth + f*kMatrix + group + i*4];
                            acc[r][f][i] = fmaf(float(dot[i]), scale * p_scale[r], acc[r][f][i]);
                        }
                    }
                }
            }
        } else {
            static_assert(kValueFragments % ValueChunk == 0);
            constexpr bool kPairValue = (Tune & kReadValuePairs) != 0;
            constexpr int kValueRotate = (Tune & kValueRotateFour) ? 4 : ((Tune & kValueRotateEight) ? 8 : 0);
            static_assert(kValueRotate == 0 || (kDmaValue && !kPairValue && !kRawValue && !(Layout & kRotateValue)));
            static_assert(!kPairValue || (!kValInGlobal && !kRawValue && !(Layout & kRotateValue) &&
                                          ValueChunk % 2 == 0));
            #pragma unroll
            for (int first = 0; first < kValueFragments; first += ValueChunk) {
                #pragma unroll
                for (int j = 0; j < kKeyFragments; ++j) {
                    #pragma unroll
                    for (int offset = 0; offset < ValueChunk; offset += kPairValue ? 2 : 1) {
                        const int f = first + offset;
                        if constexpr (kPairValue) {
                            const auto* ptr = values + ((j * 4 + group) * ValueColumns + f * kMatrix + lane_row) * 4;
                            const auto words = read_packed_v_pair(ptr);
                            #pragma unroll
                            for (int r = 0; r < kQueriesPerWave; ++r) {
                                acc[r][f] = value_mmac<HalfPv>(probability[r][j], words[0], acc[r][f]);
                                acc[r][f + 1] = value_mmac<HalfPv>(probability[r][j], words[1], acc[r][f + 1]);
                            }
                        } else {
                            uint64_t value;
                            if constexpr (kValInGlobal) {
                                const int64_t word = (start / kKeys * 16 + j*4 + group) * kWidth + f*kMatrix + lane_row;
                                value = reinterpret_cast<const uint64_t*>(v)[word];
                            } else if constexpr (kRawValue) {
                                value = read_raw_v<(Direct & kReadPairRawValue) != 0>(
                                    values, j * kMatrix + group, f*kMatrix + lane_row);
                            } else {
                                const int col = (f*kMatrix + lane_row) ^ (group * kValueRotate);
                                const auto* value_ptr =
                                    values + staged_value<Layout>((j * 4 + group) * ValueColumns + col) * 4;
                                value = *reinterpret_cast<const uint64_t*>(value_ptr);
                            }
                            #pragma unroll
                            for (int r = 0; r < kQueriesPerWave; ++r)
                                acc[r][f] = value_mmac<HalfPv>(probability[r][j], value, acc[r][f]);
                        }
                    }
                }
            }
        }
        }
        if constexpr (Prefetch == kNoPrefetch) {
            if constexpr (kNeedsLds) __syncthreads();
        } else if (block + 1 < nblocks) {
            if constexpr (kBuffers == 1) __syncthreads();
            if constexpr (Prefetch == kKeyPrefetch || Prefetch == kValuePrefetch) {
                next.template load<Partial, Prefetch == kValuePrefetch, Prefetch == kKeyPrefetch>(
                    k, v, k_scales, v_scales, offsets[block + 1], s.length, tid, first_col);
            }
            const int other = kBuffers == 2 ? slot_index ^ 1 : 0;
            if constexpr (kBuffers == 1) {
                const int next_start = offsets[block + 1];
                copy_kv_to_lds<Bits, Layout, kWorkgroup, kDmaKey && !kDmaKeyOverlap, kDmaValue, kRawValue,
                               ValueColumns, kKeyIsSwizzled>(
                    k, v, next_start, tid, s.v_stride, key_buffers[other], value_buffers[other], first_col,
                    kBoundKey ? min(kKeys, s.length - next_start) : kKeys);
            }
            next.template publish<Layout, !kDmaKey, !kDmaValue, !kBlockScaled,
                                  kScaleInPairs, kKeyIsSwizzled, kTransposeValue>(
                key_buffers[other], value_buffers[other], key_scale_buffers[other], value_scale_buffers[other], tid);
        }
    }
    if constexpr (kFixedSoftmax) {
        if constexpr (kSplitDenom)
            local_denom = add_pair(add_pair(split_denom[0], split_denom[1]), add_pair(split_denom[2], split_denom[3]));
        #pragma unroll
        for (int r = 0; r < kQueriesPerWave; ++r) {
            if constexpr (kPairDenom) denom[r] = local_denom[r];
            denom[r] += shuffle_group_pair<true>(denom[r], lane);
            denom[r] += shuffle(denom[r], lane ^ 32);
        }
    }
    if constexpr (kBlockInt8Pv) {
        bool bad = (bad_probability & 0x80808080u) != 0;
        #pragma unroll
        for (int r = 0; r < kQueriesPerWave; ++r) {
            const int row = first_q + r * Waves * kMatrix;
            uint32_t sum = int_denom[r];
            sum += shuffle_bits(sum, lane ^ 16);
            sum += shuffle_bits(sum, lane ^ 32);
            denom[r] = float(sum);
            bad |= row < s.length && !(denom[r] >= 31.0f && denom[r] <= 128.0f * s.length);
        }
        if (__any(bad)) {
            if (lane == 0) atomicOr(reinterpret_cast<unsigned int*>(repair + plan_row), 1u);
            return;
        }
    }
    if (prioritize) asm volatile("s_setprio 0" ::: "memory");
    if constexpr (GuardMode == 1) {
        if (wave_updates && lane == 0) wave_updates[plan_row * Waves + tid / kWave] = updated_blocks;
        bool bad = false;
        #pragma unroll
        for (int r = 0; r < kQueriesPerWave; ++r) {
            const int row = first_q + r * Waves * kMatrix;
            // The planner bounds the original |V| by 2^15. A finite
            // denominator in this range also bounds the FP32 numerator.
            bad |= row < s.length && !(denom[r] >= 0x1p7f && denom[r] <= 0x1p30f);
        }
        if (__any(bad)) {
            // Each wave can report the same plan row. The following kernel
            // repairs the entire CTA before any consumer reads the output.
            if (lane == 0) atomicOr(reinterpret_cast<unsigned int*>(repair + plan_row), 1u);
            return;
        }
    }
    #pragma unroll
    for (int r = 0; r < kQueriesPerWave; ++r) {
        const int row = first_q + r * Waves * kMatrix;
        if (row < s.length) {
            const float inverse = denom[r] > 0.0f ? 1.0f / denom[r] : 0.0f;
            #pragma unroll
            for (int f = 0; f < kValueFragments; ++f) {
                auto* dst = output + (row * s.heads + head) * kWidth + first_col + f*kMatrix;
                if constexpr (kBlockInt8Pv) {
                    const int col = f * kMatrix + group;
                    const auto dot = int_acc[r][f];
                    const Fragment scaled{
                        float(dot[0]) * v_scales[col], float(dot[1]) * v_scales[col + 4],
                        float(dot[2]) * v_scales[col + 8], float(dot[3]) * v_scales[col + 12],
                    };
                    store_output<OutputPacking>(dst, scaled, inverse, group, lane);
                } else {
                    store_output<OutputPacking>(dst, acc[r][f], inverse, group, lane);
                }
            }
        }
    }
    return;
}

}
namespace {
template<bool Partial, int TailTokens = 0>
void launch_block_int8_pv(
    const uint8_t* q, const uint8_t* k, const float* qs, const float* ks,
    const uint16_t* v, const float* vs, const int* offsets, const int* counts,
    uint16_t* out, Shape shape, hipStream_t stream, int* repair
) {
    constexpr int layout = kRotateKey | kHalfRowRotation | kVectorKeyWrites;
    constexpr int tune = kPackedScore | kNativeMaximum | kConstantShuffle | kMaxTree |
        kPreSwizzledKey | kBlockKeyScale | kPaddedKey | kPackedRescale;
    sparse_int<8,Partial,true,layout,kNoPrefetch,true,4,true,2,false,kDirectKey | kDirectValue,
               kQueryRows,false,false,kFragments,tune,kWidth,TailTokens>
        <<<dim3(shape.q_rows, shape.heads),kThreads,0,stream>>>(
            q,k,qs,ks,v,vs,offsets,counts,out,shape,repair);
}
}

extern "C" int bw_sparse_int_block_int8_pv(
    const uint8_t* q, const uint8_t* k, const float* qs, const float* ks,
    const uint16_t* v, const float* vs, const int* offsets, const int* counts, uint16_t* out,
    const Shape* shape, void* stream, int* repair
) {
    if (!q || !k || !qs || !ks || !v || !vs || !offsets || !counts || !out || !shape || !repair ||
        shape->length < 1 || shape->heads < 1 || shape->slots < 1 ||
        shape->q_rows != (shape->length - 1) / kQueryRows + 1) {
        return hipErrorInvalidValue;
    }
    const auto hstream = static_cast<hipStream_t>(stream);
    #define LAUNCH(partial, ...) \
        launch_block_int8_pv<partial, __VA_ARGS__>(q,k,qs,ks,v,vs,offsets,counts,out,*shape,hstream,repair)
    switch (shape->length % kKeys) {
        case 0:  LAUNCH(false, 0); break;
        case 16: LAUNCH(true, 16); break;
        case 44: LAUNCH(true, 44); break;
        case 52: LAUNCH(true, 52); break;
        default: LAUNCH(true, 0); break;
    }
    #undef LAUNCH
    return hipGetLastError();
}
