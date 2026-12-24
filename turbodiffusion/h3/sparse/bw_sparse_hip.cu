// Independent BF16 block-sparse attention forward for BW1000 (gfx936).
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int kWidth = 128;
constexpr int kMaskRows = 128;
constexpr int kKeys = 64;
constexpr int kWave = 64;
constexpr int kMatrix = 16;
constexpr int kFragments = kWidth / kMatrix;
constexpr float kLog2Scale = 0.12751743082459866f;  // log2(e) / sqrt(128)
using Fragment = float __attribute__((ext_vector_type(4)));
using PackedPair = uint64_t __attribute__((ext_vector_type(2)));
using Bf16Bits = short __attribute__((vector_size(8)));

__device__ __forceinline__ Fragment mmac(uint64_t a, uint64_t b, Fragment acc) {
    return __builtin_hcu_mmac_f32_16x16x16bf16(
        __builtin_bit_cast(Bf16Bits, a), __builtin_bit_cast(Bf16Bits, b), acc);
}

template<bool Native>
__device__ __forceinline__ float exp2_value(float x) {
    if constexpr (Native) return __builtin_amdgcn_exp2f(x);
    return exp2f(x);
}

__device__ __forceinline__ float maximum_of(float a, float b) {
    return a < b ? b : a;
}

__device__ __forceinline__ float shuffle(float value, int lane) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(lane * 4, __float_as_int(value)));
}

__device__ __forceinline__ uint16_t bf16_rne(float value) {
    const uint32_t bits = __float_as_uint(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint64_t pack(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return uint64_t{a} | (uint64_t{b} << 16) | (uint64_t{c} << 32) | (uint64_t{d} << 48);
}

__device__ __forceinline__ uint64_t pack(Fragment x) {
    return pack(bf16_rne(x[0]), bf16_rne(x[1]), bf16_rne(x[2]), bf16_rne(x[3]));
}

__device__ __forceinline__ int lds_index(int token, int column) {
    return token * kWidth + (column ^ ((token & 7) * 8));
}

struct Shape {
    int length, heads, q_rows, slots;
    int q_stride, q_head, k_stride, k_head, v_stride, v_head;
};

// Each wave computes Q K^T and P V. The query index is always lane % 16,
// so each lane keeps that query's running softmax scale and its output fragment.
// KV tokens are visited in the same order as the provided list of absolute offsets.
template<int Waves, int QueriesPerWave, bool Partial, bool TransposeV, bool HeadFirst, bool Interleave, bool NativeExp, bool PackedV>
__global__ __launch_bounds__(Waves * kWave) void sparse_attn(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const int* __restrict__ offsets,
    const int* __restrict__ counts, uint16_t* __restrict__ output, Shape s
) {
    constexpr int kThreads = Waves * kWave;
    constexpr int kQueryTile = Waves * QueriesPerWave * kMatrix;
    constexpr int kKeyFrags = kKeys / kMatrix;
    __shared__ __align__(16) uint16_t keys[kKeys * kWidth];
    __shared__ __align__(16) uint16_t values[kKeys * kWidth];

    const int tid = threadIdx.x;
    const int wave = tid / kWave;
    const int lane = tid % kWave;
    const int col = lane % kMatrix;
    const int group = lane / kMatrix;
    const int tile = HeadFirst ? blockIdx.y : blockIdx.x;
    const int head = HeadFirst ? blockIdx.x : blockIdx.y;
    const int first_q = tile * kQueryTile + wave * kMatrix + col;
    const int plan_row = head * s.q_rows + tile / (kMaskRows / kQueryTile);
    offsets += plan_row * s.slots;
    const int nblocks = counts[plan_row];
    q += head * s.q_head;
    k += head * s.k_head;
    if constexpr (!PackedV) v += head * s.v_head;
    const int padded_blocks = (s.length + 63) / 64;

    uint64_t query[QueriesPerWave][kFragments];
    Fragment acc[QueriesPerWave][kFragments]{};
    float maximum[QueriesPerWave], denom[QueriesPerWave]{};
    #pragma unroll
    for (int r = 0; r < QueriesPerWave; ++r) {
        const int row = first_q + r * Waves * kMatrix;
        maximum[r] = -INFINITY;
        #pragma unroll
        for (int f = 0; f < kFragments; ++f) {
            const uint16_t* ptr = q + row * s.q_stride + f * kMatrix + group * 4;
            query[r][f] = row < s.length ? *reinterpret_cast<const uint64_t*>(ptr) : 0;
        }
    }
    for (int block = 0; block < nblocks; ++block) {
        const int start = offsets[block];
        #pragma unroll
        for (int pos = tid; pos < kKeys * (kWidth / 8); pos += kThreads) {
            const int token = pos / (kWidth / 8);
            const int feature = (pos % (kWidth / 8)) * 8;
            const int position = start + token;
            uint4 k8{}, v8{};
            if (!Partial || position < s.length) {
                k8 = *reinterpret_cast<const uint4*>(k + position * s.k_stride + feature);
                if constexpr (!PackedV)
                    v8 = *reinterpret_cast<const uint4*>(v + position * s.v_stride + feature);
            }
            *reinterpret_cast<uint4*>(keys + lds_index(token, feature)) = k8;
            if constexpr (PackedV) {
                const int block_index = head * padded_blocks + start / kKeys;
                reinterpret_cast<uint4*>(values)[pos] = reinterpret_cast<const uint4*>(v)[block_index * 1024 + pos];
            } else if constexpr (TransposeV) {
                const auto pair = __builtin_bit_cast(PackedPair, v8);
                const uint64_t a = pair[0], b = pair[1];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    // Each feature gets a contiguous 4-token fragment along the reduction axis.
                    const uint16_t val = static_cast<uint16_t>((i < 4 ? a : b) >> ((i & 3) * 16));
                    const int token_group = (token / 16) * 4 + (token % 4);
                    const int base = (token_group * kWidth + feature + i) * 4;
                    values[base + (token % 16) / 4] = val;
                }
            } else {
                *reinterpret_cast<uint4*>(values + lds_index(token, feature)) = v8;
            }
        }
        __syncthreads();

        Fragment scores[QueriesPerWave][kKeyFrags]{};
        #pragma unroll
        for (int outer = 0; outer < (Interleave ? kFragments : kKeyFrags); ++outer) {
            #pragma unroll
            for (int inner = 0; inner < (Interleave ? kKeyFrags : kFragments); ++inner) {
                const int j = Interleave ? inner : outer;
                const int f = Interleave ? outer : inner;
                const uint64_t key = *reinterpret_cast<const uint64_t*>(
                    keys + lds_index(j * kMatrix + col, f * kMatrix + group * 4));
                #pragma unroll
                for (int r = 0; r < QueriesPerWave; ++r)
                    scores[r][j] = mmac(query[r][f], key, scores[r][j]);
            }
        }

        uint64_t probability[QueriesPerWave][kKeyFrags];
        #pragma unroll
        for (int r = 0; r < QueriesPerWave; ++r) {
            float high = maximum[r];
            #pragma unroll
            for (int j = 0; j < kKeyFrags; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int selected_key = start + j * kMatrix + group + i * 4;
                    float score = scores[r][j][i] * kLog2Scale;
                    if (Partial && selected_key >= s.length) score = -INFINITY;
                    scores[r][j][i] = score;
                    high = maximum_of(high, score);
                }
            }
            high = maximum_of(maximum_of(high, shuffle(high, lane ^ 16)),
                         maximum_of(shuffle(high, lane ^ 32), shuffle(high, lane ^ 48)));
            const float weight = exp2_value<NativeExp>(maximum[r] - high);
            maximum[r] = high;
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < kKeyFrags; ++j) {
                Fragment p;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p[i] = exp2_value<NativeExp>(scores[r][j][i] - high);
                    sum += p[i];
                }
                probability[r][j] = pack(p);
            }
            sum = (sum + shuffle(sum, lane ^ 16)) + (shuffle(sum, lane ^ 32) + shuffle(sum, lane ^ 48));
            denom[r] = fmaf(denom[r], weight, sum);
            #pragma unroll
            for (int f = 0; f < kFragments; ++f) acc[r][f] *= weight;
        }

        #pragma unroll
        for (int outer = 0; outer < (Interleave ? kKeyFrags : kFragments); ++outer) {
            #pragma unroll
            for (int inner = 0; inner < (Interleave ? kFragments : kKeyFrags); ++inner) {
                const int j = Interleave ? outer : inner;
                const int f = Interleave ? inner : outer;
                const int out_col = f * kMatrix + col;
                const int local = j * kMatrix + group;
                uint64_t value;
                if constexpr (TransposeV || PackedV) {
                    value = *reinterpret_cast<const uint64_t*>(values + ((j * 4 + group) * kWidth + out_col) * 4);
                } else {
                    value = pack(values[lds_index(local, out_col)], values[lds_index(local + 4, out_col)],
                                 values[lds_index(local + 8, out_col)], values[lds_index(local + 12, out_col)]);
                }
                #pragma unroll
                for (int r = 0; r < QueriesPerWave; ++r)
                    acc[r][f] = mmac(probability[r][j], value, acc[r][f]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < QueriesPerWave; ++r) {
        const int row = first_q + r * Waves * kMatrix;
        if (row < s.length) {
            const float inv = denom[r] > 0 ? 1.0f / denom[r] : 0.0f;
            #pragma unroll
            for (int f = 0; f < kFragments; ++f) {
                auto* dst = output + (row * s.heads + head) * kWidth + f * kMatrix + group;
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[4 * i] = bf16_rne(acc[r][f][i] * inv);
            }
        }
    }
    return;
}

// Pack all values once per layer, instead of transposing the same V block
// in each query CTA. The four keys in a lane's PV operand are four apart.
__global__ void pack_values(const uint16_t* __restrict__ src,
                            uint16_t* __restrict__ dst, Shape s) {
    const int head = blockIdx.y;
    const int block = blockIdx.x;
    const int group = threadIdx.x / 16;
    const int feature = (threadIdx.x % 16) * 8;
    const int first = block * kKeys + (group / 4) * 16 + group % 4;
    PackedPair rows[4]{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int token = first + k * 4;
        if (token < s.length) {
            const auto* input = reinterpret_cast<const uint4*>(src + token*s.v_stride + head*s.v_head + feature);
            rows[k] = __builtin_bit_cast(PackedPair, *input);
        }
    }
    const int padded_blocks = (s.length + kKeys - 1) / kKeys;
    auto* out = reinterpret_cast<uint64_t*>(dst) + ((head * padded_blocks + block) * 16 + group) * kWidth + feature;
    #pragma unroll
    for (int f = 0; f < 8; ++f) {
        const int shift = (f % 4) * 16;
        const int chunk = f / 4;
        out[f] = pack(static_cast<uint16_t>(rows[0][chunk] >> shift),
                      static_cast<uint16_t>(rows[1][chunk] >> shift),
                      static_cast<uint16_t>(rows[2][chunk] >> shift),
                      static_cast<uint16_t>(rows[3][chunk] >> shift));
    }
    return;
}

template<int Waves, int Queries, bool TransposeV, bool HeadFirst, bool Interleave, bool NativeExp, bool PackedV>
void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, const int* offsets,
            const int* counts, uint16_t* out, Shape shape, hipStream_t stream, uint16_t* packed_v) {
    if constexpr (PackedV) {
        const dim3 blocks((shape.length + 63) / 64, shape.heads);
        pack_values<<<blocks,256,0,stream>>>(v, packed_v, shape);
        v = packed_v;
    }
    constexpr int tile = Waves * Queries * kMatrix;
    const int queries = (shape.length + tile - 1) / tile;
    const dim3 grid = HeadFirst ? dim3(shape.heads, queries) : dim3(queries, shape.heads);
    if (shape.length % kKeys) {
        sparse_attn<Waves, Queries, true, TransposeV, HeadFirst, Interleave, NativeExp, PackedV><<<grid, Waves*kWave, 0, stream>>>(
            q, k, v, offsets, counts, out, shape);
    } else {
        sparse_attn<Waves, Queries, false, TransposeV, HeadFirst, Interleave, NativeExp, PackedV><<<grid, Waves*kWave, 0, stream>>>(
            q, k, v, offsets, counts, out, shape);
    }
    return;
}
}  // namespace

extern "C" int bw_sparse_hip_forward(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const int* offsets,
    const int* counts, uint16_t* out, const Shape* shape, void* stream, int config, uint16_t* scratch
) {
    auto hstream = static_cast<hipStream_t>(stream);
    switch (config) {
        case 0: launch<4, 2, false, false, false, false, false>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 1: launch<4, 2, false, false, false, true, false>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 2: launch<4, 2, false, false, true, false, false>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 3: launch<4, 2, false, false, true, true, false>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 4: launch<8, 1, false, false, true, false, false>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 5: launch<4, 2, false, true, true, false, false>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 6: launch<4, 2, false, false, true, false, true>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        case 7: launch<4, 2, false, false, true, true, true>(q,k,v,offsets,counts,out,*shape,hstream,scratch); break;
        default: return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}
