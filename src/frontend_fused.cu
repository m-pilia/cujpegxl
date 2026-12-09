// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "frontend_fused.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <variant>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "adaptive_quant_impl.cuh"
#include "dct_impl.cuh"
#include "dct_mma_impl.cuh"
#include "dequant_weight_pairs.h"
#include "frontend_source.cuh"
#include "gaborish.h"
#include "gpu_arch.h"
#include "quant_calibration.h"
#include "transform_select_impl.cuh"
#include "vardct_layout.h"
#include "warp_scan.cuh"

namespace cujpegxl {
namespace {

// Tile geometry: one CUDA block processes TB x TB image blocks. The shared XYB
// region carries the two-pixel halo required by gaborish. The pre-erosion map is
// at 4x-subsampled resolution (CELLS x CELLS cells).
constexpr int HALO = 2;
constexpr int TB = 4;
constexpr int TILE_PX = TB * 8;
constexpr int PAD = TILE_PX + 2 * HALO;
constexpr int CELLS = 2 * TB;
constexpr int TILE_SAMPLES = TILE_PX * TILE_PX;
// The DCT horizontal pass has the lanes of a warp read different tile rows at
// the same column; the odd row stride maps them to distinct shared-memory banks.
constexpr int TILE_STRIDE = TILE_PX + 1;
constexpr int TILE_FLOATS = TILE_PX * TILE_STRIDE;
constexpr int PAD_SAMPLES = PAD * PAD;
constexpr int FRONTEND_THREADS = 256;
// The load and the pre-erosion take one tile column per lane; the pre-erosion
// one cell row per warp.
static_assert(FRONTEND_THREADS == 32 * CELLS && TILE_PX == 32);
constexpr int HALO_COLUMN_SAMPLES = 2 * HALO * PAD;
static_assert(HALO_COLUMN_SAMPLES <= FRONTEND_THREADS);
// The raw X and B planes stay resident from the load to the X/B gaborish at
// RESIDENT_X_B_OFFSET; the buffers local to each phase lie below them. With
// HALF2_FRONTEND they are one plane of half2 (X, B) pairs.
constexpr std::size_t LOAD_AQ_LOCAL_PEAK =
    TILE_FLOATS + PAD_SAMPLES + 2 * CELLS * CELLS + 6 * TB * TB;
// The selection's horizontal-pass rows of each candidate size N start at sharp
// Y, which they overlap, with vector v at v * (N + 1): the lanes of a warp
// reading consecutive vectors hit distinct banks. With DCT_MMA, the candidates'
// coefficients are staged after sharp Y instead (see stage_index). The
// quantization products follow (see init_quant_products), then the selection
// words: the 8x8 and 16x16 costs, the 32x32 partial distortions and rates, and
// the region layout.
constexpr int SELECT_ROWS16_OFFSET = 32 * (32 + 1);
constexpr int SELECT_ROWS8_OFFSET = SELECT_ROWS16_OFFSET + 64 * (16 + 1);
constexpr int QUANT_PRODUCTS_OFFSET = SELECT_ROWS8_OFFSET + 128 * (8 + 1);
// The products are filled at the kernel's start, so they lie above the load
// and AQ buffers.
static_assert(QUANT_PRODUCTS_OFFSET % 2 == 0 && QUANT_PRODUCTS_OFFSET >= LOAD_AQ_LOCAL_PEAK);
constexpr int QUANT_PRODUCTS_SIDE = 9;
constexpr int SELECT_WORDS_OFFSET =
    QUANT_PRODUCTS_OFFSET + 2 * QUANT_PRODUCTS_SIDE * QUANT_PRODUCTS_SIDE;
constexpr std::size_t SELECT_WORDS = 16 + 4 + 2 * 2 + 1;
constexpr std::size_t REGION_LOCAL_PEAK = SELECT_WORDS_OFFSET + SELECT_WORDS;
// The X/B horizontal-pass rows and coefficients, padded by region_row_index.
constexpr int REGION_ROWS_FLOATS = TILE_SAMPLES + TILE_SAMPLES / 32;
constexpr std::size_t RESIDENT_X_B_OFFSET = std::max(LOAD_AQ_LOCAL_PEAK, REGION_LOCAL_PEAK);
// The X/B pass holds sharp X and B below the raw planes, its horizontal-pass
// rows in the raw planes once gaborish has consumed them, and its coefficients
// in the sharp planes once the horizontal pass has consumed those.
// Warps that pair X and B lanes read distinct banks: the horizontal pass reads
// 16 consecutive rows per channel, so sharp B starts 16 banks after sharp X;
// the DCT16 vertical pass reads and writes 16 vectors per channel on 16 banks
// with a gap of 8 after each 8, so the B rows and coefficients start 8 (mod 16)
// banks after the X ones.
constexpr std::size_t SHARP_B_OFFSET = TILE_FLOATS + 16;
static_assert(SHARP_B_OFFSET % 32 == 16 && SHARP_B_OFFSET + TILE_FLOATS <= RESIDENT_X_B_OFFSET);
constexpr int ROWS_B_SKEW = 8;
static_assert((PAD_SAMPLES + ROWS_B_SKEW) % 16 == 8);
static_assert(REGION_ROWS_FLOATS + ROWS_B_SKEW <= PAD_SAMPLES);
constexpr std::size_t COEFFS_B_OFFSET = SHARP_B_OFFSET + 8;
static_assert(COEFFS_B_OFFSET % 16 == 8 && REGION_ROWS_FLOATS <= SHARP_B_OFFSET &&
              COEFFS_B_OFFSET + REGION_ROWS_FLOATS <= RESIDENT_X_B_OFFSET);
constexpr std::size_t WORKSPACE_FLOATS = RESIDENT_X_B_OFFSET + 2 * PAD_SAMPLES;
constexpr std::size_t WORKSPACE_BYTES = WORKSPACE_FLOATS * sizeof(float);
// Resident blocks per SM. sm_61 has 96 KB of shared memory per SM, and 4 blocks
// leave 64 registers per thread. sm_87 has 164 KB, minus 1 KB reserved per
// block, and 6 blocks fill its 48 warps and leave 40 registers per thread.
constexpr PerArch<int> FRONTEND_BLOCKS_PER_SM{.default_entry = 4, .sm87 = 6};
static_assert(FRONTEND_BLOCKS_PER_SM.default_entry * WORKSPACE_BYTES <= 96 * 1024);
static_assert(FRONTEND_BLOCKS_PER_SM.sm87 * (WORKSPACE_BYTES + 1024) <= 164 * 1024);

// Loads the N floats at `src` and computes F of their 1D DCT frequencies (N
// times A, see dct_impl.cuh) into out[i], frequency i * N / F + part: all of
// them, or for F = N / 2 the even (part 0) or odd (part 1) ones.
template <int N, int F, int SIZE>
__device__ __forceinline__ void dct_vector(const float* __restrict__ src, int part,
                                           float (&out)[SIZE]) {
    static_assert((F == N || 2 * F == N) && F <= SIZE);
    float in[N];
#pragma unroll
    for (int t{0}; t < N; ++t) {
        in[t] = src[t];
    }
    float freqs[F];
    if constexpr (F == N) {
        dct1d(in);
#pragma unroll
        for (int i{0}; i < F; ++i) {
            freqs[i] = in[i];
        }
    } else if (part == 0) {
        dct1d_even(in, freqs);
    } else {
        dct1d_odd(in, freqs);
    }
#pragma unroll
    for (int i{0}; i < F; ++i) {
        out[i] = freqs[i];
    }
}

// Sum over aligned groups of G lanes, valid on every lane.
template <int G>
__device__ inline float lane_group_sum(float v) {
#pragma unroll
    for (int off{1}; off < G; off <<= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// FuzzyErosion of all pre-erosion cells by one warp: the weighted sum of the
// four smallest values in each cell's 3x3 neighbourhood, clamped to the tile
// (the seam approximation). Lane l takes the cells of column l % CELLS in rows
// l / CELLS and l / CELLS + CELLS / 2.
__device__ void erode_cells(const float* __restrict__ pre, float* __restrict__ eroded, int lane,
                            float km0, float km1, float km2, float km3) {
    static_assert(CELLS * CELLS == 2 * 32);
    const int cx{lane % CELLS};
    const int columns[3]{max(cx - 1, 0), cx, min(cx + 1, CELLS - 1)};
#pragma unroll
    for (int half{0}; half < 2; ++half) {
        const int cy{lane / CELLS + half * CELLS / 2};
        const int rows[3]{max(cy - 1, 0) * CELLS, cy * CELLS, min(cy + 1, CELLS - 1) * CELLS};
        float v[9];
#pragma unroll
        for (int k{0}; k < 9; ++k) {
            v[k] = pre[rows[k / 3] + columns[k % 3]];
        }
        float m0{v[0]};
        float m1{v[1]};
        float m2{v[2]};
        float m3{v[3]};
        compare_swap(m0, m1);
        compare_swap(m2, m3);
        compare_swap(m0, m2);
        compare_swap(m1, m3);
        compare_swap(m1, m2);
#pragma unroll
        for (int k{4}; k < 9; ++k) {
            insert_min4(v[k], m0, m1, m2, m3);
        }
        eroded[cy * CELLS + cx] = km0 * m0 + km1 * m1 + km2 * m2 + km3 * m3;
    }
}

// Each thread filters a strip of GAB_STRIP_ROWS outputs in one column, reading
// each input row of its footprint from shared memory once and reducing it to the
// centre and the sums of its horizontal neighbours at distance 1 (near) and
// 2 (far), which serve every output the row contributes to.
constexpr int GAB_STRIP_ROWS{TILE_SAMPLES / FRONTEND_THREADS};
static_assert(GAB_STRIP_ROWS * FRONTEND_THREADS == TILE_SAMPLES);

template <typename T>
__device__ __forceinline__ T gaborish_weight(float w) {
    if constexpr (std::is_same_v<T, __half2>) {
        return __float2half2_rn(w);
    } else {
        return w;
    }
}

// Filters the padded plane `in` of floats, or of half2 channel pairs, and
// passes each output with its tile index to store(index, value).
template <typename T, typename Store>
__device__ void gaborish_tile(const T* __restrict__ in, int tid, Store store) {
    constexpr int ROWS{GAB_STRIP_ROWS + 2 * HALO};
    const int x0{tid % TILE_PX};
    const int y0{tid / TILE_PX * GAB_STRIP_ROWS};
    T centre[ROWS];
    T near[ROWS];
    T far[ROWS];
#pragma unroll
    for (int r{0}; r < ROWS; ++r) {
        const T* row{in + (y0 + r) * PAD + x0 + HALO};
        centre[r] = row[0];
        near[r] = row[-1] + row[1];
        far[r] = row[-2] + row[2];
    }
#pragma unroll
    for (int k{0}; k < GAB_STRIP_ROWS; ++k) {
        const int j{k + HALO};
        const T e{near[j] + (centre[j - 1] + centre[j + 1])};
        const T r2{far[j] + (centre[j - 2] + centre[j + 2])};
        const T dg{near[j - 1] + near[j + 1]};
        const T l8{(far[j - 1] + far[j + 1]) + (near[j - 2] + near[j + 2])};
        const T d4{far[j - 2] + far[j + 2]};
        store((y0 + k) * TILE_STRIDE + x0,
              gaborish_weight<T>(GAB_WC) * centre[j] + gaborish_weight<T>(GAB_WR) * e +
                  gaborish_weight<T>(GAB_WR2) * r2 + gaborish_weight<T>(GAB_WD) * dg +
                  gaborish_weight<T>(GAB_WL) * l8 + gaborish_weight<T>(GAB_WD2) * d4);
    }
}

// quant_products[9 sy + sx] = (qgsf / w, w / qgsf) for the Y DCT8 weight w of
// position (min(sx, 7), min(sy, 7)), so that the unclamped nearest DCT8
// positions of every candidate size index it directly: the lanes of a warp
// reading distinct sx of one sy hit distinct banks.
__device__ inline void init_quant_products(float2* __restrict__ quant_products, float qgsf,
                                           int tid) {
    if (tid < QUANT_PRODUCTS_SIDE * QUANT_PRODUCTS_SIDE) {
        const int sx{min(tid % QUANT_PRODUCTS_SIDE, 7)};
        const int sy{min(tid / QUANT_PRODUCTS_SIDE, 7)};
        const DequantWeightPair w{DCT8_DEQUANT_PAIRS.w[1][sx * 8 + sy]};
        quant_products[tid] = make_float2(qgsf * w.inv_weight, w.weight / qgsf);
    }
}

// The quant_products entry of coefficient (fx, fy) of a side-n transform: its
// nearest DCT8 position, ties away from zero.
constexpr int quant_products_entry(int n, int fx, int fy) {
    return QUANT_PRODUCTS_SIDE * ((fy * 8 + n / 2) / n) + (fx * 8 + n / 2) / n;
}

// Whether coefficient (fx, fy) of a side-n transform is in its LLF corner, which
// the candidate costs exclude.
constexpr bool in_llf(int n, int fx, int fy) {
    return fx < n / 8 && fy < n / 8;
}

// Rate-distortion contribution of one Y candidate coefficient quantized with the
// products of its nearest DCT8 weight.
__device__ inline void accumulate_coeff_cost(float coeff, float2 products, float& dist,
                                             float& rate) {
    const float q{rintf(coeff * products.x)};
    const float err{fmaf(q, products.y, -coeff)};
    dist += err * err;
    // The lg2 operand is at least 1, so flushing does not apply.
    rate += q == 0.0f ? 0.0f : 1.0f + __nvvm_lg2_approx_ftz_f(1.0f + fabsf(q));
}

__device__ inline float candidate_cost(int n, float dist, float rate, float lambda) {
    return static_cast<float>(n * n) * dist + lambda * (rate + TRANSFORM_SIGNALING_BITS);
}

constexpr std::uint32_t WHOLE32_LAYOUT{0x20202020u};

__device__ inline int quadrant_side(std::uint32_t layout, int q) {
    return static_cast<int>((layout >> (8 * q)) & 0xffu);
}

// The halves are stored as packed words: an aggregate of __half2 would be
// assigned member by member, one 32-bit store each.
__device__ inline void store_half8(__half* dst, const float* v) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(pack_half2(v[0], v[1]), pack_half2(v[2], v[3]),
                                                pack_half2(v[4], v[5]), pack_half2(v[6], v[7]));
}

__device__ inline void store_half4(__half* dst, const float* v) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(pack_half2(v[0], v[1]), pack_half2(v[2], v[3]));
}

// With fp16_math, the 32x32 Y candidate and the X and B transforms run on the
// tensor cores (dct_mma_impl.cuh).
constexpr bool DCT_MMA{COMPILED_FP16_MATH};
// With fp16_math, parts of the adaptive quantization and the X/B gaborish run
// in half2 arithmetic, whose throughput on sm_61 is 1/64 of FP32.
constexpr bool HALF2_FRONTEND{COMPILED_FP16_MATH};

// A pixel's adaptive quantization modulation terms, or their sums over pixels.
struct AqTerms {
    float hf;
    float gamma;
    float blue;
};

__device__ inline AqTerms add_terms(AqTerms a, AqTerms b) {
    return {__fadd_rn(a.hf, b.hf), __fadd_rn(a.gamma, b.gamma), __fadd_rn(a.blue, b.blue)};
}

// The terms of a pixel with luma y and chroma xb, given the luma of its right
// and lower neighbours, which count only inside the pixel's block.
__device__ inline AqTerms aq_pixel_terms(float y, float2 xb, float right, float below,
                                         bool has_right, bool has_below) {
    constexpr float valmin{0.0206f};
    float hf{0.0f};
    if (has_right) {
        hf += fminf(valmin, fabsf(y - right));
    }
    if (has_below) {
        hf += fminf(valmin, fabsf(y - below));
    }

    constexpr float kBias{0.16f};
    const float iny{y + kBias};
    const float gamma{HALF2_FRONTEND ? inverse_ratio_cbrt_gamma_sum(iny - xb.x, iny + xb.x)
                                     : ratio_cbrt_gamma<true>(iny - xb.x) +
                                           ratio_cbrt_gamma<true>(iny + xb.x)};

    constexpr float kLimit{0.027121074570634722f};
    constexpr float kOffset{0.084381641171960495f};
    const float pye{y + kOffset + fabsf(xb.x)};
    const float blue{xb.y > pye ? fminf(xb.y - pye, kLimit) : 0.0f};
    return {hf, gamma, blue};
}

// Sums of t.hf, t.gamma and t.blue over each aligned group of 8 lanes as one
// reduce-scatter: the result is the hf sum on the group's lane 0, the gamma sum
// on lane 2 and the blue sum on lane 4. Each sum pairs lanes like a halving tree
// v[i] += v[i + s] for s = 4..1 (xor partners form the same pairs, and the adds
// are commutative and non-contractible), so callers can reproduce a
// shared-memory tree reduction bit for bit.
__device__ inline float lane_group8_sum3(AqTerms t, int lane) {
    // At s = 4 the lower half keeps hf and the upper half blue, while gamma is
    // summed on every lane; at s = 2 the lanes with bit 1 set take over gamma.
    const bool upper{(lane & 4) != 0};
    float v{
        __fadd_rn(upper ? t.blue : t.hf, __shfl_xor_sync(0xffffffffu, upper ? t.hf : t.blue, 4))};
    const float gamma{__fadd_rn(t.gamma, __shfl_xor_sync(0xffffffffu, t.gamma, 4))};
    const bool keeps_gamma{(lane & 2) != 0};
    v = __fadd_rn(keeps_gamma ? gamma : v,
                  __shfl_xor_sync(0xffffffffu, keeps_gamma ? v : gamma, 2));
    return __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
}

// Not const: a const table is placed in the constant bank, whose loads
// serialize over the lanes' distinct addresses.
[[maybe_unused]] __device__ Dct32MmaBasis DCT32_BASIS{DCT32_MMA_BASIS};
// The region transform bases of DCT16 (0) and DCT8 (1) quadrants.
[[maybe_unused]] __device__ RegionMmaBasis REGION_BASES[2]{REGION_MMA_BASIS_DCT16,
                                                           REGION_MMA_BASIS_DCT8};

// Entry of coefficient (fx, fy) of the side-n transforms of a quadrant, relative
// to the quadrant's first entry: for DCT8s, frequency (fx % 8, fy % 8) of block
// (fx / 8, fy / 8).
constexpr int quadrant_entry(int n, int fx, int fy) {
    return n == 16 ? 16 * fx + fy : 64 * (2 * (fy / 8) + fx / 8) + 8 * (fx % 8) + fy % 8;
}

// Whether index(a, lane, i) = index(a, lane, 0) + index(0, 0, i) for every
// a < A, lane and i < I: a lane's accesses then take one base address and
// immediate offsets.
template <int A, int I, typename Index>
constexpr bool splits_into_base_and_offsets(Index index) {
    for (int a{0}; a < A; ++a) {
        for (int lane{0}; lane < 32; ++lane) {
            for (int i{0}; i < I; ++i) {
                if (index(a, lane, i) != index(a, lane, 0) + index(0, 0, i)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Whether the 32 lanes' accesses to the halves at index(a, lane, i) hit
// distinct shared-memory banks or share words, for every a < A and i < I.
template <int A, int I, typename Index>
constexpr bool half_accesses_conflict_free(Index index) {
    for (int a{0}; a < A; ++a) {
        for (int i{0}; i < I; ++i) {
            for (int l1{0}; l1 < 32; ++l1) {
                for (int l2{0}; l2 < l1; ++l2) {
                    const int w1{index(a, l1, i) / 2};
                    const int w2{index(a, l2, i) / 2};
                    if (w1 != w2 && w1 % 32 == w2 % 32) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// With DCT_MMA, each candidate size's Y coefficients are staged as halves in
// its buffer, entry e of the region layout (quadrant_entry, quadrant q from
// 256 q; a DCT32 at 32 fx + fy) at half stage_index(e), so that eight entries
// from a multiple of 8 are one aligned 16-byte load.
constexpr int stage_index(int e) {
    return e + 8 * (e / 64);
}

constexpr int STAGE_FLOATS{stage_index(TILE_SAMPLES) / 2};
constexpr int STAGE8_OFFSET{TILE_FLOATS};
constexpr int STAGE16_OFFSET{STAGE8_OFFSET + STAGE_FLOATS};
constexpr int STAGE32_OFFSET{STAGE16_OFFSET + STAGE_FLOATS};
static_assert(STAGE8_OFFSET % 4 == 0 && STAGE_FLOATS % 4 == 0 &&
              STAGE32_OFFSET + STAGE_FLOATS <= QUANT_PRODUCTS_OFFSET);

// Staging index of y[i] of lane `lane`: of the side-N region transform of
// quadrant q, or of 32x32 warp half `part`.
template <int N>
constexpr int quadrant_stage_index(int q, int lane, int i) {
    return stage_index(256 * q +
                       quadrant_entry(N, region_mma_fx(N, lane, i), region_mma_fy(N, lane, i)));
}

constexpr int whole32_stage_index(int part, int lane, int i) {
    return stage_index(32 * dct32_mma_fx(lane, i) + dct32_mma_fy(part, lane, i));
}

static_assert(splits_into_base_and_offsets<4, 8>(quadrant_stage_index<8>) &&
              half_accesses_conflict_free<4, 8>(quadrant_stage_index<8>));
static_assert(splits_into_base_and_offsets<4, 8>(quadrant_stage_index<16>) &&
              half_accesses_conflict_free<4, 8>(quadrant_stage_index<16>));
static_assert(splits_into_base_and_offsets<2, 16>(whole32_stage_index) &&
              half_accesses_conflict_free<2, 16>(whole32_stage_index));

// The quant_products entry of y[i] of lane `lane` of a side-N region transform.
template <int N>
constexpr int region_products_index(int, int lane, int i) {
    return quant_products_entry(N, region_mma_fx(N, lane, i) % N, region_mma_fy(N, lane, i) % N);
}

static_assert(splits_into_base_and_offsets<1, 8>(region_products_index<8>));
static_assert(splits_into_base_and_offsets<1, 8>(region_products_index<16>));

// lanes[i]: the lanes whose y[i] of a side-N region transform lies in the LLF
// corner of its transform.
struct RegionLlfLanes {
    std::uint32_t lanes[8];
};

template <int N>
constexpr RegionLlfLanes make_region_llf_lanes() {
    RegionLlfLanes llf{};
    for (int i{0}; i < 8; ++i) {
        for (int lane{0}; lane < 32; ++lane) {
            if (in_llf(N, region_mma_fx(N, lane, i) % N, region_mma_fy(N, lane, i) % N)) {
                llf.lanes[i] |= 1u << lane;
            }
        }
    }
    return llf;
}

template <int N>
inline constexpr RegionLlfLanes REGION_LLF_LANES{make_region_llf_lanes<N>()};

// Full-warp sums of v[0], ..., v[V - 1] as one reduce-scatter: returns on lane
// l the sum of v[l / (32 / V)]. Each halving step keeps the half of the values
// selected by the lane's next bit and adds the partner's copy of that half.
template <int V>
__device__ __forceinline__ float warp_reduce_scatter(float (&v)[V], int lane) {
    static_assert(V >= 1 && V <= 32 && (V & (V - 1)) == 0);
#pragma unroll
    for (int step{1}; step < V; step *= 2) {
        const int h{V / (2 * step)};
        const int off{16 / step};
        const bool upper{(lane & off) != 0};
#pragma unroll
        for (int k{0}; k < h; ++k) {
            // Loaded first: a conditional between the elements themselves
            // would select their addresses and place v in local memory.
            const float lo{v[k]};
            const float hi{v[h + k]};
            v[k] = (upper ? hi : lo) + __shfl_xor_sync(0xffffffffu, upper ? lo : hi, off);
        }
    }
    float sum{v[0]};
#pragma unroll
    for (int off{16 / V}; off > 0; off /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    return sum;
}

constexpr float INF_COST{1.0e30f};

// The selection words: the 8x8 costs of quadrant q in cost8[4 q + 2 dy + dx],
// the 16x16 costs, the 32x32 partial distortions and rates of the two warp
// halves, and the region layout.
struct SelectWords {
    float* cost8;
    float* cost16;
    float* dist32;
    float* rate32;
    std::uint32_t* layout;
};

__device__ inline SelectWords select_words(float* select) {
    float* cost8{select + SELECT_WORDS_OFFSET};
    float* cost16{cost8 + 16};
    float* dist32{cost16 + 4};
    float* rate32{dist32 + 2};
    return {cost8, cost16, dist32, rate32, reinterpret_cast<std::uint32_t*>(rate32 + 2)};
}

// The side-N candidates of Y quadrant q on the tensor cores, from the operands
// of region_mma_operands: stages their coefficients and writes their costs.
template <int N>
__device__ __forceinline__ void quadrant_candidates_mma(const std::uint32_t (&x_ops)[4],
                                                        float offset, int q, int lane,
                                                        const float2* __restrict__ quant_products,
                                                        float* __restrict__ select,
                                                        const SelectWords& words, int tile_bw,
                                                        int tile_bh, float lambda) {
    // The DCT8 blocks 2 dy + dx, or the one DCT16.
    constexpr int TRANSFORMS{N == 8 ? 4 : 1};
    float y[8];
    region_mma_from_operands(REGION_BASES[N == 16 ? 0 : 1], N, x_ops, offset, lane, y);
    __half* stage{reinterpret_cast<__half*>(select + (N == 8 ? STAGE8_OFFSET : STAGE16_OFFSET)) +
                  quadrant_stage_index<N>(q, lane, 0)};
    const float2* products{quant_products + region_products_index<N>(0, lane, 0)};
    float sums[2 * TRANSFORMS]{};
#pragma unroll
    for (int i{0}; i < 8; ++i) {
        stage[quadrant_stage_index<N>(0, 0, i)] = __float2half_rn(y[i]);
        const int t{N == 8 ? 2 * (region_mma_fy(8, 0, i) / 8) + region_mma_fx(8, 0, i) / 8 : 0};
        // A zero coefficient adds nothing, which excludes the LLF corner.
        const bool llf{(REGION_LLF_LANES<N>.lanes[i] >> lane & 1u) != 0};
        accumulate_coeff_cost(llf ? 0.0f : y[i], products[region_products_index<N>(0, 0, i)],
                              sums[t], sums[TRANSFORMS + t]);
    }
    // Lanes 32 / (2 TRANSFORMS) apart hold the distortions of consecutive
    // transforms, lanes 16 apart a transform's distortion and rate.
    const float dist{warp_reduce_scatter(sums, lane)};
    const float rate{__shfl_xor_sync(0xffffffffu, dist, 16)};
    constexpr int LANES_PER_SUM{32 / (2 * TRANSFORMS)};
    if (lane < 16 && lane % LANES_PER_SUM == 0) {
        const int t{lane / LANES_PER_SUM};
        const int bx{2 * (q % 2) + (N == 8 ? t % 2 : 0)};
        const int by{2 * (q / 2) + (N == 8 ? t / 2 : 0)};
        const bool fits{bx + N / 8 <= tile_bw && by + N / 8 <= tile_bh};
        float* cost{N == 8 ? words.cost8 + 4 * q + t : words.cost16 + q};
        *cost = fits ? candidate_cost(N, dist, rate, lambda) : INF_COST;
    }
}

// The candidates on the tensor cores: warp w < 4 takes quadrant w at both sizes
// from one operand load, warps 6-7 the 32x32 coefficient rows fy in
// [16 (w - 6), 16 (w - 6) + 16). Each stages its coefficients and writes its
// costs.
[[maybe_unused]] __device__ __forceinline__ void select_candidates_mma(float* __restrict__ select,
                                                                       const SelectWords& words,
                                                                       int tile_bw, int tile_bh,
                                                                       float lambda, int warp,
                                                                       int lane) {
    const float* sharp_y{select};
    const float2* quant_products{reinterpret_cast<const float2*>(select + QUANT_PRODUCTS_OFFSET)};
    if (warp < 4) {
        std::uint32_t x_ops[4];
        const float offset{region_mma_operands(
            sharp_y + 16 * (warp / 2) * TILE_STRIDE + 16 * (warp % 2), TILE_STRIDE, lane, x_ops)};
        quadrant_candidates_mma<8>(x_ops, offset, warp, lane, quant_products, select, words,
                                   tile_bw, tile_bh, lambda);
        quadrant_candidates_mma<16>(x_ops, offset, warp, lane, quant_products, select, words,
                                    tile_bw, tile_bh, lambda);
    } else if (warp >= 6) {
        const int part{warp - 6};
        std::uint32_t u[2][4];
        const float offset{dct32_mma_vertical(DCT32_BASIS, sharp_y, TILE_STRIDE, part, lane, u)};
        float c[16];
        dct32_mma_horizontal(DCT32_BASIS, u, part, lane, offset, c);
        __half* stage{reinterpret_cast<__half*>(select + STAGE32_OFFSET) +
                      whole32_stage_index(part, lane, 0)};
        float dist{0.0f};
        float rate{0.0f};
#pragma unroll
        for (int m{0}; m < 16; ++m) {
            stage[whole32_stage_index(0, 0, m)] = __float2half_rn(c[m]);
            const int fx{dct32_mma_fx(lane, m)};
            const int fy{dct32_mma_fy(part, lane, m)};
            if (!in_llf(32, fx, fy)) {
                accumulate_coeff_cost(c[m], quant_products[quant_products_entry(32, fx, fy)], dist,
                                      rate);
            }
        }
        dist = lane_group_sum<32>(dist);
        rate = lane_group_sum<32>(rate);
        if (lane == 0) {
            words.dist32[part] = dist;
            words.rate32[part] = rate;
        }
    }
}

// The candidates with butterfly DCTs. Each warp takes one candidate size: warps
// 0-3 the 8x8 candidates of tile column block w, warps 4-5 the 16x16
// candidates of tile column half w - 4, warps 6-7 the even and odd frequencies
// of the 32x32 candidate. A lane transforms one N-vector per pass: a tile row,
// then the rows of one fx, whose coefficients it keeps in c: (fx, fy) in
// c[fy], or c[m] for fy = 2 m + w - 6 of the 32x32 candidate.
[[maybe_unused]] __device__ __forceinline__ void select_candidates_butterfly(
    float* __restrict__ select, const SelectWords& words, int tile_bw, int tile_bh, float lambda,
    int warp, int lane, float (&c)[16]) {
    const float* sharp_y{select};
    float* rows32{select};
    float* rows16{select + SELECT_ROWS16_OFFSET};
    float* rows8{select + SELECT_ROWS8_OFFSET};
    const float2* quant_products{reinterpret_cast<const float2*>(select + QUANT_PRODUCTS_OFFSET)};
    const int part32{warp - 6};

    // Horizontal pass, lane r on tile row r. Rows32 overlaps sharp Y, so the
    // rows are stored once every warp has loaded its pixels.
    float h[16];
    const float* pixel_row{sharp_y + lane * TILE_STRIDE};
    if (warp < 4) {
        dct_vector<8, 8>(pixel_row + 8 * warp, 0, h);
    } else if (warp < 6) {
        dct_vector<16, 16>(pixel_row + 16 * (warp - 4), 0, h);
    } else {
        dct_vector<32, 16>(pixel_row, part32, h);
    }
    __syncthreads();
    // Vector (4 cb + rb) * 8 + fx of rows8 holds frequency fx of the rows of
    // 8x8 block (cb, rb), vector (2 ch + rb) * 16 + fx of rows16 that of 16x16
    // block (ch, rb), and vector fx of rows32 that of the tile.
    if (warp < 4) {
        float* dst{rows8 + (4 * warp + lane / 8) * 8 * 9 + lane % 8};
#pragma unroll
        for (int fx{0}; fx < 8; ++fx) {
            dst[fx * 9] = h[fx];
        }
    } else if (warp < 6) {
        float* dst{rows16 + (2 * (warp - 4) + lane / 16) * 16 * 17 + lane % 16};
#pragma unroll
        for (int fx{0}; fx < 16; ++fx) {
            dst[fx * 17] = h[fx];
        }
    } else {
#pragma unroll
        for (int m{0}; m < 16; ++m) {
            rows32[(2 * m + part32) * 33 + lane] = h[m];
        }
    }
    __syncthreads();

    // Vertical pass, lane v on vector 32 w + v of its size (w relative to the
    // first warp of that size), and the candidates' costs.
    if (warp < 4) {
        const int rb{lane / 8};
        const int fx{lane % 8};
        dct_vector<8, 8>(rows8 + (32 * warp + lane) * 9, 0, c);
        float dist{0.0f};
        float rate{0.0f};
#pragma unroll
        for (int fy{0}; fy < 8; ++fy) {
            c[fy] *= DCT2D_SCALE<8>;
            if (!in_llf(8, fx, fy)) {
                accumulate_coeff_cost(c[fy], quant_products[quant_products_entry(8, fx, fy)], dist,
                                      rate);
            }
        }
        dist = lane_group_sum<8>(dist);
        rate = lane_group_sum<8>(rate);
        const bool inside{warp < tile_bw && rb < tile_bh};
        if (fx == 0) {
            words.cost8[8 * (rb / 2) + 4 * (warp / 2) + 2 * (rb % 2) + warp % 2] =
                inside ? candidate_cost(8, dist, rate, lambda) : INF_COST;
        }
    } else if (warp < 6) {
        const int ch{warp - 4};
        const int rb{lane / 16};
        const int fx{lane % 16};
        dct_vector<16, 16>(rows16 + (32 * ch + lane) * 17, 0, c);
        float dist{0.0f};
        float rate{0.0f};
#pragma unroll
        for (int fy{0}; fy < 16; ++fy) {
            c[fy] *= DCT2D_SCALE<16>;
            if (!in_llf(16, fx, fy)) {
                accumulate_coeff_cost(c[fy], quant_products[quant_products_entry(16, fx, fy)], dist,
                                      rate);
            }
        }
        dist = lane_group_sum<16>(dist);
        rate = lane_group_sum<16>(rate);
        const bool fit16{2 * ch + 2 <= tile_bw && 2 * rb + 2 <= tile_bh};
        if (fx == 0) {
            words.cost16[2 * rb + ch] = fit16 ? candidate_cost(16, dist, rate, lambda) : INF_COST;
        }
    } else {
        dct_vector<32, 16>(rows32 + lane * 33, part32, c);
        float dist{0.0f};
        float rate{0.0f};
#pragma unroll
        for (int m{0}; m < 16; ++m) {
            c[m] *= DCT2D_SCALE<32>;
            const int fy{2 * m + part32};
            if (!in_llf(32, lane, fy)) {
                accumulate_coeff_cost(c[m], quant_products[quant_products_entry(32, lane, fy)],
                                      dist, rate);
            }
        }
        dist = lane_group_sum<32>(dist);
        rate = lane_group_sum<32>(rate);
        if (lane == 0) {
            words.dist32[part32] = dist;
            words.rate32[part32] = rate;
        }
    }
}

// Decides the region layout from the candidates' costs once every warp has
// written them, and writes each block's transform signal to acs. Byte q of the
// layout holds the side (8, 16 or 32) of the transforms covering quadrant q, or
// 0 if the quadrant lies outside the image.
__device__ __forceinline__ std::uint32_t decide_layout(const SelectWords& words, std::size_t rbx,
                                                       std::size_t rby, std::size_t bw, int tile_bw,
                                                       int tile_bh, float lambda,
                                                       std::int8_t* __restrict__ acs, int warp,
                                                       int lane) {
    const float* cost8{words.cost8};
    const float* cost16{words.cost16};
    const float* dist32{words.dist32};
    const float* rate32{words.rate32};
    std::uint32_t* layout_word{words.layout};
    __syncthreads();
    // Lane q < 4 of warp 0 decides quadrant q, whose 8x8 costs are cost8[4 q +
    // 2 dy + dx]; lane l < 16 then writes the signal of block (l % 4, l / 4).
    if (warp == 0 && lane < 16) {
        const int q{lane % 4};
        const int qbx{2 * (q % 2)};
        const int qby{2 * (q / 2)};
        float sum8{0.0f};
        bool any8{false};
        for (int dy{0}; dy < 2; ++dy) {
            for (int dx{0}; dx < 2; ++dx) {
                if (qbx + dx < tile_bw && qby + dy < tile_bh) {
                    sum8 += cost8[4 * q + 2 * dy + dx];
                    any8 = true;
                }
            }
        }
        const bool fit16{qbx + 2 <= tile_bw && qby + 2 <= tile_bh};
        const float c16{cost16[q]};
        int choice{0};
        float quadrant_cost{0.0f};
        if (any8) {
            if (fit16 && c16 <= sum8 + TRANSFORM_SELECT_SPLIT_EPS) {
                choice = 16;
                quadrant_cost = c16;
            } else {
                choice = 8;
                quadrant_cost = sum8;
            }
        }
        float split_cost{0.0f};
        std::uint32_t split_layout{0};
#pragma unroll
        for (int i{0}; i < 4; ++i) {
            split_cost += __shfl_sync(0xffffu, quadrant_cost, i);
            split_layout |= static_cast<std::uint32_t>(__shfl_sync(0xffffu, choice, i)) << (8 * i);
        }
        const bool fit32{tile_bw == TB && tile_bh == TB};
        const float cost32{
            candidate_cost(32, dist32[0] + dist32[1], rate32[0] + rate32[1], lambda)};
        const bool whole32{fit32 && cost32 <= split_cost + TRANSFORM_SELECT_SPLIT_EPS};
        const int dx{lane % 4};
        const int dy{lane / 4};
        const int side{whole32 ? 32 : quadrant_side(split_layout, 2 * (dy / 2) + dx / 2)};
        // The top-left block of a transform carries its side, the rest of its
        // footprint ACS_COVERED.
        if (side != 0 && dx < tile_bw && dy < tile_bh) {
            const int footprint_mask{side / 8 - 1};
            acs[(rby + static_cast<std::size_t>(dy)) * bw + rbx + static_cast<std::size_t>(dx)] =
                (dx & footprint_mask) == 0 && (dy & footprint_mask) == 0
                    ? static_cast<std::int8_t>(side)
                    : ACS_COVERED;
        }
        if (lane == 0) {
            *layout_word = whole32 ? WHOLE32_LAYOUT : split_layout;
        }
    }
    __syncthreads();
    return *layout_word;
}

// Stores the chosen staged Y coefficients: thread t < 128 the layout's entries
// [8 t, 8 t + 8).
[[maybe_unused]] __device__ __forceinline__ void store_staged_y(
    const float* __restrict__ select, std::uint32_t layout, std::size_t rbx, std::size_t rby,
    std::size_t bw, int tile_bw, int tile_bh, __half* __restrict__ y_plane, int tid) {
    if (tid >= 128) {
        return;
    }
    const int k{8 * tid};
    const int q{k / 256};
    const int n{layout == WHOLE32_LAYOUT ? 32 : quadrant_side(layout, q)};
    const int stage_offset{n == 8 ? STAGE8_OFFSET : n == 16 ? STAGE16_OFFSET : STAGE32_OFFSET};
    const uint4 halves{*reinterpret_cast<const uint4*>(
        reinterpret_cast<const __half*>(select + stage_offset) + stage_index(k))};
    const std::size_t qbx{rbx + 2 * static_cast<std::size_t>(q % 2)};
    const std::size_t qby{rby + 2 * static_cast<std::size_t>(q / 2)};
    const int block{(k % 256) / 64};
    if (n == 32) {
        *reinterpret_cast<uint4*>(
            y_plane + covered_plane_slot(32, rbx, rby, bw, static_cast<std::size_t>(k))) = halves;
    } else if (n == 16) {
        *reinterpret_cast<uint4*>(
            y_plane + covered_plane_slot(16, qbx, qby, bw, static_cast<std::size_t>(k % 256))) =
            halves;
    } else if (n == 8 && 2 * (q % 2) + block % 2 < tile_bw && 2 * (q / 2) + block / 2 < tile_bh) {
        *reinterpret_cast<uint4*>(y_plane +
                                  covered_plane_slot(8, qbx + static_cast<std::size_t>(block % 2),
                                                     qby + static_cast<std::size_t>(block / 2), bw,
                                                     static_cast<std::size_t>(k % 64))) = halves;
    }
}

// Stores the chosen Y coefficients of select_candidates_butterfly.
[[maybe_unused]] __device__ __forceinline__ void store_butterfly_y(
    float* __restrict__ select, std::uint32_t layout, std::size_t rbx, std::size_t rby,
    std::size_t bw, int tile_bw, int tile_bh, const float (&c)[16], __half* __restrict__ y_plane,
    int warp, int lane, int tid) {
    float* rows32{select};
    if (layout == WHOLE32_LAYOUT) {
        // Gathered in rows32 for coalesced stores, four per thread.
        if (warp >= 6) {
#pragma unroll
            for (int m{0}; m < 16; ++m) {
                rows32[lane * 33 + 2 * m + warp - 6] = c[m];
            }
        }
        __syncthreads();
        const int e{4 * tid};
        store_half4(y_plane + covered_plane_slot(32, rbx, rby, bw, static_cast<std::size_t>(e)),
                    rows32 + (e / 32) * 33 + e % 32);
    } else if (warp < 4) {
        const int rb{lane / 8};
        const int fx{lane % 8};
        if (quadrant_side(layout, 2 * (rb / 2) + warp / 2) == 8 && warp < tile_bw && rb < tile_bh) {
            store_half8(y_plane + covered_plane_slot(8, rbx + static_cast<std::size_t>(warp),
                                                     rby + static_cast<std::size_t>(rb), bw,
                                                     static_cast<std::size_t>(8 * fx)),
                        c);
        }
    } else if (warp < 6) {
        const int ch{warp - 4};
        const int rb{lane / 16};
        const int fx{lane % 16};
        if (quadrant_side(layout, 2 * rb + ch) == 16) {
            __half* dst{y_plane + covered_plane_slot(16, rbx + 2 * static_cast<std::size_t>(ch),
                                                     rby + 2 * static_cast<std::size_t>(rb), bw,
                                                     static_cast<std::size_t>(16 * fx))};
            store_half8(dst, c);
            store_half8(dst + 8, c + 8);
        }
    }
}

// Selects the tile's Y transforms: with DCT_MMA the candidates run on the
// tensor cores, otherwise as butterflies. Returns the region layout (see
// decide_layout); only the chosen transforms' Y coefficients are stored to
// y_plane. Inlined, it keeps the kernel's range of tid, so the lane and warp
// arithmetic stays unsigned.
__device__ __forceinline__ std::uint32_t select_transforms(float* __restrict__ select,
                                                           std::size_t rbx, std::size_t rby,
                                                           std::size_t bw, int tile_bw, int tile_bh,
                                                           float lambda,
                                                           std::int8_t* __restrict__ acs,
                                                           __half* __restrict__ y_plane, int tid) {
    const SelectWords words{select_words(select)};
    const int lane{tid % 32};
    const int warp{tid / 32};
    if constexpr (DCT_MMA) {
        select_candidates_mma(select, words, tile_bw, tile_bh, lambda, warp, lane);
        const std::uint32_t layout{
            decide_layout(words, rbx, rby, bw, tile_bw, tile_bh, lambda, acs, warp, lane)};
        store_staged_y(select, layout, rbx, rby, bw, tile_bw, tile_bh, y_plane, tid);
        return layout;
    } else {
        float c[16];
        select_candidates_butterfly(select, words, tile_bw, tile_bh, lambda, warp, lane, c);
        const std::uint32_t layout{
            decide_layout(words, rbx, rby, bw, tile_bw, tile_bh, lambda, acs, warp, lane)};
        store_butterfly_y(select, layout, rbx, rby, bw, tile_bw, tile_bh, c, y_plane, warp, lane,
                          tid);
        return layout;
    }
}

// Shared-memory index of region entry k (a horizontal-pass row entry or a
// coefficient): one padding float after every 32 entries. A pass's N-vectors
// stay contiguous, and the lanes of a warp reading 32 consecutive vectors at
// the same position hit distinct banks.
constexpr int region_row_index(int k) {
    return k + k / 32;
}

// Entry k of a region's X or B rows and coefficients: the transforms in
// quadrant order, so quadrant q holds k in [256 q, 256 q + 256) unless the
// region is one DCT32, DCT8 sub-block (dx, dy) of a quadrant holds the 64
// entries from 64 (2 dy + dx), and entry fx * N + i of a transform is its
// frequency fx on row i (rows) or its coefficient (fx, i).
//
// Both passes give each warp one task. A whole DCT32 gives warp w < 4 channel
// w / 2 and the even or odd frequencies (w % 2), one vector per lane. Otherwise
// warp w takes quadrant w / 2: a DCT16 puts X on lanes 0-15 and B on 16-31
// with the even or odd frequencies (w % 2); the DCT8s put column w % 2 (rows)
// or channel w % 2 (coefficients) on all lanes.

// The X (0) and B (1) buffers of the X/B pass. Selecting a channel per lane
// from an array of pointers would place the array on the stack, and the
// accesses through the loaded pointers would lose their address space.
template <typename T>
struct ChannelPair {
    T* x;
    T* b;
    __device__ T* operator[](int c) const { return c == 0 ? x : b; }
};

// Horizontal pass of the X and B transforms of the region into rows.
[[maybe_unused]] __device__ __forceinline__ void region_rows(ChannelPair<const float> sharp,
                                                             ChannelPair<float> rows,
                                                             std::uint32_t layout, int tile_bw,
                                                             int tile_bh, int warp, int lane) {
    if (layout == WHOLE32_LAYOUT) {
        if (warp < 4) {
            const int c{warp / 2};
            const int part{warp % 2};
            float out[16];
            dct_vector<32, 16>(sharp[c] + lane * TILE_STRIDE, part, out);
#pragma unroll
            for (int m{0}; m < 16; ++m) {
                rows[c][region_row_index((2 * m + part) * 32 + lane)] = out[m];
            }
        }
        return;
    }
    const int q{warp / 2};
    const int sub{warp % 2};
    const int n{quadrant_side(layout, q)};
    const int c{lane / 16};
    const int r{lane % 16};
    const float* src{sharp[c] + (16 * (q / 2) + r) * TILE_STRIDE + 16 * (q % 2)};
    if (n == 16) {
        float out[8];
        dct_vector<16, 8>(src, sub, out);
#pragma unroll
        for (int m{0}; m < 8; ++m) {
            rows[c][region_row_index(256 * q + (2 * m + sub) * 16 + r)] = out[m];
        }
    } else if (n == 8) {
        if (2 * (q % 2) + sub < tile_bw && 2 * (q / 2) + r / 8 < tile_bh) {
            float out[8];
            dct_vector<8, 8>(src + 8 * sub, 0, out);
            const int k0{256 * q + 64 * (2 * (r / 8) + sub) + r % 8};
#pragma unroll
            for (int f{0}; f < 8; ++f) {
                rows[c][region_row_index(k0 + 8 * f)] = out[f];
            }
        }
    }
}

// Vertical pass of the X and B transforms of the region from rows into
// coefficients.
[[maybe_unused]] __device__ __forceinline__ void region_coeffs(ChannelPair<const float> rows,
                                                               std::uint32_t layout, int tile_bw,
                                                               int tile_bh,
                                                               ChannelPair<float> coeffs, int warp,
                                                               int lane) {
    if (layout == WHOLE32_LAYOUT) {
        if (warp < 4) {
            const int c{warp / 2};
            const int part{warp % 2};
            float out[16];
            dct_vector<32, 16>(rows[c] + region_row_index(32 * lane), part, out);
#pragma unroll
            for (int m{0}; m < 16; ++m) {
                coeffs[c][region_row_index(32 * lane + 2 * m + part)] = out[m] * DCT2D_SCALE<32>;
            }
        }
        return;
    }
    const int q{warp / 2};
    const int sub{warp % 2};
    const int n{quadrant_side(layout, q)};
    if (n == 16) {
        const int c{lane / 16};
        const int k0{256 * q + 16 * (lane % 16)};
        float out[8];
        dct_vector<16, 8>(rows[c] + region_row_index(k0), sub, out);
#pragma unroll
        for (int m{0}; m < 8; ++m) {
            coeffs[c][region_row_index(k0 + 2 * m + sub)] = out[m] * DCT2D_SCALE<16>;
        }
    } else if (n == 8) {
        const int block{lane / 8};
        if (2 * (q % 2) + block % 2 < tile_bw && 2 * (q / 2) + block / 2 < tile_bh) {
            const int k0{256 * q + 8 * lane};
            float out[8];
            dct_vector<8, 8>(rows[sub] + region_row_index(k0), 0, out);
#pragma unroll
            for (int f{0}; f < 8; ++f) {
                coeffs[sub][region_row_index(k0 + f)] = out[f] * DCT2D_SCALE<8>;
            }
        }
    }
}

// Shared-memory index of y[i] of lane `lane` in the tensor-core X/B pass: of
// warp half `part` of a whole DCT32, or of side n in quadrant q.
constexpr int whole32_mma_index(int part, int lane, int i) {
    return region_row_index(32 * dct32_mma_fx(lane, i) + dct32_mma_fy(part, lane, i));
}

template <int N>
constexpr int quadrant_mma_index(int q, int lane, int i) {
    return region_row_index(
        256 * q + quadrant_entry(N, region_mma_fx(N, lane, i), region_mma_fy(N, lane, i)));
}

static_assert(splits_into_base_and_offsets<2, 16>(whole32_mma_index));
static_assert(splits_into_base_and_offsets<4, 8>(quadrant_mma_index<16>));
static_assert(splits_into_base_and_offsets<4, 8>(quadrant_mma_index<8>));

template <int N>
__device__ __forceinline__ void store_quadrant_mma(float* __restrict__ coeffs, int q, int lane,
                                                   const float (&y)[8]) {
    float* dst{coeffs + quadrant_mma_index<N>(q, lane, 0)};
#pragma unroll
    for (int i{0}; i < 8; ++i) {
        dst[quadrant_mma_index<N>(0, 0, i)] = y[i];
    }
}

// The X and B transforms of the region on the tensor cores, from the sharp
// planes into coefficients. A whole DCT32 gives warp w < 4 channel w / 2 and
// coefficient rows fy in [16 (w % 2), 16 (w % 2) + 16); otherwise warp w takes
// quadrant w / 2 and channel w % 2.
[[maybe_unused]] __device__ __forceinline__ void region_coeffs_mma(ChannelPair<const float> sharp,
                                                                   std::uint32_t layout,
                                                                   ChannelPair<float> coeffs,
                                                                   int warp, int lane) {
    if (layout == WHOLE32_LAYOUT) {
        if (warp < 4) {
            const int c{warp / 2};
            const int part{warp % 2};
            std::uint32_t u[2][4];
            const float offset{
                dct32_mma_vertical(DCT32_BASIS, sharp[c], TILE_STRIDE, part, lane, u)};
            float y[16];
            dct32_mma_horizontal(DCT32_BASIS, u, part, lane, offset, y);
            float* dst{coeffs[c] + whole32_mma_index(part, lane, 0)};
#pragma unroll
            for (int i{0}; i < 16; ++i) {
                dst[whole32_mma_index(0, 0, i)] = y[i];
            }
        }
        return;
    }
    const int q{warp / 2};
    const int c{warp % 2};
    const int n{quadrant_side(layout, q)};
    if (n == 0) {
        return;
    }
    float y[8];
    region_mma(REGION_BASES[n == 16 ? 0 : 1], n,
               sharp[c] + 16 * (q / 2) * TILE_STRIDE + 16 * (q % 2), TILE_STRIDE, lane, y);
    if (n == 16) {
        store_quadrant_mma<16>(coeffs[c], q, lane, y);
    } else {
        store_quadrant_mma<8>(coeffs[c], q, lane, y);
    }
}

// Stores the region's X and B coefficients to the covered-block planes, eight
// consecutive entries per thread: channel tid / 128, entries from
// 8 (tid % 128).
__device__ __forceinline__ void store_region_coeffs(ChannelPair<const float> coeffs,
                                                    std::uint32_t layout, std::size_t rbx,
                                                    std::size_t rby, std::size_t bw, int tile_bw,
                                                    int tile_bh, ChannelPair<__half> dst, int tid) {
    const int c{tid / 128};
    const int k{8 * (tid % 128)};
    const float* src{coeffs[c] + region_row_index(k)};
    if (layout == WHOLE32_LAYOUT) {
        store_half8(dst[c] + covered_plane_slot(32, rbx, rby, bw, static_cast<std::size_t>(k)),
                    src);
        return;
    }
    const int q{k / 256};
    const int n{quadrant_side(layout, q)};
    const std::size_t qbx{rbx + 2 * static_cast<std::size_t>(q % 2)};
    const std::size_t qby{rby + 2 * static_cast<std::size_t>(q / 2)};
    if (n == 16) {
        store_half8(
            dst[c] + covered_plane_slot(16, qbx, qby, bw, static_cast<std::size_t>(k % 256)), src);
    } else if (n == 8) {
        const int block{(k % 256) / 64};
        if (2 * (q % 2) + block % 2 < tile_bw && 2 * (q / 2) + block / 2 < tile_bh) {
            store_half8(dst[c] + covered_plane_slot(8, qbx + static_cast<std::size_t>(block % 2),
                                                    qby + static_cast<std::size_t>(block / 2), bw,
                                                    static_cast<std::size_t>(k % 64)),
                        src);
        }
    }
}

// The adaptive field histogram bins a value by its float exponent and top
// mantissa bits, 2^(23 - FIELD_BIN_SHIFT) bins per octave from FIELD_MIN up to
// FIELD_MAX; values outside the range fall into the end bins.
constexpr std::uint32_t FIELD_BIN_SHIFT{16};
constexpr float FIELD_MIN{1.0f / 65536.0f};
constexpr float FIELD_MAX{65536.0f};
constexpr std::uint32_t FIELD_BIN_FIRST{(127u - 16u) << (23u - FIELD_BIN_SHIFT)};
static_assert(ADAPTIVE_FIELD_BINS == 32u << (23u - FIELD_BIN_SHIFT));

__device__ inline std::uint32_t field_bin(float qf) {
    const std::int32_t bin{static_cast<std::int32_t>(__float_as_uint(qf) >> FIELD_BIN_SHIFT) -
                           static_cast<std::int32_t>(FIELD_BIN_FIRST)};
    return bin < 0 ? 0u : min(static_cast<std::uint32_t>(bin), ADAPTIVE_FIELD_BINS - 1);
}

// The number of field values below `v` in the histogram's cumulative counts
// `below` (below[b] values in the bins before b), linear within a bin in the
// float representation.
__device__ inline float field_values_below(const std::uint32_t* below, float v) {
    if (!(v > FIELD_MIN)) {
        return 0.0f;
    }
    const std::uint32_t bits{__float_as_uint(v)};
    const std::uint32_t bin{(bits >> FIELD_BIN_SHIFT) - FIELD_BIN_FIRST};
    if (bin >= ADAPTIVE_FIELD_BINS) {
        return static_cast<float>(below[ADAPTIVE_FIELD_BINS]);
    }
    constexpr std::uint32_t FRACTION_MASK{(1u << FIELD_BIN_SHIFT) - 1};
    const float fraction{static_cast<float>(bits & FRACTION_MASK) *
                         (1.0f / static_cast<float>(1u << FIELD_BIN_SHIFT))};
    return static_cast<float>(below[bin]) +
           static_cast<float>(below[bin + 1] - below[bin]) * fraction;
}

constexpr std::uint32_t CALIBRATE_THREADS{1024};
static_assert(ADAPTIVE_FIELD_BINS == 4 * CALIBRATE_THREADS);

// The smallest positive float in (lo, hi], given by their representations, at
// which the monotone `reaches` holds, to one representation step; `reaches`
// must hold at hi. Called by the whole block with block-uniform arguments.
template <typename Reaches>
__device__ float first_reaching(std::uint32_t lo, std::uint32_t hi, Reaches reaches) {
    while (hi - lo > 1) {
        const std::uint32_t step{(hi - lo + CALIBRATE_THREADS - 1) / CALIBRATE_THREADS};
        const std::uint32_t x{min(hi, lo + (threadIdx.x + 1) * step)};
        const std::uint32_t failing{
            static_cast<std::uint32_t>(__syncthreads_count(!reaches(__uint_as_float(x))))};
        lo += failing * step;
        hi = min(hi, lo + step);
    }
    return __uint_as_float(hi);
}

// The median and median absolute deviation of the adaptive field, estimated from
// its histogram, and the calibration they give. libjxl takes the order
// statistics of rank count / 2 exactly; the estimates are within a bin of them.
__global__ void __launch_bounds__(CALIBRATE_THREADS)
    calibrate_field_kernel(const std::uint32_t* __restrict__ field_histogram, float quant_dc_float,
                           QuantCalibration* __restrict__ calibration) {
    __shared__ std::uint32_t below[ADAPTIVE_FIELD_BINS + 1];
    __shared__ std::uint32_t warp_sums[CALIBRATE_THREADS / 32];
    const std::uint32_t tid{threadIdx.x};
    const std::uint32_t lane{tid % 32};
    const std::uint32_t warp{tid / 32};

    const uint4 counts{reinterpret_cast<const uint4*>(field_histogram)[tid]};
    const std::uint32_t sum{counts.x + counts.y + counts.z + counts.w};
    const std::uint32_t inclusive{warp_inclusive_sum(sum, lane)};
    if (lane == 31) {
        warp_sums[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        warp_sums[lane] = warp_inclusive_sum(warp_sums[lane], lane);
    }
    __syncthreads();
    const std::uint32_t first{(warp == 0 ? 0u : warp_sums[warp - 1]) + inclusive - sum};
    below[4 * tid] = first;
    below[4 * tid + 1] = first + counts.x;
    below[4 * tid + 2] = first + counts.x + counts.y;
    below[4 * tid + 3] = first + counts.x + counts.y + counts.z;
    if (tid == CALIBRATE_THREADS - 1) {
        below[ADAPTIVE_FIELD_BINS] = first + sum;
    }
    __syncthreads();

    const float rank{static_cast<float>(below[ADAPTIVE_FIELD_BINS] / 2) + 0.5f};
    const float median{first_reaching(0u, __float_as_uint(FIELD_MAX), [&](float v) {
        return field_values_below(below, v) >= rank;
    })};
    const float deviation{first_reaching(0u, __float_as_uint(2.0f * FIELD_MAX), [&](float t) {
        return field_values_below(below, median + t) - field_values_below(below, median - t) >=
               rank;
    })};
    if (tid == 0) {
        *calibration = calibrate_quant(quant_dc_float, median, deviation);
    }
}

constexpr std::uint32_t FIELD_THREADS{256};

__global__ void __launch_bounds__(FIELD_THREADS)
    quantize_field_kernel(const float* __restrict__ adaptive_field, std::uint32_t blocks,
                          const QuantCalibration* __restrict__ calibration,
                          std::int32_t* __restrict__ quant_field) {
    const std::uint32_t i{blockIdx.x * FIELD_THREADS + threadIdx.x};
    if (i < blocks) {
        quant_field[i] = quant_field_value(adaptive_field[i], calibration->inv_global_scale);
    }
}

// `Source` is a front-end source (frontend_source.h).
template <typename Source>
__global__ void __launch_bounds__(FRONTEND_THREADS, FRONTEND_BLOCKS_PER_SM[COMPILED_ARCH])
    frontend_fused_kernel(Source source, std::size_t bw, std::size_t bh, float km0, float km1,
                          float km2, float km3, float mul_pb, float add_pb, float qgsf,
                          float lambda, __half* __restrict__ coeffs, std::int8_t* __restrict__ acs,
                          float* __restrict__ adaptive_field,
                          std::uint32_t* __restrict__ field_histogram) {
    extern __shared__ __align__(16) unsigned char workspace_bytes[];
    float* workspace{reinterpret_cast<float*>(workspace_bytes)};
    float* sharp_y{workspace};
    float* sh_y{sharp_y + TILE_FLOATS};
    float* sh_pre{sh_y + PAD_SAMPLES};
    float* sh_eroded{sh_pre + CELLS * CELLS};
    float* sh_red{sh_eroded + CELLS * CELLS};
    float* raw_x{workspace + RESIDENT_X_B_OFFSET};
    float* raw_b{raw_x + PAD_SAMPLES};
    __half2* raw_xb{reinterpret_cast<__half2*>(raw_x)};

    const std::size_t tbx0{static_cast<std::size_t>(blockIdx.x) * TB};
    const std::size_t tby0{static_cast<std::size_t>(blockIdx.y) * TB};
    // The tile's block columns and rows that lie inside the image.
    const int tile_bw{static_cast<int>(min(bw - tbx0, std::size_t{TB}))};
    const int tile_bh{static_cast<int>(min(bh - tby0, std::size_t{TB}))};
    const int tid{static_cast<int>(threadIdx.x)};
    const int lane{tid % 32};
    const int warp{tid / 32};
    init_quant_products(reinterpret_cast<float2*>(workspace + QUANT_PRODUCTS_OFFSET), qgsf, tid);

    // Load the padded tile and compute XYB into shared memory. Lane x of warp w
    // converts tile column x of padded rows w, w + 8, ..., and the last
    // HALO_COLUMN_SAMPLES threads, whose warps convert the fewest rows, the
    // halo: thread FRONTEND_THREADS - HALO_COLUMN_SAMPLES + t converts halo
    // column t % (2 * HALO) (the left ones first) of padded row t / (2 * HALO).
    using Coordinate = typename Source::Coordinate;
    const int gx0{static_cast<int>(tbx0) * 8 - HALO};
    const int gy0{static_cast<int>(tby0) * 8 - HALO};
    const auto load_sample = [&](int i, Coordinate gx, Coordinate gy) {
        const float3 xyb{source.xyb(gx, gy)};
        sh_y[i] = xyb.y;
        if constexpr (HALF2_FRONTEND) {
            raw_xb[i] = __floats2half2_rn(xyb.x, xyb.z);
        } else {
            raw_x[i] = xyb.x;
            raw_b[i] = xyb.z;
        }
    };
    if (const int t{tid - (FRONTEND_THREADS - HALO_COLUMN_SAMPLES)}; t >= 0) {
        const int c{t % (2 * HALO)};
        const int x{c < HALO ? c : TILE_PX + c};
        const int y{t / (2 * HALO)};
        load_sample(y * PAD + x, static_cast<Coordinate>(gx0 + x),
                    static_cast<Coordinate>(gy0 + y));
    }
    // The steps over the rows that every warp converts carry no bounds check, so
    // that the compiler issues their fetches ahead of the conversions. Integral
    // floats this small add exactly.
    constexpr int ROWS_PER_STEP{FRONTEND_THREADS / 32};
    constexpr int FULL_STEPS{PAD / ROWS_PER_STEP};
    const Coordinate gx{static_cast<Coordinate>(gx0 + HALO + lane)};
    Coordinate gy{static_cast<Coordinate>(gy0 + warp)};
#pragma unroll
    for (int k{0}; k < FULL_STEPS; ++k) {
        load_sample((warp + k * ROWS_PER_STEP) * PAD + HALO + lane, gx, gy);
        if constexpr (std::is_same_v<Coordinate, float>) {
            // An opaque add: the compiler would turn a plain one back into an
            // integer add and a conversion.
            gy = __fadd_rn(gy, ROWS_PER_STEP);
        } else {
            gy += ROWS_PER_STEP;
        }
    }
    if (warp < PAD - FULL_STEPS * ROWS_PER_STEP) {
        load_sample((warp + FULL_STEPS * ROWS_PER_STEP) * PAD + HALO + lane, gx, gy);
    }
    __syncthreads();

    // Pre-erosion cells (0.25 * sum of the 4x4 pixel diffs, Laplacian of Y) and
    // the adaptive quantization pixel terms. Warp w takes cell row w, which is
    // the upper (even w) or lower (odd w) half of block row w / 2, and lane x
    // tile column x, so the eight lanes of block column x / 8 hold a half-block.
    // Lane x sums the four pre-erosion terms of its column (in pairs of rows
    // with HALF2_FRONTEND), and the four lanes of a cell then combine their
    // column sums. Every pixel modulation term is an additive reduction over the
    // block's 64 pixels, reduced in two half-blocks; each lane adds its rows dy
    // and dy + 2, then the two pairs, as a halving tree over the rows would.
    {
        const int lx{lane + HALO};
        const bool has_right{lane % 8 < 7};
        const bool lower_half{warp % 2 != 0};
        float sum{0.0f};
        float even_y{};
        float even_lap{};
        AqTerms row_pairs[2];
#pragma unroll
        for (int dy{0}; dy < 4; ++dy) {
            const int idx{(4 * warp + dy + HALO) * PAD + lx};
            const float yv{sh_y[idx]};
            const float below{sh_y[idx + PAD]};
            const float right{sh_y[idx + 1]};
            const float base{0.25f * (below + sh_y[idx - PAD] + sh_y[idx - 1] + right)};
            const float2 xb{HALF2_FRONTEND ? __half22float2(raw_xb[idx])
                                           : float2{raw_x[idx], raw_b[idx]}};
            const AqTerms terms{
                aq_pixel_terms(yv, xb, right, below, has_right, dy < 3 || !lower_half)};
            row_pairs[dy % 2] = dy < 2 ? terms : add_terms(row_pairs[dy % 2], terms);
            if constexpr (HALF2_FRONTEND) {
                if (dy % 2 == 0) {
                    even_y = yv;
                    even_lap = yv - base;
                } else {
                    sum += masking_sqrt_pair_sum(float2{even_y, yv}, float2{even_lap, yv - base});
                }
            } else {
                float diff{ratio_cbrt_gamma<false>(yv + MATCH_GAMMA_OFFSET) * (yv - base)};
                diff *= diff;
                diff = fminf(diff, DIFF_LIMIT);
                sum += masking_sqrt(diff);
            }
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if (lane % 4 == 0) {
            sh_pre[warp * CELLS + lane / 4] = 0.25f * sum;
        }
        const float red{lane_group8_sum3(add_terms(row_pairs[0], row_pairs[1]), lane)};
        if (lane % 2 == 0 && lane % 8 < 6) {
            const int hb{2 * ((warp / 2) * TB + lane / 8) + warp % 2};
            sh_red[hb * 3 + lane % 8 / 2] = red;
        }
    }
    __syncthreads();

    // Warp 0 erodes the cells and combines each block's terms while the other
    // warps start gaborish Y, which reads none of the buffers they share.
    if (warp == 0) {
        erode_cells(sh_pre, sh_eroded, lane, km0, km1, km2, km3);
        __syncwarp();
        // Thread lb combines block lb's half-block sums and its four eroded cells.
        if (tid < TB * TB) {
            const int lbx{tid % TB};
            const int lby{tid / TB};
            if (lbx < tile_bw && lby < tile_bh) {
                const float* red{sh_red + tid * 6};
                const float hf_sum{red[0] + red[3]};
                const float gamma_overall{(red[1] + red[4]) * (0.5f / 64.0f)};
                float blue_sum{red[2] + red[5]};
                const float* eroded{sh_eroded + 2 * lby * CELLS + 2 * lbx};
                const float aq{(eroded[0] + eroded[CELLS]) + (eroded[1] + eroded[CELLS + 1])};

                constexpr float kLimit{0.027121074570634722f};
                if (blue_sum >= 32.0f * kLimit) {
                    blue_sum = 64.0f * kLimit - blue_sum;
                }
                constexpr float kMaxLimit{15.398788439047934f};
                if (blue_sum >= kMaxLimit * kLimit) {
                    blue_sum = kMaxLimit * kLimit;
                }

                float ov{compute_mask(aq)};
                ov += hf_sum * -0.38f + 0.42f;
                ov += 0.1005613337192697f * log2f(gamma_overall);
                ov += blue_sum * 0.14207000358439159f;

                const float qval{expf(ov) * mul_pb + add_pb};
                adaptive_field[(tby0 + static_cast<std::size_t>(lby)) * bw + tbx0 +
                               static_cast<std::size_t>(lbx)] = qval;
                atomicAdd(&field_histogram[field_bin(qval)], 1u);
            }
        }
    }

    gaborish_tile(sh_y, tid, [&](int i, float v) { sharp_y[i] = v; });
    __syncthreads();

    const std::size_t cplane{bw * bh * COEFFS_PER_BLOCK};
    const std::uint32_t layout{select_transforms(workspace, tbx0, tby0, bw, tile_bw, tile_bh,
                                                 lambda, acs, coeffs + cplane, tid)};
    // Sharp B overlaps the selection rows.
    __syncthreads();

    float* sharp_x{workspace};
    float* sharp_b{workspace + SHARP_B_OFFSET};
    if constexpr (HALF2_FRONTEND) {
        gaborish_tile(raw_xb, tid, [&](int i, __half2 v) {
            const float2 f{__half22float2(v)};
            sharp_x[i] = f.x;
            sharp_b[i] = f.y;
        });
    } else {
        gaborish_tile(raw_x, tid, [&](int i, float v) { sharp_x[i] = v; });
        gaborish_tile(raw_b, tid, [&](int i, float v) { sharp_b[i] = v; });
    }
    __syncthreads();
    if constexpr (DCT_MMA) {
        // The coefficients go to the raw planes, which gaborish has consumed.
        region_coeffs_mma({sharp_x, sharp_b}, layout, {raw_x, raw_b}, warp, lane);
        __syncthreads();
        store_region_coeffs({raw_x, raw_b}, layout, tbx0, tby0, bw, tile_bw, tile_bh,
                            {coeffs, coeffs + 2 * cplane}, tid);
    } else {
        float* rows_b{raw_b + ROWS_B_SKEW};
        float* coeffs_b{workspace + COEFFS_B_OFFSET};
        region_rows({sharp_x, sharp_b}, {raw_x, rows_b}, layout, tile_bw, tile_bh, warp, lane);
        __syncthreads();
        region_coeffs({raw_x, rows_b}, layout, tile_bw, tile_bh, {sharp_x, coeffs_b}, warp, lane);
        __syncthreads();
        store_region_coeffs({sharp_x, coeffs_b}, layout, tbx0, tby0, bw, tile_bw, tile_bh,
                            {coeffs, coeffs + 2 * cplane}, tid);
    }
}

}  // namespace

bool encode_frontend(const FrontendSource& source, std::size_t width, std::size_t height,
                     float distance, __half* coeffs, std::int8_t* acs, float* adaptive_field,
                     std::uint32_t* field_histogram, std::int32_t* quant_field,
                     QuantCalibration* calibration, cudaStream_t stream) {
    const std::size_t bw{padded_to_blocks(width) / 8};
    const std::size_t bh{padded_to_blocks(height) / 8};
    const std::uint32_t blocks{static_cast<std::uint32_t>(bw * bh)};

    const float scale{K_AC_QUANT / distance};
    const float quant_dc_float{initial_quant_dc(distance)};
    // The transform selection runs before the adaptive field exists, at the
    // quantizer of a uniform field of the distance's AC quantizer.
    const QuantCalibration uniform{calibrate_quant(quant_dc_float, scale, 0.0f)};
    const float qgsf{static_cast<float>(quant_field_value(scale, uniform.inv_global_scale)) *
                     uniform.global_scale_float};
    const float lambda{static_cast<float>(TRANSFORM_SELECT_LAMBDA *
                                          std::pow(distance, TRANSFORM_SELECT_LAMBDA_EXPONENT))};

    // PerBlockModulations exponent -> multiplicative field mapping.
    const float base_level{0.48f * scale};
    float dampen{1.0f};
    if (distance >= 2.0f) {
        dampen = 1.0f - (distance - 2.0f) / (14.0f - 2.0f);
        if (dampen < 0.0f) {
            dampen = 0.0f;
        }
    }
    const float mul_pb{scale * dampen};
    const float add_pb{(1.0f - dampen) * base_level};

    // FuzzyErosion weights (butteraugli-target dependent), normalized to kTotal.
    const float efm{distance < 2.0f ? (2.0f - distance) * 0.5f : 0.0f};
    float km0{0.125f};
    float km1{0.10f - efm * 0.10f};
    float km2{0.09f - efm * 0.09f};
    float km3{0.06f - efm * 0.06f};
    const float norm{0.29959705784054957f / (km0 + km1 + km2 + km3)};
    km0 *= norm;
    km1 *= norm;
    km2 *= norm;
    km3 *= norm;

    if (cudaMemsetAsync(field_histogram, 0, ADAPTIVE_FIELD_BINS * sizeof(std::uint32_t), stream) !=
        cudaSuccess) {
        return false;
    }
    const dim3 block{FRONTEND_THREADS};
    const dim3 grid{static_cast<unsigned int>((bw + TB - 1) / TB),
                    static_cast<unsigned int>((bh + TB - 1) / TB)};
    std::visit(
        [&](const auto& image) {
            frontend_fused_kernel<<<grid, block, WORKSPACE_BYTES, stream>>>(
                image, bw, bh, km0, km1, km2, km3, mul_pb, add_pb, qgsf, lambda, coeffs, acs,
                adaptive_field, field_histogram);
        },
        source);
    calibrate_field_kernel<<<1, CALIBRATE_THREADS, 0, stream>>>(field_histogram, quant_dc_float,
                                                                calibration);
    quantize_field_kernel<<<(blocks + FIELD_THREADS - 1) / FIELD_THREADS, FIELD_THREADS, 0,
                            stream>>>(adaptive_field, blocks, calibration, quant_field);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cujpegxl
