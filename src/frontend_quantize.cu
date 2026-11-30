// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "frontend_quantize.h"

#include <cmath>
#include <cstddef>
#include <limits>

#include <cuda_runtime.h>

#include "cfl.h"
#include "coeff_order.h"
#include "dequant_weight_pairs.h"
#include "quant_calibration.h"
#include "round_to_int.h"
#include "vardct_layout.h"

namespace cujpegxl {
namespace {

std::size_t ceil_div(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

// The per-coefficient quantization tables hold the coefficients of the DCT8,
// DCT16 and DCT32 transforms back to back.
constexpr std::uint32_t DCT16_ENTRY_OFFSET = 64;
constexpr std::uint32_t DCT32_ENTRY_OFFSET = DCT16_ENTRY_OFFSET + 256;
constexpr std::uint32_t TABLE_ENTRIES = DCT32_ENTRY_OFFSET + 1024;

__host__ __device__ constexpr std::uint32_t table_entry(std::uint32_t side, std::uint32_t raw) {
    return (side == 32 ? DCT32_ENTRY_OFFSET : (side == 16 ? DCT16_ENTRY_OFFSET : 0u)) + raw;
}

// The per-coefficient quantization parameters. Y needs its weights for the
// roundtrip, X and B only the reciprocals. The dead-zone thresholds are shared
// by X and B. A coefficient of the low-frequency corner (fx, fy < N/8), carried
// as DC, has an infinite threshold: it quantizes to 0, with a zero Y roundtrip.
struct alignas(sizeof(float2)) QuantTables {
    float y_weight[TABLE_ENTRIES];
    float y_inv_weight[TABLE_ENTRIES];
    float x_inv_weight[TABLE_ENTRIES];
    float b_inv_weight[TABLE_ENTRIES];
    float y_threshold[TABLE_ENTRIES];
    float xb_threshold[TABLE_ENTRIES];
};

template <std::size_t COEFFS>
constexpr void copy_quant_weights(const DequantWeightPairs<COEFFS>& pairs, std::uint32_t side,
                                  QuantTables* tables) {
    for (std::uint32_t raw{0}; raw < COEFFS; ++raw) {
        const std::uint32_t entry{table_entry(side, raw)};
        tables->y_weight[entry] = pairs.w[1][raw].weight;
        tables->y_inv_weight[entry] = pairs.w[1][raw].inv_weight;
        tables->x_inv_weight[entry] = pairs.w[0][raw].inv_weight;
        tables->b_inv_weight[entry] = pairs.w[2][raw].inv_weight;
    }
}

constexpr QuantTables make_quant_tables() {
    QuantTables tables{};
    copy_quant_weights(DCT8_DEQUANT_PAIRS, 8, &tables);
    copy_quant_weights(DCT16_DEQUANT_PAIRS, 16, &tables);
    copy_quant_weights(DCT32_DEQUANT_PAIRS, 32, &tables);
    for (const std::uint32_t side : {8u, 16u, 32u}) {
        for (std::uint32_t raw{0}; raw < side * side; ++raw) {
            const bool llf{raw / side < side / 8 && raw % side < side / 8};
            const auto threshold = [&](std::uint32_t channel) {
                return llf ? std::numeric_limits<float>::infinity()
                           : ac_deadzone(side, channel).threshold(raw);
            };
            const std::uint32_t entry{table_entry(side, raw)};
            tables.y_threshold[entry] = threshold(1);
            tables.xb_threshold[entry] = threshold(0);
        }
    }
    return tables;
}

// In global memory: the lanes of a warp read different entries, which
// constant memory would serialize.
__device__ const QuantTables QUANT_TABLES{make_quant_tables()};

// The address of QUANT_TABLES on the device active at first use (the single
// target device), passed to the kernel as a parameter: through a pointer, all
// tables are addressed from one base with immediate offsets, while ptxas forms
// a separate 64-bit address per array of a __device__ symbol.
const QuantTables* quant_tables_device() {
    static const QuantTables* const tables{[]() -> const QuantTables* {
        void* address{nullptr};
        if (cudaGetSymbolAddress(&address, QUANT_TABLES) != cudaSuccess) {
            return nullptr;
        }
        return static_cast<const QuantTables*>(address);
    }()};
    return tables;
}

// A table's values of a lane's two adjacent slots, entries `entry` and
// `entry + 1` (`entry` even).
struct LaneValues {
    float slot[2];
};

__device__ inline LaneValues lane_values(const float* table, std::uint32_t entry) {
    const float2 v{__ldg(reinterpret_cast<const float2*>(&table[entry]))};
    return {{v.x, v.y}};
}

__device__ inline int quantize_deadzone(float steps, float threshold) {
    return fabsf(steps) < threshold ? 0 : round_to_int(steps);
}

// LlfDcTerms of every covered block of a DCT16 (entries 0-3) and a DCT32
// (entries 4-19), row-major in (out_y, out_x).
constexpr std::uint32_t LLF_DC_TERM_ENTRIES = 20;

__host__ __device__ constexpr std::uint32_t llf_dc_term_entry(std::uint32_t m, std::uint32_t out_x,
                                                              std::uint32_t out_y) {
    return (m == 2 ? 0 : 4) + out_y * m + out_x;
}

// The FP64 weights of dc_from_llf_at combined into one FP32 weight per corner
// coefficient, w[fx * m + fy] = m * x[fx] * y[fy] * scale[fx] * scale[fy], so
// that a DC is m*m FP32 multiply-adds.
struct alignas(sizeof(float4)) LlfDcTerms {
    float w[16];
};

__global__ void build_llf_dc_terms_kernel(LlfDcTerms* __restrict__ table) {
    const std::uint32_t entry{threadIdx.x};
    const std::uint32_t m{entry < 4 ? 2u : 4u};
    const std::uint32_t local{entry < 4 ? entry : entry - 4};
    const LlfDcWeights w{llf_dc_weights(m, local % m, local / m)};
    for (std::uint32_t fx{0}; fx < m; ++fx) {
        for (std::uint32_t fy{0}; fy < m; ++fy) {
            table[entry].w[fx * m + fy] = static_cast<float>(static_cast<double>(m) * w.x[fx] *
                                                             w.y[fy] * w.scale[fx] * w.scale[fy]);
        }
    }
}

// Built by a device kernel so that the weights carry the device math library's
// FP64 cos/sqrt, which may round differently from the host's. Lazily
// initialized on the device active at first use (the single target device). The
// kernel runs on the legacy default stream; the wait orders it before the
// kernels of the non-blocking streams.
const LlfDcTerms* llf_dc_terms_device() {
    static const LlfDcTerms* const table{[]() -> const LlfDcTerms* {
        LlfDcTerms* t{nullptr};
        if (cudaMalloc(&t, LLF_DC_TERM_ENTRIES * sizeof(LlfDcTerms)) != cudaSuccess) {
            return nullptr;
        }
        build_llf_dc_terms_kernel<<<1, LLF_DC_TERM_ENTRIES>>>(t);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
            cudaFree(t);
            return nullptr;
        }
        return t;
    }()};
    return table;
}

// 8x8 block positions per side of a 64x64 color tile.
constexpr std::uint32_t TILE_SIDE = 8;
constexpr std::uint32_t BLOCK_SLOTS = COEFFS_PER_BLOCK;
constexpr std::uint32_t TILE_POSITIONS = TILE_SIDE * TILE_SIDE;
constexpr std::uint32_t TILE_SLOTS = TILE_POSITIONS * BLOCK_SLOTS;
constexpr std::uint32_t HALVES_PER_VECTOR = sizeof(uint4) / sizeof(__half);
constexpr std::uint32_t ROW_VECTORS = TILE_SIDE * BLOCK_SLOTS / HALVES_PER_VECTOR;
constexpr std::uint32_t TILE_VECTORS = 3 * TILE_SIDE * ROW_VECTORS;
constexpr std::uint32_t QUANT_THREADS = 512;
// Bounded by the shared-memory tile; sets the register budget.
constexpr std::uint32_t QUANT_BLOCKS_PER_SM = 3;
constexpr std::uint32_t QUANT_WARPS = QUANT_THREADS / 32;
constexpr std::uint32_t QUANT_STEPS = TILE_POSITIONS / QUANT_WARPS;
constexpr std::uint32_t FETCH_VECTORS = TILE_VECTORS / QUANT_THREADS;
static_assert(BLOCK_SLOTS == 64 && TILE_POSITIONS == 64);
static_assert(TILE_POSITIONS % QUANT_WARPS == 0 && TILE_VECTORS % QUANT_THREADS == 0);
// One CfL partial-sum thread per slot and tile row.
static_assert(QUANT_THREADS == TILE_SIDE * BLOCK_SLOTS);

// A thread's share of a tile's coefficients, loaded into registers in one batch
// so that all global loads are in flight before the shared-memory store.
// Threads below TILE_POSITIONS also carry the signals of their position.
struct TileFetch {
    uint4 coeffs[FETCH_VECTORS];
    std::int32_t acs;
    std::int32_t quant_field;
};

__device__ inline TileFetch fetch_tile(const __half* __restrict__ coeffs,
                                       const std::int8_t* __restrict__ acs,
                                       const std::int32_t* __restrict__ quant_field,
                                       std::uint32_t bw, std::uint32_t bh, std::uint32_t cplane,
                                       std::uint32_t tile_bx, std::uint32_t tile_by) {
    TileFetch f{};
    const std::uint32_t cols{min(TILE_SIDE, bw - tile_bx)};
    const std::uint32_t rows{min(TILE_SIDE, bh - tile_by)};
    // The signals first: the position setup consumes them while the
    // coefficients are still in flight.
    const std::uint32_t lx{threadIdx.x % TILE_SIDE};
    const std::uint32_t ly{threadIdx.x / TILE_SIDE};
    if (threadIdx.x < TILE_POSITIONS && lx < cols && ly < rows) {
        const std::uint32_t blk{(tile_by + ly) * bw + tile_bx + lx};
        f.acs = acs[blk];
        f.quant_field = quant_field[blk];
    }
#pragma unroll
    for (std::uint32_t i{0}; i < FETCH_VECTORS; ++i) {
        const std::uint32_t v{i * QUANT_THREADS + threadIdx.x};
        const std::uint32_t c{v / (TILE_SIDE * ROW_VECTORS)};
        const std::uint32_t row{(v / ROW_VECTORS) % TILE_SIDE};
        const std::uint32_t in_row{v % ROW_VECTORS};
        if (row < rows && in_row * HALVES_PER_VECTOR / BLOCK_SLOTS < cols) {
            const std::uint32_t src{c * cplane + ((tile_by + row) * bw + tile_bx) * BLOCK_SLOTS +
                                    in_row * HALVES_PER_VECTOR};
            f.coeffs[i] = *reinterpret_cast<const uint4*>(&coeffs[src]);
        }
    }
    return f;
}

// Slots of covered block `covered_ordinal` of a transform of side `side` that
// lie in its low-frequency corner (raw index fx*N+fy with fx, fy < N/8),
// carried as DC and excluded from AC. Corner row fx starts at raw fx*N, so a
// DCT16's two rows lie at slots 0 and 16 of covered block 0, and a DCT32's
// four rows at slots 0 and 32 of covered blocks 0 and 1.
__device__ inline std::uint64_t llf_slot_mask(std::uint32_t side, std::uint32_t covered_ordinal) {
    if (side == 32) {
        return covered_ordinal < 2 ? 0x0000000f0000000full : 0;
    }
    if (side == 16) {
        return covered_ordinal == 0 ? 0x0000000000030003ull : 0;
    }
    return 1;
}

// The DC of a covered block of a DCT16 (M = 2) or DCT32 (M = 4) from the LLF
// corner of its owner, whose staged slots start at `llf`. Corner coefficient
// (fx, fy) has raw index fx*8M+fy, below 2*BLOCK_SLOTS: a DCT32's covered
// block 1 is the owner's right neighbour, the next position of the tile, so the
// raw index is the slot relative to the owner.
template <std::uint32_t M>
__device__ inline float dc_from_tile_llf(const __half* llf, const LlfDcTerms& terms) {
    float w[M * M];
#pragma unroll
    for (std::uint32_t i{0}; i < M * M; i += 4) {
        const float4 v{__ldg(reinterpret_cast<const float4*>(&terms.w[i]))};
        w[i] = v.x;
        w[i + 1] = v.y;
        w[i + 2] = v.z;
        w[i + 3] = v.w;
    }
    float value{0.0f};
#pragma unroll
    for (std::uint32_t fx{0}; fx < M; ++fx) {
#pragma unroll
        for (std::uint32_t fy{0}; fy < M; ++fy) {
            value += w[fx * M + fy] * __half2float(llf[fx * 8 * M + fy]);
        }
    }
    return value;
}

// The transform owning a tile position, in tile-local position indices.
struct TilePosition {
    std::uint8_t owner;
    std::uint8_t side;
    std::uint8_t covered_ordinal;
};

// Sums `value` over the positions of the transform that covers a lane's
// position, in a warp of four tile rows (lane ly % 4 * 8 + lx): a DCT16 spans
// the lanes that differ in bits 0 and 3, a DCT32 also in bits 1 and 4.
__device__ inline std::uint32_t sum_over_transform(std::uint32_t value, std::uint32_t side) {
#pragma unroll
    for (const std::uint32_t s : {1u, 8u, 2u, 16u}) {
        const std::uint32_t other{__shfl_xor_sync(~0u, value, s)};
        if (side == 32 || (side == 16 && (s == 1 || s == 8))) {
            value += other;
        }
    }
    return value;
}

// Transposes the 32x32 bit matrix whose row r is lane r's `row`: lane c gets
// column c, whose bit r is bit c of lane r's row.
__device__ inline std::uint32_t transpose_bits(std::uint32_t row, std::uint32_t lane) {
    // Per stage s, the bits c with c & s == 0.
    constexpr std::uint32_t LOW_COLUMNS[5]{0x0000ffffu, 0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u,
                                           0x55555555u};
#pragma unroll
    for (std::uint32_t i{0}; i < 5; ++i) {
        const std::uint32_t s{16u >> i};
        const bool high_lane{(lane & s) != 0};
        const std::uint32_t partner{__shfl_xor_sync(~0u, row, s)};
        // Rotating instead of shifting differs only in bits that are not kept.
        const std::uint32_t moved{__funnelshift_l(partner, partner, high_lane ? 32 - s : s)};
        const std::uint32_t keep{high_lane ? ~LOW_COLUMNS[i] : LOW_COLUMNS[i]};
        row = (row & keep) | (moved & ~keep);
    }
    return row;
}

// The positions of a half tile (bit ly % 4 * 8 + lx) that are covered block
// `ordinal` of their DCT of side 8 * m: owners are m-aligned, so a position's
// ordinal is ly % m * m + lx % m.
__host__ __device__ constexpr std::uint32_t ordinal_positions(std::uint32_t m,
                                                              std::uint32_t ordinal) {
    std::uint32_t positions{0};
    for (std::uint32_t bit{0}; bit < 32; ++bit) {
        if (bit / TILE_SIDE % m * m + bit % TILE_SIDE % m == ordinal) {
            positions |= 1u << bit;
        }
    }
    return positions;
}

// Adds a tile's non-zero counts of slot 2 * lane + j of channel c to
// `order_stats`, one count per (side, covered ordinal) class. `masks` are the
// tile's non-zero masks of the channel (word j, bit k is slot 2k + j).
__device__ inline void count_order_stats(const uint2* masks, const TilePosition* tile_pos,
                                         std::uint32_t c, std::uint32_t j, std::uint32_t lane,
                                         CoeffOrderStats* order_stats) {
    // Index h covers positions 32 * h + lane, i.e. bit lane of the half-tile words.
    std::uint32_t rows[2];
    std::uint32_t nonzero[2];
#pragma unroll
    for (std::uint32_t h{0}; h < 2; ++h) {
        const uint2 mask{masks[32 * h + lane]};
        rows[h] = j == 0 ? mask.x : mask.y;
        nonzero[h] = __ballot_sync(~0u, rows[h] != 0);
    }
    const auto any_nonzero = [&](std::uint32_t positions0, std::uint32_t positions1) {
        return ((positions0 & nonzero[0]) | (positions1 & nonzero[1])) != 0;
    };
    if (!any_nonzero(~0u, ~0u)) {
        return;
    }
    std::uint32_t slot_nonzero[2];
    std::uint32_t side16[2];
    std::uint32_t side32[2];
#pragma unroll
    for (std::uint32_t h{0}; h < 2; ++h) {
        slot_nonzero[h] = transpose_bits(rows[h], lane);
        const std::uint32_t side{tile_pos[32 * h + lane].side};
        side16[h] = __ballot_sync(~0u, side == 16);
        side32[h] = __ballot_sync(~0u, side == 32);
    }
    const auto add_class = [&](std::uint32_t positions0, std::uint32_t positions1,
                               std::size_t first_entry) {
        if (!any_nonzero(positions0, positions1)) {
            return;
        }
        const std::uint32_t count{static_cast<std::uint32_t>(__popc(slot_nonzero[0] & positions0) +
                                                             __popc(slot_nonzero[1] & positions1))};
        if (count != 0) {
            atomicAdd(&order_stats->nonzeros[first_entry + 2 * lane + j], count);
        }
    };
    const int channel{static_cast<int>(c)};
    add_class(~(side16[0] | side32[0]), ~(side16[1] | side32[1]), coeff_order_offset(8, channel));
    if (any_nonzero(side16[0], side16[1])) {
#pragma unroll
        for (std::uint32_t k{0}; k < 4; ++k) {
            add_class(side16[0] & ordinal_positions(2, k), side16[1] & ordinal_positions(2, k),
                      coeff_order_offset(16, channel) + k * BLOCK_SLOTS);
        }
    }
    if (any_nonzero(side32[0], side32[1])) {
#pragma unroll
        for (std::uint32_t k{0}; k < 16; ++k) {
            add_class(side32[0] & ordinal_positions(4, k), side32[1] & ordinal_positions(4, k),
                      coeff_order_offset(32, channel) + k * BLOCK_SLOTS);
        }
    }
}

// One order-statistics warp per channel and slot parity.
constexpr std::uint32_t ORDER_STATS_WARPS = 3 * 2;
static_assert(TILE_POSITIONS / 32 + ORDER_STATS_WARPS <= QUANT_WARPS);

// One CUDA block per 64x64 color tile, on a grid of tile columns and rows. A
// DCT16/DCT32 never straddles a color tile (its alignment divides the tile
// side), so the tile's positions hold exactly the coefficients of the
// first-blocks whose CfL tile it is, and the whole tile is staged in shared
// memory from one coalesced read. Then:
// - Each position's owner is resolved from the transform signals by warp
//   shuffles (a 4x4-aligned DCT32 or 2x2-aligned DCT16 owner lies in the same
//   4 tile rows, i.e. the same warp), with its quantizer strength and
//   low-frequency slot mask.
// - Y is quantized first, since it does not depend on the color map; each
//   thread keeps its Y roundtrip values, scaled by the quantizer strength, in
//   registers for the X/B residuals, which are quantized in quant steps.
// - The CfL regression sums are reduced per slot and tile row, then over the
//   block, in a fixed order.
// - Each position derives its DC from its transform's LLF corner in the staged
//   tile and quantizes it.
// - X and B are quantized against the tile's color map.
// - A warp quantizes the 64 slots of one position per step (two per lane), and
//   keeps the step's ballots as the position's non-zero mask.
// - From the masks, warps 0-1 derive the per-block non-zero counts, and the
//   next warps the tile's non-zero counts per coefficient (CoeffOrderStats).
__global__ void __launch_bounds__(QUANT_THREADS, QUANT_BLOCKS_PER_SM)
    quantize_tile_kernel(const __half* __restrict__ coeffs, const std::int8_t* __restrict__ acs,
                         const std::int32_t* __restrict__ quant_field,
                         const LlfDcTerms* __restrict__ dc_terms,
                         const QuantTables* __restrict__ tables, std::uint32_t bw, std::uint32_t bh,
                         const QuantCalibration* __restrict__ calibration,
                         std::int8_t* __restrict__ ytox_map, std::int8_t* __restrict__ ytob_map,
                         std::int16_t* __restrict__ ac, std::int32_t* __restrict__ dc,
                         std::int32_t* __restrict__ nz_exact, std::int32_t* __restrict__ nz_grid,
                         CoeffOrderStats* __restrict__ order_stats) {
    __shared__ __align__(16) __half tile_coeffs[3][TILE_SLOTS];
    __shared__ std::uint64_t tile_llf_mask[TILE_POSITIONS];
    // The owner's quantizer strength.
    __shared__ float tile_qgsf[TILE_POSITIONS];
    __shared__ TilePosition tile_pos[TILE_POSITIONS];
    // The table entry of slot 0 of the position's covered block.
    __shared__ std::uint32_t tile_entry[TILE_POSITIONS];
    // Word j, bit k: slot 2k + j is non-zero.
    __shared__ uint2 tile_nz_mask[3][TILE_POSITIONS];
    __shared__ float cfl_warp[3][QUANT_WARPS];
    __shared__ float cfl_ratio[2];

    const std::uint32_t nblk{bw * bh};
    const std::uint32_t cplane{nblk * BLOCK_SLOTS};
    const float gsf{calibration->global_scale_float};
    const float dc_scale{gsf * static_cast<float>(calibration->quant_dc)};
    const std::uint32_t tid{threadIdx.x};
    const std::uint32_t warp{tid / 32};
    const std::uint32_t lane{tid % 32};

    const std::uint32_t tile{blockIdx.y * gridDim.x + blockIdx.x};
    const std::uint32_t tile_bx{blockIdx.x * TILE_SIDE};
    const std::uint32_t tile_by{blockIdx.y * TILE_SIDE};
    const TileFetch fetched{fetch_tile(coeffs, acs, quant_field, bw, bh, cplane, tile_bx, tile_by)};
    const std::uint32_t cols{min(TILE_SIDE, bw - tile_bx)};
    const std::uint32_t rows{min(TILE_SIDE, bh - tile_by)};

    // Before the staging stores, which wait for the coefficient fetch, so that
    // warps 0-1's setup does not delay the first barrier.
    TilePosition pos{};
    if (tid < TILE_POSITIONS) {
        const std::uint32_t lx{tid % TILE_SIDE};
        const std::uint32_t ly{tid / TILE_SIDE};
        const std::uint32_t lane32{(ly & ~3u) % 4 * TILE_SIDE + (lx & ~3u)};
        const std::uint32_t lane16{(ly & ~1u) % 4 * TILE_SIDE + (lx & ~1u)};
        const std::int32_t acs32{__shfl_sync(~0u, fetched.acs, lane32)};
        const std::int32_t acs16{__shfl_sync(~0u, fetched.acs, lane16)};
        const std::uint32_t side{acs32 == 32 ? 32u : (acs16 == 16 ? 16u : 8u)};
        const std::uint32_t owner_lane{side == 32 ? lane32 : (side == 16 ? lane16 : lane)};
        const std::int32_t owner_qf{__shfl_sync(~0u, fetched.quant_field, owner_lane)};
        const std::uint32_t owner{warp * 32 + owner_lane};
        const std::uint32_t m{side / 8};
        const std::uint32_t covered_ordinal{(ly - owner / TILE_SIDE) * m +
                                            (lx - owner % TILE_SIDE)};
        pos = TilePosition{static_cast<std::uint8_t>(owner), static_cast<std::uint8_t>(side),
                           static_cast<std::uint8_t>(covered_ordinal)};
        const bool in_frame{lx < cols && ly < rows};
        tile_pos[tid] = pos;
        tile_llf_mask[tid] = in_frame ? llf_slot_mask(side, covered_ordinal) : ~std::uint64_t{0};
        tile_qgsf[tid] = static_cast<float>(owner_qf) * gsf;
        tile_entry[tid] = table_entry(side, covered_ordinal * BLOCK_SLOTS);
        for (std::uint32_t c{0}; c < 3; ++c) {
            tile_nz_mask[c][tid] = make_uint2(0, 0);
        }
    }
    // Indexed as a uint4 array: through __half element addresses, clang splits
    // each vector into two repacked 8-byte stores.
#pragma unroll
    for (std::uint32_t i{0}; i < FETCH_VECTORS; ++i) {
        reinterpret_cast<uint4*>(&tile_coeffs[0][0])[i * QUANT_THREADS + tid] = fetched.coeffs[i];
    }
    __syncthreads();

    {
        const std::uint32_t slot{tid % BLOCK_SLOTS};
        const std::uint32_t row{tid / BLOCK_SLOTS};
        float sxy{0.0f};
        float syy{0.0f};
        float sby{0.0f};
#pragma unroll
        for (std::uint32_t p{row * TILE_SIDE}; p < (row + 1) * TILE_SIDE; ++p) {
            if (!((tile_llf_mask[p] >> slot) & 1)) {
                const std::uint32_t at{p * BLOCK_SLOTS + slot};
                const float xr{__half2float(tile_coeffs[0][at])};
                const float yr{__half2float(tile_coeffs[1][at])};
                const float br{__half2float(tile_coeffs[2][at])};
                sxy += xr * yr;
                syy += yr * yr;
                sby += (br - CFL_BASE_B * yr) * yr;
            }
        }
        for (std::uint32_t s{16}; s > 0; s >>= 1) {
            sxy += __shfl_xor_sync(~0u, sxy, s);
            syy += __shfl_xor_sync(~0u, syy, s);
            sby += __shfl_xor_sync(~0u, sby, s);
        }
        if (lane == 0) {
            cfl_warp[0][warp] = sxy;
            cfl_warp[1][warp] = syy;
            cfl_warp[2][warp] = sby;
        }
    }

    // One DC per thread: warps 0-3 take Y in lanes 0-15 and B in lanes 16-31
    // of 16 positions each (B is predicted from the Y DC of its position),
    // warps 4-5 take X of 32 positions each.
    if (tid < 3 * TILE_POSITIONS) {
        const bool y_or_b{tid < 2 * TILE_POSITIONS};
        const std::uint32_t p{y_or_b ? warp * 16 + lane % 16 : tid - 2 * TILE_POSITIONS};
        const std::uint32_t c{y_or_b ? (lane < 16 ? 1u : 2u) : 0u};
        const bool in_frame{p % TILE_SIDE < cols && p / TILE_SIDE < rows};
        const TilePosition dc_pos{tile_pos[p]};
        float value{__half2float(tile_coeffs[c][p * BLOCK_SLOTS])};
        const std::uint32_t m{static_cast<std::uint32_t>(dc_pos.side) / 8};
        if (in_frame && m > 1) {
            const std::uint32_t olx{dc_pos.owner % TILE_SIDE};
            const std::uint32_t oly{dc_pos.owner / TILE_SIDE};
            const LlfDcTerms& w{
                dc_terms[llf_dc_term_entry(m, p % TILE_SIDE - olx, p / TILE_SIDE - oly)]};
            const __half* llf{&tile_coeffs[c][dc_pos.owner * BLOCK_SLOTS]};
            value = m == 2 ? dc_from_tile_llf<2>(llf, w) : dc_from_tile_llf<4>(llf, w);
        }

        const float dcq{DC_INV_QUANT[c] * dc_scale};
        int qdc{round_to_int(value * dcq)};
        if (y_or_b) {
            const int qdc_y{__shfl_xor_sync(~0u, qdc, 16)};
            if (c == 2) {
                const float y_dc_round{static_cast<float>(qdc_y) / (DC_INV_QUANT[1] * dc_scale)};
                qdc = round_to_int((value - CFL_BASE_B * y_dc_round) * dcq);
            }
        }
        if (in_frame) {
            const std::uint32_t blk{(tile_by + p / TILE_SIDE) * bw + tile_bx + p % TILE_SIDE};
            dc[c * nblk + blk] = qdc;
        }
    }

    // The AC index of slot 2 * lane of the warp's step-0 position; each step
    // moves QUANT_WARPS / TILE_SIDE block rows down.
    const std::uint32_t ac_lane{
        ((tile_by + warp / TILE_SIDE) * bw + tile_bx + warp % TILE_SIDE) * BLOCK_SLOTS + 2 * lane};
    const std::uint32_t ac_step{QUANT_WARPS / TILE_SIDE * bw * BLOCK_SLOTS};
    float y_round_scaled[QUANT_STEPS][2];
#pragma unroll
    for (std::uint32_t k{0}; k < QUANT_STEPS; ++k) {
        const std::uint32_t p{k * QUANT_WARPS + warp};
        if (p % TILE_SIDE >= cols || p / TILE_SIDE >= rows) {
            continue;
        }
        const float qgsf{tile_qgsf[p]};
        const std::uint32_t entry{tile_entry[p] + 2 * lane};
        const LaneValues wy{lane_values(tables->y_weight, entry)};
        const LaneValues inv_wy{lane_values(tables->y_inv_weight, entry)};
        const LaneValues thresholds{lane_values(tables->y_threshold, entry)};
        std::int16_t qy[2];
        bool nonzero[2];
#pragma unroll
        for (std::uint32_t j{0}; j < 2; ++j) {
            const float yr{__half2float(tile_coeffs[1][p * BLOCK_SLOTS + 2 * lane + j])};
            const int qy_int{quantize_deadzone(yr * qgsf * inv_wy.slot[j], thresholds.slot[j])};
            y_round_scaled[k][j] = static_cast<float>(qy_int) * wy.slot[j];
            qy[j] = static_cast<std::int16_t>(qy_int);
            nonzero[j] = qy_int != 0;
        }
        const std::uint32_t ac_index{ac_lane + k * ac_step};
        *reinterpret_cast<short2*>(&ac[cplane + ac_index]) = make_short2(qy[0], qy[1]);
        const uint2 nz_mask{__ballot_sync(~0u, nonzero[0]), __ballot_sync(~0u, nonzero[1])};
        if (lane == 0) {
            tile_nz_mask[1][p] = nz_mask;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float sxy{lane < QUANT_WARPS ? cfl_warp[0][lane] : 0.0f};
        float syy{lane < QUANT_WARPS ? cfl_warp[1][lane] : 0.0f};
        float sby{lane < QUANT_WARPS ? cfl_warp[2][lane] : 0.0f};
        for (std::uint32_t s{QUANT_WARPS / 2}; s > 0; s >>= 1) {
            sxy += __shfl_xor_sync(~0u, sxy, s);
            syy += __shfl_xor_sync(~0u, syy, s);
            sby += __shfl_xor_sync(~0u, sby, s);
        }
        if (lane == 0) {
            int mx{0};
            int mb{0};
            cfl_maps_from_sums(sxy, syy, sby, &mx, &mb);
            ytox_map[tile] = static_cast<std::int8_t>(mx);
            ytob_map[tile] = static_cast<std::int8_t>(mb);
            cfl_ratio[0] = cfl_ytox_ratio(mx);
            cfl_ratio[1] = cfl_ytob_ratio(mb);
        }
    }
    __syncthreads();

    const float ytox{cfl_ratio[0]};
    const float ytob{cfl_ratio[1]};
#pragma unroll
    for (std::uint32_t k{0}; k < QUANT_STEPS; ++k) {
        const std::uint32_t p{k * QUANT_WARPS + warp};
        if (p % TILE_SIDE >= cols || p / TILE_SIDE >= rows) {
            continue;
        }
        const float qgsf{tile_qgsf[p]};
        const std::uint32_t entry{tile_entry[p] + 2 * lane};
        const LaneValues inv_wx{lane_values(tables->x_inv_weight, entry)};
        const LaneValues inv_wb{lane_values(tables->b_inv_weight, entry)};
        const LaneValues thresholds{lane_values(tables->xb_threshold, entry)};
        std::int16_t qx[2];
        std::int16_t qb[2];
        bool nonzero_x[2];
        bool nonzero_b[2];
#pragma unroll
        for (std::uint32_t j{0}; j < 2; ++j) {
            const std::uint32_t at{p * BLOCK_SLOTS + 2 * lane + j};
            const float xr{__half2float(tile_coeffs[0][at])};
            const float br{__half2float(tile_coeffs[2][at])};
            const int qx_int{quantize_deadzone(
                (xr * qgsf - ytox * y_round_scaled[k][j]) * inv_wx.slot[j], thresholds.slot[j])};
            const int qb_int{quantize_deadzone(
                (br * qgsf - ytob * y_round_scaled[k][j]) * inv_wb.slot[j], thresholds.slot[j])};
            qx[j] = static_cast<std::int16_t>(qx_int);
            qb[j] = static_cast<std::int16_t>(qb_int);
            nonzero_x[j] = qx_int != 0;
            nonzero_b[j] = qb_int != 0;
        }
        const std::uint32_t ac_index{ac_lane + k * ac_step};
        *reinterpret_cast<short2*>(&ac[ac_index]) = make_short2(qx[0], qx[1]);
        *reinterpret_cast<short2*>(&ac[2 * cplane + ac_index]) = make_short2(qb[0], qb[1]);
        const uint2 nz_mask_x{__ballot_sync(~0u, nonzero_x[0]), __ballot_sync(~0u, nonzero_x[1])};
        const uint2 nz_mask_b{__ballot_sync(~0u, nonzero_b[0]), __ballot_sync(~0u, nonzero_b[1])};
        if (lane == 0) {
            tile_nz_mask[0][p] = nz_mask_x;
            tile_nz_mask[2][p] = nz_mask_b;
        }
    }
    __syncthreads();

    if (tid < TILE_POSITIONS) {
        const bool in_frame{tid % TILE_SIDE < cols && tid / TILE_SIDE < rows};
        const bool first_block{in_frame && pos.owner == tid};
        const std::uint32_t side{pos.side};
        std::uint32_t nz[3];
        for (std::uint32_t c{0}; c < 3; ++c) {
            const uint2 mask{tile_nz_mask[c][tid]};
            nz[c] = sum_over_transform(static_cast<std::uint32_t>(__popc(mask.x) + __popc(mask.y)),
                                       side);
        }
        if (in_frame) {
            const std::uint32_t m{side / 8};
            const std::uint32_t covered{m * m};
            const std::uint32_t log2_covered{m == 4 ? 4u : (m == 2 ? 2u : 0u)};
            const std::uint32_t blk{(tile_by + tid / TILE_SIDE) * bw + tile_bx + tid % TILE_SIDE};
            for (std::uint32_t c{0}; c < 3; ++c) {
                nz_exact[c * nblk + blk] = first_block ? static_cast<std::int32_t>(nz[c]) : 0;
                nz_grid[c * nblk + blk] =
                    static_cast<std::int32_t>((nz[c] + covered - 1) >> log2_covered);
            }
        }
        for (std::uint32_t i{0}; i < COEFF_ORDER_SIDES; ++i) {
            const int first_blocks{__popc(__ballot_sync(
                ~0u, first_block && coeff_order_side_index(static_cast<int>(side)) == i))};
            if (lane == 0 && first_blocks != 0) {
                atomicAdd(&order_stats->blocks[i], static_cast<std::uint32_t>(first_blocks));
            }
        }
    } else if (warp < TILE_POSITIONS / 32 + ORDER_STATS_WARPS) {
        const std::uint32_t pass{warp - TILE_POSITIONS / 32};
        count_order_stats(tile_nz_mask[pass / 2], tile_pos, pass / 2, pass % 2, lane, order_stats);
    }
}

}  // namespace

bool quantize_residual(const __half* coeffs, const std::int8_t* acs,
                       const std::int32_t* quant_field, const QuantCalibration* calibration,
                       std::size_t width, std::size_t height, std::int8_t* ytox_map,
                       std::int8_t* ytob_map, std::int16_t* ac, std::int32_t* dc,
                       std::int32_t* nz_exact, std::int32_t* nz_grid, CoeffOrderStats* order_stats,
                       cudaStream_t stream) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const LlfDcTerms* dc_terms{llf_dc_terms_device()};
    const QuantTables* tables{quant_tables_device()};
    if (dc_terms == nullptr || tables == nullptr) {
        return false;
    }
    const dim3 tiles{static_cast<std::uint32_t>(ceil_div(bw, TILE_SIDE)),
                     static_cast<std::uint32_t>(ceil_div(bh, TILE_SIDE))};
    if (cudaMemsetAsync(order_stats, 0, sizeof(CoeffOrderStats), stream) != cudaSuccess) {
        return false;
    }
    quantize_tile_kernel<<<tiles, QUANT_THREADS, 0, stream>>>(
        coeffs, acs, quant_field, dc_terms, tables, static_cast<std::uint32_t>(bw),
        static_cast<std::uint32_t>(bh), calibration, ytox_map, ytob_map, ac, dc, nz_exact, nz_grid,
        order_stats);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cujpegxl
