// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "entropy.h"

#include <algorithm>
#include <iterator>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>

#include "ac_context.h"
#include "coeff_order.h"
#include "dc_predict.h"
#include "gpu_arch.h"
#include "prefix_build.h"
#include "src/bitstream/token_stream.h"
#include "vardct_layout.h"
#include "warp_scan.cuh"

namespace cujpegxl {
namespace {

// libjxl default HybridUintConfig (4, 2, 0), matching the host bitstream writer.
constexpr std::uint32_t SPLIT_EXPONENT = 4;
constexpr std::uint32_t MSB_IN_TOKEN = 2;
constexpr std::uint32_t LSB_IN_TOKEN = 0;

// Physical AC channel order Y, X, B (decoder LoadBlock order) indexing q's
// planes 0=X, 1=Y, 2=B.
__constant__ int CHANNEL_ORDER[3]{1, 0, 2};

// order[k] = libjxl-raster index of the k-th coefficient in the natural order,
// per transform size.
__device__ std::uint32_t NATURAL_ORDER_8[64];
__device__ std::uint32_t NATURAL_ORDER_16[256];
__device__ std::uint32_t NATURAL_ORDER_32[1024];

__device__ std::int32_t AC_LOG2_TABLE[AC_LOG2_TABLE_SIZE + 1];

__device__ const std::uint32_t* natural_order_dev(int side) {
    return side == 16 ? NATURAL_ORDER_16 : (side == 32 ? NATURAL_ORDER_32 : NATURAL_ORDER_8);
}

void init_constants() {
    const std::vector<std::uint32_t> o8{natural_coeff_order(8)};
    const std::vector<std::uint32_t> o16{natural_coeff_order(16)};
    const std::vector<std::uint32_t> o32{natural_coeff_order(32)};
    cudaMemcpyToSymbol(NATURAL_ORDER_8, o8.data(), o8.size() * sizeof(std::uint32_t));
    cudaMemcpyToSymbol(NATURAL_ORDER_16, o16.data(), o16.size() * sizeof(std::uint32_t));
    cudaMemcpyToSymbol(NATURAL_ORDER_32, o32.data(), o32.size() * sizeof(std::uint32_t));
    const AcLog2Table log2_table{ac_log2_table()};
    cudaMemcpyToSymbol(AC_LOG2_TABLE, log2_table.data(), sizeof(log2_table));
}

// The copies run on the legacy default stream; the wait orders them before the
// kernels of the non-blocking streams.
void ensure_constants() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        init_constants();
        cudaStreamSynchronize(nullptr);
    });
}

__device__ void hybrid_encode(std::uint32_t value, std::uint32_t& token, std::uint32_t& nbits,
                              std::uint32_t& bits) {
    const std::uint32_t split{1u << SPLIT_EXPONENT};
    if (value < split) {
        token = value;
        nbits = 0;
        bits = 0;
        return;
    }
    const std::uint32_t n{31u - static_cast<std::uint32_t>(__clz(value))};
    const std::uint32_t m{value - (1u << n)};
    token = split + ((n - SPLIT_EXPONENT) << (MSB_IN_TOKEN + LSB_IN_TOKEN)) +
            ((m >> (n - MSB_IN_TOKEN)) << LSB_IN_TOKEN) + (m & ((1u << LSB_IN_TOKEN) - 1));
    nbits = n - MSB_IN_TOKEN - LSB_IN_TOKEN;
    bits = (value >> LSB_IN_TOKEN) & ((1u << nbits) - 1);
}

__device__ std::uint32_t pack_signed(std::int32_t value) {
    return (static_cast<std::uint32_t>(value) << 1) ^ static_cast<std::uint32_t>(value >> 31);
}

// Gradient prediction for the DC sample of channel plane `ch` at block (bx, by),
// with the neighbors taken within the block's DC group (origin bx0, by0). DC is
// coded losslessly, so the original neighbor values reproduce the decoder's, and
// every residual is independent (no reconstruction dependency).
__device__ std::int32_t dc_group_gradient(const std::int32_t* dc, int ch, std::size_t nblocks,
                                          std::size_t bw, std::size_t bx, std::size_t by,
                                          std::size_t bx0, std::size_t by0) {
    const std::size_t base{static_cast<std::size_t>(ch) * nblocks};
    const bool has_left{bx > bx0};
    const bool has_top{by > by0};
    const std::int32_t w_val{has_left ? dc[base + by * bw + (bx - 1)] : 0};
    const std::int32_t n_val{has_top ? dc[base + (by - 1) * bw + bx] : 0};
    const std::int32_t nw_val{(has_left && has_top) ? dc[base + (by - 1) * bw + (bx - 1)] : 0};
    return gradient_predict(has_left, has_top, w_val, n_val, nw_val);
}

// libjxl AcStrategyType raw value for a square block side (DCT=0, DCT16X16=4,
// DCT32X32=5).
__device__ std::int32_t raw_strategy_dev(int side) {
    return side == 16 ? 4 : (side == 32 ? 5 : 0);
}

struct GroupExtent {
    std::size_t bx0;
    std::size_t by0;
    std::size_t gbw;
    std::size_t gbh;
};

__device__ GroupExtent group_extent(std::size_t g, std::size_t bw, std::size_t bh, std::size_t xg) {
    const std::size_t gx{g % xg};
    const std::size_t gy{g / xg};
    GroupExtent e{};
    e.bx0 = gx * AC_GROUP_BLOCKS;
    e.by0 = gy * AC_GROUP_BLOCKS;
    e.gbw = min(AC_GROUP_BLOCKS, bw - e.bx0);
    e.gbh = min(AC_GROUP_BLOCKS, bh - e.by0);
    return e;
}

// The group-local (AC group = 32 blocks) top and left neighbors of block (bx, by)
// of physical channel `c` in the normalized non-zero grid (3 * nblocks int32,
// covered positions filled), -1 where the neighbor is outside the group.
struct NzNeighbors {
    std::int32_t top;
    std::int32_t left;
};

__device__ NzNeighbors load_nz_neighbors(const std::int32_t* nz_grid, int c, std::uint32_t nblocks,
                                         std::uint32_t bw, std::uint32_t bx, std::uint32_t by) {
    const std::int32_t* const plane{nz_grid + static_cast<std::uint32_t>(c) * nblocks};
    return {.top = (by % AC_GROUP_BLOCKS) > 0 ? plane[(by - 1) * bw + bx] : -1,
            .left = (bx % AC_GROUP_BLOCKS) > 0 ? plane[by * bw + (bx - 1)] : -1};
}

__device__ std::uint32_t ac_predicted_nzeros_dev(NzNeighbors n) {
    return ac_predict_nonzeros(n.left >= 0, n.top >= 0, n.top, n.left);
}

// The first-block lists are compacted one block row at a time: a thread block
// per (block row, DcGroup column) with one thread per row position.
// dc_group_stats_kernel stores each row's count; the scatter places a position
// at the counts of its group's earlier rows, plus the counts of the earlier
// warps in its row, plus its ballot rank, which reproduces the group raster
// order.
constexpr unsigned int FIRST_BLOCK_THREADS = static_cast<unsigned int>(DC_GROUP_BLOCKS);
constexpr unsigned int FIRST_BLOCK_WARPS = FIRST_BLOCK_THREADS / 32;

struct FirstBlockSlot {
    std::size_t g;
    std::size_t row;
    std::size_t block;
    bool flag;
};

__device__ FirstBlockSlot first_block_slot(const std::int8_t* acs, std::size_t bw,
                                           std::size_t xdg) {
    const std::size_t by{blockIdx.x};
    const std::size_t gx{blockIdx.y};
    const std::size_t bx{gx * DC_GROUP_BLOCKS + threadIdx.x};
    FirstBlockSlot s{};
    s.g = (by / DC_GROUP_BLOCKS) * xdg + gx;
    s.row = by % DC_GROUP_BLOCKS;
    s.block = by * bw + bx;
    s.flag = bx < bw && (acs == nullptr || acs[s.block] != ACS_COVERED);
    return s;
}

__global__ void first_block_scatter_kernel(const std::int8_t* acs, std::size_t bw, std::size_t bh,
                                           std::size_t xdg, const std::uint32_t* row_counts,
                                           std::size_t* positions, std::size_t* counts) {
    const FirstBlockSlot s{first_block_slot(acs, bw, xdg)};
    const unsigned int lane{threadIdx.x % 32};
    const unsigned int warp{threadIdx.x / 32};
    const std::uint32_t earlier_row{
        threadIdx.x < s.row ? row_counts[s.g * DC_GROUP_BLOCKS + threadIdx.x] : 0u};
    const std::uint32_t earlier_rows{warp_inclusive_sum(earlier_row, lane)};
    const unsigned int flags{__ballot_sync(~0u, s.flag)};
    __shared__ std::uint32_t warp_earlier_rows[FIRST_BLOCK_WARPS];
    __shared__ std::uint32_t warp_flags[FIRST_BLOCK_WARPS];
    if (lane == 31) {
        warp_earlier_rows[warp] = earlier_rows;
        warp_flags[warp] = static_cast<std::uint32_t>(__popc(flags));
    }
    __syncthreads();
    std::uint32_t row_base{0};
    std::uint32_t warp_base{0};
    std::uint32_t row_count{0};
    for (unsigned int w{0}; w < FIRST_BLOCK_WARPS; ++w) {
        row_base += warp_earlier_rows[w];
        warp_base += w < warp ? warp_flags[w] : 0u;
        row_count += warp_flags[w];
    }
    if (s.flag) {
        const std::uint32_t rank{static_cast<std::uint32_t>(__popc(flags & ((1u << lane) - 1u)))};
        positions[s.g * DC_FIRST_BLOCK_STRIDE + row_base + warp_base + rank] = s.block;
    }
    const std::size_t by{blockIdx.x};
    const bool last_row{by + 1 == bh || s.row + 1 == DC_GROUP_BLOCKS};
    if (threadIdx.x == 0 && last_row) {
        counts[s.g] = static_cast<std::size_t>(row_base) + row_count;
    }
}

// A DcGroup's section is an ordered sequence of `m` items (blob_pre, then the
// DC tokens, then blob_mid, then the AcMetadata tokens), each contributing a
// known number of bits. The items are cut into chunks of DC_CHUNK_ITEMS, each
// coded by a thread block of dc_tokenize_kernel into a scratch slot of its own
// from the slot's bit 0; dc_place_kernel then copies the chunks to their bit
// offsets in the section. A group owns the slots of its largest possible
// section (every block a first-block) and uses the first ceil(m /
// DC_CHUNK_ITEMS) of them.
constexpr unsigned int DC_TOKENIZE_THREADS = 256;
constexpr std::uint32_t DC_ITEMS_PER_THREAD = 8;
constexpr std::uint32_t DC_CHUNK_ITEMS = DC_TOKENIZE_THREADS * DC_ITEMS_PER_THREAD;
// A token is a prefix code of at most 15 bits and at most 29 raw bits (the
// hybrid uint of a 32-bit value); besides its tokens, a chunk holds at most the
// two header blobs.
constexpr std::uint32_t DC_TOKEN_MAX_BITS = 15 + 29;
constexpr auto DC_CHUNK_WORDS{static_cast<std::uint32_t>(
    (DC_CHUNK_ITEMS * DC_TOKEN_MAX_BITS + 2 * DC_BLOB_STRIDE * 8 + 31) / 32)};
constexpr unsigned int DC_PLACE_THREADS = 256;
constexpr std::uint32_t DC_PLACE_BLOCKS = 64;
static_assert(DC_TOKENIZE_THREADS % 32 == 0 && DC_PLACE_THREADS % 32 == 0);

// Items of the section of a group of gbw x gbh blocks with `count`
// first-blocks: 3 DC samples per block, the two blobs, the YtoX and YtoB
// samples of its color tiles, and the ACS and QF samples of its first-blocks.
__host__ __device__ constexpr std::uint32_t dc_section_items(std::uint32_t gbw, std::uint32_t gbh,
                                                             std::uint32_t count) {
    return 3 * gbw * gbh + 2 + 2 * ((gbw + 7) / 8) * ((gbh + 7) / 8) + 2 * count;
}

__host__ __device__ constexpr std::uint32_t dc_chunks(std::uint32_t items) {
    return (items + DC_CHUNK_ITEMS - 1) / DC_CHUNK_ITEMS;
}

__host__ __device__ constexpr std::uint32_t dc_group_slots(std::uint32_t gbw, std::uint32_t gbh) {
    return dc_chunks(dc_section_items(gbw, gbh, gbw * gbh));
}

constexpr auto DC_SIDE{static_cast<std::uint32_t>(DC_GROUP_BLOCKS)};

// The chunk slots of the groups, in group order.
struct DcChunkLayout {
    std::uint32_t bw;
    std::uint32_t bh;
    std::uint32_t xdg;
    std::uint32_t ydg;
    std::uint32_t row_slots;  // slots of a group row other than the last
    std::uint32_t num_slots;
};

DcChunkLayout dc_chunk_layout(std::size_t width, std::size_t height) {
    DcChunkLayout l{};
    l.bw = static_cast<std::uint32_t>(width / 8);
    l.bh = static_cast<std::uint32_t>(height / 8);
    l.xdg = (l.bw + DC_SIDE - 1) / DC_SIDE;
    l.ydg = (l.bh + DC_SIDE - 1) / DC_SIDE;
    const std::uint32_t last_w{l.bw - (l.xdg - 1) * DC_SIDE};
    const std::uint32_t last_h{l.bh - (l.ydg - 1) * DC_SIDE};
    l.row_slots = (l.xdg - 1) * dc_group_slots(DC_SIDE, DC_SIDE) + dc_group_slots(last_w, DC_SIDE);
    l.num_slots = (l.ydg - 1) * l.row_slots + (l.xdg - 1) * dc_group_slots(DC_SIDE, last_h) +
                  dc_group_slots(last_w, last_h);
    return l;
}

struct DcGroupExtent {
    std::uint32_t bx0;
    std::uint32_t by0;
    std::uint32_t gbw;
    std::uint32_t gbh;
};

__device__ DcGroupExtent dc_group_extent(const DcChunkLayout& l, std::uint32_t g) {
    DcGroupExtent e{};
    e.bx0 = (g % l.xdg) * DC_SIDE;
    e.by0 = (g / l.xdg) * DC_SIDE;
    e.gbw = min(DC_SIDE, l.bw - e.bx0);
    e.gbh = min(DC_SIDE, l.bh - e.by0);
    return e;
}

// Every group left of the last column is DC_SIDE blocks wide.
__device__ std::uint32_t dc_group_first_slot(const DcChunkLayout& l, std::uint32_t g) {
    const std::uint32_t gy{g / l.xdg};
    const std::uint32_t gbh{min(DC_SIDE, l.bh - gy * DC_SIDE)};
    return gy * l.row_slots + (g - gy * l.xdg) * dc_group_slots(DC_SIDE, gbh);
}

struct DcChunk {
    std::uint32_t g;
    std::uint32_t index;  // within the group
};

__device__ DcChunk dc_locate_chunk(const DcChunkLayout& l, std::uint32_t slot) {
    const std::uint32_t gy{min(slot / l.row_slots, l.ydg - 1)};
    const std::uint32_t in_row{slot - gy * l.row_slots};
    const std::uint32_t inner{dc_group_slots(DC_SIDE, min(DC_SIDE, l.bh - gy * DC_SIDE))};
    const std::uint32_t gx{min(in_row / inner, l.xdg - 1)};
    return {.g = gy * l.xdg + gx, .index = in_row - gx * inner};
}

__device__ std::uint32_t dc_group_chunks(const DcChunkLayout& l, std::uint32_t g,
                                         const std::size_t* fb_count) {
    const DcGroupExtent e{dc_group_extent(l, g)};
    return dc_chunks(dc_section_items(e.gbw, e.gbh, static_cast<std::uint32_t>(fb_count[g])));
}

// The per-group inputs of dc_encode_groups, as documented there.
struct DcSectionInputs {
    const std::int32_t* dc;
    const std::int32_t* quant_field;
    const std::int8_t* acs;
    const std::int8_t* ytox_map;
    const std::int8_t* ytob_map;
    const std::size_t* fb_pos;
    const std::size_t* fb_count;
    const std::uint8_t* dc_depth;
    const std::uint16_t* dc_bits;
    const std::uint8_t* acmeta_depth;
    const std::uint16_t* acmeta_bits;
    const std::uint8_t* blob_pre;
    const std::uint32_t* blob_pre_off;
    const std::uint32_t* blob_pre_bits;
    const std::uint8_t* blob_mid;
    const std::uint32_t* blob_mid_off;
    const std::uint32_t* blob_mid_bits;
};

// DcCtx caches a group's geometry and the AcMetadata channel-sample structure:
// YtoX (cw*ch), YtoB (cw*ch), ACS+QF row 0 (count strategy samples), row 1
// (count quant-field samples), matching the host reference. The EPF channel
// that follows has a single-symbol leaf of its own and codes no bits, so it has
// no items. `acs`/`ytox_map`/`ytob_map` are null for an all-DCT8
// base-correlation frame; `fb_pos` lists the group's first-block block indices
// in raster order.
struct DcCtx {
    const std::int32_t* dc;
    std::uint32_t bw;
    std::uint32_t nblocks;
    std::uint32_t bx0, by0, gbw, gbh;
    const std::uint8_t* dcd;
    const std::uint16_t* dcb;
    const std::uint8_t* amd;
    const std::uint16_t* amb;
    const std::uint8_t* pre;
    std::uint32_t pre_bits;
    const std::uint8_t* mid;
    std::uint32_t mid_bits;
    const std::int32_t* qf;
    const std::int8_t* acs;
    const std::int8_t* ytox_map;
    const std::int8_t* ytob_map;
    std::uint32_t cmw;
    const std::size_t* fb_pos;  // this group's first-block block indices
    std::uint32_t n;            // DC samples per channel = gbw*gbh
    std::uint32_t cw, ch;       // CfL color-tile grid within the group
    std::uint32_t count;        // first-blocks (ACS+QF columns)
    std::uint32_t m;            // total items
};

__device__ DcCtx build_dc_ctx(std::uint32_t g, const DcChunkLayout& l, const DcSectionInputs& in) {
    const DcGroupExtent e{dc_group_extent(l, g)};
    DcCtx c{};
    c.dc = in.dc;
    c.bw = l.bw;
    c.nblocks = l.bw * l.bh;
    c.bx0 = e.bx0;
    c.by0 = e.by0;
    c.gbw = e.gbw;
    c.gbh = e.gbh;
    c.dcd = in.dc_depth + g * AC_HISTOGRAM_SIZE;
    c.dcb = in.dc_bits + g * AC_HISTOGRAM_SIZE;
    c.amd = in.acmeta_depth + g * AC_HISTOGRAM_SIZE;
    c.amb = in.acmeta_bits + g * AC_HISTOGRAM_SIZE;
    c.pre = in.blob_pre + in.blob_pre_off[g];
    c.pre_bits = in.blob_pre_bits[g];
    c.mid = in.blob_mid + in.blob_mid_off[g];
    c.mid_bits = in.blob_mid_bits[g];
    c.qf = in.quant_field;
    c.acs = in.acs;
    c.ytox_map = in.ytox_map;
    c.ytob_map = in.ytob_map;
    c.cmw = (l.bw + 7) / 8;
    c.fb_pos = in.fb_pos + g * DC_FIRST_BLOCK_STRIDE;
    c.n = c.gbw * c.gbh;
    c.cw = (c.gbw + 7) / 8;
    c.ch = (c.gbh + 7) / 8;
    c.count = static_cast<std::uint32_t>(in.fb_count[g]);
    c.m = dc_section_items(c.gbw, c.gbh, c.count);
    return c;
}

template <typename Sink>
__device__ void dc_put_signed(Sink& sink, const std::uint8_t* depth, const std::uint16_t* code,
                              std::int32_t value) {
    std::uint32_t sym{}, rn{}, rw{};
    hybrid_encode(pack_signed(value), sym, rn, rw);
    sink.put_token(depth[sym], code[sym], rn, rw);
}

// Hands the items [a0, a1) of the section to `sink` in order. The DC samples
// are in CHANNEL_ORDER planes of the group's blocks in raster order; the
// AcMetadata samples are in channel/row order (YtoX and YtoB tiles in raster
// order, ACS row 0, QF row 1) and use Predictor::Zero, so each is pack_signed
// of its raw value. Plane, block and tile coordinates are derived once at the
// run start and stepped per item.
template <typename Sink>
__device__ void dc_put_items(const DcCtx& c, std::uint32_t a0, std::uint32_t a1, Sink& sink) {
    std::uint32_t k{a0};
    if (k == 0 && k < a1) {
        sink.put_blob(c.pre, c.pre_bits);
        ++k;
    }
    const std::uint32_t dc_end{min(a1, 1 + 3 * c.n)};
    if (k < dc_end) {
        const std::uint32_t i{k - 1};
        std::uint32_t plane{i / c.n};
        const std::uint32_t bp{i - plane * c.n};
        std::uint32_t x{bp % c.gbw};
        std::uint32_t y{bp / c.gbw};
        for (; k < dc_end; ++k) {
            const int ch{CHANNEL_ORDER[plane]};
            const std::uint32_t bx{c.bx0 + x};
            const std::uint32_t by{c.by0 + y};
            const std::int32_t dc{c.dc[static_cast<std::size_t>(ch) * c.nblocks + by * c.bw + bx]};
            const std::int32_t pred{
                dc_group_gradient(c.dc, ch, c.nblocks, c.bw, bx, by, c.bx0, c.by0)};
            dc_put_signed(sink, c.dcd, c.dcb, dc - pred);
            if (++x == c.gbw) {
                x = 0;
                if (++y == c.gbh) {
                    y = 0;
                    ++plane;
                }
            }
        }
    }
    if (k == 1 + 3 * c.n && k < a1) {
        sink.put_blob(c.mid, c.mid_bits);
        ++k;
    }
    const std::uint32_t cfl_begin{3 * c.n + 2};
    const std::uint32_t cwch{c.cw * c.ch};
    const std::uint32_t cfl_end{min(a1, cfl_begin + 2 * cwch)};
    if (k < cfl_end) {
        const std::uint32_t j{k - cfl_begin};
        std::uint32_t map{j / cwch};
        const std::uint32_t t{j - map * cwch};
        std::uint32_t tx{t % c.cw};
        std::uint32_t ty{t / c.cw};
        for (; k < cfl_end; ++k) {
            const std::int8_t* m{map == 0 ? c.ytox_map : c.ytob_map};
            const std::uint32_t gt{(c.by0 / 8 + ty) * c.cmw + (c.bx0 / 8 + tx)};
            dc_put_signed(sink, c.amd, c.amb, m == nullptr ? 0 : m[gt]);
            if (++tx == c.cw) {
                tx = 0;
                if (++ty == c.ch) {
                    ty = 0;
                    ++map;
                }
            }
        }
    }
    const std::uint32_t acs_begin{cfl_begin + 2 * cwch};
    const std::uint32_t acs_end{min(a1, acs_begin + c.count)};
    for (; k < acs_end; ++k) {
        const std::size_t block{c.fb_pos[k - acs_begin]};
        dc_put_signed(sink, c.amd, c.amb, raw_strategy_dev(c.acs == nullptr ? 8 : c.acs[block]));
    }
    const std::uint32_t qf_begin{acs_begin + c.count};
    for (; k < a1; ++k) {
        const std::size_t block{c.fb_pos[k - qf_begin]};
        dc_put_signed(sink, c.amd, c.amb, c.qf[block] - 1);
    }
}

// Records a thread's items, so that each is coded once and written once the
// scan of the chunk's runs has placed the run. A token keeps its code, depth and
// raw bit count in one word (code | depth << 16 | raw bits << 24) and its raw
// bits in another; a blob item is a BLOB_TOKEN with its bit count.
struct TokenRecorder {
    static constexpr std::uint32_t BLOB_TOKEN = 0xFF0000u;

    // Default-initialized (each entry is written before it is read): zeroing
    // them would cost a local store per byte.
    std::uint32_t tokens[DC_ITEMS_PER_THREAD];
    std::uint32_t raw[DC_ITEMS_PER_THREAD];
    const std::uint8_t* blobs[2];
    std::uint32_t count{0};
    std::uint32_t num_blobs{0};
    unsigned long long bits{0};

    __device__ void put_blob(const std::uint8_t* blob, std::uint32_t n_bits) {
        blobs[num_blobs++] = blob;
        tokens[count] = BLOB_TOKEN;
        raw[count++] = n_bits;
        bits += n_bits;
    }

    __device__ void put_token(std::uint32_t depth, std::uint32_t code, std::uint32_t rn,
                              std::uint32_t rw) {
        tokens[count] = code | depth << 16 | rn << 24;
        raw[count++] = rw;
        bits += depth + rn;
    }

    template <typename Sink>
    __device__ void replay(Sink& sink) const {
        std::uint32_t blob{0};
        for (std::uint32_t i{0}; i < count; ++i) {
            const std::uint32_t t{tokens[i]};
            if (t == BLOB_TOKEN) {
                sink.put_blob(blobs[blob++], raw[i]);
            } else {
                sink.put_token((t >> 16) & 0xFFu, t & 0xFFFFu, t >> 24, raw[i]);
            }
        }
    }
};

// LSB-first bit packer for a thread's single contiguous run of bits. A run owns a
// known bit range [pos, end) of a zeroed word buffer; its interior 32-bit words
// belong to it alone and are written with plain stores, while the (at most one)
// word at each end that a run shares with an adjacent run is composed with
// atomicOr. Since the shared bit sub-ranges are disjoint, the OR reproduces the
// reference byte layout with two atomics per run instead of one per symbol
// chunk. Bits are staged in `acc` (valid low bits counted by `fill`);
// each `put` appends up to 32 bits and flushes any completed words. `finish` must
// be called once after the run's items to emit the trailing partial word.
struct RunBitWriter {
    unsigned int* words;
    unsigned long long word_idx;
    unsigned long long acc;
    std::uint32_t fill;
    bool first_shared;

    __device__ RunBitWriter(unsigned int* out_words, unsigned long long pos)
        : words{out_words},
          word_idx{pos >> 5},
          acc{0},
          fill{static_cast<std::uint32_t>(pos & 31)},
          first_shared{(pos & 31) != 0} {}

    __device__ void put(std::uint32_t n_bits, std::uint32_t value) {
        const std::uint32_t mask{n_bits >= 32 ? ~0u : ((1u << n_bits) - 1u)};
        acc |= static_cast<unsigned long long>(value & mask) << fill;
        fill += n_bits;
        while (fill >= 32) {
            const unsigned int word{static_cast<unsigned int>(acc)};
            if (first_shared) {
                if (word != 0) {
                    atomicOr(&words[word_idx], word);
                }
                first_shared = false;
            } else {
                words[word_idx] = word;
            }
            acc >>= 32;
            fill -= 32;
            ++word_idx;
        }
    }

    __device__ void put_blob(const std::uint8_t* blob, std::uint32_t n_bits) {
        const std::uint32_t full{n_bits / 8};
        for (std::uint32_t i{0}; i < full; ++i) {
            put(8, blob[i]);
        }
        const std::uint32_t rem{n_bits & 7};
        if (rem) {
            put(rem, blob[full] & ((1u << rem) - 1u));
        }
    }

    __device__ void put_token(std::uint32_t depth, std::uint32_t code, std::uint32_t rn,
                              std::uint32_t rw) {
        put(depth, code);
        if (rn) {
            put(rn, rw);
        }
    }

    // The trailing partial word (if any) is shared with the next run, so it is
    // always composed via atomicOr rather than stored.
    __device__ void finish() {
        if (fill != 0) {
            const unsigned int word{static_cast<unsigned int>(acc)};
            if (word != 0) {
                atomicOr(&words[word_idx], word);
            }
        }
    }
};

// A load that sees what other thread blocks wrote before a grid barrier or
// before publishing a flag: a volatile load bypasses the L1 cache.
template <typename T>
__device__ T load_coherent(const T* p) {
    return *static_cast<const volatile T*>(p);
}

// Block-wide exclusive scan of `val` (blockDim a multiple of 32); returns this
// thread's exclusive prefix and writes the inclusive total.
__device__ unsigned long long block_scan_exclusive(unsigned long long val,
                                                   unsigned long long& total) {
    __shared__ unsigned long long warp_sums[32];
    const unsigned int lane{threadIdx.x % 32};
    const unsigned int warp{threadIdx.x / 32};
    const unsigned int num_warps{blockDim.x / 32};
    const unsigned long long inclusive{warp_inclusive_sum(val, lane)};
    if (lane == 31) {
        warp_sums[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        warp_sums[lane] = warp_inclusive_sum(lane < num_warps ? warp_sums[lane] : 0ull, lane);
    }
    __syncthreads();
    total = warp_sums[num_warps - 1];
    const unsigned long long below{warp == 0 ? 0ull : warp_sums[warp - 1]};
    // The callers that scan in a loop overwrite warp_sums in the next call.
    __syncthreads();
    return below + inclusive - val;
}

// The DC and AcMetadata statistics are gathered over (strip, DcGroup column),
// with a strip of a few block rows, so every thread block counts into a single
// group's two shared histograms and flushes them with one global atomic per
// non-zero bin. A 64x64 color-tile row spans several strips; its first strip
// counts the row's CfL tiles of its thread block. Each thread covers a few row
// positions, so that a block fits in the registers left free by an sm_87
// histogram_kernel block (8192 per SM), which the DC stream runs beside.
constexpr unsigned int GROUP_STATS_POSITIONS = 2;
constexpr unsigned int GROUP_STATS_THREADS =
    static_cast<unsigned int>(DC_GROUP_BLOCKS) / GROUP_STATS_POSITIONS;
constexpr std::size_t GROUP_STATS_ROWS = 4;
constexpr std::size_t COLOR_TILE_BLOCKS = 8;
constexpr std::size_t STRIPS_PER_COLOR_TILE = COLOR_TILE_BLOCKS / GROUP_STATS_ROWS;
constexpr std::size_t COLOR_TILES_PER_DC_GROUP = DC_GROUP_BLOCKS / COLOR_TILE_BLOCKS;
static_assert(COLOR_TILE_BLOCKS % GROUP_STATS_ROWS == 0 &&
              DC_GROUP_BLOCKS % COLOR_TILE_BLOCKS == 0 &&
              DC_GROUP_BLOCKS % GROUP_STATS_POSITIONS == 0 &&
              COLOR_TILES_PER_DC_GROUP <= GROUP_STATS_THREADS);

__device__ void count_signed_token(std::int32_t value, unsigned int* sh) {
    std::uint32_t symbol{}, nbits{}, bits{};
    hybrid_encode(pack_signed(value), symbol, nbits, bits);
    atomicAdd(&sh[symbol], 1u);
}

__device__ void flush_group_histogram(const unsigned int* sh, std::uint32_t* histogram) {
    for (unsigned int i{threadIdx.x}; i < AC_HISTOGRAM_SIZE; i += blockDim.x) {
        if (sh[i] != 0) {
            atomicAdd(&histogram[i], sh[i]);
        }
    }
}

// Counts the strip's DC tokens into the DC histogram, and its AcMetadata
// samples outside the EPF channel into the AcMetadata histogram: each
// first-block's ACS strategy token (row 0) and quant-field token (row 1), and
// each color tile's YtoX and YtoB tokens (null maps are the base correlation,
// symbol 0). Also stores each block row's first-block count for
// first_block_scatter_kernel.
__global__ void dc_group_stats_kernel(const std::int32_t* dc_buf, const std::int32_t* quant_field,
                                      const std::int8_t* acs, const std::int8_t* ytox_map,
                                      const std::int8_t* ytob_map, std::size_t bw, std::size_t bh,
                                      std::size_t cmw, std::size_t xdg, std::size_t num_groups,
                                      std::uint32_t* histograms, std::uint32_t* row_counts) {
    __shared__ unsigned int dc_sh[AC_HISTOGRAM_SIZE];
    __shared__ unsigned int am_sh[AC_HISTOGRAM_SIZE];
    for (unsigned int i{threadIdx.x}; i < AC_HISTOGRAM_SIZE; i += blockDim.x) {
        dc_sh[i] = 0;
        am_sh[i] = 0;
    }
    __syncthreads();
    const std::size_t row_lo{blockIdx.x * GROUP_STATS_ROWS};
    const std::size_t row_hi{min(row_lo + GROUP_STATS_ROWS, bh)};
    const std::size_t by0{(row_lo / DC_GROUP_BLOCKS) * DC_GROUP_BLOCKS};
    const std::size_t bx0{blockIdx.y * DC_GROUP_BLOCKS};
    const std::size_t g{(row_lo / DC_GROUP_BLOCKS) * xdg + blockIdx.y};
    const std::size_t nblocks{bw * bh};
    for (std::size_t by{row_lo}; by < row_hi; ++by) {
        int count{0};
        for (unsigned int p{0}; p < GROUP_STATS_POSITIONS; ++p) {
            const std::size_t bx{bx0 + p * GROUP_STATS_THREADS + threadIdx.x};
            const std::size_t block{by * bw + bx};
            bool first_block{false};
            if (bx < bw) {
                for (int c{0}; c < 3; ++c) {
                    const std::int32_t dc{dc_buf[static_cast<std::size_t>(c) * nblocks + block]};
                    count_signed_token(
                        dc - dc_group_gradient(dc_buf, c, nblocks, bw, bx, by, bx0, by0), dc_sh);
                }
                const int side{acs == nullptr ? 8 : acs[block]};
                first_block = side != ACS_COVERED;
                if (first_block) {
                    count_signed_token(raw_strategy_dev(side), am_sh);
                    count_signed_token(quant_field[block] - 1, am_sh);
                }
            }
            count += __syncthreads_count(first_block);
        }
        if (threadIdx.x == 0) {
            row_counts[g * DC_GROUP_BLOCKS + (by - by0)] = static_cast<std::uint32_t>(count);
        }
    }
    const std::size_t ctx{blockIdx.y * COLOR_TILES_PER_DC_GROUP + threadIdx.x};
    if (blockIdx.x % STRIPS_PER_COLOR_TILE == 0 && threadIdx.x < COLOR_TILES_PER_DC_GROUP &&
        ctx < cmw) {
        const std::size_t tile{(blockIdx.x / STRIPS_PER_COLOR_TILE) * cmw + ctx};
        count_signed_token(ytox_map == nullptr ? 0 : ytox_map[tile], am_sh);
        count_signed_token(ytob_map == nullptr ? 0 : ytob_map[tile], am_sh);
    }
    __syncthreads();
    flush_group_histogram(dc_sh, histograms + g * AC_HISTOGRAM_SIZE);
    flush_group_histogram(am_sh, histograms + (num_groups + g) * AC_HISTOGRAM_SIZE);
}

// One thread block per chunk slot: every thread records the tokens of its
// DC_ITEMS_PER_THREAD consecutive items, a block scan of the run lengths places
// the runs, and the chunk's bits are composed in shared memory and stored to
// the slot with its bit count. A slot past its group's section is not written.
__global__ void __launch_bounds__(DC_TOKENIZE_THREADS)
    dc_tokenize_kernel(DcChunkLayout l, DcSectionInputs in, std::uint32_t* chunk_bits,
                       unsigned int* chunk_words) {
    __shared__ unsigned int words[DC_CHUNK_WORDS];
    const DcChunk chunk{dc_locate_chunk(l, blockIdx.x)};
    const DcCtx c{build_dc_ctx(chunk.g, l, in)};
    const std::uint32_t k_lo{chunk.index * DC_CHUNK_ITEMS};
    if (k_lo >= c.m) {
        return;
    }
    for (unsigned int i{threadIdx.x}; i < DC_CHUNK_WORDS; i += DC_TOKENIZE_THREADS) {
        words[i] = 0;
    }
    const std::uint32_t a0{min(k_lo + threadIdx.x * DC_ITEMS_PER_THREAD, c.m)};
    const std::uint32_t a1{min(a0 + DC_ITEMS_PER_THREAD, c.m)};
    TokenRecorder run;
    dc_put_items(c, a0, a1, run);

    unsigned long long total{0};
    RunBitWriter w{words, block_scan_exclusive(run.bits, total)};
    run.replay(w);
    w.finish();
    __syncthreads();
    unsigned int* const slot{chunk_words + static_cast<std::size_t>(blockIdx.x) * DC_CHUNK_WORDS};
    const auto num_words{static_cast<unsigned int>((total + 31) / 32)};
    for (unsigned int i{threadIdx.x}; i < num_words; i += DC_TOKENIZE_THREADS) {
        slot[i] = words[i];
    }
    if (threadIdx.x == 0) {
        chunk_bits[blockIdx.x] = static_cast<std::uint32_t>(total);
    }
}

// Bits [32 * w, 32 * w + 32) of the section, the first of which lies in the
// chunk of `slot`, which starts at section bit `start`. The bits past the chunk
// come from the chunks after it; a group's last chunk is followed by zero
// padding up to the byte where the next group starts.
__device__ unsigned int dc_section_word(const DcChunkLayout& l, const std::size_t* fb_count,
                                        const std::uint32_t* chunk_bits,
                                        const unsigned int* chunk_words, std::uint32_t slot,
                                        unsigned long long start, std::uint32_t bits,
                                        unsigned long long w) {
    const unsigned long long word_begin{32 * w};
    const unsigned long long rel{word_begin - start};
    const unsigned int* const data{chunk_words + static_cast<std::size_t>(slot) * DC_CHUNK_WORDS};
    const auto q{static_cast<std::uint32_t>(rel / 32)};
    const unsigned int hi{q + 1 < (bits + 31) / 32 ? data[q + 1] : 0u};
    unsigned int word{__funnelshift_r(data[q], hi, static_cast<std::uint32_t>(rel % 32))};
    unsigned long long end{start + bits};
    if (end >= word_begin + 32) {
        return word;
    }
    const std::uint32_t num_groups{l.xdg * l.ydg};
    DcChunk chunk{dc_locate_chunk(l, slot)};
    std::uint32_t first{slot - chunk.index};
    std::uint32_t used{dc_group_chunks(l, chunk.g, fb_count)};
    while (end < word_begin + 32) {
        if (++chunk.index == used) {
            if (++chunk.g == num_groups) {
                break;
            }
            end = (end + 7) / 8 * 8;
            first = dc_group_first_slot(l, chunk.g);
            used = dc_group_chunks(l, chunk.g, fb_count);
            chunk.index = 0;
            if (end >= word_begin + 32) {
                break;
            }
        }
        const std::uint32_t next_bits{chunk_bits[first + chunk.index]};
        if (next_bits != 0) {
            word |= chunk_words[static_cast<std::size_t>(first + chunk.index) * DC_CHUNK_WORDS]
                    << (end - word_begin);
        }
        end += next_bits;
    }
    return word;
}

// Every block scans the chunk bit counts of all groups, a warp per group: a
// group's chunks follow one another, and each group starts at the byte after
// the previous one. Block 0 stores the group sizes and offsets; a section over
// `capacity` is not written. Each block then writes the section words that
// start in its share of the chunk slots, each word whole, so the section needs
// no zeroing. The dynamic shared memory holds each group's start byte, then
// for each slot of the share its start bit, its bit count (UNUSED_SLOT past its
// group's section) and the number of the share's words before it.
__global__ void __launch_bounds__(DC_PLACE_THREADS)
    dc_place_kernel(DcChunkLayout l, const std::size_t* fb_count, const std::uint32_t* chunk_bits,
                    const unsigned int* chunk_words, unsigned int* out, std::size_t capacity,
                    std::uint32_t* group_sizes, std::uint32_t* group_offsets) {
    constexpr std::uint32_t UNUSED_SLOT = ~0u;
    extern __shared__ unsigned long long group_start[];
    __shared__ unsigned long long section_bytes;
    const unsigned int lane{threadIdx.x % 32};
    const unsigned int warp{threadIdx.x / 32};
    const std::uint32_t num_groups{l.xdg * l.ydg};
    const std::uint32_t per_block{(l.num_slots + gridDim.x - 1) / gridDim.x};
    const std::uint32_t s0{blockIdx.x * per_block};
    unsigned long long* const share_start{group_start + num_groups};
    auto* const share_bits{reinterpret_cast<std::uint32_t*>(share_start + per_block)};
    std::uint32_t* const share_words{share_bits + per_block};
    for (std::uint32_t i{threadIdx.x}; i < per_block; i += DC_PLACE_THREADS) {
        share_bits[i] = UNUSED_SLOT;
    }
    __syncthreads();
    for (std::uint32_t g{warp}; g < num_groups; g += DC_PLACE_THREADS / 32) {
        const std::uint32_t first{dc_group_first_slot(l, g)};
        const std::uint32_t used{dc_group_chunks(l, g, fb_count)};
        unsigned long long group_bits{0};
        for (std::uint32_t base{0}; base < used; base += 32) {
            const std::uint32_t i{base + lane};
            const std::uint32_t bits{i < used ? chunk_bits[first + i] : 0u};
            const unsigned long long inclusive{
                warp_inclusive_sum(static_cast<unsigned long long>(bits), lane)};
            if (i < used && first + i - s0 < per_block) {
                share_start[first + i - s0] = group_bits + inclusive - bits;
                share_bits[first + i - s0] = bits;
            }
            group_bits += __shfl_sync(~0u, inclusive, 31);
        }
        if (lane == 0) {
            group_start[g] = (group_bits + 7) / 8;
        }
    }
    __syncthreads();
    if (warp == 0) {
        unsigned long long offset{0};
        for (std::uint32_t base{0}; base < num_groups; base += 32) {
            const std::uint32_t g{base + lane};
            const unsigned long long size{g < num_groups ? group_start[g] : 0ull};
            const unsigned long long inclusive{warp_inclusive_sum(size, lane)};
            if (g < num_groups) {
                group_start[g] = offset + inclusive - size;
                if (blockIdx.x == 0) {
                    group_sizes[g] = static_cast<std::uint32_t>(size);
                    group_offsets[g] = static_cast<std::uint32_t>(group_start[g]);
                }
            }
            offset += __shfl_sync(~0u, inclusive, 31);
        }
        if (lane == 0) {
            section_bytes = offset;
        }
    }
    __syncthreads();
    if (section_bytes > capacity) {
        return;
    }
    unsigned long long num_words{0};
    for (std::uint32_t base{0}; base < per_block; base += DC_PLACE_THREADS) {
        const std::uint32_t i{base + threadIdx.x};
        std::uint32_t words{0};
        if (i < per_block && share_bits[i] != UNUSED_SLOT) {
            const unsigned long long start{group_start[dc_locate_chunk(l, s0 + i).g] * 8 +
                                           share_start[i]};
            share_start[i] = start;
            words =
                static_cast<std::uint32_t>((start + share_bits[i] + 31) / 32 - (start + 31) / 32);
        }
        unsigned long long tile_words{0};
        const unsigned long long before{block_scan_exclusive(words, tile_words)};
        if (i < per_block) {
            share_words[i] = static_cast<std::uint32_t>(num_words + before);
        }
        num_words += tile_words;
    }
    __syncthreads();
    for (std::uint32_t j{threadIdx.x}; j < num_words; j += DC_PLACE_THREADS) {
        std::uint32_t lo{0};
        std::uint32_t hi{per_block};
        while (hi - lo > 1) {
            const std::uint32_t mid{(lo + hi) / 2};
            if (share_words[mid] <= j) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const unsigned long long start{share_start[lo]};
        const unsigned long long w{(start + 31) / 32 + (j - share_words[lo])};
        out[w] = dc_section_word(l, fb_count, chunk_bits, chunk_words, s0 + lo, start,
                                 share_bits[lo], w);
    }
}

// --- Coefficient orders (see coeff_order.h) -------------------------------------

// A thread block ranks ORDER_RANKS positions of one (side, channel) order: the
// order of side 8 takes one thread block, of side 16 two and of side 32 eight.
// ORDER_SPLITS threads share a position, each comparing it with a part of the
// keys, so that the quadratic ranking of a DCT32's 1024 positions spreads over
// the device in short chains of loads.
constexpr unsigned int ORDER_RANKS = 128;
constexpr unsigned int ORDER_SPLITS = 4;
constexpr unsigned int ORDER_THREADS = ORDER_RANKS * ORDER_SPLITS;
constexpr unsigned int ORDER_BLOCKS_PER_CHANNEL = 1 + 2 + 8;
constexpr std::uint32_t ORDER_MAX_SIZE = 32 * 32;

__device__ std::uint32_t count_at_most(const uint4& k, std::uint32_t key) {
    return (k.x <= key ? 1u : 0u) + (k.y <= key ? 1u : 0u) + (k.z <= key ? 1u : 0u) +
           (k.w <= key ? 1u : 0u);
}

__device__ std::uint32_t count_below(const uint4& k, std::uint32_t key) {
    return (k.x < key ? 1u : 0u) + (k.y < key ? 1u : 0u) + (k.z < key ? 1u : 0u) +
           (k.w < key ? 1u : 0u);
}

// The stable sort of the natural order by key puts natural index i at rank
// #{j < i : key_j <= key_i} + #{j > i : key_j < key_i}, and the Lehmer code at
// that rank is #{j < i : key_j > key_i}. The low-frequency corner, the first
// natural indices, has key 0 and stays in front.
__global__ void __launch_bounds__(ORDER_THREADS)
    coeff_orders_kernel(const CoeffOrderStats* __restrict__ stats,
                        CoeffOrders* __restrict__ orders) {
    __shared__ __align__(16) std::uint32_t keys[ORDER_MAX_SIZE];
    __shared__ uint2 partial[ORDER_SPLITS][ORDER_RANKS];
    const int c{static_cast<int>(blockIdx.x / ORDER_BLOCKS_PER_CHANNEL)};
    const unsigned int part{blockIdx.x % ORDER_BLOCKS_PER_CHANNEL};
    const int side{part == 0 ? 8 : (part < 3 ? 16 : 32)};
    const std::uint32_t chunk{part == 0 ? 0u : (part < 3 ? part - 1 : part - 3)};
    const auto size{static_cast<std::uint32_t>(side * side)};
    const auto covered{static_cast<std::uint32_t>((side / 8) * (side / 8))};
    const std::size_t base{coeff_order_offset(side, c)};
    const std::uint32_t* const natural{natural_order_dev(side)};
    const std::uint32_t blocks{stats->blocks[coeff_order_side_index(side)]};
#pragma unroll
    for (std::uint32_t k{0}; k < ORDER_MAX_SIZE / ORDER_THREADS; ++k) {
        const std::uint32_t i{k * ORDER_THREADS + threadIdx.x};
        if (i < size) {
            keys[i] =
                i < covered ? 0 : coeff_order_key(blocks, stats->nonzeros[base + natural[i]], side);
        }
    }
    __syncthreads();

    const std::uint32_t split{threadIdx.x / ORDER_RANKS};
    const std::uint32_t local{threadIdx.x % ORDER_RANKS};
    const std::uint32_t i{chunk * ORDER_RANKS + local};
    if (i < size) {
        const std::uint32_t key{keys[i]};
        // Of the thread's keys [lo, hi), those before the warp's first index
        // precede every lane's own, those past its last follow it.
        const std::uint32_t warp_first{i & ~31u};
        const std::uint32_t lo{split * (size / ORDER_SPLITS)};
        const std::uint32_t hi{lo + size / ORDER_SPLITS};
        const std::uint32_t lanes_begin{min(hi, max(lo, warp_first))};
        const std::uint32_t lanes_end{max(lo, min(hi, warp_first + 32))};
        std::uint32_t before{0};
        std::uint32_t after{0};
#pragma unroll 4
        for (std::uint32_t j{lo}; j < lanes_begin; j += 4) {
            before += count_at_most(*reinterpret_cast<const uint4*>(&keys[j]), key);
        }
#pragma unroll 8
        for (std::uint32_t j{lanes_begin}; j < lanes_end; ++j) {
            const std::uint32_t kj{keys[j]};
            before += j < i && kj <= key ? 1u : 0u;
            after += j > i && kj < key ? 1u : 0u;
        }
#pragma unroll 4
        for (std::uint32_t j{lanes_end}; j < hi; j += 4) {
            after += count_below(*reinterpret_cast<const uint4*>(&keys[j]), key);
        }
        partial[split][local] = make_uint2(before, after);
    }
    __syncthreads();

    if (split == 0 && i < size) {
        std::uint32_t before{0};
        std::uint32_t rank{0};
        for (std::uint32_t s{0}; s < ORDER_SPLITS; ++s) {
            const uint2 p{partial[s][local]};
            before += p.x;
            rank += p.x + p.y;
        }
        orders->order[base + rank] = static_cast<std::uint16_t>(natural[i]);
        orders->lehmer[base + rank] = static_cast<std::uint16_t>(i - before);
    }
}

// --- Mixed-block AC path ------------------------------------------------------
// The coefficient buffer is the covered-block layout (COEFFS_PER_BLOCK slots
// per 8x8 position, per channel plane nblocks*COEFFS_PER_BLOCK); a first-block of
// side N tokenizes order[covered..size) of its channel plane, gathered via
// covered_plane_slot with the frame's coefficient order; covered blocks emit
// nothing.

// Symbol and context of a block/channel's non-zero-count token, its first token.
// `nzeros` is the exact non-zero count of order[covered..size), precomputed by
// quantize_residual so the count-scan is not repeated in every pass.
__device__ void ac_count_token(int block_ctx, std::uint32_t predicted, std::uint32_t nzeros,
                               std::uint32_t& symbol, std::uint32_t& nbits, std::uint32_t& bits,
                               std::uint32_t& context) {
    hybrid_encode(nzeros, symbol, nbits, bits);
    context = ac_nonzero_context(predicted, block_ctx);
}

// The tables that every coefficient token reads, in shared memory: the
// coefficient orders mapped to their covered_slot_offset, and the context tables.
struct TokenTables {
    std::uint32_t order_slot[COEFF_ORDER_ENTRIES];
    std::uint16_t num_nonzero_context[std::size(AC_COEFF_NUM_NONZERO_CONTEXT)];
    std::uint16_t freq_context[std::size(AC_COEFF_FREQ_CONTEXT)];
};

// A block/channel item's coefficient-token parameters, derived by the item's own
// lane and broadcast to the warp that tokenizes it.
struct CoeffItem {
    std::uint32_t slot;      // the block/channel's first slot in the coefficient buffer
    std::uint32_t order;     // coeff_order_offset of the side and channel
    std::uint32_t contexts;  // ac_zero_density_offset of the block context
    std::uint32_t nzeros;
    std::uint32_t log2_covered;  // 0, 2 or 4 for sides 8, 16 and 32

    __device__ std::uint32_t side() const { return 8u << (log2_covered / 2); }
};

__device__ CoeffItem broadcast(const CoeffItem& item, int src) {
    return {.slot = __shfl_sync(~0u, item.slot, src),
            .order = __shfl_sync(~0u, item.order, src),
            .contexts = __shfl_sync(~0u, item.contexts, src),
            .nzeros = __shfl_sync(~0u, item.nzeros, src),
            .log2_covered = __shfl_sync(~0u, item.log2_covered, src)};
}

// Warp-cooperative coefficient tokens of one block/channel (the tokens after the
// non-zero count, in decoder order): lane i takes scan index k0 + i of
// each 32-wide chunk. A token's context depends on the non-zeros left before it
// and on whether its predecessor is non-zero, both prefixes over the scan order,
// so they come from a ballot of the chunk's non-zero flags instead of a serial
// walk. Every lane calls emit(active, symbol, nbits, bits, context) in lockstep
// (so `emit` may use warp collectives); `active` marks the lanes holding a token,
// in scan order by lane. Each chunk's coefficients are loaded two chunks ahead,
// so their latency overlaps the emits in between. The loop takes two chunks per
// iteration, each with its own coefficient variable reloaded in place: a
// variable rotated from one chunk to the next would wait for its load at the
// move.
template <typename Emit>
__device__ void warp_for_each_coeff_token(const std::int16_t* ac, const TokenTables& tables,
                                          const CoeffItem& item, unsigned int lane, Emit emit) {
    const std::uint32_t covered{1u << item.log2_covered};
    const std::uint32_t size{static_cast<std::uint32_t>(COEFFS_PER_BLOCK) << item.log2_covered};
    const std::uint32_t* const order_slot{tables.order_slot + item.order};
    const unsigned int lanes_below{(1u << lane) - 1u};
    const auto load = [&](std::uint32_t k) -> std::int32_t {
        return k < size ? ac[item.slot + order_slot[k]] : 0;
    };
    std::uint32_t remaining_before{item.nzeros};
    std::uint32_t prev_before{item.nzeros > size / 16 ? 0u : 1u};
    const auto chunk = [&](std::uint32_t k0, std::int32_t& v) {
        const std::uint32_t k{k0 + lane};
        const bool in_block{k < size};
        const unsigned int nz_mask{__ballot_sync(~0u, v != 0)};
        const std::uint32_t remaining{remaining_before -
                                      static_cast<std::uint32_t>(__popc(nz_mask & lanes_below))};
        const std::uint32_t prev{lane == 0 ? prev_before : (nz_mask >> (lane - 1)) & 1u};
        const bool active{in_block && remaining > 0};
        remaining_before -= static_cast<std::uint32_t>(__popc(nz_mask));
        prev_before = nz_mask >> 31;
        const std::uint32_t token{pack_signed(v)};
        v = remaining_before > 0 ? load(k + 64) : 0;
        std::uint32_t symbol{0}, nbits{0}, bits{0}, ctx{0};
        if (active) {
            ctx = item.contexts + ac_zero_density_context(tables.num_nonzero_context,
                                                          tables.freq_context, remaining, k,
                                                          covered, item.log2_covered, prev);
            hybrid_encode(token, symbol, nbits, bits);
        }
        emit(active, symbol, nbits, bits, ctx);
    };
    std::int32_t v_even{load(covered + lane)};
    std::int32_t v_odd{load(covered + 32 + lane)};
    for (std::uint32_t k0{covered}; k0 < size && remaining_before > 0; k0 += 64) {
        chunk(k0, v_even);
        if (k0 + 32 >= size || remaining_before == 0) {
            break;
        }
        chunk(k0 + 32, v_odd);
    }
}

// Raw bits of an AC token: a coefficient token's value is pack_signed of an
// int16 (at most 13 raw bits), a count token's at most 1008 (7 raw bits).
constexpr std::uint32_t AC_MAX_TOKEN_RAW_BITS = 13;

// A token's record between the histogram and the pack kernels: its context
// (before clustering), symbol and raw bits; its raw bit count follows from the
// symbol (symbol_raw_bits).
constexpr std::uint32_t RECORD_SYMBOL_SHIFT{AC_MAX_TOKEN_RAW_BITS};
constexpr std::uint32_t RECORD_CONTEXT_SHIFT{RECORD_SYMBOL_SHIFT + 6};
static_assert(AC_CONTEXT_ALPHABET == 1u << (RECORD_CONTEXT_SHIFT - RECORD_SYMBOL_SHIFT) &&
              AC_NUM_CONTEXTS <= 1u << (32 - RECORD_CONTEXT_SHIFT));

__device__ std::uint32_t token_record(std::uint32_t context, std::uint32_t symbol,
                                      std::uint32_t bits) {
    return (context << RECORD_CONTEXT_SHIFT) | (symbol << RECORD_SYMBOL_SHIFT) | bits;
}

// The slot of an item's token t in its channel's record plane, relative to the
// item's block. The coefficient tokens take the slots from 0 in scan order, so
// that each 32-token step of warp_for_each_coeff_token fills one aligned run of
// 32 slots of one covered block; the non-zero-count token (t = 0) takes the last
// slot, which no coefficient token reaches (a first-block covers at least one
// coefficient).
__device__ std::uint32_t record_slot(int side, std::uint32_t bw, std::uint32_t t) {
    return covered_slot_offset(side, bw,
                               t == 0 ? static_cast<std::uint32_t>(side * side) - 1 : t - 1);
}

// The nbits of hybrid_encode for its `token`.
__device__ std::uint32_t symbol_raw_bits(std::uint32_t symbol) {
    const std::uint32_t split{1u << SPLIT_EXPONENT};
    return symbol < split ? 0u
                          : SPLIT_EXPONENT + ((symbol - split) >> (MSB_IN_TOKEN + LSB_IN_TOKEN)) -
                                MSB_IN_TOKEN - LSB_IN_TOKEN;
}

template <typename T>
__device__ T warp_sum(T v) {
    for (unsigned int d{16}; d > 0; d >>= 1) {
        v += __shfl_xor_sync(~0u, v, d);
    }
    return v;
}

// A token count and a raw bit (or word) count, packed so that one 64-bit sum
// adds both: the token count of a group or frame stays below 2^32.
__device__ unsigned long long pack_sizes(std::uint32_t tokens, std::uint32_t raw) {
    return (static_cast<unsigned long long>(raw) << 32) | tokens;
}

// Each warp takes 32 consecutive block/channel items: every lane counts its own
// item's non-zero-count token, then the warp tokenizes the coefficients of the
// items with non-zeros cooperatively, one item at a time. The warps of one wave
// of resident thread blocks claim the 32-item chunks from a counter, so that the
// warps of a thread block end close together.
// The context histograms are too large for shared memory, and the global atomics
// that count the tokens bound the kernel through L2 traffic. Most tokens have a
// small symbol, so each thread block counts the first `private_symbols` symbols
// of every context in shared memory and adds those counts to the global
// histograms at the end. The kernel also records every item's size (pack_sizes of
// its tokens and raw bits) at its index block * 3 + slot, and the token_record of
// each of its tokens at its record_slot, so that the pack kernel does not
// tokenize again.
struct HistogramLaunch {
    unsigned int threads;
    std::uint32_t private_symbols;
};
constexpr PerArch<HistogramLaunch> HISTOGRAM_LAUNCH{
    .default_entry = {.threads = 512, .private_symbols = 1},
    .sm87 = {.threads = 1024, .private_symbols = 3},
};

constexpr std::size_t histogram_shared_bytes(const HistogramLaunch& launch) {
    return AC_NUM_CONTEXTS * launch.private_symbols * sizeof(std::uint32_t);
}

__global__ void __launch_bounds__(HISTOGRAM_LAUNCH[COMPILED_ARCH].threads)
    histogram_kernel(const std::int16_t* ac, const std::int8_t* acs, const std::int32_t* nz_grid,
                     const std::int32_t* nz_exact, const std::uint16_t* orders, std::size_t bw,
                     std::size_t bh, std::size_t nblocks, std::uint32_t* context_histograms,
                     unsigned long long* item_sizes, std::uint32_t* token_records,
                     unsigned int* chunk_counter) {
    constexpr std::uint32_t PRIVATE_SYMBOLS{HISTOGRAM_LAUNCH[COMPILED_ARCH].private_symbols};
    constexpr std::uint32_t PRIVATE_BINS{AC_NUM_CONTEXTS * PRIVATE_SYMBOLS};
    extern __shared__ std::uint32_t private_bins[];
    __shared__ TokenTables tables;
    for (std::uint32_t i{threadIdx.x}; i < PRIVATE_BINS; i += blockDim.x) {
        private_bins[i] = 0;
    }
    const auto bw32{static_cast<std::uint32_t>(bw)};
    for (std::uint32_t i{threadIdx.x}; i < COEFF_ORDER_ENTRIES; i += blockDim.x) {
        const int side{i < coeff_order_offset(16, 0) ? 8
                                                     : (i < coeff_order_offset(32, 0) ? 16 : 32)};
        tables.order_slot[i] = covered_slot_offset(side, bw32, orders[i]);
    }
    for (std::uint32_t i{threadIdx.x}; i < std::size(tables.freq_context); i += blockDim.x) {
        tables.num_nonzero_context[i] = AC_COEFF_NUM_NONZERO_CONTEXT[i];
        tables.freq_context[i] = AC_COEFF_FREQ_CONTEXT[i];
    }
    __syncthreads();
    const unsigned int lane{threadIdx.x % 32};
    // Item indices, block indices and slot offsets within 32 bits, like the
    // layout's token offsets.
    const auto total{static_cast<std::uint32_t>(3 * bw * bh)};
    const auto count = [&](bool active, std::uint32_t symbol, std::uint32_t context) {
        if (active) {
            if (symbol < PRIVATE_SYMBOLS) {
                atomicAdd(&private_bins[context * PRIVATE_SYMBOLS + symbol], 1u);
            } else {
                atomicAdd(&context_histograms[context * AC_CONTEXT_ALPHABET + symbol], 1u);
            }
        }
    };
    const auto nblocks32{static_cast<std::uint32_t>(nblocks)};
    const auto claim_chunk = [&]() -> std::uint32_t {
        unsigned int claimed{0};
        if (lane == 0) {
            claimed = atomicAdd(chunk_counter, 1u);
        }
        return __shfl_sync(~0u, claimed, 0) * 32;
    };
    // A lane's item inputs, loaded unconditionally so that no load waits for the
    // side; nzeros and neighbors are not used for covered items.
    struct ItemInputs {
        int side;
        std::int32_t nzeros;
        NzNeighbors neighbors;
    };
    const auto load_item_inputs = [&](std::uint32_t idx) {
        ItemInputs in{.side = ACS_COVERED, .nzeros = 0, .neighbors = {-1, -1}};
        if (idx < total) {
            const std::uint32_t block{idx / 3};
            const int c{CHANNEL_ORDER[idx % 3]};
            in.side = acs == nullptr ? 8 : acs[block];
            in.nzeros = nz_exact[static_cast<std::uint32_t>(c) * nblocks32 + block];
            in.neighbors =
                load_nz_neighbors(nz_grid, c, nblocks32, bw32, block % bw32, block / bw32);
        }
        return in;
    };
    // The next chunk is claimed and its inputs are loaded before the current
    // chunk's items are walked, so that their latency overlaps the walk.
    std::uint32_t base{claim_chunk()};
    ItemInputs inputs{load_item_inputs(base + lane)};
    while (base < total) {
        const std::uint32_t next_base{claim_chunk()};
        const std::uint32_t idx{base + lane};
        const int side{inputs.side};
        const int c{CHANNEL_ORDER[idx % 3]};
        CoeffItem item{.slot = (static_cast<std::uint32_t>(c) * nblocks32 + idx / 3) *
                               static_cast<std::uint32_t>(COEFFS_PER_BLOCK)};
        std::uint32_t tokens{0};
        std::uint32_t raw_bits{0};
        if (side != ACS_COVERED) {
            const int block_ctx{ac_block_context(c, ac_strategy_order(side))};
            item.order = static_cast<std::uint32_t>(coeff_order_offset(side, c));
            item.contexts = ac_zero_density_offset(block_ctx);
            item.nzeros = static_cast<std::uint32_t>(inputs.nzeros);
            item.log2_covered = side == 16 ? 2u : (side == 32 ? 4u : 0u);
            std::uint32_t symbol{}, nbits{}, bits{}, context{};
            ac_count_token(block_ctx, ac_predicted_nzeros_dev(inputs.neighbors), item.nzeros,
                           symbol, nbits, bits, context);
            count(true, symbol, context);
            token_records[item.slot + record_slot(side, bw32, 0)] =
                token_record(context, symbol, bits);
            tokens = 1;
            raw_bits = nbits;
        }
        const ItemInputs next_inputs{load_item_inputs(next_base + lane)};
        unsigned int pending{__ballot_sync(~0u, side != ACS_COVERED && item.nzeros != 0)};
        while (pending != 0) {
            const int src{__ffs(pending) - 1};
            pending &= pending - 1;
            const CoeffItem src_item{broadcast(item, src)};
            // The record slot of the coefficient tokens j0..j0 + 31.
            std::uint32_t j0{0};
            std::uint32_t step_slot{src_item.slot};
            std::uint32_t item_tokens{0};
            std::uint32_t item_raw_bits{0};
            warp_for_each_coeff_token(
                ac, tables, src_item, lane,
                [&](bool active, std::uint32_t symbol, std::uint32_t nbits, std::uint32_t bits,
                    std::uint32_t context) {
                    count(active, symbol, context);
                    if (active) {
                        token_records[step_slot + lane] = token_record(context, symbol, bits);
                    }
                    j0 += 32;
                    if (j0 % COEFFS_PER_BLOCK == 0) {
                        step_slot = src_item.slot + covered_slot_offset(src_item.side(), bw32, j0);
                    } else {
                        step_slot += 32;
                    }
                    item_tokens += static_cast<std::uint32_t>(__popc(__ballot_sync(~0u, active)));
                    item_raw_bits += active ? nbits : 0u;
                });
            // Most items code no raw bits at low distances.
            if (__any_sync(~0u, item_raw_bits != 0)) {
                item_raw_bits = warp_sum(item_raw_bits);
            }
            if (lane == static_cast<unsigned int>(src)) {
                tokens += item_tokens;
                raw_bits += item_raw_bits;
            }
        }
        if (idx < total) {
            item_sizes[idx] = pack_sizes(tokens, raw_bits);
        }
        base = next_base;
        inputs = next_inputs;
    }
    __syncthreads();
    for (std::uint32_t i{threadIdx.x}; i < PRIVATE_BINS; i += blockDim.x) {
        if (private_bins[i] != 0) {
            atomicAdd(&context_histograms[(i / PRIVATE_SYMBOLS) * AC_CONTEXT_ALPHABET +
                                          i % PRIVATE_SYMBOLS],
                      private_bins[i]);
        }
    }
}

// An AC group's items are split into 32-item chunks (AC_GROUP_CHUNKS chunk
// slots per group; slots past a partial group's items are empty). The chunk
// sizes, scanned within each group and then over the groups, place every
// chunk's tokens and raw bits; the pack kernel scans the item sizes of its chunk
// to place every item.
constexpr unsigned int AC_CHUNK_THREADS = 128;
constexpr std::size_t AC_GROUP_ITEMS = AC_GROUP_BLOCKS * AC_GROUP_BLOCKS * 3;
constexpr int AC_GROUP_CHUNKS = static_cast<int>(AC_GROUP_ITEMS / 32);
constexpr unsigned int AC_LAYOUT_THREADS = 256;
static_assert(AC_GROUP_CHUNKS % 32 == 0 && AC_LAYOUT_THREADS % 32 == 0 &&
              AC_GROUP_CHUNKS <= AC_LAYOUT_THREADS);
constexpr unsigned int AC_PACK_MIN_BLOCKS = 10;

// Word offsets in the ac_counter_words buffer: the histogram's chunk counter,
// the layout's group ticket, the layout's per-group look-back states, then the
// pack's chunk counter per first group of an ac_pack_tokens call.
constexpr std::size_t HISTOGRAM_COUNTER = 0;
constexpr std::size_t LAYOUT_TICKET = 1;
constexpr std::size_t LAYOUT_STATES = 2;

constexpr std::size_t pack_counter(std::size_t num_groups, std::size_t group_begin) {
    return LAYOUT_STATES + num_groups + group_begin;
}

// A group's look-back state: unset (zeroed counters), then its own size
// (aggregate) published, then its prefix over groups 0..g (inclusive).
constexpr std::uint32_t PREFIX_AGGREGATE = 1;
constexpr std::uint32_t PREFIX_INCLUSIVE = 2;

__device__ void publish_prefix(std::uint32_t* state, unsigned long long* value,
                               unsigned long long v, std::uint32_t kind) {
    *static_cast<volatile unsigned long long*>(value) = v;
    __threadfence();
    *static_cast<volatile std::uint32_t*>(state) = kind;
}

// One thread block per AC group, which takes its group from a ticket so that
// every earlier group's block is already running: it scans its chunk sizes,
// then warp 0 adds the earlier groups' sizes by a decoupled look-back over
// their published states, 32 groups at a time, nearest first, up to the first
// inclusive prefix. The block then zeroes its group's raw words, which the pack
// kernel ORs into.
__global__ void __launch_bounds__(AC_LAYOUT_THREADS)
    ac_token_layout_kernel(const unsigned long long* item_sizes, std::uint32_t bw, std::uint32_t bh,
                           std::uint32_t xg, std::uint32_t num_groups,
                           unsigned long long* aggregates, unsigned long long* inclusives,
                           std::uint32_t* counters, unsigned long long* chunk_base,
                           std::uint32_t* layout, unsigned long long* raw) {
    __shared__ unsigned long long chunk_sizes[AC_GROUP_CHUNKS];
    __shared__ std::uint32_t ticket;
    __shared__ unsigned long long group_offset;
    const unsigned int lane{threadIdx.x % 32};
    const unsigned int warp{threadIdx.x / 32};
    if (threadIdx.x == 0) {
        ticket = atomicAdd(&counters[LAYOUT_TICKET], 1u);
    }
    __syncthreads();
    const std::uint32_t g{ticket};
    const std::uint32_t bx0{g % xg * static_cast<std::uint32_t>(AC_GROUP_BLOCKS)};
    const std::uint32_t by0{g / xg * static_cast<std::uint32_t>(AC_GROUP_BLOCKS)};
    const std::uint32_t gbw{min(static_cast<std::uint32_t>(AC_GROUP_BLOCKS), bw - bx0)};
    const std::uint32_t gbh{min(static_cast<std::uint32_t>(AC_GROUP_BLOCKS), bh - by0)};
    for (std::uint32_t q{warp}; q < AC_GROUP_CHUNKS; q += AC_LAYOUT_THREADS / 32) {
        const std::uint32_t i{q * 32 + lane};
        unsigned long long size{0};
        if (i < gbw * gbh * 3) {
            const std::uint32_t bidx{i / 3};
            size = item_sizes[((by0 + bidx / gbw) * bw + bx0 + bidx % gbw) * 3 + i % 3];
        }
        size = warp_sum(size);
        if (lane == 0) {
            chunk_sizes[q] = size;
        }
    }
    __syncthreads();
    unsigned long long group_size{0};
    const unsigned long long base{block_scan_exclusive(
        threadIdx.x < AC_GROUP_CHUNKS ? chunk_sizes[threadIdx.x] : 0ull, group_size)};
    if (threadIdx.x < AC_GROUP_CHUNKS) {
        chunk_base[g * AC_GROUP_CHUNKS + threadIdx.x] = base;
    }
    const auto group_raw_bits{static_cast<std::uint32_t>(group_size >> 32)};
    if (warp == 0) {
        std::uint32_t* const states{counters + LAYOUT_STATES};
        const unsigned long long aggregate{
            pack_sizes(static_cast<std::uint32_t>(group_size), (group_raw_bits + 63) / 64)};
        unsigned long long exclusive{0};
        if (g != 0) {
            if (lane == 0) {
                publish_prefix(&states[g], &aggregates[g], aggregate, PREFIX_AGGREGATE);
            }
            // Group 0 publishes its inclusive prefix directly, so a window
            // that reaches it stops there; lanes past group 0 act as inclusive
            // and lie beyond it.
            for (std::uint32_t end{g};; end -= 32) {
                const bool valid{lane < end};
                const std::uint32_t pred{end - 1 - lane};
                std::uint32_t state{PREFIX_INCLUSIVE};
                do {
                    if (valid) {
                        state = load_coherent(&states[pred]);
                    }
                } while (__any_sync(~0u, state == 0));
                __threadfence();
                const unsigned int inclusive_lanes{__ballot_sync(~0u, state == PREFIX_INCLUSIVE)};
                const unsigned int stop{
                    inclusive_lanes == 0 ? 32u
                                         : static_cast<unsigned int>(__ffs(inclusive_lanes) - 1)};
                unsigned long long v{0};
                if (lane < stop) {
                    v = load_coherent(&aggregates[pred]);
                } else if (lane == stop) {
                    v = load_coherent(&inclusives[pred]);
                }
                exclusive += warp_sum(v);
                if (inclusive_lanes != 0) {
                    break;
                }
            }
        }
        if (lane == 0) {
            publish_prefix(&states[g], &inclusives[g], exclusive + aggregate, PREFIX_INCLUSIVE);
            std::uint32_t* const token_offset{layout};
            std::uint32_t* const raw_offset{layout + num_groups + 1};
            token_offset[g] = static_cast<std::uint32_t>(exclusive);
            raw_offset[g] = static_cast<std::uint32_t>(exclusive >> 32);
            layout[2 * (num_groups + 1) + g] = group_raw_bits;
            if (g == num_groups - 1) {
                token_offset[num_groups] = static_cast<std::uint32_t>(exclusive + aggregate);
                raw_offset[num_groups] = static_cast<std::uint32_t>((exclusive + aggregate) >> 32);
            }
            group_offset = exclusive;
        }
    }
    __syncthreads();
    const std::size_t raw_begin{group_offset >> 32};
    const std::size_t raw_end{raw_begin + (group_raw_bits + 63) / 64};
    for (std::size_t w{raw_begin + threadIdx.x}; w < raw_end; w += AC_LAYOUT_THREADS) {
        raw[w] = 0;
    }
}

__device__ void put_raw_bits(unsigned long long* raw, unsigned long long pos, std::uint32_t bits,
                             std::uint32_t n) {
    if (n == 0) {
        return;
    }
    const auto shift{static_cast<std::uint32_t>(pos & 63)};
    atomicOr(&raw[pos >> 6], static_cast<unsigned long long>(bits) << shift);
    if (shift + n > 64) {
        atomicOr(&raw[(pos >> 6) + 1], static_cast<unsigned long long>(bits) >> (64 - shift));
    }
}

__device__ std::uint16_t token_entry(const std::uint8_t* context_map, std::uint32_t context,
                                     std::uint32_t symbol) {
    return static_cast<std::uint16_t>((static_cast<std::uint32_t>(__ldg(&context_map[context]))
                                       << bitstream::TOKEN_CLUSTER_SHIFT) |
                                      symbol);
}

// Writes the tokens of a chunk at their layout positions, from their records.
// The chunk's items are consecutive in the layout, so the chunk's token f goes
// to the chunk's first position + f, and its raw bits follow those of tokens
// 0..f-1: each step takes the next 32 tokens of the chunk, across item
// boundaries, and each lane finds its token's item by a binary search over the
// items' inclusive token counts. The next step's records are loaded before the
// current step is written, so their latency overlaps the writes.
__device__ void ac_pack_chunk(std::size_t q, const std::int8_t* acs,
                              const std::uint32_t* token_records, std::size_t bw, std::size_t bh,
                              std::size_t nblocks, std::size_t xg, const std::uint8_t* context_map,
                              const unsigned long long* item_sizes,
                              const unsigned long long* chunk_base, const std::uint32_t* layout,
                              std::size_t num_groups, std::uint16_t* entries,
                              unsigned long long* raw) {
    const std::size_t g{q / AC_GROUP_CHUNKS};
    const GroupExtent e{group_extent(g, bw, bh, xg)};
    const unsigned int lane{threadIdx.x % 32};
    const std::size_t i{(q % AC_GROUP_CHUNKS) * 32 + lane};
    std::uint32_t tokens{0};
    int side{8};
    // The item's first record, within 32 bits like the layout's token offsets.
    std::uint32_t records{0};
    if (i < e.gbw * e.gbh * 3) {
        const std::size_t bidx{i / 3};
        const std::size_t block{(e.by0 + bidx / e.gbw) * bw + e.bx0 + bidx % e.gbw};
        tokens = static_cast<std::uint32_t>(item_sizes[block * 3 + i % 3]);
        side = acs == nullptr ? 8 : acs[block];
        records = static_cast<std::uint32_t>(
            (static_cast<std::size_t>(CHANNEL_ORDER[i % 3]) * nblocks + block) * COEFFS_PER_BLOCK);
    }
    const std::uint32_t token_end{warp_inclusive_sum(tokens, lane)};
    const std::uint32_t token_begin{token_end - tokens};
    const std::uint32_t chunk_tokens{__shfl_sync(~0u, token_end, 31)};
    const unsigned long long base{chunk_base[q]};
    const std::uint32_t first_token{layout[g] + static_cast<std::uint32_t>(base)};
    unsigned long long next_raw{static_cast<unsigned long long>(layout[num_groups + 1 + g]) * 64 +
                                (base >> 32)};
    // The record of the chunk's token f, 0 past the chunk's tokens.
    const auto load = [&](std::uint32_t f) -> std::uint32_t {
        unsigned int item{0};
        for (unsigned int step{16}; step > 0; step >>= 1) {
            if (__shfl_sync(~0u, token_end, item + step - 1) <= f) {
                item += step;
            }
        }
        const std::uint32_t t{f - __shfl_sync(~0u, token_begin, item)};
        const int item_side{__shfl_sync(~0u, side, item)};
        const std::uint32_t item_records{__shfl_sync(~0u, records, item)};
        return f < chunk_tokens
                   ? token_records[item_records +
                                   record_slot(item_side, static_cast<std::uint32_t>(bw), t)]
                   : 0u;
    };
    std::uint32_t record{load(lane)};
    for (std::uint32_t f0{0}; f0 < chunk_tokens; f0 += 32) {
        const std::uint32_t f{f0 + lane};
        const std::uint32_t next_record{f0 + 32 < chunk_tokens ? load(f + 32) : 0u};
        const std::uint32_t symbol{(record & ((1u << RECORD_CONTEXT_SHIFT) - 1)) >>
                                   RECORD_SYMBOL_SHIFT};
        const std::uint32_t bits{record & ((1u << RECORD_SYMBOL_SHIFT) - 1)};
        if (f < chunk_tokens) {
            entries[first_token + f] =
                token_entry(context_map, record >> RECORD_CONTEXT_SHIFT, symbol);
        }
        record = next_record;
        const std::uint32_t n{symbol_raw_bits(symbol)};
        if (__any_sync(~0u, n != 0)) {
            const std::uint32_t end{warp_inclusive_sum(n, lane)};
            put_raw_bits(raw, next_raw + end - n, bits, n);
            next_raw += __shfl_sync(~0u, end, 31);
        }
    }
}

// Chunk costs vary widely and a thread block holds its slot until its slowest
// warp ends, so the warps of a one-wave grid claim chunks from a counter
// instead of taking fixed ones. Every chunk's output positions are precomputed,
// so the claim order does not change the output.
__global__ void __launch_bounds__(AC_CHUNK_THREADS, AC_PACK_MIN_BLOCKS)
    ac_pack_kernel(const std::int8_t* acs, const std::uint32_t* token_records, std::size_t bw,
                   std::size_t bh, std::size_t nblocks, std::size_t xg, std::size_t group_begin,
                   std::size_t group_end, const std::uint8_t* context_map,
                   const unsigned long long* item_sizes, const unsigned long long* chunk_base,
                   const std::uint32_t* layout, std::size_t num_groups, std::uint16_t* entries,
                   unsigned long long* raw, unsigned int* chunk_counter) {
    const std::size_t num_chunks{(group_end - group_begin) * AC_GROUP_CHUNKS};
    for (;;) {
        unsigned int claimed{0};
        if (threadIdx.x % 32 == 0) {
            claimed = atomicAdd(chunk_counter, 1u);
        }
        claimed = __shfl_sync(~0u, claimed, 0);
        if (claimed >= num_chunks) {
            return;
        }
        ac_pack_chunk(group_begin * AC_GROUP_CHUNKS + claimed, acs, token_records, bw, bh, nblocks,
                      xg, context_map, item_sizes, chunk_base, layout, num_groups, entries, raw);
    }
}

// --- AC context clustering (see ac_clustering.h) -------------------------------

static_assert(AC_MAX_CLUSTERS == 32, "the assignment kernels take one cluster per lane");

// The clustering after context_stats_kernel runs as one cooperatively launched
// kernel, every thread block resident, whose Lloyd iterations are separated by
// grid barriers, cheaper than a launch per iteration.
constexpr unsigned int CLUSTER_THREADS = 512;
constexpr std::size_t CLUSTER_HISTOGRAM_WORDS{AC_MAX_CLUSTERS * AC_CONTEXT_ALPHABET};

constexpr std::size_t NUM_CONTEXTS{AC_NUM_CONTEXTS};

constexpr unsigned int STATS_THREADS = 256;
constexpr std::uint32_t STATS_CONTEXTS_PER_WARP = 8;
constexpr std::uint32_t STATS_CONTEXTS_PER_BLOCK{STATS_CONTEXTS_PER_WARP * STATS_THREADS / 32};

// The contexts covered by each thread of list_active_contexts.
constexpr std::uint32_t LIST_SPAN{(NUM_CONTEXTS + CLUSTER_THREADS - 1) / CLUSTER_THREADS};
static_assert(LIST_SPAN <= 16 && NUM_CONTEXTS < (1u << 16), "a segment packs two 16-bit fields");

struct ClusterScratch {
    // From `refill_keys` (a cluster's ac_refill_key nominee) to `claims`, zeroed
    // together before the launch.
    std::uint64_t* refill_keys;
    // The cluster histograms of the initial map and after each Lloyd assignment.
    std::uint32_t* cluster_hist;
    std::uint32_t* arrivals;
    std::uint32_t* alphabet;
    // The contexts claimed so far by each Lloyd assignment.
    std::uint32_t* claims;
    std::uint32_t* totals;
    std::uint32_t* first_context;
    std::uint32_t* num_active;
    // Segment t covers the LIST_SPAN contexts from t * LIST_SPAN: the number of
    // contexts with tokens before them in its high half, and a flag per context
    // with tokens in its low half.
    std::uint32_t* segments;
    std::uint16_t* active;
    std::uint8_t* assignment;
};

constexpr std::size_t CLUSTER_ZEROED_BYTES{
    AC_MAX_CLUSTERS * sizeof(std::uint64_t) +
    ((AC_CLUSTER_LLOYD_ITERATIONS + 1) * CLUSTER_HISTOGRAM_WORDS + 2 +
     AC_CLUSTER_LLOYD_ITERATIONS) *
        sizeof(std::uint32_t)};

// Layout sized by ac_cluster_scratch_bytes; the 64-bit array comes first so every
// array is naturally aligned.
ClusterScratch carve_cluster_scratch(std::uint8_t* scratch) {
    ClusterScratch s{};
    s.refill_keys = reinterpret_cast<std::uint64_t*>(scratch);
    s.cluster_hist = reinterpret_cast<std::uint32_t*>(s.refill_keys + AC_MAX_CLUSTERS);
    s.arrivals = s.cluster_hist + (AC_CLUSTER_LLOYD_ITERATIONS + 1) * CLUSTER_HISTOGRAM_WORDS;
    s.alphabet = s.arrivals + 1;
    s.claims = s.alphabet + 1;
    s.totals = s.claims + AC_CLUSTER_LLOYD_ITERATIONS;
    s.first_context = s.totals + NUM_CONTEXTS;
    s.num_active = s.first_context + AC_MAX_CLUSTERS;
    s.segments = s.num_active + 1;
    s.active = reinterpret_cast<std::uint16_t*>(s.segments + CLUSTER_THREADS);
    s.assignment = reinterpret_cast<std::uint8_t*>(s.active + NUM_CONTEXTS);
    return s;
}

// The (value, index) pair of the lowest value, the lowest index among equal
// values, over the warp.
__device__ void warp_argmin(std::int64_t& value, std::uint32_t& index) {
    for (unsigned int d{16}; d > 0; d >>= 1) {
        const std::int64_t other_value{__shfl_xor_sync(~0u, value, d)};
        const std::uint32_t other_index{__shfl_xor_sync(~0u, index, d)};
        if (other_value < value || (other_value == value && other_index < index)) {
            value = other_value;
            index = other_index;
        }
    }
}

// Half a warp per context, each lane loading 4 of its bins: its token total,
// the frame's alphabet and the histograms of the ac_initial_cluster map. A warp
// issues the loads of all its contexts before reducing any, so that the
// reductions wait on none.
__global__ void __launch_bounds__(STATS_THREADS)
    context_stats_kernel(const std::uint32_t* context_histograms, ClusterScratch s) {
    static_assert(AC_CONTEXT_ALPHABET == 64);
    constexpr std::uint32_t STEPS{STATS_CONTEXTS_PER_WARP / 2};
    const unsigned int lane{threadIdx.x % 32};
    const std::uint32_t quad{lane % 16};
    const std::uint32_t first{blockIdx.x * STATS_CONTEXTS_PER_BLOCK +
                              threadIdx.x / 32 * STATS_CONTEXTS_PER_WARP + lane / 16};
    uint4 quads[STEPS];
#pragma unroll
    for (std::uint32_t k{0}; k < STEPS; ++k) {
        const std::uint32_t context{first + 2 * k};
        quads[k] = context < NUM_CONTEXTS
                       ? reinterpret_cast<const uint4*>(context_histograms +
                                                        context * AC_CONTEXT_ALPHABET)[quad]
                       : uint4{};
    }
    std::uint32_t alphabet{0};
#pragma unroll
    for (std::uint32_t k{0}; k < STEPS; ++k) {
        const std::uint32_t context{first + 2 * k};
        const std::uint32_t bins[4]{quads[k].x, quads[k].y, quads[k].z, quads[k].w};
        std::uint32_t total{0};
        for (std::uint32_t i{0}; i < 4; ++i) {
            total += bins[i];
            if (bins[i] != 0) {
                alphabet = max(alphabet, 4 * quad + i + 1);
            }
        }
        // Offsets below 16 stay within the context's half warp.
        for (unsigned int d{8}; d > 0; d >>= 1) {
            total += __shfl_xor_sync(~0u, total, d);
        }
        if (context < NUM_CONTEXTS) {
            std::uint32_t* const initial{
                s.cluster_hist + ac_initial_cluster(context) * AC_CONTEXT_ALPHABET + 4 * quad};
            for (std::uint32_t i{0}; i < 4; ++i) {
                if (bins[i] != 0) {
                    atomicAdd(&initial[i], bins[i]);
                }
            }
            if (quad == 0) {
                s.totals[context] = total;
            }
        }
    }
    alphabet = warp_max(alphabet);
    if (lane == 0 && alphabet != 0) {
        atomicMax(s.alphabet, alphabet);
    }
}

// All thread blocks of the grid reach the barrier before any leaves it.
// `arrivals` counts the blocks' arrivals since the launch (zeroed before it), and
// `barriers` the barriers passed so far, the same in every thread.
__device__ void grid_barrier(std::uint32_t* arrivals, std::uint32_t& barriers) {
    ++barriers;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(arrivals, 1u);
        const std::uint32_t target{barriers * gridDim.x};
        while (*static_cast<volatile std::uint32_t*>(arrivals) < target) {
        }
        __threadfence();
    }
    __syncthreads();
}

// Shared memory of cluster_contexts_kernel. A refill moves context
// move_context[m] from cluster move_from[m] to the empty move_to[m].
struct ClusterShared {
    std::int32_t table[AC_LOG2_TABLE_SIZE + 1];
    std::uint32_t counts[CLUSTER_HISTOGRAM_WORDS];
    // Padded by a word so that lane j reading row j hits a distinct bank.
    std::int32_t bin_log2[AC_MAX_CLUSTERS][AC_CONTEXT_ALPHABET + 1];
    std::int32_t total_log2[AC_MAX_CLUSTERS];
    std::uint32_t move_context[AC_MAX_CLUSTERS];
    std::uint32_t move_from[AC_MAX_CLUSTERS];
    std::uint32_t move_to[AC_MAX_CLUSTERS];
    std::uint32_t num_moves;
    std::uint32_t rank[AC_MAX_CLUSTERS];
    std::uint32_t inverse[AC_MAX_CLUSTERS];
    std::uint32_t first_context[AC_MAX_CLUSTERS];
    std::uint32_t context_bins[CLUSTER_THREADS / 32][AC_CONTEXT_ALPHABET];
};

// Thread block 0 lists the contexts with tokens in context order and records
// the segments, while the others wait at the first barrier.
__device__ void list_active_contexts(const ClusterScratch& s) {
    const std::uint32_t first{threadIdx.x * LIST_SPAN};
    std::uint32_t flags{0};
#pragma unroll
    for (std::uint32_t k{0}; k < LIST_SPAN; ++k) {
        if (first + k < NUM_CONTEXTS && s.totals[first + k] != 0) {
            flags |= 1u << k;
        }
    }
    unsigned long long num_active{0};
    auto slot{static_cast<std::uint32_t>(
        block_scan_exclusive(static_cast<unsigned long long>(__popc(flags)), num_active))};
    s.segments[threadIdx.x] = slot << 16 | flags;
    for (std::uint32_t m{flags}; m != 0; m &= m - 1) {
        s.active[slot] = static_cast<std::uint16_t>(first + __ffs(static_cast<int>(m)) - 1);
        ++slot;
    }
    if (threadIdx.x < AC_MAX_CLUSTERS) {
        s.first_context[threadIdx.x] = UINT32_MAX;
    }
    if (threadIdx.x == 0) {
        *s.num_active = static_cast<std::uint32_t>(num_active);
    }
}

// A warp per context with tokens, claimed from `claims` so that the warps end
// close together, lane j weighing cluster j on the context's bins, staged in the
// warp's slot of `sh.context_bins` so that every lane reads them from shared
// memory. The warp then adds the context's histogram to its cluster's in
// `cluster_hist`, and returns the cluster to `done`.
template <typename Cost, typename Done>
__device__ void assign_contexts(const std::uint32_t* context_histograms, const ClusterScratch& s,
                                ClusterShared& sh, std::uint32_t num_active, std::uint32_t* claims,
                                std::uint32_t* cluster_hist, Cost cost, Done done) {
    static_assert(AC_CONTEXT_ALPHABET == 64);
    const unsigned int lane{threadIdx.x % 32};
    std::uint32_t* const bins{sh.context_bins[threadIdx.x / 32]};
    const auto claim = [&]() {
        std::uint32_t claimed{0};
        if (lane == 0) {
            claimed = atomicAdd(claims, 1u);
        }
        return claimed;
    };
    // Each claim is read only after the previous context's work, which hides its
    // latency.
    std::uint32_t a{__shfl_sync(~0u, claim(), 0)};
    while (a < num_active) {
        const std::uint32_t next{claim()};
        const std::uint32_t context{load_coherent(&s.active[a])};
        const std::uint32_t lo{context_histograms[context * AC_CONTEXT_ALPHABET + lane]};
        const std::uint32_t hi{context_histograms[context * AC_CONTEXT_ALPHABET + lane + 32]};
        __syncwarp();
        bins[lane] = lo;
        bins[lane + 32] = hi;
        __syncwarp();
        std::int64_t value{cost(AcHistogramRef{bins, s.totals[context]}, lane)};
        std::uint32_t index{lane};
        warp_argmin(value, index);
        if (lo != 0) {
            atomicAdd(&cluster_hist[index * AC_CONTEXT_ALPHABET + lane], lo);
        }
        if (hi != 0) {
            atomicAdd(&cluster_hist[index * AC_CONTEXT_ALPHABET + lane + 32], hi);
        }
        if (lane == 0) {
            done(context, index);
        }
        a = __shfl_sync(~0u, next, 0);
    }
}

// The smoothed log2 terms of the clusters in `sh.counts`; a cluster without
// tokens gets total_log2 -1.
__device__ void cluster_log2(ClusterShared& sh, std::uint32_t alphabet) {
    const unsigned int lane{threadIdx.x % 32};
    for (std::uint32_t j{threadIdx.x / 32}; j < AC_MAX_CLUSTERS; j += blockDim.x / 32) {
        const std::uint32_t lo{sh.counts[j * AC_CONTEXT_ALPHABET + lane]};
        const std::uint32_t hi{sh.counts[j * AC_CONTEXT_ALPHABET + lane + 32]};
        sh.bin_log2[j][lane] = ac_smoothed_bin_log2(lo, sh.table);
        sh.bin_log2[j][lane + 32] = ac_smoothed_bin_log2(hi, sh.table);
        const std::uint32_t total{warp_sum(lo + hi)};
        if (lane == 0) {
            sh.total_log2[j] = total != 0 ? ac_smoothed_total_log2(total, alphabet, sh.table) : -1;
        }
    }
    __syncthreads();
}

// The refill of the empty clusters (see ac_clustering.h), on the clusters in
// `sh` and the assignment that produced them. A warp per context, lane i
// summing the terms of bins i and i + 32, reduces the context's key into its
// cluster's nominee; after a grid barrier, every thread block ranks the
// nominees and applies the moves to its own `sh`, so that the next assignment
// sees them without another barrier.
__device__ void refill_empty_clusters(const std::uint32_t* context_histograms,
                                      const ClusterScratch& s, ClusterShared& sh,
                                      std::uint32_t num_active, std::uint32_t alphabet,
                                      std::uint32_t& barriers) {
    static_assert(AC_CONTEXT_ALPHABET == 64);
    const unsigned int lane{threadIdx.x % 32};
    for (std::uint32_t a{(blockIdx.x * blockDim.x + threadIdx.x) / 32}; a < num_active;
         a += gridDim.x * blockDim.x / 32) {
        const std::uint32_t context{load_coherent(&s.active[a])};
        const std::uint32_t cluster{load_coherent(&s.assignment[context])};
        const auto bin_term = [&](std::uint32_t symbol) -> std::int64_t {
            const std::uint32_t count{context_histograms[context * AC_CONTEXT_ALPHABET + symbol]};
            return count != 0 ? ac_refill_bin_term(count, sh.bin_log2[cluster][symbol], sh.table)
                              : 0;
        };
        const std::int64_t bin_terms{warp_sum(bin_term(lane) + bin_term(lane + 32))};
        if (lane == 0) {
            const std::uint64_t excess{
                ac_refill_excess(s.totals[context], bin_terms, sh.total_log2[cluster], sh.table)};
            atomicMax(reinterpret_cast<unsigned long long*>(&s.refill_keys[cluster]),
                      static_cast<unsigned long long>(ac_refill_key(excess, context)));
        }
    }
    grid_barrier(s.arrivals, barriers);
    if (threadIdx.x < 32) {
        const std::uint32_t j{threadIdx.x};
        const std::uint64_t key{load_coherent(&s.refill_keys[j])};
        const unsigned int empty{__ballot_sync(~0u, sh.total_log2[j] < 0)};
        const std::uint32_t num_nominees{
            static_cast<std::uint32_t>(__popc(__ballot_sync(~0u, key != 0)))};
        std::uint32_t rank{0};
        for (unsigned int k{0}; k < 32; ++k) {
            rank += __shfl_sync(~0u, key, k) > key ? 1 : 0;
        }
        const std::uint32_t num_moves{min(num_nominees, static_cast<std::uint32_t>(__popc(empty)))};
        if (key != 0 && rank < num_moves) {
            unsigned int slots{empty};
            for (std::uint32_t r{0}; r < rank; ++r) {
                slots &= slots - 1;
            }
            sh.move_context[rank] = ac_refill_key_context(key);
            sh.move_from[rank] = j;
            sh.move_to[rank] = static_cast<std::uint32_t>(__ffs(static_cast<int>(slots)) - 1);
        }
        if (j == 0) {
            sh.num_moves = num_moves;
        }
    }
    __syncthreads();
    // The moves touch distinct clusters: one nominee per cluster, into distinct
    // empty ones.
    for (std::uint32_t m{threadIdx.x / 32}; m < sh.num_moves; m += blockDim.x / 32) {
        for (std::uint32_t sym{lane}; sym < AC_CONTEXT_ALPHABET; sym += 32) {
            const std::uint32_t count{
                context_histograms[sh.move_context[m] * AC_CONTEXT_ALPHABET + sym]};
            sh.counts[sh.move_from[m] * AC_CONTEXT_ALPHABET + sym] -= count;
            sh.counts[sh.move_to[m] * AC_CONTEXT_ALPHABET + sym] = count;
        }
    }
    __syncthreads();
    cluster_log2(sh, alphabet);
}

// The finish reads the last Lloyd assignment.
static_assert(AC_CLUSTER_LLOYD_ITERATIONS >= 1);

__global__ void cluster_contexts_kernel(const std::uint32_t* context_histograms, ClusterScratch s,
                                        AcClustering* out) {
    __shared__ ClusterShared sh;
    for (unsigned int i{threadIdx.x}; i <= AC_LOG2_TABLE_SIZE; i += blockDim.x) {
        sh.table[i] = AC_LOG2_TABLE[i];
    }
    std::uint32_t barriers{0};
    if (blockIdx.x == 0) {
        list_active_contexts(s);
    }
    grid_barrier(s.arrivals, barriers);
    const std::uint32_t num_active{load_coherent(s.num_active)};
    const std::uint32_t alphabet{load_coherent(s.alphabet)};

    // Lloyd assignments: every context moves to the non-empty cluster that codes
    // it in the fewest bits.
    for (int it{0}; it < AC_CLUSTER_LLOYD_ITERATIONS; ++it) {
        const std::uint32_t* const clusters{s.cluster_hist + it * CLUSTER_HISTOGRAM_WORDS};
        for (std::uint32_t i{threadIdx.x}; i < CLUSTER_HISTOGRAM_WORDS; i += blockDim.x) {
            sh.counts[i] = load_coherent(&clusters[i]);
        }
        __syncthreads();
        cluster_log2(sh, alphabet);
        if (it == AC_CLUSTER_REFILL_ITERATION) {
            refill_empty_clusters(context_histograms, s, sh, num_active, alphabet, barriers);
        }
        const bool last{it + 1 == AC_CLUSTER_LLOYD_ITERATIONS};
        assign_contexts(
            context_histograms, s, sh, num_active, s.claims + it,
            s.cluster_hist + (it + 1) * CLUSTER_HISTOGRAM_WORDS,
            [&](const AcHistogramRef& histogram, unsigned int j) -> std::int64_t {
                if (sh.total_log2[j] < 0) {
                    return INT64_MAX;
                }
                return ac_coding_cost(histogram, alphabet, sh.total_log2[j], sh.bin_log2[j]);
            },
            [&](std::uint32_t context, std::uint32_t cluster) {
                s.assignment[context] = static_cast<std::uint8_t>(cluster);
                if (last) {
                    atomicMin(&s.first_context[cluster], context);
                }
            });
        grid_barrier(s.arrivals, barriers);
    }

    // The non-empty clusters numbered by their first context; a context without
    // tokens takes the cluster of the last context with tokens before it.
    if (threadIdx.x < AC_MAX_CLUSTERS) {
        sh.first_context[threadIdx.x] = load_coherent(&s.first_context[threadIdx.x]);
    }
    __syncthreads();
    std::uint32_t num_clusters{0};
    for (std::uint32_t j{0}; j < AC_MAX_CLUSTERS; ++j) {
        num_clusters += sh.first_context[j] != UINT32_MAX ? 1 : 0;
    }
    if (threadIdx.x < AC_MAX_CLUSTERS && sh.first_context[threadIdx.x] != UINT32_MAX) {
        std::uint32_t r{0};
        for (std::uint32_t j{0}; j < AC_MAX_CLUSTERS; ++j) {
            r += sh.first_context[j] < sh.first_context[threadIdx.x] ? 1 : 0;
        }
        sh.rank[threadIdx.x] = r;
        sh.inverse[r] = threadIdx.x;
    }
    __syncthreads();
    for (std::uint32_t context{blockIdx.x * blockDim.x + threadIdx.x}; context < NUM_CONTEXTS;
         context += gridDim.x * blockDim.x) {
        const std::uint32_t segment{load_coherent(&s.segments[context / LIST_SPAN])};
        const std::uint32_t with_tokens{
            (segment >> 16) +
            static_cast<std::uint32_t>(__popc(segment & ((2u << (context % LIST_SPAN)) - 1)))};
        out->context_map[context] = static_cast<std::uint8_t>(
            with_tokens == 0
                ? 0
                : sh.rank[load_coherent(&s.assignment[load_coherent(&s.active[with_tokens - 1])])]);
    }
    const std::uint32_t* const clusters{s.cluster_hist +
                                        AC_CLUSTER_LLOYD_ITERATIONS * CLUSTER_HISTOGRAM_WORDS};
    for (std::uint32_t i{blockIdx.x * blockDim.x + threadIdx.x}; i < CLUSTER_HISTOGRAM_WORDS;
         i += gridDim.x * blockDim.x) {
        const std::size_t r{i / AC_CONTEXT_ALPHABET};
        out->histograms[i] =
            r < num_clusters
                ? load_coherent(
                      &clusters[sh.inverse[r] * AC_CONTEXT_ALPHABET + i % AC_CONTEXT_ALPHABET])
                : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out->num_clusters = max(num_clusters, 1u);
    }
}

}  // namespace

std::size_t ac_num_groups(std::size_t width, std::size_t height) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xg{(bw + AC_GROUP_BLOCKS - 1) / AC_GROUP_BLOCKS};
    const std::size_t yg{(bh + AC_GROUP_BLOCKS - 1) / AC_GROUP_BLOCKS};
    return xg * yg;
}

bool ac_coeff_orders(const CoeffOrderStats* stats, CoeffOrders* orders, cudaStream_t stream) {
    ensure_constants();
    coeff_orders_kernel<<<3 * ORDER_BLOCKS_PER_CHANNEL, ORDER_THREADS, 0, stream>>>(stats, orders);
    return cudaGetLastError() == cudaSuccess;
}

// The number of thread blocks of `kernel` resident at once on the current
// device, a grid of one wave.
template <typename Kernel>
bool one_wave_blocks(Kernel* kernel, unsigned int threads, std::size_t shared_bytes,
                     std::size_t& blocks) {
    int device{0};
    int sms{0};
    int blocks_per_sm{0};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, kernel, static_cast<int>(threads), shared_bytes) != cudaSuccess ||
        blocks_per_sm == 0) {
        return false;
    }
    blocks = static_cast<std::size_t>(sms) * static_cast<std::size_t>(blocks_per_sm);
    return true;
}

bool ac_build_histogram(const std::int16_t* ac, const std::int8_t* acs, const std::int32_t* nz_grid,
                        const std::int32_t* nz_exact, const CoeffOrders* orders, std::size_t width,
                        std::size_t height, std::uint32_t* context_histograms,
                        std::uint64_t* item_sizes, std::uint32_t* token_records,
                        std::uint32_t* counters, GpuArch arch, cudaStream_t stream) {
    ensure_constants();
    const HistogramLaunch& launch{HISTOGRAM_LAUNCH[arch]};
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t nblocks{bw * bh};
    if (cudaMemsetAsync(context_histograms, 0,
                        AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET * sizeof(std::uint32_t),
                        stream) != cudaSuccess ||
        cudaMemsetAsync(counters, 0, ac_counter_words(width, height) * sizeof(std::uint32_t),
                        stream) != cudaSuccess) {
        return false;
    }
    const std::size_t shared_bytes{histogram_shared_bytes(launch)};
    std::size_t wave{0};
    if (cudaFuncSetAttribute(&histogram_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_bytes)) != cudaSuccess ||
        !one_wave_blocks(&histogram_kernel, launch.threads, shared_bytes, wave)) {
        return false;
    }
    const std::size_t total{3 * nblocks};
    const unsigned int blocks{
        static_cast<unsigned int>(std::min(wave, (total + launch.threads - 1) / launch.threads))};
    histogram_kernel<<<blocks, launch.threads, shared_bytes, stream>>>(
        ac, acs, nz_grid, nz_exact, orders->order, bw, bh, nblocks, context_histograms,
        reinterpret_cast<unsigned long long*>(item_sizes), token_records,
        counters + HISTOGRAM_COUNTER);
    return cudaGetLastError() == cudaSuccess;
}

std::size_t ac_counter_words(std::size_t width, std::size_t height) {
    return pack_counter(ac_num_groups(width, height), ac_num_groups(width, height));
}

std::size_t ac_token_chunks(std::size_t width, std::size_t height) {
    return ac_num_groups(width, height) * AC_GROUP_CHUNKS;
}

std::size_t ac_token_layout_scratch_bytes(std::size_t width, std::size_t height) {
    return 2 * ac_num_groups(width, height) * sizeof(unsigned long long);
}

std::size_t ac_max_tokens(std::size_t width, std::size_t height) {
    // Per channel, a first-block of side N codes its count token and at most its
    // N * N - (N / 8)^2 coefficients: at most 64 tokens per covered 8x8 block.
    return 3 * (width / 8) * (height / 8) * COEFFS_PER_BLOCK;
}

std::size_t ac_max_raw_words(std::size_t width, std::size_t height) {
    return ac_max_tokens(width, height) * AC_MAX_TOKEN_RAW_BITS / 64 + ac_num_groups(width, height);
}

bool ac_token_layout(const std::uint64_t* item_sizes, std::size_t width, std::size_t height,
                     std::uint8_t* scratch, std::uint32_t* counters, std::uint64_t* chunk_base,
                     std::uint32_t* layout, std::uint64_t* raw, cudaStream_t stream) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xg{(bw + AC_GROUP_BLOCKS - 1) / AC_GROUP_BLOCKS};
    const std::size_t num_groups{ac_num_groups(width, height)};
    auto* const aggregates{reinterpret_cast<unsigned long long*>(scratch)};
    ac_token_layout_kernel<<<static_cast<unsigned int>(num_groups), AC_LAYOUT_THREADS, 0, stream>>>(
        reinterpret_cast<const unsigned long long*>(item_sizes), static_cast<std::uint32_t>(bw),
        static_cast<std::uint32_t>(bh), static_cast<std::uint32_t>(xg),
        static_cast<std::uint32_t>(num_groups), aggregates, aggregates + num_groups, counters,
        reinterpret_cast<unsigned long long*>(chunk_base), layout,
        reinterpret_cast<unsigned long long*>(raw));
    return cudaGetLastError() == cudaSuccess;
}

bool ac_pack_tokens(const std::int8_t* acs, const std::uint32_t* token_records, std::size_t width,
                    std::size_t height, const std::uint8_t* context_map,
                    const std::uint64_t* item_sizes, const std::uint64_t* chunk_base,
                    const std::uint32_t* layout, std::size_t group_begin, std::size_t group_end,
                    std::uint16_t* entries, std::uint64_t* raw, std::uint32_t* counters,
                    cudaStream_t stream) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xg{(bw + AC_GROUP_BLOCKS - 1) / AC_GROUP_BLOCKS};
    const std::size_t num_groups{ac_num_groups(width, height)};
    std::size_t wave{0};
    if (!one_wave_blocks(&ac_pack_kernel, AC_CHUNK_THREADS, 0, wave)) {
        return false;
    }
    const std::size_t num_chunks{(group_end - group_begin) * AC_GROUP_CHUNKS};
    const std::size_t chunks_per_cta{AC_CHUNK_THREADS / 32};
    ac_pack_kernel<<<static_cast<unsigned int>(
                         std::min(wave, (num_chunks + chunks_per_cta - 1) / chunks_per_cta)),
                     AC_CHUNK_THREADS, 0, stream>>>(
        acs, token_records, bw, bh, bw * bh, xg, group_begin, group_end, context_map,
        reinterpret_cast<const unsigned long long*>(item_sizes),
        reinterpret_cast<const unsigned long long*>(chunk_base), layout, num_groups, entries,
        reinterpret_cast<unsigned long long*>(raw),
        counters + pack_counter(num_groups, group_begin));
    return cudaGetLastError() == cudaSuccess;
}

std::size_t ac_cluster_scratch_bytes() {
    return NUM_CONTEXTS * (sizeof(std::uint32_t) + sizeof(std::uint16_t) + sizeof(std::uint8_t)) +
           CLUSTER_ZEROED_BYTES + (AC_MAX_CLUSTERS + 1 + CLUSTER_THREADS) * sizeof(std::uint32_t);
}

bool ac_cluster_contexts(const std::uint32_t* context_histograms, std::uint8_t* scratch,
                         AcClustering* clustering, cudaStream_t stream) {
    ensure_constants();
    std::size_t wave{0};
    if (!one_wave_blocks(&cluster_contexts_kernel, CLUSTER_THREADS, 0, wave)) {
        return false;
    }
    ClusterScratch s{carve_cluster_scratch(scratch)};
    if (cudaMemsetAsync(s.refill_keys, 0, CLUSTER_ZEROED_BYTES, stream) != cudaSuccess) {
        return false;
    }
    context_stats_kernel<<<static_cast<unsigned int>((NUM_CONTEXTS + STATS_CONTEXTS_PER_BLOCK - 1) /
                                                     STATS_CONTEXTS_PER_BLOCK),
                           STATS_THREADS, 0, stream>>>(context_histograms, s);
    void* args[]{&context_histograms, &s, &clustering};
    return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(&cluster_contexts_kernel),
                                       dim3{static_cast<unsigned int>(wave)}, dim3{CLUSTER_THREADS},
                                       args, 0, stream) == cudaSuccess &&
           cudaGetLastError() == cudaSuccess;
}

std::size_t dc_num_groups(std::size_t width, std::size_t height) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xdg{(bw + DC_GROUP_BLOCKS - 1) / DC_GROUP_BLOCKS};
    const std::size_t ydg{(bh + DC_GROUP_BLOCKS - 1) / DC_GROUP_BLOCKS};
    return xdg * ydg;
}

// The chunk bit counts, then the chunk slots.
std::size_t dc_encode_scratch_bytes(std::size_t width, std::size_t height) {
    return static_cast<std::size_t>(dc_chunk_layout(width, height).num_slots) *
           (1 + DC_CHUNK_WORDS) * sizeof(std::uint32_t);
}

std::size_t dc_group_stats_scratch_bytes(std::size_t width, std::size_t height) {
    return dc_num_groups(width, height) * DC_GROUP_BLOCKS * sizeof(std::uint32_t);
}

bool dc_group_stats(const std::int32_t* dc, const std::int32_t* quant_field, const std::int8_t* acs,
                    const std::int8_t* ytox_map, const std::int8_t* ytob_map, std::size_t width,
                    std::size_t height, std::uint8_t* scratch, std::uint32_t* histograms,
                    std::size_t* first_block_pos, std::size_t* first_block_counts,
                    cudaStream_t stream) {
    ensure_constants();
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xdg{(bw + DC_GROUP_BLOCKS - 1) / DC_GROUP_BLOCKS};
    const std::size_t cmw{(bw + COLOR_TILE_BLOCKS - 1) / COLOR_TILE_BLOCKS};
    const std::size_t num_groups{dc_num_groups(width, height)};
    auto* const row_counts{reinterpret_cast<std::uint32_t*>(scratch)};
    if (cudaMemsetAsync(histograms, 0, 2 * num_groups * AC_HISTOGRAM_SIZE * sizeof(std::uint32_t),
                        stream) != cudaSuccess) {
        return false;
    }
    const dim3 stats_grid{static_cast<unsigned int>((bh + GROUP_STATS_ROWS - 1) / GROUP_STATS_ROWS),
                          static_cast<unsigned int>(xdg)};
    dc_group_stats_kernel<<<stats_grid, GROUP_STATS_THREADS, 0, stream>>>(
        dc, quant_field, acs, ytox_map, ytob_map, bw, bh, cmw, xdg, num_groups, histograms,
        row_counts);
    const dim3 row_grid{static_cast<unsigned int>(bh), static_cast<unsigned int>(xdg)};
    first_block_scatter_kernel<<<row_grid, FIRST_BLOCK_THREADS, 0, stream>>>(
        acs, bw, bh, xdg, row_counts, first_block_pos, first_block_counts);
    return cudaGetLastError() == cudaSuccess;
}

bool dc_encode_groups(const std::int32_t* dc, std::size_t width, std::size_t height,
                      const std::int32_t* quant_field, const std::int8_t* acs,
                      const std::int8_t* ytox_map, const std::int8_t* ytob_map,
                      const std::size_t* first_block_pos, const std::size_t* first_block_counts,
                      const std::uint8_t* dc_depth, const std::uint16_t* dc_bits,
                      const std::uint8_t* acmeta_depth, const std::uint16_t* acmeta_bits,
                      const std::uint8_t* blob_pre, const std::uint32_t* blob_pre_off,
                      const std::uint32_t* blob_pre_bits, const std::uint8_t* blob_mid,
                      const std::uint32_t* blob_mid_off, const std::uint32_t* blob_mid_bits,
                      std::uint8_t* scratch, std::uint8_t* out, std::size_t out_capacity,
                      std::uint32_t* group_sizes, std::uint32_t* group_offsets,
                      cudaStream_t stream) {
    ensure_constants();
    const DcChunkLayout l{dc_chunk_layout(width, height)};
    const DcSectionInputs in{.dc = dc,
                             .quant_field = quant_field,
                             .acs = acs,
                             .ytox_map = ytox_map,
                             .ytob_map = ytob_map,
                             .fb_pos = first_block_pos,
                             .fb_count = first_block_counts,
                             .dc_depth = dc_depth,
                             .dc_bits = dc_bits,
                             .acmeta_depth = acmeta_depth,
                             .acmeta_bits = acmeta_bits,
                             .blob_pre = blob_pre,
                             .blob_pre_off = blob_pre_off,
                             .blob_pre_bits = blob_pre_bits,
                             .blob_mid = blob_mid,
                             .blob_mid_off = blob_mid_off,
                             .blob_mid_bits = blob_mid_bits};
    auto* const chunk_bits{reinterpret_cast<std::uint32_t*>(scratch)};
    unsigned int* const chunk_words{chunk_bits + l.num_slots};
    dc_tokenize_kernel<<<l.num_slots, DC_TOKENIZE_THREADS, 0, stream>>>(l, in, chunk_bits,
                                                                        chunk_words);
    const std::uint32_t place_blocks{std::min(DC_PLACE_BLOCKS, l.num_slots)};
    const std::uint32_t per_block{(l.num_slots + place_blocks - 1) / place_blocks};
    const std::size_t place_shared{l.xdg * l.ydg * sizeof(unsigned long long) +
                                   per_block *
                                       (sizeof(unsigned long long) + 2 * sizeof(std::uint32_t))};
    dc_place_kernel<<<place_blocks, DC_PLACE_THREADS, place_shared, stream>>>(
        l, first_block_counts, chunk_bits, chunk_words, reinterpret_cast<unsigned int*>(out),
        out_capacity, group_sizes, group_offsets);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cujpegxl
