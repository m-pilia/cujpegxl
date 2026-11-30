// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_FRONTEND_SOURCE_CUH_
#define CUJPEGXL_SRC_FRONTEND_SOURCE_CUH_

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "frontend_source.h"
#include "xyb_impl.cuh"

namespace cujpegxl {

// The normalization of an 8-bit sample of the directly read formats.
constexpr float BYTE_SCALE{1.0f / 255.0f};

// The centre of pixel g in chroma texels, g / 2 + offset in one rounding.
__host__ __device__ inline float chroma_coordinate(float g, float offset) {
    return fmaf(g, 0.5f, offset);
}

constexpr float CENTRED_CHROMA_OFFSET{0.25f};
// Chroma co-sited with the even pixels.
constexpr float LEFT_CHROMA_OFFSET{0.5f};

// The luma texture's clamp addressing selects the edge pixel. The chroma
// coordinates of the pixels before the image filter the same clamped texels as
// the first pixel's, while those past it are clamped to the last pixel's (for
// odd dimensions they would filter differently).
template <ChromaOrder Order>
__device__ inline float3 Nv12Source<Order>::xyb(float gx, float gy) const {
    // Point sampling at an integral coordinate reads that texel.
    const float luma_sample{tex2D<float>(luma_, gx, gy)};
    const float2 c{
        tex2D<float2>(chroma_, fminf(chroma_coordinate(gx, chroma_x_offset_), chroma_x_max_),
                      fminf(chroma_coordinate(gy, CENTRED_CHROMA_OFFSET), chroma_y_max_))};
    const float cb{Order == ChromaOrder::CB_CR ? c.x : c.y};
    const float cr{Order == ChromaOrder::CB_CR ? c.y : c.x};
    return linear_rgb_to_xyb(srgb_to_linear(ycbcr_to_srgb(luma_sample, cb, cr, coefficients_)));
}

__device__ inline std::uint32_t byte_at(std::uint32_t word, std::uint32_t shift) {
    return (word >> shift) & 0xffu;
}

// The chroma is co-sited with the even pixels: an odd pixel takes the mean of
// its pair's chroma and the next pair's, or of its own pair's at the right
// edge.
__device__ inline float3 PackedYuv422Source::xyb(std::int32_t gx, std::int32_t gy) const {
    const std::int32_t x{min(max(gx, 0), x_max_)};
    const std::int32_t y{min(max(gy, 0), y_max_)};
    const auto* row{
        reinterpret_cast<const std::uint32_t*>(data_ + static_cast<std::size_t>(y) * pitch_)};
    const std::int32_t pair{x / 2};
    const bool odd{x % 2 != 0};
    const std::uint32_t own{__ldg(row + pair)};
    const std::uint32_t next{__ldg(row + min(pair + (odd ? 1 : 0), x_max_ / 2))};
    const float luma_sample{static_cast<float>(byte_at(own, odd ? y1_shift_ : y0_shift_)) *
                            BYTE_SCALE};
    constexpr float MEAN_SCALE{0.5f * BYTE_SCALE};
    const float cb{static_cast<float>(byte_at(own, cb_shift_) + byte_at(next, cb_shift_)) *
                   MEAN_SCALE};
    const float cr{static_cast<float>(byte_at(own, cr_shift_) + byte_at(next, cr_shift_)) *
                   MEAN_SCALE};
    return linear_rgb_to_xyb(srgb_to_linear(ycbcr_to_srgb(luma_sample, cb, cr, coefficients_)));
}

__device__ inline float3 PackedRgb8Source::xyb(std::int32_t gx, std::int32_t gy) const {
    const std::int32_t x{min(max(gx, 0), x_max_)};
    const std::int32_t y{min(max(gy, 0), y_max_)};
    const std::uint8_t* pixel{data_ + static_cast<std::size_t>(y) * pitch_ +
                              static_cast<std::size_t>(x * pixel_bytes_)};
    const float3 srgb{static_cast<float>(__ldg(pixel + r_offset_)) * BYTE_SCALE,
                      static_cast<float>(__ldg(pixel + g_offset_)) * BYTE_SCALE,
                      static_cast<float>(__ldg(pixel + b_offset_)) * BYTE_SCALE};
    return linear_rgb_to_xyb(srgb_to_linear(srgb));
}

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_FRONTEND_SOURCE_CUH_
