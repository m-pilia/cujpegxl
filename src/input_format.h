// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_INPUT_FORMAT_H_
#define CUJPEGXL_SRC_INPUT_FORMAT_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace cujpegxl {

// 8-bit sRGB image formats; the names give the byte order in memory. The fourth
// byte of RGBA8 and BGRA8 is ignored.
enum class InputFormat : std::uint8_t { NV12, NV21, UYVY, YUYV, RGB8, BGR8, RGBA8, BGRA8 };

enum class YcbcrMatrix : std::uint8_t { BT709, BT601 };
enum class YcbcrRange : std::uint8_t { FULL, LIMITED };
// The horizontal chroma siting of the 4:2:0 formats, whose chroma is centred
// vertically: centred between two pixels or co-sited with the left one.
enum class ChromaSiting : std::uint8_t { CENTER, LEFT };

// A device-resident image. The planes a format does not use are ignored, and so
// are the matrix and range for the RGB formats and the siting for all but NV12
// and NV21; UYVY and YUYV chroma is co-sited.
struct InputImage {
    InputFormat format{InputFormat::NV12};
    std::size_t width{0};
    std::size_t height{0};
    std::array<const std::uint8_t*, 2> planes{};
    std::array<std::size_t, 2> pitches{};
    YcbcrMatrix matrix{YcbcrMatrix::BT709};
    YcbcrRange range{YcbcrRange::FULL};
    ChromaSiting siting{ChromaSiting::CENTER};
};

enum class InputLayout : std::uint8_t {
    // A luma plane and a plane of interleaved chroma pairs, one per 2x2 pixels.
    SEMI_PLANAR_420,
    // One plane of 4-byte pixel pairs, each with one chroma pair.
    PACKED_422,
    // One plane of 3- or 4-byte pixels.
    PACKED_RGB,
};

// A row of a plane of a width-pixel image holds ceil(width / group_pixels)
// groups of group_bytes bytes, and the plane of a height-pixel image holds
// ceil(height / row_pixels) rows. The plane's address and pitch are multiples
// of `alignment`.
struct PlaneGeometry {
    std::uint8_t group_pixels;
    std::uint8_t group_bytes;
    std::uint8_t row_pixels;
    std::uint8_t alignment;
};

struct FormatInfo {
    InputLayout layout;
    std::size_t plane_count;
    std::array<PlaneGeometry, 2> planes;
    // The byte offsets of the samples in a group: Cb and Cr in a chroma pair
    // (SEMI_PLANAR_420), Y0, Cb, Y1 and Cr in a pixel pair (PACKED_422), R, G
    // and B in a pixel (PACKED_RGB).
    std::array<std::uint8_t, 4> offsets;
};

inline constexpr PlaneGeometry LUMA_PLANE{1, 1, 1, 1};
inline constexpr PlaneGeometry CHROMA_420_PLANE{2, 2, 2, 1};
// Read as 32-bit words.
inline constexpr PlaneGeometry PAIRS_422_PLANE{2, 4, 1, 4};
inline constexpr PlaneGeometry RGB_PLANE{1, 3, 1, 1};
inline constexpr PlaneGeometry RGBA_PLANE{1, 4, 1, 1};

// Indexed by InputFormat.
inline constexpr std::array<FormatInfo, 8> FORMAT_INFO{{
    {InputLayout::SEMI_PLANAR_420, 2, {LUMA_PLANE, CHROMA_420_PLANE}, {0, 1}},
    {InputLayout::SEMI_PLANAR_420, 2, {LUMA_PLANE, CHROMA_420_PLANE}, {1, 0}},
    {InputLayout::PACKED_422, 1, {PAIRS_422_PLANE}, {1, 0, 3, 2}},
    {InputLayout::PACKED_422, 1, {PAIRS_422_PLANE}, {0, 1, 2, 3}},
    {InputLayout::PACKED_RGB, 1, {RGB_PLANE}, {0, 1, 2}},
    {InputLayout::PACKED_RGB, 1, {RGB_PLANE}, {2, 1, 0}},
    {InputLayout::PACKED_RGB, 1, {RGBA_PLANE}, {0, 1, 2}},
    {InputLayout::PACKED_RGB, 1, {RGBA_PLANE}, {2, 1, 0}},
}};

constexpr const FormatInfo& format_info(InputFormat format) {
    return FORMAT_INFO[static_cast<std::size_t>(format)];
}

constexpr std::size_t row_bytes(const PlaneGeometry& plane, std::size_t width) {
    return (width + plane.group_pixels - 1) / plane.group_pixels * plane.group_bytes;
}

constexpr std::size_t plane_rows(const PlaneGeometry& plane, std::size_t height) {
    return (height + plane.row_pixels - 1) / plane.row_pixels;
}

// R'G'B' = (luma + cr_to_r * cr, luma - cb_to_g * cb - cr_to_g * cr,
// luma + cb_to_b * cb), clamped to [0, 1], of the normalized samples, with
// luma = luma_sample * luma_scale + luma_bias and the chroma samples less
// 128 / 255.
struct YcbcrCoefficients {
    float luma_scale;
    float luma_bias;
    float cr_to_r;
    float cb_to_g;
    float cr_to_g;
    float cb_to_b;
};

constexpr YcbcrCoefficients ycbcr_coefficients(YcbcrMatrix matrix, YcbcrRange range) {
    const double kr{matrix == YcbcrMatrix::BT709 ? 0.2126 : 0.299};
    const double kb{matrix == YcbcrMatrix::BT709 ? 0.0722 : 0.114};
    const double kg{1.0 - kr - kb};
    // Limited range maps 16..235 to the luma range and 16..240 to the chroma
    // range.
    const bool limited{range == YcbcrRange::LIMITED};
    const double chroma_scale{limited ? 255.0 / 224.0 : 1.0};
    return {
        .luma_scale = static_cast<float>(limited ? 255.0 / 219.0 : 1.0),
        .luma_bias = static_cast<float>(limited ? -16.0 / 219.0 : 0.0),
        .cr_to_r = static_cast<float>(2.0 * (1.0 - kr) * chroma_scale),
        .cb_to_g = static_cast<float>(2.0 * kb * (1.0 - kb) / kg * chroma_scale),
        .cr_to_g = static_cast<float>(2.0 * kr * (1.0 - kr) / kg * chroma_scale),
        .cb_to_b = static_cast<float>(2.0 * (1.0 - kb) * chroma_scale),
    };
}

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_INPUT_FORMAT_H_
