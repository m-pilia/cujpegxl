// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_FRONTEND_SOURCE_H_
#define CUJPEGXL_SRC_FRONTEND_SOURCE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

#include <cuda_runtime.h>

#include "input_format.h"

namespace cujpegxl {

// The front end's image sources: xyb(gx, gy), defined for device code in
// frontend_source.cuh, returns the XYB opsin values of pixel (gx, gy) as (X, Y,
// B), for pixel coordinates in the image or within a few pixels around it; the
// pixels outside the image take the nearest edge pixel's samples. Coordinate
// is the type of the pixel coordinates.

// Textures over a semi-planar 4:2:0 image (see InputImage): the luma plane,
// point-sampled as the correctly rounded v / 255, and the chroma plane,
// linearly filtered. The planes must be 512-byte aligned and their pitches
// 32-byte aligned. Destruction first waits, blocking, for `stream`, where the
// front end reads the textures.
class Nv12Textures {
public:
    Nv12Textures(const InputImage& image, cudaStream_t stream);
    Nv12Textures(const Nv12Textures&) = delete;
    Nv12Textures& operator=(const Nv12Textures&) = delete;
    ~Nv12Textures();

    bool valid() const { return valid_; }
    cudaTextureObject_t luma() const { return luma_; }
    cudaTextureObject_t chroma() const { return chroma_; }

private:
    cudaTextureObject_t luma_{};
    cudaTextureObject_t chroma_{};
    cudaStream_t stream_{nullptr};
    cudaEvent_t released_{nullptr};
    bool valid_{false};
};

// The order of the two samples of a chroma texel.
enum class ChromaOrder : std::uint8_t { CB_CR, CR_CB };

// NV12 (CB_CR) and NV21 (CR_CB), sampled through Nv12Textures of the image.
template <ChromaOrder Order>
class Nv12Source {
public:
    using Coordinate = float;

    // The image's format must have the chroma order Order.
    Nv12Source(const Nv12Textures& textures, const InputImage& image);

    __device__ float3 xyb(float gx, float gy) const;

private:
    cudaTextureObject_t luma_;
    cudaTextureObject_t chroma_;
    YcbcrCoefficients coefficients_;
    float chroma_x_offset_;
    float chroma_x_max_;
    float chroma_y_max_;
};

// UYVY and YUYV, read directly.
class PackedYuv422Source {
public:
    using Coordinate = std::int32_t;

    explicit PackedYuv422Source(const InputImage& image);

    __device__ float3 xyb(std::int32_t gx, std::int32_t gy) const;

private:
    const std::uint8_t* data_;
    std::size_t pitch_;
    YcbcrCoefficients coefficients_;
    std::int32_t x_max_;
    std::int32_t y_max_;
    // The bit offsets of the samples in a little-endian pixel pair word.
    std::uint32_t y0_shift_;
    std::uint32_t cb_shift_;
    std::uint32_t y1_shift_;
    std::uint32_t cr_shift_;
};

// RGB8, BGR8, RGBA8 and BGRA8, read directly.
class PackedRgb8Source {
public:
    using Coordinate = std::int32_t;

    explicit PackedRgb8Source(const InputImage& image);

    __device__ float3 xyb(std::int32_t gx, std::int32_t gy) const;

private:
    const std::uint8_t* data_;
    std::size_t pitch_;
    std::int32_t x_max_;
    std::int32_t y_max_;
    std::int32_t pixel_bytes_;
    std::int32_t r_offset_;
    std::int32_t g_offset_;
    std::int32_t b_offset_;
};

using FrontendSource = std::variant<Nv12Source<ChromaOrder::CB_CR>, Nv12Source<ChromaOrder::CR_CB>,
                                    PackedYuv422Source, PackedRgb8Source>;

// The front end's source of `image`, which must stay unchanged while the front
// end reads it. Only the semi-planar formats are read through textures, with
// the alignments of Nv12Textures; the UYVY and YUYV plane address and pitch
// must be 4-byte aligned (see PlaneGeometry). Destruction first waits,
// blocking, for `stream`, where the front end reads the textures.
class FrontendInput {
public:
    FrontendInput(const InputImage& image, cudaStream_t stream);

    bool valid() const;
    // Requires valid().
    FrontendSource source() const;

private:
    InputImage image_;
    std::optional<Nv12Textures> textures_;
};

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_FRONTEND_SOURCE_H_
