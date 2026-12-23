// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_YCBCR_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_YCBCR_H_

#include <cstdint>

#include "gpu_types.h"

namespace cujpegxl::tools {

// Tightly packed 8-bit 4:2:0 planes in host memory; the chroma planes have the
// size halved(luma size).
struct Ycbcr420 {
    const std::uint8_t* luma;
    const std::uint8_t* cb;
    const std::uint8_t* cr;
};

struct RgbConversion {
    // RGB = matrix * (Y'CbCr - offset), with the matrix in row-major order.
    double matrix[9];
    double offset[3];
    // Chroma texture coordinates of the first pixel's centre.
    double chroma_x;
    double chroma_y;
};

// Writes the interleaved 8-bit RGB of `planes`, with linearly upsampled chroma, to
// `rgb` in host memory. Errors throw std::runtime_error.
void ycbcr420_to_rgb(const Ycbcr420& planes, ImageSize size, const RgbConversion& conversion,
                     int device, std::uint8_t* rgb);

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_YCBCR_H_
