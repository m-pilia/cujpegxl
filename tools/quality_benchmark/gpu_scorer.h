// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "gpu_types.h"

namespace cujpegxl::tools {

struct Scores {
    double psnr;
    // Of the unrounded BT.709 luma.
    double psnr_y;
    // In [0, 1]; empty if a side is below GpuMsSsim::MIN_SIDE, where MS-SSIM is
    // undefined.
    std::optional<double> ms_ssim;
    double ssimulacra2;
    double butteraugli;
};

// Scores interleaved 8-bit sRGB images (width * height * 3 bytes in host
// memory) against one reference of the same size, in order.
// SSIMULACRA2 reproduces libjxl 0.13.0's tools/ssimulacra2 as computed on an
// AVX2 host, up to the summation order of its error averages; butteraugli is
// GpuButteraugli; MS-SSIM is GpuMsSsim; the PSNRs are exact. Errors throw std::runtime_error.
std::vector<Scores> score_images(const std::uint8_t* reference,
                                 const std::vector<const std::uint8_t*>& distorted, ImageSize size,
                                 int device);

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_
