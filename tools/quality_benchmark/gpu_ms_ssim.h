// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_MS_SSIM_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_MS_SSIM_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "gpu_types.h"

namespace cujpegxl::tools {

// MS-SSIM of Wang et al. [2003] on the unrounded BT.709 luma of interleaved
// 8-bit RGB images in device memory (width * height * 3 bytes), against one
// reference held on the current device. As in the authors' implementation, the
// Gaussian window stays inside the image, each scale averages 2x2 pixels of
// the previous one with the last row and column of odd sizes repeated, and the
// luminance term enters at the coarsest scale only. Negative scale averages
// count as zero. Errors throw std::runtime_error.
class GpuMsSsim {
public:
    // The 11x11 window must fit in the coarsest scale, a sixteenth of the image.
    static constexpr std::uint32_t MIN_SIDE{161};

    GpuMsSsim(const std::uint8_t* reference, ImageSize size);

    // Empty if a side is below MIN_SIDE.
    std::optional<double> score(const std::uint8_t* distorted);

private:
    // Fills the luma of every scale.
    void luma_pyramid(const std::uint8_t* rgb, const std::vector<DevicePtr<float>>& pyramid) const;

    // Empty when the image is too small to score.
    std::vector<ImageSize> scales_;
    std::vector<DevicePtr<float>> reference_;
    std::vector<DevicePtr<float>> distorted_;
    DevicePtr<double> partial_sums_;
};

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_MS_SSIM_H_
