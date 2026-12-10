// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_BUTTERAUGLI_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_BUTTERAUGLI_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu_types.h"

namespace cujpegxl::tools {

// Butteraugli distance of interleaved 8-bit sRGB images in device memory
// (width * height * 3 bytes) to one reference held on the current device. It
// reproduces libjxl 0.11.2's ButteraugliComparator, as computed on an AVX2
// host with intensity_target 255, of images linearized with the float sRGB
// EOTF (std::pow). Errors throw std::runtime_error.
class GpuButteraugli {
public:
    GpuButteraugli(const std::uint8_t* reference, std::uint32_t width, std::uint32_t height);

    double score(const std::uint8_t* distorted);

private:
    // Fills linear_ for every level.
    void linearize(const std::uint8_t* rgb);
    // Fills the PsychoImage planes of `psycho` from linear_[level].
    void psycho_image(std::size_t level, float* psycho);
    // Fills diffmap_[level] from psycho_ against the reference.
    void diffmap(std::size_t level);
    // Adds a Malta difference of one channel of the reference and psycho_ to
    // `ac`.
    void malta(std::size_t level, std::size_t plane, bool low_frequency, double weight,
               double norm1, float* ac);

    // Full resolution, then 2x subsampled when that is large enough. Empty
    // when the image is too small to score.
    std::vector<ImageSize> levels_;
    DevicePtr<float> linear_table_;
    std::array<DevicePtr<float>, 2> linear_;
    std::vector<DevicePtr<float>> reference_;
    DevicePtr<float> opsin_;
    DevicePtr<float> psycho_;
    DevicePtr<float> row_blurred_;
    DevicePtr<float> activity_;
    DevicePtr<float> blurred_activity_;
    DevicePtr<float> ac_;
    std::array<DevicePtr<float>, 2> diffmap_;
    DevicePtr<std::uint32_t> maximum_;
};

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_BUTTERAUGLI_H_
