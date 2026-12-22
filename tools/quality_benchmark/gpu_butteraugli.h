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
// reproduces libjxl 0.13.0's ButteraugliComparator, as computed on an AVX2
// host with intensity_target 255, of images linearized with the float sRGB
// EOTF (std::pow). Errors throw std::runtime_error.
class GpuButteraugli {
public:
    GpuButteraugli(const std::uint8_t* reference, std::uint32_t width, std::uint32_t height);

    double score(const std::uint8_t* distorted);

private:
    // Fills working_ with the linear image for every level.
    void linearize(const std::uint8_t* rgb);
    // Fills the PsychoImage planes of `psycho` from the linear image in
    // working_[level], which is not needed afterwards.
    void psycho_image(std::size_t level, float* psycho);
    // Replaces the linear image in working_[level] with its diffmap against the
    // reference, in the first plane.
    void diffmap(std::size_t level);
    // Adds a Malta difference of one channel of the reference and psycho_ to
    // `ac`.
    void malta(std::size_t level, std::size_t psycho_plane, bool low_frequency, double weight,
               double norm1, float* ac);

    // Full resolution, then 2x subsampled when that is large enough. Empty
    // when the image is too small to score.
    std::vector<ImageSize> levels_;
    DevicePtr<float> linear_table_;
    // Three planes per level, holding in turn the linear image and the
    // intermediate differences and masking activity.
    std::array<DevicePtr<float>, 2> working_;
    std::vector<DevicePtr<float>> reference_;
    DevicePtr<float> psycho_;
    DevicePtr<float> row_blurred_;
    DevicePtr<std::uint32_t> maximum_;
};

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_BUTTERAUGLI_H_
