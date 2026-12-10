// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu_butteraugli.h"
#include "gpu_types.h"
#include "ssimulacra2_tables.h"

namespace cujpegxl::tools {

struct Scores {
    double psnr;
    double ssimulacra2;
    double butteraugli;
};

// Scores interleaved 8-bit sRGB images (width * height * 3 bytes in host
// memory) against one reference held on the GPU.
// SSIMULACRA2 reproduces libjxl 0.11.2's tools/ssimulacra2 as computed on an
// AVX2 host, up to the summation order of its error averages; butteraugli is
// GpuButteraugli; PSNR is exact. Errors throw std::runtime_error.
class GpuScorer {
public:
    GpuScorer(const std::uint8_t* reference, std::uint32_t width, std::uint32_t height, int device);

    Scores score(const std::uint8_t* distorted);

private:
    // Each buffer holds the three planes of one scale.
    struct ReferenceScale {
        DevicePtr<float> xyb;
        DevicePtr<float> mu;
        DevicePtr<float> sigma_sq;
    };

    // Converts the device image `rgb` to linear sRGB in linear_[0].
    void load_linear(const std::uint8_t* rgb);
    // Fills `xyb` with scale `scale`, downsampling linear_ from the previous
    // scale first.
    void positive_xyb(std::size_t scale, float* xyb);
    template <typename Source>
    void blur(const Source& source, ImageSize size, float* out);

    int device_;
    ImageSize size_;
    std::vector<ImageSize> scales_;
    RecursiveGaussian gaussian_;
    DevicePtr<float> srgb_to_linear_;
    DevicePtr<std::uint8_t> reference_rgb_;
    GpuButteraugli butteraugli_;
    std::vector<ReferenceScale> reference_;
    DevicePtr<std::uint8_t> distorted_rgb_;
    // Ping-pong buffers for consecutive scales of the linear image.
    std::array<DevicePtr<float>, 2> linear_;
    DevicePtr<float> xyb_;
    DevicePtr<float> mu_;
    DevicePtr<float> sigma_sq_;
    DevicePtr<float> sigma_cross_;
    DevicePtr<float> row_blurred_;
    DevicePtr<double> partial_sums_;
    DevicePtr<unsigned long long> squared_error_;
};

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_
