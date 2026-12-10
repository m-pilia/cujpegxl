// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_SCORER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ssimulacra2_tables.h"

namespace cujpegxl::tools {

struct Scores {
    double psnr;
    double ssimulacra2;
};

struct CudaFree {
    void operator()(void* device) const;
};

template <typename T>
using DevicePtr = std::unique_ptr<T[], CudaFree>;

// Scores interleaved 8-bit sRGB images (width * height * 3 bytes in host
// memory) against one reference held on the GPU.
// SSIMULACRA2 reproduces libjxl 0.11.2's tools/ssimulacra2 as computed on an
// AVX2 host, up to the summation order of its error averages; PSNR is exact.
// Errors throw std::runtime_error.
class GpuScorer {
public:
    GpuScorer(const std::uint8_t* reference, std::uint32_t width, std::uint32_t height, int device);

    Scores score(const std::uint8_t* distorted);

private:
    struct Size {
        std::uint32_t width;
        std::uint32_t height;

        std::size_t pixels() const { return static_cast<std::size_t>(width) * height; }
    };

    // Each buffer holds the three planes of one scale.
    struct ReferenceScale {
        DevicePtr<float> xyb;
        DevicePtr<float> mu;
        DevicePtr<float> sigma_sq;
    };

    // Uploads `rgb` and converts it to linear sRGB in linear_[0].
    void load_linear(const std::uint8_t* rgb, std::uint8_t* device_rgb);
    // Fills `xyb` with scale `scale`, downsampling linear_ from the previous
    // scale first.
    void positive_xyb(std::size_t scale, float* xyb);
    template <typename Source>
    void blur(const Source& source, Size size, float* out);

    int device_;
    Size size_;
    std::vector<Size> scales_;
    RecursiveGaussian gaussian_;
    DevicePtr<float> srgb_to_linear_;
    DevicePtr<std::uint8_t> reference_rgb_;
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
