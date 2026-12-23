// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "gpu_ycbcr.h"

#include "cuda_common.cuh"

namespace cujpegxl::tools {
namespace {

// The two samples around a pixel along one axis and the weight of the second.
struct LinearTaps {
    std::uint32_t first;
    std::uint32_t second;
    double weight;
};

__device__ LinearTaps linear_taps(std::uint32_t pixel, double offset, std::uint32_t samples) {
    const double coordinate{0.5 * pixel + (offset - 0.5)};
    const double floored{floor(coordinate)};
    const std::int32_t first{static_cast<std::int32_t>(floored)};
    const std::int32_t last{static_cast<std::int32_t>(samples) - 1};
    return {static_cast<std::uint32_t>(min(max(first, 0), last)),
            static_cast<std::uint32_t>(min(first + 1, last)), coordinate - floored};
}

__device__ double upsampled(const std::uint8_t* plane, std::uint32_t width, const LinearTaps& x,
                            const LinearTaps& y) {
    const auto row{[&](std::uint32_t index) {
        const std::uint8_t* const samples{plane + static_cast<std::size_t>(index) * width};
        return (1.0 - x.weight) * samples[x.first] + x.weight * samples[x.second];
    }};
    return (1.0 - y.weight) * row(y.first) + y.weight * row(y.second);
}

// Computes in double precision: no 8-bit input then comes close enough to a
// rounding tie for the order of the operations to change the result.
__global__ void convert(Ycbcr420 planes, ImageSize size, RgbConversion conversion,
                        std::uint8_t* rgb) {
    const std::size_t index{thread_index()};
    if (index >= size.pixels()) {
        return;
    }
    const ImageSize chroma{halved(size)};
    const LinearTaps x{linear_taps(static_cast<std::uint32_t>(index % size.width),
                                   conversion.chroma_x, chroma.width)};
    const LinearTaps y{linear_taps(static_cast<std::uint32_t>(index / size.width),
                                   conversion.chroma_y, chroma.height)};
    const double luma{planes.luma[index] - conversion.offset[0]};
    const double cb{upsampled(planes.cb, chroma.width, x, y) - conversion.offset[1]};
    const double cr{upsampled(planes.cr, chroma.width, x, y) - conversion.offset[2]};
    for (std::uint32_t channel{0}; channel < 3; ++channel) {
        const double* const row{conversion.matrix + 3 * channel};
        const double value{rint(row[0] * luma + row[1] * cb + row[2] * cr)};
        rgb[3 * index + channel] = static_cast<std::uint8_t>(fmin(fmax(value, 0.0), 255.0));
    }
}

}  // namespace

void ycbcr420_to_rgb(const Ycbcr420& planes, ImageSize size, const RgbConversion& conversion,
                     int device, std::uint8_t* rgb) {
    check(cudaSetDevice(device), "cudaSetDevice");
    const DevicePtr<std::uint8_t> luma{uploaded(planes.luma, size.pixels())};
    const DevicePtr<std::uint8_t> cb{uploaded(planes.cb, halved(size).pixels())};
    const DevicePtr<std::uint8_t> cr{uploaded(planes.cr, halved(size).pixels())};
    const DevicePtr<std::uint8_t> device_rgb{allocate<std::uint8_t>(3 * size.pixels())};
    convert<<<blocks(size.pixels()), THREADS>>>({luma.get(), cb.get(), cr.get()}, size, conversion,
                                                device_rgb.get());
    check(cudaGetLastError(), "convert");
    check(cudaMemcpy(rgb, device_rgb.get(), 3 * size.pixels(), cudaMemcpyDeviceToHost),
          "cudaMemcpy");
}

}  // namespace cujpegxl::tools
