// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "xyb.h"

#include <cstddef>
#include <variant>

#include <cuda_runtime.h>

#include "frontend_source.cuh"
#include "frontend_source.h"

namespace cujpegxl {
namespace {

template <typename Source>
__global__ void image_to_xyb_kernel(Source source, std::size_t width, std::size_t height,
                                    float* __restrict__ xyb) {
    using Coordinate = typename Source::Coordinate;
    const std::size_t x{blockIdx.x * blockDim.x + threadIdx.x};
    const std::size_t y{blockIdx.y * blockDim.y + threadIdx.y};
    if (x >= width || y >= height) {
        return;
    }
    const float3 v{source.xyb(static_cast<Coordinate>(x), static_cast<Coordinate>(y))};
    const std::size_t plane{width * height};
    const std::size_t idx{y * width + x};
    xyb[idx] = v.x;
    xyb[plane + idx] = v.y;
    xyb[2 * plane + idx] = v.z;
}

}  // namespace

bool image_to_xyb(const InputImage& image, float* xyb) {
    const FrontendInput input{image, nullptr};
    if (!input.valid()) {
        return false;
    }
    const dim3 block{16, 16};
    const dim3 grid{static_cast<unsigned int>((image.width + block.x - 1) / block.x),
                    static_cast<unsigned int>((image.height + block.y - 1) / block.y)};
    std::visit(
        [&](const auto& source) {
            image_to_xyb_kernel<<<grid, block>>>(source, image.width, image.height, xyb);
        },
        input.source());
    const cudaError_t launch{cudaGetLastError()};
    return launch == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}

}  // namespace cujpegxl
