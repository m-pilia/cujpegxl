// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "cuda_common.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cujpegxl::tools {
namespace {

__global__ void __launch_bounds__(THREADS)
    lookup_planar_kernel(const std::uint8_t* __restrict__ rgb, const float* __restrict__ table,
                         std::size_t pixels, float* __restrict__ planes) {
    static_assert(THREADS == 256, "one table entry per thread");
    __shared__ float shared_table[256];
    shared_table[threadIdx.x] = table[threadIdx.x];
    __syncthreads();
    const std::size_t i{thread_index()};
    if (i < 3 * pixels) {
        planes[(i % 3) * pixels + i / 3] = shared_table[rgb[i]];
    }
}

__global__ void downsample_kernel(const float* __restrict__ in, ImageSize in_size,
                                  std::size_t planes, float* __restrict__ out, ImageSize out_size) {
    const std::size_t i{thread_index()};
    if (i >= planes * out_size.pixels()) {
        return;
    }
    const float* plane{in + i / out_size.pixels() * in_size.pixels()};
    const std::uint32_t oy{static_cast<std::uint32_t>(i % out_size.pixels() / out_size.width)};
    const std::uint32_t ox{static_cast<std::uint32_t>(i % out_size.pixels() % out_size.width)};
    float sum{0.0f};
    for (std::uint32_t iy{0}; iy < 2; ++iy) {
        for (std::uint32_t ix{0}; ix < 2; ++ix) {
            const std::uint32_t x{std::min(ox * 2 + ix, in_size.width - 1)};
            const std::uint32_t y{std::min(oy * 2 + iy, in_size.height - 1)};
            sum += plane[static_cast<std::size_t>(y) * in_size.width + x];
        }
    }
    out[i] = sum * 0.25f;
}

}  // namespace

void CudaFree::operator()(void* device) const {
    cudaFree(device);
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string{what} + " failed: " + cudaGetErrorString(error));
    }
}

void downsample(const float* in, ImageSize size, std::size_t planes, float* out) {
    const ImageSize out_size{halved(size)};
    downsample_kernel<<<blocks(planes * out_size.pixels()), THREADS>>>(in, size, planes, out,
                                                                       out_size);
    check(cudaGetLastError(), "downsample");
}

void lookup_planar(const std::uint8_t* rgb, const float* table, std::size_t pixels, float* planes) {
    lookup_planar_kernel<<<blocks(3 * pixels), THREADS>>>(rgb, table, pixels, planes);
    check(cudaGetLastError(), "lookup_planar");
}

}  // namespace cujpegxl::tools
