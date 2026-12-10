// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "cuda_common.cuh"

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

}  // namespace

void CudaFree::operator()(void* device) const {
    cudaFree(device);
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string{what} + " failed: " + cudaGetErrorString(error));
    }
}

void lookup_planar(const std::uint8_t* rgb, const float* table, std::size_t pixels, float* planes) {
    lookup_planar_kernel<<<blocks(3 * pixels), THREADS>>>(rgb, table, pixels, planes);
    check(cudaGetLastError(), "lookup_planar");
}

}  // namespace cujpegxl::tools
