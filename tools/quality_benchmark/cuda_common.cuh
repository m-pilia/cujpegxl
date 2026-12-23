// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_CUDA_COMMON_CUH_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_CUDA_COMMON_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "gpu_types.h"

namespace cujpegxl::tools {

constexpr std::uint32_t THREADS{256};
constexpr std::int32_t WARP{32};

// Throws std::runtime_error naming `what` unless `error` is cudaSuccess.
void check(cudaError_t error, const char* what);

template <typename T>
DevicePtr<T> allocate(std::size_t count) {
    void* device{nullptr};
    check(cudaMalloc(&device, count * sizeof(T)), "cudaMalloc");
    return DevicePtr<T>{static_cast<T*>(device)};
}

template <typename T>
DevicePtr<T> uploaded(const T* host, std::size_t count) {
    DevicePtr<T> device{allocate<T>(count)};
    check(cudaMemcpy(device.get(), host, count * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return device;
}

inline std::uint32_t blocks(std::size_t threads) {
    return static_cast<std::uint32_t>((threads + THREADS - 1) / THREADS);
}

__device__ inline std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Integer BT.709 luma of an interleaved 8-bit RGB pixel, times LUMA_SCALE.
constexpr std::int32_t LUMA_SCALE{10000};
__device__ inline std::int32_t scaled_luma(const std::uint8_t* rgb) {
    return 2126 * rgb[0] + 7152 * rgb[1] + 722 * rgb[2];
}

// Averages 2x2 pixels of each plane, repeating the last row and column of odd
// sizes, into planes of halved(size).
void downsample(const float* in, ImageSize size, std::size_t planes, float* out);

// Maps interleaved 8-bit RGB samples in device memory through a 256-entry
// device table into three planes.
void lookup_planar(const std::uint8_t* rgb, const float* table, std::size_t pixels, float* planes);

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_CUDA_COMMON_CUH_
