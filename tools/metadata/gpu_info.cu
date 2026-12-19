// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/gpu_info.h"

#include <stdexcept>

#include <cuda_runtime.h>

namespace cujpegxl::tools {
namespace {

void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string{what} + " failed: " + cudaGetErrorString(error));
    }
}

}  // namespace

GpuInfo query_gpu_info(std::int32_t device) {
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    int driver_version{0};
    check_cuda(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
    int runtime_version{0};
    check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    return GpuInfo{
        .name = properties.name,
        .compute_capability_major = properties.major,
        .compute_capability_minor = properties.minor,
        .driver_cuda_version = driver_version,
        .runtime_cuda_version = runtime_version,
    };
}

}  // namespace cujpegxl::tools
