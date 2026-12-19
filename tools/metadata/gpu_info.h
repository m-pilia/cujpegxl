// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>

namespace cujpegxl::tools {

struct GpuInfo {
    std::string name;
    std::int32_t compute_capability_major;
    std::int32_t compute_capability_minor;
    // CUDA versions as encoded by the runtime API (1000 * major + 10 * minor).
    std::int32_t driver_cuda_version;
    std::int32_t runtime_cuda_version;
};

// Throws std::runtime_error if the CUDA runtime cannot describe `device`.
GpuInfo query_gpu_info(std::int32_t device);

}  // namespace cujpegxl::tools
