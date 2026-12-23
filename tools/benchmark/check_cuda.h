// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace cujpegxl::tools {

inline void check_cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("cuda ") + what +
                                 " failed: " + cudaGetErrorString(error));
    }
}

}  // namespace cujpegxl::tools
