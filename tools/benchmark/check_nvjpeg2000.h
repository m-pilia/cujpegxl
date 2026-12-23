// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <stdexcept>
#include <string>

#include <nvjpeg2k.h>

namespace cujpegxl::tools {

inline void check_nvjpeg2000(nvjpeg2kStatus_t status, const char* what) {
    if (status != NVJPEG2K_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("nvjpeg2000 ") + what + " failed (status " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

}  // namespace cujpegxl::tools
