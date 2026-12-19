// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/libjxl_version.h"

#include <cstdint>

#include <jxl/encode.h>

namespace cujpegxl::tools {

std::string libjxl_version() {
    // Encoded as 1000000 * major + 1000 * minor + patch.
    const std::uint32_t version{JxlEncoderVersion()};
    return std::to_string(version / 1000000) + "." + std::to_string(version / 1000 % 1000) + "." +
           std::to_string(version % 1000);
}

}  // namespace cujpegxl::tools
