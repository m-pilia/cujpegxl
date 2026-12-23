// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>

namespace cujpegxl::tools {

struct Bitstream {
    const std::uint8_t* data;
    std::size_t size;
};

}  // namespace cujpegxl::tools
