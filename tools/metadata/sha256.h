// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <istream>
#include <string>

namespace cujpegxl::tools {

// Lowercase hex SHA-256 (FIPS 180-4) of the rest of `input`; throws
// std::runtime_error if reading fails.
std::string sha256_hex(std::istream& input);

}  // namespace cujpegxl::tools
