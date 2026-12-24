// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/sha256.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <openssl/sha2.h>

namespace cujpegxl::tools {
namespace {

// Less than the kernel's usual read-ahead of 128 KiB, so that the next chunk is
// read from disk while this one is hashed.
constexpr std::size_t CHUNK_BYTES{64 * 1024};

}  // namespace

std::string sha256_hex(std::istream& input) {
    SHA256_CTX context;
    SHA256_Init(&context);
    std::vector<char> buffer(CHUNK_BYTES);
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        SHA256_Update(&context, buffer.data(), static_cast<std::size_t>(input.gcount()));
    }
    if (input.bad()) {
        throw std::runtime_error("sha256: read failed");
    }
    std::array<std::uint8_t, SHA256_DIGEST_LENGTH> digest{};
    SHA256_Final(digest.data(), &context);

    std::string hex(2 * digest.size(), '\0');
    for (std::size_t i{0}; i < digest.size(); ++i) {
        std::snprintf(&hex[2 * i], 3, "%02x", digest[i]);
    }
    return hex;
}

}  // namespace cujpegxl::tools
