// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/sha256.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace cujpegxl::tools {
namespace {

constexpr std::size_t BLOCK_BYTES{64};
// A multiple of BLOCK_BYTES, so that only the last read leaves a partial block.
constexpr std::size_t CHUNK_BYTES{BLOCK_BYTES * 4096};
constexpr std::size_t LENGTH_BYTES{8};

using State = std::array<std::uint32_t, 8>;

constexpr State INITIAL_STATE{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

constexpr std::array<std::uint32_t, 64> ROUND_CONSTANTS{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

constexpr std::uint32_t rotr(std::uint32_t x, std::uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

// `block` points to BLOCK_BYTES bytes.
void compress(State& state, const std::uint8_t* block) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i{0}; i < 16; ++i) {
        w[i] = static_cast<std::uint32_t>(block[4 * i]) << 24 |
               static_cast<std::uint32_t>(block[4 * i + 1]) << 16 |
               static_cast<std::uint32_t>(block[4 * i + 2]) << 8 |
               static_cast<std::uint32_t>(block[4 * i + 3]);
    }
    for (std::size_t i{16}; i < w.size(); ++i) {
        const std::uint32_t s0{rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)};
        const std::uint32_t s1{rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)};
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    State v{state};
    for (std::size_t i{0}; i < w.size(); ++i) {
        const std::uint32_t s1{rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25)};
        const std::uint32_t choice{(v[4] & v[5]) ^ (~v[4] & v[6])};
        const std::uint32_t t1{v[7] + s1 + choice + ROUND_CONSTANTS[i] + w[i]};
        const std::uint32_t s0{rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22)};
        const std::uint32_t majority{(v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2])};
        std::copy_backward(v.begin(), v.end() - 1, v.end());
        v[4] += t1;
        v[0] = t1 + s0 + majority;
    }
    for (std::size_t i{0}; i < state.size(); ++i) {
        state[i] += v[i];
    }
}

}  // namespace

std::string sha256_hex(std::istream& input) {
    State state{INITIAL_STATE};
    std::vector<std::uint8_t> buffer(CHUNK_BYTES);
    std::uint64_t message_bytes{0};
    std::size_t tail_bytes{0};
    for (;;) {
        input.read(reinterpret_cast<char*>(buffer.data()),
                   static_cast<std::streamsize>(buffer.size()));
        const auto read_bytes{static_cast<std::size_t>(input.gcount())};
        message_bytes += read_bytes;
        const std::size_t block_bytes{read_bytes / BLOCK_BYTES * BLOCK_BYTES};
        for (std::size_t offset{0}; offset < block_bytes; offset += BLOCK_BYTES) {
            compress(state, buffer.data() + offset);
        }
        if (read_bytes < buffer.size()) {
            tail_bytes = read_bytes - block_bytes;
            std::copy_n(buffer.begin() + static_cast<std::ptrdiff_t>(block_bytes), tail_bytes,
                        buffer.begin());
            break;
        }
    }
    if (input.bad()) {
        throw std::runtime_error("sha256: read failed");
    }

    std::array<std::uint8_t, 2 * BLOCK_BYTES> padding{};
    std::copy_n(buffer.begin(), tail_bytes, padding.begin());
    padding[tail_bytes] = 0x80;
    const std::size_t padded_bytes{tail_bytes + 1 + LENGTH_BYTES <= BLOCK_BYTES ? BLOCK_BYTES
                                                                                : 2 * BLOCK_BYTES};
    const std::uint64_t message_bits{message_bytes * 8};
    for (std::size_t i{0}; i < LENGTH_BYTES; ++i) {
        padding[padded_bytes - 1 - i] = static_cast<std::uint8_t>(message_bits >> (8 * i));
    }
    for (std::size_t offset{0}; offset < padded_bytes; offset += BLOCK_BYTES) {
        compress(state, padding.data() + offset);
    }

    std::string hex(2 * sizeof(State), '\0');
    for (std::size_t i{0}; i < state.size(); ++i) {
        std::snprintf(&hex[8 * i], 9, "%08x", state[i]);
    }
    return hex;
}

}  // namespace cujpegxl::tools
