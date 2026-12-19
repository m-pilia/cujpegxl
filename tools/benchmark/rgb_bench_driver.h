// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

enum class RgbCodec : std::uint8_t { LIBJXL, GJXL };

struct RgbBenchArgs {
    RgbCodec codec;
    std::uint32_t width;
    std::uint32_t height;
    std::int32_t iterations;
    std::int32_t warmup;
    float distance;
    std::int32_t effort;
    std::int32_t device;
    std::vector<std::string> files;
};

RgbBenchArgs parse_rgb_bench_args(int argc, char** argv);

int run_rgb_bench(const RgbBenchArgs& args,
                  const std::function<std::size_t(const std::vector<std::uint8_t>&)>& encode);
