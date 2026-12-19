// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

enum class RgbCodec : std::uint8_t { LIBJXL, GJXL };

struct RgbBenchArgs {
    RgbCodec codec;
    std::uint32_t width;
    std::uint32_t height;
    std::int32_t iterations;
    std::int32_t warmup;
    double distance;
    std::int32_t effort;
    std::int32_t device;
    std::optional<std::string> dataset;
    std::optional<std::string> output;
    std::vector<std::string> files;
};

RgbBenchArgs parse_rgb_bench_args(int argc, char** argv);

// Writes the run document with `metadata` completed by the dataset.
int run_rgb_bench(const RgbBenchArgs& args, nlohmann::json metadata,
                  const std::function<std::size_t(const std::vector<std::uint8_t>&)>& encode);
