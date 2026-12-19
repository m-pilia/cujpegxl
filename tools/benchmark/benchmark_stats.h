// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace benchmark_stats {

struct Stats {
    std::size_t n;
    double total_us;
    double mean_us;
    double fps;
    double stddev_us;
    double min_us;
    double p50_us;
    double p99_us;
    double max_us;
};

double mean_of(const std::vector<double>& samples);
double percentile_of(std::vector<double> samples, double percentile);
Stats compute_stats(const std::vector<double>& times_us);
void print_stats(const Stats& stats, std::string_view codec);
// The run document row of one benchmark invocation, without the codec settings.
nlohmann::json bench_row(std::string_view codec, std::uint32_t width, std::uint32_t height,
                         std::size_t images, std::int32_t iterations, std::int32_t warmup,
                         const Stats& stats);

}  // namespace benchmark_stats
