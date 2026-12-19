// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/benchmark_stats.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace benchmark_stats {

double mean_of(const std::vector<double>& samples) {
    assert(!samples.empty());
    return std::accumulate(samples.begin(), samples.end(), 0.0) /
           static_cast<double>(samples.size());
}

double percentile_of(std::vector<double> samples, double percentile) {
    assert(!samples.empty());
    assert(percentile >= 0.0 && percentile <= 1.0);
    std::sort(samples.begin(), samples.end());
    const auto index{static_cast<std::size_t>(std::llround(percentile * (samples.size() - 1)))};
    return samples[index];
}

Stats compute_stats(const std::vector<double>& times_us) {
    const double mean_us{mean_of(times_us)};
    double squared_error{0.0};
    for (const double time_us : times_us) {
        const double error{time_us - mean_us};
        squared_error += error * error;
    }
    return Stats{
        .n = times_us.size(),
        .total_us = std::accumulate(times_us.begin(), times_us.end(), 0.0),
        .mean_us = mean_us,
        .fps = mean_us > 0.0 ? 1.0e6 / mean_us : 0.0,
        .stddev_us = times_us.size() < 2
                         ? 0.0
                         : std::sqrt(squared_error / static_cast<double>(times_us.size() - 1)),
        .min_us = *std::min_element(times_us.begin(), times_us.end()),
        .p50_us = percentile_of(times_us, 0.50),
        .p99_us = percentile_of(times_us, 0.99),
        .max_us = *std::max_element(times_us.begin(), times_us.end()),
    };
}

void print_stats(const Stats& stats, std::string_view codec) {
    std::printf("\nresults (%.*s, microseconds):\n", static_cast<int>(codec.size()), codec.data());
    std::printf("  n:          %zu\n", stats.n);
    std::printf("  total:      %.0f\n", stats.total_us);
    std::printf("  mean:       %.0f   (%.2f fps)\n", stats.mean_us, stats.fps);
    std::printf("  stddev:     %.0f\n", stats.stddev_us);
    std::printf("  min:        %.0f\n", stats.min_us);
    std::printf("  p50:        %.0f\n", stats.p50_us);
    std::printf("  p99:        %.0f\n", stats.p99_us);
    std::printf("  max:        %.0f\n", stats.max_us);
}

nlohmann::json bench_row(std::string_view codec, std::uint32_t width, std::uint32_t height,
                         std::size_t images, std::int32_t iterations, std::int32_t warmup,
                         const Stats& stats) {
    return {{"codec", codec},
            {"width", width},
            {"height", height},
            {"images", images},
            {"iterations", iterations},
            {"warmup", warmup},
            {"n", stats.n},
            {"total_us", stats.total_us},
            {"mean_us", stats.mean_us},
            {"fps", stats.fps},
            {"stddev_us", stats.stddev_us},
            {"min_us", stats.min_us},
            {"p50_us", stats.p50_us},
            {"p99_us", stats.p99_us},
            {"max_us", stats.max_us}};
}

}  // namespace benchmark_stats
