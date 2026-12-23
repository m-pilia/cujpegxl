// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/bench_run.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

#include "tools/benchmark/benchmark_stats.h"
#include "tools/metadata/run_metadata.h"

namespace cujpegxl::tools {
namespace {

using Clock = std::chrono::steady_clock;

double microseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

std::string encoded_name(const std::string& input, const std::string& codec,
                         const nlohmann::json& settings, const std::string& extension) {
    std::string name{std::filesystem::path{input}.stem().string() + "_" + codec};
    for (const auto& [key, value] : settings.items()) {
        name += "_" + key + "=" + (value.is_string() ? value.get<std::string>() : value.dump());
    }
    return name + extension;
}

}  // namespace

double process_cpu_us() {
    timespec time{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0) {
        throw std::runtime_error("clock_gettime(CLOCK_PROCESS_CPUTIME_ID) failed");
    }
    return static_cast<double>(time.tv_sec) * 1e6 + static_cast<double>(time.tv_nsec) * 1e-3;
}

std::vector<std::uint8_t> read_input(const std::string& path, std::size_t expected_size) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        throw std::runtime_error("cannot open " + path);
    }
    if (const std::uintmax_t size{std::filesystem::file_size(path)}; size != expected_size) {
        throw std::runtime_error(path + " has " + std::to_string(size) + " bytes, expected " +
                                 std::to_string(expected_size));
    }
    std::vector<std::uint8_t> bytes(expected_size);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) {
        throw std::runtime_error("cannot read " + path);
    }
    return bytes;
}

Measurement measure_sequential(const BenchOptions& options, const Encode& encode) {
    const std::size_t inputs{options.files.size()};
    Measurement measurement{};

    const PhaseLength warmup_length{options.warmup_length()};
    const Clock::time_point warmup_start{Clock::now()};
    while (
        !phase_complete(warmup_length, measurement.warmup, inputs, Clock::now() - warmup_start)) {
        encode(measurement.warmup % inputs);
        ++measurement.warmup;
    }

    const PhaseLength timed_length{options.timed_length()};
    const double cpu_start_us{process_cpu_us()};
    const Clock::time_point timed_start{Clock::now()};
    while (!phase_complete(timed_length, measurement.samples.size(), inputs,
                           Clock::now() - timed_start)) {
        const std::size_t input{measurement.samples.size() % inputs};
        const Clock::time_point start{Clock::now()};
        const Bitstream bitstream{encode(input)};
        const Clock::time_point end{Clock::now()};
        measurement.samples.push_back(
            EncodeSample{input, microseconds(end - start), bitstream.size, std::nullopt});
    }
    measurement.cpu_us = process_cpu_us() - cpu_start_us;
    return measurement;
}

Measurement measure_sequences(const BenchOptions& options, const SequenceLayout& layout,
                              const LoadSequence& load, const StartStream& start_stream,
                              const Encode& encode) {
    assert(options.files.size() % layout.frames == 0 && layout.warmup <= layout.frames);
    Measurement measurement{};

    load(0);
    const PhaseLength warmup_length{options.warmup_length()};
    const Clock::time_point warmup_start{Clock::now()};
    while (!phase_complete(warmup_length, measurement.warmup, layout.frames,
                           Clock::now() - warmup_start)) {
        const std::size_t frame{measurement.warmup % layout.frames};
        if (frame == 0) {
            start_stream();
        }
        encode(frame);
        ++measurement.warmup;
    }

    for (std::size_t first{0}; first < options.files.size(); first += layout.frames) {
        if (first != 0) {
            load(first);
        }
        if (layout.warmup != 0) {
            start_stream();
        }
        for (std::size_t frame{0}; frame < layout.warmup; ++frame) {
            encode(first + frame);
            ++measurement.warmup;
        }
        start_stream();
        const double cpu_start_us{process_cpu_us()};
        for (std::size_t frame{0}; frame < layout.frames; ++frame) {
            const Clock::time_point start{Clock::now()};
            const Bitstream bitstream{encode(first + frame)};
            const Clock::time_point end{Clock::now()};
            measurement.samples.push_back(EncodeSample{first + frame, microseconds(end - start),
                                                       bitstream.size, std::nullopt});
        }
        measurement.cpu_us += process_cpu_us() - cpu_start_us;
    }
    return measurement;
}

nlohmann::json timing_row(const BenchOptions& options, const nlohmann::json& settings,
                          const Measurement& measurement) {
    std::vector<double> times_us;
    std::vector<double> latencies_us;
    nlohmann::json encodes(nlohmann::json::value_t::array);
    for (const EncodeSample& sample : measurement.samples) {
        times_us.push_back(sample.interval_us.value_or(sample.latency_us));
        latencies_us.push_back(sample.latency_us);
        nlohmann::json encode{
            {"input", sample.input}, {"latency_us", sample.latency_us}, {"bytes", sample.bytes}};
        if (sample.interval_us) {
            encode["interval_us"] = *sample.interval_us;
        }
        encodes.push_back(encode);
        std::fprintf(stderr, "[%s] iter %zu/%zu: %.0f us (latency %.0f us, %zu bytes)\n",
                     options.codec.c_str(), times_us.size(), measurement.samples.size(),
                     times_us.back(), sample.latency_us, sample.bytes);
    }

    const benchmark_stats::Stats stats{benchmark_stats::compute_stats(times_us)};
    const double latency_mean_us{benchmark_stats::mean_of(latencies_us)};
    const double latency_p50_us{benchmark_stats::percentile_of(latencies_us, 0.50)};
    const double latency_max_us{*std::max_element(latencies_us.begin(), latencies_us.end())};
    const double cpu_us_per_frame{measurement.cpu_us / static_cast<double>(latencies_us.size())};
    benchmark_stats::print_stats(stats, options.codec);
    std::printf("  latency:    mean %.0f   p50 %.0f   max %.0f\n", latency_mean_us, latency_p50_us,
                latency_max_us);
    std::printf("  cpu:        %.0f   (process CPU time per frame)\n", cpu_us_per_frame);

    nlohmann::json row =
        benchmark_stats::bench_row(options.codec, options.width, options.height,
                                   options.files.size(), measurement.warmup, stats);
    row.update({{"latency_mean_us", latency_mean_us},
                {"latency_p50_us", latency_p50_us},
                {"latency_max_us", latency_max_us},
                {"cpu_us_per_frame", cpu_us_per_frame},
                {"encodes", encodes}});
    row.update(settings);
    return row;
}

nlohmann::json save_encodes(const BenchOptions& options, const nlohmann::json& settings,
                            const std::string& extension, const Encode& encode,
                            std::size_t frames_per_file) {
    assert(options.files.size() % frames_per_file == 0);
    const std::filesystem::path directory{resolve_invocation_path(options.save_dir.value())};
    std::set<std::string> names;
    for (std::size_t i{0}; i < options.files.size(); i += frames_per_file) {
        const std::string name{encoded_name(options.files[i], options.codec, settings, extension)};
        if (!names.insert(name).second) {
            throw std::runtime_error("two bitstreams would be saved as " + name);
        }
    }
    std::filesystem::create_directories(directory);

    nlohmann::json rows(nlohmann::json::value_t::array);
    for (std::size_t i{0}; i < options.files.size(); i += frames_per_file) {
        const std::string name{encoded_name(options.files[i], options.codec, settings, extension)};
        const std::string path{(directory / name).string()};
        const Bitstream bitstream{encode(i)};
        std::ofstream file{path, std::ios::binary};
        file.write(reinterpret_cast<const char*>(bitstream.data),
                   static_cast<std::streamsize>(bitstream.size));
        file.close();
        if (!file) {
            throw std::runtime_error("cannot write " + path);
        }
        const nlohmann::json saved = file_manifest({path}).at(0);
        nlohmann::json row{{"codec", options.codec},
                           {"width", options.width},
                           {"height", options.height},
                           {"input", i},
                           {"file", name},
                           {"bytes", saved.at("bytes")},
                           {"sha256", saved.at("sha256")}};
        if (frames_per_file > 1) {
            row["frames"] = frames_per_file;
        }
        row.update(settings);
        rows.push_back(row);
    }
    std::printf("saved %zu files in %s\n", rows.size(), directory.c_str());
    return rows;
}

}  // namespace cujpegxl::tools
