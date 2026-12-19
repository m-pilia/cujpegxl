// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/rgb_bench_driver.h"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

#include "tools/benchmark/benchmark_stats.h"
#include "tools/metadata/run_metadata.h"

namespace {

[[noreturn]] void die(const std::string& message) {
    std::fprintf(stderr, "rgb_bench: %s\n", message.c_str());
    std::exit(1);
}

long parse_integer(const char* value, const char* name) {
    errno = 0;
    char* end{nullptr};
    const long result{std::strtol(value, &end, 10)};
    if (errno != 0 || end == value || *end != '\0') {
        die(std::string("invalid ") + name + ": " + value);
    }
    return result;
}

double parse_distance(const char* value) {
    errno = 0;
    char* end{nullptr};
    const double distance{std::strtod(value, &end)};
    if (errno != 0 || end == value || *end != '\0' || !(distance > 0.0) ||
        !std::isfinite(distance)) {
        die(std::string("invalid distance: ") + value);
    }
    return distance;
}

RgbCodec parse_codec(const std::string_view value) {
    if (value == "libjxl") {
        return RgbCodec::LIBJXL;
    }
    if (value == "gjxl") {
        return RgbCodec::GJXL;
    }
    die(std::string("invalid codec: ") + std::string(value));
}

std::string_view codec_name(const RgbCodec codec) {
    return codec == RgbCodec::GJXL ? "gjxl" : "libjxl";
}

std::vector<std::uint8_t> load_rgb(const std::string& path, std::size_t expected_size) {
    std::ifstream stream{path, std::ios::binary};
    if (!stream) {
        die("cannot open " + path);
    }
    std::vector<std::uint8_t> rgb(expected_size);
    stream.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    if (static_cast<std::size_t>(stream.gcount()) != rgb.size()) {
        die("short read on " + path);
    }
    return rgb;
}

}  // namespace

RgbBenchArgs parse_rgb_bench_args(int argc, char** argv) {
    constexpr const char* USAGE{
        "usage: [--dataset=NAME] [--output=PATH] libjxl|gjxl WIDTH HEIGHT ITERATIONS WARMUP "
        "DISTANCE EFFORT [DEVICE (gjxl only)] FILE.rgb [...]\n"
        "The run document goes to --output (default: rgb_bench-<UTC time>.json)."};
    std::optional<std::string> dataset;
    std::optional<std::string> output;
    std::vector<char*> positional;
    for (int i{1}; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg.rfind("--dataset=", 0) == 0) {
            dataset = std::string{arg.substr(arg.find('=') + 1)};
        } else if (arg.rfind("--output=", 0) == 0) {
            output = std::string{arg.substr(arg.find('=') + 1)};
        } else {
            positional.push_back(argv[i]);
        }
    }
    if (positional.empty()) {
        die(USAGE);
    }
    const RgbCodec codec{parse_codec(positional[0])};
    const bool has_device{codec == RgbCodec::GJXL};
    const std::size_t first_file{has_device ? 8u : 7u};
    if (positional.size() <= first_file) {
        die(USAGE);
    }
    const long width{parse_integer(positional[1], "width")};
    const long height{parse_integer(positional[2], "height")};
    const long iterations{parse_integer(positional[3], "iterations")};
    const long warmup{parse_integer(positional[4], "warmup")};
    const double distance{parse_distance(positional[5])};
    const long effort{parse_integer(positional[6], "effort")};
    const long device{has_device ? parse_integer(positional[7], "device") : 0};
    if (width < 1 || width > std::numeric_limits<std::uint32_t>::max() || height < 1 ||
        height > std::numeric_limits<std::uint32_t>::max() || iterations < 1 ||
        iterations > std::numeric_limits<std::int32_t>::max() || warmup < 0 ||
        warmup > std::numeric_limits<std::int32_t>::max() || effort < 1 || effort > 10 ||
        device < 0 || device > std::numeric_limits<std::int32_t>::max() ||
        static_cast<std::size_t>(width) >
            std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height) / 3) {
        die("invalid dimensions, iterations, warmup, effort, or device");
    }
    return RgbBenchArgs{
        .codec = codec,
        .width = static_cast<std::uint32_t>(width),
        .height = static_cast<std::uint32_t>(height),
        .iterations = static_cast<std::int32_t>(iterations),
        .warmup = static_cast<std::int32_t>(warmup),
        .distance = distance,
        .effort = static_cast<std::int32_t>(effort),
        .device = static_cast<std::int32_t>(device),
        .dataset = dataset,
        .output = output,
        .files = {positional.begin() + static_cast<std::ptrdiff_t>(first_file), positional.end()},
    };
}

int run_rgb_bench(const RgbBenchArgs& args, nlohmann::json metadata,
                  const std::function<std::size_t(const std::vector<std::uint8_t>&)>& encode) {
    const std::string_view codec{codec_name(args.codec)};
    metadata["dataset"] = cujpegxl::tools::dataset_metadata(args.dataset, args.files);
    const std::size_t expected_size{static_cast<std::size_t>(args.width) * args.height * 3};
    std::vector<std::vector<std::uint8_t>> images;
    images.reserve(args.files.size());
    for (const std::string& file : args.files) {
        images.push_back(load_rgb(file, expected_size));
    }

    std::printf("rgb_bench\n");
    std::printf("  codec:      %.*s\n", static_cast<int>(codec.size()), codec.data());
    std::printf("  dims:       %ux%u\n", args.width, args.height);
    std::printf("  images:     %zu\n", images.size());
    std::printf("  iterations: %d\n", args.iterations);
    std::printf("  warmup:     %d\n", args.warmup);
    std::printf("  distance:   %.2f\n", args.distance);
    std::printf("  effort:     %d\n", args.effort);
    if (args.codec == RgbCodec::GJXL) {
        std::printf("  device:     %d\n", args.device);
    }
    std::printf("  profile:    false\n");

    for (std::int32_t i{0}; i < args.warmup; ++i) {
        encode(images[static_cast<std::size_t>(i) % images.size()]);
    }
    std::vector<double> times_us;
    times_us.reserve(static_cast<std::size_t>(args.iterations));
    for (std::int32_t i{0}; i < args.iterations; ++i) {
        const auto start{std::chrono::steady_clock::now()};
        const std::size_t encoded_size{encode(images[static_cast<std::size_t>(i) % images.size()])};
        const auto end{std::chrono::steady_clock::now()};
        const double elapsed_us{std::chrono::duration<double, std::micro>(end - start).count()};
        times_us.push_back(elapsed_us);
        std::fprintf(stderr, "[%.*s] iter %d/%d: %.0f us (%zu bytes)\n",
                     static_cast<int>(codec.size()), codec.data(), i + 1, args.iterations,
                     elapsed_us, encoded_size);
    }
    const benchmark_stats::Stats stats{benchmark_stats::compute_stats(times_us)};
    benchmark_stats::print_stats(stats, codec);
    nlohmann::json row = benchmark_stats::bench_row(codec, args.width, args.height, images.size(),
                                                    args.iterations, args.warmup, stats);
    row.update({{"distance", args.distance}, {"effort", args.effort}});
    cujpegxl::tools::write_run_document(
        {{"metadata", metadata}, {"rows", nlohmann::json::array({row})}}, args.output);
    return 0;
}
