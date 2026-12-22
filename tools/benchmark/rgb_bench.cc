// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <gjxl/gjxl.h>
#include <gjxl/source_commit.h>
#include <jxl/encode.h>
#include <jxl/thread_parallel_runner.h>
#include <nlohmann/json.hpp>

#include "tools/benchmark/bench_options.h"
#include "tools/benchmark/bench_run.h"
#include "tools/metadata/libjxl_version.h"
#include "tools/metadata/run_metadata.h"

namespace {

using cujpegxl::tools::Bitstream;

constexpr const char* USAGE =
    "rgb_bench: measure the encode time of RGB images with libjxl or gjxl, or save\n"
    "their bitstreams.\n"
    "\n"
    "Usage:\n"
    "  rgb_bench --codec=<libjxl|gjxl> --dims=WxH [options] <file1.rgb> [...]\n"
    "\n"
    "Input files are raw frames of W*H interleaved 8-bit sRGB pixels. The encoders\n"
    "take them from host memory, so the time of gjxl includes its upload.\n"
    "\n"
    "Options:\n"
    "  --codec=<libjxl|gjxl>       Encoder to benchmark (required). gjxl always\n"
    "                              uses CUDA device 0.\n"
    "  --distance=F                Butteraugli distance (default 1.0).\n"
    "  --effort=N                  Effort 1..10 (default 7).\n";

struct EncoderSettings {
    std::uint32_t width;
    std::uint32_t height;
    float distance;
    std::int32_t effort;
};

class LibjxlEncoder {
public:
    explicit LibjxlEncoder(const EncoderSettings& settings)
        : settings_{settings},
          encoder_{JxlEncoderCreate(nullptr), JxlEncoderDestroy},
          runner_{JxlThreadParallelRunnerCreate(nullptr,
                                                JxlThreadParallelRunnerDefaultNumWorkerThreads()),
                  JxlThreadParallelRunnerDestroy} {
        if (!encoder_ || !runner_) {
            fail("could not create encoder or thread runner");
        }
    }

    Bitstream encode(const std::vector<std::uint8_t>& rgb) {
        JxlEncoderReset(encoder_.get());
        if (JxlEncoderSetParallelRunner(encoder_.get(), JxlThreadParallelRunner, runner_.get()) !=
            JXL_ENC_SUCCESS) {
            fail("could not set thread runner");
        }
        JxlBasicInfo info{};
        JxlEncoderInitBasicInfo(&info);
        info.xsize = settings_.width;
        info.ysize = settings_.height;
        info.bits_per_sample = 8;
        info.num_color_channels = 3;
        info.uses_original_profile = JXL_FALSE;
        if (JxlEncoderSetBasicInfo(encoder_.get(), &info) != JXL_ENC_SUCCESS) {
            fail("could not set image information");
        }
        JxlColorEncoding color{};
        JxlColorEncodingSetToSRGB(&color, JXL_FALSE);
        if (JxlEncoderSetColorEncoding(encoder_.get(), &color) != JXL_ENC_SUCCESS) {
            fail("could not set color encoding");
        }
        JxlEncoderFrameSettings* frame{JxlEncoderFrameSettingsCreate(encoder_.get(), nullptr)};
        if (frame == nullptr ||
            JxlEncoderFrameSettingsSetOption(frame, JXL_ENC_FRAME_SETTING_EFFORT,
                                             settings_.effort) != JXL_ENC_SUCCESS ||
            JxlEncoderSetFrameDistance(frame, settings_.distance) != JXL_ENC_SUCCESS) {
            fail("could not set frame settings");
        }
        const JxlPixelFormat pixel_format{3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
        if (JxlEncoderAddImageFrame(frame, &pixel_format, rgb.data(), rgb.size()) !=
            JXL_ENC_SUCCESS) {
            fail("could not add image frame");
        }
        JxlEncoderCloseInput(encoder_.get());

        output_.resize(1 << 16);
        std::size_t used{0};
        for (;;) {
            std::uint8_t* next{output_.data() + used};
            std::size_t available{output_.size() - used};
            const JxlEncoderStatus status{
                JxlEncoderProcessOutput(encoder_.get(), &next, &available)};
            used = output_.size() - available;
            if (status == JXL_ENC_SUCCESS) {
                return {output_.data(), used};
            }
            if (status != JXL_ENC_NEED_MORE_OUTPUT) {
                fail("encoding failed");
            }
            output_.resize(output_.size() * 2);
        }
    }

private:
    [[noreturn]] static void fail(const char* message) {
        throw std::runtime_error(std::string("libjxl: ") + message);
    }

    EncoderSettings settings_;
    std::unique_ptr<JxlEncoder, decltype(&JxlEncoderDestroy)> encoder_;
    std::unique_ptr<void, decltype(&JxlThreadParallelRunnerDestroy)> runner_;
    std::vector<std::uint8_t> output_;
};

class GjxlEncoder {
public:
    explicit GjxlEncoder(const EncoderSettings& settings)
        : settings_{settings}, context_{nullptr, gjxl_context_destroy} {
        GJXLContextOptions context_options{};
        if (gjxl_context_options_init(&context_options, sizeof(context_options)) != GJXL_OK) {
            fail("context options initialization");
        }
        context_options.backend = GJXL_BACKEND_CUDA;
        GJXLContext* context{nullptr};
        if (gjxl_context_create(&context_options, &context) != GJXL_OK) {
            fail("context creation");
        }
        context_.reset(context);
        if (gjxl_encoder_options_init(&encoder_options_, sizeof(encoder_options_)) != GJXL_OK) {
            fail("encoder options initialization");
        }
        encoder_options_.distance = settings.distance;
        encoder_options_.effort = settings.effort;
    }
    ~GjxlEncoder() { gjxl_buffer_free(&output_); }
    GjxlEncoder(const GjxlEncoder&) = delete;
    GjxlEncoder& operator=(const GjxlEncoder&) = delete;

    Bitstream encode(const std::vector<std::uint8_t>& rgb) {
        const GJXLImageView image{
            .struct_size = sizeof(GJXLImageView),
            .width = settings_.width,
            .height = settings_.height,
            .pixel_format = GJXL_PIXEL_FORMAT_RGB8_SRGB,
            .pixels = rgb.data(),
            .pixels_size = rgb.size(),
            .row_stride_bytes = static_cast<std::size_t>(settings_.width) * 3,
        };
        gjxl_buffer_free(&output_);
        if (gjxl_encode(context_.get(), &image, &encoder_options_, &output_) != GJXL_OK) {
            fail("encode");
        }
        return {output_.data, output_.size};
    }

private:
    [[noreturn]] static void fail(const char* operation) {
        throw std::runtime_error(std::string("gjxl ") + operation +
                                 " failed: " + gjxl_get_last_error());
    }

    EncoderSettings settings_;
    std::unique_ptr<GJXLContext, decltype(&gjxl_context_destroy)> context_;
    GJXLEncoderOptions encoder_options_{};
    GJXLBuffer output_{};
};

int run(const std::vector<std::string>& command) {
    cujpegxl::tools::BenchOptions options{};
    std::optional<std::int64_t> effort;
    cujpegxl::tools::OptionParser parser{};
    options.add_to(parser);
    parser.add_integer("--effort", effort, 1, 10);
    options.files = parser.parse({command.begin() + 1, command.end()});
    if (options.help) {
        std::printf("%s%s", USAGE, cujpegxl::tools::COMMON_OPTIONS_USAGE);
        return 0;
    }
    options.validate();
    const bool is_gjxl{options.codec == "gjxl"};
    if (!is_gjxl && options.codec != "libjxl") {
        throw std::invalid_argument("--codec must be 'libjxl' or 'gjxl'");
    }
    if (is_gjxl && options.device.value_or(0) != 0) {
        throw std::invalid_argument(
            "gjxl uses CUDA device 0; set CUDA_VISIBLE_DEVICES to select another GPU");
    }
    const double distance{options.distance.value_or(1.0)};
    const EncoderSettings encoder_settings{options.width, options.height,
                                           static_cast<float>(distance),
                                           static_cast<std::int32_t>(effort.value_or(7))};

    nlohmann::json metadata = cujpegxl::tools::run_metadata("rgb_bench", command);
    metadata["libraries"]["libjxl"] = cujpegxl::tools::libjxl_version();
    metadata["libraries"]["gjxl"] = GJXL_SOURCE_COMMIT;
    metadata["dataset"] = cujpegxl::tools::dataset_metadata(options.dataset, options.files);

    std::vector<std::vector<std::uint8_t>> images;
    for (const std::string& file : options.files) {
        images.push_back(cujpegxl::tools::read_input(
            file, static_cast<std::size_t>(options.width) * options.height * 3));
    }

    std::optional<GjxlEncoder> gjxl;
    std::optional<LibjxlEncoder> libjxl;
    cujpegxl::tools::Encode encode;
    if (is_gjxl) {
        gjxl.emplace(encoder_settings);
        metadata["gpu"] = cujpegxl::tools::gpu_metadata(0);
        encode = [&](std::size_t input) { return gjxl->encode(images[input]); };
    } else {
        libjxl.emplace(encoder_settings);
        metadata["threads"] = JxlThreadParallelRunnerDefaultNumWorkerThreads();
        encode = [&](std::size_t input) { return libjxl->encode(images[input]); };
    }

    const nlohmann::json settings{{"distance", distance}, {"effort", encoder_settings.effort}};
    std::printf("rgb_bench: %s %s, %zu images of %ux%u\n", options.codec.c_str(),
                settings.dump().c_str(), images.size(), options.width, options.height);
    const nlohmann::json rows =
        options.save_dir
            ? cujpegxl::tools::save_encodes(options, settings, ".jxl", encode)
            : nlohmann::json::array({cujpegxl::tools::timing_row(
                  options, settings, cujpegxl::tools::measure_sequential(options, encode))});
    cujpegxl::tools::write_run_document({{"metadata", metadata}, {"rows", rows}}, options.output);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run({argv, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "rgb_bench: %s\n", error.what());
        return 1;
    }
}
