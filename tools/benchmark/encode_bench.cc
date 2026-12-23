// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Benchmark the GPU encode time of raw images with cujpegxl, nvJPEG, nvJPEG2000
// (HTJ2K) or NVENC (HEVC, AV1), or save their bitstreams.
//
// The input files are loaded from disk and uploaded to the device once, then
// each timed iteration drives only the on-device encode path (cujpegxl: XYB ->
// DCT -> quantize -> entropy -> ISOBMFF assembly; the other codecs: encode
// call + bitstream retrieve). All files passed to a single invocation must share the
// same --dims. Iterations alternate across the input files so that any per-image
// caching effects average out across the run.
//
// cujpegxl encodes the iterations as one stream of frames with up to
// --pipeline-depth frames in flight, warmup frames first. The reported time per
// frame is the interval between consecutive completions, the steady-state
// throughput; the latency of each frame, from submission to completion, is
// reported separately. At depth 1 the two coincide up to the loop overhead.
// The process CPU time per frame, of all threads, is reported over the same
// window as the time per frame: from the completion of the last warmup frame to
// the completion of the last frame.
//
// NVENC encodes every frame as a key frame, like the still-image codecs, or, with
// --mode=inter, sequences of consecutive input files as video streams. The files of
// a sequence are uploaded together before its encodes, and each sequence is timed
// once.
//
// Each run also writes its run document (tools/metadata/run_metadata.h) with one
// row of the statistics printed in the report and the time and size of every
// timed encode, or, with --save-dir, one row per saved file.
//
// For cujpegxl the tool additionally supports a --profile mode intended for
// capture under NVIDIA Nsight Systems (nsys) or Nsight Compute (ncu): it
// defaults iterations to 1, emits an NVTX range around every encode (also
// emitted in the default mode, since NVTX is zero-cost when no profiler is
// attached), and prints the nsys and ncu capture commands. Profiling support
// for the vendor codecs is intentionally omitted: they are fixed baselines and
// not optimization targets for this project.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <nlohmann/json.hpp>

#include "src/device_support.h"
#include "src/frame_encoder.h"
#include "src/input_format.h"
#include "src/worker_pool.h"
#include "tools/benchmark/bench_options.h"
#include "tools/benchmark/bench_run.h"
#include "tools/benchmark/check_cuda.h"
#include "tools/benchmark/device_planar_yuv.h"
#include "tools/benchmark/nvenc_encoder.h"
#include "tools/benchmark/nvjpeg2000_encoder.h"
#include "tools/benchmark/nvjpeg_encoder.h"
#include "tools/metadata/run_metadata.h"

namespace {

using cujpegxl::tools::Bitstream;
using cujpegxl::tools::check_cuda;
using cujpegxl::tools::HuffmanTables;
using cujpegxl::tools::NvencCodec;
using cujpegxl::tools::NvencEncoder;
using cujpegxl::tools::NvencMode;

constexpr const char* USAGE =
    "encode_bench: measure the GPU encode time of raw images with cujpegxl, nvJPEG,\n"
    "nvJPEG2000 (HTJ2K) or NVENC (HEVC, AV1), or save their bitstreams.\n"
    "\n"
    "Usage:\n"
    "  encode_bench --codec=CODEC --dims=WxH [options] <file1> [...]\n"
    "\n"
    "Input files are raw NV12 (4:2:0) frames of W*H luma bytes and\n"
    "ceil(H/2) rows of ceil(W/2) chroma pairs, or raw RGB frames of W*H 3-byte\n"
    "pixels. The encoder reads them as device-resident inputs: H2D upload is\n"
    "performed once at startup and excluded from the timed window.\n"
    "\n"
    "Options:\n"
    "  --codec=<cujpegxl|nvjpeg|nvjpeg2000|nvenc-hevc|nvenc-av1>\n"
    "                              Encoder to benchmark (required).\n"
    "  --distance=F                cujpegxl Butteraugli distance (default 1.0).\n"
    "  --pipeline-depth=N          cujpegxl frames in flight (default 4).\n"
    "  --format=<nv12|rgb8>        Input format (default nv12); rgb8 is cujpegxl\n"
    "                              only.\n"
    "  --matrix=<bt709|bt601>      cujpegxl Y'CbCr matrix of nv12 (default bt709).\n"
    "  --range=<full|limited>      cujpegxl sample range of nv12 (default full).\n"
    "  --siting=<center|left>      cujpegxl horizontal chroma siting of nv12\n"
    "                              (default center).\n"
    "  --quality=N                 nvJPEG quality or nvJPEG2000 Q factor 1..100\n"
    "                              (default 90).\n"
    "  --huffman=<default|optimized>\n"
    "                              nvJPEG Huffman tables: the standard's example\n"
    "                              tables (default), or optimized for each image.\n"
    "  --qp=N                      NVENC constant QP, 0..51 for HEVC and 1..255 for\n"
    "                              AV1 (required for NVENC).\n"
    "  --preset=N                  NVENC preset, 1 (fastest) to 7 (default 4).\n"
    "  --mode=<intra|inter>        NVENC frame types: key frames only (default), or\n"
    "                              one key frame and then P-frames per sequence.\n"
    "  --spatial-aq                NVENC spatial adaptive quantization.\n"
    "  --sequence-frames=N         With --mode=inter: every N consecutive files are\n"
    "                              one sequence (default: all files). Every sequence\n"
    "                              is timed once, whole: --iterations and\n"
    "                              --min-seconds do not apply. Starting a stream is\n"
    "                              not timed.\n"
    "  --sequence-warmup=N         With --mode=inter: untimed encodes of the first N\n"
    "                              frames of each sequence before it is timed\n"
    "                              (default 0).\n"
    "  --profile                   cujpegxl only: defaults iterations to 1, wraps\n"
    "                              each encode in an NVTX range for nsys/ncu capture,\n"
    "                              and prints the capture commands.\n";

struct Options {
    cujpegxl::tools::BenchOptions bench;
    std::optional<std::int64_t> pipeline_depth;
    std::optional<std::int64_t> quality;
    HuffmanTables huffman{HuffmanTables::DEFAULT};
    std::optional<std::int64_t> qp;
    std::optional<std::int64_t> preset;
    NvencMode mode{NvencMode::INTRA};
    bool spatial_aq{false};
    std::optional<std::int64_t> sequence_frames;
    std::optional<std::int64_t> sequence_warmup;
    cujpegxl::InputFormat format{cujpegxl::InputFormat::NV12};
    cujpegxl::YcbcrMatrix matrix{cujpegxl::YcbcrMatrix::BT709};
    cujpegxl::YcbcrRange range{cujpegxl::YcbcrRange::FULL};
    cujpegxl::ChromaSiting siting{cujpegxl::ChromaSiting::CENTER};
    bool profile{false};
};

bool is_nvenc(const std::string& codec) {
    return codec == "nvenc-hevc" || codec == "nvenc-av1";
}

template <typename Enum>
void add_choice(cujpegxl::tools::OptionParser& parser, const std::string& name, Enum& value,
                std::initializer_list<std::pair<std::string_view, Enum>> choices) {
    parser.add(name,
               [name, &value, choices = std::vector<std::pair<std::string_view, Enum>>{choices}](
                   const std::string& text) {
                   for (const auto& [choice_name, choice] : choices) {
                       if (text == choice_name) {
                           value = choice;
                           return;
                       }
                   }
                   throw std::invalid_argument("invalid value for " + name + ": " + text);
               });
}

void validate_nvenc(const Options& options) {
    const std::string& codec{options.bench.codec};
    if (!is_nvenc(codec)) {
        if (options.qp || options.preset || options.mode != NvencMode::INTRA ||
            options.spatial_aq) {
            throw std::invalid_argument(
                "--qp, --preset, --mode and --spatial-aq are only supported with NVENC");
        }
    } else if (!options.qp) {
        throw std::invalid_argument("--qp is required with --codec=" + codec);
    }
    if (options.mode != NvencMode::INTER) {
        if (options.sequence_frames || options.sequence_warmup) {
            throw std::invalid_argument(
                "--sequence-frames and --sequence-warmup are only supported with --mode=inter");
        }
        return;
    }
    if (options.bench.iterations || options.bench.min_seconds) {
        throw std::invalid_argument("--mode=inter excludes --iterations and --min-seconds");
    }
    if (options.bench.save_dir && options.sequence_warmup) {
        throw std::invalid_argument("--save-dir excludes --sequence-warmup");
    }
    const std::int64_t files{static_cast<std::int64_t>(options.bench.files.size())};
    const std::int64_t frames{options.sequence_frames.value_or(files)};
    if (files % frames != 0) {
        throw std::invalid_argument("the input files are not whole sequences of " +
                                    std::to_string(frames) + " frames");
    }
    if (options.sequence_warmup.value_or(0) > frames) {
        throw std::invalid_argument("--sequence-warmup exceeds the frames of a sequence");
    }
}

void parse_options(const std::vector<std::string>& args, Options& options) {
    cujpegxl::tools::OptionParser parser{};
    options.bench.add_to(parser);
    parser.add_integer("--pipeline-depth", options.pipeline_depth, 1);
    parser.add_integer("--quality", options.quality, 1, 100);
    add_choice(parser, "--huffman", options.huffman,
               {{"default", HuffmanTables::DEFAULT}, {"optimized", HuffmanTables::OPTIMIZED}});
    parser.add_integer("--qp", options.qp, 0, 255);
    parser.add_integer("--preset", options.preset, 1, 7);
    add_choice(parser, "--mode", options.mode,
               {{"intra", NvencMode::INTRA}, {"inter", NvencMode::INTER}});
    parser.add_flag("--spatial-aq", options.spatial_aq);
    parser.add_integer("--sequence-frames", options.sequence_frames, 1);
    parser.add_integer("--sequence-warmup", options.sequence_warmup, 0);
    add_choice(parser, "--format", options.format,
               {{"nv12", cujpegxl::InputFormat::NV12}, {"rgb8", cujpegxl::InputFormat::RGB8}});
    add_choice(parser, "--matrix", options.matrix,
               {{"bt709", cujpegxl::YcbcrMatrix::BT709}, {"bt601", cujpegxl::YcbcrMatrix::BT601}});
    add_choice(parser, "--range", options.range,
               {{"full", cujpegxl::YcbcrRange::FULL}, {"limited", cujpegxl::YcbcrRange::LIMITED}});
    add_choice(
        parser, "--siting", options.siting,
        {{"center", cujpegxl::ChromaSiting::CENTER}, {"left", cujpegxl::ChromaSiting::LEFT}});
    parser.add_flag("--profile", options.profile);
    options.bench.files = parser.parse(args);
    if (options.bench.help) {
        return;
    }

    options.bench.validate();
    const std::string& codec{options.bench.codec};
    if (codec != "cujpegxl" && codec != "nvjpeg" && codec != "nvjpeg2000" && !is_nvenc(codec)) {
        throw std::invalid_argument(
            "--codec must be 'cujpegxl', 'nvjpeg', 'nvjpeg2000', 'nvenc-hevc' or 'nvenc-av1'");
    }
    validate_nvenc(options);
    if (options.huffman != HuffmanTables::DEFAULT && codec != "nvjpeg") {
        throw std::invalid_argument("--huffman is only supported with --codec=nvjpeg");
    }
    if (options.profile && codec != "cujpegxl") {
        throw std::invalid_argument("--profile is only supported with --codec=cujpegxl");
    }
    if (options.format != cujpegxl::InputFormat::NV12 && codec != "cujpegxl") {
        throw std::invalid_argument("--format=rgb8 is only supported with --codec=cujpegxl");
    }
    if (options.bench.save_dir && (options.profile || options.pipeline_depth)) {
        throw std::invalid_argument("--save-dir excludes --profile and --pipeline-depth");
    }
    if (options.profile && !options.bench.iterations && !options.bench.min_seconds) {
        options.bench.iterations = 1;
    }
}

// Device copy of a tightly packed image.
class DeviceImage {
public:
    DeviceImage(const std::vector<std::uint8_t>& bytes, const Options& options)
        : image_{.format = options.format,
                 .width = options.bench.width,
                 .height = options.bench.height,
                 .matrix = options.matrix,
                 .range = options.range,
                 .siting = options.siting} {
        void* memory{nullptr};
        check_cuda(cudaMalloc(&memory, bytes.size()), "cudaMalloc input");
        memory_.reset(static_cast<std::uint8_t*>(memory));
        check_cuda(cudaMemcpy(memory, bytes.data(), bytes.size(), cudaMemcpyHostToDevice),
                   "cudaMemcpy input");
        const cujpegxl::FormatInfo& info{cujpegxl::format_info(options.format)};
        std::size_t offset{0};
        for (std::size_t p{0}; p < info.plane_count; ++p) {
            image_.planes[p] = memory_.get() + offset;
            image_.pitches[p] = cujpegxl::row_bytes(info.planes[p], image_.width);
            offset += image_.pitches[p] * cujpegxl::plane_rows(info.planes[p], image_.height);
        }
    }

    static std::size_t packed_bytes(const Options& options) {
        const cujpegxl::FormatInfo& info{cujpegxl::format_info(options.format)};
        std::size_t bytes{0};
        for (std::size_t p{0}; p < info.plane_count; ++p) {
            bytes += cujpegxl::row_bytes(info.planes[p], options.bench.width) *
                     cujpegxl::plane_rows(info.planes[p], options.bench.height);
        }
        return bytes;
    }

    const cujpegxl::InputImage& image() const { return image_; }

private:
    struct Free {
        void operator()(std::uint8_t* memory) const { cudaFree(memory); }
    };

    std::unique_ptr<std::uint8_t, Free> memory_;
    cujpegxl::InputImage image_;
};

std::size_t receive_file(cujpegxl::FrameEncoder& encoder) {
    const cujpegxl::EncodeResult result{encoder.receive()};
    if (result.status != cujpegxl::EncodeStatus::OK) {
        throw std::runtime_error("cujpegxl encode failed");
    }
    return result.file_size;
}

void submit_file(cujpegxl::FrameEncoder& encoder, const DeviceImage& input, float distance,
                 std::vector<std::uint8_t>& output) {
    if (!encoder.submit(input.image(), nullptr, nullptr, distance, output.data(), output.size())) {
        throw std::runtime_error("cujpegxl submit failed");
    }
}

cujpegxl::tools::Measurement measure_pipelined(const cujpegxl::tools::BenchOptions& options,
                                               const std::vector<DeviceImage>& images,
                                               cujpegxl::FrameEncoder& encoder, float distance) {
    using Clock = std::chrono::steady_clock;
    struct Slot {
        std::vector<std::uint8_t> output;
        nvtxRangeId_t range;
        Clock::time_point submitted;
    };
    const auto microseconds{[](Clock::duration duration) {
        return std::chrono::duration<double, std::micro>(duration).count();
    }};
    const std::size_t depth{encoder.pipeline_depth()};
    std::vector<Slot> slots(depth);
    for (Slot& slot : slots) {
        slot.output.resize(cujpegxl::max_encoded_size(options.width, options.height));
    }

    cujpegxl::tools::Measurement measurement{};
    std::size_t submitted{0};
    std::size_t received{0};
    // Known once the warmup phase is complete, while its last frame is in flight.
    std::optional<std::size_t> warmup;
    check_cuda(cudaDeviceSynchronize(), "pre-stream sync");
    double window_start_cpu_us{cujpegxl::tools::process_cpu_us()};
    const Clock::time_point stream_start{Clock::now()};
    Clock::time_point window_start{stream_start};
    Clock::time_point last_completion{stream_start};

    const auto submit_one{[&] {
        const std::size_t input{submitted % images.size()};
        Slot& slot{slots[submitted % depth]};
        slot.submitted = Clock::now();
        slot.range = nvtxRangeStartA("cujpegxl_encode");
        submit_file(encoder, images[input], distance, slot.output);
        ++submitted;
    }};
    const auto receive_one{[&] {
        const std::size_t bytes{receive_file(encoder)};
        const Clock::time_point now{Clock::now()};
        const std::size_t frame{received};
        const Slot& slot{slots[frame % depth]};
        ++received;
        nvtxRangeEnd(slot.range);
        if (warmup && frame >= *warmup) {
            measurement.samples.push_back({frame % images.size(),
                                           microseconds(now - slot.submitted), bytes,
                                           microseconds(now - last_completion)});
        } else if (warmup && received == *warmup) {
            window_start_cpu_us = cujpegxl::tools::process_cpu_us();
            window_start = now;
        }
        last_completion = now;
    }};
    const auto window_open{[&] { return received >= *warmup; }};

    // The first encode after handle creation pays one-time CUDA context init and
    // kernel JIT; the warmup frames run before the timed ones in the same stream,
    // so that the timed frames see a full pipeline.
    while (!cujpegxl::tools::phase_complete(options.warmup_length(), submitted, images.size(),
                                            Clock::now() - stream_start)) {
        if (encoder.in_flight() == depth) {
            receive_one();
        }
        submit_one();
    }
    warmup = submitted;
    while (!cujpegxl::tools::phase_complete(
        options.timed_length(), submitted - *warmup, images.size(),
        window_open() ? Clock::now() - window_start : Clock::duration::zero())) {
        if (encoder.in_flight() == depth) {
            receive_one();
        }
        submit_one();
    }
    while (encoder.in_flight() != 0) {
        receive_one();
    }
    measurement.warmup = *warmup;
    measurement.cpu_us = cujpegxl::tools::process_cpu_us() - window_start_cpu_us;
    return measurement;
}

nlohmann::json run_cujpegxl(const Options& options, nlohmann::json& metadata) {
    const std::int32_t device{static_cast<std::int32_t>(options.bench.device.value_or(0))};
    const cujpegxl::DeviceQuery query{cujpegxl::query_device_support(device)};
    if (query.support != cujpegxl::DeviceSupport::SUPPORTED) {
        throw std::runtime_error("unsupported device");
    }
    std::vector<DeviceImage> images;
    for (const std::string& file : options.bench.files) {
        images.emplace_back(cujpegxl::tools::read_input(file, DeviceImage::packed_bytes(options)),
                            options);
    }

    const std::size_t worker_threads{cujpegxl::default_worker_threads()};
    metadata["threads"] = worker_threads;
    const double distance{options.bench.distance.value_or(1.0)};
    nlohmann::json settings{
        {"distance", distance},
        {"format", options.format == cujpegxl::InputFormat::RGB8 ? "rgb8" : "nv12"}};

    if (options.bench.save_dir) {
        cujpegxl::FrameEncoder encoder{device, query.arch, worker_threads, 1};
        std::vector<std::uint8_t> output(
            cujpegxl::max_encoded_size(options.bench.width, options.bench.height));
        return cujpegxl::tools::save_encodes(
            options.bench, settings, ".jxl", [&](std::size_t input) -> Bitstream {
                submit_file(encoder, images[input], static_cast<float>(distance), output);
                return {output.data(), receive_file(encoder)};
            });
    }
    const std::size_t depth{static_cast<std::size_t>(options.pipeline_depth.value_or(4))};
    cujpegxl::FrameEncoder encoder{device, query.arch, worker_threads, depth};
    settings["pipeline_depth"] = depth;
    return nlohmann::json::array({cujpegxl::tools::timing_row(
        options.bench, settings,
        measure_pipelined(options.bench, images, encoder, static_cast<float>(distance)))});
}

// Encodes with `encoder`, whose encode() takes a DevicePlanarYuv.
template <typename Encoder>
nlohmann::json run_planar(const Options& options, const nlohmann::json& settings,
                          const std::string& extension, Encoder& encoder) {
    std::vector<std::unique_ptr<cujpegxl::tools::DevicePlanarYuv>> images;
    for (const std::string& file : options.bench.files) {
        images.push_back(std::make_unique<cujpegxl::tools::DevicePlanarYuv>(
            cujpegxl::tools::read_input(file, DeviceImage::packed_bytes(options)).data(),
            options.bench.width, options.bench.height));
    }

    const std::string range{options.bench.codec + "_encode"};
    const cujpegxl::tools::Encode encode{[&](std::size_t input) {
        nvtxRangePushA(range.c_str());
        const Bitstream bitstream{encoder.encode(*images[input])};
        nvtxRangePop();
        return bitstream;
    }};
    if (options.bench.save_dir) {
        return cujpegxl::tools::save_encodes(options.bench, settings, extension, encode);
    }
    return nlohmann::json::array({cujpegxl::tools::timing_row(
        options.bench, settings, cujpegxl::tools::measure_sequential(options.bench, encode))});
}

nlohmann::json run_nvjpeg(const Options& options) {
    const std::int32_t quality{static_cast<std::int32_t>(options.quality.value_or(90))};
    cujpegxl::tools::NvjpegEncoder encoder{quality, options.huffman, options.bench.width,
                                           options.bench.height};
    const char* const huffman{options.huffman == HuffmanTables::OPTIMIZED ? "optimized"
                                                                          : "default"};
    return run_planar(options, {{"quality", quality}, {"huffman", huffman}}, ".jpg", encoder);
}

nlohmann::json run_nvjpeg2000(const Options& options) {
    const std::int32_t quality{static_cast<std::int32_t>(options.quality.value_or(90))};
    cujpegxl::tools::Nvjpeg2000Encoder encoder{quality, options.bench.width, options.bench.height};
    return run_planar(options, {{"quality", quality}}, ".jhc", encoder);
}

nlohmann::json run_nvenc(const Options& options) {
    const cujpegxl::tools::NvencSettings nvenc{
        .codec = options.bench.codec == "nvenc-hevc" ? NvencCodec::HEVC : NvencCodec::AV1,
        .mode = options.mode,
        .preset = static_cast<std::uint32_t>(options.preset.value_or(4)),
        .qp = static_cast<std::uint32_t>(options.qp.value()),
        .spatial_aq = options.spatial_aq};
    const bool inter{nvenc.mode == NvencMode::INTER};
    const nlohmann::json settings{{"qp", nvenc.qp},
                                  {"preset", nvenc.preset},
                                  {"mode", inter ? "inter" : "intra"},
                                  {"spatial_aq", nvenc.spatial_aq}};
    const std::string extension{nvenc.codec == NvencCodec::HEVC ? ".hevc" : ".obu"};

    std::size_t first_loaded{0};
    cujpegxl::tools::NvencFrames loaded;
    std::unique_ptr<NvencEncoder> encoder;
    const auto load{[&](std::size_t first, std::size_t count) {
        encoder.reset();
        loaded.clear();
        first_loaded = first;
        for (std::size_t i{first}; i < first + count; ++i) {
            loaded.push_back(std::make_unique<cujpegxl::tools::NvencFrame>(
                cujpegxl::tools::read_input(options.bench.files[i],
                                            DeviceImage::packed_bytes(options)),
                options.bench.width, options.bench.height));
        }
    }};
    const auto start_stream{[&] {
        encoder.reset();
        encoder = std::make_unique<NvencEncoder>(nvenc, loaded);
    }};
    const cujpegxl::tools::Encode encode_frame{
        [&](std::size_t input) { return encoder->encode(input - first_loaded); }};

    if (!inter) {
        load(0, options.bench.files.size());
        start_stream();
        return options.bench.save_dir
                   ? cujpegxl::tools::save_encodes(options.bench, settings, extension, encode_frame)
                   : nlohmann::json::array({cujpegxl::tools::timing_row(
                         options.bench, settings,
                         cujpegxl::tools::measure_sequential(options.bench, encode_frame))});
    }

    const std::size_t frames{static_cast<std::size_t>(
        options.sequence_frames.value_or(static_cast<std::int64_t>(options.bench.files.size())))};
    if (options.bench.save_dir) {
        std::vector<std::uint8_t> stream;
        const cujpegxl::tools::Encode encode_sequence{[&](std::size_t first) -> Bitstream {
            load(first, frames);
            start_stream();
            stream.clear();
            for (std::size_t i{first}; i < first + frames; ++i) {
                const Bitstream frame{encode_frame(i)};
                stream.insert(stream.end(), frame.data, frame.data + frame.size);
            }
            return {stream.data(), stream.size()};
        }};
        return cujpegxl::tools::save_encodes(options.bench, settings, extension, encode_sequence,
                                             frames);
    }
    const cujpegxl::tools::SequenceLayout layout{
        .frames = frames, .warmup = static_cast<std::size_t>(options.sequence_warmup.value_or(0))};
    nlohmann::json row_settings = settings;
    row_settings.update({{"sequence_frames", layout.frames}, {"sequence_warmup", layout.warmup}});
    return nlohmann::json::array({cujpegxl::tools::timing_row(
        options.bench, row_settings,
        cujpegxl::tools::measure_sequences(
            options.bench, layout, [&](std::size_t first) { load(first, frames); }, start_stream,
            encode_frame))});
}

nlohmann::json run_codec(const Options& options, nlohmann::json& metadata) {
    if (options.bench.codec == "nvjpeg") {
        return run_nvjpeg(options);
    }
    if (options.bench.codec == "nvjpeg2000") {
        return run_nvjpeg2000(options);
    }
    if (is_nvenc(options.bench.codec)) {
        return run_nvenc(options);
    }
    return run_cujpegxl(options, metadata);
}

void print_capture_commands(const cujpegxl::tools::BenchOptions& options) {
    std::printf("\nCapture a detailed profile with:\n");
    for (const char* profiler :
         {"nsys profile --trace=cuda,nvtx --stats=true", "ncu --set full --kernel-name regex:.*"}) {
        std::printf("  %s ./encode_bench --codec=cujpegxl --dims=%ux%u --profile %s\n", profiler,
                    options.width, options.height, options.files.front().c_str());
    }
}

int run(const std::vector<std::string>& command) {
    Options options{};
    parse_options({command.begin() + 1, command.end()}, options);
    if (options.bench.help) {
        std::printf("%s%s", USAGE, cujpegxl::tools::COMMON_OPTIONS_USAGE);
        return 0;
    }

    const std::int32_t device{static_cast<std::int32_t>(options.bench.device.value_or(0))};
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    nlohmann::json metadata = cujpegxl::tools::run_metadata("encode_bench", command);
    metadata["gpu"] = cujpegxl::tools::gpu_metadata(device);
    metadata["libraries"]["nvjpeg"] = cujpegxl::tools::nvjpeg_version();
    metadata["libraries"]["nvjpeg2000"] = cujpegxl::tools::nvjpeg2000_version();
    metadata["libraries"]["video_codec_sdk"] = cujpegxl::tools::video_codec_sdk_version();
    metadata["dataset"] =
        cujpegxl::tools::dataset_metadata(options.bench.dataset, options.bench.files);

    std::printf("encode_bench: %s, %zu images of %ux%u\n", options.bench.codec.c_str(),
                options.bench.files.size(), options.bench.width, options.bench.height);
    const nlohmann::json rows = run_codec(options, metadata);
    if (options.profile) {
        print_capture_commands(options.bench);
    }
    cujpegxl::tools::write_run_document({{"metadata", metadata}, {"rows", rows}},
                                        options.bench.output);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run({argv, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "encode_bench: %s\n", error.what());
        return 1;
    }
}
