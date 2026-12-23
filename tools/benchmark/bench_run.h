// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tools/benchmark/bench_options.h"
#include "tools/benchmark/bitstream.h"

namespace cujpegxl::tools {

// Encodes the input file of the given index and returns its complete bitstream
// in host memory, valid until the next call.
using Encode = std::function<Bitstream(std::size_t input)>;

struct EncodeSample {
    std::size_t input;
    // From the submission of the input to its complete bitstream.
    double latency_us;
    std::size_t bytes;
    // Since the completion of the previous encode, for encodes that overlap.
    std::optional<double> interval_us;
};

struct Measurement {
    std::size_t warmup{0};
    std::vector<EncodeSample> samples;
    // CPU time of all threads of the process over the timed encodes.
    double cpu_us{0.0};
};

double process_cpu_us();

// The bytes of a file; throws std::runtime_error unless it has `expected_size`.
std::vector<std::uint8_t> read_input(const std::string& path, std::size_t expected_size);

// Starts each encode after the previous one has completed, cycling over the
// input files.
Measurement measure_sequential(const BenchOptions& options, const Encode& encode);

// Consecutive input files that are encoded as one video stream each.
struct SequenceLayout {
    std::size_t frames;
    // Untimed encodes of the first frames of a sequence, as a stream of their own,
    // before its timed encodes.
    std::size_t warmup;
};

// Makes the `frames` input files that start at index `first` available to the
// encodes that follow, in place of those loaded before.
using LoadSequence = std::function<void(std::size_t first)>;
// Makes the next encode the first of a new stream.
using StartStream = std::function<void()>;

// Encodes streams of the first sequence for the warmup length of `options`, then
// times one stream of every sequence. Neither loading nor starting a stream is
// timed.
Measurement measure_sequences(const BenchOptions& options, const SequenceLayout& layout,
                              const LoadSequence& load, const StartStream& start_stream,
                              const Encode& encode);

// Prints the statistics of `measurement` and returns its run document row,
// `settings` included. The time per encode is the interval between completions
// where the samples have one, the latency otherwise. The row's "encodes" name
// their input by its index in the files of the document's dataset.
nlohmann::json timing_row(const BenchOptions& options, const nlohmann::json& settings,
                          const Measurement& measurement);

// Encodes each input file once into the --save-dir directory, every
// `frames_per_file` consecutive ones into one bitstream, for which `encode` gets
// the index of the first. Returns a run document row per bitstream, `settings`
// included, whose "file" is relative to that directory and whose "input" is that
// index; "frames" is given if there are several. The files are named after their
// first input, codec and settings, so that several runs can share a directory;
// throws std::runtime_error if two would have the same name.
nlohmann::json save_encodes(const BenchOptions& options, const nlohmann::json& settings,
                            const std::string& extension, const Encode& encode,
                            std::size_t frames_per_file = 1);

}  // namespace cujpegxl::tools
