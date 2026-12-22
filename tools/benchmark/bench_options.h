// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cujpegxl::tools {

// Parses `--name=value`, `--name value` and `--flag` arguments. Invalid
// arguments throw std::invalid_argument.
class OptionParser {
public:
    using Handler = std::function<void(const std::string& value)>;

    void add(const std::string& name, Handler handler);
    void add_integer(const std::string& name, std::optional<std::int64_t>& value, std::int64_t min,
                     std::int64_t max = std::numeric_limits<std::int32_t>::max());
    void add_positive_number(const std::string& name, std::optional<double>& value);
    void add_string(const std::string& name, std::optional<std::string>& value);
    void add_flag(const std::string& name, bool& value);

    // Returns the positional arguments.
    std::vector<std::string> parse(const std::vector<std::string>& args) const;

private:
    std::map<std::string, Handler> options_;
    std::map<std::string, bool*> flags_;
};

using Seconds = std::chrono::duration<double>;

// A number of encodes, or a least duration that is rounded up to whole passes
// over the inputs.
using PhaseLength = std::variant<std::size_t, Seconds>;

bool phase_complete(const PhaseLength& length, std::size_t encodes, std::size_t inputs,
                    Seconds elapsed);

// The options common to the benchmark programs.
struct BenchOptions {
    std::string codec;
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::optional<std::int64_t> iterations;
    std::optional<std::int64_t> warmup;
    std::optional<double> min_seconds;
    std::optional<double> min_warmup_seconds;
    std::optional<double> distance;
    std::optional<std::int64_t> device;
    std::optional<std::string> dataset;
    std::optional<std::string> output;
    std::optional<std::string> save_dir;
    bool help{false};
    std::vector<std::string> files;

    void add_to(OptionParser& parser);
    // Throws std::invalid_argument for missing, invalid or conflicting options.
    void validate() const;

    PhaseLength timed_length() const;
    PhaseLength warmup_length() const;
};

extern const char* const COMMON_OPTIONS_USAGE;

}  // namespace cujpegxl::tools
