// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/bench_options.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace cujpegxl::tools {
namespace {

std::int64_t parse_integer(const std::string& name, const std::string& text, std::int64_t min,
                           std::int64_t max) {
    errno = 0;
    char* end{nullptr};
    const long long value{std::strtoll(text.c_str(), &end, 10)};
    if (errno != 0 || end == text.c_str() || *end != '\0' || value < min || value > max) {
        throw std::invalid_argument(name + " requires an integer in [" + std::to_string(min) +
                                    ", " + std::to_string(max) + "], got: " + text);
    }
    return value;
}

double parse_positive_number(const std::string& name, const std::string& text) {
    errno = 0;
    char* end{nullptr};
    const double value{std::strtod(text.c_str(), &end)};
    if (errno != 0 || end == text.c_str() || *end != '\0' || !(value > 0.0) ||
        !std::isfinite(value)) {
        throw std::invalid_argument(name + " requires a positive number, got: " + text);
    }
    return value;
}

PhaseLength phase_length(const std::optional<double>& min_seconds, std::int64_t encodes) {
    if (min_seconds) {
        return Seconds{*min_seconds};
    }
    return static_cast<std::size_t>(encodes);
}

}  // namespace

const char* const COMMON_OPTIONS_USAGE =
    "  --dims=WxH                  Frame dimensions in pixels (required).\n"
    "  --iterations=N              Timed encodes (default 5).\n"
    "  --min-seconds=F             Instead of --iterations: time whole passes over\n"
    "                              the input files for at least F seconds.\n"
    "  --warmup=N                  Untimed encodes before the timed ones (default 1).\n"
    "  --min-warmup-seconds=F      Instead of --warmup: whole untimed passes over the\n"
    "                              input files for at least F seconds.\n"
    "  --save-dir=DIR              Encode each input file once, untimed, and save the\n"
    "                              bitstreams in DIR (created if missing).\n"
    "  --device=N                  CUDA device ordinal (default 0).\n"
    "  --dataset=NAME              Dataset name recorded in the run document.\n"
    "  --output=PATH               Run document path (default:\n"
    "                              <program>-<UTC time>.json).\n"
    "  -h, --help                  Show this help.\n";

void OptionParser::add(const std::string& name, Handler handler) {
    options_[name] = std::move(handler);
}

void OptionParser::add_integer(const std::string& name, std::optional<std::int64_t>& value,
                               std::int64_t min, std::int64_t max) {
    add(name, [name, &value, min, max](const std::string& text) {
        value = parse_integer(name, text, min, max);
    });
}

void OptionParser::add_positive_number(const std::string& name, std::optional<double>& value) {
    add(name,
        [name, &value](const std::string& text) { value = parse_positive_number(name, text); });
}

void OptionParser::add_string(const std::string& name, std::optional<std::string>& value) {
    add(name, [&value](const std::string& text) { value = text; });
}

void OptionParser::add_flag(const std::string& name, bool& value) {
    flags_[name] = &value;
}

std::vector<std::string> OptionParser::parse(const std::vector<std::string>& args) const {
    std::vector<std::string> positional;
    for (std::size_t i{0}; i < args.size(); ++i) {
        const std::string& arg{args[i]};
        if (arg.empty() || arg[0] != '-') {
            positional.push_back(arg);
            continue;
        }
        if (const auto flag{flags_.find(arg)}; flag != flags_.end()) {
            *flag->second = true;
            continue;
        }
        const std::size_t split{arg.find('=')};
        const auto option{options_.find(arg.substr(0, split))};
        if (option == options_.end()) {
            throw std::invalid_argument("unknown option: " + arg);
        }
        if (split != std::string::npos) {
            option->second(arg.substr(split + 1));
        } else if (i + 1 < args.size()) {
            ++i;
            option->second(args[i]);
        } else {
            throw std::invalid_argument("missing value for " + arg);
        }
    }
    return positional;
}

bool phase_complete(const PhaseLength& length, std::size_t encodes, std::size_t inputs,
                    Seconds elapsed) {
    if (const std::size_t* count{std::get_if<std::size_t>(&length)}) {
        return encodes >= *count;
    }
    return encodes > 0 && encodes % inputs == 0 && elapsed >= std::get<Seconds>(length);
}

void BenchOptions::add_to(OptionParser& parser) {
    parser.add("--codec", [this](const std::string& value) { codec = value; });
    parser.add("--dims", [this](const std::string& value) {
        const std::size_t split{value.find('x')};
        if (split == std::string::npos) {
            throw std::invalid_argument("expected --dims=WxH, got: " + value);
        }
        constexpr std::int64_t MAX_DIMENSION{std::numeric_limits<std::int32_t>::max()};
        width = static_cast<std::uint32_t>(
            parse_integer("--dims", value.substr(0, split), 1, MAX_DIMENSION));
        height = static_cast<std::uint32_t>(
            parse_integer("--dims", value.substr(split + 1), 1, MAX_DIMENSION));
    });
    parser.add_integer("--iterations", iterations, 1);
    parser.add_positive_number("--min-seconds", min_seconds);
    parser.add_integer("--warmup", warmup, 0);
    parser.add_positive_number("--min-warmup-seconds", min_warmup_seconds);
    parser.add_positive_number("--distance", distance);
    parser.add_integer("--device", device, 0);
    parser.add_string("--dataset", dataset);
    parser.add_string("--output", output);
    parser.add_string("--save-dir", save_dir);
    parser.add_flag("--help", help);
    parser.add_flag("-h", help);
}

void BenchOptions::validate() const {
    if (width == 0) {
        throw std::invalid_argument("--dims=WxH is required");
    }
    if (files.empty()) {
        throw std::invalid_argument("at least one input file is required");
    }
    if (iterations && min_seconds) {
        throw std::invalid_argument("--iterations and --min-seconds are mutually exclusive");
    }
    if (warmup && min_warmup_seconds) {
        throw std::invalid_argument("--warmup and --min-warmup-seconds are mutually exclusive");
    }
    if (save_dir && (iterations || min_seconds || warmup || min_warmup_seconds)) {
        throw std::invalid_argument("--save-dir encodes are not timed: it takes no run length");
    }
}

PhaseLength BenchOptions::timed_length() const {
    return phase_length(min_seconds, iterations.value_or(5));
}

PhaseLength BenchOptions::warmup_length() const {
    return phase_length(min_warmup_seconds, warmup.value_or(1));
}

}  // namespace cujpegxl::tools
