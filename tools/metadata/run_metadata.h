// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Run documents: every tool writes one JSON document per run, a "metadata"
// object next to its results. The metadata identifies the build, the command,
// the machine and its state, and the inputs, so that a result can be traced and
// compared across platforms.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace cujpegxl::tools {

// The metadata common to every tool: schema version, build stamp, command,
// host, OS, CPU, Jetson power and clock state, and the start time. Warns on
// stderr when the build is not stamped. Tools add their own fields ("gpu",
// "dataset", "threads", entries of "libraries").
nlohmann::json run_metadata(std::string_view tool, const std::vector<std::string>& command);

nlohmann::json gpu_metadata(std::int32_t device);

// Path, size and SHA-256 of each file.
nlohmann::json file_manifest(const std::vector<std::string>& paths);

// The name (null if none) and the file manifest of the input dataset.
nlohmann::json dataset_metadata(const std::optional<std::string>& name,
                                const std::vector<std::string>& paths);

// Relative paths resolve against the directory `bazel run` was invoked from (the
// working directory otherwise).
std::string resolve_invocation_path(const std::string& path);

// Sets the end time of `document`'s metadata and writes it to `output`, or to
// <tool>-<UTC time>.json if none, resolved with resolve_invocation_path. Returns
// the path written and prints it on stderr.
std::string write_run_document(nlohmann::json document, const std::optional<std::string>& output);

}  // namespace cujpegxl::tools
