// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python bindings over the run documents; JSON values cross as text.

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tools/metadata/run_metadata.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(pyrunmetadata, m) {
    m.doc() = "Run metadata and run documents of the tools";
    m.def(
        "run_metadata",
        [](const std::string& tool, const std::vector<std::string>& command) {
            return cujpegxl::tools::run_metadata(tool, command).dump();
        },
        "tool"_a, "command"_a);
    m.def(
        "gpu_metadata",
        [](std::int32_t device) { return cujpegxl::tools::gpu_metadata(device).dump(); },
        "device"_a);
    m.def(
        "file_manifest",
        [](const std::vector<std::string>& paths) {
            return cujpegxl::tools::file_manifest(paths).dump();
        },
        "paths"_a);
    m.def(
        "dataset_metadata",
        [](const std::optional<std::string>& name, const std::vector<std::string>& paths) {
            return cujpegxl::tools::dataset_metadata(name, paths).dump();
        },
        "name"_a, "paths"_a);
    m.def("resolve_invocation_path", &cujpegxl::tools::resolve_invocation_path, "path"_a);
    m.def(
        "write_run_document",
        [](const std::string& document, const std::optional<std::string>& output) {
            return cujpegxl::tools::write_run_document(nlohmann::json::parse(document), output);
        },
        "document"_a, "output"_a);
}
