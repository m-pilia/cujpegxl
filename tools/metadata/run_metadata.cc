// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/run_metadata.h"

#include <sys/utsname.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "tools/metadata/build_stamp.h"
#include "tools/metadata/gpu_info.h"
#include "tools/metadata/sha256.h"

namespace cujpegxl::tools {
namespace {

constexpr std::int32_t SCHEMA_VERSION{1};
constexpr const char* ISO_8601_UTC{"%Y-%m-%dT%H:%M:%SZ"};
constexpr const char* FILE_NAME_UTC{"%Y%m%dT%H%M%SZ"};

std::string utc_now(const char* format) {
    const std::time_t now{std::time(nullptr)};
    std::tm utc{};
    gmtime_r(&now, &utc);
    std::array<char, 32> text{};
    std::strftime(text.data(), text.size(), format, &utc);
    return text.data();
}

template <typename T>
nlohmann::json optional_json(const std::optional<T>& value) {
    return value ? nlohmann::json(*value) : nlohmann::json(nullptr);
}

std::string_view trim(std::string_view text) {
    constexpr std::string_view WHITESPACE{" \t\r\n"};
    const std::size_t first{text.find_first_not_of(WHITESPACE)};
    if (first == std::string_view::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(WHITESPACE) - first + 1);
}

std::optional<std::string> read_first_line(const std::filesystem::path& path) {
    std::ifstream file{path};
    std::string line;
    if (!std::getline(file, line)) {
        return std::nullopt;
    }
    return std::string{trim(line)};
}

// The value of the first "key <separator> value" line of `path` with `key`.
std::optional<std::string> find_value(const std::filesystem::path& path, std::string_view key,
                                      char separator) {
    std::ifstream file{path};
    for (std::string line; std::getline(file, line);) {
        const std::size_t split{line.find(separator)};
        if (split != std::string::npos && trim(std::string_view{line}.substr(0, split)) == key) {
            return std::string{trim(std::string_view{line}.substr(split + 1))};
        }
    }
    return std::nullopt;
}

std::int64_t read_integer(const std::filesystem::path& path) {
    const std::optional<std::string> line{read_first_line(path)};
    if (!line) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return std::stoll(*line);
}

std::optional<std::string> first_output_line(const char* command) {
    const std::unique_ptr<FILE, decltype(&pclose)> pipe{popen(command, "r"), pclose};
    std::array<char, 256> line{};
    if (!pipe || std::fgets(line.data(), static_cast<int>(line.size()), pipe.get()) == nullptr) {
        return std::nullopt;
    }
    return std::string{trim(line.data())};
}

nlohmann::json build_metadata() {
    nlohmann::json stamp(nlohmann::json::value_t::object);
    std::istringstream lines{std::string{build_stamp_status()}};
    for (std::string line; std::getline(lines, line);) {
        const std::size_t split{line.find(' ')};
        stamp[line.substr(0, split)] =
            split == std::string::npos ? std::string{} : line.substr(split + 1);
    }
    if (stamp.empty()) {
        std::fprintf(stderr,
                     "warning: unstamped build, the run metadata records no commit or source "
                     "tree (build with --config=stamp)\n");
        stamp = nullptr;
    }
    return {{"cujpegxl_version", CUJPEGXL_VERSION}, {"stamp", stamp}};
}

nlohmann::json cpu_metadata() {
    constexpr const char* CPUINFO{"/proc/cpuinfo"};
    std::optional<std::string> model{find_value(CPUINFO, "model name", ':')};
    if (!model) {
        // Arm kernels name no model, only the implementer and part codes.
        const std::optional<std::string> implementer{find_value(CPUINFO, "CPU implementer", ':')};
        const std::optional<std::string> part{find_value(CPUINFO, "CPU part", ':')};
        if (implementer && part) {
            model = "implementer " + *implementer + " part " + *part;
        }
    }
    return {{"model", optional_json(model)},
            {"hardware_threads", std::thread::hardware_concurrency()}};
}

nlohmann::json clock_metadata(const std::filesystem::path& directory, const char* min_file,
                              const char* max_file, const char* current_file) {
    return {{"min", read_integer(directory / min_file)},
            {"max", read_integer(directory / max_file)},
            {"current", read_integer(directory / current_file)}};
}

std::vector<std::filesystem::path> sorted_entries(const std::filesystem::path& directory) {
    std::vector<std::filesystem::path> entries;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator{directory}) {
        entries.push_back(entry.path());
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

// Clocks are in kHz for the CPU clusters and in Hz for the GPU, as the kernel
// reports them. They count as locked when every minimum equals its maximum.
nlohmann::json jetson_metadata() {
    const std::optional<std::string> l4t{read_first_line("/etc/nv_tegra_release")};
    if (!l4t) {
        return nullptr;
    }
    nlohmann::json cpu_clusters(nlohmann::json::value_t::array);
    for (const std::filesystem::path& policy : sorted_entries("/sys/devices/system/cpu/cpufreq")) {
        if (policy.filename().string().rfind("policy", 0) == 0) {
            nlohmann::json cluster =
                clock_metadata(policy, "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq");
            cluster["cpus"] = optional_json(read_first_line(policy / "related_cpus"));
            cpu_clusters.push_back(cluster);
        }
    }
    nlohmann::json gpu_clock = nullptr;
    for (const std::filesystem::path& device : sorted_entries("/sys/class/devfreq")) {
        if (device.extension() == ".gpu") {
            gpu_clock = clock_metadata(device, "min_freq", "max_freq", "cur_freq");
        }
    }
    const auto locked{[](const nlohmann::json& clock) { return clock["min"] == clock["max"]; }};
    const bool clocks_locked{!cpu_clusters.empty() && !gpu_clock.is_null() && locked(gpu_clock) &&
                             std::all_of(cpu_clusters.begin(), cpu_clusters.end(), locked)};
    std::optional<std::string> power_mode{first_output_line("nvpmodel -q 2>/dev/null")};
    if (power_mode) {
        power_mode = power_mode->substr(power_mode->rfind(':') + 1);
        power_mode = std::string{trim(*power_mode)};
    }
    return {{"l4t", *l4t},
            {"power_mode", optional_json(power_mode)},
            {"cpu_clusters_khz", cpu_clusters},
            {"gpu_clock_hz", gpu_clock},
            {"clocks_locked", clocks_locked}};
}

std::string cuda_version(std::int32_t encoded) {
    return std::to_string(encoded / 1000) + "." + std::to_string(encoded % 1000 / 10);
}

}  // namespace

nlohmann::json run_metadata(std::string_view tool, const std::vector<std::string>& command) {
    utsname system{};
    if (uname(&system) != 0) {
        throw std::runtime_error("uname failed");
    }
    std::optional<std::string> os_name{find_value("/etc/os-release", "PRETTY_NAME", '=')};
    if (os_name) {
        os_name->erase(std::remove(os_name->begin(), os_name->end(), '"'), os_name->end());
    }
    return {
        {"tool", tool},
        {"schema_version", SCHEMA_VERSION},
        {"build", build_metadata()},
        {"command", command},
        {"host", system.nodename},
        {"os",
         {{"name", optional_json(os_name)},
          {"kernel", system.release},
          {"machine", system.machine}}},
        {"cpu", cpu_metadata()},
        {"jetson", jetson_metadata()},
        {"libraries", {{"cujpegxl", CUJPEGXL_VERSION}}},
        {"start_time", utc_now(ISO_8601_UTC)},
    };
}

nlohmann::json gpu_metadata(std::int32_t device) {
    const GpuInfo info{query_gpu_info(device)};
    return {
        {"device", device},
        {"name", info.name},
        {"compute_capability", std::to_string(info.compute_capability_major) + "." +
                                   std::to_string(info.compute_capability_minor)},
        {"driver_cuda_version", cuda_version(info.driver_cuda_version)},
        {"runtime_cuda_version", cuda_version(info.runtime_cuda_version)},
        // Absent on Jetson and under WSL2.
        {"driver", optional_json(read_first_line("/proc/driver/nvidia/version"))},
    };
}

nlohmann::json file_manifest(const std::vector<std::string>& paths) {
    nlohmann::json manifest(nlohmann::json::value_t::array);
    for (const std::string& path : paths) {
        std::ifstream file{path, std::ios::binary};
        if (!file) {
            throw std::runtime_error("cannot open " + path);
        }
        manifest.push_back({{"path", path},
                            {"bytes", std::filesystem::file_size(path)},
                            {"sha256", sha256_hex(file)}});
    }
    return manifest;
}

nlohmann::json dataset_metadata(const std::optional<std::string>& name,
                                const std::vector<std::string>& paths) {
    return {{"name", optional_json(name)}, {"files", file_manifest(paths)}};
}

std::string resolve_invocation_path(const std::string& path) {
    if (std::filesystem::path{path}.is_absolute()) {
        return path;
    }
    const char* invocation_directory{std::getenv("BUILD_WORKING_DIRECTORY")};
    return ((invocation_directory != nullptr ? std::filesystem::path{invocation_directory}
                                             : std::filesystem::current_path()) /
            path)
        .string();
}

std::string write_run_document(nlohmann::json document, const std::optional<std::string>& output) {
    nlohmann::json& metadata{document.at("metadata")};
    metadata["end_time"] = utc_now(ISO_8601_UTC);
    const std::string path{resolve_invocation_path(
        output ? *output
               : metadata.at("tool").get<std::string>() + "-" + utc_now(FILE_NAME_UTC) + ".json")};
    std::ofstream file{path};
    file << document.dump(2) << '\n';
    file.close();
    if (!file) {
        throw std::runtime_error("cannot write " + path);
    }
    std::fprintf(stderr, "wrote %s\n", path.c_str());
    return path;
}

}  // namespace cujpegxl::tools
