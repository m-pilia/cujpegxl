// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Converts a raw image file to planar float32 XYB through the front end's
// source. The file holds the format's planes one after another, each with
// tightly packed rows.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "dump_io.h"
#include "input_format.h"
#include "xyb.h"

namespace {

template <typename T, std::size_t N>
std::optional<T> parse(std::string_view name,
                       const std::array<std::pair<std::string_view, T>, N>& names) {
    for (const auto& [candidate, value] : names) {
        if (name == candidate) {
            return value;
        }
    }
    return std::nullopt;
}

constexpr std::array<std::pair<std::string_view, cujpegxl::InputFormat>, 8> FORMAT_NAMES{{
    {"nv12", cujpegxl::InputFormat::NV12},
    {"nv21", cujpegxl::InputFormat::NV21},
    {"uyvy", cujpegxl::InputFormat::UYVY},
    {"yuyv", cujpegxl::InputFormat::YUYV},
    {"rgb8", cujpegxl::InputFormat::RGB8},
    {"bgr8", cujpegxl::InputFormat::BGR8},
    {"rgba8", cujpegxl::InputFormat::RGBA8},
    {"bgra8", cujpegxl::InputFormat::BGRA8},
}};

constexpr std::array<std::pair<std::string_view, cujpegxl::YcbcrMatrix>, 2> MATRIX_NAMES{{
    {"bt709", cujpegxl::YcbcrMatrix::BT709},
    {"bt601", cujpegxl::YcbcrMatrix::BT601},
}};

constexpr std::array<std::pair<std::string_view, cujpegxl::YcbcrRange>, 2> RANGE_NAMES{{
    {"full", cujpegxl::YcbcrRange::FULL},
    {"limited", cujpegxl::YcbcrRange::LIMITED},
}};

constexpr std::array<std::pair<std::string_view, cujpegxl::ChromaSiting>, 2> SITING_NAMES{{
    {"center", cujpegxl::ChromaSiting::CENTER},
    {"left", cujpegxl::ChromaSiting::LEFT},
}};

}  // namespace

int run_xyb_dump(int argc, char** argv) {
    if (argc != 10 || std::strcmp(argv[1], "dump") != 0) {
        std::fprintf(stderr,
                     "usage: %s dump <nv12|nv21|uyvy|yuyv|rgb8|bgr8|rgba8|bgra8> <bt709|bt601> "
                     "<full|limited> <center|left> <width> <height> <in_raw> <out_xyb_f32>\n",
                     argv[0]);
        return 2;
    }
    const std::optional<cujpegxl::InputFormat> format{parse(argv[2], FORMAT_NAMES)};
    const std::optional<cujpegxl::YcbcrMatrix> matrix{parse(argv[3], MATRIX_NAMES)};
    const std::optional<cujpegxl::YcbcrRange> range{parse(argv[4], RANGE_NAMES)};
    const std::optional<cujpegxl::ChromaSiting> siting{parse(argv[5], SITING_NAMES)};
    if (!format || !matrix || !range || !siting) {
        std::fprintf(stderr, "dump: unknown format or colour description\n");
        return 2;
    }
    cujpegxl::InputImage image{.format = *format,
                               .width = std::strtoull(argv[6], nullptr, 10),
                               .height = std::strtoull(argv[7], nullptr, 10),
                               .matrix = *matrix,
                               .range = *range,
                               .siting = *siting};
    const cujpegxl::FormatInfo& info{cujpegxl::format_info(*format)};
    std::size_t file_size{0};
    for (std::size_t p{0}; p < info.plane_count; ++p) {
        file_size += cujpegxl::row_bytes(info.planes[p], image.width) *
                     cujpegxl::plane_rows(info.planes[p], image.height);
    }
    std::vector<std::uint8_t> raw{};
    if (!cujpegxl::read_raw(argv[8], file_size, &raw)) {
        std::fprintf(stderr, "dump: %s is not a %zux%zu %s image\n", argv[8], image.width,
                     image.height, argv[2]);
        return 1;
    }

    // Pitched allocations meet every format's plane alignment.
    std::array<void*, 2> planes{};
    const std::uint8_t* at{raw.data()};
    for (std::size_t p{0}; p < info.plane_count; ++p) {
        const std::size_t row{cujpegxl::row_bytes(info.planes[p], image.width)};
        const std::size_t rows{cujpegxl::plane_rows(info.planes[p], image.height)};
        if (cudaMallocPitch(&planes[p], &image.pitches[p], row, rows) != cudaSuccess ||
            cudaMemcpy2D(planes[p], image.pitches[p], at, row, row, rows, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            std::fprintf(stderr, "dump: upload failed\n");
            return 1;
        }
        image.planes[p] = static_cast<const std::uint8_t*>(planes[p]);
        at += row * rows;
    }
    const std::size_t samples{image.width * image.height};
    float* d_xyb{nullptr};
    if (cudaMalloc(&d_xyb, 3 * samples * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "dump: cudaMalloc failed\n");
        return 1;
    }
    if (!cujpegxl::image_to_xyb(image, d_xyb)) {
        std::fprintf(stderr, "dump: image_to_xyb failed\n");
        return 1;
    }

    std::vector<float> xyb(3 * samples);
    cudaMemcpy(xyb.data(), d_xyb, xyb.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (void* plane : planes) {
        cudaFree(plane);
    }
    cudaFree(d_xyb);

    if (!cujpegxl::write_raw(argv[9], xyb.data(), xyb.size())) {
        std::fprintf(stderr, "dump: cannot write %s\n", argv[9]);
        return 1;
    }
    return 0;
}
