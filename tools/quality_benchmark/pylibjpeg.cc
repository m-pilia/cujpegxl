// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>

#include <array>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Needs the declarations of <cstdio>.
#include <jpeglib.h>

#define STRINGIFY(value) #value
#define EXPAND_AND_STRINGIFY(value) STRINGIFY(value)

namespace nb = nanobind;
using namespace nb::literals;

namespace {

constexpr std::size_t COMPONENTS{3};

using PlaneArray = nb::ndarray<nb::numpy, std::uint8_t, nb::shape<-1, -1>>;

struct Plane {
    std::size_t width{0};
    std::size_t height{0};
    std::vector<std::uint8_t> samples;
};

struct ErrorHandler {
    jpeg_error_mgr manager;
    std::jmp_buf jump;
    std::array<char, JMSG_LENGTH_MAX> message;
};

[[noreturn]] void leave_libjpeg(j_common_ptr info) {
    ErrorHandler& handler{*reinterpret_cast<ErrorHandler*>(info->err)};
    info->err->format_message(info, handler.message.data());
    std::longjmp(handler.jump, 1);
}

// libjpeg reports errors with a longjmp to `handler.jump`, which skips the
// destructors of the frames in between: the functions below that call it own
// nothing.

bool read_header(jpeg_decompress_struct& info, ErrorHandler& handler, const std::uint8_t* jpeg,
                 std::size_t size) {
    if (setjmp(handler.jump) != 0) {
        return false;
    }
    jpeg_create_decompress(&info);
    jpeg_mem_src(&info, jpeg, size);
    jpeg_read_header(&info, TRUE);
    return true;
}

bool start(jpeg_decompress_struct& info, ErrorHandler& handler) {
    if (setjmp(handler.jump) != 0) {
        return false;
    }
    info.raw_data_out = TRUE;
    info.out_color_space = info.jpeg_color_space;
    jpeg_start_decompress(&info);
    return true;
}

bool read_rows(jpeg_decompress_struct& info, ErrorHandler& handler, JSAMPIMAGE rows) {
    if (setjmp(handler.jump) != 0) {
        return false;
    }
    jpeg_read_raw_data(&info, rows, 2 * DCTSIZE);
    return true;
}

bool is_420(const jpeg_decompress_struct& info) {
    if (info.num_components != static_cast<int>(COMPONENTS)) {
        return false;
    }
    const jpeg_component_info* const c{info.comp_info};
    return c[0].h_samp_factor == 2 && c[0].v_samp_factor == 2 && c[1].h_samp_factor == 1 &&
           c[1].v_samp_factor == 1 && c[2].h_samp_factor == 1 && c[2].v_samp_factor == 1;
}

std::array<Plane, COMPONENTS> decode_planes(const std::uint8_t* jpeg, std::size_t size) {
    ErrorHandler handler{};
    jpeg_decompress_struct info{};
    info.err = jpeg_std_error(&handler.manager);
    handler.manager.error_exit = leave_libjpeg;
    const std::unique_ptr<jpeg_decompress_struct, decltype(&jpeg_destroy_decompress)> guard{
        &info, jpeg_destroy_decompress};
    const auto check{[&](bool succeeded) {
        if (!succeeded) {
            throw std::runtime_error(std::string("libjpeg-turbo: ") + handler.message.data());
        }
    }};

    check(read_header(info, handler, jpeg, size));
    if (!is_420(info)) {
        throw std::invalid_argument("the JPEG is not 4:2:0");
    }
    check(start(info, handler));

    // libjpeg writes whole blocks, beyond the edges of the image.
    std::array<Plane, COMPONENTS> planes{};
    std::array<std::vector<std::uint8_t>, COMPONENTS> blocks{};
    std::array<std::array<JSAMPROW, 2 * DCTSIZE>, COMPONENTS> rows{};
    std::array<JSAMPARRAY, COMPONENTS> row_arrays{};
    for (std::size_t c{0}; c < COMPONENTS; ++c) {
        const jpeg_component_info& component{info.comp_info[c]};
        planes[c].width = component.downsampled_width;
        planes[c].height = component.downsampled_height;
        const std::size_t stride{static_cast<std::size_t>(component.width_in_blocks) * DCTSIZE};
        const std::size_t block_rows{static_cast<std::size_t>(component.v_samp_factor) * DCTSIZE};
        blocks[c].resize(stride * block_rows);
        for (std::size_t y{0}; y < block_rows; ++y) {
            rows[c][y] = blocks[c].data() + y * stride;
        }
        row_arrays[c] = rows[c].data();
    }
    while (info.output_scanline < info.output_height) {
        check(read_rows(info, handler, row_arrays.data()));
        for (std::size_t c{0}; c < COMPONENTS; ++c) {
            Plane& plane{planes[c]};
            const std::size_t block_rows{static_cast<std::size_t>(info.comp_info[c].v_samp_factor) *
                                         DCTSIZE};
            for (std::size_t y{0};
                 y < block_rows && plane.samples.size() < plane.width * plane.height; ++y) {
                plane.samples.insert(plane.samples.end(), rows[c][y], rows[c][y] + plane.width);
            }
        }
    }
    // Corrupt or truncated data is only a warning to libjpeg, which makes up the
    // missing samples.
    if (handler.manager.num_warnings != 0) {
        throw std::runtime_error("libjpeg-turbo: corrupt JPEG data");
    }
    return planes;
}

PlaneArray to_array(Plane&& plane) {
    auto samples{std::make_unique<std::vector<std::uint8_t>>(std::move(plane.samples))};
    std::uint8_t* const data{samples->data()};
    const nb::capsule owner{samples.get(), [](void* owned) noexcept {
                                delete static_cast<std::vector<std::uint8_t>*>(owned);
                            }};
    samples.release();
    return PlaneArray{data, {plane.height, plane.width}, owner};
}

std::array<PlaneArray, COMPONENTS> decode_420(const nb::bytes& jpeg) {
    auto [luma, cb, cr]{decode_planes(static_cast<const std::uint8_t*>(jpeg.data()), jpeg.size())};
    return {to_array(std::move(luma)), to_array(std::move(cb)), to_array(std::move(cr))};
}

}  // namespace

NB_MODULE(pylibjpeg, m) {
    m.doc() = "libjpeg-turbo decoding for the quality benchmark";
    m.def("decode_420", &decode_420, "jpeg"_a,
          "The Y, Cb and Cr samples as stored: no chroma upsampling, no colour conversion.");
    m.def("version", [] { return std::string{EXPAND_AND_STRINGIFY(LIBJPEG_TURBO_VERSION)}; });
}
