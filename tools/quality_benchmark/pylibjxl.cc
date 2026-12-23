// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Testonly Python bindings over libjxl for the quality benchmark: JXL
// encode/decode through the public C API.

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include <jxl/color_encoding.h>
#include <jxl/decode.h>
#include <jxl/encode.h>
#include <jxl/thread_parallel_runner.h>
#include <jxl/types.h>

#include "tools/metadata/libjxl_version.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

struct Planes {
    std::uint32_t width{0};
    std::uint32_t height{0};
    const std::uint8_t* rgb{nullptr};
};

using RgbImage =
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu>;
using DecodedImage = nb::ndarray<nb::numpy, std::uint8_t, nb::shape<-1, -1, 3>>;

Planes take_rgb(const RgbImage& image) {
    return Planes{static_cast<std::uint32_t>(image.shape(1)),
                  static_cast<std::uint32_t>(image.shape(0)), image.data()};
}

nb::bytes encode_jxl(const RgbImage& rgb, float distance, std::int32_t effort) {
    const Planes p{take_rgb(rgb)};
    JxlEncoder* enc{JxlEncoderCreate(nullptr)};
    if (enc == nullptr) {
        throw std::runtime_error("JxlEncoderCreate failed");
    }
    struct EncoderGuard {
        JxlEncoder* e;
        void* runner;
        ~EncoderGuard() {
            JxlEncoderDestroy(e);
            if (runner != nullptr) {
                JxlThreadParallelRunnerDestroy(runner);
            }
        }
    } guard{enc, nullptr};

    guard.runner =
        JxlThreadParallelRunnerCreate(nullptr, JxlThreadParallelRunnerDefaultNumWorkerThreads());
    if (guard.runner == nullptr) {
        throw std::runtime_error("JxlThreadParallelRunnerCreate failed");
    }
    if (JxlEncoderSetParallelRunner(enc, JxlThreadParallelRunner, guard.runner) !=
        JXL_ENC_SUCCESS) {
        throw std::runtime_error("JxlEncoderSetParallelRunner failed");
    }

    JxlBasicInfo info;
    JxlEncoderInitBasicInfo(&info);
    info.xsize = p.width;
    info.ysize = p.height;
    info.bits_per_sample = 8;
    info.exponent_bits_per_sample = 0;
    info.num_color_channels = 3;
    info.uses_original_profile = JXL_FALSE;
    if (JxlEncoderSetBasicInfo(enc, &info) != JXL_ENC_SUCCESS) {
        throw std::runtime_error("JxlEncoderSetBasicInfo failed");
    }
    JxlColorEncoding color;
    JxlColorEncodingSetToSRGB(&color, JXL_FALSE);
    if (JxlEncoderSetColorEncoding(enc, &color) != JXL_ENC_SUCCESS) {
        throw std::runtime_error("JxlEncoderSetColorEncoding failed");
    }
    JxlEncoderFrameSettings* fs{JxlEncoderFrameSettingsCreate(enc, nullptr)};
    if (JxlEncoderFrameSettingsSetOption(fs, JXL_ENC_FRAME_SETTING_EFFORT, effort) !=
        JXL_ENC_SUCCESS) {
        throw std::runtime_error("JxlEncoderFrameSettingsSetOption failed");
    }
    if (JxlEncoderSetFrameDistance(fs, distance) != JXL_ENC_SUCCESS) {
        throw std::runtime_error("JxlEncoderSetFrameDistance failed");
    }
    JxlPixelFormat pixfmt{3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
    if (JxlEncoderAddImageFrame(fs, &pixfmt, p.rgb,
                                static_cast<std::size_t>(p.width) * p.height * 3) !=
        JXL_ENC_SUCCESS) {
        throw std::runtime_error("JxlEncoderAddImageFrame failed");
    }
    JxlEncoderCloseInput(enc);

    std::vector<std::uint8_t> out{};
    std::array<std::uint8_t, 1 << 16> buf{};
    for (;;) {
        std::uint8_t* next{buf.data()};
        std::size_t avail{buf.size()};
        const JxlEncoderStatus status{JxlEncoderProcessOutput(enc, &next, &avail)};
        const std::size_t written{buf.size() - avail};
        out.insert(out.end(), buf.data(), buf.data() + written);
        if (status == JXL_ENC_SUCCESS) {
            break;
        }
        if (status != JXL_ENC_NEED_MORE_OUTPUT) {
            throw std::runtime_error("JxlEncoderProcessOutput failed");
        }
    }
    return nb::bytes(out.data(), out.size());
}

DecodedImage decode_jxl(const nb::bytes& data) {
    JxlDecoder* dec{JxlDecoderCreate(nullptr)};
    if (dec == nullptr) {
        throw std::runtime_error("JxlDecoderCreate failed");
    }
    struct DecoderGuard {
        JxlDecoder* d;
        ~DecoderGuard() { JxlDecoderDestroy(d); }
    } guard{dec};

    if (JxlDecoderSubscribeEvents(dec, JXL_DEC_BASIC_INFO | JXL_DEC_COLOR_ENCODING |
                                           JXL_DEC_FULL_IMAGE) != JXL_DEC_SUCCESS) {
        throw std::runtime_error("JxlDecoderSubscribeEvents failed");
    }
    JxlDecoderSetInput(dec, static_cast<const std::uint8_t*>(data.data()), data.size());
    JxlDecoderCloseInput(dec);

    JxlPixelFormat pixfmt{3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
    std::uint32_t width{0};
    std::uint32_t height{0};
    auto pixels{std::make_unique<std::vector<std::uint8_t>>()};
    for (;;) {
        const JxlDecoderStatus status{JxlDecoderProcessInput(dec)};
        if (status == JXL_DEC_SUCCESS) {
            break;
        }
        if (status == JXL_DEC_ERROR) {
            throw std::runtime_error("jxl decode error");
        }
        if (status == JXL_DEC_BASIC_INFO) {
            JxlBasicInfo info;
            JxlDecoderGetBasicInfo(dec, &info);
            width = info.xsize;
            height = info.ysize;
            std::size_t size{0};
            if (JxlDecoderImageOutBufferSize(dec, &pixfmt, &size) != JXL_DEC_SUCCESS) {
                throw std::runtime_error("JxlDecoderImageOutBufferSize failed");
            }
            pixels->resize(size);
            if (JxlDecoderSetImageOutBuffer(dec, &pixfmt, pixels->data(), size) !=
                JXL_DEC_SUCCESS) {
                throw std::runtime_error("JxlDecoderSetImageOutBuffer failed");
            }
        } else if (status == JXL_DEC_COLOR_ENCODING) {
            // Files may declare another colour space, e.g. linear sRGB.
            JxlColorEncoding srgb;
            JxlColorEncodingSetToSRGB(&srgb, JXL_FALSE);
            if (JxlDecoderSetOutputColorProfile(dec, &srgb, nullptr, 0) != JXL_DEC_SUCCESS) {
                throw std::runtime_error("cannot decode the jxl file to sRGB");
            }
        } else if (status == JXL_DEC_FULL_IMAGE) {
            // pixels now populated; keep going until SUCCESS
        } else {
            throw std::runtime_error("unexpected jxl decoder status");
        }
    }
    if (width == 0 || height == 0) {
        throw std::runtime_error("decoded image has zero dimensions");
    }

    std::uint8_t* const pixel_data{pixels->data()};
    const nb::capsule owner{pixels.get(), [](void* owned) noexcept {
                                delete static_cast<std::vector<std::uint8_t>*>(owned);
                            }};
    pixels.release();
    return DecodedImage{pixel_data, {height, width, 3}, owner};
}

}  // namespace

NB_MODULE(pylibjxl, m) {
    m.doc() = "libjxl encode/decode for the quality benchmark";
    m.def("encode", &encode_jxl, "rgb"_a, "distance"_a = 1.0f, "effort"_a = 7);
    m.def("decode", &decode_jxl, "data"_a);
    m.def("version", &cujpegxl::tools::libjxl_version);
}
