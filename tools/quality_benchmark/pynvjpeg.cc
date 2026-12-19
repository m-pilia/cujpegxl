// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

#include "tools/benchmark/nvjpeg_encoder.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

nb::bytes encode_jpeg(const nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>& nv12,
                      std::uint32_t width, std::uint32_t height, int quality, int device) {
    const std::size_t expected{static_cast<std::size_t>(width) * height * 3 / 2};
    if (nv12.size() != expected) {
        throw std::invalid_argument("nv12 array must hold width*height*3/2 bytes");
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        throw std::runtime_error("cudaSetDevice failed");
    }
    const cujpegxl::tools::DevicePlanarYuv yuv{nv12.data(), width, height};
    cujpegxl::tools::NvjpegEncoder encoder{quality, width, height};
    const cujpegxl::tools::JpegView jpeg{encoder.encode(yuv)};
    return nb::bytes(jpeg.data, jpeg.size);
}

}  // namespace

NB_MODULE(pynvjpeg, m) {
    m.doc() = "nvJPEG encoder binding for the quality benchmark";
    m.def("encode", &encode_jpeg, "nv12"_a, "width"_a, "height"_a, "quality"_a, "device"_a = 0);
    m.def("version", &cujpegxl::tools::nvjpeg_version);
}
