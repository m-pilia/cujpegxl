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

#include "tools/benchmark/check_cuda.h"
#include "tools/benchmark/device_planar_yuv.h"
#include "tools/benchmark/nvjpeg_encoder.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

nb::bytes encode_jpeg(const nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>& nv12,
                      std::uint32_t width, std::uint32_t height, int quality, int device) {
    if (nv12.size() != cujpegxl::tools::DevicePlanarYuv::nv12_bytes(width, height)) {
        throw std::invalid_argument("nv12 array must hold one tightly packed NV12 frame");
    }
    cujpegxl::tools::check_cuda(cudaSetDevice(device), "cudaSetDevice");
    const cujpegxl::tools::DevicePlanarYuv yuv{nv12.data(), width, height};
    cujpegxl::tools::NvjpegEncoder encoder{quality, cujpegxl::tools::HuffmanTables::DEFAULT, width,
                                           height};
    const cujpegxl::tools::Bitstream jpeg{encoder.encode(yuv)};
    return nb::bytes(jpeg.data, jpeg.size);
}

}  // namespace

NB_MODULE(pynvjpeg, m) {
    m.doc() = "nvJPEG encoder binding for the quality benchmark";
    m.def("encode", &encode_jpeg, "nv12"_a, "width"_a, "height"_a, "quality"_a, "device"_a = 0);
    m.def("version", &cujpegxl::tools::nvjpeg_version);
}
