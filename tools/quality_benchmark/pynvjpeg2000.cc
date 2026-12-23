// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <cuda_runtime.h>
#include <nvjpeg2k.h>

#include "tools/benchmark/check_cuda.h"
#include "tools/benchmark/check_nvjpeg2000.h"
#include "tools/benchmark/nvjpeg2000_encoder.h"
#include "tools/quality_benchmark/plane_array.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using cujpegxl::tools::check_cuda;
using cujpegxl::tools::check_nvjpeg2000;
using cujpegxl::tools::Plane;
using cujpegxl::tools::PlaneArray;

constexpr std::size_t COMPONENTS{3};

template <typename Handle, auto DESTROY>
struct Destroy {
    void operator()(Handle handle) const { DESTROY(handle); }
};
template <typename Handle, auto DESTROY>
using Owned = std::unique_ptr<std::remove_pointer_t<Handle>, Destroy<Handle, DESTROY>>;

using Library = Owned<nvjpeg2kHandle_t, nvjpeg2kDestroy>;
using DecodeState = Owned<nvjpeg2kDecodeState_t, nvjpeg2kDecodeStateDestroy>;
using Stream = Owned<nvjpeg2kStream_t, nvjpeg2kStreamDestroy>;
using DeviceMemory = Owned<void*, cudaFree>;

std::array<Plane, COMPONENTS> component_sizes(nvjpeg2kStream_t stream) {
    nvjpeg2kImageInfo_t info{};
    check_nvjpeg2000(nvjpeg2kStreamGetImageInfo(stream, &info), "StreamGetImageInfo");
    if (info.num_components != COMPONENTS) {
        throw std::invalid_argument("the JPEG 2000 image is not 4:2:0");
    }
    std::array<Plane, COMPONENTS> planes{};
    for (std::size_t c{0}; c < COMPONENTS; ++c) {
        nvjpeg2kImageComponentInfo_t component{};
        check_nvjpeg2000(
            nvjpeg2kStreamGetImageComponentInfo(stream, &component, static_cast<std::uint32_t>(c)),
            "StreamGetImageComponentInfo");
        const std::uint32_t subsampling{c == 0 ? 1U : 2U};
        if (component.component_width != (info.image_width + subsampling - 1) / subsampling ||
            component.component_height != (info.image_height + subsampling - 1) / subsampling) {
            throw std::invalid_argument("the JPEG 2000 image is not 4:2:0");
        }
        if (component.precision != 8 || component.sgn != 0) {
            throw std::invalid_argument("the JPEG 2000 image is not 8-bit unsigned");
        }
        planes[c].width = component.component_width;
        planes[c].height = component.component_height;
    }
    return planes;
}

// Frees all device memory before it returns.
std::array<Plane, COMPONENTS> decode_planes(const std::uint8_t* data, std::size_t size) {
    nvjpeg2kHandle_t library_handle{nullptr};
    check_nvjpeg2000(nvjpeg2kCreateSimple(&library_handle), "CreateSimple");
    const Library library{library_handle};
    nvjpeg2kDecodeState_t state_handle{nullptr};
    check_nvjpeg2000(nvjpeg2kDecodeStateCreate(library.get(), &state_handle), "DecodeStateCreate");
    const DecodeState state{state_handle};
    nvjpeg2kStream_t stream_handle{nullptr};
    check_nvjpeg2000(nvjpeg2kStreamCreate(&stream_handle), "StreamCreate");
    const Stream stream{stream_handle};
    check_nvjpeg2000(nvjpeg2kStreamParse(library.get(), data, size, 0, 0, stream.get()),
                     "StreamParse");

    std::array<Plane, COMPONENTS> planes{component_sizes(stream.get())};
    std::array<DeviceMemory, COMPONENTS> memory{};
    std::array<void*, COMPONENTS> pixels{};
    std::array<std::size_t, COMPONENTS> pitches{};
    for (std::size_t c{0}; c < COMPONENTS; ++c) {
        check_cuda(cudaMalloc(&pixels[c], planes[c].width * planes[c].height), "cudaMalloc");
        memory[c].reset(pixels[c]);
        pitches[c] = planes[c].width;
    }
    nvjpeg2kImage_t image{pixels.data(), pitches.data(), NVJPEG2K_UINT8, COMPONENTS};
    check_nvjpeg2000(nvjpeg2kDecode(library.get(), state.get(), stream.get(), &image, nullptr),
                     "Decode");
    check_cuda(cudaStreamSynchronize(nullptr), "stream sync");
    for (std::size_t c{0}; c < COMPONENTS; ++c) {
        planes[c].samples.resize(planes[c].width * planes[c].height);
        check_cuda(cudaMemcpy(planes[c].samples.data(), pixels[c], planes[c].samples.size(),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy");
    }
    return planes;
}

std::array<PlaneArray, COMPONENTS> decode_420(const nb::bytes& codestream, int device) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    auto [luma, cb, cr]{
        decode_planes(static_cast<const std::uint8_t*>(codestream.data()), codestream.size())};
    return {to_array(std::move(luma)), to_array(std::move(cb)), to_array(std::move(cr))};
}

}  // namespace

NB_MODULE(pynvjpeg2000, m) {
    m.doc() = "nvJPEG2000 decoding for the quality benchmark";
    m.def("decode_420", &decode_420, "codestream"_a, "device"_a = 0,
          "The Y, Cb and Cr samples as stored: no chroma upsampling, no colour conversion.");
    m.def("version", &cujpegxl::tools::nvjpeg2000_version);
}
