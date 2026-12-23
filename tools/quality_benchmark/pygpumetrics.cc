// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "tools/quality_benchmark/gpu_scorer.h"
#include "tools/quality_benchmark/gpu_ycbcr.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using RgbImage =
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu>;
using InputPlane =
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using RgbArray = nb::ndarray<nb::numpy, std::uint8_t, nb::shape<-1, -1, 3>>;

std::uint32_t checked_extent(std::size_t extent) {
    if (extent == 0 || extent > UINT32_MAX) {
        throw std::invalid_argument("image dimensions must be in [1, 2^32)");
    }
    return static_cast<std::uint32_t>(extent);
}

std::vector<cujpegxl::tools::Scores> score(const RgbImage& reference,
                                           const std::vector<RgbImage>& distorted, int device) {
    const cujpegxl::tools::ImageSize size{checked_extent(reference.shape(1)),
                                          checked_extent(reference.shape(0))};
    std::vector<const std::uint8_t*> images;
    for (const RgbImage& image : distorted) {
        if (image.shape(1) != size.width || image.shape(0) != size.height) {
            throw std::invalid_argument("distorted images must have the reference's dimensions");
        }
        images.push_back(image.data());
    }
    return cujpegxl::tools::score_images(reference.data(), images, size, device);
}

RgbArray ycbcr420_to_rgb(const InputPlane& luma, const InputPlane& cb, const InputPlane& cr,
                         const Matrix& matrix, const std::array<double, 3>& offset,
                         const std::array<double, 2>& chroma_xy, int device) {
    const cujpegxl::tools::ImageSize size{checked_extent(luma.shape(1)),
                                          checked_extent(luma.shape(0))};
    const cujpegxl::tools::ImageSize chroma{cujpegxl::tools::halved(size)};
    for (const InputPlane* plane : {&cb, &cr}) {
        if (plane->shape(1) != chroma.width || plane->shape(0) != chroma.height) {
            throw std::invalid_argument("the chroma planes must have half the luma's dimensions");
        }
    }
    cujpegxl::tools::RgbConversion conversion{};
    std::copy_n(matrix.data(), matrix.size(), conversion.matrix);
    std::copy(offset.begin(), offset.end(), conversion.offset);
    conversion.chroma_x = chroma_xy[0];
    conversion.chroma_y = chroma_xy[1];

    std::unique_ptr<std::uint8_t[]> rgb{new std::uint8_t[3 * size.pixels()]};
    cujpegxl::tools::ycbcr420_to_rgb({luma.data(), cb.data(), cr.data()}, size, conversion, device,
                                     rgb.get());
    const nb::capsule owner{
        rgb.get(), [](void* owned) noexcept { delete[] static_cast<std::uint8_t*>(owned); }};
    return RgbArray{rgb.release(), {size.height, size.width, 3}, owner};
}

}  // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param)
NB_MODULE(pygpumetrics, m) {
    m.doc() = "GPU image-quality metrics, and the conversion of 4:2:0 samples to their RGB input";
    nb::class_<cujpegxl::tools::Scores>(m, "Scores")
        .def_ro("psnr", &cujpegxl::tools::Scores::psnr)
        .def_ro("psnr_y", &cujpegxl::tools::Scores::psnr_y)
        .def_ro("ms_ssim", &cujpegxl::tools::Scores::ms_ssim)
        .def_ro("ssimulacra2", &cujpegxl::tools::Scores::ssimulacra2)
        .def_ro("butteraugli", &cujpegxl::tools::Scores::butteraugli);
    m.def("score", &score, "reference"_a, "distorted"_a, "device"_a = 0);
    m.def("ycbcr420_to_rgb", &ycbcr420_to_rgb, "luma"_a, "cb"_a, "cr"_a, "matrix"_a, "offset"_a,
          "chroma_xy"_a, "device"_a = 0);
}
