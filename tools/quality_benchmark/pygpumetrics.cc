// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tools/quality_benchmark/gpu_scorer.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using RgbImage =
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu>;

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

}  // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param)
NB_MODULE(pygpumetrics, m) {
    m.doc() = "GPU image-quality metrics for the quality benchmark";
    nb::class_<cujpegxl::tools::Scores>(m, "Scores")
        .def_ro("psnr", &cujpegxl::tools::Scores::psnr)
        .def_ro("psnr_y", &cujpegxl::tools::Scores::psnr_y)
        .def_ro("ms_ssim", &cujpegxl::tools::Scores::ms_ssim)
        .def_ro("ssimulacra2", &cujpegxl::tools::Scores::ssimulacra2)
        .def_ro("butteraugli", &cujpegxl::tools::Scores::butteraugli);
    m.def("score", &score, "reference"_a, "distorted"_a, "device"_a = 0);
}
