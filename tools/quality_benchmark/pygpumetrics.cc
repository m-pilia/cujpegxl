// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

#include "tools/quality_benchmark/gpu_scorer.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using RgbImage =
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu>;

class Scorer {
public:
    Scorer(const RgbImage& reference, int device)
        : width_{checked_extent(reference.shape(1))},
          height_{checked_extent(reference.shape(0))},
          scorer_{reference.data(), width_, height_, device} {}

    cujpegxl::tools::Scores score(const RgbImage& distorted) {
        if (distorted.shape(1) != width_ || distorted.shape(0) != height_) {
            throw std::invalid_argument("distorted image must have the reference's dimensions");
        }
        return scorer_.score(distorted.data());
    }

private:
    static std::uint32_t checked_extent(std::size_t extent) {
        if (extent == 0 || extent > UINT32_MAX) {
            throw std::invalid_argument("image dimensions must be in [1, 2^32)");
        }
        return static_cast<std::uint32_t>(extent);
    }

    std::uint32_t width_;
    std::uint32_t height_;
    cujpegxl::tools::GpuScorer scorer_;
};

}  // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param)
NB_MODULE(pygpumetrics, m) {
    m.doc() = "GPU image-quality metrics for the quality benchmark";
    nb::class_<cujpegxl::tools::Scores>(m, "Scores")
        .def_ro("psnr", &cujpegxl::tools::Scores::psnr)
        .def_ro("ssimulacra2", &cujpegxl::tools::Scores::ssimulacra2)
        .def_ro("butteraugli", &cujpegxl::tools::Scores::butteraugli);
    nb::class_<Scorer>(m, "Scorer")
        .def(nb::init<const RgbImage&, int>(), "reference"_a, "device"_a = 0)
        .def("score", &Scorer::score, "distorted"_a);
}
