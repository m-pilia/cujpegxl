// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cujpegxl::tools {

using PlaneArray = nanobind::ndarray<nanobind::numpy, std::uint8_t, nanobind::shape<-1, -1>>;

struct Plane {
    std::size_t width{0};
    std::size_t height{0};
    std::vector<std::uint8_t> samples;
};

inline PlaneArray to_array(Plane&& plane) {
    auto samples{std::make_unique<std::vector<std::uint8_t>>(std::move(plane.samples))};
    std::uint8_t* const data{samples->data()};
    const nanobind::capsule owner{samples.get(), [](void* owned) noexcept {
                                      delete static_cast<std::vector<std::uint8_t>*>(owned);
                                  }};
    samples.release();
    return PlaneArray{data, {plane.height, plane.width}, owner};
}

}  // namespace cujpegxl::tools
