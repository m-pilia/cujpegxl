// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace cujpegxl::tools {

// Device copy of an NV12 frame as tightly packed Y, Cb and Cr planes. Errors
// throw std::runtime_error.
class DevicePlanarYuv {
public:
    struct Plane {
        std::uint8_t* data;
        std::uint32_t width;
        std::uint32_t height;
    };

    // The bytes of a tightly packed NV12 frame of any size.
    static std::size_t nv12_bytes(std::uint32_t width, std::uint32_t height);

    DevicePlanarYuv(const std::uint8_t* nv12, std::uint32_t width, std::uint32_t height);
    ~DevicePlanarYuv();
    DevicePlanarYuv(const DevicePlanarYuv&) = delete;
    DevicePlanarYuv& operator=(const DevicePlanarYuv&) = delete;

    const std::array<Plane, 3>& planes() const { return planes_; }

private:
    void release();

    std::array<Plane, 3> planes_;
};

}  // namespace cujpegxl::tools
