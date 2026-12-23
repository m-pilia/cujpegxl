// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_TYPES_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_TYPES_H_

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cujpegxl::tools {

struct CudaFree {
    void operator()(void* device) const;
};

template <typename T>
using DevicePtr = std::unique_ptr<T[], CudaFree>;

struct ImageSize {
    std::uint32_t width;
    std::uint32_t height;

    constexpr std::size_t pixels() const { return static_cast<std::size_t>(width) * height; }
};

constexpr ImageSize halved(ImageSize size) {
    return {(size.width + 1) / 2, (size.height + 1) / 2};
}

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_GPU_TYPES_H_
