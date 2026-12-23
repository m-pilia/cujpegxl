// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/device_planar_yuv.h"

#include <vector>

#include <cuda_runtime.h>

#include "src/input_format.h"
#include "tools/benchmark/check_cuda.h"

namespace cujpegxl::tools {

std::size_t DevicePlanarYuv::nv12_bytes(std::uint32_t width, std::uint32_t height) {
    return static_cast<std::size_t>(width) * height +
           row_bytes(CHROMA_420_PLANE, width) * plane_rows(CHROMA_420_PLANE, height);
}

DevicePlanarYuv::DevicePlanarYuv(const std::uint8_t* nv12, std::uint32_t width,
                                 std::uint32_t height) {
    const std::size_t luma_bytes{static_cast<std::size_t>(width) * height};
    const std::uint32_t chroma_width{
        static_cast<std::uint32_t>(row_bytes(CHROMA_420_PLANE, width) / 2)};
    const std::uint32_t chroma_height{
        static_cast<std::uint32_t>(plane_rows(CHROMA_420_PLANE, height))};
    planes_ = {{{nullptr, width, height},
                {nullptr, chroma_width, chroma_height},
                {nullptr, chroma_width, chroma_height}}};

    const std::size_t chroma_bytes{static_cast<std::size_t>(chroma_width) * chroma_height};
    std::vector<std::uint8_t> cb(chroma_bytes);
    std::vector<std::uint8_t> cr(chroma_bytes);
    const std::uint8_t* uv{nv12 + luma_bytes};
    for (std::size_t i{0}; i < chroma_bytes; ++i) {
        cb[i] = uv[2 * i];
        cr[i] = uv[2 * i + 1];
    }
    const std::array<const std::uint8_t*, 3> samples{nv12, cb.data(), cr.data()};
    try {
        for (std::size_t p{0}; p < planes_.size(); ++p) {
            const std::size_t bytes{static_cast<std::size_t>(planes_[p].width) * planes_[p].height};
            void* memory{nullptr};
            check_cuda(cudaMalloc(&memory, bytes), "cudaMalloc");
            planes_[p].data = static_cast<std::uint8_t*>(memory);
            check_cuda(cudaMemcpy(memory, samples[p], bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        }
    } catch (...) {
        release();
        throw;
    }
}

DevicePlanarYuv::~DevicePlanarYuv() {
    release();
}

void DevicePlanarYuv::release() {
    for (const Plane& plane : planes_) {
        cudaFree(plane.data);
    }
}

}  // namespace cujpegxl::tools
