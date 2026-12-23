// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_BENCHMARK_NVJPEG_ENCODER_H_
#define CUJPEGXL_TOOLS_BENCHMARK_NVJPEG_ENCODER_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <nvjpeg.h>

#include "tools/benchmark/bitstream.h"
#include "tools/benchmark/device_planar_yuv.h"

namespace cujpegxl::tools {

enum class HuffmanTables {
    // The example tables of the JPEG standard.
    DEFAULT,
    // Computed for each image: smaller files, slower encoding.
    OPTIMIZED,
};

// 4:2:0 nvJPEG encoder session at a fixed quality, reused across encodes of
// images of one size. Errors throw std::runtime_error.
class NvjpegEncoder {
public:
    NvjpegEncoder(int quality, HuffmanTables huffman, std::uint32_t width, std::uint32_t height);
    ~NvjpegEncoder();
    NvjpegEncoder(const NvjpegEncoder&) = delete;
    NvjpegEncoder& operator=(const NvjpegEncoder&) = delete;

    // Encodes synchronously; the returned bytes stay valid until the next call.
    Bitstream encode(const DevicePlanarYuv& yuv);

private:
    void release();

    nvjpegHandle_t handle_{nullptr};
    nvjpegEncoderState_t state_{nullptr};
    nvjpegEncoderParams_t params_{nullptr};
    std::vector<std::uint8_t> buffer_{};
};

// The linked nvJPEG's version, "major.minor.patch".
std::string nvjpeg_version();

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_BENCHMARK_NVJPEG_ENCODER_H_
