// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nvjpeg2k.h>

#include "tools/benchmark/bitstream.h"
#include "tools/benchmark/device_planar_yuv.h"

namespace cujpegxl::tools {

// nvJPEG2000 encoder of irreversible 4:2:0 HTJ2K codestreams at a fixed quality
// factor, reused across encodes of images of one size. Errors throw
// std::runtime_error.
class Nvjpeg2000Encoder {
public:
    Nvjpeg2000Encoder(int quality, std::uint32_t width, std::uint32_t height);
    ~Nvjpeg2000Encoder();
    Nvjpeg2000Encoder(const Nvjpeg2000Encoder&) = delete;
    Nvjpeg2000Encoder& operator=(const Nvjpeg2000Encoder&) = delete;

    // Encodes synchronously; the returned bytes stay valid until the next call.
    Bitstream encode(const DevicePlanarYuv& yuv);

private:
    void release();

    nvjpeg2kEncoder_t encoder_{nullptr};
    nvjpeg2kEncodeState_t state_{nullptr};
    nvjpeg2kEncodeParams_t params_{nullptr};
    std::vector<std::uint8_t> buffer_{};
};

// The linked nvJPEG2000's version, "major.minor.patch".
std::string nvjpeg2000_version();

}  // namespace cujpegxl::tools
