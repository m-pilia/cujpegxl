// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tools/benchmark/bitstream.h"

namespace cujpegxl::tools {

enum class NvencCodec { HEVC, AV1 };

enum class NvencMode {
    // Every frame is a key frame, preceded by its headers.
    INTRA,
    // Only the first frame of a stream is a key frame; the others are P-frames.
    INTER,
};

struct NvencSettings {
    NvencCodec codec{NvencCodec::HEVC};
    NvencMode mode{NvencMode::INTRA};
    // The number of a preset, 1 (P1, fastest) to 7 (P7).
    std::uint32_t preset{4};
    // The same for all frame types: 0..51 for HEVC, 1..255 for AV1.
    std::uint32_t qp{1};
    bool spatial_aq{false};
};

// Device copy of a tightly packed NV12 frame. Errors throw std::runtime_error.
class NvencFrame {
public:
    // Throws std::invalid_argument for odd dimensions.
    NvencFrame(const std::vector<std::uint8_t>& nv12, std::uint32_t width, std::uint32_t height);
    ~NvencFrame();
    NvencFrame(const NvencFrame&) = delete;
    NvencFrame& operator=(const NvencFrame&) = delete;

    void* data() const { return data_; }
    std::size_t pitch() const { return pitch_; }
    std::uint32_t width() const { return width_; }
    std::uint32_t height() const { return height_; }

private:
    void* data_{nullptr};
    std::size_t pitch_{0};
    std::uint32_t width_;
    std::uint32_t height_;
};

using NvencFrames = std::vector<std::unique_ptr<NvencFrame>>;

// NVENC encoder of one stream of 8-bit 4:2:0 frames with low-latency tuning,
// constant QP and no B-frames or look-ahead, on the current CUDA device. A new
// stream needs a new encoder: P-frames depend on all that the encoder has encoded
// before, even after a forced key frame or a reset. The driver's libraries are
// loaded at run time. Errors throw std::runtime_error, also if the GPU has no
// encoder for the codec.
class NvencEncoder {
public:
    // `frames` are all of one size, at least one, and must outlive the encoder.
    // Throws std::invalid_argument for invalid settings.
    NvencEncoder(const NvencSettings& settings, const NvencFrames& frames);
    ~NvencEncoder();
    NvencEncoder(const NvencEncoder&) = delete;
    NvencEncoder& operator=(const NvencEncoder&) = delete;

    // Encodes synchronously the frame of the given index as the next of the stream.
    // The bitstream of a stream is the concatenation of those of its frames: Annex B
    // for HEVC, open bitstream units with temporal delimiters for AV1. The returned
    // bytes stay valid until the next call.
    Bitstream encode(std::size_t frame);

private:
    class Session;

    std::unique_ptr<Session> session_;
    std::vector<std::uint8_t> buffer_{};
};

// The version of the Video Codec SDK interface that the encoder uses, "major.minor".
std::string video_codec_sdk_version();

}  // namespace cujpegxl::tools
