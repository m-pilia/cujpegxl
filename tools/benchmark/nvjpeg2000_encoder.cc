// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/nvjpeg2000_encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

#include "src/input_format.h"
#include "tools/benchmark/check_cuda.h"
#include "tools/benchmark/check_nvjpeg2000.h"

namespace cujpegxl::tools {
namespace {

// The encoder rejects resolutions beyond log2 of the smaller image dimension.
std::uint32_t resolution_count(std::uint32_t width, std::uint32_t height) {
    constexpr std::uint32_t MAX_RESOLUTIONS{6};
    std::uint32_t resolutions{1};
    while (resolutions < MAX_RESOLUTIONS && (std::min(width, height) >> resolutions) != 0) {
        ++resolutions;
    }
    return resolutions;
}

}  // namespace

Nvjpeg2000Encoder::Nvjpeg2000Encoder(int quality, std::uint32_t width, std::uint32_t height) {
    if (quality < 1 || quality > 100) {
        throw std::invalid_argument("quality must be in [1, 100]");
    }
    const nvjpeg2kImageComponentInfo_t luma{width, height, 8, 0};
    const nvjpeg2kImageComponentInfo_t chroma{
        static_cast<std::uint32_t>(row_bytes(CHROMA_420_PLANE, width) / 2),
        static_cast<std::uint32_t>(plane_rows(CHROMA_420_PLANE, height)), 8, 0};
    std::array<nvjpeg2kImageComponentInfo_t, 3> components{luma, chroma, chroma};

    nvjpeg2kEncodeConfig_t config{};
    config.stream_type = NVJPEG2K_STREAM_J2K;
    config.color_space = NVJPEG2K_COLORSPACE_SYCC;
    config.rsiz = NVJPEG2K_RSIZ_HT;
    config.encode_modes = NVJPEG2K_MODE_HT;
    config.image_width = width;
    config.image_height = height;
    config.num_components = static_cast<std::uint32_t>(components.size());
    config.image_comp_info = components.data();
    config.prog_order = NVJPEG2K_LRCP;
    config.num_layers = 1;
    config.num_resolutions = resolution_count(width, height);
    config.code_block_w = 64;
    config.code_block_h = 64;
    config.irreversible = 1;
    try {
        check_nvjpeg2000(nvjpeg2kEncoderCreateSimple(&encoder_), "EncoderCreateSimple");
        check_nvjpeg2000(nvjpeg2kEncodeStateCreate(encoder_, &state_), "EncodeStateCreate");
        check_nvjpeg2000(nvjpeg2kEncodeParamsCreate(&params_), "EncodeParamsCreate");
        check_nvjpeg2000(nvjpeg2kEncodeParamsSetEncodeConfig(params_, &config), "SetEncodeConfig");
        check_nvjpeg2000(nvjpeg2kEncodeParamsSpecifyQuality(params_, NVJPEG2K_QUALITY_TYPE_Q_FACTOR,
                                                            static_cast<double>(quality)),
                         "SpecifyQuality");
    } catch (...) {
        release();
        throw;
    }
}

Nvjpeg2000Encoder::~Nvjpeg2000Encoder() {
    release();
}

void Nvjpeg2000Encoder::release() {
    if (params_ != nullptr) {
        nvjpeg2kEncodeParamsDestroy(params_);
        params_ = nullptr;
    }
    // The state frees its buffers through the encoder.
    if (state_ != nullptr) {
        nvjpeg2kEncodeStateDestroy(state_);
        state_ = nullptr;
    }
    if (encoder_ != nullptr) {
        nvjpeg2kEncoderDestroy(encoder_);
        encoder_ = nullptr;
    }
}

Bitstream Nvjpeg2000Encoder::encode(const DevicePlanarYuv& yuv) {
    std::array<void*, 3> data{};
    std::array<std::size_t, 3> pitches{};
    for (std::size_t p{0}; p < data.size(); ++p) {
        data[p] = yuv.planes()[p].data;
        pitches[p] = yuv.planes()[p].width;
    }
    const nvjpeg2kImage_t image{data.data(), pitches.data(), NVJPEG2K_UINT8,
                                static_cast<std::uint32_t>(data.size())};
    check_nvjpeg2000(nvjpeg2kEncode(encoder_, state_, params_, &image, nullptr), "Encode");
    std::size_t length{0};
    check_nvjpeg2000(nvjpeg2kEncodeRetrieveBitstream(encoder_, state_, nullptr, &length, nullptr),
                     "EncodeRetrieveBitstream size");
    if (length > buffer_.size()) {
        buffer_.resize(length);
    }
    check_nvjpeg2000(
        nvjpeg2kEncodeRetrieveBitstream(encoder_, state_, buffer_.data(), &length, nullptr),
        "EncodeRetrieveBitstream");
    check_cuda(cudaStreamSynchronize(nullptr), "stream sync");
    return {buffer_.data(), length};
}

std::string nvjpeg2000_version() {
    int major{0};
    int minor{0};
    int patch{0};
    check_nvjpeg2000(nvjpeg2kGetProperty(MAJOR_VERSION, &major), "GetProperty");
    check_nvjpeg2000(nvjpeg2kGetProperty(MINOR_VERSION, &minor), "GetProperty");
    check_nvjpeg2000(nvjpeg2kGetProperty(PATCH_LEVEL, &patch), "GetProperty");
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

}  // namespace cujpegxl::tools
