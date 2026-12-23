// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/nvjpeg_encoder.h"

#include <cstddef>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "tools/benchmark/check_cuda.h"

namespace cujpegxl::tools {
namespace {

void check_nvjpeg(nvjpegStatus_t s, const char* what) {
    if (s != NVJPEG_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("nvjpeg ") + what + " failed (status " +
                                 std::to_string(static_cast<int>(s)) + ")");
    }
}

}  // namespace

NvjpegEncoder::NvjpegEncoder(int quality, HuffmanTables huffman, std::uint32_t width,
                             std::uint32_t height) {
    if (quality < 1 || quality > 100) {
        throw std::invalid_argument("quality must be in [1, 100]");
    }
    try {
        check_nvjpeg(nvjpegCreateSimple(&handle_), "CreateSimple");
        check_nvjpeg(nvjpegEncoderStateCreate(handle_, &state_, nullptr), "EncoderStateCreate");
        check_nvjpeg(nvjpegEncoderParamsCreate(handle_, &params_, nullptr), "EncoderParamsCreate");
        check_nvjpeg(nvjpegEncoderParamsSetQuality(params_, quality, nullptr), "SetQuality");
        check_nvjpeg(nvjpegEncoderParamsSetOptimizedHuffman(
                         params_, huffman == HuffmanTables::OPTIMIZED ? 1 : 0, nullptr),
                     "SetOptimizedHuffman");
        check_nvjpeg(nvjpegEncoderParamsSetSamplingFactors(params_, NVJPEG_CSS_420, nullptr),
                     "SetSamplingFactors");
        std::size_t max_size{0};
        check_nvjpeg(nvjpegEncodeGetBufferSize(handle_, params_, static_cast<int>(width),
                                               static_cast<int>(height), &max_size),
                     "EncodeGetBufferSize");
        buffer_.resize(max_size);
    } catch (...) {
        release();
        throw;
    }
}

NvjpegEncoder::~NvjpegEncoder() {
    release();
}

void NvjpegEncoder::release() {
    if (params_ != nullptr) {
        nvjpegEncoderParamsDestroy(params_);
        params_ = nullptr;
    }
    if (state_ != nullptr) {
        nvjpegEncoderStateDestroy(state_);
        state_ = nullptr;
    }
    if (handle_ != nullptr) {
        nvjpegDestroy(handle_);
        handle_ = nullptr;
    }
}

Bitstream NvjpegEncoder::encode(const DevicePlanarYuv& yuv) {
    nvjpegImage_t image{};
    for (std::size_t p{0}; p < yuv.planes().size(); ++p) {
        image.channel[p] = yuv.planes()[p].data;
        image.pitch[p] = yuv.planes()[p].width;
    }
    const DevicePlanarYuv::Plane& luma{yuv.planes()[0]};
    check_nvjpeg(
        nvjpegEncodeYUV(handle_, state_, params_, &image, NVJPEG_CSS_420,
                        static_cast<int>(luma.width), static_cast<int>(luma.height), nullptr),
        "EncodeYUV");
    std::size_t length{buffer_.size()};
    check_nvjpeg(nvjpegEncodeRetrieveBitstream(handle_, state_, buffer_.data(), &length, nullptr),
                 "RetrieveBitstream");
    check_cuda(cudaStreamSynchronize(nullptr), "stream sync");
    return {buffer_.data(), length};
}

std::string nvjpeg_version() {
    int major{0};
    int minor{0};
    int patch{0};
    check_nvjpeg(nvjpegGetProperty(MAJOR_VERSION, &major), "nvjpegGetProperty");
    check_nvjpeg(nvjpegGetProperty(MINOR_VERSION, &minor), "nvjpegGetProperty");
    check_nvjpeg(nvjpegGetProperty(PATCH_LEVEL, &patch), "nvjpegGetProperty");
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

}  // namespace cujpegxl::tools
