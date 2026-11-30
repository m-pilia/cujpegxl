// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "frontend_source.h"

#include <cassert>
#include <cstdint>

#include <cuda_runtime.h>

#include "frontend_source.cuh"

namespace cujpegxl {

Nv12Textures::Nv12Textures(const InputImage& image, cudaStream_t stream) : stream_{stream} {
    cudaResourceDesc luma_resource{};
    luma_resource.resType = cudaResourceTypePitch2D;
    luma_resource.res.pitch2D.devPtr = const_cast<std::uint8_t*>(image.planes[0]);
    luma_resource.res.pitch2D.desc = cudaCreateChannelDesc<unsigned char>();
    luma_resource.res.pitch2D.width = image.width;
    luma_resource.res.pitch2D.height = image.height;
    luma_resource.res.pitch2D.pitchInBytes = image.pitches[0];

    cudaTextureDesc luma_texture{};
    luma_texture.addressMode[0] = cudaAddressModeClamp;
    luma_texture.addressMode[1] = cudaAddressModeClamp;
    luma_texture.filterMode = cudaFilterModePoint;
    luma_texture.readMode = cudaReadModeNormalizedFloat;
    luma_texture.normalizedCoords = 0;

    cudaResourceDesc chroma_resource{};
    chroma_resource.resType = cudaResourceTypePitch2D;
    chroma_resource.res.pitch2D.devPtr = const_cast<std::uint8_t*>(image.planes[1]);
    chroma_resource.res.pitch2D.desc = cudaCreateChannelDesc<uchar2>();
    chroma_resource.res.pitch2D.width = (image.width + 1) / 2;
    chroma_resource.res.pitch2D.height = (image.height + 1) / 2;
    chroma_resource.res.pitch2D.pitchInBytes = image.pitches[1];

    cudaTextureDesc chroma_texture{};
    chroma_texture.addressMode[0] = cudaAddressModeClamp;
    chroma_texture.addressMode[1] = cudaAddressModeClamp;
    chroma_texture.filterMode = cudaFilterModeLinear;
    chroma_texture.readMode = cudaReadModeNormalizedFloat;
    chroma_texture.normalizedCoords = 0;

    if (cudaEventCreateWithFlags(&released_, cudaEventDisableTiming | cudaEventBlockingSync) !=
        cudaSuccess) {
        released_ = nullptr;
        return;
    }
    if (cudaCreateTextureObject(&luma_, &luma_resource, &luma_texture, nullptr) != cudaSuccess) {
        return;
    }
    if (cudaCreateTextureObject(&chroma_, &chroma_resource, &chroma_texture, nullptr) !=
        cudaSuccess) {
        cudaDestroyTextureObject(luma_);
        return;
    }
    valid_ = true;
}

Nv12Textures::~Nv12Textures() {
    if (valid_) {
        cudaEventRecord(released_, stream_);
        cudaEventSynchronize(released_);
        cudaDestroyTextureObject(chroma_);
        cudaDestroyTextureObject(luma_);
    }
    if (released_ != nullptr) {
        cudaEventDestroy(released_);
    }
}

namespace {

ChromaOrder chroma_order(InputFormat format) {
    return format_info(format).offsets[0] == 0 ? ChromaOrder::CB_CR : ChromaOrder::CR_CB;
}

}  // namespace

template <ChromaOrder Order>
Nv12Source<Order>::Nv12Source(const Nv12Textures& textures, const InputImage& image)
    : luma_{textures.luma()},
      chroma_{textures.chroma()},
      coefficients_{ycbcr_coefficients(image.matrix, image.range)},
      chroma_x_offset_{image.siting == ChromaSiting::LEFT ? LEFT_CHROMA_OFFSET
                                                          : CENTRED_CHROMA_OFFSET},
      chroma_x_max_{chroma_coordinate(static_cast<float>(image.width - 1), chroma_x_offset_)},
      chroma_y_max_{
          chroma_coordinate(static_cast<float>(image.height - 1), CENTRED_CHROMA_OFFSET)} {
    assert(format_info(image.format).layout == InputLayout::SEMI_PLANAR_420);
    assert(chroma_order(image.format) == Order);
}

template class Nv12Source<ChromaOrder::CB_CR>;
template class Nv12Source<ChromaOrder::CR_CB>;

PackedYuv422Source::PackedYuv422Source(const InputImage& image)
    : data_{image.planes[0]},
      pitch_{image.pitches[0]},
      coefficients_{ycbcr_coefficients(image.matrix, image.range)},
      x_max_{static_cast<std::int32_t>(image.width - 1)},
      y_max_{static_cast<std::int32_t>(image.height - 1)},
      y0_shift_{8u * format_info(image.format).offsets[0]},
      cb_shift_{8u * format_info(image.format).offsets[1]},
      y1_shift_{8u * format_info(image.format).offsets[2]},
      cr_shift_{8u * format_info(image.format).offsets[3]} {
    assert(format_info(image.format).layout == InputLayout::PACKED_422);
    assert((reinterpret_cast<std::uintptr_t>(data_) | pitch_) % PAIRS_422_PLANE.alignment == 0);
}

PackedRgb8Source::PackedRgb8Source(const InputImage& image)
    : data_{image.planes[0]},
      pitch_{image.pitches[0]},
      x_max_{static_cast<std::int32_t>(image.width - 1)},
      y_max_{static_cast<std::int32_t>(image.height - 1)},
      pixel_bytes_{format_info(image.format).planes[0].group_bytes},
      r_offset_{format_info(image.format).offsets[0]},
      g_offset_{format_info(image.format).offsets[1]},
      b_offset_{format_info(image.format).offsets[2]} {
    assert(format_info(image.format).layout == InputLayout::PACKED_RGB);
}

FrontendInput::FrontendInput(const InputImage& image, cudaStream_t stream) : image_{image} {
    if (format_info(image.format).layout == InputLayout::SEMI_PLANAR_420) {
        textures_.emplace(image, stream);
    }
}

bool FrontendInput::valid() const {
    return !textures_ || textures_->valid();
}

FrontendSource FrontendInput::source() const {
    assert(valid());
    switch (format_info(image_.format).layout) {
        case InputLayout::PACKED_422:
            return PackedYuv422Source{image_};
        case InputLayout::PACKED_RGB:
            return PackedRgb8Source{image_};
        case InputLayout::SEMI_PLANAR_420:
            break;
    }
    if (chroma_order(image_.format) == ChromaOrder::CB_CR) {
        return Nv12Source<ChromaOrder::CB_CR>{*textures_, image_};
    }
    return Nv12Source<ChromaOrder::CR_CB>{*textures_, image_};
}

}  // namespace cujpegxl
