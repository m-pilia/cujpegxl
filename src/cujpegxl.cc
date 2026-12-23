// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "cujpegxl/cujpegxl.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <vector>

#include "caller_context.h"
#include "device_support.h"
#include "frame_encoder.h"
#include "input_format.h"
#include "src/bitstream/frame_assembly.h"
#include "worker_pool.h"

struct cujpegxl_encoder {
    cujpegxl_config config;
    cujpegxl::FrameEncoder frame_encoder;
    // The outputs of the frames in flight, in a ring of pipeline_depth entries.
    // Submit writes a frame's entry before the frame is in flight and receive
    // reads it before the frame leaves, so `frame_encoder` orders the accesses
    // of a submitting and a receiving thread. Each position belongs to one side.
    std::vector<cujpegxl_output*> outputs;
    std::size_t submit_position;
    std::size_t receive_position;
};

namespace {

std::size_t next_position(const cujpegxl_encoder& encoder, std::size_t position) {
    return (position + 1) % encoder.outputs.size();
}

// Rejects configs the device pipeline cannot encode. Frames of at most one AC
// group (empty ones included) are resolution errors; a non-positive distance is
// an argument error.
cujpegxl_status validate_config(const cujpegxl_config& config) {
    if (!(config.distance > 0.0f) || !std::isfinite(config.distance)) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    if (cujpegxl::bitstream::ac_group_count(config.width, config.height) <= 1) {
        return CUJPEGXL_UNSUPPORTED_RESOLUTION;
    }
    return CUJPEGXL_OK;
}

std::optional<cujpegxl::InputFormat> input_format(cujpegxl_format format) {
    switch (format) {
        case CUJPEGXL_FORMAT_NV12:
            return cujpegxl::InputFormat::NV12;
        case CUJPEGXL_FORMAT_NV21:
            return cujpegxl::InputFormat::NV21;
        case CUJPEGXL_FORMAT_UYVY:
            return cujpegxl::InputFormat::UYVY;
        case CUJPEGXL_FORMAT_YUYV:
            return cujpegxl::InputFormat::YUYV;
        case CUJPEGXL_FORMAT_RGB8:
            return cujpegxl::InputFormat::RGB8;
        case CUJPEGXL_FORMAT_BGR8:
            return cujpegxl::InputFormat::BGR8;
        case CUJPEGXL_FORMAT_RGBA8:
            return cujpegxl::InputFormat::RGBA8;
        case CUJPEGXL_FORMAT_BGRA8:
            return cujpegxl::InputFormat::BGRA8;
    }
    return std::nullopt;
}

std::optional<cujpegxl::YcbcrMatrix> ycbcr_matrix(cujpegxl_ycbcr_matrix matrix) {
    switch (matrix) {
        case CUJPEGXL_YCBCR_MATRIX_BT709:
            return cujpegxl::YcbcrMatrix::BT709;
        case CUJPEGXL_YCBCR_MATRIX_BT601:
            return cujpegxl::YcbcrMatrix::BT601;
    }
    return std::nullopt;
}

std::optional<cujpegxl::YcbcrRange> ycbcr_range(cujpegxl_ycbcr_range range) {
    switch (range) {
        case CUJPEGXL_YCBCR_RANGE_FULL:
            return cujpegxl::YcbcrRange::FULL;
        case CUJPEGXL_YCBCR_RANGE_LIMITED:
            return cujpegxl::YcbcrRange::LIMITED;
    }
    return std::nullopt;
}

std::optional<cujpegxl::ChromaSiting> chroma_siting(cujpegxl_chroma_siting siting) {
    switch (siting) {
        case CUJPEGXL_CHROMA_SITING_CENTER:
            return cujpegxl::ChromaSiting::CENTER;
        case CUJPEGXL_CHROMA_SITING_LEFT:
            return cujpegxl::ChromaSiting::LEFT;
    }
    return std::nullopt;
}

// The image `input` describes for a frame of `config`'s size; nullopt if the
// descriptor is invalid.
std::optional<cujpegxl::InputImage> input_image(const cujpegxl_input& input,
                                                const cujpegxl_config& config) {
    const std::optional<cujpegxl::InputFormat> format{input_format(input.format)};
    const std::optional<cujpegxl::YcbcrMatrix> matrix{ycbcr_matrix(input.matrix)};
    const std::optional<cujpegxl::YcbcrRange> range{ycbcr_range(input.range)};
    const std::optional<cujpegxl::ChromaSiting> siting{chroma_siting(input.siting)};
    if (!format || !matrix || !range || !siting) {
        return std::nullopt;
    }
    cujpegxl::InputImage image{.format = *format,
                               .width = config.width,
                               .height = config.height,
                               .matrix = *matrix,
                               .range = *range,
                               .siting = *siting};
    const cujpegxl::FormatInfo& info{cujpegxl::format_info(*format)};
    for (std::size_t p{0}; p < info.plane_count; ++p) {
        const cujpegxl::PlaneGeometry& geometry{info.planes[p]};
        const std::size_t pitch{input.pitches[p]};
        if (input.planes[p] == nullptr || pitch < cujpegxl::row_bytes(geometry, config.width) ||
            (reinterpret_cast<std::uintptr_t>(input.planes[p]) | pitch) % geometry.alignment != 0) {
            return std::nullopt;
        }
        image.planes[p] = static_cast<const std::uint8_t*>(input.planes[p]);
        image.pitches[p] = pitch;
    }
    return image;
}

}  // namespace

extern "C" {

uint32_t cujpegxl_api_version(void) {
    return CUJPEGXL_API_VERSION;
}

const char* cujpegxl_status_string(cujpegxl_status status) {
    switch (status) {
        case CUJPEGXL_OK:
            return "ok";
        case CUJPEGXL_INVALID_ARGUMENT:
            return "invalid-argument";
        case CUJPEGXL_UNSUPPORTED_RESOLUTION:
            return "unsupported-resolution";
        case CUJPEGXL_NO_DEVICE:
            return "no-device";
        case CUJPEGXL_INTERNAL_ERROR:
            return "internal-error";
        case CUJPEGXL_BUFFER_TOO_SMALL:
            return "buffer-too-small";
        case CUJPEGXL_PIPELINE_FULL:
            return "pipeline-full";
        case CUJPEGXL_PIPELINE_EMPTY:
            return "pipeline-empty";
        case CUJPEGXL_UNSUPPORTED_DEVICE:
            return "unsupported-device";
    }
    return "internal-error";
}

cujpegxl_status cujpegxl_max_output_size(const cujpegxl_config* config, size_t* out_bytes) {
    if (config == nullptr || out_bytes == nullptr) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    const cujpegxl_status status{validate_config(*config)};
    if (status != CUJPEGXL_OK) {
        return status;
    }
    *out_bytes = cujpegxl::max_encoded_size(config->width, config->height);
    return CUJPEGXL_OK;
}

cujpegxl_status cujpegxl_encoder_create(const cujpegxl_config* config, int32_t device_ordinal,
                                        uint32_t pipeline_depth, cujpegxl_encoder** out_encoder) {
    if (config == nullptr || out_encoder == nullptr || pipeline_depth == 0) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    *out_encoder = nullptr;
    const cujpegxl_status status{validate_config(*config)};
    if (status != CUJPEGXL_OK) {
        return status;
    }
    const cujpegxl::CallerContextGuard context_guard{};
    const cujpegxl::DeviceQuery device{cujpegxl::query_device_support(device_ordinal)};
    switch (device.support) {
        case cujpegxl::DeviceSupport::SUPPORTED:
            break;
        case cujpegxl::DeviceSupport::NO_DEVICE:
            return CUJPEGXL_NO_DEVICE;
        case cujpegxl::DeviceSupport::UNSUPPORTED:
            return CUJPEGXL_UNSUPPORTED_DEVICE;
    }
    auto* encoder{new (std::nothrow) cujpegxl_encoder{
        *config,
        cujpegxl::FrameEncoder{device_ordinal, device.arch, cujpegxl::default_worker_threads(),
                               pipeline_depth},
        std::vector<cujpegxl_output*>(pipeline_depth, nullptr), 0, 0}};
    if (encoder == nullptr) {
        return CUJPEGXL_INTERNAL_ERROR;
    }
    *out_encoder = encoder;
    return CUJPEGXL_OK;
}

cujpegxl_status cujpegxl_encoder_configure(cujpegxl_encoder* encoder,
                                           const cujpegxl_config* config) {
    if (encoder == nullptr || config == nullptr) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    const cujpegxl_status status{validate_config(*config)};
    if (status != CUJPEGXL_OK) {
        return status;
    }
    encoder->config = *config;
    return CUJPEGXL_OK;
}

cujpegxl_status cujpegxl_encoder_submit(cujpegxl_encoder* encoder, const cujpegxl_input* input,
                                        cujpegxl_output* output) {
    if (encoder == nullptr || input == nullptr || output == nullptr || output->data == nullptr) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    const cujpegxl_config& config{encoder->config};
    const cujpegxl_status status{validate_config(config)};
    if (status != CUJPEGXL_OK) {
        return status;
    }
    const std::optional<cujpegxl::InputImage> image{input_image(*input, config)};
    if (!image) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    cujpegxl::FrameEncoder& frame_encoder{encoder->frame_encoder};
    if (frame_encoder.in_flight() == frame_encoder.pipeline_depth()) {
        return CUJPEGXL_PIPELINE_FULL;
    }
    encoder->outputs[encoder->submit_position] = output;
    const cujpegxl::CallerContextGuard context_guard{};
    if (!frame_encoder.submit(*image, input->stream, input->consumed_event, config.distance,
                              output->data, output->capacity)) {
        return CUJPEGXL_INTERNAL_ERROR;
    }
    encoder->submit_position = next_position(*encoder, encoder->submit_position);
    return CUJPEGXL_OK;
}

cujpegxl_status cujpegxl_encoder_receive(cujpegxl_encoder* encoder, cujpegxl_output** out_output) {
    if (encoder == nullptr || out_output == nullptr) {
        return CUJPEGXL_INVALID_ARGUMENT;
    }
    if (encoder->frame_encoder.in_flight() == 0) {
        return CUJPEGXL_PIPELINE_EMPTY;
    }
    cujpegxl_output* const output{encoder->outputs[encoder->receive_position]};
    encoder->receive_position = next_position(*encoder, encoder->receive_position);
    const cujpegxl::EncodeResult result{encoder->frame_encoder.receive()};
    *out_output = output;
    switch (result.status) {
        case cujpegxl::EncodeStatus::OK:
            output->size = result.file_size;
            return CUJPEGXL_OK;
        case cujpegxl::EncodeStatus::BUFFER_TOO_SMALL:
            output->size = result.file_size;
            return CUJPEGXL_BUFFER_TOO_SMALL;
        case cujpegxl::EncodeStatus::FAILED:
            return CUJPEGXL_INTERNAL_ERROR;
    }
    return CUJPEGXL_INTERNAL_ERROR;
}

void cujpegxl_encoder_destroy(cujpegxl_encoder* encoder) {
    const cujpegxl::CallerContextGuard context_guard{};
    delete encoder;
}

}  // extern "C"
