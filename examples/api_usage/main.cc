// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "cujpegxl/cujpegxl.h"

namespace {

constexpr std::uint32_t PIPELINE_DEPTH{2};
constexpr std::uint32_t FRAME_COUNT{8};

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void check(cujpegxl_status status) {
    check(status == CUJPEGXL_OK, cujpegxl_status_string(status));
}

void receive(cujpegxl_encoder* encoder) {
    cujpegxl_output* output{nullptr};
    check(cujpegxl_encoder_receive(encoder, &output));
    std::printf("encoded %zu bytes\n", output->size);
}

}  // namespace

int main() {
    const cujpegxl_config config{1920, 1080, 1.0f};

    // With an even width and height the chroma plane has the same pitch as the
    // luma plane and half its rows, so one allocation holds both.
    const std::size_t luma_bytes{static_cast<std::size_t>(config.width) * config.height};
    std::array<std::uint8_t*, PIPELINE_DEPTH> frames{};
    for (std::uint8_t*& nv12 : frames) {
        check(cudaMalloc(&nv12, luma_bytes * 3 / 2) == cudaSuccess,
              "cannot allocate an input frame");
    }

    std::size_t capacity{0};
    check(cujpegxl_max_output_size(&config, &capacity));
    std::array<std::vector<std::uint8_t>, PIPELINE_DEPTH> buffers{};
    std::array<cujpegxl_output, PIPELINE_DEPTH> outputs{};
    for (std::size_t i{0}; i < PIPELINE_DEPTH; ++i) {
        buffers[i].resize(capacity);
        outputs[i] = cujpegxl_output{buffers[i].data(), 0, capacity};
    }

    cujpegxl_encoder* encoder{nullptr};
    check(cujpegxl_encoder_create(&config, 0, PIPELINE_DEPTH, &encoder));
    for (std::uint32_t frame{0}; frame < FRAME_COUNT; ++frame) {
        // Frames are received in submission order, so once the pipeline is
        // full, receiving the oldest frame frees the input and output it was
        // given.
        if (frame >= PIPELINE_DEPTH) {
            receive(encoder);
        }
        // A fade from black to white with neutral chroma, written on the legacy
        // default stream that the input names, so no synchronization is needed.
        std::uint8_t* nv12{frames[frame % PIPELINE_DEPTH]};
        check(cudaMemset(nv12, static_cast<int>(frame * 255 / (FRAME_COUNT - 1)), luma_bytes) ==
                      cudaSuccess &&
                  cudaMemset(nv12 + luma_bytes, 128, luma_bytes / 2) == cudaSuccess,
              "cannot write an input frame");
        cujpegxl_input input{};
        input.format = CUJPEGXL_FORMAT_NV12;
        input.planes[0] = nv12;
        input.planes[1] = nv12 + luma_bytes;
        input.pitches[0] = config.width;
        input.pitches[1] = config.width;
        check(cujpegxl_encoder_submit(encoder, &input, &outputs[frame % PIPELINE_DEPTH]));
    }
    for (std::uint32_t i{0}; i < PIPELINE_DEPTH; ++i) {
        receive(encoder);
    }

    cujpegxl_encoder_destroy(encoder);
    for (std::uint8_t* nv12 : frames) {
        cudaFree(nv12);
    }
    return 0;
}
