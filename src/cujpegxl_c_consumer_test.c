/* Copyright (c) 2026 Martino Pilia */
/* SPDX-License-Identifier: BSD-3-Clause */

#if defined(__CUDACC__) || __has_include(<cuda_runtime_api.h>) || __has_include(<cuda.h>)
#error "the consumer must build without a CUDA toolkit"
#endif

#include <stddef.h>
#include <stdio.h>

#include "cujpegxl/cujpegxl.h"

static int failures = 0;

#define EXPECT(condition)                                                   \
    do {                                                                    \
        if (!(condition)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            ++failures;                                                     \
        }                                                                   \
    } while (0)

int main(void) {
    EXPECT(cujpegxl_api_version() == CUJPEGXL_API_VERSION);

    const cujpegxl_config config = {.width = 512, .height = 512, .distance = 1.0f};
    size_t bound = 0;
    EXPECT(cujpegxl_max_output_size(&config, &bound) == CUJPEGXL_OK);
    EXPECT(bound > 0);

    const cujpegxl_input input = {
        .format = CUJPEGXL_FORMAT_NV12,
        .stream = NULL,
        .consumed_event = NULL,
    };
    cujpegxl_output output = {.data = NULL, .size = 0, .capacity = 0};
    EXPECT(cujpegxl_encoder_submit(NULL, &input, &output) == CUJPEGXL_INVALID_ARGUMENT);

    return failures == 0 ? 0 : 1;
}
