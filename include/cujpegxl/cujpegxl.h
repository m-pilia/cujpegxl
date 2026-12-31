/* Copyright (c) 2026 Martino Pilia */
/* SPDX-License-Identifier: BSD-3-Clause */

#ifndef CUJPEGXL_CUJPEGXL_H_
#define CUJPEGXL_CUJPEGXL_H_

/* Public C ABI for the cujpegxl encoder.
 *
 * This header deliberately includes no CUDA header so that non-CUDA consumers
 * can compile and link against the shared library without a CUDA toolkit. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C ABI: snake_case tagged types and typedefs are required for C interop and
 * intentionally diverge from the C++ naming rules. */
/* NOLINTBEGIN(modernize-use-using,readability-identifier-naming) */

#define CUJPEGXL_API_VERSION 7u

/* Forward-declaration of CUDA interface types to keep the header usable without
 * a CUDA toolkit. */
struct CUstream_st;
struct CUevent_st;

typedef enum cujpegxl_status {
    CUJPEGXL_OK = 0,
    CUJPEGXL_INVALID_ARGUMENT = 1,
    CUJPEGXL_UNSUPPORTED_RESOLUTION = 2,
    CUJPEGXL_NO_DEVICE = 3,
    CUJPEGXL_INTERNAL_ERROR = 4,
    CUJPEGXL_BUFFER_TOO_SMALL = 5,
    CUJPEGXL_PIPELINE_FULL = 6,
    CUJPEGXL_PIPELINE_EMPTY = 7,
    CUJPEGXL_UNSUPPORTED_DEVICE = 8
} cujpegxl_status;

typedef struct cujpegxl_encoder cujpegxl_encoder;

/* Any width and height, as long as the frame is wider or taller than 256
 * pixels (CUJPEGXL_UNSUPPORTED_RESOLUTION otherwise). */
typedef struct cujpegxl_config {
    uint32_t width;
    uint32_t height;
    float distance;
} cujpegxl_config;

/* 8-bit sRGB input formats. The names give the byte order in memory, and the
 * planes are, with W the width and H the height in pixels (pitches in bytes):
 * - NV12, NV21: planes[0] holds H rows of W luma bytes; planes[1] holds
 *   (H + 1) / 2 rows of (W + 1) / 2 interleaved chroma pairs, Cb first for
 *   NV12 and Cr first for NV21, so its pitch is at least W rounded up to even.
 * - UYVY, YUYV: planes[0] holds H rows of (W + 1) / 2 4-byte pixel pairs with
 *   co-sited chroma; its address and pitch are multiples of 4.
 * - RGB8, BGR8: planes[0] holds H rows of W 3-byte pixels.
 * - RGBA8, BGRA8: planes[0] holds H rows of W 4-byte pixels, whose fourth byte
 *   is ignored. */
typedef enum cujpegxl_format {
    CUJPEGXL_FORMAT_NV12 = 0,
    CUJPEGXL_FORMAT_NV21 = 1,
    CUJPEGXL_FORMAT_UYVY = 2,
    CUJPEGXL_FORMAT_YUYV = 3,
    CUJPEGXL_FORMAT_RGB8 = 4,
    CUJPEGXL_FORMAT_BGR8 = 5,
    CUJPEGXL_FORMAT_RGBA8 = 6,
    CUJPEGXL_FORMAT_BGRA8 = 7
} cujpegxl_format;

/* The YCbCr encoding of the NV12, NV21, UYVY and YUYV formats. */
typedef enum cujpegxl_ycbcr_matrix {
    CUJPEGXL_YCBCR_MATRIX_BT709 = 0,
    CUJPEGXL_YCBCR_MATRIX_BT601 = 1
} cujpegxl_ycbcr_matrix;

typedef enum cujpegxl_ycbcr_range {
    CUJPEGXL_YCBCR_RANGE_FULL = 0,
    CUJPEGXL_YCBCR_RANGE_LIMITED = 1
} cujpegxl_ycbcr_range;

/* The horizontal chroma siting of NV12 and NV21, whose chroma is centred
 * vertically: centred between two pixels, or co-sited with the left one (the
 * MPEG-2, H.264 and HEVC default). */
typedef enum cujpegxl_chroma_siting {
    CUJPEGXL_CHROMA_SITING_CENTER = 0,
    CUJPEGXL_CHROMA_SITING_LEFT = 1
} cujpegxl_chroma_siting;

/* A frame of the configured size. `planes` are device pointers; the planes and
 * pitches a format does not use are ignored. A zero-initialized descriptor
 * past the planes and pitches selects BT.709, full range and centred chroma.
 *
 * `stream` is a CUDA stream of the encoder's device: the encoder reads the
 * planes after the work enqueued on it before `cujpegxl_encoder_submit`, so the
 * caller does not need to synchronize after writing them. NULL is the legacy
 * default stream. `consumed_event`, if not NULL, is a CUDA event of the
 * encoder's device that a successful submit records right after the encoder's
 * last read of the planes: once it has completed, the planes may be reused
 * before the frame is received. */
typedef struct cujpegxl_input {
    cujpegxl_format format;
    const void* planes[3];
    size_t pitches[3];
    cujpegxl_ycbcr_matrix matrix;
    cujpegxl_ycbcr_range range;
    cujpegxl_chroma_siting siting;
    struct CUstream_st* stream;
    struct CUevent_st* consumed_event;
} cujpegxl_input;

typedef struct cujpegxl_output {
    uint8_t* data;
    size_t size;
    size_t capacity;
} cujpegxl_output;

uint32_t cujpegxl_api_version(void);

const char* cujpegxl_status_string(cujpegxl_status status);

/* Worst-case codestream size (in bytes) for `config`, so a caller can
 * preallocate the output buffers of `cujpegxl_encoder_submit`. */
cujpegxl_status cujpegxl_max_output_size(const cujpegxl_config* config, size_t* out_bytes);

/* An encoder is a pipeline of up to `pipeline_depth` (at least 1) frames in
 * flight, submitted and not yet received: the device work of a frame runs while
 * the host entropy-codes the frames submitted before it. Each frame in flight
 * holds its own device and pinned host memory. The output does not depend on
 * the depth. CUJPEGXL_UNSUPPORTED_DEVICE if the library was not built for an
 * architecture that can run on the device.
 *
 * One thread may call `cujpegxl_encoder_submit` and `cujpegxl_encoder_configure`
 * while another calls `cujpegxl_encoder_receive`. Any other calls on the same
 * encoder must not overlap: neither two submit or configure calls, nor two
 * receive calls, nor `cujpegxl_encoder_destroy` and any other call. A submit
 * that overlaps a receive may take the place of the frame being received, whose
 * `output` stays in use until that receive returns.
 *
 * CUDA failures are reported only through the returned status. A CUDA error
 * pending on the calling thread (see cudaGetLastError) does not by itself make
 * a call fail, but create, submit and destroy may discard it if the caller
 * shares the encoder's copy of the CUDA runtime.
 *
 * Destroy all encoders of a device before calling cudaDeviceReset on it. */
cujpegxl_status cujpegxl_encoder_create(const cujpegxl_config* config, int32_t device_ordinal,
                                        uint32_t pipeline_depth, cujpegxl_encoder** out_encoder);

/* Applies to the frames submitted afterwards. */
cujpegxl_status cujpegxl_encoder_configure(cujpegxl_encoder* encoder,
                                           const cujpegxl_config* config);

/* Starts encoding `input` into `output->data` (`output->capacity` bytes) and
 * returns without waiting for it; CUJPEGXL_PIPELINE_FULL if `pipeline_depth`
 * frames are in flight, CUJPEGXL_INVALID_ARGUMENT for an unknown format or
 * colour description, a missing plane, or a short or misaligned pitch or plane.
 * The input planes must stay unchanged until `input->consumed_event` completes,
 * or until the frame is received if it is NULL; `output` and its buffer must
 * stay valid until the frame is received. */
cujpegxl_status cujpegxl_encoder_submit(cujpegxl_encoder* encoder, const cujpegxl_input* input,
                                        cujpegxl_output* output);

/* Waits for the oldest frame in flight and returns its status;
 * CUJPEGXL_PIPELINE_EMPTY if no frame is in flight. `*out_output` receives the
 * frame's `output` as passed to `cujpegxl_encoder_submit`, with `size` set to
 * the file size on CUJPEGXL_OK and to the capacity the file needs on
 * CUJPEGXL_BUFFER_TOO_SMALL. */
cujpegxl_status cujpegxl_encoder_receive(cujpegxl_encoder* encoder, cujpegxl_output** out_output);

/* Waits for the frames in flight to complete. */
void cujpegxl_encoder_destroy(cujpegxl_encoder* encoder);

/* NOLINTEND(modernize-use-using,readability-identifier-naming) */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CUJPEGXL_CUJPEGXL_H_ */
