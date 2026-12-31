// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// GPU validation of the C ABI encode path: uploads images of every input format
// to the device, drives cujpegxl_encoder_submit/receive over the full
// pipeline, and decodes the resulting files through libjxl's public decoder to
// the expected dimensions and, for smooth images, close to the source pixels.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <jxl/decode.h>

#include <gtest/gtest.h>

#include "cujpegxl/cujpegxl.h"

namespace cujpegxl {
namespace {

struct PlaneLayout {
    std::size_t row_bytes;
    std::size_t rows;
};

// The planes of `format` as the C API documents them.
std::vector<PlaneLayout> plane_layouts(cujpegxl_format format, std::uint32_t width,
                                       std::uint32_t height) {
    const std::size_t w{width};
    const std::size_t h{height};
    const std::size_t pairs{(w + 1) / 2};
    switch (format) {
        case CUJPEGXL_FORMAT_NV12:
        case CUJPEGXL_FORMAT_NV21:
            return {{w, h}, {2 * pairs, (h + 1) / 2}};
        case CUJPEGXL_FORMAT_UYVY:
        case CUJPEGXL_FORMAT_YUYV:
            return {{4 * pairs, h}};
        case CUJPEGXL_FORMAT_RGB8:
        case CUJPEGXL_FORMAT_BGR8:
            return {{3 * w, h}};
        case CUJPEGXL_FORMAT_RGBA8:
        case CUJPEGXL_FORMAT_BGRA8:
            return {{4 * w, h}};
    }
    return {};
}

// Tightly packed host planes of a frame.
struct HostImage {
    cujpegxl_format format{CUJPEGXL_FORMAT_NV12};
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::vector<std::vector<std::uint8_t>> planes;

    HostImage(cujpegxl_format f, std::uint32_t w, std::uint32_t h)
        : format{f}, width{w}, height{h} {
        for (const PlaneLayout& layout : plane_layouts(f, w, h)) {
            planes.emplace_back(layout.row_bytes * layout.rows, 0);
        }
    }

    std::size_t row_bytes(std::size_t plane) const {
        return plane_layouts(format, width, height)[plane].row_bytes;
    }
};

struct DeviceImage {
    std::array<std::uint8_t*, 2> planes{};
    std::array<std::size_t, 2> pitches{};

    DeviceImage() = default;
    DeviceImage(const DeviceImage&) = delete;
    DeviceImage& operator=(const DeviceImage&) = delete;
    ~DeviceImage() {
        for (std::uint8_t* plane : planes) {
            cudaFree(plane);
        }
    }
};

// Rows `padding` bytes longer than the plane's rows, or, if nullopt, at the
// pitch of cudaMallocPitch.
bool upload(const HostImage& image, DeviceImage& out, std::optional<std::size_t> padding = 0) {
    const std::vector<PlaneLayout> layouts{plane_layouts(image.format, image.width, image.height)};
    for (std::size_t p{0}; p < layouts.size(); ++p) {
        const PlaneLayout& layout{layouts[p]};
        void* data{nullptr};
        if (padding) {
            out.pitches[p] = layout.row_bytes + *padding;
            if (cudaMalloc(&data, out.pitches[p] * layout.rows) != cudaSuccess) {
                return false;
            }
        } else if (cudaMallocPitch(&data, &out.pitches[p], layout.row_bytes, layout.rows) !=
                   cudaSuccess) {
            return false;
        }
        out.planes[p] = static_cast<std::uint8_t*>(data);
        if (cudaMemcpy2D(out.planes[p], out.pitches[p], image.planes[p].data(), layout.row_bytes,
                         layout.row_bytes, layout.rows, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

cujpegxl_input input_of(cujpegxl_format format, const DeviceImage& image) {
    cujpegxl_input input{};
    input.format = format;
    for (std::size_t p{0}; p < image.planes.size(); ++p) {
        input.planes[p] = image.planes[p];
        input.pitches[p] = image.pitches[p];
    }
    return input;
}

HostImage sawtooth_nv12(std::uint32_t width, std::uint32_t height, std::size_t phase = 0) {
    HostImage image{CUJPEGXL_FORMAT_NV12, width, height};
    for (std::size_t p{0}; p < 2; ++p) {
        const std::size_t row{image.row_bytes(p)};
        for (std::size_t i{0}; i < image.planes[p].size(); ++i) {
            const std::size_t x{i % row};
            const std::size_t y{i / row};
            image.planes[p][i] =
                static_cast<std::uint8_t>((p == 0 ? x * 3 + y * 5 + phase : x * 7 + y * 11) & 0xFF);
        }
    }
    return image;
}

// R'G'B' bytes of W x H pixels.
struct RgbImage {
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::vector<std::uint8_t> rgb;

    const std::uint8_t* pixel(std::size_t x, std::size_t y) const {
        return &rgb[(y * width + x) * 3];
    }
};

// Gradients over the whole frame, which an encode reproduces closely, so that
// a wrong pixel near the image edge stands out.
RgbImage gradient_rgb(std::uint32_t width, std::uint32_t height) {
    RgbImage image{width, height, std::vector<std::uint8_t>(std::size_t{width} * height * 3)};
    for (std::size_t y{0}; y < height; ++y) {
        for (std::size_t x{0}; x < width; ++x) {
            std::uint8_t* const p{&image.rgb[(y * width + x) * 3]};
            p[0] = static_cast<std::uint8_t>(60 + 140 * x / width);
            p[1] = static_cast<std::uint8_t>(70 + 110 * y / height);
            p[2] = static_cast<std::uint8_t>(190 - 120 * (x + y) / (width + height));
        }
    }
    return image;
}

struct Colour {
    cujpegxl_ycbcr_matrix matrix{CUJPEGXL_YCBCR_MATRIX_BT709};
    cujpegxl_ycbcr_range range{CUJPEGXL_YCBCR_RANGE_FULL};
    cujpegxl_chroma_siting siting{CUJPEGXL_CHROMA_SITING_CENTER};
};

// Y'CbCr code values of the pixel (x, y), clamped to the image.
std::array<double, 3> ycbcr(const RgbImage& image, std::size_t x, std::size_t y,
                            const Colour& colour) {
    const bool bt709{colour.matrix == CUJPEGXL_YCBCR_MATRIX_BT709};
    const double kr{bt709 ? 0.2126 : 0.299};
    const double kb{bt709 ? 0.0722 : 0.114};
    const std::uint8_t* p{image.pixel(std::min<std::size_t>(x, image.width - 1),
                                      std::min<std::size_t>(y, image.height - 1))};
    const double r{p[0] / 255.0};
    const double g{p[1] / 255.0};
    const double b{p[2] / 255.0};
    const double luma{kr * r + (1.0 - kr - kb) * g + kb * b};
    const double cb{(b - luma) / (2.0 * (1.0 - kb))};
    const double cr{(r - luma) / (2.0 * (1.0 - kr))};
    const bool limited{colour.range == CUJPEGXL_YCBCR_RANGE_LIMITED};
    const double luma_span{limited ? 219.0 : 255.0};
    const double chroma_span{limited ? 224.0 : 255.0};
    return {(limited ? 16.0 : 0.0) + luma_span * luma, 128.0 + chroma_span * cb,
            128.0 + chroma_span * cr};
}

std::uint8_t to_u8(double v) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
}

// `image` in `format`. 4:2:0 chroma is the mean over the pixels it covers at
// its siting; 4:2:2 chroma is the even pixel's. The fourth byte of the 4-byte
// RGB formats is random.
HostImage convert(const RgbImage& image, cujpegxl_format format, const Colour& colour = {},
                  std::uint32_t seed = 0) {
    HostImage out{format, image.width, image.height};
    const std::size_t w{image.width};
    const std::size_t h{image.height};
    std::mt19937 random{seed};
    switch (format) {
        case CUJPEGXL_FORMAT_NV12:
        case CUJPEGXL_FORMAT_NV21: {
            const bool nv21{format == CUJPEGXL_FORMAT_NV21};
            for (std::size_t y{0}; y < h; ++y) {
                for (std::size_t x{0}; x < w; ++x) {
                    out.planes[0][y * w + x] = to_u8(ycbcr(image, x, y, colour)[0]);
                }
            }
            const std::size_t row{out.row_bytes(1)};
            for (std::size_t cy{0}; cy < (h + 1) / 2; ++cy) {
                for (std::size_t cx{0}; cx < (w + 1) / 2; ++cx) {
                    double cb{0.0};
                    double cr{0.0};
                    const bool left{colour.siting == CUJPEGXL_CHROMA_SITING_LEFT};
                    for (std::size_t dy{0}; dy < 2; ++dy) {
                        for (std::size_t dx{0}; dx < (left ? 1u : 2u); ++dx) {
                            const std::array<double, 3> v{
                                ycbcr(image, 2 * cx + dx, 2 * cy + dy, colour)};
                            cb += v[1];
                            cr += v[2];
                        }
                    }
                    const double samples{left ? 2.0 : 4.0};
                    out.planes[1][cy * row + 2 * cx + (nv21 ? 1 : 0)] = to_u8(cb / samples);
                    out.planes[1][cy * row + 2 * cx + (nv21 ? 0 : 1)] = to_u8(cr / samples);
                }
            }
            break;
        }
        case CUJPEGXL_FORMAT_UYVY:
        case CUJPEGXL_FORMAT_YUYV: {
            // Byte offsets of Y0, Cb, Y1 and Cr in a pixel pair.
            const std::array<std::size_t, 4> offsets{format == CUJPEGXL_FORMAT_UYVY
                                                         ? std::array<std::size_t, 4>{1, 0, 3, 2}
                                                         : std::array<std::size_t, 4>{0, 1, 2, 3}};
            const std::size_t row{out.row_bytes(0)};
            for (std::size_t y{0}; y < h; ++y) {
                for (std::size_t pair{0}; pair < (w + 1) / 2; ++pair) {
                    std::uint8_t* const at{&out.planes[0][y * row + 4 * pair]};
                    const std::array<double, 3> even{ycbcr(image, 2 * pair, y, colour)};
                    at[offsets[0]] = to_u8(even[0]);
                    at[offsets[1]] = to_u8(even[1]);
                    at[offsets[2]] = to_u8(ycbcr(image, 2 * pair + 1, y, colour)[0]);
                    at[offsets[3]] = to_u8(even[2]);
                }
            }
            break;
        }
        case CUJPEGXL_FORMAT_RGB8:
        case CUJPEGXL_FORMAT_BGR8:
        case CUJPEGXL_FORMAT_RGBA8:
        case CUJPEGXL_FORMAT_BGRA8: {
            const bool bgr{format == CUJPEGXL_FORMAT_BGR8 || format == CUJPEGXL_FORMAT_BGRA8};
            const std::size_t pixel_bytes{out.row_bytes(0) / w};
            for (std::size_t i{0}; i < w * h; ++i) {
                std::uint8_t* const at{&out.planes[0][i * pixel_bytes]};
                const std::uint8_t* const rgb{&image.rgb[i * 3]};
                for (std::size_t c{0}; c < 3; ++c) {
                    at[bgr ? 2 - c : c] = rgb[c];
                }
                if (pixel_bytes == 4) {
                    at[3] = static_cast<std::uint8_t>(random());
                }
            }
            break;
        }
    }
    return out;
}

void CUDART_CB delay_stream(void* /*user_data*/) {
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
}

// nullopt when the driver cannot be queried.
std::optional<CUcontext> current_context() {
    void* get_current{nullptr};
    cudaDriverEntryPointQueryResult found{};
    CUcontext context{nullptr};
    if (cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &get_current, 4000, cudaEnableDefault,
                                         &found) != cudaSuccess ||
        found != cudaDriverEntryPointSuccess ||
        reinterpret_cast<PFN_cuCtxGetCurrent_v4000>(get_current)(&context) != CUDA_SUCCESS) {
        return std::nullopt;
    }
    return context;
}

struct DecodedImage {
    std::uint32_t xs{0};
    std::uint32_t ys{0};
    std::vector<std::uint8_t> rgb;
};

testing::AssertionResult decode(const std::uint8_t* data, std::size_t size, DecodedImage& out) {
    JxlDecoder* dec{JxlDecoderCreate(nullptr)};
    if (JxlDecoderSubscribeEvents(dec, JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE) !=
        JXL_DEC_SUCCESS) {
        JxlDecoderDestroy(dec);
        return testing::AssertionFailure() << "SubscribeEvents failed";
    }
    JxlDecoderSetInput(dec, data, size);
    JxlDecoderCloseInput(dec);
    const JxlPixelFormat format{3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
    for (;;) {
        const JxlDecoderStatus status{JxlDecoderProcessInput(dec)};
        if (status == JXL_DEC_ERROR) {
            JxlDecoderDestroy(dec);
            return testing::AssertionFailure() << "decoder returned JXL_DEC_ERROR";
        }
        if (status == JXL_DEC_BASIC_INFO) {
            JxlBasicInfo info{};
            JxlDecoderGetBasicInfo(dec, &info);
            out.xs = info.xsize;
            out.ys = info.ysize;
        } else if (status == JXL_DEC_NEED_IMAGE_OUT_BUFFER) {
            out.rgb.assign(static_cast<std::size_t>(out.xs) * out.ys * 3, 0);
            JxlDecoderSetImageOutBuffer(dec, &format, out.rgb.data(), out.rgb.size());
        } else if (status == JXL_DEC_FULL_IMAGE || status == JXL_DEC_SUCCESS) {
            break;
        } else {
            JxlDecoderDestroy(dec);
            return testing::AssertionFailure() << "unexpected decoder status " << status;
        }
    }
    JxlDecoderDestroy(dec);
    return testing::AssertionSuccess();
}

// The file of `input` encoded at `config`; empty, with a failure added, if the
// encode fails.
std::vector<std::uint8_t> encode(const cujpegxl_config& config, const cujpegxl_input& input) {
    std::size_t bound{0};
    cujpegxl_encoder* encoder{nullptr};
    if (cujpegxl_max_output_size(&config, &bound) != CUJPEGXL_OK ||
        cujpegxl_encoder_create(&config, 0, 1, &encoder) != CUJPEGXL_OK) {
        ADD_FAILURE() << "cannot create an encoder";
        return {};
    }
    std::vector<std::uint8_t> file(bound, 0);
    cujpegxl_output output{file.data(), 0, file.size()};
    cujpegxl_output* received{nullptr};
    const cujpegxl_status submitted{cujpegxl_encoder_submit(encoder, &input, &output)};
    const cujpegxl_status status{
        submitted == CUJPEGXL_OK ? cujpegxl_encoder_receive(encoder, &received) : submitted};
    cujpegxl_encoder_destroy(encoder);
    if (status != CUJPEGXL_OK) {
        ADD_FAILURE() << "encode failed: " << cujpegxl_status_string(status);
        return {};
    }
    file.resize(output.size);
    return file;
}

std::vector<std::uint8_t> encode(const cujpegxl_config& config, const HostImage& image,
                                 const Colour& colour = {},
                                 std::optional<std::size_t> padding = 0) {
    DeviceImage device{};
    if (!upload(image, device, padding)) {
        ADD_FAILURE() << "upload failed";
        return {};
    }
    cujpegxl_input input{input_of(image.format, device)};
    input.matrix = colour.matrix;
    input.range = colour.range;
    input.siting = colour.siting;
    return encode(config, input);
}

TEST(CujpegxlEncodeGpu, EncodesDeviceNv12AndDecodes) {
    const cujpegxl_config config{512, 512, 1.0f};

    DeviceImage nv12{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), nv12));

    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);
    ASSERT_GT(bound, 0u);

    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);
    ASSERT_NE(encoder, nullptr);

    std::vector<std::uint8_t> buffer(bound, 0);
    cujpegxl_output output{buffer.data(), 0, buffer.size()};
    const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, nv12)};

    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &output), CUJPEGXL_OK);
    cujpegxl_output* received{nullptr};
    ASSERT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    EXPECT_EQ(received, &output);
    EXPECT_GT(output.size, 0u);
    EXPECT_LE(output.size, output.capacity);

    DecodedImage decoded{};
    ASSERT_TRUE(decode(output.data, output.size, decoded));
    EXPECT_EQ(decoded.xs, config.width);
    EXPECT_EQ(decoded.ys, config.height);

    cujpegxl_encoder_destroy(encoder);
}

TEST(CujpegxlEncodeGpu, TooSmallBufferReports) {
    const cujpegxl_config config{512, 512, 1.0f};

    DeviceImage nv12{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), nv12));

    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);

    std::vector<std::uint8_t> buffer(16, 0);
    cujpegxl_output output{buffer.data(), 0, buffer.size()};
    const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, nv12)};

    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &output), CUJPEGXL_OK);
    cujpegxl_output* received{nullptr};
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_BUFFER_TOO_SMALL);
    EXPECT_EQ(received, &output);
    EXPECT_GT(output.size, buffer.size());

    cujpegxl_encoder_destroy(encoder);
}

// A fresh thread has no current context, so any context the encoder leaves
// current shows.
TEST(CujpegxlEncodeGpu, KeepsCallerContext) {
    const cujpegxl_config config{512, 512, 1.0f};

    DeviceImage nv12{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), nv12));
    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);
    std::vector<std::uint8_t> buffer(bound, 0);
    cujpegxl_output output{buffer.data(), 0, buffer.size()};
    const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, nv12)};

    std::thread caller{[&] {
        const std::optional<CUcontext> none{CUcontext{nullptr}};
        ASSERT_EQ(current_context(), none);
        cujpegxl_encoder* encoder{nullptr};
        ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);
        EXPECT_EQ(current_context(), none);
        ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &output), CUJPEGXL_OK);
        EXPECT_EQ(current_context(), none);
        cujpegxl_output* received{nullptr};
        EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
        cujpegxl_encoder_destroy(encoder);
        EXPECT_EQ(current_context(), none);
    }};
    caller.join();

    DecodedImage decoded{};
    ASSERT_TRUE(decode(output.data, output.size, decoded));
    EXPECT_EQ(decoded.xs, config.width);
}

// The planes are copied on a caller stream held back by a host delay, and the
// frame is submitted without synchronizing: an encoder that does not wait for
// that stream reads the planes before they are written.
TEST(CujpegxlEncodeGpu, WaitsForInputStream) {
    const cujpegxl_config config{512, 512, 1.0f};

    DeviceImage source{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), source));
    const std::array<std::size_t, 2> bytes{source.pitches[0] * config.height,
                                           source.pitches[1] * (config.height / 2)};
    DeviceImage planes{};
    for (std::size_t p{0}; p < 2; ++p) {
        planes.pitches[p] = source.pitches[p];
        ASSERT_EQ(cudaMalloc(&planes.planes[p], bytes[p]), cudaSuccess);
        ASSERT_EQ(cudaMemset(planes.planes[p], 0, bytes[p]), cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<std::uint8_t> expected{
        encode(config, input_of(CUJPEGXL_FORMAT_NV12, source))};

    cudaStream_t stream{nullptr};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaLaunchHostFunc(stream, delay_stream, nullptr), cudaSuccess);
    for (std::size_t p{0}; p < 2; ++p) {
        ASSERT_EQ(cudaMemcpyAsync(planes.planes[p], source.planes[p], bytes[p],
                                  cudaMemcpyDeviceToDevice, stream),
                  cudaSuccess);
    }
    cujpegxl_input unsynchronized{input_of(CUJPEGXL_FORMAT_NV12, planes)};
    unsynchronized.stream = stream;
    const std::vector<std::uint8_t> actual{encode(config, unsynchronized)};
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);

    EXPECT_EQ(actual, expected);
}

// The encoder reads the planes after a host delay on the input stream; they are
// overwritten as soon as the consumed event completes, before the frame is
// received. An event that completes before the encoder's reads, or that is not
// recorded, lets the overwrite reach the encoded file.
TEST(CujpegxlEncodeGpu, ConsumedEventReleasesInput) {
    const cujpegxl_config config{512, 512, 1.0f};
    DeviceImage planes{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), planes));
    const std::vector<std::uint8_t> expected{
        encode(config, input_of(CUJPEGXL_FORMAT_NV12, planes))};
    const std::array<std::size_t, 2> bytes{planes.pitches[0] * config.height,
                                           planes.pitches[1] * (config.height / 2)};

    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);
    std::vector<std::uint8_t> file(bound, 0);
    cujpegxl_output output{file.data(), 0, file.size()};
    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);
    cudaStream_t stream{nullptr};
    // Ordered after no other work, unlike the legacy default stream.
    cudaStream_t overwrite{nullptr};
    cudaEvent_t consumed{nullptr};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&overwrite, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming), cudaSuccess);
    ASSERT_EQ(cudaLaunchHostFunc(stream, delay_stream, nullptr), cudaSuccess);
    cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, planes)};
    input.stream = stream;
    input.consumed_event = consumed;
    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &output), CUJPEGXL_OK);
    ASSERT_EQ(cudaEventSynchronize(consumed), cudaSuccess);
    for (std::size_t p{0}; p < 2; ++p) {
        ASSERT_EQ(cudaMemsetAsync(planes.planes[p], 0, bytes[p], overwrite), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(overwrite), cudaSuccess);
    cujpegxl_output* received{nullptr};
    ASSERT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    cujpegxl_encoder_destroy(encoder);
    EXPECT_EQ(cudaEventDestroy(consumed), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(overwrite), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);

    file.resize(output.size);
    EXPECT_EQ(file, expected);
}

std::string format_name(cujpegxl_format format) {
    constexpr std::array<const char*, 8> NAMES{"NV12", "NV21", "UYVY",  "YUYV",
                                               "RGB8", "BGR8", "RGBA8", "BGRA8"};
    return NAMES[static_cast<std::size_t>(format)];
}

constexpr std::array<cujpegxl_format, 8> ALL_FORMATS{
    CUJPEGXL_FORMAT_NV12, CUJPEGXL_FORMAT_NV21, CUJPEGXL_FORMAT_UYVY,  CUJPEGXL_FORMAT_YUYV,
    CUJPEGXL_FORMAT_RGB8, CUJPEGXL_FORMAT_BGR8, CUJPEGXL_FORMAT_RGBA8, CUJPEGXL_FORMAT_BGRA8};

struct EncodeCase {
    cujpegxl_format format;
    std::uint32_t width;
    std::uint32_t height;
    Colour colour{};
};

std::string case_name(const testing::TestParamInfo<EncodeCase>& info) {
    const EncodeCase& c{info.param};
    return format_name(c.format) + "_" + std::to_string(c.width) + "x" + std::to_string(c.height) +
           (c.colour.matrix == CUJPEGXL_YCBCR_MATRIX_BT601 ? "_bt601" : "") +
           (c.colour.range == CUJPEGXL_YCBCR_RANGE_LIMITED ? "_limited" : "") +
           (c.colour.siting == CUJPEGXL_CHROMA_SITING_LEFT ? "_left" : "");
}

// Sizes past multiples of 8 in either or both dimensions, down to single rows
// and columns, across an AC group (256px) and a DC group (2048px) edge.
constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 7> SIZES{{
    {264, 264},
    {257, 1},
    {1, 257},
    {643, 389},
    {1366, 766},
    {1923, 1081},
    {2049, 300},
}};

std::vector<EncodeCase> decode_cases() {
    std::vector<EncodeCase> cases{};
    for (const cujpegxl_format format : ALL_FORMATS) {
        for (const auto& [width, height] : SIZES) {
            cases.push_back({format, width, height});
        }
    }
    constexpr Colour BT601_LIMITED{CUJPEGXL_YCBCR_MATRIX_BT601, CUJPEGXL_YCBCR_RANGE_LIMITED};
    for (const cujpegxl_format format :
         {CUJPEGXL_FORMAT_NV12, CUJPEGXL_FORMAT_NV21, CUJPEGXL_FORMAT_UYVY, CUJPEGXL_FORMAT_YUYV}) {
        cases.push_back({format, 643, 389, BT601_LIMITED});
    }
    cases.push_back({CUJPEGXL_FORMAT_NV12, 643, 389, {.siting = CUJPEGXL_CHROMA_SITING_LEFT}});
    return cases;
}

void expect_decodes_close_to(const RgbImage& source, const std::uint8_t* file, std::size_t size) {
    // Coding error of a smooth source at distance 1, with margin.
    constexpr int MAX_ERROR{12};
    DecodedImage decoded{};
    ASSERT_TRUE(decode(file, size, decoded));
    ASSERT_EQ(decoded.xs, source.width);
    ASSERT_EQ(decoded.ys, source.height);
    ASSERT_EQ(decoded.rgb.size(), source.rgb.size());
    int max_error{0};
    std::size_t worst{0};
    for (std::size_t i{0}; i < source.rgb.size(); ++i) {
        const int error{std::abs(int{decoded.rgb[i]} - int{source.rgb[i]})};
        if (error > max_error) {
            max_error = error;
            worst = i;
        }
    }
    EXPECT_LE(max_error, MAX_ERROR)
        << "at x=" << worst / 3 % source.width << " y=" << worst / 3 / source.width;
}

class EncodesAnySize : public testing::TestWithParam<EncodeCase> {};

// The blocks past the image edge pad it with the edge pixels, so the decoded
// image stays close to the source up to its last row and column.
TEST_P(EncodesAnySize, DecodesCloseToSource) {
    const EncodeCase& c{GetParam()};
    const cujpegxl_config config{c.width, c.height, 1.0f};
    const RgbImage source{gradient_rgb(c.width, c.height)};
    const std::vector<std::uint8_t> file{
        encode(config, convert(source, c.format, c.colour), c.colour)};
    ASSERT_FALSE(file.empty());
    expect_decodes_close_to(source, file.data(), file.size());
}

INSTANTIATE_TEST_SUITE_P(Formats, EncodesAnySize, testing::ValuesIn(decode_cases()), case_name);

class EncodesFormat : public testing::TestWithParam<cujpegxl_format> {};

// Tight pitches (not texture-aligned at odd widths), padded ones, and aligned
// ones.
TEST_P(EncodesFormat, IndependentOfPitch) {
    for (const auto& [width, height] : {std::pair{643u, 389u}, std::pair{257u, 3u}}) {
        const cujpegxl_config config{width, height, 1.0f};
        const HostImage image{convert(gradient_rgb(width, height), GetParam())};
        const std::vector<std::uint8_t> tight{encode(config, image)};
        ASSERT_FALSE(tight.empty());
        EXPECT_EQ(encode(config, image, {}, 36), tight) << width << "x" << height;
        EXPECT_EQ(encode(config, image, {}, std::nullopt), tight) << width << "x" << height;
    }
}

// Offsets that misalign the planes for textures, and one that does not. The
// pitches are texture-aligned.
TEST_P(EncodesFormat, IndependentOfPlaneAddress) {
    const cujpegxl_config config{512, 384, 1.0f};
    const HostImage image{convert(gradient_rgb(config.width, config.height), GetParam())};
    const std::vector<std::uint8_t> expected{encode(config, image)};
    ASSERT_FALSE(expected.empty());
    for (const std::size_t offset : {4, 256, 512}) {
        DeviceImage memory{};
        cujpegxl_input input{};
        input.format = GetParam();
        for (std::size_t p{0}; p < image.planes.size(); ++p) {
            const std::vector<std::uint8_t>& plane{image.planes[p]};
            ASSERT_EQ(cudaMalloc(&memory.planes[p], offset + plane.size()), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(memory.planes[p] + offset, plane.data(), plane.size(),
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            input.planes[p] = memory.planes[p] + offset;
            input.pitches[p] = image.row_bytes(p);
        }
        EXPECT_EQ(encode(config, input), expected) << "offset " << offset;
    }
}

INSTANTIATE_TEST_SUITE_P(Formats, EncodesFormat, testing::ValuesIn(ALL_FORMATS),
                         [](const testing::TestParamInfo<cujpegxl_format>& info) {
                             return format_name(info.param);
                         });

class EncodesEquivalentFormats
    : public testing::TestWithParam<std::pair<cujpegxl_format, cujpegxl_format>> {};

// The formats differ only in the byte order of the same samples, and the
// fourth bytes of RGBA8 and BGRA8 are random and different.
TEST_P(EncodesEquivalentFormats, Identically) {
    const auto [reference, other]{GetParam()};
    for (const auto& [width, height] : {std::pair{643u, 389u}, std::pair{512u, 512u}}) {
        const cujpegxl_config config{width, height, 1.0f};
        const RgbImage source{gradient_rgb(width, height)};
        const std::vector<std::uint8_t> expected{encode(config, convert(source, reference, {}, 1))};
        ASSERT_FALSE(expected.empty());
        EXPECT_EQ(encode(config, convert(source, other, {}, 2)), expected)
            << width << "x" << height;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Formats, EncodesEquivalentFormats,
    testing::Values(std::pair{CUJPEGXL_FORMAT_NV12, CUJPEGXL_FORMAT_NV21},
                    std::pair{CUJPEGXL_FORMAT_UYVY, CUJPEGXL_FORMAT_YUYV},
                    std::pair{CUJPEGXL_FORMAT_RGB8, CUJPEGXL_FORMAT_BGR8},
                    std::pair{CUJPEGXL_FORMAT_RGB8, CUJPEGXL_FORMAT_RGBA8},
                    std::pair{CUJPEGXL_FORMAT_RGB8, CUJPEGXL_FORMAT_BGRA8}),
    [](const testing::TestParamInfo<std::pair<cujpegxl_format, cujpegxl_format>>& info) {
        return format_name(info.param.first) + "_" + format_name(info.param.second);
    });

class RejectsResolution : public testing::TestWithParam<std::pair<std::uint32_t, std::uint32_t>> {};

// Frames of at most one AC group (256x256 pixels).
TEST_P(RejectsResolution, AtMostOneAcGroup) {
    const cujpegxl_config config{GetParam().first, GetParam().second, 1.0f};
    std::size_t bound{0};
    EXPECT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_UNSUPPORTED_RESOLUTION);
    cujpegxl_encoder* encoder{nullptr};
    EXPECT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_UNSUPPORTED_RESOLUTION);
    EXPECT_EQ(encoder, nullptr);
}

INSTANTIATE_TEST_SUITE_P(SingleGroup, RejectsResolution,
                         testing::Values(std::make_pair(256u, 256u), std::make_pair(256u, 1u),
                                         std::make_pair(1u, 256u), std::make_pair(100u, 100u),
                                         std::make_pair(0u, 512u), std::make_pair(512u, 0u)));

// Each input is rejected without a frame entering the pipeline.
void expect_rejected(const cujpegxl_config& config, const std::vector<cujpegxl_input>& inputs) {
    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);
    std::vector<std::uint8_t> buffer(bound, 0);
    cujpegxl_output output{buffer.data(), 0, buffer.size()};
    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);
    for (std::size_t i{0}; i < inputs.size(); ++i) {
        EXPECT_EQ(cujpegxl_encoder_submit(encoder, &inputs[i], &output), CUJPEGXL_INVALID_ARGUMENT)
            << "input " << i;
    }
    cujpegxl_output* received{nullptr};
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_PIPELINE_EMPTY);
    cujpegxl_encoder_destroy(encoder);
}

// Missing planes and pitches short of a row, which for NV12 and NV21 of an odd
// width ends in a full chroma pair past the width.
TEST_P(EncodesFormat, RejectsMissingPlanesAndShortPitches) {
    const cujpegxl_config config{643, 389, 1.0f};
    const HostImage image{convert(gradient_rgb(config.width, config.height), GetParam())};
    DeviceImage device{};
    ASSERT_TRUE(upload(image, device));
    const cujpegxl_input valid{input_of(GetParam(), device)};
    std::vector<cujpegxl_input> inputs{};
    for (std::size_t p{0}; p < image.planes.size(); ++p) {
        cujpegxl_input missing{valid};
        missing.planes[p] = nullptr;
        inputs.push_back(missing);
        cujpegxl_input short_pitch{valid};
        // Aligned for UYVY and YUYV.
        short_pitch.pitches[p] = image.row_bytes(p) - (p == 0 ? 4 : 1);
        inputs.push_back(short_pitch);
    }
    expect_rejected(config, inputs);
    EXPECT_FALSE(encode(config, valid).empty());
}

TEST(CujpegxlEncodeGpu, RejectsMisalignedPackedYuv) {
    const cujpegxl_config config{512, 512, 1.0f};
    DeviceImage device{};
    ASSERT_TRUE(
        upload(convert(gradient_rgb(config.width, config.height), CUJPEGXL_FORMAT_UYVY), device));
    const cujpegxl_input valid{input_of(CUJPEGXL_FORMAT_UYVY, device)};
    cujpegxl_input misaligned_plane{valid};
    misaligned_plane.planes[0] = device.planes[0] + 2;
    cujpegxl_input misaligned_pitch{valid};
    misaligned_pitch.pitches[0] = valid.pitches[0] + 2;
    expect_rejected(config, {misaligned_plane, misaligned_pitch});
}

// Values past the last enumerator of each field.
TEST(CujpegxlEncodeGpu, RejectsUnknownFormatAndColourDescription) {
    const cujpegxl_config config{512, 512, 1.0f};
    DeviceImage device{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), device));
    const cujpegxl_input valid{input_of(CUJPEGXL_FORMAT_NV12, device)};
    cujpegxl_input format{valid};
    format.format = static_cast<cujpegxl_format>(CUJPEGXL_FORMAT_BGRA8 + 1);
    cujpegxl_input matrix{valid};
    matrix.matrix = static_cast<cujpegxl_ycbcr_matrix>(CUJPEGXL_YCBCR_MATRIX_BT601 + 1);
    cujpegxl_input range{valid};
    range.range = static_cast<cujpegxl_ycbcr_range>(CUJPEGXL_YCBCR_RANGE_LIMITED + 1);
    cujpegxl_input siting{valid};
    siting.siting = static_cast<cujpegxl_chroma_siting>(CUJPEGXL_CHROMA_SITING_LEFT + 1);
    expect_rejected(config, {format, matrix, range, siting});
}

TEST(CujpegxlEncodeGpu, RejectsZeroPipelineDepth) {
    const cujpegxl_config config{512, 512, 1.0f};
    cujpegxl_encoder* encoder{nullptr};
    EXPECT_EQ(cujpegxl_encoder_create(&config, 0, 0, &encoder), CUJPEGXL_INVALID_ARGUMENT);
    EXPECT_EQ(encoder, nullptr);
}

TEST(CujpegxlEncodeGpu, RejectsMissingDevice) {
    const cujpegxl_config config{512, 512, 1.0f};
    cujpegxl_encoder* encoder{nullptr};
    EXPECT_EQ(cujpegxl_encoder_create(&config, 9999, 1, &encoder), CUJPEGXL_NO_DEVICE);
    EXPECT_EQ(encoder, nullptr);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Frames come back in submission order with their own outputs; the second
// frame, submitted after a configure, has the new distance.
TEST(CujpegxlEncodeGpu, PipelinesFramesInOrder) {
    const cujpegxl_config config{512, 512, 1.0f};
    const cujpegxl_config coarse{512, 512, 4.0f};

    DeviceImage nv12{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), nv12));
    const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, nv12)};
    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);
    std::vector<std::vector<std::uint8_t>> buffers(3, std::vector<std::uint8_t>(bound, 0));
    std::vector<cujpegxl_output> outputs{};
    for (std::vector<std::uint8_t>& b : buffers) {
        outputs.push_back(cujpegxl_output{b.data(), 0, b.size()});
    }

    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 2, &encoder), CUJPEGXL_OK);
    cujpegxl_output* received{nullptr};
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_PIPELINE_EMPTY);
    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &outputs[0]), CUJPEGXL_OK);
    ASSERT_EQ(cujpegxl_encoder_configure(encoder, &coarse), CUJPEGXL_OK);
    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &outputs[1]), CUJPEGXL_OK);
    EXPECT_EQ(cujpegxl_encoder_submit(encoder, &input, &outputs[2]), CUJPEGXL_PIPELINE_FULL);
    ASSERT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    EXPECT_EQ(received, &outputs[0]);
    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &outputs[2]), CUJPEGXL_OK);
    ASSERT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    EXPECT_EQ(received, &outputs[1]);
    ASSERT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    EXPECT_EQ(received, &outputs[2]);
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_PIPELINE_EMPTY);
    cujpegxl_encoder_destroy(encoder);

    EXPECT_LT(outputs[1].size, outputs[0].size);
    EXPECT_EQ(outputs[2].size, outputs[1].size);
    EXPECT_TRUE(std::equal(buffers[1].begin(),
                           buffers[1].begin() + static_cast<std::ptrdiff_t>(outputs[1].size),
                           buffers[2].begin()));
    for (const cujpegxl_output& output : outputs) {
        DecodedImage decoded{};
        ASSERT_TRUE(decode(output.data, output.size, decoded));
        EXPECT_EQ(decoded.xs, config.width);
        EXPECT_EQ(decoded.ys, config.height);
    }
}

// `input` with a luma pitch that is not texture-aligned, so that the encoder
// copies the plane, and that CUDA rejects before any device work.
cujpegxl_input uncopyable_input(cujpegxl_input input) {
    int max_pitch{0};
    EXPECT_EQ(cudaDeviceGetAttribute(&max_pitch, cudaDevAttrMaxPitch, 0), cudaSuccess);
    input.pitches[0] = static_cast<std::size_t>(max_pitch) + 2;
    return input;
}

// Leaves a CUDA error pending on the calling thread.
void leave_pending_error() {
    int value{0};
    EXPECT_NE(cudaDeviceGetAttribute(&value, cudaDevAttrMaxPitch, 9999), cudaSuccess);
    EXPECT_NE(cudaPeekAtLastError(), cudaSuccess);
}

TEST(CujpegxlEncodeGpu, FailedSubmitAddsNoFrame) {
    const cujpegxl_config config{512, 512, 1.0f};
    DeviceImage nv12{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), nv12));
    const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, nv12)};
    const cujpegxl_input uncopyable{uncopyable_input(input)};

    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);
    std::vector<std::vector<std::uint8_t>> buffers(3, std::vector<std::uint8_t>(bound, 0));
    std::vector<cujpegxl_output> outputs{};
    for (std::vector<std::uint8_t>& b : buffers) {
        outputs.push_back(cujpegxl_output{b.data(), 0, b.size()});
    }
    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 2, &encoder), CUJPEGXL_OK);
    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &outputs[0]), CUJPEGXL_OK);
    EXPECT_EQ(cujpegxl_encoder_submit(encoder, &uncopyable, &outputs[1]), CUJPEGXL_INTERNAL_ERROR);
    EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);
    EXPECT_EQ(cujpegxl_encoder_submit(encoder, &input, &outputs[2]), CUJPEGXL_OK);
    cujpegxl_output* received{nullptr};
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    EXPECT_EQ(received, &outputs[0]);
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    EXPECT_EQ(received, &outputs[2]);
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_PIPELINE_EMPTY);
    cujpegxl_encoder_destroy(encoder);

    EXPECT_GT(outputs[0].size, 0u);
    EXPECT_EQ(outputs[2].size, outputs[0].size);
    EXPECT_EQ(buffers[2], buffers[0]);
}

TEST(CujpegxlEncodeGpu, IgnoresPendingErrorOfCaller) {
    const cujpegxl_config config{512, 512, 1.0f};
    DeviceImage nv12{};
    ASSERT_TRUE(upload(sawtooth_nv12(config.width, config.height), nv12));
    const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, nv12)};
    const std::vector<std::uint8_t> expected{encode(config, input)};
    ASSERT_FALSE(expected.empty());
    std::vector<std::uint8_t> file(expected.size(), 0);
    cujpegxl_output output{file.data(), 0, file.size()};

    leave_pending_error();
    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);
    leave_pending_error();
    ASSERT_EQ(cujpegxl_encoder_submit(encoder, &input, &output), CUJPEGXL_OK);
    leave_pending_error();
    cujpegxl_output* received{nullptr};
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    cujpegxl_encoder_destroy(encoder);

    EXPECT_EQ(output.size, expected.size());
    EXPECT_EQ(file, expected);
}

// Device memory that outlives its encoder is gone after the reset. Reading it
// fails or goes unnoticed, depending on the frame size.
TEST(CujpegxlEncodeGpu, EncodesAfterDeviceReset) {
    for (const auto& [width, height] : {std::pair{512u, 512u}, std::pair{1920u, 1080u}}) {
        const cujpegxl_config config{width, height, 1.0f};
        const HostImage image{sawtooth_nv12(width, height)};
        const std::vector<std::uint8_t> expected{encode(config, image)};
        ASSERT_FALSE(expected.empty());
        ASSERT_EQ(cudaDeviceReset(), cudaSuccess);
        EXPECT_EQ(encode(config, image), expected) << width << "x" << height;
    }
}

TEST(CujpegxlEncodeGpu, EncodesOnTwoDevices) {
    constexpr std::size_t DEVICES{2};
    int device_count{0};
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count < int{DEVICES}) {
        GTEST_SKIP() << "needs two CUDA devices";
    }
    const cujpegxl_config config{643, 389, 1.0f};
    const RgbImage source{gradient_rgb(config.width, config.height)};
    const HostImage nv12{convert(source, CUJPEGXL_FORMAT_NV12)};
    std::size_t bound{0};
    ASSERT_EQ(cujpegxl_max_output_size(&config, &bound), CUJPEGXL_OK);

    std::array<DeviceImage, DEVICES> images{};
    std::array<cujpegxl_encoder*, DEVICES> encoders{};
    std::array<std::vector<std::uint8_t>, DEVICES> buffers{};
    std::array<cujpegxl_output, DEVICES> outputs{};
    for (std::size_t d{0}; d < DEVICES; ++d) {
        const auto ordinal{static_cast<std::int32_t>(d)};
        ASSERT_EQ(cudaSetDevice(ordinal), cudaSuccess);
        ASSERT_TRUE(upload(nv12, images[d]));
        const cujpegxl_input input{input_of(CUJPEGXL_FORMAT_NV12, images[d])};
        buffers[d].resize(bound);
        outputs[d] = cujpegxl_output{buffers[d].data(), 0, bound};
        ASSERT_EQ(cujpegxl_encoder_create(&config, ordinal, 1, &encoders[d]), CUJPEGXL_OK);
        ASSERT_EQ(cujpegxl_encoder_submit(encoders[d], &input, &outputs[d]), CUJPEGXL_OK);
    }
    for (std::size_t d{0}; d < DEVICES; ++d) {
        cujpegxl_output* received{nullptr};
        EXPECT_EQ(cujpegxl_encoder_receive(encoders[d], &received), CUJPEGXL_OK);
        cujpegxl_encoder_destroy(encoders[d]);
        expect_decodes_close_to(source, outputs[d].data, outputs[d].size);
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
}

// A growing number of frames that another thread can wait for.
class FrameCount {
public:
    void advance_to(std::size_t count) {
        {
            const std::lock_guard<std::mutex> lock{mutex_};
            count_ = count;
        }
        advanced_.notify_one();
    }

    void wait_for(std::size_t count) {
        std::unique_lock<std::mutex> lock{mutex_};
        advanced_.wait(lock, [&] { return count_ >= count; });
    }

private:
    std::mutex mutex_;
    std::condition_variable advanced_;
    std::size_t count_{0};
};

class PipelinesOnTwoThreads : public testing::TestWithParam<std::uint32_t> {};

// Each thread waits for the other only after it finds the pipeline full or
// empty, or before a submit that fails for its input. The frame sizes and the
// pauses before the submits vary, so that older frames complete at any point of
// a submit. Both threads have CUDA errors pending.
TEST_P(PipelinesOnTwoThreads, LikeSerialEncoding) {
    constexpr std::size_t FRAMES{64};
    const std::uint32_t depth{GetParam()};
    std::vector<DeviceImage> images(FRAMES);
    std::vector<cujpegxl_config> configs{};
    std::vector<cujpegxl_input> inputs{};
    std::vector<std::vector<std::uint8_t>> expected{};
    std::vector<std::vector<std::uint8_t>> files{};
    std::vector<cujpegxl_output> outputs{};
    for (std::size_t i{0}; i < FRAMES; ++i) {
        const std::uint32_t side{i % 3 == 0 ? 1024u : 264u};
        configs.push_back(cujpegxl_config{side, side, 1.0f + static_cast<float>(i % 4)});
        ASSERT_TRUE(upload(sawtooth_nv12(side, side, i), images[i]));
        inputs.push_back(input_of(CUJPEGXL_FORMAT_NV12, images[i]));
        expected.push_back(encode(configs[i], inputs[i]));
        ASSERT_FALSE(expected[i].empty());
        files.emplace_back(expected[i].size(), 0);
        outputs.push_back(cujpegxl_output{files[i].data(), 0, files[i].size()});
    }
    ASSERT_EQ(std::set(expected.begin(), expected.end()).size(), FRAMES)
        << "a mix-up of equal files would not show";

    cujpegxl_encoder* encoder{nullptr};
    ASSERT_EQ(cujpegxl_encoder_create(&configs[0], 0, depth, &encoder), CUJPEGXL_OK);
    // A thread that stops early completes its count, so that the other one does
    // not wait forever.
    FrameCount submitted{};
    FrameCount received{};
    std::thread submitter{[&] {
        for (std::size_t i{0}; i < FRAMES; ++i) {
            std::this_thread::sleep_for(std::chrono::microseconds{250 * (i % 8)});
            EXPECT_EQ(cujpegxl_encoder_configure(encoder, &configs[i]), CUJPEGXL_OK);
            if (i % 4 == 1) {
                const cujpegxl_input uncopyable{uncopyable_input(inputs[i])};
                received.wait_for(std::max<std::size_t>(i + 1, depth) - depth);
                EXPECT_EQ(cujpegxl_encoder_submit(encoder, &uncopyable, &outputs[i]),
                          CUJPEGXL_INTERNAL_ERROR);
            } else if (i % 4 == 3) {
                leave_pending_error();
            }
            cujpegxl_status status{cujpegxl_encoder_submit(encoder, &inputs[i], &outputs[i])};
            if (status == CUJPEGXL_PIPELINE_FULL) {
                received.wait_for(i + 1 - depth);
                status = cujpegxl_encoder_submit(encoder, &inputs[i], &outputs[i]);
            }
            EXPECT_EQ(status, CUJPEGXL_OK) << "frame " << i;
            if (status != CUJPEGXL_OK) {
                break;
            }
            submitted.advance_to(i + 1);
        }
        submitted.advance_to(FRAMES);
    }};
    std::vector<cujpegxl_output*> received_outputs{};
    leave_pending_error();
    for (std::size_t i{0}; i < FRAMES; ++i) {
        cujpegxl_output* output{nullptr};
        cujpegxl_status status{cujpegxl_encoder_receive(encoder, &output)};
        if (status == CUJPEGXL_PIPELINE_EMPTY) {
            submitted.wait_for(i + 1);
            status = cujpegxl_encoder_receive(encoder, &output);
        }
        EXPECT_EQ(status, CUJPEGXL_OK) << "frame " << i;
        if (status != CUJPEGXL_OK) {
            break;
        }
        received_outputs.push_back(output);
        received.advance_to(i + 1);
    }
    received.advance_to(FRAMES);
    submitter.join();
    cujpegxl_encoder_destroy(encoder);

    ASSERT_EQ(received_outputs.size(), FRAMES);
    for (std::size_t i{0}; i < FRAMES; ++i) {
        EXPECT_EQ(received_outputs[i], &outputs[i]) << "frame " << i;
        EXPECT_EQ(outputs[i].size, expected[i].size()) << "frame " << i;
        EXPECT_TRUE(files[i] == expected[i]) << "frame " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Depths, PipelinesOnTwoThreads, testing::Values(1u, 2u, 3u),
                         testing::PrintToStringParamName());

}  // namespace
}  // namespace cujpegxl
