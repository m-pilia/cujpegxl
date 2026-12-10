// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Butteraugli follows libjxl 0.11.2's lib/jxl/butteraugli/butteraugli.cc,
// convolve_separable5.cc and convolve_slow.cc operation by operation, in the
// same types, for ButteraugliComparator::Make and Diffmap with hf_asymmetry
// and xmul 1. The target is built without floating-point contraction. libjxl,
// dispatched to AVX2 and built with clang's default contraction, fuses its
// Highway MulAdd and MulSub, and every multiply-add within one expression of
// its scalar code inside HWY_NAMESPACE (of a sum of two products, the left
// one); fmaf and fma stand exactly there. Its code outside HWY_NAMESPACE has no
// fused operations.

#include "gpu_butteraugli.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cuda_common.cuh"

namespace cujpegxl::tools {
namespace {

constexpr float as_float(double value) {
    return static_cast<float>(value);
}

constexpr std::uint32_t MIN_SIZE{8};
// libjxl's SDR intensity target for 8-bit sRGB, which its encoder uses for
// butteraugli distances, so that scores are on the scale of `cjxl -d`.
constexpr float INTENSITY_TARGET{255.0f};

// PsychoImage planes, followed in the reference by its masking planes.
enum Plane : std::size_t {
    UHF_X,
    UHF_Y,
    HF_X,
    HF_Y,
    MF_X,
    MF_Y,
    MF_B,
    LF_X,
    LF_Y,
    LF_B,
    PSYCHO_PLANES,
    BLURRED_ACTIVITY = PSYCHO_PLANES,
    MASK_AC,
    MASK_DC,
    REFERENCE_PLANES,
};

constexpr float SIGMA_OPSIN{as_float(1.2)};
constexpr float SIGMA_LF{as_float(7.15593339443)};
constexpr float SIGMA_HF{as_float(3.22489901262)};
constexpr float SIGMA_UHF{as_float(1.56416327805)};
constexpr float SIGMA_MASK{2.7f};

constexpr float MIX0{as_float(0.29956550340058319)};
constexpr float MIX1{as_float(0.63373087833825936)};
constexpr float MIX2{as_float(0.077705617820981968)};
constexpr float MIX3{as_float(1.7557483643287353)};
constexpr float MIX4{as_float(0.22158691104574774)};
constexpr float MIX5{as_float(0.69391388044116142)};
constexpr float MIX6{as_float(0.0987313588422)};
constexpr float MIX7{as_float(1.7557483643287353)};
constexpr float MIX8{as_float(0.02)};
constexpr float MIX9{as_float(0.02)};
constexpr float MIX10{as_float(0.20480129041026129)};
constexpr float MIX11{as_float(12.226454707163354)};
constexpr float MIN_SENSITIVITY{1e-4f};
constexpr float GAMMA_MUL{as_float(19.245013259874995f * 0.693147180559945)};
constexpr float GAMMA_ADD{as_float(-23.16046239805755)};
constexpr float GAMMA_BIAS{as_float(9.9710635769299145)};

constexpr float LF_TO_VALS_X{as_float(33.832837186260)};
constexpr float LF_TO_VALS_Y{as_float(14.458268100570)};
constexpr float LF_TO_VALS_B{as_float(49.87984651440)};
constexpr float LF_Y_TO_B{as_float(-0.362267051518)};
constexpr float SUPPRESS{as_float(46.0)};
constexpr float SUPPRESS_S{as_float(0.653020556257)};
constexpr float SUPPRESS_ONE_MINUS_S{as_float(1.0 - 0.653020556257)};
constexpr float REMOVE_MF_RANGE{as_float(0.29)};
constexpr float ADD_MF_RANGE{as_float(0.1)};
constexpr float REMOVE_HF_RANGE{as_float(1.5)};
constexpr float ADD_HF_RANGE{as_float(0.132)};
constexpr float REMOVE_UHF_RANGE{as_float(0.04)};
constexpr float MAXCLAMP_HF{as_float(28.4691806922)};
constexpr float MAXCLAMP_UHF{as_float(5.19175294647)};
constexpr float MAXCLAMP_MUL{as_float(0.724216145665)};
constexpr float MUL_Y_HF{as_float(2.155)};
constexpr float MUL_Y_UHF{as_float(2.69313763794)};

constexpr double W_UHF_MALTA{1.10039032555};
constexpr double NORM1_UHF{71.7800275169};
constexpr double W_UHF_MALTA_X{173.5};
constexpr double NORM1_UHF_X{5.0};
constexpr double W_HF_MALTA{18.7237414387};
constexpr double NORM1_HF{4498534.45232};
constexpr double W_HF_MALTA_X{6923.99476109};
constexpr double NORM1_HF_X{8051.15833247};
constexpr double W_MF_MALTA{37.0819870399};
constexpr double NORM1_MF{130262059.556};
constexpr double W_MF_MALTA_X{8246.75321353};
constexpr double NORM1_MF_X{1009002.70582};

// libjxl passes the weights of its wmul table as float, and scales the
// asymmetric ones by 0.8 in double.
constexpr float W_HF_X{as_float(as_float(400.0) * 0.8)};
constexpr float W_HF_Y{as_float(as_float(1.50815703118) * 0.8)};
constexpr float W_MF_X{as_float(2150.0)};
constexpr float W_MF_Y{as_float(10.6195433239)};
constexpr float W_MF_B{as_float(16.2176043152)};
constexpr float W_LF_X{as_float(29.2353797994)};
constexpr float W_LF_Y{as_float(0.844626970982)};
constexpr float W_LF_B{as_float(0.703646627719)};

constexpr float MASK_MUL{6.19424080439f};
constexpr float MASK_BIAS{MASK_MUL * 12.61050594197f};
constexpr float MASK_TO_ERROR_MUL{10.0f};
constexpr float GLOBAL_SCALE{as_float(1.0 / (17.83f * 0.79079917404f))};
constexpr double MASK_Y_OFFSET{0.829591754942};
constexpr double MASK_Y_SCALER{0.451936922203};
constexpr double MASK_Y_MUL{2.5485944793};
constexpr double MASK_DC_Y_OFFSET{0.20025578522};
constexpr double MASK_DC_Y_SCALER{3.87449418804};
constexpr double MASK_DC_Y_MUL{0.505054525019};

constexpr float SUBSAMPLED_WEIGHT{0.5f};
constexpr double SUPERSAMPLED_MIX{1.0 - 0.3 * SUBSAMPLED_WEIGHT};

// Separable5 vectors on AVX2 are 8 lanes wide, and the 5-tap kernel needs 2
// columns on each side.
constexpr std::int32_t SEPARABLE5_LANES{8};
constexpr std::int32_t SEPARABLE5_RADIUS{2};

constexpr std::int32_t MAX_FIR_HALF{16};

// libjxl's ComputeKernel, and its taps over the full width scaled by the
// reciprocal of their sum.
struct FirKernel {
    std::int32_t half;
    float taps[2 * MAX_FIR_HALF + 1];
    float scaled[MAX_FIR_HALF + 1];
};

FirKernel fir_kernel(float sigma) {
    const float m{2.25f};
    const double scaler{-1.0 / (2.0 * sigma * sigma)};
    FirKernel kernel{
        .half = std::max<std::int32_t>(1, static_cast<std::int32_t>(m * std::fabs(sigma)))};
    assert(kernel.half <= MAX_FIR_HALF);
    for (std::int32_t i{-kernel.half}; i <= kernel.half; ++i) {
        kernel.taps[i + kernel.half] = static_cast<float>(std::exp(scaler * i * i));
    }
    float weight{0.0f};
    for (std::int32_t i{0}; i <= 2 * kernel.half; ++i) {
        weight += kernel.taps[i];
    }
    const float scale{1.0f / weight};
    for (std::int32_t i{0}; i <= kernel.half; ++i) {
        kernel.scaled[i] = kernel.taps[i] * scale;
    }
    return kernel;
}

// Taps from the center outwards, horizontally and vertically alike.
struct Separable5Weights {
    float w0;
    float w1;
    float w2;
};

Separable5Weights opsin_blur_weights() {
    const FirKernel kernel{fir_kernel(SIGMA_OPSIN)};
    assert(kernel.half == SEPARABLE5_RADIUS);
    float sum{0.0f};
    for (const float tap : kernel.taps) {
        sum += tap;
    }
    const float scale{1.0f / sum};
    return {kernel.taps[2] * scale, kernel.taps[1] * scale, kernel.taps[0] * scale};
}

// First column that Separable5 computes with its scalar loop, which fuses
// differently from its vectors. Below one vector plus the radius, libjxl uses
// SlowSeparable5, scalar and unfused, for every column.
std::int32_t separable5_scalar_from(std::int32_t width) {
    if (width < SEPARABLE5_LANES + SEPARABLE5_RADIUS) {
        return 0;
    }
    std::int32_t x{SEPARABLE5_LANES};
    while (x + SEPARABLE5_LANES + SEPARABLE5_RADIUS <= width) {
        x += SEPARABLE5_LANES;
    }
    if (width % SEPARABLE5_LANES < SEPARABLE5_RADIUS) {
        x += SEPARABLE5_LANES;
    }
    return x;
}

struct MaltaWeights {
    float norm1;
    float norm2_0gt1;
    float norm2_0lt1;
};

// With hf_asymmetry 1, libjxl's w_0gt1 and w_0lt1 are both `weight`.
MaltaWeights malta_weights(double weight, double norm1, double mulli) {
    constexpr double LEN{3.75};
    constexpr float WEIGHT0{0.5f};
    constexpr float WEIGHT1{0.33f};
    const double w_pre0gt1{mulli * std::sqrt(WEIGHT0 * weight) / (LEN * 2 + 1)};
    const double w_pre0lt1{mulli * std::sqrt(WEIGHT1 * weight) / (LEN * 2 + 1)};
    return {static_cast<float>(norm1), static_cast<float>(w_pre0gt1 * norm1),
            static_cast<float>(w_pre0lt1 * norm1)};
}

std::array<float, 256> linear_table() {
    std::array<float, 256> table{};
    for (std::size_t value{0}; value < table.size(); ++value) {
        const float v{static_cast<float>(value) / 255.0f};
        table[value] = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    }
    return table;
}

float* plane(const DevicePtr<float>& planes, ImageSize size, std::size_t index) {
    return planes.get() + index * size.pixels();
}

// libjxl's SubSample2x: quarter-weighted sums in input row order, doubled at
// an odd edge.
__global__ void subsample(const float* __restrict__ in, ImageSize in_size, float* __restrict__ out,
                          ImageSize out_size) {
    const std::size_t i{thread_index()};
    if (i >= 3 * out_size.pixels()) {
        return;
    }
    const float* channel{in + i / out_size.pixels() * in_size.pixels()};
    const std::uint32_t oy{static_cast<std::uint32_t>(i % out_size.pixels() / out_size.width)};
    const std::uint32_t ox{static_cast<std::uint32_t>(i % out_size.pixels() % out_size.width)};
    float sum{0.0f};
    for (std::uint32_t y{2 * oy}; y < std::min(2 * oy + 2, in_size.height); ++y) {
        for (std::uint32_t x{2 * ox}; x < std::min(2 * ox + 2, in_size.width); ++x) {
            sum += 0.25f * channel[static_cast<std::size_t>(y) * in_size.width + x];
        }
    }
    if (in_size.width % 2 != 0 && ox == out_size.width - 1) {
        sum *= 2.0f;
    }
    if (in_size.height % 2 != 0 && oy == out_size.height - 1) {
        sum *= 2.0f;
    }
    out[i] = sum;
}

__device__ std::int32_t mirror(std::int32_t x, std::int32_t size) {
    while (x < 0 || x >= size) {
        x = x < 0 ? -x - 1 : 2 * size - 1 - x;
    }
    return x;
}

// libjxl's Separable5 with mirrored borders on each of the three planes.
// Columns from `scalar_from` on take its scalar loop, fused if `fused_scalar`
// and otherwise as SlowSeparable5.
__global__ void opsin_blur(const float* __restrict__ linear, ImageSize size,
                           Separable5Weights weights, std::int32_t scalar_from, bool fused_scalar,
                           float* __restrict__ blurred) {
    const std::size_t i{thread_index()};
    if (i >= 3 * size.pixels()) {
        return;
    }
    const float* channel{linear + i / size.pixels() * size.pixels()};
    const std::int32_t width{static_cast<std::int32_t>(size.width)};
    const std::int32_t height{static_cast<std::int32_t>(size.height)};
    const std::int32_t y{static_cast<std::int32_t>(i % size.pixels() / size.width)};
    const std::int32_t x{static_cast<std::int32_t>(i % size.pixels() % size.width)};
    const auto at = [&](std::int32_t dx, std::int32_t dy) {
        return channel[static_cast<std::size_t>(mirror(y + dy, height)) * size.width +
                       mirror(x + dx, width)];
    };
    const float w[3]{weights.w0, weights.w1, weights.w2};
    if (x >= scalar_from) {
        float sum{0.0f};
        for (std::int32_t dy{-SEPARABLE5_RADIUS}; dy <= SEPARABLE5_RADIUS; ++dy) {
            const float wy{w[abs(dy)]};
            for (std::int32_t dx{-SEPARABLE5_RADIUS}; dx <= SEPARABLE5_RADIUS; ++dx) {
                const float weighted{at(dx, dy) * w[abs(dx)]};
                sum = fused_scalar ? fmaf(weighted, wy, sum) : sum + weighted * wy;
            }
        }
        blurred[i] = sum;
        return;
    }
    const auto row = [&](std::int32_t dy) {
        return fmaf(at(-2, dy) + at(2, dy), w[2],
                    fmaf(at(-1, dy) + at(1, dy), w[1], at(0, dy) * w[0]));
    };
    blurred[i] = fmaf(row(-2) + row(2), w[2], fmaf(row(-1) + row(1), w[1], row(0) * w[0]));
}

// libjxl's FastLog2f.
__device__ float fast_log2(float x) {
    constexpr float P0{-1.8503833400518310E-06f};
    constexpr float P1{1.4287160470083755E+00f};
    constexpr float P2{7.4245873327820566E-01f};
    constexpr float Q0{9.9032814277590719E-01f};
    constexpr float Q1{1.0096718572241148E+00f};
    constexpr float Q2{1.7409343003366853E-01f};
    const std::int32_t bits{__float_as_int(x)};
    const std::int32_t exponent{(bits - 0x3f2aaaab) >> 23};
    const float mantissa{__int_as_float(
        bits - static_cast<std::int32_t>(static_cast<std::uint32_t>(exponent) << 23))};
    const float m{mantissa - 1.0f};
    const float p{fmaf(fmaf(P2, m, P1), m, P0)};
    const float q{fmaf(fmaf(Q2, m, Q1), m, Q0)};
    return p / q + static_cast<float>(exponent);
}

__device__ float absorbance(float m0, float m1, float m2, float bias, float r, float g, float b) {
    return fmaf(m0, r, fmaf(m1, g, fmaf(m2, b, bias)));
}

// libjxl's sensitivity Gamma(mixed) / mixed, for mixed >= MIN_SENSITIVITY.
__device__ float sensitivity(float mixed) {
    const float gamma{fmaf(GAMMA_MUL, fast_log2(mixed + GAMMA_BIAS), GAMMA_ADD)};
    return fmaxf(gamma / mixed, MIN_SENSITIVITY);
}

// libjxl's OpsinDynamicsImage; `xyb` holds the blurred linear planes on entry.
__global__ void opsin_dynamics(const float* __restrict__ linear, std::size_t pixels,
                               float* __restrict__ xyb) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    const float blurred_r{xyb[i] * INTENSITY_TARGET};
    const float blurred_g{xyb[pixels + i] * INTENSITY_TARGET};
    const float blurred_b{xyb[2 * pixels + i] * INTENSITY_TARGET};
    const float pre0{
        fmaxf(fmaxf(absorbance(MIX0, MIX1, MIX2, MIX3, blurred_r, blurred_g, blurred_b), MIX3),
              MIN_SENSITIVITY)};
    const float pre1{
        fmaxf(fmaxf(absorbance(MIX4, MIX5, MIX6, MIX7, blurred_r, blurred_g, blurred_b), MIX7),
              MIN_SENSITIVITY)};
    const float pre2{
        fmaxf(fmaxf(absorbance(MIX8, MIX9, MIX10, MIX11, blurred_r, blurred_g, blurred_b), MIX11),
              MIN_SENSITIVITY)};
    const float r{linear[i] * INTENSITY_TARGET};
    const float g{linear[pixels + i] * INTENSITY_TARGET};
    const float b{linear[2 * pixels + i] * INTENSITY_TARGET};
    const float mixed0{
        fmaxf(absorbance(MIX0, MIX1, MIX2, MIX3, r, g, b) * sensitivity(pre0), MIX3)};
    const float mixed1{
        fmaxf(absorbance(MIX4, MIX5, MIX6, MIX7, r, g, b) * sensitivity(pre1), MIX7)};
    const float mixed2{
        fmaxf(absorbance(MIX8, MIX9, MIX10, MIX11, r, g, b) * sensitivity(pre2), MIX11)};
    xyb[i] = mixed0 - mixed1;
    xyb[pixels + i] = mixed0 + mixed1;
    xyb[2 * pixels + i] = mixed2;
}

// libjxl's truncated Gaussian at position i of n samples: pre-scaled
// symmetric pairs in four interleaved partial sums inside, renormalized
// over the taps that fall inside the image near the borders.
template <std::int32_t HALF, typename At>
__device__ float fir(const FirKernel& kernel, const At& at, std::int32_t i, std::int32_t n) {
    if (i >= HALF && i < n - HALF) {
        constexpr std::int32_t PARTIALS{HALF < 4 ? HALF : 4};
        float partials[PARTIALS];
#pragma unroll
        for (std::int32_t j{0}; j < HALF; ++j) {
            const float term{(at(i - HALF + j) + at(i + HALF - j)) * kernel.scaled[j]};
            partials[j % 4] = j < 4 ? term : partials[j % 4] + term;
        }
        float sum{at(i) * kernel.scaled[HALF]};
#pragma unroll
        for (std::int32_t j{0}; j < PARTIALS; ++j) {
            sum += partials[j];
        }
        return sum;
    }
    const std::int32_t first{max(i - HALF, 0)};
    const std::int32_t last{min(i + HALF, n - 1)};
    float weight{0.0f};
    for (std::int32_t j{first}; j <= last; ++j) {
        weight += kernel.taps[j - i + HALF];
    }
    float sum{0.0f};
    for (std::int32_t j{first}; j <= last; ++j) {
        sum += at(j) * kernel.taps[j - i + HALF];
    }
    return sum * (1.0f / weight);
}

template <std::int32_t HALF>
__global__ void fir_rows(const float* __restrict__ in, ImageSize size, FirKernel kernel,
                         float* __restrict__ out) {
    const std::size_t i{thread_index()};
    if (i >= size.pixels()) {
        return;
    }
    const float* row{in + i - i % size.width};
    out[i] = fir<HALF>(
        kernel, [&](std::int32_t x) { return row[x]; }, static_cast<std::int32_t>(i % size.width),
        static_cast<std::int32_t>(size.width));
}

template <std::int32_t HALF>
__global__ void fir_columns(const float* __restrict__ in, ImageSize size, FirKernel kernel,
                            float* __restrict__ out) {
    const std::size_t i{thread_index()};
    if (i >= size.pixels()) {
        return;
    }
    const float* column{in + i % size.width};
    out[i] = fir<HALF>(
        kernel, [&](std::int32_t y) { return column[static_cast<std::size_t>(y) * size.width]; },
        static_cast<std::int32_t>(i / size.width), static_cast<std::int32_t>(size.height));
}

template <std::int32_t HALF>
void launch_fir(const float* in, ImageSize size, const FirKernel& kernel, float* row_blurred,
                float* out) {
    fir_rows<HALF><<<blocks(size.pixels()), THREADS>>>(in, size, kernel, row_blurred);
    check(cudaGetLastError(), "fir_rows");
    fir_columns<HALF><<<blocks(size.pixels()), THREADS>>>(row_blurred, size, kernel, out);
    check(cudaGetLastError(), "fir_columns");
}

// libjxl's Blur for kernels wider than 5 taps: rows, then columns. `out` may
// alias `in`.
void blur(const float* in, ImageSize size, float sigma, float* row_blurred, float* out) {
    const FirKernel kernel{fir_kernel(sigma)};
    switch (kernel.half) {
        case 3:
            return launch_fir<3>(in, size, kernel, row_blurred, out);
        case 6:
            return launch_fir<6>(in, size, kernel, row_blurred, out);
        case 7:
            return launch_fir<7>(in, size, kernel, row_blurred, out);
        case 16:
            return launch_fir<16>(in, size, kernel, row_blurred, out);
        default:
            throw std::logic_error("unsupported blur width");
    }
}

__device__ float remove_range_around_zero(float x, float w) {
    return x > w ? x - w : (x < -w ? x + w : 0.0f);
}

__device__ float amplify_range_around_zero(float x, float w) {
    return x > w ? x + w : (x < -w ? x - w : x + x);
}

__device__ float maximum_clamp(float v, float max_value) {
    const float if_pos{fmaf(v - max_value, MAXCLAMP_MUL, max_value)};
    const float if_neg{fmaf(v + max_value, MAXCLAMP_MUL, -max_value)};
    return v < -max_value ? if_neg : (v >= max_value ? if_pos : v);
}

// libjxl's Subtract into mf and XybLowFreqToVals; the LF planes hold the
// blurred xyb on entry.
__global__ void separate_lf_and_mf(const float* __restrict__ xyb, std::size_t pixels,
                                   float* __restrict__ psycho) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    float lf[3];
    for (std::size_t c{0}; c < 3; ++c) {
        lf[c] = psycho[(LF_X + c) * pixels + i];
        psycho[(MF_X + c) * pixels + i] = xyb[c * pixels + i] - lf[c];
    }
    psycho[LF_X * pixels + i] = lf[0] * LF_TO_VALS_X;
    psycho[LF_Y * pixels + i] = lf[1] * LF_TO_VALS_Y;
    psycho[LF_B * pixels + i] = fmaf(LF_Y_TO_B, lf[1], lf[2]) * LF_TO_VALS_B;
}

// libjxl's SeparateMFAndHF after the blurs, with SuppressXByY; the HF planes
// hold the blurred X and Y mf on entry.
__global__ void separate_mf_and_hf(std::size_t pixels, float* __restrict__ psycho) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    float& mf_x{psycho[MF_X * pixels + i]};
    float& mf_y{psycho[MF_Y * pixels + i]};
    float& hf_x{psycho[HF_X * pixels + i]};
    float& hf_y{psycho[HF_Y * pixels + i]};
    const float blurred_x{hf_x};
    const float blurred_y{hf_y};
    const float high_x{mf_x - blurred_x};
    const float high_y{mf_y - blurred_y};
    mf_x = remove_range_around_zero(blurred_x, REMOVE_MF_RANGE);
    mf_y = amplify_range_around_zero(blurred_y, ADD_MF_RANGE);
    const float suppression{
        fmaf(SUPPRESS / fmaf(high_y, high_y, SUPPRESS), SUPPRESS_ONE_MINUS_S, SUPPRESS_S)};
    hf_x = suppression * high_x;
    hf_y = high_y;
}

// libjxl's SeparateHFAndUHF after the blurs; the UHF planes hold the blurred
// hf on entry.
__global__ void separate_hf_and_uhf(std::size_t pixels, float* __restrict__ psycho) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    float& hf_x{psycho[HF_X * pixels + i]};
    float& hf_y{psycho[HF_Y * pixels + i]};
    float& uhf_x{psycho[UHF_X * pixels + i]};
    float& uhf_y{psycho[UHF_Y * pixels + i]};
    const float blurred_x{uhf_x};
    uhf_x = remove_range_around_zero(hf_x - blurred_x, REMOVE_UHF_RANGE);
    hf_x = remove_range_around_zero(blurred_x, REMOVE_HF_RANGE);
    const float clamped_y{maximum_clamp(uhf_y, MAXCLAMP_HF)};
    uhf_y = maximum_clamp(hf_y - clamped_y, MAXCLAMP_UHF) * MUL_Y_UHF;
    hf_y = amplify_range_around_zero(clamped_y * MUL_Y_HF, ADD_HF_RANGE);
}

// The pointwise part of libjxl's MaltaDiffMapT.
__global__ void malta_differences(const float* __restrict__ reference,
                                  const float* __restrict__ distorted, std::size_t pixels,
                                  MaltaWeights weights, float* __restrict__ differences) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    const float v0{reference[i]};
    const float v1{distorted[i]};
    const float absval{0.5f * (fabsf(v0) + fabsf(v1))};
    float difference{weights.norm2_0gt1 / (weights.norm1 + absval) * (v0 - v1)};
    const float scaler2{weights.norm2_0lt1 / (weights.norm1 + absval)};
    const double fabs0{fabsf(v0)};
    const double too_small{0.55 * fabs0};
    const double too_big{1.05 * fabs0};
    if (v0 < 0) {
        if (v1 > -too_small) {
            difference = static_cast<float>(difference - scaler2 * (v1 + too_small));
        } else if (v1 < -too_big) {
            difference = static_cast<float>(difference + scaler2 * (-v1 - too_big));
        }
    } else {
        if (v1 < too_small) {
            difference = static_cast<float>(difference + scaler2 * (too_small - v1));
        } else if (v1 > too_big) {
            difference = static_cast<float>(difference - scaler2 * (v1 - too_big));
        }
    }
    differences[i] = difference;
}

constexpr std::int32_t MALTA_RADIUS{4};
constexpr std::int32_t MALTA_TILE_WIDTH{WARP};
constexpr std::int32_t MALTA_TILE_HEIGHT{8};

struct MaltaTap {
    std::int8_t dx;
    std::int8_t dy;
};

struct MaltaLine {
    std::int32_t length;
    MaltaTap taps[9];
};

// libjxl's MaltaUnit lines for MaltaTag, with its load order.
constexpr MaltaLine HF_LINES[16]{
    {9, {{-4, 0}, {-3, 0}, {-2, 0}, {-1, 0}, {0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}}},
    {9, {{0, -4}, {0, -3}, {0, -2}, {0, -1}, {0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}}},
    {7, {{-3, -3}, {-2, -2}, {-1, -1}, {0, 0}, {1, 1}, {2, 2}, {3, 3}}},
    {7, {{3, -3}, {2, -2}, {1, -1}, {0, 0}, {-1, 1}, {-2, 2}, {-3, 3}}},
    {9, {{1, -4}, {1, -3}, {1, -2}, {0, -1}, {0, 0}, {0, 1}, {-1, 2}, {-1, 3}, {-1, 4}}},
    {9, {{-1, -4}, {-1, -3}, {-1, -2}, {0, -1}, {0, 0}, {0, 1}, {1, 2}, {1, 3}, {1, 4}}},
    {9, {{-4, -1}, {-3, -1}, {-2, -1}, {-1, 0}, {0, 0}, {1, 0}, {2, 1}, {3, 1}, {4, 1}}},
    {9, {{-4, 1}, {-3, 1}, {-2, 1}, {-1, 0}, {0, 0}, {1, 0}, {2, -1}, {3, -1}, {4, -1}}},
    {7, {{-2, -3}, {-1, -2}, {-1, -1}, {0, 0}, {1, 1}, {1, 2}, {2, 3}}},
    {7, {{2, -3}, {1, -2}, {1, -1}, {0, 0}, {-1, 1}, {-1, 2}, {-2, 3}}},
    {7, {{-3, -2}, {-2, -1}, {-1, -1}, {0, 0}, {1, 1}, {2, 1}, {3, 2}}},
    {7, {{3, -2}, {2, -1}, {1, -1}, {0, 0}, {-1, 1}, {-2, 1}, {-3, 2}}},
    {9, {{-4, 1}, {-3, 1}, {-2, 1}, {-1, 0}, {0, 0}, {1, 0}, {2, -1}, {3, -1}, {4, -1}}},
    {9, {{-4, -1}, {-3, -1}, {-2, -1}, {-1, 0}, {0, 0}, {1, 0}, {2, 1}, {3, 1}, {4, 1}}},
    {9, {{-1, -4}, {-1, -3}, {-1, -2}, {0, -1}, {0, 0}, {0, 1}, {1, 2}, {1, 3}, {1, 4}}},
    {9, {{1, -4}, {1, -3}, {1, -2}, {0, -1}, {0, 0}, {0, 1}, {-1, 2}, {-1, 3}, {-1, 4}}},
};

// libjxl's MaltaUnit lines for MaltaTagLF, with its load order.
constexpr MaltaLine LF_LINES[16]{
    {5, {{-4, 0}, {-2, 0}, {0, 0}, {2, 0}, {4, 0}}},
    {5, {{0, -4}, {0, -2}, {0, 0}, {0, 2}, {0, 4}}},
    {5, {{-3, -3}, {-2, -2}, {0, 0}, {2, 2}, {3, 3}}},
    {5, {{3, -3}, {2, -2}, {0, 0}, {-2, 2}, {-3, 3}}},
    {5, {{1, -4}, {1, -2}, {0, 0}, {-1, 2}, {-1, 4}}},
    {5, {{-1, -4}, {-1, -2}, {0, 0}, {1, 2}, {1, 4}}},
    {5, {{-4, -1}, {-2, -1}, {0, 0}, {2, 1}, {4, 1}}},
    {5, {{-4, 1}, {-2, 1}, {0, 0}, {2, -1}, {4, -1}}},
    {5, {{-2, -3}, {-1, -2}, {0, 0}, {1, 2}, {2, 3}}},
    {5, {{2, -3}, {1, -2}, {0, 0}, {-1, 2}, {-2, 3}}},
    {5, {{-3, -2}, {-2, -1}, {0, 0}, {2, 1}, {3, 2}}},
    {5, {{3, -2}, {2, -1}, {0, 0}, {-2, 1}, {-3, 2}}},
    {5, {{-4, 2}, {-2, 1}, {0, 0}, {2, -1}, {4, -2}}},
    {5, {{-4, -2}, {-2, -1}, {0, 0}, {2, 1}, {4, 2}}},
    {5, {{-2, -4}, {-1, -2}, {0, 0}, {1, 2}, {2, 4}}},
    {5, {{2, -4}, {1, -2}, {0, 0}, {-1, 2}, {-2, 4}}},
};

__device__ float sum4(float a, float b, float c, float d) {
    return (a + b) + (c + d);
}

// libjxl's Sum overloads for 5, 7 and 9 terms.
template <typename At>
__device__ float line_sum(const MaltaLine& line, const At& at) {
    float v[9]{};
#pragma unroll
    for (std::int32_t j{0}; j < 9; ++j) {
        if (j < line.length) {
            v[j] = at(line.taps[j]);
        }
    }
    switch (line.length) {
        case 5:
            return sum4(v[0], v[1], v[2], v[3] + v[4]);
        case 7:
            return sum4(v[0], v[1], v[2], sum4(v[3], v[4], v[5], v[6]));
        default:
            return (sum4(v[0], v[1], v[2], v[3]) + sum4(v[4], v[5], v[6], v[7])) + v[8];
    }
}

// libjxl's MaltaUnit over zero-padded differences, added to `ac`. Each block
// stages its tile of differences and their surroundings in shared memory.
template <bool LOW_FREQUENCY>
__global__ void __launch_bounds__(MALTA_TILE_WIDTH* MALTA_TILE_HEIGHT)
    malta_units(const float* __restrict__ differences, ImageSize size, float* __restrict__ ac) {
    constexpr std::int32_t STAGED_WIDTH{MALTA_TILE_WIDTH + 2 * MALTA_RADIUS};
    constexpr std::int32_t STAGED_HEIGHT{MALTA_TILE_HEIGHT + 2 * MALTA_RADIUS};
    __shared__ float staged[STAGED_HEIGHT][STAGED_WIDTH];
    const std::int32_t width{static_cast<std::int32_t>(size.width)};
    const std::int32_t height{static_cast<std::int32_t>(size.height)};
    const std::int32_t left{static_cast<std::int32_t>(blockIdx.x) * MALTA_TILE_WIDTH -
                            MALTA_RADIUS};
    const std::int32_t top{static_cast<std::int32_t>(blockIdx.y) * MALTA_TILE_HEIGHT -
                           MALTA_RADIUS};
    for (std::int32_t j{static_cast<std::int32_t>(threadIdx.y * MALTA_TILE_WIDTH + threadIdx.x)};
         j < STAGED_WIDTH * STAGED_HEIGHT; j += MALTA_TILE_WIDTH * MALTA_TILE_HEIGHT) {
        const std::int32_t x{left + j % STAGED_WIDTH};
        const std::int32_t y{top + j / STAGED_WIDTH};
        const bool inside{x >= 0 && y >= 0 && x < width && y < height};
        staged[j / STAGED_WIDTH][j % STAGED_WIDTH] =
            inside ? differences[static_cast<std::size_t>(y) * size.width + x] : 0.0f;
    }
    __syncthreads();
    const std::int32_t x{left + MALTA_RADIUS + static_cast<std::int32_t>(threadIdx.x)};
    const std::int32_t y{top + MALTA_RADIUS + static_cast<std::int32_t>(threadIdx.y)};
    if (x >= width || y >= height) {
        return;
    }
    const auto at = [&](MaltaTap tap) {
        return staged[static_cast<std::int32_t>(threadIdx.y) + MALTA_RADIUS + tap.dy]
                     [static_cast<std::int32_t>(threadIdx.x) + MALTA_RADIUS + tap.dx];
    };
    const MaltaLine* lines{LOW_FREQUENCY ? LF_LINES : HF_LINES};
    const float first{line_sum(lines[0], at)};
    float result{first * first};
#pragma unroll
    for (std::size_t k{1}; k < 16; ++k) {
        const float sum{line_sum(lines[k], at)};
        result = fmaf(sum, sum, result);
    }
    ac[static_cast<std::size_t>(y) * size.width + x] += result;
}

// libjxl's L2DiffAsymmetric with w_0gt1 == w_0lt1 == `weight`.
__device__ float l2_asymmetric(float v0, float v1, float weight, float total) {
    const float difference{v0 - v1};
    total = fmaf(difference * difference, weight, total);
    const float fabs0{fabsf(v0)};
    const float too_small{as_float(0.4) * fabs0};
    const float too_big{fabs0};
    const float if_neg{v1 > -too_small ? v1 + too_small : (v1 < -too_big ? -v1 - too_big : 0.0f)};
    const float if_pos{v1 < too_small ? too_small - v1 : (v1 > too_big ? v1 - too_big : 0.0f)};
    const float v{v0 < 0.0f ? if_neg : if_pos};
    return fmaf(weight, v * v, total);
}

// libjxl's L2DiffAsymmetric of HF and L2Diff of MF, added to the X and Y
// planes of `ac`.
__global__ void l2_differences(const float* __restrict__ reference,
                               const float* __restrict__ distorted, std::size_t pixels,
                               float* __restrict__ ac) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    const float hf_weights[2]{W_HF_X, W_HF_Y};
    const float mf_weights[2]{W_MF_X, W_MF_Y};
    for (std::size_t c{0}; c < 2; ++c) {
        const std::size_t hf{(HF_X + c) * pixels + i};
        const std::size_t mf{(MF_X + c) * pixels + i};
        float total{l2_asymmetric(reference[hf], distorted[hf], hf_weights[c], ac[c * pixels + i])};
        const float difference{reference[mf] - distorted[mf]};
        ac[c * pixels + i] = fmaf(difference * difference, mf_weights[c], total);
    }
}

// libjxl's CombineChannelsForMasking and DiffPrecompute.
__global__ void masking_activity(const float* __restrict__ psycho, std::size_t pixels,
                                 float sqrt_bias, float* __restrict__ activity) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    const float x_diff{(psycho[UHF_X * pixels + i] + psycho[HF_X * pixels + i]) * 2.5f};
    const float y_diff{fmaf(psycho[UHF_Y * pixels + i], 0.4f, psycho[HF_Y * pixels + i] * 0.4f)};
    const float combined{__fsqrt_rn(fmaf(x_diff, x_diff, y_diff * y_diff))};
    activity[i] = __fsqrt_rn(fmaf(MASK_MUL, fabsf(combined), MASK_BIAS)) - sqrt_bias;
}

__device__ void store_min3(float v, float& min0, float& min1, float& min2) {
    if (v < min2) {
        if (v < min0) {
            min2 = min1;
            min1 = min0;
            min0 = v;
        } else if (v < min1) {
            min2 = min1;
            min1 = v;
        } else {
            min2 = v;
        }
    }
}

__device__ double mask_value(double delta, double offset, double scaler, double mul) {
    const double c{mul / fma(scaler, delta, offset)};
    const double value{GLOBAL_SCALE * (1.0 + c)};
    return value * value;
}

// libjxl's FuzzyErosion of the reference's blurred activity, then MaskY and
// MaskDcY.
__global__ void reference_masks(const float* __restrict__ blurred, ImageSize size,
                                float* __restrict__ mask_ac, float* __restrict__ mask_dc) {
    constexpr std::int32_t STEP{3};
    const std::size_t i{thread_index()};
    if (i >= size.pixels()) {
        return;
    }
    const std::int32_t width{static_cast<std::int32_t>(size.width)};
    const std::int32_t height{static_cast<std::int32_t>(size.height)};
    const std::int32_t y{static_cast<std::int32_t>(i / size.width)};
    const std::int32_t x{static_cast<std::int32_t>(i % size.width)};
    const auto at = [&](std::int32_t dx, std::int32_t dy) {
        return blurred[static_cast<std::size_t>(y + dy) * size.width + (x + dx)];
    };
    float min0{at(0, 0)};
    float min1{2 * min0};
    float min2{min1};
    if (x >= STEP) {
        store_min3(at(-STEP, 0), min0, min1, min2);
        if (y >= STEP) {
            store_min3(at(-STEP, -STEP), min0, min1, min2);
        }
        if (y < height - STEP) {
            store_min3(at(-STEP, STEP), min0, min1, min2);
        }
    }
    if (x < width - STEP) {
        store_min3(at(STEP, 0), min0, min1, min2);
        if (y >= STEP) {
            store_min3(at(STEP, -STEP), min0, min1, min2);
        }
        if (y < height - STEP) {
            store_min3(at(STEP, STEP), min0, min1, min2);
        }
    }
    if (y >= STEP) {
        store_min3(at(0, -STEP), min0, min1, min2);
    }
    if (y < height - STEP) {
        store_min3(at(0, STEP), min0, min1, min2);
    }
    const float mask{fmaf(0.25f, min2, fmaf(0.45f, min0, 0.3f * min1))};
    mask_ac[i] = static_cast<float>(mask_value(mask, MASK_Y_OFFSET, MASK_Y_SCALER, MASK_Y_MUL));
    mask_dc[i] =
        static_cast<float>(mask_value(mask, MASK_DC_Y_OFFSET, MASK_DC_Y_SCALER, MASK_DC_Y_MUL));
}

__device__ float mask_color(float c0, float c1, float c2, float mask) {
    return fmaf(c2, mask, fmaf(c0, mask, c1 * mask));
}

// libjxl's SetL2Diff of LF, L2Diff of MF B, the mask's error term and
// CombineChannelsToDiffmap.
__global__ void combine_channels(const float* __restrict__ reference,
                                 const float* __restrict__ distorted, const float* __restrict__ ac,
                                 const float* __restrict__ blurred_activity, std::size_t pixels,
                                 float* __restrict__ diffmap) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    const auto difference = [&](std::size_t plane) {
        return reference[plane * pixels + i] - distorted[plane * pixels + i];
    };
    const float lf_x{difference(LF_X)};
    const float lf_y{difference(LF_Y)};
    const float lf_b{difference(LF_B)};
    const float mf_b{difference(MF_B)};
    const float activity{reference[BLURRED_ACTIVITY * pixels + i] - blurred_activity[i]};
    const float ac_y{fmaf(MASK_TO_ERROR_MUL * activity, activity, ac[pixels + i])};
    const float ac_b{fmaf(mf_b * mf_b, W_MF_B, 0.0f)};
    const float mask_ac{reference[MASK_AC * pixels + i]};
    const float mask_dc{reference[MASK_DC * pixels + i]};
    const float dc{mask_color((lf_x * lf_x) * W_LF_X, (lf_y * lf_y) * W_LF_Y,
                              (lf_b * lf_b) * W_LF_B, mask_dc)};
    diffmap[i] = __fsqrt_rn(dc + mask_color(ac[i], ac_y, ac_b, mask_ac));
}

// libjxl's AddSupersampled2x.
__global__ void add_supersampled(const float* __restrict__ subsampled, ImageSize sub_size,
                                 ImageSize size, float* __restrict__ diffmap) {
    const std::size_t i{thread_index()};
    if (i >= size.pixels()) {
        return;
    }
    const std::size_t y{i / size.width};
    const std::size_t x{i % size.width};
    const float mixed{static_cast<float>(diffmap[i] * SUPERSAMPLED_MIX)};
    diffmap[i] = mixed + SUBSAMPLED_WEIGHT * subsampled[y / 2 * sub_size.width + x / 2];
}

// Maximum of non-negative values, as the bits of a float.
__global__ void __launch_bounds__(THREADS)
    maximum(const float* __restrict__ values, std::size_t count,
            std::uint32_t* __restrict__ result) {
    float local{0.0f};
    for (std::size_t i{thread_index()}; i < count;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        local = fmaxf(local, values[i]);
    }
    for (std::int32_t offset{WARP / 2}; offset > 0; offset /= 2) {
        local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    }
    if (threadIdx.x % WARP == 0) {
        atomicMax(result, __float_as_uint(local));
    }
}

}  // namespace

GpuButteraugli::GpuButteraugli(const std::uint8_t* reference, std::uint32_t width,
                               std::uint32_t height) {
    if (width < MIN_SIZE || height < MIN_SIZE) {
        return;
    }
    levels_.push_back({width, height});
    const ImageSize subsampled{(width + 1) / 2, (height + 1) / 2};
    if (subsampled.width >= MIN_SIZE && subsampled.height >= MIN_SIZE) {
        levels_.push_back(subsampled);
    }
    const std::array<float, 256> table{linear_table()};
    linear_table_ = uploaded(table.data(), table.size());
    const std::size_t pixels{levels_[0].pixels()};
    for (std::size_t level{0}; level < levels_.size(); ++level) {
        linear_[level] = allocate<float>(3 * levels_[level].pixels());
        diffmap_[level] = allocate<float>(levels_[level].pixels());
        reference_.push_back(allocate<float>(REFERENCE_PLANES * levels_[level].pixels()));
    }
    opsin_ = allocate<float>(3 * pixels);
    psycho_ = allocate<float>(PSYCHO_PLANES * pixels);
    row_blurred_ = allocate<float>(pixels);
    activity_ = allocate<float>(pixels);
    blurred_activity_ = allocate<float>(pixels);
    ac_ = allocate<float>(2 * pixels);
    maximum_ = allocate<std::uint32_t>(1);

    linearize(reference);
    for (std::size_t level{0}; level < levels_.size(); ++level) {
        const ImageSize size{levels_[level]};
        const DevicePtr<float>& planes{reference_[level]};
        psycho_image(level, planes.get());
        masking_activity<<<blocks(size.pixels()), THREADS>>>(planes.get(), size.pixels(),
                                                             std::sqrt(MASK_BIAS), activity_.get());
        check(cudaGetLastError(), "masking_activity");
        blur(activity_.get(), size, SIGMA_MASK, row_blurred_.get(),
             plane(planes, size, BLURRED_ACTIVITY));
        reference_masks<<<blocks(size.pixels()), THREADS>>>(plane(planes, size, BLURRED_ACTIVITY),
                                                            size, plane(planes, size, MASK_AC),
                                                            plane(planes, size, MASK_DC));
        check(cudaGetLastError(), "reference_masks");
    }
    check(cudaDeviceSynchronize(), "butteraugli reference");
}

double GpuButteraugli::score(const std::uint8_t* distorted) {
    if (levels_.empty()) {
        return 0.0;
    }
    linearize(distorted);
    for (std::size_t level{levels_.size()}; level-- > 0;) {
        diffmap(level);
    }
    const ImageSize size{levels_[0]};
    if (levels_.size() > 1) {
        add_supersampled<<<blocks(size.pixels()), THREADS>>>(diffmap_[1].get(), levels_[1], size,
                                                             diffmap_[0].get());
        check(cudaGetLastError(), "add_supersampled");
    }
    check(cudaMemset(maximum_.get(), 0, sizeof(std::uint32_t)), "cudaMemset");
    maximum<<<std::min(blocks(size.pixels()), 1024u), THREADS>>>(diffmap_[0].get(), size.pixels(),
                                                                 maximum_.get());
    check(cudaGetLastError(), "maximum");
    std::uint32_t bits{0};
    check(cudaMemcpy(&bits, maximum_.get(), sizeof(bits), cudaMemcpyDeviceToHost), "cudaMemcpy");
    float result{0.0f};
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void GpuButteraugli::linearize(const std::uint8_t* rgb) {
    lookup_planar(rgb, linear_table_.get(), levels_[0].pixels(), linear_[0].get());
    if (levels_.size() > 1) {
        subsample<<<blocks(3 * levels_[1].pixels()), THREADS>>>(linear_[0].get(), levels_[0],
                                                                linear_[1].get(), levels_[1]);
        check(cudaGetLastError(), "subsample");
    }
}

void GpuButteraugli::psycho_image(std::size_t level, float* psycho) {
    const ImageSize size{levels_[level]};
    const std::size_t pixels{size.pixels()};
    const auto at = [&](std::size_t index) { return psycho + index * pixels; };
    const std::int32_t scalar_from{separable5_scalar_from(static_cast<std::int32_t>(size.width))};
    opsin_blur<<<blocks(3 * pixels), THREADS>>>(
        linear_[level].get(), size, opsin_blur_weights(), scalar_from,
        size.width >= SEPARABLE5_LANES + SEPARABLE5_RADIUS, opsin_.get());
    check(cudaGetLastError(), "opsin_blur");
    opsin_dynamics<<<blocks(pixels), THREADS>>>(linear_[level].get(), pixels, opsin_.get());
    check(cudaGetLastError(), "opsin_dynamics");

    for (std::size_t c{0}; c < 3; ++c) {
        blur(opsin_.get() + c * pixels, size, SIGMA_LF, row_blurred_.get(), at(LF_X + c));
    }
    separate_lf_and_mf<<<blocks(pixels), THREADS>>>(opsin_.get(), pixels, psycho);
    check(cudaGetLastError(), "separate_lf_and_mf");

    blur(at(MF_X), size, SIGMA_HF, row_blurred_.get(), at(HF_X));
    blur(at(MF_Y), size, SIGMA_HF, row_blurred_.get(), at(HF_Y));
    blur(at(MF_B), size, SIGMA_HF, row_blurred_.get(), at(MF_B));
    separate_mf_and_hf<<<blocks(pixels), THREADS>>>(pixels, psycho);
    check(cudaGetLastError(), "separate_mf_and_hf");

    blur(at(HF_X), size, SIGMA_UHF, row_blurred_.get(), at(UHF_X));
    blur(at(HF_Y), size, SIGMA_UHF, row_blurred_.get(), at(UHF_Y));
    separate_hf_and_uhf<<<blocks(pixels), THREADS>>>(pixels, psycho);
    check(cudaGetLastError(), "separate_hf_and_uhf");
}

void GpuButteraugli::diffmap(std::size_t level) {
    const ImageSize size{levels_[level]};
    const std::size_t pixels{size.pixels()};
    psycho_image(level, psycho_.get());

    float* const ac_x{ac_.get()};
    float* const ac_y{ac_.get() + pixels};
    check(cudaMemset(ac_.get(), 0, 2 * pixels * sizeof(float)), "cudaMemset");
    malta(level, UHF_Y, false, W_UHF_MALTA, NORM1_UHF, ac_y);
    malta(level, UHF_X, false, W_UHF_MALTA_X, NORM1_UHF_X, ac_x);
    malta(level, HF_Y, true, W_HF_MALTA, NORM1_HF, ac_y);
    malta(level, HF_X, true, W_HF_MALTA_X, NORM1_HF_X, ac_x);
    malta(level, MF_Y, true, W_MF_MALTA, NORM1_MF, ac_y);
    malta(level, MF_X, true, W_MF_MALTA_X, NORM1_MF_X, ac_x);
    const float* const reference{reference_[level].get()};
    l2_differences<<<blocks(pixels), THREADS>>>(reference, psycho_.get(), pixels, ac_.get());
    check(cudaGetLastError(), "l2_differences");

    masking_activity<<<blocks(pixels), THREADS>>>(psycho_.get(), pixels, std::sqrt(MASK_BIAS),
                                                  activity_.get());
    check(cudaGetLastError(), "masking_activity");
    blur(activity_.get(), size, SIGMA_MASK, row_blurred_.get(), blurred_activity_.get());
    combine_channels<<<blocks(pixels), THREADS>>>(reference, psycho_.get(), ac_.get(),
                                                  blurred_activity_.get(), pixels,
                                                  diffmap_[level].get());
    check(cudaGetLastError(), "combine_channels");
}

void GpuButteraugli::malta(std::size_t level, std::size_t plane, bool low_frequency, double weight,
                           double norm1, float* ac) {
    constexpr double MULLI{0.39905817637};
    constexpr double MULLI_LF{0.611612573796};
    const ImageSize size{levels_[level]};
    const std::size_t pixels{size.pixels()};
    malta_differences<<<blocks(pixels), THREADS>>>(
        reference_[level].get() + plane * pixels, psycho_.get() + plane * pixels, pixels,
        malta_weights(weight, norm1, low_frequency ? MULLI_LF : MULLI), activity_.get());
    check(cudaGetLastError(), "malta_differences");
    const dim3 tiles{(size.width + MALTA_TILE_WIDTH - 1) / MALTA_TILE_WIDTH,
                     (size.height + MALTA_TILE_HEIGHT - 1) / MALTA_TILE_HEIGHT};
    const dim3 tile{MALTA_TILE_WIDTH, MALTA_TILE_HEIGHT};
    if (low_frequency) {
        malta_units<true><<<tiles, tile>>>(activity_.get(), size, ac);
    } else {
        malta_units<false><<<tiles, tile>>>(activity_.get(), size, ac);
    }
    check(cudaGetLastError(), "malta_units");
}

}  // namespace cujpegxl::tools
