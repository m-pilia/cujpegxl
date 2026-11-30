// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_XYB_IMPL_CUH_
#define CUJPEGXL_SRC_XYB_IMPL_CUH_

#include <cuda_runtime.h>

#include "input_format.h"

// Per-sample conversion chain to the XYB opsin values: Y'CbCr -> R'G'B' ->
// linear RGB -> XYB. An input enters at the stage of its colour encoding.

namespace cujpegxl {

// libjxl opsin absorbance matrix (jxl::cms::kOpsinAbsorbanceMatrix) and bias.
// The intensity-target multiplier is 1.0 for 8-bit SDR (intensity_target=255).
constexpr float M00{0.30f};
constexpr float M02{0.078f};
constexpr float M01{1.0f - M02 - M00};
constexpr float M10{0.23f};
constexpr float M12{0.078f};
constexpr float M11{1.0f - M12 - M10};
constexpr float M20{0.24342268924547819f};
constexpr float M21{0.20476744424496821f};
constexpr float M22{1.0f - M20 - M21};
constexpr float OPSIN_BIAS{0.0037930732552754493f};
// The correctly rounded cube root of OPSIN_BIAS, which cbrt_normal returns for it.
constexpr float CBRT_OPSIN_BIAS{0x1.3f64eap-3f};

constexpr float CHROMA_CENTER{128.0f / 255.0f};

// libdevice's __powf and CUDA 12's cbrtf without their handling of denormal,
// zero, negative and infinite operands: the flushing lg2 and ex2 give
// libdevice's results while the lg2 operand is normal and the ex2 operand is at
// least -126.
__device__ inline float pow_normal(float base, float exponent) {
    return __nvvm_ex2_approx_ftz_f(exponent * __nvvm_lg2_approx_ftz_f(base));
}

// cbrtf(v) for positive normal v: CUDA 12 libdevice's estimate and Newton step.
__device__ inline float cbrt_normal(float v) {
    constexpr float THIRD{1.0f / 3.0f};
    const float estimate{__nvvm_ex2_approx_ftz_f(THIRD * __nvvm_lg2_approx_ftz_f(v))};
    const float residual{fmaf(__nvvm_rcp_approx_ftz_f(estimate * estimate), -v, estimate)};
    return fmaf(residual, -THIRD, estimate);
}

// The power's base is at least 0.055 / 1.055 for encoded in [0, 1], where the
// result is in [0, 1].
__device__ inline float srgb_to_linear(float encoded) {
    return encoded <= 0.04045f ? encoded * (1.0f / 12.92f)
                               : pow_normal((encoded + 0.055f) * (1.0f / 1.055f), 2.4f);
}

__device__ inline float clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

// From the normalized (0..1) samples; R'G'B' in [0, 1]. The luma scaling is one
// fused multiply-add, exact for full range.
__device__ inline float3 ycbcr_to_srgb(float luma_sample, float cb_sample, float cr_sample,
                                       const YcbcrCoefficients& k) {
    const float luma{fmaf(luma_sample, k.luma_scale, k.luma_bias)};
    const float cb{cb_sample - CHROMA_CENTER};
    const float cr{cr_sample - CHROMA_CENTER};
    return {clamp01(luma + k.cr_to_r * cr), clamp01(luma - k.cb_to_g * cb - k.cr_to_g * cr),
            clamp01(luma + k.cb_to_b * cb)};
}

// For R'G'B' in [0, 1].
__device__ inline float3 srgb_to_linear(float3 srgb) {
    return {srgb_to_linear(srgb.x), srgb_to_linear(srgb.y), srgb_to_linear(srgb.z)};
}

// The raw ToXYB opsin values (not ScaleXYB'd) of libjxl, as (X, Y, B).
__device__ inline float3 linear_rgb_to_xyb(float3 rgb) {
    const float r{rgb.x};
    const float g{rgb.y};
    const float b{rgb.z};
    // r, g and b are non-negative, so the mixes are at least OPSIN_BIAS.
    const float m0{cbrt_normal(M00 * r + M01 * g + M02 * b + OPSIN_BIAS) - CBRT_OPSIN_BIAS};
    const float m1{cbrt_normal(M10 * r + M11 * g + M12 * b + OPSIN_BIAS) - CBRT_OPSIN_BIAS};
    const float m2{cbrt_normal(M20 * r + M21 * g + M22 * b + OPSIN_BIAS) - CBRT_OPSIN_BIAS};

    return {0.5f * (m0 - m1), 0.5f * (m0 + m1), m2};
}

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_XYB_IMPL_CUH_
