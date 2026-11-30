// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <ios>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include "xyb_math_check.h"

// pow_normal and cbrt_normal copy libdevice's __powf and CUDA 12's cbrtf
// without their special-value handling, so the opsin transform's output is
// byte-identical for every input, not only the golden corpus. These tests
// compare them bitwise with libdevice over every float of domains that contain
// the transform's operands, and fail if the copies are edited, if libdevice
// (CUDA) or the compiler changes either side, or on a GPU whose flushing and
// non-flushing approximations differ on normal operands. That callers stay
// within the domains is not tested. CUDA 13 changed cbrtf's Newton step;
// cbrt_normal keeps CUDA 12's so that builds on either toolkit encode alike,
// and is compared only against CUDA 12's libdevice.
namespace cujpegxl {
namespace {

constexpr std::uint32_t float_bits(std::uint32_t biased_exponent) {
    return biased_exponent << 23;
}

TEST(XybImplGpuTest, CbrtNormalMatchesLibdeviceOnEveryPositiveNormal) {
    if (CUDART_VERSION >= 13000) {
        GTEST_SKIP() << "cbrt_normal copies CUDA 12's cbrtf";
    }
    const auto mismatches{cbrt_normal_mismatches(float_bits(1), float_bits(255) - 1)};
    ASSERT_TRUE(mismatches.has_value());
    EXPECT_EQ(mismatches->count, 0u) << "first at bits 0x" << std::hex << mismatches->first_bits;
}

// Every base in [2^-52, 2^53), where the power and its ex2 operand stay normal.
TEST(XybImplGpuTest, PowNormalMatchesLibdeviceForTheSrgbExponent) {
    const auto mismatches{
        pow_normal_mismatches(2.4f, float_bits(127 - 52), float_bits(127 + 53) - 1)};
    ASSERT_TRUE(mismatches.has_value());
    EXPECT_EQ(mismatches->count, 0u) << "first at bits 0x" << std::hex << mismatches->first_bits;
}

// The opsin transform subtracts the constant in place of cbrt_normal's value.
TEST(XybImplGpuTest, CbrtOpsinBiasIsCbrtNormalOfTheBias) {
    const auto mismatches{cbrt_opsin_bias_mismatches()};
    ASSERT_TRUE(mismatches.has_value());
    EXPECT_EQ(mismatches->count, 0u);
}

// The opsin transform does not clamp srgb_to_linear's results, so it relies on
// every R'G'B' in [0, 1] mapping into [0, 1]. The upper bound is not guaranteed
// by construction: the largest power base is 0.99999994, and the power stays
// within 1 only while the approximate lg2 returns no positive value for bases
// below 1 and the approximate ex2 no value above 1 for non-positive operands.
// Their accuracy there is not specified, so a new GPU architecture, or a
// toolkit that lowers the approximations differently, may break this; the
// clamp is then needed again.
TEST(XybImplGpuTest, SrgbToLinearMapsTheUnitIntervalIntoItself) {
    const auto mismatches{srgb_to_linear_clamp_mismatches(0, float_bits(127))};
    ASSERT_TRUE(mismatches.has_value());
    EXPECT_EQ(mismatches->count, 0u) << "first at bits 0x" << std::hex << mismatches->first_bits;
}

}  // namespace
}  // namespace cujpegxl
