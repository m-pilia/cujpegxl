// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <ios>

#include <gtest/gtest.h>

#include "xyb_math_check.h"

// pow_normal copies libdevice's __powf without its special-value handling, so
// the opsin transform's output is byte-identical for every input, not only the
// golden corpus. These tests compare it bitwise with libdevice over every float
// of domains that contain the transform's operands, and fail if the copy is
// edited, if libdevice (CUDA) or the compiler changes either side, or on a GPU
// whose flushing and non-flushing approximations differ on normal operands.
// That callers stay within the domains is not tested.
namespace cujpegxl {
namespace {

constexpr std::uint32_t float_bits(std::uint32_t biased_exponent) {
    return biased_exponent << 23;
}

// Every positive normal base, for which the ex2 operand stays above -43.
TEST(XybImplGpuTest, PowNormalMatchesLibdeviceForTheCubeRoot) {
    const auto mismatches{pow_normal_mismatches(1.0f / 3.0f, float_bits(1), float_bits(255) - 1)};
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

// The opsin transform subtracts the constant in place of the bias's cube root.
TEST(XybImplGpuTest, CbrtOpsinBiasIsTheCubeRootOfTheBias) {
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
