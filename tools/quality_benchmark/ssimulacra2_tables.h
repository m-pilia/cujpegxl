// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_TOOLS_QUALITY_BENCHMARK_SSIMULACRA2_TABLES_H_
#define CUJPEGXL_TOOLS_QUALITY_BENCHMARK_SSIMULACRA2_TABLES_H_

#include <array>
#include <cstdint>

namespace cujpegxl::tools {

// Coefficients of the recursive Gaussian of Charalampidis [2016], laid out as
// libjxl 0.11.2's RecursiveGaussian: per term k of {1, 3, 5}, entry 4 * k + l
// of the mul_* tables is the multiplier of lane l in a 4-output step. Plain
// arrays, since kernels index them and libstdc++'s checked std::array
// accessors do not compile for the device.
struct RecursiveGaussian {
    std::int32_t radius;
    float n2[3];
    float d1[3];
    float mul_in[12];
    float mul_prev[12];
    float mul_prev2[12];
};

// Bit-identical to libjxl's CreateRecursiveGaussian on a host without fused
// multiply-add contraction.
RecursiveGaussian recursive_gaussian(double sigma);

// Linear value of each 8-bit sRGB sample, bit-identical to libjxl's TF_SRGB on
// an FMA target.
std::array<float, 256> srgb_to_linear_table();

}  // namespace cujpegxl::tools

#endif  // CUJPEGXL_TOOLS_QUALITY_BENCHMARK_SSIMULACRA2_TABLES_H_
