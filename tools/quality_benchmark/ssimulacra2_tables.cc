// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Every expression mirrors libjxl's operation order and types; the target is
// built without floating-point contraction, so they round the same way.

#include "ssimulacra2_tables.h"

#include <cmath>
#include <cstddef>

namespace cujpegxl::tools {
namespace {

using Matrix3 = std::array<std::array<double, 3>, 3>;
using Vector3 = std::array<double, 3>;

Matrix3 inverse(const Matrix3& m) {
    Matrix3 t{};
    t[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    t[0][1] = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    t[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    t[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    t[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    t[1][2] = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    t[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    t[2][1] = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    t[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    const double det{m[0][0] * t[0][0] + m[0][1] * t[1][0] + m[0][2] * t[2][0]};
    const double inverse_det{1.0 / det};
    for (auto& row : t) {
        for (double& value : row) {
            value *= inverse_det;
        }
    }
    return t;
}

Vector3 multiply(const Matrix3& a, const Vector3& b) {
    Vector3 c{};
    for (std::size_t y{0}; y < 3; ++y) {
        double e{0};
        for (std::size_t x{0}; x < 3; ++x) {
            e += a[y][x] * b[x];
        }
        c[y] = e;
    }
    return c;
}

}  // namespace

RecursiveGaussian recursive_gaussian(double sigma) {
    constexpr double PI{3.141592653589793238};
    // libjxl rounds through roundf, so in single precision.
    const double radius{std::round(static_cast<float>(3.2795 * sigma + 0.2546))};

    const double pi_div_2r{PI / (2.0 * radius)};
    const Vector3 omega{pi_div_2r, 3.0 * pi_div_2r, 5.0 * pi_div_2r};

    const double p_1{+1.0 / std::tan(0.5 * omega[0])};
    const double p_3{-1.0 / std::tan(0.5 * omega[1])};
    const double p_5{+1.0 / std::tan(0.5 * omega[2])};

    const double r_1{+p_1 * p_1 / std::sin(omega[0])};
    const double r_3{-p_3 * p_3 / std::sin(omega[1])};
    const double r_5{+p_5 * p_5 / std::sin(omega[2])};

    const double neg_half_sigma2{-0.5 * sigma * sigma};
    const double recip_radius{1.0 / radius};
    Vector3 rho{};
    for (std::size_t i{0}; i < 3; ++i) {
        rho[i] = std::exp(neg_half_sigma2 * omega[i] * omega[i]) * recip_radius;
    }

    const double d_13{p_1 * r_3 - r_1 * p_3};
    const double d_35{p_3 * r_5 - r_3 * p_5};
    const double d_51{p_5 * r_1 - r_5 * p_1};

    const double recip_d13{1.0 / d_13};
    const double zeta_15{d_35 * recip_d13};
    const double zeta_35{d_51 * recip_d13};

    const Matrix3 a{{{p_1, p_3, p_5}, {r_1, r_3, r_5}, {zeta_15, zeta_35, 1}}};
    const Vector3 gamma{1, radius * radius - sigma * sigma,
                        zeta_15 * rho[0] + zeta_35 * rho[1] + rho[2]};
    const Vector3 beta{multiply(inverse(a), gamma)};

    RecursiveGaussian g{.radius = static_cast<std::int32_t>(radius)};
    for (std::size_t i{0}; i < 3; ++i) {
        const double n2{-beta[i] * std::cos(omega[i] * (radius + 1.0))};
        const double d1{-2.0 * std::cos(omega[i])};
        const double d_2{d1 * d1};
        g.n2[i] = static_cast<float>(n2);
        g.d1[i] = static_cast<float>(d1);
        g.mul_prev[4 * i + 0] = static_cast<float>(-d1);
        g.mul_prev[4 * i + 1] = static_cast<float>(d_2 - 1.0);
        g.mul_prev[4 * i + 2] = static_cast<float>(-d_2 * d1 + 2.0 * d1);
        g.mul_prev[4 * i + 3] = static_cast<float>(d_2 * d_2 - 3.0 * d_2 + 1.0);
        g.mul_prev2[4 * i + 0] = -1.0f;
        g.mul_prev2[4 * i + 1] = static_cast<float>(d1);
        g.mul_prev2[4 * i + 2] = static_cast<float>(-d_2 + 1.0);
        g.mul_prev2[4 * i + 3] = static_cast<float>(d_2 * d1 - 2.0 * d1);
        g.mul_in[4 * i + 0] = static_cast<float>(n2);
        g.mul_in[4 * i + 1] = static_cast<float>(-d1 * n2);
        g.mul_in[4 * i + 2] = static_cast<float>(d_2 * n2 - n2);
        g.mul_in[4 * i + 3] = static_cast<float>(-d_2 * d1 * n2 + 2.0 * d1 * n2);
    }
    return g;
}

std::array<float, 256> srgb_to_linear_table() {
    constexpr std::array<float, 5> P{2.200248328e-04f, 1.043637593e-02f, 1.624820318e-01f,
                                     7.961564959e-01f, 8.210152774e-01f};
    constexpr std::array<float, 5> Q{2.631846970e-01f, 1.076976492e+00f, 4.987528350e-01f,
                                     -5.512498495e-02f, 6.521209011e-03f};
    constexpr float THRESHOLD{0.04045f};
    constexpr float LOW_DIV_INV{1.0f / 12.92f};
    std::array<float, 256> table{};
    for (std::size_t value{0}; value < table.size(); ++value) {
        const float x{static_cast<float>(value) / 255.0f};
        float p{P[4]};
        float q{Q[4]};
        for (std::size_t i{4}; i > 0; --i) {
            p = std::fma(p, x, P[i - 1]);
            q = std::fma(q, x, Q[i - 1]);
        }
        table[value] = x > THRESHOLD ? p / q : x * LOW_DIV_INV;
    }
    return table;
}

}  // namespace cujpegxl::tools
