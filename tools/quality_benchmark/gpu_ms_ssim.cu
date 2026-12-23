// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "gpu_ms_ssim.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

#include "cuda_common.cuh"

namespace cujpegxl::tools {
namespace {

constexpr std::array<double, 5> SCALE_WEIGHTS{0.0448, 0.2856, 0.3001, 0.2363, 0.1333};
constexpr std::int32_t WINDOW{11};
constexpr std::int32_t HALO{WINDOW - 1};
constexpr double WINDOW_SIGMA{1.5};
constexpr float C1{(0.01f * 255.0f) * (0.01f * 255.0f)};
constexpr float C2{(0.03f * 255.0f) * (0.03f * 255.0f)};

// Window positions covered by one warp: a strip of WARP columns.
constexpr std::uint32_t STRIP_ROWS{64};
constexpr std::uint32_t WARPS{THREADS / WARP};

struct Window {
    float weights[WINDOW];
};

Window gaussian_window() {
    std::array<double, WINDOW> values{};
    for (std::int32_t i{0}; i < WINDOW; ++i) {
        const double x{static_cast<double>(i - WINDOW / 2)};
        values[i] = std::exp(-x * x / (2.0 * WINDOW_SIGMA * WINDOW_SIGMA));
    }
    const double sum{std::accumulate(values.begin(), values.end(), 0.0)};
    Window window{};
    for (std::int32_t i{0}; i < WINDOW; ++i) {
        window.weights[i] = static_cast<float>(values[i] / sum);
    }
    return window;
}

// Positions of the window inside an image that holds it.
constexpr ImageSize window_positions(ImageSize size) {
    return {size.width - HALO, size.height - HALO};
}

constexpr std::uint32_t strip_columns(ImageSize positions) {
    return (positions.width + WARP - 1) / WARP;
}

constexpr std::uint32_t strip_count(ImageSize size) {
    const ImageSize positions{window_positions(size)};
    return strip_columns(positions) * ((positions.height + STRIP_ROWS - 1) / STRIP_ROWS);
}

__global__ void luma(const std::uint8_t* __restrict__ rgb, std::size_t pixels,
                     float* __restrict__ out) {
    const std::size_t i{thread_index()};
    if (i < pixels) {
        out[i] = static_cast<float>(scaled_luma(rgb + 3 * i)) * (1.0f / LUMA_SCALE);
    }
}

// Vertical window over a stream of rows, in transposed form: every row is
// added to the sums of all the windows that contain it.
class ColumnFilter {
public:
    // Returns the sum of the window that ends at this row.
    __device__ float push(float value, const Window& window) {
        const float complete{fmaf(window.weights[HALO], value, pending_[0])};
        for (std::int32_t i{0}; i < HALO - 1; ++i) {
            pending_[i] = fmaf(window.weights[HALO - 1 - i], value, pending_[i + 1]);
        }
        pending_[HALO - 1] = window.weights[0] * value;
        return complete;
    }

private:
    float pending_[HALO]{};
};

// Sums, per strip, the contrast-structure term over the window positions,
// multiplied by the luminance term if `with_luminance`.
__global__ void __launch_bounds__(THREADS)
    ssim_sums(const float* __restrict__ reference, const float* __restrict__ distorted,
              ImageSize size, Window window, bool with_luminance, double* __restrict__ sums) {
    __shared__ float rows[WARPS][2][WARP + HALO];
    const std::uint32_t warp{threadIdx.x / WARP};
    const std::int32_t lane{static_cast<std::int32_t>(threadIdx.x % WARP)};
    const std::uint32_t strip{blockIdx.x * WARPS + warp};
    if (strip >= strip_count(size)) {
        return;
    }
    const ImageSize positions{window_positions(size)};
    const std::uint32_t x{strip % strip_columns(positions) * WARP + lane};
    const std::uint32_t first_y{strip / strip_columns(positions) * STRIP_ROWS};
    const std::uint32_t end_y{std::min(first_y + STRIP_ROWS, positions.height) + HALO};
    // Subtracted from the strip's samples: the rounding of the variances grows
    // with the square of their magnitude.
    const float centre{reference[static_cast<std::size_t>((first_y + end_y) / 2) * size.width +
                                 std::min(x - lane + WARP / 2, size.width - 1)]};
    float (&row)[2][WARP + HALO]{rows[warp]};

    ColumnFilter mean_r{};
    ColumnFilter mean_d{};
    ColumnFilter mean_rr{};
    ColumnFilter mean_dd{};
    ColumnFilter mean_rd{};
    double sum{0.0};
    for (std::uint32_t y{first_y}; y < end_y; ++y) {
        const std::size_t row_start{static_cast<std::size_t>(y) * size.width};
        if (x < size.width) {
            row[0][lane] = reference[row_start + x] - centre;
            row[1][lane] = distorted[row_start + x] - centre;
        }
        if (lane < HALO && x + WARP < size.width) {
            row[0][lane + WARP] = reference[row_start + x + WARP] - centre;
            row[1][lane + WARP] = distorted[row_start + x + WARP] - centre;
        }
        __syncwarp();
        float r{0.0f};
        float d{0.0f};
        float rr{0.0f};
        float dd{0.0f};
        float rd{0.0f};
        if (x < positions.width) {
            for (std::int32_t i{0}; i < WINDOW; ++i) {
                const float sample_r{row[0][lane + i]};
                const float sample_d{row[1][lane + i]};
                const float weighted_r{window.weights[i] * sample_r};
                const float weighted_d{window.weights[i] * sample_d};
                r += weighted_r;
                d += weighted_d;
                rr = fmaf(weighted_r, sample_r, rr);
                dd = fmaf(weighted_d, sample_d, dd);
                rd = fmaf(weighted_r, sample_d, rd);
            }
        }
        __syncwarp();
        const float mu_r{mean_r.push(r, window)};
        const float mu_d{mean_d.push(d, window)};
        const float mu_rr{mean_rr.push(rr, window)};
        const float mu_dd{mean_dd.push(dd, window)};
        const float mu_rd{mean_rd.push(rd, window)};
        if (y >= first_y + HALO && x < positions.width) {
            const float mu_product{mu_r * mu_d};
            const float mu_squares{fmaf(mu_r, mu_r, mu_d * mu_d)};
            float term{(2.0f * (mu_rd - mu_product) + C2) / ((mu_rr + mu_dd) - mu_squares + C2)};
            if (with_luminance) {
                const float luma_r{mu_r + centre};
                const float luma_d{mu_d + centre};
                term *=
                    (2.0f * luma_r * luma_d + C1) / (fmaf(luma_r, luma_r, luma_d * luma_d) + C1);
            }
            sum += term;
        }
    }
    for (std::int32_t offset{WARP / 2}; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        sums[strip] = sum;
    }
}

}  // namespace

GpuMsSsim::GpuMsSsim(const std::uint8_t* reference, ImageSize size) {
    if (std::min(size.width, size.height) < MIN_SIDE) {
        return;
    }
    std::size_t strips{0};
    while (scales_.size() < SCALE_WEIGHTS.size()) {
        scales_.push_back(size);
        reference_.push_back(allocate<float>(size.pixels()));
        distorted_.push_back(allocate<float>(size.pixels()));
        strips += strip_count(size);
        size = halved(size);
    }
    partial_sums_ = allocate<double>(strips);
    luma_pyramid(reference, reference_);
}

std::optional<double> GpuMsSsim::score(const std::uint8_t* distorted) {
    if (scales_.empty()) {
        return std::nullopt;
    }
    luma_pyramid(distorted, distorted_);
    const Window window{gaussian_window()};
    std::size_t strips{0};
    for (std::size_t scale{0}; scale < scales_.size(); ++scale) {
        const std::uint32_t scale_strips{strip_count(scales_[scale])};
        ssim_sums<<<(scale_strips + WARPS - 1) / WARPS, THREADS>>>(
            reference_[scale].get(), distorted_[scale].get(), scales_[scale], window,
            scale + 1 == scales_.size(), partial_sums_.get() + strips);
        check(cudaGetLastError(), "ssim_sums");
        strips += scale_strips;
    }

    std::vector<double> partials(strips);
    check(cudaMemcpy(partials.data(), partial_sums_.get(), partials.size() * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy");
    double ms_ssim{1.0};
    auto first{partials.cbegin()};
    for (std::size_t scale{0}; scale < scales_.size(); ++scale) {
        const auto last{first + strip_count(scales_[scale])};
        const double mean{std::accumulate(first, last, 0.0) /
                          static_cast<double>(window_positions(scales_[scale]).pixels())};
        ms_ssim *= std::pow(std::max(mean, 0.0), SCALE_WEIGHTS[scale]);
        first = last;
    }
    return ms_ssim;
}

void GpuMsSsim::luma_pyramid(const std::uint8_t* rgb,
                             const std::vector<DevicePtr<float>>& pyramid) const {
    luma<<<blocks(scales_[0].pixels()), THREADS>>>(rgb, scales_[0].pixels(), pyramid[0].get());
    check(cudaGetLastError(), "luma");
    for (std::size_t scale{1}; scale < scales_.size(); ++scale) {
        downsample(pyramid[scale - 1].get(), scales_[scale - 1], 1, pyramid[scale].get());
    }
}

}  // namespace cujpegxl::tools
