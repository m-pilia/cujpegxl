// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// SSIMULACRA2 follows libjxl 0.13.0's tools/ssimulacra2.cc, gauss_blur.cc and
// enc_xyb.cc operation by operation, in the same types. The target is built
// without floating-point contraction, and fmaf stands exactly where libjxl's
// Highway code, dispatched to AVX2, uses MulAdd, NegMulAdd or NegMulSub.

#include "gpu_scorer.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

#include "cuda_common.cuh"
#include "gpu_butteraugli.h"
#include "gpu_ms_ssim.h"
#include "ssimulacra2_tables.h"

namespace cujpegxl::tools {
namespace {

constexpr std::size_t NUM_SCALES{6};
constexpr std::uint32_t MIN_SCALE_SIZE{8};
constexpr double SIGMA{1.5};
constexpr float C2{0.0009f};
constexpr double PSNR_OF_IDENTICAL{99.0};

constexpr std::uint32_t PSNR_BLOCKS{1024};
constexpr std::uint32_t SUM_BLOCKS{128};
// Per channel: SSIM error, artifact and detail lost, each as sum and sum of
// fourth powers.
constexpr std::size_t SUMS{6};
constexpr std::size_t PARTIALS_PER_SCALE{3 * SUM_BLOCKS * SUMS};

constexpr std::uint32_t ROW_WARPS{2};
// Input columns held per row by the row blur: two chunks of WARP columns.
constexpr std::int32_t ROW_WINDOW{2 * WARP};

constexpr float M02{0.078f};
constexpr float M00{0.30f};
constexpr float M01{1.0f - M02 - M00};
constexpr float M12{0.078f};
constexpr float M10{0.23f};
constexpr float M11{1.0f - M12 - M10};
constexpr float M20{0.24342268924547819f};
constexpr float M21{0.20476744424496821f};
constexpr float M22{1.0f - M20 - M21};
constexpr float OPSIN_BIAS{0.0037930732552754493f};

constexpr std::array<double, 108> WEIGHTS{0.0,
                                          0.0007376606707406586,
                                          0.0,
                                          0.0,
                                          0.0007793481682867309,
                                          0.0,
                                          0.0,
                                          0.0004371155730107379,
                                          0.0,
                                          1.1041726426657346,
                                          0.00066284834129271,
                                          0.00015231632783718752,
                                          0.0,
                                          0.0016406437456599754,
                                          0.0,
                                          1.8422455520539298,
                                          11.441172603757666,
                                          0.0,
                                          0.0007989109436015163,
                                          0.000176816438078653,
                                          0.0,
                                          1.8787594979546387,
                                          10.94906990605142,
                                          0.0,
                                          0.0007289346991508072,
                                          0.9677937080626833,
                                          0.0,
                                          0.00014003424285435884,
                                          0.9981766977854967,
                                          0.00031949755934435053,
                                          0.0004550992113792063,
                                          0.0,
                                          0.0,
                                          0.0013648766163243398,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          7.466890328078848,
                                          0.0,
                                          17.445833984131262,
                                          0.0006235601634041466,
                                          0.0,
                                          0.0,
                                          6.683678146179332,
                                          0.00037724407979611296,
                                          1.027889937768264,
                                          225.20515300849274,
                                          0.0,
                                          0.0,
                                          19.213238186143016,
                                          0.0011401524586618361,
                                          0.001237755635509985,
                                          176.39317598450694,
                                          0.0,
                                          0.0,
                                          24.43300999870476,
                                          0.28520802612117757,
                                          0.0004485436923833408,
                                          0.0,
                                          0.0,
                                          0.0,
                                          34.77906344483772,
                                          44.835625328877896,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0008680556573291698,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0005313191874358747,
                                          0.0,
                                          0.00016533814161379112,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0004179171803251336,
                                          0.0017290828234722833,
                                          0.0,
                                          0.0020827005846636437,
                                          0.0,
                                          0.0,
                                          8.826982764996862,
                                          23.19243343998926,
                                          0.0,
                                          95.1080498811086,
                                          0.9863978034400682,
                                          0.9834382792465353,
                                          0.0012286405048278493,
                                          171.2667255897307,
                                          0.9807858872435379,
                                          0.0,
                                          0.0,
                                          0.0,
                                          0.0005130064588990679,
                                          0.0,
                                          0.00010854057858411537};

// libjxl's CubeRootAndAdd for x >= 0.
__device__ float cube_root_and_add(float x, float add) {
    constexpr std::int32_t EXP_BIAS{0x54800000};
    constexpr std::int32_t EXP_MUL{0x002AAAAA};
    constexpr float ONE_THIRD{1.0f / 3};
    constexpr float FOUR_THIRDS{4.0f / 3};
    const float x_third{ONE_THIRD * x};
    const std::int32_t bits{__float_as_int(x)};
    float r{__int_as_float(bits == 0 ? 0 : EXP_BIAS - (bits >> 23) * EXP_MUL)};
    for (std::int32_t i{0}; i < 3; ++i) {
        const float r2{r * r};
        r = fmaf(-x_third, r2 * r2, FOUR_THIRDS * r);
    }
    float r2{r * r};
    r = fmaf(ONE_THIRD, fmaf(-x, r2 * r2, r), r);
    r2 = r * r;
    return fmaf(r2, x, add);
}

__device__ float absorb(float m0, float m1, float m2, float r, float g, float b,
                        float neg_bias_cbrt) {
    const float mixed{fmaf(m0, r, fmaf(m1, g, fmaf(m2, b, OPSIN_BIAS)))};
    return cube_root_and_add(fmaxf(mixed, 0.0f), neg_bias_cbrt);
}

// `xyb` may be `linear`.
__global__ void linear_to_positive_xyb(const float* linear, std::size_t pixels, float neg_bias_cbrt,
                                       float* xyb) {
    const std::size_t i{thread_index()};
    if (i >= pixels) {
        return;
    }
    const float r{linear[i]};
    const float g{linear[pixels + i]};
    const float b{linear[2 * pixels + i]};
    const float mixed0{absorb(M00, M01, M02, r, g, b, neg_bias_cbrt)};
    const float mixed1{absorb(M10, M11, M12, r, g, b, neg_bias_cbrt)};
    const float mixed2{absorb(M20, M21, M22, r, g, b, neg_bias_cbrt)};
    const float x{0.5f * (mixed0 - mixed1)};
    const float y{0.5f * (mixed0 + mixed1)};
    xyb[i] = x * 14.0f + 0.42f;
    xyb[pixels + i] = y + 0.01f;
    xyb[2 * pixels + i] = (mixed2 - y) + 0.55f;
}

struct Plain {
    const float* a;
    __device__ float operator()(std::size_t i) const { return a[i]; }
};

struct Product {
    const float* a;
    const float* b;
    __device__ float operator()(std::size_t i) const { return a[i] * b[i]; }
};

// libjxl's FastGaussian1D on every row: a scalar start up to the first
// 4-aligned output after the radius, 4-output steps, and a scalar tail. Each
// warp handles WARP rows, one per lane, and stages their inputs and outputs in
// shared memory so that global loads and stores stay coalesced.
template <typename Source>
__global__ void __launch_bounds__(ROW_WARPS* WARP)
    blur_rows(Source source, std::int32_t width, std::uint32_t rows, RecursiveGaussian g,
              float* __restrict__ out) {
    __shared__ float inputs[ROW_WARPS][WARP][ROW_WINDOW + 1];
    __shared__ float outputs[ROW_WARPS][WARP][WARP + 1];
    const std::int32_t lane{static_cast<std::int32_t>(threadIdx.x % WARP)};
    const std::uint32_t warp{threadIdx.x / WARP};
    const std::uint32_t first_row{(blockIdx.x * ROW_WARPS + warp) * WARP};
    if (first_row >= rows) {
        return;
    }
    float (&window)[WARP][ROW_WINDOW + 1]{inputs[warp]};
    float (&staged)[WARP][WARP + 1]{outputs[warp]};
    const auto row_start = [&](std::uint32_t r) {
        return static_cast<std::size_t>(first_row + r) * width;
    };
    const auto row_exists = [&](std::uint32_t r) { return first_row + r < rows; };

    std::int32_t loaded_end{0};
    const auto load_through = [&](std::int32_t column) {
        while (column >= loaded_end && loaded_end < width) {
            __syncwarp();
            const std::int32_t x{loaded_end + lane};
            for (std::uint32_t r{0}; r < WARP; ++r) {
                window[r][x % ROW_WINDOW] =
                    row_exists(r) && x < width ? source(row_start(r) + x) : 0.0f;
            }
            __syncwarp();
            loaded_end += WARP;
        }
    };
    const auto at = [&](std::int32_t x) { return window[lane][x % ROW_WINDOW]; };

    const auto emit = [&](std::int32_t n, float value) {
        staged[lane][n % WARP] = value;
        if (n % WARP == WARP - 1 || n == width - 1) {
            __syncwarp();
            const std::int32_t x{n - n % WARP + lane};
            for (std::uint32_t r{0}; r < WARP; ++r) {
                if (row_exists(r) && x <= n) {
                    out[row_start(r) + x] = staged[r][lane];
                }
            }
            __syncwarp();
        }
    };

    const std::int32_t radius{g.radius};
    float prev[3]{};
    float prev2[3]{};
    const auto step = [&](std::int32_t n) {
        const std::int32_t left{n - radius - 1};
        const std::int32_t right{n + radius - 1};
        load_through(right);
        const float sum{(left >= 0 ? at(left) : 0.0f) + (right < width ? at(right) : 0.0f)};
        for (std::size_t k{0}; k < 3; ++k) {
            float value{sum * g.mul_in[4 * k]};
            value = fmaf(g.mul_prev2[4 * k], prev2[k], value);
            prev2[k] = prev[k];
            value = fmaf(g.mul_prev[4 * k], prev[k], value);
            prev[k] = value;
        }
        return prev[0] + (prev[1] + prev[2]);
    };

    std::int32_t n{1 - radius};
    const std::int32_t first_aligned{(radius + 1 + 3) / 4 * 4};
    for (; n < std::min(first_aligned, width); ++n) {
        const float value{step(n)};
        if (n >= 0) {
            emit(n, value);
        }
    }
    for (; n < width - radius + 1 - 3; n += 4) {
        load_through(n + radius + 2);
        float sums[4]{};
        for (std::int32_t j{0}; j < 4; ++j) {
            sums[j] = at(n - radius - 1 + j) + at(n + radius - 1 + j);
        }
        float lanes[3][4]{};
        for (std::size_t k{0}; k < 3; ++k) {
            for (std::size_t l{0}; l < 4; ++l) {
                // libjxl adds the later inputs with the lane-shifted mul_in;
                // the shifted-in zeros contribute nothing.
                float value{sums[0] * g.mul_in[4 * k + l]};
                for (std::size_t j{1}; j <= l; ++j) {
                    value = fmaf(g.mul_in[4 * k + l - j], sums[j], value);
                }
                value = fmaf(g.mul_prev2[4 * k + l], prev2[k], value);
                value = fmaf(g.mul_prev[4 * k + l], prev[k], value);
                lanes[k][l] = value;
            }
            prev2[k] = lanes[k][2];
            prev[k] = lanes[k][3];
        }
        for (std::size_t l{0}; l < 4; ++l) {
            emit(n + static_cast<std::int32_t>(l), lanes[0][l] + (lanes[1][l] + lanes[2][l]));
        }
    }
    for (; n < width; ++n) {
        emit(n, step(n));
    }
}

// libjxl's FastGaussianVertical, one thread per column of the three planes.
__global__ void blur_columns(const float* __restrict__ in, std::uint32_t width, std::int32_t height,
                             RecursiveGaussian g, float* __restrict__ out) {
    const std::size_t column{thread_index()};
    if (column >= 3 * static_cast<std::size_t>(width)) {
        return;
    }
    const std::size_t base{column / width * width * height + column % width};
    const auto at = [&](std::int32_t y) { return in[base + static_cast<std::size_t>(y) * width]; };
    const std::int32_t radius{g.radius};
    float prev[3]{};
    float prev2[3]{};
    for (std::int32_t n{1 - radius}; n < height; ++n) {
        const std::int32_t top{n - radius - 1};
        const std::int32_t bottom{n + radius - 1};
        const float sum{(top >= 0 ? at(top) : 0.0f) + (bottom < height ? at(bottom) : 0.0f)};
        for (std::size_t k{0}; k < 3; ++k) {
            const float value{fmaf(g.n2[k], sum, fmaf(-g.d1[k], prev[k], -prev2[k]))};
            prev2[k] = prev[k];
            prev[k] = value;
        }
        if (n >= 0) {
            out[base + static_cast<std::size_t>(n) * width] = prev[0] + (prev[1] + prev[2]);
        }
    }
}

__device__ double quartic(double x) {
    x *= x;
    x *= x;
    return x;
}

// libjxl's SSIMMap and EdgeDiffMap sums for channel blockIdx.y, one partial
// per block.
__global__ void __launch_bounds__(THREADS)
    error_sums(const float* __restrict__ reference_xyb, const float* __restrict__ reference_mu,
               const float* __restrict__ reference_sigma_sq, const float* __restrict__ xyb,
               const float* __restrict__ mu, const float* __restrict__ sigma_sq,
               const float* __restrict__ sigma_cross, std::size_t pixels,
               double* __restrict__ partials) {
    __shared__ double shared[SUMS][THREADS];
    double sums[SUMS]{};
    for (std::size_t i{thread_index()}; i < pixels;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::size_t j{blockIdx.y * pixels + i};
        const float mu1{reference_mu[j]};
        const float mu2{mu[j]};
        const float mu11{mu1 * mu1};
        const float mu22{mu2 * mu2};
        const float mu12{mu1 * mu2};
        const float num_m{static_cast<float>(1.0 - (mu1 - mu2) * (mu1 - mu2))};
        const float num_s{2.0f * (sigma_cross[j] - mu12) + C2};
        const float denom_s{(reference_sigma_sq[j] - mu11) + (sigma_sq[j] - mu22) + C2};
        const double ssim{std::max(1.0 - (num_m * num_s / denom_s), 0.0)};
        const double edge{(1.0 + fabsf(xyb[j] - mu2)) / (1.0 + fabsf(reference_xyb[j] - mu1)) -
                          1.0};
        const double artifact{std::max(edge, 0.0)};
        const double detail_lost{std::max(-edge, 0.0)};
        sums[0] += ssim;
        sums[1] += quartic(ssim);
        sums[2] += artifact;
        sums[3] += quartic(artifact);
        sums[4] += detail_lost;
        sums[5] += quartic(detail_lost);
    }
    for (std::size_t k{0}; k < SUMS; ++k) {
        shared[k][threadIdx.x] = sums[k];
    }
    __syncthreads();
    for (std::uint32_t stride{THREADS / 2}; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            for (std::size_t k{0}; k < SUMS; ++k) {
                shared[k][threadIdx.x] += shared[k][threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (std::size_t k{0}; k < SUMS; ++k) {
            partials[(blockIdx.y * SUM_BLOCKS + blockIdx.x) * SUMS + k] = shared[k][0];
        }
    }
}

struct SquaredErrors {
    unsigned long long rgb;
    // Of scaled_luma.
    unsigned long long luma;
};

// One partial per block, which keeps the luma sums from overflowing.
__global__ void __launch_bounds__(THREADS)
    squared_errors(const std::uint8_t* __restrict__ a, const std::uint8_t* __restrict__ b,
                   std::size_t pixels, SquaredErrors* __restrict__ partials) {
    unsigned long long rgb{0};
    unsigned long long luma{0};
    for (std::size_t i{thread_index()}; i < pixels;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::uint8_t* const pixel_a{a + 3 * i};
        const std::uint8_t* const pixel_b{b + 3 * i};
        for (std::size_t c{0}; c < 3; ++c) {
            const std::int32_t difference{pixel_a[c] - pixel_b[c]};
            rgb += static_cast<unsigned long long>(difference * difference);
        }
        const std::int64_t difference{scaled_luma(pixel_a) - scaled_luma(pixel_b)};
        luma += static_cast<unsigned long long>(difference * difference);
    }
    for (std::int32_t offset{WARP / 2}; offset > 0; offset /= 2) {
        rgb += __shfl_down_sync(0xffffffffu, rgb, offset);
        luma += __shfl_down_sync(0xffffffffu, luma, offset);
    }
    if (threadIdx.x % WARP == 0) {
        atomicAdd(&partials[blockIdx.x].rgb, rgb);
        atomicAdd(&partials[blockIdx.x].luma, luma);
    }
}

double psnr(double mean_squared_error) {
    return mean_squared_error == 0.0 ? PSNR_OF_IDENTICAL
                                     : 10.0 * std::log10(255.0 * 255.0 / mean_squared_error);
}

// libjxl's per-scale averages and Msssim::Score. With fewer than NUM_SCALES
// scales, libjxl walks the weights as if the missing scales did not exist.
double ssimulacra2(const std::vector<double>& partials, const std::vector<std::size_t>& pixels) {
    std::vector<std::array<double, 6>> ssim(pixels.size());
    std::vector<std::array<double, 12>> edge(pixels.size());
    for (std::size_t scale{0}; scale < pixels.size(); ++scale) {
        const double one_per_pixels{1.0 / pixels[scale]};
        for (std::size_t c{0}; c < 3; ++c) {
            std::array<double, SUMS> sums{};
            for (std::size_t block{0}; block < SUM_BLOCKS; ++block) {
                for (std::size_t k{0}; k < SUMS; ++k) {
                    sums[k] +=
                        partials[scale * PARTIALS_PER_SCALE + (c * SUM_BLOCKS + block) * SUMS + k];
                }
            }
            const auto norm4 = [&](double sum) {
                return std::sqrt(std::sqrt(one_per_pixels * sum));
            };
            ssim[scale][c * 2] = one_per_pixels * sums[0];
            ssim[scale][c * 2 + 1] = norm4(sums[1]);
            edge[scale][c * 4] = one_per_pixels * sums[2];
            edge[scale][c * 4 + 1] = norm4(sums[3]);
            edge[scale][c * 4 + 2] = one_per_pixels * sums[4];
            edge[scale][c * 4 + 3] = norm4(sums[5]);
        }
    }
    double score{0.0};
    std::size_t i{0};
    for (std::size_t c{0}; c < 3; ++c) {
        for (std::size_t scale{0}; scale < pixels.size(); ++scale) {
            for (std::size_t n{0}; n < 2; ++n) {
                score += WEIGHTS[i] * std::abs(ssim[scale][c * 2 + n]);
                score += WEIGHTS[i + 1] * std::abs(edge[scale][c * 4 + n]);
                score += WEIGHTS[i + 2] * std::abs(edge[scale][c * 4 + n + 2]);
                i += 3;
            }
        }
    }
    score = score * 0.9562382616834844;
    score = 2.326765642916932 * score - 0.020884521182843837 * score * score +
            6.248496625763138e-05 * score * score * score;
    return score > 0 ? 100.0 - 10.0 * std::pow(score, 0.6276336467831387) : 100.0;
}

// SSIMULACRA2 of interleaved 8-bit sRGB images in device memory to one
// reference held on the current device.
class Ssimulacra2 {
public:
    Ssimulacra2(const std::uint8_t* reference, ImageSize size);

    double score(const std::uint8_t* distorted);

private:
    // Each buffer holds the three planes of one scale.
    struct ReferenceScale {
        DevicePtr<float> xyb;
        DevicePtr<float> mu;
        DevicePtr<float> sigma_sq;
    };

    float* linear(std::size_t scale) const { return linear_[scale % 2].get(); }
    // Fills linear(0).
    void load_linear(const std::uint8_t* rgb);
    // Fills `xyb`, which may be linear(scale), from linear(scale), after
    // downsampling the latter to linear(scale + 1).
    void positive_xyb(std::size_t scale, float* xyb);
    template <typename Source>
    void blur(const Source& source, ImageSize size, float* out);

    std::vector<ImageSize> scales_;
    RecursiveGaussian gaussian_;
    DevicePtr<float> srgb_to_linear_;
    std::vector<ReferenceScale> reference_;
    // Ping-pong buffers for consecutive scales of the linear image.
    std::array<DevicePtr<float>, 2> linear_;
    DevicePtr<float> mu_;
    DevicePtr<float> sigma_sq_;
    DevicePtr<float> sigma_cross_;
    DevicePtr<float> row_blurred_;
    DevicePtr<double> partial_sums_;
};

Ssimulacra2::Ssimulacra2(const std::uint8_t* reference, ImageSize size)
    : gaussian_{recursive_gaussian(SIGMA)} {
    // The row blur's window must hold the 2 * radius + 4 columns of one step.
    assert(2 * gaussian_.radius + 4 <= WARP);
    const std::size_t pixels{size.pixels()};
    while (scales_.size() < NUM_SCALES && size.width >= MIN_SCALE_SIZE &&
           size.height >= MIN_SCALE_SIZE) {
        if (!scales_.empty()) {
            size = halved(size);
        }
        scales_.push_back(size);
    }
    if (scales_.empty()) {
        return;
    }

    const std::array<float, 256> table{srgb_to_linear_table()};
    srgb_to_linear_ = uploaded(table.data(), table.size());
    for (std::size_t scale{0}; scale < std::min(scales_.size(), linear_.size()); ++scale) {
        linear_[scale] = allocate<float>(3 * scales_[scale].pixels());
    }
    mu_ = allocate<float>(3 * pixels);
    sigma_sq_ = allocate<float>(3 * pixels);
    sigma_cross_ = allocate<float>(3 * pixels);
    row_blurred_ = allocate<float>(3 * pixels);
    partial_sums_ = allocate<double>(NUM_SCALES * PARTIALS_PER_SCALE);

    load_linear(reference);
    for (std::size_t scale{0}; scale < scales_.size(); ++scale) {
        const std::size_t samples{3 * scales_[scale].pixels()};
        ReferenceScale& planes{reference_.emplace_back(ReferenceScale{
            allocate<float>(samples), allocate<float>(samples), allocate<float>(samples)})};
        positive_xyb(scale, planes.xyb.get());
        blur(Plain{planes.xyb.get()}, scales_[scale], planes.mu.get());
        blur(Product{planes.xyb.get(), planes.xyb.get()}, scales_[scale], planes.sigma_sq.get());
    }
    check(cudaDeviceSynchronize(), "reference pyramid");
}

double Ssimulacra2::score(const std::uint8_t* distorted) {
    if (scales_.empty()) {
        return ssimulacra2({}, {});
    }
    load_linear(distorted);
    std::vector<std::size_t> pixels{};
    for (std::size_t scale{0}; scale < scales_.size(); ++scale) {
        const ImageSize size{scales_[scale]};
        const ReferenceScale& reference{reference_[scale]};
        float* const xyb{linear(scale)};
        positive_xyb(scale, xyb);
        blur(Plain{xyb}, size, mu_.get());
        blur(Product{xyb, xyb}, size, sigma_sq_.get());
        blur(Product{reference.xyb.get(), xyb}, size, sigma_cross_.get());
        error_sums<<<dim3{SUM_BLOCKS, 3}, THREADS>>>(
            reference.xyb.get(), reference.mu.get(), reference.sigma_sq.get(), xyb, mu_.get(),
            sigma_sq_.get(), sigma_cross_.get(), size.pixels(),
            partial_sums_.get() + scale * PARTIALS_PER_SCALE);
        check(cudaGetLastError(), "error_sums");
        pixels.push_back(size.pixels());
    }

    std::vector<double> partials(scales_.size() * PARTIALS_PER_SCALE);
    check(cudaMemcpy(partials.data(), partial_sums_.get(), partials.size() * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy");
    return ssimulacra2(partials, pixels);
}

void Ssimulacra2::load_linear(const std::uint8_t* rgb) {
    lookup_planar(rgb, srgb_to_linear_.get(), scales_[0].pixels(), linear(0));
}

void Ssimulacra2::positive_xyb(std::size_t scale, float* xyb) {
    const ImageSize size{scales_[scale]};
    if (scale + 1 < scales_.size()) {
        downsample(linear(scale), size, 3, linear(scale + 1));
    }
    linear_to_positive_xyb<<<blocks(size.pixels()), THREADS>>>(linear(scale), size.pixels(),
                                                               -std::cbrt(OPSIN_BIAS), xyb);
    check(cudaGetLastError(), "linear_to_positive_xyb");
}

template <typename Source>
void Ssimulacra2::blur(const Source& source, ImageSize size, float* out) {
    constexpr std::uint32_t ROWS_PER_BLOCK{ROW_WARPS * WARP};
    const std::uint32_t rows{3 * size.height};
    blur_rows<<<(rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, ROWS_PER_BLOCK>>>(
        source, static_cast<std::int32_t>(size.width), rows, gaussian_, row_blurred_.get());
    check(cudaGetLastError(), "blur_rows");
    blur_columns<<<blocks(3 * static_cast<std::size_t>(size.width)), THREADS>>>(
        row_blurred_.get(), size.width, static_cast<std::int32_t>(size.height), gaussian_, out);
    check(cudaGetLastError(), "blur_columns");
}

void upload(const std::uint8_t* rgb, ImageSize size, std::uint8_t* device) {
    check(cudaMemcpy(device, rgb, 3 * size.pixels(), cudaMemcpyHostToDevice), "cudaMemcpy");
}

struct Psnrs {
    double rgb;
    double luma;
};

// `device_partials` holds PSNR_BLOCKS elements.
Psnrs psnrs(const std::uint8_t* reference, const std::uint8_t* distorted, ImageSize size,
            SquaredErrors* device_partials) {
    std::vector<SquaredErrors> partials(PSNR_BLOCKS);
    const std::size_t bytes{partials.size() * sizeof(SquaredErrors)};
    check(cudaMemset(device_partials, 0, bytes), "cudaMemset");
    squared_errors<<<PSNR_BLOCKS, THREADS>>>(reference, distorted, size.pixels(), device_partials);
    check(cudaGetLastError(), "squared_errors");
    check(cudaMemcpy(partials.data(), device_partials, bytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy");
    unsigned long long rgb{0};
    double luma{0.0};
    for (const SquaredErrors& partial : partials) {
        rgb += partial.rgb;
        luma += static_cast<double>(partial.luma);
    }
    const double pixels{static_cast<double>(size.pixels())};
    return {.rgb = psnr(static_cast<double>(rgb) / (3.0 * pixels)),
            .luma = psnr(luma / (static_cast<double>(LUMA_SCALE) * LUMA_SCALE * pixels))};
}

}  // namespace

std::vector<Scores> score_images(const std::uint8_t* reference,
                                 const std::vector<const std::uint8_t*>& distorted, ImageSize size,
                                 int device) {
    assert(size.width > 0 && size.height > 0);
    check(cudaSetDevice(device), "cudaSetDevice");
    std::vector<Scores> scores(distorted.size());
    const DevicePtr<std::uint8_t> rgb{uploaded(reference, 3 * size.pixels())};
    // Each metric holds several times the images' size on the device, so they
    // run one after the other over all images.
    {
        GpuButteraugli butteraugli{rgb.get(), size.width, size.height};
        for (std::size_t i{0}; i < distorted.size(); ++i) {
            upload(distorted[i], size, rgb.get());
            scores[i].butteraugli = butteraugli.score(rgb.get());
        }
    }
    const DevicePtr<std::uint8_t> reference_rgb{uploaded(reference, 3 * size.pixels())};
    const DevicePtr<SquaredErrors> squared_errors{allocate<SquaredErrors>(PSNR_BLOCKS)};
    GpuMsSsim ms_ssim{reference_rgb.get(), size};
    Ssimulacra2 ssimulacra2{reference_rgb.get(), size};
    for (std::size_t i{0}; i < distorted.size(); ++i) {
        upload(distorted[i], size, rgb.get());
        const Psnrs psnr{psnrs(reference_rgb.get(), rgb.get(), size, squared_errors.get())};
        scores[i].psnr = psnr.rgb;
        scores[i].psnr_y = psnr.luma;
        scores[i].ms_ssim = ms_ssim.score(rgb.get());
        scores[i].ssimulacra2 = ssimulacra2.score(rgb.get());
    }
    return scores;
}

}  // namespace cujpegxl::tools
