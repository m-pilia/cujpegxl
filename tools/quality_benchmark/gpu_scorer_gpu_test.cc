// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/quality_benchmark/gpu_scorer.h"

#include <gtest/gtest.h>

#include <jxl/cms.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "lib/jxl/butteraugli/butteraugli.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "tools/gauss_blur.h"
#include "tools/no_memory_manager.h"
#include "tools/quality_benchmark/gpu_ms_ssim.h"
#include "tools/quality_benchmark/ssimulacra2_tables.h"
#include "tools/ssimulacra2.h"

namespace cujpegxl::tools {
namespace {

using Rgb = std::vector<std::uint8_t>;

struct Image {
    std::uint32_t width;
    std::uint32_t height;
    Rgb rgb;

    std::size_t index(std::uint32_t x, std::uint32_t y, std::size_t c) const {
        return (static_cast<std::size_t>(y) * width + x) * 3 + c;
    }
    std::uint8_t& at(std::uint32_t x, std::uint32_t y, std::size_t c) {
        return rgb[index(x, y, c)];
    }
    std::uint8_t at(std::uint32_t x, std::uint32_t y, std::size_t c) const {
        return rgb[index(x, y, c)];
    }
};

// Smooth gradients under texture, so that every scale sees structure.
Image textured(std::uint32_t width, std::uint32_t height) {
    Image image{width, height, Rgb(static_cast<std::size_t>(width) * height * 3)};
    std::mt19937 random{1234};
    std::uniform_int_distribution<std::int32_t> texture{-24, 24};
    for (std::uint32_t y{0}; y < height; ++y) {
        for (std::uint32_t x{0}; x < width; ++x) {
            const std::int32_t base[3]{static_cast<std::int32_t>(x * 255 / width),
                                       static_cast<std::int32_t>(y * 255 / height),
                                       static_cast<std::int32_t>((x + y) % 256)};
            for (std::size_t c{0}; c < 3; ++c) {
                image.at(x, y, c) =
                    static_cast<std::uint8_t>(std::clamp(base[c] + texture(random), 0, 255));
            }
        }
    }
    return image;
}

Image with_noise(Image image, std::int32_t amplitude) {
    std::mt19937 random{99};
    std::uniform_int_distribution<std::int32_t> noise{-amplitude, amplitude};
    for (std::uint8_t& sample : image.rgb) {
        sample = static_cast<std::uint8_t>(std::clamp(sample + noise(random), 0, 255));
    }
    return image;
}

Image inverted(Image image) {
    for (std::uint8_t& sample : image.rgb) {
        sample = 255 - sample;
    }
    return image;
}

Image shifted(const Image& image, std::uint32_t shift) {
    Image out{image};
    for (std::uint32_t y{0}; y < image.height; ++y) {
        for (std::uint32_t x{0}; x < image.width; ++x) {
            for (std::size_t c{0}; c < 3; ++c) {
                out.at(x, y, c) = image.at(std::min(x + shift, image.width - 1), y, c);
            }
        }
    }
    return out;
}

Image box_blurred(const Image& image) {
    Image out{image};
    for (std::uint32_t y{0}; y < image.height; ++y) {
        for (std::uint32_t x{0}; x < image.width; ++x) {
            for (std::size_t c{0}; c < 3; ++c) {
                std::int32_t sum{0};
                for (std::uint32_t dy{0}; dy < 3; ++dy) {
                    for (std::uint32_t dx{0}; dx < 3; ++dx) {
                        sum += image.at(std::clamp(x + dx, 1u, image.width) - 1,
                                        std::clamp(y + dy, 1u, image.height) - 1, c);
                    }
                }
                out.at(x, y, c) = static_cast<std::uint8_t>(sum / 9);
            }
        }
    }
    return out;
}

jxl::ImageBundle bundle(const Image& image, jxl::ImageMetadata* metadata) {
    metadata->SetUintSamples(8);
    metadata->color_encoding = jxl::ColorEncoding::SRGB(false);
    auto planes{jxl::Image3F::Create(jpegxl::tools::NoMemoryManager(), image.width, image.height)};
    EXPECT_TRUE(planes.ok());
    jxl::Image3F color{std::move(planes).value_()};
    for (std::size_t c{0}; c < 3; ++c) {
        for (std::uint32_t y{0}; y < image.height; ++y) {
            for (std::uint32_t x{0}; x < image.width; ++x) {
                color.PlaneRow(c, y)[x] = image.at(x, y, c) / 255.0f;
            }
        }
    }
    jxl::ImageBundle result{jpegxl::tools::NoMemoryManager(), metadata};
    EXPECT_TRUE(result.SetFromImage(std::move(color), jxl::ColorEncoding::SRGB(false)));
    return result;
}

double libjxl_ssimulacra2(const Image& reference, const Image& distorted) {
    jxl::ImageMetadata reference_metadata;
    jxl::ImageMetadata distorted_metadata;
    auto msssim{ComputeSSIMULACRA2(bundle(reference, &reference_metadata),
                                   bundle(distorted, &distorted_metadata))};
    EXPECT_TRUE(msssim.ok());
    return std::move(msssim).value_().Score();
}

jxl::Image3F linear(const Image& image) {
    auto planes{jxl::Image3F::Create(jpegxl::tools::NoMemoryManager(), image.width, image.height)};
    EXPECT_TRUE(planes.ok());
    jxl::Image3F linear{std::move(planes).value_()};
    for (std::size_t c{0}; c < 3; ++c) {
        for (std::uint32_t y{0}; y < image.height; ++y) {
            for (std::uint32_t x{0}; x < image.width; ++x) {
                const float v{image.at(x, y, c) / 255.0f};
                linear.PlaneRow(c, y)[x] =
                    v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
            }
        }
    }
    return linear;
}

double libjxl_butteraugli(const Image& reference, const Image& distorted) {
    jxl::ButteraugliParams params;
    params.intensity_target = 255.0f;
    auto comparator{jxl::ButteraugliComparator::Make(linear(reference), params)};
    EXPECT_TRUE(comparator.ok());
    auto diffmap{
        jxl::ImageF::Create(jpegxl::tools::NoMemoryManager(), reference.width, reference.height)};
    EXPECT_TRUE(diffmap.ok());
    jxl::ImageF map{std::move(diffmap).value_()};
    EXPECT_TRUE(std::move(comparator).value_()->Diffmap(linear(distorted), map));
    return jxl::ButteraugliScoreFromDiffmap(map, &params);
}

struct Plane {
    std::uint32_t width;
    std::uint32_t height;
    std::vector<double> values;

    double at(std::uint32_t x, std::uint32_t y) const {
        return values[static_cast<std::size_t>(y) * width + x];
    }
};

template <typename Value>
Plane plane(std::uint32_t width, std::uint32_t height, const Value& value) {
    Plane out{width, height, {}};
    for (std::uint32_t y{0}; y < height; ++y) {
        for (std::uint32_t x{0}; x < width; ++x) {
            out.values.push_back(value(x, y));
        }
    }
    return out;
}

Plane luma(const Image& image) {
    return plane(image.width, image.height, [&](std::uint32_t x, std::uint32_t y) {
        return 0.2126 * image.at(x, y, 0) + 0.7152 * image.at(x, y, 1) + 0.0722 * image.at(x, y, 2);
    });
}

double mean(const Plane& a) {
    return std::accumulate(a.values.begin(), a.values.end(), 0.0) /
           static_cast<double>(a.values.size());
}

Plane product(const Plane& a, const Plane& b) {
    return plane(a.width, a.height,
                 [&](std::uint32_t x, std::uint32_t y) { return a.at(x, y) * b.at(x, y); });
}

// Gaussian-weighted means over every 11x11 window inside the plane.
Plane window_means(const Plane& a) {
    std::array<double, 11> weights{};
    for (std::size_t i{0}; i < weights.size(); ++i) {
        const double distance{static_cast<double>(i) - 5.0};
        weights[i] = std::exp(-distance * distance / (2.0 * 1.5 * 1.5));
    }
    const double sum{std::accumulate(weights.begin(), weights.end(), 0.0)};
    const Plane rows{plane(a.width - 10, a.height, [&](std::uint32_t x, std::uint32_t y) {
        double total{0.0};
        for (std::uint32_t i{0}; i < weights.size(); ++i) {
            total += weights[i] / sum * a.at(x + i, y);
        }
        return total;
    })};
    return plane(rows.width, rows.height - 10, [&](std::uint32_t x, std::uint32_t y) {
        double total{0.0};
        for (std::uint32_t i{0}; i < weights.size(); ++i) {
            total += weights[i] / sum * rows.at(x, y + i);
        }
        return total;
    });
}

Plane halved(const Plane& a) {
    return plane((a.width + 1) / 2, (a.height + 1) / 2, [&](std::uint32_t x, std::uint32_t y) {
        const std::uint32_t right{std::min(2 * x + 1, a.width - 1)};
        const std::uint32_t bottom{std::min(2 * y + 1, a.height - 1)};
        return (a.at(2 * x, 2 * y) + a.at(right, 2 * y) + a.at(2 * x, bottom) +
                a.at(right, bottom)) /
               4.0;
    });
}

// Mean over the windows of the contrast-structure term, times the luminance
// term if `with_luminance`.
double mean_ssim(const Plane& a, const Plane& b, bool with_luminance) {
    constexpr double C1{(0.01 * 255) * (0.01 * 255)};
    constexpr double C2{(0.03 * 255) * (0.03 * 255)};
    const Plane mean_a{window_means(a)};
    const Plane mean_b{window_means(b)};
    const Plane mean_aa{window_means(product(a, a))};
    const Plane mean_bb{window_means(product(b, b))};
    const Plane mean_ab{window_means(product(a, b))};
    return mean(plane(mean_a.width, mean_a.height, [&](std::uint32_t x, std::uint32_t y) {
        const double mu_a{mean_a.at(x, y)};
        const double mu_b{mean_b.at(x, y)};
        const double variances{mean_aa.at(x, y) - mu_a * mu_a + mean_bb.at(x, y) - mu_b * mu_b};
        const double covariance{mean_ab.at(x, y) - mu_a * mu_b};
        const double luminance{(2.0 * mu_a * mu_b + C1) / (mu_a * mu_a + mu_b * mu_b + C1)};
        return (2.0 * covariance + C2) / (variances + C2) * (with_luminance ? luminance : 1.0);
    }));
}

double reference_ms_ssim(const Image& reference, const Image& distorted) {
    constexpr std::array<double, 5> WEIGHTS{0.0448, 0.2856, 0.3001, 0.2363, 0.1333};
    Plane a{luma(reference)};
    Plane b{luma(distorted)};
    double result{1.0};
    for (std::size_t scale{0}; scale < WEIGHTS.size(); ++scale) {
        const bool coarsest{scale + 1 == WEIGHTS.size()};
        result *= std::pow(std::max(mean_ssim(a, b, coarsest), 0.0), WEIGHTS[scale]);
        a = halved(a);
        b = halved(b);
    }
    return result;
}

double reference_psnr_y(const Image& reference, const Image& distorted) {
    const Plane a{luma(reference)};
    const Plane b{luma(distorted)};
    const Plane squares{plane(a.width, a.height, [&](std::uint32_t x, std::uint32_t y) {
        return (a.at(x, y) - b.at(x, y)) * (a.at(x, y) - b.at(x, y));
    })};
    return 10.0 * std::log10(255.0 * 255.0 / mean(squares));
}

std::vector<Scores> score(const Image& reference, const std::vector<Image>& distorted) {
    std::vector<const std::uint8_t*> images;
    for (const Image& image : distorted) {
        images.push_back(image.rgb.data());
    }
    return score_images(reference.rgb.data(), images, {reference.width, reference.height}, 0);
}

std::vector<Image> distortions(const Image& reference) {
    return {with_noise(reference, 2), with_noise(reference, 40), shifted(reference, 2),
            box_blurred(reference)};
}

TEST(Ssimulacra2TablesTest, RecursiveGaussianIsLibjxls) {
    const jxl::RecursiveGaussian expected{jxl::CreateRecursiveGaussian(1.5)};
    const RecursiveGaussian actual{recursive_gaussian(1.5)};
    EXPECT_EQ(actual.radius, static_cast<std::int32_t>(expected.radius));
    for (std::size_t k{0}; k < 3; ++k) {
        EXPECT_EQ(actual.n2[k], expected.n2[4 * k]) << k;
        EXPECT_EQ(actual.d1[k], expected.d1[4 * k]) << k;
    }
    for (std::size_t i{0}; i < 12; ++i) {
        EXPECT_EQ(actual.mul_in[i], expected.mul_in[i]) << i;
        EXPECT_EQ(actual.mul_prev[i], expected.mul_prev[i]) << i;
        EXPECT_EQ(actual.mul_prev2[i], expected.mul_prev2[i]) << i;
    }
}

TEST(Ssimulacra2TablesTest, SrgbToLinearTableIsLibjxlsTransform) {
    Image ramp{256, 1, Rgb(256 * 3)};
    for (std::uint32_t x{0}; x < 256; ++x) {
        for (std::size_t c{0}; c < 3; ++c) {
            ramp.at(x, 0, c) = static_cast<std::uint8_t>(x);
        }
    }
    jxl::ImageMetadata metadata;
    jxl::ImageBundle linear{bundle(ramp, &metadata)};
    ASSERT_TRUE(linear.TransformTo(jxl::ColorEncoding::LinearSRGB(false), *JxlGetDefaultCms()));
    const std::array<float, 256> table{srgb_to_linear_table()};
    for (std::size_t x{0}; x < 256; ++x) {
        EXPECT_EQ(table[x], linear.color()->PlaneRow(0, 0)[x]) << x;
    }
}

TEST(GpuScorerTest, IdenticalImagesScorePerfectly) {
    const Image image{textured(200, 170)};
    const Scores scores{score(image, {image}).front()};
    EXPECT_EQ(scores.psnr, 99.0);
    EXPECT_EQ(scores.psnr_y, 99.0);
    EXPECT_EQ(scores.ms_ssim, 1.0);
    EXPECT_EQ(scores.ssimulacra2, 100.0);
    EXPECT_EQ(scores.butteraugli, 0.0);
}

TEST(GpuScorerTest, PsnrIsExact) {
    Image reference{textured(64, 48)};
    for (std::uint8_t& sample : reference.rgb) {
        sample = std::min<std::uint8_t>(sample, 254);
    }
    Image distorted{reference};
    for (std::uint8_t& sample : distorted.rgb) {
        ++sample;
    }
    EXPECT_EQ(score(reference, {distorted}).front().psnr, 10.0 * std::log10(255.0 * 255.0));
}

TEST(GpuScorerTest, LumaPsnrMatchesItsDefinition) {
    const Image reference{textured(333, 211)};
    const std::vector<Image> distorted{distortions(reference)};
    const std::vector<Scores> scores{score(reference, distorted)};
    for (std::size_t i{0}; i < distorted.size(); ++i) {
        EXPECT_NEAR(scores[i].psnr_y, reference_psnr_y(reference, distorted[i]), 1e-9);
    }
}

// Sizes cover odd dimensions at every scale, several strips of the kernel in
// both directions, and the smallest side.
TEST(GpuScorerTest, MsSsimMatchesItsDefinition) {
    constexpr double TOLERANCE{1e-6};
    for (const auto [width, height] : {std::pair<std::uint32_t, std::uint32_t>{640, 360},
                                       {333, 211},
                                       {GpuMsSsim::MIN_SIDE, 300},
                                       {300, GpuMsSsim::MIN_SIDE}}) {
        const Image reference{textured(width, height)};
        std::vector<Image> distorted{distortions(reference)};
        distorted.push_back(inverted(reference));
        const std::vector<Scores> scores{score(reference, distorted)};
        for (std::size_t i{0}; i < distorted.size(); ++i) {
            ASSERT_TRUE(scores[i].ms_ssim.has_value());
            EXPECT_NEAR(*scores[i].ms_ssim, reference_ms_ssim(reference, distorted[i]), TOLERANCE)
                << width << "x" << height;
        }
    }
}

TEST(GpuScorerTest, MsSsimIsEmptyBelowItsSmallestSide) {
    for (const auto [width, height] :
         {std::pair<std::uint32_t, std::uint32_t>{GpuMsSsim::MIN_SIDE - 1, 300},
          {300, GpuMsSsim::MIN_SIDE - 1}}) {
        const Image image{textured(width, height)};
        EXPECT_EQ(score(image, {image}).front().ms_ssim, std::nullopt);
    }
}

// Sizes cover odd dimensions at every scale, a pyramid cut short by the
// minimum scale size, and an image below it.
TEST(GpuScorerTest, Ssimulacra2MatchesLibjxl) {
    constexpr double TOLERANCE{SSIMULACRA2_TOLERANCE};
    for (const auto [width, height] :
         {std::pair<std::uint32_t, std::uint32_t>{640, 360}, {333, 211}, {37, 23}, {7, 40}}) {
        const Image reference{textured(width, height)};
        const std::vector<Image> distorted{distortions(reference)};
        const std::vector<Scores> scores{score(reference, distorted)};
        for (std::size_t i{0}; i < distorted.size(); ++i) {
            EXPECT_NEAR(scores[i].ssimulacra2, libjxl_ssimulacra2(reference, distorted[i]),
                        TOLERANCE)
                << width << "x" << height;
        }
    }
}

// Widths take each of libjxl's Separable5 paths (vectors only, a scalar tail,
// SlowSeparable5); 17x9 and 9x30 have a subsampled level below the minimum
// size, and 7x40 is below it.
TEST(GpuScorerTest, ButteraugliMatchesLibjxl) {
    constexpr double RELATIVE_TOLERANCE{BUTTERAUGLI_RELATIVE_TOLERANCE};
    for (const auto [width, height] : {std::pair<std::uint32_t, std::uint32_t>{640, 360},
                                       {333, 211},
                                       {37, 23},
                                       {17, 9},
                                       {9, 30},
                                       {7, 40}}) {
        const Image reference{textured(width, height)};
        const std::vector<Image> distorted{distortions(reference)};
        const std::vector<Scores> scores{score(reference, distorted)};
        for (std::size_t i{0}; i < distorted.size(); ++i) {
            const double expected{libjxl_butteraugli(reference, distorted[i])};
            EXPECT_NEAR(scores[i].butteraugli, expected, RELATIVE_TOLERANCE * expected)
                << width << "x" << height;
        }
    }
}

}  // namespace
}  // namespace cujpegxl::tools
