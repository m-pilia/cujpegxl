// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/bench_options.h"

#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cujpegxl::tools {
namespace {

BenchOptions parse(const std::vector<std::string>& args) {
    BenchOptions options{};
    OptionParser parser{};
    options.add_to(parser);
    options.files = parser.parse(args);
    options.validate();
    return options;
}

TEST(BenchOptionsTest, AcceptsBothValueForms) {
    const BenchOptions options{
        parse({"--codec=nvjpeg", "--dims", "640x480", "a.nv12", "--distance=0.5", "b.nv12"})};

    EXPECT_EQ(options.codec, "nvjpeg");
    EXPECT_EQ(options.width, 640);
    EXPECT_EQ(options.height, 480);
    EXPECT_EQ(options.distance, 0.5);
    EXPECT_EQ(options.files, (std::vector<std::string>{"a.nv12", "b.nv12"}));
}

TEST(BenchOptionsTest, DefaultsToFiveIterationsAfterOneWarmup) {
    const BenchOptions options{parse({"--dims=8x8", "a"})};

    EXPECT_EQ(options.timed_length(), PhaseLength{std::size_t{5}});
    EXPECT_EQ(options.warmup_length(), PhaseLength{std::size_t{1}});
}

TEST(BenchOptionsTest, DurationsReplaceCounts) {
    const BenchOptions options{
        parse({"--dims=8x8", "--min-seconds=20", "--min-warmup-seconds=2.5", "a"})};

    EXPECT_EQ(options.timed_length(), PhaseLength{Seconds{20.0}});
    EXPECT_EQ(options.warmup_length(), PhaseLength{Seconds{2.5}});
}

class InvalidOptionsTest : public testing::TestWithParam<std::vector<std::string>> {};

TEST_P(InvalidOptionsTest, Throws) {
    EXPECT_THROW(parse(GetParam()), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
    BenchOptions, InvalidOptionsTest,
    testing::Values(
        std::vector<std::string>{"a"}, std::vector<std::string>{"--dims=8x8"},
        std::vector<std::string>{"--dims=8", "a"}, std::vector<std::string>{"--dims=8x0", "a"},
        std::vector<std::string>{"--dims=8x8", "a", "--unknown=1"},
        std::vector<std::string>{"--dims=8x8", "a", "--iterations"},
        std::vector<std::string>{"--dims=8x8", "a", "--iterations=0"},
        std::vector<std::string>{"--dims=8x8", "a", "--iterations=3x"},
        std::vector<std::string>{"--dims=8x8", "a", "--distance=0"},
        std::vector<std::string>{"--dims=8x8", "a", "--distance=inf"},
        std::vector<std::string>{"--dims=8x8", "a", "--iterations=1", "--min-seconds=1"},
        std::vector<std::string>{"--dims=8x8", "a", "--warmup=1", "--min-warmup-seconds=1"},
        std::vector<std::string>{"--dims=8x8", "a", "--save-dir=d", "--iterations=1"}));

TEST(PhaseCompleteTest, CountIgnoresTimeAndPasses) {
    const PhaseLength length{std::size_t{3}};

    EXPECT_FALSE(phase_complete(length, 2, 2, Seconds{100.0}));
    EXPECT_TRUE(phase_complete(length, 3, 2, Seconds{0.0}));
}

TEST(PhaseCompleteTest, DurationEndsAtTheFirstWholePassAfterIt) {
    const PhaseLength length{Seconds{10.0}};

    EXPECT_FALSE(phase_complete(length, 0, 4, Seconds{11.0}));
    EXPECT_FALSE(phase_complete(length, 4, 4, Seconds{9.9}));
    EXPECT_FALSE(phase_complete(length, 7, 4, Seconds{11.0}));
    EXPECT_TRUE(phase_complete(length, 8, 4, Seconds{11.0}));
}

}  // namespace
}  // namespace cujpegxl::tools
