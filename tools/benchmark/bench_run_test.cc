// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/bench_run.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cujpegxl::tools {
namespace {

// Encodes the input of index i as i + 1 bytes of value i.
class FakeEncoder {
public:
    Bitstream operator()(std::size_t input) {
        inputs.push_back(input);
        output_.assign(input + 1, static_cast<std::uint8_t>(input));
        return {output_.data(), output_.size()};
    }

    std::vector<std::size_t> inputs;

private:
    std::vector<std::uint8_t> output_;
};

BenchOptions options_for(const std::vector<std::string>& files) {
    BenchOptions options{};
    options.codec = "codec";
    options.width = 4;
    options.height = 2;
    options.files = files;
    return options;
}

std::filesystem::path test_directory() {
    const std::filesystem::path directory{
        std::filesystem::path{testing::TempDir()} /
        testing::UnitTest::GetInstance()->current_test_info()->name()};
    std::filesystem::create_directories(directory);
    return directory;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, {}};
}

TEST(MeasureSequentialTest, CyclesOverTheInputsAndRecordsOnlyTimedEncodes) {
    BenchOptions options{options_for({"a", "b"})};
    options.warmup = 1;
    options.iterations = 3;
    FakeEncoder encoder{};

    const Measurement measurement{measure_sequential(options, std::ref(encoder))};

    EXPECT_EQ(encoder.inputs, (std::vector<std::size_t>{0, 0, 1, 0}));
    EXPECT_EQ(measurement.warmup, 1);
    ASSERT_EQ(measurement.samples.size(), 3);
    EXPECT_EQ(measurement.samples[1].input, 1);
    EXPECT_EQ(measurement.samples[1].bytes, 2);
}

TEST(MeasureSequentialTest, DurationsRunWholePasses) {
    BenchOptions options{options_for({"a", "b", "c"})};
    options.min_warmup_seconds = 1e-9;
    options.min_seconds = 1e-3;
    FakeEncoder encoder{};

    const Measurement measurement{measure_sequential(options, std::ref(encoder))};

    EXPECT_EQ(measurement.warmup, 3);
    EXPECT_GE(measurement.samples.size(), 3);
    EXPECT_EQ(measurement.samples.size() % 3, 0);
}

TEST(MeasureSequencesTest, TimesOneStreamOfEverySequenceAfterItsWarmup) {
    BenchOptions options{options_for({"a", "b", "c", "d"})};
    options.warmup = 3;
    FakeEncoder encoder{};
    std::vector<std::size_t> loaded;
    std::vector<std::size_t> encodes_before_streams;

    const Measurement measurement{measure_sequences(
        options, {.frames = 2, .warmup = 1}, [&](std::size_t first) { loaded.push_back(first); },
        [&] { encodes_before_streams.push_back(encoder.inputs.size()); }, std::ref(encoder))};

    EXPECT_EQ(loaded, (std::vector<std::size_t>{0, 2}));
    EXPECT_EQ(encoder.inputs, (std::vector<std::size_t>{0, 1, 0, 0, 0, 1, 2, 2, 3}));
    EXPECT_EQ(encodes_before_streams, (std::vector<std::size_t>{0, 2, 3, 4, 6, 7}));
    EXPECT_EQ(measurement.warmup, 5);
    ASSERT_EQ(measurement.samples.size(), 4);
    EXPECT_EQ(measurement.samples[3].input, 3);
    EXPECT_EQ(measurement.samples[3].bytes, 4);
}

TEST(TimingRowTest, TimePerEncodeIsTheIntervalWhereThereIsOne) {
    const BenchOptions options{options_for({"a", "b"})};
    const Measurement measurement{
        .warmup = 4, .samples = {{0, 30.0, 7, 10.0}, {1, 50.0, 9, 20.0}}, .cpu_us = 100.0};

    const nlohmann::json row = timing_row(options, {{"distance", 1.5}}, measurement);

    EXPECT_EQ(row.at("mean_us"), 15.0);
    EXPECT_EQ(row.at("latency_mean_us"), 40.0);
    EXPECT_EQ(row.at("cpu_us_per_frame"), 50.0);
    EXPECT_EQ(row.at("warmup"), 4);
    EXPECT_EQ(row.at("iterations"), 2);
    EXPECT_EQ(row.at("distance"), 1.5);
    const nlohmann::json expected{
        {"input", 1}, {"latency_us", 50.0}, {"bytes", 9}, {"interval_us", 20.0}};
    EXPECT_EQ(row.at("encodes").at(1), expected);
}

TEST(TimingRowTest, TimePerEncodeIsTheLatencyWithoutIntervals) {
    const Measurement measurement{
        .warmup = 0, .samples = {{0, 30.0, 7, std::nullopt}}, .cpu_us = 1.0};

    const nlohmann::json row =
        timing_row(options_for({"a"}), nlohmann::json::object(), measurement);

    EXPECT_EQ(row.at("mean_us"), 30.0);
    EXPECT_FALSE(row.at("encodes").at(0).contains("interval_us"));
}

TEST(SaveEncodesTest, WritesAndListsOneFilePerInput) {
    const std::filesystem::path directory{test_directory() / "new"};
    BenchOptions options{options_for({"dir/a.rgb", "dir/b.rgb"})};
    options.save_dir = directory.string();

    const nlohmann::json rows =
        save_encodes(options, {{"distance", 1.0}, {"effort", 7}}, ".jxl", FakeEncoder{});

    ASSERT_EQ(rows.size(), 2);
    const nlohmann::json& row{rows.at(1)};
    EXPECT_EQ(row.at("file"), "b_codec_distance=1.0_effort=7.jxl");
    EXPECT_EQ(row.at("input"), 1);
    EXPECT_EQ(row.at("bytes"), 2);
    EXPECT_EQ(row.at("sha256"), "9dcf97a184f32623d11a73124ceb99a5709b083721e878a16d78f596718ba7b2");
    EXPECT_EQ(row.at("effort"), 7);
    EXPECT_EQ(read_file(directory / "b_codec_distance=1.0_effort=7.jxl"), "\x01\x01");
}

TEST(SaveEncodesTest, WritesOneFilePerGroupOfFrames) {
    const std::filesystem::path directory{test_directory()};
    BenchOptions options{options_for({"a.nv12", "b.nv12", "c.nv12", "d.nv12"})};
    options.save_dir = directory.string();

    const nlohmann::json rows =
        save_encodes(options, {{"qp", 30}}, ".hevc", FakeEncoder{}, /*frames_per_file=*/2);

    ASSERT_EQ(rows.size(), 2);
    EXPECT_EQ(rows.at(1).at("file"), "c_codec_qp=30.hevc");
    EXPECT_EQ(rows.at(1).at("input"), 2);
    EXPECT_EQ(rows.at(1).at("frames"), 2);
    EXPECT_EQ(rows.at(1).at("bytes"), 3);
}

TEST(SaveEncodesTest, InputsOfTheSameNameThrow) {
    BenchOptions options{options_for({"x/a.rgb", "y/a.rgb"})};
    options.save_dir = test_directory().string();

    EXPECT_THROW(save_encodes(options, nlohmann::json::object(), ".jxl", FakeEncoder{}),
                 std::runtime_error);
}

TEST(ReadInputTest, FileOfAnotherSizeThrows) {
    const std::string path{(test_directory() / "input").string()};
    std::ofstream{path} << "abc";

    EXPECT_EQ(read_input(path, 3).size(), 3);
    EXPECT_THROW(read_input(path, 2), std::runtime_error);
    EXPECT_THROW(read_input(path, 4), std::runtime_error);
}

}  // namespace
}  // namespace cujpegxl::tools
