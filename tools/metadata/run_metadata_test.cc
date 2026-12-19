// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/run_metadata.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <gtest/gtest.h>

namespace cujpegxl::tools {
namespace {

class RunMetadataTest : public testing::Test {
protected:
    void SetUp() override {
        directory_ = std::filesystem::path{testing::TempDir()} /
                     testing::UnitTest::GetInstance()->current_test_info()->name();
        std::filesystem::create_directories(directory_);
        setenv("BUILD_WORKING_DIRECTORY", directory_.c_str(), 1);
    }

    void TearDown() override { unsetenv("BUILD_WORKING_DIRECTORY"); }

    std::filesystem::path directory_;
};

nlohmann::json read_json(const std::string& path) {
    return nlohmann::json::parse(std::ifstream{path});
}

TEST_F(RunMetadataTest, RecordsToolAndCommand) {
    const nlohmann::json metadata = run_metadata("tool_name", {"tool_name", "--flag"});

    EXPECT_EQ(metadata.at("tool"), "tool_name");
    EXPECT_EQ(metadata.at("schema_version"), 1);
    EXPECT_EQ(metadata.at("command"), nlohmann::json::array({"tool_name", "--flag"}));
    EXPECT_TRUE(metadata.at("libraries").contains("cujpegxl"));
    EXPECT_TRUE(metadata.at("start_time").is_string());
}

TEST_F(RunMetadataTest, ManifestHasSizeAndHashOfEachFile) {
    const std::string path{(directory_ / "input.bin").string()};
    std::ofstream{path} << "abc";

    const nlohmann::json manifest = file_manifest({path});

    ASSERT_EQ(manifest.size(), 1);
    EXPECT_EQ(manifest[0].at("path"), path);
    EXPECT_EQ(manifest[0].at("bytes"), 3);
    EXPECT_EQ(manifest[0].at("sha256"),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST_F(RunMetadataTest, ManifestOfMissingFileThrows) {
    EXPECT_THROW(file_manifest({(directory_ / "missing").string()}), std::runtime_error);
}

TEST_F(RunMetadataTest, UnnamedDatasetHasNullName) {
    const nlohmann::json dataset = dataset_metadata(std::nullopt, {});

    EXPECT_TRUE(dataset.at("name").is_null());
    EXPECT_TRUE(dataset.at("files").empty());
}

TEST_F(RunMetadataTest, RelativeOutputResolvesAgainstInvocationDirectory) {
    const nlohmann::json document{{"metadata", {{"tool", "tool_name"}}}, {"rows", {1, 2}}};

    const std::string path{write_run_document(document, "out.json")};

    EXPECT_EQ(path, (directory_ / "out.json").string());
    const nlohmann::json written = read_json(path);
    EXPECT_EQ(written.at("rows"), nlohmann::json::array({1, 2}));
    EXPECT_TRUE(written.at("metadata").at("end_time").is_string());
}

TEST_F(RunMetadataTest, DefaultOutputIsNamedAfterToolAndTime) {
    const nlohmann::json document{{"metadata", {{"tool", "tool_name"}}}};

    const std::filesystem::path path{write_run_document(document, std::nullopt)};

    EXPECT_EQ(path.parent_path(), directory_);
    EXPECT_EQ(path.filename().string().rfind("tool_name-", 0), 0);
    EXPECT_EQ(path.extension(), ".json");
}

}  // namespace
}  // namespace cujpegxl::tools
