// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/metadata/sha256.h"

#include <sstream>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace cujpegxl::tools {
namespace {

// Fails to read past its initial content.
class FailingBuffer : public std::stringbuf {
public:
    using std::stringbuf::stringbuf;

protected:
    int_type underflow() override { throw std::runtime_error{"I/O error"}; }
};

std::string sha256_of(const std::string& message) {
    std::istringstream input{message};
    return sha256_hex(input);
}

// FIPS 180-4 example messages (NIST CSRC "Examples with Intermediate Values").
TEST(Sha256Test, EmptyMessage) {
    EXPECT_EQ(sha256_of(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

TEST(Sha256Test, OneBlockMessage) {
    EXPECT_EQ(sha256_of("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(Sha256Test, TwoBlockMessage) {
    EXPECT_EQ(sha256_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST(Sha256Test, MessageSpanningSeveralReads) {
    EXPECT_EQ(sha256_of(std::string(1000000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(Sha256Test, ReadErrorAfterSomeBytesThrows) {
    FailingBuffer buffer{"abc"};
    std::istream input{&buffer};
    EXPECT_THROW(sha256_hex(input), std::runtime_error);
}

}  // namespace
}  // namespace cujpegxl::tools
