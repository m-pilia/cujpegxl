// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <ffnvcodec/dynlink_loader.h>

#include "tools/benchmark/bitstream.h"
#include "tools/benchmark/check_cuda.h"
#include "tools/quality_benchmark/plane_array.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using cujpegxl::tools::Bitstream;
using cujpegxl::tools::check_cuda;
using cujpegxl::tools::Plane;
using cujpegxl::tools::PlaneArray;

using Planes = std::array<Plane, 3>;

void check_nvdec(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) {
        throw std::runtime_error(std::string("nvdec ") + what + " failed (error " +
                                 std::to_string(static_cast<std::int32_t>(result)) + ")");
    }
}

// The size of the first temporal unit of `stream`, a sequence of AV1 open bitstream
// units with size fields, up to the next temporal delimiter.
std::size_t temporal_unit_size(const Bitstream& stream) {
    constexpr std::uint32_t TEMPORAL_DELIMITER{2};
    std::size_t position{0};
    while (position < stream.size) {
        const std::uint8_t header{stream.data[position]};
        const std::uint32_t type{(header >> 3) & 0xFU};
        if (type == TEMPORAL_DELIMITER && position != 0) {
            return position;
        }
        const bool has_extension{(header & 0x4) != 0};
        const bool has_size{(header & 0x2) != 0};
        if (!has_size) {
            throw std::runtime_error("an AV1 open bitstream unit has no size");
        }
        position += has_extension ? 2 : 1;
        // Little-endian base 128, at most 8 bytes.
        std::uint64_t size{0};
        bool more{true};
        for (std::uint32_t shift{0}; more; shift += 7) {
            if (position >= stream.size || shift >= 56) {
                throw std::runtime_error("corrupt AV1 open bitstream unit");
            }
            size |= static_cast<std::uint64_t>(stream.data[position] & 0x7F) << shift;
            more = (stream.data[position] & 0x80) != 0;
            ++position;
        }
        if (size > stream.size - position) {
            throw std::runtime_error("truncated AV1 open bitstream unit");
        }
        position += size;
    }
    return position;
}

// Decodes a stream progressively, so that only a few of its frames are held at once.
class Decoder {
public:
    Decoder(const std::string& codec, nb::bytes bitstream, int device)
        : bitstream_{std::move(bitstream)}, device_{device} {
        if (codec != "hevc" && codec != "av1") {
            throw std::invalid_argument("the codec must be 'hevc' or 'av1'");
        }
        codec_ = codec == "hevc" ? cudaVideoCodec_HEVC : cudaVideoCodec_AV1;
        remaining_ = {static_cast<const std::uint8_t*>(bitstream_.data()), bitstream_.size()};
        CuvidFunctions* functions{nullptr};
        if (cuvid_load_functions(&functions, nullptr) != 0) {
            throw std::runtime_error("the NVDEC driver library is not available");
        }
        nvdec_.reset(functions);
        CUVIDPARSERPARAMS params{};
        params.CodecType = codec_;
        params.ulMaxNumDecodeSurfaces = 1;
        params.ulMaxDisplayDelay = 0;
        params.pUserData = this;
        params.pfnSequenceCallback = [](void* self, CUVIDEOFORMAT* format) {
            return static_cast<Decoder*>(self)->guarded(
                [&](Decoder& decoder) { return decoder.start_sequence(*format); });
        };
        params.pfnDecodePicture = [](void* self, CUVIDPICPARAMS* picture) {
            return static_cast<Decoder*>(self)->guarded([&](Decoder& decoder) {
                check_nvdec(decoder.nvdec_->cuvidDecodePicture(decoder.decoder_, picture),
                            "DecodePicture");
                return 1;
            });
        };
        params.pfnDisplayPicture = [](void* self, CUVIDPARSERDISPINFO* picture) {
            return static_cast<Decoder*>(self)->guarded([&](Decoder& decoder) {
                // Null at the end of the stream.
                if (picture != nullptr) {
                    decoder.read_picture(*picture);
                }
                return 1;
            });
        };
        check_nvdec(nvdec_->cuvidCreateVideoParser(&parser_, &params), "CreateVideoParser");
    }

    ~Decoder() {
        if (parser_ != nullptr) {
            nvdec_->cuvidDestroyVideoParser(parser_);
        }
        if (decoder_ != nullptr) {
            nvdec_->cuvidDestroyDecoder(decoder_);
        }
    }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    // The next frame in display order, or nothing after the last.
    std::optional<Planes> next() {
        check_cuda(cudaSetDevice(device_), "cudaSetDevice");
        while (frames_.empty() && !ended_) {
            parse_packet();
        }
        if (frames_.empty()) {
            return std::nullopt;
        }
        Planes frame{std::move(frames_.front())};
        frames_.pop_front();
        return frame;
    }

private:
    struct FreeFunctions {
        void operator()(CuvidFunctions* functions) const { cuvid_free_functions(&functions); }
    };

    // Runs a parser callback, whose exceptions must not cross the driver's frames.
    template <typename Callback>
    int guarded(const Callback& callback) {
        try {
            return callback(*this);
        } catch (...) {
            error_ = std::current_exception();
            return 0;
        }
    }

    void parse_packet() {
        // The parser finds the frames of an HEVC stream, but takes AV1 only in whole
        // temporal units.
        constexpr std::size_t HEVC_PACKET_BYTES{1U << 20U};
        CUVIDSOURCEDATAPACKET packet{};
        if (remaining_.size == 0) {
            packet.flags = CUVID_PKT_ENDOFSTREAM;
            ended_ = true;
        } else {
            const std::size_t size{codec_ == cudaVideoCodec_AV1
                                       ? temporal_unit_size(remaining_)
                                       : std::min(HEVC_PACKET_BYTES, remaining_.size)};
            packet.payload = remaining_.data;
            packet.payload_size = size;
            remaining_ = {remaining_.data + size, remaining_.size - size};
        }
        const CUresult result{nvdec_->cuvidParseVideoData(parser_, &packet)};
        if (error_) {
            std::rethrow_exception(std::exchange(error_, nullptr));
        }
        check_nvdec(result, "ParseVideoData");
    }

    // Returns the number of decode surfaces.
    int start_sequence(const CUVIDEOFORMAT& format) {
        const auto [left, top, right, bottom]{format.display_area};
        const std::uint32_t width{static_cast<std::uint32_t>(right - left)};
        const std::uint32_t height{static_cast<std::uint32_t>(bottom - top)};
        if (decoder_ != nullptr) {
            // Every key frame repeats the headers.
            if (width != width_ || height != height_) {
                throw std::runtime_error("the frame size changes within the stream");
            }
            return static_cast<int>(surfaces_);
        }
        if (format.chroma_format != cudaVideoChromaFormat_420 ||
            format.bit_depth_luma_minus8 != 0 || format.bit_depth_chroma_minus8 != 0) {
            throw std::invalid_argument("the video is not 8-bit 4:2:0");
        }
        CUVIDDECODECAPS caps{};
        caps.eCodecType = format.codec;
        caps.eChromaFormat = format.chroma_format;
        check_nvdec(nvdec_->cuvidGetDecoderCaps(&caps), "GetDecoderCaps");
        if (caps.bIsSupported == 0 || format.coded_width < caps.nMinWidth ||
            format.coded_height < caps.nMinHeight || format.coded_width > caps.nMaxWidth ||
            format.coded_height > caps.nMaxHeight) {
            throw std::runtime_error("this GPU has no decoder for the video and its dimensions");
        }

        surfaces_ = format.min_num_decode_surfaces;
        width_ = width;
        height_ = height;
        CUVIDDECODECREATEINFO info{};
        info.CodecType = format.codec;
        info.ChromaFormat = format.chroma_format;
        info.OutputFormat = cudaVideoSurfaceFormat_NV12;
        info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
        info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
        info.ulNumDecodeSurfaces = surfaces_;
        info.ulNumOutputSurfaces = 1;
        info.ulWidth = format.coded_width;
        info.ulHeight = format.coded_height;
        info.ulMaxWidth = format.coded_width;
        info.ulMaxHeight = format.coded_height;
        info.display_area.left = static_cast<short>(left);
        info.display_area.top = static_cast<short>(top);
        info.display_area.right = static_cast<short>(right);
        info.display_area.bottom = static_cast<short>(bottom);
        info.ulTargetWidth = width;
        info.ulTargetHeight = height;
        check_nvdec(nvdec_->cuvidCreateDecoder(&decoder_, &info), "CreateDecoder");
        return static_cast<int>(surfaces_);
    }

    void read_picture(const CUVIDPARSERDISPINFO& picture) {
        CUVIDPROCPARAMS params{};
        params.progressive_frame = picture.progressive_frame;
        CUdeviceptr surface{0};
        std::uint32_t pitch{0};
        check_nvdec(
            nvdec_->cuvidMapVideoFrame(decoder_, picture.picture_index, &surface, &pitch, &params),
            "MapVideoFrame");
        const std::unique_ptr<void, UnmapFrame> mapped{reinterpret_cast<void*>(surface),
                                                       UnmapFrame{nvdec_.get(), decoder_}};
        // The mapping has waited for the decoding, damage in the stream included.
        CUVIDGETDECODESTATUS status{};
        check_nvdec(nvdec_->cuvidGetDecodeStatus(decoder_, picture.picture_index, &status),
                    "GetDecodeStatus");
        if (status.decodeStatus != cuvidDecodeStatus_Success) {
            throw std::runtime_error("nvdec could not decode a frame without errors (status " +
                                     std::to_string(status.decodeStatus) + ")");
        }

        const std::size_t luma_bytes{static_cast<std::size_t>(width_) * height_};
        std::vector<std::uint8_t> chroma(luma_bytes / 2);
        Planes planes{Plane{width_, height_, std::vector<std::uint8_t>(luma_bytes)},
                      Plane{width_ / 2, height_ / 2, std::vector<std::uint8_t>(luma_bytes / 4)},
                      Plane{width_ / 2, height_ / 2, std::vector<std::uint8_t>(luma_bytes / 4)}};
        const auto* const luma_surface{static_cast<const std::uint8_t*>(mapped.get())};
        check_cuda(cudaMemcpy2D(planes[0].samples.data(), width_, luma_surface, pitch, width_,
                                height_, cudaMemcpyDeviceToHost),
                   "cudaMemcpy2D luma");
        check_cuda(cudaMemcpy2D(chroma.data(), width_,
                                luma_surface + static_cast<std::size_t>(pitch) * height_, pitch,
                                width_, height_ / 2, cudaMemcpyDeviceToHost),
                   "cudaMemcpy2D chroma");
        for (std::size_t i{0}; i < planes[1].samples.size(); ++i) {
            planes[1].samples[i] = chroma[2 * i];
            planes[2].samples[i] = chroma[2 * i + 1];
        }
        frames_.push_back(std::move(planes));
    }

    struct UnmapFrame {
        CuvidFunctions* nvdec;
        CUvideodecoder decoder;
        void operator()(void* surface) const {
            nvdec->cuvidUnmapVideoFrame(decoder, reinterpret_cast<CUdeviceptr>(surface));
        }
    };

    nb::bytes bitstream_;
    int device_;
    cudaVideoCodec codec_{};
    Bitstream remaining_{};
    bool ended_{false};
    std::unique_ptr<CuvidFunctions, FreeFunctions> nvdec_;
    CUvideoparser parser_{nullptr};
    CUvideodecoder decoder_{nullptr};
    std::uint32_t surfaces_{0};
    std::uint32_t width_{0};
    std::uint32_t height_{0};
    std::deque<Planes> frames_;
    std::exception_ptr error_;
};

std::array<PlaneArray, 3> next_frame(Decoder& decoder) {
    std::optional<Planes> frame{decoder.next()};
    if (!frame) {
        throw nb::stop_iteration();
    }
    auto& [luma, cb, cr]{*frame};
    return {to_array(std::move(luma)), to_array(std::move(cb)), to_array(std::move(cr))};
}

}  // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param): NB_MODULE fixes the parameter type.
NB_MODULE(pynvdec, m) {
    m.doc() = "NVDEC decoding for the quality benchmark";
    nb::class_<Decoder>(
        m, "Decoder",
        "Iterator over the frames of an HEVC (Annex B) or AV1 (open bitstream units) stream:\n"
        "their Y, Cb and Cr samples as stored, without chroma upsampling or colour conversion.")
        .def(nb::init<const std::string&, nb::bytes, int>(), "codec"_a, "bitstream"_a,
             "device"_a = 0)
        .def("__iter__", [](nb::handle self) { return nb::borrow(self); })
        .def("__next__", &next_frame);
}
