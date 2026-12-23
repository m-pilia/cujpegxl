// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "tools/benchmark/nvenc_encoder.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <cuda_runtime.h>
#include <ffnvcodec/dynlink_loader.h>

#include "tools/benchmark/check_cuda.h"

namespace cujpegxl::tools {
namespace {

constexpr std::uint32_t CHROMA_FORMAT_420{1};

void check_nvenc(NVENCSTATUS status, const char* what) {
    if (status != NV_ENC_SUCCESS) {
        throw std::runtime_error(std::string("nvenc ") + what + " failed (status " +
                                 std::to_string(static_cast<std::int32_t>(status)) + ")");
    }
}

template <typename Functions, void (*FREE)(Functions**)>
struct FreeFunctions {
    void operator()(Functions* functions) const { FREE(&functions); }
};
template <typename Functions, void (*FREE)(Functions**)>
using Library = std::unique_ptr<Functions, FreeFunctions<Functions, FREE>>;

const char* codec_name(NvencCodec codec) {
    return codec == NvencCodec::HEVC ? "HEVC" : "AV1";
}

GUID preset_guid(std::uint32_t preset) {
    const std::array<GUID, 7> presets{
        NV_ENC_PRESET_P1_GUID, NV_ENC_PRESET_P2_GUID, NV_ENC_PRESET_P3_GUID, NV_ENC_PRESET_P4_GUID,
        NV_ENC_PRESET_P5_GUID, NV_ENC_PRESET_P6_GUID, NV_ENC_PRESET_P7_GUID};
    return presets.at(preset - 1);
}

void validate(const NvencSettings& settings) {
    if (settings.preset < 1 || settings.preset > 7) {
        throw std::invalid_argument("the NVENC preset must be in [1, 7]");
    }
    // QP 0 is lossless coding in AV1, which NVENC does not support.
    const auto [min_qp, max_qp]{settings.codec == NvencCodec::HEVC
                                    ? std::pair<std::uint32_t, std::uint32_t>{0, 51}
                                    : std::pair<std::uint32_t, std::uint32_t>{1, 255}};
    if (settings.qp < min_qp || settings.qp > max_qp) {
        throw std::invalid_argument(std::string("the QP of ") + codec_name(settings.codec) +
                                    " must be in [" + std::to_string(min_qp) + ", " +
                                    std::to_string(max_qp) + "]");
    }
}

}  // namespace

class NvencEncoder::Session {
public:
    Session(const NvencSettings& settings, const NvencFrames& frames)
        : width_{frames.front()->width()}, height_{frames.front()->height()} {
        CudaFunctions* cuda{nullptr};
        if (cuda_load_functions(&cuda, nullptr) != 0) {
            throw std::runtime_error("the CUDA driver library is not available");
        }
        cuda_.reset(cuda);
        NvencFunctions* nvenc{nullptr};
        if (nvenc_load_functions(&nvenc, nullptr) != 0) {
            throw std::runtime_error("the NVENC driver library is not available");
        }
        nvenc_.reset(nvenc);
        check_nvenc(nvenc_->NvEncodeAPICreateInstance(&api_), "CreateInstance");
        try {
            open();
            initialize(settings);
            NV_ENC_CREATE_BITSTREAM_BUFFER output{};
            output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
            check_nvenc(api_.nvEncCreateBitstreamBuffer(encoder_, &output),
                        "CreateBitstreamBuffer");
            output_ = output.bitstreamBuffer;
            for (const std::unique_ptr<NvencFrame>& frame : frames) {
                register_frame(*frame);
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~Session() { release(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Writes the bitstream to the start of `buffer`, grown if needed; returns its size.
    std::size_t encode(std::size_t frame, std::vector<std::uint8_t>& buffer) {
        NV_ENC_MAP_INPUT_RESOURCE input{};
        input.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        input.registeredResource = frames_.at(frame).registration;
        check_nvenc(api_.nvEncMapInputResource(encoder_, &input), "MapInputResource");

        NV_ENC_PIC_PARAMS picture{};
        picture.version = NV_ENC_PIC_PARAMS_VER;
        picture.inputBuffer = input.mappedResource;
        picture.bufferFmt = input.mappedBufferFmt;
        picture.inputWidth = width_;
        picture.inputHeight = height_;
        picture.inputPitch = frames_[frame].pitch;
        picture.outputBitstream = output_;
        picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        check_nvenc(api_.nvEncEncodePicture(encoder_, &picture), "EncodePicture");

        NV_ENC_LOCK_BITSTREAM output{};
        output.version = NV_ENC_LOCK_BITSTREAM_VER;
        output.outputBitstream = output_;
        check_nvenc(api_.nvEncLockBitstream(encoder_, &output), "LockBitstream");
        const std::size_t size{output.bitstreamSizeInBytes};
        if (size > buffer.size()) {
            buffer.resize(size);
        }
        std::memcpy(buffer.data(), output.bitstreamBufferPtr, size);
        check_nvenc(api_.nvEncUnlockBitstream(encoder_, output_), "UnlockBitstream");
        check_nvenc(api_.nvEncUnmapInputResource(encoder_, input.mappedResource),
                    "UnmapInputResource");
        return size;
    }

private:
    void open() {
        CUcontext context{nullptr};
        if (cuda_->cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
            throw std::runtime_error("no current CUDA context");
        }
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS params{};
        params.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        params.device = context;
        params.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        params.apiVersion = NVENCAPI_VERSION;
        check_nvenc(api_.nvEncOpenEncodeSessionEx(&params, &encoder_), "OpenEncodeSessionEx");
    }

    void require_codec(NvencCodec codec, const GUID& codec_guid) {
        std::uint32_t count{0};
        check_nvenc(api_.nvEncGetEncodeGUIDCount(encoder_, &count), "GetEncodeGUIDCount");
        std::vector<GUID> guids(count);
        check_nvenc(api_.nvEncGetEncodeGUIDs(encoder_, guids.data(), count, &count),
                    "GetEncodeGUIDs");
        if (std::none_of(guids.begin(), guids.end(), [&](const GUID& guid) {
                return std::memcmp(&guid, &codec_guid, sizeof(GUID)) == 0;
            })) {
            throw std::runtime_error(std::string("this GPU has no ") + codec_name(codec) +
                                     " encoder");
        }
    }

    void initialize(const NvencSettings& settings) {
        const GUID codec{settings.codec == NvencCodec::HEVC ? NV_ENC_CODEC_HEVC_GUID
                                                            : NV_ENC_CODEC_AV1_GUID};
        require_codec(settings.codec, codec);

        NV_ENC_PRESET_CONFIG preset{};
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        check_nvenc(api_.nvEncGetEncodePresetConfigEx(encoder_, codec, preset_guid(settings.preset),
                                                      NV_ENC_TUNING_INFO_LOW_LATENCY, &preset),
                    "GetEncodePresetConfigEx");
        NV_ENC_CONFIG config{preset.presetCfg};
        const bool intra{settings.mode == NvencMode::INTRA};
        config.gopLength = intra ? 1 : NVENC_INFINITE_GOPLENGTH;
        config.frameIntervalP = intra ? 0 : 1;
        config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        config.rcParams.constQP = {settings.qp, settings.qp, settings.qp};
        config.rcParams.enableAQ = settings.spatial_aq ? 1 : 0;
        config.rcParams.enableTemporalAQ = 0;
        config.rcParams.enableLookahead = 0;
        if (settings.codec == NvencCodec::HEVC) {
            NV_ENC_CONFIG_HEVC& hevc{config.encodeCodecConfig.hevcConfig};
            hevc.idrPeriod = config.gopLength;
            hevc.repeatSPSPPS = 1;
            hevc.chromaFormatIDC = CHROMA_FORMAT_420;
            hevc.inputBitDepth = NV_ENC_BIT_DEPTH_8;
            hevc.outputBitDepth = NV_ENC_BIT_DEPTH_8;
        } else {
            NV_ENC_CONFIG_AV1& av1{config.encodeCodecConfig.av1Config};
            av1.idrPeriod = config.gopLength;
            av1.repeatSeqHdr = 1;
            av1.chromaFormatIDC = CHROMA_FORMAT_420;
            av1.inputBitDepth = NV_ENC_BIT_DEPTH_8;
            av1.outputBitDepth = NV_ENC_BIT_DEPTH_8;
        }

        NV_ENC_INITIALIZE_PARAMS params{};
        params.version = NV_ENC_INITIALIZE_PARAMS_VER;
        params.encodeGUID = codec;
        params.presetGUID = preset_guid(settings.preset);
        params.tuningInfo = NV_ENC_TUNING_INFO_LOW_LATENCY;
        params.encodeWidth = width_;
        params.encodeHeight = height_;
        params.darWidth = width_;
        params.darHeight = height_;
        // Has no effect at constant QP, but must be given.
        params.frameRateNum = 30;
        params.frameRateDen = 1;
        params.enablePTD = 1;
        params.encodeConfig = &config;
        check_nvenc(api_.nvEncInitializeEncoder(encoder_, &params), "InitializeEncoder");
    }

    void register_frame(const NvencFrame& frame) {
        if (frame.width() != width_ || frame.height() != height_) {
            throw std::invalid_argument("the frames of a stream must have one size");
        }
        NV_ENC_REGISTER_RESOURCE params{};
        params.version = NV_ENC_REGISTER_RESOURCE_VER;
        params.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        params.resourceToRegister = frame.data();
        params.width = width_;
        params.height = height_;
        params.pitch = static_cast<std::uint32_t>(frame.pitch());
        params.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        params.bufferUsage = NV_ENC_INPUT_IMAGE;
        check_nvenc(api_.nvEncRegisterResource(encoder_, &params), "RegisterResource");
        frames_.push_back({params.registeredResource, params.pitch});
    }

    void release() {
        for (const RegisteredFrame& frame : frames_) {
            api_.nvEncUnregisterResource(encoder_, frame.registration);
        }
        if (output_ != nullptr) {
            api_.nvEncDestroyBitstreamBuffer(encoder_, output_);
        }
        if (encoder_ != nullptr) {
            api_.nvEncDestroyEncoder(encoder_);
        }
    }

    struct RegisteredFrame {
        NV_ENC_REGISTERED_PTR registration;
        std::uint32_t pitch;
    };

    Library<CudaFunctions, cuda_free_functions> cuda_;
    Library<NvencFunctions, nvenc_free_functions> nvenc_;
    NV_ENCODE_API_FUNCTION_LIST api_{.version = NV_ENCODE_API_FUNCTION_LIST_VER};
    void* encoder_{nullptr};
    NV_ENC_OUTPUT_PTR output_{nullptr};
    std::vector<RegisteredFrame> frames_;
    std::uint32_t width_;
    std::uint32_t height_;
};

NvencFrame::NvencFrame(const std::vector<std::uint8_t>& nv12, std::uint32_t width,
                       std::uint32_t height)
    : width_{width}, height_{height} {
    if (width % 2 != 0 || height % 2 != 0) {
        throw std::invalid_argument("NVENC takes 4:2:0 frames of even dimensions only");
    }
    const std::size_t rows{static_cast<std::size_t>(height) * 3 / 2};
    assert(nv12.size() == width * rows);
    check_cuda(cudaMallocPitch(&data_, &pitch_, width, rows), "cudaMallocPitch");
    try {
        check_cuda(
            cudaMemcpy2D(data_, pitch_, nv12.data(), width, width, rows, cudaMemcpyHostToDevice),
            "cudaMemcpy2D");
    } catch (...) {
        cudaFree(data_);
        throw;
    }
}

NvencFrame::~NvencFrame() {
    cudaFree(data_);
}

NvencEncoder::NvencEncoder(const NvencSettings& settings, const NvencFrames& frames) {
    assert(!frames.empty());
    validate(settings);
    session_ = std::make_unique<Session>(settings, frames);
}

NvencEncoder::~NvencEncoder() = default;

Bitstream NvencEncoder::encode(std::size_t frame) {
    const std::size_t size{session_->encode(frame, buffer_)};
    return {buffer_.data(), size};
}

std::string video_codec_sdk_version() {
    return std::to_string(NVENCAPI_MAJOR_VERSION) + "." + std::to_string(NVENCAPI_MINOR_VERSION);
}

}  // namespace cujpegxl::tools
