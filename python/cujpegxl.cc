// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "cujpegxl/cujpegxl.h"
#include "src/caller_context.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

constexpr std::size_t MAX_PLANE_NDIM{3};

// DLPack reserves stream 0; 1 is the legacy default stream, as in CUDA.
constexpr std::uintptr_t DLPACK_LEGACY_DEFAULT_STREAM{1};

[[noreturn]] void raise_status(cujpegxl_status status, const char* operation) {
    const std::string message{std::string{operation} + ": " + cujpegxl_status_string(status)};
    switch (status) {
        case CUJPEGXL_INVALID_ARGUMENT:
        case CUJPEGXL_UNSUPPORTED_RESOLUTION:
            throw std::invalid_argument(message);
        default:
            throw std::runtime_error(message);
    }
}

void check(cujpegxl_status status, const char* operation) {
    if (status != CUJPEGXL_OK) {
        raise_status(status, operation);
    }
}

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        // The library checks the last error after its launches.
        cudaGetLastError();
        throw std::runtime_error(std::string{operation} + ": " + cudaGetErrorString(error));
    }
}

struct EncoderDestroy {
    void operator()(cujpegxl_encoder* encoder) const { cujpegxl_encoder_destroy(encoder); }
};

struct CudaFree {
    void operator()(std::uint8_t* data) const { cudaFree(data); }
};

struct CudaEventDestroy {
    void operator()(cudaEvent_t event) const { cudaEventDestroy(event); }
};

using DeviceBuffer = std::unique_ptr<std::uint8_t, CudaFree>;
using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, CudaEventDestroy>;

// Strides are in bytes. Only the first MAX_PLANE_NDIM extents of a
// higher-dimensional array are kept.
struct ArrayView {
    const std::uint8_t* data{nullptr};
    std::size_t ndim{0};
    std::array<std::int64_t, MAX_PLANE_NDIM> shape{};
    std::array<std::int64_t, MAX_PLANE_NDIM> strides{};
};

ArrayView view_of(const nb::ndarray<const std::uint8_t>& array) {
    ArrayView view{array.data(), array.ndim(), {}, {}};
    for (std::size_t i{0}; i < std::min(view.ndim, MAX_PLANE_NDIM); ++i) {
        view.shape[i] = static_cast<std::int64_t>(array.shape(i));
        view.strides[i] = array.stride(i);
    }
    return view;
}

// The row pitch of `view` if it has `shape` and contiguous rows of at most
// that pitch.
template <std::size_t N>
std::optional<std::size_t> row_pitch(const ArrayView& view,
                                     const std::array<std::int64_t, N>& shape) {
    static_assert(N >= 1 && N <= MAX_PLANE_NDIM);
    if (view.ndim != N || view.shape[0] != shape[0]) {
        return std::nullopt;
    }
    std::int64_t row_bytes{1};
    for (std::size_t i{N - 1}; i > 0; --i) {
        if (view.shape[i] != shape[i] || view.strides[i] != row_bytes) {
            return std::nullopt;
        }
        row_bytes *= shape[i];
    }
    if (view.strides[0] < row_bytes) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(view.strides[0]);
}

std::string shape_string(std::initializer_list<std::int64_t> shape) {
    std::string text{"("};
    for (const std::int64_t extent : shape) {
        text += (text.size() > 1 ? ", " : "") + std::to_string(extent);
    }
    return text + ")";
}

// Kept until the frame is received; releasing the tensor lets its producer
// free the memory.
struct HeldPlane {
    nb::object source;
    nb::ndarray<const std::uint8_t> tensor;
};

struct Plane {
    HeldPlane held;
    ArrayView view;
    bool on_device{false};
    // Set for a __cuda_array_interface__ (v3) whose producer asks consumers to
    // wait on its stream.
    std::optional<cudaStream_t> producer_stream;
    std::size_t pitch{0};
    std::size_t row_bytes{0};
    std::size_t rows{0};
};

void set_layout(Plane& plane, std::size_t pitch, std::int64_t row_bytes, std::int64_t rows) {
    plane.pitch = pitch;
    plane.row_bytes = static_cast<std::size_t>(row_bytes);
    plane.rows = static_cast<std::size_t>(rows);
}

struct UploadBuffer {
    DeviceBuffer data;
    std::size_t pitch{0};
    std::size_t row_bytes{0};
    std::size_t rows{0};
};

struct Slot {
    std::vector<std::uint8_t> file;
    cujpegxl_output output{};
    UploadBuffer luma_upload;
    UploadBuffer chroma_upload;
    HeldPlane luma_input;
    HeldPlane chroma_input;
};

// Detects, rather than serializes, concurrent calls on one encoder. The GIL
// protects the flag, which is set before a call releases the GIL.
class BusyGuard {
public:
    explicit BusyGuard(bool& busy) : busy_{busy} {
        if (busy_) {
            throw std::runtime_error("concurrent call on a cujpegxl.Encoder");
        }
        busy_ = true;
    }
    BusyGuard(const BusyGuard&) = delete;
    BusyGuard& operator=(const BusyGuard&) = delete;
    ~BusyGuard() { busy_ = false; }

private:
    bool& busy_;
};

class Encoder {
public:
    Encoder(std::uint32_t width, std::uint32_t height, float distance, std::int32_t device,
            std::uint32_t pipeline_depth)
        : config_{width, height, distance}, device_{device}, slots_(pipeline_depth) {
        cujpegxl_encoder* encoder{nullptr};
        cujpegxl_status status{};
        {
            const nb::gil_scoped_release release{};
            status = cujpegxl_encoder_create(&config_, device, pipeline_depth, &encoder);
        }
        check(status, "create");
        encoder_.reset(encoder);
    }
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;
    ~Encoder() { close(); }

    void configure(std::uint32_t width, std::uint32_t height, float distance) {
        const BusyGuard busy{busy_};
        ensure_open();
        const cujpegxl_config config{width, height, distance};
        check(cujpegxl_encoder_configure(encoder_.get(), &config), "configure");
        config_ = config;
    }

    void submit(nb::handle luma, nb::handle chroma, std::optional<std::uintptr_t> stream) {
        const BusyGuard busy{busy_};
        ensure_open();
        submit_frame(luma, chroma, stream);
    }

    nb::bytes receive() {
        const BusyGuard busy{busy_};
        ensure_open();
        return receive_frame();
    }

    nb::bytes encode(nb::handle luma, nb::handle chroma, std::optional<std::uintptr_t> stream) {
        const BusyGuard busy{busy_};
        ensure_open();
        if (in_flight_ != 0) {
            throw std::runtime_error("encode: frames in flight");
        }
        submit_frame(luma, chroma, stream);
        return receive_frame();
    }

    std::size_t pipeline_depth() const { return slots_.size(); }
    std::size_t in_flight() const { return in_flight_; }

    Encoder& enter() {
        ensure_open();
        return *this;
    }

    void close() {
        const BusyGuard busy{busy_};
        if (!encoder_) {
            return;
        }
        {
            const nb::gil_scoped_release release{};
            encoder_.reset();
        }
        const cujpegxl::CallerContextGuard context_guard{};
        cudaSetDevice(device_);
        for (Slot& slot : slots_) {
            slot = Slot{};
        }
        producer_event_.reset();
        in_flight_ = 0;
        cudaGetLastError();
    }

private:
    void ensure_open() const {
        if (!encoder_) {
            throw std::runtime_error("the encoder is closed");
        }
    }

    void submit_frame(nb::handle luma, nb::handle chroma, std::optional<std::uintptr_t> stream) {
        if (in_flight_ == slots_.size()) {
            raise_status(CUJPEGXL_PIPELINE_FULL, "submit");
        }
        const std::uintptr_t stream_handle{stream.value_or(0)};
        const std::uintptr_t dlpack_stream{stream_handle != 0 ? stream_handle
                                                              : DLPACK_LEGACY_DEFAULT_STREAM};
        // Importing calls into the producers and the runtime, which may make a
        // context current.
        const cujpegxl::CallerContextGuard context_guard{};

        const std::int64_t height{config_.height};
        const std::int64_t width{config_.width};
        Plane luma_plane{import_plane(luma, "luma", dlpack_stream)};
        const std::optional<std::size_t> luma_pitch{
            row_pitch(luma_plane.view, std::array<std::int64_t, 2>{height, width})};
        if (!luma_pitch) {
            throw std::invalid_argument("luma must have shape " + shape_string({height, width}) +
                                        " and contiguous rows");
        }
        set_layout(luma_plane, *luma_pitch, width, height);

        const std::int64_t chroma_rows{(height + 1) / 2};
        const std::int64_t chroma_pairs{(width + 1) / 2};
        Plane chroma_plane{import_plane(chroma, "chroma", dlpack_stream)};
        std::optional<std::size_t> chroma_pitch{row_pitch(
            chroma_plane.view, std::array<std::int64_t, 2>{chroma_rows, 2 * chroma_pairs})};
        if (!chroma_pitch) {
            chroma_pitch = row_pitch(chroma_plane.view,
                                     std::array<std::int64_t, 3>{chroma_rows, chroma_pairs, 2});
        }
        if (!chroma_pitch) {
            throw std::invalid_argument(
                "chroma must have shape " + shape_string({chroma_rows, 2 * chroma_pairs}) + " or " +
                shape_string({chroma_rows, chroma_pairs, 2}) + " and contiguous rows");
        }
        set_layout(chroma_plane, *chroma_pitch, 2 * chroma_pairs, chroma_rows);

        Slot& slot{slots_[(oldest_ + in_flight_) % slots_.size()]};
        std::size_t capacity{0};
        check(cujpegxl_max_output_size(&config_, &capacity), "submit");
        if (slot.file.size() < capacity) {
            slot.file.resize(capacity);
        }
        slot.output = cujpegxl_output{slot.file.data(), 0, slot.file.size()};
        {
            const nb::gil_scoped_release release{};
            try {
                enqueue_frame(slot, luma_plane, chroma_plane,
                              reinterpret_cast<cudaStream_t>(stream_handle));
            } catch (...) {
                // A failed frame's uploads and device work may still be reading
                // its inputs and the slot's upload buffers.
                cudaDeviceSynchronize();
                cudaGetLastError();
                throw;
            }
        }
        slot.luma_input = std::move(luma_plane.held);
        slot.chroma_input = std::move(chroma_plane.held);
        ++in_flight_;
    }

    nb::bytes receive_frame() {
        if (in_flight_ == 0) {
            raise_status(CUJPEGXL_PIPELINE_EMPTY, "receive");
        }
        cujpegxl_output* output{nullptr};
        cujpegxl_status status{};
        {
            const nb::gil_scoped_release release{};
            status = cujpegxl_encoder_receive(encoder_.get(), &output);
            if (status != CUJPEGXL_OK) {
                // A failed frame's device work may still be reading its inputs.
                const cujpegxl::CallerContextGuard context_guard{};
                cudaSetDevice(device_);
                cudaDeviceSynchronize();
                cudaGetLastError();
            }
        }
        Slot& slot{slots_[oldest_]};
        assert(output == &slot.output);
        oldest_ = (oldest_ + 1) % slots_.size();
        --in_flight_;
        slot.luma_input = HeldPlane{};
        slot.chroma_input = HeldPlane{};
        check(status, "receive");
        return nb::bytes{output->data, output->size};
    }

    Plane import_plane(nb::handle source, const char* name, std::uintptr_t dlpack_stream) {
        Plane plane{HeldPlane{nb::borrow(source), {}}, {}, false, std::nullopt, 0, 0, 0};
        if (nb::hasattr(source, "__dlpack__")) {
            const auto [device_type, device_id]{nb::cast<std::pair<std::int32_t, std::int32_t>>(
                source.attr("__dlpack_device__")())};
            if (device_type == nb::device::cuda::value ||
                device_type == nb::device::cuda_managed::value) {
                if (device_id != device_) {
                    throw std::invalid_argument(
                        std::string{name} + " is on device " + std::to_string(device_id) +
                        ", the encoder on device " + std::to_string(device_));
                }
                // nanobind would call __dlpack__ without the stream to order
                // the producer's work before.
                plane.held.tensor = import_tensor(dlpack_capsule(source, dlpack_stream), name);
                plane.on_device = true;
            } else if (device_type == nb::device::cpu::value ||
                       device_type == nb::device::cuda_host::value) {
                plane.held.tensor = import_tensor(source, name);
            } else {
                throw std::invalid_argument(std::string{name} +
                                            " is on unsupported DLPack device type " +
                                            std::to_string(device_type));
            }
            plane.view = view_of(plane.held.tensor);
        } else if (nb::hasattr(source, "__cuda_array_interface__")) {
            import_cuda_array_interface(source, name, plane);
        } else if (PyObject_CheckBuffer(source.ptr()) != 0) {
            plane.held.tensor = import_tensor(source, name);
            plane.view = view_of(plane.held.tensor);
        } else {
            throw nb::type_error((std::string{name} +
                                  " must support DLPack, __cuda_array_interface__ or the buffer "
                                  "protocol")
                                     .c_str());
        }
        return plane;
    }

    static nb::object dlpack_capsule(nb::handle source, std::uintptr_t stream) {
        const nb::object dlpack{source.attr("__dlpack__")};
        try {
            return dlpack("stream"_a = stream, "max_version"_a = nb::make_tuple(1, 1));
        } catch (const nb::python_error& error) {
            // Producers predating DLPack 1.0 reject max_version.
            if (!error.matches(PyExc_TypeError) && !error.matches(PyExc_BufferError)) {
                throw;
            }
        }
        return dlpack("stream"_a = stream);
    }

    static nb::ndarray<const std::uint8_t> import_tensor(nb::handle source, const char* name) {
        nb::ndarray<const std::uint8_t> tensor{};
        if (!nb::try_cast(source, tensor, false)) {
            throw std::invalid_argument(std::string{name} + " must be a uint8 array");
        }
        return tensor;
    }

    void import_cuda_array_interface(nb::handle source, const char* name, Plane& plane) {
        const nb::dict interface{nb::cast<nb::dict>(source.attr("__cuda_array_interface__"))};
        if (nb::cast<std::string>(interface["typestr"]) != "|u1") {
            throw std::invalid_argument(std::string{name} + " must be a uint8 array");
        }
        if (interface.contains("mask") && !interface["mask"].is_none()) {
            throw std::invalid_argument(std::string{name} + " must not be masked");
        }
        const nb::tuple shape{nb::cast<nb::tuple>(interface["shape"])};
        ArrayView& view{plane.view};
        view.data = reinterpret_cast<const std::uint8_t*>(
            nb::cast<std::uintptr_t>(nb::cast<nb::tuple>(interface["data"])[0]));
        view.ndim = shape.size();
        const std::size_t ndim{std::min(view.ndim, MAX_PLANE_NDIM)};
        for (std::size_t i{0}; i < ndim; ++i) {
            view.shape[i] = nb::cast<std::int64_t>(shape[i]);
        }
        if (!interface.contains("strides") || interface["strides"].is_none()) {
            std::int64_t stride{1};
            for (std::size_t i{ndim}; i > 0; --i) {
                view.strides[i - 1] = stride;
                stride *= view.shape[i - 1];
            }
        } else {
            const nb::tuple strides{nb::cast<nb::tuple>(interface["strides"])};
            for (std::size_t i{0}; i < std::min(ndim, strides.size()); ++i) {
                view.strides[i] = nb::cast<std::int64_t>(strides[i]);
            }
        }
        if (nb::cast<std::int64_t>(interface["version"]) >= 3 && interface.contains("stream") &&
            !interface["stream"].is_none()) {
            plane.producer_stream =
                reinterpret_cast<cudaStream_t>(nb::cast<std::uintptr_t>(interface["stream"]));
        }
        cudaPointerAttributes attributes{};
        const bool device_memory{
            cudaPointerGetAttributes(&attributes, view.data) == cudaSuccess &&
            (attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged)};
        cudaGetLastError();
        if (!device_memory || attributes.device != device_) {
            throw std::invalid_argument(std::string{name} + " is not memory of device " +
                                        std::to_string(device_));
        }
        plane.on_device = true;
    }

    // Runs without the GIL.
    void enqueue_frame(Slot& slot, const Plane& luma, const Plane& chroma, cudaStream_t stream) {
        check_cuda(cudaSetDevice(device_), "submit");
        const auto [luma_data, luma_pitch]{device_plane(luma, slot.luma_upload, stream)};
        const auto [chroma_data, chroma_pitch]{device_plane(chroma, slot.chroma_upload, stream)};
        const cujpegxl_nv12_input input{luma_data, chroma_data, luma_pitch, chroma_pitch, stream};
        check(cujpegxl_encoder_submit(encoder_.get(), &input, &slot.output), "submit");
    }

    std::pair<const void*, std::size_t> device_plane(const Plane& plane, UploadBuffer& upload,
                                                     cudaStream_t stream) {
        if (plane.on_device) {
            if (plane.producer_stream) {
                wait_for_producer(*plane.producer_stream, stream);
            }
            return {plane.view.data, plane.pitch};
        }
        if (upload.row_bytes < plane.row_bytes || upload.rows < plane.rows) {
            const std::size_t row_bytes{std::max(upload.row_bytes, plane.row_bytes)};
            const std::size_t rows{std::max(upload.rows, plane.rows)};
            upload = UploadBuffer{};
            void* data{nullptr};
            std::size_t pitch{0};
            check_cuda(cudaMallocPitch(&data, &pitch, row_bytes, rows), "submit");
            upload = UploadBuffer{DeviceBuffer{static_cast<std::uint8_t*>(data)}, pitch, row_bytes,
                                  rows};
        }
        // From pageable memory the copy returns once the source is staged; a
        // pinned source is read asynchronously, but it is held until receive.
        check_cuda(cudaMemcpy2DAsync(upload.data.get(), upload.pitch, plane.view.data, plane.pitch,
                                     plane.row_bytes, plane.rows, cudaMemcpyHostToDevice, stream),
                   "submit");
        return {upload.data.get(), upload.pitch};
    }

    void wait_for_producer(cudaStream_t producer, cudaStream_t consumer) {
        if (!producer_event_) {
            cudaEvent_t event{nullptr};
            check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "submit");
            producer_event_.reset(event);
        }
        // A wait captures the event's state when enqueued, so one event serves
        // all the producers.
        check_cuda(cudaEventRecord(producer_event_.get(), producer), "submit");
        check_cuda(cudaStreamWaitEvent(consumer, producer_event_.get(), 0), "submit");
    }

    cujpegxl_config config_;
    std::int32_t device_;
    std::unique_ptr<cujpegxl_encoder, EncoderDestroy> encoder_;
    // A ring indexed like the C ABI's outputs: the oldest frame in flight is
    // in `slots_[oldest_]`. The slots never move, since the C ABI keeps
    // pointers to their outputs.
    std::vector<Slot> slots_;
    std::size_t oldest_{0};
    std::size_t in_flight_{0};
    CudaEvent producer_event_;
    bool busy_{false};
};

}  // namespace

NB_MODULE(cujpegxl, m) {
    m.doc() = "Python bindings of the cujpegxl encoder.";
    m.attr("API_VERSION") = cujpegxl_api_version();
    m.def("api_version", &cujpegxl_api_version);

    nb::class_<Encoder>(m, "Encoder",
                        R"(A pipeline of up to `pipeline_depth` frames in flight on a CUDA device.

Frames are NV12 (BT.709 full range) images of the configured size, passed as a
`luma` plane of shape (H, W) and a `chroma` plane of shape ((H+1)//2,
2*((W+1)//2)) or ((H+1)//2, (W+1)//2, 2), of uint8 with contiguous rows and any
row stride. A plane is read from device memory, through DLPack or
__cuda_array_interface__, or copied from host memory, through DLPack or the
buffer protocol. Inputs are kept alive until their frame is received.

Not thread-safe: a call while another one on the same encoder is running raises
RuntimeError.)")
        .def(nb::init<std::uint32_t, std::uint32_t, float, std::int32_t, std::uint32_t>(),
             "width"_a, "height"_a, "distance"_a = 1.0f, "device"_a = 0, "pipeline_depth"_a = 1)
        .def("configure", &Encoder::configure, "width"_a, "height"_a, "distance"_a,
             "Applies to the frames submitted afterwards.")
        .def("submit", &Encoder::submit, "luma"_a, "chroma"_a, nb::kw_only(),
             "stream"_a = nb::none(),
             R"(Starts encoding a frame and returns without waiting for it.

`stream` is a raw cudaStream_t of the encoder's device (None for the legacy
default stream): the planes are read after the work enqueued on it before the
call. RuntimeError if `pipeline_depth` frames are in flight.)")
        .def("receive", &Encoder::receive,
             "Waits for the oldest frame in flight and returns its .jxl file.")
        .def("encode", &Encoder::encode, "luma"_a, "chroma"_a, nb::kw_only(),
             "stream"_a = nb::none(), "submit() then receive(), with no other frame in flight.")
        .def_prop_ro("pipeline_depth", &Encoder::pipeline_depth)
        .def_prop_ro("in_flight", &Encoder::in_flight)
        .def("close", &Encoder::close,
             "Waits for the frames in flight and releases the encoder; idempotent.")
        .def("__enter__", &Encoder::enter, nb::rv_policy::reference)
        .def("__exit__", [](Encoder& encoder, const nb::args&) { encoder.close(); });
}
