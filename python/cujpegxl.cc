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
#include <limits>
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

std::uintptr_t dlpack_stream_of(std::uintptr_t stream_handle) {
    return stream_handle != 0 ? stream_handle : DLPACK_LEGACY_DEFAULT_STREAM;
}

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

struct Shape {
    std::size_t ndim{0};
    std::array<std::int64_t, MAX_PLANE_NDIM> extents{};

    std::int64_t row_bytes() const {
        std::int64_t bytes{1};
        for (std::size_t i{1}; i < ndim; ++i) {
            bytes *= extents[i];
        }
        return bytes;
    }
};

// The row pitch of `view` if it has `shape` and contiguous rows of at most
// that pitch.
std::optional<std::size_t> row_pitch(const ArrayView& view, const Shape& shape) {
    if (view.ndim != shape.ndim || view.shape[0] != shape.extents[0]) {
        return std::nullopt;
    }
    std::int64_t row_bytes{1};
    for (std::size_t i{shape.ndim - 1}; i > 0; --i) {
        if (view.shape[i] != shape.extents[i] || view.strides[i] != row_bytes) {
            return std::nullopt;
        }
        row_bytes *= shape.extents[i];
    }
    if (view.strides[0] < row_bytes) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(view.strides[0]);
}

std::string shape_string(const Shape& shape) {
    std::string text{"("};
    for (std::size_t i{0}; i < shape.ndim; ++i) {
        text += (i > 0 ? ", " : "") + std::to_string(shape.extents[i]);
    }
    return text + ")";
}

// A plane of a format: the shapes its arrays may have.
struct PlaneSpec {
    const char* name;
    std::vector<Shape> shapes;
};

// The planes of `format` for a width x height frame, in submit order.
std::vector<PlaneSpec> plane_specs(cujpegxl_format format, std::int64_t width,
                                   std::int64_t height) {
    const std::int64_t pairs{(width + 1) / 2};
    switch (format) {
        case CUJPEGXL_FORMAT_NV12:
        case CUJPEGXL_FORMAT_NV21: {
            const std::int64_t chroma_rows{(height + 1) / 2};
            return {{"luma", {{2, {height, width}}}},
                    {"chroma", {{2, {chroma_rows, 2 * pairs}}, {3, {chroma_rows, pairs, 2}}}}};
        }
        case CUJPEGXL_FORMAT_UYVY:
        case CUJPEGXL_FORMAT_YUYV:
            return {{"image", {{2, {height, 4 * pairs}}, {3, {height, 2 * pairs, 2}}}}};
        case CUJPEGXL_FORMAT_RGB8:
        case CUJPEGXL_FORMAT_BGR8:
            return {{"image", {{3, {height, width, 3}}}}};
        case CUJPEGXL_FORMAT_RGBA8:
        case CUJPEGXL_FORMAT_BGRA8:
            return {{"image", {{3, {height, width, 4}}}}};
    }
    throw std::invalid_argument("unknown format");
}

// The width and height of a `format` frame whose first plane is `view`. An odd
// width has the UYVY and YUYV planes of the next even one, which is returned.
std::pair<std::uint32_t, std::uint32_t> frame_size(const ArrayView& view, cujpegxl_format format) {
    if (view.ndim < 2) {
        throw std::invalid_argument("the first plane must have at least 2 dimensions");
    }
    const bool packed_pairs{(format == CUJPEGXL_FORMAT_UYVY || format == CUJPEGXL_FORMAT_YUYV) &&
                            view.ndim == 2};
    const std::int64_t width{packed_pairs ? view.shape[1] / 2 : view.shape[1]};
    const std::int64_t height{view.shape[0]};
    constexpr std::int64_t MAX_EXTENT{std::numeric_limits<std::uint32_t>::max()};
    if (std::min(width, height) < 0 || std::max(width, height) > MAX_EXTENT) {
        throw std::invalid_argument("the first plane has an invalid shape");
    }
    return {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
}

// The input settings of a frame other than its planes.
struct FrameSettings {
    cujpegxl_format format;
    cujpegxl_ycbcr_matrix matrix;
    cujpegxl_ycbcr_range range;
    cujpegxl_chroma_siting siting;
    std::optional<std::uintptr_t> stream;
    std::optional<std::uintptr_t> consumed_event;
};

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

nb::object dlpack_capsule(nb::handle source, std::uintptr_t stream) {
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

nb::ndarray<const std::uint8_t> import_tensor(nb::handle source, const char* name) {
    nb::ndarray<const std::uint8_t> tensor{};
    if (!nb::try_cast(source, tensor, false)) {
        throw std::invalid_argument(std::string{name} + " must be a uint8 array");
    }
    return tensor;
}

void import_cuda_array_interface(nb::handle source, const char* name, std::int32_t device,
                                 Plane& plane) {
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
    if (!device_memory || attributes.device != device) {
        throw std::invalid_argument(std::string{name} + " is not memory of device " +
                                    std::to_string(device));
    }
    plane.on_device = true;
}

Plane import_array(nb::handle source, const char* name, std::int32_t device,
                   std::uintptr_t dlpack_stream) {
    Plane plane{HeldPlane{nb::borrow(source), {}}, {}, false, std::nullopt, 0, 0, 0};
    if (nb::hasattr(source, "__dlpack__")) {
        const auto [device_type, device_id]{
            nb::cast<std::pair<std::int32_t, std::int32_t>>(source.attr("__dlpack_device__")())};
        if (device_type == nb::device::cuda::value ||
            device_type == nb::device::cuda_managed::value) {
            if (device_id != device) {
                throw std::invalid_argument(std::string{name} + " is on device " +
                                            std::to_string(device_id) + ", the encoder on device " +
                                            std::to_string(device));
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
        import_cuda_array_interface(source, name, device, plane);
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

struct UploadBuffer {
    DeviceBuffer data;
    std::size_t pitch{0};
    std::size_t row_bytes{0};
    std::size_t rows{0};
};

constexpr std::size_t MAX_PLANES{2};

struct Slot {
    std::vector<std::uint8_t> file;
    cujpegxl_output output{};
    std::array<UploadBuffer, MAX_PLANES> uploads;
    std::array<HeldPlane, MAX_PLANES> inputs;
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

    void submit(const nb::args& planes, cujpegxl_format format, cujpegxl_ycbcr_matrix matrix,
                cujpegxl_ycbcr_range range, cujpegxl_chroma_siting siting,
                std::optional<std::uintptr_t> stream,
                std::optional<std::uintptr_t> consumed_event) {
        const BusyGuard busy{busy_};
        ensure_open();
        submit_frame(planes, {format, matrix, range, siting, stream, consumed_event});
    }

    nb::bytes receive() {
        const BusyGuard busy{busy_};
        ensure_open();
        return receive_frame();
    }

    nb::bytes encode(const nb::args& planes, cujpegxl_format format, cujpegxl_ycbcr_matrix matrix,
                     cujpegxl_ycbcr_range range, cujpegxl_chroma_siting siting,
                     std::optional<std::uintptr_t> stream,
                     std::optional<std::uintptr_t> consumed_event) {
        const BusyGuard busy{busy_};
        ensure_open();
        if (in_flight_ != 0) {
            throw std::runtime_error("encode: frames in flight");
        }
        submit_frame(planes, {format, matrix, range, siting, stream, consumed_event});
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

    void submit_frame(const nb::args& sources, const FrameSettings& settings) {
        if (in_flight_ == slots_.size()) {
            raise_status(CUJPEGXL_PIPELINE_FULL, "submit");
        }
        const std::vector<PlaneSpec> specs{
            plane_specs(settings.format, config_.width, config_.height)};
        if (sources.size() != specs.size()) {
            throw std::invalid_argument("the format takes " + std::to_string(specs.size()) +
                                        " plane(s), got " + std::to_string(sources.size()));
        }
        const std::uintptr_t stream_handle{settings.stream.value_or(0)};
        const std::uintptr_t dlpack_stream{dlpack_stream_of(stream_handle)};
        // Importing calls into the producers and the runtime, which may make a
        // context current.
        const cujpegxl::CallerContextGuard context_guard{};

        std::vector<Plane> planes{};
        for (std::size_t p{0}; p < specs.size(); ++p) {
            planes.push_back(import_plane(sources[p], specs[p], dlpack_stream));
        }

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
                enqueue_frame(slot, planes, settings,
                              reinterpret_cast<cudaStream_t>(stream_handle));
            } catch (...) {
                // A failed frame's uploads and device work may still be reading
                // its inputs and the slot's upload buffers.
                cudaDeviceSynchronize();
                cudaGetLastError();
                throw;
            }
        }
        for (std::size_t p{0}; p < planes.size(); ++p) {
            slot.inputs[p] = std::move(planes[p].held);
        }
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
        slot.inputs = {};
        check(status, "receive");
        return nb::bytes{output->data, output->size};
    }

    // `source` imported as a plane of `spec`.
    Plane import_plane(nb::handle source, const PlaneSpec& spec, std::uintptr_t dlpack_stream) {
        Plane plane{import_array(source, spec.name, device_, dlpack_stream)};
        for (const Shape& shape : spec.shapes) {
            const std::optional<std::size_t> pitch{row_pitch(plane.view, shape)};
            if (pitch) {
                plane.pitch = *pitch;
                plane.row_bytes = static_cast<std::size_t>(shape.row_bytes());
                plane.rows = static_cast<std::size_t>(shape.extents[0]);
                return plane;
            }
        }
        std::string shapes{};
        for (std::size_t i{0}; i < spec.shapes.size(); ++i) {
            shapes += (i > 0 ? " or " : "") + shape_string(spec.shapes[i]);
        }
        throw std::invalid_argument(std::string{spec.name} + " must have shape " + shapes +
                                    " and contiguous rows");
    }

    // Runs without the GIL.
    void enqueue_frame(Slot& slot, const std::vector<Plane>& planes, const FrameSettings& settings,
                       cudaStream_t stream) {
        check_cuda(cudaSetDevice(device_), "submit");
        cujpegxl_input input{};
        input.format = settings.format;
        input.matrix = settings.matrix;
        input.range = settings.range;
        input.siting = settings.siting;
        input.stream = stream;
        input.consumed_event = reinterpret_cast<cudaEvent_t>(settings.consumed_event.value_or(0));
        for (std::size_t p{0}; p < planes.size(); ++p) {
            const auto [data, pitch]{device_plane(planes[p], slot.uploads[p], stream)};
            input.planes[p] = data;
            input.pitches[p] = pitch;
        }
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

nb::bytes encode(const nb::args& planes, float distance, cujpegxl_format format,
                 cujpegxl_ycbcr_matrix matrix, cujpegxl_ycbcr_range range,
                 cujpegxl_chroma_siting siting, std::int32_t device,
                 std::optional<std::uintptr_t> stream) {
    if (planes.size() == 0) {
        throw std::invalid_argument("encode: no planes");
    }
    std::pair<std::uint32_t, std::uint32_t> size{};
    {
        // Importing calls into the producers and the runtime, which may make a
        // context current.
        const cujpegxl::CallerContextGuard context_guard{};
        const Plane first{import_array(planes[0], plane_specs(format, 0, 0)[0].name, device,
                                       dlpack_stream_of(stream.value_or(0)))};
        size = frame_size(first.view, format);
    }
    Encoder encoder{size.first, size.second, distance, device, 1};
    return encoder.encode(planes, format, matrix, range, siting, stream, std::nullopt);
}

}  // namespace

NB_MODULE(cujpegxl, m) {
    m.doc() = "Python bindings of the cujpegxl encoder.";
    m.attr("API_VERSION") = cujpegxl_api_version();
    m.def("api_version", &cujpegxl_api_version);

    nb::enum_<cujpegxl_format>(m, "Format", "8-bit sRGB input formats, named by byte order.")
        .value("NV12", CUJPEGXL_FORMAT_NV12)
        .value("NV21", CUJPEGXL_FORMAT_NV21)
        .value("UYVY", CUJPEGXL_FORMAT_UYVY)
        .value("YUYV", CUJPEGXL_FORMAT_YUYV)
        .value("RGB8", CUJPEGXL_FORMAT_RGB8)
        .value("BGR8", CUJPEGXL_FORMAT_BGR8)
        .value("RGBA8", CUJPEGXL_FORMAT_RGBA8)
        .value("BGRA8", CUJPEGXL_FORMAT_BGRA8);
    nb::enum_<cujpegxl_ycbcr_matrix>(m, "YcbcrMatrix")
        .value("BT709", CUJPEGXL_YCBCR_MATRIX_BT709)
        .value("BT601", CUJPEGXL_YCBCR_MATRIX_BT601);
    nb::enum_<cujpegxl_ycbcr_range>(m, "YcbcrRange")
        .value("FULL", CUJPEGXL_YCBCR_RANGE_FULL)
        .value("LIMITED", CUJPEGXL_YCBCR_RANGE_LIMITED);
    nb::enum_<cujpegxl_chroma_siting>(m, "ChromaSiting",
                                      "The horizontal chroma siting of NV12 and NV21.")
        .value("CENTER", CUJPEGXL_CHROMA_SITING_CENTER)
        .value("LEFT", CUJPEGXL_CHROMA_SITING_LEFT);

    nb::class_<Encoder>(m, "Encoder",
                        R"(A pipeline of up to `pipeline_depth` frames in flight on a CUDA device.

Frames are images of the configured size, passed as the planes of their
`format`, of uint8 with contiguous rows and any row stride:
- NV12, NV21: a luma plane of shape (H, W) and a chroma plane of shape
  ((H+1)//2, 2*((W+1)//2)) or ((H+1)//2, (W+1)//2, 2);
- UYVY, YUYV: one plane of shape (H, 4*((W+1)//2)) or (H, 2*((W+1)//2), 2),
  whose rows start at multiples of 4 bytes;
- RGB8, BGR8: one plane of shape (H, W, 3);
- RGBA8, BGRA8: one plane of shape (H, W, 4), whose fourth byte is ignored.
A plane is read from device memory, through DLPack or
__cuda_array_interface__, or copied from host memory, through DLPack or the
buffer protocol. Inputs are kept alive until their frame is received.

Not thread-safe: a call while another one on the same encoder is running raises
RuntimeError.)")
        .def(nb::init<std::uint32_t, std::uint32_t, float, std::int32_t, std::uint32_t>(),
             "width"_a, "height"_a, "distance"_a = 1.0f, "device"_a = 0, "pipeline_depth"_a = 1)
        .def("configure", &Encoder::configure, "width"_a, "height"_a, "distance"_a,
             "Applies to the frames submitted afterwards.")
        .def("submit", &Encoder::submit, "planes"_a, "format"_a = CUJPEGXL_FORMAT_NV12,
             "matrix"_a = CUJPEGXL_YCBCR_MATRIX_BT709, "range"_a = CUJPEGXL_YCBCR_RANGE_FULL,
             "siting"_a = CUJPEGXL_CHROMA_SITING_CENTER, "stream"_a = nb::none(),
             "consumed_event"_a = nb::none(),
             R"(Starts encoding a frame and returns without waiting for it.

`matrix` and `range` apply to the YCbCr formats, `siting` to NV12 and NV21
(UYVY and YUYV chroma is co-sited). `stream` is a raw cudaStream_t of the
encoder's device (None for the legacy default stream): the planes are read
after the work enqueued on it before the call. `consumed_event`, a raw
cudaEvent_t of the encoder's device, is recorded right after the encoder's last
read of the planes (or of their uploaded copies), so device planes may be
reused once it completes; the inputs are still kept alive until the frame is
received. RuntimeError if `pipeline_depth` frames are in flight.)")
        .def("receive", &Encoder::receive,
             "Waits for the oldest frame in flight and returns its .jxl file.")
        .def("encode", &Encoder::encode, "planes"_a, "format"_a = CUJPEGXL_FORMAT_NV12,
             "matrix"_a = CUJPEGXL_YCBCR_MATRIX_BT709, "range"_a = CUJPEGXL_YCBCR_RANGE_FULL,
             "siting"_a = CUJPEGXL_CHROMA_SITING_CENTER, "stream"_a = nb::none(),
             "consumed_event"_a = nb::none(),
             "submit() then receive(), with no other frame in flight.")
        .def_prop_ro("pipeline_depth", &Encoder::pipeline_depth)
        .def_prop_ro("in_flight", &Encoder::in_flight)
        .def("close", &Encoder::close,
             "Waits for the frames in flight and releases the encoder; idempotent.")
        .def("__enter__", &Encoder::enter, nb::rv_policy::reference)
        .def("__exit__", [](Encoder& encoder, const nb::args&) { encoder.close(); });

    m.def("encode", &encode, "planes"_a, "distance"_a = 1.0f, "format"_a = CUJPEGXL_FORMAT_NV12,
          "matrix"_a = CUJPEGXL_YCBCR_MATRIX_BT709, "range"_a = CUJPEGXL_YCBCR_RANGE_FULL,
          "siting"_a = CUJPEGXL_CHROMA_SITING_CENTER, "device"_a = 0, "stream"_a = nb::none(),
          R"(Encodes a frame on a new encoder of `device` and returns its .jxl file.

The frame size is that of the planes, laid out as described in `Encoder`; a
UYVY or YUYV frame is taken to have an even width. The other arguments are as
in `Encoder.submit`.)");
}
