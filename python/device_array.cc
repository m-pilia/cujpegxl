// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Python.h must precede the standard headers.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

constexpr std::int32_t DEVICE{0};

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

void CUDART_CB sleep_milliseconds(void* milliseconds) {
    std::this_thread::sleep_for(
        std::chrono::milliseconds{reinterpret_cast<std::uintptr_t>(milliseconds)});
}

class Stream {
public:
    Stream() {
        check_cuda(cudaSetDevice(DEVICE));
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(stream_); }

    cudaStream_t get() const { return stream_; }
    std::uintptr_t handle() const { return reinterpret_cast<std::uintptr_t>(stream_); }

    // Holds back the work enqueued afterwards by a host callback.
    void delay(std::uint32_t milliseconds) const {
        check_cuda(
            cudaLaunchHostFunc(stream_, sleep_milliseconds,
                               reinterpret_cast<void*>(static_cast<std::uintptr_t>(milliseconds))));
    }

private:
    cudaStream_t stream_{nullptr};
};

class Event {
public:
    Event() {
        check_cuda(cudaSetDevice(DEVICE));
        check_cuda(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(event_); }

    std::uintptr_t handle() const { return reinterpret_cast<std::uintptr_t>(event_); }
    void synchronize() const { check_cuda(cudaEventSynchronize(event_)); }

private:
    cudaEvent_t event_{nullptr};
};

struct CudaFree {
    void operator()(std::uint8_t* data) const { cudaFree(data); }
};

struct CudaFreeHost {
    void operator()(std::uint8_t* data) const { cudaFreeHost(data); }
};

// A copy of a C-contiguous host array in device memory, with rows of
// `row_pitch` bytes. With a `stream` the copy is enqueued on it after a host
// callback sleeping `delay_ms`, and the __cuda_array_interface__ asks consumers
// to wait on it.
class DeviceArray {
public:
    DeviceArray(const nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>& host,
                std::optional<std::size_t> row_pitch, const Stream* stream, std::uint32_t delay_ms)
        : shape_(host.shape_ptr(), host.shape_ptr() + host.ndim()),
          stream_{stream == nullptr ? std::nullopt : std::optional{stream->handle()}} {
        if (host.ndim() < 2) {
            throw std::invalid_argument("host must have at least 2 dimensions");
        }
        const std::size_t rows{shape_[0]};
        const std::size_t row_bytes{host.size() / rows};
        pitch_ = row_pitch.value_or(row_bytes);
        if (pitch_ < row_bytes) {
            throw std::invalid_argument("row_pitch must be at least the row size");
        }
        // The allocations precede the delay, since they may wait for the work
        // enqueued before. A copy from pageable memory would too, hence the
        // pinned staging buffer.
        check_cuda(cudaSetDevice(DEVICE));
        void* data{nullptr};
        check_cuda(cudaMalloc(&data, pitch_ * rows));
        data_.reset(static_cast<std::uint8_t*>(data));
        void* staging{nullptr};
        check_cuda(cudaMallocHost(&staging, host.size()));
        staging_.reset(static_cast<std::uint8_t*>(staging));
        std::memcpy(staging_.get(), host.data(), host.size());
        if (stream == nullptr) {
            check_cuda(cudaMemcpy2D(data_.get(), pitch_, staging_.get(), row_bytes, row_bytes, rows,
                                    cudaMemcpyHostToDevice));
            return;
        }
        stream->delay(delay_ms);
        check_cuda(cudaMemcpy2DAsync(data_.get(), pitch_, staging_.get(), row_bytes, row_bytes,
                                     rows, cudaMemcpyHostToDevice, stream->get()));
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    // The copy may still be pending when the members free its buffers.
    ~DeviceArray() { cudaDeviceSynchronize(); }

    // Returns once written, ordered after no other work.
    void fill(std::uint8_t value) {
        const Stream stream{};
        check_cuda(cudaMemsetAsync(data_.get(), value, pitch_ * shape_[0], stream.get()));
        check_cuda(cudaStreamSynchronize(stream.get()));
    }

    static nb::object dlpack(nb::pointer_and_handle<DeviceArray> self, const nb::kwargs& kwargs) {
        return self.p->tensor(self.h).attr("__dlpack__")(**kwargs);
    }

    static nb::object dlpack_device(nb::pointer_and_handle<DeviceArray> self) {
        return self.p->tensor(self.h).attr("__dlpack_device__")();
    }

    nb::dict cuda_array_interface() const {
        nb::dict interface{};
        interface["shape"] = nb::tuple{nb::cast(shape_)};
        interface["typestr"] = "|u1";
        interface["data"] = nb::make_tuple(reinterpret_cast<std::uintptr_t>(data_.get()), false);
        interface["version"] = 3;
        interface["strides"] =
            pitch_ == row_bytes() ? nb::none() : nb::object{nb::tuple{nb::cast(strides())}};
        interface["stream"] = stream_ ? nb::cast(*stream_) : nb::none();
        return interface;
    }

private:
    std::size_t row_bytes() const {
        std::size_t bytes{1};
        for (std::size_t i{1}; i < shape_.size(); ++i) {
            bytes *= shape_[i];
        }
        return bytes;
    }

    std::vector<std::int64_t> strides() const {
        std::vector<std::int64_t> strides(shape_.size(), 1);
        for (std::size_t i{shape_.size() - 1}; i > 1; --i) {
            strides[i - 1] = strides[i] * static_cast<std::int64_t>(shape_[i]);
        }
        strides[0] = static_cast<std::int64_t>(pitch_);
        return strides;
    }

    nb::object tensor(nb::handle owner) const {
        const std::vector<std::int64_t> tensor_strides{strides()};
        return nb::cast(nb::ndarray<nb::array_api, const std::uint8_t, nb::device::cuda>{
            data_.get(), shape_.size(), shape_.data(), owner, tensor_strides.data(),
            nb::dtype<std::uint8_t>(), nb::device::cuda::value, DEVICE});
    }

    std::vector<std::size_t> shape_;
    std::optional<std::uintptr_t> stream_;
    std::size_t pitch_{0};
    std::unique_ptr<std::uint8_t, CudaFree> data_;
    std::unique_ptr<std::uint8_t, CudaFreeHost> staging_;
};

}  // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param): NB_MODULE fixes the parameter type.
NB_MODULE(device_array, m) {
    nb::class_<Stream>(m, "Stream")
        .def(nb::init<>())
        .def_prop_ro("handle", &Stream::handle)
        .def("delay", &Stream::delay, "milliseconds"_a);
    nb::class_<Event>(m, "Event")
        .def(nb::init<>())
        .def_prop_ro("handle", &Event::handle)
        .def("synchronize", &Event::synchronize);

    nb::class_<DeviceArray>(m, "DeviceArray")
        .def(nb::init<const nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>&,
                      std::optional<std::size_t>, const Stream*, std::uint32_t>(),
             "host"_a, "row_pitch"_a = nb::none(), "stream"_a.none() = nb::none(), "delay_ms"_a = 0)
        .def("fill", &DeviceArray::fill, "value"_a)
        .def("__dlpack__", &DeviceArray::dlpack)
        .def("__dlpack_device__", &DeviceArray::dlpack_device)
        .def_prop_ro("__cuda_array_interface__", &DeviceArray::cuda_array_interface);
}
