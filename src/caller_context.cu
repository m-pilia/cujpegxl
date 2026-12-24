// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "caller_context.h"

#include <cudaTypedefs.h>
#include <cuda_runtime.h>

namespace cujpegxl {
namespace {

struct DriverContextApi {
    PFN_cuCtxGetCurrent_v4000 get_current{nullptr};
    PFN_cuCtxSetCurrent_v4000 set_current{nullptr};
};

// Through the runtime's entry points, so that the library does not link the
// driver library. Both null when the driver is missing.
const DriverContextApi& driver_context_api() {
    static const DriverContextApi api{[] {
        void* get_current{nullptr};
        void* set_current{nullptr};
        cudaDriverEntryPointQueryResult get_found{};
        cudaDriverEntryPointQueryResult set_found{};
        const bool found{
            cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &get_current, 4000,
                                             cudaEnableDefault, &get_found) == cudaSuccess &&
            get_found == cudaDriverEntryPointSuccess &&
            cudaGetDriverEntryPointByVersion("cuCtxSetCurrent", &set_current, 4000,
                                             cudaEnableDefault, &set_found) == cudaSuccess &&
            set_found == cudaDriverEntryPointSuccess};
        if (!found) {
            return DriverContextApi{};
        }
        return DriverContextApi{reinterpret_cast<PFN_cuCtxGetCurrent_v4000>(get_current),
                                reinterpret_cast<PFN_cuCtxSetCurrent_v4000>(set_current)};
    }()};
    return api;
}

}  // namespace

CallerContextGuard::CallerContextGuard() {
    const DriverContextApi& api{driver_context_api()};
    saved_ = api.get_current != nullptr && api.get_current(&context_) == CUDA_SUCCESS;
    cudaGetLastError();
}

CallerContextGuard::~CallerContextGuard() {
    if (saved_) {
        driver_context_api().set_current(context_);
    }
    cudaGetLastError();
}

}  // namespace cujpegxl
