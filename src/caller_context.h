// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_CALLER_CONTEXT_H_
#define CUJPEGXL_SRC_CALLER_CONTEXT_H_

#include <cuda.h>

namespace cujpegxl {

// Restores the calling thread's current context, or the absence of one. Without
// a driver no context can be current, and there is nothing to restore.
//
// Also separates the CUDA errors of the guarded code from the caller's: the
// runtime keeps a thread's last error until cudaGetLastError() reads it, so one
// left by earlier calls would pass for a failed kernel launch. An error pending
// at either end of the guard's lifetime is discarded, as the runtime offers no
// way to put it back.
class CallerContextGuard {
public:
    CallerContextGuard();
    CallerContextGuard(const CallerContextGuard&) = delete;
    CallerContextGuard& operator=(const CallerContextGuard&) = delete;
    ~CallerContextGuard();

private:
    CUcontext context_{nullptr};
    bool saved_{false};
};

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_CALLER_CONTEXT_H_
