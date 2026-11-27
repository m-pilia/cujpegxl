// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_CALLER_CONTEXT_H_
#define CUJPEGXL_SRC_CALLER_CONTEXT_H_

#include <cuda.h>

namespace cujpegxl {

// Also restores the absence of a current context. Without a driver no context
// can be current, and the guard does nothing.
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
