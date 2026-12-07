// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_WARP_SCAN_CUH_
#define CUJPEGXL_SRC_WARP_SCAN_CUH_

#include <cstdint>

namespace cujpegxl {

// Inclusive prefix sum of `v` over the lanes of a fully active warp.
template <typename T>
__device__ inline T warp_inclusive_sum(T v, unsigned int lane) {
    for (unsigned int d{1}; d < 32; d <<= 1) {
        const T below{__shfl_up_sync(~0u, v, d)};
        if (lane >= d) {
            v += below;
        }
    }
    return v;
}

// Maximum of `v` over the lanes of a fully active warp.
__device__ inline std::uint32_t warp_max(std::uint32_t v) {
    for (unsigned int d{16}; d != 0; d >>= 1) {
        v = max(v, __shfl_xor_sync(~0u, v, d));
    }
    return v;
}

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_WARP_SCAN_CUH_
