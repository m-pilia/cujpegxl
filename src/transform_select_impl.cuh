// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_TRANSFORM_SELECT_IMPL_CUH_
#define CUJPEGXL_SRC_TRANSFORM_SELECT_IMPL_CUH_

namespace cujpegxl {

// Lagrange weight (pixel-domain SSE per estimated bit) of the selection RD
// proxy at distance 1. It grows as distance^TRANSFORM_SELECT_LAMBDA_EXPONENT,
// faster than the quantizer step, so that large transforms keep their share at
// high distance.
inline constexpr float TRANSFORM_SELECT_LAMBDA = 6.0e-4f;
inline constexpr double TRANSFORM_SELECT_LAMBDA_EXPONENT = 1.7;

// Estimated bits that signal one transform (its strategy and quant-field
// tokens), added to every candidate's rate.
inline constexpr float TRANSFORM_SIGNALING_BITS = 3.0f;

// Minimum proxy-cost reduction required to prefer a split over the larger block.
// A flat block's AC is analytically zero but leaves a small single-precision
// residual; this floor keeps such numerical ties on the larger block while
// staying far below any real split benefit (region costs are O(1) and up).
inline constexpr float TRANSFORM_SELECT_SPLIT_EPS = 1.0e-6f;

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_TRANSFORM_SELECT_IMPL_CUH_
