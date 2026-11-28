// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_XYB_H_
#define CUJPEGXL_SRC_XYB_H_

#include "input_format.h"

namespace cujpegxl {

// Converts `image` to a device-resident planar XYB float image through the
// front end's source (see FrontendInput), matching libjxl's opsin transform
// (raw ToXYB output, not ScaleXYB'd). `xyb` receives three tightly packed
// width*height float planes (X, then Y, then B), row-major. Returns false on a
// CUDA error.
bool image_to_xyb(const InputImage& image, float* xyb);

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_XYB_H_
