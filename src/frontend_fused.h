// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_FRONTEND_FUSED_H_
#define CUJPEGXL_SRC_FRONTEND_FUSED_H_

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "frontend_source.h"
#include "quant_calibration.h"

namespace cujpegxl {

// Bins of the adaptive quant field histogram encode_frontend builds.
inline constexpr std::uint32_t ADAPTIVE_FIELD_BINS = 4096;

// Fused front end: collapses XYB -> adaptive quant -> gaborish ->
// transform selection -> forward DCT into one tile-resident kernel. Each CUDA
// block processes a 32x32 pixel region and writes only the adaptive quant field,
// transform decisions, and FP16 coefficients to global memory. The quantizer
// calibration and the integer quant field follow from the adaptive field.
//
// `source` samples the width x height image (see FrontendInput). `distance`
// sets the quantizer scales. `coeffs` receives three channel-major FP16
// covered-block planes, `acs` receives the transform decisions,
// `adaptive_field` the per-block float quant field and `quant_field` its
// integers under `calibration`, whose global scale is libjxl's for the
// adaptive field's median and median absolute deviation, estimated from a
// histogram in `field_histogram` (ADAPTIVE_FIELD_BINS entries of scratch).
// The outputs cover the frame padded to whole blocks (see padded_to_blocks).
// All pointers are device addresses.
// Deterministic. Enqueues on `stream` without waiting; returns false on a
// launch error.
bool encode_frontend(const FrontendSource& source, std::size_t width, std::size_t height,
                     float distance, __half* coeffs, std::int8_t* acs, float* adaptive_field,
                     std::uint32_t* field_histogram, std::int32_t* quant_field,
                     QuantCalibration* calibration, cudaStream_t stream);

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_FRONTEND_FUSED_H_
