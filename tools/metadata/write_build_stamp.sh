#!/usr/bin/env bash
# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# Writes build_stamp.cc from a Bazel status file ($1).

set -euo pipefail

echo '#include "tools/metadata/build_stamp.h"'
echo 'std::string_view cujpegxl::tools::build_stamp_status() {'
echo '    return R"stamp('"$(grep '^STABLE_' "$1" || true)"')stamp";'
echo '}'
