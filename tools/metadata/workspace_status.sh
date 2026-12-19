#!/usr/bin/env bash
# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# Bazel workspace status for --config=stamp: the commit and the source tree hash
# (the git tree of the working tree as built, uncommitted changes included).
# Source trees without git provide the same lines in a SOURCE_VERSION file.

set -euo pipefail

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    index_file=$(mktemp)
    trap 'rm -f "$index_file"' EXIT
    cp "$(git rev-parse --git-dir)/index" "$index_file"
    GIT_INDEX_FILE=$index_file git add -A
    echo "STABLE_CUJPEGXL_COMMIT $(git rev-parse HEAD)"
    echo "STABLE_CUJPEGXL_TREE $(GIT_INDEX_FILE=$index_file git write-tree)"
elif [[ -f SOURCE_VERSION ]]; then
    cat SOURCE_VERSION
else
    echo "workspace_status.sh: neither a git work tree nor a SOURCE_VERSION file" >&2
    exit 1
fi
