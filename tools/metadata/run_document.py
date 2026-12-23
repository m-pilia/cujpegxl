# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Run documents of the Python tools; see tools/metadata/run_metadata.h."""

from __future__ import annotations

import json
import pathlib
import sys

import pyrunmetadata


def run_metadata(tool: str) -> dict:
    return json.loads(pyrunmetadata.run_metadata(tool, sys.argv))


def gpu_metadata(device: int) -> dict:
    return json.loads(pyrunmetadata.gpu_metadata(device))


def file_manifest(paths: list[pathlib.Path]) -> list[dict]:
    return json.loads(pyrunmetadata.file_manifest([str(p) for p in paths]))


def dataset_metadata(directory: pathlib.Path, paths: list[pathlib.Path]) -> dict:
    """The dataset of `paths`, named after their `directory`."""
    return json.loads(pyrunmetadata.dataset_metadata(directory.resolve().name,
                                                     [str(p) for p in paths]))


def resolve_invocation_path(path: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(pyrunmetadata.resolve_invocation_path(str(path)))


def write(document: dict, output: pathlib.Path | None) -> pathlib.Path:
    """Write `document` as write_run_document does; returns the path written."""
    return pathlib.Path(pyrunmetadata.write_run_document(
        json.dumps(document, allow_nan=False), None if output is None else str(output)))
