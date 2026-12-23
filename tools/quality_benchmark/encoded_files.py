# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Bitstreams saved in a directory together with the run document that lists them.

The format is that of save_encodes (tools/benchmark/bench_run.h): one row per
file with its codec, settings, size and SHA-256, and the index of its input in
the files of the document's dataset, or of the first of several consecutive
ones, whose number is the row's "frames". The inputs are raw frames named and written
by tools/corpus/corpus_prep.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib

import numpy as np

import corpus_prep as cp
import run_document

DOCUMENT_NAME = "encoded.json"

SETTINGS = ("distance", "quality", "qp", "effort", "preset", "mode", "spatial_aq")


def sha256(data: bytes | np.ndarray) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclasses.dataclass(frozen=True)
class EncodedFile:
    path: pathlib.Path
    codec: str
    settings: dict
    coded_bytes: int
    sha256: str
    # Host name of the machine that encoded the file.
    platform: str
    # The SHA-256 of the frames that the file holds, in their order, by file name.
    frames: dict[str, str]

    def read(self) -> bytes:
        data = self.path.read_bytes()
        if sha256(data) != self.sha256:
            raise ValueError(f"{self.path} differs from the file its run document lists")
        return data

    def check_input(self, frame_name: str, frame_sha256: str) -> None:
        if frame_sha256 != self.frames[frame_name]:
            raise ValueError(f"{self.path} was encoded from another {frame_name}")


def read_document(path: pathlib.Path) -> tuple[dict, list[EncodedFile]]:
    """The metadata and the files of a run document, which lies in their directory."""
    document = json.loads(path.read_text())
    metadata = document["metadata"]
    inputs = metadata["dataset"]["files"]
    files = []
    for row in document["rows"]:
        if "file" not in row:
            raise ValueError(f"{path} lists no saved files")
        frames = inputs[row["input"]:row["input"] + row.get("frames", 1)]
        files.append(EncodedFile(
            path=path.parent / row["file"],
            codec=row["codec"],
            settings={key: row[key] for key in SETTINGS if key in row},
            coded_bytes=row["bytes"],
            sha256=row["sha256"],
            platform=metadata["host"],
            frames={pathlib.PurePath(frame["path"]).name: frame["sha256"] for frame in frames},
        ))
    missing = [str(file.path) for file in files if not file.path.is_file()]
    if missing:
        raise FileNotFoundError(f"{path} lists missing files: {', '.join(missing)}")
    return metadata, files


class EncodedFileWriter:
    def __init__(self, directory: pathlib.Path) -> None:
        self._directory = run_document.resolve_invocation_path(directory)
        self._document_path = self._directory / DOCUMENT_NAME
        if self._document_path.exists():
            raise FileExistsError(f"{self._document_path} exists: the directory holds another run")
        self._directory.mkdir(parents=True, exist_ok=True)
        self._inputs: list[dict] = []
        self._rows: list[dict] = []

    def add_input(self, source: cp.Source, frame: cp.Nv12Frame, frame_format: str,
                  data: bytes) -> int:
        """Record a frame that files are encoded from; returns its index for `save`."""
        self._inputs.append({"path": cp.frame_file_name(source, frame_format),
                             "bytes": len(data), "sha256": sha256(data),
                             "width": frame.width, "height": frame.height})
        return len(self._inputs) - 1

    def save(self, input_index: int, codec: str, settings: dict, extension: str,
             data: bytes) -> str:
        """Write one bitstream; returns its file name."""
        frame = self._inputs[input_index]
        name = "_".join([pathlib.PurePath(frame["path"]).stem, codec,
                         *(f"{key}={value}" for key, value in sorted(settings.items()))])
        name += extension
        (self._directory / name).write_bytes(data)
        self._rows.append({"codec": codec, "width": frame["width"], "height": frame["height"],
                           "input": input_index, "file": name, "bytes": len(data),
                           "sha256": sha256(data), **settings})
        return name

    def write_document(self, metadata: dict) -> None:
        dataset = {"name": metadata["dataset"]["name"], "files": self._inputs}
        run_document.write({"metadata": {**metadata, "dataset": dataset}, "rows": self._rows},
                           self._document_path)
