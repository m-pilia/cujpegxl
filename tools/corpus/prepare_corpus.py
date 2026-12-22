# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Write a dataset as the raw frame files that the benchmark programs read.

Formats, one file per image or frame and format:
  nv12          the 4:2:0 signal;
  rgb           8-bit RGB reconstructed from that signal;
  original-rgb  8-bit RGB of a PNG before its conversion to 4:2:0.

The run document (tools/metadata/run_metadata.h) has one row per file.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import pathlib

import corpus_prep as cp
import dataset_input
import run_document

SUFFIXES = {"nv12": ".nv12", "rgb": ".rgb", "original-rgb": "_original.rgb"}


def write_source(source: cp.Source, formats: list[str], out_dir: pathlib.Path) -> list[dict]:
    """Write `source` in each of `formats`; returns the rows of the files."""
    frame = source.load()
    rows = []
    for name in formats:
        if name == "nv12":
            data = frame.data
        elif name == "rgb":
            data = frame.rgb().tobytes()
        else:
            data = source.original_rgb().tobytes()
        path = out_dir / f"{cp.frame_stem(source)}{SUFFIXES[name]}"
        path.write_bytes(data)
        row = {"source": source.name, "resolution": source.resolution, "format": name,
               "file": path.name, "width": frame.width, "height": frame.height,
               "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if name == "nv12":
            row |= dataclasses.asdict(frame.colour)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    dataset_input.add_arguments(parser, "--resolution")
    parser.add_argument("--formats", nargs="+", choices=list(SUFFIXES), default=["nv12"],
                        help="Formats to write (default: nv12).")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True,
                        help="Directory of the frame files (created if missing).")
    parser.add_argument("--output", type=pathlib.Path, default=None,
                        help="Run document path (default: corpus_prep-<UTC time>.json).")
    args = parser.parse_args(argv)
    if args.yuv is not None and "original-rgb" in args.formats:
        parser.error("--yuv sequences have no original RGB")

    dataset = dataset_input.from_args(parser, args)
    metadata = run_document.run_metadata("corpus_prep")
    metadata["dataset"] = dataset.metadata
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for source in dataset.sources
            for row in write_source(source, list(dict.fromkeys(args.formats)), args.out_dir)]
    run_document.write({"metadata": metadata, "rows": rows}, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
