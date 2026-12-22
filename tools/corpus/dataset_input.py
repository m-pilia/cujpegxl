# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Command-line selection of a tool's images: PNG files or frames of raw sequences."""

from __future__ import annotations

import argparse
import dataclasses
import pathlib

import corpus_prep as cp
import run_document

DEFAULT_DATA_DIR = pathlib.Path("data")
DEFAULT_RESOLUTION = "2160p"


@dataclasses.dataclass(frozen=True)
class Dataset:
    sources: list[cp.Source]
    metadata: dict


def _dims(value: str) -> tuple[int, int]:
    width, _, height = value.partition("x")
    try:
        dims = (int(width), int(height))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WxH, got {value!r}") from None
    if min(dims) < 1:
        raise argparse.ArgumentTypeError(f"expected positive dimensions, got {value!r}")
    return dims


def add_arguments(parser: argparse.ArgumentParser, resolution_flag: str) -> None:
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=None,
        help=f"Directory of PNG images (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        resolution_flag,
        dest="resolution",
        choices=cp.RESOLUTIONS,
        default=None,
        help="Rung the 4K images or frames are downscaled to, or native to use them at "
        f"their own size (default: {DEFAULT_RESOLUTION} for PNGs, native for --yuv, which "
        f"takes {' or '.join(cp.SEQUENCE_RESOLUTIONS)}).",
    )
    sequences = parser.add_argument_group(
        "raw sequences", "Frames of raw 8-bit I420 files, in place of PNG images.")
    sequences.add_argument("--yuv", type=pathlib.Path, nargs="+", default=None,
                           help="Sequence files, all of the same frame size.")
    sequences.add_argument("--dims", type=_dims, default=None, help="Frame size, WxH.")
    sequences.add_argument("--frames", type=int, nargs=2, default=None,
                           metavar=("FIRST", "COUNT"), help="Frames taken from each file.")
    sequences.add_argument("--matrix", choices=cp.MATRICES, default=None,
                           help="Y'CbCr matrix (default: bt709).")
    sequences.add_argument("--range", choices=cp.RANGES, default=None,
                           help="Sample range (default: full).")
    sequences.add_argument("--siting", choices=cp.SITINGS, default=None,
                           help="Horizontal chroma siting (default: center).")


def from_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Dataset:
    """The dataset of the arguments of add_arguments; parser.error if they conflict."""
    sequence_args = {"--dims": args.dims, "--frames": args.frames, "--matrix": args.matrix,
                     "--range": args.range, "--siting": args.siting}
    if args.yuv is None:
        given = [flag for flag, value in sequence_args.items() if value is not None]
        if given:
            parser.error(f"{', '.join(given)} only apply to --yuv")
        data_dir = args.data_dir or DEFAULT_DATA_DIR
        sources = cp.png_sources(data_dir, args.resolution or DEFAULT_RESOLUTION)
        return Dataset(sources, run_document.dataset_metadata(
            data_dir, [source.path for source in sources]))

    if args.data_dir is not None:
        parser.error("--yuv and --data-dir are mutually exclusive")
    if args.dims is None or args.frames is None:
        parser.error("--yuv needs --dims and --frames")
    first, count = args.frames
    if first < 0 or count < 1:
        parser.error("--frames needs FIRST >= 0 and COUNT >= 1")
    width, height = args.dims
    colour = cp.Colour(**{key: value for key, value in (("matrix", args.matrix),
                                                        ("range", args.range),
                                                        ("siting", args.siting))
                          if value is not None})
    try:
        sources = cp.yuv_sources(args.yuv, width, height, first, count, colour,
                                 args.resolution or cp.NATIVE)
    except ValueError as error:
        parser.error(str(error))
    metadata = run_document.dataset_metadata(args.yuv[0].parent, args.yuv)
    metadata["sequence"] = {"width": width, "height": height, "first_frame": first,
                            "frame_count": count, **dataclasses.asdict(colour)}
    return Dataset(sources, metadata)
