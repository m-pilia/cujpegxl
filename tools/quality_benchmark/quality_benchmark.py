# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Rate-distortion quality benchmark: cujpegxl vs nvJPEG vs libjxl.

Encodes the images with all three codecs across a quality/distance ladder,
decodes each output back to RGB, and scores perceptual quality (butteraugli,
ssimulacra2, MS-SSIM of the luma) and PSNR (of RGB and of the luma) against a
shared reference. The images are PNGs (4K masters downscaled to a --resolution
rung, 2160p by default, or native: used at their own size) or frames of raw I420
sequences (--yuv, native by default or downscaled to 1080p) with their colour
description. The reference is the RGB reconstructed from the 4:2:0 signal the GPU
encoders see, so the comparison isolates codec distortion from the shared chroma
subsampling and gives libjxl no full-chroma advantage. Chroma is upsampled with
the same bilinear kernel the encoder reads it with, so a lossless codec scores
~0 rather than paying a chroma-upsampling mismatch floor.

cujpegxl and libjxl share the butteraugli-distance axis (so they are directly
comparable at a given distance); nvJPEG's quality axis is reported as its own
curve. Compression ratio uses the raw RGB byte count (W*H*3) as the baseline so
it is consistent across codecs and independent of PNG's lossless compression.

With --jxl-dir the cujpegxl files are read from a directory of files encoded
elsewhere (e.g. on another device), named as in tools/corpus/jxl_dir, instead of
being encoded here.

Encoding and the GPU metrics run in the main process; loading the frames and
decoding run in --jobs worker processes.

The rows go to a run document (tools/metadata/run_metadata.h). With
--cached-input, its metadata also holds the cached document's metadata, the
provenance of the reused rows.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import io
import itertools
import json
import multiprocessing
import os
import pathlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image

import corpus_prep as cp
import cujpegxl
import dataset_input
import jxl_dir
import pygpumetrics
import pylibjxl
import pynvjpeg
import run_document

DEFAULT_DISTANCES: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
DEFAULT_QUALITIES: tuple[int, ...] = (70, 80, 90, 95)


@dataclass
class Row:
    image: str
    resolution: str
    codec: str
    param: str
    coded_bytes: int
    bpp: float
    ratio: float
    psnr: float
    psnr_y: float
    # None for images too small for MS-SSIM.
    ms_ssim: float | None
    butteraugli: float
    ssimulacra2: float

    def as_dict(self) -> dict:
        return {
            "image": self.image,
            "resolution": self.resolution,
            "codec": self.codec,
            "param": self.param,
            "coded_bytes": self.coded_bytes,
            "bpp": self.bpp,
            "ratio": self.ratio,
            "psnr": self.psnr,
            "psnr_y": self.psnr_y,
            "ms_ssim": self.ms_ssim,
            "butteraugli": self.butteraugli,
            "ssimulacra2": self.ssimulacra2,
        }


@dataclass
class BenchConfig:
    distances: tuple[float, ...] = DEFAULT_DISTANCES
    qualities: tuple[int, ...] = DEFAULT_QUALITIES
    device: int = 0


# Produce the cujpegxl .jxl of one image at one distance, from its NV12 frame or
# from a pre-encoded file.
CujpegxlFn = Callable[[cp.Source, cp.Nv12Frame, float], bytes]


def device_cujpegxl(device: int) -> CujpegxlFn:
    encoder: cujpegxl.Encoder | None = None

    def encode(source: cp.Source, frame: cp.Nv12Frame, distance: float) -> bytes:
        nonlocal encoder
        if encoder is None:
            encoder = cujpegxl.Encoder(frame.width, frame.height, device=device)
        encoder.configure(frame.width, frame.height, distance)
        nv12 = np.frombuffer(frame.data, dtype=np.uint8)
        luma_bytes = frame.width * frame.height
        return encoder.encode(nv12[:luma_bytes].reshape(frame.height, frame.width),
                              nv12[luma_bytes:].reshape((frame.height + 1) // 2, -1),
                              matrix=getattr(cujpegxl.YcbcrMatrix, frame.colour.matrix.upper()),
                              range=getattr(cujpegxl.YcbcrRange, frame.colour.range.upper()),
                              siting=getattr(cujpegxl.ChromaSiting, frame.colour.siting.upper()))

    return encode


def file_cujpegxl(directory: pathlib.Path, sources: list[cp.Source],
                  distances: tuple[float, ...]) -> CujpegxlFn:
    """Read the .jxl files of `directory`; every requested file must exist."""
    paths = jxl_dir.jxl_paths(
        directory, [(source.stem, source.resolution, d) for source in sources for d in distances])

    def read(source: cp.Source, frame: cp.Nv12Frame, distance: float) -> bytes:
        return paths[(source.stem, source.resolution, distance)].read_bytes()

    return read


def bits_per_pixel(coded_bytes: int, width: int, height: int) -> float:
    return 8.0 * coded_bytes / (width * height)


def compression_ratio(coded_bytes: int, width: int, height: int) -> float:
    return (width * height * 3) / coded_bytes


def decode_jpeg(jpeg_bytes: bytes, colour: cp.Colour) -> np.ndarray:
    """Decode nvJPEG output to RGB with the colour description of its input.

    nvJPEG emits a bare JFIF stream, so libjpeg's default RGB decode applies the
    JFIF/BT.601 full-range inverse. But the stored Y'CbCr are the input's
    samples, of `colour`, so that mismatch would impose a fixed chroma rotation
    on every pixel (a butteraugli floor independent of quality).
    `draft("YCbCr")` makes libjpeg hand back the raw stored samples without
    color conversion, and inverting them with `colour` keeps nvJPEG on the same
    convention as the reference and the other codecs.
    """
    with Image.open(io.BytesIO(jpeg_bytes)) as handle:
        handle.draft("YCbCr", handle.size)
        if handle.mode != "YCbCr":
            raise RuntimeError(
                f"expected raw YCbCr decode, got mode {handle.mode!r}; the BT.709 "
                "inverse would be applied to the wrong color space"
            )
        ycbcr = np.asarray(handle, dtype=np.float64)
    return cp.ycbcr_to_rgb(ycbcr, colour)


@dataclass
class Encoded:
    codec: str
    param: str
    data: bytes


@dataclass
class ImageJob:
    image: str
    resolution: str
    width: int
    height: int
    colour: cp.Colour
    reference: np.ndarray
    encoded: list[Encoded]


def prepare_frame(source: cp.Source) -> tuple[cp.Nv12Frame, np.ndarray]:
    """Return the NV12 frame of `source` and its RGB reconstruction."""
    frame = source.load()
    return frame, frame.rgb()


def encode_image(
    source: cp.Source,
    frame: cp.Nv12Frame,
    reference: np.ndarray,
    cfg: BenchConfig,
    encode_cujpegxl: CujpegxlFn,
    encode_references: bool,
) -> ImageJob:
    """Encode one frame with cujpegxl and, if `encode_references`, with libjxl and nvJPEG."""
    nv12 = np.frombuffer(frame.data, dtype=np.uint8)

    encoded = [
        Encoded("cujpegxl", f"d={d}", encode_cujpegxl(source, frame, d)) for d in cfg.distances
    ]
    if encode_references:
        encoded.extend(
            Encoded("libjxl", f"d={d}", pylibjxl.encode(reference, d)) for d in cfg.distances
        )
        encoded.extend(
            Encoded("nvjpeg", f"q={q}",
                    pynvjpeg.encode(nv12, frame.width, frame.height, q, cfg.device))
            for q in cfg.qualities
        )
    return ImageJob(source.name, source.resolution, frame.width, frame.height, frame.colour,
                    reference, encoded)


def decode_image(job: ImageJob) -> list[np.ndarray]:
    """Decode every encoding of `job`."""
    return [decode_jpeg(e.data, job.colour) if e.codec == "nvjpeg" else pylibjxl.decode(e.data)
            for e in job.encoded]


def score_image(job: ImageJob, decoded: list[np.ndarray], device: int) -> list[Row]:
    """Complete the rows of `job` with the GPU metrics of its `decoded` images."""
    rows = []
    for e, scores in zip(job.encoded, pygpumetrics.score(job.reference, decoded, device),
                         strict=True):
        rows.append(Row(
            image=job.image,
            resolution=job.resolution,
            codec=e.codec,
            param=e.param,
            coded_bytes=len(e.data),
            bpp=bits_per_pixel(len(e.data), job.width, job.height),
            ratio=compression_ratio(len(e.data), job.width, job.height),
            psnr=scores.psnr,
            psnr_y=scores.psnr_y,
            ms_ssim=scores.ms_ssim,
            butteraugli=scores.butteraugli,
            ssimulacra2=scores.ssimulacra2,
        ))
    return rows


def bench_images(
    sources: list[cp.Source],
    cfg: BenchConfig,
    encode_cujpegxl: CujpegxlFn,
    cached: dict[tuple[str, str, str, str], Row] | None,
    jobs: int,
) -> list[Row]:
    """Encode and run the GPU metrics here; prepare and decode in workers.

    The GPU codecs and metrics share this process's single CUDA context. The
    workers are spawned rather than forked, since a forked child cannot use the
    parent's CUDA state. Frames are prepared at most `jobs` ahead and at most
    2 * `jobs` images are decoding, to bound the memory held by queued frames,
    references and decoded images. Rows are returned in frame order, as with a
    serial run.
    """
    rows: list[Row] = []
    pending: collections.deque[tuple[ImageJob, concurrent.futures.Future, list[Row]]] = (
        collections.deque())

    def collect_oldest() -> None:
        job, future, cached_rows = pending.popleft()
        rows.extend(score_image(job, future.result(), cfg.device))
        rows.extend(cached_rows)

    with concurrent.futures.ProcessPoolExecutor(
        jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        submissions = (pool.submit(prepare_frame, source) for source in sources)
        prepared = collections.deque(itertools.islice(submissions, jobs))
        for source in sources:
            frame, reference = prepared.popleft().result()
            prepared.extend(itertools.islice(submissions, 1))
            job = encode_image(source, frame, reference, cfg, encode_cujpegxl,
                               encode_references=cached is None)
            key = (source.resolution, source.name)
            cached_rows = [] if cached is None else [
                *(cached[(*key, "libjxl", f"d={d}")] for d in cfg.distances),
                *(cached[(*key, "nvjpeg", f"q={q}")] for q in cfg.qualities),
            ]
            pending.append((job, pool.submit(decode_image, job), cached_rows))
            if len(pending) > 2 * jobs:
                collect_oldest()
        while pending:
            collect_oldest()
    return rows


def load_cached_rows(
    path: pathlib.Path, rows: list[dict], sources: list[cp.Source], cfg: BenchConfig
) -> dict[tuple[str, str, str, str], Row]:
    """Index the reference `rows` of the run document at `path`."""
    cache: dict[tuple[str, str, str, str], Row] = {}
    for raw in rows:
        if raw["codec"] == "cujpegxl":
            continue
        absent = [f.name for f in dataclasses.fields(Row) if f.name not in raw]
        if absent:
            raise ValueError(
                f"{path}: row {raw['image']} {raw['codec']} {raw['param']} has no "
                f"{', '.join(absent)}; the cache must be regenerated without --cached-input."
            )
        row = Row(**raw)
        cache[(row.resolution, row.image, row.codec, row.param)] = row
    missing = [
        f"{source.resolution} {source.name} {codec} {param}"
        for source in sources
        for codec, param in [
            *(("libjxl", f"d={distance}") for distance in cfg.distances),
            *(("nvjpeg", f"q={quality}") for quality in cfg.qualities),
        ]
        if (source.resolution, source.name, codec, param) not in cache
    ]
    if missing:
        raise ValueError(
            f"{path} has no reference rows for: {', '.join(missing)}. "
            "Regenerate the cache without --cached-input."
        )
    return cache


def _format_table(rows: list[Row]) -> str:
    header = (
        f"{'image':<22} {'codec':<9} {'param':<8} {'bytes':>10} "
        f"{'bpp':>6} {'ratio':>6} {'psnr':>6} {'psnr_y':>6} {'ms_ssim':>8} "
        f"{'butter':>7} {'ssim2':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        ms_ssim = "-" if r.ms_ssim is None else f"{r.ms_ssim:.6f}"
        lines.append(
            f"{r.image[:22]:<22} {r.codec:<9} {r.param:<8} {r.coded_bytes:>10} "
            f"{r.bpp:>6.2f} {r.ratio:>6.1f} {r.psnr:>6.2f} {r.psnr_y:>6.2f} {ms_ssim:>8} "
            f"{r.butteraugli:>7.3f} {r.ssimulacra2:>7.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_input.add_arguments(parser, "--resolution")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--distances",
        type=float,
        nargs="+",
        default=list(DEFAULT_DISTANCES),
        help="Butteraugli distances for cujpegxl and libjxl.",
    )
    parser.add_argument(
        "--qualities",
        type=int,
        nargs="+",
        default=list(DEFAULT_QUALITIES),
        help="JPEG qualities for nvJPEG.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Run document path (default: quality_benchmark-<UTC time>.json).",
    )
    parser.add_argument(
        "--cached-input",
        type=pathlib.Path,
        default=None,
        help="Run document previously written by this tool; reuse its libjxl and "
        "nvJPEG rows (must cover the requested images, distances, and "
        "qualities) and only recompute cujpegxl.",
    )
    parser.add_argument(
        "--jxl-dir",
        type=pathlib.Path,
        default=None,
        help="Score the cujpegxl .jxl files in this directory instead of encoding.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count(),
        help="Worker processes that load frames and decode (default: CPU count).",
    )
    args = parser.parse_args(argv)

    cfg = BenchConfig(
        distances=tuple(args.distances),
        qualities=tuple(args.qualities),
        device=args.device,
    )
    dataset = dataset_input.from_args(parser, args)
    metadata = run_document.run_metadata("quality_benchmark")
    metadata["gpu"] = run_document.gpu_metadata(cfg.device)
    metadata["threads"] = args.jobs
    metadata["libraries"].update(libjxl=pylibjxl.version(), nvjpeg=pynvjpeg.version())
    metadata["dataset"] = dataset.metadata
    cached = None
    if args.cached_input is not None:
        cached_document = json.loads(args.cached_input.read_text())
        cached = load_cached_rows(args.cached_input, cached_document["rows"], dataset.sources,
                                  cfg)
        metadata["cached_input"] = {**run_document.file_manifest([args.cached_input])[0],
                                    "metadata": cached_document["metadata"]}
    encode_cujpegxl = (
        file_cujpegxl(args.jxl_dir, dataset.sources, cfg.distances)
        if args.jxl_dir is not None
        else device_cujpegxl(cfg.device)
    )

    all_rows = bench_images(dataset.sources, cfg, encode_cujpegxl, cached, args.jobs)

    print(_format_table(all_rows))

    run_document.write({"metadata": metadata, "rows": [r.as_dict() for r in all_rows]},
                       args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
