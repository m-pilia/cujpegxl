# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Rate-distortion quality benchmark: cujpegxl vs nvJPEG vs libjxl.

Encodes the corpus at a --resolution rung (2160p by default, 1080p for the
eval corpus) with all three codecs across a quality/distance ladder, decodes
each output back to RGB, and scores perceptual quality (butteraugli,
ssimulacra2) and PSNR against a shared reference. Inputs are always 4K master
PNGs; the rung frame is derived with the same integer box downscale the corpus
uses. The reference is the NV12-reconstructed RGB, i.e. the same
4:2:0-subsampled signal the GPU encoders see, so the comparison isolates codec
distortion from the shared chroma subsampling and gives libjxl no full-chroma
advantage. Chroma is upsampled with the same bilinear kernel the decoders
reconstruct, so a lossless codec scores ~0 rather than paying a
chroma-upsampling mismatch floor.

cujpegxl and libjxl share the butteraugli-distance axis (so they are directly
comparable at a given distance); nvJPEG's quality axis is reported as its own
curve. Compression ratio uses the raw RGB byte count (W*H*3) as the baseline so
it is consistent across codecs and independent of PNG's lossless compression.

With --jxl-dir the cujpegxl files are read from a directory of files encoded
elsewhere (e.g. on another device), named as in tools/corpus/jxl_dir, instead of
being encoded here.

Encoding and the GPU metrics (butteraugli, ssimulacra2, PSNR) run in the main
process; loading the frames and decoding run in --jobs worker processes.

The rows go to a run document (tools/metadata/run_metadata.h). With
--cached-input, its metadata also holds the cached document's metadata, the
provenance of the reused rows.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import io
import itertools
import json
import multiprocessing
import os
import pathlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from PIL import Image

import corpus_prep as cp
import cujpegxl
import jxl_dir
import pygpumetrics
import pylibjxl
import pynvjpeg
import run_document

RESOLUTIONS = ("1080p", "2160p")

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
            "butteraugli": self.butteraugli,
            "ssimulacra2": self.ssimulacra2,
        }


@dataclass
class BenchConfig:
    distances: tuple[float, ...] = DEFAULT_DISTANCES
    qualities: tuple[int, ...] = DEFAULT_QUALITIES
    device: int = 0


# Produce the cujpegxl .jxl of one frame (source PNG stem) at one rung and
# distance, from its NV12 buffer or from a pre-encoded file.
CujpegxlFn = Callable[[str, cp.Rung, np.ndarray, float], bytes]


def device_cujpegxl(device: int, rung: cp.Rung) -> CujpegxlFn:
    encoder = cujpegxl.Encoder(rung.width, rung.height, device=device)

    def encode(frame: str, rung: cp.Rung, nv12: np.ndarray, distance: float) -> bytes:
        luma_bytes = rung.width * rung.height
        encoder.configure(rung.width, rung.height, distance)
        return encoder.encode(nv12[:luma_bytes].reshape(rung.height, rung.width),
                              nv12[luma_bytes:].reshape((rung.height + 1) // 2, -1))

    return encode


def file_cujpegxl(directory: pathlib.Path, frames: list[pathlib.Path], rung: cp.Rung,
                  distances: tuple[float, ...]) -> CujpegxlFn:
    """Read the .jxl files of `directory`; every requested file must exist."""
    paths = jxl_dir.jxl_paths(
        directory, [(frame.stem, rung.name, d) for frame in frames for d in distances])

    def read(frame: str, rung: cp.Rung, nv12: np.ndarray, distance: float) -> bytes:
        return paths[(frame, rung.name, distance)].read_bytes()

    return read


def bits_per_pixel(coded_bytes: int, width: int, height: int) -> float:
    return 8.0 * coded_bytes / (width * height)


def compression_ratio(coded_bytes: int, width: int, height: int) -> float:
    return (width * height * 3) / coded_bytes


def _ycbcr_to_rgb(ycbcr_centered: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(ycbcr_centered @ cp.RGB_FROM_YCBCR.T), 0, 255).astype(np.uint8)


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
    """Decode nvJPEG output to RGB on the pipeline's BT.709 full-range convention.

    nvJPEG emits a bare JFIF stream, so libjpeg's default RGB decode applies the
    JFIF/BT.601 inverse. But the stored Y'CbCr was produced by corpus_prep's
    BT.709 full-range matrix, so that mismatch imposes a fixed chroma rotation on
    every pixel (a butteraugli floor independent of quality). `draft("YCbCr")`
    makes libjpeg hand back the raw stored samples without color conversion, and
    inverting them with _RGB_FROM_YCBCR keeps nvJPEG on the same convention as
    the reference and the other codecs.
    """
    with Image.open(io.BytesIO(jpeg_bytes)) as handle:
        handle.draft("YCbCr", handle.size)
        if handle.mode != "YCbCr":
            raise RuntimeError(
                f"expected raw YCbCr decode, got mode {handle.mode!r}; the BT.709 "
                "inverse would be applied to the wrong color space"
            )
        ycbcr = np.asarray(handle, dtype=np.float64)
    ycbcr[..., 1:] -= 128.0
    return _ycbcr_to_rgb(ycbcr)


def ensure_shape(rgb: np.ndarray, width: int, height: int, name: str) -> None:
    if rgb.shape[1] != width or rgb.shape[0] != height:
        raise ValueError(
            f"{name}: expected {width}x{height}, got "
            f"{rgb.shape[1]}x{rgb.shape[0]}"
        )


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
    reference: np.ndarray
    encoded: list[Encoded]


def prepare_frame(source: pathlib.Path, rung: cp.Rung) -> tuple[bytes, np.ndarray]:
    """Return the NV12 frame of `source` at `rung` and its RGB reconstruction."""
    rgb = cp.load_rgb(source)
    ensure_shape(rgb, cp.FULL_4K_WIDTH, cp.FULL_4K_HEIGHT, source.name)
    nv12 = cp.rgb_to_nv12(cp.box_downscale(rgb, rung.factor))
    return nv12, cp.nv12_to_rgb(nv12, rung.width, rung.height)


def encode_image(
    source: pathlib.Path,
    rung: cp.Rung,
    nv12: bytes,
    reference: np.ndarray,
    cfg: BenchConfig,
    encode_cujpegxl: CujpegxlFn,
    encode_references: bool,
) -> ImageJob:
    """Encode one frame with cujpegxl and, if `encode_references`, with libjxl and nvJPEG."""
    width = rung.width
    height = rung.height
    nv12_arr = np.frombuffer(nv12, dtype=np.uint8)

    encoded = [
        Encoded("cujpegxl", f"d={d}", encode_cujpegxl(source.stem, rung, nv12_arr, d))
        for d in cfg.distances
    ]
    if encode_references:
        encoded.extend(
            Encoded("libjxl", f"d={d}", pylibjxl.encode(reference, d)) for d in cfg.distances
        )
        encoded.extend(
            Encoded("nvjpeg", f"q={q}", pynvjpeg.encode(nv12_arr, width, height, q, cfg.device))
            for q in cfg.qualities
        )
    return ImageJob(source.name, rung.name, width, height, reference, encoded)


def decode_image(job: ImageJob) -> list[np.ndarray]:
    """Decode every encoding of `job`."""
    return [decode_jpeg(e.data) if e.codec == "nvjpeg" else pylibjxl.decode(e.data)
            for e in job.encoded]


def score_image(job: ImageJob, decoded: list[np.ndarray], device: int) -> list[Row]:
    """Complete the rows of `job` with the GPU metrics of its `decoded` images."""
    scorer = pygpumetrics.Scorer(job.reference, device)
    rows = []
    for e, rgb in zip(job.encoded, decoded, strict=True):
        scores = scorer.score(rgb)
        rows.append(Row(
            image=job.image,
            resolution=job.resolution,
            codec=e.codec,
            param=e.param,
            coded_bytes=len(e.data),
            bpp=bits_per_pixel(len(e.data), job.width, job.height),
            ratio=compression_ratio(len(e.data), job.width, job.height),
            psnr=scores.psnr,
            butteraugli=scores.butteraugli,
            ssimulacra2=scores.ssimulacra2,
        ))
    return rows


def bench_images(
    frames: list[pathlib.Path],
    rung: cp.Rung,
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
        submissions = (pool.submit(prepare_frame, source, rung) for source in frames)
        prepared = collections.deque(itertools.islice(submissions, jobs))
        for source in frames:
            nv12, reference = prepared.popleft().result()
            prepared.extend(itertools.islice(submissions, 1))
            job = encode_image(source, rung, nv12, reference, cfg, encode_cujpegxl,
                               encode_references=cached is None)
            cached_rows = [] if cached is None else [
                *(cached[(rung.name, source.name, "libjxl", f"d={d}")] for d in cfg.distances),
                *(cached[(rung.name, source.name, "nvjpeg", f"q={q}")] for q in cfg.qualities),
            ]
            pending.append((job, pool.submit(decode_image, job), cached_rows))
            if len(pending) > 2 * jobs:
                collect_oldest()
        while pending:
            collect_oldest()
    return rows


def load_cached_rows(
    path: pathlib.Path, rows: list[dict], frames: list[pathlib.Path], cfg: BenchConfig,
    resolution: str
) -> dict[tuple[str, str, str, str], Row]:
    """Index the reference `rows` of the run document at `path`."""
    cache: dict[tuple[str, str, str, str], Row] = {}
    for raw in rows:
        if raw["codec"] == "cujpegxl":
            continue
        if "resolution" not in raw:
            raise ValueError(
                f"{path}: row {raw['image']} {raw['codec']} {raw['param']} has no "
                "resolution field; the cache predates per-resolution rows and "
                "must be regenerated without --cached-input."
            )
        row = Row(**raw)
        cache[(row.resolution, row.image, row.codec, row.param)] = row
    missing = [
        f"{resolution} {frame.name} {codec} {param}"
        for frame in frames
        for codec, param in [
            *(("libjxl", f"d={distance}") for distance in cfg.distances),
            *(("nvjpeg", f"q={quality}") for quality in cfg.qualities),
        ]
        if (resolution, frame.name, codec, param) not in cache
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
        f"{'bpp':>6} {'ratio':>6} {'psnr':>6} {'butter':>7} {'ssim2':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r.image[:22]:<22} {r.codec:<9} {r.param:<8} {r.coded_bytes:>10} "
            f"{r.bpp:>6.2f} {r.ratio:>6.1f} {r.psnr:>6.2f} "
            f"{r.butteraugli:>7.3f} {r.ssimulacra2:>7.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path("data"),
        help="Directory with source PNG frames (default: data).",
    )
    parser.add_argument(
        "--resolution",
        choices=RESOLUTIONS,
        default="2160p",
        help="Corpus rung to benchmark; masters are 4K PNGs downscaled to it.",
    )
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
    rung = cp.rung_by_name(args.resolution)
    frames = cp.data_frames(args.data_dir)
    metadata = run_document.run_metadata("quality_benchmark")
    metadata["gpu"] = run_document.gpu_metadata(cfg.device)
    metadata["threads"] = args.jobs
    metadata["libraries"].update(libjxl=pylibjxl.version(), nvjpeg=pynvjpeg.version())
    metadata["dataset"] = run_document.dataset_metadata(args.data_dir, frames)
    cached = None
    if args.cached_input is not None:
        cached_document = json.loads(args.cached_input.read_text())
        cached = load_cached_rows(args.cached_input, cached_document["rows"], frames, cfg,
                                  rung.name)
        metadata["cached_input"] = {**run_document.file_manifest([args.cached_input])[0],
                                    "metadata": cached_document["metadata"]}
    encode_cujpegxl = (
        file_cujpegxl(args.jxl_dir, frames, rung, cfg.distances)
        if args.jxl_dir is not None
        else device_cujpegxl(cfg.device, rung)
    )

    all_rows = bench_images(frames, rung, cfg, encode_cujpegxl, cached, args.jobs)

    print(_format_table(all_rows))

    run_document.write({"metadata": metadata, "rows": [r.as_dict() for r in all_rows]},
                       args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
