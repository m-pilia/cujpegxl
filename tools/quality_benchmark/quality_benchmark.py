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

With --encoded nothing is encoded here: the files listed in the given run
documents, by the benchmark programs or by --save-dir, are decoded and scored,
whatever their codec, effort and encoding machine. Each document lies in the
directory of its files. Every file is checked against its SHA-256, and its input
against the frame of the dataset it was encoded from. Files encoded from the
original RGB of an image are scored against that RGB. A file that holds a video
stream gives one row per frame, each with the size and rate of the whole file.
Files of the same frames given together share the work on their reference.

With --save-dir every bitstream encoded here is saved, with the run document
that --encoded reads.

Encoding, decoding on the GPU, the conversion to RGB and the metrics run in the
main process; loading the frames and decoding on the CPU run in --jobs worker
processes.

The rows go to a run document (tools/metadata/run_metadata.h). With
--cached-input, its metadata also holds the cached document's metadata, the
provenance of the reused rows.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import functools
import itertools
import json
import multiprocessing
import os
import pathlib
import platform
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

import corpus_prep as cp
import cujpegxl
import dataset_input
import encoded_files
import pygpumetrics
import pylibjpeg
import pylibjxl
import pynvdec
import pynvjpeg
import pynvjpeg2000
import run_document

DEFAULT_DISTANCES: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
DEFAULT_QUALITIES: tuple[int, ...] = (70, 80, 90, 95)
LIBJXL_EFFORT = 7

# What an encoding is scored against: the RGB reconstructed from the 4:2:0
# signal, or the RGB of the image before its conversion to 4:2:0.
REFERENCE_420 = "rgb"
REFERENCE_ORIGINAL = "original-rgb"

# Bounds the decoders and decoded images held at once.
MAX_FILES_PER_JOB = 16


@dataclass
class Row:
    dataset: str | None
    image: str
    resolution: str
    reference: str
    # Host name of the machine that encoded the image.
    platform: str
    codec: str
    param: str
    # None for codecs without efforts.
    effort: int | None
    # None if the bitstream was not saved.
    file: str | None
    sha256: str
    # Of the whole file, as are bpp and ratio, if it holds several frames.
    coded_bytes: int
    bpp: float
    ratio: float
    psnr: float
    psnr_y: float
    # None for images too small for MS-SSIM.
    ms_ssim: float | None
    butteraugli: float
    ssimulacra2: float
    # The number of frames that the file holds.
    frames: int = 1
    # None for other codecs than NVENC.
    preset: int | None = None
    mode: str | None = None
    spatial_aq: bool | None = None


@dataclass
class BenchConfig:
    distances: tuple[float, ...] = DEFAULT_DISTANCES
    qualities: tuple[int, ...] = DEFAULT_QUALITIES
    device: int = 0
    dataset: str | None = None

    def cached_settings(self) -> list[tuple[str, dict]]:
        """Codec and settings of the encodings that --cached-input replaces."""
        return [*(("libjxl", {"distance": d, "effort": LIBJXL_EFFORT}) for d in self.distances),
                *(("nvjpeg", {"quality": q}) for q in self.qualities)]


CujpegxlFn = Callable[[cp.Nv12Frame, float], bytes]


def device_cujpegxl(device: int) -> CujpegxlFn:
    encoder: cujpegxl.Encoder | None = None

    def encode(frame: cp.Nv12Frame, distance: float) -> bytes:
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


def bits_per_pixel(coded_bytes: int, pixels: int) -> float:
    return 8.0 * coded_bytes / pixels


def compression_ratio(coded_bytes: int, pixels: int) -> float:
    return pixels * 3 / coded_bytes


# Luma, Cb and Cr of decoded 4:2:0 samples.
Planes = tuple[np.ndarray, np.ndarray, np.ndarray]
# The output of a decoder: 4:2:0 samples or RGB.
Decoded = Planes | np.ndarray


def planes_to_rgb(planes: Planes, colour: cp.Colour, device: int) -> np.ndarray:
    """Convert 4:2:0 samples of `colour` to RGB, as corpus_prep.nv12_to_rgb does.

    The reference and the decoded samples are both converted here, whatever colour
    description the bitstream gives: the codecs store the samples of their input.
    """
    matrix, offset = cp.rgb_conversion(colour)
    return pygpumetrics.ycbcr420_to_rgb(*planes, matrix, offset,
                                        cp.chroma_coordinates(colour.siting), device)


def frame_rgb(frame: cp.Nv12Frame, device: int) -> np.ndarray:
    nv12 = np.frombuffer(frame.data, dtype=np.uint8)
    return planes_to_rgb(cp.nv12_planes(nv12, frame.width, frame.height), frame.colour, device)


CPU_DECODERS: dict[str, Callable[[bytes], Decoded]] = {
    "cujpegxl": pylibjxl.decode,
    "gjxl": pylibjxl.decode,
    "libjxl": pylibjxl.decode,
    "nvjpeg": pylibjpeg.decode_420,
}
# These take the CUDA device and give the frames of the file.
GPU_DECODERS: dict[str, Callable[[bytes, int], Iterator[Planes]]] = {
    "nvenc-av1": lambda data, device: pynvdec.Decoder("av1", data, device),
    "nvenc-hevc": lambda data, device: pynvdec.Decoder("hevc", data, device),
    "nvjpeg2000": lambda data, device: iter([pynvjpeg2000.decode_420(data, device)]),
}


def param_name(settings: dict) -> str:
    [name] = [f"{symbol}={settings[key]}"
              for symbol, key in (("d", "distance"), ("q", "quality"), ("qp", "qp"))
              if key in settings]
    return name


@dataclass
class Encoded:
    codec: str
    settings: dict
    platform: str
    coded_bytes: int
    sha256: str
    file: str | None = None
    frames: int = 1


@dataclass
class ImageJob:
    source: cp.Source
    colour: cp.Colour
    reference_format: str
    reference: np.ndarray
    encoded: list[Encoded]


def encode_image(
    source: cp.Source,
    frame: cp.Nv12Frame,
    cfg: BenchConfig,
    encode_cujpegxl: CujpegxlFn,
    encode_references: bool,
) -> tuple[ImageJob, list[bytes]]:
    """Encode one frame with cujpegxl and, if `encode_references`, with libjxl and nvJPEG.

    The bitstreams are returned in the order of the job's encodings.
    """
    nv12 = np.frombuffer(frame.data, dtype=np.uint8)
    reference = frame_rgb(frame, cfg.device)
    bitstreams = [("cujpegxl", {"distance": d}, encode_cujpegxl(frame, d))
                  for d in cfg.distances]
    for codec, settings in cfg.cached_settings() if encode_references else []:
        if codec == "libjxl":
            data = pylibjxl.encode(reference, settings["distance"], settings["effort"])
        else:
            data = pynvjpeg.encode(nv12, frame.width, frame.height, settings["quality"],
                                   cfg.device)
        bitstreams.append((codec, settings, data))
    encoded = [Encoded(codec, settings, platform.node(), len(data),
                       encoded_files.sha256(data))
               for codec, settings, data in bitstreams]
    return (ImageJob(source, frame.colour, REFERENCE_420, reference, encoded),
            [data for _, _, data in bitstreams])


def save_encoded(job: ImageJob, bitstreams: list[bytes], frame: cp.Nv12Frame,
                 writer: encoded_files.EncodedFileWriter) -> None:
    """Save the bitstreams of `job` and record their file names in it."""
    nv12 = writer.add_input(job.source, frame, "nv12", frame.data)
    rgb = writer.add_input(job.source, frame, "rgb", job.reference.tobytes())
    for e, data in zip(job.encoded, bitstreams, strict=True):
        e.file = writer.save(rgb if e.codec == "libjxl" else nv12, e.codec, e.settings,
                             ".jpg" if e.codec == "nvjpeg" else ".jxl", data)


def decode_on_cpu(codecs: list[str], bitstreams: list[bytes]) -> list[Decoded]:
    return [CPU_DECODERS[codec](data) for codec, data in zip(codecs, bitstreams, strict=True)]


def score_image(job: ImageJob, decoded: list[Decoded], cfg: BenchConfig) -> list[Row]:
    """The rows of `job`, with the GPU metrics of its `decoded` images."""
    height, width, _ = job.reference.shape
    images = [image if isinstance(image, np.ndarray)
              else planes_to_rgb(image, job.colour, cfg.device) for image in decoded]
    rows = []
    for e, scores in zip(job.encoded, pygpumetrics.score(job.reference, images, cfg.device),
                         strict=True):
        pixels = width * height * e.frames
        rows.append(Row(
            dataset=cfg.dataset,
            image=job.source.name,
            resolution=job.source.resolution,
            reference=job.reference_format,
            platform=e.platform,
            codec=e.codec,
            param=param_name(e.settings),
            effort=e.settings.get("effort"),
            file=e.file,
            sha256=e.sha256,
            coded_bytes=e.coded_bytes,
            bpp=bits_per_pixel(e.coded_bytes, pixels),
            ratio=compression_ratio(e.coded_bytes, pixels),
            psnr=scores.psnr,
            psnr_y=scores.psnr_y,
            ms_ssim=scores.ms_ssim,
            butteraugli=scores.butteraugli,
            ssimulacra2=scores.ssimulacra2,
            frames=e.frames,
            preset=e.settings.get("preset"),
            mode=e.settings.get("mode"),
            spatial_aq=e.settings.get("spatial_aq"),
        ))
    return rows


# Resolution, image, codec, param and effort.
CacheKey = tuple[str, str, str, str, int | None]


def cache_keys(source: cp.Source, cfg: BenchConfig) -> list[CacheKey]:
    return [(source.resolution, source.name, codec, param_name(settings), settings.get("effort"))
            for codec, settings in cfg.cached_settings()]


def worker_pool(jobs: int) -> concurrent.futures.ProcessPoolExecutor:
    # Spawned rather than forked, since a forked child cannot use the parent's
    # CUDA state.
    return concurrent.futures.ProcessPoolExecutor(
        jobs, mp_context=multiprocessing.get_context("spawn"))


def results_ahead(submissions: Iterator[concurrent.futures.Future], ahead: int) -> Iterator:
    """The results of `submissions` in order, with at most `ahead` of them submitted early."""
    pending = collections.deque(itertools.islice(submissions, ahead))
    while pending:
        result = pending.popleft().result()
        pending.extend(itertools.islice(submissions, 1))
        yield result


def bench_images(
    sources: list[cp.Source],
    cfg: BenchConfig,
    encode_cujpegxl: CujpegxlFn,
    cached: dict[CacheKey, Row] | None,
    writer: encoded_files.EncodedFileWriter | None,
    jobs: int,
) -> list[Row]:
    """Encode and run the GPU metrics here; load and decode in workers.

    The GPU codecs and metrics share this process's single CUDA context. Frames
    are loaded at most `jobs` ahead and at most 2 * `jobs` images are decoding,
    to bound the memory held by queued frames, references and decoded images.
    Rows are returned in frame order, as with a serial run.
    """
    rows: list[Row] = []
    pending: collections.deque[tuple[ImageJob, concurrent.futures.Future, list[Row]]] = (
        collections.deque())

    def collect_oldest() -> None:
        job, future, cached_rows = pending.popleft()
        rows.extend(score_image(job, future.result(), cfg))
        rows.extend(cached_rows)

    with worker_pool(jobs) as pool:
        frames = results_ahead((pool.submit(source.load) for source in sources), jobs)
        for source, frame in zip(sources, frames, strict=True):
            job, bitstreams = encode_image(source, frame, cfg, encode_cujpegxl,
                                           encode_references=cached is None)
            if writer is not None:
                save_encoded(job, bitstreams, frame, writer)
            cached_rows = [] if cached is None else [cached[key]
                                                     for key in cache_keys(source, cfg)]
            decoding = pool.submit(decode_on_cpu, [e.codec for e in job.encoded], bitstreams)
            pending.append((job, decoding, cached_rows))
            if len(pending) > 2 * jobs:
                collect_oldest()
        while pending:
            collect_oldest()
    return rows


@dataclass(frozen=True)
class FileJob:
    """Files that each hold the frames of `sources`, in their order."""

    sources: list[cp.Source]
    reference_format: str
    files: list[encoded_files.EncodedFile]


def file_jobs(sources: list[cp.Source],
              files: list[encoded_files.EncodedFile]) -> list[FileJob]:
    """Group `files` by the frames and reference they are scored against.

    ValueError unless every file was encoded from a frame of `sources`, by a
    codec with a decoder, and every source has files.
    """
    frames = {cp.frame_file_name(source, frame_format):
              (index, REFERENCE_ORIGINAL if frame_format == "original-rgb" else REFERENCE_420)
              for index, source in enumerate(sources) for frame_format in cp.FRAME_SUFFIXES}
    groups: dict[tuple[tuple[int, ...], str], list[encoded_files.EncodedFile]] = (
        collections.defaultdict(list))
    encoded_sources = set()
    for file in files:
        if file.codec not in CPU_DECODERS | GPU_DECODERS:
            raise ValueError(f"{file.path}: no decoder for {file.codec}")
        for name in file.frames:
            if name not in frames:
                raise ValueError(f"{file.path}: its input {name} is not in the dataset")
        indices, reference_formats = zip(*(frames[name] for name in file.frames), strict=True)
        [reference_format] = set(reference_formats)
        encoded_sources.update(indices)
        groups[indices, reference_format].append(file)
    missing = [cp.frame_stem(source) for index, source in enumerate(sources)
               if index not in encoded_sources]
    if missing:
        raise ValueError(f"no encoded files of: {', '.join(missing)}")
    return [FileJob([sources[index] for index in indices], reference_format, list(batch))
            for (indices, reference_format), group in sorted(groups.items())
            for batch in itertools.batched(group, MAX_FILES_PER_JOB)]


@dataclass
class LoadedFrame:
    frame: cp.Nv12Frame
    # None unless it is the reference.
    original_rgb: np.ndarray | None
    # The images of the files decoded on the CPU.
    decoded: dict[pathlib.Path, Decoded]


def load_frame(source: cp.Source, reference_format: str,
               cpu_files: list[encoded_files.EncodedFile]) -> LoadedFrame:
    return LoadedFrame(
        source.load(),
        source.original_rgb() if reference_format == REFERENCE_ORIGINAL else None,
        {file.path: CPU_DECODERS[file.codec](file.read()) for file in cpu_files})


def check_inputs(source: cp.Source, files: list[encoded_files.EncodedFile],
                 inputs: dict[str, bytes | np.ndarray]) -> None:
    """ValueError unless `files` were encoded from `inputs`, the frame of `source` by format."""
    names = {cp.frame_file_name(source, frame_format): frame_format for frame_format in inputs}
    sha256 = functools.cache(lambda name: encoded_files.sha256(inputs[names[name]]))
    for file in files:
        [name] = names.keys() & file.frames.keys()
        file.check_input(name, sha256(name))


def decode_files(job: FileJob, loaded_frames: Iterator[LoadedFrame], device: int,
                 ) -> Iterator[tuple[ImageJob, list[Decoded]]]:
    """The images of the files of `job`, by frame, once their inputs are checked."""
    gpu_files = [file for file in job.files if file.codec in GPU_DECODERS]
    gpu_frames = [GPU_DECODERS[file.codec](file.read(), device) for file in gpu_files]
    encoded = [Encoded(file.codec, file.settings, file.platform, file.coded_bytes, file.sha256,
                       file.path.name, len(file.frames)) for file in job.files]
    for source, loaded, *gpu_decoded in zip(job.sources, loaded_frames, *gpu_frames, strict=True):
        frame = loaded.frame
        reference = (frame_rgb(frame, device) if loaded.original_rgb is None
                     else loaded.original_rgb)
        check_inputs(source, job.files, {"nv12": frame.data, job.reference_format: reference})
        decoded = loaded.decoded | {file.path: planes for file, planes
                                    in zip(gpu_files, gpu_decoded, strict=True)}
        yield (ImageJob(source, frame.colour, job.reference_format, reference, encoded),
               [decoded[file.path] for file in job.files])


def score_files(jobs_of_files: list[FileJob], cfg: BenchConfig, jobs: int) -> list[Row]:
    """Load the frames and decode on the CPU in workers, at most `jobs` frames at once.

    The rest runs here, on the GPU.
    """
    with worker_pool(jobs) as pool:
        loaded_frames = results_ahead(
            (pool.submit(load_frame, source, job.reference_format,
                         [file for file in job.files if file.codec in CPU_DECODERS])
             for job in jobs_of_files for source in job.sources), jobs)
        return [row for job in jobs_of_files
                for image, decoded in decode_files(
                    job, itertools.islice(loaded_frames, len(job.sources)), cfg.device)
                for row in score_image(image, decoded, cfg)]


def load_cached_rows(
    path: pathlib.Path, rows: list[dict], sources: list[cp.Source], cfg: BenchConfig
) -> dict[CacheKey, Row]:
    """Index the reference `rows` of the run document at `path`."""
    cache: dict[CacheKey, Row] = {}
    for raw in rows:
        if raw["codec"] == "cujpegxl":
            continue
        absent = [f.name for f in dataclasses.fields(Row)
                  if f.name not in raw and f.default is dataclasses.MISSING]
        if absent:
            raise ValueError(
                f"{path}: row {raw['image']} {raw['codec']} {raw['param']} has no "
                f"{', '.join(absent)}; the cache must be regenerated without --cached-input."
            )
        row = Row(**raw)
        if row.reference == REFERENCE_420:
            cache[(row.resolution, row.image, row.codec, row.param, row.effort)] = row
    missing = [
        " ".join(str(part) for part in key if part is not None)
        for source in sources for key in cache_keys(source, cfg) if key not in cache
    ]
    if missing:
        raise ValueError(
            f"{path} has no reference rows for: {', '.join(missing)}. "
            "Regenerate the cache without --cached-input."
        )
    return cache


def _format_table(rows: list[Row]) -> str:
    header = (
        f"{'image':<22} {'codec':<10} {'effort':>6} {'param':<8} {'bytes':>10} "
        f"{'bpp':>6} {'ratio':>6} {'psnr':>6} {'psnr_y':>6} {'ms_ssim':>8} "
        f"{'butter':>7} {'ssim2':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        effort = "-" if r.effort is None else r.effort
        ms_ssim = "-" if r.ms_ssim is None else f"{r.ms_ssim:.6f}"
        lines.append(
            f"{r.image[:22]:<22} {r.codec:<10} {effort:>6} {r.param:<8} {r.coded_bytes:>10} "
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
        default=None,
        help="Butteraugli distances for cujpegxl and libjxl "
        f"(default: {' '.join(map(str, DEFAULT_DISTANCES))}).",
    )
    parser.add_argument(
        "--qualities",
        type=int,
        nargs="+",
        default=None,
        help=f"JPEG qualities for nvJPEG (default: {' '.join(map(str, DEFAULT_QUALITIES))}).",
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
        "--save-dir",
        type=pathlib.Path,
        default=None,
        help="Save the bitstreams encoded by this run in this directory, with the run "
        f"document {encoded_files.DOCUMENT_NAME} that --encoded reads.",
    )
    parser.add_argument(
        "--encoded",
        type=pathlib.Path,
        nargs="+",
        default=None,
        metavar="RUN_DOCUMENT",
        help="Score the files listed in these run documents, each in the directory of "
        "its files, instead of encoding.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count(),
        help="Worker processes that load frames and decode (default: CPU count).",
    )
    args = parser.parse_args(argv)

    if args.encoded is not None:
        encoding_args = {"--distances": args.distances, "--qualities": args.qualities,
                         "--cached-input": args.cached_input, "--save-dir": args.save_dir}
        given = [flag for flag, value in encoding_args.items() if value is not None]
        if given:
            parser.error(f"--encoded excludes {', '.join(given)}")

    dataset = dataset_input.from_args(parser, args)
    cfg = BenchConfig(
        distances=tuple(args.distances or DEFAULT_DISTANCES),
        qualities=tuple(args.qualities or DEFAULT_QUALITIES),
        device=args.device,
        dataset=dataset.metadata["name"],
    )
    metadata = run_document.run_metadata("quality_benchmark")
    metadata["gpu"] = run_document.gpu_metadata(cfg.device)
    metadata["threads"] = args.jobs
    metadata["libraries"].update(libjpeg_turbo=pylibjpeg.version(), libjxl=pylibjxl.version(),
                                 nvjpeg=pynvjpeg.version(), nvjpeg2000=pynvjpeg2000.version())
    metadata["dataset"] = dataset.metadata

    if args.encoded is not None:
        documents = [encoded_files.read_document(path) for path in args.encoded]
        metadata["encoded"] = [
            {**manifest, "metadata": encoded_metadata}
            for manifest, (encoded_metadata, _) in zip(run_document.file_manifest(args.encoded),
                                                       documents, strict=True)]
        files = [file for _, document_files in documents for file in document_files]
        all_rows = score_files(file_jobs(dataset.sources, files), cfg, args.jobs)
    else:
        cached = None
        if args.cached_input is not None:
            cached_document = json.loads(args.cached_input.read_text())
            cached = load_cached_rows(args.cached_input, cached_document["rows"],
                                      dataset.sources, cfg)
            metadata["cached_input"] = {**run_document.file_manifest([args.cached_input])[0],
                                        "metadata": cached_document["metadata"]}
        writer = (None if args.save_dir is None
                  else encoded_files.EncodedFileWriter(args.save_dir))
        all_rows = bench_images(dataset.sources, cfg, device_cujpegxl(cfg.device), cached,
                                writer, args.jobs)
        if writer is not None:
            writer.write_document(metadata)

    print(_format_table(all_rows))

    run_document.write({"metadata": metadata, "rows": [dataclasses.asdict(r) for r in all_rows]},
                       args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
