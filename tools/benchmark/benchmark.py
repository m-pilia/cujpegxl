# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark encode time on a set of images.

The images are PNGs (4K masters downscaled to a --rung, or at their own size)
or frames of raw I420 sequences, converted to NV12 frames. The cujpegxl and
nvJPEG paths use the NV12 frames and exclude input upload from their timed
window. Libjxl and gjxl receive RGB reconstructed from those same NV12 frames.
Gjxl uses its public C API, so its timed call includes input conversion,
upload, encoding, and output publication.

The benchmark binary runs once per frame size. The run document
(tools/metadata/run_metadata.h) holds the rows of all its runs, and its
metadata theirs as children.

Profiling for cujpegxl is exposed via --profile: it forwards to encode_bench's
--profile flag (single iteration, NVTX ranges, capture commands) so a
follow-up `nsys profile` or `ncu` capture is clean.

Usage:
  bazelisk run //tools/benchmark:benchmark -- --codec=cujpegxl
  bazelisk run //tools/benchmark:benchmark -- --codec=nvjpeg --iterations=10
  bazelisk run //tools/benchmark:benchmark -- --codec=libjxl --effort=7
  bazelisk run //tools/benchmark:benchmark -- --codec=gjxl --effort=7
  bazelisk run //tools/benchmark:benchmark -- --codec=cujpegxl --profile \\
      && nsys profile ./bazel-bin/tools/benchmark/encode_bench ...
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, fields, replace

import corpus_prep as cp
import dataset_input
import run_document


@dataclass
class BenchStats:
    """Per-encode timing statistics of one benchmark binary invocation."""

    codec: str
    setting: str
    width: int
    height: int
    images: int
    iterations: int
    warmup: int
    n: int
    total_us: float
    mean_us: float
    fps: float
    stddev_us: float
    min_us: float
    p50_us: float
    p99_us: float
    max_us: float

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1.0e6

    @property
    def megapixels_per_s(self) -> float:
        return self.megapixels * self.fps

    def as_dict(self) -> dict:
        data = asdict(self)
        data["megapixels_per_s"] = self.megapixels_per_s
        return data

    @classmethod
    def from_row(cls, row: dict) -> BenchStats:
        """The statistics of a row of encode_bench's or rgb_bench's run document."""
        setting = f"d={row['distance']}" if "distance" in row else f"q={row['quality']}"
        return cls(setting=setting,
                   **{f.name: row[f.name] for f in fields(cls) if f.name != "setting"})


def resolve_encode_bench(codec: str = "cujpegxl") -> pathlib.Path:
    binary = "rgb_bench" if codec in ("libjxl", "gjxl") else "encode_bench"
    candidate = pathlib.Path(__file__).resolve().parent / binary
    if candidate.exists():
        return candidate
    for root in (pathlib.Path.cwd(), pathlib.Path(__file__).resolve().parents[2]):
        candidate = root / "bazel-bin" / "tools" / "benchmark" / binary
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{binary} binary not found; build it with "
        f"`bazelisk build //tools/benchmark:{binary}`"
    )


@dataclass(frozen=True)
class FrameGroup:
    """Files of frames of one size and colour description."""

    width: int
    height: int
    colour: cp.Colour
    files: list[pathlib.Path]


def generate_corpus(sources: list[cp.Source], out_dir: pathlib.Path) -> list[FrameGroup]:
    """Write the NV12 frames of `sources`, grouped by size and colour in their order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[int, int, cp.Colour], list[pathlib.Path]] = {}
    for source in sources:
        frame = source.load()
        path = out_dir / f"{source.stem}_{source.resolution}.nv12"
        path.write_bytes(frame.data)
        groups.setdefault((frame.width, frame.height, frame.colour), []).append(path)
    return [FrameGroup(*key, files) for key, files in groups.items()]


def generate_rgb_corpus(group: FrameGroup) -> FrameGroup:
    rgb_files = []
    for nv12_file in group.files:
        rgb_file = nv12_file.with_suffix(".rgb")
        frame = cp.Nv12Frame(nv12_file.read_bytes(), group.width, group.height, group.colour)
        rgb_file.write_bytes(frame.rgb().tobytes())
        rgb_files.append(rgb_file)
    return replace(group, files=rgb_files)


def build_command(bench: pathlib.Path, group: FrameGroup, *, codec: str, iterations: int,
                  warmup: int, device: int, dataset: str, output: pathlib.Path,
                  distance: float = 1.0, quality: int = 90, effort: int = 7,
                  pipeline_depth: int | None = None, profile: bool = False) -> list[str]:
    if codec in ("libjxl", "gjxl"):
        cmd = [str(bench), f"--dataset={dataset}", f"--output={output}", codec, str(group.width),
               str(group.height), str(iterations), str(warmup), str(distance), str(effort)]
        if codec == "gjxl":
            cmd.append(str(device))
        return [*cmd, *map(str, group.files)]
    cmd = [
        str(bench),
        "--codec", codec,
        "--dims", f"{group.width}x{group.height}",
        "--iterations", str(iterations),
        "--warmup", str(warmup),
        "--device", str(device),
        "--dataset", dataset,
        "--output", str(output),
    ]
    if codec == "cujpegxl":
        cmd += ["--distance", str(distance), "--matrix", group.colour.matrix,
                "--range", group.colour.range, "--siting", group.colour.siting]
    else:
        cmd += ["--quality", str(quality)]
    if pipeline_depth is not None:
        cmd += ["--pipeline-depth", str(pipeline_depth)]
    if profile:
        cmd.append("--profile")
    cmd += [str(p) for p in group.files]
    return cmd


def benchmark_codec(bench: pathlib.Path, group: FrameGroup, *, codec: str, iterations: int,
                    warmup: int, device: int, dataset: str, output: pathlib.Path,
                    distance: float = 1.0, quality: int = 90, effort: int = 7) -> dict:
    """Run one encode_bench invocation and return its run document, written to `output`.

    Each call includes its own warmup iterations (excluded from the timed window
    by encode_bench), so a codec is never measured cold.
    """
    cmd = build_command(bench, group, codec=codec, iterations=iterations, warmup=warmup,
                        device=device, dataset=dataset, output=output, distance=distance,
                        quality=quality, effort=effort)
    print(f"running: {' '.join(cmd)}", file=sys.stderr)
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"encode_bench failed (exit {completed.returncode}):\n{completed.stderr}"
        )
    return json.loads(output.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", required=True,
                        choices=["cujpegxl", "nvjpeg", "libjxl", "gjxl"])
    dataset_input.add_arguments(parser, "--rung")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--distance", type=float, default=1.0, help="cujpegxl only.")
    parser.add_argument("--quality", type=int, default=90, help="nvJPEG only.")
    parser.add_argument("--effort", type=int, default=None,
                        help="libjxl and gjxl only (1..10; default 7).")
    parser.add_argument("--pipeline-depth", type=int, default=None,
                        help="cujpegxl only: frames in flight (default: encode_bench's).")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="cujpegxl only: reduce iterations to 1, emit NVTX ranges, and print "
        "the nsys/ncu capture commands.",
    )
    parser.add_argument(
        "--nv12-dir",
        type=pathlib.Path,
        default=None,
        help="Persist the generated NV12 frames here instead of a temp dir.",
    )
    parser.add_argument(
        "--encode-bench",
        type=pathlib.Path,
        default=None,
        help="Path to the encode_bench binary (auto-detected if omitted).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Run document path (default: benchmark-<UTC time>.json).",
    )
    args = parser.parse_args(argv)

    if args.profile and args.codec != "cujpegxl":
        parser.error("--profile is only supported with --codec=cujpegxl")
    if args.effort is not None and args.codec not in ("libjxl", "gjxl"):
        parser.error("--effort is only supported with --codec=libjxl or --codec=gjxl")
    if args.effort is not None and not 1 <= args.effort <= 10:
        parser.error("--effort must be in [1, 10]")
    if args.pipeline_depth is not None and args.codec != "cujpegxl":
        parser.error("--pipeline-depth is only supported with --codec=cujpegxl")
    if args.pipeline_depth is not None and args.pipeline_depth < 1:
        parser.error("--pipeline-depth must be a positive integer")
    if args.codec == "gjxl" and args.device != 0:
        parser.error("gjxl uses CUDA device 0; set CUDA_VISIBLE_DEVICES to select another GPU")

    bench = args.encode_bench if args.encode_bench is not None else resolve_encode_bench(args.codec)
    if not bench.exists():
        parser.error(f"encode_bench binary not found at {bench}")

    dataset = dataset_input.from_args(parser, args)
    metadata = run_document.run_metadata("benchmark")
    metadata["dataset"] = dataset.metadata

    with tempfile.TemporaryDirectory() as tmp:
        groups = generate_corpus(
            dataset.sources, args.nv12_dir if args.nv12_dir is not None else pathlib.Path(tmp))
        if args.codec in ("libjxl", "gjxl"):
            groups = [generate_rgb_corpus(group) for group in groups]
        documents = []
        for index, group in enumerate(groups):
            bench_output = pathlib.Path(tmp) / f"bench_{index}.json"
            cmd = build_command(bench, group, codec=args.codec, iterations=args.iterations,
                                warmup=args.warmup, device=args.device,
                                dataset=metadata["dataset"]["name"], output=bench_output,
                                distance=args.distance, quality=args.quality,
                                effort=args.effort or 7, pipeline_depth=args.pipeline_depth,
                                profile=args.profile)
            print(f"running: {' '.join(cmd)}", file=sys.stderr)
            completed = subprocess.run(cmd, check=False)
            if completed.returncode != 0:
                return completed.returncode
            documents.append(json.loads(bench_output.read_text()))
    metadata["children"] = [document["metadata"] for document in documents]
    run_document.write({"metadata": metadata,
                        "rows": [row for document in documents for row in document["rows"]]},
                       args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
