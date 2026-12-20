# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Compare cujpegxl vs nvJPEG encode runtime at comparable quality operating points.

Current quality settings:

  nvJPEG q=90 (bpp 2.26, ssimulacra2 79.5)  ~  cujpegxl d=1.0 (bpp 2.05, ssim2 82.3)
  nvJPEG q=80 (bpp 1.68, ssimulacra2 74.5)  ~  cujpegxl d=1.5 (bpp 1.67, ssim2 76.5)
"""

from __future__ import annotations

import argparse
import pathlib
import tempfile

import benchmark as bm
import corpus_prep as cp
import run_document

# (nvJPEG quality, comparable cujpegxl distance); see the module docstring.
DEFAULT_PAIRS: tuple[tuple[int, float], ...] = ((90, 1.0), (80, 1.5))


def run_comparison(pairs: tuple[tuple[int, float], ...], *, sources: list[cp.PngSource],
                   dataset: str, iterations: int, warmup: int,
                   device: int) -> list[tuple[dict, dict]]:
    """Return the nvJPEG and cujpegxl run documents of each pair."""
    bench = bm.resolve_encode_bench()

    results: list[tuple[dict, dict]] = []
    with tempfile.TemporaryDirectory() as tmp:
        # The rung masters are all downscaled to one size.
        [group] = bm.generate_corpus(sources, pathlib.Path(tmp))
        for quality, distance in pairs:
            nvjpeg = bm.benchmark_codec(bench, group, codec="nvjpeg",
                                        iterations=iterations, warmup=warmup, device=device,
                                        dataset=dataset, output=pathlib.Path(tmp) / "nvjpeg.json",
                                        quality=quality)
            cujpegxl = bm.benchmark_codec(bench, group, codec="cujpegxl",
                                          iterations=iterations, warmup=warmup, device=device,
                                          dataset=dataset,
                                          output=pathlib.Path(tmp) / "cujpegxl.json",
                                          distance=distance)
            results.append((nvjpeg, cujpegxl))
    return results


def _format_table(results: list[tuple[bm.BenchStats, bm.BenchStats]]) -> str:
    header = (
        f"{'codec':9} {'setting':8} {'mean_us':>9} {'p50_us':>9} {'p99_us':>9} "
        f"{'fps':>7} {'MP/s':>8}"
    )
    lines = [header, "-" * len(header)]
    for nvjpeg, cujpegxl in results:
        for stats in (nvjpeg, cujpegxl):
            lines.append(
                f"{stats.codec:9} {stats.setting:8} {stats.mean_us:9.0f} {stats.p50_us:9.0f} "
                f"{stats.p99_us:9.0f} {stats.fps:7.1f} {stats.megapixels_per_s:8.1f}"
            )
        speedup = nvjpeg.mean_us / cujpegxl.mean_us if cujpegxl.mean_us > 0 else float("nan")
        faster = "cujpegxl" if speedup >= 1.0 else "nvJPEG"
        factor = speedup if speedup >= 1.0 else 1.0 / speedup
        lines.append(
            f"  -> {nvjpeg.setting} vs {cujpegxl.setting}: {faster} faster by {factor:.2f}x"
        )
        lines.append("")
    return "\n".join(lines).rstrip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--rung",
        default="2160p",
        choices=[r.name for r in cp.LADDER],
        help="Ladder rung to benchmark (2160p = 3840x2160). Default: 2160p.",
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3,
                        help="Warmup iterations per codec, excluded from timing.")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path("data"),
        help="Directory with source PNG frames (default: data).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Run document path (default: comparison-<UTC time>.json).",
    )
    args = parser.parse_args(argv)

    sources = cp.png_sources(args.data_dir, args.rung)
    metadata = run_document.run_metadata("comparison")
    metadata["dataset"] = run_document.dataset_metadata(
        args.data_dir, [source.path for source in sources])
    documents = run_comparison(DEFAULT_PAIRS, sources=sources,
                               dataset=metadata["dataset"]["name"], iterations=args.iterations,
                               warmup=args.warmup, device=args.device)
    results = [(bm.BenchStats.from_row(nvjpeg["rows"][0]),
                bm.BenchStats.from_row(cujpegxl["rows"][0])) for nvjpeg, cujpegxl in documents]

    print(_format_table(results))

    metadata["children"] = [document["metadata"] for pair in documents for document in pair]
    rows = [
        {"nvjpeg": nvjpeg.as_dict(), "cujpegxl": cujpegxl.as_dict(),
         "speedup_cujpegxl_over_nvjpeg": nvjpeg.mean_us / cujpegxl.mean_us}
        for nvjpeg, cujpegxl in results
    ]
    run_document.write({"metadata": metadata, "rows": rows}, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
