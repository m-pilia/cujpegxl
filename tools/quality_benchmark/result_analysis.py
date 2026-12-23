# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Compare codecs on the results of quality benchmark runs.

Reads the run documents written by //tools/quality_benchmark:quality_benchmark.
Every curve (a codec with its effort, preset, mode and encoding machine) is
compared with the --anchor curve, cujpegxl by default, on the same images and
reference. For every metric, reports:
  * the BD-rate, over the whole quality range and above and below the quality
    of the anchor at --split; positive means that the codec needs more bits
    than the anchor
  * quality delta at fixed bpp, anchored at every operating point of the anchor
  * bpp delta at fixed quality, anchored at every operating point of the anchor
In both deltas, positive means that the anchor is better.

Saves, per metric, one bpp-vs-quality plot with the mean curve of each codec
across images and one scatter plot with all per-image samples. The BD-rates,
with the values of every image, go to a run document
(tools/metadata/run_metadata.h).

The p-values are corrected for all the tests of the run, so the inputs of one run
should be those of one experiment. Frames of a raw video sequence count as one
image.
"""

import argparse
import bisect
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

import bd_rate  # noqa: E402
import rd_curves  # noqa: E402
import run_document  # noqa: E402
from rd_curves import METRICS  # noqa: E402

MARKERS = "os^vDP*X"


def merge_sorted_pairs(pairs):
    xs, ys, counts = [], [], []
    for x, y in sorted(pairs):
        if xs and x == xs[-1]:
            counts[-1] += 1
            ys[-1] += (y - ys[-1]) / counts[-1]
        else:
            xs.append(x)
            ys.append(y)
            counts.append(1)
    return xs, ys


def interp(xs, ys, x):
    if len(xs) < 2 or x < xs[0] or x > xs[-1]:
        return None
    i = bisect.bisect_left(xs, x)
    if xs[i] == x:
        return ys[i]
    x0, y0, x1, y1 = xs[i - 1], ys[i - 1], xs[i], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def fmt(value, decimals, signed=False):
    if value is None:
        return "-"
    return f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"


def print_table(header, rows):
    all_rows = [header] + rows
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(header))]
    for row in all_rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))


def summarize(values):
    return {
        "n": len(values),
        "wins": sum(v > 0 for v in values),
        "mean": fmean(values) if values else None,
        "median": median(values) if values else None,
        "std": stdev(values) if len(values) >= 2 else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def win_rate(stats):
    if not stats["n"]:
        return "-"
    return f"{100 * stats['wins'] / stats['n']:.0f}%"


def with_metric(records, metric):
    return [r for r in records if r.metrics[metric] is not None]


def compare_codec_pair(anchor_by_image, other_by_image, metric):
    """Per point of the anchor, interpolate the other codec on this image.

    Returns (quality_at_bpp, bpp_at_quality) lists of
    (anchor record, delta or None) tuples.
    """
    quality_at_bpp = []
    bpp_at_quality = []
    for image in sorted(anchor_by_image):
        anchor_records = with_metric(anchor_by_image[image], metric)
        other_records = with_metric(other_by_image[image], metric)
        # Orienting the metric before interpolation keeps a single monotone
        # quality axis for both "higher is better" and "lower is better"
        # metrics, so bpp-at-quality lookups always search increasing quality.
        bpps, qualities = merge_sorted_pairs(
            (r.bpp, METRICS[metric].orient(r.metrics[metric])) for r in other_records
        )
        qualities_sorted, bpps_sorted = merge_sorted_pairs(
            (METRICS[metric].orient(r.metrics[metric]), r.bpp) for r in other_records
        )
        for anchor in anchor_records:
            other_quality = interp(bpps, qualities, anchor.bpp)
            if other_quality is None:
                quality_at_bpp.append((anchor, None))
            else:
                quality_at_bpp.append(
                    (anchor, METRICS[metric].orient(anchor.metrics[metric]) - other_quality)
                )
            other_bpp = interp(
                qualities_sorted, bpps_sorted, METRICS[metric].orient(anchor.metrics[metric])
            )
            if other_bpp is None:
                bpp_at_quality.append((anchor, None))
            else:
                bpp_at_quality.append((anchor, other_bpp - anchor.bpp))
    return quality_at_bpp, bpp_at_quality


def print_comparison(anchor_by_image, other_by_image, anchor_label, metric):
    quality_at_bpp, bpp_at_quality = compare_codec_pair(
        anchor_by_image, other_by_image, metric
    )
    decimals = METRICS[metric].decimals
    anchor_params = [
        param
        for _, param in sorted({(a.param_value, a.param) for a, _ in quality_at_bpp})
    ]
    param_or_all = anchor_params + [None]

    def rows_for(comparisons):
        rows = []
        for param in param_or_all:
            selected = [
                (anchor, delta)
                for anchor, delta in comparisons
                if param is None or anchor.param == param
            ]
            # Anchor bpp is averaged over all anchors of the param, including
            # skipped ones, so the column keeps meaning when entries drop out.
            bpp_mean = (
                fmean(anchor.bpp for anchor, _ in selected) if selected else None
            )
            deltas = [delta for _, delta in selected if delta is not None]
            stats = summarize(deltas)
            rows.append((param or "all", bpp_mean, selected, stats))
        return rows

    quality_rows = []
    for label, bpp_mean, selected, stats in rows_for(quality_at_bpp):
        quality_rows.append(
            [
                label,
                fmt(bpp_mean, 3),
                str(stats["n"]),
                str(len(selected) - stats["n"]),
                win_rate(stats),
                fmt(stats["mean"], decimals, signed=True),
                fmt(stats["median"], decimals, signed=True),
                fmt(stats["std"], decimals),
                fmt(stats["min"], decimals, signed=True),
                fmt(stats["max"], decimals, signed=True),
            ]
        )

    bpp_rows = []
    for label, bpp_mean, selected, stats in rows_for(bpp_at_quality):
        evaluated = [(anchor, delta) for anchor, delta in selected if delta is not None]
        pct = (
            fmean(delta / anchor.bpp * 100 for anchor, delta in evaluated)
            if evaluated
            else None
        )
        bpp_rows.append(
            [
                label,
                fmt(bpp_mean, 3),
                str(stats["n"]),
                str(len(selected) - stats["n"]),
                win_rate(stats),
                fmt(stats["mean"], 4, signed=True),
                fmt(stats["median"], 4, signed=True),
                fmt(stats["std"], 4),
                fmt(pct, 1, signed=True),
            ]
        )

    print(f"\n--- {metric} ---\n")
    print(f"quality at fixed bpp (positive delta = {anchor_label} better)")
    print_table(
        ["anchor", "bpp", "n", "skip", "win%", "mean", "median", "std", "min", "max"],
        quality_rows,
    )
    print(f"\nbpp at fixed quality (positive delta = {anchor_label} uses fewer bits)")
    print_table(
        ["anchor", "bpp", "n", "skip", "win%", "mean", "median", "std", "pct%"],
        bpp_rows,
    )


def print_bd_rates(rates):
    print("\nBD-rate (positive = needs more bits than the anchor at equal quality)")
    print("removed: points not better than one of lower rate, of the codec/anchor")
    print("cover: mean/smallest fraction of the anchor's quality range that is compared")
    rows = []
    for rate in rates:
        summary = rate.summary
        has_value = summary.n > 0
        rows.append(
            [
                rate.metric,
                rate.window,
                str(summary.n),
                str(summary.missing),
                fmt(summary.mean, 2, signed=True),
                f"{fmt(summary.ci_low, 2, signed=True)}..{fmt(summary.ci_high, 2, signed=True)}",
                fmt(summary.median, 2, signed=True),
                fmt(summary.min, 2, signed=True),
                fmt(summary.max, 2, signed=True),
                fmt(summary.std_log_ratio, 4),
                f"{rate.removed_points}/{rate.anchor_removed_points}",
                f"{summary.mean_coverage:.0%}/{summary.min_coverage:.0%}" if has_value else "-",
                "-" if rate.p_value is None else f"{rate.p_value:.2g}",
                "-" if rate.adjusted_p_value is None else f"{rate.adjusted_p_value:.2g}",
            ]
        )
    print_table(
        ["metric", "range", "n", "none", "mean%", f"{bd_rate.CONFIDENCE:.0%} CI", "median%",
         "min%", "max%", "std(ln)", "removed", "cover", "p", "p(Holm)"],
        rows,
    )


def group_by_param(records):
    by_param = defaultdict(list)
    for record in records:
        by_param[record.param].append(record)
    return sorted(by_param.values(), key=lambda params: params[0].param_value)


def curve_styles(curves):
    colors = plt.get_cmap("tab10").colors
    return {
        label: {"color": color, "marker": marker}
        for label, color, marker in zip(
            curves, itertools.cycle(colors), itertools.cycle(MARKERS)
        )
    }


def plot_metric_mean(curves, metric, num_images, output_dir, suffix):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    for label, style in curve_styles(curves).items():
        params = group_by_param(with_metric(curves[label], metric))
        bpps = [fmean(r.bpp for r in records) for records in params]
        qualities = [fmean(r.metrics[metric] for r in records) for records in params]
        stds = [
            stdev(r.metrics[metric] for r in records) if len(records) >= 2 else 0.0
            for records in params
        ]
        ax.errorbar(bpps, qualities, yerr=stds, label=label, capsize=3, **style)
    finish_metric_plot(fig, ax, metric, f"Mean over {num_images} images", output_dir, suffix)


def plot_metric_samples(curves, metric, num_images, output_dir, suffix):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    for label, style in curve_styles(curves).items():
        records = with_metric(curves[label], metric)
        ax.scatter(
            [r.bpp for r in records],
            [r.metrics[metric] for r in records],
            s=25,
            alpha=0.5,
            edgecolors="none",
            label=label,
            **style,
        )
    finish_metric_plot(
        fig, ax, metric, f"Samples over {num_images} images", output_dir, f"{suffix}_scatter"
    )


def finish_metric_plot(fig, ax, metric, title, output_dir, suffix):
    if not METRICS[metric].higher_is_better:
        ax.invert_yaxis()
    ax.set_xlabel("bits per pixel (bpp)")
    ax.set_ylabel(METRICS[metric].label)
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    output_path = output_dir / f"bpp_vs_{metric}{suffix}.png"
    fig.savefig(output_path)
    plt.close(fig)
    print(f"saved {output_path}")


def print_dataset_overview(group, curves):
    records = [record for curve in curves.values() for record in curve]
    print(f"dataset {group}: {len(records)} records, {len({r.unit for r in records})} images")
    width = max(map(len, curves))
    for label, curve in curves.items():
        param_means = [fmean(r.bpp for r in params) for params in group_by_param(curve)]
        print(
            f"  {label:{width}s} {len(param_means):2d} params, "
            f"mean bpp range {min(param_means):.3f} - {max(param_means):.3f}"
        )


def print_group(curves, anchor_label, rates_by_curve):
    anchor_by_image = rd_curves.by_unit(curves[anchor_label])
    for label, rates in rates_by_curve.items():
        print("\n" + "=" * 78)
        print(f"{anchor_label} vs {label}".center(78))
        print("=" * 78)
        print_bd_rates(rates)
        for metric in METRICS:
            print_comparison(
                anchor_by_image, rd_curves.by_unit(curves[label]), anchor_label, metric
            )


def plot_group(curves, output_dir, suffix):
    num_images = len({r.unit for records in curves.values() for r in records})
    for metric in METRICS:
        plot_metric_mean(curves, metric, num_images, output_dir, suffix)
        plot_metric_samples(curves, metric, num_images, output_dir, suffix)


def group_curves(records, labels, anchor_label):
    """The records by group and curve label, the anchor first."""
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        groups[record.group][labels[record.curve]].append(record)
    for group, curves in groups.items():
        if anchor_label not in curves:
            raise ValueError(
                f"{group} has no curve {anchor_label}; it has: {', '.join(sorted(curves))}"
            )
    return {
        group: dict(sorted(curves.items(), key=lambda item: (item[0] != anchor_label, item[0])))
        for group, curves in groups.items()
    }


def write_bd_rates(rates, paths, anchor_label, split_param, output):
    metadata = run_document.run_metadata("result_analysis")
    metadata["inputs"] = [
        {**manifest, "metadata": json.loads(path.read_text())["metadata"]}
        for manifest, path in zip(run_document.file_manifest(paths), paths, strict=True)
    ]
    metadata["analysis"] = {
        "anchor": anchor_label,
        "split": split_param,
        "min_points": bd_rate.MIN_POINTS,
        "min_coverage": bd_rate.MIN_COVERAGE,
        "confidence": bd_rate.CONFIDENCE,
        "bootstrap_resamples": bd_rate.BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": bd_rate.BOOTSTRAP_SEED,
    }
    run_document.write({"metadata": metadata, "rows": [r.to_json() for r in rates]}, output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, nargs="+", default=[], metavar="RUN_DOCUMENT")
    parser.add_argument(
        "--variant",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "RUN_DOCUMENT"),
        help="An input whose curves get NAME in their label, to tell apart builds or "
        "settings that the rows do not record.",
    )
    parser.add_argument(
        "--anchor", default="cujpegxl", help="Label of the anchor curve (default: cujpegxl)."
    )
    parser.add_argument(
        "--split",
        default="d=1.6",
        metavar="PARAM",
        help="Setting of the anchor at whose quality the range is split (default: d=1.6).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="For the plots.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Run document of the BD-rates (default: result_analysis-<UTC time>.json).",
    )
    args = parser.parse_args()
    documents = [(None, path) for path in args.input]
    documents += [(name, Path(path)) for name, path in args.variant]
    if not documents:
        parser.error("no --input or --variant given")

    records = rd_curves.load_records(documents)
    labels = rd_curves.curve_labels(records)
    groups = group_curves(records, labels, args.anchor)
    rates = {
        group: {
            label: rd_curves.bd_rates(curve, curves[args.anchor], labels, args.split)
            for label, curve in curves.items()
            if label != args.anchor
        }
        for group, curves in groups.items()
    }
    all_rates = [r for by_curve in rates.values() for curve in by_curve.values() for r in curve]
    rd_curves.adjust_p_values(all_rates)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group, curves in groups.items():
        print_dataset_overview(group, curves)
        print_group(curves, args.anchor, rates[group])
        suffix = "" if len(groups) == 1 else f"_{str(group).replace(' ', '_')}"
        plot_group(curves, args.output_dir, suffix)
    write_bd_rates(all_rates, [path for _, path in documents], args.anchor, args.split, args.output)


if __name__ == "__main__":
    main()
