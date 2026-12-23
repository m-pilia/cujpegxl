# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""BD-rate of rate-distortion curves against an anchor, and its statistics.

The BD-rate of one image or sequence is held as a log ratio: the mean, over the
quality range that both curves cover, of ln(rate) minus the anchor's ln(rate).
It is positive if the curve needs more bits than the anchor. Log ratios are
averaged, and converted to percentages last, so that twice and half the bits
average to 0%.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable, NamedTuple, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import wilcoxon

MIN_POINTS = 4
# Of the anchor's quality range, in the whole range and in each window.
MIN_COVERAGE = 0.5
CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

FULL = "full"
ABOVE = "above"
BELOW = "below"


class RdPoint(NamedTuple):
    bpp: float
    # On a scale where higher is better.
    quality: float


@dataclass(frozen=True)
class Overlap:
    # The fraction of the anchor's quality range that the curve covers too.
    coverage: float
    # None if the coverage or the number of points is too low.
    log_ratio: float | None


@dataclass(frozen=True)
class CurveComparison:
    removed_points: int
    anchor_removed_points: int
    windows: dict[str, Overlap]


def percent(log_ratio: float) -> float:
    return 100.0 * math.expm1(log_ratio)


def increasing_points(points: Iterable[RdPoint]) -> list[RdPoint]:
    """The points, by rate, that are better than every point of lower or equal rate."""
    kept: list[RdPoint] = []
    for point in sorted(points, key=lambda p: (p.bpp, -p.quality)):
        if not kept or point.quality > kept[-1].quality:
            kept.append(point)
    return kept


def _mean_log_rate(points: list[RdPoint], low: float, high: float) -> float:
    curve = PchipInterpolator([p.quality for p in points], [math.log(p.bpp) for p in points])
    return float(curve.integrate(low, high)) / (high - low)


def _overlap(curve: list[RdPoint], anchor: list[RdPoint], low: float, high: float) -> Overlap:
    """Compare the curves in the part low..high of the anchor's quality range."""
    if min(len(curve), len(anchor)) < MIN_POINTS or high <= low:
        return Overlap(0.0, None)
    common_low = max(low, curve[0].quality)
    common_high = min(high, curve[-1].quality)
    coverage = max(0.0, common_high - common_low) / (high - low)
    if coverage < MIN_COVERAGE:
        return Overlap(coverage, None)
    return Overlap(coverage, _mean_log_rate(curve, common_low, common_high)
                   - _mean_log_rate(anchor, common_low, common_high))


def compare_curves(curve: Sequence[RdPoint], anchor: Sequence[RdPoint],
                   split: float | None = None) -> CurveComparison:
    """Compare two curves over the whole range and, given `split`, above and below that quality."""
    kept = increasing_points(curve)
    anchor_kept = increasing_points(anchor)
    windows = {}
    if anchor_kept:
        low, high = anchor_kept[0].quality, anchor_kept[-1].quality
        windows[FULL] = _overlap(kept, anchor_kept, low, high)
        if split is not None:
            windows[ABOVE] = _overlap(kept, anchor_kept, max(split, low), high)
            windows[BELOW] = _overlap(kept, anchor_kept, low, min(split, high))
    return CurveComparison(len(curve) - len(kept), len(anchor) - len(anchor_kept), windows)


@dataclass(frozen=True)
class Summary:
    """Statistics over images or sequences, in percent; None if too few have a value."""

    n: int
    # Images or sequences without a value.
    missing: int
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    median: float | None
    min: float | None
    max: float | None
    std_log_ratio: float | None
    # Of the images or sequences with a value.
    mean_coverage: float | None
    min_coverage: float | None


def bootstrap_interval(log_ratios: Sequence[float]) -> tuple[float, float]:
    """The percentile interval of the mean."""
    values = np.asarray(log_ratios)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(values), size=(BOOTSTRAP_RESAMPLES, len(values)))
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(values[draws].mean(axis=1), [tail, 1.0 - tail])
    return float(low), float(high)


def summarize(overlaps: Sequence[Overlap]) -> Summary:
    valid = [(o.log_ratio, o.coverage) for o in overlaps if o.log_ratio is not None]
    missing = len(overlaps) - len(valid)
    if not valid:
        return Summary(0, missing, *[None] * 9)
    log_ratios, coverages = zip(*valid)
    percents = [percent(d) for d in log_ratios]
    several = len(valid) >= 2
    interval = [percent(d) for d in bootstrap_interval(log_ratios)] if several else [None, None]
    return Summary(
        n=len(valid),
        missing=missing,
        mean=percent(statistics.fmean(log_ratios)),
        ci_low=interval[0],
        ci_high=interval[1],
        median=statistics.median(percents),
        min=min(percents),
        max=max(percents),
        std_log_ratio=statistics.stdev(log_ratios) if several else None,
        mean_coverage=statistics.fmean(coverages),
        min_coverage=min(coverages),
    )


def signed_rank_p(log_ratios: Sequence[float]) -> float | None:
    """The two-sided Wilcoxon signed-rank test against zero; None without values."""
    if not log_ratios:
        return None
    if not any(log_ratios):
        return 1.0
    return float(wilcoxon(log_ratios).pvalue)


def holm(p_values: Sequence[float]) -> list[float]:
    """The p-values adjusted for all the tests given, by Holm's method, in their order."""
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = largest
    return adjusted
