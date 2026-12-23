# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Rate-distortion curves from the run documents of quality_benchmark.

The frames of a video sequence give one point per setting: the rate of all their
bits, and the mean of the metrics of the frames.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import pathlib
import re
from dataclasses import dataclass
from statistics import fmean
from typing import Iterable

import bd_rate


@dataclass(frozen=True)
class Metric:
    label: str
    decimals: int
    higher_is_better: bool = True

    def orient(self, value: float) -> float:
        """On a scale where higher is better; its own inverse."""
        return value if self.higher_is_better else -value


METRICS = {
    "ssimulacra2": Metric("SSIMulacra2", 2),
    "butteraugli": Metric("Butteraugli (axis inverted: higher = better)", 3,
                          higher_is_better=False),
    "ms_ssim": Metric("MS-SSIM of the luma (dB)", 2),
    "psnr": Metric("PSNR (dB)", 2),
    "psnr_y": Metric("PSNR of the luma (dB)", 2),
}

# The one metric whose BD-rate is tested for significance.
TESTED_METRIC = "ssimulacra2"


@dataclass(frozen=True)
class Group:
    """What curves must share to be compared."""

    dataset: str | None
    resolution: str
    reference: str

    def __str__(self) -> str:
        return f"{self.dataset} {self.resolution} {self.reference}"


@dataclass(frozen=True)
class Curve:
    codec: str
    effort: int | None
    preset: int | None
    mode: str | None
    spatial_aq: bool | None
    platform: str
    # Tells apart builds of one codec, which the rows do not.
    variant: str | None

    def name(self) -> str:
        parts = [self.codec,
                 None if self.effort is None else f"e{self.effort}",
                 None if self.preset is None else f"p{self.preset}",
                 self.mode,
                 "aq" if self.spatial_aq else None,
                 self.variant]
        return " ".join(part for part in parts if part is not None)


@dataclass(frozen=True)
class Record:
    """One point of the curve of an image or sequence."""

    group: Group
    curve: Curve
    unit: str
    param: str
    bpp: float
    # MS-SSIM in dB. None if not defined.
    metrics: dict[str, float | None]

    @property
    def param_value(self) -> float:
        return float(self.param.split("=", 1)[1])

    def point(self, metric: str) -> bd_rate.RdPoint | None:
        value = self.metrics[metric]
        return None if value is None else bd_rate.RdPoint(self.bpp, METRICS[metric].orient(value))


def ms_ssim_db(ms_ssim: float | None) -> float | None:
    return None if ms_ssim is None or ms_ssim >= 1.0 else -10.0 * math.log10(1.0 - ms_ssim)


def unit_name(image: str) -> str:
    """The sequence of a frame (named <sequence>_f<index>), or the image itself."""
    frame = re.fullmatch(r"(.+)_f\d+", image)
    return image if frame is None else frame[1]


def _mean_or_none(values: list[float | None]) -> float | None:
    return None if None in values else fmean(values)


def _record(group: Group, curve: Curve, unit: str, param: str, rows: list[dict]) -> Record:
    metrics = {metric: [row[metric] for row in rows] for metric in METRICS}
    metrics["ms_ssim"] = [ms_ssim_db(value) for value in metrics["ms_ssim"]]
    # The frames of a sequence have one size, so the mean of their rates is the
    # rate of all their bits, also if each row has the rate of a whole stream.
    return Record(group, curve, unit, param, fmean(row["bpp"] for row in rows),
                  {metric: _mean_or_none(values) for metric, values in metrics.items()})


def load_records(documents: Iterable[tuple[str | None, pathlib.Path]]) -> list[Record]:
    """The points of all `documents`, given as (variant, path).

    ValueError if an image occurs twice at one point, or if the points of a
    sequence have different frames.
    """
    rows_by_point = collections.defaultdict(dict)
    for variant, path in documents:
        for row in json.loads(path.read_text())["rows"]:
            group = Group(row["dataset"], row["resolution"], row["reference"])
            curve = Curve(row["codec"], row["effort"], row.get("preset"), row.get("mode"),
                          row.get("spatial_aq"), row["platform"], variant)
            rows = rows_by_point[group, curve, unit_name(row["image"]), row["param"]]
            if row["image"] in rows:
                raise ValueError(f"{path}: {row['image']} occurs twice for {curve.name()} "
                                 f"{row['param']}; name one of the inputs as a variant")
            rows[row["image"]] = row

    frames = {}
    for (group, curve, unit, param), rows in rows_by_point.items():
        if frames.setdefault((group, unit), rows.keys()) != rows.keys():
            raise ValueError(f"{group}, {unit}: {curve.name()} {param} has other frames "
                             "than the other points")
    return [_record(*point, list(rows.values())) for point, rows in rows_by_point.items()]


def curve_labels(records: Iterable[Record]) -> dict[Curve, str]:
    """Short distinct names; the platform is given only where curves differ in nothing else."""
    curves = {record.curve for record in records}
    uses = collections.Counter(curve.name() for curve in curves)
    return {curve: curve.name() if uses[curve.name()] == 1
            else f"{curve.name()}@{curve.platform}" for curve in curves}


@dataclass
class BdRate:
    """The BD-rate of one curve against the anchor, for a metric and quality window."""

    dataset: str | None
    resolution: str
    reference: str
    curve: str
    anchor: str
    metric: str
    window: str
    # Over all images or sequences.
    removed_points: int
    anchor_removed_points: int
    summary: bd_rate.Summary
    # Of the Wilcoxon test; None where none is made.
    p_value: float | None
    # Set by adjust_p_values.
    adjusted_p_value: float | None
    # By image or sequence.
    units: dict[str, bd_rate.Overlap]

    def to_json(self) -> dict:
        row = dataclasses.asdict(self)
        for unit in row["units"].values():
            log_ratio = unit["log_ratio"]
            unit["bd_rate"] = None if log_ratio is None else bd_rate.percent(log_ratio)
        return row


def by_unit(records: Iterable[Record]) -> dict[str, list[Record]]:
    units = collections.defaultdict(list)
    for record in records:
        units[record.unit].append(record)
    return dict(sorted(units.items()))


def _points(records: list[Record], metric: str) -> list[bd_rate.RdPoint]:
    return [point for record in records if (point := record.point(metric)) is not None]


def _split_quality(anchor: list[Record], metric: str, split_param: str) -> float | None:
    points = _points([record for record in anchor if record.param == split_param], metric)
    return points[0].quality if points else None


def bd_rates(records: list[Record], anchor: list[Record], labels: dict[Curve, str],
             split_param: str) -> list[BdRate]:
    """The BD-rates of one curve against another of the same group, by metric and window.

    The windows are above and below the quality that the anchor reaches at
    `split_param`; an anchor without that setting gives the whole range only.
    ValueError if the curves are not of the same images or sequences.
    """
    group, curve = records[0].group, labels[records[0].curve]
    units, anchor_units = by_unit(records), by_unit(anchor)
    if units.keys() != anchor_units.keys():
        raise ValueError(f"{group}: {curve} and {labels[anchor[0].curve]} are not both given for: "
                         f"{', '.join(sorted(units.keys() ^ anchor_units.keys()))}")
    has_split = any(record.param == split_param for record in anchor)
    result = []
    for metric in METRICS:
        comparisons = {
            unit: bd_rate.compare_curves(_points(units[unit], metric),
                                         _points(anchor_units[unit], metric),
                                         _split_quality(anchor_units[unit], metric, split_param))
            for unit in units}
        for window in (bd_rate.FULL, *((bd_rate.ABOVE, bd_rate.BELOW) if has_split else ())):
            overlaps = {unit: comparison.windows.get(window, bd_rate.Overlap(0.0, None))
                        for unit, comparison in comparisons.items()}
            tested = metric == TESTED_METRIC and window == bd_rate.FULL
            result.append(BdRate(
                dataset=group.dataset,
                resolution=group.resolution,
                reference=group.reference,
                curve=curve,
                anchor=labels[anchor[0].curve],
                metric=metric,
                window=window,
                removed_points=sum(c.removed_points for c in comparisons.values()),
                anchor_removed_points=sum(c.anchor_removed_points for c in comparisons.values()),
                summary=bd_rate.summarize(list(overlaps.values())),
                p_value=bd_rate.signed_rank_p([o.log_ratio for o in overlaps.values()
                                               if o.log_ratio is not None]) if tested else None,
                adjusted_p_value=None,
                units=overlaps,
            ))
    return result


def adjust_p_values(rates: Iterable[BdRate]) -> None:
    """Correct the p-values for all the tests in `rates`, which are those of one experiment."""
    tested = [rate for rate in rates if rate.p_value is not None]
    for rate, adjusted in zip(tested, bd_rate.holm([rate.p_value for rate in tested]),
                              strict=True):
        rate.adjusted_p_value = adjusted
