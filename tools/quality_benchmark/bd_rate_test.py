# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import itertools
import math
import random
import unittest

import bd_rate
from bd_rate import ABOVE, BELOW, FULL, Overlap, RdPoint


def _exponential_curve(qualities: list[float], slope: float, offset: float) -> list[RdPoint]:
    """ln(rate) is linear in the quality, which the interpolation reproduces exactly."""
    return [RdPoint(math.exp(offset + slope * q), q) for q in qualities]


ANCHOR = _exponential_curve([50, 60, 70, 80, 90], slope=0.05, offset=-4.0)


class CompareCurvesTest(unittest.TestCase):

    def assert_log_ratio(self, overlap: Overlap, expected: float) -> None:
        self.assertIsNotNone(overlap.log_ratio)
        self.assertAlmostEqual(overlap.log_ratio, expected, places=12)

    def test_constant_rate_factor(self) -> None:
        curve = [RdPoint(1.25 * p.bpp, p.quality) for p in ANCHOR]
        windows = bd_rate.compare_curves(curve, ANCHOR, split=70).windows
        for window in (FULL, ABOVE, BELOW):
            self.assert_log_ratio(windows[window], math.log(1.25))
            self.assertAlmostEqual(windows[window].coverage, 1.0)

    def test_quality_dependent_ratio_over_the_common_range(self) -> None:
        curve = _exponential_curve([55, 63, 77, 85], slope=0.06, offset=-4.5)
        windows = bd_rate.compare_curves(curve, ANCHOR, split=75).windows
        for window, low, high, coverage in ((FULL, 55, 85, 30 / 40), (ABOVE, 75, 85, 10 / 15),
                                            (BELOW, 55, 75, 20 / 25)):
            with self.subTest(window=window):
                self.assert_log_ratio(windows[window], 0.01 * (low + high) / 2 - 0.5)
                self.assertAlmostEqual(windows[window].coverage, coverage)

    def test_swapping_the_curves_flips_the_sign(self) -> None:
        curve = [RdPoint(0.2, 52), RdPoint(0.5, 64), RdPoint(0.7, 79), RdPoint(2.0, 88)]
        forward = bd_rate.compare_curves(curve, ANCHOR).windows[FULL]
        backward = bd_rate.compare_curves(ANCHOR, curve).windows[FULL]
        self.assert_log_ratio(backward, -forward.log_ratio)

    def test_points_not_better_than_cheaper_ones_are_removed(self) -> None:
        curve = [RdPoint(1.1 * p.bpp, p.quality) for p in ANCHOR]
        worse = [RdPoint(1.2 * curve[2].bpp, 65), RdPoint(1.3 * curve[2].bpp, 70),
                 RdPoint(curve[4].bpp, 85)]
        comparison = bd_rate.compare_curves([*worse, *curve], ANCHOR)
        self.assertEqual(comparison.removed_points, 3)
        self.assertEqual(comparison.anchor_removed_points, 0)
        self.assert_log_ratio(comparison.windows[FULL], math.log(1.1))

    def test_no_value_below_the_minimum_number_of_points(self) -> None:
        for curve, anchor in ((ANCHOR[:3], ANCHOR[:4]), (ANCHOR[:4], ANCHOR[:3]), ([], ANCHOR)):
            self.assertIsNone(bd_rate.compare_curves(curve, anchor).windows[FULL].log_ratio)

    def test_no_value_below_the_minimum_coverage(self) -> None:
        for lowest, has_value in ((70, True), (71, False)):
            curve = _exponential_curve([lowest, 80, 90, 100], slope=0.05, offset=-4.0)
            windows = bd_rate.compare_curves(curve, ANCHOR, split=70).windows
            self.assertEqual(windows[FULL].log_ratio is not None, has_value)
            self.assertAlmostEqual(windows[FULL].coverage, (90 - lowest) / 40)
            self.assertIsNotNone(windows[ABOVE].log_ratio)
            self.assertEqual(windows[BELOW], Overlap(0.0, None))

    def test_split_at_a_removed_point_of_the_anchor(self) -> None:
        anchor = [*ANCHOR, RdPoint(1.1 * ANCHOR[2].bpp, 65)]
        curve = _exponential_curve([50, 60, 70, 80, 90], slope=0.06, offset=-4.5)
        windows = bd_rate.compare_curves(curve, anchor, split=65).windows
        self.assert_log_ratio(windows[BELOW], 0.01 * (50 + 65) / 2 - 0.5)
        self.assert_log_ratio(windows[ABOVE], 0.01 * (65 + 90) / 2 - 0.5)


class SummaryTest(unittest.TestCase):

    def test_twice_and_half_the_bits_average_to_zero(self) -> None:
        summary = bd_rate.summarize([Overlap(1.0, math.log(2)), Overlap(0.6, -math.log(2)),
                                     Overlap(0.3, None)])
        self.assertEqual((summary.n, summary.missing), (2, 1))
        self.assertAlmostEqual(summary.mean, 0.0)
        self.assertAlmostEqual(summary.min, -50.0)
        self.assertAlmostEqual(summary.max, 100.0)
        self.assertAlmostEqual(summary.median, 25.0)
        self.assertAlmostEqual(summary.std_log_ratio, math.sqrt(2) * math.log(2))
        self.assertAlmostEqual(summary.mean_coverage, 0.8)
        self.assertAlmostEqual(summary.min_coverage, 0.6)

    def test_too_few_values(self) -> None:
        self.assertIsNone(bd_rate.summarize([Overlap(0.1, None)]).mean)
        single = bd_rate.summarize([Overlap(1.0, 0.1)])
        self.assertAlmostEqual(single.mean, bd_rate.percent(0.1))
        self.assertIsNone(single.ci_low)

    def test_interval_of_the_mean_log_ratio(self) -> None:
        # Mean 0.2 and standard deviation 0.1, with the t quantile 4.303 for 2 degrees of freedom.
        summary = bd_rate.summarize([Overlap(1.0, d) for d in (0.1, 0.2, 0.3)])
        half_width = 4.303 * 0.1 / math.sqrt(3)
        self.assertAlmostEqual(summary.ci_low, bd_rate.percent(0.2 - half_width), places=2)
        self.assertAlmostEqual(summary.ci_high, bd_rate.percent(0.2 + half_width), places=2)

    def test_interval_of_equal_values_has_no_width(self) -> None:
        for log_ratio in (0.0, 0.1):
            summary = bd_rate.summarize([Overlap(1.0, log_ratio)] * 3)
            self.assertEqual((summary.ci_low, summary.ci_high), (summary.mean, summary.mean))

    def test_interval_covers_the_true_mean_in_about_95_percent_of_samples(self) -> None:
        generator = random.Random(1)
        samples = 4000
        covered = 0
        for _ in range(samples):
            low, high = bd_rate.t_interval([generator.gauss(0.1, 0.05) for _ in range(16)])
            covered += low <= 0.1 <= high
        self.assertAlmostEqual(covered / samples, 0.95, delta=0.015)


class SignificanceTest(unittest.TestCase):

    def test_signed_rank_p_matches_the_enumeration_of_all_signs(self) -> None:
        values = [0.03, -0.01, 0.08, 0.05, -0.02, 0.11, 0.07, 0.04, -0.06, 0.09]
        ranks = [1 + sum(abs(other) < abs(v) for other in values) for v in values]
        expected_sum = sum(ranks) / 2
        observed = abs(sum(r for r, v in zip(ranks, values) if v > 0) - expected_sum)
        as_extreme = sum(
            abs(sum(itertools.compress(ranks, signs)) - expected_sum) >= observed
            for signs in itertools.product((0, 1), repeat=len(values)))
        self.assertAlmostEqual(bd_rate.signed_rank_p(values), as_extreme / 2 ** len(values))

    def test_signed_rank_p_without_differences(self) -> None:
        self.assertEqual(bd_rate.signed_rank_p([0.0, 0.0]), 1.0)
        self.assertIsNone(bd_rate.signed_rank_p([]))

    def test_holm(self) -> None:
        for p_values, expected in (([0.01, 0.04, 0.03, 0.005], [0.03, 0.06, 0.06, 0.02]),
                                   ([0.6, 0.7], [1.0, 1.0]), ([], [])):
            adjusted = bd_rate.holm(p_values)
            self.assertEqual(len(adjusted), len(expected))
            for actual, value in zip(adjusted, expected):
                self.assertAlmostEqual(actual, value)


if __name__ == "__main__":
    unittest.main()
