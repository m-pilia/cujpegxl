# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import json
import math
import pathlib
import tempfile
import unittest

import bd_rate
import corpus_prep as cp
import rd_curves

DISTANCES = (0.5, 1.0, 1.6, 2.0, 4.0)


def _row(image: str, distance: float, rate_factor: float = 1.0, **fields) -> dict:
    return {"dataset": "images", "resolution": "2160p", "reference": "rgb", "platform": "host",
            "codec": "cujpegxl", "effort": None, "image": image, "param": f"d={distance}",
            "bpp": rate_factor * 2.0 / distance, "ssimulacra2": 90.0 - 8.0 * distance,
            "butteraugli": distance, "ms_ssim": 1.0 - 0.001 * distance,
            "psnr": 45.0 - distance, "psnr_y": 47.0 - distance, **fields}


def _curve_rows(images: list[str], **fields) -> list[dict]:
    return [_row(image, distance, **fields) for image in images for distance in DISTANCES]


class RdCurvesTest(unittest.TestCase):

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self._directory = pathlib.Path(directory.name)

    def _document(self, name: str, rows: list[dict]) -> pathlib.Path:
        path = self._directory / f"{name}.json"
        path.write_text(json.dumps({"metadata": {}, "rows": rows}))
        return path

    def _load(self, *documents: tuple[str | None, list[dict]]) -> list[rd_curves.Record]:
        return rd_curves.load_records([(variant, self._document(str(index), rows))
                                       for index, (variant, rows) in enumerate(documents)])

    def _bd_rates(self, records: list[rd_curves.Record], curve: str, split: str = "d=1.6",
                  ) -> dict[tuple[str, str], rd_curves.BdRate]:
        labels = rd_curves.curve_labels(records)
        rates = rd_curves.bd_rates([r for r in records if labels[r.curve] == curve],
                                   [r for r in records if labels[r.curve] == "cujpegxl"],
                                   labels, split)
        return {(rate.metric, rate.window): rate for rate in rates}

    def test_every_metric_gives_the_rate_factor(self) -> None:
        images = ["a.png", "b.png"]
        records = self._load((None, _curve_rows(images) + _curve_rows(
            images, rate_factor=1.2, codec="libjxl", effort=7)))
        rates = self._bd_rates(records, "libjxl e7")
        self.assertEqual(len(rates), len(rd_curves.METRICS) * 3)
        for key, rate in rates.items():
            with self.subTest(key=key):
                self.assertEqual(rate.summary.n, 2)
                self.assertEqual(rate.removed_points, 0)
                self.assertAlmostEqual(rate.summary.mean, 20.0)

    def test_only_the_whole_range_without_the_split_setting(self) -> None:
        records = self._load((None, _curve_rows(["a.png"]) + _curve_rows(
            ["a.png"], codec="gjxl", effort=1)))
        self.assertEqual({window for _, window in self._bd_rates(records, "gjxl e1", "d=1.3")},
                         {bd_rate.FULL})

    def test_frames_of_a_sequence_give_one_point(self) -> None:
        frames = [cp.YuvSource(pathlib.Path("beach.yuv"), index, 16, 16, cp.Colour()).name
                  for index in (0, 1)]
        records = self._load((None, [_row(frames[0], 1.0, bpp=1.0, ms_ssim=0.9),
                                     _row(frames[1], 1.0, bpp=3.0, ms_ssim=0.999)]))
        [record] = records
        self.assertEqual(record.unit, "beach")
        self.assertAlmostEqual(record.bpp, 2.0)
        self.assertAlmostEqual(record.metrics["ms_ssim"], (10.0 + 30.0) / 2)

    def test_points_of_a_sequence_need_the_same_frames(self) -> None:
        with self.assertRaisesRegex(ValueError, "other frames"):
            self._load((None, [_row("s_f0", 1.0), _row("s_f1", 1.0), _row("s_f0", 2.0)]))

    def test_undefined_ms_ssim_gives_no_value(self) -> None:
        for ms_ssim in (None, 1.0):
            records = self._load((None, _curve_rows(["a.png"], ms_ssim=ms_ssim) + _curve_rows(
                ["a.png"], codec="nvjpeg")))
            rates = self._bd_rates(records, "nvjpeg")
            self.assertEqual(rates["ms_ssim", bd_rate.FULL].summary.missing, 1)
            self.assertEqual(rates["psnr", bd_rate.FULL].summary.n, 1)

    def test_documents_split_by_image_join_into_one_curve(self) -> None:
        records = self._load((None, _curve_rows(["a.png"])), (None, _curve_rows(["b.png"])))
        self.assertEqual(len({record.curve for record in records}), 1)

    def test_variants_tell_apart_the_same_codec(self) -> None:
        rows = _curve_rows(["a.png"])
        with self.assertRaisesRegex(ValueError, "occurs twice"):
            self._load((None, rows), (None, rows))
        records = self._load((None, rows), ("exact", rows))
        self.assertEqual(set(rd_curves.curve_labels(records).values()),
                         {"cujpegxl", "cujpegxl exact"})

    def test_labels_name_the_platform_only_where_needed(self) -> None:
        records = self._load((None, [
            _row("a.png", 1.0), _row("a.png", 1.0, platform="other"),
            _row("a.png", 1.0, codec="nvenc-av1", preset=7, mode="intra", spatial_aq=True),
            _row("a.png", 1.0, codec="nvenc-av1", preset=7, mode="intra", spatial_aq=False)]))
        self.assertEqual(set(rd_curves.curve_labels(records).values()),
                         {"cujpegxl@host", "cujpegxl@other", "nvenc-av1 p7 intra aq",
                          "nvenc-av1 p7 intra"})

    def test_curves_need_the_same_images(self) -> None:
        records = self._load((None, _curve_rows(["a.png", "b.png"]) + _curve_rows(
            ["a.png"], codec="nvjpeg")))
        with self.assertRaisesRegex(ValueError, "b.png"):
            self._bd_rates(records, "nvjpeg")

    def test_only_the_whole_range_of_ssimulacra2_is_tested(self) -> None:
        images = [f"{index}.png" for index in range(6)]
        records = self._load((None, _curve_rows(images)
                              + _curve_rows(images, rate_factor=1.2, codec="nvjpeg")
                              + _curve_rows(images, rate_factor=1.1, codec="gjxl", effort=1)))
        rates = [rate for curve in ("nvjpeg", "gjxl e1")
                 for rate in self._bd_rates(records, curve).values()]
        rd_curves.adjust_p_values(rates)
        tested = [rate for rate in rates if rate.p_value is not None]
        self.assertEqual([(rate.metric, rate.window) for rate in tested],
                         [("ssimulacra2", bd_rate.FULL)] * 2)
        for rate in tested:
            self.assertAlmostEqual(rate.adjusted_p_value, min(1.0, 2 * rate.p_value))
            self.assertTrue(math.isfinite(rate.p_value))


if __name__ == "__main__":
    unittest.main()
