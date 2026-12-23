# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""MS-SSIM of the GPU metrics against the TensorFlow authors' NumPy implementation."""

from __future__ import annotations

import pathlib
import unittest

import numpy as np

import corpus_prep as cp
import pygpumetrics
import pylibjxl
import tensorflow_msssim

TOLERANCE = 1e-6


def _tensorflow_ms_ssim(reference: np.ndarray, distorted: np.ndarray) -> float:
    luma = [(image @ cp.RGB_TO_Y)[np.newaxis, :, :, np.newaxis]
            for image in (reference, distorted)]
    return float(tensorflow_msssim.MultiScaleSSIM(*luma, max_val=255))


class MsSsimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = {source.name: source.load().rgb()
                      for source in cp.png_sources(pathlib.Path("data"), "2160p")}

    def _check(self, reference: np.ndarray, distances: tuple[float, ...]) -> None:
        reference = np.ascontiguousarray(reference)
        decoded = [pylibjxl.decode(pylibjxl.encode(reference, d)) for d in distances]
        for distance, image, scores in zip(
                distances, decoded, pygpumetrics.score(reference, decoded), strict=True):
            with self.subTest(size=reference.shape[:2], distance=distance):
                self.assertAlmostEqual(
                    scores.ms_ssim, _tensorflow_ms_ssim(reference, image), delta=TOLERANCE)

    def test_whole_frame(self):
        self._check(self.frames["berlin_central.png"], (1.0,))

    def test_every_frame_across_distances(self):
        self.assertEqual(len(self.frames), 4)
        for name, frame in self.frames.items():
            with self.subTest(frame=name):
                self._check(frame[700:1477, 1400:2431], (0.5, 1.0, 2.0, 4.0))

    def test_odd_and_smallest_sizes(self):
        frame = self.frames["wulingyuan.png"]
        for height, width in ((211, 333), (161, 161), (161, 400), (400, 161)):
            self._check(frame[:height, :width], (1.0, 4.0))


if __name__ == "__main__":
    unittest.main()
