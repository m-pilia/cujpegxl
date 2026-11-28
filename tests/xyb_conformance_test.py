# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""GPU conformance: the front end's input sources vs the libjxl XYB oracle.

RGB8 is the oracle's own input, and a flat tile has an exact chroma upsample,
so both pin the color-conversion and opsin math tightly against libjxl. Textured
NV12 tiles additionally exercise the texture-unit bilinear upsample (whose 1/256
weight quantization is the dominant source of divergence), bounded by a looser
tolerance. The formats that differ only in byte order give identical XYB.
"""

from __future__ import annotations

import itertools
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import oracle
import reference

_DUMP_BIN = pathlib.Path(sys.argv.pop(1)).resolve()
_ORACLE_BIN = pathlib.Path(sys.argv.pop(1)).resolve()

_TIGHT = 3e-4
_FILTERED = 2e-3
_MATRICES = ("bt709", "bt601")
_RANGES = ("full", "limited")
_SITINGS = ("center", "left")


def _make_nv12(y: np.ndarray, cb: np.ndarray, cr: np.ndarray, *, nv21: bool = False) -> bytes:
    height, width = y.shape
    chroma = np.empty((height // 2, width), dtype=np.uint8)
    chroma[:, 0::2] = cr if nv21 else cb
    chroma[:, 1::2] = cb if nv21 else cr
    return y.astype(np.uint8).tobytes() + chroma.astype(np.uint8).tobytes()


def _random_nv12(rng: np.random.Generator, width: int, height: int, *, nv21: bool = False) -> bytes:
    y = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    cb = rng.integers(0, 256, size=(height // 2, width // 2), dtype=np.uint8)
    cr = rng.integers(0, 256, size=(height // 2, width // 2), dtype=np.uint8)
    return _make_nv12(y, cb, cr, nv21=nv21)


def _kernel_xyb(raw: bytes, fmt: str, width: int, height: int, matrix: str = "bt709",
                range_: str = "full", siting: str = "center") -> np.ndarray:
    with tempfile.TemporaryDirectory() as scratch:
        in_path = pathlib.Path(scratch) / "in.raw"
        out_path = pathlib.Path(scratch) / "out.f32"
        in_path.write_bytes(raw)
        subprocess.run(
            [str(_DUMP_BIN), "dump", fmt, matrix, range_, siting, str(width), str(height),
             str(in_path), str(out_path)],
            check=True,
        )
        return np.fromfile(out_path, dtype="<f4").reshape(3, height, width)


def _max_abs_diff(got: np.ndarray, srgb: np.ndarray) -> float:
    return float(np.max(np.abs(got - oracle.xyb_from_srgb(_ORACLE_BIN, srgb))))


class Nv12ConformanceTest(unittest.TestCase):
    def _max_abs_diff(self, nv12: bytes, width: int, height: int, **colour: str) -> float:
        got = _kernel_xyb(nv12, "nv12", width, height, **colour)
        srgb = reference.nv12_to_srgb(nv12, width, height, **colour)
        return _max_abs_diff(got, srgb)

    def test_flat_tile_matches_libjxl_tightly(self):
        y = np.full((64, 64), 140, dtype=np.uint8)
        cb = np.full((32, 32), 100, dtype=np.uint8)
        cr = np.full((32, 32), 170, dtype=np.uint8)
        nv12 = _make_nv12(y, cb, cr)
        for matrix, range_, siting in itertools.product(_MATRICES, _RANGES, _SITINGS):
            colour = {"matrix": matrix, "range_": range_, "siting": siting}
            with self.subTest(**colour):
                self.assertLess(self._max_abs_diff(nv12, 64, 64, **colour), _TIGHT)

    def test_gradient_tile(self):
        width, height = 64, 64
        yy, xx = np.mgrid[0:height, 0:width]
        y = (16 + (xx + yy) * 1.5).astype(np.uint8)
        cyy, cxx = np.mgrid[0 : height // 2, 0 : width // 2]
        cb = (64 + cxx * 2).astype(np.uint8)
        cr = (192 - cyy * 2).astype(np.uint8)
        self.assertLess(self._max_abs_diff(_make_nv12(y, cb, cr), width, height), _FILTERED)

    def test_random_tile_bounded(self):
        rng = np.random.default_rng(0)
        nv12 = _random_nv12(rng, 64, 64)
        for matrix, range_, siting in itertools.product(_MATRICES, _RANGES, _SITINGS):
            colour = {"matrix": matrix, "range_": range_, "siting": siting}
            with self.subTest(**colour):
                self.assertLess(self._max_abs_diff(nv12, 64, 64, **colour), _FILTERED)

    def test_nv21_matches_nv12(self):
        rng = np.random.default_rng(1)
        nv12 = _random_nv12(rng, 64, 64)
        rng = np.random.default_rng(1)
        nv21 = _random_nv12(rng, 64, 64, nv21=True)
        np.testing.assert_array_equal(_kernel_xyb(nv21, "nv21", 64, 64),
                                      _kernel_xyb(nv12, "nv12", 64, 64))


class PackedYuvConformanceTest(unittest.TestCase):
    def test_random_tile_matches_libjxl_tightly(self):
        rng = np.random.default_rng(2)
        for width, height in ((64, 64), (63, 5)):
            uyvy = rng.integers(0, 256, size=height * ((width + 1) // 2) * 4,
                                dtype=np.uint8).tobytes()
            for matrix, range_ in itertools.product(_MATRICES, _RANGES):
                with self.subTest(size=(width, height), matrix=matrix, range_=range_):
                    got = _kernel_xyb(uyvy, "uyvy", width, height, matrix, range_)
                    srgb = reference.uyvy_to_srgb(uyvy, width, height, matrix, range_)
                    self.assertLess(_max_abs_diff(got, srgb), _TIGHT)

    def test_yuyv_matches_uyvy(self):
        rng = np.random.default_rng(3)
        pairs = rng.integers(0, 256, size=(64, 32, 4), dtype=np.uint8)
        np.testing.assert_array_equal(
            _kernel_xyb(pairs[:, :, [1, 0, 3, 2]].tobytes(), "yuyv", 64, 64),
            _kernel_xyb(pairs.tobytes(), "uyvy", 64, 64))


class PackedRgbConformanceTest(unittest.TestCase):
    def test_random_tile_matches_libjxl_tightly(self):
        rng = np.random.default_rng(4)
        for width, height in ((64, 64), (63, 5)):
            rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            with self.subTest(size=(width, height)):
                got = _kernel_xyb(rgb.tobytes(), "rgb8", width, height)
                srgb = (rgb.transpose(2, 0, 1) / 255.0).astype(np.float32)
                self.assertLess(_max_abs_diff(got, srgb), _TIGHT)

    def test_byte_orders_match_rgb8(self):
        rng = np.random.default_rng(5)
        rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        fourth = rng.integers(0, 256, size=(64, 64, 1), dtype=np.uint8)
        expected = _kernel_xyb(rgb.tobytes(), "rgb8", 64, 64)
        bgr = rgb[:, :, ::-1]
        layouts = {
            "bgr8": bgr,
            "rgba8": np.concatenate([rgb, fourth], axis=2),
            "bgra8": np.concatenate([bgr, fourth], axis=2),
        }
        for fmt, pixels in layouts.items():
            with self.subTest(fmt):
                np.testing.assert_array_equal(_kernel_xyb(pixels.tobytes(), fmt, 64, 64), expected)


if __name__ == "__main__":
    unittest.main()
