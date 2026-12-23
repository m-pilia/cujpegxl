# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the quality benchmark helpers and its metric contract.

The codec encode paths (cujpegxl, nvJPEG) are not driven here.
"""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

import corpus_prep as cp
import pygpumetrics
import pylibjxl

import quality_benchmark as qb


def _gradient(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    r = (x * 3) & 0xFF
    g = (y * 5) & 0xFF
    b = ((x + y) * 2) & 0xFF
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


class Nv12ToRgbTest(unittest.TestCase):
    def test_round_trips_luma_and_stays_bounded(self) -> None:
        rgb = _gradient(64, 64)
        nv12 = cp.rgb_to_nv12(rgb)
        recon = cp.nv12_to_rgb(nv12, 64, 64)
        self.assertEqual(recon.shape, (64, 64, 3))
        self.assertEqual(recon.dtype, np.uint8)
        luma = (rgb.astype(np.float64) @ cp.RGB_TO_Y).astype(np.uint8)
        recon_luma = (recon.astype(np.float64) @ cp.RGB_TO_Y).astype(np.uint8)
        self.assertLess(np.mean(np.abs(luma.astype(int) - recon_luma.astype(int))), 1.0)
        self.assertLess(recon.mean(), 256)
        self.assertGreaterEqual(recon.min(), 0)

    def test_half_resolution_frame(self) -> None:
        rgb = _gradient(96, 48)
        nv12 = cp.rgb_to_nv12(rgb)
        recon = cp.nv12_to_rgb(nv12, 96, 48)
        self.assertEqual(recon.shape, (48, 96, 3))
        luma = (rgb.astype(np.float64) @ cp.RGB_TO_Y).astype(np.uint8)
        recon_luma = (recon.astype(np.float64) @ cp.RGB_TO_Y).astype(np.uint8)
        self.assertLess(np.mean(np.abs(luma.astype(int) - recon_luma.astype(int))), 1.0)


def _jpeg_from_bt709_ycbcr(rgb: np.ndarray) -> bytes:
    """Emulate nvJPEG: store BT.709 full-range Y'CbCr in a bare JFIF stream."""
    from io import BytesIO

    from PIL import Image

    pixels = rgb.astype(np.float64)
    y = np.rint(pixels @ cp.RGB_TO_Y)
    cb = np.rint(pixels @ cp.RGB_TO_CB + 128.0)
    cr = np.rint(pixels @ cp.RGB_TO_CR + 128.0)
    ycbcr = np.clip(np.stack([y, cb, cr], axis=-1), 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(ycbcr, mode="YCbCr").save(buf, "JPEG", quality=100, subsampling=0)
    return buf.getvalue()


class DecodeJpegTest(unittest.TestCase):
    def test_uses_bt709_not_jfif_bt601(self) -> None:
        from io import BytesIO

        from PIL import Image

        rgb = _gradient(64, 64)
        jpeg = _jpeg_from_bt709_ycbcr(rgb)

        recovered = qb.decode_jpeg(jpeg, cp.Colour())
        self.assertEqual(recovered.shape, rgb.shape)
        self.assertEqual(recovered.dtype, np.uint8)

        with Image.open(BytesIO(jpeg)) as handle:
            jfif_rgb = np.asarray(handle.convert("RGB"), dtype=np.uint8)

        bt709_err = np.mean(np.abs(recovered.astype(int) - rgb.astype(int)))
        bt601_err = np.mean(np.abs(jfif_rgb.astype(int) - rgb.astype(int)))
        self.assertLess(bt709_err, 2.0)
        self.assertGreater(bt601_err, 3.0 * bt709_err)


class MetricContractTest(unittest.TestCase):
    def test_identical_images_score_as_a_perfect_match(self) -> None:
        img = _gradient(64, 64)
        [scores] = pygpumetrics.score(img, [img])
        self.assertEqual(scores.psnr, 99.0)
        self.assertEqual(scores.psnr_y, 99.0)
        self.assertIsNone(scores.ms_ssim)
        self.assertEqual(scores.ssimulacra2, 100.0)
        self.assertEqual(scores.butteraugli, 0.0)

    def test_scores_worsen_monotonically_with_distortion(self) -> None:
        original = _gradient(192, 192)
        mild = np.clip(original.astype(np.int16) + 12, 0, 255).astype(np.uint8)
        severe = np.clip(original.astype(np.int16) + 60, 0, 255).astype(np.uint8)
        mild_scores, severe_scores = pygpumetrics.score(original, [mild, severe])
        self.assertGreater(mild_scores.psnr, severe_scores.psnr)
        self.assertGreater(mild_scores.psnr_y, severe_scores.psnr_y)
        self.assertGreater(mild_scores.ms_ssim, severe_scores.ms_ssim)
        self.assertLess(mild_scores.butteraugli, severe_scores.butteraugli)
        self.assertGreater(mild_scores.ssimulacra2, severe_scores.ssimulacra2)

    def test_score_rejects_images_of_other_dimensions(self) -> None:
        reference = _gradient(64, 64)
        with self.assertRaises(ValueError):
            pygpumetrics.score(reference, [reference, _gradient(64, 32)])

    def test_jxl_encode_decode_round_trips_through_libjxl(self) -> None:
        img = _gradient(64, 64)
        encoded = pylibjxl.encode(img, 1.0)
        self.assertIsInstance(encoded, (bytes, bytearray))
        self.assertGreater(len(encoded), 0)
        decoded = pylibjxl.decode(encoded)
        self.assertEqual(decoded.shape, img.shape)
        self.assertEqual(decoded.dtype, np.uint8)
        self.assertGreater(pygpumetrics.score(img, [decoded])[0].psnr, 30.0)


def _row_dict(
    image: str, codec: str, param: str, resolution: str | None = "2160p"
) -> dict:
    row = {
        "image": image,
        "codec": codec,
        "param": param,
        "coded_bytes": 1_000,
        "bpp": 1.0,
        "ratio": 8.0,
        "psnr": 40.0,
        "psnr_y": 41.0,
        "ms_ssim": 0.99,
        "butteraugli": 1.0,
        "ssimulacra2": 90.0,
    }
    if resolution is not None:
        row["resolution"] = resolution
    return row


class LoadCachedRowsTest(unittest.TestCase):
    CACHE_PATH = pathlib.Path("cache.json")

    def setUp(self):
        self.cfg = qb.BenchConfig(distances=(0.5,), qualities=(70,))
        self.sources = [cp.PngSource(pathlib.Path("a.png"), "2160p")]

    def test_skips_cujpegxl_and_round_trips_fields(self):
        rows = [
            _row_dict("a.png", "cujpegxl", "d=0.5"),
            _row_dict("a.png", "libjxl", "d=0.5"),
            _row_dict("a.png", "nvjpeg", "q=70"),
        ]
        cache = qb.load_cached_rows(self.CACHE_PATH, rows, self.sources, self.cfg)
        self.assertEqual(
            set(cache),
            {("2160p", "a.png", "libjxl", "d=0.5"), ("2160p", "a.png", "nvjpeg", "q=70")},
        )
        self.assertEqual(
            cache[("2160p", "a.png", "libjxl", "d=0.5")],
            qb.Row(
                image="a.png",
                resolution="2160p",
                codec="libjxl",
                param="d=0.5",
                coded_bytes=1_000,
                bpp=1.0,
                ratio=8.0,
                psnr=40.0,
                psnr_y=41.0,
                ms_ssim=0.99,
                butteraugli=1.0,
                ssimulacra2=90.0,
            ),
        )

    def test_keys_on_resolution(self):
        rows = [
            _row_dict("a.png", "libjxl", "d=0.5"),
            _row_dict("a.png", "libjxl", "d=0.5", resolution="1080p"),
            _row_dict("a.png", "nvjpeg", "q=70", resolution="1080p"),
        ]
        cache = qb.load_cached_rows(self.CACHE_PATH, rows,
                                     [cp.PngSource(pathlib.Path("a.png"), "1080p")], self.cfg)
        self.assertEqual(
            set(cache),
            {
                ("2160p", "a.png", "libjxl", "d=0.5"),
                ("1080p", "a.png", "libjxl", "d=0.5"),
                ("1080p", "a.png", "nvjpeg", "q=70"),
            },
        )

    def test_rejects_rows_with_missing_fields(self):
        rows = [
            _row_dict("a.png", "libjxl", "d=0.5", resolution=None),
            _row_dict("a.png", "nvjpeg", "q=70"),
        ]
        with self.assertRaises(ValueError) as ctx:
            qb.load_cached_rows(self.CACHE_PATH, rows, self.sources, self.cfg)
        self.assertIn("no resolution", str(ctx.exception))
        self.assertIn("a.png libjxl d=0.5", str(ctx.exception))

    def test_rejects_cache_missing_requested_entries(self):
        rows = [
            _row_dict("a.png", "libjxl", "d=0.5"),
            _row_dict("a.png", "nvjpeg", "q=70"),
        ]
        cfg = qb.BenchConfig(distances=(0.5, 1.0), qualities=(70,))
        with self.assertRaises(ValueError) as ctx:
            qb.load_cached_rows(self.CACHE_PATH, rows, self.sources, cfg)
        self.assertIn("d=1.0", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            qb.load_cached_rows(self.CACHE_PATH, rows,
                                 [cp.PngSource(pathlib.Path("b.png"), "2160p")], cfg)
        self.assertIn("b.png", str(ctx.exception))

    def test_rejects_cache_lacking_requested_resolution(self):
        rows = [
            _row_dict("a.png", "libjxl", "d=0.5"),
            _row_dict("a.png", "nvjpeg", "q=70", resolution="1080p"),
        ]
        with self.assertRaises(ValueError) as ctx:
            qb.load_cached_rows(self.CACHE_PATH, rows, self.sources, self.cfg)
        self.assertIn("2160p a.png nvjpeg q=70", str(ctx.exception))


class FileCujpegxlTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = pathlib.Path(self._tmp.name)
        self.source = cp.PngSource(self.tmp / "a.png", "2160p")
        self.frame = cp.Nv12Frame(b"", 0, 0, cp.Colour())

    def test_reads_the_file_named_by_image_resolution_and_distance(self):
        (self.tmp / "a_2160p_d=0.5.jxl").write_bytes(b"half")
        (self.tmp / "a_2160p_d=1.0.jxl").write_bytes(b"one")
        read = qb.file_cujpegxl(self.tmp, [self.source], (0.5, 1.0))
        self.assertEqual(read(self.source, self.frame, 0.5), b"half")
        self.assertEqual(read(self.source, self.frame, 1.0), b"one")

    def test_names_sequence_frames_by_index(self):
        source = cp.YuvSource(self.tmp / "seq.yuv", 7, 2, 2, cp.Colour())
        (self.tmp / "seq_f7_native_d=1.0.jxl").write_bytes(b"seven")
        read = qb.file_cujpegxl(self.tmp, [source], (1.0,))
        self.assertEqual(read(source, self.frame, 1.0), b"seven")

    def test_rejects_directory_missing_requested_files(self):
        (self.tmp / "a_2160p_d=0.5.jxl").write_bytes(b"half")
        with self.assertRaises(FileNotFoundError) as ctx:
            qb.file_cujpegxl(self.tmp, [self.source], (0.5, 1.0))
        self.assertIn("a_2160p_d=1.0.jxl", str(ctx.exception))


class BenchImagesTest(unittest.TestCase):
    def test_matches_in_process_scoring_in_frame_order(self):
        from PIL import Image

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp = pathlib.Path(tmp_dir.name)
        rung = cp.rung_by_name("720p")
        cfg = qb.BenchConfig(distances=(1.0, 4.0), qualities=(80,))

        # Three frames with one worker exceed the in-flight bound of two images.
        frames = [tmp / f"frame{i}.png" for i in range(3)]
        cached: dict[tuple[str, str, str, str], qb.Row] = {}
        expected: list[qb.Row] = []
        for index, frame in enumerate(frames):
            rgb = np.roll(_gradient(cp.FULL_4K_WIDTH, cp.FULL_4K_HEIGHT), 97 * index, axis=1)
            Image.fromarray(rgb).save(frame)
            nv12 = cp.rgb_to_nv12(cp.box_downscale(rgb, rung.factor))
            reference = cp.nv12_to_rgb(nv12, rung.width, rung.height)
            encoded = []
            for distance in cfg.distances:
                jxl = pylibjxl.encode(reference, distance)
                (tmp / f"{frame.stem}_{rung.name}_d={distance}.jxl").write_bytes(jxl)
                encoded.append(qb.Encoded("cujpegxl", f"d={distance}", jxl))
            job = qb.ImageJob(frame.name, rung.name, rung.width, rung.height, cp.Colour(),
                              reference, encoded)
            expected.extend(qb.score_image(job, qb.decode_image(job), cfg.device))
            for codec, param in [("libjxl", "d=1.0"), ("libjxl", "d=4.0"), ("nvjpeg", "q=80")]:
                row = qb.Row(**_row_dict(frame.name, codec, param, rung.name))
                cached[(rung.name, frame.name, codec, param)] = row
                expected.append(row)

        sources = [cp.PngSource(frame, rung.name) for frame in frames]
        cujpegxl = qb.file_cujpegxl(tmp, sources, cfg.distances)
        for jobs in (1, 2):
            with self.subTest(jobs=jobs):
                self.assertEqual(
                    qb.bench_images(sources, cfg, cujpegxl, cached, jobs), expected)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(255.0**2 / np.mean((a.astype(np.float64) - b) ** 2)))


class ColourTest(unittest.TestCase):
    def test_reference_follows_the_encoders_reading_of_the_colour(self):
        # Odd dimensions; random chroma makes every colour description read
        # the samples differently.
        width, height = 259, 45
        y, x = np.mgrid[0:height, 0:width]
        luma = (60 + x // 2 + y).astype(np.uint8)
        chroma = np.random.default_rng(0).integers(
            40, 216, ((height + 1) // 2, 2 * ((width + 1) // 2)), dtype=np.uint8)
        data = luma.tobytes() + chroma.tobytes()
        colours = [cp.Colour(), cp.Colour(siting="left"), cp.Colour("bt601", "limited")]
        references = {c: cp.Nv12Frame(data, width, height, c).rgb() for c in colours}
        encode = qb.device_cujpegxl(device=0)
        for colour in colours:
            with self.subTest(colour=colour):
                frame = cp.Nv12Frame(data, width, height, colour)
                decoded = pylibjxl.decode(encode(None, frame, 0.5))
                matching = _psnr(decoded, references[colour])
                for other in colours:
                    if other != colour:
                        self.assertGreater(matching, _psnr(decoded, references[other]) + 1.0)


class SequenceTest(unittest.TestCase):
    def test_scores_odd_sized_sequence_frames_with_every_codec(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        path = pathlib.Path(tmp_dir.name) / "seq.yuv"
        width, height = 259, 45
        y, x = np.mgrid[0:height, 0:width]
        chroma_y, chroma_x = np.mgrid[0:(height + 1) // 2, 0:(width + 1) // 2]
        path.write_bytes(b"".join(
            plane.astype(np.uint8).tobytes()
            for shift in (0, 40)
            for plane in (40 + shift + x // 2 + y, 100 + chroma_x // 4, 150 - chroma_y)))
        sources = cp.yuv_sources([path], width, height, 0, 2, cp.Colour(range="limited"))
        cfg = qb.BenchConfig(distances=(1.0,), qualities=(90,))

        rows = qb.bench_images(sources, cfg, qb.device_cujpegxl(cfg.device), None, jobs=1)

        self.assertEqual(
            [(r.image, r.resolution, r.codec, r.param) for r in rows],
            [(image, "native", codec, param)
             for image in ("seq_f0", "seq_f1")
             for codec, param in (("cujpegxl", "d=1.0"), ("libjxl", "d=1.0"),
                                  ("nvjpeg", "q=90"))])
        for row in rows:
            self.assertGreater(row.psnr, 35.0, row)

if __name__ == "__main__":
    unittest.main()
