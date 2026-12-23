# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the quality benchmark helpers and its metric contract.

The codec encode paths (cujpegxl, nvJPEG, nvJPEG2000, NVENC) are not tested for their own
sake here.
"""

from __future__ import annotations

import dataclasses
import io
import itertools
import pathlib
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

import corpus_prep as cp
import encoded_files
import pygpumetrics
import pylibjpeg
import pylibjxl
import pynvdec
import pynvjpeg
import pynvjpeg2000

import quality_benchmark as qb

ENCODE_BENCH = pathlib.Path("tools/benchmark/encode_bench")
RGB_BENCH = pathlib.Path("tools/benchmark/rgb_bench")


def _save_encodes(bench: pathlib.Path, inputs: list[pathlib.Path], width: int, height: int,
                  save_dir: pathlib.Path, *args: str) -> list[encoded_files.EncodedFile]:
    """Encode raw `inputs` with a benchmark program; returns the files it saved."""
    save_dir.mkdir(exist_ok=True)
    document = save_dir / f"{'_'.join(args)}.json"
    subprocess.run([bench, f"--dims={width}x{height}", f"--save-dir={save_dir}",
                    f"--output={document}", *args, *inputs], check=True, stderr=subprocess.PIPE,
                   text=True)
    return encoded_files.read_document(document)[1]


def _decode_files(sources: list[cp.Source],
                  files: list[encoded_files.EncodedFile]) -> list[np.ndarray]:
    """The RGB of files that the GPU decodes."""
    return [qb.planes_to_rgb(planes, sources[0].colour, device=0)
            for job in qb.file_jobs(sources, files)
            for _, decoded in qb.decode_files(
                job, (qb.load_frame(source, job.reference_format, []) for source in job.sources),
                device=0)
            for planes in decoded]


def _decode_jpeg(jpeg: bytes, colour: cp.Colour) -> np.ndarray:
    return qb.planes_to_rgb(pylibjpeg.decode_420(jpeg), colour, device=0)


def _edge_sequence(path: pathlib.Path, width: int, height: int, frames: int,
                   colour: cp.Colour) -> list[cp.Source]:
    """A sequence of a vertical edge between flat areas, whose samples change by frame."""
    def edge(plane_height: int, plane_width: int, left: int, right: int) -> bytes:
        columns = np.where(np.arange(plane_width) < plane_width // 2, left, right)
        return np.broadcast_to(columns, (plane_height, plane_width)).astype(np.uint8).tobytes()

    chroma = ((height + 1) // 2, (width + 1) // 2)
    path.write_bytes(b"".join(
        edge(height, width, 60 + i, 190 - i) + edge(*chroma, 100 + i, 150) + edge(*chroma, 170, 90)
        for i in range(frames)))
    return cp.yuv_sources([path], width, height, 0, frames, colour)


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


class FrameRgbTest(unittest.TestCase):
    def test_equals_the_conversion_of_the_corpus(self) -> None:
        rng = np.random.default_rng(0)
        for width, height in ((1024, 512), (259, 45), (1, 1)):
            nv12 = rng.integers(0, 256, cp.yuv420_frame_bytes(width, height), dtype=np.uint8)
            for colour in itertools.starmap(
                    cp.Colour, itertools.product(cp.MATRICES, cp.RANGES, cp.SITINGS)):
                with self.subTest(width=width, height=height, colour=colour):
                    frame = cp.Nv12Frame(nv12.tobytes(), width, height, colour)
                    np.testing.assert_array_equal(qb.frame_rgb(frame, device=0), frame.rgb())

    def test_rejects_chroma_of_other_dimensions(self) -> None:
        luma, chroma = np.zeros((4, 4), np.uint8), np.zeros((2, 2), np.uint8)
        with self.assertRaisesRegex(ValueError, "half the luma"):
            qb.planes_to_rgb((luma, chroma, chroma[:1]), cp.Colour(), device=0)


class DecodeJpegTest(unittest.TestCase):
    def test_lossless_signal_reproduces_the_reference(self) -> None:
        # At quality 100 a block of equal samples passes through JPEG unchanged.
        rng = np.random.default_rng(0)

        def blocks(height: int, width: int) -> np.ndarray:
            values = rng.integers(0, 256, ((height + 7) // 8, (width + 7) // 8), dtype=np.uint8)
            return values.repeat(8, axis=0).repeat(8, axis=1)[:height, :width]

        for width, height in ((256, 128), (259, 45)):
            chroma = ((height + 1) // 2, (width + 1) // 2)
            nv12 = cp.nv12_bytes(blocks(height, width), blocks(*chroma), blocks(*chroma))
            jpeg = pynvjpeg.encode(np.frombuffer(nv12, dtype=np.uint8), width, height, 100)
            for colour in (cp.Colour(), cp.Colour("bt601", "limited", "left")):
                with self.subTest(width=width, height=height, colour=colour):
                    np.testing.assert_array_equal(
                        _decode_jpeg(jpeg, colour),
                        cp.Nv12Frame(nv12, width, height, colour).rgb())

    def test_rejects_other_chroma_subsampling(self) -> None:
        buffer = io.BytesIO()
        Image.fromarray(_gradient(64, 64)).save(buffer, "JPEG", subsampling=0)
        with self.assertRaisesRegex(ValueError, "not 4:2:0"):
            _decode_jpeg(buffer.getvalue(), cp.Colour())

    def test_rejects_truncated_files(self) -> None:
        nv12 = np.frombuffer(cp.rgb_to_nv12(_gradient(64, 64)), dtype=np.uint8)
        jpeg = pynvjpeg.encode(nv12, 64, 64, 90)
        with self.assertRaisesRegex(RuntimeError, "corrupt"):
            _decode_jpeg(jpeg[:-100], cp.Colour())


    def test_huffman_tables_change_the_size_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = pathlib.Path(tmp_dir)
            raw = tmp / "gradient.nv12"
            raw.write_bytes(cp.rgb_to_nv12(_gradient(320, 192)))
            default, optimized = (
                _save_encodes(ENCODE_BENCH, [raw], 320, 192, tmp / "saved", "--codec=nvjpeg",
                              "--quality=80", f"--huffman={tables}")[0].read()
                for tables in ("default", "optimized"))
        self.assertLess(len(optimized), len(default))
        np.testing.assert_array_equal(_decode_jpeg(optimized, cp.Colour()),
                                      _decode_jpeg(default, cp.Colour()))


class DecodeJpeg2000Test(unittest.TestCase):
    def setUp(self) -> None:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = pathlib.Path(tmp_dir.name)

    def _encode(self, source: cp.Source) -> list[encoded_files.EncodedFile]:
        frame = source.load()
        raw = self.tmp / cp.frame_file_name(source, "nv12")
        raw.write_bytes(frame.data)
        return _save_encodes(ENCODE_BENCH, [raw], frame.width, frame.height, self.tmp / "saved",
                             "--codec=nvjpeg2000", "--quality=100")

    def _edge_source(self, width: int, height: int, colour: cp.Colour) -> cp.Source:
        path = self.tmp / f"edge_{width}x{height}_{colour.matrix}.yuv"
        [source] = _edge_sequence(path, width, height, 1, colour)
        return source

    def test_lossless_signal_reproduces_the_reference(self) -> None:
        # At quality 100 a vertical edge passes through the irreversible
        # transform unchanged.
        for width, height in ((256, 128), (259, 45)):
            for colour in (cp.Colour(), cp.Colour("bt601", "limited", "left")):
                with self.subTest(width=width, height=height, colour=colour):
                    source = self._edge_source(width, height, colour)
                    [decoded] = _decode_files([source], self._encode(source))
                    np.testing.assert_array_equal(decoded, source.load().rgb())

    def test_scores_files_saved_by_the_benchmark_program(self) -> None:
        path = self.tmp / "gradient.png"
        Image.fromarray(_gradient(259, 181)).save(path)
        source = cp.PngSource(path, cp.NATIVE)
        [row] = qb.score_files(qb.file_jobs([source], self._encode(source)), qb.BenchConfig(),
                               jobs=1)
        self.assertEqual((row.codec, row.param, row.effort), ("nvjpeg2000", "q=100", None))
        self.assertGreater(row.psnr_y, 45.0)

    def test_rejects_truncated_files(self) -> None:
        [file] = self._encode(self._edge_source(256, 128, cp.Colour()))
        with self.assertRaisesRegex(RuntimeError, "StreamParse"):
            pynvjpeg2000.decode_420(file.read()[:-100])


class DecodeVideoTest(unittest.TestCase):
    CODECS = {"nvenc-hevc": "hevc", "nvenc-av1": "av1"}
    MIN_QP = {"nvenc-hevc": 0, "nvenc-av1": 1}

    def setUp(self) -> None:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = pathlib.Path(tmp_dir.name)

    def _encode(self, sources: list[cp.Source], codec: str, qp: int,
                *args: str) -> list[encoded_files.EncodedFile]:
        """Skips the test if the GPU has no encoder for `codec`."""
        raw = []
        for source in sources:
            path, frame = cp.write_nv12(source, self.tmp)
            raw.append(path)
        try:
            return _save_encodes(ENCODE_BENCH, raw, frame.width, frame.height, self.tmp / "saved",
                                 f"--codec={codec}", f"--qp={qp}", *args)
        except subprocess.CalledProcessError as error:
            if "this GPU has no" in error.stderr:
                self.skipTest(error.stderr.splitlines()[-1])
            raise

    def _test_lossless_signal(self, codec: str) -> None:
        # At the least QP an edge between two transform blocks passes through unchanged. The
        # decoder crops the second size, which is not a multiple of 16.
        for width, height in ((256, 192), (384, 216)):
            for colour in (cp.Colour(), cp.Colour("bt601", "limited", "left")):
                sources = _edge_sequence(
                    self.tmp / f"edge_{width}x{height}_{colour.matrix}.yuv", width, height, 3,
                    colour)
                for mode in ("intra", "inter"):
                    with self.subTest(width=width, height=height, colour=colour, mode=mode):
                        files = self._encode(sources, codec, self.MIN_QP[codec], f"--mode={mode}")
                        self.assertEqual(len(files), 3 if mode == "intra" else 1)
                        for source, decoded in zip(sources, _decode_files(sources, files),
                                                   strict=True):
                            np.testing.assert_array_equal(decoded, source.load().rgb())

    def test_lossless_hevc_signal_reproduces_the_reference(self) -> None:
        self._test_lossless_signal("nvenc-hevc")

    def test_lossless_av1_signal_reproduces_the_reference(self) -> None:
        self._test_lossless_signal("nvenc-av1")

    def _gradient_sources(self, frames: int) -> list[cp.Source]:
        sources = []
        for index in range(frames):
            path = self.tmp / f"gradient{index}.png"
            Image.fromarray(np.roll(_gradient(320, 192), 4 * index, axis=1)).save(path)
            sources.append(cp.PngSource(path, cp.NATIVE))
        return sources

    def _test_streams(self, codec: str) -> None:
        sources = self._gradient_sources(3)
        [stream] = self._encode(sources, codec, 20, "--mode=inter", "--preset=1")
        rows = qb.score_files(qb.file_jobs(sources, [stream]), qb.BenchConfig(), jobs=2)
        self.assertEqual([row.image for row in rows], [source.name for source in sources])
        for row in rows:
            self.assertEqual((row.codec, row.param, row.preset, row.mode, row.spatial_aq),
                             (codec, "qp=20", 1, "inter", False))
            self.assertEqual((row.frames, row.coded_bytes), (3, len(stream.read())))
            self.assertAlmostEqual(row.bpp, 8 * row.coded_bytes / (3 * 320 * 192))
            self.assertGreater(row.psnr_y, 35.0)

    def test_scores_every_frame_of_an_hevc_stream(self) -> None:
        self._test_streams("nvenc-hevc")

    def test_scores_every_frame_of_an_av1_stream(self) -> None:
        self._test_streams("nvenc-av1")

    def test_streams_scored_together_score_as_alone(self) -> None:
        sources = self._gradient_sources(3)
        streams = [file for qp in (20, 40)
                   for file in self._encode(sources, "nvenc-hevc", qp, "--mode=inter")]
        together = qb.score_files(qb.file_jobs(sources, streams), qb.BenchConfig(), jobs=2)
        alone = [qb.score_files(qb.file_jobs(sources, [stream]), qb.BenchConfig(), jobs=1)
                 for stream in streams]
        self.assertEqual(together, [row for rows in zip(*alone, strict=True) for row in rows])

    def _test_independent_streams(self, codec: str) -> None:
        first, second = self._gradient_sources(2)
        both = self._encode([first, second, second, first], codec, 30, "--mode=inter",
                            "--sequence-frames=2")
        [alone] = self._encode([second, first], codec, 30, "--mode=inter")
        self.assertEqual(both[1].sha256, alone.sha256)

    def test_hevc_streams_do_not_depend_on_the_streams_before(self) -> None:
        self._test_independent_streams("nvenc-hevc")

    def test_av1_streams_do_not_depend_on_the_streams_before(self) -> None:
        self._test_independent_streams("nvenc-av1")

    def _test_spatial_aq(self, codec: str) -> None:
        [source] = self._gradient_sources(1)
        [plain] = self._encode([source], codec, 30)
        [adaptive] = self._encode([source], codec, 30, "--spatial-aq")
        self.assertNotEqual(plain.sha256, adaptive.sha256)

    def test_spatial_aq_changes_the_hevc_encoding(self) -> None:
        self._test_spatial_aq("nvenc-hevc")

    def test_spatial_aq_changes_the_av1_encoding(self) -> None:
        self._test_spatial_aq("nvenc-av1")

    def _test_truncated(self, codec: str) -> None:
        [file] = self._encode(self._gradient_sources(1), codec, 20)
        with self.assertRaises(RuntimeError):
            list(pynvdec.Decoder(self.CODECS[codec], file.read()[:-100]))

    def test_rejects_truncated_hevc(self) -> None:
        self._test_truncated("nvenc-hevc")

    def test_rejects_truncated_av1(self) -> None:
        self._test_truncated("nvenc-av1")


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
    image: str, codec: str, param: str, resolution: str | None = "2160p", **fields
) -> dict:
    row = {
        "dataset": "images",
        "image": image,
        "reference": "rgb",
        "platform": "host",
        "codec": codec,
        "param": param,
        "effort": 7 if codec == "libjxl" else None,
        "file": None,
        "sha256": "0" * 64,
        "coded_bytes": 1_000,
        "bpp": 1.0,
        "ratio": 8.0,
        "psnr": 40.0,
        "psnr_y": 41.0,
        "ms_ssim": 0.99,
        "butteraugli": 1.0,
        "ssimulacra2": 90.0,
        "frames": 1,
        "preset": None,
        "mode": None,
        "spatial_aq": None,
    }
    if resolution is not None:
        row["resolution"] = resolution
    return row | fields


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
            {("2160p", "a.png", "libjxl", "d=0.5", 7), ("2160p", "a.png", "nvjpeg", "q=70", None)},
        )
        self.assertEqual(
            dataclasses.asdict(cache[("2160p", "a.png", "libjxl", "d=0.5", 7)]), rows[1])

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
                ("2160p", "a.png", "libjxl", "d=0.5", 7),
                ("1080p", "a.png", "libjxl", "d=0.5", 7),
                ("1080p", "a.png", "nvjpeg", "q=70", None),
            },
        )

    def test_distinguishes_efforts_and_references(self):
        wanted = _row_dict("a.png", "libjxl", "d=0.5")
        rows = [
            wanted,
            _row_dict("a.png", "libjxl", "d=0.5", effort=1),
            _row_dict("a.png", "libjxl", "d=0.5", reference="original-rgb"),
            _row_dict("a.png", "nvjpeg", "q=70"),
        ]
        cache = qb.load_cached_rows(self.CACHE_PATH, rows, self.sources, self.cfg)
        [key] = [key for key in qb.cache_keys(self.sources[0], self.cfg) if key[2] == "libjxl"]
        self.assertEqual(dataclasses.asdict(cache[key]), wanted)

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


class BenchImagesTest(unittest.TestCase):
    def test_matches_in_process_scoring_in_frame_order(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp = pathlib.Path(tmp_dir.name)
        cfg = qb.BenchConfig(distances=(1.0, 4.0), qualities=(80,))

        def encode(frame: cp.Nv12Frame, distance: float) -> bytes:
            return pylibjxl.encode(frame.rgb(), distance)

        # Three frames with one worker exceed the in-flight bound of two images.
        sources = []
        cached: dict[qb.CacheKey, qb.Row] = {}
        expected: list[qb.Row] = []
        for index in range(3):
            path = tmp / f"frame{index}.png"
            Image.fromarray(np.roll(_gradient(640, 360), 97 * index, axis=1)).save(path)
            source = cp.PngSource(path, cp.NATIVE)
            sources.append(source)
            job, bitstreams = qb.encode_image(source, source.load(), cfg, encode,
                                              encode_references=False)
            decoded = [pylibjxl.decode(data) for data in bitstreams]
            expected.extend(qb.score_image(job, decoded, cfg))
            for key in qb.cache_keys(source, cfg):
                resolution, image, codec, param, _ = key
                cached[key] = qb.Row(**_row_dict(image, codec, param, resolution))
                expected.append(cached[key])

        for jobs in (1, 2):
            with self.subTest(jobs=jobs):
                self.assertEqual(
                    qb.bench_images(sources, cfg, encode, cached, None, jobs), expected)


class EncodedFilesTest(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = pathlib.Path(tmp_dir.name)
        self.cfg = qb.BenchConfig(distances=(1.0,), qualities=(90,))
        self.sources = []
        for index in range(2):
            path = self.tmp / f"image{index}.png"
            Image.fromarray(np.roll(_gradient(259, 181), 31 * index, axis=1)).save(path)
            self.sources.append(cp.PngSource(path, cp.NATIVE))
        self.saved = self.tmp / "saved"

    def _score(self, sources: list[cp.Source]) -> list[qb.Row]:
        _, files = encoded_files.read_document(self.saved / encoded_files.DOCUMENT_NAME)
        return qb.score_files(qb.file_jobs(sources, files), self.cfg, jobs=2)

    def _bench_and_save(self) -> list[qb.Row]:
        writer = encoded_files.EncodedFileWriter(self.saved)
        rows = qb.bench_images(self.sources, self.cfg, qb.device_cujpegxl(self.cfg.device), None,
                               writer, jobs=2)
        writer.write_document({"tool": "test", "host": rows[0].platform,
                               "dataset": {"name": None}})
        return rows

    def test_saved_files_score_as_when_encoded(self):
        rows = self._bench_and_save()
        self.assertEqual({row.file for row in rows},
                         {path.name for path in self.saved.iterdir()}
                         - {encoded_files.DOCUMENT_NAME})
        self.assertEqual(self._score(self.sources), rows)

    def test_files_encoded_from_original_rgb_score_against_it(self):
        [source] = sources = self.sources[:1]
        original = source.original_rgb()
        frame = source.load()
        writer = encoded_files.EncodedFileWriter(self.saved)
        for frame_format in ("rgb", "original-rgb"):
            index = writer.add_input(source, frame, frame_format,
                                     cp.raw_frame(source, frame, frame_format))
            writer.save(index, "gjxl", {"distance": 0.5, "effort": 3}, ".jxl",
                        pylibjxl.encode(original, 0.5))
        writer.write_document({"tool": "test", "host": "other", "dataset": {"name": None}})
        rows = {row.reference: row for row in self._score(sources)}
        self.assertEqual({(row.platform, row.codec, row.effort) for row in rows.values()},
                         {("other", "gjxl", 3)})
        self.assertGreater(rows["original-rgb"].psnr, rows["rgb"].psnr + 1.0)

    def test_scores_files_saved_by_the_benchmark_program(self):
        [source] = sources = self.sources[:1]
        frame = source.load()
        raw = self.tmp / cp.frame_file_name(source, "rgb")
        raw.write_bytes(frame.rgb().tobytes())
        files = [file for codec in ("libjxl", "gjxl")
                 for file in _save_encodes(RGB_BENCH, [raw], frame.width, frame.height, self.saved,
                                           f"--codec={codec}", "--distance=1", "--effort=3")]
        rows = qb.score_files(qb.file_jobs(sources, files), self.cfg, jobs=1)
        self.assertEqual([(row.codec, row.effort, row.param) for row in rows],
                         [("libjxl", 3, "d=1.0"), ("gjxl", 3, "d=1.0")])
        for row in rows:
            self.assertGreater(row.ssimulacra2, 70.0, row)

    def test_rejects_images_without_files_and_files_without_images(self):
        self._bench_and_save()
        extra = cp.PngSource(self.tmp / "extra.png", cp.NATIVE)
        with self.assertRaisesRegex(ValueError, "no encoded files of: extra_native"):
            self._score([*self.sources, extra])
        with self.assertRaisesRegex(ValueError, "image1_native.nv12 is not in the dataset"):
            self._score(self.sources[:1])

    def test_rejects_files_encoded_from_other_pixels(self):
        self._bench_and_save()
        Image.fromarray(_gradient(259, 181)[::-1]).save(self.sources[1].path)
        with self.assertRaisesRegex(ValueError, "encoded from another image1_native"):
            self._score(self.sources)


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
                decoded = pylibjxl.decode(encode(frame, 0.5))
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

        rows = qb.bench_images(sources, cfg, qb.device_cujpegxl(cfg.device), None, None,
                               jobs=1)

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
