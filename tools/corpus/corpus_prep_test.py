# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import pathlib
import tempfile
import unittest

import numpy as np
from PIL import Image

import corpus_prep as cp


class CorpusPrepTest(unittest.TestCase):
    def test_box_downscale_averages_block(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        rgb[0, 0] = [0, 0, 0]
        rgb[0, 1] = [10, 10, 10]
        rgb[1, 0] = [20, 20, 20]
        rgb[1, 1] = [30, 30, 30]
        scaled = cp.box_downscale(rgb, 2)
        self.assertEqual(scaled.shape, (1, 1, 3))
        self.assertEqual(scaled[0, 0, 0], 15)

    def test_downscale_factor_one_is_identity(self):
        rgb = (np.arange(2 * 2 * 3).reshape(2, 2, 3) % 256).astype(np.uint8)
        np.testing.assert_array_equal(cp.box_downscale(rgb, 1), rgb)

    def test_rgb_to_nv12_pure_red(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        rgb[:] = [255, 0, 0]
        nv12 = cp.rgb_to_nv12(rgb)
        # Y plane (4 bytes) + one interleaved Cb/Cr pair.
        self.assertEqual(len(nv12), 2 * 2 + 2)
        self.assertEqual(nv12[0], 54)
        self.assertEqual(nv12[4], 99)
        self.assertEqual(nv12[5], 255)

    def test_nv12_size_matches_geometry(self):
        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        nv12 = cp.rgb_to_nv12(rgb)
        self.assertEqual(len(nv12), 4 * 6 + (4 // 2) * 6)

    def test_ladder_geometry(self):
        self.assertEqual([r.width for r in cp.LADDER], [3840, 1920, 1280])
        self.assertEqual([r.height for r in cp.LADDER], [2160, 1080, 720])

    def test_rung_by_name(self):
        self.assertEqual(cp.rung_by_name("1080p").factor, 2)
        with self.assertRaises(ValueError):
            cp.rung_by_name("540p")

    def test_rgb_to_nv12_averages_the_pixels_of_blocks_cut_by_odd_edges(self):
        rgb = (np.arange(3 * 3 * 3).reshape(3, 3, 3) * 9 % 256).astype(np.uint8)
        nv12 = cp.rgb_to_nv12(rgb)
        self.assertEqual(len(nv12), 3 * 3 + 2 * 2 * 2)
        cb = rgb.astype(np.float64) @ cp.RGB_TO_CB + 128.0
        chroma = np.frombuffer(nv12[9:], dtype=np.uint8).reshape(2, 4)
        self.assertEqual(chroma[0, 2], np.rint(cb[0:2, 2].mean()))
        self.assertEqual(chroma[1, 0], np.rint(cb[2, 0:2].mean()))
        self.assertEqual(chroma[1, 2], np.rint(cb[2, 2]))

    def test_nv12_to_rgb_round_trips_odd_sizes(self):
        rgb = np.full((3, 5, 3), [200, 40, 90], dtype=np.uint8)
        recon = cp.nv12_to_rgb(cp.rgb_to_nv12(rgb), 5, 3)
        self.assertEqual(recon.shape, (3, 5, 3))
        self.assertLessEqual(np.abs(recon.astype(int) - rgb).max(), 1)

    def test_siting_places_the_chroma_samples(self):
        # Grey luma and Cr, one row of two Cb samples.
        nv12 = bytes([128] * 8 + [100, 128, 160, 128])
        for siting, cb in (("center", (100, 115, 145, 160)), ("left", (100, 130, 160, 160))):
            with self.subTest(siting=siting):
                colour = cp.Colour(siting=siting)
                expected = cp.ycbcr_to_rgb(
                    np.array([[128.0, value, 128.0] for value in cb]), colour)
                np.testing.assert_array_equal(cp.nv12_to_rgb(nv12, 4, 2, colour)[0], expected)

    def test_limited_range_maps_nominal_black_and_white(self):
        rgb = cp.ycbcr_to_rgb(np.array([[16.0, 128.0, 128.0], [235.0, 128.0, 128.0]]),
                              cp.Colour(range="limited"))
        np.testing.assert_array_equal(rgb, [[0, 0, 0], [255, 255, 255]])

    def test_bt601_inverts_its_matrix(self):
        red = [0.299 * 255, -0.168736 * 255 + 128, 0.5 * 255 + 128]
        np.testing.assert_array_equal(
            cp.ycbcr_to_rgb(np.array([red]), cp.Colour(matrix="bt601")), [[255, 0, 0]])

    def test_colour_rejects_unknown_values(self):
        with self.assertRaises(ValueError):
            cp.Colour(range="studio")


class SourcesTest(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = pathlib.Path(tmp_dir.name)

    def _png(self, name: str, image: Image.Image) -> pathlib.Path:
        path = self.tmp / name
        image.save(path)
        return path

    def test_native_png_keeps_its_size(self):
        rgb = np.zeros((3, 5, 3), dtype=np.uint8)
        frame = cp.PngSource(self._png("a.png", Image.fromarray(rgb)), cp.NATIVE).load()
        self.assertEqual((frame.width, frame.height), (5, 3))
        self.assertEqual(frame.data, cp.rgb_to_nv12(rgb))

    def test_rung_master_must_be_4k(self):
        path = self._png("a.png", Image.new("RGB", (96, 54)))
        with self.assertRaises(ValueError) as ctx:
            cp.PngSource(path, "1080p").load()
        self.assertIn("96x54", str(ctx.exception))

    def test_load_rgb_rejects_transparent_and_deep_images(self):
        transparent = self._png("t.png", Image.new("RGBA", (2, 2), (0, 0, 0, 254)))
        deep = self._png("d.png", Image.new("I;16", (2, 2)))
        for path in (transparent, deep):
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                cp.load_rgb(path)
        opaque = self._png("o.png", Image.new("RGBA", (2, 2), (1, 2, 3, 255)))
        np.testing.assert_array_equal(cp.load_rgb(opaque), np.full((2, 2, 3), [1, 2, 3]))

    def test_yuv_source_interleaves_the_chroma_of_its_frame(self):
        # 3x3 I420 frames: 9 luma bytes, then 2x2 Cb and 2x2 Cr.
        path = self.tmp / "seq.yuv"
        path.write_bytes(bytes(range(17)) + bytes(range(100, 117)))
        colour = cp.Colour(matrix="bt601")
        [source] = cp.yuv_sources([path], 3, 3, 1, 1, colour)
        self.assertEqual(source.name, "seq_f1")
        self.assertEqual(source.resolution, cp.NATIVE)
        frame = source.load()
        self.assertEqual(frame.data, bytes([*range(100, 109), 109, 113, 110, 114, 111, 115,
                                            112, 116]))
        self.assertEqual((frame.width, frame.height, frame.colour), (3, 3, colour))

    def test_1080p_sequence_frames_average_the_planes(self):
        rng = np.random.default_rng(0)
        luma = rng.integers(0, 256, (2160, 3840), dtype=np.uint8)
        cb, cr = rng.integers(0, 256, (2, 1080, 1920), dtype=np.uint8)
        path = self.tmp / "seq.yuv"
        path.write_bytes(luma.tobytes() + cb.tobytes() + cr.tobytes())

        def halved(plane, left, right):
            # In integers, with weights in quarters (left + right = 4) and each
            # vertical pair weighted equally: the sum has a denominator of 8.
            p = plane.astype(np.int64)
            pairs = p[0::2] + p[1::2]
            total = left * pairs[:, 0::2] + right * pairs[:, 1::2]
            quotient, remainder = total // 8, total % 8
            return quotient + ((remainder > 4) | ((remainder == 4) & (quotient % 2 == 1)))

        for siting, weights in (("center", (2, 2)), ("left", (3, 1))):
            with self.subTest(siting=siting):
                colour = cp.Colour(range="limited", siting=siting)
                [source] = cp.yuv_sources([path], 3840, 2160, 0, 1, colour, "1080p")
                frame = source.load()
                self.assertEqual((frame.width, frame.height, frame.colour), (1920, 1080, colour))
                samples = np.frombuffer(frame.data, dtype=np.uint8)
                chroma = samples[1920 * 1080:].reshape(540, 960, 2)
                np.testing.assert_array_equal(samples[:1920 * 1080].reshape(1080, 1920),
                                              halved(luma, 2, 2))
                np.testing.assert_array_equal(chroma[..., 0], halved(cb, *weights))
                np.testing.assert_array_equal(chroma[..., 1], halved(cr, *weights))

    def test_yuv_sources_reject_undefined_downscales(self):
        for dims, resolution in (((3840, 2160), "720p"), ((1920, 1080), "1080p")):
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                cp.YuvSource(self.tmp / "seq.yuv", 0, *dims, cp.Colour(), resolution)

    def test_yuv_sources_need_distinct_names(self):
        paths = [self.tmp / "a" / "seq.yuv", self.tmp / "b" / "seq.yuv"]
        with self.assertRaises(ValueError):
            cp.yuv_sources(paths, 3, 3, 0, 1, cp.Colour())

    def test_yuv_sources_need_whole_frames(self):
        path = self.tmp / "seq.yuv"
        path.write_bytes(bytes(2 * 17))
        with self.assertRaises(ValueError):
            cp.yuv_sources([path], 4, 3, 0, 1, cp.Colour())
        with self.assertRaises(ValueError):
            cp.yuv_sources([path], 3, 3, 1, 2, cp.Colour())
        self.assertEqual(len(cp.yuv_sources([path], 3, 3, 0, 2, cp.Colour())), 2)


if __name__ == "__main__":
    unittest.main()
