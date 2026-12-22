# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import contextlib
import io
import pathlib
import tempfile
import unittest

from PIL import Image

import corpus_prep as cp
import dataset_input


def _dataset(argv: list[str]) -> dataset_input.Dataset:
    parser = argparse.ArgumentParser()
    dataset_input.add_arguments(parser, "--resolution")
    return dataset_input.from_args(parser, parser.parse_args(argv))


class DatasetInputTest(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = pathlib.Path(tmp_dir.name)
        self.sequence = self.tmp / "seq.yuv"
        self.sequence.write_bytes(bytes(3 * 17))

    def assert_rejected(self, argv: list[str]) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            _dataset(argv)

    def test_png_directory_at_a_resolution(self):
        Image.new("RGB", (5, 3)).save(self.tmp / "a.png")
        dataset = _dataset(["--data-dir", str(self.tmp), "--resolution", "native"])
        self.assertEqual(dataset.sources, [cp.PngSource(self.tmp / "a.png", cp.NATIVE)])
        self.assertEqual([entry["path"] for entry in dataset.metadata["files"]],
                         [str(self.tmp / "a.png")])

    def test_sequence_frames_and_their_description(self):
        dataset = _dataset(["--yuv", str(self.sequence), "--dims", "3x3", "--frames", "1", "2",
                            "--range", "limited", "--siting", "left"])
        colour = cp.Colour(range="limited", siting="left")
        self.assertEqual(dataset.sources, [cp.YuvSource(self.sequence, index, 3, 3, colour)
                                           for index in (1, 2)])
        self.assertEqual(dataset.metadata["sequence"],
                         {"width": 3, "height": 3, "first_frame": 1, "frame_count": 2,
                          "matrix": "bt709", "range": "limited", "siting": "left"})

    def test_sequence_downscaled_to_a_rung(self):
        frame_bytes = cp.yuv420_frame_bytes(3840, 2160)
        with self.sequence.open("wb") as handle:
            handle.truncate(frame_bytes)
        dataset = _dataset(["--yuv", str(self.sequence), "--dims", "3840x2160",
                            "--frames", "0", "1", "--resolution", "1080p"])
        self.assertEqual([source.resolution for source in dataset.sources], ["1080p"])

    def test_rejects_conflicting_or_incomplete_arguments(self):
        sequence = ["--yuv", str(self.sequence), "--dims", "3x3", "--frames", "0", "1"]
        for argv in (["--matrix", "bt601"],
                     [*sequence, "--resolution", "2160p"],
                     [*sequence, "--resolution", "1080p"],
                     [*sequence, "--data-dir", str(self.tmp)],
                     ["--yuv", str(self.sequence), "--dims", "3x3"],
                     ["--yuv", str(self.sequence), "--dims", "3x3", "--frames", "2", "2"],
                     ["--yuv", str(self.sequence), "--dims", "0x3", "--frames", "0", "1"]):
            with self.subTest(argv=argv):
                self.assert_rejected(argv)


if __name__ == "__main__":
    unittest.main()
