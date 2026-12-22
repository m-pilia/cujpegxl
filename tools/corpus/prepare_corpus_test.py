# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import hashlib
import io
import json
import pathlib
import tempfile
import unittest

import numpy as np
from PIL import Image

import corpus_prep as cp
import prepare_corpus


class PrepareCorpusTest(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = pathlib.Path(tmp_dir.name)
        self.out = self.tmp / "out"
        self.sequence = self.tmp / "seq.yuv"
        self.sequence.write_bytes(bytes(range(2 * 17)))

    def _prepare(self, *argv: str) -> list[dict]:
        document = self.tmp / "run.json"
        self.assertEqual(prepare_corpus.main(
            [*argv, "--out-dir", str(self.out), "--output", str(document)]), 0)
        rows = json.loads(document.read_text())["rows"]
        for row in rows:
            data = (self.out / row["file"]).read_bytes()
            self.assertEqual((row["bytes"], row["sha256"]),
                             (len(data), hashlib.sha256(data).hexdigest()))
        return rows

    def test_image_in_every_format(self):
        rgb = np.random.default_rng(0).integers(0, 256, (3, 5, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(self.tmp / "a.png")
        rows = self._prepare("--data-dir", str(self.tmp), "--resolution", "native",
                             "--formats", "nv12", "rgb", "original-rgb")
        frame = cp.PngSource(self.tmp / "a.png", cp.NATIVE).load()
        self.assertEqual({row["file"]: (self.out / row["file"]).read_bytes() for row in rows},
                         {"a_native.nv12": frame.data,
                          "a_native.rgb": frame.rgb().tobytes(),
                          "a_native_original.rgb": rgb.tobytes()})
        self.assertEqual([(row["source"], row["width"], row["height"]) for row in rows],
                         [("a.png", 5, 3)] * 3)

    def test_sequence_frames_keep_their_colour_description(self):
        rows = self._prepare("--yuv", str(self.sequence), "--dims", "3x3", "--frames", "0", "2",
                             "--range", "limited", "--siting", "left")
        self.assertEqual([row["file"] for row in rows],
                         ["seq_f0_native.nv12", "seq_f1_native.nv12"])
        for row in rows:
            self.assertEqual((row["matrix"], row["range"], row["siting"]),
                             ("bt709", "limited", "left"))

    def test_sequences_have_no_original_rgb(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self._prepare("--yuv", str(self.sequence), "--dims", "3x3", "--frames", "0", "1",
                          "--formats", "original-rgb")


if __name__ == "__main__":
    unittest.main()
