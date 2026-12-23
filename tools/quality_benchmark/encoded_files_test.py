# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import json
import pathlib
import tempfile
import unittest

import corpus_prep as cp
import encoded_files


class EncodedFilesTest(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.dir = pathlib.Path(tmp_dir.name) / "encoded"
        self.document = self.dir / encoded_files.DOCUMENT_NAME
        source = cp.YuvSource(pathlib.Path("seq.yuv"), 7, 2, 2, cp.Colour())
        frame = cp.Nv12Frame(bytes(6), 2, 2, cp.Colour())
        writer = encoded_files.EncodedFileWriter(self.dir)
        index = writer.add_input(source, frame, "nv12", frame.data)
        self.name = writer.save(index, "libjxl", {"effort": 3, "distance": 1.0}, ".jxl", b"coded")
        writer.write_document({"tool": "test", "host": "machine", "dataset": {"name": "frames"}})

    def test_reads_back_what_was_written(self):
        metadata, [file] = encoded_files.read_document(self.document)
        self.assertEqual(metadata["dataset"]["name"], "frames")
        self.assertEqual(self.name, "seq_f7_native_libjxl_distance=1.0_effort=3.jxl")
        self.assertEqual(file.path, self.dir / self.name)
        self.assertEqual((file.codec, file.settings, file.platform, list(file.frames)),
                         ("libjxl", {"distance": 1.0, "effort": 3}, "machine",
                          ["seq_f7_native.nv12"]))
        self.assertEqual(file.read(), b"coded")
        self.assertEqual(file.coded_bytes, 5)
        file.check_input("seq_f7_native.nv12", encoded_files.sha256(bytes(6)))
        with self.assertRaises(ValueError):
            file.check_input("seq_f7_native.nv12", encoded_files.sha256(bytes(5)))

    def test_rejects_altered_files(self):
        (self.dir / self.name).write_bytes(b"other")
        _, [file] = encoded_files.read_document(self.document)
        with self.assertRaisesRegex(ValueError, self.name):
            file.read()

    def test_rejects_missing_files(self):
        (self.dir / self.name).unlink()
        with self.assertRaisesRegex(FileNotFoundError, self.name):
            encoded_files.read_document(self.document)

    def test_rejects_documents_of_timed_runs(self):
        document = json.loads(self.document.read_text())
        document["rows"] = [{"codec": "libjxl", "mean_us": 1.0}]
        self.document.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "no saved files"):
            encoded_files.read_document(self.document)

    def test_does_not_overwrite_another_run(self):
        with self.assertRaises(FileExistsError):
            encoded_files.EncodedFileWriter(self.dir)


if __name__ == "__main__":
    unittest.main()
