# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import unittest

import cujpegxl


class CujpegxlTest(unittest.TestCase):
    def test_api_version(self):
        self.assertEqual(cujpegxl.api_version(), 5)
        self.assertEqual(cujpegxl.API_VERSION, 5)

    def test_encoder_api_is_exposed(self):
        for name in ("configure", "submit", "receive", "encode", "close", "pipeline_depth",
                     "in_flight", "__enter__", "__exit__"):
            self.assertTrue(hasattr(cujpegxl.Encoder, name), name)


if __name__ == "__main__":
    unittest.main()
