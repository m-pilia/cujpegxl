# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import json
import pathlib
import re
import subprocess
import sys
import unittest

_WHEEL = pathlib.Path(sys.argv.pop(1)).resolve()


class WheelTest(unittest.TestCase):
    def test_complies_with_manylinux_2_28(self):
        report = json.loads(
            subprocess.run(
                [sys.executable, "-m", "auditwheel", "show", "--json", str(_WHEEL)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )

        # The overall tag is the most compatible one the wheel satisfies.
        tag = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", report["overall_tag"])
        self.assertIsNotNone(tag, report["overall_tag"])
        self.assertLessEqual((int(tag[1]), int(tag[2])), (2, 28))


if __name__ == "__main__":
    unittest.main()
