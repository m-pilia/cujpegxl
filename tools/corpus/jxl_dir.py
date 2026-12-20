# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Flat directory of externally encoded cujpegxl .jxl files.

Each file is named `<image>_<resolution>_d=<distance>.jxl`, with the image's
stem (a PNG's, or `<sequence stem>_f<frame index>`), its resolution (a corpus
rung name or `native`) and the distance as Python float repr (`1.0`, `0.5`,
`2.5`). Files outside the requested matrix are ignored.
"""

from __future__ import annotations

import pathlib
from typing import Iterable

# (image stem, resolution, distance)
JxlKey = tuple[str, str, float]


def jxl_name(image: str, resolution: str, distance: float) -> str:
    return f"{image}_{resolution}_d={float(distance)!r}.jxl"


def jxl_paths(jxl_dir: pathlib.Path, keys: Iterable[JxlKey]) -> dict[JxlKey, pathlib.Path]:
    """Map every requested key to its file; FileNotFoundError lists all missing ones."""
    paths = {key: jxl_dir / jxl_name(*key) for key in keys}
    missing = sorted(path.name for path in paths.values() if not path.is_file())
    if missing:
        raise FileNotFoundError(f"{jxl_dir} lacks {len(missing)} files: {', '.join(missing)}")
    return paths
