# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Reference front-end math shared by GPU conformance tests.

Reproduces the encoder's pre-XYB path (YCbCr chroma upsample -> Y'CbCr ->
R'G'B') so the resulting sRGB image can be handed to the libjxl XYB oracle. This
is the simple, low-risk arithmetic half; the perceptual XYB transform itself is
validated against libjxl, not against this file.
"""

from __future__ import annotations

import numpy as np

# Kr and Kb of the Y'CbCr matrices.
_MATRICES = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114)}

# The chroma texture coordinate offset of each NV12 siting (see
# chroma_coordinate in src/frontend_source.cuh).
_SITING_OFFSETS = {"center": 0.25, "left": 0.5}


def upsample_chroma(plane: np.ndarray, width: int, height: int, x_offset: float = 0.25) -> np.ndarray:
    """Bilinear 4:2:0 -> 4:4:4 upsample matching the CUDA texture path.

    Luma pixel x samples chroma continuous coordinate x / 2 + x_offset (0.25 for
    centred chroma, 0.5 for chroma co-sited with the even pixels), i.e. index
    x / 2 + x_offset - 0.5 with clamp-to-edge; y is always centred.
    """
    ch, cw = plane.shape
    xs = np.arange(width) * 0.5 + x_offset - 0.5
    ys = np.arange(height) * 0.5 + 0.25 - 0.5
    x0 = np.floor(xs)
    y0 = np.floor(ys)
    fx = xs - x0
    fy = ys - y0
    # Clamp each tap independently (clamp-to-edge), matching the texture unit;
    # deriving the second tap from the already-clamped first would blend across
    # the edge instead of repeating it.
    x0i = np.clip(x0.astype(np.int64), 0, cw - 1)
    x1i = np.clip(x0.astype(np.int64) + 1, 0, cw - 1)
    y0i = np.clip(y0.astype(np.int64), 0, ch - 1)
    y1i = np.clip(y0.astype(np.int64) + 1, 0, ch - 1)

    top = plane[y0i][:, x0i] * (1 - fx) + plane[y0i][:, x1i] * fx
    bot = plane[y1i][:, x0i] * (1 - fx) + plane[y1i][:, x1i] * fx
    return top * (1 - fy)[:, None] + bot * fy[:, None]


def ycbcr_to_srgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray, matrix: str = "bt709",
                  range_: str = "full") -> np.ndarray:
    """8-bit Y'CbCr code values -> sRGB-encoded R'G'B' in [0, 1], shape (3,H,W)."""
    kr, kb = _MATRICES[matrix]
    kg = 1.0 - kr - kb
    limited = range_ == "limited"
    luma = (y - 16.0) / 219.0 if limited else y / 255.0
    chroma_span = 224.0 if limited else 255.0
    cb = (cb - 128.0) / chroma_span
    cr = (cr - 128.0) / chroma_span
    r = np.clip(luma + 2.0 * (1.0 - kr) * cr, 0.0, 1.0)
    g = np.clip(luma - 2.0 * kb * (1.0 - kb) / kg * cb - 2.0 * kr * (1.0 - kr) / kg * cr, 0.0, 1.0)
    b = np.clip(luma + 2.0 * (1.0 - kb) * cb, 0.0, 1.0)
    return np.stack([r, g, b], axis=0).astype(np.float32)


def nv12_to_srgb(nv12: bytes, width: int, height: int, matrix: str = "bt709",
                 range_: str = "full", siting: str = "center") -> np.ndarray:
    """Tightly packed NV12 -> sRGB-encoded R'G'B' in [0, 1], shape (3,H,W)."""
    buffer = np.frombuffer(nv12, dtype=np.uint8)
    luma = buffer[: width * height].reshape(height, width).astype(np.float64)
    chroma = buffer[width * height :].reshape((height + 1) // 2, -1).astype(np.float64)
    x_offset = _SITING_OFFSETS[siting]
    cb = upsample_chroma(chroma[:, 0::2], width, height, x_offset)
    cr = upsample_chroma(chroma[:, 1::2], width, height, x_offset)
    return ycbcr_to_srgb(luma, cb, cr, matrix, range_)


def uyvy_to_srgb(uyvy: bytes, width: int, height: int, matrix: str = "bt709",
                 range_: str = "full") -> np.ndarray:
    """Tightly packed UYVY -> sRGB-encoded R'G'B' in [0, 1], shape (3,H,W).

    The chroma is co-sited with the even pixels: an odd pixel takes the mean of
    its pair's chroma and the next pair's (its own pair's at the right edge).
    """
    pairs = (width + 1) // 2
    buffer = np.frombuffer(uyvy, dtype=np.uint8).reshape(height, pairs, 4).astype(np.float64)
    luma = buffer[:, :, [1, 3]].reshape(height, 2 * pairs)[:, :width]
    x = np.arange(width)
    own = x // 2
    other = np.minimum(own + x % 2, pairs - 1)
    cb = (buffer[:, own, 0] + buffer[:, other, 0]) / 2.0
    cr = (buffer[:, own, 2] + buffer[:, other, 2]) / 2.0
    return ycbcr_to_srgb(luma, cb, cr, matrix, range_)
