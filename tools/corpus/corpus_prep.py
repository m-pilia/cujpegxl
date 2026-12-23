# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""NV12 frames from PNG images and raw 4:2:0 sequences, and their RGB.

Conventions for images (a defined encoder input, not a perceptual master):
  * downscale: integer box-average in 8-bit sRGB (gamma) space;
  * matrix:    BT.709, full range (0-255), round-to-nearest (half to even);
  * chroma:    4:2:0 by 2x2 box average of the full-resolution chroma planes;
  * layout:    Y plane, then interleaved Cb/Cr (NV12).

Sequences keep their colour description and are downscaled on their 4:2:0 planes,
rounding once in the same way.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
from PIL import Image

FULL_4K_WIDTH: int = 3840
FULL_4K_HEIGHT: int = 2160


@dataclasses.dataclass(frozen=True)
class Rung:
    name: str
    factor: int

    @property
    def width(self) -> int:
        return FULL_4K_WIDTH // self.factor

    @property
    def height(self) -> int:
        return FULL_4K_HEIGHT // self.factor


LADDER: tuple[Rung, ...] = (
    Rung("2160p", 1),
    Rung("1080p", 2),
    Rung("720p", 3),
)

# The resolution of images used at their own size rather than downscaled from a
# 4K master to a rung.
NATIVE: str = "native"
RESOLUTIONS: tuple[str, ...] = (*(rung.name for rung in LADDER), NATIVE)
SEQUENCE_RESOLUTIONS: tuple[str, ...] = ("1080p", NATIVE)


def rung_by_name(name: str) -> Rung:
    for rung in LADDER:
        if rung.name == name:
            return rung
    raise ValueError(f"unknown rung {name!r}; known: {[r.name for r in LADDER]}")


# BT.709 full-range RGB -> Y'CbCr.
RGB_TO_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
RGB_TO_CB = np.array([-0.114572, -0.385428, 0.5], dtype=np.float64)
RGB_TO_CR = np.array([0.5, -0.454153, -0.045847], dtype=np.float64)

_RGB_FROM_YCBCR = {
    "bt709": np.linalg.inv(np.array([RGB_TO_Y, RGB_TO_CB, RGB_TO_CR])),
    "bt601": np.linalg.inv(np.array([[0.299, 0.587, 0.114],
                                     [-0.168736, -0.331264, 0.5],
                                     [0.5, -0.418688, -0.081312]])),
}
MATRICES: tuple[str, ...] = tuple(_RGB_FROM_YCBCR)
RANGES: tuple[str, ...] = ("full", "limited")
# The chroma texture coordinate of the first pixel's centre, per horizontal
# siting: centred between two pixels or co-sited with the left one.
_CHROMA_OFFSETS = {"center": 0.25, "left": 0.5}
SITINGS: tuple[str, ...] = tuple(_CHROMA_OFFSETS)
# The weights of two horizontally adjacent chroma samples in the sample that
# replaces them at half the size, which keep the siting relative to the luma.
_CHROMA_HALVING_WEIGHTS = {"center": (0.5, 0.5), "left": (0.75, 0.25)}


@dataclasses.dataclass(frozen=True)
class Colour:
    """The colour description of 8-bit Y'CbCr 4:2:0 samples, as the encoder takes it.

    The chroma is centred vertically; `siting` is its horizontal siting.
    """

    matrix: str = "bt709"
    range: str = "full"
    siting: str = "center"

    def __post_init__(self) -> None:
        for value, known in ((self.matrix, MATRICES), (self.range, RANGES),
                             (self.siting, SITINGS)):
            if value not in known:
                raise ValueError(f"unknown {value!r}; known: {list(known)}")


def data_frames(data_dir: pathlib.Path) -> list[pathlib.Path]:
    frames = sorted(data_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"no *.png frames found under {data_dir}")
    return frames


def load_rgb(path: pathlib.Path) -> np.ndarray:
    """The pixels of an 8-bit image; ValueError if any of them is not opaque."""
    with Image.open(path) as handle:
        if handle.mode not in ("RGB", "RGBA", "L", "LA", "P"):
            raise ValueError(f"{path}: {handle.mode} images are not 8-bit")
        rgba = np.asarray(handle.convert("RGBA"), dtype=np.uint8)
    if (rgba[..., 3] != 255).any():
        raise ValueError(f"{path}: has transparent pixels")
    return np.ascontiguousarray(rgba[..., :3])


def box_downscale(rgb: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return rgb
    height, width, channels = rgb.shape
    assert height % factor == 0 and width % factor == 0
    blocks = rgb.reshape(
        height // factor, factor, width // factor, factor, channels
    ).astype(np.float64)
    averaged = blocks.mean(axis=(1, 3))
    return np.rint(averaged).astype(np.uint8)


def _round_u8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _chroma_420(plane: np.ndarray) -> np.ndarray:
    # Replicating an odd edge averages the 2x2 blocks it cuts over their pixels
    # inside the image.
    height, width = plane.shape
    padded = np.pad(plane, ((0, height % 2), (0, width % 2)), mode="edge")
    rows, columns = padded.shape
    return _round_u8(padded.reshape(rows // 2, 2, columns // 2, 2).mean(axis=(1, 3)))


def nv12_bytes(luma: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> bytes:
    chroma = np.empty((cb.shape[0], 2 * cb.shape[1]), dtype=np.uint8)
    chroma[:, 0::2] = cb
    chroma[:, 1::2] = cr
    return luma.tobytes() + chroma.tobytes()


def nv12_planes(nv12: np.ndarray, width: int, height: int,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Views of the luma, Cb and Cr samples of a frame."""
    luma_bytes = width * height
    chroma = nv12[luma_bytes:].reshape((height + 1) // 2, -1)
    return nv12[:luma_bytes].reshape(height, width), chroma[:, 0::2], chroma[:, 1::2]


def _halve_chroma(plane: np.ndarray, siting: str) -> np.ndarray:
    height, width = plane.shape
    rows = plane.reshape(height // 2, 2, width // 2, 2).mean(axis=1)
    return _round_u8(rows @ np.array(_CHROMA_HALVING_WEIGHTS[siting]))


def rgb_to_nv12(rgb: np.ndarray) -> bytes:
    pixels = rgb.astype(np.float64)

    luma = _round_u8(pixels @ RGB_TO_Y)
    cb = _chroma_420(pixels @ RGB_TO_CB + 128.0)
    cr = _chroma_420(pixels @ RGB_TO_CR + 128.0)
    return nv12_bytes(luma, cb, cr)


def _linear_upsample(plane: np.ndarray, height: int, width: int, siting: str) -> np.ndarray:
    x_offset, y_offset = chroma_coordinates(siting)
    # Match the encoder's clamped linear texture sampling: pixel g reads the
    # chroma texture at g / 2 + offset, whose texel i is centred at i + 0.5.
    result = plane.astype(np.float64)
    for axis, (size, offset) in enumerate(((height, y_offset), (width, x_offset))):
        n = result.shape[axis]
        coord = 0.5 * np.arange(size) + (offset - 0.5)
        i0 = np.floor(coord).astype(np.intp)
        alpha = (coord - i0).reshape([size if a == axis else 1 for a in range(result.ndim)])
        lo = np.take(result, np.clip(i0, 0, n - 1), axis=axis)
        hi = np.take(result, np.clip(i0 + 1, 0, n - 1), axis=axis)
        result = (1.0 - alpha) * lo + alpha * hi
    return result


def rgb_conversion(colour: Colour) -> tuple[np.ndarray, tuple[float, float, float]]:
    """The matrix and the offset with which RGB = matrix @ (Y'CbCr - offset), on the 8-bit scale."""
    matrix = _RGB_FROM_YCBCR[colour.matrix]
    if colour.range == "limited":
        return matrix * [255.0 / 219.0, 255.0 / 224.0, 255.0 / 224.0], (16.0, 128.0, 128.0)
    return matrix, (0.0, 128.0, 128.0)


def ycbcr_to_rgb(ycbcr: np.ndarray, colour: Colour) -> np.ndarray:
    """The RGB of Y'CbCr samples given as floats on the 8-bit scale, in (..., 3)."""
    matrix, offset = rgb_conversion(colour)
    return _round_u8((ycbcr - offset) @ matrix.T)


def chroma_coordinates(siting: str) -> tuple[float, float]:
    """The chroma texture coordinates (x, y) of the first pixel's centre."""
    return _CHROMA_OFFSETS[siting], _CHROMA_OFFSETS["center"]


def nv12_to_rgb(nv12: bytes | np.ndarray, width: int, height: int,
                colour: Colour = Colour()) -> np.ndarray:
    if isinstance(nv12, np.ndarray):
        buf = np.asarray(nv12, dtype=np.uint8).ravel()
    else:
        buf = np.frombuffer(nv12, dtype=np.uint8)
    luma, cb, cr = nv12_planes(buf, width, height)
    cb_up = _linear_upsample(cb, height, width, colour.siting)
    cr_up = _linear_upsample(cr, height, width, colour.siting)
    return ycbcr_to_rgb(np.stack([luma.astype(np.float64), cb_up, cr_up], axis=-1), colour)


def yuv420_frame_bytes(width: int, height: int) -> int:
    return width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)


@dataclasses.dataclass(frozen=True)
class Nv12Frame:
    data: bytes
    width: int
    height: int
    colour: Colour

    def rgb(self) -> np.ndarray:
        return nv12_to_rgb(self.data, self.width, self.height, self.colour)


def _require_4k(name: str, resolution: str, width: int, height: int) -> None:
    if (width, height) != (FULL_4K_WIDTH, FULL_4K_HEIGHT):
        raise ValueError(f"{name}: a {resolution} master must be "
                         f"{FULL_4K_WIDTH}x{FULL_4K_HEIGHT}, got {width}x{height}")


@dataclasses.dataclass(frozen=True)
class PngSource:
    """A PNG image, at its own size (NATIVE) or as the 4K master of a rung."""

    path: pathlib.Path
    resolution: str

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    def original_rgb(self) -> np.ndarray:
        """The pixels at `resolution`, before their conversion to 4:2:0."""
        rgb = load_rgb(self.path)
        if self.resolution == NATIVE:
            return rgb
        height, width, _ = rgb.shape
        _require_4k(self.name, self.resolution, width, height)
        return box_downscale(rgb, rung_by_name(self.resolution).factor)

    def load(self) -> Nv12Frame:
        rgb = self.original_rgb()
        return Nv12Frame(rgb_to_nv12(rgb), rgb.shape[1], rgb.shape[0], Colour())


@dataclasses.dataclass(frozen=True)
class YuvSource:
    """Frame `index` of a raw 8-bit I420 sequence: Y, Cb and Cr planes per frame.

    `width` and `height` are those of the file, before the downscale to `resolution`.
    """

    path: pathlib.Path
    index: int
    width: int
    height: int
    colour: Colour
    resolution: str = NATIVE

    def __post_init__(self) -> None:
        if self.resolution not in SEQUENCE_RESOLUTIONS:
            raise ValueError(f"no {self.resolution} downscale of 4:2:0 frames; "
                             f"known: {list(SEQUENCE_RESOLUTIONS)}")
        if self.resolution != NATIVE:
            _require_4k(self.name, self.resolution, self.width, self.height)

    @property
    def name(self) -> str:
        return f"{self.path.stem}_f{self.index}"

    @property
    def stem(self) -> str:
        return self.name

    def load(self) -> Nv12Frame:
        frame_bytes = yuv420_frame_bytes(self.width, self.height)
        with self.path.open("rb") as handle:
            handle.seek(self.index * frame_bytes)
            data = handle.read(frame_bytes)
        if len(data) != frame_bytes:
            raise ValueError(f"{self.path} ends within frame {self.index}")
        samples = np.frombuffer(data, dtype=np.uint8)
        luma_bytes = self.width * self.height
        luma = samples[:luma_bytes].reshape(self.height, self.width)
        cb, cr = samples[luma_bytes:].reshape(2, (self.height + 1) // 2, -1)
        if self.resolution != NATIVE:
            luma = box_downscale(luma[..., np.newaxis], rung_by_name(self.resolution).factor)
            cb, cr = (_halve_chroma(plane, self.colour.siting) for plane in (cb, cr))
        height, width = luma.shape[:2]
        return Nv12Frame(nv12_bytes(luma, cb, cr), width, height, self.colour)


Source = PngSource | YuvSource

# The formats of raw frame files: the 4:2:0 signal, the RGB reconstructed from it
# and, for PNG images only, the RGB before its conversion to 4:2:0.
FRAME_SUFFIXES: dict[str, str] = {"nv12": ".nv12", "rgb": ".rgb",
                                  "original-rgb": "_original.rgb"}


def png_sources(data_dir: pathlib.Path, resolution: str) -> list[PngSource]:
    return [PngSource(path, resolution) for path in data_frames(data_dir)]


def yuv_sources(paths: list[pathlib.Path], width: int, height: int, first: int, count: int,
                colour: Colour, resolution: str = NATIVE) -> list[YuvSource]:
    """Frames first..first+count-1 of each sequence; ValueError if a file lacks any."""
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("the sequence files need distinct names")
    frame_bytes = yuv420_frame_bytes(width, height)
    for path in paths:
        size = path.stat().st_size
        if size % frame_bytes != 0:
            raise ValueError(f"{path}: {size} bytes are not whole {width}x{height} frames")
        if size // frame_bytes < first + count:
            raise ValueError(f"{path} has {size // frame_bytes} frames, not {first + count}")
    return [YuvSource(path, index, width, height, colour, resolution)
            for path in paths for index in range(first, first + count)]


def frame_stem(source: Source) -> str:
    """The file name, without suffix, of the frame of `source`."""
    return f"{source.stem}_{source.resolution}"


def frame_file_name(source: Source, frame_format: str) -> str:
    return f"{frame_stem(source)}{FRAME_SUFFIXES[frame_format]}"


def raw_frame(source: Source, frame: Nv12Frame, frame_format: str) -> bytes:
    """The raw file, in one of FRAME_SUFFIXES, of `source`, whose 4:2:0 signal is `frame`."""
    if frame_format == "nv12":
        return frame.data
    if frame_format == "rgb":
        return frame.rgb().tobytes()
    return source.original_rgb().tobytes()


def write_nv12(source: Source, out_dir: pathlib.Path) -> tuple[pathlib.Path, Nv12Frame]:
    frame = source.load()
    path = out_dir / frame_file_name(source, "nv12")
    path.write_bytes(frame.data)
    return path, frame
