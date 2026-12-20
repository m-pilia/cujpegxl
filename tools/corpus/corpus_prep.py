# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Generate the ladder-resolution NV12 test corpus from source RGB frames.

For every source frame and every rung of the fixed resolution ladder the tool
produces a raw NV12 (BT.709, full range, 4:2:0) buffer that can be uploaded
directly as a device input, plus a manifest recording geometry and a SHA-256
checksum so CI can prove the generation is reproducible.

Conventions (a defined encoder input, not a perceptual master):
  * downscale: integer box-average in 8-bit sRGB (gamma) space;
  * matrix:    BT.709, full range (0-255), round-to-nearest (half to even);
  * chroma:    4:2:0 by 2x2 box average of the full-resolution chroma planes;
  * layout:    Y plane, then interleaved Cb/Cr (NV12).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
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


def rgb_to_nv12(rgb: np.ndarray) -> bytes:
    pixels = rgb.astype(np.float64)

    luma = _round_u8(pixels @ RGB_TO_Y)
    cb = _chroma_420(pixels @ RGB_TO_CB + 128.0)
    cr = _chroma_420(pixels @ RGB_TO_CR + 128.0)

    chroma = np.empty((cb.shape[0], 2 * cb.shape[1]), dtype=np.uint8)
    chroma[:, 0::2] = cb
    chroma[:, 1::2] = cr

    return luma.tobytes() + chroma.tobytes()


def _linear_upsample(plane: np.ndarray, height: int, width: int, siting: str) -> np.ndarray:
    # Match the encoder's clamped linear texture sampling: pixel g reads the
    # chroma texture at g / 2 + offset, whose texel i is centred at i + 0.5.
    result = plane.astype(np.float64)
    for axis, (size, offset) in enumerate(((height, _CHROMA_OFFSETS["center"]),
                                           (width, _CHROMA_OFFSETS[siting]))):
        n = result.shape[axis]
        coord = 0.5 * np.arange(size) + (offset - 0.5)
        i0 = np.floor(coord).astype(np.intp)
        alpha = (coord - i0).reshape([size if a == axis else 1 for a in range(result.ndim)])
        lo = np.take(result, np.clip(i0, 0, n - 1), axis=axis)
        hi = np.take(result, np.clip(i0 + 1, 0, n - 1), axis=axis)
        result = (1.0 - alpha) * lo + alpha * hi
    return result


def ycbcr_to_rgb(ycbcr: np.ndarray, colour: Colour) -> np.ndarray:
    """The RGB of Y'CbCr samples given as floats on the 8-bit scale, in (..., 3)."""
    if colour.range == "limited":
        centred = (ycbcr - [16.0, 128.0, 128.0]) * [255.0 / 219.0, 255.0 / 224.0, 255.0 / 224.0]
    else:
        centred = ycbcr - [0.0, 128.0, 128.0]
    return _round_u8(centred @ _RGB_FROM_YCBCR[colour.matrix].T)


def nv12_to_rgb(nv12: bytes | np.ndarray, width: int, height: int,
                colour: Colour = Colour()) -> np.ndarray:
    if isinstance(nv12, np.ndarray):
        buf = np.asarray(nv12, dtype=np.uint8).ravel()
    else:
        buf = np.frombuffer(nv12, dtype=np.uint8)
    luma = buf[: width * height].reshape(height, width).astype(np.float64)
    inter = buf[width * height :].reshape((height + 1) // 2, -1)
    cb_up = _linear_upsample(inter[:, 0::2], height, width, colour.siting)
    cr_up = _linear_upsample(inter[:, 1::2], height, width, colour.siting)
    return ycbcr_to_rgb(np.stack([luma, cb_up, cr_up], axis=-1), colour)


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

    def load(self) -> Nv12Frame:
        rgb = load_rgb(self.path)
        if self.resolution != NATIVE:
            height, width, _ = rgb.shape
            if (width, height) != (FULL_4K_WIDTH, FULL_4K_HEIGHT):
                raise ValueError(f"{self.name}: a {self.resolution} master must be "
                                 f"{FULL_4K_WIDTH}x{FULL_4K_HEIGHT}, got {width}x{height}")
            rgb = box_downscale(rgb, rung_by_name(self.resolution).factor)
        return Nv12Frame(rgb_to_nv12(rgb), rgb.shape[1], rgb.shape[0], Colour())


@dataclasses.dataclass(frozen=True)
class YuvSource:
    """Frame `index` of a raw 8-bit I420 sequence: Y, Cb and Cr planes per frame."""

    path: pathlib.Path
    index: int
    width: int
    height: int
    colour: Colour

    resolution = NATIVE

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
        luma_bytes = self.width * self.height
        chroma_rows = (self.height + 1) // 2
        cb, cr = np.frombuffer(data, dtype=np.uint8, offset=luma_bytes).reshape(2, chroma_rows, -1)
        chroma = np.empty((chroma_rows, 2 * cb.shape[1]), dtype=np.uint8)
        chroma[:, 0::2] = cb
        chroma[:, 1::2] = cr
        return Nv12Frame(data[:luma_bytes] + chroma.tobytes(), self.width, self.height,
                         self.colour)


Source = PngSource | YuvSource


def png_sources(data_dir: pathlib.Path, resolution: str) -> list[PngSource]:
    return [PngSource(path, resolution) for path in data_frames(data_dir)]


def yuv_sources(paths: list[pathlib.Path], width: int, height: int, first: int, count: int,
                colour: Colour) -> list[YuvSource]:
    """Frames first..first+count-1 of each sequence; ValueError if a file lacks any."""
    frame_bytes = yuv420_frame_bytes(width, height)
    for path in paths:
        size = path.stat().st_size
        if size % frame_bytes != 0:
            raise ValueError(f"{path}: {size} bytes are not whole {width}x{height} frames")
        if size // frame_bytes < first + count:
            raise ValueError(f"{path} has {size // frame_bytes} frames, not {first + count}")
    return [YuvSource(path, index, width, height, colour)
            for path in paths for index in range(first, first + count)]


@dataclasses.dataclass(frozen=True)
class Asset:
    source: str
    name: str
    rung: str
    width: int
    height: int
    nv12_bytes: int
    sha256: str


def write_rung_nv12(source: pathlib.Path, rgb_4k: np.ndarray, rung: Rung,
                    out_dir: pathlib.Path) -> tuple[pathlib.Path, bytes]:
    nv12 = rgb_to_nv12(box_downscale(rgb_4k, rung.factor))
    path = out_dir / f"{source.stem}_{rung.name}.nv12"
    path.write_bytes(nv12)
    return path, nv12


def build_asset(source: pathlib.Path, rgb_4k: np.ndarray, rung: Rung,
                out_dir: pathlib.Path) -> Asset:
    path, nv12 = write_rung_nv12(source, rgb_4k, rung, out_dir)
    return Asset(
        source=source.name,
        name=path.name,
        rung=rung.name,
        width=rung.width,
        height=rung.height,
        nv12_bytes=len(nv12),
        sha256=hashlib.sha256(nv12).hexdigest(),
    )


def build_corpus(data_dir: pathlib.Path, out_dir: pathlib.Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    assets: list[Asset] = []
    for source in data_frames(data_dir):
        rgb_4k = load_rgb(source)
        assert rgb_4k.shape[:2] == (FULL_4K_HEIGHT, FULL_4K_WIDTH), (
            f"{source.name}: expected 3840x2160, got "
            f"{rgb_4k.shape[1]}x{rgb_4k.shape[0]}"
        )
        for rung in LADDER:
            assets.append(build_asset(source, rgb_4k, rung, out_dir))
    return {
        "colorspace": "bt709",
        "range": "full",
        "format": "nv12",
        "chroma": "420",
        "assets": [dataclasses.asdict(a) for a in assets],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    manifest = build_corpus(args.data_dir, args.out_dir)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
