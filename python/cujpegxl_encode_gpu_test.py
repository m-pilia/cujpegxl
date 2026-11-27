# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

import gc
import threading
import time
import unittest

import numpy as np

import cujpegxl
import determinism_runner as dr
import device_array as da

EVEN = (512, 512)
ODD = (643, 389)

JXL_CONTAINER_PREFIX = b"\x00\x00\x00\x0cJXL "


def synthetic_nv12(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:height, 0:width]
    luma = ((x * 3 + y * 5) & 0xFF).astype(np.uint8)
    cy, cx = np.mgrid[0 : (height + 1) // 2, 0 : (width + 1) // 2 * 2]
    chroma = ((cx * 7 + cy * 11) & 0xFF).astype(np.uint8)
    return luma, chroma


def strided(plane: np.ndarray) -> np.ndarray:
    """A view of `plane` whose row stride exceeds its row size."""
    wide = np.zeros((plane.shape[0], plane.shape[1] + 64), np.uint8)
    wide[:, : plane.shape[1]] = plane
    return wide[:, : plane.shape[1]]


def read_only(plane: np.ndarray) -> np.ndarray:
    return np.frombuffer(plane.tobytes(), np.uint8).reshape(plane.shape)


def interleaved(chroma: np.ndarray) -> np.ndarray:
    return chroma.reshape(chroma.shape[0], -1, 2)


def padded_pitch(plane: np.ndarray) -> int:
    return plane[0].nbytes + 96


class Dlpack:
    """Exposes only the DLPack protocol of `array`, recording the requested streams."""

    def __init__(self, array):
        self._array = array
        self.streams = []

    def __dlpack__(self, **kwargs):
        self.streams.append(kwargs.get("stream"))
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


class LegacyDlpack(Dlpack):
    """A producer predating DLPack 1.0, which rejects max_version."""

    def __dlpack__(self, *, stream=None):
        return super().__dlpack__(stream=stream)


class CudaArrayInterface:
    """Exposes only the __cuda_array_interface__ of `array`."""

    def __init__(self, array):
        self._array = array

    @property
    def __cuda_array_interface__(self):
        return self._array.__cuda_array_interface__


def dlpack(plane: np.ndarray, **kwargs) -> Dlpack:
    return Dlpack(da.DeviceArray(plane, **kwargs))


def cai(plane: np.ndarray, **kwargs) -> CudaArrayInterface:
    return CudaArrayInterface(da.DeviceArray(plane, **kwargs))


class EncodeTest(unittest.TestCase):
    def test_host_input_encodes_deterministically(self):
        luma, chroma = synthetic_nv12(*EVEN)
        runs = []
        for _ in range(2):
            with cujpegxl.Encoder(*EVEN) as encoder:
                runs.append(dr.RunArtifact(data=encoder.encode(luma, chroma)))
        self.assertTrue(runs[0].data.startswith(JXL_CONTAINER_PREFIX))
        result = dr.compare(*runs)
        self.assertTrue(result.identical, msg=f"first diff at {result.first_diff_offset}")

    def test_input_layouts_encode_identically(self):
        with cujpegxl.Encoder(*EVEN) as encoder:
            for width, height in (EVEN, ODD):
                encoder.configure(width, height, 1.0)
                luma, chroma = synthetic_nv12(width, height)
                expected = encoder.encode(luma, chroma)
                cases = {
                    "host strided": (strided(luma), strided(chroma)),
                    "host read-only": (read_only(luma), read_only(chroma)),
                    "host 3-D chroma": (luma, interleaved(chroma)),
                    "buffer protocol": (memoryview(luma), memoryview(chroma)),
                    "DLPack device": (dlpack(luma), dlpack(chroma)),
                    "legacy DLPack device": (LegacyDlpack(da.DeviceArray(luma)),
                                             LegacyDlpack(da.DeviceArray(chroma))),
                    "CAI device": (cai(luma), cai(chroma)),
                    "padded DLPack device": (
                        dlpack(luma, row_pitch=padded_pitch(luma)),
                        dlpack(chroma, row_pitch=padded_pitch(chroma)),
                    ),
                    "padded CAI device": (
                        cai(luma, row_pitch=padded_pitch(luma)),
                        cai(chroma, row_pitch=padded_pitch(chroma)),
                    ),
                    "3-D chroma DLPack device": (luma, dlpack(interleaved(chroma))),
                    "3-D chroma CAI device": (luma, cai(interleaved(chroma))),
                    "padded 3-D chroma CAI device": (
                        luma,
                        cai(interleaved(chroma), row_pitch=padded_pitch(chroma)),
                    ),
                    "host luma, device chroma": (luma, dlpack(chroma)),
                    "device luma, host chroma": (cai(luma), chroma),
                }
                for name, (luma_input, chroma_input) in cases.items():
                    with self.subTest(size=(width, height), input=name):
                        self.assertEqual(encoder.encode(luma_input, chroma_input), expected)

    def test_dlpack_input_is_read_after_the_submit_stream_work(self):
        luma, chroma = synthetic_nv12(*EVEN)
        stream = da.Stream()
        with cujpegxl.Encoder(*EVEN) as encoder:
            expected = encoder.encode(luma, chroma)
            default_stream_luma = dlpack(luma)
            encoder.encode(default_stream_luma, dlpack(chroma))
            delayed_luma = dlpack(luma, stream=stream, delay_ms=200)
            actual = encoder.encode(delayed_luma, dlpack(chroma, stream=stream),
                                    stream=stream.handle)
        self.assertEqual(actual, expected)
        self.assertEqual(default_stream_luma.streams, [1])
        self.assertEqual(delayed_luma.streams, [stream.handle])

    def test_cuda_array_interface_input_is_read_after_the_producer_stream_work(self):
        luma, chroma = synthetic_nv12(*EVEN)
        stream = da.Stream()
        with cujpegxl.Encoder(*EVEN) as encoder:
            expected = encoder.encode(luma, chroma)
            actual = encoder.encode(cai(luma, stream=stream, delay_ms=200),
                                    cai(chroma, stream=stream))
        self.assertEqual(actual, expected)

    def test_pipelined_frames_are_received_in_submission_order(self):
        luma, chroma = synthetic_nv12(*EVEN)
        distances = (0.5, 1.0, 2.0)
        expected = []
        with cujpegxl.Encoder(*EVEN) as encoder:
            for distance in distances:
                encoder.configure(*EVEN, distance)
                expected.append(encoder.encode(luma, chroma))

        inputs = (
            lambda: (luma.copy(), chroma.copy()),
            lambda: (dlpack(luma), dlpack(chroma)),
            lambda: (cai(luma), cai(chroma)),
        )
        with cujpegxl.Encoder(*EVEN, pipeline_depth=3) as encoder:
            for distance, make_inputs in zip(distances, inputs):
                encoder.configure(*EVEN, distance)
                encoder.submit(*make_inputs())
            gc.collect()
            self.assertEqual(encoder.in_flight, 3)
            received = [encoder.receive() for _ in distances]
            self.assertEqual(encoder.in_flight, 0)
        self.assertEqual(received, expected)

    def test_rejects_invalid_planes(self):
        width, height = ODD
        luma, chroma = synthetic_nv12(width, height)
        pairs = chroma.shape[1] // 2
        cases = {
            "transposed luma": (luma.T, chroma),
            "luma with a non-unit inner stride": (
                np.zeros((height, 2 * width), np.uint8)[:, ::2], chroma),
            "uint16 luma": (luma.astype(np.uint16), chroma),
            "chroma missing a row": (luma, chroma[:-1]),
            "chroma missing the last pair": (luma, chroma[:, :-2]),
            "3-D chroma with a non-unit pair stride": (
                luma, np.zeros((chroma.shape[0], pairs, 4), np.uint8)[:, :, :2]),
            "DLPack device luma missing a row": (dlpack(luma[:-1]), chroma),
            "CAI device chroma missing a row": (luma, cai(chroma[:-1])),
        }
        with cujpegxl.Encoder(width, height) as encoder:
            for name, (luma_input, chroma_input) in cases.items():
                with self.subTest(name), self.assertRaises(ValueError):
                    encoder.encode(luma_input, chroma_input)
            self.assertEqual(encoder.in_flight, 0)
            self.assertTrue(encoder.encode(luma, chroma).startswith(JXL_CONTAINER_PREFIX))

    def test_rejects_unsupported_objects(self):
        luma, chroma = synthetic_nv12(*EVEN)
        with cujpegxl.Encoder(*EVEN) as encoder, self.assertRaises(TypeError):
            encoder.encode(luma.tolist(), chroma)

    def test_rejects_calls_out_of_pipeline_order(self):
        luma, chroma = synthetic_nv12(*EVEN)
        with cujpegxl.Encoder(*EVEN) as encoder:
            with self.assertRaises(RuntimeError):
                encoder.receive()
            encoder.submit(luma, chroma)
            with self.assertRaises(RuntimeError):
                encoder.submit(luma, chroma)
            with self.assertRaises(RuntimeError):
                encoder.encode(luma, chroma)
            self.assertTrue(encoder.receive().startswith(JXL_CONTAINER_PREFIX))

    def test_rejects_invalid_configurations(self):
        with self.assertRaises(ValueError):
            cujpegxl.Encoder(*EVEN, distance=0.0)
        with self.assertRaises(ValueError):
            cujpegxl.Encoder(256, 256)
        with self.assertRaises(ValueError):
            cujpegxl.Encoder(*EVEN, pipeline_depth=0)
        with cujpegxl.Encoder(*EVEN) as encoder:
            with self.assertRaises(ValueError):
                encoder.configure(*EVEN, float("nan"))
            with self.assertRaises(ValueError):
                encoder.configure(200, 200, 1.0)

    def test_rejects_device_input_of_another_device(self):
        luma, chroma = synthetic_nv12(*EVEN)
        try:
            encoder = cujpegxl.Encoder(*EVEN, device=1)
        except RuntimeError:
            self.skipTest("needs a second supported device")
        with encoder:
            for make_input in (dlpack, cai):
                with self.subTest(make_input.__name__), self.assertRaises(ValueError):
                    encoder.encode(make_input(luma), make_input(chroma))

    def test_rejects_a_call_while_another_one_is_running(self):
        luma, chroma = synthetic_nv12(*EVEN)
        stream = da.Stream()
        errors = []

        def submit_meanwhile():
            time.sleep(0.2)
            try:
                encoder.submit(luma, chroma)
            except RuntimeError as error:
                errors.append(error)

        with cujpegxl.Encoder(*EVEN, pipeline_depth=2) as encoder:
            expected = encoder.encode(luma, chroma)
            delayed = (dlpack(luma, stream=stream, delay_ms=1000), dlpack(chroma, stream=stream))
            thread = threading.Thread(target=submit_meanwhile)
            thread.start()
            encoder.submit(*delayed, stream=stream.handle)
            received = encoder.receive()
            thread.join()
            self.assertEqual(encoder.in_flight, 0)
        self.assertEqual(received, expected)
        self.assertEqual(len(errors), 1)
        self.assertIn("concurrent", str(errors[0]))

    def test_closed_encoder_rejects_calls(self):
        luma, chroma = synthetic_nv12(*EVEN)
        encoder = cujpegxl.Encoder(*EVEN, pipeline_depth=2)
        with encoder as entered:
            self.assertIs(entered, encoder)
            encoder.submit(luma, chroma)
        self.assertEqual(encoder.in_flight, 0)
        calls = {
            "configure": lambda: encoder.configure(*EVEN, 1.0),
            "submit": lambda: encoder.submit(luma, chroma),
            "receive": encoder.receive,
            "encode": lambda: encoder.encode(luma, chroma),
            "__enter__": encoder.__enter__,
        }
        for name, call in calls.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                call()
        encoder.close()

    def test_context_manager_propagates_exceptions(self):
        with self.assertRaises(KeyError), cujpegxl.Encoder(*EVEN):
            raise KeyError


if __name__ == "__main__":
    unittest.main()
