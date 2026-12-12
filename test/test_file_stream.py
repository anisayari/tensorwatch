# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tensorwatch.file_stream import FileStream
from tensorwatch.stream import Stream
from tensorwatch.utils import string_to_float_array, string_to_uint8_array


class TrackingStream(Stream):
    def save(self, from_stream=None):
        self.sender = from_stream


class FileStreamTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "recording.pkl")

    def test_save_flushes_for_readers_and_notifies_subscribers(self):
        with FileStream(True, self.path) as writer:
            subscriber = TrackingStream()
            subscriber.subscribe(writer)
            writer.write("first")
            writer.save()
            self.assertIs(subscriber.sender, writer)
            with FileStream(False, self.path) as reader:
                self.assertEqual([item.value for item in reader.read_all()], ["first"])
                writer.write("second")
                writer.save()
                self.assertEqual([item.item_index for item in reader.read_all()], [0, 1])

    def test_close_is_idempotent(self):
        with FileStream(True, self.path) as writer:
            writer.close()
        writer.save()
        self.assertTrue(writer.closed)
        with self.assertRaises(ValueError):
            writer.write(1)

    def test_binary_conversion_returns_independent_writable_arrays(self):
        data = bytearray([0, 42, 255])
        array = string_to_uint8_array(data)
        array[1] = 50
        self.assertEqual(data[1], 42)
        values = np.array([3.5, -4.25], dtype=np.float32)
        result = string_to_float_array(values.tobytes())
        np.testing.assert_array_equal(result, values)
        self.assertTrue(result.flags.writeable)
        with self.assertRaises(ValueError):
            string_to_float_array(b"123")


if __name__ == "__main__":
    unittest.main()
