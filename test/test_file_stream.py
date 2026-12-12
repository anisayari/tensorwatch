# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pickle
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tensorwatch.file_stream import FileStream
from tensorwatch.stream import Stream
from tensorwatch.stream_factory import StreamFactory
from tensorwatch.watcher_base import WatcherBase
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

    def test_bad_item_does_not_leave_partial_frames_or_notify(self):
        with FileStream(True, self.path) as writer:
            subscriber = Stream()
            subscriber.subscribe(writer)
            writer.write("first")
            writer.save()
            snapshot = Path(self.path).read_bytes()
            with self.assertRaises((pickle.PicklingError, AttributeError)):
                writer.write([bytes(512 * 1024), lambda: None])
            writer.save()
            self.assertEqual(Path(self.path).read_bytes(), snapshot)
            self.assertEqual(subscriber.items_written, 1)
            writer.write("second")
        with FileStream(False, self.path) as reader:
            self.assertEqual([(i.item_index, i.value) for i in reader.read_all()],
                             [(0, "first"), (1, "second")])

    def test_replays_have_independent_cursors_and_stop_on_close(self):
        with FileStream(True, self.path) as writer:
            for value in range(4):
                writer.write(value)
        with FileStream(False, self.path) as reader:
            first = reader.read_all()
            self.assertEqual(next(first).value, 0)
            second = reader.read_all()
            self.assertEqual(next(second).value, 0)
            reader.load()
            self.assertEqual(reader.items_written, 4)
            self.assertEqual([i.value for i in first], [1, 2, 3])
            self.assertEqual(next(second).value, 1)
        self.assertEqual(list(second), [])

    def test_concurrent_large_records_keep_indexes_and_payloads(self):
        records = [bytes([index]) * 100000 for index in range(12)]
        with FileStream(True, self.path) as writer, ThreadPoolExecutor(4) as pool:
            list(pool.map(writer.write, records))
        with FileStream(False, self.path) as reader:
            items = list(reader.read_all())
        self.assertEqual([i.item_index for i in items], list(range(len(records))))
        self.assertCountEqual([i.value for i in items], records)

    def test_truncated_record_is_not_treated_as_clean_eof(self):
        with FileStream(True, self.path) as writer:
            writer.write("first")
            writer.write("second")
        path = Path(self.path)
        path.write_bytes(path.read_bytes()[:-1])
        with FileStream(False, self.path) as reader:
            replay = reader.read_all()
            self.assertEqual(next(replay).value, "first")
            with self.assertRaises((pickle.UnpicklingError, EOFError)):
                next(replay)

    def test_factory_reuses_one_writer_and_flushes_before_read(self):
        with StreamFactory() as factory:
            writer = factory.get_combined_stream([self.path], for_write=True)
            writer.write("first")
            self.assertIs(writer, factory.get_streams(["file:" + self.path], True)[0])
            reader = factory.get_combined_stream([self.path], for_write=False)
            self.assertEqual([i.value for i in reader.read_all()], ["first"])
        self.assertTrue(writer.closed)
        self.assertTrue(reader.closed)

    def test_watcher_finds_cached_stream_and_filters_shared_recording(self):
        with WatcherBase() as watcher:
            devices = [self.path]
            other = watcher.create_stream("loss", devices, event_name="training")
            metric = watcher.create_stream("accuracy", devices, event_name="validation")
            self.assertIs(watcher.open_stream("accuracy"), metric)
            with self.assertRaisesRegex(ValueError, "not found"):
                watcher.open_stream("missing")
            metric.write(0.5)
            other.write(0.4)
            metric.write(0.8)
            replay = watcher.open_stream("accuracy", devices)
            self.assertEqual([i.value for i in replay.read_all()], [0.5, 0.8])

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
