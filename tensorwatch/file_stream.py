# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from .stream import Stream
import pickle
from threading import RLock
from typing import Any
from . import utils

class FileStream(Stream):
    """Persist stream items to a trusted local pickle file.

    Only open recordings you trust. Reading a pickle may execute code.
    """

    def __init__(self, for_write:bool, file_name:str, stream_name:str=None, console_debug:bool=False):
        super(FileStream, self).__init__(stream_name=stream_name or file_name, console_debug=console_debug)

        self._file_lock = RLock()
        self._file = open(file_name, 'wb' if for_write else 'rb')
        self.file_name = file_name
        self.for_write = for_write
        utils.debug_log('FileStream started', self.file_name, verbosity=1)

    def close(self):
        with self._file_lock:
            if self._file is not None:
                self._file.close()
                self._file = None
                utils.debug_log('FileStream is closed', self.file_name, verbosity=1)
            super(FileStream, self).close()

    def write(self, val:Any, from_stream:'Stream'=None):
        with self._file_lock:
            if self.closed:
                raise ValueError('Cannot write to a closed FileStream')
            stream_item = self.to_stream_item(val)

            if self.for_write:
                # Large pickles can emit several frames before serialization fails.
                # Roll back only this item, without buffering a second tensor in RAM.
                offset = self._file.tell() if self._file.seekable() else None
                try:
                    pickle.dump(stream_item, self._file)
                except BaseException:
                    if offset is not None:
                        self._file.seek(offset)
                        self._file.truncate()
                    raise
            super(FileStream, self).write(stream_item)

    def _recorded_items(self):
        # A filter can start another replay while this iterator is suspended.
        # Keep each cursor independent and release the lock before yielding.
        offset = 0
        while True:
            with self._file_lock:
                if self._file is None:
                    return
                self._file.seek(offset)
                if utils.is_eof(self._file):
                    return
                item = pickle.load(self._file)
                offset = self._file.tell()
            yield item

    def read_all(self, from_stream:'Stream'=None):
        if self.for_write:
            raise IOError('Cannot use read() call because FileStream is opened with for_write=True')
        yield from self._recorded_items()
        yield from super(FileStream, self).read_all()

    def load(self, from_stream:'Stream'=None):
        if self.for_write:
            raise IOError('Cannot use load() call because FileStream is opened with for_write=True')
        for item in self._recorded_items():
            self.write(item)
        super(FileStream, self).load()

    def save(self, from_stream:'Stream'=None):
        with self._file_lock:
            if self.closed:
                return
            if self.for_write:
                self._file.flush()
        super(FileStream, self).save(from_stream=from_stream)

