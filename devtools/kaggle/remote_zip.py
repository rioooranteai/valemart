"""Read a zip archive through byte-range reads, fetching only the entries you need.

A zip keeps its table of contents (the central directory) at the end. ``zipfile`` reads
it through a seekable file object; ``RangeFile`` provides one on top of any
``RangeReader``. Each wanted entry is then fetched with one range read
(``extract_entry``): local header, compressed bytes, decompression and CRC check.

``RangeReader`` is the seam: ``HttpRangeReader`` reads a signed URL, tests read bytes.
"""

from __future__ import annotations

import io
import struct
import threading
import time
import zipfile
import zlib
from abc import ABC, abstractmethod
from pathlib import Path

import requests

from devtools.kaggle.client import SignedArchiveUrl

_LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")  # fixed 30-byte part of a local file header
_LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
# The local header's "extra" field may be longer than the central directory says.
_EXTRA_SLACK = 1024


class RemoteZipError(RuntimeError):
    """An entry could not be read or failed its integrity check."""


class RangeReader(ABC):
    """Random access to the bytes of one remote file."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Total size in bytes."""

    @abstractmethod
    def read(self, start: int, end: int) -> bytes:
        """Return bytes ``start..end`` inclusive (fewer at the end of the file)."""


class HttpRangeReader(RangeReader):
    """HTTP ``Range`` reads of a signed archive URL, with retries and URL refresh.

    Each thread gets its own ``requests.Session`` (sessions are not thread-safe).

    Args:
        signed: The signed URL; refreshed when the storage answers 400/401/403.
        attempts: Tries per read, with exponential back-off (1 s, 2 s, 4 s, ...).

    Raises:
        RemoteZipError: When the server does not support range requests.
    """

    def __init__(self, signed: SignedArchiveUrl, attempts: int = 6) -> None:
        self._signed = signed
        self._attempts = attempts
        self._local = threading.local()
        response = self._session().get(signed.url, headers={"Range": "bytes=0-0"}, timeout=60)
        if response.status_code != 206:
            raise RemoteZipError(f"Range requests not supported (HTTP {response.status_code}).")
        self._size = int(response.headers["Content-Range"].rsplit("/", 1)[-1])

    @property
    def size(self) -> int:
        """Total size in bytes."""
        return self._size

    def read(self, start: int, end: int) -> bytes:
        """Read an inclusive byte range.

        Raises:
            RemoteZipError: After every attempt failed, or if the server ignored ``Range``.
        """
        for attempt in range(self._attempts):
            try:
                response = self._session().get(
                    self._signed.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120
                )
            except requests.RequestException:
                response = None
            if response is not None:
                if response.status_code == 206:
                    return response.content
                if response.status_code == 200:
                    raise RemoteZipError("The server ignored the Range header.")
                if response.status_code in (400, 401, 403):
                    self._signed.refresh()  # the signed URL expired
            time.sleep(2**attempt)
        raise RemoteZipError(f"Range {start}-{end} failed after {self._attempts} attempts.")

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
        return session


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over a ``RangeReader`` (what ``zipfile`` needs)."""

    def __init__(self, reader: RangeReader) -> None:
        self._reader = reader
        self._pos = 0

    def readable(self) -> bool:  # noqa: D102
        return True

    def seekable(self) -> bool:  # noqa: D102
        return True

    def tell(self) -> int:  # noqa: D102
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:  # noqa: D102
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._reader.size}[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer) -> int:  # noqa: D102
        size = len(buffer)
        if size == 0 or self._pos >= self._reader.size:
            return 0
        data = self._reader.read(self._pos, min(self._pos + size, self._reader.size) - 1)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


def list_entries(reader: RangeReader) -> list[zipfile.ZipInfo]:
    """Read the archive's table of contents (a few range reads at the end of the file)."""
    with zipfile.ZipFile(io.BufferedReader(RangeFile(reader), buffer_size=1 << 20)) as archive:
        return archive.infolist()


def extract_entry(reader: RangeReader, info: zipfile.ZipInfo, dest: Path) -> int:
    """Fetch one entry and write it atomically to ``dest``.

    Args:
        reader: The archive bytes.
        info: The entry, from ``list_entries``.
        dest: Output file; written to ``<dest>.part`` first, then renamed, so an
            interrupted run never leaves a truncated file under the final name.

    Returns:
        Bytes written.

    Raises:
        RemoteZipError: Bad header, unsupported compression or CRC mismatch.
    """
    header_budget = _LOCAL_HEADER.size + len(info.orig_filename.encode()) + _EXTRA_SLACK
    raw = reader.read(info.header_offset, info.header_offset + header_budget + info.compress_size)
    signature, *_, name_len, extra_len = _LOCAL_HEADER.unpack_from(raw, 0)
    if signature != _LOCAL_HEADER_SIGNATURE:
        raise RemoteZipError(f"Bad local header for {info.filename}")
    start = _LOCAL_HEADER.size + name_len + extra_len
    payload = raw[start : start + info.compress_size]

    if info.compress_type == zipfile.ZIP_STORED:
        data = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-zlib.MAX_WBITS).decompress(payload)
    else:
        raise RemoteZipError(f"Unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise RemoteZipError(f"CRC mismatch for {info.filename}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    partial.write_bytes(data)
    partial.replace(dest)
    return len(data)
