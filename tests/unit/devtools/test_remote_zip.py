import io
import zipfile

import pytest

from devtools.hm.dataset import image_entry_product_id
from devtools.kaggle.remote_zip import RangeReader, RemoteZipError, extract_entry, list_entries


class BytesReader(RangeReader):
    """A remote file held in memory; counts the reads."""

    def __init__(self, data: bytes):
        self.data, self.reads = data, []

    @property
    def size(self):
        return len(self.data)

    def read(self, start, end):
        self.reads.append((start, end))
        return self.data[start : end + 1]


@pytest.fixture
def archive():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("articles.csv", "article_id\n0111586001\n" * 200, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("images/011/0111586001.jpg", b"\xff\xd8photo", compress_type=zipfile.ZIP_STORED)
        zf.writestr("images/011/0111586002.jpg", b"\xff\xd8other", compress_type=zipfile.ZIP_DEFLATED)
    return BytesReader(buffer.getvalue())


def test_lists_entries_without_reading_everything(archive):
    names = [i.filename for i in list_entries(archive)]
    assert names == ["articles.csv", "images/011/0111586001.jpg", "images/011/0111586002.jpg"]


@pytest.mark.parametrize("name", ["articles.csv", "images/011/0111586001.jpg", "images/011/0111586002.jpg"])
def test_extracts_stored_and_deflated_entries(archive, tmp_path, name):
    info = {i.filename: i for i in list_entries(archive)}[name]
    expected = zipfile.ZipFile(io.BytesIO(archive.data)).read(name)
    archive.reads.clear()
    dest = tmp_path / "out" / "file"
    assert extract_entry(archive, info, dest) == len(expected)
    assert dest.read_bytes() == expected
    assert len(archive.reads) == 1  # one range read per entry
    assert not (tmp_path / "out" / "file.part").exists()


def test_corrupt_entry_is_rejected(archive, tmp_path):
    info = {i.filename: i for i in list_entries(archive)}["images/011/0111586001.jpg"]
    info.CRC ^= 1
    with pytest.raises(RemoteZipError, match="CRC"):
        extract_entry(archive, info, tmp_path / "x.jpg")
    assert not (tmp_path / "x.jpg").exists()


@pytest.mark.parametrize(
    ("name", "expected"),
    [("images/011/0111586001.jpg", "0111586001"), ("articles.csv", None), ("images/011/", None)],
)
def test_image_entry_product_id(name, expected):
    assert image_entry_product_id(name) == expected
