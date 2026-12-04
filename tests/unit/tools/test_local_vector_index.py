import numpy as np
import pytest

from app.tools.vector_index.base import (
    MetadataFilter,
    UpsertRecord,
    VectorIndexRequestError,
    VectorIndexUnavailable,
)
from app.tools.vector_index.local import LocalVectorIndex


def record(pid, values, **meta):
    return UpsertRecord(f"{pid}#img", values, {"product_id": pid, "product_code": pid[:7], **meta})


@pytest.fixture
def index(tmp_path):
    idx = LocalVectorIndex(tmp_path / "img", name="img", dimension=3)
    idx.upsert([record("0100000001", [1, 0, 0], colour="Black"), record("0100000002", [0.9, 0.1, 0], colour="White")])
    idx.upsert([record("0200000001", [0, 1, 0], colour="Black"), record("0300000001", [0, 0, 5], colour="Red")])
    return idx


def test_query_is_cosine_best_first(index):
    matches = index.query([2, 0, 0], top_k=3)
    assert [m.product_id for m in matches] == ["0100000001", "0100000002", "0200000001"]
    assert matches[0].score == pytest.approx(1.0) and matches[2].score == pytest.approx(0.0)
    assert index.query([0, 0, 1], top_k=1)[0].score == pytest.approx(1.0)  # length does not count


def test_filters(index):
    q = [1, 1, 1]
    assert {m.product_id for m in index.query(q, 9, MetadataFilter(equals={"colour": "Black"}))} == {"0100000001", "0200000001"}
    assert {m.product_id for m in index.query(q, 9, MetadataFilter(not_equals={"product_code": "0100000"}))} == {"0200000001", "0300000001"}
    assert {m.product_id for m in index.query(q, 9, MetadataFilter(any_of={"colour": ["Red", "White"]}))} == {"0100000002", "0300000001"}
    assert len(index.query(q, 9, MetadataFilter(exclude_product_ids=["0300000001"]))) == 3
    assert index.query(q, 9, MetadataFilter(equals={"colour": "Green"})) == []


def test_query_by_id_fetch_list_and_stats(index):
    assert index.query_by_id("0100000001#img", 2)[0].product_id == "0100000001"
    assert index.query_by_id("missing#img", 2) == []
    assert set(index.fetch(["0200000001#img", "nope"])) == {"0200000001#img"}
    assert sorted(index.list_ids(prefix="01")) == ["0100000001#img", "0100000002#img"]
    assert index.stats().total_vectors == 4


def test_reopened_from_disk_and_later_record_wins(tmp_path, index):
    index.upsert([record("0100000001", [0, 0, 1], colour="Blue")])
    again = LocalVectorIndex(tmp_path / "img", name="img", dimension=3)
    assert again.stats().total_vectors == 4
    assert again.fetch(["0100000001#img"])["0100000001#img"].metadata["colour"] == "Blue"
    assert {m.product_id for m in again.query([0, 0, 1], 2)} == {"0100000001", "0300000001"}


def test_errors(tmp_path, index):
    with pytest.raises(VectorIndexRequestError):
        index.query([1, 0], 1)
    with pytest.raises(VectorIndexRequestError):
        index.upsert([record("0400000001", [1, 2])])
    with pytest.raises(VectorIndexUnavailable):
        LocalVectorIndex(tmp_path / "none", name="x", dimension=3).heartbeat()
    index.heartbeat()
    assert np.isfinite(index.query([0, 0, 0], 1)[0].score)
