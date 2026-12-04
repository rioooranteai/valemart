from types import SimpleNamespace

import pytest

from app.tools.vector_index.base import (
    MetadataFilter,
    UpsertRecord,
    VectorIndexRequestError,
    VectorIndexTimeout,
    VectorIndexUnavailable,
)
from app.tools.vector_index.pinecone.errors import translate
from app.tools.vector_index.pinecone.filters import to_pinecone_filter
from app.tools.vector_index.pinecone.index import PineconeVectorIndex
from app.tools.vector_index.pinecone.mapping import product_id_of


# ── filters ─────────────────────────────────────────────────────────────────────────
def test_no_filter_means_no_pinecone_filter():
    assert to_pinecone_filter(None) is None
    assert to_pinecone_filter(MetadataFilter()) is None


def test_single_condition_is_not_wrapped_in_and():
    assert to_pinecone_filter(MetadataFilter(equals={"index_group": "Ladieswear"})) == {
        "index_group": {"$eq": "Ladieswear"}
    }


def test_conditions_are_combined_with_and_in_a_stable_order():
    flt = MetadataFilter(
        equals={"kind": "img", "category": "Hoodie"},
        not_equals={"product_code": "0111586"},
        any_of={"colour": ("Black", "Grey")},
        exclude_product_ids=("0111586001",),
    )
    assert to_pinecone_filter(flt) == {
        "$and": [
            {"category": {"$eq": "Hoodie"}},
            {"kind": {"$eq": "img"}},
            {"product_code": {"$ne": "0111586"}},
            {"colour": {"$in": ["Black", "Grey"]}},
            {"product_id": {"$nin": ["0111586001"]}},
        ]
    }


# ── mapping ─────────────────────────────────────────────────────────────────────────
def test_product_id_prefers_metadata_and_falls_back_to_the_id():
    assert product_id_of("0111586001#img", {"product_id": "0999999001"}) == "0999999001"
    assert product_id_of("0111586001#txt", {}) == "0111586001"
    assert product_id_of("0111586001#txt", None) == "0111586001"


# ── errors ──────────────────────────────────────────────────────────────────────────
class _RpcError(Exception):
    def __init__(self, name):
        self._name = name

    def code(self):
        return SimpleNamespace(name=self._name)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_RpcError("DEADLINE_EXCEEDED"), VectorIndexTimeout),
        (_RpcError("UNAVAILABLE"), VectorIndexUnavailable),
        (_RpcError("INVALID_ARGUMENT"), VectorIndexRequestError),
        (TimeoutError("slow"), VectorIndexTimeout),
        (ConnectionError("reset"), VectorIndexUnavailable),
        (type("ApiExc", (Exception,), {"status": 503})(), VectorIndexUnavailable),
        (type("ApiExc", (Exception,), {"status": 400})(), VectorIndexRequestError),
        (RuntimeError("?"), VectorIndexUnavailable),
    ],
)
def test_translate_maps_sdk_errors_to_contract_errors(exc, expected):
    assert isinstance(translate(exc, "query x"), expected)


# ── index ───────────────────────────────────────────────────────────────────────────
class _FakeHandle:
    """Records calls like the Pinecone gRPC index handle and answers with SimpleNamespaces."""

    def __init__(self):
        self.calls = []
        self.raise_on = None

    def _record(self, name, kwargs):
        self.calls.append((name, kwargs))
        if self.raise_on == name:
            raise _RpcError("UNAVAILABLE")

    def query(self, **kwargs):
        self._record("query", kwargs)
        return SimpleNamespace(
            matches=[
                SimpleNamespace(id="0111586001#txt", score=0.9, metadata={"product_id": "0111586001", "name": "Tights"}),
                SimpleNamespace(id="0118458003#txt", score=0.5, metadata=None),
            ]
        )

    def fetch(self, ids, namespace):
        self._record("fetch", {"ids": ids, "namespace": namespace})
        return SimpleNamespace(vectors={i: SimpleNamespace(id=i, values=[0.0], metadata={"name": i}) for i in ids if i != "missing"})

    def list_paginated(self, prefix, limit, pagination_token, namespace):
        self._record("list", {"token": pagination_token, "namespace": namespace})
        if pagination_token is None:
            return SimpleNamespace(vectors=[SimpleNamespace(id="a#img"), SimpleNamespace(id="b#img")], pagination=SimpleNamespace(next="p2"))
        return SimpleNamespace(vectors=[SimpleNamespace(id="c#img")], pagination=None)

    def upsert(self, vectors, namespace):
        self._record("upsert", {"n": len(vectors), "namespace": namespace})

    def describe_index_stats(self):
        self._record("stats", {})
        return SimpleNamespace(dimension=4, total_vector_count=3, namespaces={"Fashion Product": SimpleNamespace(vector_count=3)})


def _index(handle=None):
    return PineconeVectorIndex(handle or _FakeHandle(), name="fashion-text-1024", namespace="Fashion Product", dimension=4)


def test_query_sends_namespace_filter_and_maps_matches():
    handle = _FakeHandle()
    matches = _index(handle).query([0.1] * 4, top_k=2, filter=MetadataFilter(equals={"kind": "txt"}))
    name, kwargs = handle.calls[0]
    assert name == "query"
    assert kwargs["namespace"] == "Fashion Product"
    assert kwargs["filter"] == {"kind": {"$eq": "txt"}}
    assert kwargs["include_metadata"] is True
    assert [(m.product_id, m.score) for m in matches] == [("0111586001", 0.9), ("0118458003", 0.5)]


def test_query_rejects_a_vector_of_the_wrong_size_before_calling_pinecone():
    handle = _FakeHandle()
    with pytest.raises(VectorIndexRequestError):
        _index(handle).query([0.1] * 3, top_k=2)
    assert handle.calls == []


def test_query_by_id_sends_the_id_not_a_vector():
    handle = _FakeHandle()
    _index(handle).query_by_id("0111586001#img", top_k=5)
    kwargs = handle.calls[0][1]
    assert kwargs["id"] == "0111586001#img" and "vector" not in kwargs


def test_fetch_skips_missing_ids():
    records = _index().fetch(["0111586001#txt", "missing"])
    assert list(records) == ["0111586001#txt"]
    assert records["0111586001#txt"].product_id == "0111586001"


def test_list_ids_follows_pagination_tokens():
    handle = _FakeHandle()
    assert list(_index(handle).list_ids()) == ["a#img", "b#img", "c#img"]
    assert [c[1]["token"] for c in handle.calls] == [None, "p2"]


def test_upsert_batches_and_validates_dimensions():
    handle = _FakeHandle()
    records = [UpsertRecord(f"{i:010d}#txt", [0.0] * 4, {"product_id": f"{i:010d}"}) for i in range(250)]
    assert _index(handle).upsert(records) == 250
    assert [c[1]["n"] for c in handle.calls] == [100, 100, 50]
    with pytest.raises(VectorIndexRequestError):
        _index().upsert([UpsertRecord("x#txt", [0.0] * 3, {})])


def test_stats_maps_namespaces():
    stats = _index().stats()
    assert (stats.total_vectors, stats.dimension, dict(stats.namespaces)) == (3, 4, {"Fashion Product": 3})


def test_sdk_failures_become_contract_errors():
    handle = _FakeHandle()
    handle.raise_on = "query"
    with pytest.raises(VectorIndexUnavailable, match="fashion-text-1024"):
        _index(handle).query([0.1] * 4, top_k=1)
