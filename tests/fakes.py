"""In-memory tools for unit tests.

Every fake subclasses the real contract (``Base…``), so Python refuses to instantiate it
if the contract gains an abstract method the fake does not implement: fakes cannot drift
from the interface the services rely on.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from app.tools.encoders.base import BaseImageEncoder, BaseTextEncoder, EncoderInfo, Vector
from app.tools.image_store.base import BaseImageStore, StoredImage, is_valid_product_id
from app.tools.reranker.base import BaseReranker, RerankHit
from app.tools.vector_index.base import (
    BaseVectorIndex,
    IndexStats,
    MetadataFilter,
    StoredRecord,
    UpsertRecord,
    VectorMatch,
)


def _unit(values: Sequence[float]) -> Vector:
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def text_vector(text: str, dim: int = 8) -> Vector:
    """Deterministic unit vector for a string (same text → same vector)."""
    digest = hashlib.sha256(text.encode()).digest()
    return _unit([digest[i] - 127.5 for i in range(dim)])


def image_vector(image: Image.Image, dim: int = 8) -> Vector:
    """Deterministic unit vector for an image, from its size and first pixel."""
    pixel = image.getpixel((0, 0))
    return text_vector(f"{image.size}{pixel}", dim)


class FakeImageEncoder(BaseImageEncoder):
    def __init__(self, dim: int = 8) -> None:
        self.calls: list[int] = []
        self._info = EncoderInfo(model="fake-siglip", device="cpu", dim=dim)

    @property
    def info(self) -> EncoderInfo:
        return self._info

    def encode(self, images: Sequence[Image.Image]) -> list[Vector]:
        self.calls.append(len(images))
        return [image_vector(image, self._info.dim) for image in images]


class FakeTextEncoder(BaseTextEncoder):
    def __init__(self, dim: int = 8) -> None:
        self.calls: list[list[str]] = []
        self._info = EncoderInfo(model="fake-bge", device="cpu", dim=dim)

    @property
    def info(self) -> EncoderInfo:
        return self._info

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        self.calls.append(list(texts))
        return [text_vector(text, self._info.dim) for text in texts]


@dataclass
class _Row:
    values: Vector
    metadata: dict[str, Any] = field(default_factory=dict)


class FakeVectorIndex(BaseVectorIndex):
    """Exact cosine search over a dict, with the ``MetadataFilter`` semantics."""

    def __init__(self, name: str = "fake-index", dim: int = 8) -> None:
        self._name = name
        self._dim = dim
        self.rows: dict[str, _Row] = {}
        self.queries: list[dict[str, Any]] = []
        self.fail_with: Exception | None = None

    # Test helper -------------------------------------------------------------------
    def add(self, vector_id: str, values: Vector, **metadata: Any) -> None:
        metadata.setdefault("product_id", vector_id.split("#", 1)[0])
        self.rows[vector_id] = _Row(list(values), dict(metadata))

    # Contract ----------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        return self._dim

    def query(self, vector, top_k, filter=None) -> list[VectorMatch]:
        self._maybe_fail()
        self.queries.append({"vector": list(vector), "top_k": top_k, "filter": filter})
        return self._nearest(list(vector), top_k, filter)

    def query_by_id(self, vector_id, top_k, filter=None) -> list[VectorMatch]:
        self._maybe_fail()
        self.queries.append({"id": vector_id, "top_k": top_k, "filter": filter})
        row = self.rows.get(vector_id)
        return [] if row is None else self._nearest(row.values, top_k, filter)

    def fetch(self, ids) -> dict[str, StoredRecord]:
        self._maybe_fail()
        return {
            vid: StoredRecord(vid, self.rows[vid].metadata["product_id"], dict(self.rows[vid].metadata))
            for vid in ids
            if vid in self.rows
        }

    def list_ids(self, prefix=None) -> Iterator[str]:
        self._maybe_fail()
        yield from (vid for vid in sorted(self.rows) if prefix is None or vid.startswith(prefix))

    def upsert(self, records: Sequence[UpsertRecord]) -> int:
        self._maybe_fail()
        for record in records:
            self.rows[record.id] = _Row(list(record.values), dict(record.metadata))
        return len(records)

    def stats(self) -> IndexStats:
        self._maybe_fail()
        return IndexStats(self._name, self._dim, len(self.rows), {"ns": len(self.rows)})

    # Internals ---------------------------------------------------------------------
    def _maybe_fail(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def _nearest(self, vector: Vector, top_k: int, flt: MetadataFilter | None) -> list[VectorMatch]:
        scored = [
            VectorMatch(vid, row.metadata["product_id"], sum(a * b for a, b in zip(vector, row.values, strict=True)), dict(row.metadata))
            for vid, row in self.rows.items()
            if _passes(row.metadata, flt)
        ]
        scored.sort(key=lambda m: (-m.score, m.id))
        return scored[:top_k]


def _passes(metadata: Mapping[str, Any], flt: MetadataFilter | None) -> bool:
    if flt is None:
        return True
    if any(metadata.get(k) != v for k, v in flt.equals.items()):
        return False
    if any(metadata.get(k) == v for k, v in flt.not_equals.items()):
        return False
    if any(metadata.get(k) not in vs for k, vs in flt.any_of.items()):
        return False
    return metadata.get("product_id") not in set(flt.exclude_product_ids)


class FakeReranker(BaseReranker):
    """Scores each document by the number of query words it contains."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []
        self.fail_with: Exception | None = None

    @property
    def model(self) -> str:
        return "fake-rerank"

    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankHit]:
        self.calls.append((query, list(documents), top_n))
        if self.fail_with is not None:
            raise self.fail_with
        words = set(query.lower().split())
        hits = [
            RerankHit(i, float(sum(word in doc.lower() for word in words)))
            for i, doc in enumerate(documents)
        ]
        hits.sort(key=lambda h: (-h.score, h.index))
        return hits[:top_n]


class FakeImageStore(BaseImageStore):
    def __init__(self, images: Mapping[str, Image.Image] | None = None) -> None:
        self.images = dict(images or {})

    def find(self, product_id: str) -> StoredImage | None:
        if not is_valid_product_id(product_id) or product_id not in self.images:
            return None
        return StoredImage(Path(f"/fake/{product_id}.jpg"), "image/jpeg")

    def load(self, product_id: str) -> Image.Image | None:
        return self.images.get(product_id) if self.find(product_id) else None

    def count(self) -> int:
        return len(self.images)
