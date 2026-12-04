"""``PineconeVectorIndex``: ``BaseVectorIndex`` over one Pinecone serverless index.

Uses the gRPC data-plane client (``PineconeGRPC(...).Index(name)``), the fastest path for
query, fetch and upsert. The index handle is injected, so tests pass a fake with the same
methods; ``app/tools/factory.py`` creates the real one.

Every call is wrapped so that only ``VectorIndexError`` subclasses leave this class
(see ``errors.py``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from typing import Any

from app.tools.vector_index.base import (
    BaseVectorIndex,
    IndexStats,
    MetadataFilter,
    StoredRecord,
    UpsertRecord,
    VectorIndexRequestError,
    VectorMatch,
)
from app.tools.vector_index.pinecone.errors import translate
from app.tools.vector_index.pinecone.filters import to_pinecone_filter
from app.tools.vector_index.pinecone.mapping import to_match, to_record

logger = logging.getLogger(__name__)

# Pinecone limits per request (serverless): fetch takes at most 1000 IDs, upsert at most
# 1000 records / 2 MB. 100 records of 1024 floats plus metadata stay well under 2 MB.
_FETCH_BATCH = 1000
_UPSERT_BATCH = 100
# IDs per list page; 100 is the API maximum.
_LIST_PAGE = 100


class PineconeVectorIndex(BaseVectorIndex):
    """One Pinecone index and namespace.

    Thread-safety: the gRPC index handle is safe to share between threads, so one instance
    serves every request.

    Args:
        index: A Pinecone data-plane index handle (gRPC or REST) exposing ``query``,
            ``fetch``, ``upsert``, ``list_paginated`` and ``describe_index_stats``.
        name: Index name, for logs and stats.
        namespace: Namespace every call is scoped to.
        dimension: Vector length the index was created with.
    """

    def __init__(self, index: Any, *, name: str, namespace: str, dimension: int) -> None:
        self._index = index
        self._name = name
        self._namespace = namespace
        self._dimension = dimension

    @property
    def name(self) -> str:
        """Index name."""
        return self._name

    @property
    def dimension(self) -> int:
        """Vector length the index accepts."""
        return self._dimension

    def query(
        self, vector: Sequence[float], top_k: int, filter: MetadataFilter | None = None
    ) -> list[VectorMatch]:
        """Find the records closest to ``vector`` (see ``BaseVectorIndex.query``)."""
        if len(vector) != self._dimension:
            raise VectorIndexRequestError(
                f"Query vector has {len(vector)} dims; '{self._name}' expects {self._dimension}."
            )
        return self._query(action="query", vector=list(vector), top_k=top_k, filter=filter)

    def query_by_id(
        self, vector_id: str, top_k: int, filter: MetadataFilter | None = None
    ) -> list[VectorMatch]:
        """Find the records closest to a stored vector (see ``BaseVectorIndex.query_by_id``)."""
        return self._query(action="query by id", id=vector_id, top_k=top_k, filter=filter)

    def fetch(self, ids: Sequence[str]) -> dict[str, StoredRecord]:
        """Read records by ID, in batches of 1000 (see ``BaseVectorIndex.fetch``)."""
        found: dict[str, StoredRecord] = {}
        for start in range(0, len(ids), _FETCH_BATCH):
            batch = list(ids[start : start + _FETCH_BATCH])
            try:
                response = self._index.fetch(ids=batch, namespace=self._namespace)
            except Exception as exc:
                raise translate(exc, f"fetch from {self._name}") from exc
            for vector_id, raw in (response.vectors or {}).items():
                found[vector_id] = to_record(vector_id, raw)
        return found

    def list_ids(self, prefix: str | None = None) -> Iterator[str]:
        """Iterate over every vector ID, page by page (see ``BaseVectorIndex.list_ids``)."""
        token: str | None = None
        while True:
            try:
                page = self._index.list_paginated(
                    prefix=prefix,
                    limit=_LIST_PAGE,
                    pagination_token=token,
                    namespace=self._namespace,
                )
            except Exception as exc:
                raise translate(exc, f"list {self._name}") from exc
            for item in page.vectors or []:
                yield item.id
            token = getattr(page.pagination, "next", None) if page.pagination else None
            if not token:
                return

    def upsert(self, records: Sequence[UpsertRecord]) -> int:
        """Insert or replace records, in batches of 100 (see ``BaseVectorIndex.upsert``)."""
        for record in records:
            if len(record.values) != self._dimension:
                raise VectorIndexRequestError(
                    f"Record {record.id} has {len(record.values)} dims; "
                    f"'{self._name}' expects {self._dimension}."
                )
        written = 0
        for start in range(0, len(records), _UPSERT_BATCH):
            batch = records[start : start + _UPSERT_BATCH]
            payload = [(r.id, list(r.values), dict(r.metadata)) for r in batch]
            try:
                self._index.upsert(vectors=payload, namespace=self._namespace)
            except Exception as exc:
                raise translate(exc, f"upsert into {self._name}") from exc
            written += len(batch)
        return written

    def stats(self) -> IndexStats:
        """Return the index size (see ``BaseVectorIndex.stats``)."""
        try:
            raw = self._index.describe_index_stats()
        except Exception as exc:
            raise translate(exc, f"describe {self._name}") from exc
        namespaces = {
            name: int(getattr(summary, "vector_count", 0) or 0)
            for name, summary in (raw.namespaces or {}).items()
        }
        return IndexStats(
            name=self._name,
            dimension=int(raw.dimension or self._dimension),
            total_vectors=int(raw.total_vector_count or 0),
            namespaces=namespaces,
        )

    def _query(self, *, action: str, top_k: int, filter: MetadataFilter | None, **target: Any) -> list[VectorMatch]:
        """Run one query by ``vector=`` or ``id=`` and map the matches."""
        if top_k < 1:
            raise VectorIndexRequestError(f"top_k must be >= 1, got {top_k}")
        try:
            response = self._index.query(
                **target,
                top_k=top_k,
                filter=to_pinecone_filter(filter),
                namespace=self._namespace,
                include_metadata=True,
            )
        except Exception as exc:
            raise translate(exc, f"{action} on {self._name}") from exc
        return [to_match(raw) for raw in response.matches or []]
