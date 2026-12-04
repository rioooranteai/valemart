"""``NewInService``: the "New in" grid shown before any search.

The catalogue has no release dates, but H&M assigns article IDs in sequence: the highest
IDs are the newest designs. The service walks the text index's IDs from the highest
three-digit prefix down (``095…``, ``094…``, ...), reads their metadata, keeps the
requested department and at most ``max_per_design`` colourways per design, and stops once
it has enough. The catalogue only changes when it is re-indexed, so each answer is cached
for the life of the process.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

from app.core.errors import ValidationError
from app.services.product.catalog import department_by_slug
from app.services.product.model import ProductSummary
from app.services.search.diversity import cap_per_design
from app.services.upstream import upstream_errors
from app.tools.vector_index.base import BaseVectorIndex, StoredRecord

logger = logging.getLogger(__name__)

# Product IDs are "0" + 9 digits; "010" … "099" covers the whole catalogue.
_PREFIXES = tuple(f"0{n:02d}" for n in range(99, 9, -1))
# IDs per fetch call (Pinecone allows up to 1000; smaller keeps responses light).
_FETCH_BATCH = 200


class NewInService:
    """Newest products, optionally of one department.

    Args:
        text_index: The text vector index (``<product_id>#txt`` records carry metadata).
        max_results: Largest ``limit`` accepted.
        max_per_design: Colourways of one design kept (0 = no cap).
    """

    def __init__(
        self, text_index: BaseVectorIndex, *, max_results: int = 50, max_per_design: int = 2
    ) -> None:
        self._index = text_index
        self._max_results = max_results
        self._max_per_design = max_per_design
        self._cache: dict[tuple[str | None, int], list[ProductSummary]] = {}
        # One lock per answer: concurrent first requests for the same department walk the
        # index once, while different departments are filled in parallel.
        self._locks: dict[tuple[str | None, int], threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def latest(self, *, department: str | None = None, limit: int = 24) -> list[ProductSummary]:
        """The newest products, newest first.

        Args:
            department: Department slug (``women``), or None for the whole store.
            limit: Number of products.

        Returns:
            Up to ``limit`` products.

        Raises:
            ValidationError: ``UNKNOWN_DEPARTMENT`` or ``INVALID_TOP_K``.
            UpstreamError: When the vector index is unavailable.
            UpstreamTimeout: When it timed out.
        """
        if not 1 <= limit <= self._max_results:
            raise ValidationError(
                f"limit must be between 1 and {self._max_results}.", code="INVALID_TOP_K"
            )
        index_group = None
        if department:
            found = department_by_slug(department)
            if found is None:
                raise ValidationError("Unknown department.", code="UNKNOWN_DEPARTMENT")
            index_group = found.index_group

        key = (index_group, limit)
        with self._locks_guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            if key not in self._cache:
                with upstream_errors("new in"):
                    self._cache[key] = self._collect(index_group, limit)
            return list(self._cache[key])

    def _collect(self, index_group: str | None, limit: int) -> list[ProductSummary]:
        picked: list[ProductSummary] = []
        for record in self._newest_records():
            if index_group and record.metadata.get("index_group") != index_group:
                continue
            candidate = ProductSummary.from_metadata(record.product_id, record.metadata)
            picked = cap_per_design([*picked, candidate], lambda p: p.product_code, self._max_per_design)
            if len(picked) == limit:
                break
        return picked

    def _newest_records(self) -> Iterator[StoredRecord]:
        """Text records, highest product ID first."""
        for prefix in _PREFIXES:
            ids = sorted((i for i in self._index.list_ids(prefix=prefix) if i.endswith("#txt")), reverse=True)
            for start in range(0, len(ids), _FETCH_BATCH):
                batch = ids[start : start + _FETCH_BATCH]
                records = self._index.fetch(batch)
                yield from (records[i] for i in batch if i in records)
