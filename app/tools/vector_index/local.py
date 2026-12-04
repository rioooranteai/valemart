"""``LocalVectorIndex``: exact nearest-neighbour search in memory, stored as files on disk.

A stand-in for the hosted index on one machine: no network, no quota, no egress. Built
with the same pipeline and encoders as the hosted index (``devtools.build_index`` with
``VECTOR_INDEX_PROVIDER=local``), so it holds the same vectors; it searches exactly
(every vector is compared), where the hosted index searches approximately.

Layout: one folder per index, one ``part-NNNNN.npz`` (IDs + float32 vectors) and
``part-NNNNN.json`` (metadata) per upsert call. Parts are only ever added, so an
interrupted build resumes; a later part replaces an earlier record with the same ID.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.tools.vector_index.base import (
    BaseVectorIndex,
    IndexStats,
    MetadataFilter,
    StoredRecord,
    UpsertRecord,
    VectorIndexRequestError,
    VectorIndexUnavailable,
    VectorMatch,
)

PRODUCT_ID_FIELD = "product_id"


class LocalVectorIndex(BaseVectorIndex):
    """One index in a local folder.

    Args:
        directory: Folder of this index (created on the first upsert).
        name: Index name, for logs and stats.
        dimension: Vector length.
    """

    def __init__(self, directory: Path, *, name: str, dimension: int) -> None:
        self._dir = Path(directory)
        self._name = name
        self._dimension = dimension
        self._lock = threading.Lock()
        self._loaded = False
        self._ids: list[str] = []
        self._row: dict[str, int] = {}
        self._metadata: list[dict[str, Any]] = []
        self._vectors = np.zeros((0, dimension), dtype=np.float32)  # unit length
        self._columns: dict[str, np.ndarray] = {}

    @property
    def name(self) -> str:
        """Index name."""
        return self._name

    @property
    def dimension(self) -> int:
        """Vector length."""
        return self._dimension

    # ── storage ──────────────────────────────────────────────────────────────

    def _parts(self) -> list[Path]:
        if not self._dir.is_dir():
            return []
        return sorted(p for p in self._dir.glob("part-*.npz") if not p.name.endswith(".tmp.npz"))

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            ids: list[str] = []
            metadata: list[dict[str, Any]] = []
            blocks: list[np.ndarray] = []
            for part in self._parts():
                with np.load(part, allow_pickle=False) as data:
                    ids.extend(str(i) for i in data["ids"])
                    blocks.append(data["vectors"].astype(np.float32, copy=False))
                metadata.extend(json.loads(part.with_suffix(".json").read_text(encoding="utf-8")))
            vectors = np.concatenate(blocks) if blocks else np.zeros((0, self._dimension), np.float32)
            self._set(ids, metadata, vectors)
            self._loaded = True

    def _set(self, ids: list[str], metadata: list[dict[str, Any]], vectors: np.ndarray) -> None:
        # A later record with the same ID wins.
        last = {vid: n for n, vid in enumerate(ids)}
        keep = sorted(last.values())
        self._ids = [ids[n] for n in keep]
        self._metadata = [metadata[n] for n in keep]
        kept = vectors[keep] if len(keep) != len(ids) else vectors
        norms = np.linalg.norm(kept, axis=1, keepdims=True)
        self._vectors = (kept / np.where(norms == 0, 1, norms)).astype(np.float32)
        self._row = {vid: n for n, vid in enumerate(self._ids)}
        self._columns = {}

    def _column(self, name: str) -> np.ndarray:
        if name not in self._columns:
            self._columns[name] = np.array([m.get(name) for m in self._metadata], dtype=object)
        return self._columns[name]

    # ── search ───────────────────────────────────────────────────────────────

    def _mask(self, flt: MetadataFilter | None) -> np.ndarray | None:
        if flt is None or flt.is_empty():
            return None
        mask = np.ones(len(self._ids), dtype=bool)
        for field, value in flt.equals.items():
            mask &= self._column(field) == value
        for field, value in flt.not_equals.items():
            mask &= self._column(field) != value
        for field, values in flt.any_of.items():
            mask &= np.isin(self._column(field), list(values))
        if flt.exclude_product_ids:
            mask &= ~np.isin(self._column(PRODUCT_ID_FIELD), list(flt.exclude_product_ids))
        return mask

    def _search(self, query: np.ndarray, top_k: int, flt: MetadataFilter | None) -> list[VectorMatch]:
        if top_k < 1:
            raise VectorIndexRequestError(f"top_k must be at least 1, got {top_k}")
        scores = self._vectors @ query
        mask = self._mask(flt)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        k = min(top_k, int(np.isfinite(scores).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [self._match(int(n), float(scores[n])) for n in top]

    def _match(self, row: int, score: float) -> VectorMatch:
        metadata = self._metadata[row]
        vid = self._ids[row]
        return VectorMatch(id=vid, product_id=_product_id(vid, metadata), score=score, metadata=metadata)

    def query(
        self, vector: Sequence[float], top_k: int, filter: MetadataFilter | None = None  # noqa: A002
    ) -> list[VectorMatch]:
        """Exact cosine search (see ``BaseVectorIndex.query``)."""
        self._ensure_loaded()
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (self._dimension,):
            raise VectorIndexRequestError(
                f"vector has {query.size} values; {self._name} expects {self._dimension}"
            )
        norm = float(np.linalg.norm(query))
        return self._search(query / (norm or 1.0), top_k, filter)

    def query_by_id(
        self, vector_id: str, top_k: int, filter: MetadataFilter | None = None  # noqa: A002
    ) -> list[VectorMatch]:
        """Search with a stored vector (see ``BaseVectorIndex.query_by_id``)."""
        self._ensure_loaded()
        row = self._row.get(vector_id)
        return [] if row is None else self._search(self._vectors[row], top_k, filter)

    def fetch(self, ids: Sequence[str]) -> dict[str, StoredRecord]:
        """Read records by ID (see ``BaseVectorIndex.fetch``)."""
        self._ensure_loaded()
        out = {}
        for vid in ids:
            row = self._row.get(vid)
            if row is not None:
                metadata = self._metadata[row]
                out[vid] = StoredRecord(id=vid, product_id=_product_id(vid, metadata), metadata=metadata)
        return out

    def list_ids(self, prefix: str | None = None) -> Iterator[str]:
        """Every vector ID, optionally only those starting with ``prefix``."""
        self._ensure_loaded()
        yield from (vid for vid in list(self._ids) if prefix is None or vid.startswith(prefix))

    # ── writes ───────────────────────────────────────────────────────────────

    def upsert(self, records: Sequence[UpsertRecord]) -> int:
        """Write the records as one new part on disk; returns how many were written."""
        if not records:
            return 0
        vectors = np.asarray([r.values for r in records], dtype=np.float32)
        if vectors.shape[1] != self._dimension:
            raise VectorIndexRequestError(
                f"vectors have {vectors.shape[1]} values; {self._name} expects {self._dimension}"
            )
        self._ensure_loaded()
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            parts = self._parts()
            n = int(parts[-1].stem.split("-")[1]) + 1 if parts else 0
            path = self._dir / f"part-{n:05d}.npz"
            ids = [r.id for r in records]
            metadata = [dict(r.metadata) for r in records]
            # Metadata first, vectors last via a rename: a part exists only once complete.
            path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
            partial = self._dir / f"part-{n:05d}.tmp.npz"
            np.savez(partial, ids=np.array(ids), vectors=vectors)
            partial.replace(path)
            self._set(self._ids + ids, self._metadata + metadata, np.concatenate([self._vectors, vectors]))
        return len(records)

    def stats(self) -> IndexStats:
        """Number of records."""
        self._ensure_loaded()
        return IndexStats(
            name=self._name, dimension=self._dimension, total_vectors=len(self._ids),
            namespaces={"": len(self._ids)},
        )

    def heartbeat(self) -> None:
        """Raise ``VectorIndexUnavailable`` when the index folder holds no part."""
        if not self._parts():
            raise VectorIndexUnavailable(f"local index {self._name} is empty or missing: {self._dir}")


def _product_id(vector_id: str, metadata: Mapping[str, Any]) -> str:
    return str(metadata.get(PRODUCT_ID_FIELD) or vector_id.split("#", 1)[0])
