"""Convert Pinecone response objects into the vendor-neutral types of ``base.py``.

Works with both the gRPC and the REST client: they expose matches and vectors as objects
with ``id``, ``score`` and ``metadata`` attributes (``score`` absent on fetched vectors).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.tools.vector_index.base import StoredRecord, VectorMatch
from app.tools.vector_index.pinecone.filters import PRODUCT_ID_FIELD


def product_id_of(vector_id: str, metadata: Mapping[str, Any] | None) -> str:
    """Return the product ID of a record.

    Args:
        vector_id: The vector ID, ``<product_id>#<kind>``.
        metadata: The record metadata, which normally carries ``product_id``.

    Returns:
        ``metadata["product_id"]`` when present, else the part of the ID before ``#``.
    """
    if metadata and metadata.get(PRODUCT_ID_FIELD):
        return str(metadata[PRODUCT_ID_FIELD])
    return vector_id.split("#", 1)[0]


def to_match(raw: Any) -> VectorMatch:
    """Convert one query match.

    Args:
        raw: A Pinecone ``ScoredVector`` (``id``, ``score``, ``metadata``).

    Returns:
        The match as a ``VectorMatch``.
    """
    metadata = dict(raw.metadata or {})
    return VectorMatch(
        id=raw.id,
        product_id=product_id_of(raw.id, metadata),
        score=float(raw.score or 0.0),
        metadata=metadata,
    )


def to_record(vector_id: str, raw: Any) -> StoredRecord:
    """Convert one fetched vector.

    Args:
        vector_id: The requested ID (the key of the fetch response).
        raw: A Pinecone ``Vector`` (``id``, ``values``, ``metadata``).

    Returns:
        The record without its values (callers need the metadata, not the vector).
    """
    metadata = dict(getattr(raw, "metadata", None) or {})
    return StoredRecord(id=vector_id, product_id=product_id_of(vector_id, metadata), metadata=metadata)
