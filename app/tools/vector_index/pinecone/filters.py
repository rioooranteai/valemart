"""Translate a ``MetadataFilter`` into Pinecone's metadata filter syntax.

Pinecone filters are MongoDB-style documents: ``{"field": {"$eq": value}}``, combined
with ``{"$and": [...]}``. See https://docs.pinecone.io/guides/search/filter-by-metadata.
"""

from __future__ import annotations

from typing import Any

from app.tools.vector_index.base import MetadataFilter

# Metadata field that holds the product ID on every Vale Mart record.
PRODUCT_ID_FIELD = "product_id"


def to_pinecone_filter(metadata_filter: MetadataFilter | None) -> dict[str, Any] | None:
    """Build the Pinecone filter for a ``MetadataFilter``.

    Args:
        metadata_filter: The conditions, or None.

    Returns:
        ``None`` when there is no condition (Pinecone then searches everything), a single
        condition document when there is one, else ``{"$and": [...]}``. Conditions are
        emitted in a stable order (sorted by field) so equal filters produce equal
        documents, which keeps logs and tests deterministic.
    """
    if metadata_filter is None or metadata_filter.is_empty():
        return None

    clauses: list[dict[str, Any]] = []
    for name in sorted(metadata_filter.equals):
        clauses.append({name: {"$eq": metadata_filter.equals[name]}})
    for name in sorted(metadata_filter.not_equals):
        clauses.append({name: {"$ne": metadata_filter.not_equals[name]}})
    for name in sorted(metadata_filter.any_of):
        clauses.append({name: {"$in": list(metadata_filter.any_of[name])}})
    if metadata_filter.exclude_product_ids:
        clauses.append({PRODUCT_ID_FIELD: {"$nin": list(metadata_filter.exclude_product_ids)}})

    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
