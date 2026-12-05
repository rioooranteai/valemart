"""Vector index contract: ``BaseVectorIndex``, its types and errors.

One ``BaseVectorIndex`` object is one index (photo vectors or text vectors) inside one
namespace. Vector IDs follow ``<product_id>#<kind>`` (``0111586001#img``,
``0111586001#txt``); every record carries a ``product_id`` in its metadata.

``MetadataFilter`` is defined here, not in a service, so services can express filters
("only Ladieswear") without knowing the vendor syntax, and tools can translate it without
importing services.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MetadataValue = str | int | float | bool

# Metadata field that holds the product ID on every Vale Mart record.
PRODUCT_ID_FIELD = "product_id"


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


@dataclass(frozen=True)
class MetadataFilter:
    """Conditions on record metadata; all of them must hold (logical AND).

    Attributes:
        equals: ``field == value`` for each entry.
        not_equals: ``field != value`` for each entry.
        any_of: ``field`` is one of the listed values, for each entry.
        exclude_product_ids: Products that must not be returned (e.g. the one being viewed).
    """

    equals: Mapping[str, MetadataValue] = field(default_factory=dict)
    not_equals: Mapping[str, MetadataValue] = field(default_factory=dict)
    any_of: Mapping[str, Sequence[MetadataValue]] = field(default_factory=dict)
    exclude_product_ids: Sequence[str] = ()

    def is_empty(self) -> bool:
        """True when the filter has no condition at all."""
        return not (self.equals or self.not_equals or self.any_of or self.exclude_product_ids)


@dataclass(frozen=True)
class VectorMatch:
    """One query result, independent of the vendor's response format.

    Attributes:
        id: Vector ID, e.g. ``0111586001#img``.
        product_id: The product the vector belongs to.
        score: Similarity to the query (cosine for both Vale Mart indexes; higher = closer).
        metadata: The stored metadata (name, category, colour, ...).
    """

    id: str
    product_id: str
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StoredRecord:
    """A record read by ID (no score).

    Attributes:
        id: Vector ID.
        product_id: The product the vector belongs to.
        metadata: The stored metadata.
    """

    id: str
    product_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UpsertRecord:
    """A record to write.

    Attributes:
        id: Vector ID, ``<product_id>#<kind>``.
        values: The vector; its length must equal the index dimension.
        metadata: Metadata to store; must include ``product_id``.
    """

    id: str
    values: Sequence[float]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class IndexStats:
    """Size of an index.

    Attributes:
        name: Index name.
        dimension: Vector length.
        total_vectors: Vectors in every namespace together.
        namespaces: Vector count per namespace.
    """

    name: str
    dimension: int
    total_vectors: int
    namespaces: Mapping[str, int] = field(default_factory=dict)


class VectorIndexError(Exception):
    """Base of every vector index failure."""


class VectorIndexUnavailable(VectorIndexError):
    """The index could not be reached or answered with a server error. Retryable."""


class VectorIndexTimeout(VectorIndexError):
    """The index did not answer in time. Retryable."""


class VectorIndexRequestError(VectorIndexError):
    """The index rejected the request (bad vector, bad filter). Not retryable."""


class BaseVectorIndex(ABC):
    """Nearest-neighbour search over one index and namespace."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Index name, for logs and stats."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector length the index accepts."""

    @abstractmethod
    def query(
        self, vector: Sequence[float], top_k: int, filter: MetadataFilter | None = None
    ) -> list[VectorMatch]:
        """Find the records closest to a vector.

        Args:
            vector: Query vector of ``dimension`` floats.
            top_k: Maximum number of matches.
            filter: Optional metadata conditions.

        Returns:
            Matches, best first.

        Raises:
            VectorIndexError: Or a subclass, when the query fails.
        """

    @abstractmethod
    def query_by_id(
        self, vector_id: str, top_k: int, filter: MetadataFilter | None = None
    ) -> list[VectorMatch]:
        """Find the records closest to a vector already stored in the index.

        Used for recommendations: the product's own stored vector is the query, so no
        model runs.

        Args:
            vector_id: ID of the stored vector to use as the query.
            top_k: Maximum number of matches (the stored vector itself may be one of them).
            filter: Optional metadata conditions.

        Returns:
            Matches, best first; empty when ``vector_id`` does not exist.

        Raises:
            VectorIndexError: Or a subclass, when the query fails.
        """

    @abstractmethod
    def fetch(self, ids: Sequence[str]) -> dict[str, StoredRecord]:
        """Read records by ID.

        Args:
            ids: Vector IDs.

        Returns:
            The records found, keyed by ID; missing IDs are absent.

        Raises:
            VectorIndexError: Or a subclass, when the read fails.
        """

    @abstractmethod
    def list_ids(self, prefix: str | None = None) -> Iterator[str]:
        """Iterate over every vector ID in the namespace.

        Args:
            prefix: Only IDs starting with this string.

        Yields:
            Vector IDs, page by page.

        Raises:
            VectorIndexError: Or a subclass, when a page cannot be read.
        """

    @abstractmethod
    def upsert(self, records: Sequence[UpsertRecord]) -> int:
        """Insert or replace records.

        Args:
            records: Records whose ``values`` have ``dimension`` floats.

        Returns:
            Number of records written.

        Raises:
            VectorIndexError: Or a subclass, when the write fails.
        """

    @abstractmethod
    def stats(self) -> IndexStats:
        """Return the index size.

        Raises:
            VectorIndexError: Or a subclass, when the index cannot be described.
        """

    def heartbeat(self) -> None:
        """Raise ``VectorIndexError`` if the index cannot be reached (readiness check)."""
        self.stats()
