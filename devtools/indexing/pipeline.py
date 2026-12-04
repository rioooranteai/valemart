"""Plan and run an index build with the application's own tools.

Products are indexed only when they have a photo, in both indexes: a product card
without a photo is useless, and the two indexes then hold the same products, which hybrid
search relies on.

The build is incremental: records already in an index are skipped, so an interrupted
build resumes where it stopped. Records are upserted batch by batch, never all at the end.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from app.tools.encoders.base import BaseImageEncoder, BaseTextEncoder
from app.tools.image_store.base import BaseImageStore
from app.tools.vector_index.base import BaseVectorIndex, UpsertRecord
from devtools.indexing.documents import Document

logger = logging.getLogger(__name__)


class Kind(StrEnum):
    """The two record kinds; also the vector ID suffix (``<product_id>#img``)."""

    IMAGE = "img"
    TEXT = "txt"


def vector_id(product_id: str, kind: Kind) -> str:
    """``<product_id>#<kind>``."""
    return f"{product_id}#{kind}"


@dataclass(frozen=True)
class IndexPlan:
    """What a build will write.

    Attributes:
        todo: Documents to encode, per kind.
        already_indexed: Records skipped because they exist, per kind.
        without_photo: Products skipped because the image store has no photo.
    """

    todo: dict[Kind, list[Document]]
    already_indexed: dict[Kind, int]
    without_photo: int

    def summary(self) -> str:
        """One line per kind, for the log."""
        lines = [
            f"{kind.name.lower():5}: {len(docs):6} to write, {self.already_indexed[kind]:6} already indexed"
            for kind, docs in self.todo.items()
        ]
        return "\n".join([*lines, f"skipped (no photo): {self.without_photo}"])


@dataclass
class IndexReport:
    """What a build wrote.

    Attributes:
        written: Records upserted, per kind.
        unreadable_photos: Product IDs whose photo could not be decoded (not indexed).
    """

    written: dict[Kind, int] = field(default_factory=lambda: {k: 0 for k in Kind})
    unreadable_photos: list[str] = field(default_factory=list)


Progress = Callable[[Kind, int, int], None]


def plan_build(
    documents: Iterable[Document],
    kinds: Sequence[Kind],
    indexes: Mapping[Kind, BaseVectorIndex],
    image_store: BaseImageStore,
    limit: int | None = None,
) -> IndexPlan:
    """Decide what a build writes. Loads no model.

    Args:
        documents: Every candidate product.
        kinds: Which indexes to build.
        indexes: The index per kind.
        image_store: Product photos (products without one are skipped).
        limit: At most this many products per kind (for a test run).

    Returns:
        The plan. Reads the existing IDs of each index (one paginated listing).
    """
    with_photo, without_photo = [], 0
    for document in documents:
        if image_store.find(document.product_id) is None:
            without_photo += 1
        else:
            with_photo.append(document)

    todo: dict[Kind, list[Document]] = {}
    already: dict[Kind, int] = {}
    for kind in kinds:
        existing = set(indexes[kind].list_ids())
        pending = [d for d in with_photo if vector_id(d.product_id, kind) not in existing]
        already[kind] = len(with_photo) - len(pending)
        todo[kind] = pending[:limit] if limit is not None else pending
    return IndexPlan(todo=todo, already_indexed=already, without_photo=without_photo)


class IndexBuilder:
    """Encodes the documents of a plan and upserts them.

    Args:
        image_encoder: Encodes photos (the same one the API queries with); None when
            the plan has no image work.
        text_encoder: Encodes texts; None when the plan has no text work.
        indexes: The index per kind.
        image_store: Product photos.
        batch_size: Documents per encode + upsert round.
    """

    def __init__(
        self,
        image_encoder: BaseImageEncoder | None,
        text_encoder: BaseTextEncoder | None,
        indexes: Mapping[Kind, BaseVectorIndex],
        image_store: BaseImageStore,
        batch_size: int = 64,
    ) -> None:
        self._image_encoder = image_encoder
        self._text_encoder = text_encoder
        self._indexes = indexes
        self._images = image_store
        self._batch_size = batch_size

    def run(self, plan: IndexPlan, progress: Progress | None = None) -> IndexReport:
        """Encode and upsert everything in the plan, batch by batch.

        Args:
            plan: From ``plan()``.
            progress: Called after each batch with ``(kind, done, total)``.

        Returns:
            What was written.

        Raises:
            EncoderError: When a model fails (the build stops; rerun to resume).
            VectorIndexError: When an upsert fails (same).
        """
        report = IndexReport()
        for kind, documents in plan.todo.items():
            for start in range(0, len(documents), self._batch_size):
                batch = documents[start : start + self._batch_size]
                records = self._records(kind, batch, report)
                report.written[kind] += self._indexes[kind].upsert(records) if records else 0
                if progress:
                    progress(kind, start + len(batch), len(documents))
        return report

    def _records(self, kind: Kind, batch: list[Document], report: IndexReport) -> list[UpsertRecord]:
        if kind is Kind.TEXT:
            assert self._text_encoder is not None, "the plan has text work but no text encoder"
            vectors = self._text_encoder.encode([d.text for d in batch])
            return [_record(d, kind, v) for d, v in zip(batch, vectors, strict=True)]

        loaded = []
        for document in batch:
            try:
                image = self._images.load(document.product_id)
            except Exception:  # noqa: BLE001 - one bad photo must not stop the build
                image = None
            if image is None:
                report.unreadable_photos.append(document.product_id)
            else:
                loaded.append((document, image))
        if not loaded:
            return []
        assert self._image_encoder is not None, "the plan has image work but no image encoder"
        vectors = self._image_encoder.encode([image for _, image in loaded])
        return [_record(d, kind, v) for (d, _), v in zip(loaded, vectors, strict=True)]


def _record(document: Document, kind: Kind, values: Sequence[float]) -> UpsertRecord:
    return UpsertRecord(
        id=vector_id(document.product_id, kind),
        values=values,
        metadata={**document.metadata, "kind": str(kind), "text": document.text},
    )
