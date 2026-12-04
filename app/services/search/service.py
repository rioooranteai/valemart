"""``SearchService``: search the catalogue by words, by photo, or both.

Flow of one request:

1. Validate the input (query length, ``top_k``, ``image_weight``, department).
2. Build one ``MetadataFilter`` from the ``SearchFilters``.
3. Run the needed branches (``retrieval.py``). In a hybrid search both branches run at the
   same time on the ``ModelExecutor``, so the slower one sets the latency, not the sum.
4. Rank: a single branch keeps its own order; hybrid fuses the two orders with weighted
   RRF (``fusion.py``) and builds the hits (``ranking.py``).
5. Keep at most ``max_per_design`` colourways of a design (``diversity.py``), then cut
   to ``top_k``.

Tool failures are translated to domain errors by ``upstream_errors``; a reranker failure is
not an error (the text branch keeps the vector order and ``SearchResult.reranked`` is False).
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from PIL import Image

from app.core.concurrency import ModelExecutor
from app.core.errors import ValidationError
from app.services.product.catalog import department_by_slug
from app.services.search import ranking
from app.services.search.diversity import cap_per_design
from app.services.search.fusion import weighted_rrf
from app.services.search.model import (
    ProductHit,
    SearchFilters,
    SearchMode,
    SearchResult,
    Source,
)
from app.services.search.retrieval import ImageRetriever, TextRetrieval, TextRetriever
from app.services.upstream import upstream_errors
from app.tools.vector_index.base import MetadataFilter, VectorMatch

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


@dataclass(frozen=True)
class SearchLimits:
    """Bounds and defaults applied to every search request.

    Attributes:
        default_top_k: Results when the caller does not say.
        max_top_k: Largest ``top_k`` accepted.
        default_image_weight: ``alpha`` of a hybrid search when the caller does not say.
        max_query_chars: Longest text query accepted.
        rrf_k: RRF damping constant (see ``fusion.weighted_rrf``).
        max_per_design: Colourways of one design kept in a result list (0 = no cap).
    """

    default_top_k: int = 24
    max_top_k: int = 50
    default_image_weight: float = 0.5
    max_query_chars: int = 500
    rrf_k: int = 60
    max_per_design: int = 2


class SearchService:
    """The search use cases.

    Args:
        image: The photo branch.
        text: The words branch.
        executor: Runs the two branches of a hybrid search concurrently.
        limits: Request bounds and defaults.
    """

    def __init__(
        self,
        image: ImageRetriever,
        text: TextRetriever,
        executor: ModelExecutor,
        limits: SearchLimits | None = None,
    ) -> None:
        self._image = image
        self._text = text
        self._executor = executor
        self._limits = limits or SearchLimits()

    @property
    def limits(self) -> SearchLimits:
        """The bounds and defaults this service applies."""
        return self._limits

    # ── Use cases ──────────────────────────────────────────────────────────────────
    def search_text(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
        rerank: bool = True,
    ) -> SearchResult:
        """Search by words.

        Args:
            query: The search words.
            top_k: Number of results; defaults to ``limits.default_top_k``.
            filters: Optional department / category.
            rerank: False keeps the vector order of the candidates.

        Returns:
            Products ordered by reranker score (vector similarity without reranking).

        Raises:
            ValidationError: For an empty or too long query, a bad ``top_k`` or an unknown
                department.
            UpstreamError: When the vector index is unavailable.
            UpstreamTimeout: When it timed out.
        """
        query = self._clean_query(query, required=True)
        top_k = self._top_k(top_k)
        flt = self._filter(filters)
        started = time.perf_counter()
        with upstream_errors("text search"):
            retrieval = self._text.retrieve(query, flt, rerank=rerank)
        text_ms = _ms_since(started)
        return SearchResult(
            mode=SearchMode.TEXT,
            hits=self._finish(ranking.single_source_hits(retrieval.matches, Source.TEXT), top_k),
            reranked=retrieval.reranked,
            timings_ms={"text": text_ms, "total": _ms_since(started)},
        )

    def search_image(
        self, image: Image.Image, *, top_k: int | None = None, filters: SearchFilters | None = None
    ) -> SearchResult:
        """Search by photo.

        Args:
            image: The query photo (RGB; the API layer decodes and checks the upload).
            top_k: Number of results; defaults to ``limits.default_top_k``.
            filters: Optional department / category.

        Returns:
            Products ordered by visual similarity.

        Raises:
            ValidationError: For a bad ``top_k`` or an unknown department.
            UpstreamError: When the vector index is unavailable.
            UpstreamTimeout: When it timed out.
            InternalError: When the image encoder failed.
        """
        top_k = self._top_k(top_k)
        flt = self._filter(filters)
        started = time.perf_counter()
        with upstream_errors("image search"):
            matches = self._image.retrieve(image, flt)
        image_ms = _ms_since(started)
        return SearchResult(
            mode=SearchMode.IMAGE,
            hits=self._finish(ranking.single_source_hits(matches, Source.IMAGE), top_k),
            timings_ms={"image": image_ms, "total": _ms_since(started)},
        )

    def search_hybrid(
        self,
        image: Image.Image,
        query: str,
        *,
        image_weight: float | None = None,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
        rerank: bool = True,
    ) -> SearchResult:
        """Search by photo and words together ("this, but in black").

        Args:
            image: The query photo (RGB).
            query: Words that refine the photo.
            image_weight: ``alpha`` in ``[0, 1]``: how much the photo counts against the
                words; defaults to ``limits.default_image_weight``.
            top_k: Number of results; defaults to ``limits.default_top_k``.
            filters: Optional department / category, applied to both branches.
            rerank: False keeps the vector order of the words branch before fusion.

        Returns:
            Products ordered by fused RRF score.

        Raises:
            ValidationError: For an empty or too long query, a bad ``top_k`` or
                ``image_weight``, or an unknown department.
            UpstreamError: When the vector index is unavailable.
            UpstreamTimeout: When it timed out.
            InternalError: When an encoder failed.
        """
        query = self._clean_query(query, required=True)
        top_k = self._top_k(top_k)
        alpha = self._image_weight(image_weight)
        flt = self._filter(filters)

        started = time.perf_counter()
        image_future = self._executor.submit(_timed_call, self._image.retrieve, image, flt)
        text_future = self._executor.submit(
            _timed_call, functools.partial(self._text.retrieve, rerank=rerank), query, flt
        )
        with upstream_errors("hybrid search"):
            # Wait for both before raising, so no branch keeps running after a failure.
            image_outcome, text_outcome = image_future.exception(), text_future.exception()
            for outcome in (image_outcome, text_outcome):
                if outcome is not None:
                    raise outcome
            image_matches, image_ms = image_future.result()
            text_retrieval, text_ms = text_future.result()

        fusion_started = time.perf_counter()
        hits = self._finish(_fuse(image_matches, text_retrieval, alpha, self._limits.rrf_k), top_k)
        return SearchResult(
            mode=SearchMode.HYBRID,
            hits=hits,
            reranked=text_retrieval.reranked,
            timings_ms={
                "image": image_ms,
                "text": text_ms,
                "fusion": _ms_since(fusion_started),
                "total": _ms_since(started),
            },
        )

    def _finish(self, hits: list[ProductHit], top_k: int) -> list[ProductHit]:
        """Cap colourways per design, then cut to ``top_k`` (best first throughout)."""
        varied = cap_per_design(hits, lambda h: h.product.product_code, self._limits.max_per_design)
        return varied[:top_k]

    # ── Validation ─────────────────────────────────────────────────────────────────
    def _clean_query(self, query: str | None, *, required: bool) -> str:
        cleaned = " ".join((query or "").split())
        if required and not cleaned:
            raise ValidationError("Type what you are looking for.", code="EMPTY_QUERY")
        if len(cleaned) > self._limits.max_query_chars:
            raise ValidationError(
                f"The search text is limited to {self._limits.max_query_chars} characters.",
                code="QUERY_TOO_LONG",
            )
        return cleaned

    def _top_k(self, top_k: int | None) -> int:
        if top_k is None:
            return self._limits.default_top_k
        if not 1 <= top_k <= self._limits.max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._limits.max_top_k}.", code="INVALID_TOP_K"
            )
        return top_k

    def _image_weight(self, weight: float | None) -> float:
        if weight is None:
            return self._limits.default_image_weight
        if not 0.0 <= weight <= 1.0:
            raise ValidationError("image_weight must be between 0 and 1.", code="INVALID_IMAGE_WEIGHT")
        return weight

    @staticmethod
    def _filter(filters: SearchFilters | None) -> MetadataFilter | None:
        if filters is None:
            return None
        equals: dict[str, str] = {}
        if filters.department:
            department = department_by_slug(filters.department)
            if department is None:
                raise ValidationError("Unknown department.", code="UNKNOWN_DEPARTMENT")
            equals["index_group"] = department.index_group
        if filters.category and filters.category.strip():
            equals["category"] = filters.category.strip()
        return MetadataFilter(equals=equals) if equals else None


def _fuse(
    image_matches: list[VectorMatch],
    text: TextRetrieval,
    alpha: float,
    rrf_k: int,
) -> list[ProductHit]:
    fused = weighted_rrf(
        ranking.ranking_of(image_matches), ranking.ranking_of(text.matches), alpha=alpha, k=rrf_k
    )
    return ranking.fused_hits(fused, image_matches, text.matches)


def _timed_call(fn: Callable[..., _T], *args: object) -> tuple[_T, float]:
    started = time.perf_counter()
    return fn(*args), _ms_since(started)


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
