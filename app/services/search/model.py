"""Search request and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.services.product.model import ProductSummary


class SearchMode(StrEnum):
    """Which branches a search ran."""

    TEXT = "text"
    IMAGE = "image"
    HYBRID = "hybrid"


class Source(StrEnum):
    """Which branch found a product."""

    IMAGE = "image"
    TEXT = "text"


@dataclass(frozen=True)
class SearchFilters:
    """Optional narrowing of a search; every set field must match.

    Attributes:
        department: Department slug (``women``, ``men``, ...; see ``product.catalog``).
        category: Exact product type as stored (``Hoodie``).
    """

    department: str | None = None
    category: str | None = None


@dataclass(frozen=True)
class ProductHit:
    """One product in a result list.

    Attributes:
        product: The card fields.
        score: The value the list is ordered by: the cosine similarity (photo only), the
            reranker score (words only) or the fused RRF score (hybrid). Comparable within
            one result list only.
        image_score: Cosine similarity from the photo branch, when it found the product.
        text_score: Reranker (or vector, if reranking failed) score from the words branch,
            when it found the product.
        sources: Branches that found the product, photo first.
    """

    product: ProductSummary
    score: float
    image_score: float | None = None
    text_score: float | None = None
    sources: tuple[Source, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    """A completed search.

    Attributes:
        mode: The branches that ran.
        hits: Products, best first, at most the requested ``top_k``.
        reranked: Whether the reranker ordered the text results. False when reranking was
            switched off, or when the reranker failed and the vector order was kept (the
            search still succeeded, with lower quality).
        timings_ms: Duration per stage (``image``, ``text``, ``fusion``, ``total``).
    """

    mode: SearchMode
    hits: list[ProductHit]
    reranked: bool = True
    timings_ms: dict[str, float] = field(default_factory=dict)
