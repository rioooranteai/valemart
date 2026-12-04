"""Search requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.api.schemas.product import ProductCard
from app.services.search.model import ProductHit, SearchResult


class TextSearchRequest(BaseModel):
    """Body of ``POST /search/text``.

    Bounds are checked again by ``SearchService`` (the single source of the limits); the
    Pydantic bounds only reject obviously wrong input early.
    """

    query: str = Field(min_length=1, examples=["black ribbed beanie"])
    top_k: int | None = Field(default=None, ge=1, examples=[24])
    department: str | None = Field(default=None, examples=["men"])
    category: str | None = Field(default=None, examples=["Hat/beanie"])
    rerank: bool = Field(default=True, description="False keeps the vector order.")


class SearchHitOut(BaseModel):
    """One product in the results."""

    product: ProductCard
    score: float = Field(description="Ordering score; comparable within one response only.")
    image_score: float | None = Field(description="Cosine similarity to the photo.")
    text_score: float | None = Field(description="Reranker score for the words.")
    sources: list[str] = Field(examples=[["image", "text"]])

    @classmethod
    def from_domain(cls, hit: ProductHit, api_prefix: str) -> SearchHitOut:
        """Build from a ``ProductHit``."""
        return cls(
            product=ProductCard.from_domain(hit.product, api_prefix),
            score=hit.score,
            image_score=hit.image_score,
            text_score=hit.text_score,
            sources=[str(s) for s in hit.sources],
        )


class SearchResponse(BaseModel):
    """Search results."""

    mode: str = Field(examples=["hybrid"])
    count: int
    reranked: bool = Field(
        description="Whether the text results were reranked (False when switched off or unavailable)."
    )
    timings_ms: dict[str, float]
    results: list[SearchHitOut]

    @classmethod
    def from_domain(cls, result: SearchResult, api_prefix: str) -> SearchResponse:
        """Build from a ``SearchResult``."""
        return cls(
            mode=str(result.mode),
            count=len(result.hits),
            reranked=result.reranked,
            timings_ms=result.timings_ms,
            results=[SearchHitOut.from_domain(h, api_prefix) for h in result.hits],
        )


class RecommendationsResponse(BaseModel):
    """``GET /products/{id}/recommendations``."""

    product_id: str
    source: str = Field(examples=["image"], description="`image` or `text`.")
    count: int
    results: list[SearchHitOut]
