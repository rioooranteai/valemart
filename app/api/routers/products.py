"""``/products``: "New in", product page and its two recommendation rows."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import (
    get_new_in_service,
    get_product_service,
    get_recommendation_service,
)
from app.api.schemas.product import ProductCard, ProductDetail, ProductListResponse
from app.api.schemas.search import RecommendationsResponse, SearchHitOut
from app.core.config import app_config
from app.services.product.new_in import NewInService
from app.services.product.service import ProductService
from app.services.recommendation.service import RecommendationService
from app.services.search.model import Source

router = APIRouter(prefix="/products", tags=["Products"])


@router.get("", response_model=ProductListResponse, summary="New in")
def list_new_in(
    new_in: Annotated[NewInService, Depends(get_new_in_service)],
    department: Annotated[str | None, Query(description="Department slug, e.g. `women`.")] = None,
    limit: Annotated[int, Query(ge=1)] = app_config.DEFAULT_TOP_K,
) -> ProductListResponse:
    """The newest designs (highest article IDs), at most two colourways each."""
    products = new_in.latest(department=department, limit=limit)
    return ProductListResponse(
        count=len(products),
        results=[ProductCard.from_domain(p, app_config.API_PREFIX) for p in products],
    )


@router.get("/{product_id}", response_model=ProductDetail, summary="Product details")
def get_product(
    product_id: str, products: Annotated[ProductService, Depends(get_product_service)]
) -> ProductDetail:
    """Return one product."""
    return ProductDetail.from_product(products.get(product_id), app_config.API_PREFIX)


@router.get(
    "/{product_id}/recommendations",
    response_model=RecommendationsResponse,
    summary="Similar products",
)
def get_recommendations(
    product_id: str,
    recommendations: Annotated[RecommendationService, Depends(get_recommendation_service)],
    source: Annotated[
        Literal["image", "text"],
        Query(description='`image`: "Looks like this" (SigLIP 2); `text`: "You may also like" (BGE-M3).'),
    ] = "image",
    top_k: Annotated[int, Query(ge=1)] = app_config.DEFAULT_RECOMMENDATIONS,
) -> RecommendationsResponse:
    """Products nearest to this one's stored vector; never the product or its colourways."""
    hits = recommendations.similar(product_id, source=Source(source), top_k=top_k)
    return RecommendationsResponse(
        product_id=product_id,
        source=source,
        count=len(hits),
        results=[SearchHitOut.from_domain(h, app_config.API_PREFIX) for h in hits],
    )
