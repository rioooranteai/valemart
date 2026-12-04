"""``/products``: product page and "more like this"."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_product_service, get_recommendation_service
from app.api.schemas.product import ProductDetail
from app.api.schemas.search import RecommendationsResponse, SearchHitOut
from app.core.config import app_config
from app.services.product.service import ProductService
from app.services.recommendation.service import RecommendationService

router = APIRouter(prefix="/products", tags=["Products"])


@router.get("/{product_id}", response_model=ProductDetail, summary="Product details")
def get_product(
    product_id: str, products: Annotated[ProductService, Depends(get_product_service)]
) -> ProductDetail:
    """Return one product."""
    return ProductDetail.from_product(products.get(product_id), app_config.API_PREFIX)


@router.get(
    "/{product_id}/recommendations",
    response_model=RecommendationsResponse,
    summary="Visually similar products",
)
def get_recommendations(
    product_id: str,
    recommendations: Annotated[RecommendationService, Depends(get_recommendation_service)],
    top_k: Annotated[int, Query(ge=1)] = 12,
) -> RecommendationsResponse:
    """Products that look most like this one, the product itself excluded."""
    hits = recommendations.similar(product_id, top_k=top_k)
    return RecommendationsResponse(
        product_id=product_id,
        count=len(hits),
        results=[SearchHitOut.from_domain(h, app_config.API_PREFIX) for h in hits],
    )
