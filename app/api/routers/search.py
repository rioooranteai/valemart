"""``/search``: by words, by photo, or both.

Photo endpoints are ``async`` to read the upload without blocking; the model and index
calls are synchronous and run in the thread pool (``run_in_threadpool``), as FastAPI does
for plain ``def`` endpoints.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import get_search_service, get_upload_limits
from app.api.image_upload import UploadLimits, read_image
from app.api.schemas.search import SearchResponse, TextSearchRequest
from app.core.config import app_config
from app.services.search.model import SearchFilters
from app.services.search.service import SearchService

router = APIRouter(prefix="/search", tags=["Search"])

Search = Annotated[SearchService, Depends(get_search_service)]
Limits = Annotated[UploadLimits, Depends(get_upload_limits)]
Photo = Annotated[UploadFile, File(description="JPEG, PNG or WebP photo.")]
TopK = Annotated[int | None, Form(ge=1)]
Department = Annotated[str | None, Form(description="Department slug, e.g. `men`.")]
Category = Annotated[str | None, Form(description="Exact product type, e.g. `Hoodie`.")]


def _response(result) -> SearchResponse:
    return SearchResponse.from_domain(result, app_config.API_PREFIX)


@router.post("/text", response_model=SearchResponse, summary="Search by words")
def search_text(body: TextSearchRequest, search: Search) -> SearchResponse:
    """Find products matching a description; results are reranked."""
    filters = SearchFilters(department=body.department, category=body.category)
    return _response(search.search_text(body.query, top_k=body.top_k, filters=filters))


@router.post("/image", response_model=SearchResponse, summary="Search by photo")
async def search_image(
    file: Photo,
    search: Search,
    limits: Limits,
    top_k: TopK = None,
    department: Department = None,
    category: Category = None,
) -> SearchResponse:
    """Find products that look like the photo."""
    image = await read_image(file, limits)
    filters = SearchFilters(department=department, category=category)
    result = await run_in_threadpool(search.search_image, image, top_k=top_k, filters=filters)
    return _response(result)


@router.post("/hybrid", response_model=SearchResponse, summary="Search by photo and words")
async def search_hybrid(
    file: Photo,
    query: Annotated[str, Form(min_length=1, description="Words that refine the photo.")],
    search: Search,
    limits: Limits,
    image_weight: Annotated[float | None, Form(ge=0.0, le=1.0)] = None,
    top_k: TopK = None,
    department: Department = None,
    category: Category = None,
) -> SearchResponse:
    """Combine a photo with words ("this, but in black") using weighted RRF."""
    image = await read_image(file, limits)
    filters = SearchFilters(department=department, category=category)
    result = await run_in_threadpool(
        search.search_hybrid,
        image,
        query,
        image_weight=image_weight,
        top_k=top_k,
        filters=filters,
    )
    return _response(result)
