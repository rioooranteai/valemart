"""``/search``: by words (``/text``), by photo, or by photo and words (``/image``).

As in the portfolio design, a photo search with a ``text_query`` becomes the combined
search: both branches run at once and are fused with weighted RRF.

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
from app.services.search.model import SearchFilters, SearchResult
from app.services.search.service import SearchService

router = APIRouter(prefix="/search", tags=["Search"])

Search = Annotated[SearchService, Depends(get_search_service)]
Limits = Annotated[UploadLimits, Depends(get_upload_limits)]
Photo = Annotated[UploadFile, File(description="JPEG, PNG or WebP photo.")]
TextQuery = Annotated[
    str | None,
    Form(description="Optional words that refine the photo (\"in black\"); switches to photo + words."),
]
ImageWeight = Annotated[
    float | None, Form(ge=0.0, le=1.0, description="Photo vs. words, 0 to 1 (photo + words only).")
]
Rerank = Annotated[bool, Form(description="Rerank the words' candidates (photo + words only).")]
TopK = Annotated[int | None, Form(ge=1)]
Department = Annotated[str | None, Form(description="Department slug, e.g. `men`.")]
Category = Annotated[str | None, Form(description="Exact product type, e.g. `Hoodie`.")]


def _response(result: SearchResult) -> SearchResponse:
    return SearchResponse.from_domain(result, app_config.API_PREFIX)


@router.post("/text", response_model=SearchResponse, summary="Search by words")
def search_text(body: TextSearchRequest, search: Search) -> SearchResponse:
    """Find products matching a description: top 50 candidates, reranked."""
    filters = SearchFilters(department=body.department, category=body.category)
    result = search.search_text(body.query, top_k=body.top_k, filters=filters, rerank=body.rerank)
    return _response(result)


@router.post("/image", response_model=SearchResponse, summary="Search by photo, or photo and words")
async def search_image(
    file: Photo,
    search: Search,
    limits: Limits,
    text_query: TextQuery = None,
    image_weight: ImageWeight = None,
    rerank: Rerank = True,
    top_k: TopK = None,
    department: Department = None,
    category: Category = None,
) -> SearchResponse:
    """Find products that look like the photo; with ``text_query``, fuse photo and words."""
    image = await read_image(file, limits)
    filters = SearchFilters(department=department, category=category)
    if text_query and text_query.strip():
        result = await run_in_threadpool(
            search.search_hybrid,
            image,
            text_query,
            image_weight=image_weight,
            top_k=top_k,
            filters=filters,
            rerank=rerank,
        )
    else:
        result = await run_in_threadpool(search.search_image, image, top_k=top_k, filters=filters)
    return _response(result)
