"""``/images/{product_id}``: product photos.

Photos are addressed by product ID only; the store validates the ID and never resolves a
path outside its folder. Photos never change, so browsers may cache them for a day.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.api.dependencies import get_image_store
from app.core.errors import NotFoundError
from app.tools.image_store.base import BaseImageStore

router = APIRouter(tags=["Images"])

_CACHE = "public, max-age=86400, immutable"


@router.get(
    "/images/{product_id}",
    response_class=FileResponse,
    summary="Product photo",
    responses={200: {"content": {"image/jpeg": {}}}, 404: {"description": "No photo."}},
)
def get_image(
    product_id: str, images: Annotated[BaseImageStore, Depends(get_image_store)]
) -> FileResponse:
    """Return the product photo (JPEG)."""
    found = images.find(product_id)
    if found is None:
        raise NotFoundError("This product has no photo.", code="IMAGE_NOT_FOUND")
    return FileResponse(found.path, media_type=found.media_type, headers={"Cache-Control": _CACHE})
