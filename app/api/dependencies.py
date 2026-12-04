"""FastAPI dependencies: how a route reaches the services.

Every route gets its service through one of these functions, never from ``app.state``
directly, so tests can replace any of them with ``app.dependency_overrides``. The
container is put on ``app.state`` by ``app.bootstrap.lifespan``.
"""

from __future__ import annotations

from fastapi import Request

from app.api.image_upload import UploadLimits
from app.bootstrap.container import Container
from app.core.config import app_config
from app.core.errors import ServiceNotReady
from app.services.health.service import HealthService
from app.services.product.new_in import NewInService
from app.services.product.service import ProductService
from app.services.recommendation.service import RecommendationService
from app.services.search.service import SearchService
from app.tools.image_store.base import BaseImageStore


def get_container(request: Request) -> Container:
    """Return the application container.

    Raises:
        ServiceNotReady: If startup has not finished (or failed).
    """
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise ServiceNotReady()
    return container


def get_search_service(request: Request) -> SearchService:
    """The search service."""
    return get_container(request).search


def get_recommendation_service(request: Request) -> RecommendationService:
    """The recommendation service."""
    return get_container(request).recommendations


def get_product_service(request: Request) -> ProductService:
    """The product service."""
    return get_container(request).products


def get_new_in_service(request: Request) -> NewInService:
    """The "New in" service."""
    return get_container(request).new_in


def get_health_service(request: Request) -> HealthService:
    """The health service."""
    return get_container(request).health


def get_image_store(request: Request) -> BaseImageStore:
    """The product photo store."""
    return get_container(request).images


def get_upload_limits() -> UploadLimits:
    """Upload constraints from ``AppConfig`` (overridable in tests)."""
    return UploadLimits(
        max_bytes=app_config.UPLOAD_MAX_MB * 1024 * 1024,
        allowed_types=app_config.UPLOAD_ALLOWED_TYPES,
        max_pixels=app_config.UPLOAD_MAX_PIXELS,
    )
