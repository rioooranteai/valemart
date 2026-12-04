"""``Container``: the objects the API layer needs, owned for the life of the app."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.concurrency import ModelExecutor
from app.services.health.service import HealthService
from app.services.product.service import ProductService
from app.services.recommendation.service import RecommendationService
from app.services.search.service import SearchService
from app.tools.image_store.base import BaseImageStore

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """Services and shared resources, built once at startup.

    The API layer reads it from ``app.state.container`` through ``app.api.dependencies``;
    tests build one from fake tools and pass it to ``create_app``.

    Attributes:
        search: Search by words, photo or both.
        recommendations: "More like this".
        products: Product details and departments.
        health: Readiness and statistics.
        images: Product photos (served by ``GET /images/{product_id}``).
        executor: Thread pool for model and index calls; closed with the container.
    """

    search: SearchService
    recommendations: RecommendationService
    products: ProductService
    health: HealthService
    images: BaseImageStore
    executor: ModelExecutor

    def close(self) -> None:
        """Release shared resources. Idempotent; pending model calls are cancelled."""
        self.executor.shutdown(wait=True)
        logger.info("Container closed.")
