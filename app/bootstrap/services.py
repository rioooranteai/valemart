"""Wire the tools into the services."""

from __future__ import annotations

from app.bootstrap.container import Container
from app.bootstrap.tools import Tools
from app.core.concurrency import ModelExecutor
from app.core.config import AppConfig
from app.services.health.service import HealthService
from app.services.product.new_in import NewInService
from app.services.product.service import ProductService
from app.services.recommendation.service import RecommendationService
from app.services.search.retrieval import ImageRetriever, TextRetriever
from app.services.search.service import SearchLimits, SearchService


def build_container(tools: Tools, config: AppConfig) -> Container:
    """Build every service and the container that holds them.

    Pure wiring, no I/O: tests call it with fake tools.

    Args:
        tools: The tools (real or fake).
        config: Application constants (candidates, limits, worker count).

    Returns:
        The container. The caller owns it and must ``close()`` it.
    """
    executor = ModelExecutor(max_workers=config.MODEL_WORKERS)
    search = SearchService(
        image=ImageRetriever(tools.image_encoder, tools.image_index, config.IMAGE_CANDIDATES),
        text=TextRetriever(
            tools.text_encoder, tools.text_index, tools.reranker, config.TEXT_CANDIDATES
        ),
        executor=executor,
        limits=SearchLimits(
            default_top_k=config.DEFAULT_TOP_K,
            max_top_k=config.MAX_TOP_K,
            default_image_weight=config.DEFAULT_IMAGE_WEIGHT,
            max_query_chars=config.MAX_QUERY_CHARS,
            rrf_k=config.RRF_K,
            max_per_design=config.MAX_COLOURWAYS_PER_DESIGN,
        ),
    )
    return Container(
        search=search,
        recommendations=RecommendationService(
            tools.image_index,
            tools.text_index,
            max_results=config.MAX_TOP_K,
            max_per_design=config.MAX_COLOURWAYS_PER_RECOMMENDATION,
        ),
        products=ProductService(tools.text_index, tools.image_store),
        new_in=NewInService(
            tools.text_index,
            max_results=config.MAX_TOP_K,
            max_per_design=config.MAX_COLOURWAYS_PER_DESIGN,
        ),
        health=HealthService(
            tools.image_index,
            tools.text_index,
            tools.image_store,
            tools.image_encoder,
            tools.text_encoder,
            tools.reranker,
        ),
        images=tools.image_store,
        executor=executor,
    )
