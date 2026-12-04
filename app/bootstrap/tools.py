"""Build every tool from configuration."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.config import AppConfig, Infra, Secrets
from app.core.timing import timed
from app.tools import factory
from app.tools.encoders.base import BaseImageEncoder, BaseTextEncoder
from app.tools.image_store.base import BaseImageStore
from app.tools.reranker.base import BaseReranker
from app.tools.vector_index.base import BaseVectorIndex

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tools:
    """Every tool the services use, behind its contract.

    Attributes:
        image_encoder: SigLIP 2.
        text_encoder: BGE-M3.
        image_index: Photo vectors.
        text_index: Text vectors.
        reranker: Reranks text candidates.
        image_store: Product photos.
    """

    image_encoder: BaseImageEncoder
    text_encoder: BaseTextEncoder
    image_index: BaseVectorIndex
    text_index: BaseVectorIndex
    reranker: BaseReranker
    image_store: BaseImageStore


def build_tools(config: AppConfig, secrets: Secrets, infra: Infra) -> Tools:
    """Load the models and connect to the external services.

    Loading the two models takes most of the startup time (and, on first run, downloads
    them from Hugging Face). The indexes are connected before the models, so a wrong API
    key or index name fails in seconds instead of after the model download.

    Args:
        config: Application constants (providers, model names, index names).
        secrets: API keys.
        infra: Deployment settings (device, image folder).

    Returns:
        The tools.

    Raises:
        ValueError: For an unknown provider name.
        RuntimeError: Or a vendor exception, when a model or index cannot be loaded.
    """
    # Imported here: torch_utils imports PyTorch, which the API tests never need.
    from app.tools.encoders.torch_utils import resolve_device

    with timed(f"connect.vector_indexes ({infra.VECTOR_INDEX_PROVIDER})", logger, logging.INFO):
        indexes = factory.build_vector_indexes(
            config, secrets, infra.VECTOR_INDEX_PROVIDER, infra.local_index_dir
        )
    image_store = factory.build_image_store(config, infra.image_dir)
    if image_store.count() == 0:
        logger.warning(
            "No product photos in %s: results will show without images "
            "(run: uv run python -m devtools.download_hm images).",
            infra.image_dir,
        )

    device = resolve_device(infra.MODEL_DEVICE)
    logger.info("Loading models on %s.", device)
    with timed("load.image_encoder", logger, logging.INFO):
        image_encoder = factory.build_image_encoder(config, device)
    with timed("load.text_encoder", logger, logging.INFO):
        text_encoder = factory.build_text_encoder(config, device)
    with timed(f"load.reranker ({infra.RERANKER_PROVIDER})", logger, logging.INFO):
        reranker = factory.build_reranker(config, secrets, infra.RERANKER_PROVIDER, device)

    return Tools(
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        image_index=indexes.image,
        text_index=indexes.text,
        reranker=reranker,
        image_store=image_store,
    )
