"""``HealthService``: is the API up, ready to serve, and what does it serve.

- Liveness answers without touching any dependency: the process runs.
- Readiness checks what a search needs: both vector indexes reachable. The encoders are
  loaded before the app accepts traffic (see ``app.bootstrap``), so a constructed service
  implies loaded models.
- Stats describe the catalogue: vectors per index, photos on disk, models and devices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.services.upstream import upstream_errors
from app.tools.encoders.base import BaseImageEncoder, BaseTextEncoder, EncoderInfo
from app.tools.image_store.base import BaseImageStore
from app.tools.reranker.base import BaseReranker
from app.tools.vector_index.base import BaseVectorIndex, IndexStats, VectorIndexError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DependencyCheck:
    """Outcome of one readiness check.

    Attributes:
        name: Dependency name (the index name).
        ok: Whether it answered.
        detail: Short reason when it did not (never a secret or a stack trace).
    """

    name: str
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class Readiness:
    """Readiness of the service.

    Attributes:
        ready: True when every check passed.
        checks: One entry per dependency.
    """

    ready: bool
    checks: tuple[DependencyCheck, ...]


@dataclass(frozen=True)
class CatalogStats:
    """What the API serves.

    Attributes:
        image_index: Stats of the image vector index.
        text_index: Stats of the text vector index.
        image_files: Product photos in the image store.
        image_encoder: Image model, device and dimension.
        text_encoder: Text model, device and dimension.
        reranker: Reranker model name.
    """

    image_index: IndexStats
    text_index: IndexStats
    image_files: int
    image_encoder: EncoderInfo
    text_encoder: EncoderInfo
    reranker: str


class HealthService:
    """Health and statistics.

    Args:
        image_index: The image vector index.
        text_index: The text vector index.
        image_store: Product photos.
        image_encoder: The loaded image encoder (for its ``info``).
        text_encoder: The loaded text encoder (for its ``info``).
        reranker: The reranker (for its model name).
    """

    def __init__(
        self,
        image_index: BaseVectorIndex,
        text_index: BaseVectorIndex,
        image_store: BaseImageStore,
        image_encoder: BaseImageEncoder,
        text_encoder: BaseTextEncoder,
        reranker: BaseReranker,
    ) -> None:
        self._indexes = (image_index, text_index)
        self._images = image_store
        self._image_encoder = image_encoder
        self._text_encoder = text_encoder
        self._reranker = reranker

    def readiness(self) -> Readiness:
        """Check every dependency a search needs; never raises.

        Returns:
            The checks and whether all passed.
        """
        checks = tuple(self._check(index) for index in self._indexes)
        return Readiness(ready=all(c.ok for c in checks), checks=checks)

    def stats(self) -> CatalogStats:
        """Describe the catalogue.

        Returns:
            Index stats, photo count and model information.

        Raises:
            UpstreamError: When an index is unavailable.
            UpstreamTimeout: When it timed out.
        """
        image_index, text_index = self._indexes
        with upstream_errors("catalogue stats"):
            image_stats, text_stats = image_index.stats(), text_index.stats()
        return CatalogStats(
            image_index=image_stats,
            text_index=text_stats,
            image_files=self._images.count(),
            image_encoder=self._image_encoder.info,
            text_encoder=self._text_encoder.info,
            reranker=self._reranker.model,
        )

    @staticmethod
    def _check(index: BaseVectorIndex) -> DependencyCheck:
        try:
            index.heartbeat()
        except VectorIndexError as exc:
            logger.warning("Readiness: %s is not reachable: %s", index.name, exc)
            return DependencyCheck(index.name, ok=False, detail=type(exc).__name__)
        return DependencyCheck(index.name, ok=True)
