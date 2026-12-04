"""``RecommendationService``: products that look like a given product.

The March 2026 web app downloaded the product photo and sent it back as a new photo
search, which re-ran SigLIP 2 on an image whose vector is already in the index. Here the
stored vector is the query (``BaseVectorIndex.query_by_id``): no model runs, no photo is
transferred, and the result is the same.
"""

from __future__ import annotations

import logging

from app.core.errors import NotFoundError, ValidationError
from app.services.product.model import validate_product_id
from app.services.search import ranking
from app.services.search.model import ProductHit, Source
from app.services.upstream import upstream_errors
from app.tools.vector_index.base import BaseVectorIndex, MetadataFilter

logger = logging.getLogger(__name__)


class RecommendationService:
    """Visual "more like this".

    Args:
        image_index: The image vector index (``<product_id>#img`` records).
        max_results: Largest number of recommendations accepted.
    """

    def __init__(self, image_index: BaseVectorIndex, max_results: int = 50) -> None:
        self._index = image_index
        self._max_results = max_results

    def similar(self, product_id: str, *, top_k: int = 12) -> list[ProductHit]:
        """Products visually closest to ``product_id``, excluding the product itself.

        Args:
            product_id: 10-digit product ID.
            top_k: Number of recommendations.

        Returns:
            Products, most similar first; ``score`` is the cosine similarity.

        Raises:
            ValidationError: ``INVALID_PRODUCT_ID`` or ``INVALID_TOP_K``.
            NotFoundError: ``PRODUCT_NOT_FOUND`` when the product has no image vector.
            UpstreamError: When the vector index is unavailable.
            UpstreamTimeout: When it timed out.
        """
        validate_product_id(product_id)
        if not 1 <= top_k <= self._max_results:
            raise ValidationError(
                f"top_k must be between 1 and {self._max_results}.", code="INVALID_TOP_K"
            )
        flt = MetadataFilter(exclude_product_ids=(product_id,))
        with upstream_errors("recommendations"):
            matches = self._index.query_by_id(f"{product_id}#img", top_k=top_k, filter=flt)
            if not matches and not self._index.fetch([f"{product_id}#img"]):
                raise NotFoundError("This product does not exist.", code="PRODUCT_NOT_FOUND")
        return ranking.single_source_hits(matches, Source.IMAGE, top_k)
