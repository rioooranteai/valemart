"""``RecommendationService``: the two rows on a product page.

- "Looks like this": nearest records in the image index (SigLIP 2).
- "You may also like": nearest records in the text index (BGE-M3).

The product's own stored vector (``<id>#img`` or ``<id>#txt``) is the query
(``BaseVectorIndex.query_by_id``): no model runs and no photo is transferred. The product
itself and its other colourways (same ``product_code``) are filtered out in the index, and
at most ``max_per_design`` colourways of any other design are kept.
"""

from __future__ import annotations

import logging

from app.core.errors import NotFoundError, ValidationError
from app.services.product.model import validate_product_id
from app.services.search import ranking
from app.services.search.diversity import cap_per_design
from app.services.search.model import ProductHit, Source
from app.services.upstream import upstream_errors
from app.tools.vector_index.base import BaseVectorIndex, MetadataFilter

logger = logging.getLogger(__name__)

# Vector ID suffix per source (see BaseVectorIndex).
_KIND = {Source.IMAGE: "img", Source.TEXT: "txt"}
# Extra candidates fetched so the colourway cap still leaves ``top_k`` products.
_OVERFETCH = 3


class RecommendationService:
    """Products similar to a given product, by photo or by description.

    Args:
        image_index: The image vector index (``<product_id>#img`` records).
        text_index: The text vector index (``<product_id>#txt`` records).
        max_results: Largest number of recommendations accepted.
        max_per_design: Colourways of one design kept in a row (0 = no cap).
    """

    def __init__(
        self,
        image_index: BaseVectorIndex,
        text_index: BaseVectorIndex,
        *,
        max_results: int = 50,
        max_per_design: int = 2,
    ) -> None:
        self._indexes = {Source.IMAGE: image_index, Source.TEXT: text_index}
        self._max_results = max_results
        self._max_per_design = max_per_design

    def similar(
        self, product_id: str, *, source: Source = Source.IMAGE, top_k: int = 5
    ) -> list[ProductHit]:
        """Products closest to ``product_id`` in one index.

        Args:
            product_id: 10-digit product ID.
            source: ``IMAGE`` for "Looks like this", ``TEXT`` for "You may also like".
            top_k: Number of recommendations.

        Returns:
            Products, most similar first; ``score`` is the cosine similarity. Never the
            product itself or another colourway of it.

        Raises:
            ValidationError: ``INVALID_PRODUCT_ID`` or ``INVALID_TOP_K``.
            NotFoundError: ``PRODUCT_NOT_FOUND`` when the product has no vector there.
            UpstreamError: When the vector index is unavailable.
            UpstreamTimeout: When it timed out.
        """
        validate_product_id(product_id)
        if not 1 <= top_k <= self._max_results:
            raise ValidationError(
                f"top_k must be between 1 and {self._max_results}.", code="INVALID_TOP_K"
            )
        index = self._indexes[source]
        vector_id = f"{product_id}#{_KIND[source]}"
        # The design code is the first 7 digits of the article ID (also stored as metadata).
        flt = MetadataFilter(not_equals={"product_code": product_id[:7]})
        with upstream_errors("recommendations"):
            matches = index.query_by_id(vector_id, top_k=top_k * _OVERFETCH, filter=flt)
            if not matches and not index.fetch([vector_id]):
                raise NotFoundError("This product does not exist.", code="PRODUCT_NOT_FOUND")
        hits = ranking.single_source_hits(matches, source)
        return cap_per_design(hits, lambda h: h.product.product_code, self._max_per_design)[:top_k]
