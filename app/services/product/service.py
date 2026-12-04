"""``ProductService``: product details and the department list."""

from __future__ import annotations

import logging

from app.core.errors import NotFoundError
from app.services.product.catalog import DEPARTMENTS, Department
from app.services.product.model import Product, validate_product_id
from app.services.upstream import upstream_errors
from app.tools.image_store.base import BaseImageStore
from app.tools.vector_index.base import BaseVectorIndex

logger = logging.getLogger(__name__)

# Products are read from the text index: its records carry the full metadata (including the
# description); the image index records carry the same catalogue fields.
_KIND = "txt"


class ProductService:
    """Read access to the catalogue.

    Args:
        text_index: The text vector index, whose ``<product_id>#txt`` records hold the
            product metadata.
        image_store: Product photos, to report whether a product has one.
    """

    def __init__(self, text_index: BaseVectorIndex, image_store: BaseImageStore) -> None:
        self._index = text_index
        self._images = image_store

    def get(self, product_id: str) -> Product:
        """Return one product.

        Args:
            product_id: 10-digit product ID.

        Returns:
            The product.

        Raises:
            ValidationError: ``INVALID_PRODUCT_ID`` for a malformed ID.
            NotFoundError: ``PRODUCT_NOT_FOUND`` when the product is not indexed.
            UpstreamError: When the vector index is unavailable.
        """
        validate_product_id(product_id)
        vector_id = f"{product_id}#{_KIND}"
        with upstream_errors("product lookup"):
            record = self._index.fetch([vector_id]).get(vector_id)
        if record is None:
            raise NotFoundError("This product does not exist.", code="PRODUCT_NOT_FOUND")
        return Product.from_metadata(
            product_id, record.metadata, has_image=self._images.find(product_id) is not None
        )

    def departments(self) -> tuple[Department, ...]:
        """Return the store departments, in navigation order."""
        return DEPARTMENTS
