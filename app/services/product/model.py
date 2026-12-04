"""Product domain types, built from the metadata stored with every vector.

Vale Mart has no product database: each Pinecone record carries the catalogue fields of
its product (name, category, colour, ...), written when the index was built. These types
give that metadata a fixed shape, so the rest of the code never indexes raw dicts.

Stored metadata keys: ``product_id, product_code, name, category, product_group,
index_group, colour, description, filename, kind, text``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.core.errors import ValidationError

# H&M article ID: 7-digit product code (the design) + 3-digit colourway.
_PRODUCT_ID = re.compile(r"^\d{10}$")


def validate_product_id(product_id: str) -> str:
    """Check the product ID format before it reaches a tool.

    Args:
        product_id: The ID from the request path.

    Returns:
        The same ID, unchanged.

    Raises:
        ValidationError: ``INVALID_PRODUCT_ID`` when it is not 10 digits.
    """
    if not _PRODUCT_ID.fullmatch(product_id):
        raise ValidationError("A product ID has 10 digits.", code="INVALID_PRODUCT_ID")
    return product_id


def _text(metadata: Mapping[str, Any], key: str) -> str:
    value = metadata.get(key)
    return str(value).strip() if value is not None else ""


@dataclass(frozen=True)
class ProductSummary:
    """What a product card in a result grid shows.

    Attributes:
        product_id: 10-digit article ID (design + colourway).
        product_code: 7-digit design code shared by every colourway of the design.
        name: Product name, e.g. ``Mr Harrington w/hood``.
        category: Product type, e.g. ``Hoodie``.
        colour: Colour name, e.g. ``Yellowish Brown``.
        department: H&M index group, e.g. ``Menswear`` (see ``catalog.DEPARTMENTS``).
    """

    product_id: str
    product_code: str
    name: str
    category: str
    colour: str
    department: str

    @classmethod
    def from_metadata(cls, product_id: str, metadata: Mapping[str, Any]) -> ProductSummary:
        """Build a summary from stored metadata; missing fields become empty strings.

        Args:
            product_id: The record's product ID.
            metadata: The record metadata.

        Returns:
            The summary. ``product_code`` falls back to the first 7 digits of the ID.
        """
        return cls(
            product_id=product_id,
            product_code=_text(metadata, "product_code") or product_id[:7],
            name=_text(metadata, "name"),
            category=_text(metadata, "category"),
            colour=_text(metadata, "colour"),
            department=_text(metadata, "index_group"),
        )


@dataclass(frozen=True)
class Product:
    """Everything the product page shows.

    Attributes:
        summary: The card fields.
        product_group: Broad group, e.g. ``Garment Upper body``.
        description: Catalogue description.
        has_image: Whether a photo is available in the image store.
    """

    summary: ProductSummary
    product_group: str
    description: str
    has_image: bool

    @classmethod
    def from_metadata(
        cls, product_id: str, metadata: Mapping[str, Any], *, has_image: bool
    ) -> Product:
        """Build a product from stored metadata.

        Args:
            product_id: The record's product ID.
            metadata: The record metadata.
            has_image: Whether the image store has its photo.

        Returns:
            The product.
        """
        return cls(
            summary=ProductSummary.from_metadata(product_id, metadata),
            product_group=_text(metadata, "product_group"),
            description=_text(metadata, "description"),
            has_image=has_image,
        )
