"""Image store contract: ``BaseImageStore``, ``StoredImage`` and the product ID rule.

Photos are addressed by **product ID only**, never by a file name or path from the
client. The old ``GET /api/images/{filename}`` joined the client's string to the image
folder, so ``../../.env`` could read files outside it.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# H&M article IDs: 10 digits (7-digit product code + 3-digit colour variant).
PRODUCT_ID_PATTERN = re.compile(r"^\d{10}$")


def is_valid_product_id(product_id: str) -> bool:
    """True when ``product_id`` has the H&M article ID format (10 digits)."""
    return bool(PRODUCT_ID_PATTERN.fullmatch(product_id))


@dataclass(frozen=True)
class StoredImage:
    """A product photo on disk.

    Attributes:
        path: Absolute path of the file (inside the store's root).
        media_type: MIME type to serve it with.
    """

    path: Path
    media_type: str


class ImageStoreError(Exception):
    """A photo exists but cannot be read."""


class BaseImageStore(ABC):
    """Read access to product photos."""

    @abstractmethod
    def find(self, product_id: str) -> StoredImage | None:
        """Locate the photo of a product.

        Args:
            product_id: A 10-digit product ID.

        Returns:
            The photo, or None when the ID is malformed or no photo exists.
        """

    @abstractmethod
    def load(self, product_id: str) -> Image.Image | None:
        """Open the photo of a product as an RGB image.

        Args:
            product_id: A 10-digit product ID.

        Returns:
            The decoded RGB image, or None when there is no photo.

        Raises:
            ImageStoreError: If the file exists but cannot be decoded.
        """

    @abstractmethod
    def count(self) -> int:
        """Number of photos available (readiness check, startup log)."""
