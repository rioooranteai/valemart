"""``LocalImageStore``: product photos as ``<root>/<product_id>.jpg`` files.

This is the layout written by ``devtools/download_images_from_pinecone.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from app.tools.image_store.base import (
    BaseImageStore,
    ImageStoreError,
    StoredImage,
    is_valid_product_id,
)

logger = logging.getLogger(__name__)

_SUFFIX = ".jpg"
_MEDIA_TYPE = "image/jpeg"


class LocalImageStore(BaseImageStore):
    """Photos in one local folder.

    Two independent guards keep every access inside ``root``: the product ID must be
    exactly 10 digits, and the resolved path must still be under the resolved root.

    Args:
        root: Folder holding ``<product_id>.jpg`` files. It may be missing at start-up
            (the store then reports 0 photos and every lookup returns None).
    """

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    @property
    def root(self) -> Path:
        """The resolved photo folder."""
        return self._root

    def find(self, product_id: str) -> StoredImage | None:
        """Locate the photo of a product (see ``BaseImageStore.find``)."""
        if not is_valid_product_id(product_id):
            return None
        path = (self._root / f"{product_id}{_SUFFIX}").resolve()
        if not path.is_relative_to(self._root) or not path.is_file():
            return None
        return StoredImage(path=path, media_type=_MEDIA_TYPE)

    def load(self, product_id: str) -> Image.Image | None:
        """Open the photo of a product as RGB (see ``BaseImageStore.load``)."""
        stored = self.find(product_id)
        if stored is None:
            return None
        try:
            with Image.open(stored.path) as image:
                return image.convert("RGB")
        except OSError as exc:
            raise ImageStoreError(f"Cannot read photo of {product_id}: {exc}") from exc

    def count(self) -> int:
        """Number of ``*.jpg`` files in the folder; 0 when the folder is missing."""
        if not self._root.is_dir():
            return 0
        return sum(1 for _ in self._root.glob(f"*{_SUFFIX}"))
