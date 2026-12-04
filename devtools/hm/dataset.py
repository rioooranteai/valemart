"""Where the H&M dataset lives, remotely and locally."""

from __future__ import annotations

from pathlib import Path

from app.core.config import infra

COMPETITION = "h-and-m-personalized-fashion-recommendations"

ARTICLES_ENTRY = "articles.csv"
IMAGES_PREFIX = "images/"  # entries look like images/011/0111586001.jpg

HM_DIR: Path = infra.DATA_DIR / "hm"
ARTICLES_CSV: Path = HM_DIR / ARTICLES_ENTRY


def image_entry_product_id(name: str) -> str | None:
    """Product ID of an ``images/xxx/<id>.jpg`` archive entry, or None for other entries."""
    if not (name.startswith(IMAGES_PREFIX) and name.endswith(".jpg")):
        return None
    return Path(name).stem
