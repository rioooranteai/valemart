"""The indexed catalogue as the evaluation needs it: ID, design, type and colour.

Read from ``articles.csv`` (downloaded by ``devtools.download_hm``) and limited to
products whose photo is in the image store, which is exactly the indexed set.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Item:
    """One catalogue product.

    Attributes:
        product_id: 10-digit article ID.
        product_code: 7-digit design code.
        category: ``product_type_name``, e.g. ``Hoodie``.
        colour: ``colour_group_name``, e.g. ``Dark Blue``.
        department: ``index_group_name``, e.g. ``Ladieswear`` (the store's departments).
    """

    product_id: str
    product_code: str
    category: str
    colour: str
    department: str = ""


def load_catalogue(articles_csv: Path, has_photo: Callable[[str], bool]) -> list[Item]:
    """Products of ``articles.csv`` that have a photo, in file order.

    Args:
        articles_csv: Path of the H&M ``articles.csv``.
        has_photo: Whether the image store holds a product's photo.

    Returns:
        The items.
    """
    with articles_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    items = []
    for row in rows:
        product_id = row["article_id"].zfill(10)
        if has_photo(product_id):
            items.append(
                Item(
                    product_id,
                    product_id[:7],
                    row["product_type_name"],
                    row["colour_group_name"],
                    row.get("index_group_name", ""),
                )
            )
    return items
