"""Search with a photo: is the same product first, and in the top 10?

The query photos are catalogue photos, cropped, rotated and blurred.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence

from app.services.search.service import SearchService
from app.tools.image_store.base import BaseImageStore
from eval.catalogue import Item
from eval.distort import distort
from eval.stats import estimate
from eval.suites.scoring import TOP, as_dict

logger = logging.getLogger(__name__)


def run(search: SearchService, images: BaseImageStore, items: Sequence[Item], seed: int) -> dict:
    """Distort each item's photo (seeded per item) and search with it."""
    first, top = [], []
    for number, item in enumerate(items, 1):
        photo = distort(images.load(item.product_id), random.Random(f"{seed}:{item.product_id}"))
        found = [hit.product.product_id for hit in search.search_image(photo, top_k=TOP).hits]
        first.append(float(found[:1] == [item.product_id]))
        top.append(float(item.product_id in found))
        if number % 50 == 0:
            logger.info("photo: %d/%d", number, len(items))
    return {"first_result": as_dict(estimate(first, seed=5)), "in_top_10": as_dict(estimate(top, seed=6))}
