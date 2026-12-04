"""Search with a photo: is the same product first, and in the top 10?

Reported per condition, never averaged across them: the clean catalogue photo, cropped,
rotated, blurred, and all three together (``eval.distort``).
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence

from app.services.search.service import SearchService
from app.tools.image_store.base import BaseImageStore
from eval.catalogue import Item
from eval.distort import CONDITIONS, conditions
from eval.stats import estimate
from eval.suites.scoring import TOP, as_dict

logger = logging.getLogger(__name__)


def run(search: SearchService, images: BaseImageStore, items: Sequence[Item], seed: int) -> dict:
    """Search with every condition of each item's photo (settings seeded per item)."""
    first = {c: [] for c in CONDITIONS}
    top = {c: [] for c in CONDITIONS}
    for number, item in enumerate(items, 1):
        photos = conditions(images.load(item.product_id), random.Random(f"{seed}:{item.product_id}"))
        for condition, photo in photos.items():
            found = [hit.product.product_id for hit in search.search_image(photo, top_k=TOP).hits]
            first[condition].append(float(found[:1] == [item.product_id]))
            top[condition].append(float(item.product_id in found))
        if number % 50 == 0:
            logger.info("photo: %d/%d", number, len(items))
    return {
        condition: {
            "first_result": as_dict(estimate(first[condition], seed=5)),
            "in_top_10": as_dict(estimate(top[condition], seed=6)),
        }
        for condition in CONDITIONS
    }
