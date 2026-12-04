"""Recommendations on a product page: share of suggestions of the same product type.

Per row; also counts suggestions that are another colourway of the product itself.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from app.services.recommendation.service import RecommendationService
from app.services.search.model import Source
from eval.catalogue import Item
from eval.stats import estimate
from eval.suites.scoring import as_dict

logger = logging.getLogger(__name__)

ROW = 5  # products per row on the product page


def run(recommendations: RecommendationService, items: Sequence[Item]) -> dict:
    """Ask both rows for every item."""
    out = {}
    for source, label in ((Source.IMAGE, "looks_like_this"), (Source.TEXT, "you_may_also_like")):
        same_type, colourways = [], 0
        for item in items:
            hits = recommendations.similar(item.product_id, source=source, top_k=ROW)
            same_type.append(sum(h.product.category == item.category for h in hits) / ROW)
            colourways += sum(h.product.product_code == item.product_code for h in hits)
        out[label] = {**as_dict(estimate(same_type, seed=7)), "own_colourways_shown": colourways}
        logger.info("recommendations: %s done", label)
    return out
