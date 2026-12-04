"""Bahasa Indonesia, overall and word by word (reranker on).

Overall: share of the top 10 with the type and colour. Word by word: share of the top 10
with the type or colour each Indonesian word names.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence

from app.services.search.service import SearchService
from eval.queries import Query
from eval.stats import estimate
from eval.suites.scoring import (
    TOP,
    RerankUnavailable,
    as_dict,
    has_colour,
    has_type,
    has_type_and_colour,
    share,
)

logger = logging.getLogger(__name__)


def run(search: SearchService, queries: Sequence[Query]) -> dict:
    """Search each Indonesian query once, reranked.

    Raises:
        RerankUnavailable: When a search came back without reranking.
    """
    overall: list[float] = []
    by_type: dict[str, list[float]] = defaultdict(list)
    by_colour: dict[str, list[float]] = defaultdict(list)
    for query in queries:
        result = search.search_text(query.text, top_k=TOP, rerank=True)
        if not result.reranked:
            raise RerankUnavailable(f"Query {query.text!r} was not reranked (quota or outage).")
        overall.append(share(result.hits, has_type_and_colour(query)))
        type_word, colour_word = query.words
        by_type[f"{type_word} ({query.type_word})"].append(share(result.hits, has_type(query)))
        by_colour[f"{colour_word} ({query.colour_word})"].append(share(result.hits, has_colour(query)))
    logger.info("indonesian: %d queries", len(queries))
    mean = lambda values: round(sum(values) / len(values), 4)  # noqa: E731
    return {
        "with_reranker": as_dict(estimate(overall, seed=4)),
        "type_words": dict(sorted(((w, mean(v)) for w, v in by_type.items()), key=lambda x: -x[1])),
        "colour_words": dict(sorted(((w, mean(v)) for w, v in by_colour.items()), key=lambda x: -x[1])),
        "queries": [q.text for q in queries],
    }
