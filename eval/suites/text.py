"""Search with words: share of the top 10 with the requested type and colour.

With and without the reranker, on the same queries (paired).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from app.services.search.service import SearchService
from eval.queries import Query
from eval.stats import estimate, paired_p_value
from eval.suites.scoring import TOP, RerankUnavailable, as_dict, has_type_and_colour, share

logger = logging.getLogger(__name__)


def run(search: SearchService, queries: Sequence[Query]) -> dict:
    """Run every query twice (reranked and vector order) and compare.

    Raises:
        RerankUnavailable: When a reranked search came back without reranking.
    """
    reranked, plain, rows = [], [], []
    for number, query in enumerate(queries, 1):
        with_rr = search.search_text(query.text, top_k=TOP, rerank=True)
        if not with_rr.reranked:
            raise RerankUnavailable(f"Query {query.text!r} was not reranked (quota or outage).")
        without = search.search_text(query.text, top_k=TOP, rerank=False)
        ok = has_type_and_colour(query)
        reranked.append(share(with_rr.hits, ok))
        plain.append(share(without.hits, ok))
        rows.append({"query": query.text, "with_reranker": reranked[-1], "without_reranker": plain[-1]})
        if number % 25 == 0:
            logger.info("text: %d/%d", number, len(queries))
    with_est, without_est = estimate(reranked, seed=1), estimate(plain, seed=2)
    return {
        "with_reranker": as_dict(with_est),
        "without_reranker": as_dict(without_est),
        "gain_points": round((with_est.mean - without_est.mean) * 100, 1),
        "p_value": paired_p_value(reranked, plain, seed=3),
        "queries": rows,
    }
