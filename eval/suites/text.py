"""Search with words: share of the top 10 with the requested type and colour.

One language per call, with and without the reranker on the same queries (paired), and
word by word. ``language_gap`` compares two languages on the same queries: the runner
passes the English sample and its Indonesian translation (``eval.queries``).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence

from app.services.search.service import SearchService
from eval.queries import Query
from eval.stats import estimate, paired_p_value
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


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4)


def run(search: SearchService, queries: Sequence[Query], label: str = "text") -> dict:
    """Run every query twice (reranked and vector order) and compare.

    Word by word: share of the reranked top 10 with the type, or the colour, that each
    query word names.

    Raises:
        RerankUnavailable: When a reranked search came back without reranking.
    """
    reranked, plain, rows = [], [], []
    by_type: dict[str, list[float]] = defaultdict(list)
    by_colour: dict[str, list[float]] = defaultdict(list)
    for number, query in enumerate(queries, 1):
        with_rr = search.search_text(query.text, top_k=TOP, rerank=True)
        if not with_rr.reranked:
            raise RerankUnavailable(f"Query {query.text!r} was not reranked (quota or outage).")
        without = search.search_text(query.text, top_k=TOP, rerank=False)
        ok = has_type_and_colour(query)
        reranked.append(share(with_rr.hits, ok))
        plain.append(share(without.hits, ok))
        rows.append({"query": query.text, "with_reranker": reranked[-1], "without_reranker": plain[-1]})
        type_word, colour_word = query.words
        by_type[f"{type_word} ({query.type_word})"].append(share(with_rr.hits, has_type(query)))
        by_colour[f"{colour_word} ({query.colour_word})"].append(share(with_rr.hits, has_colour(query)))
        if number % 25 == 0:
            logger.info("%s: %d/%d", label, number, len(queries))
    with_est, without_est = estimate(reranked, seed=1), estimate(plain, seed=2)
    by_word = lambda d: dict(sorted(((w, _mean(v)) for w, v in d.items()), key=lambda x: -x[1]))  # noqa: E731
    return {
        "with_reranker": as_dict(with_est),
        "without_reranker": as_dict(without_est),
        "gain_points": round((with_est.mean - without_est.mean) * 100, 1),
        "p_value": paired_p_value(reranked, plain, seed=3),
        "type_words": by_word(by_type),
        "colour_words": by_word(by_colour),
        "queries": rows,
    }


def language_gap(first: dict, second: dict) -> dict:
    """Paired difference ``second - first`` on the same queries, with and without reranker.

    Args:
        first: ``run`` result of the reference language (English).
        second: ``run`` result of the same queries translated (Indonesian).
    """
    out = {}
    for key, seed in (("with_reranker", 51), ("without_reranker", 53)):
        a = [r[key] for r in first["queries"]]
        b = [r[key] for r in second["queries"]]
        diff = [y - x for x, y in zip(a, b, strict=True)]
        out[key] = as_dict(estimate(diff, seed=seed)) | {"p_value": paired_p_value(b, a, seed=seed + 1)}
    return out
