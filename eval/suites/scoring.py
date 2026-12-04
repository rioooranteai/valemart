"""Score a result list against what a query asked for."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict

from app.services.search.model import ProductHit
from eval.queries import Query
from eval.stats import Estimate
from eval.vocab import colour_matches, type_matches

TOP = 10


def share(hits: Sequence[ProductHit], ok: Callable[[ProductHit], bool], k: int = TOP) -> float:
    """Share of the first ``k`` slots holding a matching product (missing slots count as wrong)."""
    return sum(ok(hit) for hit in hits[:k]) / k


def has_type_and_colour(query: Query) -> Callable[[ProductHit], bool]:
    """Predicate: the hit has the query's type and colour."""
    return lambda hit: has_type(query)(hit) and has_colour(query)(hit)


def has_type(query: Query) -> Callable[[ProductHit], bool]:
    """Predicate: the hit has the query's type."""
    return lambda hit: type_matches(query.type_word, hit.product.category)


def has_colour(query: Query) -> Callable[[ProductHit], bool]:
    """Predicate: the hit has the query's colour."""
    return lambda hit: colour_matches(query.colour_word, hit.product.colour)


def as_dict(value: Estimate) -> dict[str, float]:
    """An ``Estimate`` as rounded JSON fields."""
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(value).items()}


class RerankUnavailable(RuntimeError):
    """The reranker did not rerank (quota, outage): a "with reranker" number would be wrong."""
