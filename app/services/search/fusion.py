"""Weighted Reciprocal Rank Fusion (RRF) of the photo and words rankings.

Cosine similarities (photo branch) and reranker scores (words branch) are on different
scales and cannot be added. RRF combines positions instead: a product at position ``r``
(0-based) of a list earns ``weight / (k + r)``; its fused score is the sum over the lists
it appears in. ``alpha`` weights the photo list and ``1 - alpha`` the words list.

Reference: Cormack, Clarke & Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and
individual Rank Learning Methods", SIGIR 2009 (k = 60).

Positions are 0-based to match the March 2026 code; the paper uses 1-based ranks. With
k = 60 the difference shifts every score slightly but rarely changes the order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FusedScore:
    """A product's fused score and where its contributions came from.

    Attributes:
        product_id: The product.
        score: Sum of the weighted reciprocal ranks.
        image_rank: 0-based position in the photo list, or None if absent.
        text_rank: 0-based position in the words list, or None if absent.
    """

    product_id: str
    score: float
    image_rank: int | None
    text_rank: int | None


def weighted_rrf(
    image_ranking: Sequence[str],
    text_ranking: Sequence[str],
    alpha: float,
    k: int = 60,
) -> list[FusedScore]:
    """Fuse two rankings of product IDs.

    A product listed twice in the same ranking counts at its best (first) position only.

    Args:
        image_ranking: Product IDs from the photo branch, best first.
        text_ranking: Product IDs from the words branch, best first.
        alpha: Weight of the photo ranking in ``[0, 1]``; 0 = words only, 1 = photo only.
        k: Damping constant; larger values flatten the advantage of the top positions.

    Returns:
        One entry per product, highest fused score first. Ties are broken by the best
        photo position, then the best words position, so the order is deterministic.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]`` or ``k`` is negative.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")

    image_rank = _first_positions(image_ranking)
    text_rank = _first_positions(text_ranking)

    fused: list[FusedScore] = []
    for product_id in dict.fromkeys([*image_rank, *text_rank]):
        i_rank, t_rank = image_rank.get(product_id), text_rank.get(product_id)
        score = 0.0
        if i_rank is not None:
            score += alpha / (k + i_rank)
        if t_rank is not None:
            score += (1.0 - alpha) / (k + t_rank)
        fused.append(FusedScore(product_id, score, i_rank, t_rank))

    absent = len(image_ranking) + len(text_ranking)  # sorts after every real position
    fused.sort(
        key=lambda f: (
            -f.score,
            f.image_rank if f.image_rank is not None else absent,
            f.text_rank if f.text_rank is not None else absent,
        )
    )
    return fused


def _first_positions(ranking: Sequence[str]) -> dict[str, int]:
    positions: dict[str, int] = {}
    for position, product_id in enumerate(ranking):
        positions.setdefault(product_id, position)
    return positions
