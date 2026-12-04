"""Build the final, ordered ``ProductHit`` list of a search.

Pure functions: they take branch matches (and fused scores) and return hits, without
calling any tool. One product appears at most once; when a branch returns several records
of the same product, its best one is used.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.services.product.model import ProductSummary
from app.services.search.fusion import FusedScore
from app.services.search.model import ProductHit, Source
from app.tools.vector_index.base import VectorMatch


def single_source_hits(
    matches: Sequence[VectorMatch], source: Source, top_k: int | None = None
) -> list[ProductHit]:
    """Hits for a search that ran one branch only.

    Args:
        matches: The branch's matches, best first.
        source: The branch they came from.
        top_k: Maximum number of hits; None keeps all.

    Returns:
        Hits in match order, one per product, ``score`` = the match score.
    """
    hits: list[ProductHit] = []
    for match in _best_per_product(matches).values():
        hits.append(
            ProductHit(
                product=ProductSummary.from_metadata(match.product_id, match.metadata),
                score=match.score,
                image_score=match.score if source is Source.IMAGE else None,
                text_score=match.score if source is Source.TEXT else None,
                sources=(source,),
            )
        )
        if top_k is not None and len(hits) == top_k:
            break
    return hits


def fused_hits(
    fused: Sequence[FusedScore],
    image_matches: Sequence[VectorMatch],
    text_matches: Sequence[VectorMatch],
    top_k: int | None = None,
) -> list[ProductHit]:
    """Hits for a hybrid search, in fused order.

    Args:
        fused: Output of ``weighted_rrf``, best first.
        image_matches: The photo branch's matches (for scores and metadata).
        text_matches: The words branch's matches (for scores and metadata).
        top_k: Maximum number of hits; None keeps all.

    Returns:
        Hits with ``score`` = fused score and both branch scores where available. Metadata
        comes from the photo record when present, else from the text record.
    """
    by_image = _best_per_product(image_matches)
    by_text = _best_per_product(text_matches)

    hits: list[ProductHit] = []
    for entry in fused[:top_k]:
        image, text = by_image.get(entry.product_id), by_text.get(entry.product_id)
        record = image or text
        if record is None:  # fused from rankings these matches did not produce
            continue
        sources = tuple(s for s, m in ((Source.IMAGE, image), (Source.TEXT, text)) if m is not None)
        hits.append(
            ProductHit(
                product=ProductSummary.from_metadata(entry.product_id, record.metadata),
                score=entry.score,
                image_score=image.score if image else None,
                text_score=text.score if text else None,
                sources=sources,
            )
        )
    return hits


def ranking_of(matches: Sequence[VectorMatch]) -> list[str]:
    """Product IDs of the matches, in order (the input ``weighted_rrf`` expects)."""
    return [match.product_id for match in matches]


def _best_per_product(matches: Sequence[VectorMatch]) -> dict[str, VectorMatch]:
    """First (best) match per product, preserving the order of first appearance."""
    best: dict[str, VectorMatch] = {}
    for match in matches:
        best.setdefault(match.product_id, match)
    return best
