"""Reranker contract: ``BaseReranker``, ``RerankHit`` and ``RerankError``.

A reranker reads the query and each candidate text together (a cross-encoder), which is
slower but more precise than comparing two independently computed vectors. Vale Mart uses
it on the top text-index candidates only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RerankHit:
    """One reranked candidate.

    Attributes:
        index: Position of the candidate in the ``documents`` list that was sent.
        score: Relevance to the query; higher is more relevant. The scale depends on the
            model and is not comparable with vector similarities.
    """

    index: int
    score: float


class RerankError(Exception):
    """The reranker failed or could not be reached."""


class BaseReranker(ABC):
    """Reorders candidate texts by relevance to a query."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier, for logs."""

    def warm_up(self) -> None:  # noqa: B027 - optional hook, a no-op by default
        """Prepare for the first request.

        Default: nothing. A hosted reranker needs no warm-up, and a call would spend quota.
        """

    @abstractmethod
    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankHit]:
        """Score candidate texts against a query.

        Args:
            query: The user's search text.
            documents: Candidate texts, in retrieval order.
            top_n: Maximum number of hits to return.

        Returns:
            Up to ``top_n`` hits, most relevant first; each points back into ``documents``.

        Raises:
            RerankError: If the reranker fails.
        """
