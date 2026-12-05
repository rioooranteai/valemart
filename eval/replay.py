"""Run the app's own text search on cached candidates, to compare rerankers fairly.

The reranker studies (``eval.rerankers``, ``eval.language_study``) retrieve the 50
candidates of every text once, then let each reranker reorder exactly those. These
stand-ins make ``SearchService.search_text`` do that: ``ReplayCandidates`` plays both the
text encoder and the text index and returns the cached candidates, ``TimedReranker``
records how long each rerank call takes, and ``replay_search_service`` wires them into a
service with the app's own limits (colourway cap, top 10).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

from app.core.config import app_config
from app.services.search.retrieval import ImageRetriever, TextRetriever
from app.services.search.service import SearchLimits, SearchService
from app.tools.reranker.base import BaseReranker, RerankHit
from app.tools.vector_index.base import MetadataFilter, VectorMatch


class ReplayCandidates:
    """Text encoder and text index stand-in that returns cached candidates.

    Either look the candidates up by query text (``by_text``), or set ``matches`` before
    each search (when one text has different candidate lists, as in a swap test).

    Args:
        by_text: Candidates per query text; None to set ``matches`` by hand.
    """

    def __init__(self, by_text: Mapping[str, list[VectorMatch]] | None = None) -> None:
        self._by_text = by_text
        self.matches: list[VectorMatch] = []

    def encode_one(self, text: str) -> list[float]:
        """Pick the candidates of ``text`` (when looked up by text); the vector is unused."""
        if self._by_text is not None:
            self.matches = self._by_text[text]
        return [0.0]

    def query(
        self, vector: Sequence[float], top_k: int, filter: MetadataFilter | None = None
    ) -> list[VectorMatch]:
        """Return the first ``top_k`` current candidates."""
        return self.matches[:top_k]


class TimedReranker(BaseReranker):
    """Wraps a reranker and records the wall time of each call.

    Args:
        inner: The reranker to time; None when the search runs without reranking.
    """

    def __init__(self, inner: BaseReranker | None) -> None:
        self.inner = inner
        self.ms: list[float] = []

    @property
    def model(self) -> str:
        """The wrapped model's name, or ``none``."""
        return self.inner.model if self.inner else "none"

    @property
    def last_ms(self) -> float:
        """Milliseconds of the latest call (0 before any call)."""
        return self.ms[-1] if self.ms else 0.0

    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankHit]:
        """Rerank with the wrapped model and record the time."""
        if self.inner is None:
            raise RuntimeError("TimedReranker(None) cannot rerank")
        started = time.perf_counter()
        hits = self.inner.rerank(query, documents, top_n)
        self.ms.append((time.perf_counter() - started) * 1000)
        return hits


def replay_search_service(
    candidates: ReplayCandidates, reranker: BaseReranker, executor: ThreadPoolExecutor
) -> SearchService:
    """A ``SearchService`` whose text branch searches the cached candidates.

    Args:
        candidates: The cached candidates (encoder and index in one).
        reranker: The reranker under test, usually a ``TimedReranker``.
        executor: Thread pool for the search branches.

    Returns:
        The service, with the app's own search limits.
    """
    c = app_config
    return SearchService(
        image=ImageRetriever(None, None, c.IMAGE_CANDIDATES),  # type: ignore[arg-type]
        text=TextRetriever(candidates, candidates, reranker, c.TEXT_CANDIDATES),  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        limits=SearchLimits(
            default_top_k=c.DEFAULT_TOP_K,
            max_top_k=c.MAX_TOP_K,
            default_image_weight=c.DEFAULT_IMAGE_WEIGHT,
            max_query_chars=c.MAX_QUERY_CHARS,
            rrf_k=c.RRF_K,
            max_per_design=c.MAX_COLOURWAYS_PER_DESIGN,
        ),
    )
