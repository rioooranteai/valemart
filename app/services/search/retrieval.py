"""The two retrieval branches of a search.

``ImageRetriever``  photo → SigLIP 2 vector → nearest records in the image index.
``TextRetriever``   words → BGE-M3 vector → nearest records in the text index → reranker.

Each branch returns ``VectorMatch`` objects best first. Errors from the tools propagate
unchanged; ``SearchService`` translates them (``app.services.upstream``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from PIL import Image

from app.core.timing import timed
from app.tools.encoders.base import BaseImageEncoder, BaseTextEncoder
from app.tools.reranker.base import BaseReranker, RerankError
from app.tools.vector_index.base import BaseVectorIndex, MetadataFilter, VectorMatch

logger = logging.getLogger(__name__)

# Metadata field holding the text the reranker reads (name, type, colour, description).
RERANK_TEXT_FIELD = "text"


class ImageRetriever:
    """Photo branch.

    Args:
        encoder: Image encoder (SigLIP 2).
        index: The image vector index.
        candidates: Records taken from the index.
    """

    def __init__(self, encoder: BaseImageEncoder, index: BaseVectorIndex, candidates: int) -> None:
        self._encoder = encoder
        self._index = index
        self._candidates = candidates

    def retrieve(self, image: Image.Image, filter: MetadataFilter | None) -> list[VectorMatch]:
        """Find the products that look most like the photo.

        Args:
            image: The query photo, RGB.
            filter: Optional metadata conditions.

        Returns:
            Up to ``candidates`` matches, most similar first; ``score`` is the cosine
            similarity.
        """
        with timed("image.encode", logger):
            vector = self._encoder.encode_one(image)
        with timed("image.query", logger):
            return self._index.query(vector, top_k=self._candidates, filter=filter)


@dataclass(frozen=True)
class TextRetrieval:
    """Result of the words branch.

    Attributes:
        matches: Best first; ``score`` is the reranker score, or the vector similarity
            when reranking failed.
        reranked: Whether the reranker ordered the matches.
    """

    matches: list[VectorMatch]
    reranked: bool


class TextRetriever:
    """Words branch, with reranking.

    The vector search finds ``candidates`` records quickly; the reranker then reads the
    query together with each record's text and reorders them. When the reranker fails the
    vector order is kept and the result is flagged, so a reranker outage degrades search
    quality instead of failing the request (as in the March 2026 code).

    Args:
        encoder: Text encoder (BGE-M3).
        index: The text vector index.
        reranker: Reranker for the candidates.
        candidates: Records taken from the index and sent to the reranker.
    """

    def __init__(
        self,
        encoder: BaseTextEncoder,
        index: BaseVectorIndex,
        reranker: BaseReranker,
        candidates: int,
    ) -> None:
        self._encoder = encoder
        self._index = index
        self._reranker = reranker
        self._candidates = candidates

    def retrieve(
        self, text: str, filter: MetadataFilter | None, *, rerank: bool = True
    ) -> TextRetrieval:
        """Find the products whose text best matches the query.

        Args:
            text: The search words.
            filter: Optional metadata conditions.
            rerank: False skips the reranker and keeps the vector order (the "Rerank"
                switch; also how the evaluation measures what the reranker adds).

        Returns:
            The matches and whether they were reranked.
        """
        with timed("text.encode", logger):
            vector = self._encoder.encode_one(text)
        with timed("text.query", logger):
            matches = self._index.query(vector, top_k=self._candidates, filter=filter)
        if not matches:
            return TextRetrieval(matches=[], reranked=rerank)
        if not rerank:
            return TextRetrieval(matches=matches, reranked=False)

        documents = [str(m.metadata.get(RERANK_TEXT_FIELD, "")) for m in matches]
        try:
            with timed("text.rerank", logger):
                hits = self._reranker.rerank(text, documents, top_n=len(matches))
        except RerankError as exc:
            logger.warning("Reranking failed; keeping the vector order: %s", exc)
            return TextRetrieval(matches=matches, reranked=False)
        return TextRetrieval(
            matches=[replace(matches[hit.index], score=hit.score) for hit in hits],
            reranked=True,
        )
