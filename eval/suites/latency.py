"""Speed: median wall time per search.

Measured in process, including the calls to Pinecone (and the hosted reranker for words);
the HTTP upload of the API is not included.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from PIL import Image

from app.services.search.service import SearchService
from eval.queries import Query
from eval.stats import median_seconds


def _timed(call: Callable[[], object]) -> float:
    started = time.perf_counter()
    call()
    return (time.perf_counter() - started) * 1000


def run(search: SearchService, queries: Sequence[Query], photos: Sequence[Image.Image]) -> dict:
    """Time words (reranked), photo, and photo + a colour word, ``len(photos)`` times each."""
    words = [_timed(lambda q=q: search.search_text(q.text)) for q in queries]
    photo = [_timed(lambda p=p: search.search_image(p)) for p in photos]
    both = [
        _timed(lambda p=p, q=q: search.search_hybrid(p, q.colour_word))
        for p, q in zip(photos, queries, strict=False)
    ]
    return {
        "photo_s": round(median_seconds(photo), 2),
        "words_s": round(median_seconds(words), 2),
        "photo_and_words_s": round(median_seconds(both), 2),
        "runs_each": len(photos),
    }
