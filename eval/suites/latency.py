"""Speed: median wall time per search.

Measured in process, including the calls to Pinecone (and the hosted reranker for words);
the HTTP upload of the API is not included. The three modes run interleaved, in a rotating
order, so network warm-up and drift affect them equally.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from PIL import Image

from app.services.search.service import SearchService
from eval.queries import Query
from eval.stats import median_seconds
from eval.suites.scoring import RerankUnavailable

MODES = ("words", "photo", "photo_and_words")


def _timed(call: Callable[[], object]) -> float:
    started = time.perf_counter()
    result = call()
    elapsed = (time.perf_counter() - started) * 1000
    if getattr(result, "reranked", True) is False and getattr(result, "hits", None) is not None:
        # A word search that skipped the reranker (quota, outage) finishes early: not comparable.
        raise RerankUnavailable("A timed word search was not reranked (quota or outage).")
    return elapsed


def run(search: SearchService, queries: Sequence[Query], photos: Sequence[Image.Image]) -> dict:
    """Time words (reranked), photo, and photo + words, ``len(photos)`` times each.

    Words and photo + words use the same queries (the full "<colour> <type>" text), so the
    reranker reads the same input in both and the two medians are comparable.
    """
    times: dict[str, list[float]] = {mode: [] for mode in MODES}
    for i, (photo, query) in enumerate(zip(photos, queries, strict=False)):
        calls = {
            "words": lambda q=query: search.search_text(q.text),
            "photo": lambda p=photo: search.search_image(p),
            "photo_and_words": lambda p=photo, q=query: search.search_hybrid(p, q.text),
        }
        for mode in MODES[i % 3 :] + MODES[: i % 3]:
            times[mode].append(_timed(calls[mode]))
    return {
        "photo_s": round(median_seconds(times["photo"]), 2),
        "words_s": round(median_seconds(times["words"]), 2),
        "photo_and_words_s": round(median_seconds(times["photo_and_words"]), 2),
        "runs_each": len(times["photo"]),
    }
