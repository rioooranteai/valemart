"""Per-stage latency profile of the three search modes, to find the bottleneck.

In process (the services the API calls), each stage comes from the app's own timing log
(``eval.stage_log``): photo encode (SigLIP 2) and image-index query; text encode (BGE-M3),
text-index query and rerank; for photo + words also each branch, the fusion and the time
the parallel branches cost beyond the slower one. "other" is the rest of a search
(validation, ranking, the colourway cap). The JPEG decode an upload needs is timed apart.

Over HTTP (FastAPI in process, no network socket), "api overhead" is the request time
minus the search time the API reports: multipart parsing, upload checks, JPEG decode and
JSON. The modes run interleaved, in a rotating order.

Pinecone's hosted reranker answers 429 (rate limit) when called about once a second or
faster. A search it did not rerank finishes early and would make the words timings look
better than they are, so such searches are left out of the statistics and counted, and
reranked searches are paced ``rerank_pacing_s`` apart (the pause is not measured; 0 for a
local reranker, which has no rate limit).
"""

from __future__ import annotations

import io
import logging
import time
from collections.abc import Sequence

from fastapi.testclient import TestClient

from app.api.image_upload import decode_image  # the decode the upload path runs
from app.app_factory import create_app
from app.bootstrap.container import Container
from app.core.config import app_config
from eval.queries import Query
from eval.stage_log import capture
from eval.stats import describe_ms

logger = logging.getLogger(__name__)

MODES = ("words", "photo", "photo_and_words")
RERANK_PACING_S = 2.0


class _Pacer:
    """Keeps calls that use the reranker at least ``interval`` seconds apart."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._last = 0.0

    def wait(self) -> None:
        pause = self._last + self._interval - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self._last = time.monotonic()


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _in_process(
    container: Container, photos: Sequence[bytes], queries: Sequence[Query], pacing: float
) -> tuple[dict, dict, int]:
    search = container.search
    samples: dict[str, dict[str, list[float]]] = {m: {} for m in MODES}
    decode: list[float] = []
    not_reranked = 0
    pacer = _Pacer(pacing)

    def add(mode: str, stage: str, value: float) -> None:
        samples[mode].setdefault(stage, []).append(value)

    with capture() as log:
        for i, (data, query) in enumerate(zip(photos, queries, strict=False)):
            started = time.perf_counter()
            image = decode_image(data, app_config.UPLOAD_MAX_PIXELS)
            decode.append(_ms(started))
            for mode in MODES[i % 3 :] + MODES[: i % 3]:
                if mode != "photo":
                    pacer.wait()
                log.clear()
                started = time.perf_counter()
                if mode == "words":
                    result = search.search_text(query.text)
                elif mode == "photo":
                    result = search.search_image(image)
                else:
                    result = search.search_hybrid(image, query.text)
                total = _ms(started)
                stages = log.take()
                if mode != "photo" and not result.reranked:
                    not_reranked += 1
                    continue
                for stage, value in stages.items():
                    add(mode, stage, value)
                if mode == "photo_and_words":
                    t = result.timings_ms
                    add(mode, "branch.image", t["image"])
                    add(mode, "branch.text", t["text"])
                    add(mode, "fusion", t["fusion"])
                    add(mode, "parallel overhead", max(0.0, total - max(t["image"], t["text"]) - t["fusion"]))
                else:
                    add(mode, "other", max(0.0, total - sum(stages.values())))
                add(mode, "total", total)
            if (i + 1) % 10 == 0:
                logger.info("profile (in process): %d/%d", i + 1, len(photos))
    return {m: {s: describe_ms(v) for s, v in st.items()} for m, st in samples.items()}, describe_ms(decode), not_reranked


def _over_http(
    container: Container, photos: Sequence[bytes], queries: Sequence[Query], pacing: float
) -> tuple[dict, int]:
    app = create_app(container, web_app_dir=None)
    app.state.container = container  # no lifespan: the container stays open for the caller
    client = TestClient(app)
    prefix = app_config.API_PREFIX
    samples: dict[str, dict[str, list[float]]] = {m: {"request": [], "api overhead": []} for m in MODES}
    not_reranked = 0
    pacer = _Pacer(pacing)
    for i, (data, query) in enumerate(zip(photos, queries, strict=False)):
        for mode in MODES[i % 3 :] + MODES[: i % 3]:
            if mode != "photo":
                pacer.wait()
            files = {"file": ("photo.jpg", io.BytesIO(data), "image/jpeg")}
            started = time.perf_counter()
            if mode == "words":
                response = client.post(f"{prefix}/search/text", json={"query": query.text})
            elif mode == "photo":
                response = client.post(f"{prefix}/search/image", files=files)
            else:
                response = client.post(f"{prefix}/search/image", files=files, data={"text_query": query.text})
            request = _ms(started)
            response.raise_for_status()
            body = response.json()
            if mode != "photo" and not body["reranked"]:
                not_reranked += 1
                continue
            samples[mode]["request"].append(request)
            samples[mode]["api overhead"].append(max(0.0, request - body["timings_ms"]["total"]))
    return {m: {s: describe_ms(v) for s, v in st.items()} for m, st in samples.items()}, not_reranked


def run(
    container: Container,
    photo_files: Sequence[bytes],
    queries: Sequence[Query],
    http_runs: int,
    rerank_pacing_s: float = RERANK_PACING_S,
) -> dict:
    """Profile ``len(photo_files)`` searches per mode in process, then ``http_runs`` over HTTP."""
    in_process, decode, not_reranked = _in_process(container, photo_files, queries, rerank_pacing_s)
    http, http_not_reranked = _over_http(
        container, photo_files[:http_runs], queries[:http_runs], rerank_pacing_s
    )
    return {
        "in_process": in_process,
        "photo_decode": decode,
        "http": http,
        "not_reranked": not_reranked + http_not_reranked,
        "rerank_pacing_s": rerank_pacing_s,
        "photo_bytes_median_kb": round(sorted(len(b) for b in photo_files)[len(photo_files) // 2] / 1024),
    }
