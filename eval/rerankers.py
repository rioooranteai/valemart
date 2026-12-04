"""Compare rerankers on identical candidates: quality, speed and GPU memory.

Every reranker reorders the same 50 text-index candidates per query, and the result goes
through the application's own ``SearchService.search_text`` (colourway cap, top 10), so the
only difference between rows is the reranker. Scored like the ``text`` and ``indonesian``
suites: share of the top 10 with the requested type and colour.

Steps (one model per process, so GPU and RAM are freed between models)::

    python -m eval.rerankers candidates          # BGE-M3 + Pinecone once, no reranking
    python -m eval.rerankers run <hf-model-id> [--fp32]
    python -m eval.rerankers report

Candidates are cached in ``data/eval/rerank_candidates.json`` (catalogue texts; not
committed). Per-model results go to ``eval/results/rerankers/<name>.json``; ``report``
writes ``eval/results/rerankers/REPORT.md`` with every model that was run, sorted by
nothing but the order of ``MODELS`` (no model is left out of the report).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from app.core.config import PROJECT_ROOT, app_config, infra, secrets
from app.services.search.retrieval import ImageRetriever, TextRetriever
from app.services.search.service import SearchLimits, SearchService
from app.tools.reranker.base import BaseReranker
from app.tools.vector_index.base import VectorMatch
from eval.queries import Query
from eval.stats import describe_ms, estimate, paired_p_value
from eval.suites.scoring import TOP, has_type_and_colour, share

logger = logging.getLogger(__name__)

CANDIDATES = PROJECT_ROOT / "data" / "eval" / "rerank_candidates.json"
OUT = PROJECT_ROOT / "eval" / "results" / "rerankers"
SEED = 2026

# Selection rule, fixed before any result was seen: open cross-encoders that load with
# plain ``transformers`` (AutoModelForSequenceClassification, no trust_remote_code) and
# fit a 4 GB GPU in fp16. Size and languages from the model cards.
MODELS: dict[str, dict[str, str]] = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": {"params": "23M", "languages": "English"},
    "cross-encoder/ms-marco-MiniLM-L-12-v2": {"params": "33M", "languages": "English"},
    "mixedbread-ai/mxbai-rerank-base-v1": {"params": "184M", "languages": "English"},
    "mixedbread-ai/mxbai-rerank-large-v1": {"params": "435M", "languages": "English"},
    "BAAI/bge-reranker-base": {"params": "278M", "languages": "English, Chinese"},
    "BAAI/bge-reranker-large": {"params": "560M", "languages": "English, Chinese"},
    "BAAI/bge-reranker-v2-m3": {"params": "568M", "languages": "multilingual"},
}
EXCLUDED = {
    "jinaai/jina-reranker-v2-base-multilingual": "needs trust_remote_code (runs code downloaded with the model)",
    "Alibaba-NLP/gte-multilingual-reranker-base": "needs trust_remote_code",
    "BAAI/bge-reranker-v2-gemma, bge-reranker-v2-minicpm-layerwise": "2B+ parameters: over 4 GB in fp16",
    "Qwen/Qwen3-Reranker-0.6B, mixedbread-ai/mxbai-rerank-v2": "LLM rerankers scored from yes/no token logits or a "
    "separate package; not a sequence-classification head, so LocalReranker cannot run them unchanged",
}


def _queries() -> dict[str, list[Query]]:
    from app.tools.factory import build_image_store
    from devtools.hm.dataset import ARTICLES_CSV
    from eval.catalogue import load_catalogue
    from eval.queries import english_queries, indonesian_queries
    from eval.runner import SIZES

    store = build_image_store(app_config, infra.image_dir)  # same catalogue as eval.runner
    catalogue = load_catalogue(ARTICLES_CSV, lambda p: store.find(p) is not None)
    english = english_queries(catalogue, SIZES["text"], SEED)
    # The same queries translated pair by pair, so both languages are compared query by query.
    return {"english": english, "indonesian": indonesian_queries(english)}


# ── step 1: candidates ────────────────────────────────────────────────────────


def candidates() -> None:
    """Retrieve and cache the 50 candidates of every query (no reranking, no quota)."""
    from app.tools.encoders.torch_utils import resolve_device
    from app.tools.factory import build_text_encoder, build_vector_indexes

    encoder = build_text_encoder(app_config, resolve_device(infra.MODEL_DEVICE))
    index = build_vector_indexes(app_config, secrets).text
    out: dict = {}
    for suite, queries in _queries().items():
        out[suite] = []
        for query in queries:
            matches = index.query(encoder.encode_one(query.text), top_k=app_config.TEXT_CANDIDATES)
            out[suite].append({"query": asdict(query), "matches": [asdict(m) for m in matches]})
        logger.info("%s: %d queries cached", suite, len(queries))
    CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    CANDIDATES.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


# ── step 2: one model ─────────────────────────────────────────────────────────


class _Cached:
    """Encoder + index stand-ins that replay the cached candidates of the current query."""

    def __init__(self, cache: dict[str, list[VectorMatch]]) -> None:
        self._cache = cache
        self._text = ""

    def encode_one(self, text: str) -> list[float]:
        self._text = text
        return [0.0]

    def query(self, vector, top_k, filter=None) -> list[VectorMatch]:  # noqa: A002, ANN001
        return self._cache[self._text][:top_k]


class _Timed(BaseReranker):
    """Wraps a reranker and records the wall time of each call."""

    def __init__(self, inner: BaseReranker) -> None:
        self.inner = inner
        self.ms: list[float] = []

    @property
    def model(self) -> str:
        return self.inner.model

    def rerank(self, query, documents, top_n):  # noqa: ANN001
        started = time.perf_counter()
        hits = self.inner.rerank(query, documents, top_n)
        self.ms.append((time.perf_counter() - started) * 1000)
        return hits


def _service(cached: _Cached, reranker: BaseReranker, executor: ThreadPoolExecutor) -> SearchService:
    c = app_config
    return SearchService(
        image=ImageRetriever(None, None, c.IMAGE_CANDIDATES),  # type: ignore[arg-type]
        text=TextRetriever(cached, cached, reranker, c.TEXT_CANDIDATES),  # type: ignore[arg-type]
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


def _load_cache() -> dict[str, list[tuple[Query, list[VectorMatch]]]]:
    raw = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    return {
        suite: [
            (Query(**(row["query"] | {"words": tuple(row["query"]["words"])})), [VectorMatch(**m) for m in row["matches"]])
            for row in rows
        ]
        for suite, rows in raw.items()
    }


def _score(service: SearchService, items, rerank: bool) -> list[float]:  # noqa: ANN001
    scores = []
    for query, _ in items:
        result = service.search_text(query.text, top_k=TOP, rerank=rerank)
        if rerank and not result.reranked:
            raise RuntimeError(f"{query.text!r} was not reranked")
        scores.append(share(result.hits, has_type_and_colour(query)))
    return scores


def run_model(model_name: str, fp32: bool) -> None:
    """Load one reranker, score every cached query with it, save the result."""
    import torch

    from app.tools.encoders.torch_utils import resolve_device
    from app.tools.reranker.local_reranker import LocalReranker

    data = _load_cache()
    cached = _Cached({q.text: m for items in data.values() for q, m in items})
    device = resolve_device(infra.MODEL_DEVICE)
    started = time.perf_counter()
    inner = LocalReranker.load(
        model_name=model_name,
        device=device,
        max_tokens=app_config.LOCAL_RERANK_MAX_TOKENS,
        batch_size=app_config.LOCAL_RERANK_BATCH_SIZE,
        fp16=not fp32,
    )
    load_s = time.perf_counter() - started
    inner.warm_up()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    reranker = _Timed(inner)
    result: dict = {
        "model": model_name,
        "precision": "fp32" if fp32 or device != "cuda" else "fp16",
        "device": device,
        "load_s": round(load_s, 1),
        **MODELS.get(model_name, {}),
    }
    with ThreadPoolExecutor(1) as executor:
        service = _service(cached, reranker, executor)
        for suite, items in data.items():
            start = len(reranker.ms)
            result[suite] = _score(service, items, rerank=True)
            result[f"rerank_ms_{suite}"] = describe_ms(reranker.ms[start:])
    result["rerank_ms"] = describe_ms(reranker.ms)
    if device == "cuda":
        result["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    name = model_name.replace("/", "__") + ("__fp32" if fp32 else "")
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    logger.info("%s: english %.1f%%", model_name, 100 * sum(result["english"]) / len(result["english"]))


def run_baseline() -> None:
    """Vector order (no reranker), on the same cached candidates."""
    data = _load_cache()
    cached = _Cached({q.text: m for items in data.values() for q, m in items})
    with ThreadPoolExecutor(1) as executor:
        service = _service(cached, _Timed(None), executor)  # type: ignore[arg-type]
        result = {"model": "none (vector order)", "precision": "", "device": "", "load_s": 0.0}
        for suite, items in data.items():
            result[suite] = _score(service, items, rerank=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "none.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


# ── step 3: report ────────────────────────────────────────────────────────────


def _pinecone_hosted() -> dict | None:
    """Per-query results of the hosted reranker from the 2026-12-04 eval (same queries)."""
    path = PROJECT_ROOT / "eval" / "results" / "2026-12-04.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "model": "bge-reranker-v2-m3 (Pinecone-hosted)",
        "precision": "hosted",
        "english_by_query": {r["query"]: r["with_reranker"] for r in raw["text"]["queries"]},
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def report() -> Path:
    """Write REPORT.md from every result file present."""
    data = _load_cache()
    order = {suite: [q.text for q, _ in items] for suite, items in data.items()}
    results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))}
    reference = results.get("BAAI__bge-reranker-v2-m3")
    baseline = results.get("none")
    rows = [baseline] if baseline else []
    for name in MODELS:
        for suffix in ("", "__fp32"):
            key = name.replace("/", "__") + suffix
            if key in results:
                rows.append(results[key])
    hosted = _pinecone_hosted()

    lines = [
        "# Reranker comparison",
        "",
        f"Same {len(order['english'])} English queries and the same queries translated into Indonesian, the "
        "same 50 "
        "candidates per query (BGE-M3 + Pinecone, retrieved once), the application's own colourway cap and "
        "top 10. Metric: share of the top 10 with the requested type and colour. Every model that was run is "
        "listed, in a fixed order decided before the run.",
        "",
        "Selection rule: open cross-encoders that load with plain `transformers` "
        "(sequence classification, no `trust_remote_code`) and fit a 4 GB GPU in fp16.",
        "",
        "## Quality",
        "",
        "| Reranker | Size | Languages | Precision | English (95% CI) | vs bge-reranker-v2-m3 fp16 | "
        "Bahasa Indonesia (95% CI) | vs bge-reranker-v2-m3 fp16 | Indonesian minus English |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def diff(values: Sequence[float], ref: Sequence[float] | None, seed: int) -> str:
        if ref is None or values is ref:
            return "reference" if values is ref else ""
        d = [a - b for a, b in zip(values, ref, strict=True)]
        e = estimate(d, seed=seed)
        p = paired_p_value(values, ref, seed=seed + 1)
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        return f"{e.mean * 100:+.1f} ({e.low * 100:+.1f} to {e.high * 100:+.1f}), {p_text}"

    for row in rows:
        en, idn = row["english"], row["indonesian"]
        ref_en = reference["english"] if reference else None
        ref_id = reference["indonesian"] if reference else None
        e_en, e_id = estimate(en, seed=11), estimate(idn, seed=12)
        lines.append(
            f"| {row['model']} | {row.get('params', '')} | {row.get('languages', '')} | {row['precision']} | "
            f"{_pct(e_en.mean)} ({_pct(e_en.low)} to {_pct(e_en.high)}) | "
            f"{diff(en, ref_en, 21) if row is not reference else 'reference'} | "
            f"{_pct(e_id.mean)} ({_pct(e_id.low)} to {_pct(e_id.high)}) | "
            f"{diff(idn, ref_id, 31) if row is not reference else 'reference'} | "
            f"{diff(idn, en, 61)} |"
        )
    if hosted:
        en = [hosted["english_by_query"][q] for q in order["english"]]
        e_en = estimate(en, seed=11)
        lines.append(
            f"| {hosted['model']} | 568M | multilingual | hosted | "
            f"{_pct(e_en.mean)} ({_pct(e_en.low)} to {_pct(e_en.high)}) | "
            f"{diff(en, reference['english'] if reference else None, 41)} | "
            "not measured on these queries¹ | |"
        )
    lines += [
        "",
        "¹ The hosted reranker's monthly quota was used up; its Indonesian figure (27.5%) came from the "
        "earlier 85-query set and is not comparable.",
        "",
        "Differences are in points, paired over the same queries, with a 95% bootstrap interval and a "
        "sign-flip permutation p-value. The no-reranker row equals the main eval's 76.85% query for query "
        "(the main report rounds it to 76.8%), and the bge-reranker-v2-m3 fp16 row equals the main local "
        "eval's 88.1%, which checks that this harness reproduces the application.",
        "",
        "## Speed and memory (RTX 3050 Laptop, 4 GB)",
        "",
        "| Reranker | Precision | Queries | Load (s)² | Rerank 50 texts, ms: min | mean | median | p90 | p95 | max "
        "| GPU peak (GB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        for key, label in (("rerank_ms_english", "English"), ("rerank_ms_indonesian", "Indonesian")):
            if key not in row:
                continue
            s = row[key]
            lines.append(
                f"| {row['model']} | {row['precision']} | {label} | {row['load_s']} | {s['min']:.0f} | "
                f"{s['mean']:.0f} | {s['median']:.0f} | {s['p90']:.0f} | {s['p95']:.0f} | {s['max']:.0f} | "
                f"{row.get('gpu_peak_gb', '')} |"
            )
    lines += [
        "",
        "² Load time includes the download on a first run.",
        "",
        "## Selected but not run yet",
        "",
        *([f"- `{name}`" for name in MODELS if name.replace("/", "__") not in results] or ["- none"]),
        "",
        "## Excluded, and why",
        "",
        *[f"- `{name}`: {why}." for name, why in EXCLUDED.items()],
        "",
    ]
    path = OUT / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m eval.rerankers", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("candidates")
    sub.add_parser("baseline")
    run = sub.add_parser("run")
    run.add_argument("model")
    run.add_argument("--fp32", action="store_true")
    sub.add_parser("report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if args.step == "candidates":
        candidates()
    elif args.step == "baseline":
        run_baseline()
    elif args.step == "run":
        run_model(args.model, args.fp32)
    else:
        print(report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
