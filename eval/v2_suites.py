"""Test plan v2, section 6: photo search, recommendations and timing on dataset v2.

The application's own services with the real models and indexes (read only), the reranker
named by ``RERANKER_PROVIDER``. Resumable: each step works in chunks, saves each chunk,
skips finished ones and stops after a time budget::

    python -m eval.v2_suites photo | recommendations | timing [--max-seconds 480]
    python -m eval.v2_suites report

Raw results: ``eval/results/v2/<suite>/NNN.json``; report: ``eval/results/v2/REPORT.md``.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from app.core.config import PROJECT_ROOT, app_config, infra
from eval.dataset import taxonomy as tx
from eval.dataset.build import load
from eval.stats import describe_ms, estimate

logger = logging.getLogger(__name__)

OUT = PROJECT_ROOT / "eval" / "results" / "v2"
CHUNK = {"photo": 100, "recommendations": 100, "timing": 50}
TOP = 10
ROW = 5
MODES = ("words_en", "words_id", "photo", "photo_words_en", "photo_words_id")


def _category(product_type: str) -> str | None:
    return tx.TYPES[product_type][2] if product_type in tx.TYPES else None


def _chunked(step: str, items: Sequence, work: Callable[[list], dict], max_seconds: float) -> None:
    out_dir = OUT / step
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    size = CHUNK[step]
    for n in range(0, (len(items) + size - 1) // size):
        path = out_dir / f"{n:03d}.json"
        if path.exists():
            continue
        path.write_text(json.dumps(work(list(items[n * size : (n + 1) * size])), ensure_ascii=False), encoding="utf-8")
        logger.info("%s: chunk %d done", step, n)
        if time.monotonic() - started > max_seconds:
            logger.info("%s: time budget used; run again to continue", step)
            return
    logger.info("%s: all chunks done", step)


def _container():
    from app.bootstrap.services import build_container
    from app.bootstrap.tools import build_tools
    from app.bootstrap.warmup import warm_up
    from app.core.config import secrets

    tools = build_tools(app_config, secrets, infra)
    warm_up(tools)
    return tools, build_container(tools, app_config)


def _hit(h) -> list:  # noqa: ANN001
    p = h.product
    return [p.product_id, p.product_code, p.category, p.colour]


# ── photo ─────────────────────────────────────────────────────────────────────


def photo(max_seconds: float) -> None:
    """Search with every photo under the five conditions; keep the top 10 of each."""
    from eval.distort import Settings, apply

    data = load()
    tools, container = _container()

    def work(chunk: list) -> dict:
        out = {}
        for p in chunk:
            s = Settings(tuple(p["crop_keep"]), tuple(p["crop_offset"]), p["rotate_degrees"], p["blur_px"])
            for condition, img in apply(tools.image_store.load(p["product_id"]), s).items():
                out[f"{p['product_id']}|{condition}"] = [_hit(h) for h in container.search.search_image(img, top_k=TOP).hits]
        return out

    try:
        _chunked("photo", data["photos"], work, max_seconds)
    finally:
        container.close()


# ── recommendations ───────────────────────────────────────────────────────────


def recommendations(max_seconds: float) -> None:
    """Both rows for every product; keep the five suggestions of each."""
    from app.services.search.model import Source

    data = load()
    _, container = _container()

    def work(chunk: list) -> dict:
        out = {}
        for r in chunk:
            for source in (Source.IMAGE, Source.TEXT):
                hits = container.recommendations.similar(r["product_id"], source=source, top_k=ROW)
                out[f"{r['product_id']}|{source.value}"] = [_hit(h) for h in hits]
        return out

    try:
        _chunked("recommendations", data["recommendations"], work, max_seconds)
    finally:
        container.close()


# ── timing ────────────────────────────────────────────────────────────────────


def timing(max_seconds: float) -> None:
    """Every timing item in every mode: per-stage times in process, then over HTTP."""
    from fastapi.testclient import TestClient

    from app.api.image_upload import _decode
    from app.app_factory import create_app
    from eval.stage_log import capture

    data = load()
    queries = {q["qid"]: q for q in data["queries"]}
    tools, container = _container()
    app = create_app(container, web_app_dir=None)
    app.state.container = container
    client = TestClient(app)
    prefix = app_config.API_PREFIX
    search = container.search

    def work(chunk: list) -> dict:
        out = {}
        with capture() as log:
            for i, item in enumerate(chunk):
                q = queries[item["qid"]]
                raw = tools.image_store.find(item["photo"]).path.read_bytes()
                t = time.perf_counter()
                image = _decode(raw, app_config.UPLOAD_MAX_PIXELS)
                decode_ms = (time.perf_counter() - t) * 1000
                rows = {"decode_ms": round(decode_ms, 2), "bytes": len(raw)}
                order = MODES[i % len(MODES):] + MODES[: i % len(MODES)]
                for mode in order:  # in process
                    text = q["id"] if mode.endswith("_id") else q["en"]
                    log.clear()
                    t = time.perf_counter()
                    if mode.startswith("words"):
                        res = search.search_text(text)
                    elif mode == "photo":
                        res = search.search_image(image)
                    else:
                        res = search.search_hybrid(image, text)
                    total = (time.perf_counter() - t) * 1000
                    rows[mode] = {"total": round(total, 2), "stages": {k: round(v, 2) for k, v in log.take().items()},
                                  "timings": res.timings_ms, "reranked": res.reranked}
                for mode in order:  # over HTTP
                    text = q["id"] if mode.endswith("_id") else q["en"]
                    files = {"file": ("photo.jpg", io.BytesIO(raw), "image/jpeg")}
                    t = time.perf_counter()
                    if mode.startswith("words"):
                        resp = client.post(f"{prefix}/search/text", json={"query": text})
                    elif mode == "photo":
                        resp = client.post(f"{prefix}/search/image", files=files)
                    else:
                        resp = client.post(f"{prefix}/search/image", files=files, data={"text_query": text})
                    request = (time.perf_counter() - t) * 1000
                    resp.raise_for_status()
                    body = resp.json()
                    rows[f"http_{mode}"] = {"request": round(request, 2),
                                            "api_overhead": round(max(0.0, request - body["timings_ms"]["total"]), 2),
                                            "reranked": body["reranked"]}
                out[f"{item['qid']}|{item['photo']}"] = rows
        return out

    try:
        _chunked("timing", data["timing"], work, max_seconds)
    finally:
        container.close()


# ── report ────────────────────────────────────────────────────────────────────


def _results(step: str) -> dict:
    out: dict = {}
    for path in sorted((OUT / step).glob("[0-9][0-9][0-9].json")):
        out |= json.loads(path.read_text(encoding="utf-8"))
    return out


def _ci(values: Sequence[float], seed: int) -> str:
    e = estimate(values, seed=seed)
    return f"{e.mean * 100:.1f}% ({e.low * 100:.1f} to {e.high * 100:.1f})"


def report() -> Path:  # noqa: C901, PLR0915 - one linear report
    """Write REPORT.md from the finished suites."""
    data = load()
    L = ["# Test plan v2, section 6: photo, recommendations, timing", "",
         f"Dataset {data['version']}, content `{data['content_sha256'][:12]}`. Brackets: 95% bootstrap interval.", ""]

    res = _results("photo")
    if len(res) == len(data["photos"]) * 5:
        L += [f"## Search with a photo ({len(data['photos'])} photos, each condition separately)", "",
              "Three levels: the **exact product**; the **same design** (another colourway counts); the "
              "**same category** (31 categories, `eval/dataset/taxonomy.py`).", "",
              "| Photo | Exact: first | Exact: top 10 | Design: first | Design: top 10 | Category: first | Category: top 10 |",
              "|---|---|---|---|---|---|---|"]
        labels = {"none": "As in the catalogue", "crop": "Cropped (75-90% per side)", "rotate": "Rotated (5-15 degrees)",
                  "blur": "Blurred (1-2 px)", "all": "Cropped + rotated + blurred"}
        for cond, label in labels.items():
            cols = {k: [] for k in ("ef", "et", "df", "dt", "cf", "ct")}
            for p in data["photos"]:
                top = res[f"{p['product_id']}|{cond}"]
                cols["ef"].append(float(bool(top) and top[0][0] == p["product_id"]))
                cols["et"].append(float(any(h[0] == p["product_id"] for h in top)))
                cols["df"].append(float(bool(top) and top[0][1] == p["product_code"]))
                cols["dt"].append(float(any(h[1] == p["product_code"] for h in top)))
                cols["cf"].append(float(bool(top) and _category(top[0][2]) == p["category"]))
                cols["ct"].append(float(any(_category(h[2]) == p["category"] for h in top)))
            L.append(f"| {label} | " + " | ".join(_ci(v, n) for n, v in enumerate(cols.values())) + " |")
        L.append("")
    else:
        L += [f"Photo: {len(res)} of {len(data['photos']) * 5} searches done.", ""]

    res = _results("recommendations")
    if len(res) == len(data["recommendations"]) * 2:
        L += [f"## Recommendations ({len(data['recommendations'])} products, {ROW} per row)", "",
              "| Row | Same exact type | Same category | Own colourways shown | Rows with fewer than 5 |", "|---|---|---|---|---|"]
        for source, label in (("image", "Looks like this (photo vectors)"), ("text", "You may also like (text vectors)")):
            exact, cat, own, short = [], [], 0, 0
            for r in data["recommendations"]:
                hits = res[f"{r['product_id']}|{source}"]
                exact.append(sum(h[2] == r["type"] for h in hits) / ROW)
                cat.append(sum(_category(h[2]) == r["category"] for h in hits) / ROW)
                own += sum(h[1] == r["product_code"] for h in hits)
                short += len(hits) < ROW
            L.append(f"| {label} | {_ci(exact, 11)} | {_ci(cat, 12)} | {own} | {short} |")
        L.append("")
    else:
        L += [f"Recommendations: {len(res)} of {len(data['recommendations']) * 2} rows done.", ""]

    res = _results("timing")
    if res:
        rows = list(res.values())
        partial = "" if len(rows) == len(data["timing"]) else (
            f" **Partial: {len(rows)} of {len(data['timing'])} items** (the first {len(rows) // CHUNK['timing']} chunks "
            "of the frozen timing set). The run stopped when Pinecone refused reads (monthly egress limit "
            "of the plan) and was not continued.")
        names = {"words_en": "Words, English", "words_id": "Words, Indonesian", "photo": "Photo",
                 "photo_words_en": "Photo + words, English", "photo_words_id": "Photo + words, Indonesian"}
        cols = ("min", "mean", "median", "p90", "p95", "p99", "max")
        not_rr = sum(not r[m]["reranked"] for r in rows for m in MODES if m != "photo")
        L += [f"## Timing ({len(rows)} items, every mode on the same items, modes interleaved)", "",
              f"In process, ms. Un-reranked word searches: {not_rr} (must be 0). Reranker: local "
              "BAAI/bge-reranker-v2-m3 (fp16, GPU); the Pinecone rerank quota was used up." + partial, ""]
        for mode in MODES:
            stage_names: list[str] = []
            for r in rows:
                for s in r[mode]["stages"]:
                    if s not in stage_names:
                        stage_names.append(s)
            series = {s: [r[mode]["stages"].get(s, 0.0) for r in rows] for s in stage_names}
            if mode.startswith("photo_words"):
                series |= {"branch.image": [r[mode]["timings"]["image"] for r in rows],
                           "branch.text": [r[mode]["timings"]["text"] for r in rows],
                           "fusion": [r[mode]["timings"]["fusion"] for r in rows]}
            series["total"] = [r[mode]["total"] for r in rows]
            L += [f"### {names[mode]}", "", "| Stage | " + " | ".join(cols) + " | share of mean |", "|---" * (len(cols) + 2) + "|"]
            tmean = describe_ms(series["total"])["mean"]
            for s, v in series.items():
                d = _describe(v)
                L.append(f"| {s} | " + " | ".join(f"{d[c]:.0f}" for c in cols) + f" | {d['mean'] / tmean * 100:.0f}% |")
            L.append("")
        d = _describe([r["decode_ms"] for r in rows])
        L += [f"Photo decode (JPEG, median file {sorted(r['bytes'] for r in rows)[len(rows) // 2] / 1024:.0f} KB): "
              + ", ".join(f"{c} {d[c]:.0f}" for c in cols) + " ms.", "",
              "### Over HTTP (FastAPI in process, no socket)", "",
              "| Mode | " + " | ".join(f"request {c}" for c in ("median", "p90", "p95", "p99", "max")) + " | API overhead median |",
              "|---" * 7 + "|"]
        for mode in MODES:
            req = _describe([r[f"http_{mode}"]["request"] for r in rows])
            ovh = _describe([r[f"http_{mode}"]["api_overhead"] for r in rows])
            L.append(f"| {names[mode]} | " + " | ".join(f"{req[c]:.0f}" for c in ("median", "p90", "p95", "p99", "max"))
                     + f" | {ovh['median']:.0f} |")
        L.append("")
    else:
        L += [f"Timing: {len(res)} of {len(data['timing'])} items done.", ""]
    path = OUT / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def _describe(values: Sequence[float]) -> dict[str, float]:
    from eval.stats import percentile

    return describe_ms(values) | {"p99": round(percentile(values, 99), 1)}


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m eval.v2_suites")
    parser.add_argument("step", choices=("photo", "recommendations", "timing", "report"))
    parser.add_argument("--max-seconds", type=float, default=420)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    steps = {"photo": photo, "recommendations": recommendations, "timing": timing}
    if args.step == "report":
        print(report())
    else:
        steps[args.step](args.max_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
