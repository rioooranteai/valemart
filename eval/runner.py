"""Build the real app services, sample the test sets, run the suites, save the results."""

from __future__ import annotations

import datetime as dt
import json
import logging
import platform
import random
from pathlib import Path

from app.bootstrap.services import build_container
from app.bootstrap.tools import build_tools
from app.bootstrap.warmup import warm_up
from app.core.config import app_config, infra, secrets, validate_required_config
from devtools.hm.dataset import ARTICLES_CSV
from eval import report
from eval.catalogue import load_catalogue
from eval.queries import english_queries, indonesian_queries
from eval.suites import latency, photo, profile, recommendations, text

logger = logging.getLogger(__name__)

SUITES = ("photo", "recommendations", "text", "indonesian", "latency", "profile")  # reranker-free first
SIZES = {"text": 200, "photo": 300, "recommendations": 200, "latency": 30, "profile": 50, "profile_http": 30}


def _setup(tools) -> str:
    device = tools.image_encoder.info.device
    gpu = ""
    if device.startswith("cuda"):
        import torch

        gpu = f", {torch.cuda.get_device_name(0)}"
    return (
        f"{platform.processor() or platform.machine()}{gpu}; models on {device}; "
        f"reranker {tools.reranker.model}; indexes in Pinecone's cloud"
    )


def _add_language_gap(results: dict) -> None:
    """Indonesian minus English, paired, when both ran on the same (translated) queries."""
    en, idn = results.get("text"), results.get("indonesian")
    same = (
        en and idn and isinstance(idn.get("queries", [None])[0], dict)
        and len(en["queries"]) == len(idn["queries"])
    )
    if same:
        results["language_gap"] = text.language_gap(en, idn)
    else:
        results.pop("language_gap", None)


def run(only: tuple[str, ...], limit: int | None, seed: int, out_dir: Path) -> dict:
    """Run the chosen suites and write ``<date>.json`` / ``.md`` after each one.

    Suites not run keep the results already saved for the same date.
    """
    validate_required_config(secrets)
    tools = build_tools(app_config, secrets, infra)
    warm_up(tools)
    container = build_container(tools, app_config)
    size = lambda name: min(SIZES[name], limit or SIZES[name])  # noqa: E731
    catalogue = load_catalogue(ARTICLES_CSV, lambda pid: tools.image_store.find(pid) is not None)
    sample = lambda n, salt: random.Random(f"{seed}:{salt}").sample(catalogue, n)  # noqa: E731
    queries = english_queries(catalogue, size("text"), seed)

    date = dt.date.today().isoformat()
    # A partial run (--only) updates today's file and keeps the other suites' results.
    previous = out_dir / f"{date}.json"
    results: dict = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
    results.update({"date": date, "seed": seed, "setup": _setup(tools), "catalogue": len(catalogue)})
    jobs = {
        "photo": lambda: photo.run(container.search, tools.image_store, sample(size("photo"), "photo"), seed),
        "recommendations": lambda: recommendations.run(container.recommendations, sample(size("recommendations"), "recs")),
        "text": lambda: text.run(container.search, queries, "english"),
        # The same queries translated, so the two languages are compared query by query.
        "indonesian": lambda: text.run(container.search, indonesian_queries(queries), "indonesian"),
        "latency": lambda: latency.run(
            container.search,
            queries[: size("latency")],
            [tools.image_store.load(i.product_id) for i in sample(size("latency"), "latency")],
        ),
        "profile": lambda: profile.run(
            container,
            [tools.image_store.find(i.product_id).path.read_bytes() for i in sample(size("profile"), "profile")],
            queries[: size("profile")],
            http_runs=size("profile_http"),
            # Pinecone's reranker is rate limited; a local one is not.
            rerank_pacing_s=profile.RERANK_PACING_S if infra.RERANKER_PROVIDER == "pinecone" else 0.0,
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name in (s for s in SUITES if s in only):
            logger.info("Suite %s ...", name)
            results[name] = jobs[name]()
            if name in ("text", "indonesian"):
                _add_language_gap(results)
            (out_dir / f"{date}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            (out_dir / f"{date}.md").write_text(report.render(results), encoding="utf-8")
    finally:
        container.close()
    return results
