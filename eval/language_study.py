"""The multilingual study (E1 to E6) on dataset v2; see eval/EVALUATION.md, section 14.

Why do Indonesian word searches score so much lower than English ones, and which small
reranker holds up? Every reranker reorders the same cached candidates and the result goes
through the application's own ``SearchService`` (colourway cap, top 10), so rows differ only
in the reranker. Steps, one model per process, resumable in chunks::

    python -m eval.language_study candidates          # BGE-M3 + Pinecone once (no reranking)
    python -m eval.language_study run none            # vector order
    python -m eval.language_study run <hf-model-id>   # one local reranker
    python -m eval.language_study tokens <hf-model-id> [...]
    python -m eval.language_study report

Texts searched per query (``slot``): ``en``, ``id``, and for part A the ablation variants
``id_type_en_colour``, ``en_type_id_colour`` and ``en_words_id_order`` (the last is also
E6: the Indonesian query translated word by word with the taxonomy, i.e. a perfect
dictionary translation). Swap jobs (E2) rerank one language's candidates with the other
language's query.

Candidates go to ``data/eval/v2/candidates/`` (catalogue texts; not committed). Results go
to ``eval/results/v2/language/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.core.config import PROJECT_ROOT, app_config, infra, secrets
from app.tools.reranker.base import BaseReranker
from app.tools.vector_index.base import VectorMatch
from eval.dataset import taxonomy as tx
from eval.dataset.build import base_colour, load
from eval.stats import describe_ms, estimate, paired_p_value

logger = logging.getLogger(__name__)

CANDIDATES = PROJECT_ROOT / "data" / "eval" / "v2" / "candidates"
OUT = PROJECT_ROOT / "eval" / "results" / "v2" / "language"
# The retriever that finds the 50 candidates. ``bge_m3`` is the app's (BGE-M3 + the text
# index); ``siglip2_text`` is SigLIP 2's text tower on a local index of the same texts
# (eval/siglip_text.py). Each keeps its own candidates and results.
RETRIEVERS = {"bge_m3": "BGE-M3 + Pinecone", "siglip2_text": "SigLIP 2 text tower + local index"}
RETRIEVER = "bge_m3"


def _use_retriever(name: str) -> None:
    global CANDIDATES, OUT, RETRIEVER  # noqa: PLW0603 - one switch for the whole run
    RETRIEVER = name
    if name != "bge_m3":
        CANDIDATES = CANDIDATES.parent / f"candidates-{name}"
        OUT = OUT / f"retriever-{name}"
CHUNK = 100  # queries per chunk
TOP = 10
KEEP_METADATA = ("product_code", "category", "colour", "index_group", "text")
SWAPS = {"swap_en_query_id_candidates": ("id", "en"), "swap_id_query_en_candidates": ("en", "id")}
MODELS = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/ms-marco-MiniLM-L-12-v2",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "unicamp-dl/mMiniLM-L6-v2-mmarco-v2",
    "BAAI/bge-reranker-v2-m3",
)


def _slots(q: dict) -> dict[str, str]:
    return {"en": q["en"], "id": q["id"], **q["variants"]}


def _chunks(queries: Sequence[dict]) -> list[tuple[int, list[dict]]]:
    return [(i // CHUNK, list(queries[i : i + CHUNK])) for i in range(0, len(queries), CHUNK)]


def _name(model: str) -> str:
    return model.replace("/", "__")


# ── step 1: candidates ────────────────────────────────────────────────────────


def candidates(max_seconds: float, chunks: int | None = None) -> None:
    """Retrieve the 50 candidates of every text, chunk by chunk; skips finished chunks."""
    from app.tools.encoders.torch_utils import resolve_device
    from app.tools.factory import build_text_encoder, build_vector_indexes

    data = load()
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    todo = [(n, qs) for n, qs in _chunks(data["queries"])[:chunks] if not (CANDIDATES / f"{n:03d}.json").exists()]
    if not todo:
        logger.info("candidates: all chunks done")
        return
    if RETRIEVER == "siglip2_text":
        from eval import siglip_text

        encoder = siglip_text.SigLIP2TextEncoder.load(resolve_device(infra.MODEL_DEVICE))
        index = siglip_text.index()
    else:
        encoder = build_text_encoder(app_config, resolve_device(infra.MODEL_DEVICE))
        index = build_vector_indexes(app_config, secrets, infra.VECTOR_INDEX_PROVIDER, infra.local_index_dir).text
    started = time.monotonic()
    for n, qs in todo:
        out = {}
        for q in qs:
            for slot, text in _slots(q).items():
                matches = index.query(encoder.encode_one(text), top_k=app_config.TEXT_CANDIDATES)
                out[f"{q['qid']}|{slot}"] = [
                    [m.product_id, round(m.score, 6), {k: m.metadata.get(k) for k in KEEP_METADATA}]
                    for m in matches
                ]
        (CANDIDATES / f"{n:03d}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        logger.info("candidates: chunk %d done (%d texts)", n, len(out))
        if time.monotonic() - started > max_seconds:
            logger.info("candidates: stopping after the time budget; run again to continue")
            return


def _load_candidates(n: int) -> dict[str, list[VectorMatch]]:
    raw = json.loads((CANDIDATES / f"{n:03d}.json").read_text(encoding="utf-8"))
    return {key: [VectorMatch(f"{pid}#txt", pid, score, meta) for pid, score, meta in rows] for key, rows in raw.items()}


# ── step 2: rerank ────────────────────────────────────────────────────────────


class _Replay:
    """Encoder and index stand-ins: the index returns whatever candidates were set last."""

    def __init__(self) -> None:
        self.matches: list[VectorMatch] = []

    def encode_one(self, text: str) -> list[float]:
        return [0.0]

    def query(self, vector, top_k, filter=None) -> list[VectorMatch]:  # noqa: A002, ANN001
        return self.matches[:top_k]


class _Timed(BaseReranker):
    def __init__(self, inner: BaseReranker | None) -> None:
        self.inner = inner
        self.last_ms = 0.0

    @property
    def model(self) -> str:
        return self.inner.model if self.inner else "none"

    def rerank(self, query, documents, top_n):  # noqa: ANN001
        started = time.perf_counter()
        hits = self.inner.rerank(query, documents, top_n)
        self.last_ms = (time.perf_counter() - started) * 1000
        return hits


def run(model: str, fp32: bool, max_seconds: float) -> None:
    """Rank every text (and the swap jobs) with one reranker, chunk by chunk."""
    from eval.rerankers import _service

    data = load()
    out_dir = OUT / _name(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(n, qs) for n, qs in _chunks(data["queries"])
            if not (out_dir / f"{n:03d}.json").exists() and (CANDIDATES / f"{n:03d}.json").exists()]
    if not todo:
        logger.info("%s: all chunks with candidates done", model)
        return
    inner = None
    meta: dict = {"model": model}
    if model != "none":
        from app.tools.encoders.torch_utils import resolve_device
        from app.tools.reranker.local_reranker import LocalReranker

        device = resolve_device(infra.MODEL_DEVICE)
        t = time.perf_counter()
        inner = LocalReranker.load(model_name=model, device=device, max_tokens=app_config.LOCAL_RERANK_MAX_TOKENS,
                                   batch_size=app_config.LOCAL_RERANK_BATCH_SIZE, fp16=not fp32)
        meta |= {"device": device, "precision": "fp32" if fp32 or device != "cuda" else "fp16",
                 "load_s": round(time.perf_counter() - t, 1)}
        inner.warm_up()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    replay, timed = _Replay(), _Timed(inner)
    started = time.monotonic()
    with ThreadPoolExecutor(1) as executor:
        service = _service(replay, timed, executor)  # type: ignore[arg-type]
        for n, qs in todo:
            cands = _load_candidates(n)
            out = {}
            for q in qs:
                jobs = {slot: (slot, text) for slot, text in _slots(q).items()}
                if inner is not None:
                    jobs |= {job: (cand_slot, _slots(q)[text_slot]) for job, (cand_slot, text_slot) in SWAPS.items()}
                for job, (cand_slot, text) in jobs.items():
                    replay.matches = cands[f"{q['qid']}|{cand_slot}"]
                    result = service.search_text(text, top_k=TOP, rerank=inner is not None)
                    if inner is not None and not result.reranked:
                        raise RuntimeError(f"{q['qid']} {job}: not reranked")
                    out[f"{q['qid']}|{job}"] = {
                        "top": [[h.product.product_id, h.product.category, h.product.colour, h.product.department]
                                for h in result.hits],
                        "ms": round(timed.last_ms, 2) if inner is not None else None,
                    }
            (out_dir / f"{n:03d}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            logger.info("%s: chunk %d done", model, n)
            if time.monotonic() - started > max_seconds:
                logger.info("%s: stopping after the time budget; run again to continue", model)
                return


# ── step 3: tokens (E5) ───────────────────────────────────────────────────────


def tokens(models: Sequence[str]) -> None:
    """How each tokenizer splits every query word, in both languages (no model weights)."""
    from transformers import AutoTokenizer

    words = load()["words"]
    out = {}
    for model in models:
        tok = AutoTokenizer.from_pretrained(model)
        unk = tok.unk_token_id
        rows = {}
        for w in words:
            for lang in ("en", "id"):
                ids = tok(w[lang], add_special_tokens=False)["input_ids"]
                rows[f"{lang}:{w[lang]}"] = {"pieces": tok.convert_ids_to_tokens(ids), "unknown": ids.count(unk)}
        out[model] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tokens.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ── step 4: report ────────────────────────────────────────────────────────────


def _match(q: dict, row: Sequence[str], lenient: bool) -> bool:
    _, ptype, colour, dept = row
    if base_colour(colour or "x") != q["colour"]:
        return False
    if q["department"] and dept != q["department"]:
        return False
    if lenient:
        return ptype in tx.TYPES and tx.TYPES[ptype][2] == q["category"]
    return ptype == q["type"]


def _share(q: dict, top: Sequence, lenient: bool) -> float:
    return sum(_match(q, row, lenient) for row in top[:TOP]) / TOP


def _results(model: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted((OUT / _name(model)).glob("[0-9][0-9][0-9].json")):
        out |= json.loads(path.read_text(encoding="utf-8"))
    return out


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _ci(values: Sequence[float], seed: int) -> str:
    e = estimate(values, seed=seed)
    return f"{_pct(e.mean)} ({e.low * 100:.1f} to {e.high * 100:.1f})"


def _gap(a: Sequence[float], b: Sequence[float], seed: int) -> str:
    """B minus a, paired."""
    d = [y - x for x, y in zip(a, b, strict=True)]
    e = estimate(d, seed=seed)
    p = paired_p_value(b, a, seed=seed + 1)
    return f"{e.mean * 100:+.1f} ({e.low * 100:+.1f} to {e.high * 100:+.1f}), {'p < 0.001' if p < 0.001 else f'p = {p:.3f}'}"


def report() -> Path:  # noqa: C901, PLR0912, PLR0915 - one linear report
    """Write REPORT.md from every finished model."""
    data = load()
    queries = data["queries"]
    by_part = {"A": [q for q in queries if q["part"] == "A"], "B": [q for q in queries if q["part"] == "B"]}
    models = [m for m in ("none", *MODELS) if (OUT / _name(m)).exists()]
    complete = {}
    for m in models:
        res = _results(m)
        expected = sum(len(_slots(q)) + (len(SWAPS) if m != "none" else 0) for q in queries)
        complete[m] = res if len(res) == expected else None
    L = [
        "# Multilingual study (dataset v2)",
        "",
        f"Dataset {data['version']}, content `{data['content_sha256'][:12]}`; {len(queries)} queries "
        f"(A {len(by_part['A'])} type+colour, B {len(by_part['B'])} with department), each in English and "
        "Indonesian (the same queries translated). Candidates: " f"{RETRIEVERS[RETRIEVER]}" ", 50 per text, retrieved once. "
        "Every reranker reorders the same candidates; the application's own colourway cap and top 10 follow.",
        "",
        "Scores: share of the top 10 that match. **Strict**: exact product type, colour (and department in "
        "part B). **Category**: the type's category (31 categories, `eval/dataset/taxonomy.py`), colour "
        "(and department). Brackets: 95% bootstrap interval; gaps are paired over the same queries, with a "
        "sign-flip permutation p-value.",
        "",
    ]
    missing = [m for m in models if complete[m] is None] + [m for m in ("none", *MODELS) if m not in models]
    if missing:
        L += ["Not complete or not run: " + ", ".join(f"`{m}`" for m in missing), ""]
    done = [m for m in models if complete[m] is not None]

    def scores(m: str, part: str, job: str, lenient: bool) -> list[float]:
        return [_share(q, complete[m][f"{q['qid']}|{job}"]["top"], lenient) for q in by_part[part]]

    # Main table
    for part, title in (("A", "Part A: type + colour"), ("B", "Part B: type + colour + department")):
        L += [f"## {title} ({len(by_part[part])} queries)", ""]
        for lenient, label in ((False, "Strict"), (True, "Category")):
            L += [f"### {label}", "", "| Reranker | English | Indonesian | Indonesian minus English |", "|---|---|---|---|"]
            for m in done:
                en, idn = scores(m, part, "en", lenient), scores(m, part, "id", lenient)
                L.append(f"| {m} | {_ci(en, 1)} | {_ci(idn, 2)} | {_gap(en, idn, 3)} |")
            L.append("")

    # E1
    L += ["## E1. Are the right products among the 50 candidates?", "",
          "Share of queries with at least one matching product among the candidates, and the mean number "
          "of matching products among them (the reranker cannot do better than what is there).", "",
          "| Part | Score | English: any / mean count | Indonesian: any / mean count |", "|---|---|---|---|"]
    for part in ("A", "B"):
        for lenient, label in ((False, "strict"), (True, "category")):
            cells = []
            for slot in ("en", "id"):
                anys, counts = [], []
                for n, qs in _chunks(queries):
                    cands = _load_candidates(n)
                    for q in qs:
                        if q["part"] != part:
                            continue
                        seen, c = set(), 0
                        for m in cands[f"{q['qid']}|{slot}"]:
                            if m.product_id in seen:
                                continue
                            seen.add(m.product_id)
                            row = [m.product_id, m.metadata.get("category"), m.metadata.get("colour"),
                                   m.metadata.get("index_group")]
                            c += _match(q, row, lenient)
                        anys.append(float(c > 0))
                        counts.append(c)
                cells.append(f"{_pct(sum(anys) / len(anys))} / {sum(counts) / len(counts):.1f}")
            L.append(f"| {part} | {label} | {cells[0]} | {cells[1]} |")
    L.append("")

    # E2
    rr = [m for m in done if m != "none"]
    if rr:
        L += ["## E2. Swap: whose fault, the candidates or the reranker? (part A + B, strict)", "",
              "| Reranker | EN query, EN candidates | EN query, **ID candidates** | ID query, **EN candidates** | ID query, ID candidates |",
              "|---|---|---|---|---|"]
        allq = queries
        for m in rr:
            def s(job: str, m: str = m) -> str:
                return _pct(sum(_share(q, complete[m][f"{q['qid']}|{job}"]["top"], False) for q in allq) / len(allq))
            L.append(f"| {m} | {s('en')} | {s('swap_en_query_id_candidates')} | {s('swap_id_query_en_candidates')} | {s('id')} |")
        L += ["", "Reading: moving from EN to ID **candidates** with the English query isolates the loss of the "
              "vector search; moving from EN to ID **query** on English candidates isolates the loss of the reranker.", ""]

    # E3 + E6
    L += ["## E3. Word ablation, and E6. translate first (part A, strict and category)", "",
          "| Reranker | Score | EN \"black sandals\" | EN words, ID order \"sandals black\" (E6) | ID type + EN colour \"sandal black\" | EN type + ID colour \"sandals hitam\" | ID \"sandal hitam\" |",
          "|---|---|---|---|---|---|---|"]
    for m in done:
        for lenient, label in ((False, "strict"), (True, "category")):
            cells = [_pct(sum(scores(m, "A", j, lenient)) / len(by_part["A"]))
                     for j in ("en", "en_words_id_order", "id_type_en_colour", "en_type_id_colour", "id")]
            L.append(f"| {m} | {label} | " + " | ".join(cells) + " |")
    L.append("")

    # E4
    words = {(w["kind"], w["id"]): w for w in data["words"]}
    L += ["## E4. Per word (part A, strict), each word isolated", "",
          "A type word is measured on \"sandal black\" (Indonesian type, English colour) against "
          "\"black sandals\"; a colour word on \"sandals hitam\" (English type, Indonesian colour). The other "
          "word stays English, so each gap belongs to one word only.", ""]
    for m in done:
        per_type: dict[str, list[tuple[float, float]]] = defaultdict(list)
        per_colour: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for q in by_part["A"]:
            en = _share(q, complete[m][f"{q['qid']}|en"]["top"], False)
            id_type = _share(q, complete[m][f"{q['qid']}|id_type_en_colour"]["top"], False)
            id_colour = _share(q, complete[m][f"{q['qid']}|en_type_id_colour"]["top"], False)
            per_type[q["words"]["id"][0]].append((en, id_type))
            per_colour[q["words"]["id"][1]].append((en, id_colour))
        L += [f"### {m}", ""]
        for kind, table in (("type", per_type), ("colour", per_colour)):
            groups = {"similar to English": [], "not similar": [], "compound": [], "ambiguous": []}
            for word, pairs in table.items():
                w = words[(kind, word)]
                gap = [b - a for a, b in pairs]
                groups["similar to English" if w["similar_to_english"] else "not similar"] += gap
                if w["compound"]:
                    groups["compound"] += gap
                if w["ambiguous"]:
                    groups["ambiguous"] += gap
            L.append(f"{kind.capitalize()} words, mean Indonesian minus English by group: " + "; ".join(
                f"{g} {sum(v) / len(v) * 100:+.1f} (n = {len(v)})" for g, v in groups.items() if v))
        L += ["", "| Indonesian type word | English | queries | \"black sandals\" | \"sandal black\" | gap |", "|---|---|---|---|---|---|"]
        rows = []
        for word, pairs in per_type.items():
            en_word = next(v[0] for v in tx.TYPES.values() if v[1] == word)
            en = sum(a for a, _ in pairs) / len(pairs)
            idn = sum(b for _, b in pairs) / len(pairs)
            rows.append((idn - en, word, en_word, len(pairs), en, idn))
        for gap, word, en_word, n, en, idn in sorted(rows):
            L.append(f"| {word} | {en_word} | {n} | {_pct(en)} | {_pct(idn)} | {gap * 100:+.1f} |")
        L += ["", "| Indonesian colour word | English | queries | \"black sandals\" | \"sandals hitam\" | gap |", "|---|---|---|---|---|---|"]
        rows = []
        for word, pairs in per_colour.items():
            en_word = next(v[0] for v in tx.COLOURS.values() if v[1] == word)
            en = sum(a for a, _ in pairs) / len(pairs)
            idn = sum(b for _, b in pairs) / len(pairs)
            rows.append((idn - en, word, en_word, len(pairs), en, idn))
        for gap, word, en_word, n, en, idn in sorted(rows):
            L.append(f"| {word} | {en_word} | {n} | {_pct(en)} | {_pct(idn)} | {gap * 100:+.1f} |")
        L.append("")

    # E5
    tok_path = OUT / "tokens.json"
    if tok_path.exists():
        toks = json.loads(tok_path.read_text(encoding="utf-8"))
        L += ["## E5. How the tokenizers split the words", "",
              "Mean sub-word pieces per word, and unknown tokens, for the type and colour words.", "",
              "| Tokenizer | English pieces | Indonesian pieces | unknown (EN / ID) |", "|---|---|---|---|"]
        for model, rows in toks.items():
            en = [v for k, v in rows.items() if k.startswith("en:")]
            idn = [v for k, v in rows.items() if k.startswith("id:")]
            L.append(f"| {model} | {sum(len(v['pieces']) for v in en) / len(en):.2f} | "
                     f"{sum(len(v['pieces']) for v in idn) / len(idn):.2f} | "
                     f"{sum(v['unknown'] for v in en)} / {sum(v['unknown'] for v in idn)} |")
        sample = ["kemeja", "kaos", "rok", "kupluk", "celana panjang", "merah muda", "cokelat", "hoodie"]
        L += ["", "Examples:", ""]
        for model, rows in toks.items():
            L.append(f"- `{model}`: " + "; ".join(f"{w} -> {' '.join(rows[f'id:{w}']['pieces'])}" for w in sample if f"id:{w}" in rows))
        L.append("")

    # Speed
    if rr:
        L += ["## Rerank time (ms, 50 candidates)", "", "| Reranker | Language | min | mean | median | p90 | p95 | max |", "|---|---|---|---|---|---|---|---|"]
        for m in rr:
            for lang in ("en", "id"):
                ms = [complete[m][f"{q['qid']}|{lang}"]["ms"] for q in queries]
                s = describe_ms(ms)
                L.append(f"| {m} | {lang} | {s['min']:.0f} | {s['mean']:.0f} | {s['median']:.0f} | {s['p90']:.0f} | {s['p95']:.0f} | {s['max']:.0f} |")
        L.append("")
    path = OUT / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m eval.language_study")
    sub = parser.add_subparsers(dest="step", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--max-seconds", type=float, default=480)
    c.add_argument("--chunks", type=int, default=None, help="Only the first N chunks of 100 queries (a pilot).")
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("--fp32", action="store_true")
    r.add_argument("--max-seconds", type=float, default=480)
    t = sub.add_parser("tokens")
    t.add_argument("models", nargs="+")
    sub.add_parser("report")
    parser.add_argument("--retriever", choices=tuple(RETRIEVERS), default="bge_m3")
    args = parser.parse_args(argv)
    _use_retriever(args.retriever)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if args.step == "candidates":
        candidates(args.max_seconds, args.chunks)
    elif args.step == "run":
        run(args.model, args.fp32, args.max_seconds)
    elif args.step == "tokens":
        tokens(args.models)
    else:
        print(report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
