"""Render the results as Markdown, in the order of the portfolio figure."""

from __future__ import annotations


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


_PHOTO_LABELS = {
    "none": "As in the catalogue (no distortion)",
    "crop": "Cropped (75-90% of each side kept)",
    "rotate": "Rotated (5-15 degrees)",
    "blur": "Blurred (Gaussian, 1-2 px)",
    "all": "Cropped + rotated + blurred",
}


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _ci(est: dict, n: bool = True) -> str:
    count = f", n = {est['n']}" if n else ""
    return f"{_pct(est['mean'])} (95% CI {_pct(est['low'])} to {_pct(est['high'])}{count})"


def render(results: dict) -> str:
    """Markdown summary of whatever suites ran."""
    lines = [f"# Vale Mart evaluation, {results['date']}", "", f"Setup: {results['setup']}", ""]
    words = [(name, results[key]) for key, name in (("text", "English"), ("indonesian", "Bahasa Indonesia"))
             if isinstance(results.get(key), dict) and "without_reranker" in results[key]]
    if words:
        lines += ["## Search with words (top 10 with the requested type and colour)", "",
                  "The Indonesian queries are the English ones translated, pair by pair.", "",
                  "| Language | Without the reranker | With the reranker | Reranker gain |", "|---|---|---|---|"]
        for name, r in words:
            lines.append(f"| {name} | {_ci(r['without_reranker'])} | {_ci(r['with_reranker'])} | "
                         f"{r['gain_points']:+.1f} points, {_p(r['p_value'])} |")
    if gap := results.get("language_gap"):
        lines += ["", "Indonesian minus English, same queries (paired):"]
        for key, label in (("without_reranker", "without the reranker"), ("with_reranker", "with the reranker")):
            g = gap[key]
            lines.append(f"- {label}: {g['mean'] * 100:+.1f} points (95% CI {g['low'] * 100:+.1f} to "
                         f"{g['high'] * 100:+.1f}), {_p(g['p_value'])}")
    for name, r in words:
        if "type_words" not in r:
            continue
        lines += ["", f"### {name}, word by word (with the reranker)", "",
                  "| Type word | Share with the type | Colour word | Share with the colour |", "|---|---|---|---|"]
        types, colours = list(r["type_words"].items()), list(r["colour_words"].items())
        for i in range(max(len(types), len(colours))):
            t = types[i] if i < len(types) else ("", None)
            c = colours[i] if i < len(colours) else ("", None)
            lines.append(f"| {t[0]} | {_pct(t[1]) if t[1] is not None else ''} | {c[0]} | {_pct(c[1]) if c[1] is not None else ''} |")
    if photo := results.get("photo"):
        n = next(iter(photo.values()))["first_result"]["n"]
        lines += ["", f"## Search with a photo ({n} catalogue photos, each condition separately)", "",
                  "| Photo | First result | In the top 10 |", "|---|---|---|"]
        for condition, row in photo.items():
            lines.append(f"| {_PHOTO_LABELS.get(condition, condition)} | {_ci(row['first_result'], n=False)} | {_ci(row['in_top_10'], n=False)} |")
    if recs := results.get("recommendations"):
        lines += ["", "## Recommendations (same product type, 5 per row)"]
        for key, label in (("looks_like_this", "Looks like this"), ("you_may_also_like", "You may also like")):
            row = recs[key]
            lines.append(f"- {label}: {_ci(row)}; own colourways shown: {row['own_colourways_shown']}")
    if speed := results.get("latency"):
        lines += ["", f"## Speed (median of {speed['runs_each']} searches each)",
                  f"- Photo: {speed['photo_s']:.2f} s", f"- Words: {speed['words_s']:.2f} s",
                  f"- Photo + words: {speed['photo_and_words_s']:.2f} s"]
    if prof := results.get("profile"):
        lines += _profile(prof)
    return "\n".join(lines) + "\n"


_STAT_COLUMNS = ("min", "mean", "median", "p90", "p95", "max")
_MODE_NAMES = {"words": "Words", "photo": "Photo", "photo_and_words": "Photo + words"}


def _stage_table(stages: dict, total_key: str) -> list[str]:
    total_mean = stages[total_key]["mean"] if total_key in stages else None
    rows = [
        "| Stage | " + " | ".join(_STAT_COLUMNS) + " | share of mean |",
        "|---" * (len(_STAT_COLUMNS) + 2) + "|",
    ]
    for stage, s in stages.items():
        share = f"{s['mean'] / total_mean * 100:.0f}%" if total_mean else ""
        rows.append(f"| {stage} | " + " | ".join(f"{s[c]:.0f}" for c in _STAT_COLUMNS) + f" | {share} |")
    return rows


def _profile(prof: dict) -> list[str]:
    lines = ["", "## Latency profile per stage (ms)", ""]
    for mode, stages in prof["in_process"].items():
        if "total" not in stages:
            lines += [f"### {_MODE_NAMES[mode]}, in process: no complete searches", ""]
            continue
        n = stages["total"]["n"]
        lines += [f"### {_MODE_NAMES[mode]}, in process (n = {n})", "", *_stage_table(stages, "total"), ""]
    d = prof["photo_decode"]
    lines += [
        f"Photo decode (JPEG, median file {prof['photo_bytes_median_kb']} KB): median "
        f"{d['median']:.0f} ms, p90 {d['p90']:.0f} ms, max {d['max']:.0f} ms.",
        "",
    ]
    for mode, stages in prof["http"].items():
        if not stages.get("request"):
            lines += [f"### {_MODE_NAMES[mode]}, over HTTP: no complete searches", ""]
            continue
        n = stages["request"]["n"]
        lines += [f"### {_MODE_NAMES[mode]}, over HTTP (n = {n})", "", *_stage_table(stages, "request"), ""]
    if prof.get("note"):
        lines.append(prof["note"])
    elif prof["not_reranked"]:
        lines.append(
            f"{prof['not_reranked']} searches were not reranked (Pinecone rate limit) and are left out; "
            f"reranked searches were paced {prof.get('rerank_pacing_s', 0)} s apart."
        )
    return lines
