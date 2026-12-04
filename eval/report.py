"""Render the results as Markdown, in the order of the portfolio figure."""

from __future__ import annotations


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _ci(est: dict) -> str:
    return f"{_pct(est['mean'])} (95% CI {_pct(est['low'])} to {_pct(est['high'])}, n = {est['n']})"


def render(results: dict) -> str:
    """Markdown summary of whatever suites ran."""
    lines = [f"# Vale Mart evaluation, {results['date']}", "", f"Setup: {results['setup']}", ""]
    if text := results.get("text"):
        p = text["p_value"]
        lines += [
            "## Search with words (top 10 with the requested type and colour)",
            f"- English without the reranker: {_ci(text['without_reranker'])}",
            f"- English with the reranker: {_ci(text['with_reranker'])}",
            f"- Reranker gain: {text['gain_points']:+.1f} points (paired permutation p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})",
        ]
    if ind := results.get("indonesian"):
        lines += [f"- Bahasa Indonesia with the reranker: {_ci(ind['with_reranker'])}", "",
                  "### Bahasa Indonesia, word by word", "", "| Type word | Share | Colour word | Share |", "|---|---|---|---|"]
        types, colours = list(ind["type_words"].items()), list(ind["colour_words"].items())
        for i in range(max(len(types), len(colours))):
            t = types[i] if i < len(types) else ("", None)
            c = colours[i] if i < len(colours) else ("", None)
            lines.append(f"| {t[0]} | {_pct(t[1]) if t[1] is not None else ''} | {c[0]} | {_pct(c[1]) if c[1] is not None else ''} |")
    if photo := results.get("photo"):
        lines += ["", "## Search with a photo (cropped, rotated, blurred)",
                  f"- First result: {_ci(photo['first_result'])}", f"- In the top 10: {_ci(photo['in_top_10'])}"]
    if recs := results.get("recommendations"):
        lines += ["", "## Recommendations (same product type, 5 per row)"]
        for key, label in (("looks_like_this", "Looks like this"), ("you_may_also_like", "You may also like")):
            row = recs[key]
            lines.append(f"- {label}: {_ci(row)}; own colourways shown: {row['own_colourways_shown']}")
    if speed := results.get("latency"):
        lines += ["", f"## Speed (median of {speed['runs_each']} searches each)",
                  f"- Photo: {speed['photo_s']:.2f} s", f"- Words: {speed['words_s']:.2f} s",
                  f"- Photo + words: {speed['photo_and_words_s']:.2f} s"]
    return "\n".join(lines) + "\n"
