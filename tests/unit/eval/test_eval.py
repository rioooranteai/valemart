import random

from PIL import Image

from app.services.product.model import ProductSummary
from app.services.search.model import ProductHit
from eval.catalogue import Item, load_catalogue
from eval.distort import CONDITIONS, conditions
from eval.queries import Query, english_queries, indonesian_queries
from eval.report import render
from eval.stats import estimate, median_seconds, paired_p_value
from eval.suites.scoring import has_type_and_colour, share
from eval.vocab import colour_matches, type_matches


def test_colour_words_match_whole_words_of_the_colour_group():
    assert colour_matches("blue", "Dark Blue") and colour_matches("white", "Off White")
    assert not colour_matches("green", "Greenish Khaki")
    assert not colour_matches("yellow", "Yellowish Brown") and colour_matches("brown", "Yellowish Brown")
    assert type_matches("beanie", "Hat/beanie") and not type_matches("shirt", "T-shirt")


def catalogue(n_per_pair=10):
    items = []
    for i in range(n_per_pair):
        items.append(Item(f"01000000{i:02d}", "0100000", "Hoodie", "White"))
        items.append(Item(f"02000000{i:02d}", "0200000", "Sweater", "Dark Grey"))
    items.append(Item("0300000001", "0300000", "Hoodie", "Black"))  # too few black hoodies
    return items


def test_queries_need_enough_matching_products_and_are_reproducible():
    queries = english_queries(catalogue(), n=10, seed=1)
    assert sorted(q.text for q in queries) == ["grey sweater", "white hoodie"]
    assert english_queries(catalogue(), n=10, seed=1) == queries
    indonesian = indonesian_queries(queries)
    assert [(q.type_word, q.colour_word) for q in indonesian] == [(q.type_word, q.colour_word) for q in queries]
    assert {q.text for q in indonesian} == {"sweter abu-abu", "hoodie putih"}
    assert next(q for q in indonesian if q.text == "hoodie putih").words == ("hoodie", "putih")


def test_every_english_word_has_an_indonesian_translation():
    from eval.vocab import COLOUR_WORDS, INDONESIAN_COLOUR_WORDS, INDONESIAN_TYPE_WORDS, TYPE_WORDS

    assert set(INDONESIAN_TYPE_WORDS) == set(TYPE_WORDS)
    assert set(INDONESIAN_COLOUR_WORDS) == set(COLOUR_WORDS)
    # The portfolio's chart words are kept.
    assert INDONESIAN_TYPE_WORDS["beanie"] == "kupluk" and INDONESIAN_COLOUR_WORDS["pink"] == "merah muda"


def test_language_gap_is_paired_on_the_same_queries():
    from eval.suites.text import language_gap

    en = {"queries": [{"with_reranker": 1.0, "without_reranker": 0.5}] * 4}
    idn = {"queries": [{"with_reranker": 0.5, "without_reranker": 0.5}] * 4}
    gap = language_gap(en, idn)
    assert gap["with_reranker"]["mean"] == -0.5 and gap["without_reranker"]["mean"] == 0.0


def test_load_catalogue_keeps_products_with_a_photo(tmp_path):
    csv_file = tmp_path / "articles.csv"
    csv_file.write_text("article_id,product_type_name,colour_group_name\n111586001,Tights,Black\n222,Hoodie,Grey\n", encoding="utf-8")
    items = load_catalogue(csv_file, lambda pid: pid == "0111586001")
    assert items == [Item("0111586001", "0111586", "Tights", "Black")]


def hit(category, colour):
    return ProductHit(ProductSummary("0100000001", "0100000", "n", category, colour, "Menswear"), score=1.0)


def test_share_counts_missing_slots_as_wrong():
    query = Query("white hoodie", "hoodie", "white", ("hoodie", "white"))
    hits = [hit("Hoodie", "White"), hit("Hoodie", "Black"), hit("Sweater", "Off White")]
    assert share(hits, has_type_and_colour(query)) == 0.1


def test_estimate_and_paired_test():
    est = estimate([1.0] * 50 + [0.0] * 50)
    assert est.mean == 0.5 and est.n == 100 and est.low < 0.5 < est.high
    assert estimate([]).n == 0
    assert paired_p_value([1.0] * 40, [0.0] * 40) < 0.001
    assert paired_p_value([0.5, 0.4], [0.5, 0.4]) == 1.0
    assert median_seconds([300.0, 1000.0, 400.0]) == 0.4


def test_conditions_share_one_draw_and_are_reproducible():
    photo = Image.new("RGB", (100, 150), "red")
    a, b = conditions(photo, random.Random("s:1")), conditions(photo, random.Random("s:1"))
    assert list(a) == list(CONDITIONS)
    assert a["none"] is photo
    assert a["all"].tobytes() == b["all"].tobytes()
    assert a["crop"].size == a["all"].size != photo.size  # same crop alone and combined
    assert a["rotate"].size == a["blur"].size == photo.size


def test_report_renders_the_figure_sections():
    est = {"mean": 0.845, "low": 0.82, "high": 0.87, "n": 200}
    results = {
        "date": "2026-12-04", "setup": "test",
        "text": {"with_reranker": est, "without_reranker": est, "gain_points": 10.9, "p_value": 0.0001,
                 "type_words": {"hoodie (hoodie)": 0.9}, "colour_words": {"white (white)": 0.8}},
        "indonesian": {"with_reranker": est, "without_reranker": est, "gain_points": 1.0, "p_value": 0.2},
        "language_gap": {k: {"mean": -0.1, "low": -0.2, "high": 0.0, "n": 200, "p_value": 0.01}
                         for k in ("with_reranker", "without_reranker")},
        "photo": {"none": {"first_result": est, "in_top_10": est}, "all": {"first_result": est, "in_top_10": est}},
        "latency": {"photo_s": 0.38, "words_s": 0.92, "photo_and_words_s": 0.95, "runs_each": 30},
    }
    text = render(results)
    assert "84.5% (95% CI 82.0% to 87.0%, n = 200)" in text
    assert "p < 0.001" in text and "Words: 0.92 s" in text
    assert "| Bahasa Indonesia | 84.5%" in text and "- with the reranker: -10.0 points" in text
    assert "### English, word by word" in text and "| hoodie (hoodie) | 90.0%" in text
    assert "| As in the catalogue (no distortion) | 84.5%" in text and "| Cropped + rotated + blurred |" in text


def test_percentiles_and_description():
    from eval.stats import describe_ms, percentile

    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 90) == 90 and percentile(values, 95) == 95 and percentile([7.0], 90) == 7
    d = describe_ms(values)
    assert (d["min"], d["median"], d["max"], d["n"]) == (1, 50.5, 100, 100)


def test_stage_log_collects_timed_blocks():
    import logging

    from app.core.timing import timed
    from eval.stage_log import capture

    logger = logging.getLogger("app.services.search.retrieval")
    with capture() as log:
        with timed("text.encode", logger):
            pass
        with timed("text.encode", logger):
            pass
        stages = log.take()
    assert list(stages) == ["text.encode"] and stages["text.encode"] >= 0
    assert log.take() == {}
    assert logger.propagate is True


def test_report_renders_the_profile_tables():
    stat = {"min": 1.0, "mean": 50.0, "median": 40.0, "p90": 90.0, "p95": 95.0, "max": 120.0, "n": 50}
    total = dict(stat, mean=100.0)
    prof = {
        "in_process": {"words": {"text.rerank": stat, "total": total}},
        "photo_decode": stat, "photo_bytes_median_kb": 180,
        "http": {"words": {"request": total, "api overhead": stat}}, "not_reranked": 0,
    }
    text = render({"date": "d", "setup": "s", "profile": prof})
    assert "| text.rerank | 1 | 50 | 40 | 90 | 95 | 120 | 50% |" in text
    assert "### Words, over HTTP (n = 50)" in text and "median file 180 KB" in text


def test_latency_refuses_word_searches_that_were_not_reranked():
    from types import SimpleNamespace

    import pytest

    from eval.suites.latency import _timed
    from eval.suites.scoring import RerankUnavailable

    assert _timed(lambda: SimpleNamespace(hits=[], reranked=True)) >= 0
    with pytest.raises(RerankUnavailable):
        _timed(lambda: SimpleNamespace(hits=[], reranked=False))


def test_report_survives_a_profile_without_word_results():
    stat = {"min": 1.0, "mean": 2.0, "median": 2.0, "p90": 3.0, "p95": 3.0, "max": 4.0, "n": 5}
    prof = {"in_process": {"words": {}}, "photo_decode": stat, "photo_bytes_median_kb": 1,
            "http": {"words": {"request": [], "api overhead": []}}, "not_reranked": 5}
    text = render({"date": "d", "setup": "s", "profile": prof})
    assert "no complete searches" in text
