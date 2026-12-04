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
    assert [q.text for q in indonesian_queries(catalogue())] == ["sweter abu-abu", "hoodie putih"]
    assert indonesian_queries(catalogue())[1].words == ("hoodie", "putih")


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
        "text": {"with_reranker": est, "without_reranker": est, "gain_points": 10.9, "p_value": 0.0001},
        "photo": {"none": {"first_result": est, "in_top_10": est}, "all": {"first_result": est, "in_top_10": est}},
        "latency": {"photo_s": 0.38, "words_s": 0.92, "photo_and_words_s": 0.95, "runs_each": 30},
    }
    text = render(results)
    assert "84.5% (95% CI 82.0% to 87.0%, n = 200)" in text
    assert "p < 0.001" in text and "Words: 0.92 s" in text
    assert "| As in the catalogue (no distortion) | 84.5%" in text and "| Cropped + rotated + blurred |" in text
