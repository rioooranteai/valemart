import random

from PIL import Image

from eval.catalogue import Item, load_catalogue
from eval.distort import CONDITIONS, apply, draw
from eval.stats import describe_ms, estimate, paired_p_value, percentile


def test_load_catalogue_keeps_products_with_a_photo(tmp_path):
    csv_file = tmp_path / "articles.csv"
    csv_file.write_text(
        "article_id,product_type_name,colour_group_name,index_group_name\n"
        "111586001,Tights,Black,Ladieswear\n222,Hoodie,Grey,Menswear\n",
        encoding="utf-8",
    )
    items = load_catalogue(csv_file, lambda pid: pid == "0111586001")
    assert items == [Item("0111586001", "0111586", "Tights", "Black", "Ladieswear")]


def test_estimate_and_paired_test():
    est = estimate([1.0] * 50 + [0.0] * 50)
    assert est.mean == 0.5 and est.n == 100 and est.low < 0.5 < est.high
    assert estimate([]).n == 0
    assert paired_p_value([1.0] * 40, [0.0] * 40) < 0.001
    assert paired_p_value([0.5, 0.4], [0.5, 0.4]) == 1.0


def test_percentiles_and_description():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 90) == 90 and percentile(values, 95) == 95 and percentile([7.0], 90) == 7
    d = describe_ms(values)
    assert (d["min"], d["median"], d["max"], d["n"]) == (1, 50.5, 100, 100)


def test_distortions_share_one_draw_and_are_reproducible():
    photo = Image.new("RGB", (100, 150), "red")
    a = apply(photo, draw(random.Random("s:1")))
    b = apply(photo, draw(random.Random("s:1")))
    assert list(a) == list(CONDITIONS)
    assert a["none"] is photo
    assert a["all"].tobytes() == b["all"].tobytes()
    assert a["crop"].size == a["all"].size != photo.size  # same crop alone and combined
    assert a["rotate"].size == a["blur"].size == photo.size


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
