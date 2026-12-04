from eval.catalogue import Item
from eval.dataset import build as b


def items():
    out = []
    for i in range(12):
        out.append(Item(f"01000000{i:02d}", "0100000", "Sandals", "Black", "Ladieswear"))
        out.append(Item(f"02000000{i:02d}", f"02000{i:02d}", "Heeled sandals", "Black", "Menswear"))
    out.append(Item("0300000001", "0300000", "Shirt", "White", "Ladieswear"))  # too few
    return out


def test_queries_follow_the_taxonomy_and_the_threshold(monkeypatch):
    monkeypatch.setitem(b.SIZES, "photos", 5)
    monkeypatch.setitem(b.SIZES, "recommendations", 5)
    monkeypatch.setitem(b.SIZES, "timing", 5)
    d = b.build(items(), catalogue_size=25)
    a = {q["en"]: q for q in d["queries"] if q["part"] == "A"}
    assert set(a) == {"black sandals", "black heeled sandals"}  # white shirt: under 10 products
    q = a["black sandals"]
    assert q["id"] == "sandal hitam" and q["positives"] == 12 and q["positives_category"] == 24
    assert q["variants"] == {"id_type_en_colour": "sandal black", "en_type_id_colour": "sandals hitam",
                             "en_words_id_order": "sandals black"}
    bq = {q["en"] for q in d["queries"] if q["part"] == "B"}
    assert bq == {"black sandals for women", "black heeled sandals for men"}
    assert len({p["product_id"] for p in d["photos"]} & {r["product_id"] for r in d["recommendations"]}) == 0
    assert len(d["timing"]) == 5 and len({t["qid"] for t in d["timing"]}) == len(d["queries"])
    assert {"crop_keep", "rotate_degrees", "blur_px"} <= set(d["photos"][0])


def test_build_is_deterministic_and_hash_checked(tmp_path, monkeypatch):
    import json

    import pytest

    d1, d2 = b.build(items(), 25), b.build(items(), 25)
    d1.pop("created"), d2.pop("created")
    assert d1 == d2
    d = b.build(items(), 25)
    path = tmp_path / "v.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    assert b.load(path)["content_sha256"] == d["content_sha256"]
    d["queries"][0]["en"] = "edited"
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="changed after it was built"):
        b.load(path)


def test_word_labels():
    words = {w["id"]: w for w in b._words()}
    assert words["hoodie"]["similar_to_english"] and not words["kemeja"]["similar_to_english"]
    assert words["merah muda"]["compound"] and not words["abu-abu"]["compound"]
    assert words["cokelat"]["ambiguous"] and words["kacamata gelap"]["compound"]
    # Manual corrections of chance letter matches.
    assert not words["bando"]["similar_to_english"] and words["bando"]["similar_correction"]
    assert not words["sepatu kets"]["similar_to_english"]
