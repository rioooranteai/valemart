from app.services.search.fusion import weighted_rrf
from app.services.search.model import Source
from app.services.search.ranking import fused_hits, single_source_hits
from app.tools.vector_index.base import VectorMatch


def m(pid, score, kind="img", **meta):
    return VectorMatch(f"{pid}#{kind}", pid, score, {"name": pid, "index_group": "Menswear", **meta})


def test_single_source_keeps_order_dedupes_and_caps():
    hits = single_source_hits([m("1", 0.9), m("1", 0.8), m("2", 0.7), m("3", 0.6)], Source.IMAGE, top_k=2)
    assert [(h.product.product_id, h.score, h.image_score, h.text_score) for h in hits] == [
        ("1", 0.9, 0.9, None),
        ("2", 0.7, 0.7, None),
    ]
    assert hits[0].sources == (Source.IMAGE,)
    assert hits[0].product.department == "Menswear"


def test_fused_hits_carry_both_scores_and_sources():
    image, text = [m("1", 0.9), m("2", 0.8)], [m("2", 5.0, "txt"), m("3", 4.0, "txt")]
    fused = weighted_rrf(["1", "2"], ["2", "3"], alpha=0.5)
    hits = fused_hits(fused, image, text, top_k=10)
    by_id = {h.product.product_id: h for h in hits}
    assert hits[0].product.product_id == "2"
    assert by_id["2"].sources == (Source.IMAGE, Source.TEXT)
    assert (by_id["2"].image_score, by_id["2"].text_score) == (0.8, 5.0)
    assert by_id["3"].image_score is None and by_id["3"].sources == (Source.TEXT,)
    assert len(fused_hits(fused, image, text, top_k=1)) == 1
