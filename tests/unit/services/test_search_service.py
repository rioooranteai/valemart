import pytest

from app.core.errors import InternalError, UpstreamError, UpstreamTimeout, ValidationError
from app.services.search.model import SearchFilters, SearchMode, Source
from app.services.search.retrieval import ImageRetriever, TextRetriever
from app.services.search.service import SearchLimits, SearchService
from app.tools.encoders.base import EncoderError
from app.tools.reranker.base import RerankError
from app.tools.vector_index.base import (
    VectorIndexRequestError,
    VectorIndexTimeout,
    VectorIndexUnavailable,
)
from tests.unit.conftest import photo


@pytest.fixture
def service(tools, executor):
    return SearchService(
        image=ImageRetriever(tools["image_encoder"], tools["image_index"], candidates=50),
        text=TextRetriever(tools["text_encoder"], tools["text_index"], tools["reranker"], candidates=30),
        executor=executor,
        limits=SearchLimits(default_top_k=3, max_top_k=5, max_query_chars=40),
    )


def ids(result):
    return [h.product.product_id for h in result.hits]


# ── text ────────────────────────────────────────────────────────────────────────────
def test_text_search_orders_by_reranker(service, tools):
    result = service.search_text("  black   ribbed beanie ")
    assert result.mode is SearchMode.TEXT and result.reranked
    assert ids(result)[0] == "0222222001"  # 3 query words in its text
    assert len(result.hits) == 3  # default_top_k
    assert tools["reranker"].calls[0][0] == "black ribbed beanie"  # whitespace normalised
    assert all(h.sources == (Source.TEXT,) for h in result.hits)
    assert {"text", "total"} <= set(result.timings_ms)


def test_text_search_keeps_vector_order_when_reranker_fails(service, tools):
    tools["reranker"].fail_with = RerankError("429")
    result = service.search_text("black beanie", top_k=5)
    assert not result.reranked
    assert len(result.hits) == 5


def test_department_and_category_become_one_index_filter(service, tools):
    result = service.search_text("black", top_k=5, filters=SearchFilters(department="MEN", category="Hat/beanie"))
    assert set(ids(result)) == {"0222222001", "0222222002"}
    flt = tools["text_index"].queries[-1]["filter"]
    assert dict(flt.equals) == {"index_group": "Menswear", "category": "Hat/beanie"}


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"query": "   "}, "EMPTY_QUERY"),
        ({"query": "x" * 41}, "QUERY_TOO_LONG"),
        ({"query": "hoodie", "top_k": 0}, "INVALID_TOP_K"),
        ({"query": "hoodie", "top_k": 6}, "INVALID_TOP_K"),
        ({"query": "hoodie", "filters": SearchFilters(department="pets")}, "UNKNOWN_DEPARTMENT"),
    ],
)
def test_text_search_validation(service, tools, kwargs, code):
    with pytest.raises(ValidationError) as info:
        service.search_text(**kwargs)
    assert info.value.code == code
    assert tools["text_encoder"].calls == []  # rejected before any model runs


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (VectorIndexUnavailable("down"), UpstreamError),
        (VectorIndexTimeout("slow"), UpstreamTimeout),
        (VectorIndexRequestError("bad filter"), InternalError),
    ],
)
def test_index_errors_become_domain_errors(service, tools, error, expected):
    tools["text_index"].fail_with = error
    with pytest.raises(expected):
        service.search_text("hoodie")


# ── image ───────────────────────────────────────────────────────────────────────────
def test_image_search_finds_the_same_product_first(service):
    result = service.search_image(photo("0333333001"), top_k=5)
    assert result.mode is SearchMode.IMAGE
    assert ids(result)[0] == "0333333001"
    assert result.hits[0].image_score == pytest.approx(1.0)


def test_image_encoder_failure_is_an_internal_error(service, tools, monkeypatch):
    def boom(images):
        raise EncoderError("CUDA OOM")

    monkeypatch.setattr(tools["image_encoder"], "encode", boom)
    with pytest.raises(InternalError):
        service.search_image(photo("0333333001"))


# ── hybrid ──────────────────────────────────────────────────────────────────────────
def test_hybrid_fuses_both_branches(service):
    result = service.search_hybrid(photo("0333333001"), "black ribbed beanie", top_k=5)
    assert result.mode is SearchMode.HYBRID
    assert {"image", "text", "fusion", "total"} <= set(result.timings_ms)
    both = [h for h in result.hits if h.sources == (Source.IMAGE, Source.TEXT)]
    assert both and all(h.image_score is not None and h.text_score is not None for h in both)


@pytest.mark.parametrize(("weight", "first"), [(1.0, "0333333001"), (0.0, "0222222001")])
def test_image_weight_moves_the_balance(service, weight, first):
    result = service.search_hybrid(photo("0333333001"), "black ribbed beanie", image_weight=weight, top_k=5)
    assert ids(result)[0] == first


def test_hybrid_rejects_a_bad_weight(service):
    with pytest.raises(ValidationError, match="image_weight"):
        service.search_hybrid(photo("0333333001"), "beanie", image_weight=1.5)


def test_hybrid_branch_failure_is_translated(service, tools):
    tools["image_index"].fail_with = VectorIndexUnavailable("down")
    with pytest.raises(UpstreamError):
        service.search_hybrid(photo("0333333001"), "beanie")


# ── portfolio behaviour: rerank switch, colourway cap ───────────────────────────────
def test_rerank_can_be_switched_off(service, tools):
    result = service.search_text("black ribbed beanie", rerank=False)
    assert not result.reranked and tools["reranker"].calls == []


def test_hybrid_passes_the_rerank_switch_to_the_words_branch(service, tools):
    result = service.search_hybrid(photo("0333333001"), "black beanie", rerank=False)
    assert not result.reranked and tools["reranker"].calls == []


@pytest.mark.parametrize(("max_per_design", "beanies"), [(1, 1), (2, 2), (0, 2)])
def test_colourways_of_one_design_are_capped(tools, executor, max_per_design, beanies):
    service = SearchService(
        image=ImageRetriever(tools["image_encoder"], tools["image_index"], candidates=50),
        text=TextRetriever(tools["text_encoder"], tools["text_index"], tools["reranker"], candidates=30),
        executor=executor,
        limits=SearchLimits(default_top_k=5, max_per_design=max_per_design),
    )
    result = service.search_text("ribbed beanie hat")
    assert sum(h.product.product_code == "0222222" for h in result.hits) == beanies
    assert ids(result)[0] == "0222222001"  # the cap keeps the best colourway first
