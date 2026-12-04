import pytest

from app.core.errors import NotFoundError, UpstreamError, ValidationError
from app.services.health.service import HealthService
from app.services.product.catalog import DEPARTMENTS, department_by_slug
from app.services.product.service import ProductService
from app.services.recommendation.service import RecommendationService
from app.tools.vector_index.base import VectorIndexUnavailable


# ── product ─────────────────────────────────────────────────────────────────────────
def test_get_product(tools):
    product = ProductService(tools["text_index"], tools["image_store"]).get("0222222002")
    assert product.summary.name == "Ribbed beanie" and product.summary.colour == "Grey"
    assert product.summary.department == "Menswear" and product.summary.product_code == "0222222"
    assert product.description == "Ribbed beanie in Grey" and product.has_image


def test_product_without_photo(tools):
    assert not ProductService(tools["text_index"], tools["image_store"]).get("0444444001").has_image


@pytest.mark.parametrize(("pid", "error"), [("0999999001", NotFoundError), ("abc", ValidationError), ("../.env", ValidationError)])
def test_get_product_errors(tools, pid, error):
    with pytest.raises(error):
        ProductService(tools["text_index"], tools["image_store"]).get(pid)


def test_departments_cover_the_five_index_groups():
    assert [d.index_group for d in DEPARTMENTS] == ["Ladieswear", "Menswear", "Divided", "Baby/Children", "Sport"]
    assert department_by_slug(" Women ").index_group == "Ladieswear"
    assert department_by_slug("pets") is None


# ── recommendation ──────────────────────────────────────────────────────────────────
def test_recommendations_exclude_the_product_and_use_its_stored_vector(tools):
    hits = RecommendationService(tools["image_index"]).similar("0222222001", top_k=3)
    assert len(hits) == 3
    assert "0222222001" not in [h.product.product_id for h in hits]
    query = tools["image_index"].queries[-1]
    assert query["id"] == "0222222001#img" and "vector" not in query
    assert tools["image_encoder"].calls == []  # no model runs


def test_recommendations_errors(tools):
    service = RecommendationService(tools["image_index"], max_results=5)
    with pytest.raises(NotFoundError):
        service.similar("0999999001", top_k=3)
    with pytest.raises(ValidationError):
        service.similar("0222222001", top_k=6)
    tools["image_index"].fail_with = VectorIndexUnavailable("down")
    with pytest.raises(UpstreamError):
        service.similar("0222222001", top_k=3)


# ── health ──────────────────────────────────────────────────────────────────────────
@pytest.fixture
def health(tools):
    return HealthService(
        tools["image_index"], tools["text_index"], tools["image_store"],
        tools["image_encoder"], tools["text_encoder"], tools["reranker"],
    )


def test_ready_when_both_indexes_answer(health):
    readiness = health.readiness()
    assert readiness.ready and [c.name for c in readiness.checks] == ["fashion-image", "fashion-text"]


def test_not_ready_names_the_failing_index_without_raising(health, tools):
    tools["text_index"].fail_with = VectorIndexUnavailable("secret host details")
    readiness = health.readiness()
    assert not readiness.ready
    failed = [c for c in readiness.checks if not c.ok]
    assert [(c.name, c.detail) for c in failed] == [("fashion-text", "VectorIndexUnavailable")]


def test_stats(health):
    stats = health.stats()
    assert stats.image_index.total_vectors == 5 and stats.image_files == 3
    assert stats.text_encoder.model == "fake-bge" and stats.reranker == "fake-rerank"
