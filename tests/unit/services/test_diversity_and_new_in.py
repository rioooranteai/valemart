import pytest

from app.core.errors import UpstreamError, ValidationError
from app.services.product.new_in import NewInService
from app.services.search.diversity import cap_per_design
from app.tools.vector_index.base import VectorIndexUnavailable
from tests.fakes import FakeVectorIndex


# ── cap_per_design ──────────────────────────────────────────────────────────────────
def test_cap_keeps_the_first_colourways_in_order():
    items = ["A1", "B1", "A2", "A3", "C1", "B2", "B3"]
    assert cap_per_design(items, lambda s: s[0], 2) == ["A1", "B1", "A2", "C1", "B2"]


def test_cap_of_zero_keeps_everything():
    assert cap_per_design(["A1", "A2"], lambda s: s[0], 0) == ["A1", "A2"]


# ── NewInService ────────────────────────────────────────────────────────────────────
class CountingIndex(FakeVectorIndex):
    def __init__(self):
        super().__init__("fashion-text")
        self.list_calls = 0

    def list_ids(self, prefix=None):
        self.list_calls += 1
        return super().list_ids(prefix)


@pytest.fixture
def index():
    idx = CountingIndex()
    rows = [  # product_id, index_group
        ("0956217001", "Ladieswear"), ("0956217002", "Ladieswear"), ("0956217003", "Ladieswear"),
        ("0953763001", "Menswear"), ("0751471001", "Ladieswear"), ("0108775015", "Sport"),
    ]
    for pid, group in rows:
        idx.add(f"{pid}#txt", [1.0] * 8, product_code=pid[:7], name=f"N{pid}", index_group=group)
    idx.add("0957375001#img", [1.0] * 8)  # another kind: ignored
    return idx


def test_newest_first_with_two_colourways_per_design(index):
    products = NewInService(index).latest(limit=4)
    assert [p.product_id for p in products] == ["0956217003", "0956217002", "0953763001", "0751471001"]


def test_department_filter(index):
    assert [p.product_id for p in NewInService(index).latest(department="sport")] == ["0108775015"]
    assert [p.department for p in NewInService(index).latest(department="women")] == ["Ladieswear"] * 3


def test_answers_are_cached(index):
    service = NewInService(index)
    service.latest(limit=2)
    calls = index.list_calls
    service.latest(limit=2)
    assert index.list_calls == calls


def test_errors(index):
    with pytest.raises(ValidationError):
        NewInService(index).latest(department="pets")
    with pytest.raises(ValidationError):
        NewInService(index, max_results=5).latest(limit=6)
    index.fail_with = VectorIndexUnavailable("down")
    with pytest.raises(UpstreamError):
        NewInService(index).latest()


def test_startup_prefill_fills_the_store_and_every_department(index):
    from app.bootstrap.warmup import prefill_new_in
    from app.core.concurrency import ModelExecutor

    class Holder:
        new_in = NewInService(index)
        executor = ModelExecutor(max_workers=2)

    prefill_new_in(Holder)
    Holder.executor.shutdown(wait=True)
    calls = index.list_calls
    Holder.new_in.latest(department="women")
    assert index.list_calls == calls  # served from the cache
