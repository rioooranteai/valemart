import pytest
from PIL import Image

from devtools.indexing.documents import Document
from devtools.indexing.pipeline import IndexBuilder, Kind, plan_build
from tests.fakes import (
    FakeImageEncoder,
    FakeImageStore,
    FakeTextEncoder,
    FakeVectorIndex,
    text_vector,
)

IDS = ["0111586001", "0222222001", "0333333001", "0444444001"]


def doc(pid):
    return Document(pid, {"product_id": pid, "name": f"name {pid}"}, f"text {pid}")


@pytest.fixture
def world():
    # 0444444001 has no photo; 0111586001 is already in the text index.
    store = FakeImageStore({pid: Image.new("RGB", (2, 2), (i, 0, 0)) for i, pid in enumerate(IDS[:3])})
    indexes = {Kind.IMAGE: FakeVectorIndex("img"), Kind.TEXT: FakeVectorIndex("txt")}
    indexes[Kind.TEXT].add("0111586001#txt", text_vector("old"))
    return store, indexes


def test_plan_skips_products_without_photo_and_records_already_indexed(world):
    store, indexes = world
    plan = plan_build([doc(p) for p in IDS], [Kind.IMAGE, Kind.TEXT], indexes, store)
    assert [d.product_id for d in plan.todo[Kind.IMAGE]] == IDS[:3]
    assert [d.product_id for d in plan.todo[Kind.TEXT]] == IDS[1:3]
    assert plan.already_indexed == {Kind.IMAGE: 0, Kind.TEXT: 1}
    assert plan.without_photo == 1
    assert "skipped (no photo): 1" in plan.summary()


def test_plan_limit_and_single_kind(world):
    store, indexes = world
    plan = plan_build([doc(p) for p in IDS], [Kind.IMAGE], indexes, store, limit=2)
    assert list(plan.todo) == [Kind.IMAGE] and len(plan.todo[Kind.IMAGE]) == 2


def test_run_writes_records_with_kind_text_and_metadata_in_batches(world):
    store, indexes = world
    plan = plan_build([doc(p) for p in IDS], [Kind.IMAGE, Kind.TEXT], indexes, store)
    image_encoder, text_encoder = FakeImageEncoder(), FakeTextEncoder()
    progress = []
    report = IndexBuilder(image_encoder, text_encoder, indexes, store, batch_size=2).run(
        plan, lambda kind, done, total: progress.append((kind, done, total))
    )
    assert report.written == {Kind.IMAGE: 3, Kind.TEXT: 2}
    assert image_encoder.calls == [2, 1] and len(text_encoder.calls) == 1
    row = indexes[Kind.IMAGE].rows["0222222001#img"]
    assert row.metadata == {"product_id": "0222222001", "name": "name 0222222001", "kind": "img", "text": "text 0222222001"}
    assert indexes[Kind.TEXT].rows["0111586001#txt"].values == text_vector("old")  # untouched
    assert progress[-1] == (Kind.TEXT, 2, 2)


def test_unreadable_photo_is_reported_not_fatal(world, monkeypatch):
    store, indexes = world
    original = store.load
    monkeypatch.setattr(store, "load", lambda pid: (_ for _ in ()).throw(OSError("truncated")) if pid == IDS[1] else original(pid))
    plan = plan_build([doc(p) for p in IDS], [Kind.IMAGE], indexes, store)
    report = IndexBuilder(FakeImageEncoder(), None, indexes, store).run(plan)
    assert report.written[Kind.IMAGE] == 2 and report.unreadable_photos == [IDS[1]]
