import pytest

from app.services.search.fusion import weighted_rrf


def test_scores_follow_the_formula():
    fused = {f.product_id: f for f in weighted_rrf(["a", "b"], ["b", "c"], alpha=0.7, k=60)}
    assert fused["a"].score == pytest.approx(0.7 / 60)
    assert fused["b"].score == pytest.approx(0.7 / 61 + 0.3 / 60)
    assert fused["c"].score == pytest.approx(0.3 / 61)
    assert (fused["b"].image_rank, fused["b"].text_rank) == (1, 0)
    assert fused["c"].image_rank is None


def test_a_product_found_by_both_branches_wins():
    assert weighted_rrf(["a", "b"], ["b", "c"], alpha=0.5)[0].product_id == "b"


@pytest.mark.parametrize(("alpha", "first"), [(1.0, "a"), (0.0, "x")])
def test_alpha_extremes_follow_one_branch(alpha, first):
    order = [f.product_id for f in weighted_rrf(["a", "b"], ["x", "y"], alpha=alpha)]
    assert order[0] == first


def test_duplicates_count_at_their_best_position_once():
    fused = weighted_rrf(["a", "a", "b"], [], alpha=1.0)
    assert [f.product_id for f in fused] == ["a", "b"]
    assert fused[1].image_rank == 2


def test_ties_are_broken_deterministically():
    # alpha 0.5: a (image 0) and x (text 0) tie; the photo position wins.
    assert [f.product_id for f in weighted_rrf(["a"], ["x"], alpha=0.5)] == ["a", "x"]


def test_empty_inputs():
    assert weighted_rrf([], [], alpha=0.7) == []


@pytest.mark.parametrize(("alpha", "k"), [(-0.1, 60), (1.1, 60), (0.5, -1)])
def test_invalid_parameters(alpha, k):
    with pytest.raises(ValueError):
        weighted_rrf(["a"], ["b"], alpha=alpha, k=k)
