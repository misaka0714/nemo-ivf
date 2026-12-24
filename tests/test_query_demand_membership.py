import numpy as np
import torch

from ood_anns.query_demand_membership import (
    ComboEvaluator,
    build_lists_from_positions,
    select_rows,
    validate_lists_from_positions,
)


def test_combo_evaluator_handles_copy_and_padding():
    candidates = np.array([[0, 1, 2, -1, -1, -1]], dtype=np.int32)
    evaluator = ComboEvaluator(
        candidates=candidates,
        inverted_base=np.array([0, 0], dtype=np.int32),
        inverted_query=np.array([0, 1], dtype=np.int32),
        offsets=np.array([0, 2], dtype=np.int64),
        support=np.array([2], dtype=np.uint32),
        routes=np.array([
            np.arange(64),
            np.arange(1, 65),
        ], dtype=np.int32),
        visit32=np.ones(65, dtype=np.int64),
        visit64=np.ones(65, dtype=np.int64),
        device=torch.device("cpu"),
        relation_batch=1,
    )
    current_home = np.array([0], dtype=np.int32)
    current_copy = np.array([1], dtype=np.int32)
    result = evaluator.evaluate(np.array([0]), current_home, current_copy)
    assert result["current_g32"][0] == 2 and result["current_g64"][0] == 2
    assert result["dg32"][0, 2] == 0 and result["dg64"][0, 2] == 0
    assert result["dd32"][0, 2] == -1 and result["dd64"][0, 2] == -1
    assert result["dk"][0, 2] == -1
    assert not result["valid_combo"][0, 3]
    feasible = (
        result["valid_combo"]
        & (result["dg32"] >= 0) & (result["dg64"] >= 0)
        & (result["dd32"] <= 0) & (result["dd64"] <= 0)
        & (result["dk"] <= 0)
        & (((result["dd32"] + result["dd64"]) < 0) | (result["dk"] < 0))
    )
    selected = select_rows(
        feasible, result["dg32"], result["dg64"], result["dd32"],
        result["dd64"], result["dk"], result["first_cell"], result["second_cell"],
    )
    assert selected[0] == 1


def test_materialization_allows_raw_home_removal_and_dedup():
    new_home = np.array([0, 2, 1], dtype=np.int32)
    new_copy = np.array([1, -1, -1], dtype=np.int32)
    lists, sizes = build_lists_from_positions(new_home, new_copy, 3)
    validate_lists_from_positions(lists, sizes, new_home, new_copy)
    base = 0
    assert base not in lists[2, :sizes[2]]
    assert base in lists[0, :sizes[0]]
    assert base in lists[1, :sizes[1]]
    both = [int(value) for value in lists[0, :sizes[0]] if value == base]
    both += [int(value) for value in lists[1, :sizes[1]] if value == base]
    assert len(set(both)) == 1


def test_seven_candidate_combo_spec_and_metric_forward():
    from ood_anns.navigation import ResidualProjector
    from ood_anns.query_demand_membership import make_combo_spec
    from ood_anns.query_driven_ivf import RawDLoopRouter

    spec = make_combo_spec(7)
    assert spec.first.size == 28 and spec.index_by_mask.size == 128
    candidates = np.array([[0, 1, 2, 3, 4, 5, 6]], dtype=np.int32)
    evaluator = ComboEvaluator(
        candidates=candidates,
        inverted_base=np.array([0, 0], dtype=np.int32),
        inverted_query=np.array([0, 1], dtype=np.int32),
        offsets=np.array([0, 2], dtype=np.int64),
        support=np.array([2], dtype=np.uint32),
        routes=np.array([np.arange(64), np.arange(1, 65)], dtype=np.int32),
        visit32=np.ones(65, dtype=np.int64), visit64=np.ones(65, dtype=np.int64),
        device=torch.device("cpu"), relation_batch=1, combo_spec=spec,
    )
    result = evaluator.evaluate(
        np.array([0]), np.array([0], dtype=np.int32), np.array([1], dtype=np.int32))
    assert result["dg32"].shape == (1, 28)
    assert result["valid_combo"].all()

    projector = ResidualProjector(2)
    centroids = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    queries = torch.tensor([[0.5, 1.0]])
    l2 = RawDLoopRouter(projector, centroids, metric="l2")(queries)
    ip = RawDLoopRouter(projector, centroids, metric="ip")(queries)
    expected_l2 = -((queries.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(dim=2)
    torch.testing.assert_close(l2, expected_l2)
    torch.testing.assert_close(ip, queries @ centroids.T)
