import numpy as np
import torch

from ood_anns.ivf_joint import build_inverted_lists
from ood_anns.query_reassignment import (
    build_inverted_lists_with_copies,
    coverage_totals,
    coverage_totals_with_copies,
    evaluate_candidate_utility,
    propose_candidate_cells,
    reassign_with_capacity,
    second_nearest_cells_for_ids,
    select_representative_queries,
    validate_inverted_lists,
    validate_inverted_lists_with_copies,
)
from scripts.evaluate_parametric_router import generate_routes


def test_representative_query_uses_best_rank_then_smallest_query_id():
    ground_truth = np.array([
        [5, 7, 8],
        [7, 5, 8],
        [5, 6, 8],
    ], dtype=np.int32)
    support, best_rank, best_query = select_representative_queries(ground_truth, 9, batch_size=2)
    assert support[5] == 3
    assert best_rank[5] == 0
    assert best_query[5] == 0
    assert best_query[7] == 1
    assert best_query[8] == 0
    assert support[0] == 0 and best_query[0] == -1


def test_candidate_utility_matches_brute_force_and_predicts_actual_gain():
    ground_truth = np.array([[0], [1]], dtype=np.int32)
    routes = np.array([[1], [0]], dtype=np.int32)
    assignments = np.array([0, 1], dtype=np.int32)
    support, _, representative = select_representative_queries(ground_truth, 2)
    candidates = propose_candidate_cells(assignments, routes, support, representative)
    current, proposed = evaluate_candidate_utility(
        ground_truth, routes, assignments, candidates, nprobes=(1,), batch_size=1,
    )
    expected_current = np.zeros((1, 2), dtype=np.uint32)
    expected_proposed = np.zeros((1, 2), dtype=np.uint32)
    for base in range(2):
        for query in range(2):
            for base_id in ground_truth[query]:
                if base_id == base:
                    expected_current[0, base] += int(assignments[base] in routes[query, :1])
                    expected_proposed[0, base] += int(candidates[base] in routes[query, :1])
    np.testing.assert_array_equal(current, expected_current)
    np.testing.assert_array_equal(proposed, expected_proposed)
    result = reassign_with_capacity(
        assignments, candidates, support, current, proposed, np.array([1, 1]),
        min_support=1, capacity_fraction=1.0,
    )
    np.testing.assert_array_equal(result.assignments, [1, 0])
    actual = coverage_totals(ground_truth, routes, result.assignments, nprobes=(1,))
    raw = current.sum(axis=1, dtype=np.int64)
    assert result.executed_gain_units == int((actual - raw).sum()) == 2


def test_low_support_same_cell_and_nonpositive_gain_are_rejected():
    assignments = np.array([0, 0, 0, 0], dtype=np.int32)
    candidates = np.array([1, 0, 1, 1], dtype=np.int32)
    support = np.array([3, 4, 4, 4], dtype=np.uint32)
    current = np.array([[0, 0, 1, 2], [0, 0, 1, 2]], dtype=np.uint32)
    proposed = np.array([[1, 1, 0, 2], [1, 1, 1, 2]], dtype=np.uint32)
    result = reassign_with_capacity(
        assignments, candidates, support, current, proposed, np.array([4, 0]),
        min_support=4, capacity_fraction=0.5,
    )
    assert result.candidate_count == 0
    assert result.moved_base_ids.size == 0
    np.testing.assert_array_equal(result.assignments, assignments)


def test_capacity_limits_and_delta_base_id_tiebreak_are_deterministic():
    assignments = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    candidates = np.array([1, 1, 0, 0, 2, 2], dtype=np.int32)
    support = np.full(6, 4, dtype=np.uint32)
    current = np.zeros((2, 6), dtype=np.uint32)
    proposed = np.zeros((2, 6), dtype=np.uint32)
    proposed[:, :2] = 1
    result = reassign_with_capacity(
        assignments, candidates, support, current, proposed, np.array([2, 2, 2]),
        min_support=4, capacity_fraction=0.5,
    )
    np.testing.assert_array_equal(result.moved_base_ids, [0])
    np.testing.assert_array_equal(result.sizes, [1, 3, 2])
    assert result.executed_gain_units == 2


def test_rebuilt_lists_preserve_every_base_exactly_once():
    assignments = np.array([0, 1, 0, 2, 1, 2, 0], dtype=np.int32)
    lists, sizes = build_inverted_lists(assignments, 3)
    validate_inverted_lists(lists, sizes, assignments.shape[0])
    np.testing.assert_array_equal(sizes, [3, 2, 2])
    for cell in range(3):
        np.testing.assert_array_equal(lists[cell, :sizes[cell]], np.flatnonzero(assignments == cell))


def test_generate_routes_is_invariant_to_evaluation_batch_size():
    class ToyRouter(torch.nn.Module):
        def forward(self, queries, cell_sizes):
            return torch.cat([
                queries[:, :1],
                queries[:, 1:2] * 0.5,
                queries.sum(dim=1, keepdim=True),
                queries[:, :1] - queries[:, 1:2],
            ], dim=1)

    queries = np.array([
        [0.2, 0.8],
        [1.0, -0.3],
        [0.7, 0.4],
        [-0.2, 0.1],
        [0.9, 0.6],
    ], dtype=np.float32)
    sizes = np.array([2, 3, 4, 5], dtype=np.int64)
    reference = generate_routes(ToyRouter(), queries, sizes, 4, 1, torch.device("cpu"))
    for batch_size in [2, 3, 5, 8]:
        actual = generate_routes(ToyRouter(), queries, sizes, 4, batch_size, torch.device("cpu"))
        np.testing.assert_array_equal(actual, reference)


def test_duplicate_lists_preserve_source_and_copy_cardinality():
    assignments = np.array([0, 1, 0], dtype=np.int32)
    copies = np.array([1, -1, 2], dtype=np.int32)
    lists, sizes = build_inverted_lists_with_copies(assignments, copies, 3)
    np.testing.assert_array_equal(sizes, [2, 2, 1])
    np.testing.assert_array_equal(lists[0, :2], [0, 2])
    np.testing.assert_array_equal(lists[1, :2], [0, 1])
    np.testing.assert_array_equal(lists[2, :1], [2])
    validate_inverted_lists_with_copies(lists, sizes, assignments, copies)


def test_duplicate_coverage_is_union_not_double_counting():
    assignments = np.array([0, 0], dtype=np.int32)
    copies = np.array([1, -1], dtype=np.int32)
    ground_truth = np.array([[0], [0]], dtype=np.int32)
    routes = np.array([[0], [1]], dtype=np.int32)
    raw = coverage_totals(ground_truth, routes, assignments, nprobes=(1,))
    duplicated = coverage_totals_with_copies(
        ground_truth, routes, assignments, copies, nprobes=(1,)
    )
    assert int(raw[0]) == 1
    assert int(duplicated[0]) == 2


def test_second_nearest_cell_excludes_home_assignment():
    centroids = torch.tensor([[0.8, 0.2], [0.9, 0.1], [0.0, 1.0]])
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assignments = np.array([1, 2], dtype=np.int32)
    actual = second_nearest_cells_for_ids(
        vectors, np.array([0, 1]), centroids, assignments, "cpu", metric="ip", batch_size=1,
    )
    np.testing.assert_array_equal(actual, [0, 0])
