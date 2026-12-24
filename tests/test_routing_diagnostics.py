import numpy as np
import pytest
import torch

from ood_anns.routing_diagnostics import (
    build_hotspot_counts,
    cell_hotspot_counts,
    oracle_scan_statistics,
    soft_hard_coverage_metrics,
    top2_distance_gaps,
    uniform_indices,
)


def test_uniform_indices_are_deterministic_and_cover_full_range():
    np.testing.assert_array_equal(uniform_indices(10, 3), [0, 4, 9])
    np.testing.assert_array_equal(uniform_indices(10, 3), uniform_indices(10, 3))
    with pytest.raises(ValueError):
        uniform_indices(10, 11)


def test_hotspot_counts_and_cell_counts_ignore_padding():
    ground_truth = np.array([[0, 1, 1, 3]], dtype=np.int32)
    counts = build_hotspot_counts(ground_truth, 5, batch_size=1)
    np.testing.assert_array_equal(counts, [1, 2, 0, 1, 0])
    mask = counts > 0
    lists = np.array([[0, 1, -1], [2, 3, 4]], dtype=np.int32)
    sizes = np.array([2, 3], dtype=np.int32)
    np.testing.assert_array_equal(cell_hotspot_counts(lists, sizes, mask), [2, 1])
    with pytest.raises(ValueError):
        build_hotspot_counts(np.array([[5]], dtype=np.int32), 5)


def test_oracle_scan_statistics_match_manual_counts():
    routes = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int32)
    sizes = np.array([2, 3, 4], dtype=np.int64)
    cell_hotspots = np.array([1, 2, 0], dtype=np.int64)
    rows = oracle_scan_statistics(routes, sizes, cell_hotspots, nprobes=[1, 2])
    assert rows[0]["total_scanned"] == 5
    assert rows[0]["total_hotspots"] == 3
    assert rows[0]["micro_hotspot_fraction"] == pytest.approx(0.6)
    assert rows[0]["macro_hotspot_fraction"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert rows[1]["micro_hotspot_fraction"] == pytest.approx(5 / 12)
    assert rows[1]["macro_hotspot_fraction"] == pytest.approx((0.6 + 2 / 7) / 2)


def test_soft_and_hard_coverage_are_reported_separately():
    query = torch.tensor([[0.0, 0.0]])
    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    targets = torch.tensor([[[1.0, 0.0]]])
    target_cells = torch.tensor([[1]], dtype=torch.int64)
    report = soft_hard_coverage_metrics(
        query, targets, target_cells, centroids, nprobes=[1, 2], temperature=0.1
    )
    assert report["1"]["hard_mean_coverage"] == 0.0
    assert report["2"]["hard_mean_coverage"] == 1.0
    assert report["2"]["soft_mean_coverage"] > report["1"]["soft_mean_coverage"]
    assert 0.0 < report["1"]["soft_geometric_coverage"] < 1.0
    np.testing.assert_allclose(top2_distance_gaps(query, centroids), [1.0])
