import numpy as np
import torch

from ood_anns.query_driven_ivf import (
    copy_gain_units,
    load_raw_d_router,
    membership_coverage,
    membership_swap_efficiency_loss,
    membership_target,
    route_visit_counts,
    select_copy_targets,
)
from scripts.train_jointivf_router import boundary_swap_loss


def test_membership_target_preserves_unit_weight_per_gt():
    home = torch.tensor([[0, 1]])
    copies = torch.tensor([[2, -1]])
    target = membership_target(home, copies, 3)
    torch.testing.assert_close(target, torch.tensor([[0.25, 0.5, 0.25]]))
    torch.testing.assert_close(target.sum(dim=1), torch.ones(1))


def test_membership_coverage_is_differentiable_union():
    gates = torch.tensor([[1.0, 0.2, 0.7]], requires_grad=True)
    home = torch.tensor([[0, 1, 0]])
    copies = torch.tensor([[1, 2, -1]])
    covered = membership_coverage(gates, home, copies)
    expected = torch.tensor([[1.0, 1.0 - 0.8 * 0.3, 1.0]])
    torch.testing.assert_close(covered, expected)
    covered.sum().backward()
    assert gates.grad is not None


def test_membership_swap_matches_existing_single_assignment_loss():
    torch.manual_seed(7)
    scores = torch.randn(2, 4)
    home = torch.tensor([[0, 1, 2], [2, 3, 1]])
    copies = torch.full_like(home, -1)
    selected = scores.topk(2, dim=1).indices
    sizes = torch.tensor([3.0, 5.0, 7.0, 11.0])
    target = membership_target(home, copies, 4)
    actual = membership_swap_efficiency_loss(
        scores, target, home, copies, selected, sizes, 0.2
    )
    expected = boundary_swap_loss(
        scores, home, selected, 0.2, cell_sizes=sizes, utility="efficiency"
    )
    torch.testing.assert_close(actual, expected)


def test_copy_gain_uses_home_union_and_budgeted_deterministic_selection():
    ground_truth = np.array([[0, 1], [0, 2]], dtype=np.int32)
    routes = np.array([[1, 0], [1, 0]], dtype=np.int32)
    assignments = np.zeros(3, dtype=np.int32)
    candidates = np.array([1, 1, 0], dtype=np.int32)
    support = np.array([4, 4, 4], dtype=np.uint32)
    gains = copy_gain_units(
        ground_truth, routes, assignments, candidates,
        nprobes=(1, 2), batch_size=1,
    )
    np.testing.assert_array_equal(gains, [2, 1, 0])
    visits = route_visit_counts(routes, 2, 1) + route_visit_counts(routes, 2, 2)
    copies, report = select_copy_targets(
        assignments, candidates, support, gains, visits, copy_budget=1
    )
    np.testing.assert_array_equal(copies, [1, -1, -1])
    assert report["accepted_copy_count"] == 1


def test_router_adds_delta_to_raw_centroids_exactly_once(tmp_path):
    raw_centroids = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    delta = torch.tensor([[0.5, -1.0], [2.0, 0.25]])
    checkpoint = {
        "metric": "ip",
        "train_centroids": True,
        "dimensions": 2,
        "centroid_delta": delta,
        "query_projector": {},
    }
    from ood_anns.navigation import ResidualProjector
    checkpoint["query_projector"] = ResidualProjector(2).state_dict()
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    model, _ = load_raw_d_router(path, raw_centroids, "cpu")
    torch.testing.assert_close(
        model.routing_centroids,
        torch.from_numpy(raw_centroids) + delta,
    )
