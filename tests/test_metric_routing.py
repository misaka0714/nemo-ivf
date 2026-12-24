import numpy as np
import torch

from ood_anns.ivf_joint import assign_nearest, routing_scores, ste_probe_mask
from ood_anns.navigation import ResidualProjector
from ood_anns.parametric_router import ParametricCellRouter
from scripts.train_jointivf_router import direct_router_losses


def sample_centroids():
    return torch.tensor([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0]])


def test_routing_scores_support_l2_and_native_ip():
    centroids = sample_centroids()
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        routing_scores(queries, centroids, metric="ip").numpy(),
        np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]]),
    )
    np.testing.assert_allclose(
        routing_scores(queries, centroids, metric="l2").numpy(),
        np.array([[0.0, -5.0, -4.0], [-2.0, -1.0, -2.0]]),
    )
    with np.testing.assert_raises(ValueError):
        routing_scores(queries, centroids, metric="cosine")


def test_ip_assignment_and_ste_mask_are_consistent():
    centroids = sample_centroids().requires_grad_(True)
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    device = torch.device("cpu")
    assignments = assign_nearest(queries.detach().numpy(), centroids.detach(), device, metric="ip")
    np.testing.assert_array_equal(assignments, [0, 1])
    mask, selected = ste_probe_mask(queries, centroids, nprobe=2, temperature=0.5, metric="ip")
    assert selected.tolist() == [[0, 1], [1, 0]]
    mask.mul(torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    assert queries.grad is not None and torch.isfinite(queries.grad).all()
    assert centroids.grad is not None and torch.isfinite(centroids.grad).all()


def test_p0_ip_initialization_matches_native_ip_ranking():
    centroids = sample_centroids()
    projector = ResidualProjector(2)
    model = ParametricCellRouter(projector, centroids, cost_lambda=0.0, metric="ip")
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.2, 0.3]])
    sizes = torch.tensor([10.0, 20.0, 30.0])
    actual = model(queries, sizes)
    expected = queries @ centroids.T
    np.testing.assert_allclose(actual.detach().numpy(), expected.numpy(), rtol=1e-6)
    np.testing.assert_array_equal(actual.topk(2, dim=1).indices.numpy(), expected.topk(2, dim=1).indices.numpy())
    np.testing.assert_array_equal(model.cell_bias.detach().numpy(), np.zeros(3))


def test_direct_router_ip_losses_reach_query_and_centroids():
    centroids = sample_centroids().requires_grad_(True)
    queries = torch.tensor([[0.2, 0.3], [1.0, -0.5]], requires_grad=True)
    probe_mask, _ = ste_probe_mask(queries, centroids, nprobe=2, temperature=0.5, metric="ip")
    target_cells = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    cross_entropy, coverage = direct_router_losses(
        queries, centroids, target_cells, probe_mask, 0.5, metric="ip"
    )
    (cross_entropy + coverage).backward()
    assert queries.grad is not None and queries.grad.abs().sum() > 0
    assert centroids.grad is not None and centroids.grad.abs().sum() > 0
