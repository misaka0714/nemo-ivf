import numpy as np
import torch

from ood_anns.ivf_joint import squared_l2
from ood_anns.navigation import ResidualProjector
from ood_anns.parametric_router import (
    ParametricCellRouter,
    direct_logits_losses,
    probe_mask_from_scores,
)
from scripts.train_jointivf_router import boundary_swap_loss, target_cell_distribution


def test_initial_logits_match_raw_d_l2_ranking():
    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    projector = ResidualProjector(2)
    model = ParametricCellRouter(projector, centroids, cost_lambda=0.0)
    queries = torch.tensor([[0.2, 0.3], [1.5, -0.5]])
    sizes = torch.tensor([10.0, 20.0, 30.0, 40.0])
    scores = model(queries, sizes)
    expected = -squared_l2(queries, centroids) + queries.square().sum(dim=1, keepdim=True)
    np.testing.assert_allclose(scores.detach().numpy(), expected.detach().numpy(), rtol=1e-6)
    np.testing.assert_array_equal(
        scores.topk(3, dim=1).indices.numpy(),
        (-squared_l2(queries, centroids)).topk(3, dim=1).indices.numpy(),
    )


def test_cost_lambda_applies_same_log_size_adjustment():
    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    sizes = torch.tensor([1.0, 10.0])
    free = ParametricCellRouter(ResidualProjector(2), centroids, 0.0)
    costly = ParametricCellRouter(ResidualProjector(2), centroids, 0.2)
    costly.load_state_dict(free.state_dict())
    query = torch.tensor([[0.2, 0.3]])
    expected = free(query, sizes) - 0.2 * sizes.log()
    np.testing.assert_allclose(costly(query, sizes).detach().numpy(), expected.detach().numpy(), rtol=1e-6)


def test_logits_losses_reach_adapter_cell_weight_and_bias():
    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    model = ParametricCellRouter(ResidualProjector(2), centroids, 0.0)
    query = torch.tensor([[0.2, 0.3]], requires_grad=True)
    sizes = torch.tensor([10.0, 20.0, 30.0])
    scores = model(query, sizes)
    mask, selected = probe_mask_from_scores(scores, 2, 0.5)
    target_cells = torch.tensor([[0, 2, 2, 1]], dtype=torch.int64)
    target = target_cell_distribution(target_cells, 3)
    ce, coverage = direct_logits_losses(scores, target, mask, 0.5)
    swap = boundary_swap_loss(scores, target_cells, selected, 0.5, cell_sizes=sizes, utility="efficiency")
    loss = ce + coverage + swap
    loss.backward()
    assert model.adapter.net[-1].weight.grad is not None
    assert model.cell_weight.grad is not None and model.cell_weight.grad.abs().sum() > 0
    assert model.cell_bias.grad is not None and model.cell_bias.grad.abs().sum() > 0
    assert query.grad is not None


def test_probe_mask_has_hard_forward_and_soft_backward():
    scores = torch.tensor([[1.0, 3.0, 2.0]], requires_grad=True)
    mask, selected = probe_mask_from_scores(scores, 2, 1.0)
    assert selected.tolist() == [[1, 2]]
    assert mask.sum().item() == 2.0
    mask.sum().backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
