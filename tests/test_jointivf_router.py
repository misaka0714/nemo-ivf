import numpy as np
import torch

from scripts.train_jointivf_router import (
    boundary_swap_loss,
    direct_router_losses,
    target_cell_distribution,
)


def test_target_cell_distribution_counts_repeated_targets():
    target = torch.tensor([[0, 0, 2, 4]], dtype=torch.int64)
    distribution = target_cell_distribution(target, 5)
    assert distribution.shape == (1, 5)
    assert distribution[0, 0].item() == 0.5
    assert distribution[0, 2].item() == 0.25
    assert distribution[0, 4].item() == 0.25
    assert distribution.sum(dim=1).item() == 1.0


def test_direct_router_losses_reward_correct_hard_probe_coverage():
    query = torch.zeros(1, 2)
    centroids = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    target_cells = torch.tensor([[0, 0, 1, 2]], dtype=torch.int64)
    good_mask = torch.tensor([[1.0, 1.0, 1.0]])
    bad_mask = torch.tensor([[1.0, 0.0, 0.0]])
    good_ce, good_coverage = direct_router_losses(
        query, centroids, target_cells, good_mask, 1.0
    )
    _, bad_coverage = direct_router_losses(
        query, centroids, target_cells, bad_mask, 1.0
    )
    assert torch.isfinite(good_ce)
    assert good_coverage.item() == 0.0
    assert bad_coverage.item() == 0.5


def test_boundary_swap_loss_rewards_correct_top_m_selection():
    scores = torch.tensor([[0.0, -0.1, -2.0, -3.0]])
    target_cells = torch.tensor([[0, 1]])
    correct = boundary_swap_loss(
        scores, target_cells, torch.tensor([[0, 1]]), temperature=1.0
    )
    incorrect = boundary_swap_loss(
        scores, target_cells, torch.tensor([[2, 3]]), temperature=1.0
    )
    assert correct.item() == 0.0
    assert incorrect.item() > 0.0


def test_boundary_swap_loss_weights_larger_utility_improvements():
    scores = torch.tensor([[-10.0, 0.0, 1.0]])
    selected = torch.tensor([[2]])
    hard_positive = boundary_swap_loss(
        scores, torch.tensor([[0, 0, 0, 1]]), selected, temperature=1.0
    )
    easy_positive = boundary_swap_loss(
        scores, torch.tensor([[0, 1, 1, 1]]), selected, temperature=1.0
    )
    assert hard_positive.item() > easy_positive.item()


def test_boundary_swap_loss_without_missed_targets_has_zero_gradient():
    scores = torch.tensor([[0.0, -0.1, -2.0]], requires_grad=True)
    loss = boundary_swap_loss(
        scores, torch.tensor([[0, 1]]), torch.tensor([[0, 1]]), temperature=1.0
    )
    loss.backward()
    assert loss.item() == 0.0
    assert scores.grad is not None
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_boundary_swap_loss_backpropagates_to_query_and_centroid_delta():
    query = torch.tensor([[0.0, 0.0]], requires_grad=True)
    fixed = torch.tensor([[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    delta = torch.zeros_like(fixed, requires_grad=True)
    centroids = fixed + delta
    scores = -torch.square(query[:, None, :] - centroids[None, :, :]).sum(dim=2)
    selected = scores.topk(1, dim=1, largest=True).indices
    loss = boundary_swap_loss(scores, torch.tensor([[0]]), selected, temperature=1.0)
    loss.backward()
    assert query.grad is not None and query.grad.abs().sum().item() > 0
    assert delta.grad is not None and delta.grad.abs().sum().item() > 0
    assert torch.isfinite(delta.grad).all()


def test_pareto_swap_rewards_equal_coverage_with_smaller_list():
    scores = torch.tensor([[-1.0, 0.0, -2.0]])
    target_cells = torch.tensor([[0, 1]])
    selected = torch.tensor([[1]])
    sizes = torch.tensor([1.0, 10.0, 1.0])
    coverage = boundary_swap_loss(scores, target_cells, selected, 1.0)
    pareto = boundary_swap_loss(
        scores, target_cells, selected, 1.0, cell_sizes=sizes, utility="pareto"
    )
    assert coverage.item() == 0.0
    assert pareto.item() > 0.0


def test_pareto_swap_rejects_larger_targets_and_handles_empty_selected():
    scores = torch.tensor([[-1.0, 0.0, -2.0]], requires_grad=True)
    target_cells = torch.tensor([[0, 1]])
    selected = torch.tensor([[1]])
    larger = boundary_swap_loss(
        scores, target_cells, selected, 1.0,
        cell_sizes=torch.tensor([10.0, 1.0, 1.0]), utility="pareto",
    )
    empty = boundary_swap_loss(
        scores, torch.tensor([[0, 0]]), torch.tensor([[2]]), 1.0,
        cell_sizes=torch.tensor([1.0, 10.0, 0.0]), utility="pareto",
    )
    (larger + empty).backward()
    assert larger.item() == 0.0
    assert empty.item() == 0.0
    assert torch.isfinite(scores.grad).all()


def test_efficiency_swap_prioritizes_smaller_list_with_equal_hits():
    scores = torch.tensor([[-1.0, 0.0, -2.0]])
    target_cells = torch.tensor([[0, 1]])
    selected = torch.tensor([[1]])
    efficiency = boundary_swap_loss(
        scores, target_cells, selected, 1.0,
        cell_sizes=torch.tensor([1.0, 10.0, 1.0]), utility="efficiency",
    )
    assert efficiency.item() > 0.0


def test_cost_aware_losses_have_finite_gradients():
    scores = torch.tensor([[-1.0, 0.0, -2.0]], requires_grad=True)
    target_cells = torch.tensor([[0, 1]])
    selected = torch.tensor([[1]])
    sizes = torch.tensor([1.0, 10.0, 1.0])
    efficiency = boundary_swap_loss(
        scores, target_cells, selected, 1.0, cell_sizes=sizes, utility="efficiency"
    )
    pareto = boundary_swap_loss(
        scores, target_cells, selected, 1.0, cell_sizes=sizes, utility="pareto"
    )
    (efficiency + pareto).backward()
    assert scores.grad is not None
    assert scores.grad.abs().sum().item() > 0
    assert torch.isfinite(scores.grad).all()


def test_pareto_swap_supports_multiple_selected_cells():
    scores = torch.tensor([[-1.0, 0.0, -0.5, -0.2]], requires_grad=True)
    loss = boundary_swap_loss(
        scores,
        torch.tensor([[0, 1]]),
        torch.tensor([[1, 2, 3]]),
        1.0,
        cell_sizes=torch.tensor([1.0, 10.0, 2.0, 3.0]),
        utility="pareto",
    )
    loss.backward()
    assert loss.item() > 0.0
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
