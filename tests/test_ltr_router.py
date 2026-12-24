import torch

from ood_anns.ivf_joint import routing_scores
from ood_anns.ltr_router import build_router, router_loss, target_cell_counts


def sample_centroids():
    return torch.tensor([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0]])


def test_linear_initialization_preserves_raw_routes():
    centroids = sample_centroids()
    queries = torch.tensor([[0.2, 0.3], [1.0, -0.5]])
    for metric in ("l2", "ip"):
        expected = routing_scores(queries, centroids, metric=metric)
        for family in ("raw", "ltr", "linear"):
            model = build_router(family, centroids, metric=metric)
            actual = model(queries)
            assert torch.equal(actual.topk(3, dim=1).indices, expected.topk(3, dim=1).indices)


def test_ltr_and_count_objectives_match_manual_forms():
    scores = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 3.0]], requires_grad=True)
    targets = torch.tensor([[0, 0, 1], [2, 2, 2]])
    ltr = router_loss("ltr", scores, targets, temperature=0.5)
    expected_ltr = torch.nn.functional.cross_entropy(scores / 0.5, targets[:, 0])
    torch.testing.assert_close(ltr, expected_ltr)
    linear = router_loss("linear", scores, targets, temperature=0.5)
    distribution = target_cell_counts(targets, 3) / 3
    expected_linear = -(distribution * torch.log_softmax(scores / 0.5, dim=1)).sum(dim=1).mean()
    torch.testing.assert_close(linear, expected_linear)


def test_lira_uses_binary_labels_and_finite_gradients():
    centroids = sample_centroids()
    model = build_router("lira", centroids, metric="ip", hidden=4)
    queries = torch.tensor([[0.2, 0.3], [1.0, -0.5]])
    targets = torch.tensor([[0, 0, 1], [2, 2, 2]])
    scores = model(queries)
    assert scores.shape == (2, 3)
    loss = router_loss("lira", scores, targets, temperature=1.0)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        scores, torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_p0_ablations_preserve_raw_d_initialization():
    from ood_anns.navigation import ResidualProjector

    centroids = sample_centroids()
    queries = torch.tensor([[0.2, 0.3], [1.0, -0.5]])
    raw_d = build_router("raw_d", centroids, metric="ip", projector=ResidualProjector(2))
    p0 = build_router("p0_ce", centroids, metric="ip", projector=ResidualProjector(2))
    no_adapter = build_router("p0_no_adapter_ce", centroids, metric="ip", projector=ResidualProjector(2))
    expected = raw_d(queries)
    torch.testing.assert_close(p0(queries), expected)
    torch.testing.assert_close(no_adapter(queries), expected)
    with torch.no_grad():
        p0.adapter.net[-1].weight.normal_(0, 0.1)
        p0.adapter.net[-1].bias.normal_(0, 0.1)
    assert not torch.allclose(p0(queries), expected)
    torch.testing.assert_close(no_adapter(queries), expected)
