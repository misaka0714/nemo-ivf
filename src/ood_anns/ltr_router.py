from __future__ import annotations

import torch
from torch import nn

from ood_anns.ivf_joint import routing_scores
from ood_anns.navigation import ResidualProjector
from ood_anns.parametric_router import ParametricCellRouter


class LinearCellRouter(nn.Module):
    def __init__(self, centroids: torch.Tensor, *, metric: str = "l2", use_bias: bool = False) -> None:
        super().__init__()
        if centroids.ndim != 2 or metric not in {"l2", "ip"}:
            raise ValueError("centroids must be a matrix and metric must be l2 or ip")
        if metric == "l2":
            self.cell_weight = nn.Parameter(2.0 * centroids.clone())
            initial_bias = -centroids.square().sum(dim=1)
        else:
            self.cell_weight = nn.Parameter(centroids.clone())
            initial_bias = torch.zeros_like(centroids[:, 0])
        if use_bias:
            self.cell_bias = nn.Parameter(initial_bias)
        else:
            self.register_buffer("cell_bias", initial_bias)
        self.metric = metric

    def forward(self, queries: torch.Tensor, cell_sizes: torch.Tensor | None = None) -> torch.Tensor:
        return queries @ self.cell_weight.T + self.cell_bias


class ProbingCellRouter(nn.Module):
    def __init__(
        self,
        centroids: torch.Tensor,
        *,
        metric: str = "l2",
        hidden: int = 512,
    ) -> None:
        super().__init__()
        if centroids.ndim != 2 or metric not in {"l2", "ip"} or hidden <= 0:
            raise ValueError("Invalid probing router configuration")
        nlist, dimensions = centroids.shape
        self.centroids = nn.Buffer(centroids.clone())
        self.metric = metric
        self.hidden = hidden
        self.query_encoder = ResidualProjector(dimensions)
        self.score_encoder = nn.Sequential(
            nn.Linear(nlist, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.probe_head = nn.Sequential(
            nn.Linear(dimensions + hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, nlist),
        )

    def forward(self, queries: torch.Tensor, cell_sizes: torch.Tensor | None = None) -> torch.Tensor:
        query_features = self.query_encoder(queries)
        raw_scores = routing_scores(queries, self.centroids, metric=self.metric)
        score_features = self.score_encoder(raw_scores)
        return self.probe_head(torch.cat([query_features, score_features], dim=1))


def build_router(
    family: str,
    centroids: torch.Tensor,
    *,
    metric: str = "l2",
    hidden: int = 512,
    projector: ResidualProjector | None = None,
) -> nn.Module:
    if family in {"raw", "ltr"}:
        return LinearCellRouter(centroids, metric=metric, use_bias=False)
    if family == "linear":
        return LinearCellRouter(centroids, metric=metric, use_bias=True)
    if family == "lira":
        return ProbingCellRouter(centroids, metric=metric, hidden=hidden)
    if family in {"raw_d", "p0_ce", "p0_no_adapter_ce"}:
        if projector is None:
            projector = ResidualProjector(centroids.shape[1])
        return ParametricCellRouter(
            projector, centroids, cost_lambda=0.0, metric=metric,
            use_adapter=family == "p0_ce",
        )
    raise ValueError(f"Unknown router family: {family}")


def target_cell_counts(target_cells: torch.Tensor, nlist: int) -> torch.Tensor:
    counts = torch.zeros(
        target_cells.shape[0], nlist, dtype=torch.float32, device=target_cells.device
    )
    counts.scatter_add_(1, target_cells, torch.ones_like(target_cells, dtype=torch.float32))
    return counts


def router_loss(
    family: str,
    scores: torch.Tensor,
    target_cells: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if family == "ltr":
        return nn.functional.cross_entropy(scores / temperature, target_cells[:, 0])
    counts = target_cell_counts(target_cells, scores.shape[1])
    if family in {"linear", "p0_ce", "p0_no_adapter_ce"}:
        target = counts / target_cells.shape[1]
        return -(target * nn.functional.log_softmax(scores / temperature, dim=1)).sum(dim=1).mean()
    if family == "lira":
        return nn.functional.binary_cross_entropy_with_logits(scores, (counts > 0).float())
    raise ValueError(f"Unknown router family: {family}")
