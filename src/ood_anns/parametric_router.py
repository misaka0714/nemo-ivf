from __future__ import annotations

import torch
from torch import nn

from ood_anns.navigation import ResidualProjector


class ResidualAdapter(nn.Module):
    def __init__(self, dimensions: int, hidden: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimensions)
        self.net = nn.Sequential(
            nn.Linear(dimensions, hidden),
            nn.GELU(),
            nn.Linear(hidden, dimensions),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return vectors + self.net(self.norm(vectors))


class ParametricCellRouter(nn.Module):
    def __init__(
        self,
        projector: ResidualProjector,
        centroids: torch.Tensor,
        cost_lambda: float = 0.0,
        metric: str = "l2",
        use_adapter: bool = True,
    ) -> None:
        super().__init__()
        if centroids.ndim != 2 or cost_lambda < 0 or metric not in {"l2", "ip"}:
            raise ValueError("centroids must be a matrix, cost_lambda must be non-negative, and metric must be l2 or ip")
        self.projector = projector
        self.adapter = ResidualAdapter(centroids.shape[1])
        if metric == "l2":
            self.cell_weight = nn.Parameter(2.0 * centroids.clone())
            self.cell_bias = nn.Parameter(-centroids.square().sum(dim=1))
        else:
            self.cell_weight = nn.Parameter(centroids.clone())
            self.cell_bias = nn.Parameter(torch.zeros_like(centroids[:, 0]))
        self.cost_lambda = float(cost_lambda)
        self.metric = metric
        self.use_adapter = use_adapter

    def forward(self, queries: torch.Tensor, cell_sizes: torch.Tensor | None = None) -> torch.Tensor:
        projected = self.projector(queries)
        navigation = self.adapter(projected) if self.use_adapter else projected
        scores = navigation @ self.cell_weight.T + self.cell_bias
        if self.cost_lambda > 0:
            if cell_sizes is None or cell_sizes.shape != (self.cell_weight.shape[0],):
                raise ValueError("cell_sizes is required for cost-adjusted routing")
            scores = scores - self.cost_lambda * cell_sizes.clamp_min(1).log()
        return scores


def probe_mask_from_scores(scores: torch.Tensor, nprobe: int, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    if nprobe <= 0 or nprobe > scores.shape[1] or temperature <= 0:
        raise ValueError("nprobe must be in [1, nlist] and temperature must be positive")
    hard = torch.zeros_like(scores)
    selected = scores.topk(nprobe, dim=1, largest=True).indices
    hard.scatter_(1, selected, 1.0)
    soft = torch.softmax(scores / temperature, dim=1)
    return hard + soft - soft.detach(), selected


def direct_logits_losses(scores, target, probe_mask, temperature):
    cross_entropy = -(target * torch.log_softmax(scores / temperature, dim=1)).sum(dim=1).mean()
    covered = (probe_mask * target).sum(dim=1)
    return cross_entropy, (1.0 - covered).mean()
