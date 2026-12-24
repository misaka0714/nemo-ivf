from __future__ import annotations

import torch
from torch import nn

from ood_anns.entry_router import multi_positive_listwise_loss


class ResidualProjector(nn.Module):
    def __init__(self, dimensions: int, hidden_multiplier: int = 2) -> None:
        super().__init__()
        if dimensions <= 0 or hidden_multiplier <= 0:
            raise ValueError("dimensions and hidden_multiplier must be positive")
        self.dimensions = dimensions
        self.hidden_multiplier = hidden_multiplier
        hidden = dimensions * hidden_multiplier
        self.norm = nn.LayerNorm(dimensions)
        self.net = nn.Sequential(
            nn.Linear(dimensions, hidden),
            nn.GELU(),
            nn.Linear(hidden, dimensions),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.shape[-1] != self.dimensions:
            raise ValueError("Input vector dimension does not match the projector")
        return vectors + self.net(self.norm(vectors))


def negative_squared_l2(query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    if query.ndim != 2 or candidates.ndim != 3:
        raise ValueError("Expected query [B,D] and candidates [B,C,D]")
    if query.shape[0] != candidates.shape[0] or query.shape[1] != candidates.shape[2]:
        raise ValueError("Query/candidate dimensions do not match")
    return -torch.square(candidates - query[:, None, :]).sum(dim=2)


def neighborhood_preservation_loss(
    query: torch.Tensor,
    candidates: torch.Tensor,
    positive_mask: torch.Tensor,
    *,
    distance_scale: float = 1.0,
) -> torch.Tensor:
    if distance_scale <= 0:
        raise ValueError("distance_scale must be positive")
    loss, valid = multi_positive_listwise_loss(
        negative_squared_l2(query, candidates) / distance_scale,
        positive_mask,
    )
    if valid == 0 or loss is None:
        raise ValueError("Every preservation batch must contain at least one positive")
    return loss


def distance_preservation_loss(
    query: torch.Tensor,
    candidates: torch.Tensor,
    raw_query: torch.Tensor,
    raw_candidates: torch.Tensor,
    *,
    distance_scale: float,
) -> torch.Tensor:
    if distance_scale <= 0:
        raise ValueError("distance_scale must be positive")
    student = -negative_squared_l2(query, candidates) / distance_scale
    teacher = -negative_squared_l2(raw_query, raw_candidates) / distance_scale
    return torch.square(student - teacher).mean()


def next_hop_navigation_loss(
    query: torch.Tensor,
    neighbors: torch.Tensor,
    next_hop_positions: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    distance_scale: float = 1.0,
) -> torch.Tensor:
    if query.ndim != 2 or neighbors.ndim != 3:
        raise ValueError("Expected query [B,D] and neighbors [B,M,D]")
    if next_hop_positions.ndim != 1 or next_hop_positions.shape[0] != query.shape[0]:
        raise ValueError("next_hop_positions must be [B]")
    if distance_scale <= 0:
        raise ValueError("distance_scale must be positive")
    logits = negative_squared_l2(query, neighbors) / distance_scale
    losses = nn.functional.cross_entropy(
        logits, next_hop_positions, reduction="none"
    )
    if weights is not None:
        weights = weights.to(dtype=losses.dtype)
        return (losses * weights).sum() / weights.sum().clamp_min(1e-12)
    return losses.mean()
