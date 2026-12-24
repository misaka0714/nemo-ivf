from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ood_anns.ivf_joint import routing_scores
from ood_anns.navigation import ResidualProjector
from ood_anns.query_reassignment import _route_membership


class RawDLoopRouter(nn.Module):
    def __init__(
        self,
        projector: ResidualProjector,
        routing_centroids: torch.Tensor,
        metric: str = "ip",
    ) -> None:
        super().__init__()
        if metric not in {"l2", "ip"}:
            raise ValueError(f"Unknown metric: {metric}")
        self.projector = projector
        self.metric = metric
        self.register_buffer("routing_centroids", routing_centroids)

    def forward(self, queries: torch.Tensor, cell_sizes: torch.Tensor | None = None) -> torch.Tensor:
        return routing_scores(self.projector(queries), self.routing_centroids, metric=self.metric)


def load_raw_d_router(
    model_path: str | Path,
    raw_centroids: np.ndarray,
    device: str | torch.device,
    metric: str | None = None,
) -> tuple[RawDLoopRouter, dict]:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    metric = metric or checkpoint.get("metric", "ip")
    if metric not in {"l2", "ip"}:
        raise ValueError(f"Unknown metric: {metric}")
    centroids = torch.as_tensor(np.asarray(raw_centroids, dtype=np.float32), device=device)
    delta_value = checkpoint.get("centroid_delta")
    delta = (
        delta_value.to(device=device, dtype=centroids.dtype)
        if delta_value is not None else torch.zeros_like(centroids)
    )
    if delta.shape != centroids.shape:
        raise ValueError("centroid_delta and Raw centroids have different shapes")
    projector = ResidualProjector(checkpoint["dimensions"]).to(device)
    projector.load_state_dict(checkpoint["query_projector"])
    model = RawDLoopRouter(projector, centroids + delta, metric=metric).to(device)
    model.eval()
    return model, checkpoint


def membership_target(
    home_cells: torch.Tensor,
    copy_cells: torch.Tensor,
    nlist: int,
) -> torch.Tensor:
    has_copy = copy_cells >= 0
    unit = 1.0 / home_cells.shape[1]
    home_weight = torch.where(
        has_copy,
        torch.full_like(home_cells, unit * 0.5, dtype=torch.float32),
        torch.full_like(home_cells, unit, dtype=torch.float32),
    )
    copy_weight = has_copy.to(torch.float32) * (unit * 0.5)
    target = home_cells.new_zeros(
        (home_cells.shape[0], nlist), dtype=torch.float32
    )
    target.scatter_add_(1, home_cells, home_weight)
    target.scatter_add_(1, copy_cells.clamp_min(0), copy_weight)
    return target


def membership_coverage(
    probe_mask: torch.Tensor,
    home_cells: torch.Tensor,
    copy_cells: torch.Tensor,
) -> torch.Tensor:
    has_copy = copy_cells >= 0
    home_gate = probe_mask.gather(1, home_cells)
    copy_gate = probe_mask.gather(1, copy_cells.clamp_min(0))
    duplicate_gate = 1.0 - (1.0 - home_gate) * (1.0 - copy_gate)
    return torch.where(has_copy, duplicate_gate, home_gate)


def membership_swap_efficiency_loss(
    scores: torch.Tensor,
    target: torch.Tensor,
    home_cells: torch.Tensor,
    copy_cells: torch.Tensor,
    selected: torch.Tensor,
    cell_sizes: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    has_copy = copy_cells >= 0
    target_width = min(home_cells.shape[1], scores.shape[1])
    target_ids = target.topk(target_width, dim=1).indices
    selected_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
    home_covered = selected_mask.gather(1, home_cells)
    copy_covered = selected_mask.gather(1, copy_cells.clamp_min(0)) & has_copy
    uncovered = ~(home_covered | copy_covered)

    unit = 1.0 / home_cells.shape[1]
    home_weight = torch.where(
        has_copy,
        torch.full_like(home_cells, unit * 0.5, dtype=torch.float32),
        torch.full_like(home_cells, unit, dtype=torch.float32),
    ) * uncovered
    copy_weight = has_copy.to(torch.float32) * (unit * 0.5) * uncovered
    missed_target = torch.zeros_like(target)
    missed_target.scatter_add_(1, home_cells, home_weight)
    missed_target.scatter_add_(1, copy_cells.clamp_min(0), copy_weight)

    sizes = cell_sizes.to(device=scores.device, dtype=scores.dtype).clamp_min(1)
    density = target / sizes
    missed_density = missed_target / sizes
    target_density = missed_density.gather(1, target_ids)
    selected_density = density.gather(1, selected)
    weights = (
        target_density.unsqueeze(2) - selected_density.unsqueeze(1)
    ).clamp_min(0)
    target_scores = scores.gather(1, target_ids)
    selected_scores = scores.gather(1, selected)
    logits = (selected_scores.unsqueeze(1) - target_scores.unsqueeze(2)) / temperature
    losses = torch.nn.functional.softplus(logits)
    return (weights * losses).sum() / weights.sum().clamp_min(1e-12)


def route_visit_counts(
    routes,
    nlist: int,
    nprobe: int,
    *,
    batch_size: int = 10000,
) -> np.ndarray:
    counts = np.zeros(nlist, dtype=np.int64)
    for start in range(0, routes.shape[0], batch_size):
        block = np.asarray(routes[start:start + batch_size, :nprobe], dtype=np.int64)
        counts += np.bincount(block.reshape(-1), minlength=nlist)
    return counts


def copy_gain_units(
    ground_truth,
    routes,
    assignments: np.ndarray,
    candidates: np.ndarray,
    *,
    nprobes: tuple[int, ...] = (32, 64),
    batch_size: int = 10000,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    gain_units = np.zeros(assignments.shape[0], dtype=np.int64)
    for start in range(0, ground_truth.shape[0], batch_size):
        stop = min(start + batch_size, ground_truth.shape[0])
        ids = np.asarray(ground_truth[start:stop], dtype=np.int64)
        flat_ids = ids.reshape(-1)
        homes = torch.from_numpy(assignments[ids]).to(device=device, dtype=torch.int64)
        targets = torch.from_numpy(candidates[ids]).to(device=device, dtype=torch.int64)
        route_block = torch.from_numpy(np.asarray(routes[start:stop])).to(
            device=device, dtype=torch.int64
        )
        for nprobe in nprobes:
            home_hit = _route_membership(route_block, homes, nprobe)
            target_hit = _route_membership(route_block, targets, nprobe)
            gain = (~home_hit) & target_hit
            np.add.at(gain_units, flat_ids, gain.cpu().numpy().reshape(-1))
    return gain_units


def select_copy_targets(
    assignments: np.ndarray,
    candidates: np.ndarray,
    support: np.ndarray,
    gain_units: np.ndarray,
    visit_units: np.ndarray,
    copy_budget: int,
    *,
    min_support: int = 4,
) -> tuple[np.ndarray, dict]:
    eligible = (
        (support >= min_support)
        & (candidates != assignments)
        & (gain_units > 0)
    )
    candidate_ids = np.flatnonzero(eligible)
    candidate_visits = visit_units[candidates[candidate_ids]]
    if np.any(candidate_visits <= 0):
        raise RuntimeError("Positive copy gain has zero posting visits")
    ratios = gain_units[candidate_ids] / candidate_visits.astype(np.float64)
    order = np.lexsort((
        candidate_ids,
        -gain_units[candidate_ids],
        -ratios,
    ))
    accepted = candidate_ids[order[:copy_budget]]
    copy_targets = np.full(assignments.shape[0], -1, dtype=np.int32)
    copy_targets[accepted] = candidates[accepted]
    return copy_targets, {
        "eligible_candidate_count": int(candidate_ids.size),
        "accepted_copy_count": int(accepted.size),
        "accepted_gain_units": int(gain_units[accepted].sum()),
        "accepted_visit_units": int(visit_units[candidates[accepted]].sum()),
    }


def scan_totals_from_visits(visit_counts: np.ndarray, sizes: np.ndarray) -> int:
    return int(np.dot(visit_counts, sizes.astype(np.int64)))
