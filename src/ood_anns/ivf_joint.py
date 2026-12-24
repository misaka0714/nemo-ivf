from __future__ import annotations

import numpy as np
import torch


def squared_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (
        left.square().sum(dim=-1, keepdim=True)
        + right.square().sum(dim=-1)
        - 2.0 * (left @ right.T)
    )


def routing_scores(
    query: torch.Tensor,
    centroids: torch.Tensor,
    *,
    metric: str = "l2",
) -> torch.Tensor:
    if metric == "l2":
        return -squared_l2(query, centroids)
    if metric == "ip":
        return query @ centroids.T
    raise ValueError(f"Unknown metric: {metric}")


def soft_assignment(
    vectors: torch.Tensor,
    centroids: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return torch.softmax(-squared_l2(vectors, centroids) / temperature, dim=-1)


def ste_probe_mask(
    query: torch.Tensor,
    centroids: torch.Tensor,
    *,
    nprobe: int,
    temperature: float = 1.0,
    metric: str = "l2",
) -> tuple[torch.Tensor, torch.Tensor]:
    if nprobe <= 0 or nprobe > centroids.shape[0]:
        raise ValueError("nprobe must be in [1, nlist]")
    scores = routing_scores(query, centroids, metric=metric)
    hard = torch.zeros_like(scores)
    selected = torch.topk(scores, k=nprobe, dim=1, largest=True).indices
    hard.scatter_(1, selected, 1.0)
    soft = torch.softmax(scores / temperature, dim=1)
    mask = hard + soft - soft.detach()
    return mask, selected


def multi_probe_coverage_loss(
    targets: torch.Tensor,
    centroids: torch.Tensor,
    probe_mask: torch.Tensor,
    *,
    assignment_temperature: float = 1.0,
) -> torch.Tensor:
    assignments = soft_assignment(
        targets.reshape(-1, targets.shape[-1]),
        centroids,
        temperature=assignment_temperature,
    ).reshape(targets.shape[0], targets.shape[1], centroids.shape[0])
    coverage = torch.einsum("bk,btk->bt", probe_mask, assignments)
    return -torch.log(coverage.clamp_min(1e-12)).mean()


def cell_balance_loss(
    vectors: torch.Tensor,
    centroids: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    assignments = soft_assignment(vectors, centroids, temperature=temperature)
    cell_mass = assignments.mean(dim=0)
    return assignments.shape[1] * torch.square(cell_mass - 1.0 / assignments.shape[1]).sum()


def scan_budget_loss(
    probe_mask: torch.Tensor,
    cell_sizes: torch.Tensor,
    *,
    target_budget: float,
) -> torch.Tensor:
    if target_budget <= 0:
        raise ValueError("target_budget must be positive")
    expected = probe_mask @ cell_sizes.to(dtype=probe_mask.dtype)
    return torch.relu(expected / target_budget - 1.0).square().mean()


def build_inverted_lists(
    assignments: np.ndarray,
    nlist: int,
) -> tuple[np.ndarray, np.ndarray]:
    assignments = np.asarray(assignments, dtype=np.int32)
    if assignments.ndim != 1 or np.any(assignments < 0) or np.any(assignments >= nlist):
        raise ValueError("Invalid IVF assignments")
    counts = np.bincount(assignments, minlength=nlist).astype(np.int32)
    maximum = int(counts.max())
    lists = np.full((nlist, maximum), -1, dtype=np.int32)
    positions = np.zeros(nlist, dtype=np.int32)
    for node, cell in enumerate(assignments):
        lists[cell, positions[cell]] = node
        positions[cell] += 1
    return lists, counts


def assign_nearest(
    vectors: np.ndarray,
    centroids: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 4096,
    metric: str = "l2",
) -> np.ndarray:
    output = np.empty(vectors.shape[0], dtype=np.int32)
    with torch.inference_mode():
        for start in range(0, vectors.shape[0], batch_size):
            stop = min(start + batch_size, vectors.shape[0])
            block = torch.from_numpy(np.asarray(vectors[start:stop])).to(device)
            output[start:stop] = routing_scores(block, centroids, metric=metric).argmax(dim=1).cpu().numpy()
    return output
