from __future__ import annotations

import numpy as np
import torch

from ood_anns.ivf_joint import soft_assignment, squared_l2, ste_probe_mask


def uniform_indices(query_count: int, sample_count: int) -> np.ndarray:
    if query_count <= 0 or sample_count <= 0 or sample_count > query_count:
        raise ValueError("sample_count must be in [1, query_count]")
    return np.linspace(0, query_count - 1, num=sample_count, dtype=np.int64)


def build_hotspot_counts(ground_truth, ntotal: int, batch_size: int = 10000) -> np.ndarray:
    if ntotal <= 0 or batch_size <= 0:
        raise ValueError("ntotal and batch_size must be positive")
    counts = np.zeros(ntotal, dtype=np.uint32)
    rows = ground_truth.shape[0]
    for start in range(0, rows, batch_size):
        ids = np.asarray(ground_truth[start:start + batch_size], dtype=np.int64).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= ntotal):
            raise ValueError("Invalid base ID in ground truth")
        np.add.at(counts, ids, 1)
    return counts


def cell_hotspot_counts(lists, sizes, hotspot_mask: np.ndarray) -> np.ndarray:
    lists = np.asarray(lists, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    if lists.shape[0] != sizes.shape[0] or np.any(sizes < 0) or np.any(sizes > lists.shape[1]):
        raise ValueError("Invalid inverted-list sizes")
    output = np.zeros(sizes.shape[0], dtype=np.int64)
    for cell, size in enumerate(sizes):
        output[cell] = hotspot_mask[lists[cell, :size]].sum()
    return output


def oracle_scan_statistics(routes, sizes, cell_hotspots, nprobes) -> list[dict]:
    routes = np.asarray(routes, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    cell_hotspots = np.asarray(cell_hotspots, dtype=np.int64)
    if routes.ndim != 2 or sizes.shape != cell_hotspots.shape:
        raise ValueError("Invalid Oracle routes or cell statistics")
    if np.any(routes < 0) or np.any(routes >= sizes.shape[0]):
        raise ValueError("Invalid Oracle cell ID")
    output = []
    for nprobe in nprobes:
        if nprobe <= 0 or nprobe > routes.shape[1]:
            raise ValueError("nprobe must be in [1, routes.columns]")
        selected = routes[:, :nprobe]
        scanned = sizes[selected].sum(axis=1, dtype=np.int64)
        hotspots = cell_hotspots[selected].sum(axis=1, dtype=np.int64)
        ratios = np.divide(
            hotspots, scanned, out=np.zeros(scanned.shape, dtype=np.float64), where=scanned > 0
        )
        output.append({
            "nprobe": int(nprobe),
            "mean_scanned": float(scanned.mean()),
            "p95_scanned": float(np.quantile(scanned, 0.95)),
            "macro_hotspot_fraction": float(ratios.mean()),
            "micro_hotspot_fraction": float(hotspots.sum() / max(scanned.sum(), 1)),
            "total_scanned": int(scanned.sum()),
            "total_hotspots": int(hotspots.sum()),
        })
    return output


def top2_distance_gaps(nav_query: torch.Tensor, centroids: torch.Tensor) -> np.ndarray:
    distances = squared_l2(nav_query, centroids)
    nearest = distances.topk(2, dim=1, largest=False).values
    return (nearest[:, 1] - nearest[:, 0]).cpu().numpy()


def soft_hard_coverage_metrics(
    nav_query: torch.Tensor,
    nav_targets: torch.Tensor,
    target_cells: torch.Tensor,
    centroids: torch.Tensor,
    nprobes,
    temperature: float,
) -> dict:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    output = {}
    for nprobe in nprobes:
        probe_mask, selected = ste_probe_mask(
            nav_query, centroids, nprobe=nprobe, temperature=temperature
        )
        assignments = soft_assignment(
            nav_targets.reshape(-1, nav_targets.shape[-1]), centroids,
            temperature=temperature,
        ).reshape(nav_targets.shape[0], nav_targets.shape[1], centroids.shape[0])
        coverage = torch.einsum("bk,btk->bt", probe_mask, assignments)
        loss = -torch.log(coverage.clamp_min(1e-12)).mean()
        selected_mask = torch.zeros_like(probe_mask, dtype=torch.bool).scatter_(1, selected, True)
        hard = selected_mask.gather(1, target_cells).float().mean()
        output[str(nprobe)] = {
            "soft_coverage_loss": float(loss),
            "soft_geometric_coverage": float(torch.exp(-loss)),
            "soft_mean_coverage": float(coverage.mean()),
            "hard_mean_coverage": float(hard),
        }
    return output
