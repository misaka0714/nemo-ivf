from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ood_anns.ivf_joint import routing_scores


@dataclass(frozen=True)
class ReassignmentResult:
    assignments: np.ndarray
    sizes: np.ndarray
    moved_base_ids: np.ndarray
    candidate_count: int
    predicted_candidate_gain_units: int
    executed_gain_units: int


def select_representative_queries(
    ground_truth,
    ntotal: int,
    *,
    batch_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if ntotal <= 0 or batch_size <= 0 or ground_truth.ndim != 2 or ground_truth.shape[0] <= 0:
        raise ValueError("ground_truth must be a non-empty matrix and ntotal/batch_size must be positive")
    query_count, gt_width = ground_truth.shape
    support = np.zeros(ntotal, dtype=np.uint32)
    best_keys = np.full(ntotal, np.iinfo(np.int64).max, dtype=np.int64)
    ranks = np.arange(gt_width, dtype=np.int64)[None, :]
    for start in range(0, query_count, batch_size):
        stop = min(start + batch_size, query_count)
        ids = np.asarray(ground_truth[start:stop], dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= ntotal):
            raise ValueError("Invalid base ID in ground truth")
        flat_ids = ids.reshape(-1)
        np.add.at(support, flat_ids, 1)
        query_ids = np.arange(start, stop, dtype=np.int64)[:, None]
        keys = ranks * query_count + query_ids
        np.minimum.at(best_keys, flat_ids, keys.reshape(-1))
    best_rank = np.full(ntotal, gt_width, dtype=np.int32)
    best_query = np.full(ntotal, -1, dtype=np.int64)
    seen = support > 0
    best_rank[seen] = (best_keys[seen] // query_count).astype(np.int32)
    best_query[seen] = best_keys[seen] % query_count
    return support, best_rank, best_query


def propose_candidate_cells(
    assignments: np.ndarray,
    routes,
    support: np.ndarray,
    representative_queries: np.ndarray,
) -> np.ndarray:
    assignments = np.asarray(assignments)
    if assignments.ndim != 1 or support.shape != assignments.shape or representative_queries.shape != assignments.shape:
        raise ValueError("Base arrays must have matching one-dimensional shapes")
    if routes.ndim != 2 or routes.shape[1] < 1:
        raise ValueError("routes must have at least one column")
    candidates = assignments.copy()
    seen = support > 0
    selected_queries = representative_queries[seen]
    if np.any(selected_queries < 0) or np.any(selected_queries >= routes.shape[0]):
        raise ValueError("Invalid representative query")
    candidates[seen] = routes[selected_queries, 0]
    return candidates


def _route_membership(routes: torch.Tensor, cells: torch.Tensor, nprobe: int) -> torch.Tensor:
    sorted_routes = routes[:, :nprobe].sort(dim=1).values
    positions = torch.searchsorted(sorted_routes, cells)
    found = positions < nprobe
    gathered = sorted_routes.gather(1, positions.clamp_max(nprobe - 1))
    return found & gathered.eq(cells)


def evaluate_candidate_utility(
    ground_truth,
    routes,
    assignments: np.ndarray,
    candidates: np.ndarray,
    *,
    nprobes: tuple[int, ...] = (32, 64),
    batch_size: int = 10000,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    assignments = np.asarray(assignments)
    candidates = np.asarray(candidates)
    if ground_truth.ndim != 2 or routes.ndim != 2 or ground_truth.shape[0] != routes.shape[0]:
        raise ValueError("ground_truth and routes must have matching query rows")
    if assignments.ndim != 1 or candidates.shape != assignments.shape or batch_size <= 0:
        raise ValueError("Invalid base assignments or batch_size")
    if not nprobes or any(n <= 0 or n > routes.shape[1] for n in nprobes):
        raise ValueError("nprobes must be in [1, routes.columns]")
    ntotal = assignments.shape[0]
    current_counts = np.zeros((len(nprobes), ntotal), dtype=np.uint32)
    candidate_counts = np.zeros((len(nprobes), ntotal), dtype=np.uint32)
    for start in range(0, ground_truth.shape[0], batch_size):
        stop = min(start + batch_size, ground_truth.shape[0])
        ids = np.asarray(ground_truth[start:stop], dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= ntotal):
            raise ValueError("Invalid base ID in ground truth")
        current_cells = assignments[ids]
        candidate_cells = candidates[ids]
        cells = torch.from_numpy(np.concatenate([current_cells, candidate_cells], axis=1)).to(device=device, dtype=torch.int64)
        route_block = torch.from_numpy(np.asarray(routes[start:stop])).to(device=device, dtype=torch.int64)
        width = ids.shape[1]
        flat_ids = ids.reshape(-1)
        for index, nprobe in enumerate(nprobes):
            hits = _route_membership(route_block, cells, nprobe).cpu().numpy()
            np.add.at(current_counts[index], flat_ids, hits[:, :width].reshape(-1))
            np.add.at(candidate_counts[index], flat_ids, hits[:, width:].reshape(-1))
    return current_counts, candidate_counts


def coverage_totals(
    ground_truth,
    routes,
    assignments: np.ndarray,
    *,
    nprobes: tuple[int, ...] = (32, 64),
    batch_size: int = 10000,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    assignments = np.asarray(assignments)
    if ground_truth.ndim != 2 or routes.ndim != 2 or ground_truth.shape[0] != routes.shape[0]:
        raise ValueError("ground_truth and routes must have matching query rows")
    if assignments.ndim != 1 or batch_size <= 0:
        raise ValueError("Invalid assignments or batch_size")
    if not nprobes or any(n <= 0 or n > routes.shape[1] for n in nprobes):
        raise ValueError("nprobes must be in [1, routes.columns]")
    totals = np.zeros(len(nprobes), dtype=np.int64)
    for start in range(0, ground_truth.shape[0], batch_size):
        stop = min(start + batch_size, ground_truth.shape[0])
        ids = np.asarray(ground_truth[start:stop], dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= assignments.shape[0]):
            raise ValueError("Invalid base ID in ground truth")
        cells = torch.from_numpy(assignments[ids]).to(device=device, dtype=torch.int64)
        route_block = torch.from_numpy(np.asarray(routes[start:stop])).to(device=device, dtype=torch.int64)
        for index, nprobe in enumerate(nprobes):
            totals[index] += int(_route_membership(route_block, cells, nprobe).sum())
    return totals


def reassign_with_capacity(
    assignments: np.ndarray,
    candidates: np.ndarray,
    support: np.ndarray,
    current_counts: np.ndarray,
    candidate_counts: np.ndarray,
    raw_sizes: np.ndarray,
    *,
    min_support: int = 4,
    capacity_fraction: float = 0.01,
) -> ReassignmentResult:
    assignments = np.asarray(assignments)
    candidates = np.asarray(candidates)
    raw_sizes = np.asarray(raw_sizes, dtype=np.int64)
    if assignments.ndim != 1 or candidates.shape != assignments.shape or support.shape != assignments.shape:
        raise ValueError("Base arrays must have matching one-dimensional shapes")
    if current_counts.shape != candidate_counts.shape or current_counts.ndim != 2 or current_counts.shape[1] != assignments.shape[0]:
        raise ValueError("Coverage count arrays must be [nprobe, ntotal]")
    if raw_sizes.ndim != 1 or raw_sizes.sum() != assignments.shape[0]:
        raise ValueError("raw_sizes must sum to ntotal")
    if min_support <= 0 or not 0 < capacity_fraction <= 1:
        raise ValueError("min_support must be positive and capacity_fraction must be in (0, 1]")
    if not np.array_equal(np.bincount(assignments, minlength=raw_sizes.shape[0]), raw_sizes):
        raise ValueError("raw_sizes do not match assignments")
    delta_units = candidate_counts.astype(np.int64).sum(axis=0) - current_counts.astype(np.int64).sum(axis=0)
    eligible = (support >= min_support) & (candidates != assignments) & (delta_units > 0)
    candidate_ids = np.flatnonzero(eligible)
    order = np.lexsort((candidate_ids, -delta_units[candidate_ids]))
    candidate_ids = candidate_ids[order]
    slack = np.maximum(1, np.ceil(raw_sizes * capacity_fraction).astype(np.int64))
    lower = raw_sizes - slack
    upper = raw_sizes + slack
    new_assignments = assignments.copy()
    new_sizes = raw_sizes.copy()
    moved_base_ids = np.empty(candidate_ids.shape[0], dtype=np.int32)
    moved_count = 0
    executed_gain_units = 0
    for base in candidate_ids:
        source = int(new_assignments[base])
        target = int(candidates[base])
        if new_sizes[source] <= lower[source] or new_sizes[target] >= upper[target]:
            continue
        new_assignments[base] = target
        new_sizes[source] -= 1
        new_sizes[target] += 1
        moved_base_ids[moved_count] = base
        moved_count += 1
        executed_gain_units += int(delta_units[base])
    if np.any(new_sizes < lower) or np.any(new_sizes > upper):
        raise RuntimeError("Capacity constraints violated")
    return ReassignmentResult(
        assignments=new_assignments,
        sizes=new_sizes,
        moved_base_ids=moved_base_ids[:moved_count],
        candidate_count=int(candidate_ids.size),
        predicted_candidate_gain_units=int(delta_units[candidate_ids].sum()),
        executed_gain_units=executed_gain_units,
    )


def validate_inverted_lists(lists: np.ndarray, sizes: np.ndarray, ntotal: int) -> None:
    lists = np.asarray(lists)
    sizes = np.asarray(sizes)
    if lists.ndim != 2 or sizes.shape != (lists.shape[0],) or ntotal <= 0:
        raise ValueError("Invalid inverted-list arrays")
    if np.any(sizes < 0) or np.any(sizes > lists.shape[1]) or int(sizes.sum()) != ntotal:
        raise ValueError("Invalid inverted-list sizes")
    seen = np.zeros(ntotal, dtype=np.bool_)
    for cell, size in enumerate(sizes):
        ids = lists[cell, :int(size)]
        if np.any(ids < 0) or np.any(ids >= ntotal):
            raise ValueError("Invalid base ID in inverted lists")
        if np.any(seen[ids]):
            raise ValueError("Duplicate base ID in inverted lists")
        seen[ids] = True
    if not np.all(seen):
        raise ValueError("Missing base ID in inverted lists")


def build_inverted_lists_with_copies(
    assignments: np.ndarray,
    copy_targets: np.ndarray,
    nlist: int,
) -> tuple[np.ndarray, np.ndarray]:
    assignments = np.asarray(assignments, dtype=np.int32)
    copy_targets = np.asarray(copy_targets, dtype=np.int32)
    if assignments.ndim != 1 or copy_targets.shape != assignments.shape:
        raise ValueError("Base assignments and copy targets must be one-dimensional and aligned")
    if np.any(assignments < 0) or np.any(assignments >= nlist):
        raise ValueError("Invalid base assignments")
    copied = copy_targets >= 0
    if np.any(copy_targets[copied] >= nlist) or np.any(copy_targets[copied] == assignments[copied]):
        raise ValueError("Invalid copy target")
    sizes = (
        np.bincount(assignments, minlength=nlist)
        + np.bincount(copy_targets[copied], minlength=nlist)
    ).astype(np.int32)
    lists = np.full((nlist, int(sizes.max())), -1, dtype=np.int32)
    positions = np.zeros(nlist, dtype=np.int32)
    for base, home in enumerate(assignments):
        lists[home, positions[home]] = base
        positions[home] += 1
        target = int(copy_targets[base])
        if target >= 0:
            lists[target, positions[target]] = base
            positions[target] += 1
    return lists, sizes


def validate_inverted_lists_with_copies(
    lists: np.ndarray,
    sizes: np.ndarray,
    assignments: np.ndarray,
    copy_targets: np.ndarray,
) -> None:
    ntotal = assignments.shape[0]
    if copy_targets.shape != assignments.shape or int(sizes.sum()) != ntotal + int((copy_targets >= 0).sum()):
        raise ValueError("Invalid duplicated index metadata")
    seen_counts = np.zeros(ntotal, dtype=np.uint8)
    for cell, size in enumerate(sizes):
        ids = lists[cell, :int(size)]
        if np.any(ids < 0) or np.any(ids >= ntotal) or np.unique(ids).size != ids.size:
            raise ValueError("Invalid or duplicate base ID within one cell")
        np.add.at(seen_counts, ids, 1)
    expected = np.ones(ntotal, dtype=np.uint8) + (copy_targets >= 0).astype(np.uint8)
    if not np.array_equal(seen_counts, expected):
        raise ValueError("Base and copy cardinalities differ from metadata")


def coverage_totals_with_copies(
    ground_truth,
    routes,
    assignments: np.ndarray,
    copy_targets: np.ndarray,
    *,
    nprobes: tuple[int, ...] = (32, 64),
    batch_size: int = 10000,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    if copy_targets.shape != assignments.shape:
        raise ValueError("Copy targets must align with assignments")
    totals = np.zeros(len(nprobes), dtype=np.int64)
    for start in range(0, ground_truth.shape[0], batch_size):
        stop = min(start + batch_size, ground_truth.shape[0])
        ids = np.asarray(ground_truth[start:stop], dtype=np.int64)
        route_block = torch.from_numpy(np.asarray(routes[start:stop])).to(device=device, dtype=torch.int64)
        homes = torch.from_numpy(assignments[ids]).to(device=device, dtype=torch.int64)
        copies = torch.from_numpy(copy_targets[ids]).to(device=device, dtype=torch.int64)
        has_copy = copies >= 0
        for index, nprobe in enumerate(nprobes):
            covered = _route_membership(route_block, homes, nprobe)
            copied_covered = _route_membership(route_block, copies.clamp_min(0), nprobe) & has_copy
            totals[index] += int((covered | copied_covered).sum())
    return totals


def second_nearest_cells_for_ids(
    vectors,
    base_ids: np.ndarray,
    centroids: torch.Tensor,
    assignments: np.ndarray,
    device: str | torch.device,
    *,
    metric: str,
    batch_size: int = 4096,
) -> np.ndarray:
    base_ids = np.asarray(base_ids, dtype=np.int64)
    output = np.empty(base_ids.shape[0], dtype=np.int32)
    with torch.inference_mode():
        for start in range(0, base_ids.size, batch_size):
            stop = min(start + batch_size, base_ids.size)
            ids = base_ids[start:stop]
            block = torch.from_numpy(np.asarray(vectors[ids])).to(device)
            nearest = routing_scores(block, centroids, metric=metric).topk(2, dim=1).indices
            homes = torch.from_numpy(assignments[ids]).to(device)
            output[start:stop] = torch.where(
                nearest[:, 0] == homes, nearest[:, 1], nearest[:, 0]
            ).cpu().numpy()
    return output
