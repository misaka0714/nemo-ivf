from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ood_anns.query_reassignment import _route_membership


@dataclass(frozen=True)
class ComboSpec:
    first: np.ndarray
    second: np.ndarray
    k: np.ndarray
    index_by_mask: np.ndarray


def make_combo_spec(width: int) -> ComboSpec:
    first, second = [], []
    for cell in range(width):
        first.append(cell)
        second.append(-1)
    for left in range(width):
        for right in range(left + 1, width):
            first.append(left)
            second.append(right)
    first = np.asarray(first, dtype=np.int64)
    second = np.asarray(second, dtype=np.int64)
    k = np.where(second >= 0, 2, 1).astype(np.int64)
    index_by_mask = np.full(1 << width, -1, dtype=np.int64)
    for index, (left, right) in enumerate(zip(first, second)):
        mask = 1 << left
        if right >= 0:
            mask |= 1 << right
        index_by_mask[mask] = index
    return ComboSpec(first, second, k, index_by_mask)


DEFAULT_COMBO_SPEC = make_combo_spec(6)
COMBO_FIRST = DEFAULT_COMBO_SPEC.first
COMBO_SECOND = DEFAULT_COMBO_SPEC.second
COMBO_K = DEFAULT_COMBO_SPEC.k
COMBO_MAP = DEFAULT_COMBO_SPEC.index_by_mask


def combo_cells(
    candidates: np.ndarray,
    spec: ComboSpec = DEFAULT_COMBO_SPEC,
) -> tuple[np.ndarray, np.ndarray]:
    first = candidates[:, spec.first]
    second = candidates[:, spec.second]
    has_second = spec.second >= 0
    first_cell = np.minimum(first, np.where(has_second, second, first))
    second_cell = np.where(has_second, np.maximum(first, second), -1)
    return first_cell, second_cell


def combo_cost(
    candidates: np.ndarray,
    visits: np.ndarray,
    spec: ComboSpec = DEFAULT_COMBO_SPEC,
) -> np.ndarray:
    first = candidates[:, spec.first]
    second = candidates[:, spec.second]
    return visits[first] + np.where(spec.second >= 0, visits[second], 0)


def select_rows(
    feasible: np.ndarray,
    dg32: np.ndarray,
    dg64: np.ndarray,
    dd32: np.ndarray,
    dd64: np.ndarray,
    dk: np.ndarray,
    first_cell: np.ndarray,
    second_cell: np.ndarray,
) -> np.ndarray:
    first_cell = np.asarray(first_cell, dtype=np.int64)
    second_cell = np.asarray(second_cell, dtype=np.int64)
    big = 1 << 50
    total_g = dg32 + dg64
    total_d = dd32 + dd64
    best_g = np.where(feasible, total_g, -big).max(axis=1)
    mask = feasible & (total_g == best_g[:, None])
    best_d = np.where(mask, total_d, big).min(axis=1)
    mask &= total_d == best_d[:, None]
    best_k = np.where(mask, dk, big).min(axis=1)
    mask &= dk == best_k[:, None]
    best_first = np.where(mask, first_cell, big).min(axis=1)
    mask &= first_cell == best_first[:, None]
    best_second = np.where(mask, second_cell, big).min(axis=1)
    mask &= second_cell == best_second[:, None]
    selected = mask.argmax(axis=1)
    selected[~mask.any(axis=1)] = -1
    return selected


class ComboEvaluator:
    def __init__(
        self,
        candidates: np.ndarray,
        inverted_base,
        inverted_query,
        offsets: np.ndarray,
        support: np.ndarray,
        routes,
        visit32: np.ndarray,
        visit64: np.ndarray,
        device: torch.device,
        relation_batch: int = 1000000,
        combo_spec: ComboSpec = DEFAULT_COMBO_SPEC,
    ) -> None:
        self.candidates = candidates
        self.inverted_base = inverted_base
        self.inverted_query = inverted_query
        self.offsets = offsets
        self.support = support
        self.routes = routes
        self.visit32 = visit32
        self.visit64 = visit64
        self.device = device
        self.relation_batch = relation_batch
        self.spec = combo_spec
        self.combo_first = torch.from_numpy(combo_spec.first).to(device)
        self.combo_second = torch.from_numpy(combo_spec.second).to(device)
        self.combo_second_valid = self.combo_second >= 0
        self.mask_calculations = 0
        self.combo_calculations = 0

    def evaluate(
        self,
        vector_ids: np.ndarray,
        current_home: np.ndarray,
        current_copy: np.ndarray,
    ) -> dict[str, np.ndarray]:
        vector_ids = np.asarray(vector_ids, dtype=np.int64)
        counts = self.support[vector_ids].astype(np.int64)
        total_relations = int(counts.sum())
        positions = np.empty(total_relations, dtype=np.int64)
        local_base = np.empty(total_relations, dtype=np.int32)
        cursor = 0
        for local, base in enumerate(vector_ids):
            count = int(self.support[base])
            positions[cursor:cursor + count] = np.arange(
                self.offsets[base], self.offsets[base] + count, dtype=np.int64)
            local_base[cursor:cursor + count] = local
            cursor += count
        counts32 = torch.zeros(
            (vector_ids.size, self.spec.first.size), dtype=torch.float32, device=self.device)
        counts64 = torch.zeros_like(counts32)
        for start in range(0, total_relations, self.relation_batch):
            stop = min(start + self.relation_batch, total_relations)
            relation_positions = positions[start:stop]
            bases = np.asarray(self.inverted_base[relation_positions], dtype=np.int64)
            local = local_base[start:stop]
            expected = vector_ids[local]
            if not np.array_equal(bases, expected):
                raise RuntimeError("Inverted GT relation and base ID are not aligned")
            queries = np.asarray(self.inverted_query[relation_positions], dtype=np.int64)
            routes = torch.from_numpy(np.asarray(self.routes[queries])).to(
                device=self.device, dtype=torch.int64)
            candidates = torch.from_numpy(self.candidates[expected]).to(
                device=self.device, dtype=torch.int64)
            local_device = torch.from_numpy(local).to(self.device)
            masks = []
            for nprobe in (32, 64):
                mask = _route_membership(routes, candidates, nprobe)
                first = mask[:, self.combo_first]
                second = mask[:, self.combo_second.clamp_min(0)] & self.combo_second_valid
                cover = (first | second).to(torch.float32)
                target = counts32 if nprobe == 32 else counts64
                target.index_add_(0, local_device, cover)
                self.mask_calculations += int(np.prod(mask.shape))
                self.combo_calculations += int(np.prod(cover.shape))
                masks.append(mask)
        g32 = counts32.cpu().numpy().astype(np.int64)
        g64 = counts64.cpu().numpy().astype(np.int64)
        candidates_np = self.candidates[vector_ids]
        current_home_values = current_home[vector_ids]
        current_copy_values = current_copy[vector_ids]
        first_index = (candidates_np == current_home_values[:, None]).argmax(axis=1)
        if not np.all(candidates_np[np.arange(vector_ids.size), first_index] == current_home_values):
            raise RuntimeError("Current home is missing from candidates")
        current_mask = 1 << first_index
        has_copy = current_copy_values >= 0
        if np.any(has_copy):
            second_index = (candidates_np == current_copy_values[:, None]).argmax(axis=1)
            copy_rows = np.flatnonzero(has_copy)
            if not np.all(candidates_np[copy_rows, second_index[has_copy]] == current_copy_values[has_copy]):
                raise RuntimeError("Current copy is missing from candidates")
            current_mask[has_copy] |= 1 << second_index[has_copy]
        current_combo = self.spec.index_by_mask[current_mask]
        if np.any(current_combo < 0):
            raise RuntimeError("Current membership is not an enumerated combination")
        rows = np.arange(vector_ids.size)
        current_g32 = g32[rows, current_combo]
        current_g64 = g64[rows, current_combo]
        cost32 = combo_cost(candidates_np, self.visit32, self.spec)
        cost64 = combo_cost(candidates_np, self.visit64, self.spec)
        current_d32 = self.visit32[current_home_values] + np.where(
            has_copy, self.visit32[current_copy_values], 0)
        current_d64 = self.visit64[current_home_values] + np.where(
            has_copy, self.visit64[current_copy_values], 0)
        current_k = 1 + has_copy.astype(np.int64)
        first_cell, second_cell = combo_cells(candidates_np, self.spec)
        valid_combo = candidates_np[:, self.spec.first] >= 0
        valid_combo &= (self.spec.second < 0) | (candidates_np[:, self.spec.second] >= 0)
        return {
            "dg32": g32 - current_g32[:, None],
            "dg64": g64 - current_g64[:, None],
            "dd32": cost32 - current_d32[:, None],
            "dd64": cost64 - current_d64[:, None],
            "dk": self.spec.k[None, :] - current_k[:, None],
            "first_cell": first_cell,
            "second_cell": second_cell,
            "valid_combo": valid_combo,
            "current_g32": current_g32,
            "current_g64": current_g64,
            "current_d32": current_d32,
            "current_d64": current_d64,
            "current_k": current_k,
        }


def apply_selected(
    vector_ids: np.ndarray,
    selected: np.ndarray,
    deltas: dict[str, np.ndarray],
    current_home: np.ndarray,
    current_copy: np.ndarray,
) -> tuple[int, int, int, int, int]:
    accepted = selected >= 0
    if not np.any(accepted):
        return 0, 0, 0, 0, 0
    rows = np.flatnonzero(accepted)
    choices = selected[accepted]
    bases = vector_ids[accepted]
    first = deltas["first_cell"][rows, choices]
    second = deltas["second_cell"][rows, choices]
    current_home[bases] = first
    current_copy[bases] = second
    return (
        int(deltas["dg32"][rows, choices].sum()),
        int(deltas["dg64"][rows, choices].sum()),
        int(deltas["dd32"][rows, choices].sum()),
        int(deltas["dd64"][rows, choices].sum()),
        int(deltas["dk"][rows, choices].sum()),
    )


def build_lists_from_positions(
    new_home: np.ndarray,
    new_copy: np.ndarray,
    nlist: int,
) -> tuple[np.ndarray, np.ndarray]:
    if new_home.shape != new_copy.shape:
        raise ValueError("new_home and new_copy must align")
    if np.any(new_home < 0) or np.any(new_home >= nlist):
        raise ValueError("Invalid new home")
    copied = new_copy >= 0
    if np.any(new_copy[copied] >= nlist) or np.any(new_copy[copied] == new_home[copied]):
        raise ValueError("Invalid new copy")
    sizes = (
        np.bincount(new_home, minlength=nlist)
        + np.bincount(new_copy[copied], minlength=nlist)
    ).astype(np.int32)
    lists = np.full((nlist, int(sizes.max())), -1, dtype=np.int32)
    positions = np.zeros(nlist, dtype=np.int32)
    for base, home in enumerate(new_home):
        lists[home, positions[home]] = base
        positions[home] += 1
        copy = int(new_copy[base])
        if copy >= 0:
            lists[copy, positions[copy]] = base
            positions[copy] += 1
    return lists, sizes


def validate_lists_from_positions(
    lists: np.ndarray,
    sizes: np.ndarray,
    new_home: np.ndarray,
    new_copy: np.ndarray,
) -> None:
    seen = np.zeros(new_home.shape[0], dtype=np.uint8)
    for cell, size in enumerate(sizes):
        ids = lists[cell, :int(size)]
        if np.any(ids < 0) or np.any(ids >= new_home.shape[0]):
            raise RuntimeError("Invalid base ID in new lists")
        if np.unique(ids).size != ids.size:
            raise RuntimeError("Duplicate base ID within one cell")
        np.add.at(seen, ids, 1)
    expected = np.ones(new_home.shape[0], dtype=np.uint8) + (new_copy >= 0)
    if not np.array_equal(seen, expected):
        raise RuntimeError("Materialized membership does not match new positions")


def list_distribution(sizes: np.ndarray) -> dict:
    values = sizes.astype(np.float64)
    top_count = max(1, int(np.ceil(values.size * 0.01)))
    top = np.partition(values, -top_count)[-top_count:]
    return {
        "min": float(values.min()), "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()), "std": float(values.std()),
        "max_over_mean": float(values.max() / values.mean()),
        "top_1_percent_posting_share": float(top.sum() / values.sum()),
    }
