"""Weakly supervised query-entry routing over a fixed candidate pool."""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

ENTRY_HEADER = struct.Struct("<II")
FEATURE_NAMES = (
    "inner_product",
    "l2_distance",
    "normalized_log1p_hot_count",
    "baseline_indicator",
)


class SharedPairMLP(nn.Module):
    """A candidate-independent scorer shared by every query/candidate pair."""

    def __init__(self, hidden_dims: Sequence[int] = (32, 16)) -> None:
        super().__init__()
        dimensions = (len(FEATURE_NAMES), *hidden_dims, 1)
        layers: list[nn.Module] = []
        for index, (input_dim, output_dim) in enumerate(
            zip(dimensions[:-1], dimensions[1:])
        ):
            layers.append(nn.Linear(input_dim, output_dim))
            if index + 1 < len(dimensions) - 1:
                layers.append(nn.GELU())
        self.network = nn.Sequential(*layers)

    def forward(self, pair_features: torch.Tensor) -> torch.Tensor:
        if pair_features.ndim != 3 or pair_features.shape[-1] != len(FEATURE_NAMES):
            raise ValueError("pair_features must have shape [batch, candidates, 4]")
        return self.network(pair_features).squeeze(-1)


def normalize_log_hot_counts(hot_counts: torch.Tensor) -> torch.Tensor:
    """Scale log1p counts by their pool maximum; zero-count pools stay zero."""
    if hot_counts.ndim != 1 or torch.any(hot_counts < 0):
        raise ValueError("hot_counts must be a non-negative one-dimensional tensor")
    values = torch.log1p(hot_counts.to(dtype=torch.float32))
    if values.numel() == 0:
        return values
    maximum = values.max()
    return values / maximum if maximum > 0 else values


def build_pair_features(
    queries: torch.Tensor,
    candidate_vectors: torch.Tensor,
    normalized_log_hot_counts: torch.Tensor,
    baseline_indicator: torch.Tensor,
) -> torch.Tensor:
    """Build [IP, L2, hotness, baseline] without using candidate IDs."""
    if queries.ndim != 2 or candidate_vectors.ndim != 2:
        raise ValueError("queries and candidate_vectors must be two-dimensional")
    if queries.shape[1] != candidate_vectors.shape[1]:
        raise ValueError("query and candidate dimensions differ")
    candidates = candidate_vectors.shape[0]
    if normalized_log_hot_counts.shape != (candidates,):
        raise ValueError("normalized hot-count feature is not candidate aligned")
    if baseline_indicator.shape != (candidates,):
        raise ValueError("baseline indicator is not candidate aligned")

    inner_product = queries @ candidate_vectors.transpose(0, 1)
    squared_l2 = (
        queries.square().sum(dim=1, keepdim=True)
        + candidate_vectors.square().sum(dim=1).unsqueeze(0)
        - 2.0 * inner_product
    ).clamp_min(0.0)
    shape = inner_product.shape
    return torch.stack(
        (
            inner_product,
            squared_l2,
            normalized_log_hot_counts.expand(shape),
            baseline_indicator.expand(shape),
        ),
        dim=-1,
    )


def multi_positive_listwise_loss(
    scores: torch.Tensor, positive_mask: torch.Tensor
) -> tuple[torch.Tensor | None, int]:
    """Uniform-positive softmax CE over valid queries; empty rows get no loss."""
    if scores.ndim != 2 or scores.shape != positive_mask.shape:
        raise ValueError("scores and positive_mask must have identical [batch, candidates] shapes")
    valid = positive_mask.any(dim=1)
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return None, 0
    valid_scores = scores[valid]
    valid_positives = positive_mask[valid].to(dtype=scores.dtype)
    positive_total = valid_positives.sum(dim=1)
    per_query = torch.logsumexp(valid_scores, dim=1) - (
        (valid_scores * valid_positives).sum(dim=1) / positive_total
    )
    return per_query.mean(), valid_count


def select_topk_indices(scores: torch.Tensor, k: int = 16) -> torch.Tensor:
    """Select exactly k distinct candidate positions in descending score order."""
    if scores.ndim != 2 or not 0 < k <= scores.shape[1]:
        raise ValueError("scores must be [batch, candidates] and k must be valid")
    return torch.topk(scores, k=k, dim=1, largest=True, sorted=True).indices


def merge_reserved_indices(
    ranked_indices: np.ndarray,
    reserved_indices: np.ndarray,
    *,
    primary_count: int = 12,
    output_count: int = 16,
) -> np.ndarray:
    """Take a method's top-12, add common reserved entries, then refill by rank."""
    ranked = np.asarray(ranked_indices, dtype=np.int64)
    reserved = np.asarray(reserved_indices, dtype=np.int64).reshape(-1)
    if ranked.ndim != 2 or ranked.shape[1] < output_count:
        raise ValueError("ranked_indices must contain at least output_count columns")
    if primary_count < 0 or primary_count > output_count:
        raise ValueError("primary_count must be between zero and output_count")
    if np.unique(reserved).size != reserved.size:
        raise ValueError("reserved_indices must be unique")

    output = np.empty((ranked.shape[0], output_count), dtype=np.int32)
    for row_number, row in enumerate(ranked):
        selected: list[int] = []
        seen: set[int] = set()
        for index in (*row[:primary_count].tolist(), *reserved.tolist()):
            if index not in seen:
                selected.append(index)
                seen.add(index)
        for index in row[primary_count:].tolist():
            if len(selected) == output_count:
                break
            if index not in seen:
                selected.append(index)
                seen.add(index)
        if len(selected) != output_count:
            raise ValueError("Unable to fill unique reserved entries")
        output[row_number] = selected
    return output


def candidate_position_lookup(candidate_ids: np.ndarray, num_base: int) -> np.ndarray:
    candidates = np.asarray(candidate_ids, dtype=np.int32).reshape(-1)
    if (
        candidates.size == 0
        or np.any(candidates < 0)
        or np.any(candidates >= num_base)
        or np.unique(candidates).size != candidates.size
    ):
        raise ValueError("candidate_ids must be non-empty, unique and within the base")
    lookup = np.full(num_base, -1, dtype=np.int32)
    lookup[candidates] = np.arange(candidates.size, dtype=np.int32)
    return lookup


def build_positive_mask(
    ground_truth: np.ndarray,
    candidate_ids: np.ndarray,
    *,
    num_base: int,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Label exactly the candidates present in each query's supplied exact GT."""
    if ground_truth.ndim != 2 or ground_truth.shape[1] == 0:
        raise ValueError("ground_truth must be a non-empty [queries, k] matrix")
    lookup = candidate_position_lookup(candidate_ids, num_base)
    positive = np.zeros((ground_truth.shape[0], candidate_ids.size), dtype=np.bool_)
    for start in range(0, ground_truth.shape[0], chunk_size):
        stop = min(start + chunk_size, ground_truth.shape[0])
        gt_block = np.asarray(ground_truth[start:stop], dtype=np.int64)
        if np.any(gt_block < 0) or np.any(gt_block >= num_base):
            raise ValueError("ground-truth ID is outside the base")
        positions = lookup[gt_block]
        rows, gt_columns = np.nonzero(positions >= 0)
        positive[start + rows, positions[rows, gt_columns]] = True
    return positive


def weak_entry_metrics(
    entries: np.ndarray,
    positive_mask: np.ndarray,
    candidate_ids: np.ndarray,
    *,
    num_base: int,
) -> dict[str, float | int]:
    """Compute candidate-pool-only metrics, never full ANN search recall."""
    selected = np.asarray(entries, dtype=np.int64)
    if selected.ndim != 2 or selected.shape[0] != positive_mask.shape[0]:
        raise ValueError("entries must be [queries, M] and aligned with positive_mask")
    lookup = candidate_position_lookup(candidate_ids, num_base)
    if np.any(selected < 0) or np.any(selected >= num_base):
        raise ValueError("entry ID is outside the base")
    positions = lookup[selected]
    if np.any(positions < 0):
        raise ValueError("all entries must come from the fixed candidate pool")
    selected_positive = np.take_along_axis(positive_mask, positions, axis=1)
    positive_counts = selected_positive.sum(axis=1)
    pool_positive = positive_mask.any(axis=1)
    width = selected.shape[1]
    return {
        "target_region_hit@" + str(width): float(np.mean(positive_counts > 0)),
        "mean_positive_count@" + str(width): float(positive_counts.mean()),
        "pool_candidate_coverage": float(pool_positive.mean()),
        "queries_without_pool_positive": int(np.count_nonzero(~pool_positive)),
        "num_queries": int(selected.shape[0]),
    }


def open_int32_matrix(path: str | Path) -> np.memmap:
    """Open a CORAL-style uint32-shape header followed by little-endian int32."""
    source = Path(path)
    with source.open("rb") as handle:
        header = handle.read(ENTRY_HEADER.size)
    if len(header) != ENTRY_HEADER.size:
        raise ValueError(f"Incomplete int32 matrix header: {source}")
    rows, columns = ENTRY_HEADER.unpack(header)
    expected = ENTRY_HEADER.size + rows * columns * 4
    if source.stat().st_size != expected:
        raise ValueError(f"Invalid int32 matrix size: {source}")
    return np.memmap(
        source,
        dtype="<i4",
        mode="r",
        offset=ENTRY_HEADER.size,
        shape=(rows, columns),
    )


def write_entry_file(path: str | Path, entries: np.ndarray) -> None:
    """Atomically write unique int32 entries with a little-endian uint32 header."""
    values = np.asarray(entries)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("entries must be a non-empty two-dimensional matrix")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("entries must contain integer IDs")
    values = values.astype("<i4", copy=False)
    if np.any(values < 0):
        raise ValueError("entry IDs must be non-negative")
    if np.any(np.diff(np.sort(values, axis=1), axis=1) == 0):
        raise ValueError("entry IDs must be unique within each query")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(ENTRY_HEADER.pack(*values.shape))
        handle.write(values.tobytes())
    os.replace(temporary, target)
