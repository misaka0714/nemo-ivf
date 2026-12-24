from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ood_anns.entry_router import (  # noqa: E402
    build_pair_features,
    build_positive_mask,
    merge_reserved_indices,
    multi_positive_listwise_loss,
    normalize_log_hot_counts,
    open_int32_matrix,
    select_topk_indices,
    weak_entry_metrics,
    write_entry_file,
)


def test_pair_features_have_expected_values_and_normalization() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    candidates = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    hot = normalize_log_hot_counts(torch.tensor([3, 0]))
    baseline = torch.tensor([0.0, 1.0])
    features = build_pair_features(queries, candidates, hot, baseline)
    np.testing.assert_allclose(hot.numpy(), [1.0, 0.0])
    np.testing.assert_allclose(
        features.numpy(),
        np.array([[[1.0, 0.0, 1.0, 0.0], [0.0, 5.0, 0.0, 1.0]]]),
        rtol=0,
        atol=1e-6,
    )


def test_no_positive_queries_are_skipped_by_listwise_loss() -> None:
    scores = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    positives = torch.tensor([[True, False], [False, False]])
    loss, valid_count = multi_positive_listwise_loss(scores, positives)
    assert valid_count == 1
    assert loss is not None
    expected = torch.logsumexp(scores[0], dim=0) - scores[0, 0]
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert scores.grad is not None
    np.testing.assert_array_equal(scores.grad[1].numpy(), [0.0, 0.0])

    empty_loss, empty_count = multi_positive_listwise_loss(
        scores.detach(), torch.zeros_like(positives)
    )
    assert empty_loss is None
    assert empty_count == 0


def test_top16_and_reserved_entries_are_unique_and_refilled() -> None:
    scores = torch.arange(20, dtype=torch.float32).unsqueeze(0)
    ranked = select_topk_indices(scores, k=16).numpy()
    np.testing.assert_array_equal(ranked[0], np.arange(19, 3, -1))
    assert np.unique(ranked[0]).size == 16

    reserved = np.array([0, 1, 18, 19], dtype=np.int32)
    merged = merge_reserved_indices(
        ranked, reserved, primary_count=12, output_count=16
    )
    np.testing.assert_array_equal(merged[0, :12], np.arange(19, 7, -1))
    assert set(reserved.tolist()).issubset(set(merged[0].tolist()))
    assert np.unique(merged[0]).size == 16
    np.testing.assert_array_equal(merged[0, -2:], [7, 6])


def test_entry_file_has_uint32_header_and_int32_payload(tmp_path: Path) -> None:
    path = tmp_path / "entries.bin"
    entries = np.array([[4, 2, 9], [7, 1, 8]], dtype=np.int32)
    write_entry_file(path, entries)
    payload = path.read_bytes()
    assert struct.unpack("<II", payload[:8]) == (2, 3)
    np.testing.assert_array_equal(
        np.frombuffer(payload[8:], dtype="<i4").reshape(2, 3), entries
    )
    np.testing.assert_array_equal(open_int32_matrix(path), entries)

    with pytest.raises(ValueError, match="unique"):
        write_entry_file(tmp_path / "duplicate.bin", np.array([[1, 1]], dtype=np.int32))


def test_positive_mask_and_weak_metrics_use_only_pool_candidates() -> None:
    candidate_ids = np.array([2, 4, 8], dtype=np.int32)
    ground_truth = np.array([[2, 3], [1, 5]], dtype=np.int32)
    positive = build_positive_mask(ground_truth, candidate_ids, num_base=10)
    np.testing.assert_array_equal(positive, [[True, False, False], [False, False, False]])
    metrics = weak_entry_metrics(
        np.array([[2, 4], [4, 8]], dtype=np.int32),
        positive,
        candidate_ids,
        num_base=10,
    )
    assert metrics["target_region_hit@2"] == 0.5
    assert metrics["mean_positive_count@2"] == 0.5
    assert metrics["pool_candidate_coverage"] == 0.5
    assert metrics["queries_without_pool_positive"] == 1
