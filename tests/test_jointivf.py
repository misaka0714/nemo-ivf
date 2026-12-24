from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from ood_anns.ivf_joint import (
    assign_nearest,
    build_inverted_lists,
    cell_balance_loss,
    multi_probe_coverage_loss,
    scan_budget_loss,
    ste_probe_mask,
)
from scripts.train_jointivf import build_sequential_schedule


def test_inverted_lists_preserve_cell_members() -> None:
    assignments = np.array([1, 0, 1, 2, 0, 1], dtype=np.int32)
    lists, sizes = build_inverted_lists(assignments, 3)
    np.testing.assert_array_equal(sizes, [2, 3, 1])
    np.testing.assert_array_equal(lists[0, :2], [1, 4])
    np.testing.assert_array_equal(lists[1, :3], [0, 2, 5])
    assert lists[2, 0] == 3
    assert np.all(lists[2, 1:] == -1)


def test_ste_probe_mask_has_hard_forward_and_soft_backward() -> None:
    query = torch.tensor([[0.0, 0.0]], requires_grad=True)
    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]], requires_grad=True)
    mask, selected = ste_probe_mask(query, centroids, nprobe=2, temperature=1.0)
    assert selected.shape == (1, 2)
    assert mask.sum().item() == 2.0
    mask.sum().backward()
    assert centroids.grad is not None
    assert torch.isfinite(centroids.grad).all()


def test_coverage_is_higher_for_targets_in_probed_cell() -> None:
    centroids = torch.tensor([[0.0], [10.0]])
    targets = torch.tensor([[[0.0], [10.0]]])
    mask_first = torch.tensor([[1.0, 0.0]])
    loss = multi_probe_coverage_loss(targets, centroids, mask_first)
    assert torch.isfinite(loss)


def test_balance_budget_and_nearest_assignment() -> None:
    vectors = torch.tensor([[0.0], [0.1], [10.0], [10.1]])
    centroids = torch.tensor([[0.0], [10.0]])
    balance = cell_balance_loss(vectors, centroids)
    assert torch.isfinite(balance)
    budget = scan_budget_loss(
        torch.tensor([[1.0, 0.0]]), torch.tensor([100, 100]), target_budget=50
    )
    assert budget > 0
    assigned = assign_nearest(vectors.numpy(), centroids, torch.device("cpu"), batch_size=2)
    np.testing.assert_array_equal(assigned, [0, 0, 1, 1])


def test_export_routing_centroids_preserve_lists(tmp_path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    index = tmp_path / "index.npz"
    lists = np.array([[0, 2, -1], [1, 3, 4]], dtype=np.int32)
    sizes = np.array([2, 3], dtype=np.int32)
    np.savez(
        index,
        centroids=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        lists=lists,
        sizes=sizes,
    )
    routing = tmp_path / "routing.npy"
    expected_centroids = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    np.save(routing, expected_centroids)
    output = tmp_path / "index.bin"
    subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts/export_jointivf_binary.py"),
            "--index", str(index),
            "--routing-centroids", str(routing),
            "--output", str(output),
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = output.read_bytes()
    header_size = struct.calcsize("<IIIQ")
    nlist, dimensions, max_list, ntotal = struct.unpack_from("<IIIQ", payload)
    assert (nlist, dimensions, max_list, ntotal) == (2, 2, 3, 5)
    exported_centroids = np.frombuffer(
        payload, dtype="<f4", count=nlist * dimensions, offset=header_size
    ).reshape(nlist, dimensions)
    sizes_offset = header_size + exported_centroids.nbytes
    exported_sizes = np.frombuffer(payload, dtype="<i4", count=nlist, offset=sizes_offset)
    lists_offset = sizes_offset + exported_sizes.nbytes
    exported_lists = np.frombuffer(
        payload, dtype="<i4", count=nlist * max_list, offset=lists_offset
    ).reshape(nlist, max_list)
    np.testing.assert_array_equal(exported_centroids, expected_centroids)
    np.testing.assert_array_equal(exported_sizes, sizes)
    np.testing.assert_array_equal(exported_lists, lists)


def test_sequential_schedule_preserves_epoch_materialization_boundaries() -> None:
    for epochs in [1, 2, 4]:
        schedule = build_sequential_schedule(
            query_count=1_000_000,
            batch_size=64,
            rounds=4,
            steps_per_round=3907,
            epochs=epochs,
        )
        assert len(schedule) == 4 * epochs
        assert sum(steps for _, _, steps in schedule) == 15_625 * epochs
        for epoch in range(1, epochs + 1):
            epoch_schedule = schedule[(epoch - 1) * 4:epoch * 4]
            assert [steps for _, _, steps in epoch_schedule] == [3907, 3907, 3907, 3904]
            assert [item[0] for item in epoch_schedule] == [epoch] * 4
            assert [item[1] for item in epoch_schedule] == [1, 2, 3, 4]
