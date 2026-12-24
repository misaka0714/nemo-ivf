from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ood_anns.fbin import FBIN_HEADER  # noqa: E402
from ood_anns.ground_truth import compute_ground_truth_file, iter_exact_topk  # noqa: E402


def write_fbin(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as handle:
        handle.write(FBIN_HEADER.pack(*values.shape))
        handle.write(values.astype(np.float32).tobytes())


def test_iter_exact_topk_matches_numpy_l2_and_ip() -> None:
    base = np.array([[0, 0], [1, 0], [0, 2], [3, 3]], dtype=np.float32)
    query = np.array([[0.9, 0], [2, 2]], dtype=np.float32)
    for metric in ("l2", "ip"):
        batches = list(iter_exact_topk(
            base, query, k=2, metric=metric, batch_size=1, device="cpu"
        ))
        ids = np.concatenate([batch[1] for batch in batches])
        scores = np.concatenate([batch[2] for batch in batches])
        raw = query @ base.T
        expected_scores = (
            np.sum(query * query, axis=1, keepdims=True)
            + np.sum(base * base, axis=1)[None, :]
            - 2 * raw
            if metric == "l2"
            else raw
        )
        expected_ids = np.argsort(
            expected_scores, axis=1, kind="stable"
        )[:, :2]
        if metric == "ip":
            expected_ids = np.argsort(-expected_scores, axis=1, kind="stable")[:, :2]
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_allclose(
            np.take_along_axis(expected_scores, expected_ids, axis=1),
            scores,
            rtol=1e-5,
            atol=1e-6,
        )


def test_ground_truth_file_has_coral_ids_and_distances(tmp_path: Path) -> None:
    base = np.array([[0, 0], [1, 0], [0, 2]], dtype=np.float32)
    query = np.array([[1, 0]], dtype=np.float32)
    write_fbin(tmp_path / "base.fbin", base)
    write_fbin(tmp_path / "query.fbin", query)
    result = compute_ground_truth_file(
        base_path=tmp_path / "base.fbin",
        query_path=tmp_path / "query.fbin",
        output_prefix=tmp_path / "query.gt",
        metric="l2",
        k=2,
        batch_size=1,
        device="cpu",
    )
    with (tmp_path / "query.gt.bin").open("rb") as handle:
        assert FBIN_HEADER.unpack(handle.read(8)) == (1, 2)
        np.testing.assert_array_equal(np.frombuffer(handle.read(), dtype=np.int32), [1, 0])
    with (tmp_path / "query.gt.dist.fbin").open("rb") as handle:
        assert FBIN_HEADER.unpack(handle.read(8)) == (1, 2)
        distances = np.frombuffer(handle.read(), dtype=np.float32)
        np.testing.assert_allclose(distances, [0, 1])
    assert result["status"] == "computed"
