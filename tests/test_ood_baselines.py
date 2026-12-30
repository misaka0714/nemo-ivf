import hashlib

import numpy as np
import pytest

from ood_anns.fbin import open_fbin, write_fbin, write_int32_matrix
from ood_anns.ood_baselines import (
    ensure_official_gt,
    interpolate_curve,
    load_methods,
    matrix_shape,
    read_gt_ids,
    recall_at_k,
    sha256_file,
    sha256_prefix,
)
from scripts.evaluate_ood_baselines import ensure_fusion, parse_cdmg_log, parse_roargraph_csv


def make_inputs(tmp_path, metric):
    rng = np.random.default_rng(42)
    base = rng.normal(size=(100, 4)).astype(np.float32)
    queries = rng.normal(size=(3, 4)).astype(np.float32)
    if metric == "l2":
        distances = np.square(queries[:, None, :] - base[None, :, :]).sum(axis=2)
        expected_distances = distances
        ids = np.argsort(distances, axis=1)[:, :100].astype(np.int32)
    else:
        scores = queries @ base.T
        expected_distances = scores
        ids = np.argsort(-scores, axis=1)[:, :100].astype(np.int32)
    write_fbin(tmp_path / "base.fbin", base)
    write_fbin(tmp_path / "queries.fbin", queries)
    write_int32_matrix(tmp_path / "ids.bin", ids)
    expected_distances = np.take_along_axis(expected_distances, ids, axis=1)
    return base, queries, ids, expected_distances


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_official_gt_roundtrip_and_reuse(tmp_path, metric):
    _, _, ids, expected_distances = make_inputs(tmp_path, metric)
    output = tmp_path / "official.ibin"
    result = ensure_official_gt(
        base_path=tmp_path / "base.fbin", query_path=tmp_path / "queries.fbin",
        ids_path=tmp_path / "ids.bin", output=output, metric=metric, batch=2,
    )
    assert result["rows"] == 3 and result["reused"] is False
    assert matrix_shape(output) == (3, 100)
    np.testing.assert_array_equal(read_gt_ids(output, with_distances=True), ids)
    distances = np.memmap(output, dtype="<f4", mode="r", offset=8 + ids.size * 4, shape=ids.shape)
    np.testing.assert_allclose(distances, expected_distances, rtol=1e-5, atol=1e-6)

    reused = ensure_official_gt(
        base_path=tmp_path / "base.fbin", query_path=tmp_path / "queries.fbin",
        ids_path=tmp_path / "ids.bin", output=output, metric=metric,
    )
    assert reused["reused"] is True


def test_recall_deduplicates_labels_and_ignores_missing():
    labels = np.asarray([[1, 1], [3, 4]])
    ground_truth = np.asarray([[1, 2], [3, 4]])
    assert recall_at_k(labels, ground_truth, k=2) == 0.75


def test_interpolation_marks_uncovered_anchor():
    points = [
        {"recall": 0.5, "qps": 100.0},
        {"recall": 0.9, "qps": 50.0},
    ]
    result = interpolate_curve(points, [0.5, 0.7, 0.95], "qps")
    assert result[0]["qps"] == 100.0
    assert result[1]["qps"] == 75.0
    assert result[2]["covered"] is False and result[2]["qps"] is None


def test_sha256_prefix_matches_direct_hash(tmp_path):
    path = tmp_path / "bytes.bin"
    payload = np.arange(100, dtype=np.uint8).tobytes()
    path.write_bytes(payload)
    assert sha256_prefix(path, 37) == hashlib.sha256(payload[:37]).hexdigest()


def test_official_log_parsers(tmp_path):
    roar = tmp_path / "roar.csv"
    roar.write_text("100,123.5,456.0,0.1,0.75,20.0\n")
    assert parse_roargraph_csv(roar)[100] == {
        "L": 100, "qps": 123.5, "ndc": 456.0,
        "mean_latency_ms": 0.1, "upstream_recall": 0.75, "hops": 20.0,
    }
    cdmg = tmp_path / "cdmg.log"
    cdmg.write_text(
        "[search L]: 100\n[time]: 123.5\n[dist]: 456.0\n[hop]: 20.0\n[recall@100]: 75.0\n")
    assert parse_cdmg_log(cdmg)[100]["qps"] == 123.5
    assert parse_cdmg_log(cdmg)[100]["upstream_recall"] == 0.75


def test_cdmg_fusion_matches_definition_and_reuses(tmp_path):
    rng = np.random.default_rng(7)
    base = rng.normal(size=(8, 4)).astype(np.float32)
    train = rng.normal(size=(20, 4)).astype(np.float32)
    base_path = tmp_path / "base.fbin"
    train_path = tmp_path / "train.fbin"
    write_fbin(base_path, base)
    write_fbin(train_path, train)
    manifest = {
        "base": {"path": str(base_path), "sha256": sha256_file(base_path)},
        "train": {"query": {"path": str(train_path), "sha256": sha256_file(train_path)}},
    }
    output = tmp_path / "fusion.fbin"
    result = ensure_fusion(manifest, output, load_methods(), "cpu", batch=3)
    expected_ids = np.argsort(-(base @ train.T), axis=1)[:, :15]
    expected = base + train[expected_ids].mean(axis=1)
    np.testing.assert_allclose(open_fbin(output), expected, rtol=1e-5, atol=1e-6)
    assert result["anchor_num"] == 15 and result["rows"] == 8
    reused = ensure_fusion(manifest, output, load_methods(), "cpu", batch=3)
    assert reused["sha256"] == result["sha256"]
