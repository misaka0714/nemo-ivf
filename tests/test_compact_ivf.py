from pathlib import Path

import numpy as np
import pytest

from ood_anns.compact_ivf import (
    CSR_MAGIC,
    convert_dense_npz_to_csr,
    read_csr_bin,
    read_ivf_npz,
    read_sizes,
    validate_csr,
    write_csr_bin,
)


def _write_dense(path: Path) -> None:
    np.savez(
        path,
        centroids=np.arange(12, dtype=np.float32).reshape(3, 4),
        assignments=np.asarray([0, 1, 1], dtype=np.int32),
        copy_targets=np.asarray([-1, -1, 0], dtype=np.int32),
        lists=np.asarray([[2, 0, -1], [1, 2, -1], [-1, -1, -1]], dtype=np.int32),
        sizes=np.asarray([2, 2, 0], dtype=np.int32),
    )


def test_conversion_preserves_legacy_cell_order_and_roundtrip(tmp_path):
    dense = tmp_path / "ivf.npz"
    csr = tmp_path / "ivf.csr.npz"
    binary = tmp_path / "ivf.csr.bin"
    _write_dense(dense)
    stats = convert_dense_npz_to_csr(dense, csr, output_bin=binary)
    assert stats["ntotal"] == 4
    assert stats["effective_posting_bytes"] == 16
    index = read_ivf_npz(csr)
    np.testing.assert_array_equal(index["offsets"], [0, 2, 4, 4])
    np.testing.assert_array_equal(index["postings"], [2, 0, 1, 2])
    np.testing.assert_array_equal(index["assignments"], [0, 1, 1])
    np.testing.assert_array_equal(index["copy_targets"], [-1, -1, 0])
    np.testing.assert_array_equal(read_sizes(csr), [2, 2, 0])
    centroids, offsets, postings = read_csr_bin(binary)
    np.testing.assert_array_equal(centroids, index["centroids"])
    np.testing.assert_array_equal(offsets, index["offsets"])
    np.testing.assert_array_equal(postings, index["postings"])
    legacy = read_ivf_npz(dense)
    np.testing.assert_array_equal(legacy["postings"], index["postings"])


def test_routing_centroids_override_only_changes_bin(tmp_path):
    dense = tmp_path / "ivf.npz"
    csr = tmp_path / "ivf.csr.npz"
    binary = tmp_path / "ivf.csr.bin"
    routing = tmp_path / "routing.npy"
    _write_dense(dense)
    np.save(routing, np.full((3, 4), 7, dtype=np.float32))
    convert_dense_npz_to_csr(dense, csr, output_bin=binary, routing_path=routing)
    centroids, _, _ = read_csr_bin(binary)
    np.testing.assert_array_equal(centroids, np.full((3, 4), 7, dtype=np.float32))
    assert not np.array_equal(read_ivf_npz(csr)["centroids"], centroids)


def test_validation_rejects_duplicate_within_cell(tmp_path):
    dense = tmp_path / "ivf.npz"
    csr = tmp_path / "ivf.csr.npz"
    _write_dense(dense)
    convert_dense_npz_to_csr(dense, csr)
    index = read_ivf_npz(csr)
    index["postings"][1] = 2
    with pytest.raises(ValueError, match="Duplicate base ID"):
        validate_csr(**{key: index[key] for key in (
            "centroids", "assignments", "copy_targets", "offsets", "postings")})


def test_csr_bin_rejects_unsupported_version_and_truncation(tmp_path):
    path = tmp_path / "ivf.csr.bin"
    write_csr_bin(
        path,
        centroids=np.zeros((1, 2), dtype=np.float32),
        offsets=np.asarray([0, 0], dtype=np.int64),
        postings=np.asarray([], dtype=np.int32),
    )
    payload = bytearray(path.read_bytes())
    payload[:8] = CSR_MAGIC
    payload[8:12] = (3).to_bytes(4, "little")
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="Unsupported CSR IVF version"):
        read_csr_bin(path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        read_csr_bin(path)
