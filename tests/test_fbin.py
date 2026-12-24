from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import ood_anns.fbin as fbin  # noqa: E402
from ood_anns.fbin import (  # noqa: E402
    FBIN_HEADER,
    RemoteSlice,
    fbin_shape,
    open_fbin,
    validate_fbin,
)


def write_fbin(path: Path, values: np.ndarray, header=None) -> None:
    with path.open("wb") as handle:
        handle.write(FBIN_HEADER.pack(*(header or values.shape)))
        handle.write(values.astype(np.float32).tobytes())


def test_fbin_header_and_memmap(tmp_path: Path) -> None:
    expected = np.arange(24, dtype=np.float32).reshape(4, 6)
    path = tmp_path / "sample.fbin"
    write_fbin(path, expected)
    assert fbin_shape(path) == (4, 6)
    np.testing.assert_array_equal(open_fbin(path), expected)
    assert validate_fbin(path)["sample_norm_min"] > 0


def test_fbin_rejects_truncation(tmp_path: Path) -> None:
    path = tmp_path / "truncated.fbin"
    write_fbin(path, np.ones((3, 2), dtype=np.float32), header=(4, 2))
    with pytest.raises(ValueError, match="Invalid fbin size"):
        fbin_shape(path)


def test_fbin_rejects_nonfinite_sample(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.fbin"
    values = np.ones((2, 2), dtype=np.float32)
    values[1, 1] = np.nan
    write_fbin(path, values)
    with pytest.raises(ValueError, match="Non-finite"):
        validate_fbin(path)


def test_remote_slice_skips_source_header(tmp_path: Path, monkeypatch) -> None:
    source = np.arange(10, dtype=np.float32).reshape(5, 2)
    source_bytes = FBIN_HEADER.pack(5, 2) + source.tobytes()
    requested = []

    class Response(io.BytesIO):
        status = 206

    def fake_request(url, start, end):
        requested.append((start, end))
        return Response(source_bytes[start : end + 1])

    monkeypatch.setattr(fbin, "_request_slice", fake_request)
    output = tmp_path / "slice.fbin"
    spec = RemoteSlice(
        "slice", "test", "memory://source", FBIN_HEADER.size + 2 * 2 * 4,
        2, 2, output,
    )
    fbin.download_remote_slice(spec, source_rows=5)
    assert requested == [(24, 39)]
    np.testing.assert_array_equal(open_fbin(output), source[2:4])
