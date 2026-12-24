from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np

FBIN_HEADER = struct.Struct("<II")


@dataclass(frozen=True)
class RemoteSlice:
    name: str
    role: str
    source_url: str
    source_offset: int
    output_rows: int
    dimensions: int
    output_path: Path

    @property
    def payload_bytes(self) -> int:
        return self.output_rows * self.dimensions * 4

    @property
    def source_end(self) -> int:
        return self.source_offset + self.payload_bytes - 1


def fbin_shape(path: str | Path) -> tuple[int, int]:
    with Path(path).open("rb") as handle:
        header = handle.read(FBIN_HEADER.size)
        if len(header) != FBIN_HEADER.size:
            raise ValueError(f"Incomplete fbin header: {path}")
        rows, dimensions = FBIN_HEADER.unpack(header)
    expected = FBIN_HEADER.size + rows * dimensions * 4
    actual = Path(path).stat().st_size
    if actual != expected:
        raise ValueError(f"Invalid fbin size for {path}: {actual} != {expected}")
    return rows, dimensions


def open_fbin(path: str | Path) -> np.memmap:
    rows, dimensions = fbin_shape(path)
    return np.memmap(
        path, dtype=np.float32, mode="r", offset=FBIN_HEADER.size,
        shape=(rows, dimensions),
    )


def write_fbin(path: str | Path, vectors: np.ndarray) -> None:
    values = np.asarray(vectors)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("vectors must be a non-empty two-dimensional matrix")
    values = values.astype("<f4", copy=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(FBIN_HEADER.pack(*values.shape))
        handle.write(values.tobytes())
    os.replace(temporary, target)


def write_int32_matrix(path: str | Path, values: np.ndarray) -> None:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("values must be a non-empty two-dimensional matrix")
    matrix = matrix.astype("<i4", copy=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(FBIN_HEADER.pack(*matrix.shape))
        handle.write(matrix.tobytes())
    os.replace(temporary, target)


def sha256_file(path: str | Path, chunk_size: int = 16 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _request_slice(url: str, start: int, end: int):
    request = Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "ood-anns-exploration/0.1",
        },
    )
    return urlopen(request, timeout=120)


def download_remote_slice(
    spec: RemoteSlice,
    *,
    source_rows: int,
    retries: int = 6,
) -> dict[str, Any]:
    if spec.source_offset < FBIN_HEADER.size:
        raise ValueError("source_offset must point to vector payload")
    if spec.source_offset % 4 or spec.payload_bytes % 4:
        raise ValueError("float32 slices must be four-byte aligned")
    consumed_rows = (spec.source_offset - FBIN_HEADER.size) // (spec.dimensions * 4)
    if consumed_rows + spec.output_rows > source_rows:
        raise ValueError(f"Requested slice exceeds source rows: {spec.name}")

    output = spec.output_path
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    expected_size = FBIN_HEADER.size + spec.payload_bytes
    if output.exists():
        actual_rows, actual_dimensions = fbin_shape(output)
        if (actual_rows, actual_dimensions) == (spec.output_rows, spec.dimensions):
            return {"status": "existing", "sha256": sha256_file(output)}
        raise ValueError(f"Existing output has a different shape: {output}")

    if partial.exists() and partial.stat().st_size > expected_size:
        raise ValueError(f"Partial file is too large: {partial}")
    if not partial.exists():
        with partial.open("wb") as handle:
            handle.write(FBIN_HEADER.pack(spec.output_rows, spec.dimensions))
            handle.flush()
            os.fsync(handle.fileno())

    started = time.time()
    attempts = 0
    with partial.open("r+b") as destination:
        destination.seek(0, os.SEEK_END)
        while destination.tell() < expected_size:
            payload_offset = destination.tell() - FBIN_HEADER.size
            source_start = spec.source_offset + payload_offset
            source_end = spec.source_end
            try:
                with _request_slice(spec.source_url, source_start, source_end) as response:
                    if response.status != 206:
                        raise IOError(
                            f"Server ignored range for {spec.name}: HTTP {response.status}"
                        )
                    destination.seek(FBIN_HEADER.size + payload_offset)
                    while destination.tell() < expected_size:
                        chunk = response.read(min(8 << 20, expected_size - destination.tell()))
                        if not chunk:
                            raise IOError(f"Connection closed early for {spec.name}")
                        destination.write(chunk)
                    destination.flush()
                    os.fsync(destination.fileno())
            except Exception:
                attempts += 1
                if attempts > retries:
                    raise
                destination.flush()
                os.fsync(destination.fileno())
                time.sleep(min(2 ** attempts, 30))
            finally:
                destination.seek(0, os.SEEK_END)

    if partial.stat().st_size != expected_size:
        raise IOError(f"Incomplete download for {spec.name}")
    os.replace(partial, output)
    digest = sha256_file(output)
    return {
        "status": "downloaded",
        "sha256": digest,
        "elapsed_seconds": time.time() - started,
    }


def validate_fbin(path: str | Path, *, finite_sample: bool = True) -> dict[str, Any]:
    rows, dimensions = fbin_shape(path)
    vectors = open_fbin(path)
    result: dict[str, Any] = {
        "rows": rows,
        "dimensions": dimensions,
        "dtype": "float32",
        "bytes": Path(path).stat().st_size,
    }
    if finite_sample and rows:
        indices = np.unique(np.linspace(0, rows - 1, min(rows, 32), dtype=np.int64))
        sample = np.asarray(vectors[indices])
        if not np.isfinite(sample).all():
            raise ValueError(f"Non-finite values in sample: {path}")
        norms = np.linalg.norm(sample.astype(np.float64), axis=1)
        result["sample_norm_min"] = float(norms.min())
        result["sample_norm_max"] = float(norms.max())
    return result


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, target)
