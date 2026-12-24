from __future__ import annotations

import os
from pathlib import Path
import struct
import zipfile

import numpy as np


CSR_MAGIC = b"QDIVFCSR"
CSR_VERSION = 2


def csr_sizes(offsets: np.ndarray) -> np.ndarray:
    return np.diff(np.asarray(offsets, dtype=np.int64)).astype(np.int32)


def validate_csr(
    centroids: np.ndarray,
    assignments: np.ndarray,
    copy_targets: np.ndarray,
    offsets: np.ndarray,
    postings: np.ndarray,
) -> None:
    centroids = np.asarray(centroids)
    assignments = np.asarray(assignments)
    copy_targets = np.asarray(copy_targets)
    offsets = np.asarray(offsets)
    postings = np.asarray(postings)
    if centroids.ndim != 2 or assignments.ndim != 1 or copy_targets.shape != assignments.shape:
        raise ValueError("Invalid CSR metadata shapes")
    if offsets.ndim != 1 or offsets.shape[0] != centroids.shape[0] + 1:
        raise ValueError("CSR offsets do not align with nlist")
    if offsets.dtype != np.int64 or postings.dtype != np.int32:
        raise ValueError("CSR offsets must be int64 and postings int32")
    if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("CSR offsets are not monotonic")
    if offsets[-1] != postings.size:
        raise ValueError("CSR offsets do not terminate at ntotal")
    expected_total = assignments.size + int((copy_targets >= 0).sum())
    if postings.size != expected_total:
        raise ValueError("CSR posting count differs from membership cardinality")
    if np.any(assignments < 0) or np.any(assignments >= centroids.shape[0]):
        raise ValueError("Invalid actual home")
    copied = copy_targets >= 0
    if np.any(copy_targets[copied] >= centroids.shape[0]) or np.any(
        copy_targets[copied] == assignments[copied]
    ):
        raise ValueError("Invalid actual copy target")
    if np.any(postings < 0) or np.any(postings >= assignments.size):
        raise ValueError("Invalid posting base ID")
    seen = np.zeros(assignments.size, dtype=np.uint8)
    for cell in range(centroids.shape[0]):
        ids = postings[offsets[cell]:offsets[cell + 1]]
        if ids.size > 1 and np.unique(ids).size != ids.size:
            raise ValueError(f"Duplicate base ID in cell {cell}")
        np.add.at(seen, ids, 1)
    expected = np.ones(assignments.size, dtype=np.uint8) + copied.astype(np.uint8)
    if not np.array_equal(seen, expected):
        raise ValueError("CSR posting cardinalities differ from actual membership")


def write_csr_npz(
    path: Path,
    *,
    centroids: np.ndarray,
    assignments: np.ndarray,
    copy_targets: np.ndarray,
    offsets: np.ndarray,
    postings: np.ndarray,
) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            format_version=np.asarray(CSR_VERSION, dtype=np.int64),
            centroids=np.asarray(centroids, dtype=np.float32),
            assignments=np.asarray(assignments, dtype=np.int32),
            copy_targets=np.asarray(copy_targets, dtype=np.int32),
            offsets=np.asarray(offsets, dtype=np.int64),
            postings=np.asarray(postings, dtype=np.int32),
        )
    os.replace(temporary, path)


def write_csr_bin(
    path: Path,
    *,
    centroids: np.ndarray,
    offsets: np.ndarray,
    postings: np.ndarray,
) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    centroids = np.asarray(centroids, dtype="<f4")
    offsets = np.asarray(offsets, dtype="<i8")
    postings = np.asarray(postings, dtype="<i4")
    if centroids.ndim != 2 or offsets.shape != (centroids.shape[0] + 1,):
        raise ValueError("Invalid CSR BIN metadata")
    if offsets[-1] != postings.size:
        raise ValueError("CSR BIN offsets and postings differ")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(CSR_MAGIC)
        handle.write(struct.pack("<IIIQ", CSR_VERSION, centroids.shape[0], centroids.shape[1], postings.size))
        handle.write(centroids.tobytes())
        handle.write(offsets.tobytes())
        handle.write(postings.tobytes())
    os.replace(temporary, path)


def read_csr_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = Path(path)
    with path.open("rb") as handle:
        magic = handle.read(8)
        if magic != CSR_MAGIC:
            raise ValueError("Not a CSR IVF binary")
        version, nlist, dimensions, ntotal = struct.unpack("<IIIQ", handle.read(20))
        if version != CSR_VERSION:
            raise ValueError(f"Unsupported CSR IVF version: {version}")
        centroids = np.fromfile(handle, dtype="<f4", count=nlist * dimensions)
        offsets = np.fromfile(handle, dtype="<i8", count=nlist + 1)
        postings = np.fromfile(handle, dtype="<i4", count=ntotal)
        if handle.read(1):
            raise ValueError("CSR IVF binary has trailing bytes")
    if centroids.size != nlist * dimensions or offsets.size != nlist + 1 or postings.size != ntotal:
        raise ValueError("Truncated CSR IVF binary")
    if offsets[0] != 0 or offsets[-1] != ntotal or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("Invalid CSR IVF offsets")
    return centroids.reshape(nlist, dimensions), offsets, postings


def read_sizes(path: Path) -> np.ndarray:
    with np.load(path) as source:
        if "offsets" in source.files:
            return csr_sizes(source["offsets"])
        return np.asarray(source["sizes"], dtype=np.int32)


def read_ivf_npz(path: Path, *, validate: bool = True) -> dict[str, np.ndarray]:
    with np.load(path) as source:
        centroids = np.asarray(source["centroids"], dtype=np.float32)
        assignments = np.asarray(source["assignments"], dtype=np.int32)
        copy_targets = (
            np.asarray(source["copy_targets"], dtype=np.int32)
            if "copy_targets" in source.files
            else np.full(assignments.shape, -1, dtype=np.int32)
        )
        if "offsets" in source.files:
            version = int(np.asarray(source["format_version"]).item())
            if version != CSR_VERSION:
                raise ValueError(f"Unsupported CSR NPZ version: {version}")
            offsets = np.asarray(source["offsets"], dtype=np.int64)
            postings = np.asarray(source["postings"], dtype=np.int32)
        else:
            sizes = np.asarray(source["sizes"], dtype=np.int64)
            lists = np.asarray(source["lists"], dtype=np.int32)
            offsets = np.zeros(sizes.size + 1, dtype=np.int64)
            np.cumsum(sizes, out=offsets[1:])
            postings = np.concatenate([
                np.asarray(lists[cell, :sizes[cell]], dtype=np.int32)
                for cell in range(sizes.size)
            ])
    result = {
        "format_version": np.asarray(CSR_VERSION, dtype=np.int64),
        "centroids": centroids,
        "assignments": assignments,
        "copy_targets": copy_targets,
        "offsets": offsets,
        "postings": postings,
    }
    if validate:
        validate_csr(centroids, assignments, copy_targets, offsets, postings)
    return result


def _stream_npz_rows(path: Path, member: str, row_chunk: int):
    with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
        major, minor = np.lib.format.read_magic(handle)
        if (major, minor) == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
        elif (major, minor) in {(2, 0), (3, 0)}:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"Unsupported NPY array version: {(major, minor)}")
        if len(shape) != 2 or fortran_order:
            raise ValueError("Dense lists must be a C-order matrix")
        row_bytes = int(dtype.itemsize * shape[1])
        for start in range(0, shape[0], row_chunk):
            rows = min(row_chunk, shape[0] - start)
            payload = handle.read(rows * row_bytes)
            if len(payload) != rows * row_bytes:
                raise ValueError("Truncated dense lists in NPZ")
            yield start, np.frombuffer(payload, dtype=dtype).reshape(rows, shape[1])


def convert_dense_npz_to_csr(
    source_path: Path,
    output_npz: Path,
    *,
    output_bin: Path | None = None,
    routing_path: Path | None = None,
    row_chunk: int = 256,
    validate: bool = True,
) -> dict:
    source_path = Path(source_path)
    output_npz = Path(output_npz)
    if output_npz.exists() or (output_bin is not None and Path(output_bin).exists()):
        raise FileExistsError("CSR output already exists")
    with np.load(source_path) as source:
        centroids = np.asarray(source["centroids"], dtype=np.float32)
        assignments = np.asarray(source["assignments"], dtype=np.int32)
        copy_targets = (
            np.asarray(source["copy_targets"], dtype=np.int32)
            if "copy_targets" in source.files
            else np.full(assignments.shape, -1, dtype=np.int32)
        )
        sizes = np.asarray(source["sizes"], dtype=np.int64)
    offsets = np.zeros(sizes.size + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    postings = np.empty(int(offsets[-1]), dtype=np.int32)
    for start, rows in _stream_npz_rows(source_path, "lists.npy", row_chunk):
        for local in range(rows.shape[0]):
            cell = start + local
            begin, end = offsets[cell], offsets[cell + 1]
            postings[begin:end] = rows[local, :sizes[cell]]
    if validate:
        validate_csr(centroids, assignments, copy_targets, offsets, postings)
    write_csr_npz(
        output_npz,
        centroids=centroids,
        assignments=assignments,
        copy_targets=copy_targets,
        offsets=offsets,
        postings=postings,
    )
    if output_bin is not None:
        bin_centroids = np.load(routing_path) if routing_path is not None else centroids
        write_csr_bin(output_bin, centroids=bin_centroids, offsets=offsets, postings=postings)
    return {
        "source": str(source_path),
        "output_npz": str(output_npz),
        "output_bin": str(output_bin) if output_bin is not None else None,
        "format_version": CSR_VERSION,
        "nlist": int(centroids.shape[0]),
        "dimensions": int(centroids.shape[1]),
        "ntotal": int(postings.size),
        "max_list_size": int(sizes.max()),
        "source_bytes": source_path.stat().st_size,
        "csr_npz_bytes": output_npz.stat().st_size,
        "csr_bin_bytes": Path(output_bin).stat().st_size if output_bin is not None else None,
        "effective_posting_bytes": int(postings.nbytes),
        "cell_order": "source lists[cell, :size] preserved without sorting",
    }
