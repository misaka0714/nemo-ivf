from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import torch

from ood_anns.fbin import FBIN_HEADER, open_fbin, sha256_file, write_json


def open_vector_source(path: str | Path, dataset: str | None = None):
    if dataset is None:
        return open_fbin(path)
    with h5py.File(path, "r") as handle:
        if dataset not in handle:
            raise KeyError(f"Dataset {dataset!r} is absent from {path}")
    return h5py.File(path, "r")[dataset]


def iter_exact_topk(
    base: np.ndarray,
    query: np.ndarray,
    *,
    k: int,
    metric: str,
    batch_size: int,
    device: str,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    if metric not in {"l2", "ip"}:
        raise ValueError("metric must be 'l2' or 'ip'")
    if base.ndim != 2 or query.ndim != 2 or base.shape[1] != query.shape[1]:
        raise ValueError("base/query must be two-dimensional with matching dimensions")
    if not 0 < k <= base.shape[0]:
        raise ValueError("k must be in [1, base rows]")
    selected_device = torch.device(device)
    torch.set_float32_matmul_precision("highest")
    base_tensor = torch.from_numpy(np.asarray(base)).to(selected_device)
    base_norms = base_tensor.square().sum(dim=1) if metric == "l2" else None
    with torch.inference_mode():
        for start in range(0, query.shape[0], batch_size):
            stop = min(start + batch_size, query.shape[0])
            query_tensor = torch.from_numpy(
                np.array(query[start:stop], dtype=np.float32, copy=True)
            ).to(selected_device)
            scores = query_tensor @ base_tensor.transpose(0, 1)
            if metric == "l2":
                scores = (
                    query_tensor.square().sum(dim=1, keepdim=True)
                    + base_norms.unsqueeze(0)
                    - 2.0 * scores
                )
            values, indices = torch.topk(
                scores, k=k, dim=1, largest=metric == "ip", sorted=True
            )
            yield start, indices.cpu().numpy().astype(np.int32), values.cpu().numpy()
            del query_tensor, scores, values, indices
    if selected_device.type == "cuda":
        del base_tensor, base_norms
        torch.cuda.empty_cache()


def _header(path: Path, rows: int, k: int, dtype: str) -> None:
    with path.open("wb") as handle:
        handle.write(FBIN_HEADER.pack(rows, k))


def _completed_rows(path: Path, rows: int, k: int) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        header = handle.read(FBIN_HEADER.size)
    if len(header) != FBIN_HEADER.size or FBIN_HEADER.unpack(header) != (rows, k):
        raise ValueError(f"Partial GT header mismatch: {path}")
    payload = path.stat().st_size - FBIN_HEADER.size
    if payload % (k * 4):
        raise ValueError(f"Partial GT is not row aligned: {path}")
    return payload // (k * 4)


def compute_ground_truth_file(
    *,
    base_path: str | Path,
    query_path: str | Path,
    output_prefix: str | Path,
    metric: str,
    k: int = 100,
    batch_size: int = 32,
    device: str = "cuda:0",
    query_offset: int = 0,
    query_limit: int | None = None,
    base_dataset: str | None = None,
    query_dataset: str | None = None,
) -> dict:
    base = open_vector_source(base_path, base_dataset)
    all_queries = open_vector_source(query_path, query_dataset)
    if query_offset < 0 or query_offset > all_queries.shape[0]:
        raise ValueError("query_offset is outside the query set")
    stop = all_queries.shape[0] if query_limit is None else min(
        all_queries.shape[0], query_offset + query_limit
    )
    query = all_queries[query_offset:stop]
    rows = query.shape[0]
    if rows == 0:
        raise ValueError("No queries selected")
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    ids_output = Path(str(prefix) + ".bin")
    dist_output = Path(str(prefix) + ".dist.fbin")
    manifest_output = Path(str(prefix) + ".json")
    final = {
        "base_path": str(base_path),
        "query_path": str(query_path),
        "query_offset": query_offset,
        "query_rows": rows,
        "base_dataset": base_dataset,
        "query_dataset": query_dataset,
        "k": k,
        "metric": metric,
        "ids_path": str(ids_output),
        "distances_path": str(dist_output),
    }
    if ids_output.exists() and dist_output.exists():
        final.update({
            "status": "existing",
            "ids_sha256": sha256_file(ids_output),
            "distances_sha256": sha256_file(dist_output),
        })
        write_json(manifest_output, final)
        return final

    ids_part = ids_output.with_suffix(".bin.part")
    dist_part = dist_output.with_suffix(".fbin.part")
    for path, dtype in ((ids_part, "int32"), (dist_part, "float32")):
        if not path.exists():
            _header(path, rows, k, dtype)
    completed = _completed_rows(ids_part, rows, k)
    if _completed_rows(dist_part, rows, k) != completed:
        raise ValueError("ID and distance partial files have different progress")
    with ids_part.open("r+b") as ids_handle, dist_part.open("r+b") as dist_handle:
        for start, ids, distances in iter_exact_topk(
            base, query, k=k, metric=metric, batch_size=batch_size, device=device
        ):
            if start < completed:
                continue
            if start != completed:
                raise ValueError("Top-k iterator skipped an incomplete row range")
            ids_handle.seek(FBIN_HEADER.size + start * k * 4)
            dist_handle.seek(FBIN_HEADER.size + start * k * 4)
            ids_handle.write(ids.tobytes())
            dist_handle.write(distances.astype(np.float32).tobytes())
            completed = start + ids.shape[0]
            if completed % (batch_size * 16) == 0 or completed == rows:
                ids_handle.flush()
                dist_handle.flush()
                print(f"GT {completed}/{rows} queries", flush=True)
        ids_handle.flush()
        dist_handle.flush()
        os.fsync(ids_handle.fileno())
        os.fsync(dist_handle.fileno())
    if completed != rows:
        raise IOError(f"Incomplete GT: {completed}/{rows}")
    os.replace(ids_part, ids_output)
    os.replace(dist_part, dist_output)
    final.update({
        "status": "computed",
        "ids_sha256": sha256_file(ids_output),
        "distances_sha256": sha256_file(dist_output),
    })
    write_json(manifest_output, final)
    return final
