from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np

from ood_anns.entry_router import open_int32_matrix
from ood_anns.fbin import fbin_shape, open_fbin, sha256_file, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS_PATH = PROJECT_ROOT / "configs/ood_baselines/methods.json"
DATASETS_PATH = PROJECT_ROOT / "configs/query_driven_ivf/datasets.json"
WEBVID_PATH = PROJECT_ROOT / "configs/query_driven_ivf/webvid.json"


def load_methods() -> dict:
    return json.loads(METHODS_PATH.read_text())


def load_dataset(key: str) -> dict:
    if key == "webvid25m":
        return json.loads(WEBVID_PATH.read_text())
    datasets = json.loads(DATASETS_PATH.read_text())["datasets"]
    if key not in datasets:
        raise KeyError(f"Unknown dataset: {key}")
    return datasets[key]


def dataset_keys() -> tuple[str, ...]:
    return ("t2i1m", "t2i10m", "laion10m", "webvid25m")


def source_root(methods: dict, method: str) -> Path:
    source = methods["sources"][method]
    return Path(os.environ.get(source["root_env"], source["default_root"]))


def source_commit(root: Path) -> str:
    import subprocess

    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def matrix_shape(path: str | Path) -> tuple[int, int]:
    with Path(path).open("rb") as handle:
        header = handle.read(8)
    if len(header) != 8:
        raise ValueError(f"Incomplete matrix header: {path}")
    rows, columns = struct.unpack("<II", header)
    if rows == 0 or columns == 0:
        raise ValueError(f"Empty matrix: {path}")
    return rows, columns


def read_gt_ids(path: str | Path, *, with_distances: bool = False, topk: int = 100) -> np.memmap:
    path = Path(path)
    rows, columns = matrix_shape(path)
    if columns < topk:
        raise ValueError(f"GT has fewer than {topk} columns: {path}")
    expected = 8 + rows * columns * 4 * (2 if with_distances else 1)
    if path.stat().st_size != expected:
        raise ValueError(f"Invalid GT size for {path}: {path.stat().st_size} != {expected}")
    return np.memmap(path, dtype="<i4", mode="r", offset=8, shape=(rows, columns))[:, :topk]


def sha256_prefix(path: str | Path, byte_count: int) -> str:
    import hashlib

    digest = hashlib.sha256()
    remaining = byte_count
    with Path(path).open("rb") as handle:
        while remaining:
            chunk = handle.read(min(16 << 20, remaining))
            if not chunk:
                raise ValueError(f"Unexpected end of file: {path}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def recall_at_k(labels: np.ndarray, ground_truth: np.ndarray, k: int = 100) -> float:
    labels = np.asarray(labels, dtype=np.int64)[:, :k]
    ground_truth = np.asarray(ground_truth, dtype=np.int64)[:, :k]
    if labels.shape != ground_truth.shape:
        raise ValueError(f"Label/GT shapes differ: {labels.shape} != {ground_truth.shape}")
    hits = sum(np.intersect1d(row, gt[row >= 0]).size for row, gt in zip(labels, ground_truth))
    return float(hits / (labels.shape[0] * k))


def interpolate_curve(points: list[dict], anchors: list[float], value_key: str) -> list[dict]:
    if not points:
        raise ValueError("Curve is empty")
    ordered = sorted(points, key=lambda row: row["recall"])
    recalls = np.asarray([row["recall"] for row in ordered], dtype=np.float64)
    values = np.asarray([row[value_key] for row in ordered], dtype=np.float64)
    if np.any(recalls[1:] < recalls[:-1]) or np.any(values < 0):
        raise ValueError("Invalid curve values")
    results = []
    for anchor in anchors:
        covered = bool(recalls[0] <= anchor <= recalls[-1])
        results.append({
            "anchor": float(anchor),
            "covered": covered,
            value_key: float(np.interp(anchor, recalls, values)) if covered else None,
        })
    return results


def compute_distances(
    base: np.ndarray, queries: np.ndarray, ids: np.ndarray, metric: str, device: str, batch: int,
) -> np.ndarray:
    import torch

    rows = ids.shape[0]
    distances = np.empty(ids.shape, dtype=np.float32)
    torch_device = torch.device(device)
    for start in range(0, rows, batch):
        stop = min(start + batch, rows)
        current = np.asarray(ids[start:stop], dtype=np.int64)
        if current.min(initial=0) < 0 or current.max(initial=-1) >= base.shape[0]:
            raise ValueError("GT contains an out-of-range base ID")
        selected_np = np.asarray(base[current])
        query_np = np.asarray(queries[start:stop])
        if torch_device.type == "cuda":
            selected = torch.from_numpy(selected_np.copy()).to(torch_device)
            query = torch.from_numpy(query_np.copy()).to(torch_device)
            if metric == "l2":
                values = (selected - query[:, None, :]).square().sum(dim=2)
            else:
                values = (selected * query[:, None, :]).sum(dim=2)
            distances[start:stop] = values.cpu().numpy().astype(np.float32, copy=False)
        else:
            if metric == "l2":
                distances[start:stop] = np.square(selected_np - query_np[:, None, :]).sum(axis=2)
            else:
                distances[start:stop] = (selected_np * query_np[:, None, :]).sum(axis=2)
    return distances


def write_official_gt(
    *, base_path: Path, query_path: Path, ids_path: Path, output: Path, metric: str,
    device: str = "cpu", batch: int = 512,
) -> dict:
    if metric not in {"l2", "ip"}:
        raise ValueError("metric must be l2 or ip")
    if batch <= 0:
        raise ValueError("batch must be positive")
    base = open_fbin(base_path)
    queries = open_fbin(query_path)
    ids = open_int32_matrix(ids_path)
    if base.shape[1] != queries.shape[1] or ids.shape[0] != queries.shape[0] or ids.shape[1] != 100:
        raise ValueError("Base/query/GT shapes do not match")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(struct.pack("<II", ids.shape[0], 100))
        for start in range(0, ids.shape[0], 10000):
            np.asarray(ids[start:start + 10000], dtype="<i4").tofile(handle)
        distances = compute_distances(base, queries, ids, metric, device, batch)
        distances.astype("<f4").tofile(handle)
    os.replace(temporary, output)
    return {
        "path": str(output), "rows": ids.shape[0], "topk": 100,
        "metric": metric, "sha256": sha256_file(output),
    }


def ensure_official_gt(
    *, base_path: Path, query_path: Path, ids_path: Path, output: Path, metric: str,
    device: str = "cpu", batch: int = 512,
) -> dict:
    if output.exists():
        generated = read_gt_ids(output, with_distances=True)
        expected = read_gt_ids(ids_path)
        if generated.shape != expected.shape or not np.array_equal(generated, expected):
            raise ValueError(f"Existing official GT IDs differ: {output}")
        return {
            "path": str(output), "rows": generated.shape[0], "topk": 100,
            "metric": metric, "sha256": sha256_file(output), "reused": True,
        }
    result = write_official_gt(
        base_path=base_path, query_path=query_path, ids_path=ids_path,
        output=output, metric=metric, device=device, batch=batch,
    )
    result["reused"] = False
    return result


__all__ = [
    "PROJECT_ROOT", "compute_distances", "dataset_keys", "ensure_official_gt",
    "fbin_shape", "interpolate_curve", "load_dataset", "load_methods", "matrix_shape", "open_fbin",
    "read_gt_ids", "recall_at_k", "sha256_file", "sha256_prefix", "source_commit", "source_root",
    "write_json", "write_official_gt",
]
