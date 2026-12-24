from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ood_anns.fbin import write_json
from scripts.query_driven_ivf_loop import export_binary, read_csv, run_logged, write_csv


def run_dataset_exact(
    dataset: dict, spec: dict, nprobes: list[int], route_path: Path,
    output_csv: Path, batch: int, device: str, split_arg: str,
) -> None:
    if output_csv.exists():
        rows = read_csv(output_csv)
        if {int(row["nprobe"]) for row in rows} == set(nprobes):
            return
    root = Path(dataset["root"])
    command = [
        os.environ.get(
            "NEMO_IVF_BINARY",
            str(Path(__file__).resolve().parents[2] / "cpp/build/test_joint_ivf_pipeline_opt"),
        ),
        "--index", str(spec["directory"] / "ivf.bin"),
        "--base_data_path", str(root / "base.fbin"),
        "--query_path", str(root / f"query.{split_arg}.fbin"),
        "--raw_query_path", str(root / f"query.{split_arg}.fbin"),
        "--gt_path", str(root / f"query.{split_arg}.gt.bin"),
        "--output", str(output_csv), "--nprobe", *[str(value) for value in nprobes],
        "--preassigned_path", str(route_path), "--device", device.split(":")[-1],
        "--dist", dataset["metric"], "--dedup", "--overfetch", "2",
        "--repeat", "2", "--query_batch", str(batch), "--projection_seconds", "0",
    ]
    run_logged(command, output_csv.with_suffix(".log"))


def evaluate_ivf(
    *, dataset: dict, index_path: Path, model_path: Path | None,
    raw_centroids: np.ndarray, routing_centroids_path: Path,
    output: Path, split: str, device: str,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "validation_metrics.json" if split == "validation" else output / "public_metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())
    spec = {"directory": output}
    export_binary(index_path, routing_centroids_path, output / "ivf.bin")
    split_arg = "val" if split == "validation" else "test"
    warmup, repeats = (5, 10) if split == "validation" else (20, 20)
    for nprobe in dataset["nprobes"]:
        point = output / "points" / f"n{nprobe:04d}"
        if (point / "route_timing.json").exists():
            continue
        command = [
            str(__import__("sys").executable),
            str(Path(__file__).resolve().parents[2] / "scripts/evaluate_ltr_router.py"),
            "--data", dataset["root"], "--fixed-index", str(index_path),
            "--model-family", "raw" if model_path is None else "raw_d",
            "--initial-centroids", str(routing_centroids_path),
            "--output", str(point), "--split", split_arg,
            "--device", device, "--batch-size", "64",
            "--max-nprobe", str(nprobe), "--warmup", str(warmup),
            "--repeats", str(repeats), "--metric", dataset["metric"],
        ]
        if model_path is not None:
            command += ["--model", str(model_path)]
        run_logged(command, point / "route.log")
    groups = [[n for n in dataset["nprobes"] if n <= 64]]
    groups += [[n] for n in dataset["nprobes"] if n > 64]
    for group in groups:
        nprobe = group[-1]
        batch = int(dataset["exact_batch"].get(str(nprobe), dataset["exact_batch"]["default"]))
        route_path = output / "points" / f"n{nprobe:04d}/routes.bin"
        output_csv = output / f"exact_{split_arg}_n{nprobe}.csv"
        run_dataset_exact(dataset, spec, group, route_path, output_csv, batch, device, split_arg)
    exact_rows = []
    for group in groups:
        exact_rows += read_csv(output / f"exact_{split_arg}_n{group[-1]}.csv")
    exact = {int(row["nprobe"]): row for row in exact_rows}
    curve = []
    for nprobe in dataset["nprobes"]:
        timing = json.loads((output / "points" / f"n{nprobe:04d}/route_timing.json").read_text())
        result = exact[nprobe]
        scan = next(row for row in timing["scan"] if int(row["nprobe"]) == nprobe)
        projection = float(timing["projection_seconds_for_cpp"])
        search = float(result["search_time"])
        total = projection + search
        curve.append({
            "nprobe": nprobe, "search_seconds": search,
            "route_compute_seconds": float(timing["route_compute_median_seconds"]),
            "route_write_seconds": float(timing["route_write_seconds"]),
            "projection_seconds": projection, "total_seconds": total,
            "total_qps": float(dataset["splits"][split]["rows"]) / total,
            "recall_at_100": float(result["Recall@100"]),
            "recall_at_10": float(result["Recall@10"]),
            "mean_scanned": float(scan["mean_scanned"]),
            "p95_scanned": float(scan["p95_scanned"]),
        })
    write_csv(output / f"{split}_curve.csv", curve)
    with np.load(index_path) as source:
        sizes = np.asarray(source["sizes"], dtype=np.int64)
        copies = (
            np.asarray(source["copy_targets"])
            if "copy_targets" in source.files else np.full(sizes.sum(), -1, dtype=np.int32)
        )
    metrics = {
        "model": str(model_path) if model_path else "raw",
        "routing_centroids": str(routing_centroids_path), "index": str(index_path),
        "metric": dataset["metric"], "normalize": False,
        "raw_query": str(Path(dataset["root"]) / f"query.{split_arg}.fbin"),
        "raw_base": str(Path(dataset["root"]) / "base.fbin"),
        "dedup": True, "overfetch": 2, "exact_repeat": 2,
        "copy_count": int((copies >= 0).sum()), "posting_total": int(sizes.sum()),
        "max_list_size": int(sizes.max()), "curve": curve,
        "query_count": int(dataset["splits"][split]["rows"]),
        "split": split,
    }
    write_json(metrics_path, metrics)
    return metrics


def anchor_points(curve: list[dict], anchors: list[float]) -> list[dict]:
    ordered = sorted(curve, key=lambda row: row["recall_at_100"])
    recalls = np.asarray([row["recall_at_100"] for row in ordered])
    qps = np.asarray([row["total_qps"] for row in ordered])
    points = []
    for anchor in anchors:
        covered = bool(recalls[0] <= anchor <= recalls[-1])
        points.append({
            "recall_at_100": anchor, "covered": covered,
            "total_qps": float(np.interp(anchor, recalls, qps)) if covered else None,
        })
    return points


def compare_metrics(before: dict, after: dict, anchors: list[float]) -> dict:
    left = anchor_points(before["curve"], anchors)
    right = anchor_points(after["curve"], anchors)
    if any(not point["covered"] for point in left + right):
        return {"before_points": left, "after_points": right,
                "mean_relative_qps_percent": None,
                "reason": "At least one frozen Recall anchor is uncovered"}
    gains = [100.0 * (new["total_qps"] / old["total_qps"] - 1.0)
             for new, old in zip(right, left)]
    return {"before_points": left, "after_points": right,
            "mean_relative_qps_percent": float(np.mean(gains))}
