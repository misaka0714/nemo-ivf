#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import torch

from ood_anns.compact_ivf import convert_dense_npz_to_csr
from ood_anns.entry_router import open_int32_matrix
from ood_anns.evaluation_pipeline import compare_metrics
from ood_anns.fbin import open_fbin, write_json
from ood_anns.navigation import ResidualProjector
from ood_anns.ltr_router import build_router
from ood_anns.query_driven_ivf import routing_scores
from scripts.query_driven_ivf_loop import export_binary, read_csv, write_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_engineering_v2"
FROZEN_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_v2"
OPT_BINARY = Path(os.environ.get(
    "NEMO_IVF_BINARY", PROJECT_ROOT / "cpp/build/test_joint_ivf_pipeline_opt"))
LABELS = ("N0_O0", "NQC_O0", "NQC_OMC_R1")
DEVICES = {"t2i1m": "cuda:4", "t2i10m": "cuda:5", "laion10m": "cuda:5"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_summary() -> dict:
    return json.loads((FROZEN_ROOT / "final_summary.json").read_text())


def state_record(summary: dict, dataset_key: str, label: str) -> dict:
    dataset = summary["datasets"][dataset_key]["config"]
    recorded = summary["datasets"][dataset_key]["seed42"]["states"][label]
    directory = FROZEN_ROOT / dataset_key / "seed42/states" / label
    manifest = json.loads((directory / "state.json").read_text())
    if manifest != recorded["manifest"] or manifest["dataset"] != dataset_key:
        raise RuntimeError(f"Frozen summary and state manifest differ: {dataset_key}/{label}")
    return {
        "key": dataset_key,
        "label": label,
        "dataset": dataset,
        "directory": directory,
        "manifest": manifest,
        "state_id": f"{dataset_key}/seed42/{label}",
    }


def states(summary: dict, dataset_key: str):
    for label in LABELS:
        yield state_record(summary, dataset_key, label)


def ensure_conversion(state: dict) -> dict:
    output = RUN_ROOT / state["key"] / state["label"] / "index"
    manifest_path = output / "manifest.json"
    manifest = state["manifest"]
    expected = {
        "state_id": state["state_id"],
        "format_version": 2,
        "source_index_sha256": manifest["index_sha256"],
        "model_sha256": manifest["model_sha256"],
        "routes_sha256": manifest["routes_sha256"],
        "routing_sha256": manifest["routing_sha256"],
        "metric": state["dataset"]["metric"],
    }
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        for key, value in expected.items():
            if saved.get(key) != value:
                raise RuntimeError(f"CSR cache key mismatch for {state['state_id']}: {key}")
        for key in ("csr_npz_sha256", "csr_bin_sha256", "dense_bin_sha256"):
            if saved[key] != sha256_file(Path(saved[key.replace('_sha256', '')])):
                raise RuntimeError(f"CSR cache content hash mismatch: {key}")
        return saved
    output.mkdir(parents=True, exist_ok=True)
    source = Path(manifest["index"])
    csr_npz = output / "ivf.csr.npz"
    csr_bin = output / "ivf.csr.bin"
    dense_bin = output / "ivf.dense.bin"
    started = time.perf_counter()
    stats = convert_dense_npz_to_csr(
        source, csr_npz, output_bin=csr_bin,
        routing_path=Path(manifest["routing_centroids"]), validate=True)
    conversion_seconds = time.perf_counter() - started
    export_binary(source, Path(manifest["routing_centroids"]), dense_bin)
    saved = {
        **expected,
        "source_manifest": str(state["directory"] / "state.json"),
        "source_index": str(source),
        "csr_npz": str(csr_npz),
        "csr_bin": str(csr_bin),
        "dense_bin": str(dense_bin),
        "csr_npz_sha256": sha256_file(csr_npz),
        "csr_bin_sha256": sha256_file(csr_bin),
        "dense_bin_sha256": sha256_file(dense_bin),
        "conversion_seconds": conversion_seconds,
        "stats": stats,
    }
    write_json(manifest_path, saved)
    return saved


def exact_batch(dataset: dict, nprobe: int) -> int:
    return int(dataset["exact_batch"].get(str(nprobe), dataset["exact_batch"]["default"]))


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed with exit {result.returncode}; see {log_path}")


def read_labels(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        rows, columns = struct.unpack("<IQ", handle.read(12))
        values = np.fromfile(handle, dtype="<i8")
    return values.reshape(rows, columns)


def compare_exact_outputs(reference_csv: Path, optimized_csv: Path,
                          reference_labels: Path, optimized_labels: Path) -> dict:
    reference = read_csv(reference_csv)
    optimized = read_csv(optimized_csv)
    for left, right in zip(reference, optimized):
        if int(left["nprobe"]) != int(right["nprobe"]):
            raise RuntimeError("nprobe rows are not aligned")
        for field in ("Recall@100", "Recall@10"):
            if float(left[field]) != float(right[field]):
                raise RuntimeError(f"Recall differs at nprobe={left['nprobe']}: {field}")
    nprobe = int(reference[0]["nprobe"])
    left = read_labels(reference_labels / f"n{nprobe}.bin")
    right = read_labels(optimized_labels / f"n{nprobe}.bin")
    if not np.array_equal(left, right):
        mismatches = int(np.any(left != right, axis=1).sum())
        raise RuntimeError(f"Deduplicated labels differ for {mismatches} queries")
    return {
        "nprobe": nprobe,
        "query_count": int(left.shape[0]),
        "labels_equal": True,
        "recall_equal": True,
        "reference_labels_sha256": sha256_file(reference_labels / f"n{nprobe}.bin"),
        "optimized_labels_sha256": sha256_file(optimized_labels / f"n{nprobe}.bin"),
    }


def profile_navigation(state: dict, nprobe: int, frozen_routes: Path,
                       output: Path, device: str, repeats: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "navigation_breakdown.json"
    if result_path.exists():
        return
    dataset = state["dataset"]
    manifest = state["manifest"]
    if manifest["model"] == "raw":
        raise ValueError("Navigation breakdown profiling expects the learned NQC state")
    centroids_np = np.load(manifest["routing_centroids"]).astype(np.float32)
    centroids = torch.from_numpy(centroids_np).to(device)
    projector = ResidualProjector(centroids_np.shape[1])
    model = build_router("raw_d", centroids, metric=dataset["metric"], projector=projector).to(device)
    checkpoint = torch.load(manifest["model"], map_location=device, weights_only=False)
    model.projector.load_state_dict(checkpoint["query_projector"])
    model.eval()
    queries = open_fbin(Path(dataset["root"]) / "query.val.fbin")
    stages = ("query_h2d", "projector", "cell_scoring", "topk", "indices_d2h")
    measurements = []
    routes = None
    for _ in range(repeats):
        totals = {name: 0.0 for name in stages}
        blocks = []
        with torch.inference_mode():
            for start in range(0, queries.shape[0], 64):
                torch.cuda.synchronize(device)
                mark = time.perf_counter()
                query = torch.from_numpy(np.asarray(queries[start:start + 64])).to(device)
                torch.cuda.synchronize(device)
                now = time.perf_counter(); totals["query_h2d"] += now - mark; mark = now
                projected = model.projector(query)
                torch.cuda.synchronize(device)
                now = time.perf_counter(); totals["projector"] += now - mark; mark = now
                scores = projected @ model.cell_weight.T + model.cell_bias
                torch.cuda.synchronize(device)
                now = time.perf_counter(); totals["cell_scoring"] += now - mark; mark = now
                indices = scores.topk(nprobe, dim=1, largest=True).indices
                torch.cuda.synchronize(device)
                now = time.perf_counter(); totals["topk"] += now - mark; mark = now
                blocks.append(indices.cpu().numpy())
                torch.cuda.synchronize(device)
                now = time.perf_counter(); totals["indices_d2h"] += now - mark
        measurements.append(totals)
        routes = np.concatenate(blocks).astype(np.int32)
    frozen = np.asarray(open_int32_matrix(frozen_routes)[:, :nprobe])
    if not np.array_equal(routes, frozen):
        raise RuntimeError(f"Fresh navigation routes differ from frozen routes at nprobe={nprobe}")
    write_json(result_path, {
        "state_id": state["state_id"], "nprobe": nprobe,
        "query_count": int(queries.shape[0]), "batch_size": 64,
        "repeats": repeats, "diagnostic_only": True,
        "median_seconds": {name: float(np.median([m[name] for m in measurements])) for name in stages},
        "all_seconds": measurements,
        "routes_equal_frozen": True,
    })


def profile_dataset(summary: dict, dataset_key: str, device: str, repeats: int) -> None:
    state = state_record(summary, dataset_key, "NQC_OMC_R1")
    conversion = ensure_conversion(state)
    dataset = state["dataset"]
    root = Path(dataset["root"])
    output = RUN_ROOT / dataset_key / state["label"] / "profile"
    nprobes = [16, 64, 256] + ([1024] if dataset_key.startswith("t2i") else [])
    for nprobe in nprobes:
        frozen_routes = state["directory"] / f"evaluation/points/n{nprobe:04d}/routes.bin"
        point = output / f"n{nprobe:04d}"
        implementations = (
            ("reference_dense", "dense_bin"),
            ("csr", "csr_bin"),
            ("csr_open_hash", "csr_bin"),
        )
        for implementation, index_key in implementations:
            destination = point / implementation
            csv_path = destination / "exact.csv"
            labels = destination / "labels"
            timers = destination / "backend_timers.json"
            if not csv_path.exists():
                command = [
                    str(OPT_BINARY), "--index", conversion[index_key],
                    "--base_data_path", str(root / "base.fbin"),
                    "--query_path", str(root / "query.val.fbin"),
                    "--raw_query_path", str(root / "query.val.fbin"),
                    "--gt_path", str(root / "query.val.gt.bin"),
                    "--output", str(csv_path), "--nprobe", str(nprobe),
                    "--preassigned_path", str(frozen_routes),
                    "--device", device.split(":")[-1], "--dist", dataset["metric"],
                    "--dedup", "--overfetch", "2", "--repeat", str(repeats),
                    "--query_batch", str(exact_batch(dataset, nprobe)),
                    "--projection_seconds", "0", "--labels_dir", str(labels),
                    "--timers_path", str(timers),
                ]
                if implementation == "csr_open_hash":
                    command += ["--dedup_impl", "open_hash"]
                run_logged(command, destination / "exact.log")
        for implementation in ("csr", "csr_open_hash"):
            equivalence = compare_exact_outputs(
                point / "reference_dense/exact.csv", point / f"{implementation}/exact.csv",
                point / "reference_dense/labels", point / f"{implementation}/labels")
            write_json(point / f"equivalence_{implementation}.json", equivalence)
        profile_navigation(state, nprobe, frozen_routes, point, device, repeats=3)


def verify_manifest(saved: dict, expected: dict) -> None:
    for key, value in expected.items():
        if key == "split" and key not in saved and value == "validation":
            continue
        if saved.get(key) != value:
            raise RuntimeError(f"Engineering cache mismatch for {key}: {saved.get(key)} != {value}")


def curve_directory(state: dict, implementation: str, split: str) -> Path:
    return RUN_ROOT / state["key"] / state["label"] / ("curves" if split == "validation" else "public") / implementation


def ensure_routes(state: dict, conversion: dict, implementation: str,
                  nprobe: int, device: str, split: str = "validation") -> Path:
    dataset = state["dataset"]
    manifest = state["manifest"]
    curve_dir = curve_directory(state, implementation, split)
    output = curve_dir / f"points/n{nprobe:04d}"
    timing_path = output / "route_timing.json"
    run_manifest_path = output / "run_manifest.json"
    split_directory = "evaluation" if split == "validation" else "public"
    split_arg = "val" if split == "validation" else "test"
    warmup, repeats = (5, 10) if split == "validation" else (20, 20)
    frozen_routes = state["directory"] / f"{split_directory}/points/n{nprobe:04d}/routes.bin"
    expected = {
        "state_id": state["state_id"], "implementation": implementation, "split": split,
        "nprobe": nprobe, "metric": dataset["metric"], "batch_size": 64,
        "warmup": warmup, "repeats": repeats,
        "model_sha256": manifest["model_sha256"],
        "routing_sha256": manifest["routing_sha256"],
        "frozen_routes_sha256": sha256_file(frozen_routes),
    }
    if timing_path.exists():
        saved = json.loads(run_manifest_path.read_text())
        verify_manifest(saved, expected)
        if sha256_file(output / "routes.bin") != expected["frozen_routes_sha256"]:
            raise RuntimeError("Fresh and frozen route hashes differ")
        return timing_path
    output.mkdir(parents=True, exist_ok=True)
    fixed_index = conversion["csr_npz"] if implementation == "optimized" else manifest["index"]
    command = [
        str(os.sys.executable), str(PROJECT_ROOT / "scripts/evaluate_ltr_router.py"),
        "--data", dataset["root"], "--fixed-index", fixed_index,
        "--model-family", "raw" if manifest["model"] == "raw" else "raw_d",
        "--initial-centroids", manifest["routing_centroids"],
        "--output", str(output), "--split", split_arg, "--device", device,
        "--batch-size", "64", "--max-nprobe", str(nprobe),
        "--warmup", str(warmup), "--repeats", str(repeats), "--metric", dataset["metric"],
    ]
    if manifest["model"] != "raw":
        command += ["--model", manifest["model"]]
    run_logged(command, output / "route.log")
    if not np.array_equal(open_int32_matrix(output / "routes.bin"), open_int32_matrix(frozen_routes)):
        raise RuntimeError(f"Fresh routes differ from frozen routes: {state['state_id']} n{nprobe}")
    write_json(run_manifest_path, expected)
    return timing_path


def exact_groups(dataset: dict) -> list[list[int]]:
    return [[n for n in dataset["nprobes"] if n <= 64]] + [
        [n] for n in dataset["nprobes"] if n > 64]


def ensure_exact_group(state: dict, conversion: dict, implementation: str,
                       group: list[int], device: str, split: str = "validation") -> None:
    dataset = state["dataset"]
    nprobe = group[-1]
    split_arg = "val" if split == "validation" else "test"
    curve_dir = curve_directory(state, implementation, split)
    timing_path = ensure_routes(state, conversion, implementation, nprobe, device, split)
    route_timing = json.loads(timing_path.read_text())
    output_csv = curve_dir / f"exact_{split_arg}_n{nprobe}.csv"
    group_manifest_path = curve_dir / f"exact_{split_arg}_n{nprobe}.json"
    index_key = "csr_bin" if implementation == "optimized" else "dense_bin"
    dedup_impl = "open_hash" if implementation == "optimized" else "unordered"
    expected = {
        "state_id": state["state_id"], "implementation": implementation, "split": split,
        "nprobes": group, "index_sha256": conversion[f"{index_key}_sha256"],
        "routes_sha256": sha256_file(timing_path.parent / "routes.bin"),
        "metric": dataset["metric"], "batch": exact_batch(dataset, nprobe),
        "repeat": 2, "dedup_impl": dedup_impl,
        "binary_sha256": sha256_file(OPT_BINARY),
    }
    if output_csv.exists():
        verify_manifest(json.loads(group_manifest_path.read_text()), expected)
        return
    root = Path(dataset["root"])
    labels_dir = curve_dir / "labels"
    command = [
        str(OPT_BINARY), "--index", conversion[index_key],
        "--base_data_path", str(root / "base.fbin"),
        "--query_path", str(root / f"query.{split_arg}.fbin"),
        "--raw_query_path", str(root / f"query.{split_arg}.fbin"),
        "--gt_path", str(root / f"query.{split_arg}.gt.bin"),
        "--output", str(output_csv), "--nprobe", *[str(n) for n in group],
        "--preassigned_path", str(timing_path.parent / "routes.bin"),
        "--device", device.split(":")[-1], "--dist", dataset["metric"],
        "--dedup", "--dedup_impl", dedup_impl, "--overfetch", "2",
        "--repeat", "2", "--query_batch", str(exact_batch(dataset, nprobe)),
        "--projection_seconds", str(route_timing["projection_seconds_for_cpp"]),
        "--labels_dir", str(labels_dir),
        "--timers_path", str(curve_dir / f"exact_{split_arg}_n{nprobe}.backend_timers.json"),
    ]
    run_logged(command, curve_dir / f"exact_{split_arg}_n{nprobe}.log")
    write_json(group_manifest_path, expected)


def ensure_curve(state: dict, conversion: dict, implementation: str, device: str,
                 split: str = "validation") -> dict:
    dataset = state["dataset"]
    split_arg = "val" if split == "validation" else "test"
    curve_dir = curve_directory(state, implementation, split)
    metrics_path = curve_dir / f"{split}_metrics.json"
    expected = {
        "state_id": state["state_id"], "implementation": implementation, "split": split,
        "format": "csr_v2" if implementation == "optimized" else "dense_v1",
        "dedup_impl": "open_hash" if implementation == "optimized" else "unordered",
        "index_sha256": conversion["csr_bin_sha256" if implementation == "optimized" else "dense_bin_sha256"],
    }
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        verify_manifest(metrics["engineering"], expected)
        return metrics
    for nprobe in dataset["nprobes"]:
        ensure_routes(state, conversion, implementation, nprobe, device, split)
    for group in exact_groups(dataset):
        ensure_exact_group(state, conversion, implementation, group, device, split)
    exact = {}
    for group in exact_groups(dataset):
        for row in read_csv(curve_dir / f"exact_{split_arg}_n{group[-1]}.csv"):
            exact[int(row["nprobe"])] = row
    with np.load(conversion["csr_npz"]) as source:
        sizes = np.diff(source["offsets"]).astype(np.int64)
        copies = np.asarray(source["copy_targets"])
    curve = []
    for nprobe in dataset["nprobes"]:
        timing = json.loads((curve_dir / f"points/n{nprobe:04d}/route_timing.json").read_text())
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
    write_csv(curve_dir / f"{split}_curve.csv", curve)
    metrics = {
        "state_id": state["state_id"], "split": split,
        "query_count": int(dataset["splits"][split]["rows"]),
        "metric": dataset["metric"], "normalize": False,
        "dedup": True, "overfetch": 2, "exact_repeat": 2,
        "copy_count": int((copies >= 0).sum()), "posting_total": int(sizes.sum()),
        "max_list_size": int(sizes.max()), "curve": curve,
        "engineering": expected,
    }
    write_json(metrics_path, metrics)
    return metrics


def compare_curves(state: dict) -> dict:
    root = RUN_ROOT / state["key"] / state["label"] / "curves"
    reference = json.loads((root / "reference/validation_metrics.json").read_text())
    optimized = json.loads((root / "optimized/validation_metrics.json").read_text())
    results = []
    for left, right in zip(reference["curve"], optimized["curve"]):
        nprobe = int(left["nprobe"])
        if nprobe != int(right["nprobe"]):
            raise RuntimeError("Formal curve nprobe mismatch")
        for field in ("recall_at_100", "recall_at_10", "mean_scanned", "p95_scanned"):
            if left[field] != right[field]:
                raise RuntimeError(f"Formal {field} differs: {state['state_id']} n{nprobe}")
        reference_labels = root / f"reference/labels/n{nprobe}.bin"
        optimized_labels = root / f"optimized/labels/n{nprobe}.bin"
        if not np.array_equal(read_labels(reference_labels), read_labels(optimized_labels)):
            raise RuntimeError(f"Formal labels differ: {state['state_id']} n{nprobe}")
        results.append({
            "nprobe": nprobe, "labels_equal": True, "recall_equal": True,
            "scan_equal": True,
            "reference_labels_sha256": sha256_file(reference_labels),
            "optimized_labels_sha256": sha256_file(optimized_labels),
        })
    summary = {"state_id": state["state_id"], "points": results, "all_equal": True}
    write_json(root / "equivalence.json", summary)
    return summary


def evaluate_dataset(summary: dict, dataset_key: str, device: str) -> None:
    order = {
        "N0_O0": ("reference", "optimized"),
        "NQC_O0": ("optimized", "reference"),
        "NQC_OMC_R1": ("reference", "optimized"),
    }
    for state in states(summary, dataset_key):
        conversion = ensure_conversion(state)
        for implementation in order[state["label"]]:
            ensure_curve(state, conversion, implementation, device)
            print({"curve": state["state_id"], "implementation": implementation}, flush=True)
        compare_curves(state)


def evaluate_external(summary: dict, dataset_key: str, device: str, split: str = "validation") -> None:
    from ood_anns.external_baseline import evaluate_external_baselines
    output = RUN_ROOT / dataset_key / "external" / split
    if (output / "metrics.json").exists():
        saved = json.loads((output / "metrics.json").read_text())
        if saved["device"] != device or saved["metric"] != summary["datasets"][dataset_key]["config"]["metric"]:
            raise RuntimeError("External baseline cache configuration differs")
        return
    dataset = summary["datasets"][dataset_key]["config"]
    evaluate_external_baselines(dataset, dataset_key, split, device, output)


def evaluate_public_dataset(summary: dict, dataset_key: str, device: str) -> None:
    for state in states(summary, dataset_key):
        conversion = ensure_conversion(state)
        metrics = ensure_curve(state, conversion, "optimized", device, "public")
        frozen = json.loads((state["directory"] / "public/public_metrics.json").read_text())
        for current, reference in zip(metrics["curve"], frozen["curve"]):
            if int(current["nprobe"]) != int(reference["nprobe"]):
                raise RuntimeError("Public nprobe mismatch")
            for field in ("recall_at_100", "recall_at_10", "mean_scanned", "p95_scanned"):
                if current[field] != reference[field]:
                    raise RuntimeError(f"Public {field} differs from frozen state: {state['state_id']}")
        write_json(curve_directory(state, "optimized", "public") / "frozen_confirmation.json", {
            "state_id": state["state_id"], "routes_equal": True,
            "recall_equal": True, "scan_equal": True,
            "semantics": "frozen confirmation, not an untouched holdout",
        })
        print({"public": state["state_id"], "implementation": "optimized"}, flush=True)
    evaluate_external(summary, dataset_key, device, "public")


def external_curve(path: Path) -> dict:
    source = json.loads(path.read_text())
    return {"curve": [{
        "recall_at_100": point["Recall@100"], "total_qps": point["QPS"],
        "nprobe": point["nprobe"], "L": point["L"],
    } for point in source["curve"]]}


def summarize_results(summary: dict) -> None:
    results = {"datasets": {}}
    for dataset_key in DEVICES:
        dataset = summary["datasets"][dataset_key]["config"]
        anchors = dataset["validation_anchors"]["values"]
        root = RUN_ROOT / dataset_key
        curves = {}
        state_results = {}
        for state in states(summary, dataset_key):
            label = state["label"]
            conversion = json.loads((root / label / "index/manifest.json").read_text())
            for implementation in ("reference", "optimized"):
                metrics = json.loads((root / label / "curves" / implementation / "validation_metrics.json").read_text())
                curves[(label, implementation)] = {"curve": metrics["curve"]}
            engineering = compare_metrics(
                curves[(label, "reference")], curves[(label, "optimized")], anchors)
            state_results[label] = {
                "optimized_over_reference": engineering,
                "storage": conversion["stats"],
                "equivalence": json.loads((root / label / "curves/equivalence.json").read_text()),
            }
        algorithm = {}
        for implementation in ("reference", "optimized"):
            raw = curves[("N0_O0", implementation)]
            navigation = curves[("NQC_O0", implementation)]
            full = curves[("NQC_OMC_R1", implementation)]
            algorithm[implementation] = {
                "navigation_over_raw": compare_metrics(raw, navigation, anchors),
                "full_over_raw": compare_metrics(raw, full, anchors),
                "full_over_navigation": compare_metrics(navigation, full, anchors),
            }
        external = {}
        external_root = root / "external/validation"
        for name in json.loads((external_root / "metrics.json").read_text())["baselines"]:
            baseline = external_curve(external_root / name / "metrics.json")
            external[name] = {
                "curve": baseline["curve"],
                "optimized_full_over_baseline": compare_metrics(
                    baseline, curves[("NQC_OMC_R1", "optimized")], anchors),
            }
        public = None
        public_external_root = root / "external/public"
        if (public_external_root / "metrics.json").exists():
            public_anchors = dataset["public_anchors"]["values"]
            public_curves = {}
            for label in LABELS:
                metrics = json.loads((root / label / "public/optimized/public_metrics.json").read_text())
                public_curves[label] = {"curve": metrics["curve"]}
            raw = public_curves["N0_O0"]
            navigation = public_curves["NQC_O0"]
            full = public_curves["NQC_OMC_R1"]
            public_external = {}
            for name in json.loads((public_external_root / "metrics.json").read_text())["baselines"]:
                baseline = external_curve(public_external_root / name / "metrics.json")
                public_external[name] = {
                    "curve": baseline["curve"],
                    "optimized_full_over_baseline": compare_metrics(baseline, full, public_anchors),
                }
            public = {
                "semantics": "frozen confirmation, not an untouched holdout",
                "algorithm_optimized_backend": {
                    "navigation_over_raw": compare_metrics(raw, navigation, public_anchors),
                    "full_over_raw": compare_metrics(raw, full, public_anchors),
                    "full_over_navigation": compare_metrics(navigation, full, public_anchors),
                },
                "external": public_external,
            }
        profile = {}
        profile_root = root / "NQC_OMC_R1/profile"
        for point_dir in sorted(profile_root.glob("n*")):
            reference = json.loads((point_dir / "reference_dense/backend_timers.json").read_text())
            optimized = json.loads((point_dir / "csr_open_hash/backend_timers.json").read_text())
            before = reference["points"][0]
            after = optimized["points"][0]
            p = before["cpu_dedup_seconds"] / before["search_seconds"]
            b = before["cpu_dedup_seconds"] / after["cpu_dedup_seconds"]
            navigation = json.loads((point_dir / "navigation_breakdown.json").read_text())["median_seconds"]
            navigation_total = sum(navigation.values())
            profile[str(point_dir.name)] = {
                "reference": before, "optimized": after,
                "dedup_speedup": b,
                "measured_exact_speedup": before["search_seconds"] / after["search_seconds"],
                "ideal_exact_speedup_eliminating_dedup": 1.0 / (1.0 - p),
                "amdahl_speedup_with_measured_dedup_gain": 1.0 / ((1.0 - p) + p / b),
                "estimated_end_to_end_speedup_with_diagnostic_navigation":
                    (before["search_seconds"] + navigation_total) / (after["search_seconds"] + navigation_total),
                "navigation_diagnostic_seconds": navigation,
                "startup": {
                    "reference": {key: reference[key] for key in (
                        "index_read_seconds", "data_read_seconds", "cpu_build_seconds",
                        "gpu_clone_seconds", "estimated_cpu_index_bytes", "base_vector_bytes",
                        "gpu_free_before_clone_bytes", "gpu_free_after_clone_bytes",
                        "gpu_free_after_search_bytes", "host_peak_rss_kib")},
                    "csr": {key: optimized[key] for key in (
                        "index_read_seconds", "data_read_seconds", "cpu_build_seconds",
                        "gpu_clone_seconds", "estimated_cpu_index_bytes", "base_vector_bytes",
                        "gpu_free_before_clone_bytes", "gpu_free_after_clone_bytes",
                        "gpu_free_after_search_bytes", "host_peak_rss_kib")},
                },
            }
        results["datasets"][dataset_key] = {
            "states": state_results,
            "algorithm_same_backend": algorithm,
            "external": external,
            "public": public,
            "profile": profile,
        }
    write_json(RUN_ROOT / "final_results.json", results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["convert", "profile", "evaluate", "external", "public", "summarize"])
    parser.add_argument("--dataset", choices=list(DEVICES))
    parser.add_argument("--device")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    keys = (args.dataset,) if args.dataset else tuple(DEVICES)
    if args.device and len(keys) != 1:
        raise ValueError("--device requires --dataset")
    summary = load_summary()
    for key in keys:
        device = args.device or DEVICES[key]
        if args.action == "convert":
            for state in states(summary, key):
                saved = ensure_conversion(state)
                print({"converted": key, "state": state["label"],
                       "csr_npz_bytes": saved["stats"]["csr_npz_bytes"],
                       "csr_bin_bytes": saved["stats"]["csr_bin_bytes"]}, flush=True)
        elif args.action == "profile":
            profile_dataset(summary, key, device, args.repeat)
            print({"profiled": key, "device": device}, flush=True)
        elif args.action == "evaluate":
            evaluate_dataset(summary, key, device)
        elif args.action == "external":
            evaluate_external(summary, key, device)
            print({"external": key, "device": device}, flush=True)
        elif args.action == "public":
            evaluate_public_dataset(summary, key, device)
            print({"public_external": key, "device": device}, flush=True)
        elif args.action == "summarize":
            summarize_results(summary)
            print({"summary": str(RUN_ROOT / "final_results.json")}, flush=True)


if __name__ == "__main__":
    main()
