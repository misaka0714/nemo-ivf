#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ood_anns.entry_router import open_int32_matrix
from ood_anns.evaluation_pipeline import anchor_points
from ood_anns.external_baseline import _BASELINES, _CORAL_BUILD, _CORAL_EVALUATION, _CORAL_INDEXES, _CORAL_LOGS, _SEARCH_BINARY, _read_search_csv
from ood_anns.fbin import FBIN_HEADER, open_fbin, write_int32_matrix, write_json
from scripts.query_driven_ivf_loop import read_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "runs/mechanism_validation/structure"
OPT_BINARY = PROJECT_ROOT / "third_party/CORAL/build/tests/test_joint_ivf_pipeline_opt"


def dataset_config(key: str) -> dict:
    if key == "webvid25m":
        return json.loads((PROJECT_ROOT / "configs/query_driven_ivf/webvid.json").read_text())
    summary = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/final_summary.json").read_text())
    return summary["datasets"][key]["config"]


def run_logged(command: list[str], log: Path, environment: dict | None = None,
               cwd: Path = PROJECT_ROOT) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=cwd, env=environment,
                                stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f"Command failed with exit {result.returncode}; see {log}")
    return elapsed


def make_prefix(key: str, rows: int) -> dict:
    dataset = dataset_config(key)
    root = Path(dataset["root"])
    query_path = root / dataset["splits"]["validation"]["query"]
    gt_path = root / dataset["splits"]["validation"]["gt"]
    directory = OUTPUT / key / f"batch{rows}/inputs"
    directory.mkdir(parents=True, exist_ok=True)
    output_query = directory / "query.val.fbin"
    output_gt = directory / "query.val.gt.bin"
    if not output_query.exists():
        queries = open_fbin(query_path)
        if queries.shape[0] < rows:
            raise ValueError(f"Insufficient queries: {key}/{rows}")
        with output_query.open("wb") as handle:
            handle.write(FBIN_HEADER.pack(rows, queries.shape[1]))
            handle.write(np.asarray(queries[:rows], dtype="<f4").tobytes())
    if not output_gt.exists():
        gt = open_int32_matrix(gt_path)
        write_int32_matrix(output_gt, np.asarray(gt[:rows], dtype=np.int32))
    base_link = directory / "base.fbin"
    if not base_link.exists():
        base_link.symlink_to(root / dataset["base"]["path"])
    return {"data": directory, "query": output_query, "gt": output_gt,
            "base": base_link, "rows": rows}


def ours_point(key: str, rows: int) -> dict:
    dataset = dataset_config(key)
    inputs = make_prefix(key, rows)
    engineering = PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "NQC_OMC_R1"
    conversion = json.loads((engineering / "index/manifest.json").read_text())
    manifest = json.loads((PROJECT_ROOT / "runs/query_driven_ivf" / key / "seed42/states/NQC_OMC_R1/state.json").read_text())
    output = OUTPUT / key / f"batch{rows}/ours"
    route_output = output / "route"
    route_timing_path = route_output / "route_timing.json"
    if not route_timing_path.exists():
        run_logged([
            str(os.sys.executable), str(PROJECT_ROOT / "scripts/evaluate_ltr_router.py"),
            "--data", str(inputs["data"]), "--fixed-index", conversion["csr_npz"],
            "--model-family", "raw_d", "--initial-centroids", manifest["routing_centroids"],
            "--model", manifest["model"], "--output", str(route_output),
            "--split", "val", "--device", "cuda:5", "--batch-size", "64",
            "--max-nprobe", "64", "--warmup", "1", "--repeats", "2",
            "--metric", dataset["metric"],
        ], route_output / "route.log")
    route = json.loads(route_timing_path.read_text())
    if route["warmup"] != 1 or route["repeats"] != 2 or route["query_count"] != rows:
        raise RuntimeError("Unexpected route protocol")
    exact_csv = output / "exact.csv"
    timers_path = output / "backend_timers.json"
    if not timers_path.exists():
        run_logged([
            str(OPT_BINARY), "--index", conversion["csr_bin"],
            "--base_data_path", str(inputs["base"]),
            "--query_path", str(inputs["query"]), "--raw_query_path", str(inputs["query"]),
            "--gt_path", str(inputs["gt"]), "--output", str(exact_csv),
            "--nprobe", "64", "--preassigned_path", str(route_output / "routes.bin"),
            "--device", "5", "--dist", dataset["metric"], "--dedup",
            "--dedup_impl", "open_hash", "--overfetch", "2", "--repeat", "2",
            "--query_batch", str(rows), "--projection_seconds", str(route["projection_seconds_for_cpp"]),
            "--timers_path", str(timers_path),
        ], output / "exact.log")
    timers = json.loads(timers_path.read_text())
    point = timers["points"][0]
    result = read_csv(exact_csv)[0]
    total = route["projection_seconds_for_cpp"] + float(result["search_time"])
    return {
        "system": "NQC+OMC R1 optimized", "rows": rows,
        "actual_request_batch": rows, "total_query_count": rows,
        "navigation_microbatch": 64, "exact_query_batch": rows,
        "warmup": 1, "repeat": 2,
        "route_seconds": route["projection_seconds_for_cpp"],
        "route_compute_values": route["route_compute_all_seconds"],
        "route_write_seconds": route["route_write_seconds"],
        "exact_seconds": float(result["search_time"]),
        "exact_values": point["search_all_seconds"],
        "faiss_call_seconds": point["faiss_call_seconds"],
        "dedup_seconds": point["cpu_dedup_seconds"],
        "recall_at_100": float(result["Recall@100"]),
        "qps": rows / total, "total_seconds": total,
        "timing_boundary": "route compute + route file write + FAISS exact + CPU dedup",
        "index_read_seconds": timers["index_read_seconds"],
        "cpu_build_seconds": timers["cpu_build_seconds"],
        "gpu_clone_seconds": timers["gpu_clone_seconds"],
    }


def coral_point(key: str, rows: int) -> dict:
    dataset = dataset_config(key)
    inputs = make_prefix(key, rows)
    name, coral_dataset, config_path = _BASELINES[key][0]
    if name != "coral":
        raise RuntimeError("Expected CORAL baseline")
    external_path = PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "external/validation/coral/metrics.json"
    external = json.loads(external_path.read_text())
    selected = min(external["curve"], key=lambda point: abs(point["Recall@100"] - 0.90))
    index_path = _CORAL_INDEXES / f"{coral_dataset}_{dataset['metric']}_32_100.0_1"
    records = []
    for label in ("warmup", "repeat1", "repeat2"):
        output = OUTPUT / key / f"batch{rows}/coral/{label}"
        output.mkdir(parents=True, exist_ok=True)
        csv_path = output / f"{index_path.name}.csv"
        backend_log = output / "backend.log"
        command = [
            str(_SEARCH_BINARY), "--data_type", "float", "--dist", dataset["metric"],
            "--base_data_path", str(inputs["base"]), "--dataset", coral_dataset,
            "--recall_thres", "100", "--query_path", str(inputs["query"]),
            "--gt_path", str(inputs["gt"]), "--L", str(selected["L"]), "--k", "100",
            "--max_degree", "32", "--query_thres", "100.0", "--CE", "1",
            "--config_file", str(config_path),
            "--res_file", os.path.relpath(output, _CORAL_EVALUATION),
            "--log_file", os.path.relpath(backend_log, _CORAL_LOGS),
        ]
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "5"
        wall = run_logged(command, output / "search.log", environment, cwd=_CORAL_BUILD)
        row = _read_search_csv(csv_path, (selected["L"],))[0]
        records.append({"label": label, "QPS": float(row["QPS"]),
                        "Recall@100": float(row["Recall@100"]),
                        "avg_hops": float(row["avg_hops"]), "wall_seconds": wall})
    measured = records[1:]
    return {
        "system": "CORAL official", "rows": rows,
        "actual_request_batch": min(4096, rows), "total_query_count": rows,
        "L": selected["L"], "warmup_calls": 1, "repeat": 2,
        "qps_values": [record["QPS"] for record in measured],
        "qps": float(np.mean([record["QPS"] for record in measured])),
        "recall_values": [record["Recall@100"] for record in measured],
        "avg_hops": float(np.mean([record["avg_hops"] for record in measured])),
        "wall_seconds_including_initialization": [record["wall_seconds"] for record in records],
        "timing_boundary": "official GPU event around graph search plus hop D2H; excludes query H2D and result D2H",
        "records": records,
    }


def existing_structure(key: str) -> dict:
    root = PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key
    full = json.loads((root / "NQC_OMC_R1/curves/optimized/validation_metrics.json").read_text())
    coral = json.loads((root / "external/validation/coral/metrics.json").read_text())
    selected = min(coral["curve"], key=lambda point: abs(point["Recall@100"] - 0.90))
    interpolated = anchor_points(full["curve"], [selected["Recall@100"]])[0]
    return {
        "full_state": "NQC+OMC R1 optimized", "coral_point": selected,
        "full_at_coral_recall": interpolated,
        "distance_event_count_available": False,
        "distance_event_reason": "The installed CORAL kernel exposes hops but not an exact distance-event count; no proxy is presented as an exact distance count.",
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for key in ("webvid25m", "laion10m"):
        results[key] = {
            "structure": existing_structure(key),
            "batch": {str(rows): {"ours": ours_point(key, rows), "coral": coral_point(key, rows)}
                      for rows in (64, 4096)},
        }
        print({"structure_batch": key}, flush=True)
    write_json(OUTPUT / "summary.json", results)
    rows = []
    for key, record in results.items():
        for batch, systems in record["batch"].items():
            for system, values in systems.items():
                rows.append({"dataset": key, "batch": batch, "system": system,
                             "qps": values["qps"],
                             "recall_at_100": values.get("recall_at_100", values.get("recall_values")),
                             "actual_request_batch": values["actual_request_batch"],
                             "total_query_count": values["total_query_count"]})
    with (OUTPUT / "batch.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, (key, record) in zip(axes, results.items()):
        for system, label, marker in (("ours", "NQC+OMC total QPS", "o"), ("coral", "CORAL official QPS", "s")):
            batches = [64, 4096]
            qps = [record["batch"][str(batch)][system]["qps"] for batch in batches]
            normalized = [value / qps[-1] for value in qps]
            ax.plot(batches, normalized, marker=marker, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 4096], ["64", "4096"])
        ax.set_ylim(0, 1.2)
        ax.set_title(key)
        ax.set_xlabel("total queries = request batch")
        ax.set_ylabel("QPS / QPS at 4096")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.savefig(OUTPUT / "batch_sensitivity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
