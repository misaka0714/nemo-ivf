"""Re-evaluate the supported CORAL baselines with their existing indexes.

This module deliberately has no index-building or training path.  It invokes only
CORAL's official ``test_search_pipeline`` binary and derives metrics exclusively
from the CSV produced by that invocation.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CORAL_ROOT = Path(os.environ.get("CORAL_ROOT", _PROJECT_ROOT / "third_party" / "CORAL"))
_CORAL_BUILD = _CORAL_ROOT / "build"
_CORAL_EVALUATION = _CORAL_ROOT / "evaluation"
_CORAL_LOGS = _CORAL_ROOT / "logs"
_CORAL_INDEXES = _CORAL_ROOT / "indexes"
_SEARCH_BINARY = _CORAL_BUILD / "tests" / "test_search_pipeline"

_T2I_L_BY_NPROBE = {
    1: 100,
    2: 128,
    4: 160,
    8: 192,
    16: 256,
    32: 320,
    64: 384,
    128: 448,
    256: 512,
    512: 640,
    1024: 768,
}

# The LAION grid follows the raw-IP CORAL search log.  The final two historical
# LAION search points are not used because datasets.json stops at nprobe=256.
_L_BY_NPROBE = {
    "t2i1m": _T2I_L_BY_NPROBE,
    "t2i10m": _T2I_L_BY_NPROBE,
    "laion10m": {
        1: 100,
        2: 128,
        4: 160,
        8: 200,
        16: 256,
        32: 320,
        64: 400,
        128: 512,
        256: 640,
    },
}
_L_BY_NPROBE["webvid25m"] = _L_BY_NPROBE["laion10m"]

_BASELINES = {
    "t2i1m": (
        (
            "coral",
            "t2i-1M-coral",
            _PROJECT_ROOT / "configs" / "coral_t2i_1m_full_aux.json",
        ),
        (
            "coral-skip2",
            "t2i-1M-coral-skip2",
            _PROJECT_ROOT / "configs" / "coral_t2i_1m_full_aux.json",
        ),
    ),
    "t2i10m": (
        (
            "coral",
            "t2i-10M-coral",
            _PROJECT_ROOT / "configs" / "coral_t2i_10m_full_aux.json",
        ),
        (
            "coral-skip2",
            "t2i-10M-coral-skip2",
            _PROJECT_ROOT / "configs" / "coral_t2i_10m_full_aux.json",
        ),
    ),
    "laion10m": (
        (
            "coral",
            "laion-10M-coral-raw-ip-g5",
            _PROJECT_ROOT / "configs" / "laion_raw_ip_coral.json",
        ),
    ),
    "webvid25m": (
        (
            "coral",
            "webvid-2.5M-coral",
            _PROJECT_ROOT / "configs" / "coral_webvid_2_5m.json",
        ),
    ),
}

_EXPECTED_METRIC = {"t2i1m": "l2", "t2i10m": "l2", "laion10m": "ip", "webvid25m": "ip"}
_INDEX_FILES = (
    "graph.part0.data",
    "graph.part0.idx",
    "graph.part0.append",
    "graph.search_start_ids",
)


def _cuda_visible_device(device: str) -> str:
    value = device.strip()
    if value.startswith("cuda:"):
        value = value[5:]
    if not value.isdigit():
        raise ValueError(f"device must be a CUDA index or 'cuda:N', got {device!r}")
    return str(int(value))


def _dataset_paths(dataset: dict, dataset_key: str, split: str) -> dict[str, Any]:
    if dataset_key not in _BASELINES:
        supported = ", ".join(sorted(_BASELINES))
        raise ValueError(f"Unsupported dataset_key {dataset_key!r}; expected one of: {supported}")
    if split not in {"validation", "public"}:
        raise ValueError(f"split must be 'validation' or 'public', got {split!r}")
    if not isinstance(dataset, dict):
        raise TypeError("dataset must be a dictionary from configs/query_driven_ivf/datasets.json")

    metric = dataset.get("metric")
    if metric != _EXPECTED_METRIC[dataset_key]:
        raise ValueError(
            f"{dataset_key} requires metric={_EXPECTED_METRIC[dataset_key]!r}, got {metric!r}"
        )
    if dataset.get("normalize") is not False:
        raise ValueError("External baseline evaluation requires normalize=false")

    try:
        root = Path(dataset["root"]).expanduser().resolve()
        base = root / dataset["base"]["path"]
        split_spec = dataset["splits"][split]
        query = root / split_spec["query"]
        ground_truth = root / split_spec["gt"]
        nprobes = tuple(dataset["nprobes"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete dataset specification for {dataset_key}/{split}") from exc
    if not nprobes:
        raise ValueError("dataset['nprobes'] must not be empty")

    mapping = _L_BY_NPROBE[dataset_key]
    unsupported = [nprobe for nprobe in nprobes if nprobe not in mapping]
    if unsupported:
        raise ValueError(f"No external L mapping for {dataset_key} nprobes: {unsupported}")
    l_grid = tuple(mapping[nprobe] for nprobe in nprobes)
    return {
        "root": root,
        "base": base,
        "query": query,
        "ground_truth": ground_truth,
        "metric": metric,
        "nprobes": nprobes,
        "l_grid": l_grid,
    }


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def _require_index(path: Path) -> None:
    if not path.is_dir():
        raise FileNotFoundError(
            f"Missing CORAL index directory: {path}. "
            "Provide the existing index; this evaluator will not build one."
        )
    missing = [name for name in _INDEX_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete CORAL index at {path}; missing: {', '.join(missing)}. "
            "Provide the complete existing index; this evaluator will not build one."
        )


def _read_search_csv(path: Path, expected_l: tuple[int, ...]) -> list[dict[str, float | int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        if reader.fieldnames is None:
            raise RuntimeError(f"Official CORAL CSV has no header: {path}")
        fieldnames = {name.strip().lower(): name for name in reader.fieldnames}
        required = {"l", "qps", "recall@100"}
        if not required.issubset(fieldnames):
            raise RuntimeError(
                f"Official CORAL CSV at {path} lacks columns: {sorted(required - fieldnames.keys())}"
            )

        curve = []
        for row in reader:
            try:
                l_value = int(row[fieldnames["l"]].strip())
                qps = float(row[fieldnames["qps"]])
                recall = float(row[fieldnames["recall@100"]])
                point: dict[str, float | int] = {
                    "L": l_value,
                    "QPS": qps,
                    "Recall@100": recall,
                }
                for name in ("time", "avg_hops"):
                    if name in fieldnames:
                        point[name] = float(row[fieldnames[name]])
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid numeric row in official CORAL CSV: {path}") from exc
            if not all(math.isfinite(float(point[name])) for name in ("QPS", "Recall@100")):
                raise RuntimeError(f"Non-finite metric in official CORAL CSV: {path}")
            curve.append(point)

    actual_l = tuple(int(point["L"]) for point in curve)
    if actual_l != expected_l:
        raise RuntimeError(
            f"Official CORAL CSV L grid mismatch at {path}: expected {expected_l}, got {actual_l}"
        )
    return curve


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_external_baselines(
    dataset: dict,
    dataset_key: str,
    split: str,
    device: str,
    output: Path,
) -> dict:
    """Run the supported official CORAL searches on pre-existing indexes.

    ``dataset`` is one entry from ``configs/query_driven_ivf/datasets.json``.
    Each baseline writes its untouched official CSV, stdout/stderr log, CORAL
    backend log, and ``metrics.json`` below ``output/<baseline>/``.  An aggregate
    ``output/metrics.json`` is returned and is written only after every baseline
    succeeds.  Existing result files are never reused or overwritten.
    """

    paths = _dataset_paths(dataset, dataset_key, split)
    visible_device = _cuda_visible_device(device)
    output = Path(output).expanduser().resolve()
    specs = _BASELINES[dataset_key]

    _require_file(_SEARCH_BINARY, "official CORAL search binary")
    if not os.access(_SEARCH_BINARY, os.X_OK):
        raise PermissionError(f"Official CORAL search binary is not executable: {_SEARCH_BINARY}")
    _require_file(paths["base"], "base data")
    _require_file(paths["query"], f"{split} query data")
    _require_file(paths["ground_truth"], f"{split} ground truth")

    plans = []
    for name, coral_dataset, config_path in specs:
        _require_file(config_path, f"CORAL config for {name}")
        index_path = _CORAL_INDEXES / (
            f"{coral_dataset}_{paths['metric']}_32_100.0_1"
        )
        _require_index(index_path)
        baseline_output = output / name
        csv_path = baseline_output / f"{index_path.name}.csv"
        plans.append(
            {
                "name": name,
                "coral_dataset": coral_dataset,
                "config_path": config_path,
                "index_path": index_path,
                "output": baseline_output,
                "csv": csv_path,
                "stdout_log": baseline_output / "search.log",
                "backend_log": baseline_output / "backend.log",
                "metrics": baseline_output / "metrics.json",
            }
        )

    collisions = [output / "metrics.json"]
    for plan in plans:
        collisions.extend(
            plan[key] for key in ("csv", "stdout_log", "backend_log", "metrics")
        )
    existing = [path for path in collisions if path.exists()]
    if existing:
        formatted = "\n".join(f"  {path}" for path in existing)
        raise FileExistsError(
            "Refusing to reuse or overwrite external baseline results; "
            f"use a fresh output directory. Existing files:\n{formatted}"
        )

    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for plan in plans:
        baseline_output = plan["output"]
        baseline_output.mkdir(parents=True, exist_ok=True)
        res_file = os.path.relpath(baseline_output, _CORAL_EVALUATION)
        log_file = os.path.relpath(plan["backend_log"], _CORAL_LOGS)
        command = [
            str(_SEARCH_BINARY),
            "--data_type",
            "float",
            "--dist",
            paths["metric"],
            "--base_data_path",
            str(paths["base"]),
            "--dataset",
            plan["coral_dataset"],
            "--recall_thres",
            "100",
            "--query_path",
            str(paths["query"]),
            "--gt_path",
            str(paths["ground_truth"]),
            "--L",
            *(str(value) for value in paths["l_grid"]),
            "--k",
            "100",
            "--max_degree",
            "32",
            "--query_thres",
            "100.0",
            "--CE",
            "1",
            "--config_file",
            str(plan["config_path"]),
            "--res_file",
            res_file,
            "--log_file",
            log_file,
        ]
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = visible_device
        try:
            with plan["stdout_log"].open("w", encoding="utf-8") as log:
                subprocess.run(
                    command,
                    cwd=_CORAL_BUILD,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Official CORAL search failed for {plan['name']} with exit code "
                f"{exc.returncode}; see {plan['stdout_log']}"
            ) from exc

        _require_file(plan["csv"], f"new official CSV for {plan['name']}")
        _require_file(plan["backend_log"], f"new backend log for {plan['name']}")
        curve = _read_search_csv(plan["csv"], paths["l_grid"])
        for nprobe, point in zip(paths["nprobes"], curve):
            point["nprobe"] = nprobe

        metrics = {
            "baseline": plan["name"],
            "coral_dataset": plan["coral_dataset"],
            "dataset_key": dataset_key,
            "split": split,
            "device": device,
            "cuda_visible_devices": visible_device,
            "metric": paths["metric"],
            "normalize": False,
            "config": {
                "path": str(plan["config_path"]),
                "data_type": "float",
                "k": 100,
                "max_degree": 32,
                "recall_thres": 100,
                "query_thres": 100.0,
                "CE": 1,
                "normalize": False,
                "nprobes": list(paths["nprobes"]),
                "L": list(paths["l_grid"]),
            },
            "index_path": str(plan["index_path"]),
            "base_path": str(paths["base"]),
            "query_path": str(paths["query"]),
            "ground_truth_path": str(paths["ground_truth"]),
            "csv_path": str(plan["csv"]),
            "log_path": str(plan["stdout_log"]),
            "backend_log_path": str(plan["backend_log"]),
            "working_directory": str(_CORAL_BUILD),
            "command": command,
            "curve": curve,
        }
        _write_json(plan["metrics"], metrics)
        results[plan["name"]] = metrics

    summary = {
        "dataset_key": dataset_key,
        "split": split,
        "device": device,
        "metric": paths["metric"],
        "normalize": False,
        "nprobes": list(paths["nprobes"]),
        "baselines": results,
    }
    _write_json(output / "metrics.json", summary)
    return summary


__all__ = ["evaluate_external_baselines"]
