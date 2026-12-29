#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ood_anns.compact_ivf import convert_dense_npz_to_csr
from ood_anns.evaluation_pipeline import compare_metrics
from ood_anns.external_baseline import evaluate_external_baselines
from ood_anns.fbin import sha256_file, write_json
from ood_anns.organization_pipeline import prepare_shared
from scripts.query_driven_ivf import ensure_state
from scripts.query_driven_ivf_engineering import ensure_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "configs/query_driven_ivf/webvid.json"
METHOD_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_v2/webvid25m/seed42"
ENGINEERING_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_engineering_v2/webvid25m"
EXTERNAL_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_engineering/webvid25m/external/validation"
LABELS = (
    ("N0_O0", "N0", "O0"),
    ("NQC_O0", "NQC", "O0"),
    ("NQC_OMC_R1", "NQC", "OMC"),
)


def load_dataset() -> dict:
    dataset = json.loads(DATASET_PATH.read_text())
    root = Path(dataset["root"])
    dataset["splits"]["train"]["gt_sha256"] = sha256_file(root / dataset["splits"]["train"]["gt"])
    dataset["splits"]["validation"]["gt_sha256"] = sha256_file(root / dataset["splits"]["validation"]["gt"])
    dataset["splits"]["public"]["gt_sha256"] = dataset["splits"]["validation"]["gt_sha256"]
    dataset["raw_ivf"]["sha256"] = sha256_file(dataset["raw_ivf"]["path"])
    return dataset


def state_record(dataset: dict, label: str) -> dict:
    directory = METHOD_ROOT / "states" / label
    manifest = json.loads((directory / "state.json").read_text())
    return {
        "key": "webvid25m", "label": label, "state_id": f"webvid25m/seed42/{label}",
        "dataset": dataset, "directory": directory, "manifest": manifest,
    }


def ensure_conversion(state: dict) -> dict:
    output = ENGINEERING_ROOT / state["label"] / "index"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    source = Path(state["manifest"]["index"])
    csr_npz = output / "ivf.csr.npz"
    csr_bin = output / "ivf.csr.bin"
    stats = convert_dense_npz_to_csr(
        source, csr_npz, output_bin=csr_bin,
        routing_path=Path(state["manifest"]["routing_centroids"]), validate=True)
    saved = {
        "state_id": state["state_id"], "format_version": 2,
        "source_index_sha256": state["manifest"]["index_sha256"],
        "model_sha256": state["manifest"]["model_sha256"],
        "routes_sha256": state["manifest"]["routes_sha256"],
        "routing_sha256": state["manifest"]["routing_sha256"],
        "metric": state["dataset"]["metric"],
        "csr_npz": str(csr_npz), "csr_bin": str(csr_bin),
        "csr_npz_sha256": sha256_file(csr_npz), "csr_bin_sha256": sha256_file(csr_bin),
        "stats": stats,
    }
    write_json(manifest_path, saved)
    return saved


def run_method(device: torch.device) -> None:
    dataset = load_dataset()
    prepare_shared(dataset, METHOD_ROOT.parent / "shared", device, 256)
    for label, navigation, organization in LABELS:
        ensure_state(dataset, METHOD_ROOT, label, navigation, organization, 42, device)
        state = state_record(dataset, label)
        conversion = ensure_conversion(state)
        optimized = ensure_curve(state, conversion, "optimized", str(device))
        reference = json.loads((state["directory"] / "evaluation/validation_metrics.json").read_text())
        for left, right in zip(reference["curve"], optimized["curve"]):
            assert int(left["nprobe"]) == int(right["nprobe"])
            for field in ("recall_at_100", "recall_at_10", "mean_scanned", "p95_scanned"):
                if left[field] != right[field]:
                    raise RuntimeError(f"WebVid reference/optimized mismatch: {label}/{field}")
        write_json(ENGINEERING_ROOT / label / "equivalence.json", {
            "state_id": state["state_id"], "recall_equal": True, "scan_equal": True,
        })
        print({"webvid_state": label, "status": "complete"}, flush=True)


def run_external(dataset: dict, device: torch.device) -> None:
    evaluate_external_baselines(dataset, "webvid25m", "validation", str(device), EXTERNAL_ROOT)


def summarize(dataset: dict) -> None:
    external_source = json.loads((EXTERNAL_ROOT / "coral/metrics.json").read_text())
    anchors = [point["Recall@100"] for point in external_source["curve"]]
    dataset["validation_anchors"]["values"] = anchors
    dataset["public_anchors"]["values"] = anchors
    coral = {"curve": [{
        "recall_at_100": point["Recall@100"], "total_qps": point["QPS"],
        "nprobe": point["nprobe"], "L": point["L"],
    } for point in external_source["curve"]]}
    states = {}
    for label, _, _ in LABELS:
        state = state_record(dataset, label)
        reference = json.loads((state["directory"] / "evaluation/validation_metrics.json").read_text())
        optimized = json.loads((ENGINEERING_ROOT / label / "curves/optimized/validation_metrics.json").read_text())
        states[label] = {
            "reference": reference,
            "optimized": optimized,
            "optimized_over_reference": compare_metrics(reference, optimized, anchors),
            "optimized_over_coral": compare_metrics(coral, optimized, anchors),
            "reference_over_coral": compare_metrics(coral, reference, anchors),
        }
    algorithm = {
        "navigation_over_raw": compare_metrics(
            {"curve": states["N0_O0"]["optimized"]["curve"]},
            {"curve": states["NQC_O0"]["optimized"]["curve"]}, anchors),
        "full_over_raw": compare_metrics(
            {"curve": states["N0_O0"]["optimized"]["curve"]},
            {"curve": states["NQC_OMC_R1"]["optimized"]["curve"]}, anchors),
        "full_over_navigation": compare_metrics(
            {"curve": states["NQC_O0"]["optimized"]["curve"]},
            {"curve": states["NQC_OMC_R1"]["optimized"]["curve"]}, anchors),
    }
    write_json(METHOD_ROOT / "resolved_config.json", dataset)
    write_json(METHOD_ROOT / "summary.json", {
        "dataset": "WebVid-2.5M raw-IP", "anchors": anchors,
        "states": states, "algorithm_optimized_backend": algorithm,
        "coral": external_source,
    })
    print({"summary": str(METHOD_ROOT / "summary.json")})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["method", "external", "summary"])
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.action == "method":
        run_method(device)
    elif args.action == "external":
        run_external(load_dataset(), device)
    else:
        summarize(load_dataset())


if __name__ == "__main__":
    main()
