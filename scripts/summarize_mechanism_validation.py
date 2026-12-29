#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ood_anns.evaluation_pipeline import compare_metrics
from ood_anns.fbin import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "runs/mechanism_validation"


def comparison_values(comparison: dict) -> dict:
    gains = [100 * (after["total_qps"] / before["total_qps"] - 1)
             for before, after in zip(comparison["before_points"], comparison["after_points"])
             if before["covered"] and after["covered"]]
    return {
        "mean_percent": comparison["mean_relative_qps_percent"],
        "min_percent": min(gains) if gains else None,
        "max_percent": max(gains) if gains else None,
        "covered": len(gains),
        "missing": [before["recall_at_100"] for before, after in zip(comparison["before_points"], comparison["after_points"])
                    if not (before["covered"] and after["covered"])],
    }


def curve(path: Path) -> dict:
    return {"curve": json.loads(path.read_text())["curve"]}


def main() -> None:
    frozen = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/final_summary.json").read_text())
    engineering = json.loads((PROJECT_ROOT / "runs/query_driven_ivf_engineering/final_results.json").read_text())
    tables = ROOT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    component_rows = []
    system = {}
    for key in ("t2i10m", "laion10m"):
        anchors = frozen["datasets"][key]["config"]["validation_anchors"]["values"]
        raw = curve(PROJECT_ROOT / "runs/query_driven_ivf" / key / "seed42/states/N0_O0/evaluation/validation_metrics.json")
        system[key] = {"reference_components": {}, "optimized_core": {}}
        for label in ("NQ_O0", "NC_O0", "NQC_O0", "NQC_OM", "NQC_OC", "NQC_OMC_R1"):
            current = curve(PROJECT_ROOT / "runs/query_driven_ivf" / key / "seed42/states" / label / "evaluation/validation_metrics.json")
            values = comparison_values(compare_metrics(raw, current, anchors))
            system[key]["reference_components"][label] = values
            component_rows.append({"dataset": key, "label": label, "backend": "reference_dense",
                                   "comparison": "over_N0_O0", **values})
        raw_opt = curve(PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "N0_O0/curves/optimized/validation_metrics.json")
        for label in ("NQC_O0", "NQC_OMC_R1"):
            current = curve(PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / label / "curves/optimized/validation_metrics.json")
            values = comparison_values(compare_metrics(raw_opt, current, anchors))
            system[key]["optimized_core"][label] = values
            component_rows.append({"dataset": key, "label": label, "backend": "optimized_csr_open_hash",
                                   "comparison": "over_N0_O0", **values})
        single_path = PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "NQC_SINGLE_FROM_FULL/curves/optimized/validation_metrics.json"
        if single_path.exists():
            full = curve(PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "NQC_OMC_R1/curves/optimized/validation_metrics.json")
            single = curve(single_path)
            values = comparison_values(compare_metrics(full, single, anchors))
            component_rows.append({"dataset": key, "label": "NQC_SINGLE_FROM_FULL", "backend": "optimized_csr_open_hash",
                                   "comparison": "over_NQC_OMC_R1", **values})
            system[key]["single_from_full_over_full"] = values
    webvid_summary = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/webvid25m/seed42/summary.json").read_text())
    webvid_anchors = webvid_summary["anchors"]
    webvid_full = curve(PROJECT_ROOT / "runs/query_driven_ivf_engineering/webvid25m/NQC_OMC_R1/curves/optimized/validation_metrics.json")
    webvid_coral = {"curve": [{"recall_at_100": point["Recall@100"], "total_qps": point["QPS"]}
                               for point in webvid_summary["coral"]["curve"]]}
    system["webvid25m"] = {"optimized_core": {}}
    for label in ("NQC_O0", "NQC_OMC_R1"):
        current = curve(PROJECT_ROOT / "runs/query_driven_ivf_engineering/webvid25m" / label / "curves/optimized/validation_metrics.json")
        values = comparison_values(compare_metrics(webvid_coral, current, webvid_anchors))
        system["webvid25m"]["optimized_core"][label] = values
        component_rows.append({"dataset": "webvid25m", "label": label, "backend": "optimized_csr_open_hash",
                               "comparison": "over_CORAL", **values})
    webvid_single = curve(PROJECT_ROOT / "runs/query_driven_ivf_engineering/webvid25m/NQC_SINGLE_FROM_FULL/curves/optimized/validation_metrics.json")
    values = comparison_values(compare_metrics(webvid_coral, webvid_single, webvid_anchors))
    component_rows.append({"dataset": "webvid25m", "label": "NQC_SINGLE_FROM_FULL", "backend": "optimized_csr_open_hash",
                           "comparison": "over_CORAL", **values})
    system["webvid25m"]["single_from_full_over_coral"] = values
    system["webvid25m"]["full_over_single"] = comparison_values(compare_metrics(webvid_single, webvid_full, webvid_anchors))
    with (tables / "component_system.csv").open("w", newline="") as handle:
        fields = ["dataset", "label", "backend", "comparison", "mean_percent", "min_percent", "max_percent", "covered", "missing"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(component_rows)

    costs = []
    for key in ("t2i10m", "laion10m"):
        record = frozen["datasets"][key]["seed42"]["states"]["NQC_OMC_R1"]
        profile = engineering["datasets"][key]["profile"]["n0064"]["startup"]
        costs.append({
            "dataset": key,
            "navigation_training_seconds": record["navigation_history"]["training_seconds"],
            "organization_seconds": record["organization"]["organization_seconds"],
            "gt_generation_seconds": None,
            "csr_npz_bytes": json.loads((PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "NQC_OMC_R1/index/manifest.json").read_text())["stats"]["csr_npz_bytes"],
            "csr_bin_bytes": json.loads((PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / "NQC_OMC_R1/index/manifest.json").read_text())["stats"]["csr_bin_bytes"],
            "base_vector_bytes": profile["csr"]["base_vector_bytes"],
            "model_bytes": record["files"]["model_bytes"],
            "estimated_cpu_index_bytes": profile["csr"]["estimated_cpu_index_bytes"],
            "gpu_clone_delta_bytes": profile["csr"]["gpu_free_before_clone_bytes"] - profile["csr"]["gpu_free_after_clone_bytes"],
            "gpu_search_delta_bytes": profile["csr"]["gpu_free_after_clone_bytes"] - profile["csr"]["gpu_free_after_search_bytes"],
        })
    webvid_record = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/webvid25m/seed42/states/NQC_OMC_R1/organization.json").read_text())
    webvid_history = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/webvid25m/seed42/navigation/NQC/history.json").read_text())
    webvid_manifest = json.loads((PROJECT_ROOT / "runs/query_driven_ivf_engineering/webvid25m/NQC_OMC_R1/index/manifest.json").read_text())
    costs.append({
        "dataset": "webvid25m", "navigation_training_seconds": webvid_history["training_seconds"],
        "organization_seconds": webvid_record["organization_seconds"], "gt_generation_seconds": 115.156,
        "raw_kmeans_seconds": 1791.10, "gpu_kmeans_seconds": 4.78494,
        "csr_npz_bytes": webvid_manifest["stats"]["csr_npz_bytes"], "csr_bin_bytes": webvid_manifest["stats"]["csr_bin_bytes"],
        "base_vector_bytes": 2505000 * 512 * 4, "model_bytes": None,
        "estimated_cpu_index_bytes": None, "gpu_clone_delta_bytes": None, "gpu_search_delta_bytes": None,
    })
    with (tables / "costs.csv").open("w", newline="") as handle:
        fields = sorted({key for row in costs for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(costs)

    copy_rows = []
    for key in ("webvid25m", "laion10m"):
        summary = json.loads((ROOT / "copy" / key / "summary.json").read_text())
        for group, values in summary["support_groups"].items():
            copy_rows.append({"dataset": key, "support_group": group, **values})
    with (tables / "copy_support_groups.csv").open("w", newline="") as handle:
        fields = list(copy_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(copy_rows)

    structure = json.loads((ROOT / "structure/summary.json").read_text())
    result = {
        "scope": "Mechanism validation; no new training, no public, no second seed, no RoarGraph run",
        "system_components": system,
        "navigation_files": {key: str(ROOT / "navigation" / key / "summary.json") for key in ("t2i10m", "laion10m")},
        "copy_files": {key: str(ROOT / "copy" / key / "summary.json") for key in ("webvid25m", "laion10m")},
        "structure": structure,
        "costs": costs,
        "notes": [
            "T2I/LAION non-core component system comparisons use the existing reference-dense backend; core optimized comparisons are separate.",
            "CORAL official QPS is a GPU-event graph-search measurement; it is not identical to NQC+OMC route+write+exact total QPS.",
            "No exact graph distance-event counter was added; avg_hops is reported only as a graph workload proxy.",
            "WebVid lacks NQ/NC/OM/OC states; no such training was started.",
        ],
    }
    write_json(ROOT / "summary.json", result)
    print({"summary": str(ROOT / "summary.json"), "component_rows": len(component_rows), "cost_rows": len(costs)})


if __name__ == "__main__":
    main()
