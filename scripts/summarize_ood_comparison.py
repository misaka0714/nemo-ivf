#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.fbin import write_json  # noqa: E402
from ood_anns.ood_baselines import interpolate_curve, load_methods  # noqa: E402


def nemo_summary(research_root: Path, dataset: str, anchors: list[float]) -> dict:
    split = "validation" if dataset == "webvid25m" else "public"
    curve_root = "curves" if dataset == "webvid25m" else split
    path = (research_root / "runs/query_driven_ivf_engineering" / dataset /
            "NQC_OMC_R1" / curve_root / "optimized" / f"{split}_metrics.json")
    data = json.loads(path.read_text())
    points = []
    for row in data["curve"]:
        query_count = data["query_count"]
        steady_seconds = row["route_compute_seconds"] + row["search_seconds"]
        points.append({
            "parameter": row["nprobe"], "recall": row["recall_at_100"],
            "qps": query_count / steady_seconds, "qps_with_route_write": row["total_qps"],
            "ndc": row["mean_scanned"],
        })
    return {
        "method": "nemo_ivf", "variant": "NQC+OMC R1", "source": str(path),
        "query_count": data["query_count"], "metric": data["metric"],
        "timing": "route compute + exact; second series includes route write",
        "points": points,
        "qps_anchors": interpolate_curve(points, anchors, "qps"),
        "qps_with_route_write_anchors": interpolate_curve(points, anchors, "qps_with_route_write"),
        "ndc_anchors": interpolate_curve(points, anchors, "ndc"),
    }


def coral_summary(research_root: Path, dataset: str, anchors: list[float]) -> dict:
    split = "validation" if dataset == "webvid25m" else "public"
    path = (research_root / "runs/query_driven_ivf_engineering" / dataset /
            "external" / split / "coral/metrics.json")
    data = json.loads(path.read_text())
    points = [{
        "parameter": row["L"], "recall": row["Recall@100"], "qps": row["QPS"],
        "hops": row["avg_hops"],
    } for row in data["curve"]]
    return {
        "method": "coral", "variant": "CORAL", "source": str(path),
        "query_count": 10000, "metric": data["metric"], "device": data["device"],
        "timing": "Native CORAL timing boundary; avg_hops is not treated as NDC",
        "points": points, "qps_anchors": interpolate_curve(points, anchors, "qps"),
        "hops_anchors": interpolate_curve(points, anchors, "hops"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate NEMO-IVF and OOD-ANNS baselines")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--research-root", type=Path,
                        default=Path("/root/ood-anns-exploration"))
    parser.add_argument("--run-root", type=Path,
                        default=Path(os.environ.get("OOD_BASELINE_INDEX_ROOT", PROJECT_ROOT / "runs/ood_baselines")))
    args = parser.parse_args()
    methods = load_methods()
    output = {
        "dataset": args.dataset,
        "methods": {
            "nemo_ivf": nemo_summary(args.research_root, args.dataset, methods["anchors"]),
            "coral": coral_summary(args.research_root, args.dataset, methods["anchors"]),
        },
    }
    for method in ("roargraph", "cdmg"):
        path = args.run_root / "results" / args.dataset / method / "summary.json"
        if path.exists():
            output["methods"][method] = json.loads(path.read_text())
        else:
            output["methods"][method] = {"method": method, "status": "missing", "source": str(path)}
    build_summary_path = args.run_root / "build_summary.json"
    if build_summary_path.exists():
        build_summary = json.loads(build_summary_path.read_text())
        output["build_costs"] = build_summary.get(args.dataset, {})
    destination = args.run_root / "comparison" / f"{args.dataset}.json"
    write_json(destination, output)
    print(json.dumps({"comparison": str(destination), "methods": list(output["methods"])}))


if __name__ == "__main__":
    main()
