#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ood_anns.entry_router import open_int32_matrix
from ood_anns.fbin import open_fbin, write_json
from ood_anns.ltr_router import build_router


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "runs/mechanism_validation/navigation"
MODES = ("N0", "NQ", "NC", "NQC")
LEARNED = ("NQ", "NC", "NQC")


def stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": int(values.size), "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)), "max": int(values.max()),
    }


def load(dataset_key: str, mode: str, dataset: dict) -> dict:
    directory = PROJECT_ROOT / "runs/query_driven_ivf" / dataset_key / "seed42/states" / f"{mode}_O0"
    manifest = json.loads((directory / "state.json").read_text())
    return {
        "manifest": manifest,
        "routes": open_int32_matrix(directory / "evaluation/points/n0064/routes.bin"),
        "queries": open_fbin(Path(dataset["root"]) / dataset["splits"]["validation"]["query"]),
        "ground_truth": open_int32_matrix(Path(dataset["root"]) / dataset["splits"]["validation"]["gt"]),
    }


def analyze_dataset(dataset_key: str, summary: dict, device: str) -> dict:
    dataset = summary["datasets"][dataset_key]["config"]
    states = {mode: load(dataset_key, mode, dataset) for mode in MODES}
    manifest = states["N0"]["manifest"]
    with np.load(manifest["index"]) as source:
        assignments = np.asarray(source["assignments"], dtype=np.int32)
        sizes = np.asarray(source["sizes"], dtype=np.int64)
        centroids = np.asarray(source["centroids"], dtype=np.float32)
    for mode in LEARNED:
        if states[mode]["manifest"]["index_sha256"] != manifest["index_sha256"]:
            raise RuntimeError(f"Raw index mismatch: {dataset_key}/{mode}")
    cell_sizes = torch.from_numpy(sizes.astype(np.float32)).to(device)
    router = build_router("raw", torch.from_numpy(centroids).to(device), metric=dataset["metric"])
    router.eval()
    results = {"dataset": dataset_key, "metric": dataset["metric"], "points": {}}
    for nprobe in (32, 64):
        hits = {}
        gd = {}
        for mode in MODES:
            hit = np.zeros(states[mode]["ground_truth"].shape, dtype=bool)
            scanned = 0
            for start in range(0, hit.shape[0], 1024):
                stop = min(start + 1024, hit.shape[0])
                ids = np.asarray(states[mode]["ground_truth"][start:stop], dtype=np.int64)
                cells = assignments[ids]
                route = np.asarray(states[mode]["routes"][start:stop, :nprobe])
                hit[start:stop] = np.any(cells[:, :, None] == route[:, None, :], axis=2)
                scanned += int(sizes[route].sum())
            hits[mode] = hit
            gd[mode] = {"G": int(hit.sum()), "D": scanned}
        comparison = {"coverage_cost": gd, "transitions": {}}
        for mode in LEARNED:
            corrected = hits[mode] & ~hits["N0"]
            lost = hits["N0"] & ~hits[mode]
            both_found = hits["N0"] & hits[mode]
            both_missed = ~hits["N0"] & ~hits[mode]
            net = int(corrected.sum() - lost.sum())
            if net != gd[mode]["G"] - gd["N0"]["G"]:
                raise RuntimeError(f"Transition identity failed: {dataset_key}/{mode}/n{nprobe}")
            ranks = []
            corrected_costs = []
            lost_costs = []
            for start in range(0, corrected.shape[0], 1024):
                stop = min(start + 1024, corrected.shape[0])
                if not corrected[start:stop].any() and not lost[start:stop].any():
                    continue
                ids = np.asarray(states[mode]["ground_truth"][start:stop], dtype=np.int64)
                cells = assignments[ids]
                if corrected[start:stop].any():
                    corrected_costs.append(sizes[cells[corrected[start:stop]]])
                if lost[start:stop].any():
                    lost_costs.append(sizes[cells[lost[start:stop]]])
                if not corrected[start:stop].any():
                    continue
                query_ids = np.flatnonzero(corrected[start:stop].any(axis=1))
                query = torch.from_numpy(np.asarray(states[mode]["queries"][start + query_ids])).to(device)
                with torch.inference_mode():
                    scores = router(query, cell_sizes)
                for score_row, local_query in enumerate(query_ids):
                    relation = corrected[start + local_query]
                    if not relation.any():
                        continue
                    for target in cells[local_query, relation]:
                        target_score = scores[score_row, target]
                        rank = 1 + int((scores[score_row] > target_score).sum().item())
                        ranks.append(rank)
            comparison["transitions"][mode] = {
                "corrected": int(corrected.sum()), "lost": int(lost.sum()),
                "both_found": int(both_found.sum()), "both_missed": int(both_missed.sum()),
                "net": net, "G_change": gd[mode]["G"] - gd["N0"]["G"],
                "D_change": gd[mode]["D"] - gd["N0"]["D"],
                "corrected_original_strict_score_rank": stats(np.asarray(ranks, dtype=np.int64)),
                "corrected_cell_size": stats(np.concatenate(corrected_costs) if corrected_costs else np.asarray([])),
                "lost_cell_size": stats(np.concatenate(lost_costs) if lost_costs else np.asarray([])),
            }
        comparison["component_effects"] = {
            "NQC_minus_NQ": {"G": gd["NQC"]["G"] - gd["NQ"]["G"], "D": gd["NQC"]["D"] - gd["NQ"]["D"]},
            "NQC_minus_NC": {"G": gd["NQC"]["G"] - gd["NC"]["G"], "D": gd["NQC"]["D"] - gd["NC"]["D"]},
        }
        results["points"][str(nprobe)] = comparison
    output = OUTPUT / dataset_key
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", results)
    rows = []
    for nprobe, comparison in results["points"].items():
        for mode, values in comparison["transitions"].items():
            rows.append({"dataset": dataset_key, "nprobe": nprobe, "mode": mode, **values})
    with (output / "transitions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, nprobe in zip(axes, ("32", "64")):
        gd = results["points"][nprobe]["coverage_cost"]
        for mode in MODES:
            ax.scatter(gd[mode]["D"], gd[mode]["G"], label=mode, s=42)
            ax.annotate(mode, (gd[mode]["D"], gd[mode]["G"]))
        ax.set_title(f"{dataset_key} nprobe={nprobe}")
        ax.set_xlabel("posting visits D")
        ax.set_ylabel("unique GT coverage G")
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.savefig(output / "coverage_cost.png", dpi=160)
    plt.close(fig)
    print({"navigation_analysis": dataset_key}, flush=True)
    return results


def main() -> None:
    summary = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/final_summary.json").read_text())
    for key in ("t2i10m", "laion10m"):
        analyze_dataset(key, summary, "cuda:5")


if __name__ == "__main__":
    main()
