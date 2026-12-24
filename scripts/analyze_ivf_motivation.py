#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.fbin import sha256_file, write_json  # noqa: E402
from ood_anns.query_reassignment import _route_membership  # noqa: E402

DATA = Path("/root/datasets/jointnav/laion10m-ood-raw-ip")
RAW_INDEX = Path("/root/datasets/jointnav/laion10m-ood/ivf/n16384_s640k_ip/raw_ivf.npz")
RUN_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_loop/laion_raw_ip_seed42"
OUTPUT = RUN_ROOT / "motivation_observations"
ROUTE_PATHS = {
    32: RUN_ROOT / "I0/points/n0032/routes.bin",
    64: RUN_ROOT / "I0/points/n0064/routes.bin",
}


def cell_counts(home: torch.Tensor, nlist: int) -> tuple[torch.Tensor, torch.Tensor]:
    sorted_home = home.sort(dim=1).values
    fresh = torch.ones_like(sorted_home, dtype=torch.bool)
    fresh[:, 1:] = sorted_home[:, 1:] != sorted_home[:, :-1]
    segment = fresh.cumsum(dim=1) - 1
    counts = torch.zeros_like(sorted_home)
    counts.scatter_add_(1, segment, torch.ones_like(segment))
    cells = sorted_home.masked_fill(~fresh, nlist).sort(dim=1).values
    return cells, counts


def demand_ties(
    cells: torch.Tensor,
    counts: torch.Tensor,
    home: torch.Tensor,
    nlist: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    other = counts.unsqueeze(1) - (cells.unsqueeze(1) == home.unsqueeze(2)).to(counts.dtype)
    valid = (cells < nlist).unsqueeze(1)
    maximum = other.masked_fill(~valid, -1).max(dim=2).values
    ties = (other == maximum.unsqueeze(2)) & valid
    vote_count = ties.sum(dim=2)
    if torch.any(vote_count <= 0):
        raise RuntimeError("A query has no companion demand cell")
    return ties, vote_count, maximum


def reduce_votes(keys: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if keys.size == 0:
        return keys.astype(np.int64), weights.astype(np.float64)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_weights = weights[order]
    fresh = np.empty(sorted_keys.size, dtype=bool)
    fresh[0] = True
    fresh[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return sorted_keys[fresh], np.add.reduceat(sorted_weights, np.flatnonzero(fresh))


def observation_one(
    ground_truth,
    assignments: np.ndarray,
    routes_by_nprobe: dict[int, np.ndarray],
    device: torch.device,
    batch_size: int,
) -> tuple[dict, dict]:
    metrics = {}
    distributions = {}
    nlist = int(assignments.max()) + 1
    for nprobe, routes in routes_by_nprobe.items():
        if routes.shape != (ground_truth.shape[0], nprobe):
            raise ValueError(f"Independent n{nprobe} routes have an unexpected shape")
        actual_parts = []
        upper_parts = []
        for start in range(0, ground_truth.shape[0], batch_size):
            ids = np.asarray(ground_truth[start:start + batch_size], dtype=np.int64)
            home = torch.from_numpy(assignments[ids]).to(device=device, dtype=torch.int64)
            route = torch.from_numpy(np.asarray(routes[start:start + batch_size])).to(
                device=device, dtype=torch.int64)
            covered = _route_membership(route, home, nprobe).sum(dim=1)
            _, counts = cell_counts(home, nlist)
            upper = counts.topk(nprobe, dim=1).values.sum(dim=1)
            actual_parts.append(covered.cpu().numpy())
            upper_parts.append(upper.cpu().numpy())
        actual = np.concatenate(actual_parts).astype(np.float64) / 100.0
        upper = np.concatenate(upper_parts).astype(np.float64) / 100.0
        organization = 1.0 - upper
        navigation = upper - actual
        if np.any(actual < 0) or np.any(actual > upper + 1e-12) or np.any(upper > 1):
            raise RuntimeError("Coverage ordering R <= U <= 1 failed")
        if not np.allclose(organization + navigation, 1.0 - actual):
            raise RuntimeError("Coverage decomposition failed")
        categories = {}
        for target in (0.90, 0.95):
            a = actual >= target
            b = (actual < target) & (upper >= target)
            c = upper < target
            if not np.all(a.astype(int) + b.astype(int) + c.astype(int) == 1):
                raise RuntimeError("Recall target categories are not exhaustive")
            categories[str(target)] = {
                "A_current_count": int(a.sum()), "A_current_fraction": float(a.mean()),
                "B_reachable_but_missed_count": int(b.sum()), "B_reachable_but_missed_fraction": float(b.mean()),
                "C_unreachable_count": int(c.sum()), "C_unreachable_fraction": float(c.mean()),
            }
        metrics[str(nprobe)] = {
            "mean_actual_R": float(actual.mean()), "mean_upper_U": float(upper.mean()),
            "mean_organization_O": float(organization.mean()),
            "mean_navigation_gap_N": float(navigation.mean()),
            "target_categories": categories,
        }
        distributions[str(nprobe)] = {"R": actual, "U": upper}
    return metrics, distributions


def compute_support(ground_truth, ntotal: int) -> np.ndarray:
    support = np.zeros(ntotal, dtype=np.uint32)
    for start in range(0, ground_truth.shape[0], 10000):
        ids = np.asarray(ground_truth[start:start + 10000], dtype=np.int64)
        np.add.at(support, ids.reshape(-1), 1)
    return support


def observation_two(
    ground_truth,
    assignments: np.ndarray,
    support: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[dict, dict]:
    ntotal = assignments.shape[0]
    nlist = int(assignments.max()) + 1
    support_device = torch.from_numpy(support).to(device=device, dtype=torch.int64)
    key_parts = []
    weight_parts = []
    started = time.perf_counter()
    for batch_index, start in enumerate(range(0, ground_truth.shape[0], batch_size)):
        ids = np.asarray(ground_truth[start:start + batch_size], dtype=np.int64)
        ids_device = torch.from_numpy(ids).to(device)
        home = torch.from_numpy(assignments[ids]).to(device=device, dtype=torch.int64)
        cells, counts = cell_counts(home, nlist)
        ties, vote_count, _ = demand_ties(cells, counts, home, nlist)
        locations = ties.nonzero()
        b, j, k = locations[:, 0], locations[:, 1], locations[:, 2]
        bases = ids_device[b, j]
        eligible = support_device[bases] >= 5
        b, j, k, bases = b[eligible], j[eligible], k[eligible], bases[eligible]
        keys = (bases * nlist + cells[b, k]).cpu().numpy()
        weights = (1.0 / vote_count[b, j]).cpu().numpy().astype(np.float64)
        keys, weights = reduce_votes(keys, weights)
        key_parts.append(keys)
        weight_parts.append(weights)
        if (batch_index + 1) % 100 == 0:
            print({"phase": "demand_votes", "queries": start + ids.shape[0],
                   "total": ground_truth.shape[0]}, flush=True)
    keys = np.concatenate(key_parts)
    weights = np.concatenate(weight_parts)
    keys, weights = reduce_votes(keys, weights)
    bases = (keys // nlist).astype(np.int64)
    cells = (keys % nlist).astype(np.int64)
    vote_sums = np.bincount(bases, weights=weights, minlength=ntotal)
    used = support >= 5
    if not np.allclose(vote_sums[used], support[used], rtol=1e-6, atol=1e-6):
        raise RuntimeError("Demand votes do not sum to support")
    home_votes = np.bincount(
        bases, weights=weights * (cells == assignments[bases]), minlength=ntotal)
    order = np.lexsort((cells, -weights, bases))
    sorted_bases = bases[order]
    sorted_cells = cells[order]
    sorted_weights = weights[order]
    first = np.flatnonzero(np.r_[True, sorted_bases[1:] != sorted_bases[:-1]])
    selected_bases = sorted_bases[first]
    support_selected = support[selected_bases].astype(np.float64)
    p1 = np.zeros(ntotal, dtype=np.float64)
    p2 = np.zeros(ntotal, dtype=np.float64)
    p_home = np.zeros(ntotal, dtype=np.float64)
    top_cell1 = np.full(ntotal, -1, dtype=np.int32)
    top_cell2 = np.full(ntotal, -1, dtype=np.int32)
    p1[selected_bases] = sorted_weights[first] / support_selected
    top_cell1[selected_bases] = sorted_cells[first]
    next_index = first + 1
    has_second = (next_index < sorted_bases.size) & (
        sorted_bases[np.minimum(next_index, sorted_bases.size - 1)] == selected_bases)
    second_bases = selected_bases[has_second]
    second_index = next_index[has_second]
    p2[second_bases] = sorted_weights[second_index] / support[second_bases]
    top_cell2[second_bases] = sorted_cells[second_index]
    p_home[used] = home_votes[used] / support[used]
    arrays = {
        "p1": p1, "p2": p2, "p_home": p_home,
        "top_cell1": top_cell1, "top_cell2": top_cell2,
    }
    support_metrics = {}
    for label, mask in (
        ("5-9", (support >= 5) & (support <= 9)),
        ("10-49", (support >= 10) & (support <= 49)),
        ("50+", support >= 50),
    ):
        support_metrics[label] = {
            "vector_count": int(mask.sum()),
            "p1_median": float(np.median(p1[mask])) if np.any(mask) else None,
            "p2_median": float(np.median(p2[mask])) if np.any(mask) else None,
            "p_home_median": float(np.median(p_home[mask])) if np.any(mask) else None,
        }
    result = {
        "support_0_count": int((support == 0).sum()),
        "support_1_4_count": int(((support >= 1) & (support <= 4)).sum()),
        "support_bins": support_metrics,
        "aggregated_vote_pair_count": int(keys.size),
        "elapsed_seconds": time.perf_counter() - started,
        "vote_sum_check": True,
    }
    return result, arrays


def select_instances(support: np.ndarray, assignments: np.ndarray, arrays: dict) -> list[dict]:
    p1, p2, p_home = arrays["p1"], arrays["p2"], arrays["p_home"]
    top1, top2 = arrays["top_cell1"], arrays["top_cell2"]
    eligible = support >= 50
    definitions = {
        "A": eligible & (p1 >= 0.8) & (np.abs(p_home - p1) <= 1e-12),
        "B": eligible & (p1 >= 0.8) & (p_home <= 0.1),
        "C": eligible & (p1 <= 0.7) & (p2 >= 0.2),
    }
    instances = []
    for kind, mask in definitions.items():
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            instances.append({"type": kind, "status": "not_found"})
            continue
        candidates = candidates[np.lexsort((candidates, -support[candidates]))]
        base = int(candidates[0])
        cells = [{"cell": int(top1[base]), "fraction": float(p1[base])}]
        if top2[base] >= 0:
            cells.append({"cell": int(top2[base]), "fraction": float(p2[base])})
        instances.append({
            "type": kind, "status": "found", "base_id": base,
            "support": int(support[base]), "raw_home": int(assignments[base]),
            "p1": float(p1[base]), "p2": float(p2[base]), "p_home": float(p_home[base]),
            "top_demand_cells": cells, "query_examples": [],
        })
    return instances


def query_demand_summary(ground_truth_row: np.ndarray, position: int, assignments: np.ndarray) -> dict:
    home = assignments[ground_truth_row].astype(np.int64)
    cells, counts = np.unique(home, return_counts=True)
    other = counts.copy()
    other[cells == home[position]] -= 1
    maximum = int(other.max())
    order = np.lexsort((cells, -other))[:3]
    return {
        "top_other_cells": [{"cell": int(cells[index]), "count": int(other[index])} for index in order],
        "demand_tie_cells": [int(value) for value in cells[other == maximum]],
        "max_other_gt_count": maximum,
    }


def attach_examples(instances: list[dict], ground_truth, assignments: np.ndarray, batch_size: int = 10000) -> None:
    needed = {}
    for index, instance in enumerate(instances):
        if instance["status"] == "found":
            needed[index] = {item["cell"] for item in instance["top_demand_cells"]}
    for start in range(0, ground_truth.shape[0], batch_size):
        if not needed:
            break
        ids = np.asarray(ground_truth[start:start + batch_size], dtype=np.int64)
        for index in list(needed):
            instance = instances[index]
            rows = np.flatnonzero((ids == instance["base_id"]).any(axis=1))
            for row in rows:
                position = int(np.flatnonzero(ids[row] == instance["base_id"])[0])
                summary = query_demand_summary(ids[row], position, assignments)
                summary["query_id"] = int(start + row)
                for cell in list(needed[index]):
                    if cell in summary["demand_tie_cells"]:
                        instance["query_examples"].append({"direction_cell": int(cell), **summary})
                        needed[index].remove(cell)
                if not needed[index]:
                    break
            if not needed[index]:
                del needed[index]


def add_ecdf(axis, values: np.ndarray, label: str, color: str, linestyle: str = "-") -> None:
    ordered = np.sort(values)
    y = (np.arange(ordered.size, dtype=np.float64) + 1.0) / ordered.size
    axis.plot(ordered, y, label=label, color=color, linestyle=linestyle, linewidth=1.8)


def plot_coverage(distributions: dict, metrics: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for axis, nprobe, color in zip(axes, (32, 64), ("#2166ac", "#b2182b")):
        values = distributions[str(nprobe)]
        add_ecdf(axis, values["R"], f"Actual R (mean={metrics[str(nprobe)]['mean_actual_R']:.4f})", color)
        add_ecdf(axis, values["U"], f"GT-selected upper U (mean={metrics[str(nprobe)]['mean_upper_U']:.4f})", "#333333", "--")
        axis.set_title(f"nprobe={nprobe}")
        axis.set_xlabel("Unique GT coverage")
        axis.set_ylabel("Empirical CDF")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=9, loc="lower right")
    fig.suptitle("LAION-10M raw-IP | Raw+D routing on Raw lists (A0) | validation 100K")
    fig.tight_layout()
    fig.savefig(output / "figure1_coverage_ecdf.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_support(support: np.ndarray, arrays: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    groups = [
        ("5-9", (support >= 5) & (support <= 9), "#2166ac"),
        ("10-49", (support >= 10) & (support <= 49), "#1b9e77"),
        ("50+", support >= 50, "#b2182b"),
    ]
    for label, mask, color in groups:
        if np.any(mask):
            add_ecdf(axes[0], arrays["p1"][mask], f"support {label}", color)
            add_ecdf(axes[1], arrays["p_home"][mask], f"support {label}", color)
    axes[0].set_title("Largest companion-demand share p1")
    axes[1].set_title("Raw-home demand share p_home")
    for axis in axes:
        axis.set_xlabel("Demand fraction")
        axis.set_ylabel("Empirical CDF")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=9)
    fig.suptitle("Build 1M raw-IP top-100 GT | Raw assignments | tie-split demand votes")
    fig.tight_layout()
    fig.savefig(output / "figure2_support_demand_ecdf.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_metrics_csv(path: Path, coverage: dict, demand: dict) -> None:
    rows = []
    for nprobe, values in coverage.items():
        for key in ("mean_actual_R", "mean_upper_U", "mean_organization_O", "mean_navigation_gap_N"):
            rows.append({"section": "coverage", "group": f"n{nprobe}", "metric": key, "value": values[key]})
        for target, categories in values["target_categories"].items():
            for key, value in categories.items():
                if key.endswith("fraction"):
                    rows.append({"section": "recall_target", "group": f"n{nprobe}@{target}", "metric": key, "value": value})
    for group, values in demand["support_bins"].items():
        for key, value in values.items():
            rows.append({"section": "support", "group": group, "metric": key, "value": value})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "group", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def self_check() -> None:
    home = torch.tensor([[0, 0, 1, 1, 1, 2]], dtype=torch.int64)
    cells, counts = cell_counts(home, 3)
    assert torch.equal(cells[0, :3], torch.tensor([0, 1, 2]))
    assert torch.equal(counts[0, :3], torch.tensor([2, 3, 1]))
    ties, vote_count, maximum = demand_ties(cells, counts, home, 3)
    assert maximum[0, 0] == 3 and vote_count[0, 0] == 1
    assert maximum[0, 2] == 2 and vote_count[0, 2] == 2
    weights = ties.to(torch.float64) / vote_count.unsqueeze(2)
    assert torch.allclose(weights.sum(dim=2), torch.ones_like(vote_count, dtype=torch.float64))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    self_check()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    with np.load(RAW_INDEX) as source:
        if "copy_targets" in source.files:
            raise RuntimeError("Raw assignments must not contain copies")
        assignments = np.asarray(source["assignments"], dtype=np.int32)
        nlist = int(source["centroids"].shape[0])
    validation_gt = open_int32_matrix(DATA / "query.val.gt.bin")
    build_gt = open_int32_matrix(DATA / "query.train.gt.bin")
    if int(validation_gt.max()) >= assignments.size or int(build_gt.max()) >= assignments.size:
        raise RuntimeError("GT and Raw assignment versions are not aligned")
    routes = {nprobe: open_int32_matrix(path) for nprobe, path in ROUTE_PATHS.items()}
    coverage, distributions = observation_one(
        validation_gt, assignments, routes, device, max(args.batch_size, 256))
    support = compute_support(build_gt, assignments.shape[0])
    demand, arrays = observation_two(build_gt, assignments, support, device, args.batch_size)
    instances = select_instances(support, assignments, arrays)
    attach_examples(instances, build_gt, assignments)
    config = {
        "date": "2026-12-22", "data": str(DATA), "raw_index": str(RAW_INDEX),
        "metric": "ip", "normalize": False, "gt_topk": 100,
        "validation_queries": int(validation_gt.shape[0]), "build_queries": int(build_gt.shape[0]),
        "routes": {str(key): str(value) for key, value in ROUTE_PATHS.items()},
        "independent_evaluation_routes": True,
        "navigation_label": "Raw+D routing on Raw lists (A0), not raw-centroid routing",
        "model_inference_executed": False, "new_exact_search_executed": False,
        "public_executed": False, "device": args.device,
        "batch_size": args.batch_size, "script_sha256": sha256_file(__file__),
    }
    metrics = {
        "observation_1": coverage, "observation_2": demand,
        "consistency": {
            "coverage_order_and_decomposition": True,
            "query_demand_vote_sums": True,
            "base_demand_vote_sums": True,
            "raw_home_contains_no_copies": True,
        },
    }
    write_json(args.output / "metrics.json", metrics)
    write_metrics_csv(args.output / "metrics.csv", coverage, demand)
    write_json(args.output / "instances.json", instances)
    write_json(args.output / "config.json", config)
    plot_coverage(distributions, coverage, args.output)
    plot_support(support, arrays, args.output)
    shutil.copyfile(__file__, args.output / "analysis_script.py")
    print(json.dumps({"observation_1": coverage, "observation_2": demand}, indent=2), flush=True)
    print({"instances": instances}, flush=True)


if __name__ == "__main__":
    main()
