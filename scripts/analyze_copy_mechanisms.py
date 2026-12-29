#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ood_anns.compact_ivf import convert_dense_npz_to_csr
from ood_anns.entry_router import open_int32_matrix
from ood_anns.evaluation_pipeline import evaluate_ivf
from ood_anns.fbin import sha256_file, write_json
from ood_anns.organization_pipeline import make_candidates, save_ivf, route_visits
from ood_anns.query_demand_membership import ComboEvaluator, build_lists_from_positions, make_combo_spec, validate_lists_from_positions
from scripts.query_driven_ivf import raw_arrays, save_state_manifest
from scripts.query_driven_ivf_engineering import ensure_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "runs/mechanism_validation/copy"


def state_context(dataset_key: str) -> dict:
    summary = json.loads((PROJECT_ROOT / "runs/query_driven_ivf/final_summary.json").read_text()) if dataset_key != "webvid25m" else None
    if summary is None:
        dataset = json.loads((PROJECT_ROOT / "configs/query_driven_ivf/webvid.json").read_text())
    else:
        dataset = summary["datasets"][dataset_key]["config"]
    directory = PROJECT_ROOT / "runs/query_driven_ivf" / dataset_key / "seed42/states/NQC_OMC_R1"
    manifest = json.loads((directory / "state.json").read_text())
    with np.load(manifest["index"]) as source:
        home = np.asarray(source["assignments"], dtype=np.int32)
        copy = np.asarray(source["copy_targets"], dtype=np.int32)
    with np.load(dataset["raw_ivf"]["path"]) as source:
        raw_home = np.asarray(source["assignments"], dtype=np.int32)
    shared = PROJECT_ROOT / "runs/query_driven_ivf" / dataset_key / "shared"
    return {
        "key": dataset_key, "dataset": dataset, "directory": directory, "manifest": manifest,
        "home": home, "copy": copy, "raw_home": raw_home,
        "support": np.load(shared / "support.npy"),
        "inverted_base": np.load(shared / "inverted_base.npy", mmap_mode="r"),
        "inverted_query": np.load(shared / "inverted_query.npy", mmap_mode="r"),
        "offsets": np.load(shared / "offsets.npy"),
        "demand": np.load(shared / "demand_top4.npy"),
    }


def make_inverted(ground_truth: np.ndarray, base_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = np.asarray(ground_truth, dtype=np.int32).reshape(-1)
    query = np.repeat(np.arange(ground_truth.shape[0], dtype=np.int32), ground_truth.shape[1])
    order = np.argsort(base, kind="stable")
    base = base[order]
    query = query[order]
    support = np.bincount(base, minlength=base_count).astype(np.int32)
    offsets = np.zeros(base_count + 1, dtype=np.int64)
    np.cumsum(support, out=offsets[1:])
    return base, query, offsets, support


def evaluate_pairs(context: dict, vector_ids: np.ndarray, split: str, device: torch.device) -> dict:
    dataset = context["dataset"]
    manifest = context["manifest"]
    home = context["home"]
    copy = context["copy"]
    routes = (
        open_int32_matrix(manifest["routes"])
        if split == "build"
        else open_int32_matrix(context["directory"] / "evaluation/points/n0064/routes.bin")
    )
    split_key = "train" if split == "build" else "validation"
    ground_truth = open_int32_matrix(Path(dataset["root"]) / dataset["splits"][split_key]["gt"])
    if split == "build":
        inverted_base = context["inverted_base"]
        inverted_query = context["inverted_query"]
        offsets = context["offsets"]
        support = context["support"]
    else:
        inverted_base, inverted_query, offsets, support = make_inverted(ground_truth, home.size)
    visits = route_visits(routes, dataset["raw_ivf"]["nlist"])
    candidates = make_candidates(context["raw_home"], home, copy, context["demand"])
    evaluator = ComboEvaluator(
        candidates, inverted_base, inverted_query,
        offsets, support, routes,
        visits["visit32"], visits["visit64"], device,
        relation_batch=1000000, combo_spec=make_combo_spec(7))
    result = {key: [] for key in ("support", "g32_home", "g64_home", "g32_copy", "g64_copy",
                                  "g32_pair", "g64_pair", "d32_home", "d64_home",
                                  "d32_copy", "d64_copy", "d32_pair", "d64_pair")}
    for start in range(0, vector_ids.size, 8192):
        ids = vector_ids[start:start + 8192]
        result["support"].append(np.asarray(support[ids], dtype=np.int64))
        deltas = evaluator.evaluate(ids, home, copy)
        current_home = home[ids]
        current_copy = copy[ids]
        home_mask = (deltas["first_cell"] == current_home[:, None]) & (deltas["second_cell"] < 0)
        copy_mask = (deltas["first_cell"] == current_copy[:, None]) & (deltas["second_cell"] < 0)
        if not home_mask.any(axis=1).all() or not copy_mask.any(axis=1).all():
            raise RuntimeError("Actual pair is missing from candidates")
        g32_home = deltas["current_g32"][:, None] + deltas["dg32"]
        g64_home = deltas["current_g64"][:, None] + deltas["dg64"]
        d32_home = deltas["current_d32"][:, None] + deltas["dd32"]
        d64_home = deltas["current_d64"][:, None] + deltas["dd64"]
        for name, values in (
            ("g32_home", g32_home[home_mask]), ("g64_home", g64_home[home_mask]),
            ("g32_copy", g32_home[copy_mask]), ("g64_copy", g64_home[copy_mask]),
            ("g32_pair", deltas["current_g32"]), ("g64_pair", deltas["current_g64"]),
            ("d32_home", d32_home[home_mask]), ("d64_home", d64_home[home_mask]),
            ("d32_copy", d32_home[copy_mask]), ("d64_copy", d64_home[copy_mask]),
            ("d32_pair", deltas["current_d32"]), ("d64_pair", deltas["current_d64"]),
        ):
            result[name].append(np.asarray(values, dtype=np.int64))
    return {key: np.concatenate(value) for key, value in result.items()}


def summarize_pairs(context: dict, device: torch.device) -> dict:
    dual = np.flatnonzero(context["copy"] >= 0)
    build = evaluate_pairs(context, dual, "build", device)
    validation = evaluate_pairs(context, dual, "validation", device)
    support = context["support"][dual].astype(np.int64)
    validation_support = validation["support"]
    home = context["home"][dual]
    copy = context["copy"][dual]
    best_cell = np.minimum(home, copy)
    other_cell = np.maximum(home, copy)
    best_build_g = np.maximum(build["g32_home"] + build["g64_home"], build["g32_copy"] + build["g64_copy"])
    pair_build_g = build["g32_pair"] + build["g64_pair"]
    best_validation_g = np.maximum(validation["g32_home"] + validation["g64_home"], validation["g32_copy"] + validation["g64_copy"])
    pair_validation_g = validation["g32_pair"] + validation["g64_pair"]
    choose_home = (build["g32_home"] + build["g64_home"] > build["g32_copy"] + build["g64_copy"])
    tied = (build["g32_home"] + build["g64_home"] == build["g32_copy"] + build["g64_copy"])
    home_cost = build["d32_home"] + build["d64_home"]
    copy_cost = build["d32_copy"] + build["d64_copy"]
    choose_home |= tied & ((home_cost < copy_cost) | ((home_cost == copy_cost) & (home <= copy)))
    selected_cell = np.where(choose_home, home, copy)
    selected_validation_g = np.where(
        choose_home,
        validation["g32_home"] + validation["g64_home"],
        validation["g32_copy"] + validation["g64_copy"])
    pair_validation_d = validation["d32_pair"] + validation["d64_pair"]
    selected_validation_d = np.where(
        choose_home,
        validation["d32_home"] + validation["d64_home"],
        validation["d32_copy"] + validation["d64_copy"])
    both = build["g32_home"] + build["g64_home"] + build["g32_copy"] + build["g64_copy"] - pair_build_g
    both_validation = validation["g32_home"] + validation["g64_home"] + validation["g32_copy"] + validation["g64_copy"] - pair_validation_g
    validation_capacity = 2 * validation_support
    single_miss = (validation_capacity - selected_validation_g) / np.maximum(validation_capacity, 1)
    increment = pair_validation_g - selected_validation_g
    increment_fraction = increment / np.maximum(validation_capacity, 1)
    duplicate_fraction = both_validation / np.maximum(pair_validation_g, 1)
    groups = {}
    for name, low, high in (("5_19", 5, 20), ("20_99", 20, 100), ("100_999", 100, 1000), ("1000_plus", 1000, None)):
        mask = (support >= low) if high is None else ((support >= low) & (support < high))
        count = int(mask.sum())
        groups[name] = {
            "id_count": count,
            "support": int(support[mask].sum()),
            "validation_support": int(validation_support[mask].sum()),
            "validation_relation_capacity": int(validation_capacity[mask].sum()),
            "best_single_validation_coverage": int(selected_validation_g[mask].sum()),
            "pair_validation_coverage": int(pair_validation_g[mask].sum()),
            "second_position_increment": int(increment[mask].sum()),
            "pair_validation_posting": int(pair_validation_d[mask].sum()),
            "selected_single_validation_posting": int(selected_validation_d[mask].sum()),
            "duplicate_hit_share": float(both_validation[mask].sum() / max(int(pair_validation_g[mask].sum()), 1)),
            "mean_increment_fraction": float(increment_fraction[mask].mean()) if count else None,
        }
    build_increment = pair_build_g - best_build_g
    correlation = None
    if dual.size > 1 and np.std(build_increment) > 0 and np.std(increment) > 0:
        correlation = float(np.corrcoef(build_increment, increment)[0, 1])
    summary = {
        "dataset": context["key"], "dual_id_count": int(dual.size),
        "best_single_build_coverage": int(np.where(choose_home, build["g32_home"] + build["g64_home"], build["g32_copy"] + build["g64_copy"]).sum()),
        "pair_build_coverage": int(pair_build_g.sum()),
        "best_single_validation_coverage": int(selected_validation_g.sum()),
        "pair_validation_coverage": int(pair_validation_g.sum()),
        "second_position_validation_increment": int(increment.sum()),
        "selected_single_validation_posting": int(selected_validation_d.sum()),
        "pair_validation_posting": int(pair_validation_d.sum()),
        "duplicate_hit_share": float(both_validation.sum() / max(int(pair_validation_g.sum()), 1)),
        "build_validation_increment_correlation": correlation,
        "support_groups": groups,
    }
    arrays = {
        "vector_ids": dual, "support": support, "validation_support": validation_support,
        "validation_relation_capacity": validation_capacity,
        "home": home, "copy": copy,
        "best_cell": best_cell, "other_cell": other_cell,
        "selected_cell": selected_cell,
        "best_build_coverage": best_build_g, "pair_build_coverage": pair_build_g,
        "selected_validation_coverage": selected_validation_g,
        "pair_validation_coverage": pair_validation_g,
        "single_miss_fraction": single_miss,
        "increment": increment, "increment_fraction": increment_fraction,
        "duplicate_fraction": duplicate_fraction,
    }
    output = OUTPUT / context["key"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    np.savez_compressed(output / "pairs.npz", **arrays)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    bins = np.asarray([0, 0.25, 0.5, 0.75, 0.9, 0.97, 1.00001])
    centers, medians, counts = [], [], []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (single_miss >= low) & (single_miss < high)
        if mask.any():
            centers.append(float(single_miss[mask].mean()))
            medians.append(float(increment_fraction[mask].mean()))
            counts.append(int(mask.sum()))
    ax.plot(centers, medians, marker="o")
    for x, y, count in zip(centers, medians, counts):
        ax.annotate(f"n={count}", (x, y), fontsize=8)
    ax.set_xlabel("validation single-position uncovered fraction")
    ax.set_ylabel("second-position coverage increment fraction")
    ax.set_title(f"{context['key']} actual dual-position IDs")
    ax.grid(alpha=0.25)
    fig.savefig(output / "complementarity.png", dpi=160)
    plt.close(fig)
    return {"summary": summary, "selected_cell": selected_cell, "dual": dual}


def build_single(context: dict, selected_cell: np.ndarray, dual: np.ndarray, device: torch.device) -> None:
    key = context["key"]
    dataset = context["dataset"]
    manifest = context["manifest"]
    new_home = context["home"].copy()
    new_home[dual] = selected_cell
    new_copy = np.full(new_home.shape, -1, dtype=np.int32)
    lists, sizes = build_lists_from_positions(new_home, new_copy, dataset["raw_ivf"]["nlist"])
    validate_lists_from_positions(lists, sizes, new_home, new_copy)
    label = "NQC_SINGLE_FROM_FULL"
    directory = PROJECT_ROOT / "runs/query_driven_ivf" / key / "seed42/states" / label
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "ivf.npz"
    raw_centroids, _, _ = raw_arrays(dataset)
    with np.load(dataset["raw_ivf"]["path"]) as source:
        raw_centroids = np.asarray(source["centroids"], dtype=np.float32)
    save_ivf(index, raw_centroids, new_home, new_copy, lists, sizes)
    navigation = {
        "model": None if manifest["model"] == "raw" else Path(manifest["model"]),
        "routing": Path(manifest["routing_centroids"]), "routes": Path(manifest["routes"]),
        "raw_centroids": raw_centroids,
    }
    save_state_manifest(directory, dataset, label, navigation, index,
                        Path(manifest["routes"]), manifest)
    write_json(directory / "selection.json", {
        "parent": manifest, "dual_ids": int(dual.size),
        "rule": "build G32+G64, then D32+D64, then cell ID; no validation selection",
        "single_position_ids": int(new_home.size),
    })
    state = {
        "key": key, "label": label, "state_id": f"{key}/seed42/{label}",
        "dataset": dataset, "directory": directory,
        "manifest": json.loads((directory / "state.json").read_text()),
    }
    reference = evaluate_ivf(
        dataset=dataset, index_path=index, model_path=navigation["model"],
        raw_centroids=raw_centroids, routing_centroids_path=navigation["routing"],
        output=directory / "evaluation", split="validation", device=str(device))
    conversion_dir = PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key / label / "index"
    conversion_dir.mkdir(parents=True, exist_ok=True)
    csr_npz = conversion_dir / "ivf.csr.npz"
    csr_bin = conversion_dir / "ivf.csr.bin"
    if not (conversion_dir / "manifest.json").exists():
        stats = convert_dense_npz_to_csr(index, csr_npz, output_bin=csr_bin,
                                        routing_path=navigation["routing"], validate=True)
        write_json(conversion_dir / "manifest.json", {
            "state_id": state["state_id"], "format_version": 2,
            "source_index_sha256": state["manifest"]["index_sha256"],
            "model_sha256": state["manifest"]["model_sha256"],
            "routes_sha256": state["manifest"]["routes_sha256"],
            "routing_sha256": state["manifest"]["routing_sha256"],
            "metric": dataset["metric"], "csr_npz": str(csr_npz), "csr_bin": str(csr_bin),
            "csr_npz_sha256": sha256_file(csr_npz), "csr_bin_sha256": sha256_file(csr_bin),
            "stats": stats,
        })
    conversion = json.loads((conversion_dir / "manifest.json").read_text())
    optimized = ensure_curve(state, conversion, "optimized", str(device))
    for left, right in zip(reference["curve"], optimized["curve"]):
        for field in ("recall_at_100", "recall_at_10", "mean_scanned", "p95_scanned"):
            if left[field] != right[field]:
                raise RuntimeError(f"Single-from-Full backend mismatch: {field}")
    write_json(directory / "equivalence.json", {"recall_equal": True, "scan_equal": True})


def main() -> None:
    device = torch.device("cuda:5")
    for key in ("webvid25m", "laion10m"):
        context = state_context(key)
        analysis = summarize_pairs(context, device)
        build_single(context, analysis["selected_cell"], analysis["dual"], device)
        print({"copy_analysis_and_single": key}, flush=True)


if __name__ == "__main__":
    main()
