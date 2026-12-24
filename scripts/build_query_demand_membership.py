#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.fbin import sha256_file, write_json  # noqa: E402
from ood_anns.query_demand_membership import (  # noqa: E402
    ComboEvaluator, apply_selected, build_lists_from_positions,
    list_distribution, select_rows, validate_lists_from_positions,
)
from ood_anns.query_reassignment import coverage_totals_with_copies  # noqa: E402
from scripts.analyze_ivf_motivation import (  # noqa: E402
    DATA, cell_counts, compute_support, demand_ties, reduce_votes,
)

PARENT = PROJECT_ROOT / "runs/query_driven_ivf_loop/laion_raw_ip_seed42"
A1 = PARENT / "round_01/ivf.npz"
THETA1 = PARENT / "round_01/model.pt"
THETA1_ROUTING = PARENT / "round_01/routing_centroids.npy"
THETA1_ROUTES = PARENT / "round_02/build_routes.bin"
RAW_INDEX = Path("/root/datasets/jointnav/laion10m-ood/ivf/n16384_s640k_ip/raw_ivf.npz")
OUTPUT = PARENT / "query_demand_membership"
NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def version() -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True).splitlines()
    return {"commit": commit, "dirty_paths": dirty,
            "entry_sha256": sha256_file(__file__),
            "module_sha256": sha256_file(PROJECT_ROOT / "src/ood_anns/query_demand_membership.py")}


def demand_top4(ground_truth, assignments, support, device, batch_size):
    ntotal = assignments.shape[0]
    nlist = int(assignments.max()) + 1
    support_device = torch.from_numpy(support).to(device=device, dtype=torch.int64)
    key_parts, weight_parts = [], []
    for start in range(0, ground_truth.shape[0], batch_size):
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
    keys = np.concatenate(key_parts)
    weights = np.concatenate(weight_parts)
    keys, weights = reduce_votes(keys, weights)
    bases = (keys // nlist).astype(np.int64)
    cells = (keys % nlist).astype(np.int64)
    order = np.lexsort((cells, -weights, bases))
    sorted_bases, sorted_cells = bases[order], cells[order]
    first = np.flatnonzero(np.r_[True, sorted_bases[1:] != sorted_bases[:-1]])
    group_sizes = np.diff(np.r_[first, sorted_bases.size])
    groups = np.repeat(np.arange(first.size), group_sizes)
    ranks = np.arange(sorted_bases.size) - first[groups]
    keep = ranks < 4
    top4 = np.full((ntotal, 4), -1, dtype=np.int32)
    top4[sorted_bases[keep], ranks[keep]] = sorted_cells[keep]
    return top4


def prepare(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    for path in (A1, THETA1, THETA1_ROUTING, THETA1_ROUTES, RAW_INDEX, PARENT / "anchors.json"):
        if not path.exists():
            raise FileNotFoundError(path)
    with np.load(A1) as source:
        a1_centroids = np.asarray(source["centroids"], dtype=np.float32)
        a1_home = np.asarray(source["assignments"], dtype=np.int32)
        a1_copy = np.asarray(source["copy_targets"], dtype=np.int32)
        a1_sizes = np.asarray(source["sizes"], dtype=np.int32)
    with np.load(RAW_INDEX) as source:
        raw_home = np.asarray(source["assignments"], dtype=np.int32)
        if not np.array_equal(raw_home, a1_home):
            raise RuntimeError("A1 Raw assignments and Raw assignments differ")
    routes = open_int32_matrix(THETA1_ROUTES)
    ground_truth = open_int32_matrix(DATA / "query.train.gt.bin")
    if routes.shape != (1000000, 64) or ground_truth.shape != (1000000, 100):
        raise RuntimeError("Unexpected theta1 routes or build GT shape")
    support_path = args.output / "support.npy"
    if support_path.exists():
        support = np.load(support_path)
    else:
        support = compute_support(ground_truth, raw_home.shape[0])
        np.save(support_path, support)
    offsets = np.zeros(raw_home.shape[0] + 1, dtype=np.int64)
    np.cumsum(support.astype(np.int64), out=offsets[1:])
    np.save(args.output / "offsets.npy", offsets)
    if not (args.output / "inverted_base.npy").exists():
        base_parts, query_parts = [], []
        for start in range(0, ground_truth.shape[0], 10000):
            ids = np.asarray(ground_truth[start:start + 10000], dtype=np.int32)
            base_parts.append(ids.reshape(-1))
            query_parts.append(np.repeat(
                np.arange(start, start + ids.shape[0], dtype=np.int32), ids.shape[1]))
        bases = np.concatenate(base_parts)
        queries = np.concatenate(query_parts)
        order = np.argsort(bases, kind="stable")
        np.save(args.output / "inverted_base.npy", bases[order])
        np.save(args.output / "inverted_query.npy", queries[order])
    if not (args.output / "demand_top4.npy").exists():
        top4 = demand_top4(ground_truth, raw_home, support, torch.device(args.device), args.batch_size)
        np.save(args.output / "demand_top4.npy", top4)
    if not (args.output / "candidates.npy").exists():
        top4 = np.load(args.output / "demand_top4.npy")
        candidates = np.full((raw_home.shape[0], 6), -1, dtype=np.int32)
        candidates[:, :4] = top4
        for cells in (raw_home, a1_copy):
            present = (candidates == cells[:, None]).any(axis=1)
            counts = (candidates >= 0).sum(axis=1)
            insert = (cells >= 0) & ~present & (counts < 6)
            rows = np.flatnonzero(insert)
            candidates[rows, counts[rows]] = cells[rows]
        if not np.all((candidates == raw_home[:, None]).any(axis=1)):
            raise RuntimeError("Raw home missing from candidates")
        has_copy = a1_copy >= 0
        if not np.all((candidates[has_copy] == a1_copy[has_copy, None]).any(axis=1)):
            raise RuntimeError("A1 copy missing from candidates")
        np.save(args.output / "candidates.npy", candidates)
    if not (args.output / "visits.npz").exists():
        visit32 = np.bincount(routes[:, :32].reshape(-1), minlength=a1_centroids.shape[0]).astype(np.int64)
        visit64 = np.bincount(routes.reshape(-1), minlength=a1_centroids.shape[0]).astype(np.int64)
        np.savez(args.output / "visits.npz", visit32=visit32, visit64=visit64)
    config = {
        "a1": str(A1), "theta1": str(THETA1), "theta1_routes": str(THETA1_ROUTES),
        "raw_index": str(RAW_INDEX), "a1_sha256": sha256_file(A1),
        "theta1_sha256": sha256_file(THETA1), "routes_sha256": sha256_file(THETA1_ROUTES),
        "route_parent_model": "round_01/model.pt", "route_parent_index": "round_01/ivf.npz",
        "metric": "ip", "normalize": False, "copy_budget": 323279,
        "support_threshold": 5, "demand_candidate_count": 4, "max_candidates": 6,
        "max_combinations": 21, "device": args.device, "batch_size": args.batch_size,
        "direct_gt_full_passes": 3, "inverted_relation_algorithm_passes": 2,
        "a1_sizes_sum": int(a1_sizes.sum()), "code_version": version(),
    }
    write_json(args.output / "config.json", config)
    print({"phase": "prepare", "support_ge_5": int((support >= 5).sum())}, flush=True)


def normalized_initial():
    with np.load(A1) as source:
        raw_home = np.asarray(source["assignments"], dtype=np.int32)
        copy = np.asarray(source["copy_targets"], dtype=np.int32)
        sizes = np.asarray(source["sizes"], dtype=np.int32)
        centroids = np.asarray(source["centroids"], dtype=np.float32)
    has_copy = copy >= 0
    home = raw_home.copy()
    home[has_copy] = np.minimum(raw_home[has_copy], copy[has_copy])
    second = np.full(raw_home.shape[0], -1, dtype=np.int32)
    second[has_copy] = np.maximum(raw_home[has_copy], copy[has_copy])
    return home, second, raw_home, sizes, centroids


def coverage(home, copy, ground_truth, routes, device):
    return coverage_totals_with_copies(
        ground_truth, routes, home, copy,
        nprobes=(32, 64), batch_size=10000, device=device,
    ).astype(np.int64)


def organization_stats(home, copy, raw_home, a1_home, a1_copy, visits, coverage_values):
    sizes = (np.bincount(home, minlength=visits["visit32"].size)
             + np.bincount(copy[copy >= 0], minlength=visits["visit32"].size)).astype(np.int32)
    retained = (home == raw_home) | (copy == raw_home)
    changed = (home != a1_home) | (copy != a1_copy)
    return {
        "G32": int(coverage_values[0]), "G64": int(coverage_values[1]),
        "D32": int(np.dot(visits["visit32"], sizes)),
        "D64": int(np.dot(visits["visit64"], sizes)),
        "copies": int((copy >= 0).sum()),
        "single_position_ids": int((copy < 0).sum()),
        "dual_position_ids": int((copy >= 0).sum()),
        "raw_home_not_retained_ids": int((~retained).sum()),
        "raw_home_retained_ids": int(retained.sum()),
        "membership_changed_ids": int(changed.sum()),
        "list_distribution": list_distribution(sizes),
        "sizes": sizes,
    }


def run_stage_a(args, evaluator, current_home, current_copy, raw_home,
                initial_home, initial_copy, ground_truth, routes, visits, base_stats):
    support = np.load(args.output / "support.npy")
    eligible = np.flatnonzero(support >= 5)
    priority = np.zeros(support.shape[0], dtype=np.int64)
    g32, g64 = base_stats["G32"], base_stats["G64"]
    d32, d64 = base_stats["D32"], base_stats["D64"]
    copies = base_stats["copies"]
    started = time.perf_counter()
    for start in range(0, eligible.size, args.vector_batch_size):
        vector_ids = eligible[start:start + args.vector_batch_size]
        deltas = evaluator.evaluate(vector_ids, current_home, current_copy)
        feasible = (
            deltas["valid_combo"]
            & (deltas["dg32"] >= 0) & (deltas["dg64"] >= 0)
            & (deltas["dd32"] <= 0) & (deltas["dd64"] <= 0)
            & (deltas["dk"] <= 0)
            & (((deltas["dd32"] + deltas["dd64"]) < 0) | (deltas["dk"] < 0))
        )
        selected = select_rows(
            feasible, deltas["dg32"], deltas["dg64"], deltas["dd32"],
            deltas["dd64"], deltas["dk"], deltas["first_cell"], deltas["second_cell"])
        total_gain = deltas["dg32"] + deltas["dg64"]
        best_priority = total_gain.max(axis=1)
        selected_gain = np.where(
            selected >= 0,
            total_gain[np.arange(vector_ids.size), selected.clip(min=0)],
            0)
        priority[vector_ids] = best_priority - selected_gain
        changes = apply_selected(vector_ids, selected, deltas, current_home, current_copy)
        g32 += changes[0]
        g64 += changes[1]
        d32 += changes[2]
        d64 += changes[3]
        copies += changes[4]
        if (start // args.vector_batch_size + 1) % 50 == 0:
            print({"phase": "stage_a", "vectors": start + vector_ids.size,
                   "total": eligible.size, "G32": g32, "G64": g64,
                   "D32": d32, "D64": d64, "copies": copies}, flush=True)
    if np.any(priority[eligible] < 0):
        raise RuntimeError("Stage A produced a negative stage-B priority")
    coverage_values = coverage(current_home, current_copy, ground_truth, routes, args.device)
    stats = organization_stats(
        current_home, current_copy, raw_home, initial_home, initial_copy,
        visits, coverage_values)
    if (stats["G32"], stats["G64"], stats["D32"], stats["D64"], stats["copies"]) != (g32, g64, d32, d64, copies):
        raise RuntimeError("Stage A cumulative statistics do not match direct statistics")
    if stats["G32"] < base_stats["G32"] or stats["G64"] < base_stats["G64"]:
        raise RuntimeError("Stage A reduced global coverage")
    if stats["D32"] > base_stats["D32"] or stats["D64"] > base_stats["D64"] or stats["copies"] > 323279:
        raise RuntimeError("Stage A exceeded global resource constraints")
    np.save(args.output / "pre_home.npy", current_home)
    np.save(args.output / "pre_copy.npy", current_copy)
    np.save(args.output / "priority.npy", priority)
    stats["stage_seconds"] = time.perf_counter() - started
    return stats, priority


def run_stage_b(args, evaluator, current_home, current_copy, raw_home,
                initial_home, initial_copy, ground_truth, routes, visits,
                base_stats, pre_stats, priority):
    support = np.load(args.output / "support.npy")
    eligible = np.flatnonzero(support >= 5)
    order = eligible[np.lexsort((eligible, -priority[eligible]))]
    g32, g64 = pre_stats["G32"], pre_stats["G64"]
    d32, d64 = pre_stats["D32"], pre_stats["D64"]
    copies = pre_stats["copies"]
    started = time.perf_counter()
    for start in range(0, order.size, args.vector_batch_size):
        vector_ids = order[start:start + args.vector_batch_size]
        deltas = evaluator.evaluate(vector_ids, current_home, current_copy)
        for row, base in enumerate(vector_ids):
            total_gain = deltas["dg32"][row] + deltas["dg64"][row]
            total_cost = deltas["dd32"][row] + deltas["dd64"][row]
            improves = (
                (total_gain > 0)
                | ((total_gain == 0) & (total_cost < 0))
                | ((total_gain == 0) & (total_cost == 0) & (deltas["dk"][row] < 0))
            )
            feasible = (
                deltas["valid_combo"][row]
                & (g32 + deltas["dg32"][row] >= base_stats["G32"])
                & (g64 + deltas["dg64"][row] >= base_stats["G64"])
                & (d32 + deltas["dd32"][row] <= base_stats["D32"])
                & (d64 + deltas["dd64"][row] <= base_stats["D64"])
                & (copies + deltas["dk"][row] <= 323279)
                & improves
            )
            selected = select_rows(
                feasible[None, :], deltas["dg32"][row:row + 1],
                deltas["dg64"][row:row + 1], deltas["dd32"][row:row + 1],
                deltas["dd64"][row:row + 1], deltas["dk"][row:row + 1],
                deltas["first_cell"][row:row + 1], deltas["second_cell"][row:row + 1])
            changes = apply_selected(
                np.array([base]), selected, {
                    key: value[row:row + 1] for key, value in deltas.items()
                }, current_home, current_copy)
            g32 += changes[0]
            g64 += changes[1]
            d32 += changes[2]
            d64 += changes[3]
            copies += changes[4]
        if (start // args.vector_batch_size + 1) % 25 == 0:
            print({"phase": "stage_b", "vectors": start + vector_ids.size,
                   "total": order.size, "G32": g32, "G64": g64,
                   "D32": d32, "D64": d64, "copies": copies}, flush=True)
    coverage_values = coverage(current_home, current_copy, ground_truth, routes, args.device)
    stats = organization_stats(
        current_home, current_copy, raw_home, initial_home, initial_copy,
        visits, coverage_values)
    if (stats["G32"], stats["G64"], stats["D32"], stats["D64"], stats["copies"]) != (g32, g64, d32, d64, copies):
        raise RuntimeError("Stage B cumulative statistics do not match direct statistics")
    if stats["G32"] < base_stats["G32"] or stats["G64"] < base_stats["G64"]:
        raise RuntimeError("Stage B reduced global coverage below A1")
    if stats["D32"] > base_stats["D32"] or stats["D64"] > base_stats["D64"] or stats["copies"] > 323279:
        raise RuntimeError("Stage B exceeded global resource constraints")
    np.save(args.output / "final_home.npy", current_home)
    np.save(args.output / "final_copy.npy", current_copy)
    stats["stage_seconds"] = time.perf_counter() - started
    return stats


def build(args: argparse.Namespace) -> None:
    if (args.output / "organization_stats.json").exists():
        print({"phase": "build", "status": "existing"}, flush=True)
        return
    started = time.perf_counter()
    initial_home, initial_copy, raw_home, a1_sizes, centroids = normalized_initial()
    support = np.load(args.output / "support.npy")
    candidates = np.load(args.output / "candidates.npy")
    offsets = np.load(args.output / "offsets.npy")
    inverted_base = np.load(args.output / "inverted_base.npy", mmap_mode="r")
    inverted_query = np.load(args.output / "inverted_query.npy", mmap_mode="r")
    routes = open_int32_matrix(THETA1_ROUTES)
    ground_truth = open_int32_matrix(DATA / "query.train.gt.bin")
    visits_file = np.load(args.output / "visits.npz")
    visits = {key: np.asarray(visits_file[key], dtype=np.int64) for key in ("visit32", "visit64")}
    evaluator = ComboEvaluator(
        candidates, inverted_base, inverted_query, offsets, support, routes,
        visits["visit32"], visits["visit64"], torch.device(args.device),
        relation_batch=args.relation_batch_size)
    base_coverage = coverage(initial_home, initial_copy, ground_truth, routes, args.device)
    base_stats = organization_stats(
        initial_home, initial_copy, raw_home, initial_home, initial_copy,
        visits, base_coverage)
    if not np.array_equal(base_stats["sizes"], a1_sizes):
        raise RuntimeError("Normalized A1 membership changes A1 list sizes")
    if (args.output / "stage_a_stats.json").exists():
        current_home = np.load(args.output / "pre_home.npy")
        current_copy = np.load(args.output / "pre_copy.npy")
        priority = np.load(args.output / "priority.npy")
        pre_stats = json.loads((args.output / "stage_a_stats.json").read_text())
    else:
        current_home, current_copy = initial_home.copy(), initial_copy.copy()
        pre_stats, priority = run_stage_a(
            args, evaluator, current_home, current_copy, raw_home,
            initial_home, initial_copy, ground_truth, routes, visits, base_stats)
        write_json(args.output / "stage_a_stats.json", {
            key: value for key, value in pre_stats.items() if key != "sizes"})
    if (args.output / "final_stats.json").exists():
        final_home = np.load(args.output / "final_home.npy")
        final_copy = np.load(args.output / "final_copy.npy")
        final_stats = json.loads((args.output / "final_stats.json").read_text())
    else:
        final_home, final_copy = current_home.copy(), current_copy.copy()
        final_stats = run_stage_b(
            args, evaluator, final_home, final_copy, raw_home,
            initial_home, initial_copy, ground_truth, routes, visits,
            base_stats, pre_stats, priority)
        write_json(args.output / "final_stats.json", {
            key: value for key, value in final_stats.items() if key != "sizes"})
    low = support < 5
    if not np.array_equal(final_home[low], initial_home[low]) or not np.array_equal(final_copy[low], initial_copy[low]):
        raise RuntimeError("support<5 membership changed")
    final_sizes = (
        np.bincount(final_home, minlength=centroids.shape[0])
        + np.bincount(final_copy[final_copy >= 0], minlength=centroids.shape[0])
    ).astype(np.int32)
    lists, sizes = build_lists_from_positions(final_home, final_copy, centroids.shape[0])
    validate_lists_from_positions(lists, sizes, final_home, final_copy)
    if not np.array_equal(sizes, final_sizes):
        raise RuntimeError("Final materialized sizes differ from organization statistics")
    if int(np.dot(visits["visit32"], sizes)) != final_stats["D32"] or int(np.dot(visits["visit64"], sizes)) != final_stats["D64"]:
        raise RuntimeError("Final posting totals differ from materialized lists")
    config = json.loads((args.output / "config.json").read_text())
    if sha256_file(A1) != config["a1_sha256"] or sha256_file(THETA1) != config["theta1_sha256"]:
        raise RuntimeError("A1 or theta1 changed during organization")
    temporary = args.output / "ivf.tmp"
    with temporary.open("wb") as handle:
        np.savez(handle, centroids=centroids, assignments=final_home,
                 copy_targets=final_copy, raw_home=raw_home, lists=lists, sizes=sizes)
    os.replace(temporary, args.output / "ivf.npz")
    np.save(args.output / "final_home.npy", final_home)
    np.save(args.output / "final_copy.npy", final_copy)
    coverage_gain = final_stats["G32"] + final_stats["G64"] - base_stats["G32"] - base_stats["G64"]
    posting_change = final_stats["D32"] + final_stats["D64"] - base_stats["D32"] - base_stats["D64"]
    copy_change = final_stats["copies"] - base_stats["copies"]
    improvement = (
        (coverage_gain > 0)
        or (coverage_gain == 0 and posting_change < 0)
        or (coverage_gain == 0 and posting_change == 0 and copy_change < 0)
    )
    public_stats = {
        "A1": {key: value for key, value in base_stats.items() if key != "sizes"},
        "stage_A": {key: value for key, value in pre_stats.items() if key != "sizes"},
        "final": {key: value for key, value in final_stats.items() if key != "sizes"},
        "coverage_gain_total": coverage_gain,
        "posting_change_total": posting_change,
        "copy_change": copy_change,
        "nontrivial_improvement": bool(improvement),
        "direct_gt_full_passes_including_final_checks": 6,
        "inverted_relation_algorithm_passes": 2,
        "candidate_mask_calculations": evaluator.mask_calculations,
        "combination_cover_calculations": evaluator.combo_calculations,
        "build_seconds": time.perf_counter() - started,
        "final_posting_total": int(final_sizes.sum()),
        "code_version": version(),
    }
    write_json(args.output / "organization_stats.json", public_stats)
    print(public_stats, flush=True)


def evaluate_state(args: argparse.Namespace, label: str) -> None:
    from scripts.query_driven_ivf_loop import evaluate_exact, export_binary, read_csv, run_logged, write_csv
    index = A1 if label == "before" else args.output / "ivf.npz"
    directory = args.output / label
    metrics_path = directory / "validation_metrics.json"
    if metrics_path.exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    spec = {"directory": directory}
    export_binary(index, THETA1_ROUTING, directory / "ivf.bin")
    for nprobe in NPROBES:
        point = directory / "points" / f"n{nprobe:04d}"
        if (point / "route_timing.json").exists():
            continue
        command = [
            sys.executable, str(PROJECT_ROOT / "scripts/evaluate_ltr_router.py"),
            "--data", str(DATA), "--fixed-index", str(index),
            "--model", str(THETA1), "--model-family", "raw_d",
            "--initial-centroids", str(THETA1_ROUTING), "--output", str(point),
            "--split", "val", "--device", args.device, "--batch-size", "64",
            "--max-nprobe", str(nprobe), "--warmup", "5", "--repeats", "10",
            "--metric", "ip",
        ]
        run_logged(command, point / "route.log")
    evaluate_exact(args, spec, list(NPROBES[:-2]), directory / "points/n0128/routes.bin",
                   directory / "exact_val.csv", 10000)
    evaluate_exact(args, spec, [128], directory / "points/n0128/routes.bin",
                   directory / "exact_val_n128_b5000.csv", 5000)
    evaluate_exact(args, spec, [256], directory / "points/n0256/routes.bin",
                   directory / "exact_val_n256_b2500.csv", 2500)
    rows = (read_csv(directory / "exact_val.csv")
            + read_csv(directory / "exact_val_n128_b5000.csv")
            + read_csv(directory / "exact_val_n256_b2500.csv"))
    exact = {int(row["nprobe"]): row for row in rows}
    curve = []
    for nprobe in NPROBES:
        timing = json.loads((directory / "points" / f"n{nprobe:04d}/route_timing.json").read_text())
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
            "total_qps": 100000.0 / total,
            "recall_at_100": float(result["Recall@100"]),
            "recall_at_10": float(result["Recall@10"]),
            "mean_scanned": float(scan["mean_scanned"]),
            "p95_scanned": float(scan["p95_scanned"]),
        })
    write_csv(directory / "validation_curve.csv", curve)
    with np.load(index) as source:
        sizes = np.asarray(source["sizes"], dtype=np.int64)
        copies = np.asarray(source["copy_targets"])
    write_json(metrics_path, {
        "name": label, "model": str(THETA1), "routing_centroids": str(THETA1_ROUTING),
        "index": str(index), "metric": "ip", "normalize": False,
        "raw_query": str(DATA / "query.val.fbin"), "raw_base": str(DATA / "base.fbin"),
        "dedup": True, "overfetch": 2, "exact_repeat": 2,
        "n128_query_batch": 5000, "n256_query_batch": 2500,
        "copy_count": int((copies >= 0).sum()), "posting_total": int(sizes.sum()),
        "max_list_size": int(sizes.max()), "curve": curve, "code_version": version(),
    })
    print({"phase": "evaluate", "state": label, "status": "complete"}, flush=True)


def summarize(args: argparse.Namespace) -> None:
    protocol = json.loads((PARENT / "anchors.json").read_text())
    states, curves = {}, {}
    for label in ("before", "after"):
        metrics = json.loads((args.output / label / "validation_metrics.json").read_text())
        curves[label] = metrics["curve"]
        ordered = sorted(metrics["curve"], key=lambda row: row["recall_at_100"])
        recalls = np.asarray([row["recall_at_100"] for row in ordered])
        qps = np.asarray([row["total_qps"] for row in ordered])
        points = []
        for anchor in protocol["anchors"]:
            recall = anchor["recall_at_100"]
            covered = bool(recalls[0] <= recall <= recalls[-1])
            points.append({**anchor, "covered": covered,
                           "total_qps": float(np.interp(recall, recalls, qps)) if covered else None})
        states[label] = {
            "recall_range": [float(recalls[0]), float(recalls[-1])],
            "points": points,
            "uncovered_source_L": [point["source_L"] for point in points if not point["covered"]],
        }
    before, after = states["before"]["points"], states["after"]["points"]
    if any(not point["covered"] for point in before + after):
        comparison = {"mean_relative_qps_percent": None,
                      "reason": "At least one frozen Recall anchor is uncovered"}
    else:
        gains = [100.0 * (new["total_qps"] / old["total_qps"] - 1.0)
                 for new, old in zip(after, before)]
        comparison = {"mean_relative_qps_percent": float(np.mean(gains))}
    write_json(args.output / "summary.json", {
        "states": states, "after_over_before": comparison,
        "curves": curves, "protocol": protocol,
    })
    print(json.dumps({"after_over_before": comparison,
                      "after_uncovered": states["after"]["uncovered_source_L"]}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "build", "evaluate", "summarize", "run"])
    parser.add_argument("--stage", choices=["before", "after"])
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--vector-batch-size", type=int, default=8192)
    parser.add_argument("--relation-batch-size", type=int, default=1000000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if min(args.batch_size, args.vector_batch_size, args.relation_batch_size) <= 0:
        raise ValueError("Batch sizes must be positive")
    if args.action == "prepare":
        prepare(args)
    elif args.action == "build":
        build(args)
    elif args.action == "evaluate":
        if args.stage is None:
            raise ValueError("--stage is required")
        evaluate_state(args, args.stage)
    elif args.action == "summarize":
        summarize(args)
    else:
        prepare(args)
        build(args)
        stats = json.loads((args.output / "organization_stats.json").read_text())
        if not stats["nontrivial_improvement"]:
            print({"status": "stopped", "reason": "The fixed rule found no improvement"}, flush=True)
            return
        evaluate_state(args, "before")
        evaluate_state(args, "after")
        summarize(args)


if __name__ == "__main__":
    main()
