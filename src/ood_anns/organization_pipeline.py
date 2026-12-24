from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from ood_anns.entry_router import open_int32_matrix
from ood_anns.fbin import write_json
from ood_anns.query_demand_membership import (
    ComboEvaluator, apply_selected, build_lists_from_positions,
    list_distribution, make_combo_spec, select_rows, validate_lists_from_positions,
)
from ood_anns.query_reassignment import coverage_totals_with_copies
from scripts.analyze_ivf_motivation import compute_support
from scripts.build_query_demand_membership import demand_top4


def prepare_shared(dataset: dict, output: Path, device: torch.device, batch_size: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    raw_path = Path(dataset["raw_ivf"]["path"])
    with np.load(raw_path) as source:
        raw_home = np.asarray(source["assignments"], dtype=np.int32)
    ground_truth = open_int32_matrix(Path(dataset["root"]) / "query.train.gt.bin")
    support_path = output / "support.npy"
    if support_path.exists():
        support = np.load(support_path)
    else:
        support = compute_support(ground_truth, raw_home.shape[0])
        np.save(support_path, support)
    if not (output / "offsets.npy").exists():
        offsets = np.zeros(raw_home.shape[0] + 1, dtype=np.int64)
        np.cumsum(support.astype(np.int64), out=offsets[1:])
        np.save(output / "offsets.npy", offsets)
    if not (output / "inverted_base.npy").exists():
        base_parts, query_parts = [], []
        for start in range(0, ground_truth.shape[0], 10000):
            ids = np.asarray(ground_truth[start:start + 10000], dtype=np.int32)
            base_parts.append(ids.reshape(-1))
            query_parts.append(np.repeat(
                np.arange(start, start + ids.shape[0], dtype=np.int32), ids.shape[1]))
        bases = np.concatenate(base_parts)
        queries = np.concatenate(query_parts)
        order = np.argsort(bases, kind="stable")
        np.save(output / "inverted_base.npy", bases[order])
        np.save(output / "inverted_query.npy", queries[order])
    if not (output / "demand_top4.npy").exists():
        top4 = demand_top4(ground_truth, raw_home, support, device, batch_size)
        np.save(output / "demand_top4.npy", top4)


def make_candidates(
    raw_home: np.ndarray,
    current_home: np.ndarray,
    current_copy: np.ndarray,
    demand: np.ndarray,
) -> np.ndarray:
    candidates = np.full((raw_home.shape[0], 7), -1, dtype=np.int32)
    candidates[:, :4] = demand
    for cells in (raw_home, current_home, current_copy):
        present = (candidates == cells[:, None]).any(axis=1)
        counts = (candidates >= 0).sum(axis=1)
        insert = (cells >= 0) & ~present & (counts < 7)
        rows = np.flatnonzero(insert)
        candidates[rows, counts[rows]] = cells[rows]
    if not np.all((candidates == current_home[:, None]).any(axis=1)):
        raise RuntimeError("Current home missing from candidates")
    has_copy = current_copy >= 0
    if not np.all((candidates[has_copy] == current_copy[has_copy, None]).any(axis=1)):
        raise RuntimeError("Current copy missing from candidates")
    return candidates


def route_visits(routes, nlist: int) -> dict[str, np.ndarray]:
    return {
        "visit32": np.bincount(routes[:, :32].reshape(-1), minlength=nlist).astype(np.int64),
        "visit64": np.bincount(routes.reshape(-1), minlength=nlist).astype(np.int64),
    }


def membership_stats(
    home: np.ndarray,
    copy: np.ndarray,
    raw_home: np.ndarray,
    initial_home: np.ndarray,
    initial_copy: np.ndarray,
    visits: dict[str, np.ndarray],
    ground_truth,
    routes,
    device: torch.device,
) -> dict:
    nlist = visits["visit32"].size
    sizes = (np.bincount(home, minlength=nlist)
             + np.bincount(copy[copy >= 0], minlength=nlist)).astype(np.int32)
    coverage = coverage_totals_with_copies(
        ground_truth, routes, home, copy,
        nprobes=(32, 64), batch_size=10000, device=device).astype(np.int64)
    retained = (home == raw_home) | (copy == raw_home)
    changed = (home != initial_home) | (copy != initial_copy)
    return {
        "G32": int(coverage[0]), "G64": int(coverage[1]),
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


def public_stats(stats: dict) -> dict:
    return {key: value for key, value in stats.items() if key != "sizes"}


def cap_106(value: int) -> int:
    return (106 * int(value)) // 100


def copy_cap(dataset: dict) -> int:
    if dataset.get("name") == "laion10m" or dataset.get("key") == "laion10m":
        return 323279
    n = dataset["base"]["shape"][0]
    return (n * 323279 + 10004480 - 1) // 10004480


def save_ivf(path: Path, centroids: np.ndarray, home: np.ndarray,
             copy: np.ndarray, lists: np.ndarray, sizes: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, centroids=centroids, assignments=home,
                 copy_targets=copy, lists=lists, sizes=sizes)
    os.replace(temporary, path)


def legal_combo_mask(mode: str, deltas: dict, raw_home: np.ndarray, spec,
                     vector_ids: np.ndarray) -> np.ndarray:
    legal = deltas["valid_combo"].copy()
    if mode == "OM":
        legal &= spec.k[None, :] == 1
    elif mode == "OC":
        batch_home = raw_home[vector_ids, None]
        legal &= ((deltas["first_cell"] == batch_home)
                  | (deltas["second_cell"] == batch_home))
    elif mode != "OMC":
        raise ValueError(mode)
    return legal


def run_stage_a(
    *, mode: str, evaluator: ComboEvaluator, current_home: np.ndarray,
    current_copy: np.ndarray, raw_home: np.ndarray, initial_home: np.ndarray,
    initial_copy: np.ndarray, ground_truth, routes, visits, start_stats: dict,
    floor: dict, support: np.ndarray, vector_batch_size: int,
) -> tuple[dict, np.ndarray]:
    spec = evaluator.spec
    eligible = np.flatnonzero(support >= 5)
    priority = np.zeros(support.shape[0], dtype=np.int64)
    g32, g64 = start_stats["G32"], start_stats["G64"]
    d32, d64 = start_stats["D32"], start_stats["D64"]
    copies = start_stats["copies"]
    started = time.perf_counter()
    for start in range(0, eligible.size, vector_batch_size):
        vector_ids = eligible[start:start + vector_batch_size]
        deltas = evaluator.evaluate(vector_ids, current_home, current_copy)
        legal = legal_combo_mask(mode, deltas, raw_home, spec, vector_ids)
        feasible = (
            legal & (deltas["dg32"] >= 0) & (deltas["dg64"] >= 0)
            & (deltas["dd32"] <= 0) & (deltas["dd64"] <= 0)
            & (deltas["dk"] <= 0)
            & (((deltas["dd32"] + deltas["dd64"]) < 0) | (deltas["dk"] < 0))
        )
        selected = select_rows(
            feasible, deltas["dg32"], deltas["dg64"], deltas["dd32"],
            deltas["dd64"], deltas["dk"], deltas["first_cell"], deltas["second_cell"])
        total_gain = deltas["dg32"] + deltas["dg64"]
        best = np.where(legal, total_gain, -(1 << 50)).max(axis=1)
        selected_gain = np.where(
            selected >= 0, total_gain[np.arange(vector_ids.size), selected.clip(min=0)], 0)
        priority[vector_ids] = best - selected_gain
        changes = apply_selected(vector_ids, selected, deltas, current_home, current_copy)
        g32 += changes[0]
        g64 += changes[1]
        d32 += changes[2]
        d64 += changes[3]
        copies += changes[4]
        if (start // vector_batch_size + 1) % 50 == 0:
            print({"phase": "organization_a", "mode": mode,
                   "vectors": start + vector_ids.size, "total": eligible.size}, flush=True)
    stats = membership_stats(
        current_home, current_copy, raw_home, initial_home, initial_copy,
        visits, ground_truth, routes, evaluator.device)
    if (stats["G32"], stats["G64"], stats["D32"], stats["D64"], stats["copies"]) != (g32, g64, d32, d64, copies):
        raise RuntimeError("Stage A cumulative and direct statistics differ")
    if stats["G32"] < floor["G32"] or stats["G64"] < floor["G64"]:
        raise RuntimeError("Stage A violated coverage floor")
    if stats["D32"] > floor["D32"] or stats["D64"] > floor["D64"] or stats["copies"] > floor["K"]:
        raise RuntimeError("Stage A violated resource cap")
    if np.any(priority[eligible] < 0):
        raise RuntimeError("Negative stage-B priority")
    stats["stage_seconds"] = time.perf_counter() - started
    return stats, priority


def run_stage_b(
    *, mode: str, evaluator: ComboEvaluator, current_home: np.ndarray,
    current_copy: np.ndarray, raw_home: np.ndarray, initial_home: np.ndarray,
    initial_copy: np.ndarray, ground_truth, routes, visits, start_stats: dict,
    floor: dict, support: np.ndarray, priority: np.ndarray, vector_batch_size: int,
) -> dict:
    spec = evaluator.spec
    eligible = np.flatnonzero(support >= 5)
    order = eligible[np.lexsort((eligible, -priority[eligible]))]
    g32, g64 = start_stats["G32"], start_stats["G64"]
    d32, d64 = start_stats["D32"], start_stats["D64"]
    copies = start_stats["copies"]
    started = time.perf_counter()
    for start in range(0, order.size, vector_batch_size):
        vector_ids = order[start:start + vector_batch_size]
        deltas = evaluator.evaluate(vector_ids, current_home, current_copy)
        legal = legal_combo_mask(mode, deltas, raw_home, spec, vector_ids)
        for row, base in enumerate(vector_ids):
            total_gain = deltas["dg32"][row] + deltas["dg64"][row]
            total_cost = deltas["dd32"][row] + deltas["dd64"][row]
            improves = (
                (total_gain > 0)
                | ((total_gain == 0) & (total_cost < 0))
                | ((total_gain == 0) & (total_cost == 0) & (deltas["dk"][row] < 0))
            )
            feasible = (
                legal[row]
                & (g32 + deltas["dg32"][row] >= floor["G32"])
                & (g64 + deltas["dg64"][row] >= floor["G64"])
                & (d32 + deltas["dd32"][row] <= floor["D32"])
                & (d64 + deltas["dd64"][row] <= floor["D64"])
                & (copies + deltas["dk"][row] <= floor["K"])
                & improves
            )
            selected = select_rows(
                feasible[None, :], deltas["dg32"][row:row + 1],
                deltas["dg64"][row:row + 1], deltas["dd32"][row:row + 1],
                deltas["dd64"][row:row + 1], deltas["dk"][row:row + 1],
                deltas["first_cell"][row:row + 1], deltas["second_cell"][row:row + 1])
            changes = apply_selected(
                np.array([base]), selected,
                {key: value[row:row + 1] for key, value in deltas.items()},
                current_home, current_copy)
            g32 += changes[0]
            g64 += changes[1]
            d32 += changes[2]
            d64 += changes[3]
            copies += changes[4]
        if (start // vector_batch_size + 1) % 25 == 0:
            print({"phase": "organization_b", "mode": mode,
                   "vectors": start + vector_ids.size, "total": order.size}, flush=True)
    stats = membership_stats(
        current_home, current_copy, raw_home, initial_home, initial_copy,
        visits, ground_truth, routes, evaluator.device)
    if (stats["G32"], stats["G64"], stats["D32"], stats["D64"], stats["copies"]) != (g32, g64, d32, d64, copies):
        raise RuntimeError("Stage B cumulative and direct statistics differ")
    if stats["G32"] < floor["G32"] or stats["G64"] < floor["G64"]:
        raise RuntimeError("Stage B violated coverage floor")
    if stats["D32"] > floor["D32"] or stats["D64"] > floor["D64"] or stats["copies"] > floor["K"]:
        raise RuntimeError("Stage B violated resource cap")
    stats["stage_seconds"] = time.perf_counter() - started
    return stats


def run_organization(
    *, dataset: dict, dataset_key: str, mode: str, round_index: int,
    current_home: np.ndarray, current_copy: np.ndarray, raw_home: np.ndarray,
    routes, ground_truth, support: np.ndarray, inverted_base, inverted_query,
    offsets: np.ndarray, demand: np.ndarray, device: torch.device,
    output: Path, vector_batch_size: int = 8192, relation_batch_size: int = 1000000,
) -> dict:
    if mode not in {"OM", "OC", "OMC"}:
        raise ValueError(mode)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with np.load(dataset["raw_ivf"]["path"]) as source:
        centroids = np.asarray(source["centroids"], dtype=np.float32)
    candidates = make_candidates(raw_home, current_home, current_copy, demand)
    visits = route_visits(routes, centroids.shape[0])
    initial_home, initial_copy = current_home.copy(), current_copy.copy()
    start_stats = membership_stats(
        current_home, current_copy, raw_home, initial_home, initial_copy,
        visits, ground_truth, routes, device)
    raw_copy = np.full(raw_home.shape[0], -1, dtype=np.int32)
    raw_stats = membership_stats(
        raw_home, raw_copy, raw_home, initial_home, initial_copy,
        visits, ground_truth, routes, device)
    if round_index == 1:
        floor = {
            "G32": raw_stats["G32"], "G64": raw_stats["G64"],
            "D32": cap_106(raw_stats["D32"]), "D64": cap_106(raw_stats["D64"]),
            "K": copy_cap({**dataset, "key": dataset_key}),
        }
    else:
        floor = {
            "G32": start_stats["G32"], "G64": start_stats["G64"],
            "D32": max(start_stats["D32"], cap_106(raw_stats["D32"])),
            "D64": max(start_stats["D64"], cap_106(raw_stats["D64"])),
            "K": copy_cap({**dataset, "key": dataset_key}),
        }
    evaluator = ComboEvaluator(
        candidates, inverted_base, inverted_query, offsets, support, routes,
        visits["visit32"], visits["visit64"], device,
        relation_batch=relation_batch_size, combo_spec=make_combo_spec(7))
    pre_stats, priority = run_stage_a(
        mode=mode, evaluator=evaluator, current_home=current_home,
        current_copy=current_copy, raw_home=raw_home, initial_home=initial_home,
        initial_copy=initial_copy, ground_truth=ground_truth, routes=routes,
        visits=visits, start_stats=start_stats, floor=floor, support=support,
        vector_batch_size=vector_batch_size)
    final_stats = run_stage_b(
        mode=mode, evaluator=evaluator, current_home=current_home,
        current_copy=current_copy, raw_home=raw_home, initial_home=initial_home,
        initial_copy=initial_copy, ground_truth=ground_truth, routes=routes,
        visits=visits, start_stats=pre_stats, floor=floor, support=support,
        priority=priority, vector_batch_size=vector_batch_size)
    low = support < 5
    if not np.array_equal(current_home[low], initial_home[low]) or not np.array_equal(current_copy[low], initial_copy[low]):
        raise RuntimeError("support<5 membership changed")
    lists, sizes = build_lists_from_positions(current_home, current_copy, centroids.shape[0])
    validate_lists_from_positions(lists, sizes, current_home, current_copy)
    if not np.array_equal(sizes, final_stats["sizes"]):
        raise RuntimeError("Materialized and organization sizes differ")
    save_ivf(output / "ivf.npz", centroids, current_home, current_copy, lists, sizes)
    report = {
        "mode": mode, "round": round_index, "budget": floor,
        "start": public_stats(start_stats), "raw_A0": public_stats(raw_stats),
        "stage_A": public_stats(pre_stats), "final": public_stats(final_stats),
        "candidate_mask_calculations": evaluator.mask_calculations,
        "combination_cover_calculations": evaluator.combo_calculations,
        "organization_seconds": time.perf_counter() - started,
        "model_index": str(output / "ivf.npz"),
    }
    write_json(output / "organization.json", report)
    return report
