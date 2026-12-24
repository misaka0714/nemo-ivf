#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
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
from ood_anns.fbin import open_fbin, sha256_file, write_int32_matrix, write_json  # noqa: E402
from ood_anns.ivf_joint import routing_scores, scan_budget_loss, ste_probe_mask  # noqa: E402
from ood_anns.navigation import ResidualProjector  # noqa: E402
from ood_anns.query_driven_ivf import (  # noqa: E402
    copy_gain_units, load_raw_d_router, membership_coverage,
    membership_swap_efficiency_loss, membership_target, route_visit_counts,
    scan_totals_from_visits, select_copy_targets,
)
from ood_anns.query_reassignment import (  # noqa: E402
    build_inverted_lists_with_copies, coverage_totals_with_copies,
    propose_candidate_cells, select_representative_queries,
    validate_inverted_lists_with_copies,
)
from scripts.evaluate_parametric_router import generate_routes  # noqa: E402

DATA = Path("/root/datasets/jointnav/laion10m-ood-raw-ip")
RAW_INDEX = Path("/root/datasets/jointnav/laion10m-ood/ivf/n16384_s640k_ip/raw_ivf.npz")
THETA0 = PROJECT_ROOT / "runs/ltr_lira_ood_ivf/laion_raw_ip/raw_d_seed42/model.pt"
THETA0_ROUTING = THETA0.parent / "routing_centroids.npy"
BASELINE_INDEX = PROJECT_ROOT / "runs/ltr_lira_ood_ivf/laion_raw_ip/duplication_raw_d_round1_seed42/model_ivf.npz"
BASELINE_VALIDATION_SUMMARY = BASELINE_INDEX.parent / "validation_summary.json"
ANCHOR_SUMMARY = PROJECT_ROOT / "runs/ltr_lira_ood_ivf/laion_raw_ip/public_summary.json"
EXACT_BACKEND = PROJECT_ROOT / "third_party/CORAL/build/tests/test_joint_ivf_pipeline"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/query_driven_ivf_loop/laion_raw_ip_seed42"
NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
TRAIN_NPROBES = (32, 64, 128, 256)
COPY_BUDGET = 323279
TEMPERATURE = 0.05948061868548393


def atomic_npy(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values)
    os.replace(temporary, path)


def save_index(path: Path, centroids: np.ndarray, assignments: np.ndarray,
               copies: np.ndarray, lists: np.ndarray, sizes: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, centroids=centroids, assignments=assignments,
                 copy_targets=copies, lists=lists, sizes=sizes)
    os.replace(temporary, path)


def export_binary(index_path: Path, routing_path: Path, output_path: Path) -> None:
    if output_path.exists():
        return
    with np.load(index_path) as source:
        lists = np.asarray(source["lists"], dtype="<i4")
        sizes = np.asarray(source["sizes"], dtype="<i4")
    centroids = np.asarray(np.load(routing_path), dtype="<f4")
    nlist, dimensions = centroids.shape
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    started = time.perf_counter()
    with temporary.open("wb") as handle:
        handle.write(struct.pack("<IIIQ", nlist, dimensions, lists.shape[1], int(sizes.sum())))
        handle.write(centroids.tobytes())
        handle.write(sizes.tobytes())
        handle.write(lists.tobytes())
    os.replace(temporary, output_path)
    print({"phase": "export", "seconds": time.perf_counter() - started}, flush=True)


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print({"command": " ".join(command), "log": str(log_path)}, flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed with exit {result.returncode}; see {log_path}")


def read_csv(path: Path) -> list[dict[str, float]]:
    with path.open() as handle:
        return [{key.strip(): float(value) for key, value in row.items()}
                for row in csv.DictReader(handle, skipinitialspace=True)]


def write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def code_version() -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True).splitlines()
    return {"commit": commit, "dirty_paths": dirty,
            "entry_sha256": sha256_file(__file__),
            "module_sha256": sha256_file(PROJECT_ROOT / "src/ood_anns/query_driven_ivf.py")}


def round_dir(output: Path, index: int) -> Path:
    return output / f"round_{index:02d}"


def state_spec(output: Path, name: str) -> dict:
    if name in {"I0", "B"}:
        directory = output / name
        model, routing = THETA0, THETA0_ROUTING
        index = RAW_INDEX if name == "I0" else BASELINE_INDEX
    else:
        directory = round_dir(output, int(name[1:]))
        model, routing = directory / "model.pt", directory / "routing_centroids.npy"
        index = directory / "ivf.npz"
    return {"name": name, "directory": directory, "model": model,
            "routing": routing, "index": index}


def coverage_report(totals: np.ndarray, query_count: int) -> dict:
    return {"covered_gt_at_32_64": [int(value) for value in totals],
            "fraction_at_32_64": [float(value / (query_count * 100)) for value in totals]}


def scan_report(visit32: np.ndarray, visit64: np.ndarray,
                sizes: np.ndarray, query_count: int) -> dict:
    total32 = scan_totals_from_visits(visit32, sizes)
    total64 = scan_totals_from_visits(visit64, sizes)
    return {"posting_scans_at_32_64": [total32, total64],
            "mean_per_query_at_32_64": [total32 / query_count, total64 / query_count]}


def prepare(args: argparse.Namespace) -> None:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    required = [THETA0, THETA0_ROUTING, RAW_INDEX, BASELINE_INDEX, EXACT_BACKEND]
    required += [DATA / name for name in (
        "base.fbin", "query.train.fbin", "query.train.gt.bin",
        "query.val.fbin", "query.val.gt.bin")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError({"missing_required_artifacts": missing})
    with np.load(RAW_INDEX) as source:
        centroids = np.asarray(source["centroids"], dtype=np.float32)
        raw_sizes = np.asarray(source["sizes"], dtype=np.int64)
    checkpoint = torch.load(THETA0, map_location="cpu", weights_only=False)
    expected = centroids + checkpoint["centroid_delta"].numpy()
    if not np.array_equal(expected, np.load(THETA0_ROUTING)):
        raise RuntimeError("theta0 routing_centroids is not exactly Raw C0 + centroid_delta")
    with np.load(BASELINE_INDEX) as source:
        copies = np.asarray(source["copy_targets"])
        sizes = np.asarray(source["sizes"], dtype=np.int64)
        home = np.asarray(source["assignments"])
    if int((copies >= 0).sum()) != COPY_BUDGET or int(sizes.sum()) != 10327759:
        raise RuntimeError("Frozen baseline cardinality differs from the specification")
    if np.any(copies[copies >= 0] == home[copies >= 0]):
        raise RuntimeError("Frozen baseline contains a copy in its Raw home")
    anchor_source = json.loads(ANCHOR_SUMMARY.read_text())
    anchors = [{"source_L": int(point["L"]), "recall_at_100": float(point["recall_at_100"])}
               for point in anchor_source["points"]["42"]]
    if len(anchors) != 11:
        raise RuntimeError("The frozen anchor source does not contain 11 points")
    baseline_validation = json.loads(BASELINE_VALIDATION_SUMMARY.read_text())
    baseline_recalls = [float(row["recall_at_100"])
                        for row in baseline_validation["fixed_nprobe"]["model"]]
    if any(not min(baseline_recalls) <= anchor["recall_at_100"] <= max(baseline_recalls)
           for anchor in anchors):
        raise RuntimeError("Historical validation B cannot cover a frozen Recall anchor")
    anchor_payload = {
        "source": str(ANCHOR_SUMMARY), "source_seed": "42",
        "public_queries_executed_in_this_loop": False,
        "baseline_validation_range_source": str(BASELINE_VALIDATION_SUMMARY),
        "anchors": anchors,
        "historical_b_validation_recall_range": [min(baseline_recalls), max(baseline_recalls)],
        "interpolation": "np.interp over total_qps sorted by recall_at_100; no extrapolation",
        "summary_formula": "Mean relative QPS over all 11 anchors; null unless both states cover every anchor",
    }
    formal_started = (any(output.glob("round_*/organization.json"))
                      or any(output.glob("*/validation_metrics.json")))
    existing_anchors = output / "anchors.json"
    if formal_started and existing_anchors.exists() and json.loads(existing_anchors.read_text()) != anchor_payload:
        raise RuntimeError("Frozen anchors differ after formal execution started")
    if not formal_started:
        write_json(existing_anchors, anchor_payload)
    config = {
        "data": str(DATA), "raw_index": str(RAW_INDEX), "theta0": str(THETA0),
        "baseline_index": str(BASELINE_INDEX), "metric": "ip", "normalize": False,
        "seed": 42, "rounds": 3, "nlist": int(centroids.shape[0]),
        "raw_base_count": int(raw_sizes.sum()), "copy_budget": COPY_BUDGET,
        "build_queries": 1000000, "validation_queries": 100000,
        "route_batch_size": 64, "route_warmup": 5, "route_repeats": 10,
        "exact_repeat": 2, "exact_query_batch": 10000, "exact_query_batch_n256": 5000,
        "dedup": True, "overfetch": 2, "nprobes": list(NPROBES),
        "train_nprobes": list(TRAIN_NPROBES), "train_steps_per_round": 15625,
        "train_batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001,
        "grad_clip": 5.0, "temperature": TEMPERATURE, "device": args.device,
        "code_version": code_version(),
    }
    if not formal_started:
        write_json(output / "config.json", config)
    print({"phase": "prepare", "anchors": len(anchors)}, flush=True)


def organize(args: argparse.Namespace, round_index: int) -> None:
    output = args.output
    directory = round_dir(output, round_index)
    report_path = directory / "organization.json"
    if report_path.exists():
        print({"phase": "organize", "round": round_index, "status": "existing"}, flush=True)
        return
    directory.mkdir(parents=True, exist_ok=True)
    parent_model = THETA0 if round_index == 1 else round_dir(output, round_index - 1) / "model.pt"
    previous_index = RAW_INDEX if round_index == 1 else round_dir(output, round_index - 1) / "ivf.npz"
    if not parent_model.exists() or not previous_index.exists():
        raise FileNotFoundError("Parent state is incomplete")
    organization_config = {
        "round": round_index, "parent_model": str(parent_model),
        "parent_index": str(previous_index), "raw_index": str(RAW_INDEX),
        "copy_budget": COPY_BUDGET, "route_width": 64,
        "utility_nprobes": [32, 64], "code_version": code_version(),
    }
    write_json(directory / "organization_config.json", organization_config)
    started = time.perf_counter()
    with np.load(RAW_INDEX) as source:
        centroids = np.asarray(source["centroids"], dtype=np.float32)
        assignments = np.asarray(source["assignments"], dtype=np.int32)
        raw_sizes = np.asarray(source["sizes"], dtype=np.int64)
    with np.load(previous_index) as source:
        previous_sizes = np.asarray(source["sizes"], dtype=np.int64)
        previous_copies = (np.asarray(source["copy_targets"], dtype=np.int32)
                           if "copy_targets" in source.files
                           else np.full(assignments.shape, -1, dtype=np.int32))
    device = torch.device(args.device)
    model, _ = load_raw_d_router(parent_model, centroids, device)
    queries = open_fbin(DATA / "query.train.fbin")
    ground_truth = open_int32_matrix(DATA / "query.train.gt.bin")
    route_started = time.perf_counter()
    routes = generate_routes(
        model, queries, torch.from_numpy(raw_sizes.astype(np.float32)).to(device),
        64, 64, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    route_seconds = time.perf_counter() - route_started
    write_int32_matrix(directory / "build_routes.bin", routes)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    support, _, representative = select_representative_queries(
        ground_truth, assignments.shape[0], batch_size=10000)
    candidates = propose_candidate_cells(assignments, routes, support, representative)
    visit32 = route_visit_counts(routes, centroids.shape[0], 32)
    visit64 = route_visit_counts(routes, centroids.shape[0], 64)
    gain_units = copy_gain_units(
        ground_truth, routes, assignments, candidates,
        nprobes=(32, 64), batch_size=10000, device=device)
    copies, selection = select_copy_targets(
        assignments, candidates, support, gain_units, visit32 + visit64, COPY_BUDGET)
    lists, sizes = build_inverted_lists_with_copies(
        assignments, copies, centroids.shape[0])
    validate_inverted_lists_with_copies(lists, sizes, assignments, copies)
    save_index(directory / "ivf.npz", centroids, assignments, copies,
               lists, sizes.astype(np.int32))
    del lists
    raw_copies = np.full(assignments.shape[0], -1, dtype=np.int32)
    coverage = {}
    for label, targets in (("raw", raw_copies), ("previous", previous_copies),
                           ("new", copies)):
        if label == "previous" and round_index == 1:
            coverage[label] = coverage["raw"]
            continue
        totals = coverage_totals_with_copies(
            ground_truth, routes, assignments, targets,
            nprobes=(32, 64), batch_size=10000, device=device)
        coverage[label] = coverage_report(totals, ground_truth.shape[0])
    if any(new < raw for new, raw in zip(
            coverage["new"]["covered_gt_at_32_64"],
            coverage["raw"]["covered_gt_at_32_64"])):
        raise RuntimeError("New lists reduce Raw GT coverage under frozen routes")
    scans = {
        "raw": scan_report(visit32, visit64, raw_sizes, ground_truth.shape[0]),
        "previous": scan_report(visit32, visit64, previous_sizes, ground_truth.shape[0]),
        "new": scan_report(visit32, visit64, sizes, ground_truth.shape[0]),
    }
    report = {
        **organization_config, "build_route_seconds": route_seconds,
        "organization_seconds": time.perf_counter() - started,
        "selection": selection, "coverage": coverage, "posting_scans": scans,
        "copy_count": int((copies >= 0).sum()), "posting_total": int(sizes.sum()),
        "posting_increase_over_raw": int(sizes.sum() - raw_sizes.sum()),
        "max_list_size": int(sizes.max()),
        "max_list_increase_over_raw": int((sizes.astype(np.int64) - raw_sizes).max()),
        "changed_copy_target_count": int((copies != previous_copies).sum()),
        "index": str(directory / "ivf.npz"),
        "build_routes": str(directory / "build_routes.bin"),
    }
    write_json(report_path, report)
    print({"phase": "organize", "round": round_index,
           "copies": report["copy_count"], "seconds": report["organization_seconds"]}, flush=True)


def train(args: argparse.Namespace, round_index: int) -> None:
    directory = round_dir(args.output, round_index)
    complete = all((directory / name).exists() for name in (
        "model.pt", "routing_centroids.npy", "history.json", "state.json"))
    if complete:
        print({"phase": "train", "round": round_index, "status": "existing"}, flush=True)
        return
    organization = json.loads((directory / "organization.json").read_text())
    parent_model = Path(organization["parent_model"])
    with np.load(RAW_INDEX) as source:
        centroids_np = np.asarray(source["centroids"], dtype=np.float32)
        assignments = np.asarray(source["assignments"], dtype=np.int32)
    with np.load(directory / "ivf.npz") as source:
        copy_targets = np.asarray(source["copy_targets"], dtype=np.int32)
        sizes_np = np.asarray(source["sizes"], dtype=np.float32)
    device = torch.device(args.device)
    checkpoint = torch.load(parent_model, map_location=device, weights_only=False)
    projector = ResidualProjector(checkpoint["dimensions"]).to(device)
    projector.load_state_dict(checkpoint["query_projector"])
    centroids = torch.from_numpy(centroids_np).to(device)
    centroids.requires_grad_(False)
    centroid_delta = torch.nn.Parameter(checkpoint["centroid_delta"].to(device).clone())
    initial_delta = centroid_delta.detach().clone()
    initial_projector = {key: value.detach().clone()
                         for key, value in projector.state_dict().items()}
    parameters = list(projector.parameters()) + [centroid_delta]
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.0001)
    cell_sizes = torch.from_numpy(sizes_np).to(device)
    budget_per_probe = float(sizes_np.mean())
    queries = open_fbin(DATA / "query.train.fbin")
    ground_truth = open_int32_matrix(DATA / "query.train.gt.bin")
    query_order = np.random.default_rng(42).permutation(queries.shape[0])
    losses = []
    nprobe_counts = {str(value): 0 for value in TRAIN_NPROBES}
    membership_stats = {}
    started = time.perf_counter()
    projector.train()
    for step in range(15625):
        query_ids = query_order[step * 64:min((step + 1) * 64, queries.shape[0])]
        raw_query = torch.from_numpy(np.asarray(queries[query_ids])).to(device)
        gt_ids = np.asarray(ground_truth[query_ids, :100], dtype=np.int64)
        home = torch.from_numpy(assignments[gt_ids]).to(device=device, dtype=torch.int64)
        copies = torch.from_numpy(copy_targets[gt_ids]).to(device=device, dtype=torch.int64)
        target = membership_target(home, copies, centroids.shape[0])
        if step == 0:
            target_sums = target.sum(dim=1)
            if not torch.allclose(target_sums, torch.ones(target.shape[0], device=device), atol=1e-5):
                raise RuntimeError("Membership CE target does not sum to one")
            membership_stats = {
                "first_batch_dual_gt_fraction": float((copies >= 0).float().mean()),
                "first_batch_target_sum_min": float(target_sums.min()),
                "first_batch_target_sum_max": float(target_sums.max()),
            }
        nav_query = projector(raw_query)
        routing_centroids = centroids + centroid_delta
        current_nprobe = TRAIN_NPROBES[step % len(TRAIN_NPROBES)]
        nprobe_counts[str(current_nprobe)] += 1
        probe_mask, selected = ste_probe_mask(
            nav_query, routing_centroids, nprobe=current_nprobe,
            temperature=TEMPERATURE, metric="ip")
        scores = routing_scores(nav_query, routing_centroids, metric="ip")
        cross_entropy = -(target * torch.log_softmax(scores / TEMPERATURE, dim=1)).sum(dim=1).mean()
        covered = membership_coverage(probe_mask, home, copies)
        hard_coverage = (1.0 - covered).mean()
        swap = membership_swap_efficiency_loss(
            scores, target, home, copies, selected, cell_sizes, TEMPERATURE)
        budget = scan_budget_loss(
            probe_mask, cell_sizes, target_budget=budget_per_probe * current_nprobe)
        loss = cross_entropy + hard_coverage + 0.1 * budget + swap
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
        optimizer.step()
        losses.append([float(cross_entropy.detach()), float(hard_coverage.detach()),
                       float(budget.detach()), float(swap.detach())])
        if (step + 1) % 100 == 0:
            print({"phase": "train", "round": round_index, "step": step + 1,
                   "steps": 15625, "nprobe": current_nprobe, "ce": losses[-1][0],
                   "coverage": losses[-1][1], "budget": losses[-1][2],
                   "swap": losses[-1][3]}, flush=True)
    training_seconds = time.perf_counter() - started
    projector_update = torch.sqrt(sum(
        (projector.state_dict()[key] - initial_projector[key]).square().sum()
        for key in initial_projector))
    delta_update = torch.linalg.vector_norm(centroid_delta.detach() - initial_delta)
    if float(projector_update) <= 0 or float(delta_update) <= 0:
        raise RuntimeError("Expected trainable parameters did not update")
    means = np.mean(losses, axis=0)
    history = {
        "round": round_index, "parent_model": str(parent_model),
        "index": str(directory / "ivf.npz"), "epochs": 1, "steps": 15625,
        "train_nprobe_counts": nprobe_counts,
        "mean_cross_entropy": float(means[0]),
        "mean_hard_coverage_loss": float(means[1]),
        "mean_budget_loss": float(means[2]), "mean_swap_loss": float(means[3]),
        "budget_per_probe": budget_per_probe, "training_seconds": training_seconds,
        "projector_update_l2": float(projector_update),
        "centroid_delta_update_l2": float(delta_update),
        "raw_centroids_frozen": not centroids.requires_grad,
        **membership_stats, "code_version": code_version(),
    }
    write_json(directory / "history.json", history)
    projector.eval()
    model_data = {
        "query_projector": projector.state_dict(), "dimensions": centroids.shape[1],
        "epochs": 1, "metric": "ip", "swap_weight": 1.0,
        "swap_utility": "efficiency", "pareto_weight": 0.0,
        "train_centroids": True, "centroid_delta": centroid_delta.detach().cpu(),
        "round": round_index, "parent_model": str(parent_model),
        "index": str(directory / "ivf.npz"),
    }
    torch.save(model_data, directory / "model.tmp")
    os.replace(directory / "model.tmp", directory / "model.pt")
    atomic_npy(directory / "routing_centroids.npy",
               (centroids + centroid_delta).detach().cpu().numpy())
    state = {
        "name": f"I{round_index}", "model": str(directory / "model.pt"),
        "routing_centroids": str(directory / "routing_centroids.npy"),
        "index": str(directory / "ivf.npz"), "parent_model": str(parent_model),
        "parent_index": organization["parent_index"],
        "model_sha256": sha256_file(directory / "model.pt"),
        "routing_sha256": sha256_file(directory / "routing_centroids.npy"),
        "index_sha256": sha256_file(directory / "ivf.npz"),
        "build_routes_sha256": sha256_file(directory / "build_routes.bin"),
        "code_version": code_version(),
    }
    write_json(directory / "state.json", state)
    print({"phase": "train", "round": round_index, "seconds": training_seconds}, flush=True)


def evaluate_exact(args: argparse.Namespace, spec: dict, nprobes: list[int],
                   route_path: Path, output_csv: Path, batch: int) -> None:
    if output_csv.exists():
        existing = read_csv(output_csv)
        if {int(row["nprobe"]) for row in existing} == set(nprobes):
            return
    command = [
        str(EXACT_BACKEND),
        "--index", str(spec["directory"] / "ivf.bin"),
        "--base_data_path", str(DATA / "base.fbin"),
        "--query_path", str(DATA / "query.val.fbin"),
        "--raw_query_path", str(DATA / "query.val.fbin"),
        "--gt_path", str(DATA / "query.val.gt.bin"),
        "--output", str(output_csv),
        "--nprobe", *[str(value) for value in nprobes],
        "--preassigned_path", str(route_path),
        "--device", args.device.split(":")[-1],
        "--dist", "ip", "--dedup", "--overfetch", "2",
        "--repeat", "2", "--query_batch", str(batch),
        "--projection_seconds", "0",
    ]
    run_logged(command, output_csv.with_suffix(".log"))


def evaluate(args: argparse.Namespace, name: str) -> None:
    spec = state_spec(args.output, name)
    directory = spec["directory"]
    metrics_path = directory / "validation_metrics.json"
    if metrics_path.exists():
        print({"phase": "evaluate", "state": name, "status": "existing"}, flush=True)
        return
    directory.mkdir(parents=True, exist_ok=True)
    for path in (spec["model"], spec["routing"], spec["index"]):
        if not path.exists():
            raise FileNotFoundError(path)
    export_binary(spec["index"], spec["routing"], directory / "ivf.bin")
    for nprobe in NPROBES:
        point = directory / "points" / f"n{nprobe:04d}"
        if (point / "route_timing.json").exists():
            continue
        command = [
            sys.executable, str(PROJECT_ROOT / "scripts/evaluate_ltr_router.py"),
            "--data", str(DATA), "--fixed-index", str(spec["index"]),
            "--model", str(spec["model"]), "--model-family", "raw_d",
            "--initial-centroids", str(spec["routing"]),
            "--output", str(point), "--split", "val", "--device", args.device,
            "--batch-size", "64", "--max-nprobe", str(nprobe),
            "--warmup", "5", "--repeats", "10", "--metric", "ip",
        ]
        run_logged(command, point / "route.log")
    evaluate_exact(args, spec, list(NPROBES[:-2]),
                   directory / "points/n0128/routes.bin",
                   directory / "exact_val.csv", 10000)
    evaluate_exact(args, spec, [128], directory / "points/n0128/routes.bin",
                   directory / "exact_val_n128_b5000.csv", 5000)
    evaluate_exact(args, spec, [256], directory / "points/n0256/routes.bin",
                   directory / "exact_val_n256_b5000.csv", 5000)
    exact_rows = (read_csv(directory / "exact_val.csv")
                  + read_csv(directory / "exact_val_n128_b5000.csv")
                  + read_csv(directory / "exact_val_n256_b5000.csv"))
    exact_by_nprobe = {int(row["nprobe"]): row for row in exact_rows}
    curve = []
    for nprobe in NPROBES:
        timing = json.loads((directory / "points" / f"n{nprobe:04d}/route_timing.json").read_text())
        exact = exact_by_nprobe[nprobe]
        scan = next(row for row in timing["scan"] if int(row["nprobe"]) == nprobe)
        projection = float(timing["projection_seconds_for_cpp"])
        search = float(exact["search_time"])
        total = projection + search
        curve.append({
            "nprobe": nprobe, "search_seconds": search,
            "route_compute_seconds": float(timing["route_compute_median_seconds"]),
            "route_write_seconds": float(timing["route_write_seconds"]),
            "projection_seconds": projection, "total_seconds": total,
            "total_qps": 100000.0 / total,
            "recall_at_100": float(exact["Recall@100"]),
            "recall_at_10": float(exact["Recall@10"]),
            "mean_scanned": float(scan["mean_scanned"]),
            "p95_scanned": float(scan["p95_scanned"]),
        })
    write_csv(directory / "validation_curve.csv", curve)
    with np.load(spec["index"]) as source:
        sizes = np.asarray(source["sizes"], dtype=np.int64)
        copies = (np.asarray(source["copy_targets"]) if "copy_targets" in source.files
                  else np.full(sizes.sum(), -1, dtype=np.int32))
    metrics = {
        "name": name, "model": str(spec["model"]),
        "routing_centroids": str(spec["routing"]), "index": str(spec["index"]),
        "metric": "ip", "normalize": False,
        "raw_query": str(DATA / "query.val.fbin"), "raw_base": str(DATA / "base.fbin"),
        "dedup": True, "overfetch": 2, "exact_repeat": 2, "n128_query_batch": 5000,
        "copy_count": int((copies >= 0).sum()), "posting_total": int(sizes.sum()),
        "max_list_size": int(sizes.max()),
        "posting_growth_over_raw": float(sizes.sum() / 10004480 - 1.0),
        "curve": curve, "code_version": code_version(),
    }
    write_json(metrics_path, metrics)
    state = {
        "name": name, "model": str(spec["model"]),
        "routing_centroids": str(spec["routing"]), "index": str(spec["index"]),
        "model_sha256": sha256_file(spec["model"]),
        "routing_sha256": sha256_file(spec["routing"]),
        "index_sha256": sha256_file(spec["index"]),
        "ivf_binary_bytes": (directory / "ivf.bin").stat().st_size,
        "validation_metrics": str(metrics_path), "code_version": code_version(),
    }
    write_json(directory / "evaluation_state.json", state)
    print({"phase": "evaluate", "state": name, "status": "complete"}, flush=True)


def refresh_n128(args: argparse.Namespace) -> None:
    config_path = args.output / "config.json"
    config = json.loads(config_path.read_text())
    config["exact_query_batch_n128"] = 5000
    config["n128_memory_repair"] = "All states use query_batch=5000 at nprobe=128 after CUDA OOM at 10000"
    config["code_version"] = code_version()
    write_json(config_path, config)
    for name in ("I0", "B", "I1", "I2", "I3"):
        spec = state_spec(args.output, name)
        directory = spec["directory"]
        metrics_path = directory / "validation_metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("n128_query_batch") == 5000:
            continue
        output_csv = directory / "exact_val_n128_b5000.csv"
        evaluate_exact(args, spec, [128], directory / "points/n0128/routes.bin",
                       output_csv, 5000)
        exact = read_csv(output_csv)[0]
        row = next(point for point in metrics["curve"] if point["nprobe"] == 128)
        search = float(exact["search_time"])
        row.update({
            "search_seconds": search,
            "total_seconds": row["projection_seconds"] + search,
            "total_qps": 100000.0 / (row["projection_seconds"] + search),
            "recall_at_100": float(exact["Recall@100"]),
            "recall_at_10": float(exact["Recall@10"]),
        })
        metrics["n128_query_batch"] = 5000
        metrics["n128_memory_repair"] = config["n128_memory_repair"]
        metrics["code_version"] = code_version()
        write_json(metrics_path, metrics)
        write_csv(directory / "validation_curve.csv", metrics["curve"])
        state_path = directory / "evaluation_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            state["code_version"] = code_version()
            write_json(state_path, state)
        print({"phase": "refresh_n128", "state": name, "batch": 5000}, flush=True)


def summarize(args: argparse.Namespace) -> None:
    protocol = json.loads((args.output / "anchors.json").read_text())
    anchors = protocol["anchors"]
    state_results = {}
    for name in ("I0", "B", "I1", "I2", "I3"):
        metrics_path = state_spec(args.output, name)["directory"] / "validation_metrics.json"
        metrics = json.loads(metrics_path.read_text())
        curve = sorted(metrics["curve"], key=lambda row: row["recall_at_100"])
        recalls = np.asarray([row["recall_at_100"] for row in curve])
        qps = np.asarray([row["total_qps"] for row in curve])
        points = []
        for anchor in anchors:
            recall = anchor["recall_at_100"]
            covered = bool(recalls[0] <= recall <= recalls[-1])
            points.append({**anchor, "covered": covered,
                           "total_qps": float(np.interp(recall, recalls, qps)) if covered else None})
        state_results[name] = {
            "recall_range": [float(recalls[0]), float(recalls[-1])],
            "copy_count": metrics["copy_count"], "posting_total": metrics["posting_total"],
            "max_list_size": metrics["max_list_size"], "points": points,
            "uncovered_source_L": [point["source_L"] for point in points if not point["covered"]],
        }

    def comparison(name: str, reference: str) -> dict:
        left = state_results[name]["points"]
        right = state_results[reference]["points"]
        if any(not point["covered"] for point in left + right):
            return {"mean_relative_qps_percent": None,
                    "reason": "At least one frozen Recall anchor is uncovered"}
        gains = [100.0 * (point["total_qps"] / baseline["total_qps"] - 1.0)
                 for point, baseline in zip(left, right)]
        return {"mean_relative_qps_percent": float(np.mean(gains))}

    comparisons = {
        "I1_over_B": comparison("I1", "B"),
        "I2_over_I1": comparison("I2", "I1"),
        "I3_over_I1": comparison("I3", "I1"),
        "I2_over_B": comparison("I2", "B"),
        "I3_over_B": comparison("I3", "B"),
    }
    candidates = [name for name in ("I1", "I2", "I3")
                  if comparisons[f"{name}_over_B"]["mean_relative_qps_percent"] is not None]
    best = max(candidates,
               key=lambda name: comparisons[f"{name}_over_B"]["mean_relative_qps_percent"],
               default=None)
    summary = {
        "states": state_results, "comparisons": comparisons,
        "best_complete_new_state": best,
        "best_over_B": comparisons[f"{best}_over_B"] if best else None,
        "protocol": protocol,
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"comparisons": comparisons, "best": best}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "organize", "train", "evaluate", "summarize", "run"])
    parser.add_argument("--round", type=int, dest="round_index")
    parser.add_argument("--state", choices=["I0", "B", "I1", "I2", "I3"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "organize":
        if args.round_index not in (1, 2, 3):
            raise ValueError("--round must be 1, 2, or 3")
        organize(args, args.round_index)
    elif args.action == "train":
        if args.round_index not in (1, 2, 3):
            raise ValueError("--round must be 1, 2, or 3")
        train(args, args.round_index)
    elif args.action == "evaluate":
        if args.state is None:
            raise ValueError("--state is required")
        evaluate(args, args.state)
    elif args.action == "summarize":
        summarize(args)
    else:
        prepare(args)
        refresh_n128(args)
        evaluate(args, "I0")
        evaluate(args, "B")
        for round_index in (1, 2, 3):
            organize(args, round_index)
            train(args, round_index)
            evaluate(args, f"I{round_index}")
        summarize(args)


if __name__ == "__main__":
    main()
