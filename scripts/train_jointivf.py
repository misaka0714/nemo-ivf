#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.fbin import open_fbin, write_fbin, write_json  # noqa: E402
from ood_anns.ivf_joint import (  # noqa: E402
    assign_nearest,
    build_inverted_lists,
    cell_balance_loss,
    multi_probe_coverage_loss,
    scan_budget_loss,
    ste_probe_mask,
)
from ood_anns.navigation import ResidualProjector, distance_preservation_loss  # noqa: E402


def project_numpy(projector, vectors, device, batch_size=8192):
    output = np.empty(vectors.shape, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, vectors.shape[0], batch_size):
            stop = min(start + batch_size, vectors.shape[0])
            raw = torch.from_numpy(np.asarray(vectors[start:stop])).to(device)
            output[start:stop] = projector(raw).cpu().numpy()
    return output


def build_sequential_schedule(query_count, batch_size, rounds, steps_per_round, epochs):
    if min(query_count, batch_size, rounds, steps_per_round, epochs) <= 0:
        raise ValueError("query_count, batch_size, rounds, steps_per_round and epochs must be positive")
    steps_per_epoch = (query_count + batch_size - 1) // batch_size
    schedule = []
    for epoch in range(1, epochs + 1):
        remaining = min(rounds * steps_per_round, steps_per_epoch)
        for round_in_epoch in range(1, rounds + 1):
            round_steps = min(steps_per_round, remaining)
            schedule.append((epoch, round_in_epoch, round_steps))
            remaining -= round_steps
    return schedule


def main() -> None:
    parser = argparse.ArgumentParser(description="Alternating soft-coverage IVF training and list materialization")
    parser.add_argument("--data", type=Path, default=Path("/root/datasets/jointnav/t2i1m-ood"))
    parser.add_argument("--raw-index", type=Path)
    parser.add_argument("--train-gt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-round", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--train-nprobes", type=int, nargs="+")
    parser.add_argument("--keep-weight", type=float, default=100.0)
    parser.add_argument("--coverage-weight", type=float, default=1.0)
    parser.add_argument("--balance-weight", type=float, default=1.0)
    parser.add_argument("--budget-weight", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature-scale", type=float, default=0.1)
    parser.add_argument("--balance-batch-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-sampling", choices=["random", "sequential"], default="random")
    args = parser.parse_args()
    raw_index = args.raw_index or args.data / "ivf" / "n1024" / "raw_ivf.npz"
    if args.rounds <= 0 or args.steps_per_round <= 0 or args.temperature_scale <= 0:
        raise ValueError("rounds/steps/temperature_scale must be positive")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.epochs > 1 and args.query_sampling != "sequential":
        raise ValueError("Multiple epochs require sequential query sampling")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "history.json").exists():
        raise FileExistsError(args.output / "history.json")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    base = open_fbin(args.data / "base.fbin")
    queries = {split: open_fbin(args.data / f"query.{split}.fbin") for split in ("train", "val", "test")}
    train_gt = args.train_gt or args.data / "query.train.gt164.bin"
    ground_truth = open_int32_matrix(train_gt)
    raw = np.load(raw_index)
    nlist = raw["centroids"].shape[0]
    training_nprobes = args.train_nprobes or [args.nprobe]
    if any(nprobe <= 0 or nprobe > nlist for nprobe in training_nprobes):
        raise ValueError("All training nprobe values must be in [1, nlist]")
    query_count = queries["train"].shape[0]
    if args.query_sampling == "sequential":
        schedule = build_sequential_schedule(
            query_count, args.batch_size, args.rounds, args.steps_per_round, args.epochs
        )
    else:
        schedule = [(1, round_number, args.steps_per_round) for round_number in range(1, args.rounds + 1)]
    centroids = torch.nn.Parameter(torch.from_numpy(raw["centroids"]).to(device))
    cell_sizes = torch.from_numpy(raw["sizes"]).to(device)
    budget_per_probe = float(raw["sizes"].mean())
    target_budget = budget_per_probe * args.nprobe

    scale_rng = np.random.default_rng(args.seed + 999)
    left = np.asarray(base[scale_rng.integers(0, base.shape[0], size=4096)])
    right = np.asarray(base[scale_rng.integers(0, base.shape[0], size=4096)])
    distance_scale = float(np.median(np.square(left - right).sum(axis=1)))
    temperature = distance_scale * args.temperature_scale
    projector = ResidualProjector(base.shape[1]).to(device)
    parameters = list(projector.parameters()) + [centroids]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    write_json(args.output / "config.json", {
        "data": str(args.data),
        "raw_index": str(raw_index),
        "train_gt": str(train_gt),
        "train_gt_columns": ground_truth.shape[1],
        "rounds": args.rounds,
        "rounds_per_epoch": args.rounds,
        "epochs": args.epochs,
        "scheduled_steps": sum(round_steps for _, _, round_steps in schedule),
        "steps_per_round": args.steps_per_round,
        "batch_size": args.batch_size,
        "nlist": nlist,
        "nprobe": args.nprobe,
        "train_nprobes": training_nprobes,
        "budget_per_probe": budget_per_probe,
        "keep_weight": args.keep_weight,
        "coverage_weight": args.coverage_weight,
        "balance_weight": args.balance_weight,
        "budget_weight": args.budget_weight,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "distance_scale": distance_scale,
        "temperature": temperature,
        "target_scan_budget": target_budget,
        "seed": args.seed,
        "query_sampling": args.query_sampling,
        "protocol": "Raw T2I vectors and GT are fixed. Only train queries contribute to losses. Validation/test do not participate in training or list construction.",
    })

    query_order = None
    query_cursor = 0
    current_epoch = 0
    global_step = 0
    history = []
    for round_number, (epoch, round_in_epoch, round_steps) in enumerate(schedule, start=1):
        if args.query_sampling == "sequential" and epoch != current_epoch:
            query_order = rng.permutation(query_count)
            query_cursor = 0
            current_epoch = epoch
        round_dir = args.output / f"round_{round_number:03d}"
        round_dir.mkdir()
        projector.train()
        losses = []
        nprobe_counts = {str(nprobe): 0 for nprobe in training_nprobes}
        started = time.perf_counter()
        for step in range(round_steps):
            if args.query_sampling == "sequential":
                if query_cursor >= query_count:
                    query_order = rng.permutation(query_count)
                    query_cursor = 0
                query_stop = min(query_cursor + args.batch_size, query_count)
                query_ids = query_order[query_cursor:query_stop]
                query_cursor = query_stop
            else:
                query_ids = rng.integers(0, query_count, size=args.batch_size)
            raw_query = torch.from_numpy(np.asarray(queries["train"][query_ids])).to(device)
            candidate_ids = np.asarray(ground_truth[query_ids], dtype=np.int64)
            raw_candidates = torch.from_numpy(np.asarray(base[candidate_ids])).to(device)
            nav_query = projector(raw_query)
            nav_candidates = projector(raw_candidates)
            current_nprobe = training_nprobes[global_step % len(training_nprobes)]
            nprobe_counts[str(current_nprobe)] += 1
            probe_mask, _ = ste_probe_mask(
                nav_query, centroids, nprobe=current_nprobe, temperature=temperature
            )
            coverage = multi_probe_coverage_loss(
                nav_candidates[:, :100], centroids, probe_mask,
                assignment_temperature=temperature,
            )
            keep = distance_preservation_loss(
                nav_query, nav_candidates, raw_query, raw_candidates,
                distance_scale=distance_scale,
            )
            balance_ids = rng.integers(0, base.shape[0], size=args.balance_batch_size)
            balance_vectors = projector(torch.from_numpy(np.asarray(base[balance_ids])).to(device))
            balance = cell_balance_loss(balance_vectors, centroids, temperature=temperature)
            budget = scan_budget_loss(
                probe_mask, cell_sizes,
                target_budget=budget_per_probe * current_nprobe,
            )
            loss = (
                args.keep_weight * keep
                + args.coverage_weight * coverage
                + args.balance_weight * balance
                + args.budget_weight * budget
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()
            global_step += 1
            losses.append([
                float(keep.detach()), float(coverage.detach()),
                float(balance.detach()), float(budget.detach()),
            ])
            if (step + 1) % 50 == 0:
                print(
                    f"[round {round_number} step {step + 1}] "
                    f"keep={losses[-1][0]:.6f} coverage={losses[-1][1]:.6f} "
                    f"balance={losses[-1][2]:.6f} budget={losses[-1][3]:.6f}",
                    flush=True,
                )
        training_seconds = time.perf_counter() - started

        projector.eval()
        projection_started = time.perf_counter()
        nav_base = project_numpy(projector, base, device)
        assignments = assign_nearest(nav_base, centroids.detach(), device)
        lists, sizes = build_inverted_lists(assignments, nlist)
        for split in ("train", "val", "test"):
            write_fbin(
                round_dir / f"query.{split}.nav.fbin",
                project_numpy(projector, queries[split], device),
            )
        projection_seconds = time.perf_counter() - projection_started
        np.savez(
            round_dir / "ivf.npz",
            centroids=centroids.detach().cpu().numpy(),
            assignments=assignments,
            lists=lists,
            sizes=sizes,
        )
        checkpoint_path = round_dir / "model.pt"
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "query_projector": projector.state_dict(),
            "dimensions": base.shape[1],
            "round": round_number,
            "epoch": epoch,
            "round_in_epoch": round_in_epoch,
        }, temporary)
        os.replace(temporary, checkpoint_path)
        means = np.mean(losses, axis=0)
        round_report = {
            "round": round_number,
            "epoch": epoch,
            "round_in_epoch": round_in_epoch,
            "steps": round_steps,
            "train_nprobe_counts": nprobe_counts,
            "training_seconds": training_seconds,
            "projection_seconds": projection_seconds,
            "mean_keep_loss": float(means[0]),
            "mean_coverage_loss": float(means[1]),
            "mean_balance_loss": float(means[2]),
            "mean_budget_loss": float(means[3]),
            "cell_size_mean": float(sizes.mean()),
            "cell_size_max": int(sizes.max()),
            "cell_size_min": int(sizes.min()),
            "cell_size_p95": float(np.quantile(sizes, 0.95)),
            "assignment_changed_fraction": float(np.mean(assignments != raw["assignments"])),
            "round_dir": str(round_dir),
        }
        history.append(round_report)
        write_json(args.output / "history.json", {"rounds": history})
        cell_sizes = torch.from_numpy(sizes).to(device)
        print(round_report, flush=True)


if __name__ == "__main__":
    main()
