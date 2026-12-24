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
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.fbin import open_fbin, write_fbin, write_json  # noqa: E402
from ood_anns.ivf_joint import routing_scores, scan_budget_loss, ste_probe_mask  # noqa: E402
from ood_anns.navigation import ResidualProjector  # noqa: E402
from scripts.train_jointivf import project_numpy  # noqa: E402


def target_cell_distribution(target_cells, nlist):
    target_cells = np.asarray(target_cells) if not torch.is_tensor(target_cells) else target_cells
    if not torch.is_tensor(target_cells):
        target_cells = torch.from_numpy(target_cells.astype(np.int64))
    counts = torch.zeros(
        target_cells.shape[0], nlist, dtype=torch.float32, device=target_cells.device
    )
    counts.scatter_add_(1, target_cells, torch.ones_like(target_cells, dtype=torch.float32))
    return counts / target_cells.shape[1]


def direct_router_losses(nav_query, centroids, target_cells, probe_mask, temperature, metric="l2"):
    target = target_cell_distribution(target_cells, centroids.shape[0])
    scores = routing_scores(nav_query, centroids, metric=metric)
    cross_entropy = -(
        target * torch.log_softmax(scores / temperature, dim=1)
    ).sum(dim=1).mean()
    covered = (probe_mask * target).sum(dim=1)
    hard_coverage = (1.0 - covered).mean()
    return cross_entropy, hard_coverage


def boundary_swap_loss(
    scores, target_cells, selected, temperature, cell_sizes=None, utility="coverage"
):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if utility not in {"coverage", "efficiency", "pareto"}:
        raise ValueError("Unknown boundary-swap utility")
    if utility != "coverage" and cell_sizes is None:
        raise ValueError("cell_sizes is required for cost-aware utilities")
    if cell_sizes is not None:
        cell_sizes = cell_sizes.to(device=scores.device, dtype=scores.dtype)
        if cell_sizes.shape != (scores.shape[1],):
            raise ValueError("cell_sizes must have one entry per cell")
    target = target_cell_distribution(target_cells, scores.shape[1])
    target_width = min(target_cells.shape[1], scores.shape[1])
    _, target_ids = target.topk(target_width, dim=1)
    target_coverage = target.gather(1, target_ids)
    selected_coverage = target.gather(1, selected)
    target_scores = scores.gather(1, target_ids)
    selected_scores = scores.gather(1, selected)
    selected_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
    missed = (target_coverage > 0) & (~selected_mask.gather(1, target_ids))
    if utility == "coverage":
        weights = (target_coverage.unsqueeze(2) - selected_coverage.unsqueeze(1)).clamp_min(0)
        weights = weights * missed.unsqueeze(2)
    elif utility == "efficiency":
        density = target / cell_sizes.clamp_min(1)
        target_density = density.gather(1, target_ids)
        selected_density = density.gather(1, selected)
        weights = (target_density.unsqueeze(2) - selected_density.unsqueeze(1)).clamp_min(0)
        weights = weights * missed.unsqueeze(2)
    else:
        target_sizes = cell_sizes[target_ids]
        selected_sizes = cell_sizes[selected]
        eligible = (
            missed.unsqueeze(2)
            & (target_coverage.unsqueeze(2) >= selected_coverage.unsqueeze(1))
            & (target_sizes.unsqueeze(2) >= 1)
            & (target_sizes.unsqueeze(2) < selected_sizes.unsqueeze(1))
        )
        ratio = (
            selected_sizes.clamp_min(1).unsqueeze(1)
            / target_sizes.clamp_min(1).unsqueeze(2)
        )
        weights = ratio.log().clamp_min(0) * eligible
    logits = (selected_scores.unsqueeze(1) - target_scores.unsqueeze(2)) / temperature
    losses = torch.nn.functional.softplus(logits)
    return (weights * losses).sum() / weights.sum().clamp_min(1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--fixed-index", required=True, type=Path)
    parser.add_argument("--initial-model", required=True, type=Path)
    parser.add_argument("--train-gt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-nprobes", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--temperature", type=float, default=0.16606026887893677)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--coverage-weight", type=float, default=1.0)
    parser.add_argument("--budget-weight", type=float, default=0.1)
    parser.add_argument("--swap-weight", type=float, default=0.0)
    parser.add_argument("--swap-utility", choices=["coverage", "efficiency"], default="coverage")
    parser.add_argument("--pareto-weight", type=float, default=0.0)
    parser.add_argument("--train-centroids", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metric", choices=["l2", "ip"], default="l2")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.temperature <= 0:
        raise ValueError("epochs, batch_size and temperature must be positive")
    if args.swap_weight < 0 or args.pareto_weight < 0:
        raise ValueError("swap_weight and pareto_weight must be non-negative")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "history.json").exists():
        raise FileExistsError(args.output / "history.json")

    fixed = np.load(args.fixed_index)
    centroids_np = np.asarray(fixed["centroids"], dtype=np.float32)
    assignments = np.asarray(fixed["assignments"], dtype=np.int64)
    sizes_np = np.asarray(fixed["sizes"], dtype=np.float32)
    nlist, dimensions = centroids_np.shape
    if any(nprobe <= 0 or nprobe > nlist for nprobe in args.train_nprobes):
        raise ValueError("Training nprobe values must be in [1, nlist]")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    raw_queries = open_fbin(args.data / "query.train.fbin")
    train_gt = args.train_gt or args.data / "query.train.gt164.bin"
    ground_truth = open_int32_matrix(train_gt)
    centroids = torch.from_numpy(centroids_np).to(device)
    cell_sizes = torch.from_numpy(sizes_np).to(device)
    budget_per_probe = float(sizes_np.mean())

    initial = torch.load(args.initial_model, map_location=device, weights_only=False)
    projector = ResidualProjector(dimensions).to(device)
    projector.load_state_dict(initial["query_projector"])
    centroid_delta = None
    if args.train_centroids:
        centroid_delta = torch.nn.Parameter(torch.zeros_like(centroids))
    parameters = list(projector.parameters())
    if centroid_delta is not None:
        parameters.append(centroid_delta)
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    write_json(args.output / "config.json", {
        "data": str(args.data),
        "fixed_index": str(args.fixed_index),
        "initial_model": str(args.initial_model),
        "train_gt": str(train_gt),
        "train_gt_columns": ground_truth.shape[1],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_nprobes": args.train_nprobes,
        "temperature": args.temperature,
        "ce_weight": args.ce_weight,
        "coverage_weight": args.coverage_weight,
        "budget_weight": args.budget_weight,
        "swap_weight": args.swap_weight,
        "swap_utility": args.swap_utility,
        "pareto_weight": args.pareto_weight,
        "train_centroids": args.train_centroids,
        "budget_per_probe": budget_per_probe,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "metric": args.metric,
        "protocol": "Fixed base lists; train the query projector and optional navigation-centroid delta using build-query GT cell targets.",
    })

    query_count = raw_queries.shape[0]
    steps_per_epoch = (query_count + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    query_order = rng.permutation(query_count)
    query_cursor = 0
    history = []
    nprobe_counts = {str(nprobe): 0 for nprobe in args.train_nprobes}
    losses = []
    started = time.perf_counter()
    projector.train()
    for step in range(total_steps):
        if query_cursor >= query_count:
            query_order = rng.permutation(query_count)
            query_cursor = 0
        query_stop = min(query_cursor + args.batch_size, query_count)
        query_ids = query_order[query_cursor:query_stop]
        query_cursor = query_stop
        raw_query = torch.from_numpy(np.asarray(raw_queries[query_ids])).to(device)
        target_cells = torch.from_numpy(assignments[ground_truth[query_ids, :100]]).to(device)
        nav_query = projector(raw_query)
        routing_centroids = centroids
        if centroid_delta is not None:
            routing_centroids = centroids + centroid_delta
        current_nprobe = args.train_nprobes[step % len(args.train_nprobes)]
        nprobe_counts[str(current_nprobe)] += 1
        probe_mask, selected = ste_probe_mask(
            nav_query, routing_centroids, nprobe=current_nprobe,
            temperature=args.temperature, metric=args.metric,
        )
        cross_entropy, hard_coverage = direct_router_losses(
            nav_query, routing_centroids, target_cells, probe_mask, args.temperature,
            metric=args.metric,
        )
        swap = torch.zeros((), device=device)
        pareto = torch.zeros((), device=device)
        if args.swap_weight > 0 or args.pareto_weight > 0:
            scores = routing_scores(nav_query, routing_centroids, metric=args.metric)
            if args.swap_weight > 0:
                swap = boundary_swap_loss(
                    scores, target_cells, selected, args.temperature,
                    cell_sizes=cell_sizes, utility=args.swap_utility,
                )
            if args.pareto_weight > 0:
                pareto = boundary_swap_loss(
                    scores, target_cells, selected, args.temperature,
                    cell_sizes=cell_sizes, utility="pareto",
                )
        budget = scan_budget_loss(
            probe_mask, cell_sizes,
            target_budget=budget_per_probe * current_nprobe,
        )
        loss = (
            args.ce_weight * cross_entropy
            + args.coverage_weight * hard_coverage
            + args.budget_weight * budget
            + args.swap_weight * swap
            + args.pareto_weight * pareto
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
        optimizer.step()
        losses.append([
            float(cross_entropy.detach()), float(hard_coverage.detach()),
            float(budget.detach()), float(swap.detach()), float(pareto.detach())
        ])
        if (step + 1) % 100 == 0:
            print(
                f"step={step + 1}/{total_steps} nprobe={current_nprobe} "
                f"ce={losses[-1][0]:.6f} hard_coverage={losses[-1][1]:.6f} "
                f"budget={losses[-1][2]:.6f} swap={losses[-1][3]:.6f} "
                f"pareto={losses[-1][4]:.6f}", flush=True
            )
    training_seconds = time.perf_counter() - started
    means = np.mean(losses, axis=0)
    history.append({
        "epochs": args.epochs,
        "steps": total_steps,
        "train_nprobe_counts": nprobe_counts,
        "mean_cross_entropy": float(means[0]),
        "mean_hard_coverage_loss": float(means[1]),
        "mean_budget_loss": float(means[2]),
        "mean_swap_loss": float(means[3]),
        "mean_pareto_loss": float(means[4]),
        "training_seconds": training_seconds,
    })
    write_json(args.output / "history.json", {"history": history})

    projector.eval()
    for split in ("val", "test"):
        vectors = open_fbin(args.data / f"query.{split}.fbin")
        write_fbin(args.output / f"query.{split}.nav.fbin", project_numpy(projector, vectors, device))
    checkpoint = args.output / "model.pt"
    temporary = checkpoint.with_suffix(".tmp")
    checkpoint_data = {
        "query_projector": projector.state_dict(),
        "dimensions": dimensions,
        "epochs": args.epochs,
        "metric": args.metric,
        "swap_weight": args.swap_weight,
        "swap_utility": args.swap_utility,
        "pareto_weight": args.pareto_weight,
        "train_centroids": args.train_centroids,
    }
    if centroid_delta is not None:
        checkpoint_data["centroid_delta"] = centroid_delta.detach().cpu()
        routing_path = args.output / "routing_centroids.npy"
        routing_temporary = routing_path.with_suffix(".npy.tmp")
        final_centroids = (centroids + centroid_delta).detach().cpu().numpy()
        with routing_temporary.open("wb") as handle:
            np.save(handle, final_centroids)
        os.replace(routing_temporary, routing_path)
    torch.save(checkpoint_data, temporary)
    os.replace(temporary, checkpoint)
    print(history[-1], flush=True)


if __name__ == "__main__":
    main()
