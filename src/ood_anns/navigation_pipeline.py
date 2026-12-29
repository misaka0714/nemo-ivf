from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ood_anns.entry_router import open_int32_matrix
from ood_anns.fbin import open_fbin, sha256_file, write_int32_matrix, write_json
from ood_anns.ivf_joint import routing_scores, scan_budget_loss, ste_probe_mask
from ood_anns.navigation import ResidualProjector
from ood_anns.query_driven_ivf import (
    RawDLoopRouter, load_raw_d_router,
    membership_swap_efficiency_loss, membership_target,
)
from scripts.evaluate_parametric_router import generate_routes
from scripts.train_jointivf_router import boundary_swap_loss, target_cell_distribution


LOSS_IMPLEMENTATION_VERSION = "ce_budget_swap_v2"
LOSS_COEFFICIENTS = {"cross_entropy": 1.0, "budget": 0.1, "swap": 1.0}


class RawGeometryRouter(nn.Module):
    def __init__(self, centroids: torch.Tensor, metric: str) -> None:
        super().__init__()
        self.register_buffer("centroids", centroids)
        self.metric = metric

    def forward(self, queries: torch.Tensor, cell_sizes: torch.Tensor | None = None) -> torch.Tensor:
        return routing_scores(queries, self.centroids, metric=self.metric)


def atomic_npy(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values)
    os.replace(temporary, path)


def train_navigation(
    *,
    dataset: dict,
    index_path: Path,
    output: Path,
    mode: str,
    epochs: int,
    seed: int,
    device: torch.device,
    initial_model: Path | None = None,
) -> dict:
    if mode not in {"NQ", "NC", "NQC"}:
        raise ValueError(mode)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(index_path) as source:
        centroids_np = np.asarray(source["centroids"], dtype=np.float32)
        assignments = np.asarray(source["assignments"], dtype=np.int32)
        sizes_np = np.asarray(source["sizes"], dtype=np.float32)
        copies_np = (
            np.asarray(source["copy_targets"], dtype=np.int32)
            if "copy_targets" in source.files else np.full(assignments.shape, -1, dtype=np.int32)
        )
    root = Path(dataset["root"])
    queries = open_fbin(root / "query.train.fbin")
    ground_truth = open_int32_matrix(root / "query.train.gt.bin")
    checkpoint = (
        torch.load(initial_model, map_location=device, weights_only=False)
        if initial_model is not None else None
    )
    projector = ResidualProjector(centroids_np.shape[1]).to(device)
    if checkpoint is not None:
        projector.load_state_dict(checkpoint["query_projector"])
    centroids = torch.from_numpy(centroids_np).to(device)
    centroids.requires_grad_(False)
    train_query = mode in {"NQ", "NQC"}
    train_cells = mode in {"NC", "NQC"}
    for parameter in projector.parameters():
        parameter.requires_grad_(train_query)
    initial_delta = (
        checkpoint["centroid_delta"].to(device).clone()
        if checkpoint is not None and "centroid_delta" in checkpoint
        else torch.zeros_like(centroids)
    )
    centroid_delta = torch.nn.Parameter(initial_delta.clone())
    centroid_delta.requires_grad_(train_cells)
    parameters = [parameter for parameter in projector.parameters() if parameter.requires_grad]
    if train_cells:
        parameters.append(centroid_delta)
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.0001)
    cell_sizes = torch.from_numpy(sizes_np).to(device)
    budget_per_probe = float(sizes_np.mean())
    steps_per_epoch = (queries.shape[0] + 63) // 64
    total_steps = steps_per_epoch * epochs
    query_order = np.random.default_rng(seed).permutation(queries.shape[0])
    initial_projector = {key: value.detach().clone() for key, value in projector.state_dict().items()}
    previous_delta = centroid_delta.detach().clone()
    history_losses = []
    nprobe_schedule = (32, 64, 128, 256)
    nprobe_counts = {str(value): 0 for value in nprobe_schedule}
    multi = bool(np.any(copies_np >= 0))
    started = time.perf_counter()
    projector.train(train_query)
    for step in range(total_steps):
        cursor = (step * 64) % queries.shape[0]
        if cursor == 0 and step > 0:
            query_order = np.random.default_rng(seed + step // steps_per_epoch).permutation(queries.shape[0])
        query_ids = query_order[cursor:min(cursor + 64, queries.shape[0])]
        raw_query = torch.from_numpy(np.asarray(queries[query_ids])).to(device)
        gt_ids = np.asarray(ground_truth[query_ids, :100], dtype=np.int64)
        target_cells = torch.from_numpy(assignments[gt_ids]).to(device=device, dtype=torch.int64)
        copies = torch.from_numpy(copies_np[gt_ids]).to(device=device, dtype=torch.int64)
        nav_query = projector(raw_query)
        routing_centroids = centroids + centroid_delta
        current_nprobe = nprobe_schedule[step % len(nprobe_schedule)]
        nprobe_counts[str(current_nprobe)] += 1
        probe_mask, selected = ste_probe_mask(
            nav_query, routing_centroids, nprobe=current_nprobe,
            temperature=dataset["temperature"], metric=dataset["metric"])
        scores = routing_scores(nav_query, routing_centroids, metric=dataset["metric"])
        if multi:
            target = membership_target(target_cells, copies, centroids.shape[0])
            swap = membership_swap_efficiency_loss(
                scores, target, target_cells, copies, selected, cell_sizes,
                dataset["temperature"])
        else:
            target = target_cell_distribution(target_cells, centroids.shape[0])
            swap = boundary_swap_loss(
                scores, target_cells, selected, dataset["temperature"],
                cell_sizes=cell_sizes, utility="efficiency")
        cross_entropy = -(target * torch.log_softmax(
            scores / dataset["temperature"], dim=1)).sum(dim=1).mean()
        budget = scan_budget_loss(
            probe_mask, cell_sizes, target_budget=budget_per_probe * current_nprobe)
        loss = cross_entropy + 0.1 * budget + swap
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite navigation loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
        optimizer.step()
        history_losses.append([
            float(cross_entropy.detach()), float(budget.detach()), float(swap.detach()),
        ])
        if (step + 1) % 500 == 0:
            print({"phase": "navigation", "mode": mode, "step": step + 1,
                   "steps": total_steps, "loss": float(loss.detach())}, flush=True)
    training_seconds = time.perf_counter() - started
    means = np.mean(history_losses, axis=0)
    projector_update = torch.sqrt(sum(
        (projector.state_dict()[key] - initial_projector[key]).square().sum()
        for key in initial_projector)) if train_query else torch.tensor(0.0)
    delta_update = torch.linalg.vector_norm(centroid_delta.detach() - previous_delta) if train_cells else torch.tensor(0.0)
    training_config = {
        "seed": seed, "batch_size": 64, "epochs": epochs,
        "steps_per_epoch": steps_per_epoch, "nprobe_schedule": list(nprobe_schedule),
        "temperature": dataset["temperature"], "optimizer": "AdamW",
        "learning_rate": 0.001, "weight_decay": 0.0001, "grad_clip": 5.0,
        "data_order": "numpy default_rng(seed), reseeded by epoch step",
    }
    model_data = {
        "query_projector": projector.state_dict(), "dimensions": centroids.shape[1],
        "metric": dataset["metric"], "navigation_mode": mode,
        "train_centroids": train_cells, "centroid_delta": centroid_delta.detach().cpu(),
        "epochs": epochs, "steps": total_steps,
        "index": str(index_path), "initial_model": str(initial_model) if initial_model else None,
        "loss_coefficients": LOSS_COEFFICIENTS,
        "loss_implementation_version": LOSS_IMPLEMENTATION_VERSION,
        "training_config": training_config,
    }
    torch.save(model_data, output / "model.tmp")
    os.replace(output / "model.tmp", output / "model.pt")
    atomic_npy(output / "routing_centroids.npy", (centroids + centroid_delta).detach().cpu().numpy())
    history = {
        "mode": mode, "epochs": epochs, "steps": total_steps,
        "steps_per_epoch": steps_per_epoch, "train_nprobe_counts": nprobe_counts,
        "mean_cross_entropy": float(means[0]),
        "mean_budget_loss": float(means[1]), "mean_swap_loss": float(means[2]),
        "training_seconds": training_seconds, "projector_update_l2": float(projector_update),
        "centroid_delta_update_l2": float(delta_update),
        "query_frozen": not train_query, "cell_frozen": not train_cells,
        "raw_centroids_frozen": True, "index": str(index_path),
        "initial_model": str(initial_model) if initial_model else None,
        "index_sha256": sha256_file(index_path), "multi_membership": multi,
        "train_gt_sha256": sha256_file(root / "query.train.gt.bin"),
        "loss_coefficients": LOSS_COEFFICIENTS,
        "loss_implementation_version": LOSS_IMPLEMENTATION_VERSION,
        "training_config": training_config,
        "code_sha256": {
            "navigation_pipeline.py": sha256_file(Path(__file__)),
            "ivf_joint.py": sha256_file(Path(__file__).with_name("ivf_joint.py")),
            "query_driven_ivf.py": sha256_file(Path(__file__).with_name("query_driven_ivf.py")),
            "train_jointivf_router.py": sha256_file(
                Path(__file__).resolve().parents[2] / "scripts/train_jointivf_router.py"),
        },
    }
    write_json(output / "history.json", history)
    return history


def build_routes(
    *,
    dataset: dict,
    model_path: Path | None,
    raw_centroids: np.ndarray,
    output: Path,
    device: torch.device,
    max_nprobe: int = 64,
) -> dict:
    root = Path(dataset["root"])
    queries = open_fbin(root / "query.train.fbin")
    if model_path is None:
        model = RawGeometryRouter(torch.from_numpy(raw_centroids).to(device), dataset["metric"])
    else:
        model, _ = load_raw_d_router(model_path, raw_centroids, device, metric=dataset["metric"])
    model.eval()
    started = time.perf_counter()
    routes = generate_routes(
        model, queries, torch.zeros(raw_centroids.shape[0], device=device),
        max_nprobe, 64, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    write_int32_matrix(output, routes)
    return {"path": str(output), "seconds": seconds, "rows": int(routes.shape[0]),
            "columns": int(routes.shape[1]), "model": str(model_path) if model_path else "raw"}
