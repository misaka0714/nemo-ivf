#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.compact_ivf import read_sizes  # noqa: E402
from ood_anns.fbin import open_fbin, write_int32_matrix, write_json  # noqa: E402
from ood_anns.ltr_router import build_router  # noqa: E402
from ood_anns.navigation import ResidualProjector  # noqa: E402
from ood_anns.routing_diagnostics import oracle_scan_statistics  # noqa: E402
from scripts.evaluate_parametric_router import generate_routes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--fixed-index", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-family", choices=["raw", "raw_d", "ltr", "linear", "lira", "p0_ce", "p0_no_adapter_ce"], required=True)
    parser.add_argument("--initial-centroids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-nprobe", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--metric", choices=["l2", "ip"], default="l2")
    parser.add_argument("--hidden", type=int, default=512)
    args = parser.parse_args()
    if args.model_family != "raw" and args.model is None:
        raise ValueError("model is required for trained router families")
    if args.max_nprobe <= 0 or args.batch_size <= 0 or args.warmup < 0 or args.repeats <= 0:
        raise ValueError("Invalid evaluation configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "route_timing.json").exists():
        raise FileExistsError(args.output / "route_timing.json")

    initialization_started = time.perf_counter()
    sizes_np = read_sizes(args.fixed_index).astype(np.int64)
    cell_sizes = torch.from_numpy(sizes_np.astype(np.float32)).to(args.device)
    centroids_np = np.load(args.initial_centroids).astype(np.float32)
    centroids = torch.from_numpy(centroids_np).to(args.device)
    projector = (
        ResidualProjector(centroids_np.shape[1])
        if args.model_family in {"raw_d", "p0_ce", "p0_no_adapter_ce"} else None
    )
    model = build_router(
        args.model_family, centroids, metric=args.metric, hidden=args.hidden, projector=projector
    ).to(args.device)
    if args.model is not None:
        checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
        if args.model_family == "raw_d":
            model.projector.load_state_dict(checkpoint["query_projector"])
        else:
            if checkpoint["model_family"] != args.model_family:
                raise ValueError("Checkpoint and requested model family differ")
            model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    initialization_seconds = time.perf_counter() - initialization_started
    query_load_started = time.perf_counter()
    queries = open_fbin(args.data / f"query.{args.split}.fbin")
    query_load_seconds = time.perf_counter() - query_load_started
    device = torch.device(args.device)

    for _ in range(args.warmup):
        generate_routes(model, queries, cell_sizes, args.max_nprobe, args.batch_size, device)
    measurements = []
    routes = None
    for _ in range(args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        routes = generate_routes(model, queries, cell_sizes, args.max_nprobe, args.batch_size, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        measurements.append(time.perf_counter() - started)
    write_started = time.perf_counter()
    write_int32_matrix(args.output / "routes.bin", routes)
    write_seconds = time.perf_counter() - write_started
    route_median = float(np.median(measurements))
    total_route_seconds = route_median + write_seconds
    scan = oracle_scan_statistics(
        routes, sizes_np, np.zeros(sizes_np.shape[0], dtype=np.int64),
        nprobes=[n for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] if n <= args.max_nprobe],
    )
    write_json(args.output / "route_timing.json", {
        "split": args.split,
        "metric": args.metric,
        "normalize": False,
        "model_family": args.model_family,
        "query_count": int(queries.shape[0]),
        "batch_size": args.batch_size,
        "initialization_seconds": initialization_seconds,
        "query_load_seconds": query_load_seconds,
        "max_nprobe": args.max_nprobe,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "route_compute_median_seconds": route_median,
        "route_compute_all_seconds": measurements,
        "route_write_seconds": write_seconds,
        "projection_seconds_for_cpp": total_route_seconds,
        "route_qps_including_write": queries.shape[0] / total_route_seconds,
        "scan": scan,
        "model": str(args.model) if args.model else "raw",
        "fixed_index": str(args.fixed_index),
        "initial_centroids": str(args.initial_centroids),
    })
    print({"route_median": route_median, "write_seconds": write_seconds, "total": total_route_seconds})


if __name__ == "__main__":
    main()
