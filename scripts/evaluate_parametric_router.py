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

from ood_anns.fbin import open_fbin, write_int32_matrix, write_json  # noqa: E402
from ood_anns.navigation import ResidualProjector  # noqa: E402
from ood_anns.parametric_router import ParametricCellRouter  # noqa: E402
from ood_anns.routing_diagnostics import oracle_scan_statistics  # noqa: E402


def generate_routes(model, queries, cell_sizes, max_nprobe, batch_size, device):
    blocks = []
    with torch.inference_mode():
        for start in range(0, queries.shape[0], batch_size):
            query = torch.from_numpy(np.asarray(queries[start:start + batch_size])).to(device)
            scores = model(query, cell_sizes)
            blocks.append(scores.topk(max_nprobe, dim=1, largest=True).indices.cpu().numpy())
    return np.concatenate(blocks).astype(np.int32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--fixed-index", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--initial-centroids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-nprobe", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--metric", choices=["l2", "ip"], default="l2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "route_timing.json").exists():
        raise FileExistsError(args.output / "route_timing.json")

    source = np.load(args.fixed_index)
    sizes_np = np.asarray(source["sizes"], dtype=np.int64)
    cell_sizes = torch.from_numpy(sizes_np.astype(np.float32)).to(args.device)
    centroids_np = np.load(args.initial_centroids).astype(np.float32)
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    projector = ResidualProjector(checkpoint["dimensions"]).to(args.device)
    model = ParametricCellRouter(
        projector, torch.from_numpy(centroids_np).to(args.device), checkpoint["cost_lambda"],
        metric=args.metric,
    ).to(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    queries = open_fbin(args.data / f"query.{args.split}.fbin")
    device = torch.device(args.device)

    for _ in range(args.warmup):
        generate_routes(model, queries, cell_sizes, args.max_nprobe, args.batch_size, device)
    measurements = []
    routes = None
    for _ in range(args.repeats):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        routes = generate_routes(model, queries, cell_sizes, args.max_nprobe, args.batch_size, device)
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
        "query_count": int(queries.shape[0]),
        "batch_size": args.batch_size,
        "max_nprobe": args.max_nprobe,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "route_compute_median_seconds": route_median,
        "route_compute_all_seconds": measurements,
        "route_write_seconds": write_seconds,
        "projection_seconds_for_cpp": total_route_seconds,
        "route_qps_including_write": queries.shape[0] / total_route_seconds,
        "scan": scan,
        "model": str(args.model),
        "fixed_index": str(args.fixed_index),
        "initial_centroids": str(args.initial_centroids),
    })
    print({"route_median": route_median, "write_seconds": write_seconds, "total": total_route_seconds})


if __name__ == "__main__":
    main()
