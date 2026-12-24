#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.fbin import FBIN_HEADER, open_fbin, write_json  # noqa: E402
from ood_anns.ivf_joint import assign_nearest, build_inverted_lists, routing_scores  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare raw k-means IVF for T2I JointIVF")
    parser.add_argument("--data", type=Path, default=Path("/root/datasets/jointnav/t2i1m-ood"))
    parser.add_argument("--nlist", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train-sample", type=int, default=100_000)
    parser.add_argument("--kmeans-iterations", type=int, default=25)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metric", choices=["l2", "ip"], default="l2")
    parser.add_argument("--kmeans-backend", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument(
        "--gpu-kmeans-binary", type=Path,
        default=Path(os.environ.get("GPU_KMEANS_BINARY", PROJECT_ROOT / "cpp/build/gpu_kmeans_ivf")))
    parser.add_argument("--kmeans-only", action="store_true")
    args = parser.parse_args()
    output = args.output or args.data / "ivf" / f"n{args.nlist}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "raw_ivf.npz").exists():
        raise FileExistsError(output / "raw_ivf.npz")

    import faiss
    faiss.omp_set_num_threads(args.threads)
    base = open_fbin(args.data / "base.fbin")
    centroids_path = output / "raw_centroids.npy"
    if centroids_path.exists():
        centroids = np.load(centroids_path)
        expected_shape = (args.nlist, base.shape[1])
        if centroids.shape != expected_shape:
            raise ValueError(f"Cached centroids have shape {centroids.shape}, expected {expected_shape}")
        print(f"Loading cached centroids from {centroids_path}", flush=True)
    else:
        rng = np.random.default_rng(args.seed)
        sample_ids = rng.choice(base.shape[0], size=args.train_sample, replace=False)
        sample = np.ascontiguousarray(base[sample_ids], dtype=np.float32)
        print(
            f"Training k-means: sample={args.train_sample}, nlist={args.nlist}, "
            f"iterations={args.kmeans_iterations}",
            flush=True,
        )
        if args.kmeans_backend == "gpu":
            if not args.device.startswith("cuda:"):
                raise ValueError("GPU KMeans requires a CUDA device")
            sample_path = output / "train_sample.fbin"
            with sample_path.open("wb") as handle:
                handle.write(FBIN_HEADER.pack(*sample.shape))
                handle.write(sample.astype("<f4").tobytes())
            raw_output = output / "raw_centroids.bin"
            report_path = output / "gpu_kmeans_report.json"
            subprocess.run([
                str(args.gpu_kmeans_binary), "--input", str(sample_path),
                "--output", str(raw_output), "--report", str(report_path),
                "--nlist", str(args.nlist), "--niter", str(args.kmeans_iterations),
                "--seed", str(args.seed), "--device", args.device.split(":")[-1],
            ], cwd=PROJECT_ROOT, check=True)
            centroids = np.fromfile(raw_output, dtype="<f4").reshape(args.nlist, base.shape[1])
        else:
            kmeans = faiss.Kmeans(
                base.shape[1], args.nlist,
                niter=args.kmeans_iterations, seed=args.seed, verbose=True,
            )
            kmeans.train(sample)
            centroids = np.asarray(kmeans.centroids, dtype=np.float32)
        checkpoint_path = output / "raw_centroids.checkpoint.npy"
        np.save(checkpoint_path, centroids)
        checkpoint_path.replace(centroids_path)
        print(f"Saved centroids to {centroids_path}", flush=True)
    if args.kmeans_only:
        return
    device = torch.device(args.device)
    centroid_tensor = torch.from_numpy(centroids).to(device)
    assignments = assign_nearest(base, centroid_tensor, device, metric=args.metric)
    lists, sizes = build_inverted_lists(assignments, args.nlist)
    np.savez(
        output / "raw_ivf.npz",
        centroids=centroids,
        assignments=assignments,
        lists=lists,
        sizes=sizes,
    )

    queries = open_fbin(args.data / "query.val.fbin")
    ground_truth = np.asarray(open_int32_matrix(args.data / "query.val.gt.bin"))
    target_cells = assignments[ground_truth]
    probe_rows = []
    with torch.inference_mode():
        for start in range(0, queries.shape[0], 64):
            stop = min(start + 64, queries.shape[0])
            query = torch.from_numpy(np.asarray(queries[start:stop])).to(device)
            scores = routing_scores(query, centroid_tensor, metric=args.metric)
            order = torch.topk(scores, k=32, dim=1, largest=True).indices.cpu().numpy()
            for offset, selected in enumerate(order):
                qid = start + offset
                cells = target_cells[qid]
                for nprobe in (1, 2, 4, 8, 16, 32):
                    chosen = selected[:nprobe]
                    hits = np.isin(cells, chosen).sum()
                    scanned = int(sizes[chosen].sum())
                    probe_rows.append((qid, nprobe, hits, scanned))
    summary = []
    for nprobe in (1, 2, 4, 8, 16, 32):
        rows = [row for row in probe_rows if row[1] == nprobe]
        summary.append({
            "nprobe": nprobe,
            "candidate_recall_at_100": float(np.mean([row[2] / 100 for row in rows])),
            "mean_scanned": float(np.mean([row[3] for row in rows])),
            "p95_scanned": float(np.quantile([row[3] for row in rows], 0.95)),
        })
    report = {
        "nlist": args.nlist,
        "metric": args.metric,
        "kmeans_iterations": args.kmeans_iterations,
        "kmeans_train_sample": args.train_sample,
        "base": base.shape,
        "seed": args.seed,
        "cell_size_mean": float(sizes.mean()),
        "cell_size_max": int(sizes.max()),
        "cell_size_min": int(sizes.min()),
        "cell_size_p95": float(np.quantile(sizes, 0.95)),
        "unique_target_cells_per_query_mean": float(np.mean([
            np.unique(target_cells[qid]).size for qid in range(target_cells.shape[0])
        ])),
        "unique_target_cells_per_query_median": float(np.median([
            np.unique(target_cells[qid]).size for qid in range(target_cells.shape[0])
        ])),
        "probes": summary,
    }
    write_json(output / "raw_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
