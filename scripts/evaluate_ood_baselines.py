#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.fbin import open_fbin, write_json  # noqa: E402
from ood_anns.ood_baselines import (  # noqa: E402
    interpolate_curve,
    load_methods,
    read_gt_ids,
    recall_at_k,
    sha256_file,
    source_commit,
    source_root,
)


def run_logged(command: list[str], log: Path) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w") as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - started


def load_manifest(run_root: Path, dataset: str) -> dict:
    path = run_root / "preflight" / dataset / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run preflight first: {path}")
    return json.loads(path.read_text())


def ensure_fusion(manifest: dict, output: Path, methods: dict, device: str, batch: int) -> dict:
    import faiss

    progress_path = output.with_suffix(".progress.json")
    source_base = Path(manifest["base"]["path"])
    train_path = Path(manifest["train"]["query"]["path"])
    base = open_fbin(source_base)
    train = open_fbin(train_path)
    anchor = methods["sources"]["cdmg"]["fusion"]["anchor_num"]
    progress = {
        "next_row": 0, "elapsed_seconds": 0.0,
        "base_sha256": manifest["base"]["sha256"],
        "train_sha256": manifest["train"]["query"]["sha256"], "anchor_num": anchor,
    }
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if not output.exists():
            raise ValueError(f"Fusion progress exists without output: {output}")
        expected = (manifest["base"]["sha256"], manifest["train"]["query"]["sha256"], anchor)
        actual = (progress.get("base_sha256"), progress.get("train_sha256"), progress.get("anchor_num"))
        if actual != expected:
            raise ValueError("Fusion progress is bound to different inputs or anchor_num")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as handle:
            handle.write(np.asarray(base.shape, dtype=np.uint32).tobytes())
            handle.truncate(8 + base.size * 4)
    if output.stat().st_size != 8 + base.size * 4:
        raise ValueError(f"Invalid fusion size: {output}")
    next_row = int(progress["next_row"])
    if next_row > base.shape[0]:
        raise ValueError(f"Invalid fusion progress: {next_row}")
    fusion = np.memmap(output, dtype=np.float32, mode="r+", offset=8, shape=base.shape)
    if next_row < base.shape[0]:
        started = time.perf_counter()
        use_cuda = device.startswith("cuda")
        if use_cuda:
            import torch

            torch_device = torch.device(device)
            train_device = torch.from_numpy(np.asarray(train)).to(torch_device)
            index = None
        else:
            train_device = None
            index = faiss.IndexFlatIP(base.shape[1])
            index.add(np.asarray(train))
        for start in range(next_row, base.shape[0], batch):
            stop = min(start + batch, base.shape[0])
            if use_cuda:
                import torch

                base_chunk = torch.from_numpy(np.asarray(base[start:stop]).copy()).to(torch_device)
                with torch.inference_mode():
                    ids = (base_chunk @ train_device.T).topk(anchor, dim=1).indices
                    fused_chunk = base_chunk + train_device[ids].mean(dim=1)
                fused = fused_chunk.cpu().numpy()
            else:
                _, ids = index.search(np.asarray(base[start:stop]).copy(), anchor)
                fused = np.asarray(base[start:stop]) + np.asarray(train[ids]).mean(axis=1)
            fusion[start:stop] = fused.astype(np.float32)
            fusion.flush()
            progress["next_row"] = stop
            progress["elapsed_seconds"] = float(progress["elapsed_seconds"]) + time.perf_counter() - started
            started = time.perf_counter()
            write_json(progress_path, progress)
        if index is not None:
            del index
    progress["next_row"] = base.shape[0]
    write_json(progress_path, progress)
    return {
        "path": str(output), "rows": base.shape[0], "dimensions": base.shape[1],
        "anchor_num": anchor, "query_metric": "ip", "sha256": sha256_file(output),
        "seconds": progress["elapsed_seconds"], "device": device, "batch": batch,
    }


def build_index(args: argparse.Namespace) -> None:
    methods = load_methods()
    manifest = load_manifest(args.run_root, args.dataset)
    source = methods["sources"][args.method]
    root = source_root(methods, args.method)
    if source_commit(root) != source["commit"]:
        raise ValueError(f"Source commit changed for {args.method}")
    output = args.run_root / "indexes" / args.dataset / args.method
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "index.bin"
    build_manifest_path = output / "build.json"
    preflight_sha256 = sha256_file(args.run_root / "preflight" / args.dataset / "manifest.json")
    if build_manifest_path.exists():
        existing = json.loads(build_manifest_path.read_text())
        if existing["index_sha256"] != sha256_file(index_path):
            raise ValueError(f"Index hash differs from manifest: {index_path}")
        if existing.get("preflight_manifest_sha256") != preflight_sha256:
            raise ValueError("Index was built from a different preflight manifest")
        print(json.dumps({"build": "reused", "manifest": str(build_manifest_path)}))
        return
    if index_path.exists():
        raise FileExistsError(f"Refuse to overwrite an unmanifested index: {index_path}")
    base_path = Path(manifest["base"]["path"])
    fusion = None
    if args.method == "cdmg":
        fusion = ensure_fusion(manifest, output / "fusion.fbin", methods, args.device, args.batch)
        base_path = Path(fusion["path"])
    build = source["build"]
    binary = root / source["build_binary"]
    if not binary.is_file():
        raise FileNotFoundError(f"Build the official target first: {binary}")
    command = [
        str(binary), "--data_type", "float", "--dist", manifest["metric"],
        "--base_data_path", str(base_path),
        "--sampled_query_data_path", manifest["train"]["query"]["path"],
        "--projection_index_save_path", str(index_path),
        "--learn_base_nn_path", manifest["train"]["official_gt"]["path"],
        "--M_sq", str(build["M_sq"]), "--M_pjbp", str(build["M_pjbp"]),
        "--L_pjpq", str(build["L_pjpq"]), "-T", str(build["threads"]),
    ]
    seconds = run_logged(command, output / "build.log")
    result = {
        "dataset": args.dataset, "method": args.method,
        "variant": manifest["variants"][args.method], "command": command,
        "preflight_manifest_sha256": preflight_sha256,
        "source_commit": source["commit"], "binary_sha256": sha256_file(binary),
        "search_source_sha256": sha256_file(root / "tests/test_search_roargraph.cpp"),
        "index": str(index_path), "index_sha256": sha256_file(index_path),
        "index_bytes": index_path.stat().st_size, "seconds": seconds,
        "peak_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "fusion": fusion,
    }
    write_json(build_manifest_path, result)
    print(json.dumps({"build": "complete", "seconds": seconds, "index": str(index_path)}))


def parse_roargraph_csv(path: Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        values = line.split(",")
        if len(values) != 6:
            raise ValueError(f"Invalid RoarGraph CSV row: {line}")
        L = int(values[0])
        rows[L] = {
            "L": L, "qps": float(values[1]), "ndc": float(values[2]),
            "mean_latency_ms": float(values[3]), "upstream_recall": float(values[4]),
            "hops": float(values[5]),
        }
    return rows


def parse_cdmg_log(path: Path) -> dict[int, dict]:
    text = path.read_text()
    blocks = re.split(r"\[search L\]:\s*(\d+)", text)
    rows = {}
    for index in range(1, len(blocks), 2):
        L = int(blocks[index])
        body = blocks[index + 1]
        def field(name: str) -> float:
            match = re.search(rf"\[{re.escape(name)}\]:\s*([0-9.eE+-]+|inf)", body)
            if not match:
                raise ValueError(f"Missing CDMG field {name} at L={L}")
            return float(match.group(1))
        rows[L] = {
            "L": L, "qps": field("time"), "ndc": field("dist"), "hops": field("hop"),
            "upstream_recall": field("recall@100") / 100.0,
        }
    if not rows:
        raise ValueError(f"No CDMG search rows found in {path}")
    return rows


def search_index(args: argparse.Namespace) -> None:
    methods = load_methods()
    manifest = load_manifest(args.run_root, args.dataset)
    source = methods["sources"][args.method]
    root = source_root(methods, args.method)
    build_manifest_path = args.run_root / "indexes" / args.dataset / args.method / "build.json"
    build = json.loads(build_manifest_path.read_text())
    index_path = Path(build["index"])
    if build["index_sha256"] != sha256_file(index_path):
        raise ValueError(f"Index hash changed: {index_path}")
    binary = root / source["search_binary"]
    ground_truth = read_gt_ids(manifest["public"]["gt"]["path"])
    l_values = args.l_values or [value for value in manifest["l_grid"] if value >= 100]
    if not l_values or any(value < 100 for value in l_values):
        raise ValueError("All L values must be at least topk=100")
    output = args.run_root / "results" / args.dataset / args.method / f"repeat{args.repeat}"
    output.mkdir(parents=True, exist_ok=True)
    command = [
        str(binary), "--data_type", "float", "--dist", manifest["metric"],
        "--base_data_path", manifest["base"]["path"],
        "--projection_index_save_path", str(index_path),
        "--gt_path", manifest["public"]["official_gt"]["path"] if args.method == "roargraph" else manifest["public"]["gt"]["path"],
        "--query_path", manifest["public"]["query"]["path"],
        "--L_pq", *[str(value) for value in l_values], "--k", "100",
        "-T", str(source["search"]["threads"]),
        "--labels_save_path", str(output / "labels"),
    ]
    if args.method == "roargraph":
        command += ["--evaluation_save_path", str(output / "curve.csv")]
    seconds = run_logged(command, output / "search.log")
    parsed = parse_roargraph_csv(output / "curve.csv") if args.method == "roargraph" else parse_cdmg_log(output / "search.log")
    points = []
    for L in l_values:
        labels_path = output / f"labels.L{L}.ibin"
        labels = read_gt_ids(labels_path)
        recall = recall_at_k(labels, ground_truth, 100)
        upstream = parsed[L]["upstream_recall"]
        if abs(recall - upstream) > 1e-5:
            raise ValueError(f"Recall mismatch at {args.dataset}/{args.method}/L{L}: {recall} != {upstream}")
        points.append({**parsed[L], "recall": recall, "labels": str(labels_path)})
    write_json(output / "curve.json", {
        "dataset": args.dataset, "method": args.method, "repeat": args.repeat,
        "seconds_including_load": seconds, "command": command, "points": points,
        "binary_sha256": sha256_file(binary), "index_sha256": build["index_sha256"],
        "search_source_sha256": sha256_file(root / "tests/test_search_roargraph.cpp"),
    })
    print(json.dumps({"search": "complete", "points": len(points), "output": str(output / "curve.json")}))


def summarize(args: argparse.Namespace) -> None:
    methods = load_methods()
    manifest = load_manifest(args.run_root, args.dataset)
    result_root = args.run_root / "results" / args.dataset / args.method
    curves = []
    for repeat in range(1, args.repeats + 1):
        curves.append(json.loads((result_root / f"repeat{repeat}/curve.json").read_text()))
    points = []
    for position, first in enumerate(curves[0]["points"]):
        L = first["L"]
        points.append({
            "L": L,
            "qps": float(np.median([curve["points"][position]["qps"] for curve in curves])),
            "ndc": float(np.median([curve["points"][position]["ndc"] for curve in curves])),
            "recall": float(np.mean([curve["points"][position]["recall"] for curve in curves])),
            "recall_by_repeat": [curve["points"][position]["recall"] for curve in curves],
            "qps_by_repeat": [curve["points"][position]["qps"] for curve in curves],
        })
    output = {
        "dataset": args.dataset, "method": args.method,
        "variant": manifest["variants"][args.method], "metric": manifest["metric"],
        "query_count": manifest["public"]["query"]["shape"][0],
        "threads": methods["sources"][args.method]["search"]["threads"],
        "points": points, "qps_anchors": interpolate_curve(points, manifest["anchors"], "qps"),
        "ndc_anchors": interpolate_curve(points, manifest["anchors"], "ndc"),
    }
    write_json(result_root / "summary.json", output)
    print(json.dumps({"summary": str(result_root / "summary.json"), "points": len(points)}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate official OOD-ANNS baselines")
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("build", "search", "summary"):
        sub = subparsers.add_parser(action)
        sub.add_argument("--dataset", required=True)
        sub.add_argument("--method", choices=["roargraph", "cdmg"], required=True)
        sub.add_argument("--run-root", type=Path,
                         default=Path(os.environ.get("OOD_BASELINE_INDEX_ROOT", PROJECT_ROOT / "runs/ood_baselines")))
        if action == "build":
            sub.add_argument("--device", default="cuda:5")
            sub.add_argument("--batch", type=int, default=256)
        if action == "search":
            sub.add_argument("--repeat", type=int, default=1)
            sub.add_argument("--l-values", type=int, nargs="*")
        if action == "summary":
            sub.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.action == "build":
        build_index(args)
    elif args.action == "search":
        search_index(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
