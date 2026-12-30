#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.fbin import open_fbin, write_fbin, write_int32_matrix, write_json  # noqa: E402
from ood_anns.ood_baselines import (  # noqa: E402
    PROJECT_ROOT as REPO_ROOT,
    dataset_keys,
    ensure_official_gt,
    fbin_shape,
    load_dataset,
    load_methods,
    matrix_shape,
    read_gt_ids,
    sha256_file,
    sha256_prefix,
    source_commit,
    source_root,
)


def file_record(path: Path, *, vector: bool = False, expected_sha256: str | None = None) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    record = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    record["shape"] = list(fbin_shape(path) if vector else matrix_shape(path))
    if expected_sha256 and record["sha256"] != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {path}: {record['sha256']} != {expected_sha256}")
    return record


def dataset_paths(dataset: dict, split: str) -> dict:
    root = Path(dataset["root"])
    split_data = dataset["splits"][split]
    return {
        "query": root / split_data["query"],
        "gt": root / split_data["gt"],
        "expected_query_rows": split_data["rows"],
        "expected_gt_sha256": split_data.get("gt_sha256"),
    }


def preflight_dataset(key: str, run_root: Path, methods: dict, device: str, batch: int) -> dict:
    dataset = load_dataset(key)
    base_path = Path(dataset["root"]) / dataset["base"]["path"]
    train = dataset_paths(dataset, "train")
    public = dataset_paths(dataset, "public")
    base = file_record(base_path, vector=True)
    if base["shape"] != dataset["base"]["shape"]:
        raise ValueError(f"Base shape mismatch for {key}: {base['shape']}")
    train_query = file_record(train["query"], vector=True)
    train_gt = file_record(train["gt"], expected_sha256=train["expected_gt_sha256"])
    public_query = file_record(public["query"], vector=True)
    public_gt = file_record(public["gt"], expected_sha256=public["expected_gt_sha256"])
    if train_query["shape"][0] != train["expected_query_rows"] or train_gt["shape"] != [train["expected_query_rows"], 100]:
        raise ValueError(f"Train query/GT shape mismatch for {key}")
    if public_query["shape"][0] != public["expected_query_rows"] or public_gt["shape"] != [public["expected_query_rows"], 100]:
        raise ValueError(f"Public query/GT shape mismatch for {key}")
    if train_query["shape"][1] != base["shape"][1] or public_query["shape"][1] != base["shape"][1]:
        raise ValueError(f"Query dimensions differ for {key}")
    if not np.array_equal(read_gt_ids(train["gt"]), open_int32_matrix(train["gt"])):
        raise ValueError(f"Invalid train GT IDs for {key}")
    if not np.array_equal(read_gt_ids(public["gt"]), open_int32_matrix(public["gt"])):
        raise ValueError(f"Invalid public GT IDs for {key}")

    output = run_root / "preflight" / key
    official_train = ensure_official_gt(
        base_path=base_path, query_path=train["query"], ids_path=train["gt"],
        output=output / "train.gt.ibin", metric=dataset["metric"], device=device, batch=batch,
    )
    official_public = ensure_official_gt(
        base_path=base_path, query_path=public["query"], ids_path=public["gt"],
        output=output / "public.gt.ibin", metric=dataset["metric"], device=device, batch=batch,
    )
    sources = {}
    for method in ("roargraph", "cdmg"):
        root = source_root(methods, method)
        actual_commit = source_commit(root)
        expected_commit = methods["sources"][method]["commit"]
        if actual_commit != expected_commit:
            raise ValueError(f"{method} commit mismatch: {actual_commit} != {expected_commit}")
        sources[method] = {
            "root": str(root), "commit": actual_commit,
            "build_binary": str(root / methods["sources"][method]["build_binary"]),
            "search_binary": str(root / methods["sources"][method]["search_binary"]),
        }

    cross_checks = {}
    if key == "webvid25m":
        raw = Path("/root/datasets/ood-anns/webvid-2.5m/raw")
        original_base = raw / "clip.webvid.base.2.5M.fbin"
        original_train = raw / "webvid.query.train.2.5M.fbin"
        original_public = raw / "webvid.query.10k.fbin"
        original_gt = raw / "webvid.gt.10k.ibin"
        official_subset = raw / "query.train.fbin"
        cross_checks["base_matches_official"] = sha256_file(original_base) == base["sha256"]
        cross_checks["train_matches_official_subset"] = sha256_file(official_subset) == train_query["sha256"]
        prefix_bytes = 8 + train["expected_query_rows"] * base["shape"][1] * 4
        prefix_matches = sha256_prefix(original_train, prefix_bytes) == train_query["sha256"]
        cross_checks["public_matches_official"] = sha256_file(original_public) == public_query["sha256"]
        cross_checks["public_gt_ids_match_official"] = bool(np.array_equal(
            read_gt_ids(original_gt, with_distances=True), read_gt_ids(public["gt"])))
        if not all(cross_checks.values()):
            raise ValueError(f"WebVid official-data cross-check failed: {cross_checks}")
        if not prefix_matches:
            cross_checks["warning"] = (
                "The official 1M query.train.fbin subset is used and verified, but it is not "
                "a direct prefix of webvid.query.train.2.5M.fbin")

    manifest = {
        "protocol_version": methods["protocol_version"], "dataset": key,
        "root": dataset["root"], "base": base,
        "train": {"query": train_query, "gt": train_gt, "official_gt": official_train},
        "public": {"query": public_query, "gt": public_gt, "official_gt": official_public},
        "metric": dataset["metric"], "normalize": False,
        "sources": sources, "variants": methods["dataset_variants"][key],
        "anchors": methods["anchors"], "l_grid": methods["l_grid"],
        "cross_checks": cross_checks,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def exact_ids(base: np.ndarray, queries: np.ndarray, metric: str, topk: int) -> np.ndarray:
    if metric == "l2":
        distances = np.square(queries[:, None, :] - base[None, :, :]).sum(axis=2)
        return np.argsort(distances, axis=1)[:, :topk].astype(np.int32)
    scores = queries @ base.T
    return np.argsort(-scores, axis=1)[:, :topk].astype(np.int32)


def make_fixture(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.source)
    root = Path(dataset["root"])
    base = np.asarray(open_fbin(root / dataset["base"]["path"])[:args.base_rows])
    train = np.asarray(open_fbin(root / dataset["splits"]["train"]["query"])[:args.train_rows])
    public = np.asarray(open_fbin(root / dataset["splits"]["public"]["query"])[:args.query_rows])
    output = args.output
    write_fbin(output / "base.fbin", base)
    write_fbin(output / "train.fbin", train)
    write_fbin(output / "public.fbin", public)
    train_ids = exact_ids(base, train, dataset["metric"], 100)
    public_ids = exact_ids(base, public, dataset["metric"], 100)
    write_int32_matrix(output / "train.ids.bin", train_ids)
    write_int32_matrix(output / "public.ids.bin", public_ids)
    train_gt = ensure_official_gt(
        base_path=output / "base.fbin", query_path=output / "train.fbin",
        ids_path=output / "train.ids.bin", output=output / "train.gt.ibin",
        metric=dataset["metric"], device="cpu", batch=16,
    )
    public_gt = ensure_official_gt(
        base_path=output / "base.fbin", query_path=output / "public.fbin",
        ids_path=output / "public.ids.bin", output=output / "public.gt.ibin",
        metric=dataset["metric"], device="cpu", batch=16,
    )
    write_json(output / "fixture.json", {
        "dataset": args.source, "metric": dataset["metric"], "base": list(base.shape),
        "train": list(train.shape), "public": list(public.shape),
        "official_train_gt": train_gt, "official_public_gt": public_gt,
    })
    print(json.dumps({"fixture": str(output), "base": base.shape, "train": train.shape, "public": public.shape}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight unified OOD-ANNS baseline data")
    subparsers = parser.add_subparsers(dest="action", required=True)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--dataset", choices=[*dataset_keys(), "all"], default="all")
    preflight.add_argument("--run-root", type=Path,
                           default=Path(os.environ.get("OOD_BASELINE_INDEX_ROOT", PROJECT_ROOT / "runs/ood_baselines")))
    preflight.add_argument("--device", default="cuda:5")
    preflight.add_argument("--batch", type=int, default=512)
    fixture = subparsers.add_parser("fixture")
    fixture.add_argument("--source", choices=dataset_keys(), default="t2i1m")
    fixture.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs/ood_baselines/smoke")
    fixture.add_argument("--base-rows", type=int, default=256)
    fixture.add_argument("--train-rows", type=int, default=32)
    fixture.add_argument("--query-rows", type=int, default=16)
    args = parser.parse_args()
    if args.action == "fixture":
        if args.base_rows < 100 or args.train_rows <= 0 or args.query_rows <= 0:
            parser.error("Fixture requires at least 100 base rows and positive query rows")
        make_fixture(args)
        return
    methods = load_methods()
    keys = dataset_keys() if args.dataset == "all" else (args.dataset,)
    manifests = [preflight_dataset(key, args.run_root, methods, args.device, args.batch) for key in keys]
    write_json(args.run_root / "preflight" / "summary.json", {
        "complete": True, "datasets": [manifest["dataset"] for manifest in manifests],
        "manifests": [str(args.run_root / "preflight" / key / "manifest.json") for key in keys],
    })
    print(json.dumps({"preflight": "complete", "datasets": [manifest["dataset"] for manifest in manifests]}))


if __name__ == "__main__":
    main()
