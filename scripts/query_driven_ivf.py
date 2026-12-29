#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ood_anns.entry_router import open_int32_matrix  # noqa: E402
from ood_anns.evaluation_pipeline import anchor_points, evaluate_ivf  # noqa: E402
from ood_anns.external_baseline import evaluate_external_baselines  # noqa: E402
from ood_anns.fbin import sha256_file, write_json  # noqa: E402
from ood_anns.navigation_pipeline import build_routes, train_navigation  # noqa: E402
from ood_anns.organization_pipeline import (  # noqa: E402
    membership_stats, prepare_shared, public_stats, route_visits, run_organization,
)

CONFIG_ROOT = PROJECT_ROOT / "configs/query_driven_ivf"
RUN_ROOT = PROJECT_ROOT / "runs/query_driven_ivf_v2"


def load_dataset(key: str) -> dict:
    payload = json.loads((CONFIG_ROOT / "datasets.json").read_text())
    dataset = payload["datasets"][key]
    dataset["key"] = key
    return dataset


def raw_arrays(dataset: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(dataset["raw_ivf"]["path"]) as source:
        return (
            np.asarray(source["centroids"], dtype=np.float32),
            np.asarray(source["assignments"], dtype=np.int32),
            np.asarray(source["sizes"], dtype=np.int32),
        )


def ensure_navigation(
    dataset: dict, root: Path, mode: str, seed: int, device: torch.device,
) -> dict:
    centroids, _, _ = raw_arrays(dataset)
    directory = root / "navigation" / mode
    directory.mkdir(parents=True, exist_ok=True)
    model_path = None if mode == "N0" else directory / "model.pt"
    routing_path = directory / "routing_centroids.npy"
    if mode == "N0":
        np.save(routing_path, centroids) if not routing_path.exists() else None
    elif not model_path.exists():
        train_navigation(
            dataset=dataset, index_path=Path(dataset["raw_ivf"]["path"]),
            output=directory, mode=mode, epochs=4, seed=seed, device=device)
    routes_path = directory / "build_routes.bin"
    if not routes_path.exists():
        build_routes(
            dataset=dataset, model_path=model_path, raw_centroids=centroids,
            output=routes_path, device=device)
    return {
        "model": model_path, "routing": routing_path, "routes": routes_path,
        "raw_centroids": centroids,
    }


def save_state_manifest(directory: Path, dataset: dict, label: str,
                        navigation: dict, index: Path, routes: Path,
                        parent: dict | None) -> None:
    write_json(directory / "state.json", {
        "label": label, "dataset": dataset["key"], "index": str(index),
        "model": str(navigation["model"]) if navigation["model"] else "raw",
        "routing_centroids": str(navigation["routing"]), "routes": str(routes),
        "model_sha256": sha256_file(navigation["model"]) if navigation["model"] else None,
        "routing_sha256": sha256_file(navigation["routing"]),
        "routes_sha256": sha256_file(routes), "index_sha256": sha256_file(index),
        "parent": parent,
    })


def ensure_state(
    dataset: dict, root: Path, label: str, navigation_mode: str,
    organization_mode: str, seed: int, device: torch.device,
) -> dict:
    shared = root.parent / "shared"
    navigation = ensure_navigation(dataset, root, navigation_mode, seed, device)
    directory = root / "states" / label
    directory.mkdir(parents=True, exist_ok=True)
    if organization_mode == "O0":
        index = Path(dataset["raw_ivf"]["path"])
    else:
        index = directory / "ivf.npz"
        if not (directory / "organization.json").exists():
            with np.load(dataset["raw_ivf"]["path"]) as source:
                raw_home = np.asarray(source["assignments"], dtype=np.int32)
            current_copy = np.full(raw_home.shape[0], -1, dtype=np.int32)
            run_organization(
                dataset=dataset, dataset_key=dataset["key"], mode=organization_mode,
                round_index=1, current_home=raw_home.copy(), current_copy=current_copy,
                raw_home=raw_home, routes=open_int32_matrix(navigation["routes"]),
                ground_truth=open_int32_matrix(Path(dataset["root"]) / "query.train.gt.bin"),
                support=np.load(shared / "support.npy"),
                inverted_base=np.load(shared / "inverted_base.npy", mmap_mode="r"),
                inverted_query=np.load(shared / "inverted_query.npy", mmap_mode="r"),
                offsets=np.load(shared / "offsets.npy"),
                demand=np.load(shared / "demand_top4.npy"), device=device,
                output=directory)
    save_state_manifest(directory, dataset, label, navigation, index,
                        navigation["routes"], None)
    metrics = evaluate_ivf(
        dataset=dataset, index_path=index, model_path=navigation["model"],
        raw_centroids=navigation["raw_centroids"],
        routing_centroids_path=navigation["routing"], output=directory / "evaluation",
        split="validation", device=str(device))
    return {
        "label": label, "directory": directory, "index": index,
        "navigation": navigation, "metrics": metrics,
    }


def save_pre_build_stats(dataset: dict, previous: dict, navigation: dict,
                         output: Path, device: torch.device) -> None:
    path = output / "build_stats.json"
    if path.exists():
        return
    with np.load(previous["index"]) as source:
        current_home = np.asarray(source["assignments"], dtype=np.int32)
        current_copy = (
            np.asarray(source["copy_targets"], dtype=np.int32)
            if "copy_targets" in source.files
            else np.full(current_home.shape[0], -1, dtype=np.int32)
        )
    with np.load(dataset["raw_ivf"]["path"]) as source:
        raw_home = np.asarray(source["assignments"], dtype=np.int32)
    routes = open_int32_matrix(navigation["routes"])
    visits = route_visits(routes, navigation["raw_centroids"].shape[0])
    stats = membership_stats(
        current_home, current_copy, raw_home, current_home, current_copy,
        visits, open_int32_matrix(Path(dataset["root"]) / "query.train.gt.bin"),
        routes, device)
    write_json(path, {
        "build": public_stats(stats),
        "navigation_history": json.loads((output / "history.json").read_text()),
        "model": str(navigation["model"]), "index": str(previous["index"]),
        "routes": str(navigation["routes"]),
    })


def run_multi_step(
    dataset: dict, root: Path, round_index: int, previous: dict,
    seed: int, device: torch.device,
) -> dict:
    shared = root.parent / "shared"
    pre = root / "intermediate" / f"R{round_index}_pre"
    pre.mkdir(parents=True, exist_ok=True)
    model_path = pre / "model.pt"
    if not model_path.exists():
        train_navigation(
            dataset=dataset, index_path=previous["index"], output=pre,
            mode="NQC", epochs=1, seed=seed, device=device,
            initial_model=previous["navigation"]["model"])
    routing_path = pre / "routing_centroids.npy"
    routes_path = pre / "build_routes.bin"
    if not routes_path.exists():
        build_routes(
            dataset=dataset, model_path=model_path,
            raw_centroids=previous["navigation"]["raw_centroids"],
            output=routes_path, device=device)
    navigation = {
        "model": model_path, "routing": routing_path, "routes": routes_path,
        "raw_centroids": previous["navigation"]["raw_centroids"],
    }
    save_pre_build_stats(dataset, previous, navigation, pre, device)
    label = f"NQC_OMC_R{round_index}"
    directory = root / "states" / label
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "ivf.npz"
    if not (directory / "organization.json").exists():
        with np.load(previous["index"]) as source:
            current_home = np.asarray(source["assignments"], dtype=np.int32)
            current_copy = (
                np.asarray(source["copy_targets"], dtype=np.int32)
                if "copy_targets" in source.files
                else np.full(current_home.shape[0], -1, dtype=np.int32)
            )
        with np.load(dataset["raw_ivf"]["path"]) as source:
            raw_home = np.asarray(source["assignments"], dtype=np.int32)
        run_organization(
            dataset=dataset, dataset_key=dataset["key"], mode="OMC",
            round_index=round_index, current_home=current_home, current_copy=current_copy,
            raw_home=raw_home, routes=open_int32_matrix(routes_path),
            ground_truth=open_int32_matrix(Path(dataset["root"]) / "query.train.gt.bin"),
            support=np.load(shared / "support.npy"),
            inverted_base=np.load(shared / "inverted_base.npy", mmap_mode="r"),
            inverted_query=np.load(shared / "inverted_query.npy", mmap_mode="r"),
            offsets=np.load(shared / "offsets.npy"),
            demand=np.load(shared / "demand_top4.npy"), device=device,
            output=directory)
    parent = {"label": previous["label"], "index": str(previous["index"]),
              "model": str(previous["navigation"]["model"])}
    save_state_manifest(directory, dataset, label, navigation, index, routes_path, parent)
    metrics = evaluate_ivf(
        dataset=dataset, index_path=index, model_path=model_path,
        raw_centroids=navigation["raw_centroids"],
        routing_centroids_path=routing_path, output=directory / "evaluation",
        split="validation", device=str(device))
    return {"label": label, "directory": directory, "index": index,
            "navigation": navigation, "metrics": metrics}


def run_budget_control(dataset: dict, root: Path, previous: dict,
                       seed: int, device: torch.device) -> dict:
    directory = root / "states" / "LAION_BUDGET_CONTROL"
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "model.pt"
    if not model_path.exists():
        train_navigation(
            dataset=dataset, index_path=previous["index"], output=directory,
            mode="NQC", epochs=2, seed=seed, device=device,
            initial_model=previous["navigation"]["model"])
    routing_path = directory / "routing_centroids.npy"
    routes_path = directory / "build_routes.bin"
    if not routes_path.exists():
        build_routes(
            dataset=dataset, model_path=model_path,
            raw_centroids=previous["navigation"]["raw_centroids"],
            output=routes_path, device=device)
    navigation = {
        "model": model_path, "routing": routing_path, "routes": routes_path,
        "raw_centroids": previous["navigation"]["raw_centroids"],
    }
    save_pre_build_stats(dataset, previous, navigation, directory, device)
    parent = {"label": previous["label"], "index": str(previous["index"]),
              "model": str(previous["navigation"]["model"])}
    save_state_manifest(directory, dataset, "LAION_BUDGET_CONTROL",
                        navigation, previous["index"], routes_path, parent)
    metrics = evaluate_ivf(
        dataset=dataset, index_path=previous["index"], model_path=model_path,
        raw_centroids=navigation["raw_centroids"],
        routing_centroids_path=routing_path, output=directory / "evaluation",
        split="validation", device=str(device))
    return {"label": "LAION_BUDGET_CONTROL", "directory": directory,
            "index": previous["index"], "navigation": navigation, "metrics": metrics}


def run_dataset(key: str, seed: int, device: torch.device) -> tuple[dict, dict]:
    dataset = load_dataset(key)
    root = RUN_ROOT / key / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "dataset_config.json", dataset)
    prepare_shared(dataset, root.parent / "shared", device, 256)
    states = {}
    if seed == 42:
        states["N0_O0"] = ensure_state(dataset, root, "N0_O0", "N0", "O0", seed, device)
        for mode in ("NQ", "NC", "NQC"):
            states[f"{mode}_O0"] = ensure_state(
                dataset, root, f"{mode}_O0", mode, "O0", seed, device)
        for organization in ("OM", "OC", "OMC"):
            label = f"NQC_{organization}" if organization != "OMC" else "NQC_OMC_R1"
            states[label] = ensure_state(
                dataset, root, label, "NQC", organization, seed, device)
        for mode in ("NQ", "NC"):
            states[f"{mode}_OMC"] = ensure_state(
                dataset, root, f"{mode}_OMC", mode, "OMC", seed, device)
        previous = states["NQC_OMC_R1"]
        for round_index in (2, 3):
            previous = run_multi_step(dataset, root, round_index, previous, seed, device)
            states[f"NQC_OMC_R{round_index}"] = previous
        if key == "laion10m":
            states["LAION_BUDGET_CONTROL"] = run_budget_control(
                dataset, root, states["NQC_OMC_R1"], seed, device)
    else:
        states["NQC_O0"] = ensure_state(dataset, root, "NQC_O0", "NQC", "O0", seed, device)
        states["NQC_OMC_R1"] = ensure_state(
            dataset, root, "NQC_OMC_R1", "NQC", "OMC", seed, device)
    return dataset, states


def run_public(dataset: dict, states: dict, device: torch.device) -> None:
    for label in ("N0_O0", "NQC_O0", "NQC_OMC_R1"):
        state = states[label]
        evaluate_ivf(
            dataset=dataset, index_path=state["index"],
            model_path=state["navigation"]["model"],
            raw_centroids=state["navigation"]["raw_centroids"],
            routing_centroids_path=state["navigation"]["routing"],
            output=state["directory"] / "public", split="public", device=str(device))


def summarize_dataset(dataset: dict, seed: int) -> None:
    root = RUN_ROOT / dataset["key"] / f"seed{seed}"
    raw_metrics = json.loads((root / "states/N0_O0/evaluation/validation_metrics.json").read_text()) if seed == 42 else None
    nqc_metrics = json.loads((root / "states/NQC_O0/evaluation/validation_metrics.json").read_text())
    anchors = dataset["validation_anchors"]["values"]
    states = {}
    for directory in sorted((root / "states").iterdir()):
        if not directory.is_dir():
            continue
        metrics_path = directory / "evaluation/validation_metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        comparison = None if raw_metrics is None else __import__(
            "ood_anns.evaluation_pipeline", fromlist=["compare_metrics"]
        ).compare_metrics(raw_metrics, metrics, anchors)
        states[directory.name] = {
            "anchors": anchor_points(metrics["curve"], anchors),
            "over_raw": comparison,
        }
    write_json(root / "summary.json", {"states": states,
             "nqc_over_raw": None if raw_metrics is None else __import__(
                 "ood_anns.evaluation_pipeline", fromlist=["compare_metrics"]
             ).compare_metrics(raw_metrics, nqc_metrics, anchors)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "train", "organize", "export", "evaluate", "state", "smoke", "run", "public", "summary", "external"])
    parser.add_argument("--dataset", choices=["t2i1m", "t2i10m", "laion10m"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--navigation-mode", choices=["N0", "NQ", "NC", "NQC"], default="NQC")
    parser.add_argument("--organization-mode", choices=["O0", "OM", "OC", "OMC"], default="OMC")
    parser.add_argument("--rounds", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    device = torch.device(args.device)
    keys = (args.dataset,) if args.dataset is not None else ("t2i1m", "t2i10m", "laion10m")
    if args.action == "run":
        for key in keys:
            for seed in (42, 43):
                dataset, states = run_dataset(key, seed, device)
                if seed == 42:
                    run_public(dataset, states, device)
                summarize_dataset(dataset, seed)
        return
    if args.action == "smoke":
        dataset = load_dataset("t2i1m")
        root = RUN_ROOT / "t2i1m/seed42"
        prepare_shared(dataset, root.parent / "shared", device, 256)
        ensure_state(dataset, root, "NQC_OMC_R1", "NQC", "OMC", 42, device)
        return
    if args.action == "external":
        for key in keys:
            dataset = load_dataset(key)
            for split in ("validation", "public"):
                evaluate_external_baselines(
                    dataset, key, split, args.device,
                    RUN_ROOT / key / "external" / split)
        return
    if args.action in {"public", "summary"}:
        for key in keys:
            dataset = load_dataset(key)
            if args.action == "public":
                states = {}
                root = RUN_ROOT / key / "seed42"
                for label in ("N0_O0", "NQC_O0", "NQC_OMC_R1"):
                    directory = root / "states" / label
                    state = json.loads((directory / "state.json").read_text())
                    states[label] = {
                        "directory": directory, "index": Path(state["index"]),
                        "navigation": {
                            "model": None if state["model"] == "raw" else Path(state["model"]),
                            "routing": Path(state["routing_centroids"]),
                            "raw_centroids": raw_arrays(dataset)[0],
                        },
                    }
                run_public(dataset, states, device)
            summarize_dataset(dataset, args.seed)
        return
    if args.dataset is None:
        raise ValueError("--dataset is required for custom states")
    dataset = load_dataset(args.dataset)
    root = RUN_ROOT / args.dataset / f"seed{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    prepare_shared(dataset, root.parent / "shared", device, 256)
    if args.action == "init":
        return
    navigation = ensure_navigation(dataset, root, args.navigation_mode, args.seed, device)
    if args.action == "train":
        return
    label = f"{args.navigation_mode}_{args.organization_mode}"
    if args.organization_mode == "OMC":
        label += f"_R{args.rounds}"
    if args.rounds == 1:
        state = ensure_state(dataset, root, label, args.navigation_mode,
                             args.organization_mode, args.seed, device)
    else:
        previous = ensure_state(dataset, root, f"{args.navigation_mode}_OMC_R1",
                                args.navigation_mode, "OMC", args.seed, device)
        for round_index in range(2, args.rounds + 1):
            previous = run_multi_step(dataset, root, round_index, previous, args.seed, device)
        state = previous
    if args.action in {"organize", "export"}:
        return


if __name__ == "__main__":
    main()
