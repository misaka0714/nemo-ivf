#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "runs/mechanism_validation"
FIGURES = ROOT / "figures"


def navigation_plot() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for row, key in enumerate(("t2i10m", "laion10m")):
        summary = json.loads((ROOT / "navigation" / key / "summary.json").read_text())
        for col, nprobe in enumerate(("32", "64")):
            ax = axes[row, col]
            gd = summary["points"][nprobe]["coverage_cost"]
            for mode, color in (("N0", "black"), ("NQ", "tab:blue"), ("NC", "tab:orange"), ("NQC", "tab:green")):
                x, y = gd[mode]["D"] / 1e9, gd[mode]["G"] / 1e6
                ax.scatter(x, y, s=45, color=color, label=mode)
                ax.annotate(mode, (x, y), fontsize=9)
                if mode != "N0":
                    ax.annotate("", xy=(x, y), xytext=(gd["N0"]["D"] / 1e9, gd["N0"]["G"] / 1e6),
                                arrowprops={"arrowstyle": "->", "color": color, "alpha": 0.45})
            ax.set_title(f"{key}, nprobe={nprobe}")
            ax.set_xlabel("posting visits D (billions)")
            ax.set_ylabel("unique GT coverage G (millions)")
            ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.savefig(FIGURES / "navigation_mechanisms.png", dpi=170)
    plt.close(fig)


def copy_plot() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, key in zip(axes, ("webvid25m", "laion10m")):
        arrays = np.load(ROOT / "copy" / key / "pairs.npz")
        x = arrays["single_miss_fraction"]
        y = arrays["increment_fraction"]
        bins = np.asarray([0, 0.25, 0.5, 0.75, 0.9, 0.97, 1.00001])
        centers, medians, counts = [], [], []
        for low, high in zip(bins[:-1], bins[1:]):
            mask = (x >= low) & (x < high)
            if mask.any():
                centers.append(float(x[mask].mean()))
                medians.append(float(y[mask].mean()))
                counts.append(int(mask.sum()))
        ax.plot(centers, medians, marker="o")
        for x_value, y_value, count in zip(centers, medians, counts):
            ax.annotate(f"n={count}", (x_value, y_value), fontsize=8)
        ax.set_title(f"{key}: actual dual IDs")
        ax.set_xlabel("single-position uncovered fraction (validation)")
        ax.set_ylabel("second-position increment fraction")
        ax.grid(alpha=0.25)
    fig.savefig(FIGURES / "copy_complementarity.png", dpi=170)
    plt.close(fig)


def single_plot() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, key in zip(axes, ("webvid25m", "laion10m")):
        root = PROJECT_ROOT / "runs/query_driven_ivf_engineering" / key
        for label, name, color in (("NQC_OMC_R1", "Full (optimized)", "tab:green"),
                                   ("NQC_SINGLE_FROM_FULL", "Single-from-Full (optimized)", "tab:blue")):
            metrics = json.loads((root / label / "curves/optimized/validation_metrics.json").read_text())
            x = [point["recall_at_100"] for point in metrics["curve"]]
            y = [point["total_qps"] for point in metrics["curve"]]
            ax.plot(x, y, marker="o", label=name, color=color)
        if key == "laion10m":
            metrics = json.loads((PROJECT_ROOT / "runs/query_driven_ivf" / key / "seed42/states/NQC_OM/evaluation/validation_metrics.json").read_text())
            ax.plot([point["recall_at_100"] for point in metrics["curve"]],
                    [point["total_qps"] for point in metrics["curve"]],
                    linestyle="--", marker="x", label="OM (reference)", color="tab:orange")
        ax.set_yscale("log")
        ax.set_title(key)
        ax.set_xlabel("Recall@100")
        ax.set_ylabel("total QPS (log scale)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(FIGURES / "single_vs_full.png", dpi=170)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    navigation_plot()
    copy_plot()
    single_plot()
    print({"figures": [str(path) for path in sorted(FIGURES.glob("*.png"))]})


if __name__ == "__main__":
    main()
