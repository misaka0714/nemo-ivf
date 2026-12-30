#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_curve(data: dict, value: str, output: Path, ylabel: str, title: str, log_y: bool) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    plotted = False
    for method, summary in data["methods"].items():
        points = [row for row in summary.get("points", []) if row.get(value) is not None]
        if not points:
            continue
        points.sort(key=lambda row: row["recall"])
        axis.plot(
            [row["recall"] for row in points], [row[value] for row in points],
            marker="o", markersize=3, linewidth=1.4, label=summary.get("variant", method),
        )
        plotted = True
    if not plotted:
        plt.close(figure)
        raise ValueError(f"No {value} curves available for {data['dataset']}")
    axis.set_xlabel("Recall@100")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    if log_y:
        axis.set_yscale("log")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot unified OOD-ANNS comparisons")
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text())
    output = args.comparison.parent
    plot_curve(
        data, "qps", output / f"{data['dataset']}_qps.png",
        "QPS (native backend; see manifest)", f"{data['dataset']}: Recall@100 vs QPS", True,
    )
    plot_curve(
        data, "ndc", output / f"{data['dataset']}_ndc.png",
        "Distance computations / scanned postings", f"{data['dataset']}: Recall@100 vs work", True,
    )
    print(json.dumps({"plots": str(output), "dataset": data["dataset"]}))


if __name__ == "__main__":
    main()
