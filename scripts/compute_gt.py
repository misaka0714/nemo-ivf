#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ood_anns.ground_truth import compute_ground_truth_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact top-k ground truth")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--metric", choices=["l2", "ip"], required=True)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--query-offset", type=int, default=0)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--base-dataset")
    parser.add_argument("--query-dataset")
    args = parser.parse_args()
    result = compute_ground_truth_file(
        base_path=args.base,
        query_path=args.query,
        output_prefix=args.output_prefix,
        metric=args.metric,
        k=args.k,
        batch_size=args.batch_size,
        device=args.device,
        query_offset=args.query_offset,
        query_limit=args.query_limit,
        base_dataset=args.base_dataset,
        query_dataset=args.query_dataset,
    )
    print(result)


if __name__ == "__main__":
    main()
