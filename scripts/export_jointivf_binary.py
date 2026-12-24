#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Export JointIVF npz for the standard FAISS GPU evaluator")
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--routing-centroids", type=Path)
    args = parser.parse_args()
    source = np.load(args.index)
    source_centroids = np.asarray(source["centroids"], dtype="<f4")
    centroids = source_centroids
    if args.routing_centroids is not None:
        centroids = np.asarray(np.load(args.routing_centroids), dtype="<f4")
        if centroids.shape != source_centroids.shape:
            raise ValueError("Routing centroids must match the fixed-index centroid shape")
    if not np.isfinite(centroids).all():
        raise ValueError("Routing centroids must be finite")
    lists = np.asarray(source["lists"], dtype="<i4")
    sizes = np.asarray(source["sizes"], dtype="<i4")
    nlist, dimensions = centroids.shape
    if lists.shape[0] != nlist or sizes.shape != (nlist,):
        raise ValueError("Invalid JointIVF arrays")
    if np.any(sizes < 0) or np.any(sizes > lists.shape[1]):
        raise ValueError("Invalid inverted-list sizes")
    ntotal = int(sizes.sum())
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("wb") as handle:
        handle.write(struct.pack("<IIIQ", nlist, dimensions, lists.shape[1], ntotal))
        handle.write(centroids.tobytes())
        handle.write(sizes.tobytes())
        handle.write(lists.tobytes())
    os.replace(temporary, args.output)
    print({"output": str(args.output), "nlist": nlist, "dimensions": dimensions, "ntotal": ntotal})


if __name__ == "__main__":
    main()
