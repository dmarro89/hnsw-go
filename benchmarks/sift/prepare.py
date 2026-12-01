#!/usr/bin/env python3
"""Export vectors, held-out queries and exact top-10 IDs from ANN-Benchmarks HDF5."""

import argparse
from pathlib import Path

import h5py
import numpy as np


def exact_neighbors(train, queries):
    vectors = train.astype(np.float64)
    queries = queries.astype(np.float64)
    norms = np.einsum("ij,ij->i", vectors, vectors)
    truth = np.empty((len(queries), 10), dtype="<u4")
    for start in range(0, len(queries), 32):
        batch = queries[start : start + 32]
        distances = norms[None, :] - 2 * (batch @ vectors.T)
        for i, row in enumerate(distances):
            cutoff = np.partition(row, 9)[9]
            tied = np.flatnonzero(row <= cutoff)
            truth[start + i] = tied[np.lexsort((tied, row[tied]))[:10]]
    return truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--query-start", type=int, default=4096)
    parser.add_argument("--queries", type=int, default=4096)
    args = parser.parse_args()

    with h5py.File(args.dataset, "r") as source:
        count = len(source["train"]) if args.count is None else args.count
        end = args.query_start + args.queries
        if not 10 <= count <= len(source["train"]):
            parser.error("--count must be between 10 and the training-set size")
        if args.query_start < 0 or args.queries < 1 or end > len(source["test"]):
            parser.error("query selection exceeds the test set")

        args.output.mkdir(parents=True, exist_ok=True)
        queries = source["test"][args.query_start : end]
        queries.astype("<f4", copy=False).tofile(args.output / "queries.f32")
        with (args.output / "vectors.f32").open("wb") as file:
            for start in range(0, count, 25_000):
                batch = source["train"][start : min(start + 25_000, count)]
                batch.astype("<f4", copy=False).tofile(file)

        if count == len(source["train"]):
            truth = source["neighbors"][args.query_start : end, :10]
        else:
            truth = exact_neighbors(source["train"][:count], queries)
        truth.astype("<u4", copy=False).tofile(args.output / "truth.u32")
        print(f"{count:,} vectors, {queries.shape[1]} dimensions, {len(queries):,} queries")


if __name__ == "__main__":
    main()
