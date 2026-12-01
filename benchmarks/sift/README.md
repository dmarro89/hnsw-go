# Public dataset build and search benchmarks

The runners use the same vectors, queries and reference IDs. The first quarter
of the selected queries calibrates `efSearch` toward 96% Recall@10. The remaining
queries measure recall, queries per second and p95 latency. Each timing reports
the median of three single-threaded passes. The Go runner also reports a fixed
`efSearch` sweep and the bytes allocated during the build.

## Prepare the dataset

Install NumPy and h5py, then download
[SIFT1M in HDF5 format](https://ann-benchmarks.com/sift-128-euclidean.hdf5)
from ANN-Benchmarks. Use the same input file for every candidate.

```bash
repo=$(pwd)
bench=$(mktemp -d)
curl -fL https://ann-benchmarks.com/sift-128-euclidean.hdf5 -o "$bench/sift.hdf5"
python benchmarks/sift/prepare.py "$bench/sift.hdf5" "$bench/sift1m"
python benchmarks/sift/prepare.py "$bench/sift.hdf5" "$bench/sift100k" --count 100000
```

The 100k subset uses the first 100,000 training vectors and recomputes exact
neighbor IDs for that subset. Both use queries 4096 through 8191.

## Compare two Go revisions

Build the same benchmark source against both revisions. Replace `BASE_REF` with
the comparison commit and choose four distinct cores available to the process.

```bash
git worktree add --detach "$bench/base" BASE_REF
(cd "$bench/base" && go build -o "$bench/base-go" "$repo/benchmarks/sift/go/main.go")
go build -o "$bench/head-go" ./benchmarks/sift/go

taskset -c 4-7 "$bench/base-go" -data "$bench/sift1m" -query-cpu 4
taskset -c 4-7 "$bench/head-go" -data "$bench/sift1m" -query-cpu 4
```

Use alternating base/head order for repeated builds. Repeat with
`-ef-construction 200` to validate the higher build budget. A missing
`calibrated_search` means the target was above the recall measured at
`efSearch=384` on the calibration queries. Compare throughput using the actual
recall on the held-out queries.

## Compare with native hnswlib

```bash
git clone --branch v0.9.0 --depth 1 https://github.com/nmslib/hnswlib.git "$bench/hnswlib"
g++ -O3 -march=native -std=c++20 -fopenmp -I"$bench/hnswlib" \
  benchmarks/sift/hnswlib.cpp -o "$bench/sift-hnswlib"
OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 "$bench/sift-hnswlib" "$bench/sift1m" 128 4 64 4
```

For another Euclidean ANN-Benchmarks dataset, pass its HDF5 file to
`prepare.py` and set the vector dimension in both runners. The Go runner's
`build_peak_rss_mib` is the Linux process high-water mark, including input
loading. Keep the CPU, compiler, dataset and worker count in the results.
