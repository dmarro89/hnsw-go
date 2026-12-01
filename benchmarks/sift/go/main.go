package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"

	"dmarro89.github.com/hnsw-go/hnsw"
)

const k = 10

type queryResult struct {
	EfSearch int     `json:"ef_search"`
	Recall   float64 `json:"recall_at_10"`
	QPS      float64 `json:"qps"`
	P95Us    float64 `json:"p95_us"`
}

type result struct {
	Vectors          int           `json:"vectors"`
	Dimensions       int           `json:"dimensions"`
	Workers          int           `json:"workers"`
	EfConstruction   int           `json:"ef_construction"`
	BuildSeconds     float64       `json:"build_seconds"`
	AllocatedMiB     float64       `json:"build_allocated_mib"`
	PeakRSSMiB       float64       `json:"build_peak_rss_mib,omitempty"`
	RetainedHeapMiB  float64       `json:"retained_go_heap_mib"`
	Search           []queryResult `json:"search"`
	CalibratedSearch *queryResult  `json:"calibrated_search,omitempty"`
}

func main() {
	data := flag.String("data", "", "directory from prepare.py")
	dimension := flag.Int("dim", 128, "vector dimension")
	workers := flag.Int("workers", 4, "number of parallel build workers")
	efConstruction := flag.Int("ef-construction", 64, "build candidate count")
	search := flag.String("ef-search", "32,64,128,384", "comma-separated query candidate counts")
	targetRecall := flag.Float64("target-recall", 0.96, "calibration target (0 disables calibration)")
	queryCPU := flag.Int("query-cpu", -1, "CPU for the query thread on Linux (negative leaves affinity unchanged)")
	flag.Parse()
	if *data == "" || *dimension <= 0 || *workers <= 0 || *efConstruction <= 0 || *targetRecall < 0 || *targetRecall > 1 {
		flag.Usage()
		os.Exit(2)
	}

	vectors := readVectors(filepath.Join(*data, "vectors.f32"), *dimension)
	queries := readVectors(filepath.Join(*data, "queries.f32"), *dimension)
	truth := readFile[uint32](filepath.Join(*data, "truth.u32"))
	if len(vectors) < k || len(queries) < 4 || len(truth) != len(queries)*k {
		panic("expected at least ten indexed vectors, four queries and ten reference IDs per query")
	}
	runtime.GOMAXPROCS(*workers)
	debug.FreeOSMemory()

	index, err := hnsw.NewHNSW(hnsw.Config{
		M: 16, Mmax: 16, Mmax0: 32, MaxLevel: 16,
		EfConstruction: *efConstruction, DistanceFunc: hnsw.EuclideanDistance,
	})
	check(err)
	index.RandFunc = rand.New(rand.NewPCG(5050, 5050)).Float64

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	check(index.BuildParallel(vectors, hnsw.BulkBuildConfig{
		Workers: *workers, BatchSize: max(64, *workers*16), EfConstruction: *efConstruction,
	}))
	elapsed := time.Since(start)
	runtime.ReadMemStats(&after)
	peakRSS := peakRSSMiB()
	runtime.GC()

	output := result{
		Vectors: len(vectors), Dimensions: *dimension, Workers: *workers, EfConstruction: *efConstruction,
		BuildSeconds: elapsed.Seconds(), AllocatedMiB: mib(after.TotalAlloc - before.TotalAlloc),
		PeakRSSMiB: peakRSS,
	}
	runtime.ReadMemStats(&after)
	output.RetainedHeapMiB = mib(after.HeapAlloc)
	fmt.Fprintf(os.Stderr, "%s build in %.2fs\n", *data, output.BuildSeconds)

	runtime.GOMAXPROCS(1)
	pinQueryThread(*queryCPU)
	calibrationSize := len(queries) / 4
	holdout := queries[calibrationSize:]
	holdoutTruth := truth[calibrationSize*k:]
	for value := range strings.SplitSeq(*search, ",") {
		ef, err := strconv.Atoi(value)
		check(err)
		output.Search = append(output.Search, measure(index, holdout, holdoutTruth, ef))
	}
	if *targetRecall > 0 {
		ef, ok := calibrate(index, queries[:calibrationSize], truth[:calibrationSize*k], *targetRecall)
		if ok {
			for _, row := range output.Search {
				if row.EfSearch == ef {
					output.CalibratedSearch = &row
					break
				}
			}
			if output.CalibratedSearch == nil {
				row := measure(index, holdout, holdoutTruth, ef)
				output.CalibratedSearch = &row
			}
		}
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	check(encoder.Encode(output))
}

func calibrate(index *hnsw.HNSW, queries [][]float32, truth []uint32, target float64) (int, bool) {
	const ceiling = 384
	if recall(index, queries, truth, ceiling) < target {
		return 0, false
	}
	low, high := k, ceiling
	for low < high {
		mid := (low + high) / 2
		if recall(index, queries, truth, mid) >= target {
			high = mid
		} else {
			low = mid + 1
		}
	}
	return low, true
}

func recall(index *hnsw.HNSW, queries [][]float32, truth []uint32, ef int) float64 {
	dst := make([]int, 0, ef)
	hits := 0
	for i, query := range queries {
		for _, id := range index.SearchInto(query, k, ef, dst) {
			if slices.Contains(truth[i*k:(i+1)*k], uint32(id)) {
				hits++
			}
		}
	}
	return float64(hits) / float64(len(queries)*k)
}

func measure(index *hnsw.HNSW, queries [][]float32, truth []uint32, ef int) queryResult {
	if ef < k {
		panic("efSearch must be at least ten")
	}
	score := recall(index, queries, truth, ef)
	dst := make([]int, 0, ef)
	latencies := make([]time.Duration, len(queries))
	qps, p95 := [3]float64{}, [3]time.Duration{}
	for round := range qps {
		start := time.Now()
		for i, query := range queries {
			one := time.Now()
			found := index.SearchInto(query, k, ef, dst)
			latencies[i] = time.Since(one)
			if len(found) != k {
				panic("query returned fewer than ten neighbors")
			}
		}
		qps[round] = float64(len(queries)) / time.Since(start).Seconds()
		slices.Sort(latencies)
		p95[round] = latencies[len(latencies)*95/100]
	}
	slices.Sort(qps[:])
	slices.Sort(p95[:])
	return queryResult{EfSearch: ef, Recall: score, QPS: qps[1], P95Us: float64(p95[1]) / 1000}
}

func pinQueryThread(cpu int) {
	if cpu < 0 {
		return
	}
	runtime.LockOSThread()
	thread, err := os.Readlink("/proc/thread-self")
	check(err)
	output, err := exec.Command("taskset", "-pc", strconv.Itoa(cpu), filepath.Base(thread)).CombinedOutput()
	if err != nil {
		panic(fmt.Errorf("taskset: %w: %s", err, output))
	}
}

func readVectors(path string, dim int) [][]float32 {
	flat := readFile[float32](path)
	if len(flat)%dim != 0 {
		panic("vector file size is not a multiple of the dimension")
	}
	rows := make([][]float32, len(flat)/dim)
	for i := range rows {
		start, end := i*dim, (i+1)*dim
		rows[i] = flat[start:end:end]
	}
	return rows
}

func readFile[T float32 | uint32](path string) []T {
	input, err := os.Open(path)
	check(err)
	defer input.Close()
	info, err := input.Stat()
	check(err)
	if info.Size()%4 != 0 {
		panic("invalid vector or reference file size")
	}
	output := make([]T, info.Size()/4)
	const chunk = 128 * 1024
	for offset := 0; offset < len(output); offset += chunk {
		check(binary.Read(input, binary.LittleEndian, output[offset:min(offset+chunk, len(output))]))
	}
	return output
}

func peakRSSMiB() float64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for line := range strings.SplitSeq(string(data), "\n") {
		if strings.HasPrefix(line, "VmHWM:") {
			kib, err := strconv.ParseFloat(strings.Fields(line)[1], 64)
			check(err)
			return kib / 1024
		}
	}
	return 0
}

func mib(bytes uint64) float64 {
	return float64(bytes) / (1024 * 1024)
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
