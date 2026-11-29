package hnsw

import (
	"math"
	"slices"
	"testing"
)

func TestSearchLayerVisitStampRollover(t *testing.T) {
	index, err := NewHNSW(DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}

	const dimension = 1
	arena := []float32{0, 1, 2}
	index.RandFunc = func() float64 { return 0.9 }
	index.InsertBatch([][]float32{arena[:1], arena[1:2], arena[2:]})
	query := []float32{0.75}
	entryIDs := []int{index.EntryPoint.ID}
	want := []int{1, 0, 2}

	t.Run("search context", func(t *testing.T) {
		ctx := newSearchContext(len(arena))
		ctx.visitStamp = math.MaxUint32
		for id := range ctx.visitedIDs {
			ctx.visitedIDs[id] = 1
		}

		got := searchLayerWithEntriesBufferContext(ctx, index.Nodes, index.DistanceFunc, query, entryIDs, len(want), 0, nil)
		if !slices.Equal(got, want) {
			t.Fatalf("search after stamp rollover = %v, want %v", got, want)
		}
	})

	t.Run("serial arena", func(t *testing.T) {
		index.visitStamp = math.MaxUint32
		for id := range index.visitedIDs {
			index.visitedIDs[id] = 1
		}

		got := index.searchLayerArena(query, entryIDs, len(want), 0, nil, arena, dimension)
		if !slices.Equal(got, want) {
			t.Fatalf("arena search after stamp rollover = %v, want %v", got, want)
		}
	})
}
