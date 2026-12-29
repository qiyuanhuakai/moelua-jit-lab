package vm

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestRadixSortFloat64(t *testing.T) {
	special := []float64{
		math.Inf(1), math.Inf(-1),
		math.MaxFloat64, -math.MaxFloat64,
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		0, math.Copysign(0, -1),
		1.0, -1.0, 0.5, -0.5, 1e-300, -1e-300, 1e300, -1e300,
	}
	rng := rand.New(rand.NewSource(42))
	data := make([]float64, 0, 2048+len(special))
	data = append(data, special...)
	for i := 0; i < 1024; i++ {
		data = append(data, rng.Float64())
	}
	for i := 0; i < 1024; i++ {
		data = append(data, rng.NormFloat64()*1e50)
	}
	want := slices.Clone(data)
	slices.Sort(want)
	radixSortFloat64(data)
	var gotNegZero, wantNegZero int
	for i := range data {
		if math.Float64bits(data[i]) == math.Float64bits(math.Copysign(0, -1)) {
			gotNegZero++
		}
		if math.Float64bits(want[i]) == math.Float64bits(math.Copysign(0, -1)) {
			wantNegZero++
		}
		if data[i] != want[i] {
			t.Fatalf("mismatch at %d: got %x (%g), want %x (%g)", i,
				math.Float64bits(data[i]), data[i], math.Float64bits(want[i]), want[i])
		}
		if data[i] != 0 && math.Float64bits(data[i]) != math.Float64bits(want[i]) {
			t.Fatalf("bit mismatch at %d: got %x (%g), want %x (%g)", i,
				math.Float64bits(data[i]), data[i], math.Float64bits(want[i]), want[i])
		}
	}
	if gotNegZero != wantNegZero {
		t.Fatalf("-0.0 count mismatch: got %d, want %d", gotNegZero, wantNegZero)
	}
}
