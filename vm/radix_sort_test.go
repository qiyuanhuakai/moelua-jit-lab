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

func TestRadixSortFloat64CheckedRollbackAndFastPaths(t *testing.T) {
	// 1. NaN anywhere must return false and leave every element's exact bits unchanged.
	nanBits := uint64(0x7ff8000000001234)
	orig := []float64{3.5, math.Copysign(0, -1), -2.25, math.Inf(-1), math.Float64frombits(nanBits), math.Inf(1), 0.0}
	for i := 0; i < 600; i++ {
		orig = append(orig, float64(600-i)*0.125)
	}
	in := slices.Clone(orig)
	if radixSortFloat64Checked(in) {
		t.Fatalf("expected false when NaN is present")
	}
	for i := range orig {
		if math.Float64bits(in[i]) != math.Float64bits(orig[i]) {
			t.Fatalf("NaN rollback mutated index %d: got %x want %x", i, math.Float64bits(in[i]), math.Float64bits(orig[i]))
		}
	}

	// 2. All-equal floats (skips every pass, hits !unflipped path).
	eq := make([]float64, 1024)
	for i := range eq {
		eq[i] = math.Copysign(0, -1)
	}
	if !radixSortFloat64Checked(eq) {
		t.Fatalf("expected true for all -0.0 slice")
	}
	for i, v := range eq {
		if math.Float64bits(v) != math.Float64bits(math.Copysign(0, -1)) {
			t.Fatalf("lost -0.0 bit at %d: %x", i, math.Float64bits(v))
		}
	}

	// 3. Park-Miller 100k floats in [0, 1) (exercises all 6 passes and pass-5 fused unflip).
	pm := make([]float64, 100000)
	x := uint64(42)
	for i := range pm {
		x = (x * 16807) % 2147483647
		pm[i] = float64(x) / 2147483647.0
	}
	want := slices.Clone(pm)
	slices.Sort(want)
	if !radixSortFloat64Checked(pm) {
		t.Fatalf("expected true for Park-Miller floats")
	}
	for i := range pm {
		if math.Float64bits(pm[i]) != math.Float64bits(want[i]) {
			t.Fatalf("PM mismatch at %d: got %x want %x", i, math.Float64bits(pm[i]), math.Float64bits(want[i]))
		}
	}
}
