package ir_test

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestRemainderIndexBCE(t *testing.T) {
	for _, tc := range []struct {
		expr string
		max  int64
	}{
		{"(-i)%257+1", 257},
		{"i%253+4", 256},
		{"i%257", 0},
		{"i%-257+1", 0},
		{"i%d+1", 0},
		{"i%0x7fffffffffffffff+3", 0},
	} {
		src := "return function(a,n,d) local s=0; for i=1,n do s=s+a[" + tc.expr + "] end; return s end"
		p, err := compiler.Compile("=remainder", src)
		if err != nil {
			t.Fatal(err)
		}
		var guard int64
		var load, bce bool
		for _, r := range ir.OptimizeProto(p.Protos[0], nil, 6, 12, 32) {
			for _, in := range r.Preheader {
				if !in.Dead && in.Op == ir.OpGuardMaskBound {
					guard = in.ImmI + 1
				}
			}
			for _, b := range r.Blocks {
				for _, in := range b.Insts {
					if !in.Dead && in.Op == ir.OpLoadArrInt {
						load, bce = true, in.BCE
					}
				}
			}
		}
		if !load || guard != tc.max || bce != (tc.max != 0) {
			t.Errorf("%s: load=%v guard=%d BCE=%v", tc.expr, load, guard, bce)
		}
	}
}
