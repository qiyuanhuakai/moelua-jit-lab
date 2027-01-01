package ir_test

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestTypedJoinTransfer(t *testing.T) {
	for _, tc := range []struct {
		init, rhs string
		guard     ir.Op
	}{
		{"i", "x", ir.OpUnboxInt},
		{"i", "x+1", ir.OpUnboxInt},
		{"0.5", "x", ir.OpUnboxFloat},
	} {
		src := "return function(n,x) local s=0; for i=1,n do local k=" + tc.init +
			"; if i&1==0 then k=" + tc.rhs + " end; s=s+k end; return s end"
		p, err := compiler.Compile("=join", src)
		if err != nil {
			t.Fatal(err)
		}
		guarded := false
		for _, r := range ir.OptimizeProto(p.Protos[0], nil, 6, 12, 32) {
			for _, in := range r.Preheader {
				if !in.Dead && in.Op == tc.guard && in.Slot == 1 {
					guarded = true
				}
			}
		}
		if !guarded {
			t.Errorf("missing source guard in %s", src)
		}
	}
}
