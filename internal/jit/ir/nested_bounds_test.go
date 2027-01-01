package ir_test

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestNestedArrayIntervalProof(t *testing.T) {
	for _, tc := range []struct {
		bounds string
		fixed  bool
	}{
		{"1,3", true}, {"1,m", false}, {"0,3", false},
	} {
		src := "return function(a,b,n,m) local s=0;for i=1,n do for j=" + tc.bounds + " do s=s+a[j]*b[j] end end;return s end"
		p, err := compiler.Compile("=interval", src)
		if err != nil {
			t.Fatal(err)
		}
		var ordered, positive, hoisted int
		for _, r := range ir.OptimizeProto(p.Protos[0], &ir.Feedback{ArrKinds: map[uint8]uint8{0: ir.ArrKindInt, 1: ir.ArrKindInt}}, 6, 12, 32) {
			if !r.HasInnerFor {
				continue
			}
			for _, in := range r.Preheader {
				if !in.Dead && in.Op == ir.OpGuardArrMinLen && in.ImmI == 3 {
					hoisted++
				}
			}
			for _, in := range r.Blocks[1].Insts {
				if !in.Dead && in.Op == ir.OpGuardDynamicRange {
					switch in.ImmI {
					case ir.RangeOrdered:
						ordered++
					case ir.RangePositive:
						positive++
					}
				}
			}
		}
		if tc.fixed && (hoisted != 2 || ordered+positive != 0) || !tc.fixed && (hoisted != 0 || ordered != 1 || positive != 1) {
			t.Errorf("%s: hoisted=%d ordered=%d positive=%d", tc.bounds, hoisted, ordered, positive)
		}
	}
}
