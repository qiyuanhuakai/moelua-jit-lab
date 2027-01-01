package ir_test

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestIntegerDivModSharing(t *testing.T) {
	for _, tc := range []struct {
		expr string
		mods int
	}{
		{"x//97 + x%97", 0},
		{"x%-37 + x//-37 + x//-37", 0},
		{"x//97 + x%47", 1},
		{"x//97 + (x+1)%97", 1},
		{"x%d + x//d", 1},
	} {
		p, err := compiler.Compile("=divmod", "return function(n,d) local s=0; for i=1,n do local x=i-50000; s=s+"+tc.expr+" end; return s end")
		if err != nil {
			t.Fatal(err)
		}
		var divs, mods int
		for _, loop := range ir.OptimizeProto(p.Protos[0], nil, 6, 12, 32) {
			for _, block := range loop.Blocks {
				for _, in := range block.Insts {
					if in.Dead {
						continue
					}
					switch in.Op {
					case ir.OpIDivI:
						divs++
					case ir.OpModI:
						mods++
					}
				}
			}
		}
		if divs != 1 || mods != tc.mods {
			t.Errorf("%s: got %d divisions and %d remainders, want 1 and %d", tc.expr, divs, mods, tc.mods)
		}
	}
}
