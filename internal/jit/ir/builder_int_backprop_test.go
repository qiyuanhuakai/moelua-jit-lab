package ir

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func TestBuilderIntConstArithBackpropForR1(t *testing.T) {
	src := `
local function inv_acc(n, x, y)
  local state = 12345
  for step = 1, n do
    state = state + ((x * 3 - y) << 1)
  end
  return state
end
return inv_acc`
	p, err := compiler.Compile("@ho_r1_inv_expr_fold", src)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if len(p.Protos) != 1 {
		t.Fatalf("expected 1 subproto, got %d", len(p.Protos))
	}
	report := &AlgReport{Flags: AlgDefault}
	fb := &Feedback{AlgFlags: AlgDefault, AlgSink: report}
	regs := OptimizeProto(p.Protos[0], fb, 6, 12, 32)
	if len(regs) == 0 {
		t.Fatalf("expected LoopRegion for inv_acc (decisions=%+v)", report.Decisions)
	}
	var reg *LoopRegion
	for _, r := range regs {
		reg = r
	}
	if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR1IntArithRed {
		t.Fatalf("expected R1 plan for inv_acc, got reg=%+v decisions=%+v", reg, report.Decisions)
	}
}
