//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestFeedbackQuickSigTransitionsAndZeroAlloc(t *testing.T) {
	s := NewTestState()
	defer s.Close()
	s.SetJITEnabled(true)
	src := `
local function fn(t)
	local x = t.x
	local s = 0
	for i = 1, 8 do
		s = s + (x or 0)
	end
	return s
end
local tbl = { x = 1 }
return fn, tbl
`
	p, err := compiler.Compile("=sig_test", src)
	if err != nil {
		t.Fatal(err)
	}
	mainCl, err := s.Load(p)
	if err != nil {
		t.Fatal(err)
	}
	vals, err := s.Call(ClosureValue(mainCl))
	if err != nil {
		t.Fatal(err)
	}
	cl := s.asClosure(vals[0])
	bp := s.boundProtoOf(cl)
	var regs [256]Value
	regs[0] = vals[1]
	alg := s.jit.effectiveAlgFlags()

	sig0 := feedbackQuickSig(s, cl, bp, &regs, alg)
	sig1 := feedbackQuickSig(s, cl, bp, &regs, alg)
	if sig0 != sig1 {
		t.Fatalf("unstable feedbackQuickSig: %x vs %x", sig0, sig1)
	}

	allocs := testing.AllocsPerRun(50, func() {
		_ = feedbackQuickSig(s, cl, bp, &regs, alg)
	})
	if allocs != 0 {
		t.Fatalf("feedbackQuickSig allocated %.1f times per run, want 0", allocs)
	}

	// Transition own slot type int -> float must change signature.
	tbl := s.asTable(vals[1])
	if tbl == nil {
		t.Fatal("expected table")
	}
	*tbl.slotPtr(s.arena, 0) = FloatValue(2.5)
	sigFloat := feedbackQuickSig(s, cl, bp, &regs, alg)
	if sigFloat == sig0 {
		t.Fatalf("own slot int->float did not change feedbackQuickSig")
	}

	// Populating empty array must change signature.
	if err := s.SetTable(vals[1], IntValue(1), IntValue(10)); err != nil {
		t.Fatal(err)
	}
	sigArr := feedbackQuickSig(s, cl, bp, &regs, alg)
	if sigArr == sigFloat {
		t.Fatalf("populating empty array did not change feedbackQuickSig")
	}

	// Warming an IC slot must change signature.
	if len(bp.ic) > 0 {
		bp.ic[0].kind = icOwnSlot
		bp.ic[0].shapeRef = tbl.shapeRef
		bp.ic[0].slot = 0
		sigIC := feedbackQuickSig(s, cl, bp, &regs, alg)
		if sigIC == sigArr {
			t.Fatalf("warming IC slot did not change feedbackQuickSig")
		}
	}
}

func TestTier2NoEffectMemoAndLoopFreeFlag(t *testing.T) {
	s := NewTestState()
	defer s.Close()
	s.SetJITEnabled(true)
	src := `
local function noLoop(a, b)
	return a + b
end
local sum = 0
for i = 1, 2000 do
	sum = sum + noLoop(i, 1)
end
return noLoop, sum
`
	p, err := compiler.Compile("=memo_test", src)
	if err != nil {
		t.Fatal(err)
	}
	mainCl, err := s.Load(p)
	if err != nil {
		t.Fatal(err)
	}
	vals, err := s.Call(ClosureValue(mainCl))
	if err != nil {
		t.Fatal(err)
	}
	cl := s.asClosure(vals[0])
	bp := s.boundProtoOf(cl)
	if bp == nil {
		t.Fatal("missing boundProto")
	}
	fb := &ir.Feedback{}
	hasEff, hasOpt, _ := tier2HasEffectWithLoop(bp, fb, s.jit.effectiveAlgFlags(), false)
	if hasEff || hasOpt {
		t.Fatalf("loop-free empty feedback unexpectedly had effect: eff=%v opt=%v", hasEff, hasOpt)
	}
	if fn := s.jit.funcs[bp.protoIdx]; fn != nil && fn.tier == 1 {
		fn.hasFeedbackQ = true
		fn.tier2Recompiles = 0
		fn.hasNoEffectSig = false
		var regs [256]Value
		regs[0] = IntValue(1)
		regs[1] = IntValue(2)
		fn = s.maybeUpgradeTier2(cl, bp, &regs)
		if fn.hasLoopFlag != 1 {
			t.Fatalf("expected hasLoopFlag=1 for loop-free proto, got %d", fn.hasLoopFlag)
		}
		if fn.hasFeedbackQ {
			t.Fatalf("expected hasFeedbackQ=false after no-effect check on loop-free proto")
		}
	}
}
