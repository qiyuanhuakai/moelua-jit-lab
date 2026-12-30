package ir

import (
	"testing"
)

func TestAlgR3ParseFlags(t *testing.T) {
	if ParseAlgFlags("r3", false) != (AlgEnabled | AlgR3LinRec2) {
		t.Fatalf("expected AlgEnabled|AlgR3LinRec2 for 'r3'")
	}
	if ParseAlgFlags("r3,dry", false) != (AlgEnabled | AlgR3LinRec2 | AlgDryRun) {
		t.Fatalf("expected AlgEnabled|AlgR3LinRec2|AlgDryRun for 'r3,dry'")
	}
	if ParseAlgFlags("all", false)&AlgR3LinRec2 == 0 {
		t.Fatalf("expected AlgR3LinRec2 in 'all'")
	}
	if ParseAlgFlags("default", false)&AlgR3LinRec2 == 0 {
		t.Fatalf("expected AlgR3LinRec2 in 'default'")
	}
	if ParseAlgFlags("", false)&AlgR3LinRec2 == 0 {
		t.Fatalf("expected AlgR3LinRec2 in empty default")
	}
	if ParseAlgFlags("off", false)&AlgR3LinRec2 != 0 {
		t.Fatalf("expected AlgR3LinRec2 cleared in 'off'")
	}
}

func TestAlgR3RecognitionAndRejections(t *testing.T) {
	pos := []struct {
		name      string
		src       string
		hasAffine bool
	}{
		{"fibonacci_simul", `return function(n) local x,y=0,1; for i=1,n do x,y=y,x+y end; return x,y end`, false},
		{"lucas_simul", `return function(n) local x,y=2,1; for i=1,n do x,y=y,x+y end; return x,y end`, false},
		{"pell_simul", `return function(n) local x,y=0,1; for i=1,n do x,y=y,x+2*y end; return x,y end`, false},
		{"temp_local", `return function(n) local x,y=0,1; for i=1,n do local t=x+y; x=y; y=t end; return x,y end`, false},
		{"commuted_add", `return function(n) local x,y=1,3; for i=1,n do local t=y+x; x=y; y=t end; return x,y end`, false},
		{"sequential_inplace", `return function(n) local x,y=1,1; for i=1,n do x=x+y; y=y+x end; return x,y end`, false},
		{"general_const_affine", `return function(n) local x,y=3,5; for i=1,n do x,y=2*x+3*y+7,-x+4*y-11 end; return x,y end`, true},
		{"general_dyn_linear", `return function(n,a,b,c,d) local x,y=1,2; for i=1,n do x,y=a*x+b*y,c*x+d*y end; return x,y end`, false},
		{"general_dyn_affine", `return function(n,a,b,c,d,e,f) local x,y=1,2; for i=1,n do x,y=a*x+b*y+e,c*x+d*y+f end; return x,y end`, true},
		{"shift_coeff", `return function(n) local x,y=1,2; for i=1,n do x,y=(x<<1)+y,(y<<2)-x+3 end; return x,y end`, true},
		{"neg_step", `return function(n) local x,y=0,1; for i=n,1,-1 do x,y=y,x+y end; return x,y end`, false},
		{"dyn_step", `return function(lo,hi,st) local x,y=0,1; for i=lo,hi,st do x,y=y,x+y end; return x,y end`, false},
	}
	for _, tc := range pos {
		t.Run(tc.name, func(t *testing.T) {
			reg, sink := findFirstAlgRegion(t, tc.src, AlgEnabled|AlgR3LinRec2)
			if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR3LinRec2Recur {
				t.Fatalf("expected R3 plan for %s, got reg=%v decisions=%+v", tc.name, reg, sink.Decisions)
			}
			if reg.Alg.R3HasAffine != tc.hasAffine {
				t.Fatalf("%s: R3HasAffine=%v want %v (summary=%s)", tc.name, reg.Alg.R3HasAffine, tc.hasAffine, reg.Alg.Summary)
			}
			if sink.R3.Identified != 1 {
				t.Fatalf("expected Identified=1, got %d", sink.R3.Identified)
			}
		})
	}

	// Verify exact matrix coefficient extraction for an asymmetric affine recurrence.
	t.Run("exact_coeffs_asymmetric", func(t *testing.T) {
		reg, _ := findFirstAlgRegion(t, `return function(n) local x,y=1,2; for i=1,n do x,y=3*x-5*y+7,11*x+13*y-17 end; return x,y end`, AlgEnabled|AlgR3LinRec2)
		if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR3LinRec2Recur {
			t.Fatalf("expected R3 plan")
		}
		p := reg.Alg
		if !p.R3AConst || !p.R3BConst || !p.R3CConst || !p.R3DConst || !p.R3EConst || !p.R3FConst {
			t.Fatalf("expected all const coeffs, got %+v", p)
		}
		// Either (x,y) or (y,x) ordering is valid depending on reg.Vars ordering.
		okXY := p.R3AImm == 3 && p.R3BImm == -5 && p.R3EImm == 7 && p.R3CImm == 11 && p.R3DImm == 13 && p.R3FImm == -17
		okYX := p.R3AImm == 13 && p.R3BImm == 11 && p.R3EImm == -17 && p.R3CImm == -5 && p.R3DImm == 3 && p.R3FImm == 7
		if !okXY && !okYX {
			t.Fatalf("unexpected coeffs: a=%d b=%d e=%d c=%d d=%d f=%d",
				p.R3AImm, p.R3BImm, p.R3EImm, p.R3CImm, p.R3DImm, p.R3FImm)
		}
	})

	// DryRun must identify R3 but NOT attach reg.Alg.
	t.Run("dry_run", func(t *testing.T) {
		reg, sink := findFirstAlgRegion(t, `return function(n) local x,y=0,1; for i=1,n do x,y=y,x+y end; return x,y end`, AlgDefault|AlgDryRun)
		if reg == nil || reg.Alg != nil {
			t.Fatalf("dry run must not attach AlgPlan: reg=%v", reg)
		}
		if sink.R3.Identified != 1 || sink.R3.Rejected[AlgRejectDryRun] != 1 {
			t.Fatalf("unexpected R3 dry run telemetry: %+v", sink.R3)
		}
	})

	// Disabled switch must not attach reg.Alg.
	t.Run("disabled", func(t *testing.T) {
		reg, sink := findFirstAlgRegion(t, `return function(n) local x,y=0,1; for i=1,n do x,y=y,x+y end; return x,y end`, 0)
		if reg == nil || reg.Alg != nil {
			t.Fatalf("disabled must not attach AlgPlan: reg=%v", reg)
		}
		if sink.R3.Identified != 0 {
			t.Fatalf("disabled must not identify R3: %+v", sink.R3)
		}
	})

	// Rejections / counterexamples.
	neg := []struct{ name, src string }{
		{"third_liveout_var", `return function(n) local x,y,t=0,1,0; for i=1,n do t=x+y; x=y; y=t end; return x,y,t end`},
		{"nonlinear_xy", `return function(n) local x,y=1,2; for i=1,n do x,y=y,x*y+1 end; return x,y end`},
		{"idx_dependent", `return function(n) local x,y=0,1; for i=1,n do x,y=y,x+y+i end; return x,y end`},
		{"div_floor", `return function(n) local x,y=1,2; for i=1,n do x,y=y,(x+y)//2 end; return x,y end`},
		{"array_side_effect", `return function(a,n) local x,y=0,1; for i=1,n do a[i]=x; x,y=y,x+y end; return x,y end`},
	}
	for _, tc := range neg {
		t.Run("reject_"+tc.name, func(t *testing.T) {
			reg, sink := findFirstAlgRegion(t, tc.src, AlgEnabled|AlgR3LinRec2)
			if reg != nil && reg.Alg != nil {
				t.Fatalf("expected rejection for %s, got plan %+v", tc.name, reg.Alg)
			}
			if sink.R3.Identified != 0 {
				t.Fatalf("must not identify R3 for %s: %+v", tc.name, sink.R3)
			}
		})
	}
}

func TestAlgR3KillBeforeUseTempElimination(t *testing.T) {
	mk := func(liveOut bool) *LoopRegion {
		return &LoopRegion{
			Kind:         LoopForInt,
			HasConstStep: true,
			ConstStep:    -1,
			Vars: []LoopVar{
				{Slot: 0, Type: TInt, IsForIdx: true},
				{Slot: 1, Type: TInt, Written: true},
				{Slot: 2, Type: TInt, Written: true, LiveOut: true},
				{Slot: 3, Type: TInt, Written: true, ZeroInit: true, LiveOut: liveOut},
			},
			Blocks: []*Block{{
				Term: Term{Kind: TermBackedge},
				Insts: []Inst{
					{ID: 1, Op: OpGetVar, AuxIdx: 1, Type: TInt},
					{ID: 2, Op: OpGetVar, AuxIdx: 2, Type: TInt},
					{ID: 3, Op: OpAddI, Args: [3]ValID{1, 2, NoVal}, Type: TInt},
					{ID: 4, Op: OpSetVar, Args: [3]ValID{3, NoVal, NoVal}, AuxIdx: 3},
					{ID: 5, Op: OpSetVar, Args: [3]ValID{2, NoVal, NoVal}, AuxIdx: 1},
					{ID: 6, Op: OpGetVar, AuxIdx: 3, Type: TInt},
					{ID: 7, Op: OpSetVar, Args: [3]ValID{6, NoVal, NoVal}, AuxIdx: 2},
				},
			}},
		}
	}
	regOK := mk(false)
	var sinkOK AlgReport
	AnalyzeAlgPlan(regOK, AlgEnabled|AlgR3LinRec2, &sinkOK)
	if regOK.Alg == nil || regOK.Alg.Kind != AlgR3LinRec2Recur || sinkOK.R3.Identified != 1 {
		t.Fatalf("expected kill-before-use temp accepted, got alg=%+v R3=%+v", regOK.Alg, sinkOK.R3)
	}
	// Off / dry must emit no plan.
	regOff := mk(false)
	AnalyzeAlgPlan(regOff, 0, nil)
	if regOff.Alg != nil {
		t.Fatalf("expected nil Alg under off, got %+v", regOff.Alg)
	}
	regDry := mk(false)
	var sinkDry AlgReport
	AnalyzeAlgPlan(regDry, AlgEnabled|AlgR3LinRec2|AlgDryRun, &sinkDry)
	if regDry.Alg != nil || sinkDry.R3.Rejected[AlgRejectDryRun] != 1 {
		t.Fatalf("expected dry rejection, got alg=%+v R3=%+v", regDry.Alg, sinkDry.R3)
	}
	// Live-out temp must be rejected.
	regLO := mk(true)
	var sinkLO AlgReport
	AnalyzeAlgPlan(regLO, AlgEnabled|AlgR3LinRec2, &sinkLO)
	if regLO.Alg != nil || sinkLO.R3.Identified != 0 {
		t.Fatalf("expected live-out temp rejected, got alg=%+v R3=%+v", regLO.Alg, sinkLO.R3)
	}
	// Read-before-write temp must be rejected.
	regRBW := mk(false)
	regRBW.Blocks[0].Insts = append([]Inst{{ID: 99, Op: OpGetVar, AuxIdx: 3, Type: TInt}}, regRBW.Blocks[0].Insts...)
	var sinkRBW AlgReport
	AnalyzeAlgPlan(regRBW, AlgEnabled|AlgR3LinRec2, &sinkRBW)
	if regRBW.Alg != nil || sinkRBW.R3.Identified != 0 {
		t.Fatalf("expected read-before-write temp rejected, got alg=%+v R3=%+v", regRBW.Alg, sinkRBW.R3)
	}
}
