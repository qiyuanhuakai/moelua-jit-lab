package ir

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func findFirstAlgRegion(t *testing.T, src string, flags AlgFlags) (*LoopRegion, *AlgReport) {
	t.Helper()
	p, err := compiler.Compile("@alg", src)
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	sink := &AlgReport{Flags: flags}
	fb := &Feedback{EnableSIMD: true, AlgFlags: flags, AlgSink: sink}
	// Find inner function proto if any, else root.
	target := p
	if len(p.Protos) > 0 {
		target = p.Protos[0]
	}
	regs := OptimizeProto(target, fb, 6, 12, 32)
	for _, r := range regs {
		return r, sink
	}
	return nil, sink
}

func TestAlgR1RecognitionAndRejections(t *testing.T) {
	pos := []struct{ name, src string }{
		{"basic_i", `return function(n) local s=0; for i=1,n do s=s+i end; return s end`},
		{"commuted_i", `return function(n) local s=0; for i=1,n do s=i+s end; return s end`},
		{"affine_3i_7", `return function(n) local s=0; for i=1,n do s=s+(3*i+7) end; return s end`},
		{"sub_form", `return function(n,a,b) local s=10; for i=1,n do s=s-(a*i-b) end; return s end`},
		{"temp_form", `return function(n,a,c) local s=0; for i=1,n do local t=(i+c)*a; s=s+t end; return s end`},
		{"shift_form", `return function(n,b) local s=0; for i=1,n do s=s+(i<<2)+b end; return s end`},
		{"inv_only", `return function(n,b) local s=0; for i=1,n do s=s+b end; return s end`},
		{"neg_step", `return function(n) local s=0; for i=n,1,-1 do s=s+i*5+3 end; return s end`},
		{"dyn_step", `return function(a,b,d,k,m) local s=0; for i=a,b,d do s=s+k*i+m end; return s end`},
	}
	for _, tc := range pos {
		t.Run(tc.name, func(t *testing.T) {
			reg, sink := findFirstAlgRegion(t, tc.src, AlgEnabled|AlgR1ArithRed)
			if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR1IntArithRed {
				t.Fatalf("expected R1 plan for %s, got reg=%v decisions=%+v", tc.name, reg, sink.Decisions)
			}
			if sink.R1.Identified != 1 {
				t.Fatalf("expected Identified=1, got %d", sink.R1.Identified)
			}
		})
	}

	// DryRun must identify R1 but NOT attach reg.Alg.
	t.Run("dry_run", func(t *testing.T) {
		reg, sink := findFirstAlgRegion(t, `return function(n) local s=0; for i=1,n do s=s+3*i+7 end; return s end`, AlgDefault|AlgDryRun)
		if reg == nil || reg.Alg != nil {
			t.Fatalf("dry run must not attach AlgPlan: reg=%v", reg)
		}
		if sink.R1.Identified != 1 || sink.R1.Rejected[AlgRejectDryRun] != 1 {
			t.Fatalf("unexpected dry run telemetry: %+v", sink.R1)
		}
	})

	// Disabled switch must not attach reg.Alg.
	t.Run("disabled", func(t *testing.T) {
		reg, sink := findFirstAlgRegion(t, `return function(n) local s=0; for i=1,n do s=s+i end; return s end`, 0)
		if reg == nil || reg.Alg != nil {
			t.Fatalf("disabled must not attach AlgPlan: reg=%v", reg)
		}
		if sink.R1.Identified != 0 {
			t.Fatalf("disabled must not identify R1: %+v", sink.R1)
		}
	})

	// Rejections / counterexamples.
	neg := []struct{ name, src string }{
		{"nonlinear_ii", `return function(n) local s=0; for i=1,n do s=s+i*i end; return s end`},
		{"div_floor", `return function(n) local s=0; for i=1,n do s=s+(i//2) end; return s end`},
		{"live_out_temp", `return function(n) local s,t=0,0; for i=1,n do t=i; s=s+t end; return s,t end`},
		{"array_side_effect", `return function(a,n) local s=0; for i=1,n do a[i]=i; s=s+i end; return s end`},
	}
	for _, tc := range neg {
		t.Run("reject_"+tc.name, func(t *testing.T) {
			reg, sink := findFirstAlgRegion(t, tc.src, AlgEnabled|AlgR1ArithRed)
			if reg != nil && reg.Alg != nil {
				t.Fatalf("expected rejection for %s, got plan %+v", tc.name, reg.Alg)
			}
			if sink.R1.Identified != 0 {
				t.Fatalf("must not identify R1 for %s: %+v", tc.name, sink.R1)
			}
		})
	}
}

func TestAlgR2RecognitionAndRejections(t *testing.T) {
	pos := []struct {
		name    string
		src     string
		hasMask bool
	}{
		{"unmasked", `return function(n) local x=7; for i=1,n do x=x*17+23 end; return x end`, false},
		{"commuted_neg", `return function(n) local x=7; for i=1,n do x=-13+x*(-5) end; return x end`, false},
		{"const_mask_255", `return function(n) local x=7; for i=1,n do x=(x*31+19)&0xFF end; return x end`, true},
		{"full_width_mask", `return function(n) local x=7; for i=1,n do x=(x*31+19)&(-1) end; return x end`, false},
		{"dyn_mask", `return function(n,m) local x=7; for i=1,n do x=(x*31+19)&m end; return x end`, true},
		{"masked_intermediate", `return function(n) local x=7; for i=1,n do x=(((x*31)&0xFFFF)+19)&0xFFFF end; return x end`, true},
		{"masked_add_counter", `return function(n) local x=7; for i=1,n do x=(x+17)&0xFF end; return x end`, true},
		{"dyn_coeff", `return function(n,a,c) local x=7; for i=1,n do x=a*x+c end; return x end`, false},
		{"dyn_step", `return function(lo,hi,st) local x=7; for i=lo,hi,st do x=x*11+3 end; return x end`, false},
	}
	for _, tc := range pos {
		t.Run(tc.name, func(t *testing.T) {
			reg, sink := findFirstAlgRegion(t, tc.src, AlgEnabled|AlgR2Affine)
			if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR2AffineRecur {
				t.Fatalf("expected R2 plan for %s, got reg=%v decisions=%+v", tc.name, reg, sink.Decisions)
			}
			if reg.Alg.R2HasMask != tc.hasMask {
				t.Fatalf("%s: R2HasMask=%v want %v", tc.name, reg.Alg.R2HasMask, tc.hasMask)
			}
			if sink.R2.Identified != 1 {
				t.Fatalf("expected Identified=1, got %d", sink.R2.Identified)
			}
		})
	}

	t.Run("dry_run", func(t *testing.T) {
		reg, sink := findFirstAlgRegion(t, `return function(n) local x=7; for i=1,n do x=(x*17+23)&0xFF end; return x end`, AlgDefault|AlgDryRun)
		if reg == nil || reg.Alg != nil {
			t.Fatalf("dry run must not attach AlgPlan")
		}
		if sink.R2.Identified != 1 || sink.R2.Rejected[AlgRejectDryRun] != 1 {
			t.Fatalf("unexpected R2 dry run telemetry: %+v", sink.R2)
		}
	})

	neg := []struct{ name, src string }{
		{"mask_0x55", `return function(n) local x=7; for i=1,n do x=(x*31+19)&0x55 end; return x end`},
		{"mask_0xFF00", `return function(n) local x=7; for i=1,n do x=(x*31+19)&0xFF00 end; return x end`},
		{"mask_0", `return function(n) local x=7; for i=1,n do x=(x*31+19)&0 end; return x end`},
		{"mask_neg2", `return function(n) local x=7; for i=1,n do x=(x*31+19)&(-2) end; return x end`},
		{"idx_dependent", `return function(n) local x=7; for i=1,n do x=x*3+i end; return x end`},
		{"nonlinear_xx", `return function(n) local x=7; for i=1,n do x=x*x+1 end; return x end`},
	}
	for _, tc := range neg {
		t.Run("reject_"+tc.name, func(t *testing.T) {
			reg, sink := findFirstAlgRegion(t, tc.src, AlgEnabled|AlgR2Affine)
			if reg != nil && reg.Alg != nil {
				t.Fatalf("expected rejection for %s, got %+v", tc.name, reg.Alg)
			}
			if sink.R2.Identified != 0 {
				t.Fatalf("must not identify R2 for %s: %+v", tc.name, sink.R2)
			}
		})
	}
}
