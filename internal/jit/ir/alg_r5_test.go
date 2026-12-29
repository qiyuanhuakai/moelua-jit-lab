package ir

import (
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
)

func findFirstR5Region(t *testing.T, src string, flags AlgFlags) (*LoopRegion, *AlgReport) {
	t.Helper()
	root, err := compiler.Compile("@alg_r5_test", src)
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	sink := &AlgReport{Flags: flags}
	var found *LoopRegion
	var walk func(p *bytecode.Proto)
	walk = func(p *bytecode.Proto) {
		regs := OptimizeProto(p, &Feedback{
			EnableSIMD: true,
			AlgFlags:   flags,
			AlgSink:    sink,
			ArrKinds:   map[uint8]uint8{0: ArrKindInt},
		}, 6, 12, 32)
		for _, r := range regs {
			if found == nil && r.HasInnerFor {
				found = r
			}
		}
		for _, sub := range p.Protos {
			walk(sub)
		}
	}
	walk(root)
	return found, sink
}

func TestAlgR5ParseFlags(t *testing.T) {
	if f := ParseAlgFlags("r5", false); f != AlgEnabled|AlgR5ArrRed {
		t.Fatalf("ParseAlgFlags(r5) = %v, want AlgEnabled|AlgR5ArrRed", f)
	}
	if f := ParseAlgFlags("arrred", false); f != AlgEnabled|AlgR5ArrRed {
		t.Fatalf("ParseAlgFlags(arrred) = %v, want AlgEnabled|AlgR5ArrRed", f)
	}
	if f := ParseAlgFlags("r5,dry", false); f != AlgEnabled|AlgR5ArrRed|AlgDryRun {
		t.Fatalf("ParseAlgFlags(r5,dry) = %v", f)
	}
	if f := ParseAlgFlags("default", false); f&AlgR5ArrRed == 0 {
		t.Fatalf("ParseAlgFlags(default) missing AlgR5ArrRed: %v", f)
	}
}

func TestAlgR5RecognitionAndRejections(t *testing.T) {
	positives := []struct {
		name      string
		src       string
		wantScale bool
		wantImm   int64
	}{
		{"basic_n", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j] end end; return s end`, true, 1},
		{"commuted", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=a[j]+s end end; return s end`, true, 1},
		{"sub", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s-a[j] end end; return s end`, true, -1},
		{"scale_const", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+3*a[j] end end; return s end`, true, 3},
		{"scale_commuted_neg", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s-a[j]*5 end end; return s end`, true, -5},
		{"scale_shift", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+(a[j]<<2) end end; return s end`, true, 4},
		{"temp_local", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do local v=a[j]; s=s+v end end; return s end`, true, 1},
		{"subrange", `return function(a, m, lo, hi) local s=0; for i=1,m do for j=lo,hi do s=s+a[j] end end; return s end`, true, 1},
	}
	for _, tc := range positives {
		t.Run(tc.name, func(t *testing.T) {
			reg, sink := findFirstR5Region(t, tc.src, AlgEnabled|AlgR5ArrRed)
			if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR5DenseIntArrRed {
				if reg != nil {
					t.Logf("Preheader: %+v", reg.Preheader)
					for bi, blk := range reg.Blocks {
						t.Logf("B%d term=%+v", bi, blk.Term)
						for _, in := range blk.Insts {
							if !in.Dead {
								t.Logf("  v%d op=%d type=%d aux=%d imm=%d bce=%v args=%v", in.ID, in.Op, in.Type, in.AuxIdx, in.ImmI, in.BCE, in.Args)
							}
						}
					}
				}
				t.Fatalf("expected R5 plan for %s, got reg=%v alg=%v rej=%v", tc.name, reg != nil, func() any {
					if reg == nil {
						return nil
					}
					return reg.Alg
				}(), sink.R5.Rejected)
			}
			if reg.Alg.R5ScaleConst != tc.wantScale || (tc.wantScale && reg.Alg.R5ScaleImm != tc.wantImm) {
				t.Fatalf("scale mismatch: got (%v,%d), want (%v,%d)", reg.Alg.R5ScaleConst, reg.Alg.R5ScaleImm, tc.wantScale, tc.wantImm)
			}
			if sink.R5.Identified != 1 {
				t.Fatalf("expected R5.Identified=1, got %+v", sink.R5)
			}
		})
	}

	t.Run("dynamic_scale", func(t *testing.T) {
		reg, _ := findFirstR5Region(t, `return function(a, m, n, k) local s=0; for i=1,m do for j=1,n do s=s+k*a[j] end end; return s end`, AlgEnabled|AlgR5ArrRed)
		if reg == nil || reg.Alg == nil || reg.Alg.Kind != AlgR5DenseIntArrRed {
			t.Fatalf("expected R5 plan for dynamic scale")
		}
		if reg.Alg.R5ScaleConst || reg.Alg.R5ScaleVal == NoVal {
			t.Fatalf("expected dynamic R5ScaleVal, got %+v", reg.Alg)
		}
	})

	t.Run("dry_run", func(t *testing.T) {
		reg, sink := findFirstR5Region(t, `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j] end end; return s end`, AlgEnabled|AlgR5ArrRed|AlgDryRun)
		if reg == nil || reg.Alg != nil {
			t.Fatalf("dry run must not attach AlgPlan")
		}
		if sink.R5.Identified != 1 || sink.R5.Rejected[AlgRejectDryRun] != 1 {
			t.Fatalf("unexpected dry-run stats: %+v", sink.R5)
		}
	})

	rejects := []struct {
		name string
		src  string
	}{
		{"reject_write_inside_inner", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do a[j]=j; s=s+a[j] end end; return s end`},
		{"reject_write_alias_array", `return function(a, b, m, n) local s=0; for i=1,m do for j=1,n do b[j]=1; s=s+a[j] end end; return s end`},
		{"reject_reset_in_outer", `return function(a, m, n) local s=0; for i=1,m do s=0; for j=1,n do s=s+a[j] end end; return s end`},
		{"reject_outer_dependent_lo", `return function(a, m, n) local s=0; for i=1,m do for j=i,n do s=s+a[j] end end; return s end`},
		{"reject_outer_suffix", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j] end s=s+1 end; return s end`},
		{"reject_nonzero_bias", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j]+1 end end; return s end`},
		{"reject_two_arrays", `return function(a, b, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j]+b[j] end end; return s end`},
		{"reject_index_dependent", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j]*j end end; return s end`},
		{"reject_outer_idx_dependent", `return function(a, m, n) local s=0; for i=1,m do for j=1,n do s=s+a[j]*i end end; return s end`},
		{"reject_call_in_inner", `return function(a, m, n, g) local s=0; for i=1,m do for j=1,n do s=s+g(a[j]) end end; return s end`},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			reg, _ := findFirstR5Region(t, tc.src, AlgEnabled|AlgR5ArrRed)
			if reg != nil && reg.Alg != nil {
				t.Fatalf("expected R5 rejection for %s, got %+v", tc.name, reg.Alg)
			}
		})
	}
}
