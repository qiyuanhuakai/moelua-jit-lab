package ir

import (
	"math"
	"testing"
)

func makeBoundedWhileIR(lo, hi int64, cond CmpCond) *LoopRegion {
	reg := &LoopRegion{
		Kind:              LoopForInt,
		HasInnerWhile:     true,
		InnerWhileHeadBlk: 1,
		Vars: []LoopVar{
			{Slot: 1, Type: TInt},
		},
		Preheader: []Inst{
			{ID: 0, Op: OpConstInt, Type: TInt, ImmI: lo},
			{ID: 1, Op: OpConstInt, Type: TInt, ImmI: hi},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					{ID: 2, Op: OpSetVar, Type: TUnknown, Args: [3]ValID{0, NoVal, NoVal}, NumArgs: 1, AuxIdx: 0},
				},
				Term: Term{Kind: TermJump, Succ: [2]int{1, -1}},
			},
			{
				ID: 1,
				Insts: []Inst{
					{ID: 3, Op: OpGetVar, Type: TInt, AuxIdx: 0},
					{ID: 4, Op: OpCmpI, Type: TBool, Args: [3]ValID{3, 1, NoVal}, NumArgs: 2, AuxCond: cond},
				},
				Term: Term{Kind: TermCondBr, CondVal: 4, Succ: [2]int{3, 2}},
			},
			{
				ID: 2,
				Insts: []Inst{
					{ID: 5, Op: OpGetVar, Type: TInt, AuxIdx: 0},
					{ID: 6, Op: OpAddIImm, Type: TInt, Args: [3]ValID{5, NoVal, NoVal}, NumArgs: 1, ImmI: 1},
					{ID: 7, Op: OpSetVar, Type: TUnknown, Args: [3]ValID{6, NoVal, NoVal}, NumArgs: 1, AuxIdx: 0},
				},
				Term: Term{Kind: TermJump, Succ: [2]int{1, -1}},
			},
			{
				ID:   3,
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 8,
	}
	return reg
}

func TestDetectBoundedInnerWhileOverflowGuards(t *testing.T) {
	cases := []struct {
		name string
		lo   int64
		hi   int64
		cond CmpCond
		want int64
	}{
		{"gt_maxint_infinite_wrap", math.MaxInt64 - 2, math.MaxInt64, CmpGT, 0},
		{"gt_min_to_max_wrap", math.MinInt64, math.MaxInt64, CmpGT, 0},
		{"ge_min_to_max_overflow", math.MinInt64, math.MaxInt64, CmpGE, 0},
		{"ge_near_max_safe", math.MaxInt64 - 2, math.MaxInt64, CmpGE, 3},
		{"ge_zero_to_50", 0, 50, CmpGE, 51},
		{"gt_zero_to_253_in_range", 0, 253, CmpGT, 255},
		{"gt_zero_to_254_exceeds_255", 0, 254, CmpGT, 0},
		{"ge_zero_to_255_exceeds_255", 0, 255, CmpGE, 0},
		{"ge_reversed_empty_or_gt", 10, 5, CmpGE, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := makeBoundedWhileIR(tc.lo, tc.hi, tc.cond)
			detectBoundedInnerWhile(reg)
			if reg.InnerWhileConstIters != tc.want {
				t.Fatalf("lo=%d hi=%d cond=%v: got InnerWhileConstIters=%d, want %d",
					tc.lo, tc.hi, tc.cond, reg.InnerWhileConstIters, tc.want)
			}
		})
	}
}
