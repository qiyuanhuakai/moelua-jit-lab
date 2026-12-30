package ir

import (
	"math"
	"testing"
)

func newTestForRegion(vars []LoopVar, pre []Inst, blocks []*Block) *LoopRegion {
	var maxID ValID = 0
	for _, in := range pre {
		if in.ID >= maxID {
			maxID = in.ID + 1
		}
	}
	for _, blk := range blocks {
		for _, in := range blk.Insts {
			if in.ID >= maxID {
				maxID = in.ID + 1
			}
		}
	}
	return &LoopRegion{
		Kind:    LoopForInt,
		Vars:    vars,
		Preheader: pre,
		Blocks:  blocks,
		NextVal: maxID,
		Affine:  make(map[ValID]AffineIdx),
	}
}

func TestRelOptProvesTransitiveBoundsAndBranchElim(t *testing.T) {
	// Loop: if i > 1 then load a[i-1] end, where OpGuardRange proves 1 <= i <= len(a).
	// Also div by ((i & 7) + 1) proven non-zero, and provable cmp `i >= 1` folded.
	pre := []Inst{
		{ID: 0, Op: OpLoopIdx, Type: TInt, UpvalIdx: -1},
		{ID: 1, Op: OpGuardTableArr, Type: TArrInt, UpvalIdx: -1},
		{ID: 2, Op: OpGuardRange, Type: TUnknown, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, ImmI: 0, ImmI2: 0, UpvalIdx: -1},
		{ID: 3, Op: OpConstInt, Type: TInt, ImmI: 1, UpvalIdx: -1},
		{ID: 4, Op: OpConstInt, Type: TInt, ImmI: 7, UpvalIdx: -1},
	}
	vars := []LoopVar{{Slot: 0, Type: TInt, InitVal: 0, IsForIdx: true}}
	b0 := &Block{
		ID: 0,
		Insts: []Inst{
			{ID: 10, Op: OpGetVar, Type: TInt, AuxIdx: 0, UpvalIdx: -1},
			{ID: 11, Op: OpCmpI, Type: TBool, Args: [3]ValID{10, 3, NoVal}, NumArgs: 2, AuxCond: CmpGE, UpvalIdx: -1}, // always true!
			{ID: 12, Op: OpAndI, Type: TInt, Args: [3]ValID{10, 4, NoVal}, NumArgs: 2, UpvalIdx: -1},
			{ID: 13, Op: OpAddIImm, Type: TInt, Args: [3]ValID{12, NoVal, NoVal}, NumArgs: 1, ImmI: 1, UpvalIdx: -1}, // [1, 8]
			{ID: 14, Op: OpIDivI, Type: TInt, Args: [3]ValID{10, 13, NoVal}, NumArgs: 2, UpvalIdx: -1},               // non-zero!
			{ID: 15, Op: OpCmpI, Type: TBool, Args: [3]ValID{10, 3, NoVal}, NumArgs: 2, AuxCond: CmpGT, UpvalIdx: -1},
		},
		Term: Term{Kind: TermCondBr, CondVal: 15, Succ: [2]int{1, 2}},
	}
	b1 := &Block{
		ID: 1,
		Insts: []Inst{
			{ID: 16, Op: OpAddIImm, Type: TInt, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, ImmI: -1, UpvalIdx: -1}, // [1, len-1]
			{ID: 17, Op: OpLoadArrInt, Type: TInt, Args: [3]ValID{1, 16, NoVal}, NumArgs: 2, UpvalIdx: -1},
		},
		Term: Term{Kind: TermJump, Succ: [2]int{2, -1}},
	}
	b2 := &Block{ID: 2, Term: Term{Kind: TermBackedge}}

	reg := newTestForRegion(vars, pre, []*Block{b0, b1, b2})
	stats := runRelOpt(reg)
	if stats.ArrBoundsEliminated != 1 || !b1.Insts[1].BCE {
		t.Fatalf("expected a[i-1] proven in-bounds under i>1, got stats=%+v bce=%v", stats, b1.Insts[1].BCE)
	}
	if stats.DivZeroEliminated != 1 || !b0.Insts[4].BCE {
		t.Fatalf("expected div by ((i&7)+1) proven non-zero, got stats=%+v bce=%v", stats, b0.Insts[4].BCE)
	}
	if stats.CmpsFolded != 1 || !b0.Insts[1].Dead {
		t.Fatalf("expected i>=1 folded, got stats=%+v dead=%v", stats, b0.Insts[1].Dead)
	}
}

func TestRelOptDoesNotEliminateOffByOneOrWraparound(t *testing.T) {
	// 1. i >= 1 and i <= len does NOT prove a[i-1] in-bounds (off-by-one when i==1!).
	pre := []Inst{
		{ID: 0, Op: OpLoopIdx, Type: TInt, UpvalIdx: -1},
		{ID: 1, Op: OpGuardTableArr, Type: TArrInt, UpvalIdx: -1},
		{ID: 2, Op: OpGuardRange, Type: TUnknown, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, ImmI: 0, ImmI2: 0, UpvalIdx: -1},
	}
	vars := []LoopVar{{Slot: 0, Type: TInt, InitVal: 0, IsForIdx: true}}
	b0 := &Block{
		ID: 0,
		Insts: []Inst{
			{ID: 10, Op: OpGetVar, Type: TInt, AuxIdx: 0, UpvalIdx: -1},
			{ID: 11, Op: OpAddIImm, Type: TInt, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, ImmI: -1, UpvalIdx: -1},
			{ID: 12, Op: OpLoadArrInt, Type: TInt, Args: [3]ValID{1, 11, NoVal}, NumArgs: 2, UpvalIdx: -1},
			{ID: 13, Op: OpAddIImm, Type: TInt, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, ImmI: 1, UpvalIdx: -1},
			{ID: 14, Op: OpLoadArrInt, Type: TInt, Args: [3]ValID{1, 13, NoVal}, NumArgs: 2, UpvalIdx: -1},
		},
		Term: Term{Kind: TermBackedge},
	}
	reg := newTestForRegion(vars, pre, []*Block{b0})
	stats := runRelOpt(reg)
	if stats.ArrBoundsEliminated != 0 || b0.Insts[2].BCE || b0.Insts[4].BCE {
		t.Fatalf("off-by-one accesses must NOT be marked BCE, got stats=%+v", stats)
	}

	// 2. Unbounded x+1 must NOT prove x+1 != 0 (can wrap from math.MaxInt64 or -1).
	pre2 := []Inst{
		{ID: 0, Op: OpUnboxInt, Type: TInt, UpvalIdx: -1},
	}
	vars2 := []LoopVar{{Slot: 0, Type: TInt, InitVal: 0}}
	b2 := &Block{
		ID: 0,
		Insts: []Inst{
			{ID: 10, Op: OpGetVar, Type: TInt, AuxIdx: 0, UpvalIdx: -1},
			{ID: 11, Op: OpAddIImm, Type: TInt, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, ImmI: 1, UpvalIdx: -1},
			{ID: 12, Op: OpIDivI, Type: TInt, Args: [3]ValID{10, 11, NoVal}, NumArgs: 2, UpvalIdx: -1},
		},
		Term: Term{Kind: TermBackedge},
	}
	reg2 := newTestForRegion(vars2, pre2, []*Block{b2})
	stats2 := runRelOpt(reg2)
	if stats2.DivZeroEliminated != 0 || b2.Insts[2].BCE {
		t.Fatalf("unbounded divisor must NOT be marked BCE, got stats=%+v", stats2)
	}
}

func TestSuperoptExactIdentitiesAndIEEE754Preservation(t *testing.T) {
	pre := []Inst{
		{ID: 0, Op: OpUnboxInt, Type: TInt, UpvalIdx: -1},
		{ID: 1, Op: OpUnboxFloat, Type: TFloat, UpvalIdx: -1},
		{ID: 2, Op: OpConstInt, Type: TInt, ImmI: 0, UpvalIdx: -1},
		{ID: 3, Op: OpConstInt, Type: TInt, ImmI: 2, UpvalIdx: -1},
		{ID: 4, Op: OpConstInt, Type: TInt, ImmI: 0xFF, UpvalIdx: -1},
		{ID: 5, Op: OpConstInt, Type: TInt, ImmI: 0x0F, UpvalIdx: -1},
		{ID: 6, Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(0.0), UpvalIdx: -1},
		{ID: 7, Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(2.0), UpvalIdx: -1},
		{ID: 8, Op: OpConstInt, Type: TInt, ImmI: 1, UpvalIdx: -1},
	}
	vars := []LoopVar{
		{Slot: 0, Type: TInt, InitVal: 0, LiveOut: true},
		{Slot: 1, Type: TFloat, InitVal: 1, LiveOut: true},
	}
	b0 := &Block{
		ID: 0,
		Insts: []Inst{
			{ID: 10, Op: OpGetVar, Type: TInt, AuxIdx: 0, UpvalIdx: -1},
			{ID: 11, Op: OpGetVar, Type: TFloat, AuxIdx: 1, UpvalIdx: -1},
			// Int: (x + 3) + 5 -> AddIImm(x, 8)
			{ID: 12, Op: OpAddIImm, Type: TInt, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, ImmI: 3, UpvalIdx: -1},
			{ID: 13, Op: OpAddIImm, Type: TInt, Args: [3]ValID{12, NoVal, NoVal}, NumArgs: 1, ImmI: 5, UpvalIdx: -1},
			// Int: x * 2 -> x + x
			{ID: 14, Op: OpMulI, Type: TInt, Args: [3]ValID{13, 3, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Int: (x & 0xFF) & 0x0F -> x & 0x0F
			{ID: 15, Op: OpAndI, Type: TInt, Args: [3]ValID{14, 4, NoVal}, NumArgs: 2, UpvalIdx: -1},
			{ID: 16, Op: OpAndI, Type: TInt, Args: [3]ValID{15, 5, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Int: (x - x) -> 0
			{ID: 17, Op: OpSubI, Type: TInt, Args: [3]ValID{10, 10, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Int: x * 0 -> 0
			{ID: 18, Op: OpMulI, Type: TInt, Args: [3]ValID{16, 2, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Int: x * 1 -> x
			{ID: 19, Op: OpMulI, Type: TInt, Args: [3]ValID{16, 8, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Float: MUST NOT fold x + 0.0, x * 0.0, or x - x!
			{ID: 20, Op: OpAddF, Type: TFloat, Args: [3]ValID{11, 6, NoVal}, NumArgs: 2, UpvalIdx: -1},
			{ID: 21, Op: OpMulF, Type: TFloat, Args: [3]ValID{11, 6, NoVal}, NumArgs: 2, UpvalIdx: -1},
			{ID: 22, Op: OpSubF, Type: TFloat, Args: [3]ValID{11, 11, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Float: x / 2.0 -> x * 0.5 (bit-exact IEEE-754)
			{ID: 23, Op: OpDivF, Type: TFloat, Args: [3]ValID{11, 7, NoVal}, NumArgs: 2, UpvalIdx: -1},
			// Float: -(-x) -> x (bit-exact)
			{ID: 24, Op: OpNegF, Type: TFloat, Args: [3]ValID{11, NoVal, NoVal}, NumArgs: 1, UpvalIdx: -1},
			{ID: 25, Op: OpNegF, Type: TFloat, Args: [3]ValID{24, NoVal, NoVal}, NumArgs: 1, UpvalIdx: -1},
			{ID: 26, Op: OpSetVar, Type: TInt, AuxIdx: 0, Args: [3]ValID{19, NoVal, NoVal}, NumArgs: 1, UpvalIdx: -1},
			{ID: 27, Op: OpSetVar, Type: TFloat, AuxIdx: 1, Args: [3]ValID{23, NoVal, NoVal}, NumArgs: 1, UpvalIdx: -1},
		},
		Term: Term{Kind: TermBackedge},
	}

	reg := newTestForRegion(vars, pre, []*Block{b0})
	stats := runSuperopt(reg)
	if stats.IdentitiesApplied < 4 || stats.StrengthReduced < 2 || stats.MasksMerged != 1 {
		t.Fatalf("unexpected superopt stats: %+v", stats)
	}
	if b0.Insts[3].Op != OpAddIImm || b0.Insts[3].ImmI != 8 {
		t.Fatalf("expected (x+3)+5 -> AddIImm(x,8), got %+v", b0.Insts[3])
	}
	if b0.Insts[4].Op != OpAddI || b0.Insts[4].Args[0] != b0.Insts[4].Args[1] {
		t.Fatalf("expected x*2 -> x+x, got %+v", b0.Insts[4])
	}
	if b0.Insts[10].Dead || b0.Insts[11].Dead || b0.Insts[12].Dead {
		t.Fatalf("IEEE-754 x+0.0 / x*0.0 / x-x must NEVER be eliminated")
	}
	if b0.Insts[13].Op != OpMulF {
		t.Fatalf("expected x/2.0 -> x*0.5, got %+v", b0.Insts[13])
	}
	if !b0.Insts[15].Dead {
		t.Fatalf("expected -(-x) -> x")
	}
}

func TestMatchPeriodicAddFArrAfterSuperoptStride2(t *testing.T) {
	// Case 1: OpMulI(idx-1, 2) strength-reduced by runSuperopt to OpAddI(x, x)
	buildStride2 := func(useAdd bool) *LoopRegion {
		pre := []Inst{
			{ID: 0, Op: OpLoopIdx, Type: TInt, UpvalIdx: -1},
			{ID: 1, Op: OpUnboxFloat, Type: TFloat, UpvalIdx: -1},
			{ID: 2, Op: OpGuardTableArr, Type: TArrFloat, UpvalIdx: -1},
			{ID: 3, Op: OpGuardMaskBound, Type: TUnknown, Args: [3]ValID{2, NoVal, NoVal}, NumArgs: 1, ImmI: 2047, UpvalIdx: -1},
			{ID: 4, Op: OpConstInt, Type: TInt, ImmI: 2, UpvalIdx: -1},
			{ID: 5, Op: OpConstInt, Type: TInt, ImmI: 2047, UpvalIdx: -1},
		}
		vars := []LoopVar{
			{Slot: 0, Type: TInt, InitVal: 0, IsForIdx: true},
			{Slot: 1, Type: TFloat, InitVal: 1, Written: true, LiveOut: true},
		}
		mulOrAdd := Inst{ID: 12, Op: OpMulI, Type: TInt, Args: [3]ValID{11, 4, NoVal}, NumArgs: 2, UpvalIdx: -1}
		if useAdd {
			mulOrAdd = Inst{ID: 12, Op: OpAddI, Type: TInt, Args: [3]ValID{11, 11, NoVal}, NumArgs: 2, UpvalIdx: -1}
		}
		b0 := &Block{
			ID: 0,
			Insts: []Inst{
				{ID: 10, Op: OpGetVar, Type: TInt, AuxIdx: 0, UpvalIdx: -1},
				{ID: 11, Op: OpAddIImm, Type: TInt, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, ImmI: -1, UpvalIdx: -1},
				mulOrAdd,
				{ID: 13, Op: OpAndI, Type: TInt, Args: [3]ValID{12, 5, NoVal}, NumArgs: 2, UpvalIdx: -1},
				{ID: 14, Op: OpAddIImm, Type: TInt, Args: [3]ValID{13, NoVal, NoVal}, NumArgs: 1, ImmI: 1, UpvalIdx: -1},
				{ID: 15, Op: OpLoadArrFloat, Type: TFloat, Args: [3]ValID{2, 14, NoVal}, NumArgs: 2, BCE: true, UpvalIdx: -1},
				{ID: 16, Op: OpGetVar, Type: TFloat, AuxIdx: 1, UpvalIdx: -1},
				{ID: 17, Op: OpAddF, Type: TFloat, Args: [3]ValID{16, 15, NoVal}, NumArgs: 2, UpvalIdx: -1},
				{ID: 18, Op: OpSetVar, Type: TFloat, AuxIdx: 1, Args: [3]ValID{17, NoVal, NoVal}, NumArgs: 1, UpvalIdx: -1},
			},
			Term: Term{Kind: TermBackedge},
		}
		reg := newTestForRegion(vars, pre, []*Block{b0})
		reg.HasConstStep = true
		reg.ConstStep = 1
		return reg
	}

	for _, tc := range []struct {
		name   string
		useAdd bool
	}{
		{"mul2_after_superopt", false},
		{"direct_add_self", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := buildStride2(tc.useAdd)
			runSuperopt(reg)
			pa, ok := MatchPeriodicAddFArr(reg)
			if !ok {
				t.Fatalf("expected MatchPeriodicAddFArr to succeed for %s", tc.name)
			}
			if pa.Stride != 2 || pa.Period != 1024 || pa.PeriodShift != 10 {
				t.Fatalf("unexpected periodic plan: %+v", pa)
			}
		})
	}
}
