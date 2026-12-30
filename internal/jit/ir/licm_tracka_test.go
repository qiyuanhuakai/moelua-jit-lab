package ir

import "testing"

func TestLICMFixedPointAndGuards(t *testing.T) {
	reg := &LoopRegion{
		Kind:         LoopForInt,
		HasConstStep: true,
		ConstStep:    1,
		Vars: []LoopVar{
			{Slot: 2, Type: TInt, IsForIdx: true},
			{Slot: 3, Type: TFloat, Written: true},
		},
		Preheader: []Inst{
			{ID: 1, Op: OpUnboxTable, Type: TTable, Slot: 1},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					// Deliberately reverse-ordered dependency chain to exercise fixed-point hoisting.
					{ID: 6, Op: OpGetVar, Type: TFloat, AuxIdx: 1},
					{ID: 7, Op: OpAddF, Type: TFloat, Args: [3]ValID{6, 5, NoVal}, NumArgs: 2},
					{ID: 8, Op: OpSetVar, Type: TFloat, Args: [3]ValID{7, NoVal, NoVal}, NumArgs: 1, AuxIdx: 1},
					{ID: 5, Op: OpMulF, Type: TFloat, Args: [3]ValID{3, 4, NoVal}, NumArgs: 2},
					{ID: 4, Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{2, NoVal, NoVal}, NumArgs: 1, AuxIdx: 1},
					{ID: 3, Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{2, NoVal, NoVal}, NumArgs: 1, AuxIdx: 0},
					{ID: 2, Op: OpGuardShape, Type: TShapeObj, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, AuxU32: 7},
					{ID: 9, Op: OpGuardSlotCalleePro, Type: TUnknown, Args: [3]ValID{2, NoVal, NoVal}, NumArgs: 1, AuxIdx: 2, AuxU32: 42},
					{ID: 10, Op: OpGuardSlotTag, Type: TFloat, Args: [3]ValID{2, NoVal, NoVal}, NumArgs: 1, AuxIdx: 0},
					{ID: 11, Op: OpGuardProtoEpoch, Type: TUnknown, ImmU: 3},
				},
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 12,
	}

	runLICM(reg)
	preOps := make(map[Op]int)
	for _, pi := range reg.Preheader {
		if !pi.Dead {
			preOps[pi.Op]++
		}
	}
	for _, want := range []Op{OpGuardShape, OpLoadSlotFloat, OpMulF, OpGuardSlotCalleePro, OpGuardSlotTag, OpGuardProtoEpoch} {
		if preOps[want] == 0 {
			t.Errorf("expected op %d hoisted to preheader, got preOps=%v", want, preOps)
		}
	}
	if accVar, invVal, ok := MatchPureAddFInv(reg); !ok || accVar != 1 || invVal != 5 {
		t.Fatalf("expected MatchPureAddFInv(acc=1, inv=5), got ok=%v acc=%d inv=%d", ok, accVar, invVal)
	}
}

func TestPredPeriodicAndSwapAndIdempMatchers(t *testing.T) {
	// 1. Predicated periodic float reduction: if ((i + 1) & 3) == 2 then s = s + inv end
	// Normalized: (i & 3) == ((2 - 1) & 3) == 1.
	regF := &LoopRegion{
		Kind:         LoopForInt,
		HasConstStep: true,
		ConstStep:    1,
		Vars: []LoopVar{
			{Slot: 2, Type: TInt, IsForIdx: true},
			{Slot: 3, Type: TFloat, Written: true},
		},
		Preheader: []Inst{
			{ID: 1, Op: OpConstFloat, Type: TFloat},
			{ID: 2, Op: OpConstInt, Type: TInt, ImmI: 3},
			{ID: 3, Op: OpConstInt, Type: TInt, ImmI: 2},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					{ID: 4, Op: OpGetVar, Type: TInt, AuxIdx: 0},
					{ID: 5, Op: OpAddIImm, Type: TInt, Args: [3]ValID{4, NoVal, NoVal}, NumArgs: 1, ImmI: 1},
					{ID: 6, Op: OpAndI, Type: TInt, Args: [3]ValID{5, 2, NoVal}, NumArgs: 2},
					{ID: 7, Op: OpCmpI, Type: TBool, Args: [3]ValID{6, 3, NoVal}, NumArgs: 2, AuxCond: CmpEQ},
					{ID: 8, Op: OpGetVar, Type: TFloat, AuxIdx: 1},
					{ID: 9, Op: OpAddF, Type: TFloat, Args: [3]ValID{8, 1, NoVal}, NumArgs: 2},
					{ID: 10, Op: OpSelectF, Type: TFloat, Args: [3]ValID{7, 9, 8}, NumArgs: 3},
					{ID: 11, Op: OpSetVar, Type: TFloat, Args: [3]ValID{10, NoVal, NoVal}, NumArgs: 1, AuxIdx: 1},
				},
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 12,
	}
	pp, ok := MatchPredPeriodicAdd(regF)
	if !ok || !pp.IsFloat || pp.Mask != 3 || pp.Shift != 2 || pp.Target != 1 || pp.InvVal != 1 {
		t.Fatalf("unexpected PredPeriodicAdd: ok=%v %+v", ok, pp)
	}

	// 2. 2-periodic table swap: s = s + a.x; a, b = b, a
	regS := &LoopRegion{
		Kind:         LoopForInt,
		HasConstStep: true,
		ConstStep:    1,
		Vars: []LoopVar{
			{Slot: 0, Type: TTable, Written: true},
			{Slot: 1, Type: TTable, Written: true},
			{Slot: 2, Type: TFloat, Written: true},
			{Slot: 3, Type: TInt, IsForIdx: true},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					{ID: 1, Op: OpGetVar, Type: TTable, AuxIdx: 0},
					{ID: 2, Op: OpGetVar, Type: TTable, AuxIdx: 1},
					{ID: 3, Op: OpGuardShape, Type: TShapeObj, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, AuxU32: 11},
					{ID: 4, Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{3, NoVal, NoVal}, NumArgs: 1, AuxIdx: 0},
					{ID: 5, Op: OpGetVar, Type: TFloat, AuxIdx: 2},
					{ID: 6, Op: OpAddF, Type: TFloat, Args: [3]ValID{5, 4, NoVal}, NumArgs: 2},
					{ID: 7, Op: OpSetVar, Type: TFloat, Args: [3]ValID{6, NoVal, NoVal}, NumArgs: 1, AuxIdx: 2},
					{ID: 8, Op: OpSetVar, Type: TTable, Args: [3]ValID{2, NoVal, NoVal}, NumArgs: 1, AuxIdx: 0},
					{ID: 9, Op: OpSetVar, Type: TTable, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, AuxIdx: 1},
				},
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 10,
	}
	sw, ok := MatchTableSwapAddF(regS)
	if !ok || sw.AccVar != 2 || sw.TblVarA != 0 || sw.TblVarB != 1 || sw.ShapeRef != 11 || sw.SlotIdx != 0 {
		t.Fatalf("unexpected TableSwapAddF: ok=%v %+v", ok, sw)
	}

	// 3. Idempotent invariant own-slot store: o.x = v
	regI := &LoopRegion{
		Kind:         LoopForInt,
		HasConstStep: true,
		ConstStep:    1,
		Vars:         []LoopVar{{Slot: 2, Type: TInt, IsForIdx: true}},
		Preheader: []Inst{
			{ID: 1, Op: OpUnboxTable, Type: TTable, Slot: 0},
			{ID: 2, Op: OpUnboxFloat, Type: TFloat, Slot: 1},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					{ID: 3, Op: OpGuardShape, Type: TShapeObj, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, AuxU32: 19},
					{ID: 4, Op: OpStoreSlotFloat, Type: TUnknown, Args: [3]ValID{3, 2, NoVal}, NumArgs: 2, AuxIdx: 0},
				},
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 5,
	}
	detectIdempSlotStore(regI)
	if regI.IdempStore == nil || !regI.IdempStore.ValIsFloat || regI.IdempStore.ShapeRef != 19 || regI.IdempStore.SlotIdx != 0 {
		t.Fatalf("unexpected IdempStore: %+v", regI.IdempStore)
	}
}
