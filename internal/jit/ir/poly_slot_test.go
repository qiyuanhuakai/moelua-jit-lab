package ir

import "testing"

func TestPolyShapeAndNumFloatSlotLICM(t *testing.T) {
	reg := &LoopRegion{
		Kind:         LoopForInt,
		HasConstStep: true,
		ConstStep:    1,
		Vars: []LoopVar{
			{Slot: 1, Type: TInt, IsForIdx: true},
			{Slot: 2, Type: TFloat, Written: true},
		},
		Preheader: []Inst{
			{ID: 1, Op: OpUnboxTable, Type: TTable, Slot: 0},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					{ID: 2, Op: OpGuardShape, Type: TShapeObj, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, AuxU32: 7},
					{ID: 3, Op: OpLoadSlotNumFloat, Type: TFloat, Args: [3]ValID{2, 1, NoVal}, NumArgs: 2, AuxIdx: 0, ImmI2: 1},
					{ID: 4, Op: OpGetVar, Type: TFloat, AuxIdx: 1},
					{ID: 5, Op: OpAddF, Type: TFloat, Args: [3]ValID{4, 3, NoVal}, NumArgs: 2},
					{ID: 6, Op: OpSetVar, Type: TFloat, Args: [3]ValID{5, NoVal, NoVal}, NumArgs: 1, AuxIdx: 1},
				},
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 7,
	}
	runLICM(reg)
	var gs, ld *Inst
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		if pi.Op == OpGuardShape {
			gs = pi
		} else if pi.Op == OpLoadSlotNumFloat {
			ld = pi
		}
	}
	if gs == nil || ld == nil {
		t.Fatalf("expected OpGuardShape and OpLoadSlotNumFloat hoisted to preheader")
	}
	if gs.ImmI2 != 1 {
		t.Fatalf("expected poly-capable OpGuardShape.ImmI2 == 1, got %d", gs.ImmI2)
	}
	if accVar, invVal, ok := MatchPureAddFInv(reg); !ok || accVar != 1 || invVal != 3 {
		t.Fatalf("expected MatchPureAddFInv(acc=1, inv=3), got ok=%v acc=%d inv=%d", ok, accVar, invVal)
	}
}

func TestGuardMetaIndexLeafLICM(t *testing.T) {
	reg := &LoopRegion{
		Kind:         LoopForInt,
		HasConstStep: true,
		ConstStep:    1,
		Vars: []LoopVar{
			{Slot: 1, Type: TInt, IsForIdx: true},
			{Slot: 2, Type: TFloat, Written: true},
		},
		Preheader: []Inst{
			{ID: 1, Op: OpUnboxTable, Type: TTable, Slot: 0},
		},
		Blocks: []*Block{
			{
				ID: 0,
				Insts: []Inst{
					{ID: 2, Op: OpGuardMetaIndexLeaf, Type: TFloat, Args: [3]ValID{1, NoVal, NoVal}, NumArgs: 1, AuxU32: 9, AuxIdx: 0, ImmI: -1, ImmI2: 5, ImmU: 0x4012000000000000},
					{ID: 3, Op: OpGetVar, Type: TFloat, AuxIdx: 1},
					{ID: 4, Op: OpAddF, Type: TFloat, Args: [3]ValID{3, 2, NoVal}, NumArgs: 2},
					{ID: 5, Op: OpSetVar, Type: TFloat, Args: [3]ValID{4, NoVal, NoVal}, NumArgs: 1, AuxIdx: 1},
				},
				Term: Term{Kind: TermBackedge},
			},
		},
		NextVal: 6,
	}
	runLICM(reg)
	if accVar, invVal, ok := MatchPureAddFInv(reg); !ok || accVar != 1 || invVal != 2 {
		t.Fatalf("expected MatchPureAddFInv(acc=1, inv=2), got ok=%v acc=%d inv=%d", ok, accVar, invVal)
	}
}
