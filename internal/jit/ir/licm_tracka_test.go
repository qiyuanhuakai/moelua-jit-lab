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

