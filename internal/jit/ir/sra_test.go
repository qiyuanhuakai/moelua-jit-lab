package ir

import "testing"

func countLiveOp(reg *LoopRegion, op Op) int {
	n := 0
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && blk.Insts[i].Op == op {
				n++
			}
		}
	}
	return n
}

func TestRunNewTableSmallSRA(t *testing.T) {
	t.Run("eliminates_2field_int_float_overwrite_and_forwards", func(t *testing.T) {
		aux := int32(2) | (int32(TInt) << 4) | (int32(TFloat) << 8)
		blk := &Block{
			ID: 0,
			Insts: []Inst{
				{ID: 10, Op: OpGuardICAddChain, Type: TInt},
				{ID: 11, Op: OpConstInt, Type: TInt, ImmI: 7},
				{ID: 12, Op: OpConstFloat, Type: TFloat, ImmU: 0x4004000000000000}, // 2.5
				{ID: 13, Op: OpNewTableSmall, Type: TTable, Args: [3]ValID{10, 11, 12}, NumArgs: 3, AuxIdx: aux},
				{ID: 14, Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 0},
				{ID: 15, Op: OpConstInt, Type: TInt, ImmI: 99},
				{ID: 16, Op: OpStoreSlotInt, Type: TUnknown, Args: [3]ValID{13, 15}, NumArgs: 2, AuxIdx: 0},
				{ID: 17, Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 0},
				{ID: 18, Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 1},
				{ID: 19, Op: OpAddI, Type: TInt, Args: [3]ValID{14, 17}, NumArgs: 2},
				{ID: 20, Op: OpSetVar, Type: TUnknown, Args: [3]ValID{19}, NumArgs: 1, AuxIdx: 0},
				{ID: 21, Op: OpSetVar, Type: TUnknown, Args: [3]ValID{18}, NumArgs: 1, AuxIdx: 1},
			},
			Term: Term{Kind: TermBackedge},
		}
		reg := &LoopRegion{Blocks: []*Block{blk}, NextVal: 22, Vars: []LoopVar{{LiveOut: true}, {LiveOut: true}}}
		if !runNewTableSmallSRA(reg) {
			t.Fatal("expected runNewTableSmallSRA to transform region")
		}
		if got := countLiveOp(reg, OpNewTableSmall); got != 0 {
			t.Fatalf("expected 0 live OpNewTableSmall, got %d", got)
		}
		if got := countLiveOp(reg, OpLoadSlotInt); got != 0 {
			t.Fatalf("expected 0 live OpLoadSlotInt, got %d", got)
		}
		if got := countLiveOp(reg, OpStoreSlotInt); got != 0 {
			t.Fatalf("expected 0 live OpStoreSlotInt, got %d", got)
		}
		// Check forwarding: AddI gets (11, 15) and SetVar(1) gets 12.
		for _, in := range blk.Insts {
			if in.ID == 19 && (in.Args[0] != 11 || in.Args[1] != 15) {
				t.Fatalf("AddI args = (%d,%d), want (11,15)", in.Args[0], in.Args[1])
			}
			if in.ID == 21 && in.Args[0] != 12 {
				t.Fatalf("SetVar(float) arg = %d, want 12", in.Args[0])
			}
		}
		runDCE(reg)
		if got := countLiveOp(reg, OpNewTableSmall); got != 0 {
			t.Fatalf("expected 0 live OpNewTableSmall after DCE, got %d", got)
		}
	})

	t.Run("rejects_escaping_to_array_or_var_or_shape", func(t *testing.T) {
		aux := int32(1) | (int32(TInt) << 4)
		for _, tc := range []struct {
			name string
			use  Inst
		}{
			{"store_arr_table", Inst{ID: 14, Op: OpStoreArrTable, Args: [3]ValID{1, 2, 13}, NumArgs: 3}},
			{"set_var", Inst{ID: 14, Op: OpSetVar, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 0}},
			{"guard_shape", Inst{ID: 14, Op: OpGuardShape, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 0}},
			{"cmp_identity", Inst{ID: 14, Op: OpCmpI, Args: [3]ValID{13, 13}, NumArgs: 2, AuxCond: CmpEQ}},
			{"oob_slot", Inst{ID: 14, Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 1}},
			{"type_mismatch", Inst{ID: 14, Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 0}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				blk := &Block{
					ID: 0,
					Insts: []Inst{
						{ID: 10, Op: OpGuardICAddChain, Type: TInt},
						{ID: 11, Op: OpConstInt, Type: TInt, ImmI: 3},
						{ID: 13, Op: OpNewTableSmall, Type: TTable, Args: [3]ValID{10, 11}, NumArgs: 2, AuxIdx: aux},
						tc.use,
					},
					Term: Term{Kind: TermBackedge},
				}
				reg := &LoopRegion{Blocks: []*Block{blk}, NextVal: 22, Vars: []LoopVar{{LiveOut: true}, {LiveOut: true}}}
				if runNewTableSmallSRA(reg) {
					t.Fatalf("%s: must NOT scalar-replace escaping/invalid table", tc.name)
				}
				if got := countLiveOp(reg, OpNewTableSmall); got != 1 {
					t.Fatalf("%s: expected 1 live OpNewTableSmall, got %d", tc.name, got)
				}
			})
		}
	})

	t.Run("rejects_cross_block_use_and_shared_chain_kept", func(t *testing.T) {
		aux := int32(1) | (int32(TInt) << 4)
		b0 := &Block{
			ID: 0,
			Insts: []Inst{
				{ID: 10, Op: OpGuardICAddChain, Type: TInt},
				{ID: 11, Op: OpConstInt, Type: TInt, ImmI: 5},
				{ID: 12, Op: OpNewTableSmall, Type: TTable, Args: [3]ValID{10, 11}, NumArgs: 2, AuxIdx: aux},
				{ID: 13, Op: OpNewTableSmall, Type: TTable, Args: [3]ValID{10, 11}, NumArgs: 2, AuxIdx: aux},
				{ID: 14, Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{12}, NumArgs: 1, AuxIdx: 0},
				{ID: 15, Op: OpSetVar, Type: TUnknown, Args: [3]ValID{14}, NumArgs: 1, AuxIdx: 0},
			},
			Term: Term{Kind: TermJump, Succ: [2]int{1, -1}},
		}
		b1 := &Block{
			ID: 1,
			Insts: []Inst{
				{ID: 16, Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{13}, NumArgs: 1, AuxIdx: 0},
				{ID: 17, Op: OpSetVar, Type: TUnknown, Args: [3]ValID{16}, NumArgs: 1, AuxIdx: 1},
			},
			Term: Term{Kind: TermBackedge},
		}
		reg := &LoopRegion{Blocks: []*Block{b0, b1}, NextVal: 18, Vars: []LoopVar{{LiveOut: true}, {LiveOut: true}}}
		if !runNewTableSmallSRA(reg) {
			t.Fatal("expected single-block table 12 to be scalar-replaced")
		}
		if got := countLiveOp(reg, OpNewTableSmall); got != 1 {
			t.Fatalf("expected cross-block table 13 to stay alive, got %d live", got)
		}
		runDCE(reg)
		if got := countLiveOp(reg, OpGuardICAddChain); got != 1 {
			t.Fatalf("expected shared OpGuardICAddChain to stay alive for table 13, got %d", got)
		}
	})
}
