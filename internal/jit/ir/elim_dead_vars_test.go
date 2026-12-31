package ir

import "testing"

func countLiveSetVar(reg *LoopRegion, vi int) int {
	n := 0
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == vi {
				n++
			}
		}
	}
	return n
}

func TestElimDeadLoopVars(t *testing.T) {
	// Shape 1 (std_ichor_sort prefix sum):
	//   cnt = c[d]; c[d] = pos; pos = pos + cnt
	// pos is non-live-out and read by BOTH OpStoreArrInt and its own self-update.
	t.Run("keeps_var_read_by_store_and_self_update", func(t *testing.T) {
		reg := &LoopRegion{
			Kind:    LoopForInt,
			NextVal: 20,
			Vars: []LoopVar{
				{Slot: 0, Type: TInt, IsForIdx: true},
				{Slot: 1, Type: TInt, Written: true, LiveOut: false, InitVal: 1}, // pos
			},
			Preheader: []Inst{
				{ID: 1, Op: OpConstInt, Type: TInt, ImmI: 1},
				{ID: 2, Op: OpGuardTableArr, Type: TTable},
			},
			Blocks: []*Block{{
				ID: 0,
				Insts: []Inst{
					{ID: 3, Op: OpGetVar, Type: TInt, AuxIdx: 0},
					{ID: 4, Op: OpLoadArrInt, Type: TInt, BCE: true, NumArgs: 2, Args: [3]ValID{2, 3}},
					{ID: 5, Op: OpGetVar, Type: TInt, AuxIdx: 1},
					{ID: NoVal, Op: OpStoreArrInt, Type: TUnknown, BCE: true, NumArgs: 3, Args: [3]ValID{2, 3, 5}},
					{ID: 6, Op: OpAddI, Type: TInt, NumArgs: 2, Args: [3]ValID{5, 4}},
					{ID: NoVal, Op: OpSetVar, Type: TInt, AuxIdx: 1, NumArgs: 1, Args: [3]ValID{6}},
				},
				Term: Term{Kind: TermBackedge},
			}},
		}
		elimDeadLoopVars(reg)
		if got := countLiveSetVar(reg, 1); got != 1 {
			t.Fatalf("pos OpSetVar was wrongly eliminated (got %d live SetVars, want 1)", got)
		}
	})

	// Shape 2 (std_grace_aes_gcm round-key loop):
	//   k0 = rk[r]; k1 = rk[r+1]; s = s ^ k0 ^ k1; r = r + 4
	// r is non-live-out and read by non-BCE loads and BCE offset load in addition to r = r + 4.
	t.Run("keeps_var_read_by_load_and_self_update", func(t *testing.T) {
		reg := &LoopRegion{
			Kind:    LoopForInt,
			NextVal: 30,
			Vars: []LoopVar{
				{Slot: 0, Type: TInt, IsForIdx: true},
				{Slot: 1, Type: TInt, Written: true, LiveOut: true, InitVal: 1},  // s
				{Slot: 2, Type: TInt, Written: true, LiveOut: false, InitVal: 2}, // r
			},
			Preheader: []Inst{
				{ID: 1, Op: OpConstInt, Type: TInt, ImmI: 0},
				{ID: 2, Op: OpConstInt, Type: TInt, ImmI: 5},
				{ID: 3, Op: OpGuardTableArr, Type: TTable},
			},
			Blocks: []*Block{{
				ID: 0,
				Insts: []Inst{
					{ID: 4, Op: OpGetVar, Type: TInt, AuxIdx: 2}, // r
					{ID: 5, Op: OpLoadArrInt, Type: TInt, BCE: false, NumArgs: 2, Args: [3]ValID{3, 4}},
					{ID: 6, Op: OpAddIImm, Type: TInt, ImmI: 1, NumArgs: 1, Args: [3]ValID{4}},
					{ID: 7, Op: OpLoadArrInt, Type: TInt, BCE: true, NumArgs: 2, Args: [3]ValID{3, 6}},
					{ID: 8, Op: OpGetVar, Type: TInt, AuxIdx: 1}, // s
					{ID: 9, Op: OpXorI, Type: TInt, NumArgs: 2, Args: [3]ValID{8, 5}},
					{ID: 10, Op: OpXorI, Type: TInt, NumArgs: 2, Args: [3]ValID{9, 7}},
					{ID: NoVal, Op: OpSetVar, Type: TInt, AuxIdx: 1, NumArgs: 1, Args: [3]ValID{10}},
					{ID: 11, Op: OpAddIImm, Type: TInt, ImmI: 4, NumArgs: 1, Args: [3]ValID{4}},
					{ID: NoVal, Op: OpSetVar, Type: TInt, AuxIdx: 2, NumArgs: 1, Args: [3]ValID{11}},
				},
				Term: Term{Kind: TermBackedge},
			}},
		}
		elimDeadLoopVars(reg)
		if got := countLiveSetVar(reg, 2); got != 1 {
			t.Fatalf("r OpSetVar was wrongly eliminated (got %d live SetVars, want 1)", got)
		}
	})

	// Shape 3: cross-block use — OpGetVar(v) defined and self-updated in block 0,
	// read by block 1's side effect (OpStoreArrInt) or terminator (TermCondBr).
	t.Run("keeps_var_used_in_other_block", func(t *testing.T) {
		reg := &LoopRegion{
			Kind:    LoopForInt,
			NextVal: 20,
			Vars: []LoopVar{
				{Slot: 0, Type: TInt, IsForIdx: true},
				{Slot: 1, Type: TInt, Written: true, LiveOut: false, InitVal: 1},
			},
			Preheader: []Inst{
				{ID: 1, Op: OpConstInt, Type: TInt, ImmI: 1},
				{ID: 2, Op: OpGuardTableArr, Type: TTable},
			},
			Blocks: []*Block{
				{
					ID: 0,
					Insts: []Inst{
						{ID: 3, Op: OpGetVar, Type: TInt, AuxIdx: 1},
						{ID: 4, Op: OpAddIImm, Type: TInt, ImmI: 1, NumArgs: 1, Args: [3]ValID{3}},
						{ID: NoVal, Op: OpSetVar, Type: TInt, AuxIdx: 1, NumArgs: 1, Args: [3]ValID{4}},
					},
					Term: Term{Kind: TermJump, Succ: [2]int{1, -1}},
				},
				{
					ID: 1,
					Insts: []Inst{
						{ID: 5, Op: OpGetVar, Type: TInt, AuxIdx: 0},
						{ID: NoVal, Op: OpStoreArrInt, Type: TUnknown, BCE: true, NumArgs: 3, Args: [3]ValID{2, 5, 3}},
					},
					Term: Term{Kind: TermBackedge},
				},
			},
		}
		elimDeadLoopVars(reg)
		if got := countLiveSetVar(reg, 1); got != 1 {
			t.Fatalf("cross-block v OpSetVar was wrongly eliminated (got %d live SetVars, want 1)", got)
		}
	})

	// Shape 4: unreferenced OpGetVar(v) (owner == 0, e.g. awfy/NBody after
	// hoistInnerWhileInvariantSlots replaces body uses with synthetic vars before runDCE).
	// Must keep OpSetVar(v) so mid-loop poll/deopt materializes the live baseline slot.
	t.Run("keeps_var_with_zero_owner_getvar", func(t *testing.T) {
		reg := &LoopRegion{
			Kind:    LoopForInt,
			NextVal: 20,
			Vars: []LoopVar{
				{Slot: 0, Type: TInt, IsForIdx: true},
				{Slot: 5, Type: TTable, Written: true, LiveOut: false, InitVal: 1},
			},
			Preheader: []Inst{
				{ID: 1, Op: OpUnboxTable, Type: TTable},
				{ID: 2, Op: OpGuardTableArr, Type: TTable},
			},
			Blocks: []*Block{
				{
					ID: 0,
					Insts: []Inst{
						{ID: 3, Op: OpGetVar, Type: TInt, AuxIdx: 0},
						{ID: 4, Op: OpLoadArrTable, Type: TTable, BCE: true, NumArgs: 2, Args: [3]ValID{2, 3}},
						{ID: NoVal, Op: OpSetVar, Type: TTable, AuxIdx: 1, NumArgs: 1, Args: [3]ValID{4}},
					},
					Term: Term{Kind: TermJump, Succ: [2]int{1, -1}},
				},
				{
					ID: 1,
					Insts: []Inst{
						{ID: 5, Op: OpGetVar, Type: TTable, AuxIdx: 1}, // owner == 0
					},
					Term: Term{Kind: TermBackedge},
				},
			},
		}
		elimDeadLoopVars(reg)
		if got := countLiveSetVar(reg, 1); got != 1 {
			t.Fatalf("zero-owner OpGetVar var OpSetVar was wrongly eliminated (got %d live SetVars, want 1)", got)
		}
	})

	// Shape 5: truly dead pure self-update var is still eliminated.
	t.Run("eliminates_pure_unused_self_update", func(t *testing.T) {
		reg := &LoopRegion{
			Kind:    LoopForInt,
			NextVal: 20,
			Vars: []LoopVar{
				{Slot: 0, Type: TInt, IsForIdx: true},
				{Slot: 1, Type: TInt, Written: true, LiveOut: false, InitVal: 1},
			},
			Preheader: []Inst{
				{ID: 1, Op: OpConstInt, Type: TInt, ImmI: 0},
			},
			Blocks: []*Block{{
				ID: 0,
				Insts: []Inst{
					{ID: 2, Op: OpGetVar, Type: TInt, AuxIdx: 1},
					{ID: 3, Op: OpAddIImm, Type: TInt, ImmI: 1, NumArgs: 1, Args: [3]ValID{2}},
					{ID: NoVal, Op: OpSetVar, Type: TInt, AuxIdx: 1, NumArgs: 1, Args: [3]ValID{3}},
				},
				Term: Term{Kind: TermBackedge},
			}},
		}
		elimDeadLoopVars(reg)
		if got := countLiveSetVar(reg, 1); got != 0 {
			t.Fatalf("dead self-update OpSetVar should be eliminated (got %d live SetVars, want 0)", got)
		}
	})
}
