package ir

// runInnerForUnroll2 performs an exact-IEEE-754 2x unroll on pure single-block
// counted inner for-loop floating-point sum reductions inside a HasInnerWhile
// region (CFG shape: entryBlk -> bodyBlk -> condBlk -> stepBlk -> bodyBlk,
// exiting to exitBlk).
//
// For each pair of iterations it computes term(j) and term(j+1) back-to-back
// before updating the accumulator as (acc + term0) + term1, overlapping
// independent loads, multiplies, and divisions (e.g. spectralnorm Av/Atv) while
// preserving bit-for-bit identical IEEE-754 rounding order.
//
// Invariant pure instructions inside the inner body (such as OpIntToFloat of
// an outer LoopVar) are reused across both unrolled lanes. Any odd remainder
// (or wrapped int64 cnt < 0) executes the unmodified original 1x loop.
func runInnerForUnroll2(reg *LoopRegion) {
	if reg == nil || !reg.HasInnerWhile || reg.Kind != LoopForInt {
		return
	}
	if len(reg.Blocks) != 6 || reg.InnerWhileHeadBlk != 2 {
		return
	}
	// Require exact 6-block diamond: 0 -> 1 -> (2 -> 3 -> (5 -> 2, 4), 4).
	b1, b2, b3, b4, b5 := reg.Blocks[1], reg.Blocks[2], reg.Blocks[3], reg.Blocks[4], reg.Blocks[5]
	if b1.ID != 1 || b2.ID != 2 || b3.ID != 3 || b4.ID != 4 || b5.ID != 5 {
		return
	}
	if b1.Term.Kind != TermCondBr || b1.Term.Succ[0] != 2 || b1.Term.Succ[1] != 4 {
		return
	}
	if b2.Term.Kind != TermJump || b2.Term.Succ[0] != 3 {
		return
	}
	if b3.Term.Kind != TermCondBr || b3.Term.Succ[0] != 5 || b3.Term.Succ[1] != 4 {
		return
	}
	if b5.Term.Kind != TermJump || b5.Term.Succ[0] != 2 {
		return
	}

	// Find inner idxVar and cntVar from b5 (stepBlk: idx += 1, cnt -= 1).
	def5 := make(map[ValID]*Inst, len(b5.Insts))
	idxVar, cntVar := -1, -1
	for i := range b5.Insts {
		in := &b5.Insts[i]
		if in.Dead {
			continue
		}
		def5[in.ID] = in
		if in.Op != OpSetVar {
			continue
		}
		src := def5[in.Args[0]]
		if src == nil || src.Op != OpAddIImm {
			return
		}
		g := def5[src.Args[0]]
		if g == nil || g.Op != OpGetVar || int(g.AuxIdx) != int(in.AuxIdx) {
			return
		}
		switch src.ImmI {
		case 1:
			if idxVar >= 0 {
				return
			}
			idxVar = int(in.AuxIdx)
		case -1:
			if cntVar >= 0 {
				return
			}
			cntVar = int(in.AuxIdx)
		default:
			return
		}
	}
	if idxVar < 0 || cntVar < 0 || idxVar == cntVar {
		return
	}
	if reg.Vars[idxVar].Type != TInt || reg.Vars[cntVar].Type != TInt {
		return
	}

	// Verify b3 tests cntVar != 0 (or cntVar > 0) for continuation to b5.
	def3 := make(map[ValID]*Inst, len(b3.Insts))
	var cond3 *Inst
	for i := range b3.Insts {
		in := &b3.Insts[i]
		if in.Dead {
			continue
		}
		def3[in.ID] = in
		if in.ID == b3.Term.CondVal {
			cond3 = in
		}
	}
	if cond3 == nil || cond3.Op != OpCmpI || (cond3.AuxCond != CmpNE && cond3.AuxCond != CmpGT) {
		return
	}
	cg := def3[cond3.Args[0]]
	cz := def3[cond3.Args[1]]
	if cz == nil {
		for i := range reg.Preheader {
			if !reg.Preheader[i].Dead && reg.Preheader[i].ID == cond3.Args[1] {
				cz = &reg.Preheader[i]
				break
			}
		}
	}
	if cg == nil || cg.Op != OpGetVar || int(cg.AuxIdx) != cntVar || cz == nil || cz.Op != OpConstInt || cz.ImmI != 0 {
		return
	}

	// Inspect b2: must be pure, side-effect-free, deopt-free, and contain exactly
	// one SetVar updating a TFloat accumulator via OpAddF(GetVar(acc), term).
	var liveB2 []*Inst
	def2 := make(map[ValID]*Inst, len(b2.Insts))
	accVar := -1
	var accSet *Inst
	var accAdd *Inst
	var accGet *Inst
	var term0Val ValID = NoVal
	hasDivOrSqrt := false
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Dead {
			continue
		}
		liveB2 = append(liveB2, in)
		def2[in.ID] = in
		switch in.Op {
		case OpGetVar:
			vi := int(in.AuxIdx)
			if vi == cntVar {
				return
			}
		case OpSetVar:
			if accSet != nil {
				return
			}
			vi := int(in.AuxIdx)
			if vi == idxVar || vi == cntVar || vi < 0 || vi >= len(reg.Vars) || reg.Vars[vi].Type != TFloat {
				return
			}
			accVar = vi
			accSet = in
		case OpConstInt, OpConstFloat, OpAddI, OpSubI, OpMulI, OpAddIImm, OpIntToFloat,
			OpAddF, OpSubF, OpMulF, OpNegF, OpAbsF:
		case OpDivF, OpSqrtF:
			hasDivOrSqrt = true
		case OpLoadArrFloat, OpLoadArrInt:
			if !in.BCE {
				return
			}
		default:
			return
		}
	}
	// Only unroll when there is a high-latency FP op (DivF/SqrtF) to overlap across lanes.
	if !hasDivOrSqrt || accSet == nil || len(liveB2) > 24 || len(liveB2) < 4 {
		return
	}
	// Require accSet to be the last live instruction in b2, fed by AddF(GetVar(acc), term) or AddF(term, GetVar(acc)).
	if liveB2[len(liveB2)-1] != accSet {
		return
	}
	accAdd = def2[accSet.Args[0]]
	if accAdd == nil || accAdd.Op != OpAddF || accAdd.NumArgs != 2 {
		return
	}
	// Keep strict operand order of AddF!
	accOnLeft := false
	if g0 := def2[accAdd.Args[0]]; g0 != nil && g0.Op == OpGetVar && int(g0.AuxIdx) == accVar {
		accGet = g0
		term0Val = accAdd.Args[1]
		accOnLeft = true
	} else if g1 := def2[accAdd.Args[1]]; g1 != nil && g1.Op == OpGetVar && int(g1.AuxIdx) == accVar {
		accGet = g1
		term0Val = accAdd.Args[0]
		accOnLeft = false
	} else {
		return
	}
	// Verify no other instruction reads accGet/accVar or writes accVar.
	for _, in := range liveB2 {
		if in == accSet || in == accAdd || in == accGet {
			continue
		}
		if in.Op == OpGetVar && int(in.AuxIdx) == accVar {
			return
		}
		for k := uint8(0); k < in.NumArgs; k++ {
			if in.Args[k] == accGet.ID || in.Args[k] == accAdd.ID {
				return
			}
		}
	}
	if term0Val == NoVal {
		return
	}
	// Verify term0Val is computed inside b2 (not preheader) and no idxVar load is missing.
	if def2[term0Val] == nil {
		return
	}

	// Build b6 (original 1x tail/fallback loop): copy of b2 jumping to b7 (1x cond/step loop).
	// Wait: to keep block IDs simple and clean:
	//   b1: if lo <= hi goto b6 (entryCheck) else goto b4
	//   b6: if cnt > 0 goto b2 else goto b7
	//   b2: 2x body (term0(j), term1(j+1), acc = acc + term0 + term1) -> b3
	//   b3: if cnt > 0 goto b5 else goto b8 (post2x)
	//   b5: j += 2; cnt -= 2 -> b2
	//   b8: if cnt == 0 goto b7 else goto b4
	//   b7: original 1x body -> b9
	//   b9: if cnt != 0 goto b10 else goto b4
	//   b10: j += 1; cnt -= 1 -> b7
	// Wait: we don't even need b8 if b2 updates j += 2, cnt -= 2 directly? NO, keep
	// step in b5 so cnt/j stay consistent and b3 tests cnt >= 3 (before decrement).
	// Even cleaner: b2 updates j += 2, cnt -= 2 at end of b2; b3 tests cnt > 0 -> b2, else b8;
	// b8 tests cnt == 0 -> b7 else b4! (Wait: b5 becomes empty/unused jump or entryCheck!)
	// Let's preserve b1->b5->(b2, b7) and b3->(b2, b8):
	//   b5 (entry check, reusing ID 5): if cnt > 0 goto b2 else goto b7
	//   b2 (2x body + j+=2, cnt-=2): -> b3
	//   b3 (post-2x check): if cnt > 0 goto b2 else goto b6
	//   b6 (rem check): if cnt == 0 goto b7 else goto b4
	//   b7 (1x body): -> b8
	//   b8 (1x cond): if cnt != 0 goto b9 else goto b4
	//   b9 (1x step): j+=1, cnt-=1 -> b7
	// Wait: InnerWhileHeadBlk is 2, so in emitBlockTerm, backedges into 2 (from b3, ID 3 >= 2)
	// automatically get the poll check! And b8 -> b9 -> b7 is a clean 1x tail/fallback loop!
	// Remember b1 has TermCondBr(lo<=hi, 5, 4).
	// And b5 checks cnt > 0 -> b2 (else b7).
	// Verify initial cnt in b1 is updated before jump to b5: yes, b1 already runs SetVar(cnt, hi-lo).

	// Step 1: Clone original b2 instructions for b7 (1x tail/fallback loop) with fresh ValIDs.
	tailInsts := make([]Inst, 0, len(liveB2))
	tailMap := make(map[ValID]ValID, len(liveB2))
	for _, in := range liveB2 {
		cp := *in
		cp.ID = reg.newVal()
		for k := uint8(0); k < cp.NumArgs; k++ {
			if mapped, ok := tailMap[cp.Args[k]]; ok {
				cp.Args[k] = mapped
			}
		}
		tailMap[in.ID] = cp.ID
		tailInsts = append(tailInsts, cp)
	}

	// Step 2: Construct 2x body in b2:
	//   - keep all term0 instructions in order (except accGet, accAdd, accSet)
	//   - emit j1 = AddIImm(j, 1) (reusing existing GetVar(idxVar) or creating one)
	//   - clone term0 instructions that depend on j (directly or transitively) to compute term1Val
	//   - reuse pure invariant instructions (e.g. OpGetVar(outer), OpIntToFloat(outer), OpConst*)
	//   - emit accGet, accAdd0(acc, term0), accAdd1(accAdd0, term1), accSet(accAdd1)
	//   - emit jNext = AddIImm(j, 2); SetVar(j, jNext); cntNext = AddIImm(cnt, -2); SetVar(cnt, cntNext)
	dependsOnIdx := make(map[ValID]bool, len(liveB2))
	var idxGetVal ValID = NoVal
	for _, in := range liveB2 {
		if in == accGet || in == accAdd || in == accSet {
			continue
		}
		if in.Op == OpGetVar && int(in.AuxIdx) == idxVar {
			dependsOnIdx[in.ID] = true
			if idxGetVal == NoVal {
				idxGetVal = in.ID
			}
			continue
		}
		for k := uint8(0); k < in.NumArgs; k++ {
			if dependsOnIdx[in.Args[k]] {
				dependsOnIdx[in.ID] = true
				break
			}
		}
	}
	if idxGetVal == NoVal || !dependsOnIdx[term0Val] {
		return
	}

	// Pick unroll factor: 4x for compact bodies (<= 20 live insts) to overlap up to
	// 4 independent DivF/SqrtF latencies; 2x otherwise. Both preserve exact left-to-right
	// IEEE-754 addition order and reuse invariant instructions across all lanes.
	factor := 4
	if len(liveB2) > 20 {
		factor = 2
	}
	cntThresh := int64(factor - 1) // need at least `factor` remaining iterations (cnt = hi - j >= factor - 1)

	newB2 := make([]Inst, 0, len(liveB2)*factor+16)
	for _, in := range liveB2 {
		if in == accGet || in == accAdd || in == accSet {
			continue
		}
		newB2 = append(newB2, *in)
	}
	termVals := make([]ValID, factor)
	termVals[0] = term0Val
	for lane := 1; lane < factor; lane++ {
		jLaneID := reg.newVal()
		newB2 = append(newB2, Inst{
			ID:       jLaneID,
			Op:       OpAddIImm,
			Type:     TInt,
			Args:     [3]ValID{idxGetVal, NoVal, NoVal},
			NumArgs:  1,
			ImmI:     int64(lane),
			UpvalIdx: -1,
		})
		laneMap := make(map[ValID]ValID, len(liveB2))
		for _, in := range liveB2 {
			if in == accGet || in == accAdd || in == accSet {
				continue
			}
			if !dependsOnIdx[in.ID] {
				// Invariant across all lanes: reuse lane 0's ValID!
				laneMap[in.ID] = in.ID
				continue
			}
			if in.Op == OpGetVar && int(in.AuxIdx) == idxVar {
				laneMap[in.ID] = jLaneID
				continue
			}
			cp := *in
			cp.ID = reg.newVal()
			for k := uint8(0); k < cp.NumArgs; k++ {
				if mapped, ok := laneMap[cp.Args[k]]; ok {
					cp.Args[k] = mapped
				}
			}
			laneMap[in.ID] = cp.ID
			newB2 = append(newB2, cp)
		}
		termVals[lane] = laneMap[term0Val]
	}
	// Exact IEEE-754 left-to-right accumulation: (((acc + term0) + term1) + ...).
	accCurID := accGet.ID
	newB2 = append(newB2, *accGet)
	for lane := 0; lane < factor; lane++ {
		outID := accAdd.ID
		if lane > 0 {
			outID = reg.newVal()
		}
		addInst := Inst{
			ID:       outID,
			Op:       OpAddF,
			Type:     TFloat,
			NumArgs:  2,
			UpvalIdx: -1,
		}
		if accOnLeft {
			addInst.Args = [3]ValID{accCurID, termVals[lane], NoVal}
		} else {
			addInst.Args = [3]ValID{termVals[lane], accCurID, NoVal}
		}
		newB2 = append(newB2, addInst)
		accCurID = outID
	}
	setA := *accSet
	setA.Args = [3]ValID{accCurID, NoVal, NoVal}
	newB2 = append(newB2, setA)

	// Step j += factor and cnt -= factor.
	jStepID := reg.newVal()
	newB2 = append(newB2, Inst{
		ID:       jStepID,
		Op:       OpAddIImm,
		Type:     TInt,
		Args:     [3]ValID{idxGetVal, NoVal, NoVal},
		NumArgs:  1,
		ImmI:     int64(factor),
		UpvalIdx: -1,
	})
	newB2 = append(newB2, Inst{
		ID:       reg.newVal(),
		Op:       OpSetVar,
		Type:     TInt,
		Args:     [3]ValID{jStepID, NoVal, NoVal},
		NumArgs:  1,
		AuxIdx:   int32(idxVar),
		UpvalIdx: -1,
	})
	cGetID := reg.newVal()
	newB2 = append(newB2, Inst{
		ID:       cGetID,
		Op:       OpGetVar,
		Type:     TInt,
		AuxIdx:   int32(cntVar),
		UpvalIdx: -1,
	})
	cStepID := reg.newVal()
	newB2 = append(newB2, Inst{
		ID:       cStepID,
		Op:       OpAddIImm,
		Type:     TInt,
		Args:     [3]ValID{cGetID, NoVal, NoVal},
		NumArgs:  1,
		ImmI:     int64(-factor),
		UpvalIdx: -1,
	})
	newB2 = append(newB2, Inst{
		ID:       reg.newVal(),
		Op:       OpSetVar,
		Type:     TInt,
		Args:     [3]ValID{cStepID, NoVal, NoVal},
		NumArgs:  1,
		AuxIdx:   int32(cntVar),
		UpvalIdx: -1,
	})

	// Helper to emit a block testing cntVar <cond> imm.
	mkCntBr := func(id int, cond CmpCond, imm int64, tSucc, fSucc int) *Block {
		gID := reg.newVal()
		zID := reg.newVal()
		cID := reg.newVal()
		return &Block{
			ID: id,
			Insts: []Inst{
				{ID: gID, Op: OpGetVar, Type: TInt, AuxIdx: int32(cntVar), UpvalIdx: -1},
				{ID: zID, Op: OpConstInt, Type: TInt, ImmI: imm, UpvalIdx: -1},
				{ID: cID, Op: OpCmpI, Type: TBool, Args: [3]ValID{gID, zID, NoVal}, NumArgs: 2, AuxCond: cond, UpvalIdx: -1},
			},
			Term: Term{Kind: TermCondBr, CondVal: cID, Succ: [2]int{tSucc, fSucc}},
		}
	}

	// Wire CFG:
	//   b1: lo <= hi        -> b5 else b4
	//   b5: cnt >= factor-1 -> b2 else b7
	//   b2: factor-x body + j+=factor, cnt-=factor -> b3
	//   b3: cnt >= factor-1 -> b2 else b6
	//   b6: cnt >= 0        -> b7 else b4
	//   b7: 1x tail/fallback body -> b8
	//   b8: cnt != 0        -> b9 else b4
	//   b9: j+=1, cnt-=1    -> b7
	b1.Term.Succ[0] = 5
	b2.Insts = newB2
	b2.Term = Term{Kind: TermJump, Succ: [2]int{3, -1}}

	newB3 := mkCntBr(3, CmpGE, cntThresh, 2, 6)
	newB5 := mkCntBr(5, CmpGE, cntThresh, 2, 7)
	newB6 := mkCntBr(6, CmpGE, 0, 7, 4)
	newB7 := &Block{
		ID:    7,
		Insts: tailInsts,
		Term:  Term{Kind: TermJump, Succ: [2]int{8, -1}},
	}
	newB8 := mkCntBr(8, CmpNE, 0, 9, 4)

	// Step block b9: j += 1, cnt -= 1 -> b7.
	gj := reg.newVal()
	jinc := reg.newVal()
	gc := reg.newVal()
	cdec := reg.newVal()
	newB9 := &Block{
		ID: 9,
		Insts: []Inst{
			{ID: gj, Op: OpGetVar, Type: TInt, AuxIdx: int32(idxVar), UpvalIdx: -1},
			{ID: jinc, Op: OpAddIImm, Type: TInt, Args: [3]ValID{gj, NoVal, NoVal}, NumArgs: 1, ImmI: 1, UpvalIdx: -1},
			{ID: reg.newVal(), Op: OpSetVar, Type: TInt, Args: [3]ValID{jinc, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(idxVar), UpvalIdx: -1},
			{ID: gc, Op: OpGetVar, Type: TInt, AuxIdx: int32(cntVar), UpvalIdx: -1},
			{ID: cdec, Op: OpAddIImm, Type: TInt, Args: [3]ValID{gc, NoVal, NoVal}, NumArgs: 1, ImmI: -1, UpvalIdx: -1},
			{ID: reg.newVal(), Op: OpSetVar, Type: TInt, Args: [3]ValID{cdec, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(cntVar), UpvalIdx: -1},
		},
		Term: Term{Kind: TermJump, Succ: [2]int{7, -1}},
	}

	reg.Blocks[3] = newB3
	reg.Blocks[5] = newB5
	reg.Blocks = append(reg.Blocks, newB6, newB7, newB8, newB9)
}
