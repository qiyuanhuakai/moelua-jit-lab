package ir

// AllocateRegisters performs fast linear-scan register allocation over reg for a target
// with numGPR allocatable scratch GPRs, numFP allocatable FP/SIMD registers, and up to
// maxSpills 64-bit spill slots in jitExecCtx.optSpill.
//
// Allocation policy:
//   - Mutable LoopVars and Preheader hoisted values (arrBase, constants, invariants) get first
//     priority for dedicated hardware registers so the inner loop has near-zero spills.
//   - Per-block SSA temporaries use live-interval linear scan, releasing registers as soon as
//     their last use passes.
//   - Returns nil if even with maxSpills the loop exceeds register + spill capacity.
func AllocateRegisters(reg *LoopRegion, numGPR, numFP, maxSpills int) *AllocResult {
	return allocateRegisters(reg, numGPR, numFP, maxSpills, 0)
}

// fpReserve is nonzero only on the optional second pass. Keep LoopVars and
// their initializer aliases unchanged. Only ordinary invariants may give up
// registers to body temporaries.
func allocateRegisters(reg *LoopRegion, numGPR, numFP, maxSpills, fpReserve int) *AllocResult {
	if reg == nil {
		return nil
	}
	if reg.TailPeelBCE != nil && maxSpills > 30 {
		maxSpills = 30
	}
	nVals := int(reg.NextVal)
	res := &AllocResult{
		ValLoc: make([]RegLoc, nVals),
		VarLoc: make([]RegLoc, len(reg.Vars)),
		LenLoc: make([]RegLoc, nVals),
	}
	for i := range res.ValLoc {
		res.ValLoc[i] = RegLoc{Phys: -1, Spill: -1}
		res.LenLoc[i] = RegLoc{Phys: -1, Spill: -1}
	}
	for i := range res.VarLoc {
		res.VarLoc[i] = RegLoc{Phys: -1, Spill: -1}
	}

	// Track which hardware registers are permanently pinned across the entire loop (vars + preheader).
	gprPinned := make([]bool, numGPR)
	fpPinned := make([]bool, numFP)
	nextSpill := 0

	allocPinned := func(isFP bool) (RegLoc, bool) {
		if isFP {
			for r := 0; r < numFP; r++ {
				if !fpPinned[r] {
					fpPinned[r] = true
					return RegLoc{IsFP: true, Phys: int8(r), Spill: -1}, true
				}
			}
		} else {
			for r := 0; r < numGPR; r++ {
				if !gprPinned[r] {
					gprPinned[r] = true
					return RegLoc{IsFP: false, Phys: int8(r), Spill: -1}, true
				}
			}
		}
		if nextSpill >= maxSpills {
			return RegLoc{}, false
		}
		sl := int8(nextSpill)
		nextSpill++
		return RegLoc{IsFP: isFP, Phys: -1, Spill: sl}, true
	}

	// 1. Reserve LoopVars FIRST so the hottest inner-loop accumulators and index
	// ALWAYS win hardware registers! For 2-level nested loops (HasInnerFor / HasInnerWhile),
	// compute execution-frequency scores so exit-only vars (e.g. sum/maxflips/sign) never
	// displace hot loop vars (e.g. q1/flips/q.len) or inner-loop arrays/vars.
	var innerBlk *Block
	isInnerBlk := make([]bool, len(reg.Blocks))
	if reg.HasInnerFor && len(reg.Blocks) >= 3 {
		innerBlk = reg.Blocks[2]
		isInnerBlk[2] = true
	} else if reg.HasInnerWhile && reg.InnerWhileHeadBlk >= 0 && reg.InnerWhileHeadBlk < len(reg.Blocks) {
		hb := reg.InnerWhileHeadBlk
		innerBlk = reg.Blocks[hb]
		isInnerBlk[hb] = true
		// Include all blocks on the inner loop cycle (backedge pred -> hb).
		maxBack := hb
		for bi := hb + 1; bi < len(reg.Blocks); bi++ {
			t := reg.Blocks[bi].Term
			if (t.Kind == TermJump && t.Succ[0] == hb) ||
				(t.Kind == TermCondBr && (t.Succ[0] == hb || t.Succ[1] == hb)) {
				if bi > maxBack {
					maxBack = bi
				}
			}
		}
		for bi := hb; bi <= maxBack; bi++ {
			if reg.Blocks[bi].Term.Kind != TermExit && reg.Blocks[bi].Term.Kind != TermBackedge {
				isInnerBlk[bi] = true
			}
		}
	}
	varScore := make([]int, len(reg.Vars))
	arrScore := make([]int, nVals)
	arrLenScore := make([]int, nVals)
	varInInner := make([]bool, len(reg.Vars))
	arrInInner := make([]bool, nVals)
	arrLenInInner := make([]bool, nVals)
	blkWeight := make([]int, len(reg.Blocks))
	for bi := range reg.Blocks {
		blkWeight[bi] = 1
	}
	if reg.PreciseDeopt {
		// Weight every block inside an inner-loop backedge cycle equally (10x vs 1x outer, 0 for exits)
		// so variables shared across hot inner loops beat single-loop rare inner loops like tail rotates.
		nB := len(reg.Blocks)
		for bi := 0; bi < nB; bi++ {
			blk := reg.Blocks[bi]
			if blk == nil {
				continue
			}
			check := func(s int) {
				if s > 0 && s <= bi && s < nB && reg.Blocks[s] != nil && reg.Blocks[s].StartPC <= blk.StartPC {
					loPC, hiPC := reg.Blocks[s].StartPC, blk.StartPC
					for k := 0; k < nB; k++ {
						kb := reg.Blocks[k]
						if kb != nil && kb.Term.Kind != TermExit && kb.StartPC >= loPC && kb.StartPC <= hiPC {
							blkWeight[k] = 10
						}
					}
				}
			}
			if blk.Term.Kind == TermJump {
				check(blk.Term.Succ[0])
			} else if blk.Term.Kind == TermCondBr {
				check(blk.Term.Succ[0])
				check(blk.Term.Succ[1])
			}
		}
	}
	for bi, blk := range reg.Blocks {
		inInner := isInnerBlk[bi]
		w := 1
		if reg.PreciseDeopt {
			w = blkWeight[bi]
			if blk.Term.Kind == TermExit {
				w = 0
			}
		} else if inInner {
			w = 10
		} else if blk.Term.Kind == TermExit {
			w = 0
		}
		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			arrScore[blk.Term.CondVal] += w
		}
		for idx := range blk.Insts {
			in := &blk.Insts[idx]
			if in.Dead {
				continue
			}
			if in.Op == OpGetVar || in.Op == OpSetVar {
				if in.AuxIdx >= 0 && int(in.AuxIdx) < len(varScore) {
					varScore[in.AuxIdx] += w
					if inInner {
						varInInner[in.AuxIdx] = true
					}
				}
			}
			for k := uint8(0); k < in.NumArgs; k++ {
				if a := in.Args[k]; a != NoVal {
					arrScore[a] += w
					if inInner {
						arrInInner[a] = true
					}
				}
			}
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				if !in.BCE && in.Args[0] != NoVal {
					arrLenScore[in.Args[0]] += w
					if inInner {
						arrLenInInner[in.Args[0]] = true
					}
				}
			}
		}
	}
	sortVarOrder := func(indices []int) {
		for i := 1; i < len(indices); i++ {
			cur := indices[i]
			cs := varScore[cur]
			if reg.Vars[cur].IsForIdx {
				cs = 1 << 30
			}
			j := i - 1
			for j >= 0 {
				ps := varScore[indices[j]]
				if reg.Vars[indices[j]].IsForIdx {
					ps = 1 << 30
				}
				if ps >= cs {
					break
				}
				indices[j+1] = indices[j]
				j--
			}
			indices[j+1] = cur
		}
	}
	if innerBlk != nil {
		var innerOrder []int
		for i := range reg.Vars {
			if varInInner[i] {
				innerOrder = append(innerOrder, i)
			}
		}
		sortVarOrder(innerOrder)
		for _, i := range innerOrder {
			loc, ok := allocPinned(reg.Vars[i].Type.IsFPReg())
			if !ok {
				return nil
			}
			res.VarLoc[i] = loc
		}
	} else if reg.PreciseDeopt {
		// In multi-inner-loop nests, compete preheader array bases and LoopVars on the same
		// depth-weighted use score so the hottest bases and inner-loop indices stay in GPRs.
		type pinCand struct {
			isArr bool
			id    int // Preheader index if isArr, Var index otherwise
			score int
		}
		var cands []pinCand
		for i := range reg.Preheader {
			in := &reg.Preheader[i]
			if !in.Dead && (in.Op == OpGuardTableArr || in.Op == OpGuardCalleeUpvalArr || in.Op == OpGuardValArr) && arrScore[in.ID] > 0 {
				cands = append(cands, pinCand{isArr: true, id: i, score: arrScore[in.ID]})
			}
		}
		for i := range reg.Vars {
			cands = append(cands, pinCand{isArr: false, id: i, score: varScore[i]})
		}
		for a := 1; a < len(cands); a++ {
			cur := cands[a]
			j := a - 1
			for j >= 0 && cands[j].score < cur.score {
				cands[j+1] = cands[j]
				j--
			}
			cands[j+1] = cur
		}
		for _, c := range cands {
			if c.isArr {
				in := &reg.Preheader[c.id]
				loc, ok := allocPinned(false)
				if !ok {
					return nil
				}
				res.ValLoc[in.ID] = loc
			} else {
				loc, ok := allocPinned(reg.Vars[c.id].Type.IsFPReg())
				if !ok {
					return nil
				}
				res.VarLoc[c.id] = loc
			}
		}
	} else {
		var hotOrder, coldOrder []int
		for i := range reg.Vars {
			if varScore[i] > 0 {
				hotOrder = append(hotOrder, i)
			} else {
				coldOrder = append(coldOrder, i)
			}
		}
		sortVarOrder(hotOrder)
		for _, i := range hotOrder {
			loc, ok := allocPinned(reg.Vars[i].Type.IsFPReg())
			if !ok {
				return nil
			}
			res.VarLoc[i] = loc
		}
		// Defer cold (never-referenced in body, varScore == 0) LoopVars until after
		// OpLoopCnt and hot preheader values so dead vars / unread for_idx never
		// displace hot array bases (e.g. Rm.base in MC or v.base in knapsack).
		_ = coldOrder
	}

	// 2. Identify which preheader values are actually used inside the loop body (vs preheader-only).
	usedInBody := make([]bool, nVals)
	needsDynLen := make([]bool, nVals)
	for i := range reg.Vars {
		if reg.Vars[i].IsClosedUV && reg.Vars[i].Written && reg.Vars[i].ClosedUV != NoVal && int(reg.Vars[i].ClosedUV) < nVals {
			usedInBody[reg.Vars[i].ClosedUV] = true
		}
	}
	for _, blk := range reg.Blocks {
		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			usedInBody[blk.Term.CondVal] = true
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			for k := uint8(0); k < in.NumArgs; k++ {
				if in.Args[k] != NoVal {
					usedInBody[in.Args[k]] = true
				}
			}
			// Un-BCE'd array accesses need the hoisted arrLen in body!
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				if !in.BCE && in.Args[0] != NoVal {
					needsDynLen[in.Args[0]] = true
				}
			case OpGuardDynamicRange, OpLoadArrLen:
				if in.Args[0] != NoVal {
					needsDynLen[in.Args[0]] = true
				}
			}
		}
	}
	// Also mark arrLen needed for every preheader OpGuardRange / OpGuardMaskBound / OpGuardArrMinLen / OpGuardArrGenericAllFloat / OpGuardIntLELen / OpLoadArrTable!
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && (in.Op == OpGuardRange || in.Op == OpGuardMaskBound || in.Op == OpGuardArrMinLen || in.Op == OpGuardArrGenericAllFloat || in.Op == OpGuardIntLELen || in.Op == OpGuardArrUniformShape || in.Op == OpGuardArrUniformClosure || ((in.Op == OpLoadArrTable || in.Op == OpLoadArrClosure || in.Op == OpLoadUniformClosureUV) && !in.BCE)) && in.Args[0] != NoVal {
			needsDynLen[in.Args[0]] = true
		}
	}
	if reg.TailPeelBCE != nil {
		needsDynLen[reg.TailPeelBCE.ArrVal] = true
		usedInBody[reg.TailPeelBCE.SubOff] = true
	}
	if reg.Alg != nil {
		for _, vid := range []ValID{
			reg.Alg.StepVal,
			reg.Alg.R1AVal, reg.Alg.R1BVal,
			reg.Alg.R2AVal, reg.Alg.R2CVal, reg.Alg.R2MaskVal,
			reg.Alg.R3AVal, reg.Alg.R3BVal, reg.Alg.R3CVal, reg.Alg.R3DVal, reg.Alg.R3EVal, reg.Alg.R3FVal,
			reg.Alg.R5ArrVal, reg.Alg.R5LoVal, reg.Alg.R5HiVal, reg.Alg.R5ScaleVal,
		} {
			if vid != NoVal && int(vid) < nVals {
				usedInBody[vid] = true
			}
		}
	}
	if reg.Vec != nil {
		for _, sp := range reg.Vec.Splats {
			if sp.ScalarVal != NoVal {
				usedInBody[sp.ScalarVal] = true
			}
		}
		for _, p := range reg.Vec.Ptrs {
			usedInBody[p.ArrVal] = true
			if p.BaseOff != NoVal {
				usedInBody[p.BaseOff] = true
			}
		}
	}

	// Allocate pinned registers/spills for preheader values needed inside the body or loop control.
	// Always keep free GPRs and FP regs for body temporaries & emitter scratch!
	minBodyGPR := 3
	if reg.HasInnerWhile {
		minBodyGPR = 2
	} else if innerBlk != nil {
		minBodyGPR = 1
	} else if reg.Vec == nil && reg.Alg == nil && len(reg.Blocks) == 1 && !reg.HasInnerFor {
		minBodyGPR = 2
	}
	const minBodyFP = 3
	allocSpillOnly := func(isFP bool) (RegLoc, bool) {
		if nextSpill >= maxSpills {
			return RegLoc{}, false
		}
		sl := int8(nextSpill)
		nextSpill++
		return RegLoc{IsFP: isFP, Phys: -1, Spill: sl}, true
	}
	countFree := func(pinned []bool) int {
		n := 0
		for _, p := range pinned {
			if !p {
				n++
			}
		}
		return n
	}
	allocPre := func(isFP bool) (RegLoc, bool) {
		if isFP {
			if countFree(fpPinned) > minBodyFP {
				return allocPinned(true)
			}
		} else {
			if countFree(gprPinned) > minBodyGPR {
				return allocPinned(false)
			}
		}
		if nextSpill >= maxSpills {
			return RegLoc{}, false
		}
		sl := int8(nextSpill)
		nextSpill++
		return RegLoc{IsFP: isFP, Phys: -1, Spill: sl}, true
	}

	// For 2-level nested loops, allocate:
	//   (a) inner-block array bases (and inner-needed dynamic lengths)
	//   (b) hot non-inner LoopVars (varScore > 0, descending)
	//   (c) hot outer dynamic array lengths (arrLenScore > 0) for inner-block arrays
	//   (d) OpLoopCnt (below)
	//   (e) cold/exit-only LoopVars (varScore == 0, e.g. sum/maxflips/sign)
	if innerBlk != nil {
		for i := range reg.Preheader {
			in := &reg.Preheader[i]
			if in.Dead || res.ValLoc[in.ID].Phys >= 0 || res.ValLoc[in.ID].Spill >= 0 {
				continue
			}
			isArr := in.Op == OpGuardTableArr || in.Op == OpGuardCalleeUpvalArr || in.Op == OpGuardValArr
			if !isArr || !arrInInner[in.ID] {
				continue
			}
			loc, ok := allocPre(in.Type.IsFPReg())
			if !ok {
				return nil
			}
			res.ValLoc[in.ID] = loc
			if arrLenInInner[in.ID] && needsDynLen[in.ID] {
				lloc, ok := allocPre(false)
				if !ok {
					return nil
				}
				res.LenLoc[in.ID] = lloc
			}
		}
		var hotOuter, coldOuter []int
		for i := range reg.Vars {
			if varInInner[i] {
				continue
			}
			if varScore[i] > 0 {
				hotOuter = append(hotOuter, i)
			} else {
				coldOuter = append(coldOuter, i)
			}
		}
		sortVarOrder(hotOuter)
		for _, i := range hotOuter {
			loc, ok := allocPre(reg.Vars[i].Type.IsFPReg())
			if !ok {
				return nil
			}
			res.VarLoc[i] = loc
		}
		for i := range reg.Preheader {
			in := &reg.Preheader[i]
			if in.Dead {
				continue
			}
			isArr := in.Op == OpGuardTableArr || in.Op == OpGuardCalleeUpvalArr || in.Op == OpGuardValArr
			if isArr && arrInInner[in.ID] && arrLenScore[in.ID] > 0 && needsDynLen[in.ID] &&
				res.LenLoc[in.ID].Phys < 0 && res.LenLoc[in.ID].Spill < 0 {
				lloc, ok := allocPre(false)
				if !ok {
					return nil
				}
				res.LenLoc[in.ID] = lloc
			}
		}
		for _, i := range coldOuter {
			loc, ok := allocPre(reg.Vars[i].Type.IsFPReg())
			if !ok {
				return nil
			}
			res.VarLoc[i] = loc
		}
	}

	// LoopCnt & LoopStep: allocate first for single-level loops (after inner regs/arrays for nested loops).
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpLoopCnt:
			var loc RegLoc
			var ok bool
			if innerBlk != nil {
				loc, ok = allocPre(false)
			} else {
				loc, ok = allocPinned(false)
			}
			if !ok {
				return nil
			}
			res.ValLoc[in.ID] = loc
		case OpLoopStep:
			if !reg.HasConstStep {
				loc, ok := allocPre(false)
				if !ok {
					return nil
				}
				res.ValLoc[in.ID] = loc
			}
		}
	}

	// Alias preheader initializers that are used ONLY to initialize a single LoopVar
	// directly to that LoopVar's pinned location so they don't waste a second hardware
	// register or spill slot.
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead || res.ValLoc[in.ID].Phys >= 0 || res.ValLoc[in.ID].Spill >= 0 {
			continue
		}
		if usedInBody[in.ID] {
			continue
		}
		switch in.Op {
		case OpConstInt, OpConstFloat, OpConstBool,
			OpUnboxInt, OpUnboxFloat, OpUnboxNumFloat, OpUnboxBool, OpModI:
		default:
			continue
		}
		usedByPre := false
		for j := i + 1; j < len(reg.Preheader); j++ {
			pj := &reg.Preheader[j]
			if pj.Dead {
				continue
			}
			for k := uint8(0); k < pj.NumArgs; k++ {
				if pj.Args[k] == in.ID {
					usedByPre = true
				}
			}
		}
		if usedByPre {
			continue
		}
		initCount := 0
		initVar := -1
		for vi, lv := range reg.Vars {
			if !lv.IsForIdx && lv.InitVal == in.ID {
				initCount++
				initVar = vi
			}
		}
		if initCount == 1 && res.VarLoc[initVar].IsFP == in.Type.IsFPReg() {
			res.ValLoc[in.ID] = res.VarLoc[initVar]
		}
	}

	// Remaining preheader values used inside the body (or needed by OpGuardRange/Vars init).
	// Allocate hoisted array bases first (inner-loop arrays first for HasInnerFor), then invariants/constants,
	// ordered by body use frequency (arrScore) descending and never pinning preheader-only values in hardware regs.
	passes := []struct{ arr, innerOnly bool }{{true, false}, {false, false}}
	if arrInInner != nil {
		passes = []struct{ arr, innerOnly bool }{{true, true}, {true, false}, {false, true}, {false, false}}
	}
	preScore := func(in *Inst) int {
		if !usedInBody[in.ID] {
			return -1
		}
		s := arrScore[in.ID]
		// Demote small 32-bit OpConstInt that emitters fold into immediates behind live invariants.
		if in.Op == OpConstInt && in.ImmI >= -0x80000000 && in.ImmI <= 0x7fffffff {
			return 0
		}
		return s + 1
	}
	fpBeforeInvariants := countFree(fpPinned)
	for _, pass := range passes {
		var idxs []int
		for i := range reg.Preheader {
			in := &reg.Preheader[i]
			if in.Dead {
				continue
			}
			isArr := in.Op == OpGuardTableArr || in.Op == OpGuardCalleeUpvalArr || in.Op == OpGuardValArr
			if res.ValLoc[in.ID].Phys >= 0 || res.ValLoc[in.ID].Spill >= 0 {
				if isArr && pass.arr && needsDynLen[in.ID] && res.LenLoc[in.ID].Phys < 0 && res.LenLoc[in.ID].Spill < 0 {
					lloc, ok := allocPre(false)
					if !ok {
						return nil
					}
					res.LenLoc[in.ID] = lloc
				}
				continue
			}
			if in.Op == OpLoopIdx || in.Op == OpLoopCnt || in.Op == OpLoopStep ||
				in.Op == OpGuardRange || in.Op == OpGuardMaskBound || in.Op == OpGuardArrMinLen || in.Op == OpGuardArrGenericAllFloat || in.Op == OpGuardArrUniformShape || in.Op == OpGuardIntRange ||
				in.Op == OpGuardUpvalSqrt || in.Op == OpGuardUpvalAbs ||
				in.Op == OpGuardRegSqrt || in.Op == OpGuardRegAbs ||
				in.Op == OpGuardUpvalStrByte || in.Op == OpGuardUpvalStrSub || in.Op == OpGuardUpvalPCall || in.Op == OpGuardTabUpPCall || in.Op == OpGuardUpvalError ||
				in.Op == OpGuardRegStrByte || in.Op == OpGuardRegStrSub || in.Op == OpGuardRegPCall || in.Op == OpGuardRegError ||
				in.Op == OpGuardCalleeUpvalError || in.Op == OpGuardCalleeTabUpError ||
				in.Op == OpGuardStrLen ||
				in.Op == OpGuardProtoEpoch || in.Op == OpGuardICCalleeAbs ||
				in.Op == OpLoadArrLen {
				continue
			}
			if isArr != pass.arr {
				continue
			}
			if pass.innerOnly && !arrInInner[in.ID] {
				continue
			}
			idxs = append(idxs, i)
		}
		for a := 1; a < len(idxs); a++ {
			cur := idxs[a]
			cs := preScore(&reg.Preheader[cur])
			j := a - 1
			for j >= 0 && preScore(&reg.Preheader[idxs[j]]) < cs {
				idxs[j+1] = idxs[j]
				j--
			}
			idxs[j+1] = cur
		}
		for _, i := range idxs {
			in := &reg.Preheader[i]
			isArr := in.Op == OpGuardTableArr || in.Op == OpGuardCalleeUpvalArr || in.Op == OpGuardValArr
			// Preheader values only used by LoopVar InitVal don't need permanent slots unless also used in body
			// or by OpGuardRange.
			usedPre := false
			for j := i + 1; j < len(reg.Preheader); j++ {
				pj := &reg.Preheader[j]
				if pj.Dead {
					continue
				}
				for k := uint8(0); k < pj.NumArgs; k++ {
					if pj.Args[k] == in.ID {
						usedPre = true
					}
				}
			}
			for _, lv := range reg.Vars {
				if lv.InitVal == in.ID {
					usedPre = true
				}
			}
			if !usedInBody[in.ID] && !usedPre {
				continue
			}
			var loc RegLoc
			var ok bool
			if !usedInBody[in.ID] || (fpReserve > 0 && in.Type.IsFPReg() && countFree(fpPinned) <= fpReserve) {
				loc, ok = allocSpillOnly(in.Type.IsFPReg())
			} else {
				loc, ok = allocPre(in.Type.IsFPReg())
			}
			if !ok {
				return nil
			}
			res.ValLoc[in.ID] = loc
			if isArr && needsDynLen[in.ID] {
				var lloc RegLoc
				if arrLenScore[in.ID] == 0 {
					lloc, ok = allocSpillOnly(false)
				} else {
					lloc, ok = allocPre(false)
				}
				if !ok {
					return nil
				}
				res.LenLoc[in.ID] = lloc
			}
		}
	}

	// Allocate any deferred cold (varScore == 0) LoopVars from single-level loops.
	for i := range reg.Vars {
		if res.VarLoc[i].Phys >= 0 || res.VarLoc[i].Spill >= 0 {
			continue
		}
		var loc RegLoc
		var ok bool
		if reg.Vars[i].IsForIdx {
			loc, ok = allocPre(false)
		} else {
			loc, ok = allocSpillOnly(reg.Vars[i].Type.IsFPReg())
		}
		if !ok {
			return nil
		}
		res.VarLoc[i] = loc
	}

	// Also allocate OpLoadArrLen if used by OpGuardRange or body.
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead || in.Op != OpLoadArrLen {
			continue
		}
		if res.LenLoc[in.Args[0]].Phys >= 0 || res.LenLoc[in.Args[0]].Spill >= 0 {
			res.ValLoc[in.ID] = res.LenLoc[in.Args[0]]
			continue
		}
		// Only allocate if referenced in body or preheader.
		loc, ok := allocPre(false)
		if !ok {
			return nil
		}
		res.ValLoc[in.ID] = loc
		res.LenLoc[in.Args[0]] = loc
	}

	// 3. Per-block linear-scan allocation for body SSA temporaries using the remaining unpinned regs!
	preSpills := nextSpill
	peakFPSpills := 0
	for _, blk := range reg.Blocks {
		// Compute last use index within this block for each body-defined ValID.
		lastUse := make(map[ValID]int, len(blk.Insts))
		for idx := range blk.Insts {
			in := &blk.Insts[idx]
			if in.Dead {
				continue
			}
			for k := uint8(0); k < in.NumArgs; k++ {
				if a := in.Args[k]; a != NoVal {
					lastUse[a] = idx
				}
			}
		}
		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			lastUse[blk.Term.CondVal] = len(blk.Insts)
		}
		if blk.Term.BatchPollPC > 0 {
			if blk.Term.BatchPollCnt != NoVal {
				lastUse[blk.Term.BatchPollCnt] = len(blk.Insts)
			}
			if blk.Term.BatchPollLo != NoVal {
				lastUse[blk.Term.BatchPollLo] = len(blk.Insts)
			}
		}

		gprBusy := make([]bool, numGPR)
		copy(gprBusy, gprPinned)
		fpBusy := make([]bool, numFP)
		copy(fpBusy, fpPinned)
		spillBusy := make([]bool, maxSpills)
		for s := 0; s < preSpills && s < maxSpills; s++ {
			spillBusy[s] = true
		}
		allocSpill := func() (int8, bool) {
			for s := preSpills; s < maxSpills; s++ {
				if !spillBusy[s] {
					spillBusy[s] = true
					if s >= nextSpill {
						nextSpill = s + 1
					}
					return int8(s), true
				}
			}
			return -1, false
		}

		active := make(map[ValID]RegLoc, 8)
		freeDead := func(curIdx int) {
			for id, loc := range active {
				if lastUse[id] <= curIdx {
					if loc.Phys >= 0 {
						if loc.IsFP {
							fpBusy[loc.Phys] = false
						} else {
							gprBusy[loc.Phys] = false
						}
					} else if int(loc.Spill) >= preSpills && int(loc.Spill) < maxSpills {
						spillBusy[loc.Spill] = false
					}
					delete(active, id)
				}
			}
		}

		for idx := range blk.Insts {
			in := &blk.Insts[idx]
			if in.Dead {
				continue
			}
			// Release registers whose last use was strictly BEFORE this instruction (or at this instruction
			// after reading args; to keep emitter simple without dst==src clobber hazards on 2-addr ops,
			// free BEFORE allocating only for values whose lastUse < idx!).
			freeDead(idx - 1)

			// Side-effect-only instructions don't define a value.
			if in.Type == TUnknown || in.Op == OpSetVar || in.Op == OpStoreClosedInt || in.Op == OpGuardSlotTag || in.Op == OpGuardSlotCalleePro ||
				in.Op == OpGuardInnerPoll || in.Op == OpGuardDynamicRange || in.Op == OpGuardDynamicRangeLen || in.Op == OpGuardNotAlias ||
				in.Op == OpStoreArrInt || in.Op == OpStoreArrFlt || in.Op == OpStoreArrGenericFlt || in.Op == OpStoreArrBool ||
				in.Op == OpStoreSlotFloat || in.Op == OpStoreSlotInt || in.Op == OpGuardMetaNewIndexInc {
				continue
			}
			if in.Op == OpLoadArrLen && in.Args[0] != NoVal && (res.LenLoc[in.Args[0]].Phys >= 0 || res.LenLoc[in.Args[0]].Spill >= 0) {
				res.ValLoc[in.ID] = res.LenLoc[in.Args[0]]
				continue
			}
			// OpGetVar for a LoopVar: alias directly to the LoopVar's pinned RegLoc if the LoopVar is
			// not overwritten before this OpGetVar's last use! That eliminates redundant register copies!
			if in.Op == OpGetVar {
				vi := int(in.AuxIdx)
				lu := lastUse[in.ID]
				overwritten := false
				for j := idx + 1; j < lu && j < len(blk.Insts); j++ {
					if !blk.Insts[j].Dead && blk.Insts[j].Op == OpSetVar && int(blk.Insts[j].AuxIdx) == vi {
						overwritten = true
						break
					}
				}
				if !overwritten {
					res.ValLoc[in.ID] = res.VarLoc[vi]
					continue
				}
			}

			isFP := in.Type.IsFPReg()
			loc := RegLoc{IsFP: isFP, Phys: -1, Spill: -1}
			if isFP {
				// 1. SetVar destination coalescing: for pure FP arithmetic feeding a pinned FP LoopVar
				//    with no intervening reads/writes/deopts, write directly into VarLoc[dstVar].
				switch in.Op {
				case OpAddF, OpSubF, OpMulF, OpDivF, OpNegF, OpSqrtF, OpAbsF:
					lu := lastUse[in.ID]
					setIdx := -1
					dstVar := -1
					for j := idx + 1; j <= lu && j < len(blk.Insts); j++ {
						sj := &blk.Insts[j]
						if sj.Dead {
							continue
						}
						if sj.Op == OpSetVar && sj.Args[0] == in.ID {
							vi := int(sj.AuxIdx)
							if vi >= 0 && vi < len(res.VarLoc) && res.VarLoc[vi].IsFP && res.VarLoc[vi].Phys >= 0 {
								setIdx = j
								dstVar = vi
							}
							break
						}
					}
					if setIdx >= 0 {
						vr := res.VarLoc[dstVar]
						safe := true
						// (a) No earlier live value still needed after idx that lives in vr
						// (including OpGetVar(dstVar) or an earlier instruction coalesced into vr).
						for j := 0; j < idx; j++ {
							gj := &blk.Insts[j]
							if gj.Dead {
								continue
							}
							if gj.Op == OpGetVar && int(gj.AuxIdx) == dstVar && lastUse[gj.ID] > idx {
								safe = false
								break
							}
							if gj.ID != NoVal && int(gj.ID) < len(res.ValLoc) && res.ValLoc[gj.ID] == vr && lastUse[gj.ID] > idx {
								safe = false
								break
							}
						}
						// (b) No OpGetVar(dstVar) or deoptable op strictly between idx and setIdx.
						if safe {
							for j := idx + 1; j < setIdx; j++ {
								mj := &blk.Insts[j]
								if mj.Dead {
									continue
								}
								if mj.Op == OpGetVar && int(mj.AuxIdx) == dstVar {
									safe = false
									break
								}
								if canDeoptMidLoop(mj) {
									safe = false
									break
								}
							}
						}
						// (c) No other OpSetVar(dstVar) in (idx .. lu] (or anywhere after setIdx if lu extends past it).
						if safe {
							endCheck := lu
							if endCheck >= len(blk.Insts) {
								endCheck = len(blk.Insts) - 1
							}
							for j := idx + 1; j <= endCheck; j++ {
								if j == setIdx {
									continue
								}
								mj := &blk.Insts[j]
								if !mj.Dead && mj.Op == OpSetVar && int(mj.AuxIdx) == dstVar {
									safe = false
									break
								}
							}
						}
						// (d) Args[1..] must not alias vr unless identical to Args[0].
						if safe {
							for k := uint8(1); k < in.NumArgs; k++ {
								if a := in.Args[k]; a != NoVal && a != in.Args[0] && res.ValLoc[a] == vr {
									safe = false
									break
								}
							}
						}
						if safe {
							res.ValLoc[in.ID] = vr
							continue
						}
					}
					// 2. Two-address destructive FP coalescing: reuse Args[0]'s body temp FP register
					//    when Args[0] dies at idx, avoiding MOVSD dst, src before ADDSD/SUBSD/MULSD/DIVSD.
					if in.Args[0] != NoVal {
						if aLoc, ok := active[in.Args[0]]; ok && aLoc.IsFP && aLoc.Phys >= 0 && lastUse[in.Args[0]] == idx {
							aliasR := false
							for k := uint8(1); k < in.NumArgs; k++ {
								if a := in.Args[k]; a != NoVal && a != in.Args[0] && res.ValLoc[a] == aLoc {
									aliasR = true
									break
								}
							}
							if !aliasR {
								delete(active, in.Args[0])
								loc = aLoc
								res.ValLoc[in.ID] = loc
								if lastUse[in.ID] > idx {
									active[in.ID] = loc
								} else {
									fpBusy[loc.Phys] = false
								}
								continue
							}
						}
					}
				case OpSelectF:
					// Prefer reusing dying Args[1] (tF) when distinct from Args[2] (fF) so AMD64
					// writes in-place without an extra MOVAPD(d, tF).
					if in.NumArgs == 3 && in.Args[1] != NoVal && in.Args[1] != in.Args[2] {
						if aLoc, ok := active[in.Args[1]]; ok && aLoc.IsFP && aLoc.Phys >= 0 && lastUse[in.Args[1]] == idx && res.ValLoc[in.Args[2]] != aLoc {
							delete(active, in.Args[1])
							loc = aLoc
							res.ValLoc[in.ID] = loc
							if lastUse[in.ID] > idx {
								active[in.ID] = loc
							} else {
								fpBusy[loc.Phys] = false
							}
							continue
						}
					}
				}
				for r := 0; r < numFP; r++ {
					if !fpBusy[r] {
						fpBusy[r] = true
						loc.Phys = int8(r)
						break
					}
				}
			} else {
				// 1. SetVar destination coalescing for GPR OpSelectI: both AMD64 (CMOVQ via RAX)
				//    and ARM64 (CSEL) read all 3 inputs before writing loc, so writing directly
				//    into a pinned GPR LoopVar avoids spills and extra MOVs.
				if in.Op == OpSelectI {
					lu := lastUse[in.ID]
					setIdx := -1
					dstVar := -1
					for j := idx + 1; j <= lu && j < len(blk.Insts); j++ {
						sj := &blk.Insts[j]
						if sj.Dead {
							continue
						}
						if sj.Op == OpSetVar && sj.Args[0] == in.ID {
							vi := int(sj.AuxIdx)
							if vi >= 0 && vi < len(res.VarLoc) && !res.VarLoc[vi].IsFP && res.VarLoc[vi].Phys >= 0 {
								setIdx = j
								dstVar = vi
							}
							break
						}
					}
					if setIdx >= 0 {
						vr := res.VarLoc[dstVar]
						safe := true
						for j := 0; j < idx; j++ {
							gj := &blk.Insts[j]
							if gj.Dead || gj.ID == NoVal {
								continue
							}
							if res.ValLoc[gj.ID] == vr && lastUse[gj.ID] > idx {
								safe = false
								break
							}
						}
						if safe {
							for j := idx + 1; j < setIdx; j++ {
								mj := &blk.Insts[j]
								if mj.Dead {
									continue
								}
								if mj.Op == OpGetVar && int(mj.AuxIdx) == dstVar {
									safe = false
									break
								}
								if canDeoptMidLoop(mj) {
									safe = false
									break
								}
							}
						}
						if safe {
							endCheck := lu
							if endCheck >= len(blk.Insts) {
								endCheck = len(blk.Insts) - 1
							}
							for j := idx + 1; j <= endCheck; j++ {
								if j == setIdx {
									continue
								}
								mj := &blk.Insts[j]
								if !mj.Dead && mj.Op == OpSetVar && int(mj.AuxIdx) == dstVar {
									safe = false
									break
								}
							}
						}
						if safe {
							res.ValLoc[in.ID] = vr
							continue
						}
					}
				}
				// 2. Dead-input GPR reuse for ops that read all operands before writing loc:
				//    reusing a dying input GPR avoids spills and enables in-place CMOVQ for OpSelectI.
				switch in.Op {
				case OpSelectI:
					reused := false
					for _, k := range []uint8{1, 2, 0} {
						if k >= in.NumArgs {
							continue
						}
						a := in.Args[k]
						if a == NoVal {
							continue
						}
						if aLoc, ok := active[a]; ok && !aLoc.IsFP && aLoc.Phys >= 0 && lastUse[a] == idx {
							delete(active, a)
							loc = aLoc
							res.ValLoc[in.ID] = loc
							if lastUse[in.ID] > idx {
								active[in.ID] = loc
							} else {
								gprBusy[loc.Phys] = false
							}
							reused = true
							break
						}
					}
					if reused {
						continue
					}
				case OpCmpI, OpGuardShape, OpAddIImm, OpAddI, OpSubI, OpMulI, OpAndI, OpOrI, OpXorI, OpLoadArrInt, OpSarI, OpShrI, OpShlI, OpNegI, OpBNotI:
					reused := false
					for k := uint8(0); k < in.NumArgs; k++ {
						a := in.Args[k]
						if a == NoVal {
							continue
						}
						if aLoc, ok := active[a]; ok && !aLoc.IsFP && aLoc.Phys >= 0 && lastUse[a] == idx {
							delete(active, a)
							loc = aLoc
							res.ValLoc[in.ID] = loc
							if lastUse[in.ID] > idx {
								active[in.ID] = loc
							} else {
								gprBusy[loc.Phys] = false
							}
							reused = true
							break
						}
					}
					if reused {
						continue
					}
				}
				for r := 0; r < numGPR; r++ {
					if !gprBusy[r] {
						gprBusy[r] = true
						loc.Phys = int8(r)
						break
					}
				}
			}
			if loc.Phys < 0 {
				if isFP && fpReserve == 0 {
					// Simultaneously spilled temporaries estimate the additional
					// registers required. Never charge integer spills to this budget.
					live := 1
					for _, l := range active {
						if l.IsFP && l.Spill >= 0 {
							live++
						}
					}
					if live > peakFPSpills {
						peakFPSpills = live
					}
				}
				sl, ok := allocSpill()
				if !ok {
					return nil
				}
				loc.Spill = sl
			}
			res.ValLoc[in.ID] = loc
			if in.Op == OpGuardValArr && needsDynLen[in.ID] {
				lloc := RegLoc{IsFP: false, Phys: -1, Spill: -1}
				for r := 0; r < numGPR; r++ {
					if !gprBusy[r] {
						gprBusy[r] = true
						lloc.Phys = int8(r)
						break
					}
				}
				if lloc.Phys < 0 {
					sl, ok := allocSpill()
					if !ok {
						return nil
					}
					lloc.Spill = sl
				}
				res.LenLoc[in.ID] = lloc
			}
			if lastUse[in.ID] > idx {
				active[in.ID] = loc
			} else if loc.Phys >= 0 {
				// Unused or immediately dead: free right away.
				if loc.IsFP {
					fpBusy[loc.Phys] = false
				} else {
					gprBusy[loc.Phys] = false
				}
			}
		}
	}

	res.UsedSpills = nextSpill
	if peakFPSpills > 0 {
		if free := countFree(fpPinned); free < fpBeforeInvariants {
			// One bounded retry, only under actual FP pressure. arrScore includes
			// frequency-weighted operand uses for both the preheader and the body.
			// Compare reloads, conservatively ignoring stores saved in the body.
			alt := allocateRegisters(reg, numGPR, numFP, maxSpills, free+peakFPSpills)
			if alt != nil {
				saved := 0
				for id, loc := range res.ValLoc {
					if loc.IsFP && loc.Spill != alt.ValLoc[id].Spill {
						if loc.Spill >= 0 {
							saved += arrScore[id]
						}
						if alt.ValLoc[id].Spill >= 0 {
							saved -= arrScore[id]
						}
					}
				}
				if saved > 0 {
					return alt
				}
			}
		}
	}
	return res
}
