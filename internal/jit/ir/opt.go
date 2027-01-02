package ir

import (
	"math"
	"math/bits"
)

// OptimizeRegion runs loop-level SSA optimizations on reg in place:
//  1. Preheader constant deduplication (CSE on preheader constants/guards)
//  2. Per-block pure expression & alias-safe array/slot load CSE
//  3. Bounds-check elimination (BCE) via hoisted preheader OpGuardRange for counted for loops
//  4. Dead-code elimination (DCE) across body blocks and preheader
//  5. Deopt-safety verification & non-aliasing LoadSlot hoisting (guarantees every mid-loop
//     deopt occurs before any state mutation in the current iteration so baseline replay at
//     BodyPC is 100% exact).
//
// Returns false if a mid-loop deoptable op cannot be proven to precede all mutations.
func OptimizeRegion(reg *LoopRegion) bool {
	return OptimizeRegionWithConfig(reg, AlgDefault, nil)
}

// OptimizeRegionWithConfig runs loop-level SSA optimizations followed by the decoupled
// algorithmic optimization pass using the caller-provided rule flags and telemetry sink.
func OptimizeRegionWithConfig(reg *LoopRegion, algFlags AlgFlags, algSink *AlgReport) bool {
	if reg == nil {
		return false
	}
	dedupPreheader(reg)
	runStrengthReduce(reg)
	runBlockCSE(reg)
	runLocalBCE(reg)
	runDominatedStoreAndInnerWhileBCE(reg)
	runLICM(reg)
	hoistInvariantFieldGuards(reg)
	runBCE(reg)
	runSuperopt(reg)
	if !reg.PreciseDeopt {
		if rs := runRelOpt(reg); rs.CmpsFolded > 0 || rs.BranchesEliminated > 0 {
			runSuperopt(reg)
		}
	}
	runStrByteBCE(reg)
	runDCE(reg)
	if runNewTableSmallSRA(reg) {
		runDCE(reg)
	}
	elimDeadLoopVars(reg)
	foldExitOnlyBoolFlag(reg)
	runDCE(reg)
	detectBoundedInnerWhile(reg)
	runUniformShapeBCE(reg)
	runUniformClosureBCE(reg)
	runInnerForBCE(reg)
	if !verifyOrHoistDeoptSafety(reg) {
		return false
	}
	markWrittenShapes(reg)
	detectInnerRowVec(reg)
	detectInnerGatherDot(reg)
	detectInnerRowSOR(reg)
	AnalyzeAlgPlan(reg, algFlags, algSink)
	if reg.Alg == nil && reg.Vec == nil && reg.InnerRowVec == nil && reg.InnerGatherDot == nil && reg.InnerRowSOR == nil {
		promoteClosedUpvals(reg)
		if ifConvertPureDiamonds(reg) {
			elimDeadLoopVars(reg)
			runDCE(reg)
		}
		sinkSelectCmps(reg)
		if hoistInnerWhileInvariantSlots(reg) {
			elimDeadLoopVars(reg)
			runDCE(reg)
		}
		runUniformDynShapeBCE(reg)
		if strengthReduceIdxMod(reg) {
			runDCE(reg)
		}
		detectBinarySearchInnerWhile(reg)
		detectSeqAppend(reg)
		detectTailPeelBCE(reg)
		runInnerForUnroll2(reg)
	}
	return true
}

// runUniformDynShapeBCE hoists per-iteration table-array bounds/tag checks, dynamic
// 1-way or 2-way shape guards (OpGuardShapeDyn / OpCmpShapeDyn), and integer slot tag
// checks into a single preheader OpGuardArrUniformShape scan.
func runUniformDynShapeBCE(reg *LoopRegion) {
	if reg == nil || reg.Kind != LoopForInt || len(reg.Blocks) == 0 {
		return
	}
	hasSelfShape := false
	hasGenArr := false
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		if in.Op == OpGuardSelfShape {
			hasSelfShape = true
		} else if in.Op == OpGuardTableArr && in.Type == TArrGeneric {
			hasGenArr = true
		}
	}
	if !hasSelfShape || !hasGenArr {
		return
	}
	// Reject any loop that mutates arrays, writes float slots, allocates/mutates shapes,
	// or writes closed upvalues so uniform shapes and tagInt slots remain invariant.
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable,
				OpStoreSlotFloat, OpNewTableSmall, OpGuardMetaNewIndexInc, OpGuardMetaIndexLeaf, OpStoreClosedInt:
				return
			}
		}
	}
	idxVar := -1
	for vi, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = vi
			break
		}
	}
	preArr := make(map[ValID]bool, 4)
	preSelfShape := make(map[ValID]bool, 4)
	preConst := make(map[ValID]int64, 8)
	preRange := make(map[ValID]bool, 4)
	var arrOrder []ValID
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpGuardTableArr:
			if in.Type == TArrGeneric {
				preArr[in.ID] = true
				arrOrder = append(arrOrder, in.ID)
			}
		case OpGuardSelfShape:
			preSelfShape[in.ID] = true
		case OpConstInt:
			preConst[in.ID] = in.ImmI
		case OpGuardRange:
			if in.NumArgs == 1 && in.ImmI == 0 && in.ImmI2 == 0 {
				preRange[in.Args[0]] = true
			}
		}
	}
	if len(arrOrder) == 0 || len(preSelfShape) == 0 {
		return
	}
	predCount := make([]int, len(reg.Blocks))
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		switch blk.Term.Kind {
		case TermJump:
			if blk.Term.Succ[0] >= 0 && blk.Term.Succ[0] < len(predCount) {
				predCount[blk.Term.Succ[0]]++
			}
		case TermCondBr:
			for s := 0; s < 2; s++ {
				if blk.Term.Succ[s] >= 0 && blk.Term.Succ[s] < len(predCount) {
					predCount[blk.Term.Succ[s]]++
				}
			}
		}
	}

	for _, arrVal := range arrOrder {
		var loads []*Inst
		var maxNeedLen int64
		tblFromArr := make(map[ValID]bool, 4)
		varFromArr := make(map[int]bool, 2)
		loadsOK := true
		for _, blk := range reg.Blocks {
			if blk == nil {
				continue
			}
			def := make(map[ValID]*Inst, len(blk.Insts))
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				def[in.ID] = in
				if in.Op != OpLoadArrTable || in.Args[0] != arrVal {
					continue
				}
				idxDef := def[in.Args[1]]
				bounded := false
				if idxDef != nil && idxDef.Op == OpGetVar && int(idxDef.AuxIdx) == idxVar && preRange[arrVal] {
					bounded = true
				} else if idxDef != nil {
					var baseVal ValID
					var addConst int64
					if idxDef.Op == OpAddIImm {
						baseVal = idxDef.Args[0]
						addConst = idxDef.ImmI
					} else if idxDef.Op == OpAddI {
						if c, ok := preConst[idxDef.Args[1]]; ok {
							baseVal = idxDef.Args[0]
							addConst = c
						} else if bd := def[idxDef.Args[1]]; bd != nil && bd.Op == OpConstInt {
							baseVal = idxDef.Args[0]
							addConst = bd.ImmI
						}
					}
					if addConst == 1 && baseVal != NoVal {
						if bd := def[baseVal]; bd != nil {
							if bd.Op == OpModI && bd.NumArgs == 2 {
								k, ok := preConst[bd.Args[1]]
								if !ok {
									if kd := def[bd.Args[1]]; kd != nil && kd.Op == OpConstInt {
										k, ok = kd.ImmI, true
									}
								}
								if ok && k >= 2 && k <= 512 {
									if k > maxNeedLen {
										maxNeedLen = k
									}
									bounded = true
								}
							} else if bd.Op == OpAndI && bd.NumArgs == 2 {
								m, ok := preConst[bd.Args[1]]
								if !ok {
									if md := def[bd.Args[1]]; md != nil && md.Op == OpConstInt {
										m, ok = md.ImmI, true
									}
								}
								if ok && m >= 1 && m < 512 {
									if m+1 > maxNeedLen {
										maxNeedLen = m + 1
									}
									bounded = true
								}
							}
						}
					}
				}
				if !bounded {
					loadsOK = false
					break
				}
				loads = append(loads, in)
				tblFromArr[in.ID] = true
			}
			if !loadsOK {
				break
			}
		}
		if !loadsOK || len(loads) == 0 {
			continue
		}
		// Determine which TTable LoopVars are unconditionally initialized in block 0 before any read
		// (or are Synthetic+ZeroInit temps), and check that EVERY write across all blocks comes from tblFromArr.
		defBeforeReadBlk0 := make([]bool, len(reg.Vars))
		if len(reg.Blocks) > 0 && reg.Blocks[0] != nil {
			readSeen := make([]bool, len(reg.Vars))
			for i := range reg.Blocks[0].Insts {
				in := &reg.Blocks[0].Insts[i]
				if in.Dead {
					continue
				}
				if in.Op == OpGetVar {
					vi := int(in.AuxIdx)
					if vi >= 0 && vi < len(reg.Vars) && !defBeforeReadBlk0[vi] {
						readSeen[vi] = true
					}
				} else if in.Op == OpSetVar {
					vi := int(in.AuxIdx)
					if vi >= 0 && vi < len(reg.Vars) && !readSeen[vi] {
						defBeforeReadBlk0[vi] = true
					}
				}
			}
		}
		for pass := 0; pass < 3; pass++ {
			changed := false
			hasWrite := make([]bool, len(reg.Vars))
			allFromArr := make([]bool, len(reg.Vars))
			for vi := range allFromArr {
				allFromArr[vi] = true
			}
			for _, blk := range reg.Blocks {
				if blk == nil {
					continue
				}
				for i := range blk.Insts {
					in := &blk.Insts[i]
					if in.Dead || in.Op != OpSetVar {
						continue
					}
					vi := int(in.AuxIdx)
					if vi < 0 || vi >= len(reg.Vars) || reg.Vars[vi].Type != TTable {
						continue
					}
					hasWrite[vi] = true
					if !tblFromArr[in.Args[0]] {
						allFromArr[vi] = false
					}
				}
			}
			for vi := range reg.Vars {
				if reg.Vars[vi].Type != TTable || !hasWrite[vi] || !allFromArr[vi] {
					continue
				}
				if !defBeforeReadBlk0[vi] && !(reg.Vars[vi].Synthetic && reg.Vars[vi].ZeroInit) {
					continue
				}
				if !varFromArr[vi] {
					varFromArr[vi] = true
					changed = true
				}
			}
			for _, blk := range reg.Blocks {
				if blk == nil {
					continue
				}
				for i := range blk.Insts {
					in := &blk.Insts[i]
					if !in.Dead && in.Op == OpGetVar && varFromArr[int(in.AuxIdx)] {
						if !tblFromArr[in.ID] {
							tblFromArr[in.ID] = true
							changed = true
						}
					}
				}
			}
			if !changed {
				break
			}
		}
		var shapes []ValID
		var guards []*Inst
		var cmps []*Inst
		var cmpBlk *Block
		needNoMeta := false
		guardsOK := true
		addShape := func(sv ValID) int {
			if !preSelfShape[sv] {
				return -1
			}
			for si, existing := range shapes {
				if existing == sv {
					return si
				}
			}
			if len(shapes) >= 2 {
				return -1
			}
			shapes = append(shapes, sv)
			return len(shapes) - 1
		}
		for _, blk := range reg.Blocks {
			if blk == nil {
				continue
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead || !tblFromArr[in.Args[0]] {
					continue
				}
				switch in.Op {
				case OpGuardShapeDyn:
					if addShape(in.Args[1]) < 0 {
						guardsOK = false
						break
					}
					if in.ImmI != 0 {
						needNoMeta = true
					}
					guards = append(guards, in)
				case OpCmpShapeDyn:
					if addShape(in.Args[1]) < 0 {
						guardsOK = false
						break
					}
					cmps = append(cmps, in)
					if blk.Term.Kind == TermCondBr && blk.Term.CondVal == in.ID {
						cmpBlk = blk
					}
				case OpGuardShape:
					guardsOK = false
				}
				if !guardsOK {
					break
				}
			}
			if !guardsOK {
				break
			}
		}
		if !guardsOK || len(guards) == 0 || len(shapes) == 0 || len(shapes) > 2 {
			continue
		}
		if len(shapes) == 2 {
			if len(cmps) != 1 || cmpBlk == nil || cmpBlk.Term.Kind != TermCondBr {
				continue
			}
			b1, b2 := cmpBlk.Term.Succ[0], cmpBlk.Term.Succ[1]
			if b1 < 0 || b1 >= len(predCount) || b2 < 0 || b2 >= len(predCount) ||
				b1 == b2 || predCount[b1] != 1 || predCount[b2] != 1 {
				continue
			}
			sTrue := cmps[0].Args[1]
			sFalse := shapes[0]
			if sFalse == sTrue {
				sFalse = shapes[1]
			}
			shapes[0], shapes[1] = sTrue, sFalse
			// Track which ValIDs/LoopVars carry the exact table tested by cmps[0].Args[0]
			// into b1/b2 with no intervening overwrite.
			cmpTbl := cmps[0].Args[0]
			holdsCmpTbl := make(map[int]bool, 2)
			seenCmp := false
			for i := range cmpBlk.Insts {
				in := &cmpBlk.Insts[i]
				if in.Dead {
					continue
				}
				if in.ID == cmpTbl && in.Op == OpGetVar && varFromArr[int(in.AuxIdx)] {
					holdsCmpTbl[int(in.AuxIdx)] = true
				}
				if in.Op == OpSetVar {
					vi := int(in.AuxIdx)
					if varFromArr[vi] {
						if !seenCmp && in.Args[0] == cmpTbl {
							holdsCmpTbl[vi] = true
						} else {
							delete(holdsCmpTbl, vi)
						}
					}
				}
				if in.ID == cmps[0].ID {
					seenCmp = true
				}
			}
			guardSet := make(map[*Inst]bool, len(guards))
			for _, g := range guards {
				guardSet[g] = true
			}
			matchedGuards := 0
			diamondOK := true
			checkBranch := func(bid int, wantShape ValID) {
				tb := reg.Blocks[bid]
				if tb == nil {
					diamondOK = false
					return
				}
				clobbered := make(map[int]bool, 2)
				sameAsCmp := make(map[ValID]bool, 4)
				sameAsCmp[cmpTbl] = true
				for i := range tb.Insts {
					in := &tb.Insts[i]
					if in.Dead {
						continue
					}
					if in.Op == OpSetVar {
						clobbered[int(in.AuxIdx)] = true
					} else if in.Op == OpGetVar {
						vi := int(in.AuxIdx)
						if holdsCmpTbl[vi] && !clobbered[vi] {
							sameAsCmp[in.ID] = true
						}
					}
					if guardSet[in] {
						if in.Args[1] != wantShape || !sameAsCmp[in.Args[0]] {
							diamondOK = false
							return
						}
						matchedGuards++
					}
				}
			}
			checkBranch(b1, sTrue)
			if diamondOK {
				checkBranch(b2, sFalse)
			}
			if !diamondOK || matchedGuards != len(guards) {
				continue
			}
		}
		guardShapeIdx := make(map[ValID]int, len(guards))
		for _, g := range guards {
			if g.Args[1] == shapes[0] {
				guardShapeIdx[g.ID] = 0
			} else {
				guardShapeIdx[g.ID] = 1
			}
		}
		var intMask [2]uint32
		slotBCEOK := [2]bool{true, true}
		var slotInsts []*Inst
		var slotInstShape []int
		for _, blk := range reg.Blocks {
			if blk == nil {
				continue
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead || in.NumArgs == 0 {
					continue
				}
				si, ok := guardShapeIdx[in.Args[0]]
				if !ok {
					continue
				}
				switch in.Op {
				case OpLoadSlotInt, OpStoreSlotInt:
					if in.AuxIdx < 0 || in.AuxIdx >= 32 {
						slotBCEOK[si] = false
					} else {
						intMask[si] |= 1 << uint(in.AuxIdx)
						slotInsts = append(slotInsts, in)
						slotInstShape = append(slotInstShape, si)
					}
				case OpLoadSlotFloat, OpLoadSlotNumFloat, OpStoreSlotFloat, OpLoadSlotTable, OpGuardSlotTag:
					slotBCEOK[si] = false
				}
			}
		}
		for si := 0; si < 2; si++ {
			if !slotBCEOK[si] {
				intMask[si] = 0
			}
		}
		if maxNeedLen > 0 {
			reg.Preheader = append(reg.Preheader, Inst{
				ID:       reg.newVal(),
				Op:       OpGuardArrMinLen,
				Type:     TUnknown,
				Args:     [3]ValID{arrVal, NoVal, NoVal},
				NumArgs:  1,
				UpvalIdx: -1,
				ImmI:     maxNeedLen,
			})
		}
		var flags int64 = 2 // tagInt for slot tag checks
		if needNoMeta {
			flags |= 1
		}
		args := [3]ValID{arrVal, shapes[0], NoVal}
		numArgs := uint8(2)
		immU := uint64(intMask[0])
		if len(shapes) == 2 {
			args[2] = shapes[1]
			numArgs = 3
			immU = uint64(intMask[0]) | (uint64(intMask[1]) << 32)
		}
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       reg.newVal(),
			Op:       OpGuardArrUniformShape,
			Type:     TUnknown,
			Args:     args,
			NumArgs:  numArgs,
			UpvalIdx: -1,
			ImmI:     flags,
			ImmI2:    512,
			ImmU:     immU,
		})
		for _, ld := range loads {
			ld.BCE = true
		}
		for _, cmp := range cmps {
			cmp.BCE = true
		}
		for _, g := range guards {
			g.BCE = true
		}
		for idxS, siInst := range slotInsts {
			si := slotInstShape[idxS]
			if slotBCEOK[si] && (intMask[si]&(1<<uint(siInst.AuxIdx))) != 0 {
				siInst.BCE = true
			}
		}
	}
}

// strengthReduceIdxMod replaces loop-index modulo `idx % K` (for constant step == 1 and
// non-power-of-2 K in [3, 2^31-1]) with a synthetic wrap-around counter initialized in the
// preheader (`start % K`) and incremented at each TermBackedge (`r = (r+1 == K) ? 0 : r+1`).
func strengthReduceIdxMod(reg *LoopRegion) bool {
	if reg == nil || reg.Kind != LoopForInt || !reg.HasConstStep || reg.ConstStep != 1 ||
		reg.HasInnerFor || reg.HasInnerWhile || len(reg.Blocks) == 0 {
		return false
	}
	idxVar := -1
	for vi, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = vi
			break
		}
	}
	if idxVar < 0 {
		return false
	}
	loopIdxID := NoVal
	preConst := make(map[ValID]int64, 8)
	constByVal := make(map[int64]ValID, 8)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		if in.Op == OpLoopIdx {
			loopIdxID = in.ID
		} else if in.Op == OpConstInt {
			preConst[in.ID] = in.ImmI
			if _, ok := constByVal[in.ImmI]; !ok {
				constByVal[in.ImmI] = in.ID
			}
		}
	}
	if loopIdxID == NoVal {
		return false
	}
	hasLoopBack := false
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		if blk.Term.Kind == TermBackedge {
			hasLoopBack = true
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == idxVar {
				return false
			}
		}
	}
	if !hasLoopBack {
		return false
	}
	type modSite struct {
		inst *Inst
		k    int64
	}
	var sites []modSite
	var mods []int64
	seenK := make(map[int64]bool, 4)
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		idxGet := make(map[ValID]bool, 4)
		blkConst := make(map[ValID]int64, 4)
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op == OpGetVar && int(in.AuxIdx) == idxVar {
				idxGet[in.ID] = true
			} else if in.Op == OpConstInt {
				blkConst[in.ID] = in.ImmI
			} else if in.Op == OpModI && in.NumArgs == 2 && idxGet[in.Args[0]] {
				k, ok := preConst[in.Args[1]]
				if !ok {
					k, ok = blkConst[in.Args[1]]
				}
				if ok && k >= 3 && k <= 0x7fffffff && (k&(k-1)) != 0 {
					if !seenK[k] {
						if len(mods) >= 2 {
							continue
						}
						seenK[k] = true
						mods = append(mods, k)
					}
					sites = append(sites, modSite{inst: in, k: k})
				}
			}
		}
	}
	if len(mods) == 0 {
		return false
	}
	ensureConst := func(v int64) ValID {
		if id, ok := constByVal[v]; ok {
			return id
		}
		id := reg.NextVal
		reg.NextVal++
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpConstInt,
			Type:     TInt,
			ImmI:     v,
			UpvalIdx: -1,
		})
		constByVal[v] = id
		return id
	}
	const0 := ensureConst(0)
	varByK := make(map[int64]int, len(mods))
	constKByK := make(map[int64]ValID, len(mods))
	for _, k := range mods {
		constKByK[k] = ensureConst(k)
		initID := reg.NextVal
		reg.NextVal++
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       initID,
			Op:       OpModI,
			Type:     TInt,
			Args:     [3]ValID{loopIdxID, NoVal, NoVal},
			NumArgs:  1,
			ImmI:     k,
			UpvalIdx: -1,
		})
		rVar := len(reg.Vars)
		reg.Vars = append(reg.Vars, LoopVar{
			Type:      TInt,
			InitVal:   initID,
			Written:   true,
			LiveOut:   false,
			Synthetic: true,
		})
		varByK[k] = rVar
	}
	for _, s := range sites {
		in := s.inst
		in.Op = OpGetVar
		in.Args = [3]ValID{NoVal, NoVal, NoVal}
		in.NumArgs = 0
		in.AuxIdx = int32(varByK[s.k])
	}
	for _, blk := range reg.Blocks {
		if blk == nil || blk.Term.Kind != TermBackedge {
			continue
		}
		for _, k := range mods {
			rVar := varByK[k]
			cK := constKByK[k]
			curID := reg.NextVal
			reg.NextVal++
			nxtID := reg.NextVal
			reg.NextVal++
			eqID := reg.NextVal
			reg.NextVal++
			selID := reg.NextVal
			reg.NextVal++
			setID := reg.NextVal
			reg.NextVal++
			blk.Insts = append(blk.Insts,
				Inst{ID: curID, Op: OpGetVar, Type: TInt, AuxIdx: int32(rVar), UpvalIdx: -1},
				Inst{ID: nxtID, Op: OpAddIImm, Type: TInt, Args: [3]ValID{curID, NoVal, NoVal}, NumArgs: 1, ImmI: 1, UpvalIdx: -1},
				Inst{ID: eqID, Op: OpCmpI, Type: TBool, Args: [3]ValID{nxtID, cK, NoVal}, NumArgs: 2, AuxCond: CmpEQ, UpvalIdx: -1},
				Inst{ID: selID, Op: OpSelectI, Type: TInt, Args: [3]ValID{eqID, const0, nxtID}, NumArgs: 3, UpvalIdx: -1},
				Inst{ID: setID, Op: OpSetVar, Type: TInt, Args: [3]ValID{selID, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(rVar), UpvalIdx: -1},
			)
		}
	}
	return true
}

// runUniformClosureBCE hoists a small (<=32) read-only monomorphic-proto closure array's
// closed/open integer upvalues (1..2 upvalues) into a flat preheader cache on jitExecCtx,
// replacing per-iteration closure/upvalue pointer chasing with a single indexed load.
func runUniformClosureBCE(reg *LoopRegion) {
	if reg == nil || len(reg.Blocks) == 0 {
		return
	}
	// Require zero memory/upvalue mutations anywhere in the loop body so cached upvalues stay exact.
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpStoreClosedInt, OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool,
				OpStoreArrTable, OpStoreSlotFloat, OpStoreSlotInt, OpGuardMetaNewIndexInc, OpNewTableSmall:
				return
			}
		}
	}
	preArr := make(map[ValID]bool, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpGuardTableArr && in.Type == TArrGeneric {
			preArr[in.ID] = true
		}
	}
	if len(preArr) == 0 {
		return
	}
	var clLoad *Inst
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.Op != OpLoadArrClosure {
				continue
			}
			if clLoad != nil || in.ImmI == 0 || !preArr[in.Args[0]] {
				return
			}
			clLoad = in
		}
	}
	if clLoad == nil {
		return
	}
	// Verify every use of clLoad is OpGuardCalleeClosedInt with AuxIdx in {0,1},
	// and every use of those guards is OpLoadClosedInt.
	uvGuards := make(map[ValID]*Inst, 2)
	var touchedMask uint64
	maxUV := int32(-1)
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			for k := uint8(0); k < in.NumArgs; k++ {
				if in.Args[k] == clLoad.ID {
					if in.Op != OpGuardCalleeClosedInt || k != 0 || in.AuxIdx < 0 || in.AuxIdx > 1 {
						return
					}
					uvGuards[in.ID] = in
					touchedMask = in.ImmU
					if in.AuxIdx > maxUV {
						maxUV = in.AuxIdx
					}
				}
			}
		}
	}
	if len(uvGuards) == 0 || maxUV < 0 {
		return
	}
	var loads []*Inst
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			for k := uint8(0); k < in.NumArgs; k++ {
				if _, isUV := uvGuards[in.Args[k]]; isUV {
					if in.Op != OpLoadClosedInt || k != 0 {
						return
					}
					loads = append(loads, in)
				}
			}
		}
	}
	if len(loads) == 0 {
		return
	}
	reg.Preheader = append(reg.Preheader, Inst{
		ID:       reg.newVal(),
		Op:       OpGuardArrUniformClosure,
		Type:     TInt,
		Args:     [3]ValID{clLoad.Args[0], NoVal, NoVal},
		NumArgs:  1,
		UpvalIdx: -1,
		AuxU32:   clLoad.AuxU32,
		AuxIdx:   maxUV + 1,
		ImmU:     touchedMask,
		ImmI2:    32,
		DeoptPC:  clLoad.DeoptPC,
	})
	for _, ld := range loads {
		ug := uvGuards[ld.Args[0]]
		ld.Op = OpLoadUniformClosureUV
		ld.Args = [3]ValID{clLoad.Args[0], clLoad.Args[1], NoVal}
		ld.NumArgs = 2
		ld.AuxIdx = ug.AuxIdx
		ld.BCE = clLoad.BCE
	}
	for _, ug := range uvGuards {
		ug.Dead = true
	}
	clLoad.Dead = true
}

// detectSeqAppend recognizes single-block step-+1 counted LoopForInt loops that
// sequentially append/fill a single dense typed array `a[i + Delta] = expr` with
// zero reads of `a` and zero mid-loop deopts, allowing Tier-2 to run directly up
// to `arrCap` and commit `tbl.arrLen` on exit/poll instead of ping-ponging to Tier-1.
func detectSeqAppend(reg *LoopRegion) {
	if reg == nil || reg.Kind != LoopForInt || len(reg.Blocks) != 1 ||
		reg.HasInnerFor || reg.HasInnerWhile || !reg.HasConstStep || reg.ConstStep != 1 {
		return
	}
	blk := reg.Blocks[0]
	if blk.Term.Kind != TermBackedge {
		return
	}
	var store *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpStoreArrInt, OpStoreArrFlt, OpStoreArrBool:
			if store != nil {
				return
			}
			store = in
		case OpStoreArrGenericFlt, OpStoreArrTable, OpStoreSlotFloat, OpStoreSlotInt,
			OpStoreClosedInt, OpNewTableSmall, OpGuardMetaNewIndexInc:
			return
		default:
			if canDeoptMidLoop(in) {
				return
			}
		}
	}
	if store == nil || !store.BCE {
		return
	}
	arrV := store.Args[0]
	idxV := store.Args[1]
	af, ok := reg.Affine[idxV]
	if !ok || !af.Valid || af.BaseOff != NoVal || af.Delta < -16 || af.Delta > 16 {
		return
	}
	// Ensure no load in the body reads arrV (so we never read an unwritten slot or stale arrLen).
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV:
			if in.Args[0] == arrV {
				return
			}
		}
	}
	// Require arrV to come from a typed OpGuardTableArr and have exactly one matching
	// OpGuardRange(arrV, Delta, Delta) in the preheader (no MinLen / Mask / AllFloat guards).
	var guardTbl *Inst
	rangeMatches := 0
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		if in.ID == arrV {
			if in.Op != OpGuardTableArr || (in.Type != TArrInt && in.Type != TArrFloat && in.Type != TArrBool) {
				return
			}
			guardTbl = in
		}
		switch in.Op {
		case OpGuardRange:
			if in.Args[0] == arrV {
				if in.NumArgs != 1 || in.ImmI != af.Delta || in.ImmI2 != af.Delta {
					return
				}
				rangeMatches++
			}
		case OpGuardArrMinLen, OpGuardArrGenericAllFloat, OpGuardMaskBound:
			if in.Args[0] == arrV {
				return
			}
		}
	}
	if guardTbl == nil || rangeMatches != 1 {
		return
	}
	reg.SeqAppend = &SeqAppendPlan{
		ArrVal: arrV,
		Delta:  af.Delta,
	}
}

// detectTailPeelBCE recognizes single-block step--1 counted LoopForInt loops where
// the only remaining mid-loop deoptable ops are `!BCE` loads `arr[forIdx - subOff]`
// (sharing one guarded typed array `arr` and one preheader `TInt` offset `subOff`).
// Marking those loads BCE=true and attaching TailPeelBCE lets the preheader prove
// `1 <= start - subOff <= arrLen` and `limit - subOff >= 0`, peeling at most 1 final
// iteration to baseline when `limit - subOff == 0` (e.g. `v[j - weight]` hitting `v[0]`).
func detectTailPeelBCE(reg *LoopRegion) {
	if reg == nil || reg.Kind != LoopForInt || len(reg.Blocks) != 1 ||
		reg.HasInnerFor || reg.HasInnerWhile || !reg.HasConstStep || reg.ConstStep != -1 ||
		reg.SeqAppend != nil {
		return
	}
	blk := reg.Blocks[0]
	if blk == nil || blk.Term.Kind != TermBackedge {
		return
	}
	forIdxVar := -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			forIdxVar = i
			break
		}
	}
	if forIdxVar < 0 {
		return
	}
	preArr := make(map[ValID]bool, 4)
	preInt := make(map[ValID]bool, 8)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		if in.Op == OpGuardTableArr && (in.Type == TArrInt || in.Type == TArrFloat || in.Type == TArrBool) {
			preArr[in.ID] = true
		}
		if in.Type == TInt {
			switch in.Op {
			case OpUnboxInt, OpConstInt, OpGuardUpvalInt, OpLenTable, OpLoadArrLen,
				OpAddI, OpSubI, OpMulI, OpAddIImm:
				preInt[in.ID] = true
			}
		}
	}
	if len(preArr) == 0 || len(preInt) == 0 {
		return
	}
	def := make(map[ValID]*Inst, len(blk.Insts))
	var matched []*Inst
	var arrVal, subOff ValID = NoVal, NoVal
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		def[in.ID] = in
		switch in.Op {
		case OpLoadArrInt, OpLoadArrFloat, OpLoadArrBool:
			if in.BCE {
				continue
			}
			if !preArr[in.Args[0]] {
				return
			}
			sub := def[in.Args[1]]
			if sub == nil || sub.Op != OpSubI || sub.NumArgs != 2 {
				return
			}
			gv := def[sub.Args[0]]
			if gv == nil || gv.Op != OpGetVar || int(gv.AuxIdx) != forIdxVar || !preInt[sub.Args[1]] {
				return
			}
			if arrVal == NoVal {
				arrVal = in.Args[0]
				subOff = sub.Args[1]
			} else if arrVal != in.Args[0] || subOff != sub.Args[1] {
				return
			}
			matched = append(matched, in)
		default:
			if canDeoptMidLoop(in) {
				return
			}
		}
	}
	if len(matched) == 0 {
		return
	}
	for _, ld := range matched {
		ld.BCE = true
	}
	reg.TailPeelBCE = &TailPeelBCEPlan{
		ArrVal: arrVal,
		SubOff: subOff,
	}
}

// sinkSelectCmps sinks single-use pure OpCmpI/OpCmpF (+ optional single-use OpNotB)
// instructions immediately before their sole OpSelectI/OpSelectF consumer in the same block.
// This shortens the compare boolean's live range so it does not compete for a GPR with
// intermediate speculative arithmetic (e.g. `h + 17`) and guarantees adjacent compare-select fusion.
func sinkSelectCmps(reg *LoopRegion) {
	if reg == nil {
		return
	}
	useCnt := make(map[ValID]int, 32)
	for i := range reg.Vars {
		if reg.Vars[i].InitVal != NoVal {
			useCnt[reg.Vars[i].InitVal]++
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			useCnt[blk.Term.CondVal]++
		}
		if blk.Term.BatchPollPC > 0 {
			if blk.Term.BatchPollCnt != NoVal {
				useCnt[blk.Term.BatchPollCnt]++
			}
			if blk.Term.BatchPollLo != NoVal {
				useCnt[blk.Term.BatchPollLo]++
			}
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			for k := uint8(0); k < in.NumArgs; k++ {
				if in.Args[k] != NoVal {
					useCnt[in.Args[k]]++
				}
			}
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil || len(blk.Insts) < 3 {
			continue
		}
		// Repeat until no more compares can sink (blocks are small).
		for pass := 0; pass < 8; pass++ {
			moved := false
			defIdx := make(map[ValID]int, len(blk.Insts))
			for i := range blk.Insts {
				if !blk.Insts[i].Dead {
					defIdx[blk.Insts[i].ID] = i
				}
			}
			for selIdx := 0; selIdx < len(blk.Insts); selIdx++ {
				sel := &blk.Insts[selIdx]
				if sel.Dead || (sel.Op != OpSelectI && sel.Op != OpSelectF) || sel.NumArgs != 3 {
					continue
				}
				condID := sel.Args[0]
				notIdx := -1
				if ni, ok := defIdx[condID]; ok && ni < selIdx && useCnt[condID] == 1 {
					if nInst := &blk.Insts[ni]; !nInst.Dead && nInst.Op == OpNotB && nInst.NumArgs == 1 {
						notIdx = ni
						condID = nInst.Args[0]
					}
				}
				cmpIdx, ok := defIdx[condID]
				if !ok || cmpIdx >= selIdx || useCnt[condID] != 1 {
					continue
				}
				if notIdx >= 0 && cmpIdx >= notIdx {
					continue
				}
				cmp := &blk.Insts[cmpIdx]
				if cmp.Dead || (cmp.Op != OpCmpI && cmp.Op != OpCmpF) || cmp.NumArgs != 2 {
					continue
				}
				// Already immediately adjacent before sel?
				if notIdx < 0 && cmpIdx == selIdx-1 {
					continue
				}
				if notIdx >= 0 && cmpIdx == selIdx-2 && notIdx == selIdx-1 {
					continue
				}
				// Do not sink past an OpSetVar of a LoopVar read by cmp's OpGetVar operands
				// (preserves zero-cost OpGetVar coalescing in regalloc).
				var varA, varB int32 = -1, -1
				if ai, ok := defIdx[cmp.Args[0]]; ok && blk.Insts[ai].Op == OpGetVar {
					varA = blk.Insts[ai].AuxIdx
				}
				if bi, ok := defIdx[cmp.Args[1]]; ok && blk.Insts[bi].Op == OpGetVar {
					varB = blk.Insts[bi].AuxIdx
				}
				canSink := true
				for k := cmpIdx + 1; k < selIdx; k++ {
					if k == notIdx || blk.Insts[k].Dead {
						continue
					}
					if blk.Insts[k].Op == OpSetVar && (blk.Insts[k].AuxIdx == varA || blk.Insts[k].AuxIdx == varB) {
						canSink = false
						break
					}
				}
				if !canSink {
					continue
				}
				// Rebuild blk.Insts with cmp (and optional not) placed immediately before sel.
				cmpCopy := blk.Insts[cmpIdx]
				var notCopy Inst
				if notIdx >= 0 {
					notCopy = blk.Insts[notIdx]
				}
				out := make([]Inst, 0, len(blk.Insts))
				for k := 0; k < len(blk.Insts); k++ {
					if k == cmpIdx || k == notIdx {
						continue
					}
					if k == selIdx {
						out = append(out, cmpCopy)
						if notIdx >= 0 {
							out = append(out, notCopy)
						}
					}
					out = append(out, blk.Insts[k])
				}
				blk.Insts = out
				moved = true
				break
			}
			if !moved {
				break
			}
		}
	}
}

// promoteClosedUpvals promotes a single non-aliasing closed/open tagInt upvalue
// accessed via OpLoadClosedInt/OpStoreClosedInt into a scalar GPR LoopVar loaded
// once in the preheader and written back on loop exit, poll, and post-mutation deopt.
func promoteClosedUpvals(reg *LoopRegion) {
	if reg == nil || len(reg.Blocks) == 0 {
		return
	}
	hasClosedUV := false
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpGuardCalleeClosedInt {
			hasClosedUV = true
			break
		}
	}
	if !hasClosedUV {
		return
	}
	preUV := make(map[ValID]bool, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpGuardCalleeClosedInt {
			preUV[in.ID] = true
		}
	}
	if len(preUV) == 0 {
		return
	}
	var targetUV ValID = NoVal
	loads, stores := 0, 0
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op != OpLoadClosedInt && in.Op != OpStoreClosedInt {
				continue
			}
			uv := in.Args[0]
			if !preUV[uv] {
				return
			}
			if targetUV == NoVal {
				targetUV = uv
			} else if targetUV != uv {
				// Multiple distinct upvalue pointers might alias the same *Upvalue slot.
				return
			}
			if in.Op == OpStoreClosedInt {
				stores++
			} else {
				loads++
			}
		}
	}
	// Require a single unaliased guarded upvalue pointer (no other OpGuardCalleeClosedInt in preheader)
	// and either at least one store or repeated loads.
	if targetUV == NoVal || len(preUV) != 1 || (stores == 0 && loads < 2) {
		return
	}
	initID := reg.newVal()
	reg.Preheader = append(reg.Preheader, Inst{
		ID:       initID,
		Op:       OpLoadClosedInt,
		Type:     TInt,
		Args:     [3]ValID{targetUV, NoVal, NoVal},
		NumArgs:  1,
		UpvalIdx: -1,
	})
	vi := len(reg.Vars)
	reg.Vars = append(reg.Vars, LoopVar{
		Type:       TInt,
		InitVal:    initID,
		LiveOut:    stores > 0,
		Written:    stores > 0,
		Synthetic:  true,
		IsClosedUV: true,
		ClosedUV:   targetUV,
	})
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpLoadClosedInt:
				in.Op = OpGetVar
				in.Type = TInt
				in.Args = [3]ValID{NoVal, NoVal, NoVal}
				in.NumArgs = 0
				in.AuxIdx = int32(vi)
			case OpStoreClosedInt:
				val := in.Args[1]
				in.Op = OpSetVar
				in.Type = TInt
				in.Args = [3]ValID{val, NoVal, NoVal}
				in.NumArgs = 1
				in.AuxIdx = int32(vi)
			}
		}
	}
}

// ifConvertPureDiamonds converts small, pure, non-deoptable 1-arm and 2-arm
// conditional diamonds updating at most 2 scalar TInt/TBool LoopVars into
// branchless OpSelectI instructions (CMOV on AMD64, CSEL on ARM64), eliminating
// unpredictable branches in binary search, two-pointer, and Monte Carlo loops.
func ifConvertPureDiamonds(reg *LoopRegion) bool {
	if reg == nil || reg.PreciseDeopt || len(reg.Blocks) < 3 {
		return false
	}
	n := len(reg.Blocks)
	predCnt := make([]int, n)
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		switch blk.Term.Kind {
		case TermJump:
			if s := blk.Term.Succ[0]; s >= 0 && s < n {
				predCnt[s]++
			}
		case TermCondBr:
			for _, s := range blk.Term.Succ {
				if s >= 0 && s < n {
					predCnt[s]++
				}
			}
		}
	}

	isPureSelectArm := func(blk *Block) (map[int32]bool, bool) {
		if blk == nil || blk.InnerCopy != nil {
			return nil, false
		}
		live := 0
		var written map[int32]bool
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			live++
			if live > 6 {
				return nil, false
			}
			switch in.Op {
			case OpConstInt, OpConstFloat, OpConstBool, OpGetVar,
				OpAddI, OpSubI, OpMulI, OpAddIImm,
				OpAndI, OpOrI, OpXorI, OpShlI, OpShrI, OpSarI,
				OpNegI, OpBNotI, OpCmpI, OpNotB, OpSelectI,
				OpAddF, OpSubF, OpMulF, OpNegF, OpIntToFloat, OpCmpF, OpSelectF:
			case OpSetVar:
				if in.NumArgs != 1 || in.AuxIdx < 0 || int(in.AuxIdx) >= len(reg.Vars) {
					return nil, false
				}
				lv := &reg.Vars[in.AuxIdx]
				if (lv.Type != TInt && lv.Type != TBool && lv.Type != TFloat) || lv.IsForIdx {
					return nil, false
				}
				if written == nil {
					written = make(map[int32]bool, 2)
				}
				written[in.AuxIdx] = true
			default:
				return nil, false
			}
		}
		return written, true
	}

	noExternalUses := func(armA, armB int) bool {
		defs := make(map[ValID]bool, 12)
		for _, id := range []int{armA, armB} {
			if id < 0 {
				continue
			}
			for i := range reg.Blocks[id].Insts {
				in := &reg.Blocks[id].Insts[i]
				if !in.Dead {
					defs[in.ID] = true
				}
			}
		}
		if len(defs) == 0 {
			return true
		}
		for i := range reg.Vars {
			if defs[reg.Vars[i].InitVal] {
				return false
			}
		}
		for bi, blk := range reg.Blocks {
			if blk == nil || bi == armA || bi == armB {
				continue
			}
			if blk.Term.Kind == TermCondBr && defs[blk.Term.CondVal] {
				return false
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				for a := 0; a < int(in.NumArgs); a++ {
					if defs[in.Args[a]] {
						return false
					}
				}
			}
		}
		return true
	}

	canBeArm := func(id, parent int) bool {
		if id <= 0 || id >= n || id == parent || predCnt[id] != 1 {
			return false
		}
		if reg.HasInnerWhile && id == reg.InnerWhileHeadBlk {
			return false
		}
		return true
	}

	converted := false
	for bi, blk := range reg.Blocks {
		if blk == nil || blk.Term.Kind != TermCondBr || blk.Term.CondVal == NoVal || blk.Term.BatchPollPC != 0 {
			continue
		}
		tID, fID := blk.Term.Succ[0], blk.Term.Succ[1]
		if tID < 0 || tID >= n || fID < 0 || fID >= n || tID == fID || tID == bi || fID == bi {
			continue
		}
		var tArm, fArm int = -1, -1
		var newTerm Term

		// Case 1: 2-arm diamond (both single-pred pure arms jump to the exact same target / backedge).
		if canBeArm(tID, bi) && canBeArm(fID, bi) {
			tb, fb := reg.Blocks[tID], reg.Blocks[fID]
			sameTerm := false
			if tb.Term.Kind == TermBackedge && fb.Term.Kind == TermBackedge &&
				tb.Term.BatchPollPC == 0 && fb.Term.BatchPollPC == 0 {
				sameTerm = true
			} else if tb.Term.Kind == TermJump && fb.Term.Kind == TermJump &&
				tb.Term.Succ[0] == fb.Term.Succ[0] && tb.Term.PollPC == fb.Term.PollPC &&
				tb.Term.BatchPollPC == 0 && fb.Term.BatchPollPC == 0 {
				sameTerm = true
			}
			if sameTerm {
				tw, okT := isPureSelectArm(tb)
				fw, okF := isPureSelectArm(fb)
				if okT && okF {
					union := make(map[int32]bool, 4)
					for k := range tw {
						union[k] = true
					}
					for k := range fw {
						union[k] = true
					}
					if len(union) >= 1 && len(union) <= 2 && noExternalUses(tID, fID) {
						tArm, fArm = tID, fID
						newTerm = tb.Term
					}
				}
			}
		}

		// Case 2: 1-arm diamond (true arm jumps to fID).
		if tArm < 0 && fArm < 0 && canBeArm(tID, bi) {
			tb := reg.Blocks[tID]
			if tb.Term.Kind == TermJump && tb.Term.Succ[0] == fID &&
				tb.Term.PollPC == 0 && tb.Term.BatchPollPC == 0 {
				if tw, okT := isPureSelectArm(tb); okT && len(tw) >= 1 && len(tw) <= 2 && noExternalUses(tID, -1) {
					tArm = tID
					newTerm = Term{Kind: TermJump, Succ: [2]int{fID, -1}, DeoptPC: blk.Term.DeoptPC}
				}
			}
		}

		// Case 3: 1-arm diamond (false arm jumps to tID).
		if tArm < 0 && fArm < 0 && canBeArm(fID, bi) {
			fb := reg.Blocks[fID]
			if fb.Term.Kind == TermJump && fb.Term.Succ[0] == tID &&
				fb.Term.PollPC == 0 && fb.Term.BatchPollPC == 0 {
				if fw, okF := isPureSelectArm(fb); okF && len(fw) >= 1 && len(fw) <= 2 && noExternalUses(-1, fID) {
					fArm = fID
					newTerm = Term{Kind: TermJump, Succ: [2]int{tID, -1}, DeoptPC: blk.Term.DeoptPC}
				}
			}
		}

		// Case 4: 1-arm BCE-proven conditional int-array store (`if cond then a[j] = q end`)
		// where parent blk already has a BCE=true OpLoadArrInt(a, j) with no intervening store
		// to `a`, and the arm has zero OpSetVars (avoids hurting rare-taken multi-effect branches).
		if tArm < 0 && fArm < 0 {
			isEmptyBackedge := func(id int) bool {
				b := reg.Blocks[id]
				if b == nil || b.Term.Kind != TermBackedge {
					return false
				}
				for k := range b.Insts {
					if !b.Insts[k].Dead {
						return false
					}
				}
				return true
			}
			tryCondArrStore := func(armID, mergeID int, isTrueArm bool) bool {
				if !canBeArm(armID, bi) {
					return false
				}
				arm := reg.Blocks[armID]
				if arm == nil || arm.InnerCopy != nil || arm.Term.PollPC != 0 || arm.Term.BatchPollPC != 0 {
					return false
				}
				var nextTerm Term
				if arm.Term.Kind == TermJump && arm.Term.Succ[0] == mergeID {
					if isEmptyBackedge(mergeID) {
						nextTerm = Term{Kind: TermBackedge, DeoptPC: blk.Term.DeoptPC}
					} else {
						nextTerm = Term{Kind: TermJump, Succ: [2]int{mergeID, -1}, DeoptPC: blk.Term.DeoptPC}
					}
				} else if arm.Term.Kind == TermBackedge && isEmptyBackedge(mergeID) {
					nextTerm = Term{Kind: TermBackedge, DeoptPC: blk.Term.DeoptPC}
				} else {
					return false
				}
				var st *Inst
				live := 0
				for k := range arm.Insts {
					in := &arm.Insts[k]
					if in.Dead {
						continue
					}
					live++
					if live > 4 {
						return false
					}
					switch in.Op {
					case OpConstInt, OpGetVar, OpAddI, OpSubI, OpMulI, OpAddIImm, OpAndI, OpOrI, OpXorI:
					case OpStoreArrInt:
						if st != nil || !in.BCE || in.NumArgs != 3 {
							return false
						}
						st = in
					default:
						return false
					}
				}
				if st == nil || !noExternalUses(armID, -1) {
					return false
				}
				// Resolve st's index ValID (or LoopVar if loaded via OpGetVar in arm).
				stIdxVar := int32(-1)
				for k := range arm.Insts {
					in := &arm.Insts[k]
					if !in.Dead && in.ID == st.Args[1] && in.Op == OpGetVar {
						stIdxVar = in.AuxIdx
						break
					}
				}
				// Find matching BCE=true OpLoadArrInt(st.Args[0], sameIdx) in blk with no later store to any array
				// (preventing alias corruption when another local aliases st.Args[0]).
				var oldLD *Inst
				blkGetVar := make(map[ValID]int32, 8)
				blkVarClobbered := make(map[int32]bool, 4)
				for k := range blk.Insts {
					in := &blk.Insts[k]
					if in.Dead {
						continue
					}
					switch in.Op {
					case OpGetVar:
						blkGetVar[in.ID] = in.AuxIdx
					case OpSetVar:
						for id, v := range blkGetVar {
							if v == in.AuxIdx {
								delete(blkGetVar, id)
							}
						}
						if oldLD != nil && stIdxVar >= 0 && in.AuxIdx == stIdxVar {
							blkVarClobbered[in.AuxIdx] = true
						}
					case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable:
						oldLD = nil
					case OpLoadArrInt:
						if in.BCE && in.Args[0] == st.Args[0] {
							if in.Args[1] == st.Args[1] {
								oldLD = in
							} else if stIdxVar >= 0 {
								if v, ok := blkGetVar[in.Args[1]]; ok && v == stIdxVar {
									oldLD = in
								}
							}
						}
					}
				}
				if oldLD == nil || (stIdxVar >= 0 && blkVarClobbered[stIdxVar]) {
					return false
				}
				// Speculate pure scalar ops in arm before st, then emit OpSelectI + BCE OpStoreArrInt.
				blkVarVal := make(map[int32]ValID, 8)
				for k := range blk.Insts {
					in := &blk.Insts[k]
					if in.Dead {
						continue
					}
					if in.Op == OpGetVar {
						blkVarVal[in.AuxIdx] = in.ID
					} else if in.Op == OpSetVar && in.NumArgs == 1 {
						blkVarVal[in.AuxIdx] = in.Args[0]
					}
				}
				valMap := make(map[ValID]ValID, len(arm.Insts))
				for k := range arm.Insts {
					in := &arm.Insts[k]
					if in.Dead || in == st {
						continue
					}
					if in.Op == OpGetVar {
						if v, ok := blkVarVal[in.AuxIdx]; ok {
							valMap[in.ID] = v
						} else {
							id := reg.newVal()
							blk.Insts = append(blk.Insts, Inst{
								ID:       id,
								Op:       OpGetVar,
								Type:     reg.Vars[in.AuxIdx].Type,
								AuxIdx:   in.AuxIdx,
								UpvalIdx: -1,
								DeoptPC:  blk.Term.DeoptPC,
							})
							blkVarVal[in.AuxIdx] = id
							valMap[in.ID] = id
						}
						continue
					}
					cp := *in
					cp.ID = reg.newVal()
					for a := 0; a < int(cp.NumArgs); a++ {
						if mv, ok := valMap[cp.Args[a]]; ok {
							cp.Args[a] = mv
						}
					}
					blk.Insts = append(blk.Insts, cp)
					valMap[in.ID] = cp.ID
				}
				newVal := st.Args[2]
				if mv, ok := valMap[newVal]; ok {
					newVal = mv
				}
				tVal, fVal := newVal, oldLD.ID
				if !isTrueArm {
					tVal, fVal = oldLD.ID, newVal
				}
				selID := reg.newVal()
				blk.Insts = append(blk.Insts, Inst{
					ID:       selID,
					Op:       OpSelectI,
					Type:     TInt,
					Args:     [3]ValID{blk.Term.CondVal, tVal, fVal},
					NumArgs:  3,
					UpvalIdx: -1,
					DeoptPC:  blk.Term.DeoptPC,
				})
				blk.Insts = append(blk.Insts, Inst{
					ID:       reg.newVal(),
					Op:       OpStoreArrInt,
					Type:     TUnknown,
					Args:     [3]ValID{oldLD.Args[0], oldLD.Args[1], selID},
					NumArgs:  3,
					BCE:      true,
					UpvalIdx: -1,
					DeoptPC:  blk.Term.DeoptPC,
				})
				blk.Term = nextTerm
				converted = true
				return true
			}
			if tryCondArrStore(tID, fID, true) || tryCondArrStore(fID, tID, false) {
				continue
			}
		}

		if tArm < 0 && fArm < 0 {
			continue
		}

		// Track current LoopVar values at the end of blk so OpGetVar in arms can forward directly.
		blkVarVal := make(map[int32]ValID, 8)
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op == OpGetVar {
				blkVarVal[in.AuxIdx] = in.ID
			} else if in.Op == OpSetVar && in.NumArgs == 1 {
				blkVarVal[in.AuxIdx] = in.Args[0]
			}
		}
		getBaseVar := func(vi int32) ValID {
			if v, ok := blkVarVal[vi]; ok {
				return v
			}
			id := reg.newVal()
			blk.Insts = append(blk.Insts, Inst{
				ID:       id,
				Op:       OpGetVar,
				Type:     reg.Vars[vi].Type,
				AuxIdx:   vi,
				UpvalIdx: -1,
				DeoptPC:  blk.Term.DeoptPC,
			})
			blkVarVal[vi] = id
			return id
		}
		speculateArm := func(armID int) map[int32]ValID {
			if armID < 0 {
				return nil
			}
			arm := reg.Blocks[armID]
			armVar := make(map[int32]ValID, 4)
			valMap := make(map[ValID]ValID, len(arm.Insts))
			written := make(map[int32]ValID, 2)
			for i := range arm.Insts {
				in := &arm.Insts[i]
				if in.Dead {
					continue
				}
				switch in.Op {
				case OpGetVar:
					if v, ok := armVar[in.AuxIdx]; ok {
						valMap[in.ID] = v
					} else {
						valMap[in.ID] = getBaseVar(in.AuxIdx)
					}
				case OpSetVar:
					v := in.Args[0]
					if mv, ok := valMap[v]; ok {
						v = mv
					}
					armVar[in.AuxIdx] = v
					written[in.AuxIdx] = v
				default:
					cp := *in
					cp.ID = reg.newVal()
					for a := 0; a < int(cp.NumArgs); a++ {
						if mv, ok := valMap[cp.Args[a]]; ok {
							cp.Args[a] = mv
						}
					}
					blk.Insts = append(blk.Insts, cp)
					valMap[in.ID] = cp.ID
				}
			}
			return written
		}

		condV := blk.Term.CondVal
		tWritten := speculateArm(tArm)
		fWritten := speculateArm(fArm)

		// Collect written vars in deterministic ascending order.
		var vars []int32
		seenV := make(map[int32]bool, 4)
		for vi := range tWritten {
			if !seenV[vi] {
				seenV[vi] = true
				vars = append(vars, vi)
			}
		}
		for vi := range fWritten {
			if !seenV[vi] {
				seenV[vi] = true
				vars = append(vars, vi)
			}
		}
		for i := 1; i < len(vars); i++ {
			for j := i; j > 0 && vars[j] < vars[j-1]; j-- {
				vars[j], vars[j-1] = vars[j-1], vars[j]
			}
		}
		for _, vi := range vars {
			tv, okT := tWritten[vi]
			if !okT {
				tv = getBaseVar(vi)
			}
			fv, okF := fWritten[vi]
			if !okF {
				fv = getBaseVar(vi)
			}
			if tv == fv {
				continue
			}
			selID := reg.newVal()
			selOp := OpSelectI
			if reg.Vars[vi].Type == TFloat {
				selOp = OpSelectF
			}
			blk.Insts = append(blk.Insts, Inst{
				ID:       selID,
				Op:       selOp,
				Type:     reg.Vars[vi].Type,
				Args:     [3]ValID{condV, tv, fv},
				NumArgs:  3,
				UpvalIdx: -1,
				DeoptPC:  blk.Term.DeoptPC,
			})
			setID := reg.newVal()
			blk.Insts = append(blk.Insts, Inst{
				ID:       setID,
				Op:       OpSetVar,
				Type:     reg.Vars[vi].Type,
				Args:     [3]ValID{selID, NoVal, NoVal},
				NumArgs:  1,
				AuxIdx:   vi,
				UpvalIdx: -1,
				DeoptPC:  blk.Term.DeoptPC,
			})
		}
		blk.Term = newTerm
		converted = true
	}

	if !converted {
		return false
	}

	// Fold TermJump to an empty TermBackedge block (when no poll is lost).
	for _, blk := range reg.Blocks {
		if blk != nil && blk.Term.Kind == TermJump && blk.Term.PollPC == 0 && blk.Term.BatchPollPC == 0 {
			t := blk.Term.Succ[0]
			if t > 0 && t < len(reg.Blocks) && reg.Blocks[t] != nil &&
				reg.Blocks[t].Term.Kind == TermBackedge && reg.Blocks[t].Term.BatchPollPC == 0 &&
				!(reg.HasInnerWhile && t == reg.InnerWhileHeadBlk) {
				empty := true
				for i := range reg.Blocks[t].Insts {
					if !reg.Blocks[t].Insts[i].Dead {
						empty = false
						break
					}
				}
				if empty {
					blk.Term = reg.Blocks[t].Term
				}
			}
		}
	}

	// Compact unreachable blocks via reachability from block 0.
	reach := make([]bool, len(reg.Blocks))
	reach[0] = true
	queue := []int{0}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		blk := reg.Blocks[cur]
		if blk == nil {
			continue
		}
		add := func(s int) {
			if s >= 0 && s < len(reg.Blocks) && !reach[s] {
				reach[s] = true
				queue = append(queue, s)
			}
		}
		switch blk.Term.Kind {
		case TermJump:
			add(blk.Term.Succ[0])
		case TermCondBr:
			add(blk.Term.Succ[0])
			add(blk.Term.Succ[1])
		}
	}
	oldToNew := make([]int, len(reg.Blocks))
	for i := range oldToNew {
		oldToNew[i] = -1
	}
	newBlocks := make([]*Block, 0, len(reg.Blocks))
	for i, blk := range reg.Blocks {
		if reach[i] {
			oldToNew[i] = len(newBlocks)
			blk.ID = len(newBlocks)
			newBlocks = append(newBlocks, blk)
		}
	}
	for _, blk := range newBlocks {
		switch blk.Term.Kind {
		case TermJump:
			blk.Term.Succ[0] = oldToNew[blk.Term.Succ[0]]
		case TermCondBr:
			blk.Term.Succ[0] = oldToNew[blk.Term.Succ[0]]
			blk.Term.Succ[1] = oldToNew[blk.Term.Succ[1]]
		}
	}
	if reg.HasInnerWhile && reg.InnerWhileHeadBlk >= 0 && reg.InnerWhileHeadBlk < len(oldToNew) {
		reg.InnerWhileHeadBlk = oldToNew[reg.InnerWhileHeadBlk]
	}
	reg.Blocks = newBlocks
	return true
}

// detectBinarySearchInnerWhile recognizes a 2-block halving binary-search inner while loop:
//
//	b0: lo = const >= 1; hi = #arr; goto hb
//	hb: if lo < hi goto body else goto exit
//	body: mid = (lo + hi) >> 1; ... arr[mid] ...;
//	      lo = select(c, lo, mid+1); hi = select(c, mid, hi); goto hb
//
// Because 1 <= lo < hi <= #arr on every body entry and (hi - lo) strictly halves each iteration:
//   - 1 <= mid < #arr holds on every iteration (OpLoadArr*(arr, mid) is BCE=true), and
//   - the inner loop executes at most 63 iterations (InnerWhileConstIters = 64 hoists poll out).
func detectBinarySearchInnerWhile(reg *LoopRegion) {
	if reg == nil || !reg.HasInnerWhile || len(reg.Blocks) < 3 {
		return
	}
	hbID := reg.InnerWhileHeadBlk
	if hbID <= 0 || hbID >= len(reg.Blocks) {
		return
	}
	b0 := reg.Blocks[0]
	hb := reg.Blocks[hbID]
	if b0 == nil || hb == nil || b0.Term.Kind != TermJump || b0.Term.Succ[0] != hbID || hb.Term.Kind != TermCondBr {
		return
	}
	// Check hb compares varLo < varHi (no writes in hb).
	for i := range hb.Insts {
		if !hb.Insts[i].Dead && hb.Insts[i].Op == OpSetVar {
			return
		}
	}
	cmp := findLiveDefInBlock(hb, hb.Term.CondVal)
	if cmp == nil || cmp.Op != OpCmpI || cmp.NumArgs != 2 {
		return
	}
	aDef := findLiveDefInBlock(hb, cmp.Args[0])
	bDef := findLiveDefInBlock(hb, cmp.Args[1])
	if aDef == nil || bDef == nil || aDef.Op != OpGetVar || bDef.Op != OpGetVar || aDef.AuxIdx == bDef.AuxIdx {
		return
	}
	var varLo, varHi int32
	var bodyID int
	switch cmp.AuxCond {
	case CmpLT:
		varLo, varHi, bodyID = aDef.AuxIdx, bDef.AuxIdx, hb.Term.Succ[0]
	case CmpGE:
		varLo, varHi, bodyID = aDef.AuxIdx, bDef.AuxIdx, hb.Term.Succ[1]
	case CmpGT:
		varLo, varHi, bodyID = bDef.AuxIdx, aDef.AuxIdx, hb.Term.Succ[0]
	case CmpLE:
		varLo, varHi, bodyID = bDef.AuxIdx, aDef.AuxIdx, hb.Term.Succ[1]
	default:
		return
	}
	if bodyID <= 0 || bodyID >= len(reg.Blocks) || bodyID == hbID {
		return
	}
	body := reg.Blocks[bodyID]
	if body == nil || body.Term.Kind != TermJump || body.Term.Succ[0] != hbID {
		return
	}
	// Ensure b0 is the sole non-body predecessor of hb.
	for bi, blk := range reg.Blocks {
		if blk == nil || bi == 0 || bi == bodyID {
			continue
		}
		if (blk.Term.Kind == TermJump && blk.Term.Succ[0] == hbID) ||
			(blk.Term.Kind == TermCondBr && (blk.Term.Succ[0] == hbID || blk.Term.Succ[1] == hbID)) {
			return
		}
	}
	// Check b0 initializes varLo = const >= 1 and varHi = OpLenTable(arrID) / OpLoadArrLen(arrID).
	preDef := make(map[ValID]*Inst, len(reg.Preheader))
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead {
			preDef[reg.Preheader[i].ID] = &reg.Preheader[i]
		}
	}
	var loInit, hiInit ValID = NoVal, NoVal
	for i := range b0.Insts {
		in := &b0.Insts[i]
		if !in.Dead && in.Op == OpSetVar && in.NumArgs == 1 {
			if in.AuxIdx == varLo {
				loInit = in.Args[0]
			} else if in.AuxIdx == varHi {
				hiInit = in.Args[0]
			}
		}
	}
	if loInit == NoVal || hiInit == NoVal {
		return
	}
	loDef := findLiveDefInBlock(b0, loInit)
	if loDef == nil {
		loDef = preDef[loInit]
	}
	if loDef == nil || loDef.Op != OpConstInt || loDef.ImmI < 1 {
		return
	}
	hiDef := findLiveDefInBlock(b0, hiInit)
	if hiDef == nil {
		hiDef = preDef[hiInit]
	}
	if hiDef == nil || (hiDef.Op != OpLenTable && hiDef.Op != OpLoadArrLen) {
		return
	}
	var arrID ValID = NoVal
	if hiDef.NumArgs == 1 {
		if arrPre := preDef[hiDef.Args[0]]; arrPre != nil && arrPre.Op == OpGuardTableArr {
			arrID = arrPre.ID
		}
	} else if hiDef.Op == OpLenTable && hiDef.NumArgs == 0 {
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpGuardTableArr && pi.NumArgs == 0 &&
				pi.Slot == hiDef.Slot && pi.UpvalIdx == hiDef.UpvalIdx {
				arrID = pi.ID
				break
			}
		}
	}
	if arrID == NoVal {
		return
	}
	// Verify body updates varLo and varHi strictly once via halving mid = (lo + hi) >> 1.
	bDefs := make(map[ValID]*Inst, len(body.Insts))
	loWrites, hiWrites := 0, 0
	var loVal, hiVal ValID = NoVal, NoVal
	for i := range body.Insts {
		in := &body.Insts[i]
		if in.Dead {
			continue
		}
		bDefs[in.ID] = in
		if in.Op == OpSetVar && in.NumArgs == 1 {
			if in.AuxIdx == varLo {
				loWrites++
				loVal = in.Args[0]
			} else if in.AuxIdx == varHi {
				hiWrites++
				hiVal = in.Args[0]
			}
		}
	}
	if loWrites != 1 || hiWrites != 1 {
		return
	}
	selLo := bDefs[loVal]
	selHi := bDefs[hiVal]
	if selLo == nil || selHi == nil || selLo.Op != OpSelectI || selHi.Op != OpSelectI || selLo.Args[0] != selHi.Args[0] {
		return
	}
	isGetVar := func(id ValID, vi int32) bool {
		d := bDefs[id]
		return d != nil && d.Op == OpGetVar && d.AuxIdx == vi
	}
	isMidDef := func(midID ValID) bool {
		md := bDefs[midID]
		if md == nil || md.Op != OpSarI || md.ImmI != 1 || md.NumArgs != 1 {
			return false
		}
		ad := bDefs[md.Args[0]]
		if ad == nil || ad.Op != OpAddI || ad.NumArgs != 2 {
			return false
		}
		return (isGetVar(ad.Args[0], varLo) && isGetVar(ad.Args[1], varHi)) ||
			(isGetVar(ad.Args[0], varHi) && isGetVar(ad.Args[1], varLo))
	}
	isMidPlus1 := func(id, midID ValID) bool {
		d := bDefs[id]
		if d == nil {
			return false
		}
		if d.Op == OpAddIImm && d.NumArgs == 1 && d.Args[0] == midID && d.ImmI == 1 {
			return true
		}
		return false
	}
	var midID ValID = NoVal
	if isGetVar(selLo.Args[1], varLo) && isGetVar(selHi.Args[2], varHi) {
		candMid := selHi.Args[1]
		if isMidDef(candMid) && isMidPlus1(selLo.Args[2], candMid) {
			midID = candMid
		}
	} else if isGetVar(selLo.Args[2], varLo) && isGetVar(selHi.Args[1], varHi) {
		candMid := selHi.Args[2]
		if isMidDef(candMid) && isMidPlus1(selLo.Args[1], candMid) {
			midID = candMid
		}
	}
	if midID == NoVal {
		return
	}
	// Proven: 1 <= mid < arrLen on every body iter (a[mid] is BCE=true).
	// Note: do NOT set a fixed conservative InnerWhileConstIters=64 here because
	// actual trip count is ceil(log2(#arr)) (often 8..12); overcharging poll by 64
	// per outer iteration causes unnecessary Tier-2 poll exits to Go.
	for i := range body.Insts {
		in := &body.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool:
			if in.Args[0] == arrID && in.Args[1] == midID {
				in.BCE = true
			}
		}
	}
}

// hoistInnerWhileInvariantSlots hoists BCE=true OpGuardShape (slotsBase resolve)
// and read-only BCE=true OpLoadSlotFloat/OpLoadSlotInt on an inner-loop-invariant
// TTable LoopVar (written once in block 0, never written elsewhere) out of
// InnerWhileHeadBlk into block 0 via synthetic ZeroInit LoopVars.
// Eliminates repeated slots pointer resolution and read-only field reloads
// (e.g. i_body.x/y/z/mass in NBody) across the inner j loop.
func hoistInnerWhileInvariantSlots(reg *LoopRegion) bool {
	if reg == nil || !reg.HasInnerWhile || reg.PreciseDeopt || len(reg.Blocks) < 3 {
		return false
	}
	hbID := reg.InnerWhileHeadBlk
	if hbID <= 0 || hbID >= len(reg.Blocks) {
		return false
	}
	b0 := reg.Blocks[0]
	hb := reg.Blocks[hbID]
	if b0 == nil || hb == nil {
		return false
	}
	// Collect all slot indices written anywhere in the region.
	writtenSlots := make(map[int32]bool, 8)
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && (in.Op == OpStoreSlotFloat || in.Op == OpStoreSlotInt) {
				writtenSlots[in.AuxIdx] = true
			}
		}
	}
	// Find TTable LoopVars written strictly once in b0 and never in any other block.
	b0SetVal := make(map[int32]ValID, 4)
	b0SetCount := make(map[int32]int, 4)
	otherWritten := make(map[int32]bool, 4)
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.Op != OpSetVar || in.NumArgs != 1 {
				continue
			}
			if bi == 0 {
				b0SetCount[in.AuxIdx]++
				b0SetVal[in.AuxIdx] = in.Args[0]
			} else {
				otherWritten[in.AuxIdx] = true
			}
		}
	}
	// Map hb OpGetVar -> varIdx and find BCE=true OpGuardShape on an invariant TTable var.
	hbGetVar := make(map[ValID]int32, 8)
	for i := range hb.Insts {
		in := &hb.Insts[i]
		if !in.Dead && in.Op == OpGetVar {
			hbGetVar[in.ID] = in.AuxIdx
		}
	}
	// Count existing FP LoopVars so we don't overflow the 12 FP register budget.
	fpVars := 0
	for _, lv := range reg.Vars {
		if lv.Type == TFloat {
			fpVars++
		}
	}
	const maxTotalFP = 6
	hoistedFP := 0
	changed := false
	remap := make(map[ValID]ValID, 8)

	// Check whether the region has a strict upper-triangular uniform-shape float loop
	// (outer `for i`, inner `for j = i + c, hi` with c >= 1, all elements of arrVal
	// guarded by OpGuardArrUniformShape), which allows promoting read-modify-write
	// float slots of `i_body` into FP LoopVars across the inner loop once we enable
	// the pairwise-distinct guard bit (ImmI |= 4) on OpGuardArrUniformShape.
	var uniformGuard *Inst
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if !pi.Dead && pi.Op == OpGuardArrUniformShape && (pi.ImmI&2) == 0 {
			uniformGuard = pi
			break
		}
	}
	outerIdxVar := -1
	for vi, lv := range reg.Vars {
		if lv.IsForIdx {
			outerIdxVar = vi
			break
		}
	}
	// Detect `b0 -> entryBlk -> (hb | skipBlk)` and `hb -> ... -> loopBlk -> (stepBlk | exitBlk)`
	// where inner loop index j starts at `outerIdx + c` (1 <= c <= 32), upper bound hi is guarded
	// by OpGuardIntLELen(arrVal, hi), and steps +1. Because uniformGuard with ImmI|=4 guarantees
	// arrLen <= 32, the inner loop executes at most 31 iterations, so reserving InnerWhileConstIters=32
	// before entering hb prevents any mid-inner-loop poll exit (guaranteeing rmwExitBlk always runs).
	var rmwExitBlk *Block
	var batchEntryBlk, batchStepBlk *Block
	var batchSubVal ValID = NoVal
	rmwInnerIdxVar := -1
	if uniformGuard != nil && outerIdxVar >= 0 && reg.Kind == LoopForInt && reg.HasConstStep && reg.ConstStep == 1 &&
		(reg.InnerWhileConstIters == 0 || reg.InnerWhileConstIters <= 32) &&
		b0.Term.Kind == TermJump && b0.Term.Succ[0] > 0 && b0.Term.Succ[0] < len(reg.Blocks) {
		preLELen := make(map[ValID]bool, 4)
		preConstInt := make(map[ValID]int64, 8)
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if pi.Dead {
				continue
			}
			if pi.Op == OpGuardIntLELen && pi.NumArgs == 2 && pi.Args[0] == uniformGuard.Args[0] {
				preLELen[pi.Args[1]] = true
			} else if pi.Op == OpConstInt {
				preConstInt[pi.ID] = pi.ImmI
			}
		}
		entryBlk := reg.Blocks[b0.Term.Succ[0]]
		if entryBlk != nil && entryBlk.Term.Kind == TermCondBr && entryBlk.Term.Succ[0] == hbID &&
			hb.Term.Kind == TermJump && hb.Term.Succ[0] > 0 && hb.Term.Succ[0] < len(reg.Blocks) {
			loopBlk := reg.Blocks[hb.Term.Succ[0]]
			if loopBlk != nil && loopBlk.Term.Kind == TermCondBr {
				stepID, exitID := loopBlk.Term.Succ[0], loopBlk.Term.Succ[1]
				if stepID > 0 && stepID < len(reg.Blocks) && exitID > 0 && exitID < len(reg.Blocks) {
					stepBlk, exitBlk := reg.Blocks[stepID], reg.Blocks[exitID]
					// Count predecessors of exitBlk (RMW promotion requires exitPreds == 1 && TermBackedge;
					// exact BatchPoll only requires pure counted inner loop!).
					exitPreds := 0
					for _, blk := range reg.Blocks {
						if blk == nil {
							continue
						}
						if (blk.Term.Kind == TermJump && blk.Term.Succ[0] == exitID) ||
							(blk.Term.Kind == TermCondBr && (blk.Term.Succ[0] == exitID || blk.Term.Succ[1] == exitID)) {
							exitPreds++
						}
					}
					if stepBlk != nil && exitBlk != nil && stepBlk.Term.Kind == TermJump && stepBlk.Term.Succ[0] == hbID {
						// Find jVar initialized in entryBlk from a b0 var set to outerIdx + c (1 <= c <= 32),
						// and verify hiV is bounded by OpGuardIntLELen(arrVal, hiPre) and cntVar = hiV - loV.
						b0Defs := make(map[ValID]*Inst, len(b0.Insts))
						b0PlusPosVar := make(map[int32]bool, 4)
						b0HiLELenVar := make(map[int32]bool, 4)
						for i := range b0.Insts {
							in := &b0.Insts[i]
							if in.Dead {
								continue
							}
							b0Defs[in.ID] = in
							if in.Op == OpSetVar && in.NumArgs == 1 {
								delete(b0PlusPosVar, in.AuxIdx)
								delete(b0HiLELenVar, in.AuxIdx)
								if preLELen[in.Args[0]] {
									b0HiLELenVar[in.AuxIdx] = true
								}
								if add := b0Defs[in.Args[0]]; add != nil && add.Op == OpAddIImm && add.ImmI >= 1 && add.ImmI <= 32 {
									if gv := b0Defs[add.Args[0]]; gv != nil && gv.Op == OpGetVar && int(gv.AuxIdx) == outerIdxVar {
										b0PlusPosVar[in.AuxIdx] = true
									}
								}
							}
						}
						eDefs := make(map[ValID]*Inst, len(entryBlk.Insts))
						eWritten := make(map[int32]bool, 4)
						var loV, hiV ValID = NoVal, NoVal
						hiOK := false
						entrySafe := true
						for i := range entryBlk.Insts {
							in := &entryBlk.Insts[i]
							if in.Dead {
								continue
							}
							if canDeoptMidLoop(in) || in.Op == OpStoreSlotFloat || in.Op == OpStoreSlotInt {
								entrySafe = false
								break
							}
							eDefs[in.ID] = in
							if in.Op == OpCmpI && in.AuxCond == CmpLE && in.ID == entryBlk.Term.CondVal {
								if gv := eDefs[in.Args[0]]; gv != nil && gv.Op == OpGetVar && !eWritten[gv.AuxIdx] && b0PlusPosVar[gv.AuxIdx] {
									loV = in.Args[0]
								}
								hiV = in.Args[1]
								if preLELen[hiV] {
									hiOK = true
								} else if gv := eDefs[hiV]; gv != nil && gv.Op == OpGetVar && !eWritten[gv.AuxIdx] && b0HiLELenVar[gv.AuxIdx] {
									hiOK = true
								}
							} else if in.Op == OpSetVar {
								eWritten[in.AuxIdx] = true
							}
						}
						candJ, candCnt := -1, -1
						var candSub ValID = NoVal
						if entrySafe && loV != NoVal && hiOK {
							for i := range entryBlk.Insts {
								in := &entryBlk.Insts[i]
								if in.Dead || in.Op != OpSetVar || in.NumArgs != 1 {
									continue
								}
								if in.Args[0] == loV && int(in.AuxIdx) != outerIdxVar {
									candJ = int(in.AuxIdx)
								} else if sub := eDefs[in.Args[0]]; sub != nil && sub.Op == OpSubI && sub.Args[0] == hiV && sub.Args[1] == loV && int(in.AuxIdx) != outerIdxVar {
									candCnt = int(in.AuxIdx)
									candSub = sub.ID
								}
							}
						}
						// Verify loopBlk checks cntVar != 0 / > 0, stepBlk does candJ += 1 & candCnt -= 1,
						// and loopBlk/stepBlk/hb have zero mid-loop deopts or clobbers of candJ/candCnt.
						if candJ >= 0 && candCnt >= 0 && candJ != candCnt && candSub != NoVal {
							loopOK := true
							lDefs := make(map[ValID]*Inst, len(loopBlk.Insts))
							var lCmp *Inst
							for i := range loopBlk.Insts {
								in := &loopBlk.Insts[i]
								if in.Dead {
									continue
								}
								lDefs[in.ID] = in
								if canDeoptMidLoop(in) || in.Op == OpLoadSlotFloat || in.Op == OpStoreSlotFloat || in.Op == OpLoadArrTable {
									loopOK = false
									break
								}
								if in.Op == OpSetVar && (int(in.AuxIdx) == candJ || int(in.AuxIdx) == candCnt) {
									loopOK = false
									break
								}
								if in.ID == loopBlk.Term.CondVal {
									lCmp = in
								}
							}
							if lCmp == nil || lCmp.Op != OpCmpI || (lCmp.AuxCond != CmpNE && lCmp.AuxCond != CmpGT) {
								loopOK = false
							} else {
								c0 := lDefs[lCmp.Args[0]]
								var z int64
								var okZ bool
								if c1 := lDefs[lCmp.Args[1]]; c1 != nil && c1.Op == OpConstInt {
									z, okZ = c1.ImmI, true
								} else if k, ok := preConstInt[lCmp.Args[1]]; ok {
									z, okZ = k, true
								}
								if c0 == nil || c0.Op != OpGetVar || int(c0.AuxIdx) != candCnt || !okZ || z != 0 {
									loopOK = false
								}
							}
							stepJOK, stepCntOK, stepSafe := false, false, true
							sDefs := make(map[ValID]*Inst, len(stepBlk.Insts))
							for i := range stepBlk.Insts {
								in := &stepBlk.Insts[i]
								if in.Dead {
									continue
								}
								sDefs[in.ID] = in
								if canDeoptMidLoop(in) || in.Op == OpLoadSlotFloat || in.Op == OpStoreSlotFloat || in.Op == OpLoadArrTable {
									stepSafe = false
									break
								}
								if in.Op == OpSetVar && int(in.AuxIdx) == candJ && in.NumArgs == 1 {
									if add := sDefs[in.Args[0]]; add != nil && add.Op == OpAddIImm && add.ImmI == 1 {
										if gv := sDefs[add.Args[0]]; gv != nil && gv.Op == OpGetVar && int(gv.AuxIdx) == candJ {
											stepJOK = true
										}
									}
								} else if in.Op == OpSetVar && int(in.AuxIdx) == candCnt && in.NumArgs == 1 {
									if add := sDefs[in.Args[0]]; add != nil && add.Op == OpAddIImm && add.ImmI == -1 {
										if gv := sDefs[add.Args[0]]; gv != nil && gv.Op == OpGetVar && int(gv.AuxIdx) == candCnt {
											stepCntOK = true
										}
									}
								}
							}
							hbSafe := loopOK && stepSafe && stepJOK && stepCntOK
							for i := range hb.Insts {
								in := &hb.Insts[i]
								if in.Dead {
									continue
								}
								if canDeoptMidLoop(in) {
									hbSafe = false
									break
								}
								if in.Op == OpSetVar && (int(in.AuxIdx) == candJ || int(in.AuxIdx) == candCnt) {
									hbSafe = false
									break
								}
								// Every table load in hb must load from uniformGuard's arrVal at index candJ.
								if in.Op == OpLoadArrTable {
									if in.Args[0] != uniformGuard.Args[0] || !in.BCE {
										hbSafe = false
										break
									}
									idxV, ok := hbGetVar[in.Args[1]]
									if !ok || int(idxV) != candJ {
										hbSafe = false
										break
									}
								}
							}
							if hbSafe {
								if entryBlk.ID+1 == hbID && reg.InnerWhileConstIters == 0 && reg.InnerWhileHeadPC > 0 {
									batchEntryBlk = entryBlk
									batchStepBlk = stepBlk
									batchSubVal = candSub
								}
								if exitPreds == 1 && exitBlk.Term.Kind == TermBackedge {
									rmwExitBlk = exitBlk
									rmwInnerIdxVar = candJ
								}
							}
						}
					}
				}
			}
		}
	}
	// Attach exact runtime BatchPoll to pure counted inner for-loop entry (covers both awfy/NBody
	// and game/nbody with exact trip-count reservation instead of overcharging 32 ticks/iter).
	if batchEntryBlk != nil && batchStepBlk != nil && batchSubVal != NoVal {
		batchEntryBlk.Term.BatchPollPC = reg.InnerWhileHeadPC
		batchEntryBlk.Term.BatchPollCnt = batchSubVal
		batchEntryBlk.Term.BatchPollTwoPtr = false
		batchStepBlk.Term.PollElided = true
		changed = true
	}
	_ = rmwInnerIdxVar

	for i := range hb.Insts {
		gs := &hb.Insts[i]
		if gs.Dead || gs.Op != OpGuardShape || !gs.BCE || gs.NumArgs != 1 {
			continue
		}
		tv, ok := hbGetVar[gs.Args[0]]
		if !ok || tv < 0 || int(tv) >= len(reg.Vars) || reg.Vars[tv].Type != TTable {
			continue
		}
		if b0SetCount[tv] != 1 || otherWritten[tv] {
			continue
		}
		tblVal := b0SetVal[tv]
		if tblVal == NoVal {
			continue
		}
		// Ensure gs.ID is only used inside hb (safe to replace with OpGetVar in hb).
		usedOutsideHB := false
		for bi, blk := range reg.Blocks {
			if blk == nil || bi == hbID {
				continue
			}
			if blk.Term.Kind == TermCondBr && blk.Term.CondVal == gs.ID {
				usedOutsideHB = true
				break
			}
			for j := range blk.Insts {
				in := &blk.Insts[j]
				if in.Dead {
					continue
				}
				for a := uint8(0); a < in.NumArgs; a++ {
					if in.Args[a] == gs.ID {
						usedOutsideHB = true
						break
					}
				}
				if usedOutsideHB {
					break
				}
			}
			if usedOutsideHB {
				break
			}
		}
		if usedOutsideHB {
			continue
		}
		// Emit hoisted OpGuardShape in b0 and store into a synthetic TTable LoopVar.
		zeroI := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       zeroI,
			Op:       OpConstInt,
			Type:     TInt,
			ImmI:     0,
			UpvalIdx: -1,
		})
		hoistGS := *gs
		hoistGS.ID = reg.newVal()
		hoistGS.Args = [3]ValID{tblVal, NoVal, NoVal}
		hoistGS.DeoptPC = b0.Term.DeoptPC
		b0.Insts = append(b0.Insts, hoistGS)

		slotsVarIdx := int32(len(reg.Vars))
		reg.Vars = append(reg.Vars, LoopVar{
			Type:      TTable,
			InitVal:   zeroI,
			LiveOut:   false,
			Written:   true,
			ZeroInit:  true,
			Synthetic: true,
		})
		b0.Insts = append(b0.Insts, Inst{
			ID:       reg.newVal(),
			Op:       OpSetVar,
			Type:     TTable,
			Args:     [3]ValID{hoistGS.ID, NoVal, NoVal},
			NumArgs:  1,
			AuxIdx:   slotsVarIdx,
			UpvalIdx: -1,
			DeoptPC:  b0.Term.DeoptPC,
		})

		// First, if strict upper-triangular non-aliasing applies and tblVal == arrVal[outerIdx],
		// promote read-modify-write BCE=true float slots on gs.ID into FP LoopVars across hb.
		canRMW := false
		if rmwExitBlk != nil && uniformGuard != nil {
			b0Defs := make(map[ValID]*Inst, len(b0.Insts))
			for bi0 := range b0.Insts {
				if !b0.Insts[bi0].Dead {
					b0Defs[b0.Insts[bi0].ID] = &b0.Insts[bi0]
				}
			}
			if ldT := b0Defs[tblVal]; ldT != nil && ldT.Op == OpLoadArrTable && ldT.BCE && ldT.Args[0] == uniformGuard.Args[0] {
				if gv := b0Defs[ldT.Args[1]]; gv != nil && gv.Op == OpGetVar && int(gv.AuxIdx) == outerIdxVar {
					canRMW = true
				}
			}
		}
		if canRMW {
			// Verify every OpLoadSlotFloat / OpStoreSlotFloat in hb operates either on gs.ID
			// or on an OpGuardShape derived from OpLoadArrTable(arrVal, rmwInnerIdxVar)
			// (proving zero aliasing with i_body under pairwise-distinct uniformGuard).
			jTblVals := make(map[ValID]bool, 4)
			jGuardVals := make(map[ValID]bool, 4)
			for j := range hb.Insts {
				in := &hb.Insts[j]
				if in.Dead {
					continue
				}
				if in.Op == OpLoadArrTable && in.BCE && in.Args[0] == uniformGuard.Args[0] {
					if iv, ok := hbGetVar[in.Args[1]]; ok && int(iv) == rmwInnerIdxVar {
						jTblVals[in.ID] = true
					}
				} else if in.Op == OpGuardShape && in.BCE && jTblVals[in.Args[0]] {
					jGuardVals[in.ID] = true
				}
			}
			for j := range hb.Insts {
				in := &hb.Insts[j]
				if in.Dead {
					continue
				}
				if in.Op == OpLoadSlotFloat || in.Op == OpStoreSlotFloat {
					if in.Args[0] != gs.ID && !jGuardVals[in.Args[0]] {
						canRMW = false
						break
					}
				}
			}
		}
		if canRMW {
			rmwSlots := make([]int32, 0, 4)
			seenRMW := make(map[int32]bool, 4)
			for j := i + 1; j < len(hb.Insts); j++ {
				st := &hb.Insts[j]
				if st.Dead || st.Op != OpStoreSlotFloat || !st.BCE || st.Args[0] != gs.ID {
					continue
				}
				if !seenRMW[st.AuxIdx] {
					seenRMW[st.AuxIdx] = true
					rmwSlots = append(rmwSlots, st.AuxIdx)
				}
			}
			if len(rmwSlots) > 0 && len(rmwSlots) <= 3 {
				promotedRMW := make(map[int32]int32, len(rmwSlots))
				for _, sl := range rmwSlots {
					if fpVars+hoistedFP >= maxTotalFP {
						break
					}
					hoistLD := Inst{
						ID:       reg.newVal(),
						Op:       OpLoadSlotFloat,
						Type:     TFloat,
						Args:     [3]ValID{hoistGS.ID, NoVal, NoVal},
						NumArgs:  1,
						AuxIdx:   sl,
						BCE:      true,
						UpvalIdx: -1,
						DeoptPC:  b0.Term.DeoptPC,
					}
					b0.Insts = append(b0.Insts, hoistLD)
					initF := reg.newVal()
					reg.Preheader = append(reg.Preheader, Inst{
						ID:       initF,
						Op:       OpConstFloat,
						Type:     TFloat,
						ImmU:     0,
						UpvalIdx: -1,
					})
					varIdx := int32(len(reg.Vars))
					reg.Vars = append(reg.Vars, LoopVar{
						Type:      TFloat,
						InitVal:   initF,
						LiveOut:   false,
						Written:   true,
						ZeroInit:  true,
						Synthetic: true,
					})
					hoistedFP++
					b0.Insts = append(b0.Insts, Inst{
						ID:       reg.newVal(),
						Op:       OpSetVar,
						Type:     TFloat,
						Args:     [3]ValID{hoistLD.ID, NoVal, NoVal},
						NumArgs:  1,
						AuxIdx:   varIdx,
						UpvalIdx: -1,
						DeoptPC:  b0.Term.DeoptPC,
					})
					promotedRMW[sl] = varIdx
				}
				if len(promotedRMW) > 0 {
					uniformGuard.ImmI |= 4 // require pairwise-distinct elements (len <= 32)
					if reg.InnerWhileConstIters == 0 && (batchEntryBlk == nil || batchEntryBlk.Term.BatchPollPC == 0) {
						reg.InnerWhileConstIters = 32
					}
					for j := i + 1; j < len(hb.Insts); j++ {
						in := &hb.Insts[j]
						if in.Dead || in.Args[0] != gs.ID {
							continue
						}
						if varIdx, ok := promotedRMW[in.AuxIdx]; ok {
							if in.Op == OpLoadSlotFloat && in.BCE {
								in.Op = OpGetVar
								in.Args = [3]ValID{NoVal, NoVal, NoVal}
								in.NumArgs = 0
								in.AuxIdx = varIdx
								in.BCE = false
							} else if in.Op == OpStoreSlotFloat && in.BCE {
								val := in.Args[1]
								in.Op = OpSetVar
								in.Type = TFloat
								in.Args = [3]ValID{val, NoVal, NoVal}
								in.NumArgs = 1
								in.AuxIdx = varIdx
								in.BCE = false
							}
						}
					}
					// Prepend promoted RMW slot writebacks at the START of rmwExitBlk so any
					// post-inner-loop reads/writes of i_body in rmwExitBlk see updated values.
					wbInsts := make([]Inst, 0, 1+2*len(rmwSlots))
					getSlotsID := reg.newVal()
					wbInsts = append(wbInsts, Inst{
						ID:       getSlotsID,
						Op:       OpGetVar,
						Type:     TTable,
						AuxIdx:   slotsVarIdx,
						UpvalIdx: -1,
						DeoptPC:  rmwExitBlk.Term.DeoptPC,
					})
					for _, sl := range rmwSlots {
						varIdx, ok := promotedRMW[sl]
						if !ok {
							continue
						}
						getV := reg.newVal()
						wbInsts = append(wbInsts, Inst{
							ID:       getV,
							Op:       OpGetVar,
							Type:     TFloat,
							AuxIdx:   varIdx,
							UpvalIdx: -1,
							DeoptPC:  rmwExitBlk.Term.DeoptPC,
						})
						wbInsts = append(wbInsts, Inst{
							ID:       reg.newVal(),
							Op:       OpStoreSlotFloat,
							Type:     TUnknown,
							Args:     [3]ValID{getSlotsID, getV, NoVal},
							NumArgs:  2,
							AuxIdx:   sl,
							BCE:      true,
							UpvalIdx: -1,
							DeoptPC:  rmwExitBlk.Term.DeoptPC,
						})
					}
					rmwExitBlk.Insts = append(wbInsts, rmwExitBlk.Insts...)
				}
			}
		}

		// Hoist read-only BCE=true OpLoadSlotFloat / OpLoadSlotInt using gs.ID in hb.
		type slotKey struct {
			op   Op
			slot int32
		}
		hoistedSlotVar := make(map[slotKey]int32, 4)
		for j := i + 1; j < len(hb.Insts); j++ {
			ld := &hb.Insts[j]
			if ld.Dead || !ld.BCE || ld.NumArgs != 1 || ld.Args[0] != gs.ID {
				continue
			}
			if ld.Op != OpLoadSlotFloat && ld.Op != OpLoadSlotInt {
				continue
			}
			if writtenSlots[ld.AuxIdx] {
				continue
			}
			sk := slotKey{op: ld.Op, slot: ld.AuxIdx}
			varIdx, exists := hoistedSlotVar[sk]
			if !exists {
				if ld.Op == OpLoadSlotFloat && fpVars+hoistedFP >= maxTotalFP {
					continue
				}
				hoistLD := *ld
				hoistLD.ID = reg.newVal()
				hoistLD.Args = [3]ValID{hoistGS.ID, NoVal, NoVal}
				hoistLD.DeoptPC = b0.Term.DeoptPC
				b0.Insts = append(b0.Insts, hoistLD)

				var initV ValID
				var vType Type
				if ld.Op == OpLoadSlotFloat {
					vType = TFloat
					initV = reg.newVal()
					reg.Preheader = append(reg.Preheader, Inst{
						ID:       initV,
						Op:       OpConstFloat,
						Type:     TFloat,
						ImmU:     0,
						UpvalIdx: -1,
					})
					hoistedFP++
				} else {
					vType = TInt
					initV = zeroI
				}
				varIdx = int32(len(reg.Vars))
				reg.Vars = append(reg.Vars, LoopVar{
					Type:      vType,
					InitVal:   initV,
					LiveOut:   false,
					Written:   true,
					ZeroInit:  true,
					Synthetic: true,
				})
				b0.Insts = append(b0.Insts, Inst{
					ID:       reg.newVal(),
					Op:       OpSetVar,
					Type:     vType,
					Args:     [3]ValID{hoistLD.ID, NoVal, NoVal},
					NumArgs:  1,
					AuxIdx:   varIdx,
					UpvalIdx: -1,
					DeoptPC:  b0.Term.DeoptPC,
				})
				hoistedSlotVar[sk] = varIdx
			}
			// Replace ld in place with OpGetVar(varIdx).
			ld.Op = OpGetVar
			ld.Args = [3]ValID{NoVal, NoVal, NoVal}
			ld.NumArgs = 0
			ld.AuxIdx = varIdx
			ld.BCE = false
		}

		// Replace gs in place with OpGetVar(slotsVarIdx).
		gs.Op = OpGetVar
		gs.Type = TTable
		gs.Args = [3]ValID{NoVal, NoVal, NoVal}
		gs.NumArgs = 0
		gs.AuxIdx = slotsVarIdx
		gs.BCE = false
		changed = true
	}
	if len(remap) > 0 {
		applyRemap(reg, remap)
	}
	return changed
}

// detectInnerRowSOR recognizes `v[x] = om4*((vp[x]+vn[x])+(v[x-1]+v[x+1])) + om1*v[x]`
// inside Block 2 of a 2-level nested LoopForInt (e.g. scimark/SOR).
func detectInnerRowSOR(reg *LoopRegion) {
	if !reg.HasInnerFor || reg.InnerRowVec != nil || reg.InnerGatherDot != nil ||
		len(reg.Blocks) != 4 || len(reg.Blocks[3].Insts) != 0 {
		return
	}
	b1, b2 := reg.Blocks[1], reg.Blocks[2]
	if b2.Term.Kind != TermCondBr || b2.Term.Succ[0] != 2 || b2.Term.Succ[1] != 3 {
		return
	}
	preConstInt := make(map[ValID]int64, 8)
	inPreFloat := make(map[ValID]bool, 8)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		if in.Op == OpConstInt {
			preConstInt[in.ID] = in.ImmI
		}
		if in.Type == TFloat {
			inPreFloat[in.ID] = true
		}
	}
	var live []*Inst
	defInst := make(map[ValID]*Inst, 24)
	varDefs := make(map[ValID]int, 8)
	var store *Inst
	var idxSet *Inst
	hiVar := -1
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Dead {
			continue
		}
		defInst[in.ID] = in
		live = append(live, in)
		switch in.Op {
		case OpGetVar:
			varDefs[in.ID] = int(in.AuxIdx)
		case OpSetVar:
			if idxSet != nil {
				return
			}
			idxSet = in
		case OpStoreArrFlt:
			if store != nil || !in.BCE {
				return
			}
			store = in
		case OpCmpI:
			if in.AuxCond != CmpLE {
				return
			}
			if hv, ok := varDefs[in.Args[1]]; ok {
				hiVar = hv
			}
		case OpLoadArrFloat, OpAddF, OpSubF, OpMulF, OpAddIImm, OpAddI, OpSubI:
		default:
			return
		}
	}
	if store == nil || idxSet == nil || hiVar < 0 {
		return
	}
	idxVar := int(idxSet.AuxIdx)
	addNext := defInst[idxSet.Args[0]]
	if addNext == nil || addNext.Op != OpAddIImm || addNext.ImmI != 1 {
		return
	}
	if iv, ok := varDefs[addNext.Args[0]]; !ok || iv != idxVar {
		return
	}
	vArrVar, okV := varDefs[store.Args[0]]
	if !okV {
		return
	}
	if iv, ok := varDefs[store.Args[1]]; !ok || iv != idxVar {
		return
	}
	// Resolve index delta (0, -1, +1) relative to idxVar.
	idxDelta := func(id ValID) (int64, bool) {
		if iv, ok := varDefs[id]; ok && iv == idxVar {
			return 0, true
		}
		in := defInst[id]
		if in == nil {
			return 0, false
		}
		switch in.Op {
		case OpAddIImm:
			if iv, ok := varDefs[in.Args[0]]; ok && iv == idxVar {
				return in.ImmI, true
			}
		case OpAddI:
			if iv, ok := varDefs[in.Args[0]]; ok && iv == idxVar {
				if c, okC := preConstInt[in.Args[1]]; okC {
					return c, true
				}
			}
			if iv, ok := varDefs[in.Args[1]]; ok && iv == idxVar {
				if c, okC := preConstInt[in.Args[0]]; okC {
					return c, true
				}
			}
		case OpSubI:
			if iv, ok := varDefs[in.Args[0]]; ok && iv == idxVar {
				if c, okC := preConstInt[in.Args[1]]; okC {
					return -c, true
				}
			}
		}
		return 0, false
	}
	// Match top-level `om4 * ((vp[x] + vn[x]) + (v[x-1] + v[x+1])) + om1 * v[x]`.
	top := defInst[store.Args[2]]
	if top == nil || top.Op != OpAddF {
		return
	}
	matchOm1Term := func(in *Inst) (ValID, *Inst, bool) {
		if in == nil || in.Op != OpMulF {
			return NoVal, nil, false
		}
		check := func(c, ld ValID) (ValID, *Inst, bool) {
			li := defInst[ld]
			if !inPreFloat[c] || li == nil || li.Op != OpLoadArrFloat || !li.BCE {
				return NoVal, nil, false
			}
			av, okA := varDefs[li.Args[0]]
			dl, okD := idxDelta(li.Args[1])
			if !okA || av != vArrVar || !okD || dl != 0 {
				return NoVal, nil, false
			}
			return c, li, true
		}
		if c, li, ok := check(in.Args[0], in.Args[1]); ok {
			return c, li, true
		}
		return check(in.Args[1], in.Args[0])
	}
	matchPairSum := func(in *Inst) (aVar, bVar int, ok bool) {
		if in == nil || in.Op != OpAddF {
			return -1, -1, false
		}
		l0, l1 := defInst[in.Args[0]], defInst[in.Args[1]]
		if l0 == nil || l1 == nil || l0.Op != OpLoadArrFloat || l1.Op != OpLoadArrFloat || !l0.BCE || !l1.BCE {
			return -1, -1, false
		}
		a0, ok0 := varDefs[l0.Args[0]]
		a1, ok1 := varDefs[l1.Args[0]]
		d0, okD0 := idxDelta(l0.Args[1])
		d1, okD1 := idxDelta(l1.Args[1])
		if !ok0 || !ok1 || !okD0 || !okD1 {
			return -1, -1, false
		}
		// Match (v[x-1], v[x+1]) or (vp[x], vn[x]).
		if a0 == vArrVar && a1 == vArrVar && ((d0 == -1 && d1 == 1) || (d0 == 1 && d1 == -1)) {
			return a0, a1, true
		}
		if d0 == 0 && d1 == 0 && a0 != vArrVar && a1 != vArrVar {
			return a0, a1, true
		}
		return -1, -1, false
	}
	matchOm4Term := func(in *Inst) (om4 ValID, vpVar, vnVar int, ok bool) {
		if in == nil || in.Op != OpMulF {
			return NoVal, -1, -1, false
		}
		check := func(c, s ValID) (ValID, int, int, bool) {
			si := defInst[s]
			if !inPreFloat[c] || si == nil || si.Op != OpAddF {
				return NoVal, -1, -1, false
			}
			p0, p1 := defInst[si.Args[0]], defInst[si.Args[1]]
			a0, b0, ok0 := matchPairSum(p0)
			a1, b1, ok1 := matchPairSum(p1)
			if !ok0 || !ok1 {
				return NoVal, -1, -1, false
			}
			if a0 != vArrVar && a1 == vArrVar && b1 == vArrVar {
				return c, a0, b0, true
			}
			if a1 != vArrVar && a0 == vArrVar && b0 == vArrVar {
				return c, a1, b1, true
			}
			return NoVal, -1, -1, false
		}
		if c, vp, vn, ok := check(in.Args[0], in.Args[1]); ok {
			return c, vp, vn, true
		}
		return check(in.Args[1], in.Args[0])
	}
	var om4Val, om1Val ValID
	var vpVar, vnVar int
	t0, t1 := defInst[top.Args[0]], defInst[top.Args[1]]
	if c1, _, ok1 := matchOm1Term(t1); ok1 {
		if c4, vp, vn, ok4 := matchOm4Term(t0); ok4 {
			om4Val, om1Val, vpVar, vnVar = c4, c1, vp, vn
		}
	} else if c1, _, ok1 := matchOm1Term(t0); ok1 {
		if c4, vp, vn, ok4 := matchOm4Term(t1); ok4 {
			om4Val, om1Val, vpVar, vnVar = c4, c1, vp, vn
		}
	}
	if om4Val == NoVal || om1Val == NoVal {
		return
	}
	// Require OpGuardNotAlias(v, vp) and OpGuardNotAlias(v, vn) in Block 1.
	b1VarDefs := make(map[ValID]int, 8)
	for i := range b1.Insts {
		in := &b1.Insts[i]
		if !in.Dead && in.Op == OpGetVar {
			b1VarDefs[in.ID] = int(in.AuxIdx)
		}
	}
	hasNotAlias := func(a, b int) bool {
		for i := range b1.Insts {
			in := &b1.Insts[i]
			if !in.Dead && in.Op == OpGuardNotAlias {
				v0, ok0 := b1VarDefs[in.Args[0]]
				v1, ok1 := b1VarDefs[in.Args[1]]
				if ok0 && ok1 && ((v0 == a && v1 == b) || (v0 == b && v1 == a)) {
					return true
				}
			}
		}
		return false
	}
	if !hasNotAlias(vArrVar, vpVar) || !hasNotAlias(vArrVar, vnVar) {
		return
	}
	reg.InnerRowSOR = &InnerRowSORPlan{
		VArrVar:  vArrVar,
		VpArrVar: vpVar,
		VnArrVar: vnVar,
		Om4Val:   om4Val,
		Om1Val:   om1Val,
		IdxVar:   idxVar,
		HiVar:    hiVar,
	}
}

// MatchPureAddFIdx matches a single-block step-±1 counted LoopForInt whose entire live body
// is `acc = acc + float64(idx + c)` with |c| <= 1<<20 (e.g. pair/callA, pair/callB).
func MatchPureAddFIdx(reg *LoopRegion) (accVar int, c int64, ok bool) {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return -1, 0, false
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return -1, 0, false
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) || len(reg.Vars) != 2 {
		return -1, 0, false
	}
	idxVar := -1
	accVar = -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
		} else {
			accVar = i
		}
	}
	if idxVar < 0 || accVar < 0 {
		return -1, 0, false
	}
	lv := reg.Vars[accVar]
	if lv.Type != TFloat || !lv.Written || lv.ZeroInit {
		return -1, 0, false
	}
	preConst := make(map[ValID]int64, 4)
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead && reg.Preheader[i].Op == OpConstInt {
			preConst[reg.Preheader[i].ID] = reg.Preheader[i].ImmI
		}
	}
	blk := reg.Blocks[0]
	defInst := make(map[ValID]*Inst, 8)
	var accSet *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		defInst[in.ID] = in
		switch in.Op {
		case OpGetVar:
			if int(in.AuxIdx) != accVar && int(in.AuxIdx) != idxVar {
				return -1, 0, false
			}
		case OpSetVar:
			if accSet != nil || int(in.AuxIdx) != accVar {
				return -1, 0, false
			}
			accSet = in
		case OpAddF, OpIntToFloat, OpAddIImm, OpAddI, OpSubI:
		default:
			return -1, 0, false
		}
	}
	if accSet == nil {
		return -1, 0, false
	}
	add := defInst[accSet.Args[0]]
	if add == nil || add.Op != OpAddF {
		return -1, 0, false
	}
	matchIdxTerm := func(accID, fID ValID) (int64, bool) {
		ai := defInst[accID]
		fi := defInst[fID]
		if ai == nil || ai.Op != OpGetVar || int(ai.AuxIdx) != accVar {
			return 0, false
		}
		if fi == nil || fi.Op != OpIntToFloat {
			return 0, false
		}
		iv := defInst[fi.Args[0]]
		if iv == nil {
			return 0, false
		}
		if iv.Op == OpGetVar && int(iv.AuxIdx) == idxVar {
			return 0, true
		}
		const maxC = 1 << 20
		if iv.Op == OpAddIImm && iv.ImmI >= -maxC && iv.ImmI <= maxC {
			if base := defInst[iv.Args[0]]; base != nil && base.Op == OpGetVar && int(base.AuxIdx) == idxVar {
				return iv.ImmI, true
			}
		}
		if iv.Op == OpAddI {
			b0, b1 := defInst[iv.Args[0]], defInst[iv.Args[1]]
			if b0 != nil && b0.Op == OpGetVar && int(b0.AuxIdx) == idxVar {
				if k, okK := preConst[iv.Args[1]]; okK && k >= -maxC && k <= maxC {
					return k, true
				}
			}
			if b1 != nil && b1.Op == OpGetVar && int(b1.AuxIdx) == idxVar {
				if k, okK := preConst[iv.Args[0]]; okK && k >= -maxC && k <= maxC {
					return k, true
				}
			}
		}
		if iv.Op == OpSubI {
			if b0 := defInst[iv.Args[0]]; b0 != nil && b0.Op == OpGetVar && int(b0.AuxIdx) == idxVar {
				if k, okK := preConst[iv.Args[1]]; okK && k >= -maxC && k <= maxC {
					return -k, true
				}
			}
		}
		return 0, false
	}
	if cc, okM := matchIdxTerm(add.Args[0], add.Args[1]); okM {
		return accVar, cc, true
	}
	if cc, okM := matchIdxTerm(add.Args[1], add.Args[0]); okM {
		return accVar, cc, true
	}
	return -1, 0, false
}

// MatchSlotAddFInv matches a single-block step-±1 counted LoopForInt whose entire live body
// is `tbl2.x = tbl1.x + inv` on a monomorphic table shape (e.g. extra/update, extra/alias).
func MatchSlotAddFInv(reg *LoopRegion) (SlotAddFInv, bool) {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return SlotAddFInv{}, false
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return SlotAddFInv{}, false
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) || len(reg.Vars) != 1 || !reg.Vars[0].IsForIdx {
		return SlotAddFInv{}, false
	}
	preTbl := make(map[ValID]bool, 4)
	preFlt := make(map[ValID]bool, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		if in.Op == OpUnboxTable {
			preTbl[in.ID] = true
		}
		if in.Type == TFloat {
			preFlt[in.ID] = true
		}
	}
	blk := reg.Blocks[0]
	defInst := make(map[ValID]*Inst, 8)
	var store *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		defInst[in.ID] = in
		switch in.Op {
		case OpGuardShape, OpLoadSlotFloat, OpLoadSlotNumFloat, OpAddF:
		case OpStoreSlotFloat:
			if store != nil {
				return SlotAddFInv{}, false
			}
			store = in
		default:
			return SlotAddFInv{}, false
		}
	}
	if store == nil {
		return SlotAddFInv{}, false
	}
	obj2 := defInst[store.Args[0]]
	add := defInst[store.Args[1]]
	if obj2 == nil || obj2.Op != OpGuardShape || !preTbl[obj2.Args[0]] || add == nil || add.Op != OpAddF {
		return SlotAddFInv{}, false
	}
	checkAdd := func(ldID, invID ValID) (SlotAddFInv, bool) {
		ld := defInst[ldID]
		if ld == nil || (ld.Op != OpLoadSlotFloat && ld.Op != OpLoadSlotNumFloat) || !preFlt[invID] || ld.AuxIdx != store.AuxIdx {
			return SlotAddFInv{}, false
		}
		obj1 := defInst[ld.Args[0]]
		if obj1 == nil || obj1.Op != OpGuardShape || !preTbl[obj1.Args[0]] || obj1.AuxU32 != obj2.AuxU32 {
			return SlotAddFInv{}, false
		}
		return SlotAddFInv{
			Tbl1Val:  obj1.Args[0],
			Tbl2Val:  obj2.Args[0],
			InvVal:   invID,
			ShapeRef: obj1.AuxU32,
			SlotIdx:  store.AuxIdx,
		}, true
	}
	if res, ok := checkAdd(add.Args[0], add.Args[1]); ok {
		return res, true
	}
	return checkAdd(add.Args[1], add.Args[0])
}

// detectInnerGatherDot recognizes `for i=lo,hi do sum = sum + vx[col[i]] * val[i] end`
// inside Block 2 of a 2-level nested LoopForInt (e.g. scimark/SPARSE).
func detectInnerGatherDot(reg *LoopRegion) {
	if !reg.HasInnerFor || reg.InnerRowVec != nil || len(reg.Blocks) != 4 {
		return
	}
	b2 := reg.Blocks[2]
	if b2.Term.Kind != TermCondBr || b2.Term.Succ[0] != 2 || b2.Term.Succ[1] != 3 {
		return
	}
	inPre := make(map[ValID]bool, len(reg.Preheader))
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead {
			inPre[reg.Preheader[i].ID] = true
		}
	}
	var live []*Inst
	defInst := make(map[ValID]*Inst, 16)
	varDefs := make(map[ValID]int, 8)
	var sumSet, idxSet *Inst
	hiVar := -1
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Dead {
			continue
		}
		defInst[in.ID] = in
		live = append(live, in)
		switch in.Op {
		case OpGetVar:
			varDefs[in.ID] = int(in.AuxIdx)
		case OpSetVar:
			vi := int(in.AuxIdx)
			if vi < 0 || vi >= len(reg.Vars) {
				return
			}
			if reg.Vars[vi].Type == TFloat {
				if sumSet != nil {
					return
				}
				sumSet = in
			} else if reg.Vars[vi].Type == TInt {
				if idxSet != nil {
					return
				}
				idxSet = in
			} else {
				return
			}
		case OpCmpI:
			if in.AuxCond != CmpLE {
				return
			}
			if hv, ok := varDefs[in.Args[1]]; ok {
				hiVar = hv
			}
		case OpLoadArrInt, OpLoadArrFloat, OpMulF, OpAddF, OpAddIImm:
		default:
			return
		}
	}
	if sumSet == nil || idxSet == nil || hiVar < 0 || len(live) == 0 {
		return
	}
	sumVar := int(sumSet.AuxIdx)
	idxVar := int(idxSet.AuxIdx)
	addNext := defInst[idxSet.Args[0]]
	if addNext == nil || addNext.Op != OpAddIImm || addNext.ImmI != 1 {
		return
	}
	if iv, ok := varDefs[addNext.Args[0]]; !ok || iv != idxVar {
		return
	}
	// Match sum = sum + prod (either operand order).
	addSum := defInst[sumSet.Args[0]]
	if addSum == nil || addSum.Op != OpAddF {
		return
	}
	var prod *Inst
	a0, a1 := defInst[addSum.Args[0]], defInst[addSum.Args[1]]
	if a0 != nil && a1 != nil {
		if sv, ok := varDefs[a0.ID]; ok && sv == sumVar && a1.Op == OpMulF {
			prod = a1
		} else if sv, ok := varDefs[a1.ID]; ok && sv == sumVar && a0.Op == OpMulF {
			prod = a0
		}
	}
	if prod == nil {
		return
	}
	// Match prod = vx[col[i]] * val[i] (either operand order).
	m0, m1 := defInst[prod.Args[0]], defInst[prod.Args[1]]
	if m0 == nil || m1 == nil || m0.Op != OpLoadArrFloat || m1.Op != OpLoadArrFloat {
		return
	}
	checkGather := func(g, v *Inst) (colArr, valArr, vxArr ValID, ok bool) {
		if !inPre[g.Args[0]] || !inPre[v.Args[0]] || !v.BCE {
			return NoVal, NoVal, NoVal, false
		}
		if vi, okI := varDefs[v.Args[1]]; !okI || vi != idxVar {
			return NoVal, NoVal, NoVal, false
		}
		kLoad := defInst[g.Args[1]]
		if kLoad == nil || kLoad.Op != OpLoadArrInt || !kLoad.BCE || !inPre[kLoad.Args[0]] {
			return NoVal, NoVal, NoVal, false
		}
		if ki, okK := varDefs[kLoad.Args[1]]; !okK || ki != idxVar {
			return NoVal, NoVal, NoVal, false
		}
		// Ensure no extra unreferenced ops in Block 2.
		for _, in := range live {
			switch in.Op {
			case OpGetVar, OpAddIImm, OpSetVar, OpCmpI:
			default:
				if in != g && in != v && in != kLoad && in != prod && in != addSum {
					return NoVal, NoVal, NoVal, false
				}
			}
		}
		return kLoad.Args[0], v.Args[0], g.Args[0], true
	}
	colArr, valArr, vxArr, ok := checkGather(m0, m1)
	if !ok {
		colArr, valArr, vxArr, ok = checkGather(m1, m0)
	}
	if !ok {
		return
	}
	reg.InnerGatherDot = &InnerGatherDotPlan{
		SumVar:    sumVar,
		IdxVar:    idxVar,
		HiVar:     hiVar,
		ColArrVal: colArr,
		ValArrVal: valArr,
		VxArrVal:  vxArr,
	}
}

// detectInnerRowVec recognizes BCE'd, non-aliasing float64 copy/DAXPY inner loops inside
// a 2-level nested LoopForInt (e.g. scimark/LU lu_factor and matrix_copy).
func detectInnerRowVec(reg *LoopRegion) {
	if !reg.HasInnerFor || len(reg.Blocks) != 4 || len(reg.Blocks[3].Insts) != 0 {
		return
	}
	b1, b2 := reg.Blocks[1], reg.Blocks[2]
	// Collect live non-dead instructions in Block 2.
	var live []*Inst
	varDefs := make(map[ValID]int, 8)
	defInst := make(map[ValID]*Inst, 12)
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Dead {
			continue
		}
		defInst[in.ID] = in
		if in.Op == OpGetVar {
			varDefs[in.ID] = int(in.AuxIdx)
		}
		live = append(live, in)
	}
	// Find the single OpStoreArrFlt and inner idx/hi update in Block 2.
	var store *Inst
	for _, in := range live {
		if in.Op == OpStoreArrFlt {
			if store != nil || !in.BCE {
				return
			}
			store = in
		} else if in.Op == OpStoreArrInt || in.Op == OpStoreArrBool || in.Op == OpStoreArrGenericFlt || in.Op == OpStoreClosedInt {
			return
		}
	}
	if store == nil {
		return
	}
	dstArrVar, okDst := varDefs[store.Args[0]]
	idxVar, okIdx := varDefs[store.Args[1]]
	if !okDst || !okIdx {
		return
	}
	if b2.Term.Kind != TermCondBr || b2.Term.Succ[0] != 2 || b2.Term.Succ[1] != 3 {
		return
	}
	// Extract hiVar from Block 2's loop-control compare `CmpI(AddIImm(idxVar, 1), hiVar, CmpLE)`.
	hiVar := -1
	var idxSet *Inst
	for _, in := range live {
		if in.Op == OpSetVar && int(in.AuxIdx) == idxVar {
			idxSet = in
		}
		if in.Op == OpCmpI && in.AuxCond == CmpLE {
			if hv, ok := varDefs[in.Args[1]]; ok {
				hiVar = hv
			}
		}
	}
	if hiVar < 0 || idxSet == nil {
		return
	}
	addNext := defInst[idxSet.Args[0]]
	if addNext == nil || addNext.Op != OpAddIImm || addNext.ImmI != 1 {
		return
	}
	if iv, ok := varDefs[addNext.Args[0]]; !ok || iv != idxVar {
		return
	}
	// Helper: ensure Block 1 contains OpGuardNotAlias between dstArrVar and srcArrVar.
	b1VarDefs := make(map[ValID]int, 8)
	for i := range b1.Insts {
		in := &b1.Insts[i]
		if !in.Dead && in.Op == OpGetVar {
			b1VarDefs[in.ID] = int(in.AuxIdx)
		}
	}
	hasNotAlias := func(a, b int) bool {
		if a == b {
			return false
		}
		for i := range b1.Insts {
			in := &b1.Insts[i]
			if !in.Dead && in.Op == OpGuardNotAlias {
				v0, ok0 := b1VarDefs[in.Args[0]]
				v1, ok1 := b1VarDefs[in.Args[1]]
				if ok0 && ok1 && ((v0 == a && v1 == b) || (v0 == b && v1 == a)) {
					return true
				}
			}
		}
		return false
	}

	val := defInst[store.Args[2]]
	if val == nil {
		return
	}
	checkOnlyControlAnd := func(allow map[ValID]bool) bool {
		for _, in := range live {
			if allow[in.ID] {
				continue
			}
			switch in.Op {
			case OpGetVar, OpAddIImm, OpSetVar, OpCmpI, OpStoreArrFlt:
			default:
				return false
			}
		}
		return true
	}
	if val.Op == OpLoadArrFloat && val.BCE {
		srcArrVar, okSrc := varDefs[val.Args[0]]
		lvIdx, okLvIdx := varDefs[val.Args[1]]
		if okSrc && okLvIdx && lvIdx == idxVar && hasNotAlias(dstArrVar, srcArrVar) {
			if checkOnlyControlAnd(map[ValID]bool{val.ID: true}) {
				reg.InnerRowVec = &InnerRowVecPlan{
					Kind:      InnerRowVecCopy,
					DstArrVar: dstArrVar,
					SrcArrVar: srcArrVar,
					ScaleVar:  -1,
					IdxVar:    idxVar,
					HiVar:     hiVar,
				}
			}
			return
		}
	}
	// Pattern 2: DAXPY: dst[k] = dst[k] (+/-) scale * src[k] (or scale * src[k] + dst[k])
	if val.Op == OpSubF || val.Op == OpAddF {
		var dstLoad, prod *Inst
		l0, l1 := defInst[val.Args[0]], defInst[val.Args[1]]
		if l0 != nil && l1 != nil {
			if l0.Op == OpLoadArrFloat && l1.Op == OpMulF {
				dstLoad, prod = l0, l1
			} else if val.Op == OpAddF && l1.Op == OpLoadArrFloat && l0.Op == OpMulF {
				dstLoad, prod = l1, l0
			}
		}
		if dstLoad != nil && dstLoad.BCE && prod != nil {
			dv, okD := varDefs[dstLoad.Args[0]]
			di, okDI := varDefs[dstLoad.Args[1]]
			if okD && okDI && dv == dstArrVar && di == idxVar {
				var srcLoad *Inst
				scaleVar := -1
				p0, p1 := defInst[prod.Args[0]], defInst[prod.Args[1]]
				if p0 != nil && p1 != nil {
					if p0.Op == OpLoadArrFloat && p0.BCE {
						if sv, okS := varDefs[p1.ID]; okS {
							srcLoad, scaleVar = p0, sv
						}
					} else if p1.Op == OpLoadArrFloat && p1.BCE {
						if sv, okS := varDefs[p0.ID]; okS {
							srcLoad, scaleVar = p1, sv
						}
					}
				}
				if srcLoad != nil && scaleVar >= 0 {
					srcArrVar, okSrc := varDefs[srcLoad.Args[0]]
					si, okSI := varDefs[srcLoad.Args[1]]
					if okSrc && okSI && si == idxVar && hasNotAlias(dstArrVar, srcArrVar) &&
						checkOnlyControlAnd(map[ValID]bool{dstLoad.ID: true, srcLoad.ID: true, prod.ID: true, val.ID: true}) {
						reg.InnerRowVec = &InnerRowVecPlan{
							Kind:      InnerRowVecDaxpy,
							Sub:       val.Op == OpSubF,
							DstArrVar: dstArrVar,
							SrcArrVar: srcArrVar,
							ScaleVar:  scaleVar,
							IdxVar:    idxVar,
							HiVar:     hiVar,
						}
					}
				}
			}
		}
	}
}

// MatchPureAddFInv matches a single-block step-±1 counted LoopForInt whose entire live body
// is `acc = acc + inv` where `inv` is a loop-invariant TFloat defined in reg.Preheader and
// `acc` is the sole non-index LoopVar (TFloat, Written, !ZeroInit).
func MatchPureAddFInv(reg *LoopRegion) (accVar int, invVal ValID, ok bool) {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return -1, NoVal, false
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return -1, NoVal, false
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) || len(reg.Vars) != 2 {
		return -1, NoVal, false
	}
	accVar = -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			continue
		}
		if lv.Type != TFloat || !lv.Written || lv.ZeroInit {
			return -1, NoVal, false
		}
		accVar = i
	}
	if accVar < 0 {
		return -1, NoVal, false
	}
	preFloat := make(map[ValID]bool, len(reg.Preheader))
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if !pi.Dead && pi.Type == TFloat {
			preFloat[pi.ID] = true
		}
	}
	var getID, addID ValID = NoVal, NoVal
	invVal = NoVal
	sawSet := false
	blk := reg.Blocks[0]
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpGetVar:
			if int(in.AuxIdx) != accVar || getID != NoVal {
				return -1, NoVal, false
			}
			getID = in.ID
		case OpAddF:
			if getID == NoVal || addID != NoVal {
				return -1, NoVal, false
			}
			a0, a1 := in.Args[0], in.Args[1]
			if a0 == getID && preFloat[a1] {
				invVal = a1
			} else if a1 == getID && preFloat[a0] {
				invVal = a0
			} else {
				return -1, NoVal, false
			}
			addID = in.ID
		case OpSetVar:
			if int(in.AuxIdx) != accVar || addID == NoVal || in.Args[0] != addID || sawSet {
				return -1, NoVal, false
			}
			sawSet = true
		default:
			return -1, NoVal, false
		}
	}
	if !sawSet || invVal == NoVal {
		return -1, NoVal, false
	}
	return accVar, invVal, true
}

// PeriodicAddFArr describes a single-block step-1 counted LoopForInt summing a
// power-of-two periodic float array: `acc = acc + a[((idx + c) << shift) & mask + 1]`.
type PeriodicAddFArr struct {
	AccVar       int
	ArrVal       ValID
	Stride       int64
	Period       int64
	PeriodShift  uint8
	IsTableField bool
	ShapeRef     uint32
	FieldSlot    int32
	Trace        bool
}

// MatchPeriodicAddFArr matches a pure periodic float-array summation loop guarded by
// a preheader OpGuardMaskBound with power-of-two (mask + 1).
func MatchPeriodicAddFArr(reg *LoopRegion) (PeriodicAddFArr, bool) {
	var zero PeriodicAddFArr
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return zero, false
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return zero, false
	}
	if !reg.HasConstStep || reg.ConstStep != 1 || len(reg.Vars) != 2 {
		return zero, false
	}
	accVar := -1
	idxVar := -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
			continue
		}
		if lv.Type != TFloat || !lv.Written || lv.ZeroInit {
			return zero, false
		}
		accVar = i
	}
	if accVar < 0 || idxVar < 0 {
		return zero, false
	}
	preFloatArr := make(map[ValID]bool, len(reg.Preheader))
	preGenArr := make(map[ValID]bool, len(reg.Preheader))
	preMask := make(map[ValID]int64, 4)
	preConst := make(map[ValID]int64, 8)
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		switch pi.Op {
		case OpConstInt:
			preConst[pi.ID] = pi.ImmI
		case OpGuardTableArr, OpGuardCalleeUpvalArr, OpGuardValArr:
			if pi.Type == TArrFloat {
				preFloatArr[pi.ID] = true
			} else if pi.Type == TArrGeneric {
				preGenArr[pi.ID] = true
			}
		case OpGuardMaskBound:
			preMask[pi.Args[0]] = pi.ImmI
		}
	}
	blk := reg.Blocks[0]
	defs := make(map[ValID]*Inst, len(blk.Insts))
	constInt := make(map[ValID]int64, len(preConst)+4)
	for k, v := range preConst {
		constInt[k] = v
	}
	var setInst *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpGetVar, OpAddIImm, OpAddI, OpSubI, OpMulI, OpShlI, OpAndI, OpConstInt,
			OpLoadArrFloat, OpLoadArrTable, OpGuardShape, OpLoadSlotFloat, OpAddF, OpSetVar:
		default:
			return zero, false
		}
		defs[in.ID] = in
		if in.Op == OpConstInt {
			constInt[in.ID] = in.ImmI
		} else if in.Op == OpSetVar {
			if int(in.AuxIdx) != accVar || setInst != nil {
				return zero, false
			}
			setInst = in
		}
	}
	if setInst == nil {
		return zero, false
	}
	addF := defs[setInst.Args[0]]
	if addF == nil || addF.Op != OpAddF || addF.NumArgs != 2 {
		return zero, false
	}
	var loadInst *Inst
	if a0 := defs[addF.Args[0]]; a0 != nil && a0.Op == OpGetVar && int(a0.AuxIdx) == accVar {
		loadInst = defs[addF.Args[1]]
	} else if a1 := defs[addF.Args[1]]; a1 != nil && a1.Op == OpGetVar && int(a1.AuxIdx) == accVar {
		loadInst = defs[addF.Args[0]]
	} else {
		return zero, false
	}
	if loadInst == nil {
		return zero, false
	}
	var arrVal, idxArg ValID
	isTableField := false
	var shapeRef uint32
	var fieldSlot int32
	if loadInst.Op == OpLoadArrFloat && loadInst.BCE {
		arrVal = loadInst.Args[0]
		idxArg = loadInst.Args[1]
		if !preFloatArr[arrVal] {
			return zero, false
		}
	} else if loadInst.Op == OpLoadSlotFloat && loadInst.AuxIdx >= 0 {
		gs := defs[loadInst.Args[0]]
		if gs == nil || gs.Op != OpGuardShape || gs.ImmI != 0 {
			return zero, false
		}
		arrLoad := defs[gs.Args[0]]
		if arrLoad == nil || arrLoad.Op != OpLoadArrTable || !arrLoad.BCE {
			return zero, false
		}
		arrVal = arrLoad.Args[0]
		idxArg = arrLoad.Args[1]
		if !preGenArr[arrVal] {
			return zero, false
		}
		isTableField = true
		shapeRef = gs.AuxU32
		fieldSlot = loadInst.AuxIdx
	} else {
		return zero, false
	}
	mask, hasMask := preMask[arrVal]
	if !hasMask || mask < 1 || mask > 4095 || ((mask+1)&mask) != 0 {
		return zero, false
	}
	// Expect idxPlus1 = masked + 1
	idxPlus1 := defs[idxArg]
	if idxPlus1 == nil {
		return zero, false
	}
	var maskedID ValID = NoVal
	if idxPlus1.Op == OpAddIImm && idxPlus1.ImmI == 1 {
		maskedID = idxPlus1.Args[0]
	} else if idxPlus1.Op == OpAddI {
		if c, ok := constInt[idxPlus1.Args[1]]; ok && c == 1 {
			maskedID = idxPlus1.Args[0]
		} else if c, ok := constInt[idxPlus1.Args[0]]; ok && c == 1 {
			maskedID = idxPlus1.Args[1]
		}
	}
	if maskedID == NoVal {
		return zero, false
	}
	masked := defs[maskedID]
	if masked == nil || masked.Op != OpAndI || masked.NumArgs != 2 {
		return zero, false
	}
	var innerID ValID = NoVal
	if c, ok := constInt[masked.Args[1]]; ok && c == mask {
		innerID = masked.Args[0]
	} else if c, ok := constInt[masked.Args[0]]; ok && c == mask {
		innerID = masked.Args[1]
	}
	if innerID == NoVal {
		return zero, false
	}
	isIdxPlusConst := func(id ValID) bool {
		in := defs[id]
		if in == nil {
			return false
		}
		if in.Op == OpGetVar && int(in.AuxIdx) == idxVar {
			return true
		}
		if in.Op == OpAddIImm {
			b := defs[in.Args[0]]
			return b != nil && b.Op == OpGetVar && int(b.AuxIdx) == idxVar
		}
		if in.Op == OpAddI || in.Op == OpSubI {
			if _, ok := constInt[in.Args[1]]; ok {
				b := defs[in.Args[0]]
				return b != nil && b.Op == OpGetVar && int(b.AuxIdx) == idxVar
			}
			if in.Op == OpAddI {
				if _, ok := constInt[in.Args[0]]; ok {
					b := defs[in.Args[1]]
					return b != nil && b.Op == OpGetVar && int(b.AuxIdx) == idxVar
				}
			}
		}
		return false
	}
	shift := uint8(0)
	if !isIdxPlusConst(innerID) {
		in := defs[innerID]
		if in == nil {
			return zero, false
		}
		switch in.Op {
		case OpShlI:
			if c, ok := constInt[in.Args[1]]; ok && c >= 1 && c <= 3 && isIdxPlusConst(in.Args[0]) {
				shift = uint8(c)
			} else {
				return zero, false
			}
		case OpMulI:
			if c, ok := constInt[in.Args[1]]; ok && (c == 2 || c == 4 || c == 8) && isIdxPlusConst(in.Args[0]) {
				shift = uint8(bits.TrailingZeros64(uint64(c)))
			} else if c, ok := constInt[in.Args[0]]; ok && (c == 2 || c == 4 || c == 8) && isIdxPlusConst(in.Args[1]) {
				shift = uint8(bits.TrailingZeros64(uint64(c)))
			} else {
				return zero, false
			}
		case OpAddI:
			if in.Args[0] == in.Args[1] && isIdxPlusConst(in.Args[0]) {
				shift = 1
			} else {
				return zero, false
			}
		default:
			return zero, false
		}
	}
	stride := int64(1) << shift
	period := (mask + 1) >> shift
	if period < 2 || period > 2048 || period*stride != (mask+1) {
		return zero, false
	}
	return PeriodicAddFArr{
		AccVar:       accVar,
		ArrVal:       arrVal,
		Stride:       stride,
		Period:       period,
		PeriodShift:  uint8(bits.TrailingZeros64(uint64(period))),
		IsTableField: isTableField,
		ShapeRef:     shapeRef,
		FieldSlot:    fieldSlot,
	}, true
}

// markWrittenShapes tags any OpGuardShape / OpGuardShapeDyn whose result is written by
// OpStoreSlot* with ImmI = 1 when at least one written slot on that shape object is NOT
// already proven non-nil (via OpLoadSlot* or OpGuardSlotTag) either in preheader / block 0
// before the first observable state mutation (which dominates all blocks) or earlier in the
// same block before the store. Overwriting an existing non-nil own slot on a non-proto table
// never invokes __newindex in Lua 5.5 even when the table has a metatable.
func markWrittenShapes(reg *LoopRegion) {
	block0NonNil := make(map[[2]int32]bool, 8)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpLoadSlotFloat, OpLoadSlotNumFloat, OpLoadSlotInt, OpLoadSlotTable, OpGuardSlotTag:
			block0NonNil[[2]int32{int32(in.Args[0]), in.AuxIdx}] = true
		}
	}
	if len(reg.Blocks) > 0 && reg.Blocks[0] != nil {
		for i := range reg.Blocks[0].Insts {
			in := &reg.Blocks[0].Insts[i]
			if in.Dead {
				continue
			}
			if mutatesObservableState(reg, in) {
				break
			}
			switch in.Op {
			case OpLoadSlotFloat, OpLoadSlotNumFloat, OpLoadSlotInt, OpLoadSlotTable, OpGuardSlotTag:
				block0NonNil[[2]int32{int32(in.Args[0]), in.AuxIdx}] = true
			}
		}
	}
	needsNoMeta := make(map[ValID]bool, 4)
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		seenNonNil := make(map[[2]int32]bool, 4)
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpLoadSlotFloat, OpLoadSlotNumFloat, OpLoadSlotInt, OpLoadSlotTable, OpGuardSlotTag:
				seenNonNil[[2]int32{int32(in.Args[0]), in.AuxIdx}] = true
			case OpStoreSlotFloat, OpStoreSlotInt:
				k := [2]int32{int32(in.Args[0]), in.AuxIdx}
				if !block0NonNil[k] && !seenNonNil[k] {
					needsNoMeta[in.Args[0]] = true
				}
			}
		}
	}
	if len(needsNoMeta) == 0 {
		return
	}
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && (in.Op == OpGuardShape || in.Op == OpGuardShapeDyn) && needsNoMeta[in.ID] {
			in.ImmI = 1
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && (in.Op == OpGuardShape || in.Op == OpGuardShapeDyn) && needsNoMeta[in.ID] {
				in.ImmI = 1
			}
		}
	}
}

// elimDeadLoopVars removes writes to non-live-out, non-index, non-closed-upvalue LoopVars
// that are only ever read by their own self-update assignments (e.g. an unused inner `for` index).
func elimDeadLoopVars(reg *LoopRegion) {
	if reg == nil || len(reg.Vars) == 0 {
		return
	}
	for pass := 0; pass < 4; pass++ {
		// Assign each ValID across the whole region an owner:
		//   0    = unused
		//   vi+1 = every use feeds pure self-update chain(s) for OpSetVar(vi, ...)
		//   -1   = used externally (side effect, deopt, branch, terminator, or conflicting vars)
		owner := make(map[ValID]int)
		mark := func(id ValID, tag int) bool {
			if id == NoVal || tag == 0 {
				return false
			}
			prev := owner[id]
			if prev == -1 || prev == tag {
				return false
			}
			if prev == 0 {
				owner[id] = tag
			} else {
				owner[id] = -1
			}
			return true
		}
		// 1. Seed owners from all OpSetVar, side-effecting / deoptable / void insts, and Terms.
		for _, blk := range reg.Blocks {
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				if in.Op == OpSetVar {
					vi := int(in.AuxIdx)
					if vi >= 0 && vi < len(reg.Vars) {
						mark(in.Args[0], vi+1)
					} else {
						mark(in.Args[0], -1)
					}
					continue
				}
				if in.ID == NoVal || hasSideEffect(in) || canDeoptMidLoop(in) {
					for k := uint8(0); k < in.NumArgs; k++ {
						mark(in.Args[k], -1)
					}
				}
			}
			if blk.Term.Kind == TermCondBr {
				mark(blk.Term.CondVal, -1)
			}
			mark(blk.Term.BatchPollCnt, -1)
			mark(blk.Term.BatchPollLo, -1)
		}
		// 2. Propagate owners backwards through pure instructions until fixed point.
		//    Region-wide propagation handles cross-block uses and multi-use conflicts soundly.
		prop := true
		for prop {
			prop = false
			for _, blk := range reg.Blocks {
				for i := len(blk.Insts) - 1; i >= 0; i-- {
					in := &blk.Insts[i]
					if in.Dead || in.Op == OpSetVar || in.ID == NoVal {
						continue
					}
					if hasSideEffect(in) || canDeoptMidLoop(in) {
						continue
					}
					o := owner[in.ID]
					if o == 0 {
						continue
					}
					for k := uint8(0); k < in.NumArgs; k++ {
						if mark(in.Args[k], o) {
							prop = true
						}
					}
				}
			}
		}
		// 3. Any OpGetVar(vi) whose owner is not vi+1 (including 0 / unreferenced
		//    post-hoist GetVars whose LoopVar is still materialized on poll/deopt,
		//    such as awfy/NBody after hoistInnerWhileInvariantSlots) keeps vi alive.
		usedOutside := make([]bool, len(reg.Vars))
		for _, blk := range reg.Blocks {
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead || in.Op != OpGetVar {
					continue
				}
				vi := int(in.AuxIdx)
				if vi < 0 || vi >= len(reg.Vars) {
					continue
				}
				if owner[in.ID] != vi+1 {
					usedOutside[vi] = true
				}
			}
		}
		changed := false
		for vi, lv := range reg.Vars {
			if lv.LiveOut || lv.IsForIdx || lv.IsClosedUV || usedOutside[vi] {
				continue
			}
			// Only kill pure, non-deoptable SetVar(vi, ...).
			for _, blk := range reg.Blocks {
				for i := range blk.Insts {
					in := &blk.Insts[i]
					if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == vi {
						in.Dead = true
						changed = true
					}
				}
			}
		}
		if !changed {
			break
		}
	}
}

// foldExitOnlyBoolFlag optimizes an inner loop whose head block exits when a TBool flag
// `v` is true (e.g. `while not escape and z < 50 do ... if cond then escape = true end end`),
// where every assignment setting `v` to true immediately flows through only dead updates
// to the head block's exit edge. Redirecting those blocks directly to `exitBlk` proves `v`
// is always false at the loop head, eliminating the per-iteration flag branch.
func foldExitOnlyBoolFlag(reg *LoopRegion) {
	if reg == nil || !reg.HasInnerWhile || reg.InnerWhileHeadBlk < 0 || reg.InnerWhileHeadBlk >= len(reg.Blocks) {
		return
	}
	blkByID := make(map[int]*Block, len(reg.Blocks))
	for _, blk := range reg.Blocks {
		blkByID[blk.ID] = blk
	}
	hb := blkByID[reg.InnerWhileHeadBlk]
	if hb == nil || hb.Term.Kind != TermCondBr {
		return
	}
	// Match head condition: OpGetVar(flag) -> (exit, cont) OR OpNotB(OpGetVar(flag)) -> (exit, cont).
	flagVar := -1
	exitIfTrue := false
	exitID, contID := hb.Term.Succ[0], hb.Term.Succ[1]
	condInst := findLiveDefInBlock(hb, hb.Term.CondVal)
	if condInst == nil {
		return
	}
	if condInst.Op == OpNotB {
		src := findLiveDefInBlock(hb, condInst.Args[0])
		if src == nil || src.Op != OpGetVar {
			return
		}
		flagVar = int(src.AuxIdx)
		exitIfTrue = false
	} else if condInst.Op == OpGetVar {
		flagVar = int(condInst.AuxIdx)
		exitIfTrue = true
	} else {
		return
	}
	if flagVar < 0 || flagVar >= len(reg.Vars) || reg.Vars[flagVar].Type != TBool {
		return
	}
	// Require head block to have no writes/side-effects (only reads of flagVar and CondVal).
	for i := range hb.Insts {
		in := &hb.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == OpGetVar && int(in.AuxIdx) == flagVar {
			continue
		}
		if in.ID == condInst.ID {
			continue
		}
		return
	}
	// Helper: find constant bool written to flagVar in a block (if written once with const bool).
	constBoolWrite := func(blk *Block) (int64, bool, bool) {
		found := false
		var val int64
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.Op != OpSetVar || int(in.AuxIdx) != flagVar {
				continue
			}
			if found {
				return 0, true, false
			}
			src := findLiveDefInBlock(blk, in.Args[0])
			if src == nil || src.Op != OpConstBool {
				return 0, true, false
			}
			found = true
			val = src.ImmI
		}
		return val, found, found
	}
	exitVal := int64(0)
	if exitIfTrue {
		exitVal = 1
	}
	contVal := int64(1 - exitVal)

	// Check every block that writes flagVar:
	// - blocks before head must write contVal (and there must be at least one before/outside cycle);
	// - blocks inside/after head that write exitVal must jump to head (possibly via a single
	//   step block whose only writes are to non-live-out vars never read outside the inner cycle).
	// Collect inner-cycle blocks conservatively (blocks reachable from contID before exitID).
	inCycle := make(map[int]bool)
	work := []int{hb.ID, contID}
	for len(work) > 0 {
		id := work[len(work)-1]
		work = work[:len(work)-1]
		if id == exitID || inCycle[id] {
			continue
		}
		b := blkByID[id]
		if b == nil {
			continue
		}
		inCycle[id] = true
		switch b.Term.Kind {
		case TermJump:
			work = append(work, b.Term.Succ[0])
		case TermCondBr:
			work = append(work, b.Term.Succ[0], b.Term.Succ[1])
		}
	}
	// Check which vars are live at exitID (conservatively: any var read in any block outside inCycle, or LiveOut).
	liveAtExit := make(map[int]bool)
	for vi, lv := range reg.Vars {
		if lv.LiveOut || lv.IsClosedUV {
			liveAtExit[vi] = true
		}
	}
	for _, blk := range reg.Blocks {
		if inCycle[blk.ID] {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpGetVar {
				liveAtExit[int(in.AuxIdx)] = true
			}
		}
	}
	isDeadStepToHead := func(b *Block) bool {
		if b == nil || b.Term.Kind != TermJump || b.Term.Succ[0] != hb.ID {
			return false
		}
		for i := range b.Insts {
			in := &b.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op == OpSetVar {
				if liveAtExit[int(in.AuxIdx)] {
					return false
				}
				continue
			}
			if hasSideEffect(in) || canDeoptMidLoop(in) {
				return false
			}
		}
		return true
	}
	var redirects []*Block
	sawContWrite := false
	for _, blk := range reg.Blocks {
		v, wrote, isConst := constBoolWrite(blk)
		if !wrote {
			continue
		}
		if !isConst {
			return
		}
		if v == contVal {
			sawContWrite = true
			continue
		}
		// v == exitVal: must be inCycle and lead directly to hb (or via one dead step block to hb).
		if !inCycle[blk.ID] || blk.Term.Kind != TermJump {
			return
		}
		tgt := blk.Term.Succ[0]
		if tgt != hb.ID && !isDeadStepToHead(blkByID[tgt]) {
			return
		}
		redirects = append(redirects, blk)
	}
	if !sawContWrite || len(redirects) == 0 {
		return
	}
	// Make sure flagVar is initialized to contVal before head on ALL paths reaching hb from outside inCycle.
	// Check that no block outside inCycle fails to initialize flagVar before reaching hb (common case:
	// sole pre-head block wrote contVal — verify single pred outside inCycle wrote contVal).
	outsidePreds := 0
	outsideOK := false
	for _, blk := range reg.Blocks {
		if inCycle[blk.ID] {
			continue
		}
		reachesHB := (blk.Term.Kind == TermJump && blk.Term.Succ[0] == hb.ID) ||
			(blk.Term.Kind == TermCondBr && (blk.Term.Succ[0] == hb.ID || blk.Term.Succ[1] == hb.ID))
		if reachesHB {
			outsidePreds++
			v, _, isConst := constBoolWrite(blk)
			if isConst && v == contVal {
				outsideOK = true
			}
		}
	}
	if outsidePreds != 1 || !outsideOK {
		return
	}
	// Apply redirects and retarget head!
	for _, blk := range redirects {
		blk.Term.Succ[0] = exitID
	}
	// Now hb is always entered with flagVar == contVal, so fold hb -> TermJump(contID)
	// and redirect all edges targeting hb to contID, making contID the new InnerWhileHeadBlk.
	hb.Term.Kind = TermJump
	hb.Term.CondVal = NoVal
	hb.Term.Succ = [2]int{contID, -1}
	for _, blk := range reg.Blocks {
		if blk.ID == hb.ID {
			continue
		}
		switch blk.Term.Kind {
		case TermJump:
			if blk.Term.Succ[0] == hb.ID {
				blk.Term.Succ[0] = contID
			}
		case TermCondBr:
			if blk.Term.Succ[0] == hb.ID {
				blk.Term.Succ[0] = contID
			}
			if blk.Term.Succ[1] == hb.ID {
				blk.Term.Succ[1] = contID
			}
		}
	}
	reg.InnerWhileHeadBlk = contID
}

func findLiveDefInBlock(blk *Block, id ValID) *Inst {
	if blk == nil || id == NoVal {
		return nil
	}
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if !in.Dead && in.ID == id {
			return in
		}
	}
	return nil
}

// detectBoundedInnerWhile proves an upper bound on inner while-loop iterations when a TInt
// loop variable starts at constant `lo`, exits at InnerWhileHeadBlk on `v >= hi` or `v > hi`
// (constant `hi`), and is only incremented by +1 on every backedge — or for a lowered countdown
// inner `for` loop (`cnt = hi-lo`, exit on `cnt == 0`, step `cnt -= 1`). When 1 <= bound <= 255,
// sets reg.InnerWhileConstIters so poll is reserved once at inner entry instead of every iter.
func detectBoundedInnerWhile(reg *LoopRegion) {
	if reg == nil || !reg.HasInnerWhile || reg.InnerWhileConstIters != 0 {
		return
	}
	hbID := reg.InnerWhileHeadBlk
	if hbID < 0 || hbID >= len(reg.Blocks) {
		return
	}
	blkByID := make(map[int]*Block, len(reg.Blocks))
	for _, blk := range reg.Blocks {
		blkByID[blk.ID] = blk
	}
	hb := blkByID[hbID]
	if hb == nil || hb.Term.Kind != TermCondBr {
		return
	}
	preDef := make(map[ValID]*Inst, len(reg.Preheader))
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead {
			preDef[reg.Preheader[i].ID] = &reg.Preheader[i]
		}
	}
	reachable := make(map[int]bool, len(reg.Blocks))
	preds := make(map[int][]int, len(reg.Blocks))
	if len(reg.Blocks) > 0 {
		work := []int{reg.Blocks[0].ID}
		for len(work) > 0 {
			id := work[len(work)-1]
			work = work[:len(work)-1]
			if reachable[id] {
				continue
			}
			b := blkByID[id]
			if b == nil {
				continue
			}
			reachable[id] = true
			switch b.Term.Kind {
			case TermJump:
				preds[b.Term.Succ[0]] = append(preds[b.Term.Succ[0]], id)
				work = append(work, b.Term.Succ[0])
			case TermCondBr:
				preds[b.Term.Succ[0]] = append(preds[b.Term.Succ[0]], id)
				work = append(work, b.Term.Succ[0])
				if b.Term.Succ[1] != b.Term.Succ[0] {
					preds[b.Term.Succ[1]] = append(preds[b.Term.Succ[1]], id)
					work = append(work, b.Term.Succ[1])
				}
			}
		}
	}
	var constIntOf func(blk *Block, id ValID, depth int) (int64, bool)
	constIntOf = func(blk *Block, id ValID, depth int) (int64, bool) {
		if depth > 6 {
			return 0, false
		}
		if in := findLiveDefInBlock(blk, id); in != nil {
			switch in.Op {
			case OpConstInt:
				return in.ImmI, true
			case OpSubI:
				a, okA := constIntOf(blk, in.Args[0], depth+1)
				b, okB := constIntOf(blk, in.Args[1], depth+1)
				if okA && okB {
					if (b > 0 && a < math.MinInt64+b) || (b < 0 && a > math.MaxInt64+b) {
						return 0, false
					}
					return a - b, true
				}
			case OpGetVar:
				vi := int(in.AuxIdx)
				seen := false
				for i := len(blk.Insts) - 1; i >= 0; i-- {
					sw := &blk.Insts[i]
					if sw.Dead {
						continue
					}
					if sw.ID == in.ID {
						seen = true
						continue
					}
					if seen && sw.Op == OpSetVar && int(sw.AuxIdx) == vi {
						return constIntOf(blk, sw.Args[0], depth+1)
					}
				}
				if ps := preds[blk.ID]; len(ps) == 1 {
					pb := blkByID[ps[0]]
					for i := len(pb.Insts) - 1; i >= 0; i-- {
						sw := &pb.Insts[i]
						if !sw.Dead && sw.Op == OpSetVar && int(sw.AuxIdx) == vi {
							return constIntOf(pb, sw.Args[0], depth+1)
						}
					}
				}
			}
		}
		if in := preDef[id]; in != nil && in.Op == OpConstInt {
			return in.ImmI, true
		}
		return 0, false
	}
	canReachHB := func(start int) bool {
		seen := make(map[int]bool, len(reg.Blocks))
		work := []int{start}
		for len(work) > 0 {
			id := work[len(work)-1]
			work = work[:len(work)-1]
			if id == hbID {
				return true
			}
			if seen[id] {
				continue
			}
			seen[id] = true
			b := blkByID[id]
			if b == nil {
				continue
			}
			switch b.Term.Kind {
			case TermJump:
				work = append(work, b.Term.Succ[0])
			case TermCondBr:
				work = append(work, b.Term.Succ[0], b.Term.Succ[1])
			}
		}
		return false
	}
	tryCountdown := func() bool {
		var entryBlks, backBlks []*Block
		for _, blk := range reg.Blocks {
			if !reachable[blk.ID] {
				continue
			}
			jumpsToHB := (blk.Term.Kind == TermJump && blk.Term.Succ[0] == hbID) ||
				(blk.Term.Kind == TermCondBr && (blk.Term.Succ[0] == hbID || blk.Term.Succ[1] == hbID))
			if !jumpsToHB {
				continue
			}
			if blk.ID < hbID {
				entryBlks = append(entryBlks, blk)
			} else {
				backBlks = append(backBlks, blk)
			}
		}
		if len(entryBlks) == 0 || len(backBlks) != 1 {
			return false
		}
		stepBlk := backBlks[0]
		if stepBlk.Term.Kind != TermJump || stepBlk.Term.Succ[0] != hbID {
			return false
		}
		cntVar := -1
		writes := 0
		for i := range stepBlk.Insts {
			in := &stepBlk.Insts[i]
			if !in.Dead && in.Op == OpSetVar {
				writes++
				src := findLiveDefInBlock(stepBlk, in.Args[0])
				if src == nil || src.Op != OpAddIImm || src.ImmI != -1 {
					return false
				}
				g := findLiveDefInBlock(stepBlk, src.Args[0])
				if g == nil || g.Op != OpGetVar || int(g.AuxIdx) != int(in.AuxIdx) {
					return false
				}
				cntVar = int(in.AuxIdx)
			}
		}
		if writes != 1 || cntVar < 0 || cntVar >= len(reg.Vars) || reg.Vars[cntVar].Type != TInt {
			return false
		}
		stepPreds := preds[stepBlk.ID]
		if len(stepPreds) == 0 {
			return false
		}
		for _, pid := range stepPreds {
			if pid < hbID {
				return false
			}
			pb := blkByID[pid]
			if pb == nil || pb.Term.Kind != TermCondBr {
				return false
			}
			c := findLiveDefInBlock(pb, pb.Term.CondVal)
			if c == nil || c.Op != OpCmpI {
				return false
			}
			lhs := findLiveDefInBlock(pb, c.Args[0])
			rhsVal, okR := constIntOf(pb, c.Args[1], 0)
			if lhs == nil || lhs.Op != OpGetVar || int(lhs.AuxIdx) != cntVar || !okR || rhsVal != 0 {
				return false
			}
			if c.AuxCond == CmpNE && pb.Term.Succ[0] == stepBlk.ID && pb.Term.Succ[1] != stepBlk.ID {
				if canReachHB(pb.Term.Succ[1]) {
					return false
				}
			} else if c.AuxCond == CmpEQ && pb.Term.Succ[1] == stepBlk.ID && pb.Term.Succ[0] != stepBlk.ID {
				if canReachHB(pb.Term.Succ[0]) {
					return false
				}
			} else {
				return false
			}
		}
		var initN int64
		for i, eb := range entryBlks {
			found := false
			for j := len(eb.Insts) - 1; j >= 0; j-- {
				in := &eb.Insts[j]
				if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == cntVar {
					v, ok := constIntOf(eb, in.Args[0], 0)
					if !ok || v < 0 || v > 254 {
						return false
					}
					if i == 0 {
						initN = v
					} else if v != initN {
						return false
					}
					found = true
					break
				}
			}
			if !found {
				return false
			}
		}
		// Only blocks inside the inner loop cycle (that can reach hbID) may affect cntVar.
		for _, blk := range reg.Blocks {
			if blk.ID < hbID || blk.ID == stepBlk.ID || !reachable[blk.ID] || !canReachHB(blk.ID) {
				continue
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == cntVar {
					return false
				}
			}
		}
		reg.InnerWhileConstIters = initN + 1
		return true
	}
	if tryCountdown() {
		return
	}
	cond := findLiveDefInBlock(hb, hb.Term.CondVal)
	if cond == nil || cond.Op != OpCmpI {
		return
	}
	if cond.AuxCond != CmpGE && cond.AuxCond != CmpGT {
		return
	}
	// Ensure the true edge (cond holds: cntVar >= hi or > hi) actually exits the inner loop
	// rather than continuing back to hbID.
	if canReachHB(hb.Term.Succ[0]) {
		return
	}
	lhs := findLiveDefInBlock(hb, cond.Args[0])
	if lhs == nil || lhs.Op != OpGetVar {
		return
	}
	cntVar := int(lhs.AuxIdx)
	if cntVar < 0 || cntVar >= len(reg.Vars) || reg.Vars[cntVar].Type != TInt {
		return
	}
	hi, okHi := constIntOf(hb, cond.Args[1], 0)
	if !okHi {
		return
	}
	// Check every reachable block jumping into hbID:
	// - blocks with ID < hbID (outside entries) must initialize cntVar to a constant lo;
	// - blocks with ID >= hbID (backedges) must update cntVar = cntVar + 1.
	entryPreds := 0
	var lo int64
	backPreds := 0
	for _, blk := range reg.Blocks {
		if !reachable[blk.ID] {
			continue
		}
		jumpsToHB := (blk.Term.Kind == TermJump && blk.Term.Succ[0] == hbID) ||
			(blk.Term.Kind == TermCondBr && (blk.Term.Succ[0] == hbID || blk.Term.Succ[1] == hbID))
		if !jumpsToHB {
			continue
		}
		if blk.ID < hbID {
			var found bool
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == cntVar {
					v, ok := constIntOf(blk, in.Args[0], 0)
					if !ok {
						return
					}
					if entryPreds == 0 {
						lo = v
					} else if v != lo {
						return
					}
					found = true
				}
			}
			if !found {
				return
			}
			entryPreds++
		} else {
			// Must uniquely step cntVar by +1 (exactly one write).
			okStep := false
			stepWrites := 0
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == cntVar {
					stepWrites++
					src := findLiveDefInBlock(blk, in.Args[0])
					if src != nil && src.Op == OpAddIImm && src.ImmI == 1 {
						if g := findLiveDefInBlock(blk, src.Args[0]); g != nil && g.Op == OpGetVar && int(g.AuxIdx) == cntVar {
							okStep = true
						}
					}
				}
			}
			if !okStep || stepWrites != 1 {
				return
			}
			backPreds++
		}
	}
	if entryPreds == 0 || backPreds == 0 {
		return
	}
	// Ensure no other block inside the inner loop cycle (ID >= hbID) writes cntVar.
	for _, blk := range reg.Blocks {
		if blk.ID < hbID {
			continue
		}
		isBack := (blk.Term.Kind == TermJump && blk.Term.Succ[0] == hbID) ||
			(blk.Term.Kind == TermCondBr && (blk.Term.Succ[0] == hbID || blk.Term.Succ[1] == hbID))
		if isBack {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpSetVar && int(in.AuxIdx) == cntVar {
				return
			}
		}
	}
	// Also ensure `blk.ID` for entryPreds cannot be jumped over without writing cntVar;
	// check exact bound (inclusive of the final exit check).
	if hi < lo {
		return
	}
	if cond.AuxCond == CmpGT && hi == math.MaxInt64 {
		return
	}
	diff := uint64(hi) - uint64(lo)
	if diff >= 255 {
		return
	}
	bound := diff + 1
	if cond.AuxCond == CmpGT {
		bound++
	}
	if bound >= 1 && bound <= 255 {
		reg.InnerWhileConstIters = int64(bound)
	}
}

// runUniformShapeBCE proves that a single TArrGeneric array contains
// only non-proto tables of one shapeRef whose loop-accessed slots are all uniform,
// hoisting the check once to the preheader (OpGuardArrUniformShape) so nested loops
// like NBody and Bounce can compile cleanly with zero mid-loop deopts or per-element tag checks.
func runUniformShapeBCE(reg *LoopRegion) {
	if reg == nil || reg.NoUniformShape || reg.Kind != LoopForInt || !reg.HasConstStep || reg.ConstStep != 1 || reg.HasInnerFor {
		return
	}
	hasGenArr := false
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && (in.Op == OpGuardTableArr || in.Op == OpGuardValArr) && in.Type == TArrGeneric {
			hasGenArr = true
			break
		}
	}
	if !hasGenArr {
		return
	}
	isPre := make(map[ValID]bool, len(reg.Preheader))
	preDef := make(map[ValID]*Inst, len(reg.Preheader))
	var arrVal ValID = NoVal
	arrSlot := -1
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		isPre[in.ID] = true
		preDef[in.ID] = in
		if (in.Op == OpGuardTableArr || in.Op == OpGuardValArr) && in.Type == TArrGeneric {
			if arrVal != NoVal {
				// Stick to single generic array for clear, conservative proof.
				return
			}
			arrVal = in.ID
			if in.Op == OpGuardTableArr && in.UpvalIdx < 0 {
				arrSlot = int(in.Slot)
			}
		}
	}
	if arrVal == NoVal {
		return
	}
	// Reject if any store mutates arrVal or could alias/change table elements.
	// OpStoreSlotInt / OpStoreSlotFloat are verified below against uniform shapeObjs.
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				if in.Args[0] == arrVal {
					return
				}
			case OpStoreArrTable:
				return
			}
		}
	}
	outerIdxVar := -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			outerIdxVar = i
			break
		}
	}
	constIntOf := func(v ValID, def map[ValID]*Inst) (int64, bool) {
		if in := def[v]; in != nil && in.Op == OpConstInt {
			return in.ImmI, true
		}
		if in := preDef[v]; in != nil && in.Op == OpConstInt {
			return in.ImmI, true
		}
		return 0, false
	}
	// Map inner-for idxVar -> preheader hiVal if HasInnerWhile.
	type innerBound struct {
		hiVal           ValID
		needsOuterRange bool
		hoistLen        *Inst
	}
	innerBounds := make(map[int]innerBound)
	if reg.HasInnerWhile && outerIdxVar >= 0 {
		blkByID := make(map[int]*Block, len(reg.Blocks))
		preds := make(map[int][]int, len(reg.Blocks))
		for _, blk := range reg.Blocks {
			blkByID[blk.ID] = blk
			switch blk.Term.Kind {
			case TermJump:
				preds[blk.Term.Succ[0]] = append(preds[blk.Term.Succ[0]], blk.ID)
			case TermCondBr:
				preds[blk.Term.Succ[0]] = append(preds[blk.Term.Succ[0]], blk.ID)
				preds[blk.Term.Succ[1]] = append(preds[blk.Term.Succ[1]], blk.ID)
			}
		}
		for _, entryBlk := range reg.Blocks {
			if entryBlk.Term.Kind != TermCondBr || len(preds[entryBlk.ID]) != 1 {
				continue
			}
			predBlk := blkByID[preds[entryBlk.ID][0]]
			if predBlk == nil || predBlk.Term.Kind != TermJump || predBlk.Term.Succ[0] != entryBlk.ID || predBlk.ID == entryBlk.ID {
				continue
			}
			// Track last assignment to each LoopVar in predBlk (only single-pred jump into entryBlk).
			lastOuterOffset := make(map[int]bool)
			lastConstPos := make(map[int]bool)
			lastPreVal := make(map[int]ValID)
			lastHoistLen := make(map[int]*Inst)
			predDef := make(map[ValID]*Inst, len(predBlk.Insts))
			for i := range predBlk.Insts {
				in := &predBlk.Insts[i]
				if in.Dead {
					continue
				}
				predDef[in.ID] = in
				if in.Op != OpSetVar {
					continue
				}
				vi := int(in.AuxIdx)
				delete(lastOuterOffset, vi)
				delete(lastConstPos, vi)
				delete(lastPreVal, vi)
				delete(lastHoistLen, vi)
				if isPre[in.Args[0]] {
					lastPreVal[vi] = in.Args[0]
					continue
				}
				src := predDef[in.Args[0]]
				if src == nil {
					continue
				}
				if src.Op == OpConstInt && src.ImmI >= 1 {
					lastConstPos[vi] = true
				} else if src.Op == OpLenTable && src.NumArgs == 0 && predBlk.ID == 0 && arrSlot >= 0 && int(src.Slot) == arrSlot {
					lastPreVal[vi] = src.ID
					lastHoistLen[vi] = src
				} else if src.Op == OpGetVar && int(src.AuxIdx) == outerIdxVar {
					lastOuterOffset[vi] = true
				} else if src.Op == OpAddIImm && src.ImmI >= 0 && src.ImmI <= (1<<20) {
					if base := predDef[src.Args[0]]; base != nil && base.Op == OpGetVar && int(base.AuxIdx) == outerIdxVar {
						lastOuterOffset[vi] = true
					}
				}
			}
			// Inspect entryBlk for OP_FORPREP shape: CmpLE(loV, hiV) -> (bodyBlk, exitBlk),
			// SetVar(idxVar, loV), SetVar(cntVar, SubI(hiV, loV)).
			def := make(map[ValID]*Inst, len(entryBlk.Insts))
			writtenInEntry := make(map[int]bool)
			valOuterOffset := make(map[ValID]bool)
			valConstPos := make(map[ValID]bool)
			valPreID := make(map[ValID]ValID)
			valHoistLen := make(map[ValID]*Inst)
			var condInst *Inst
			loOK := false
			loNeedsOuter := false
			var loV, hiV, hiPre ValID = NoVal, NoVal, NoVal
			var hiHoist *Inst
			for i := range entryBlk.Insts {
				in := &entryBlk.Insts[i]
				if in.Dead {
					continue
				}
				def[in.ID] = in
				switch in.Op {
				case OpConstInt:
					if in.ImmI >= 1 {
						valConstPos[in.ID] = true
					}
				case OpGetVar:
					vi := int(in.AuxIdx)
					if !writtenInEntry[vi] {
						if vi == outerIdxVar || lastOuterOffset[vi] {
							valOuterOffset[in.ID] = true
						}
						if lastConstPos[vi] {
							valConstPos[in.ID] = true
						}
						if pv, ok := lastPreVal[vi]; ok {
							valPreID[in.ID] = pv
						}
						if hl, ok := lastHoistLen[vi]; ok {
							valHoistLen[in.ID] = hl
						}
					}
				case OpAddIImm:
					if in.ImmI >= 0 && in.ImmI <= (1<<20) && valOuterOffset[in.Args[0]] {
						valOuterOffset[in.ID] = true
					}
				case OpCmpI:
					if in.AuxCond == CmpLE && in.ID == entryBlk.Term.CondVal {
						condInst = in
						loV, hiV = in.Args[0], in.Args[1]
						if valConstPos[loV] {
							loOK = true
							loNeedsOuter = false
						} else if valOuterOffset[loV] {
							loOK = true
							loNeedsOuter = true
						}
						if isPre[hiV] {
							hiPre = hiV
						} else if pv, ok := valPreID[hiV]; ok {
							hiPre = pv
							hiHoist = valHoistLen[hiV]
						}
					}
				case OpSetVar:
					writtenInEntry[int(in.AuxIdx)] = true
				}
			}
			if condInst == nil || !loOK || hiPre == NoVal {
				continue
			}
			// Find unique SetVar(idxVar, loV) and SetVar(cntVar, SubI(hiV, loV)) in entryBlk.
			idxVar, cntVar := -1, -1
			idxWrites, cntWrites := 0, 0
			for i := range entryBlk.Insts {
				in := &entryBlk.Insts[i]
				if in.Dead || in.Op != OpSetVar {
					continue
				}
				vi := int(in.AuxIdx)
				if in.Args[0] == loV && vi != outerIdxVar {
					idxVar = vi
					idxWrites++
				} else if sub := def[in.Args[0]]; sub != nil && sub.Op == OpSubI && sub.Args[0] == hiV && sub.Args[1] == loV && vi != outerIdxVar {
					cntVar = vi
					cntWrites++
				}
			}
			if idxVar < 0 || cntVar < 0 || idxVar == cntVar || idxWrites != 1 || cntWrites != 1 {
				continue
			}
			// Verify bodyBlk has exactly 2 preds: entryBlk and stepBlk.
			bodyID := entryBlk.Term.Succ[0]
			if len(preds[bodyID]) != 2 {
				continue
			}
			stepID := -1
			if preds[bodyID][0] == entryBlk.ID {
				stepID = preds[bodyID][1]
			} else if preds[bodyID][1] == entryBlk.ID {
				stepID = preds[bodyID][0]
			} else {
				continue
			}
			stepBlk := blkByID[stepID]
			if stepBlk == nil || stepBlk.Term.Kind != TermJump || stepBlk.Term.Succ[0] != bodyID || len(preds[stepID]) != 1 {
				continue
			}
			loopBlk := blkByID[preds[stepID][0]]
			if loopBlk == nil || loopBlk.Term.Kind != TermCondBr || loopBlk.Term.Succ[0] != stepID {
				continue
			}
			// Verify loopBlk branches to stepBlk only when cntVar != 0 (or cntVar > 0).
			loopDef := make(map[ValID]*Inst, len(loopBlk.Insts))
			var loopCond *Inst
			for i := range loopBlk.Insts {
				in := &loopBlk.Insts[i]
				if in.Dead {
					continue
				}
				loopDef[in.ID] = in
				if in.ID == loopBlk.Term.CondVal {
					loopCond = in
				}
			}
			if loopCond == nil || loopCond.Op != OpCmpI || (loopCond.AuxCond != CmpNE && loopCond.AuxCond != CmpGT) {
				continue
			}
			c0 := loopDef[loopCond.Args[0]]
			z, okZ := constIntOf(loopCond.Args[1], loopDef)
			if c0 == nil || c0.Op != OpGetVar || int(c0.AuxIdx) != cntVar || !okZ || z != 0 {
				continue
			}
			// Verify stepBlk updates cntVar = cntVar - 1 and idxVar = idxVar + 1 (once each).
			stepDef := make(map[ValID]*Inst, len(stepBlk.Insts))
			stepIdxOK, stepCntOK := false, false
			stepIdxW, stepCntW := 0, 0
			for i := range stepBlk.Insts {
				in := &stepBlk.Insts[i]
				if in.Dead {
					continue
				}
				stepDef[in.ID] = in
				if in.Op != OpSetVar {
					continue
				}
				vi := int(in.AuxIdx)
				if vi == idxVar {
					stepIdxW++
					src := stepDef[in.Args[0]]
					if src != nil && src.Op == OpAddIImm && src.ImmI == 1 {
						if g := stepDef[src.Args[0]]; g != nil && g.Op == OpGetVar && int(g.AuxIdx) == idxVar {
							stepIdxOK = true
						}
					} else if src != nil && src.Op == OpAddI {
						g := stepDef[src.Args[0]]
						one, okOne := constIntOf(src.Args[1], stepDef)
						if g != nil && g.Op == OpGetVar && int(g.AuxIdx) == idxVar && okOne && one == 1 {
							stepIdxOK = true
						}
					}
				} else if vi == cntVar {
					stepCntW++
					src := stepDef[in.Args[0]]
					if src != nil && src.Op == OpAddIImm && src.ImmI == -1 {
						if g := stepDef[src.Args[0]]; g != nil && g.Op == OpGetVar && int(g.AuxIdx) == cntVar {
							stepCntOK = true
						}
					} else if src != nil && src.Op == OpSubI {
						g := stepDef[src.Args[0]]
						one, okOne := constIntOf(src.Args[1], stepDef)
						if g != nil && g.Op == OpGetVar && int(g.AuxIdx) == cntVar && okOne && one == 1 {
							stepCntOK = true
						}
					}
				}
			}
			if !stepIdxOK || !stepCntOK || stepIdxW != 1 || stepCntW != 1 {
				continue
			}
			// Verify no other block (except predBlk, entryBlk, stepBlk) writes idxVar or cntVar,
			// and entryBlk writes each of them only once.
			otherWrite := false
			for _, blk := range reg.Blocks {
				if blk.ID == predBlk.ID || blk.ID == stepBlk.ID {
					continue
				}
				iw, cw := 0, 0
				for i := range blk.Insts {
					in := &blk.Insts[i]
					if !in.Dead && in.Op == OpSetVar {
						if int(in.AuxIdx) == idxVar {
							iw++
						} else if int(in.AuxIdx) == cntVar {
							cw++
						}
					}
				}
				if blk.ID == entryBlk.ID {
					if iw != 1 || cw != 1 {
						otherWrite = true
						break
					}
				} else if iw > 0 || cw > 0 {
					otherWrite = true
					break
				}
			}
			if otherWrite {
				continue
			}
			innerBounds[idxVar] = innerBound{hiVal: hiPre, needsOuterRange: loNeedsOuter, hoistLen: hiHoist}
		}
	}
	hasOuterRange := false
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpGuardRange && in.Args[0] == arrVal && in.NumArgs == 1 && in.ImmI == 0 && in.ImmI2 == 0 {
			hasOuterRange = true
			break
		}
	}
	// Collect OpLoadArrTable(arrVal, idx) and track derived table ValIDs (including TTable LoopVars).
	var loads []*Inst
	var neededHi []ValID
	var hoistLens []*Inst
	seenHi := make(map[ValID]bool)
	tblFromArr := make(map[ValID]bool)
	varFromArr := make(map[int]bool)
	for _, blk := range reg.Blocks {
		def := make(map[ValID]*Inst, len(blk.Insts))
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			def[in.ID] = in
			if in.Op != OpLoadArrTable || in.Args[0] != arrVal {
				continue
			}
			if !in.BCE {
				iv, ok := def[in.Args[1]]
				if !ok || iv.Op != OpGetVar {
					return
				}
				ib, ok := innerBounds[int(iv.AuxIdx)]
				if !ok {
					return
				}
				if ib.needsOuterRange && !hasOuterRange {
					return
				}
				if !seenHi[ib.hiVal] {
					seenHi[ib.hiVal] = true
					neededHi = append(neededHi, ib.hiVal)
					if ib.hoistLen != nil {
						hoistLens = append(hoistLens, ib.hoistLen)
					}
				}
			} else if !hasOuterRange {
				return
			}
			loads = append(loads, in)
			tblFromArr[in.ID] = true
		}
	}
	if len(loads) == 0 {
		return
	}
	// Propagate table provenance through TTable LoopVars.
	for pass := 0; pass < 3; pass++ {
		changed := false
		for _, blk := range reg.Blocks {
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				if in.Op == OpSetVar && tblFromArr[in.Args[0]] && int(in.AuxIdx) >= 0 && int(in.AuxIdx) < len(reg.Vars) && reg.Vars[in.AuxIdx].Type == TTable {
					if !varFromArr[int(in.AuxIdx)] {
						varFromArr[int(in.AuxIdx)] = true
						changed = true
					}
				} else if in.Op == OpGetVar && varFromArr[int(in.AuxIdx)] {
					if !tblFromArr[in.ID] {
						tblFromArr[in.ID] = true
						changed = true
					}
				}
			}
		}
		if !changed {
			break
		}
	}
	// Collect all OpGuardShape on derived tables; require one shapeRef and non-poly mode.
	var shapeRef uint32
	needNoMeta := false
	var guards []*Inst
	shapeObjs := make(map[ValID]bool)
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.Op != OpGuardShape || !tblFromArr[in.Args[0]] {
				continue
			}
			if in.ImmI2 != 0 {
				return
			}
			if len(guards) == 0 {
				shapeRef = in.AuxU32
			} else if in.AuxU32 != shapeRef {
				return
			}
			if in.ImmI != 0 {
				needNoMeta = true
			}
			guards = append(guards, in)
			shapeObjs[in.ID] = true
		}
	}
	if len(guards) == 0 {
		return
	}
	// Ensure every slot access on shapeObjs is homogeneously float64 OR int64 (slot < 64),
	// and no OpStoreSlotFloat/OpStoreSlotInt outside shapeObjs can alias/corrupt slot tags.
	var slotMask uint64
	sawFloat, sawInt := false, false
	var slotLoads []*Inst
	var slotStores []*Inst
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpLoadSlotFloat:
				if shapeObjs[in.Args[0]] {
					if in.AuxIdx < 0 || in.AuxIdx >= 64 || sawInt {
						return
					}
					sawFloat = true
					slotMask |= 1 << uint(in.AuxIdx)
					slotLoads = append(slotLoads, in)
				}
			case OpStoreSlotFloat:
				if !shapeObjs[in.Args[0]] || in.AuxIdx < 0 || in.AuxIdx >= 64 || sawInt {
					return
				}
				sawFloat = true
				slotMask |= 1 << uint(in.AuxIdx)
				slotStores = append(slotStores, in)
			case OpLoadSlotInt:
				if shapeObjs[in.Args[0]] {
					if in.AuxIdx < 0 || in.AuxIdx >= 64 || sawFloat {
						return
					}
					sawInt = true
					slotMask |= 1 << uint(in.AuxIdx)
					slotLoads = append(slotLoads, in)
				}
			case OpStoreSlotInt:
				if !shapeObjs[in.Args[0]] || in.AuxIdx < 0 || in.AuxIdx >= 64 || sawFloat {
					return
				}
				sawInt = true
				slotMask |= 1 << uint(in.AuxIdx)
				slotStores = append(slotStores, in)
			case OpLoadSlotNumFloat, OpLoadSlotTable, OpGuardSlotTag:
				if shapeObjs[in.Args[0]] {
					return
				}
			}
		}
	}
	// Hoist any block-0 OpLenTable feeding inner loop upper bounds before emitting OpGuardIntLELen.
	for _, hl := range hoistLens {
		reg.Preheader = append(reg.Preheader, *hl)
		hl.Dead = true
	}
	// Emit preheader guards.
	for _, hiV := range neededHi {
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       reg.newVal(),
			Op:       OpGuardIntLELen,
			Type:     TUnknown,
			Args:     [3]ValID{arrVal, hiV, NoVal},
			NumArgs:  2,
			UpvalIdx: -1,
		})
	}
	modeFlags := int64(0)
	if needNoMeta {
		modeFlags |= 1
	}
	if sawInt {
		modeFlags |= 2
	}
	reg.Preheader = append(reg.Preheader, Inst{
		ID:       reg.newVal(),
		Op:       OpGuardArrUniformShape,
		Type:     TUnknown,
		Args:     [3]ValID{arrVal, NoVal, NoVal},
		NumArgs:  1,
		UpvalIdx: -1,
		AuxU32:   shapeRef,
		ImmU:     slotMask,
		ImmI:     modeFlags,
		ImmI2:    0,
	})
	for _, ld := range loads {
		ld.BCE = true
	}
	for _, g := range guards {
		g.BCE = true
	}
	for _, sl := range slotLoads {
		sl.BCE = true
	}
	for _, ss := range slotStores {
		ss.BCE = true
	}
}

// runInnerForBCE eliminates per-iteration bounds checks on array accesses indexed
// by the induction variable of a counted inner `for j = lo, hi` (step +1) loop
// lowered as HasInnerWhile, when lo >= 1 (constant) and hi is loop-invariant in
// the preheader, hoisting a single OpGuardIntLELen(arr, hi) to the preheader.
// This removes both the bounds check and the live arrLen register pressure inside
// inner loops such as SpectralNorm's Av/Atv.
func runInnerForBCE(reg *LoopRegion) {
	if reg == nil || reg.Kind != LoopForInt || !reg.HasInnerWhile || reg.HasInnerFor {
		return
	}
	isPre := make(map[ValID]bool, len(reg.Preheader))
	isPreArr := make(map[ValID]bool, len(reg.Preheader))
	preConstInt := make(map[ValID]int64, len(reg.Preheader))
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		isPre[in.ID] = true
		switch in.Op {
		case OpGuardTableArr, OpGuardCalleeUpvalArr, OpGuardValArr:
			isPreArr[in.ID] = true
		case OpConstInt:
			preConstInt[in.ID] = in.ImmI
		}
	}
	if len(isPreArr) == 0 {
		return
	}
	constIntOf := func(v ValID, def map[ValID]*Inst) (int64, bool) {
		if in := def[v]; in != nil && in.Op == OpConstInt {
			return in.ImmI, true
		}
		if c, ok := preConstInt[v]; ok {
			return c, true
		}
		return 0, false
	}
	blkByID := make(map[int]*Block, len(reg.Blocks))
	preds := make(map[int][]int, len(reg.Blocks))
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		blkByID[blk.ID] = blk
		switch blk.Term.Kind {
		case TermJump:
			preds[blk.Term.Succ[0]] = append(preds[blk.Term.Succ[0]], blk.ID)
		case TermCondBr:
			preds[blk.Term.Succ[0]] = append(preds[blk.Term.Succ[0]], blk.ID)
			preds[blk.Term.Succ[1]] = append(preds[blk.Term.Succ[1]], blk.ID)
		}
	}
	type innerForBound struct {
		bodyID int
		idxVar int
		hiPre  ValID
	}
	var bounds []innerForBound
	for _, entryBlk := range reg.Blocks {
		if entryBlk == nil || entryBlk.Term.Kind != TermCondBr || len(preds[entryBlk.ID]) != 1 {
			continue
		}
		predBlk := blkByID[preds[entryBlk.ID][0]]
		if predBlk == nil || predBlk.Term.Kind != TermJump || predBlk.Term.Succ[0] != entryBlk.ID || predBlk.ID == entryBlk.ID {
			continue
		}
		predDef := make(map[ValID]*Inst, len(predBlk.Insts))
		lastConstPos := make(map[int]bool)
		lastPreVal := make(map[int]ValID)
		for i := range predBlk.Insts {
			in := &predBlk.Insts[i]
			if in.Dead {
				continue
			}
			predDef[in.ID] = in
			if in.Op != OpSetVar {
				continue
			}
			vi := int(in.AuxIdx)
			delete(lastConstPos, vi)
			delete(lastPreVal, vi)
			if c, ok := constIntOf(in.Args[0], predDef); ok && c >= 1 {
				lastConstPos[vi] = true
			} else if isPre[in.Args[0]] {
				lastPreVal[vi] = in.Args[0]
			}
		}
		def := make(map[ValID]*Inst, len(entryBlk.Insts))
		writtenInEntry := make(map[int]bool)
		valLoPos := make(map[ValID]bool)
		valPreID := make(map[ValID]ValID)
		var condInst *Inst
		var loV, hiV, hiPre ValID = NoVal, NoVal, NoVal
		for i := range entryBlk.Insts {
			in := &entryBlk.Insts[i]
			if in.Dead {
				continue
			}
			def[in.ID] = in
			switch in.Op {
			case OpConstInt:
				if in.ImmI >= 1 {
					valLoPos[in.ID] = true
				}
			case OpGetVar:
				vi := int(in.AuxIdx)
				if !writtenInEntry[vi] {
					if lastConstPos[vi] {
						valLoPos[in.ID] = true
					}
					if pv, ok := lastPreVal[vi]; ok {
						valPreID[in.ID] = pv
					}
				}
			case OpCmpI:
				if in.AuxCond == CmpLE && in.ID == entryBlk.Term.CondVal {
					condInst = in
					loV, hiV = in.Args[0], in.Args[1]
					if isPre[hiV] {
						hiPre = hiV
					} else if pv, ok := valPreID[hiV]; ok {
						hiPre = pv
					}
				}
			case OpSetVar:
				writtenInEntry[int(in.AuxIdx)] = true
			}
		}
		if condInst == nil || !valLoPos[loV] || hiPre == NoVal {
			continue
		}
		idxVar, cntVar := -1, -1
		idxWrites, cntWrites := 0, 0
		for i := range entryBlk.Insts {
			in := &entryBlk.Insts[i]
			if in.Dead || in.Op != OpSetVar {
				continue
			}
			vi := int(in.AuxIdx)
			if in.Args[0] == loV {
				idxVar = vi
				idxWrites++
			} else if sub := def[in.Args[0]]; sub != nil && sub.Op == OpSubI && sub.Args[0] == hiV && sub.Args[1] == loV {
				cntVar = vi
				cntWrites++
			}
		}
		if idxVar < 0 || cntVar < 0 || idxVar == cntVar || idxWrites != 1 || cntWrites != 1 {
			continue
		}
		bodyID := entryBlk.Term.Succ[0]
		if len(preds[bodyID]) != 2 {
			continue
		}
		stepID := -1
		if preds[bodyID][0] == entryBlk.ID {
			stepID = preds[bodyID][1]
		} else if preds[bodyID][1] == entryBlk.ID {
			stepID = preds[bodyID][0]
		} else {
			continue
		}
		stepBlk := blkByID[stepID]
		if stepBlk == nil || stepBlk.Term.Kind != TermJump || stepBlk.Term.Succ[0] != bodyID || len(preds[stepID]) != 1 {
			continue
		}
		loopBlk := blkByID[preds[stepID][0]]
		if loopBlk == nil || loopBlk.Term.Kind != TermCondBr || loopBlk.Term.Succ[0] != stepID {
			continue
		}
		loopDef := make(map[ValID]*Inst, len(loopBlk.Insts))
		var loopCond *Inst
		for i := range loopBlk.Insts {
			in := &loopBlk.Insts[i]
			if in.Dead {
				continue
			}
			loopDef[in.ID] = in
			if in.ID == loopBlk.Term.CondVal {
				loopCond = in
			}
		}
		if loopCond == nil || loopCond.Op != OpCmpI || (loopCond.AuxCond != CmpNE && loopCond.AuxCond != CmpGT) {
			continue
		}
		c0 := loopDef[loopCond.Args[0]]
		z, okZ := constIntOf(loopCond.Args[1], loopDef)
		if c0 == nil || c0.Op != OpGetVar || int(c0.AuxIdx) != cntVar || !okZ || z != 0 {
			continue
		}
		stepDef := make(map[ValID]*Inst, len(stepBlk.Insts))
		stepIdxOK, stepCntOK := false, false
		stepIdxW, stepCntW := 0, 0
		for i := range stepBlk.Insts {
			in := &stepBlk.Insts[i]
			if in.Dead {
				continue
			}
			stepDef[in.ID] = in
			if in.Op != OpSetVar {
				continue
			}
			vi := int(in.AuxIdx)
			if vi == idxVar {
				stepIdxW++
				src := stepDef[in.Args[0]]
				if src != nil && src.Op == OpAddIImm && src.ImmI == 1 {
					if g := stepDef[src.Args[0]]; g != nil && g.Op == OpGetVar && int(g.AuxIdx) == idxVar {
						stepIdxOK = true
					}
				}
			} else if vi == cntVar {
				stepCntW++
				src := stepDef[in.Args[0]]
				if src != nil && src.Op == OpAddIImm && src.ImmI == -1 {
					if g := stepDef[src.Args[0]]; g != nil && g.Op == OpGetVar && int(g.AuxIdx) == cntVar {
						stepCntOK = true
					}
				}
			}
		}
		if !stepIdxOK || !stepCntOK || stepIdxW != 1 || stepCntW != 1 {
			continue
		}
		otherWrite := false
		for _, blk := range reg.Blocks {
			if blk == nil || blk.ID == predBlk.ID || blk.ID == stepBlk.ID {
				continue
			}
			iw, cw := 0, 0
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if !in.Dead && in.Op == OpSetVar {
					if int(in.AuxIdx) == idxVar {
						iw++
					} else if int(in.AuxIdx) == cntVar {
						cw++
					}
				}
			}
			if blk.ID == entryBlk.ID {
				if iw != 1 || cw != 1 {
					otherWrite = true
					break
				}
			} else if iw > 0 || cw > 0 {
				otherWrite = true
				break
			}
		}
		if otherWrite {
			continue
		}
		bounds = append(bounds, innerForBound{bodyID: bodyID, idxVar: idxVar, hiPre: hiPre})
	}
	if len(bounds) == 0 {
		return
	}
	type guardPair struct {
		arr ValID
		hi  ValID
	}
	emitted := make(map[guardPair]bool, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpGuardIntLELen {
			emitted[guardPair{arr: in.Args[0], hi: in.Args[1]}] = true
		}
	}
	for _, b := range bounds {
		blk := blkByID[b.bodyID]
		if blk == nil {
			continue
		}
		def := make(map[ValID]*Inst, len(blk.Insts))
		idxWritten := false
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			def[in.ID] = in
			if in.Op == OpSetVar && int(in.AuxIdx) == b.idxVar {
				idxWritten = true
				continue
			}
			if in.BCE || idxWritten {
				continue
			}
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				if !isPreArr[in.Args[0]] {
					continue
				}
				iv := def[in.Args[1]]
				if iv == nil || iv.Op != OpGetVar || int(iv.AuxIdx) != b.idxVar {
					continue
				}
				gp := guardPair{arr: in.Args[0], hi: b.hiPre}
				if !emitted[gp] {
					emitted[gp] = true
					reg.Preheader = append(reg.Preheader, Inst{
						ID:       reg.newVal(),
						Op:       OpGuardIntLELen,
						Type:     TUnknown,
						Args:     [3]ValID{gp.arr, gp.hi, NoVal},
						NumArgs:  2,
						UpvalIdx: -1,
					})
				}
				in.BCE = true
			}
		}
	}
}

func canDeoptMidLoop(in *Inst) bool {
	switch in.Op {
	case OpLenTable, OpLoadSlotTable, OpGuardValArr, OpGuardSlotTag, OpGuardSlotCalleePro, OpGuardDynamicRange, OpGuardDynamicRangeLen, OpGuardNotAlias, OpUnboxStr, OpGuardStrLen, OpLoadStrByte, OpGuardMetaNewIndexInc, OpNewTableSmall, OpLoadArrClosure, OpGuardCalleeClosedInt:
		return true
	case OpLoadArrTable, OpGuardShape, OpGuardShapeDyn, OpLoadUniformClosureUV:
		return !in.BCE
	case OpGuardInnerPoll:
		return in.ImmI != 0
	case OpIDivI, OpModI:
		return !in.BCE
	case OpLoadSlotFloat, OpLoadSlotNumFloat, OpLoadSlotInt, OpGuardMetaIndexLeaf, OpLoadProtoField:
		return !in.BCE
	case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
		return !in.BCE
	}
	return false
}

func mutatesState(op Op) bool {
	switch op {
	case OpSetVar, OpStoreClosedInt, OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable, OpStoreSlotFloat, OpStoreSlotInt, OpGuardMetaNewIndexInc:
		return true
	}
	return false
}

func mutatesObservableState(reg *LoopRegion, in *Inst) bool {
	if in.Op == OpSetVar && in.AuxIdx >= 0 && int(in.AuxIdx) < len(reg.Vars) {
		lv := &reg.Vars[in.AuxIdx]
		if lv.ZeroInit && !lv.LiveOut {
			return false
		}
	}
	return mutatesState(in.Op)
}

// verifyOrHoistDeoptSafety ensures that no mid-loop deoptable instruction can execute after
// any mutable state (LoopVar or Table memory) has been modified in the current iteration.
// For single-block object-update loops (e.g. NBody updating bj.vx/vy/vz after bivx/bivy/bivz),
// it hoists non-aliasing OpLoadSlot* reads on an already-guarded shape object above the first
// mutation so all field type guards run atomically before any write commits.
func verifyOrHoistDeoptSafety(reg *LoopRegion) bool {
	if reg.PreciseDeopt {
		return runPreciseNestBCEAndDCE(reg)
	}
	// Single-block hoist: lift OpLoadSlot* whose shape obj was defined before the first mutation
	// and whose slot index was not previously stored in this block.
	// Also lift OpLoadArrInt/Float/Bool above non-memory OpSetVar mutations (e.g. fannkuchredux
	// swap `q[i], q[j] = q[j], q[i]`) so all mid-loop deopts execute before any mutation commits.
	if len(reg.Blocks) >= 1 {
		blk := reg.Blocks[0]
		firstMut := -1
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && mutatesState(blk.Insts[i].Op) {
				firstMut = i
				break
			}
		}
		if firstMut >= 0 {
			defIdx := make(map[ValID]int, len(blk.Insts))
			for i := range blk.Insts {
				defIdx[blk.Insts[i].ID] = i
			}
			// Track written slot indices across ALL shape objects (two distinct SSA
			// shape objects may alias the exact same Table at runtime!).
			storedSlots := make(map[int32]bool)
			storedSlotKind := make(map[int32]Op)
			seenMemStore := false
			var hoisted []Inst
			hoistedAt := make(map[int]bool)
			hoistedSet := make(map[ValID]bool)
			for i := firstMut; i < len(blk.Insts); i++ {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				if in.Op == OpStoreArrInt || in.Op == OpStoreArrFlt || in.Op == OpStoreArrBool {
					seenMemStore = true
					continue
				}
				if in.Op == OpStoreSlotFloat || in.Op == OpStoreSlotInt {
					seenMemStore = true
					storedSlots[in.AuxIdx] = true
					if prev, exists := storedSlotKind[in.AuxIdx]; !exists {
						storedSlotKind[in.AuxIdx] = in.Op
					} else if prev != in.Op {
						storedSlotKind[in.AuxIdx] = OpNop
					}
					continue
				}
				if !seenMemStore && (in.Op == OpLoadArrInt || in.Op == OpLoadArrFloat || in.Op == OpLoadArrBool) && !in.BCE {
					arrV, idxV := in.Args[0], in.Args[1]
					arrOK := true
					if di, ok := defIdx[arrV]; ok && di >= firstMut && !hoistedSet[arrV] {
						arrOK = false
					}
					if arrOK {
						if di, ok := defIdx[idxV]; ok && di >= firstMut && !hoistedSet[idxV] {
							src := &blk.Insts[di]
							if src.Op == OpGetVar && !hoistedAt[di] {
								// Safe to hoist OpGetVar if its LoopVar wasn't written between firstMut and di.
								vWritten := false
								for j := firstMut; j < di; j++ {
									if !blk.Insts[j].Dead && blk.Insts[j].Op == OpSetVar && blk.Insts[j].AuxIdx == src.AuxIdx {
										vWritten = true
										break
									}
								}
								if !vWritten {
									hoisted = append(hoisted, *src)
									hoistedAt[di] = true
									hoistedSet[src.ID] = true
								}
							}
						}
						idxOK := true
						if di, ok := defIdx[idxV]; ok && di >= firstMut && !hoistedSet[idxV] {
							idxOK = false
						}
						if idxOK {
							hoisted = append(hoisted, *in)
							hoistedAt[i] = true
							hoistedSet[in.ID] = true
							continue
						}
					}
				}
				if in.Op == OpLoadSlotFloat || in.Op == OpLoadSlotNumFloat || in.Op == OpLoadSlotInt || in.Op == OpLoadSlotTable {
					obj := in.Args[0]
					if di, ok := defIdx[obj]; ok && di < firstMut {
						if !storedSlots[in.AuxIdx] {
							hoisted = append(hoisted, *in)
							hoistedAt[i] = true
						} else if (in.Op == OpLoadSlotFloat && storedSlotKind[in.AuxIdx] == OpStoreSlotFloat) ||
							(in.Op == OpLoadSlotInt && storedSlotKind[in.AuxIdx] == OpStoreSlotInt) {
							hoisted = append(hoisted, Inst{
								ID:       reg.newVal(),
								Op:       OpGuardSlotTag,
								Type:     in.Type,
								Args:     [3]ValID{obj, NoVal, NoVal},
								NumArgs:  1,
								AuxIdx:   in.AuxIdx,
								UpvalIdx: -1,
								DeoptPC:  in.DeoptPC,
							})
							in.BCE = true
						}
					}
				}
			}
			if len(hoisted) > 0 {
				reordered := make([]Inst, 0, len(blk.Insts))
				reordered = append(reordered, blk.Insts[:firstMut]...)
				reordered = append(reordered, hoisted...)
				for i := firstMut; i < len(blk.Insts); i++ {
					if !hoistedAt[i] {
						reordered = append(reordered, blk.Insts[i])
					}
				}
				blk.Insts = reordered
			}
		}
	}

	// Verify globally: in block 0, no mid-loop deopt after first mutation; in blocks > 0,
	// no mid-loop deopt if any prior block (or earlier in same block) mutated state.
	// ZeroInit LoopVars are sound with mid-loop deopt because both emitForIntLoop and
	// emitWhileLoop skip materializing vars on iteration-1 deopt via jitCtxOptInitRem.
	hasNewTbl := false
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && blk.Insts[i].Op == OpNewTableSmall {
				hasNewTbl = true
			}
		}
	}
	// Build single-predecessor table so a dominated guard/load already executed
	// with no intervening memory store can be proven non-deoptable.
	nBlks := len(reg.Blocks)
	predCnt := make([]int, nBlks)
	uniquePred := make([]int, nBlks)
	for i := range uniquePred {
		uniquePred[i] = -1
	}
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for s := 0; s < 2; s++ {
			succ := blk.Term.Succ[s]
			if (s == 0 && (blk.Term.Kind == TermJump || blk.Term.Kind == TermCondBr)) ||
				(s == 1 && blk.Term.Kind == TermCondBr) {
				if succ >= 0 && succ < nBlks {
					predCnt[succ]++
					uniquePred[succ] = bi
				}
			}
		}
	}
	type tblShapeKey struct {
		tbl   ValID
		shape uint32
	}
	type tblSlotKey struct {
		tbl  ValID
		op   Op
		slot int32
	}
	type blkFact struct {
		varVal   map[int32]ValID
		shapes   map[tblShapeKey]bool
		slots    map[tblSlotKey]bool
		shapeTbl map[ValID]ValID
	}
	facts := make([]blkFact, nBlks)
	isMemStore := func(op Op) bool {
		switch op {
		case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable,
			OpStoreSlotFloat, OpStoreSlotInt, OpGuardMetaNewIndexInc, OpNewTableSmall:
			return true
		}
		return false
	}

	// If a nested inner loop contains any memory store, a deopt inside the inner
	// loop on a later inner iteration would replay from the outer loop's BodyPC
	// and double-apply earlier inner-iteration memory stores.
	// Restrict the check strictly to blocks inside the inner loop (blocks reachable
	// from InnerWhileHeadBlk that can reach InnerWhileHeadBlk without leaving via
	// the outer backedge), so outer-suffix stores (e.g. `y[i] = a` after inner `j`)
	// do not falsely reject the outer nested loop.
	var inInnerLoop []bool
	innerHasMemStore := false
	if reg.HasInnerWhile && reg.InnerWhileHeadBlk >= 0 && reg.InnerWhileHeadBlk < nBlks {
		hb := reg.InnerWhileHeadBlk
		// Find blocks strictly dominated/reachable backwards from edges -> hb (stopping at hb).
		inInnerLoop = make([]bool, nBlks)
		inInnerLoop[hb] = true
		var stack []int
		for bi, blk := range reg.Blocks {
			if blk == nil || bi < hb {
				continue
			}
			for s := 0; s < 2; s++ {
				succ := blk.Term.Succ[s]
				if ((s == 0 && (blk.Term.Kind == TermJump || blk.Term.Kind == TermCondBr)) ||
					(s == 1 && blk.Term.Kind == TermCondBr)) && succ == hb && !inInnerLoop[bi] {
					inInnerLoop[bi] = true
					stack = append(stack, bi)
				}
			}
		}
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for bi, blk := range reg.Blocks {
				if blk == nil || bi < hb || inInnerLoop[bi] {
					continue
				}
				for s := 0; s < 2; s++ {
					succ := blk.Term.Succ[s]
					if ((s == 0 && (blk.Term.Kind == TermJump || blk.Term.Kind == TermCondBr)) ||
						(s == 1 && blk.Term.Kind == TermCondBr)) && succ == cur {
						inInnerLoop[bi] = true
						stack = append(stack, bi)
						break
					}
				}
			}
		}
		for bi := hb; bi < nBlks; bi++ {
			if !inInnerLoop[bi] {
				continue
			}
			blk := reg.Blocks[bi]
			if blk == nil {
				continue
			}
			for i := range blk.Insts {
				if !blk.Insts[i].Dead && isMemStore(blk.Insts[i].Op) {
					innerHasMemStore = true
					break
				}
			}
			if innerHasMemStore {
				break
			}
		}
	}

	mutatedBefore := false
	for bi, blk := range reg.Blocks {
		var pf *blkFact
		if bi > 0 && predCnt[bi] == 1 && uniquePred[bi] >= 0 && uniquePred[bi] < bi {
			pf = &facts[uniquePred[bi]]
		}
		f := blkFact{
			varVal:   make(map[int32]ValID, 4),
			shapes:   make(map[tblShapeKey]bool, 4),
			slots:    make(map[tblSlotKey]bool, 4),
			shapeTbl: make(map[ValID]ValID, 4),
		}
		localGetVar := make(map[ValID]int32, 4)
		clobberedVar := make(map[int32]bool, 4)
		seenMemStoreBlk := false
		seenMut := mutatedBefore || (innerHasMemStore && inInnerLoop != nil && inInnerLoop[bi])
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if hasNewTbl && in.Op == OpStoreArrTable && !in.BCE {
				return false
			}
			provenNoDeopt := false
			if pf != nil {
				switch in.Op {
				case OpGuardShape:
					if in.NumArgs == 1 {
						if vi, ok := localGetVar[in.Args[0]]; ok && !clobberedVar[vi] {
							if tv, okV := pf.varVal[vi]; okV && pf.shapes[tblShapeKey{tv, in.AuxU32}] {
								provenNoDeopt = true
								f.shapeTbl[in.ID] = tv
							}
						}
					}
				case OpLoadSlotInt, OpLoadSlotFloat:
					if !seenMemStoreBlk && in.NumArgs == 1 {
						if tv, okT := f.shapeTbl[in.Args[0]]; okT && pf.slots[tblSlotKey{tv, in.Op, in.AuxIdx}] {
							provenNoDeopt = true
						}
					}
				}
			}
			if canDeoptMidLoop(in) && !provenNoDeopt {
				if seenMut && !(reg.HasInnerWhile && (in.Op == OpStoreArrInt || in.Op == OpStoreArrBool)) {
					return false
				}
			}
			// Record facts for downstream single-predecessor dominated blocks.
			switch in.Op {
			case OpGetVar:
				localGetVar[in.ID] = in.AuxIdx
			case OpSetVar:
				clobberedVar[in.AuxIdx] = true
				if in.NumArgs == 1 {
					f.varVal[in.AuxIdx] = in.Args[0]
				} else {
					delete(f.varVal, in.AuxIdx)
				}
			case OpGuardShape:
				if in.NumArgs == 1 {
					f.shapes[tblShapeKey{in.Args[0], in.AuxU32}] = true
					if _, exists := f.shapeTbl[in.ID]; !exists {
						f.shapeTbl[in.ID] = in.Args[0]
					}
				}
			case OpLoadSlotInt, OpLoadSlotFloat:
				if in.NumArgs == 1 {
					if tv, okT := f.shapeTbl[in.Args[0]]; okT {
						f.slots[tblSlotKey{tv, in.Op, in.AuxIdx}] = true
					}
				}
			}
			if isMemStore(in.Op) {
				seenMemStoreBlk = true
				clear(f.slots)
			}
			if mutatesObservableState(reg, in) {
				seenMut = true
				if bi == 0 {
					mutatedBefore = true
				}
			}
		}
		facts[bi] = f
		if seenMut {
			mutatedBefore = true
		}
	}
	return true
}

type preKey struct {
	op       Op
	typ      Type
	slot     uint8
	upvalIdx int16
	auxIdx   int32
	auxU32   uint32
	immI     int64
	immI2    int64
	immU     uint64
	arg0     ValID
}

func dedupPreheader(reg *LoopRegion) {
	seen := make(map[preKey]ValID, len(reg.Preheader))
	remap := make(map[ValID]ValID, 8)

	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		rewriteArgs(in, remap)
		if !isDedupablePreOp(in.Op) {
			continue
		}
		k := preKey{
			op:       in.Op,
			typ:      in.Type,
			slot:     in.Slot,
			upvalIdx: in.UpvalIdx,
			auxIdx:   in.AuxIdx,
			auxU32:   in.AuxU32,
			immI:     in.ImmI,
			immI2:    in.ImmI2,
			immU:     in.ImmU,
			arg0:     in.Args[0],
		}
		if prev, ok := seen[k]; ok {
			remap[in.ID] = prev
			in.Dead = true
		} else {
			seen[k] = in.ID
		}
	}
	if len(remap) == 0 {
		return
	}
	applyRemap(reg, remap)
}

func isDedupablePreOp(op Op) bool {
	switch op {
	case OpConstInt, OpConstFloat, OpConstBool,
		OpUnboxInt, OpUnboxFloat, OpUnboxNumFloat, OpUnboxBool, OpUnboxTable, OpUnboxStr,
		OpGuardTableArr, OpLoadArrLen, OpLenTable, OpGuardStrLen, OpGuardICAddChain,
		OpGuardUpvalInt, OpGuardUpvalFlt, OpGuardUpvalSqrt, OpGuardUpvalAbs,
		OpGuardUpvalStrByte, OpGuardUpvalStrSub, OpGuardUpvalPCall, OpGuardTabUpPCall, OpGuardUpvalError,
		OpGuardRegSqrt, OpGuardRegAbs, OpGuardRegStrByte, OpGuardRegStrSub, OpGuardRegPCall, OpGuardRegError,
		OpGuardCalleePro,
		OpGuardCalleeClosedInt, OpGuardCalleeUpvalArr, OpGuardCalleeUpvalError, OpGuardCalleeTabUpError, OpGuardProtoEpoch, OpGuardICCalleeAbs:
		return true
	}
	return false
}

type cseKey struct {
	op      Op
	typ     Type
	a0      ValID
	a1      ValID
	immI    int64
	immU    uint64
	auxIdx  int32
	auxU32  uint32
	auxCond CmpCond
}

// runBlockCSE eliminates duplicate pure expressions and alias-safe array/slot loads within each basic block.
// Notably eliminates redundant loads in `C[rowA+j] = C[rowA+j] + ...`, `vi[k] = vi[k] - ...`, and `bj.vx = bj.vx + ...`.
func runBlockCSE(reg *LoopRegion) {
	remap := make(map[ValID]ValID, 16)
	for _, blk := range reg.Blocks {
		var divmods map[[2]ValID]divModPair
		pairs := 0
		pureSeen := make(map[cseKey]ValID, len(blk.Insts))
		memSeen := make(map[cseKey]ValID, 8)
		closedIntVal := make(map[ValID]ValID, 4)
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			rewriteArgs(in, remap)
			switch in.Op {
			case OpIDivI, OpModI:
				// runStrengthReduce proved a nonzero divisor. Keep dynamic
				// divisors untouched, including their distinct zero errors.
				if !in.BCE {
					continue
				}
				if divmods == nil {
					divmods = make(map[[2]ValID]divModPair)
				}
				key := [2]ValID{in.Args[0], in.Args[1]}
				p, found := divmods[key]
				if !found {
					p = divModPair{-1, -1}
				}
				at := &p.div
				if in.Op == OpModI {
					at = &p.mod
				}
				if *at >= 0 {
					remap[in.ID] = blk.Insts[*at].ID
					in.Dead = true
					continue
				}
				*at = i
				divmods[key] = p
				if found {
					pairs++
				}
			case OpLoadClosedInt:
				if prev, ok := closedIntVal[in.Args[0]]; ok {
					remap[in.ID] = prev
					in.Dead = true
				} else {
					closedIntVal[in.Args[0]] = in.ID
				}
			case OpStoreClosedInt:
				closedIntVal[in.Args[0]] = in.Args[1]
			case OpStoreSlotFloat, OpStoreSlotInt:
				// A slot store on slot AuxIdx cannot alias array storage or any other slot index.
				for k := range memSeen {
					if k.op == OpGuardMetaIndexLeaf || k.op == OpLoadProtoField ||
						((k.op == OpLoadSlotFloat || k.op == OpLoadSlotNumFloat || k.op == OpLoadSlotInt || k.op == OpLoadSlotTable) && k.auxIdx == in.AuxIdx) {
						delete(memSeen, k)
					}
				}
			case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable, OpGuardMetaNewIndexInc:
				// Any array/meta store conservatively invalidates cached loads in this block
				// because two Lua registers may alias the same backing Table at runtime.
				clear(memSeen)
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV,
				OpLoadSlotFloat, OpLoadSlotNumFloat, OpLoadSlotInt, OpLoadSlotTable, OpGuardValArr, OpGuardMetaIndexLeaf, OpLoadProtoField:
				k := cseKey{op: in.Op, typ: in.Type, a0: in.Args[0], a1: in.Args[1], auxIdx: in.AuxIdx}
				if prev, ok := memSeen[k]; ok {
					remap[in.ID] = prev
					in.Dead = true
				} else {
					memSeen[k] = in.ID
				}
			case OpConstInt, OpConstFloat, OpConstBool,
				OpAddI, OpSubI, OpMulI, OpNegI, OpBNotI, OpAndI, OpOrI, OpXorI, OpShlI, OpShrI, OpSarI, OpAddIImm, OpIntToFloat,
				OpAddF, OpSubF, OpMulF, OpDivF, OpNegF, OpSqrtF, OpAbsF, OpAbsI, OpLoadStrByte,
				OpCmpI, OpCmpF, OpNotB, OpGuardShape, OpGuardShapeDyn, OpCmpShapeDyn:
				a0, a1 := in.Args[0], in.Args[1]
				if isCommutative(in.Op) && a1 < a0 {
					a0, a1 = a1, a0
				}
				k := cseKey{
					op:      in.Op,
					typ:     in.Type,
					a0:      a0,
					a1:      a1,
					immI:    in.ImmI,
					immU:    in.ImmU,
					auxIdx:  in.AuxIdx,
					auxU32:  in.AuxU32,
					auxCond: in.AuxCond,
				}
				if prev, ok := pureSeen[k]; ok {
					remap[in.ID] = prev
					in.Dead = true
				} else {
					pureSeen[k] = in.ID
				}
			}
		}
		if pairs != 0 {
			shareDivMod(reg, blk, divmods, pairs)
		}
		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			if r, ok := remap[blk.Term.CondVal]; ok {
				blk.Term.CondVal = r
			}
		}
	}
	if len(remap) > 0 {
		applyRemap(reg, remap)
	}
}

type divModPair struct{ div, mod int }

// Lua floor remainder is x - (x // d) * d, including negative d. Both
// intermediate operations wrap at 64 bits, preserving the final remainder.
// Emit the pair at its first use: the operands already dominate it and neither
// operation can exit. Preserve the original result IDs for all consumers.
func shareDivMod(reg *LoopRegion, blk *Block, divmods map[[2]ValID]divModPair, pairs int) {
	out := make([]Inst, 0, len(blk.Insts)+pairs)
	for i, in := range blk.Insts {
		if !in.Dead && in.BCE && (in.Op == OpIDivI || in.Op == OpModI) {
			p := divmods[[2]ValID{in.Args[0], in.Args[1]}]
			if p.div >= 0 && p.mod >= 0 {
				if i == min(p.div, p.mod) {
					q, r := blk.Insts[p.div], blk.Insts[p.mod]
					prod := Inst{ID: reg.newVal(), Op: OpMulI, Type: TInt, NumArgs: 2,
						Args: [3]ValID{q.ID, q.Args[1], NoVal}, UpvalIdx: -1}
					r.Op, r.Args[1], r.BCE = OpSubI, prod.ID, false
					out = append(out, q, prod, r)
				}
				continue
			}
		}
		out = append(out, in)
	}
	blk.Insts = out
}

// runStrengthReduce converts Lua 5.5 floor modulo and floor division by positive
// power-of-two constants into exact bitwise AND / arithmetic right shift.
// Both identities hold for every int64 (including negative values and math.MinInt64)
// and eliminate division-by-zero mid-loop deopts.
func runStrengthReduce(reg *LoopRegion) {
	constInt := make(map[ValID]int64, 16)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpConstInt {
			constInt[in.ID] = in.ImmI
		}
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op == OpConstInt {
				constInt[in.ID] = in.ImmI
				continue
			}
			if in.Op == OpModI && in.NumArgs == 2 {
				if m, ok := constInt[in.Args[1]]; ok {
					if m > 0 && (m&(m-1)) == 0 {
						cid := reg.newVal()
						reg.Preheader = append(reg.Preheader, Inst{
							ID:       cid,
							Op:       OpConstInt,
							Type:     TInt,
							ImmI:     m - 1,
							UpvalIdx: -1,
						})
						constInt[cid] = m - 1
						in.Op = OpAndI
						in.Args[1] = cid
					} else if m != 0 {
						in.BCE = true
					}
				}
			} else if in.Op == OpIDivI && in.NumArgs == 2 {
				if m, ok := constInt[in.Args[1]]; ok {
					if m > 0 && (m&(m-1)) == 0 {
						sh := int64(bits.TrailingZeros64(uint64(m)))
						in.Op = OpSarI
						in.NumArgs = 1
						in.Args[1] = NoVal
						in.ImmI = sh
					} else if m != 0 {
						in.BCE = true
					}
				}
			}
		}
	}
}

// runLocalBCE eliminates redundant array bounds checks within a single basic block.
// Once a hoisted array and SSA index pass their bounds check in a block, subsequent
// loads or stores with the exact same (arrVal, idxVal) pair cannot fail bounds checks
// because no instruction in a LoopRegion can shrink or resize a hoisted array.
func runLocalBCE(reg *LoopRegion) {
	for _, blk := range reg.Blocks {
		checked := make(map[[2]ValID]bool, 8)
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				key := [2]ValID{in.Args[0], in.Args[1]}
				if checked[key] {
					in.BCE = true
				} else {
					checked[key] = true
				}
			}
		}
	}
}

// runDominatedStoreAndInnerWhileBCE performs two sound cross-block BCE passes:
//  1. Dominated same-index array BCE: if (arr, idx) was already bounds-checked via a load/store
//     on a dominating block (with idx defined as a LoopVar not modified between check and use,
//     or a preheader/same-block SSA ValID), subsequent loads/stores on (arr, idx) skip bounds check.
//  2. Monotone-converging inner repeat...until BCE (e.g. fannkuchredux reversal loop):
//     when varI starts at const >= 1 and increments +1, varJ starts at boundVar - c (c >= 0) where
//     (arr, boundVar) was bounds-checked on a dominating path, varJ decrements -1, and the inner
//     loop repeats while varI < varJ, then 1 <= varI < varJ <= boundVar <= arr.len holds on every
//     iteration, so all loads/stores on (arr, varI) and (arr, varJ) inside the inner block are BCE.
func runDominatedStoreAndInnerWhileBCE(reg *LoopRegion) {
	n := len(reg.Blocks)
	if n < 2 {
		return
	}
	// Compute simple immediate dominators over reachable blocks (iterative dataflow).
	preds := make([][]int, n)
	for i, blk := range reg.Blocks {
		switch blk.Term.Kind {
		case TermJump:
			if s := blk.Term.Succ[0]; s >= 0 && s < n {
				preds[s] = append(preds[s], i)
			}
		case TermCondBr:
			for _, s := range blk.Term.Succ {
				if s >= 0 && s < n {
					preds[s] = append(preds[s], i)
				}
			}
		}
	}
	dom := make([][]bool, n)
	for i := range n {
		dom[i] = make([]bool, n)
		if i == 0 {
			dom[i][0] = true
		} else {
			for j := range n {
				dom[i][j] = true
			}
		}
	}
	for {
		changed := false
		for i := 1; i < n; i++ {
			if len(preds[i]) == 0 {
				continue
			}
			for j := range n {
				nv := j == i
				if !nv {
					all := true
					for _, p := range preds[i] {
						if !dom[p][j] {
							all = false
							break
						}
					}
					nv = all
				}
				if dom[i][j] != nv {
					dom[i][j] = nv
					changed = true
				}
			}
		}
		if !changed {
			break
		}
	}

	// Track checked (arr, LoopVar) pairs valid at block exit: a pair is recorded
	// when a load/store checks any ValID currently equivalent to LoopVar vi (via
	// OpGetVar or OpSetVar), and invalidated if vi is later overwritten in the
	// same block by an unchecked value.
	checkedVarInBlk := make([]map[[2]int32]bool, n)
	writtenVarsInBlk := make([]map[int32]bool, n)
	valToVar := make(map[ValID]int32, 32)
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpGetVar {
				valToVar[in.ID] = in.AuxIdx
			}
		}
	}
	for bi, blk := range reg.Blocks {
		w := make(map[int32]bool, 4)
		cv := make(map[[2]int32]bool, 4)
		varVals := make(map[int32]map[ValID]bool, 4)
		checkedVal := make(map[[2]ValID]bool, 8)
		addVarVal := func(vi int32, v ValID) {
			s := varVals[vi]
			if s == nil {
				s = make(map[ValID]bool, 2)
				varVals[vi] = s
			}
			s[v] = true
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpGetVar:
				addVarVal(in.AuxIdx, in.ID)
			case OpSetVar:
				vi := in.AuxIdx
				w[vi] = true
				for k := range cv {
					if k[1] == vi {
						delete(cv, k)
					}
				}
				delete(varVals, vi)
				if in.NumArgs == 1 {
					val := in.Args[0]
					addVarVal(vi, val)
					for ck := range checkedVal {
						if ck[1] == val {
							cv[[2]int32{int32(ck[0]), vi}] = true
						}
					}
				}
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				arrV, idxV := in.Args[0], in.Args[1]
				checkedVal[[2]ValID{arrV, idxV}] = true
				for vi, vs := range varVals {
					if vs[idxV] {
						cv[[2]int32{int32(arrV), vi}] = true
					}
				}
			}
		}
		writtenVarsInBlk[bi] = w
		checkedVarInBlk[bi] = cv
	}
	// Mark dominated stores/loads whose (arr, var) held a checked value at exit of
	// a strict dominator d and var is not written on any path strictly between d and bi
	// or in bi before this instruction.
	for bi, blk := range reg.Blocks {
		varLocalWritten := make(map[int32]bool, 4)
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op == OpSetVar {
				varLocalWritten[in.AuxIdx] = true
				continue
			}
			if in.BCE {
				continue
			}
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				vi, ok := valToVar[in.Args[1]]
				if !ok || varLocalWritten[vi] {
					continue
				}
				key := [2]int32{int32(in.Args[0]), vi}
				for d := 0; d < n; d++ {
					if d == bi || !dom[bi][d] || !checkedVarInBlk[d][key] {
						continue
					}
					onPath := make([]bool, n)
					stack := append([]int(nil), preds[bi]...)
					for len(stack) > 0 {
						cur := stack[len(stack)-1]
						stack = stack[:len(stack)-1]
						if cur == d || onPath[cur] {
							continue
						}
						onPath[cur] = true
						stack = append(stack, preds[cur]...)
					}
					safe := true
					for m := 0; m < n; m++ {
						if onPath[m] && writtenVarsInBlk[m][vi] {
							safe = false
							break
						}
					}
					if safe {
						in.BCE = true
						break
					}
				}
			}
		}
	}

	// Rule 2: Monotone-converging inner repeat...until BCE.
	if !reg.HasInnerWhile || reg.InnerWhileHeadBlk <= 0 || reg.InnerWhileHeadBlk >= n {
		return
	}
	hb := reg.InnerWhileHeadBlk
	hblk := reg.Blocks[hb]
	if hblk.Term.Kind != TermCondBr {
		return
	}
	// Check hblk is a single-block loop with backedge to hb on some comparison `varI < varJ` or `varI >= varJ`.
	backOnTrue := hblk.Term.Succ[0] == hb
	backOnFalse := hblk.Term.Succ[1] == hb
	if backOnTrue == backOnFalse {
		return
	}
	condVal := hblk.Term.CondVal
	var cmpInst *Inst
	for i := range hblk.Insts {
		if !hblk.Insts[i].Dead && hblk.Insts[i].ID == condVal && hblk.Insts[i].Op == OpCmpI {
			cmpInst = &hblk.Insts[i]
			break
		}
	}
	if cmpInst == nil {
		return
	}
	cond := cmpInst.AuxCond
	if backOnFalse {
		cond = cond.Invert()
	}
	postValToVar := make(map[ValID]int32, len(valToVar)+4)
	for k, v := range valToVar {
		postValToVar[k] = v
	}
	for i := range hblk.Insts {
		in := &hblk.Insts[i]
		if !in.Dead && in.Op == OpSetVar {
			postValToVar[in.Args[0]] = in.AuxIdx
		}
	}
	var varI, varJ int32 = -1, -1
	if cond == CmpLT {
		var ok1, ok2 bool
		varI, ok1 = postValToVar[cmpInst.Args[0]]
		varJ, ok2 = postValToVar[cmpInst.Args[1]]
		if !ok1 || !ok2 {
			return
		}
	} else if cond == CmpGT {
		var ok1, ok2 bool
		varJ, ok1 = postValToVar[cmpInst.Args[0]]
		varI, ok2 = postValToVar[cmpInst.Args[1]]
		if !ok1 || !ok2 {
			return
		}
	} else {
		return
	}
	// Map constants in Preheader and all blocks.
	constInt := make(map[ValID]int64, 16)
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead && reg.Preheader[i].Op == OpConstInt {
			constInt[reg.Preheader[i].ID] = reg.Preheader[i].ImmI
		}
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && blk.Insts[i].Op == OpConstInt {
				constInt[blk.Insts[i].ID] = blk.Insts[i].ImmI
			}
		}
	}
	// Verify varI updates strictly +1 and varJ updates strictly -1 inside hblk (and each once).
	iStepOK, jStepOK := false, false
	iReadBeforeWrite, jReadBeforeWrite := false, false
	varIVal := make(map[ValID]bool)
	varJVal := make(map[ValID]bool)
	for i := range hblk.Insts {
		in := &hblk.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == OpGetVar {
			if in.AuxIdx == varI {
				varIVal[in.ID] = true
				if !iStepOK {
					iReadBeforeWrite = true
				}
			} else if in.AuxIdx == varJ {
				varJVal[in.ID] = true
				if !jStepOK {
					jReadBeforeWrite = true
				}
			}
		} else if in.Op == OpSetVar {
			if in.AuxIdx == varI {
				// Find def of in.Args[0]: AddI(varI, 1)
				for j := 0; j < i; j++ {
					d := &hblk.Insts[j]
					if !d.Dead && d.ID == in.Args[0] {
						if (d.Op == OpAddIImm && varIVal[d.Args[0]] && d.ImmI == 1) ||
							(d.Op == OpAddI && ((varIVal[d.Args[0]] && constInt[d.Args[1]] == 1) || (varIVal[d.Args[1]] && constInt[d.Args[0]] == 1))) {
							if !iStepOK {
								iStepOK = true
							} else {
								return
							}
						} else {
							return
						}
					}
				}
			} else if in.AuxIdx == varJ {
				for j := 0; j < i; j++ {
					d := &hblk.Insts[j]
					if !d.Dead && d.ID == in.Args[0] {
						if (d.Op == OpAddIImm && varJVal[d.Args[0]] && d.ImmI == -1) ||
							(d.Op == OpSubI && varJVal[d.Args[0]] && constInt[d.Args[1]] == 1) ||
							(d.Op == OpAddI && ((varJVal[d.Args[0]] && constInt[d.Args[1]] == -1) || (varJVal[d.Args[1]] && constInt[d.Args[0]] == -1))) {
							if !jStepOK {
								jStepOK = true
							} else {
								return
							}
						} else {
							return
						}
					}
				}
			}
		}
	}
	if !iStepOK || !jStepOK || !iReadBeforeWrite || !jReadBeforeWrite {
		return
	}
	// Verify all preds of hb (except hb itself) initialize:
	//   varI = const >= 1
	//   varJ = boundVar - c (c >= 0) where (arr, boundVar) was bounds-checked on a dominator of hb!
	//   AND initial varI < varJ is guaranteed (e.g. boundVar >= 4, varI == 2, c == 1).
	checkedArr := make(map[ValID]bool, 4)
	for _, p := range preds[hb] {
		if p == hb {
			continue
		}
		pb := reg.Blocks[p]
		var initIVal, initJVal ValID = NoVal, NoVal
		for i := range pb.Insts {
			in := &pb.Insts[i]
			if !in.Dead && in.Op == OpSetVar {
				if in.AuxIdx == varI {
					initIVal = in.Args[0]
				} else if in.AuxIdx == varJ {
					initJVal = in.Args[0]
				}
			}
		}
		if initIVal == NoVal || initJVal == NoVal {
			return
		}
		ic, ok := constInt[initIVal]
		if !ok || ic < 1 {
			return
		}
		// Match initJVal == boundVar - c (c >= 0) or boundVar + (-c) where boundVar is a LoopVar checked against arr.
		var boundVar int32 = -1
		var subC int64 = -1
		for i := range pb.Insts {
			d := &pb.Insts[i]
			if d.Dead || d.ID != initJVal {
				continue
			}
			if d.Op == OpSubI {
				if bv, ok := valToVar[d.Args[0]]; ok {
					if cv, okc := constInt[d.Args[1]]; okc && cv >= 0 {
						boundVar = bv
						subC = cv
					}
				}
			} else if d.Op == OpAddIImm && d.ImmI <= 0 {
				if bv, ok := valToVar[d.Args[0]]; ok {
					boundVar = bv
					subC = -d.ImmI
				}
			} else if d.Op == OpGetVar {
				boundVar = d.AuxIdx
				subC = 0
			}
		}
		if boundVar < 0 || subC < 0 {
			return
		}
		// Check which arrays had (arr, boundVar) checked in a dominator of hb (with boundVar unmodified).
		// Also verify entry guard guarantees ic <= boundVar - subC (e.g. OpCmpI boundVar >= k where k - subC >= ic).
		guardOK := false
		for d := 0; d < n; d++ {
			if !dom[p][d] {
				continue
			}
			db := reg.Blocks[d]
			if db.Term.Kind == TermCondBr {
				var dc *Inst
				for i := range db.Insts {
					if !db.Insts[i].Dead && db.Insts[i].ID == db.Term.CondVal && db.Insts[i].Op == OpCmpI {
						dc = &db.Insts[i]
						break
					}
				}
				if dc != nil {
					taken := db.Term.Succ[0]
					fall := db.Term.Succ[1]
					// Check branch that dominates p.
					if dom[p][taken] && !dom[p][fall] {
						if valToVar[dc.Args[0]] == boundVar && (dc.AuxCond == CmpGE || dc.AuxCond == CmpGT) {
							if k, okk := constInt[dc.Args[1]]; okk {
								minBV := k
								if dc.AuxCond == CmpGT {
									minBV++
								}
								if minBV-subC >= ic {
									guardOK = true
								}
							}
						}
					} else if dom[p][fall] && !dom[p][taken] {
						inv := dc.AuxCond.Invert()
						if valToVar[dc.Args[0]] == boundVar && (inv == CmpGE || inv == CmpGT) {
							if k, okk := constInt[dc.Args[1]]; okk {
								minBV := k
								if inv == CmpGT {
									minBV++
								}
								if minBV-subC >= ic {
									guardOK = true
								}
							}
						}
					}
				}
			}
			for key := range checkedVarInBlk[d] {
				if key[1] == boundVar {
					checkedArr[ValID(key[0])] = true
				}
			}
		}
		if !guardOK {
			return
		}
	}
	if len(checkedArr) == 0 {
		return
	}
	// Mark all loads/stores in hblk on (checkedArr, varIVal|varJVal) as BCE = true!
	for i := range hblk.Insts {
		in := &hblk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool,
			OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
			if checkedArr[in.Args[0]] && (varIVal[in.Args[1]] || varJVal[in.Args[1]]) {
				in.BCE = true
			}
		}
	}
}

// runLICM hoists pure loop-invariant OpSqrtF and OpIntToFloat instructions whose operand is
// defined in the preheader (e.g. `sqrt(x)` or `float(i)` where operand is loop-invariant).
// Safe because neither instruction raises a Lua error or mutates state.
func runLICM(reg *LoopRegion) {
	if reg.Kind != LoopForInt {
		return
	}
	inPre := make(map[ValID]bool, len(reg.Preheader))
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead {
			inPre[reg.Preheader[i].ID] = true
		}
	}
	hoistReadOnly := len(reg.Blocks) == 1 && !reg.HasInnerFor && !reg.HasInnerWhile
	if hoistReadOnly {
		for i := range reg.Blocks[0].Insts {
			in := &reg.Blocks[0].Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable,
				OpStoreSlotFloat, OpStoreSlotInt, OpStoreClosedInt:
				hoistReadOnly = false
			}
			if !hoistReadOnly {
				break
			}
		}
	}
	for changed := true; changed; {
		changed = false
		for _, blk := range reg.Blocks {
			if blk.ID != 0 {
				continue
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				allPre := true
				for k := uint8(0); k < in.NumArgs; k++ {
					if !inPre[in.Args[k]] {
						allPre = false
						break
					}
				}
				switch in.Op {
				case OpSqrtF, OpIntToFloat,
					OpAddF, OpSubF, OpMulF, OpDivF, OpNegF, OpAbsF,
					OpAddI, OpSubI, OpMulI, OpNegI, OpBNotI,
					OpAndI, OpOrI, OpXorI, OpShlI, OpShrI, OpSarI,
					OpAddIImm, OpAbsI:
					if allPre {
						reg.Preheader = append(reg.Preheader, *in)
						inPre[in.ID] = true
						in.Dead = true
						changed = true
					}
				case OpConstInt, OpConstFloat, OpConstBool:
					if hoistReadOnly {
						reg.Preheader = append(reg.Preheader, *in)
						inPre[in.ID] = true
						in.Dead = true
						changed = true
					}
				case OpLoadArrTable, OpGuardShape, OpGuardShapeDyn, OpLoadSlotTable, OpLoadSlotFloat, OpLoadSlotNumFloat, OpLoadSlotInt, OpGuardValArr,
					OpGuardSlotCalleePro, OpGuardSlotTag, OpGuardProtoEpoch, OpGuardICCalleeAbs, OpGuardMetaIndexLeaf, OpLoadProtoField:
					if !hoistReadOnly {
						continue
					}
					if allPre {
						reg.Preheader = append(reg.Preheader, *in)
						inPre[in.ID] = true
						in.Dead = true
						changed = true
					}
				}
			}
		}
	}
	// Mark hoisted read-only OpGuardShape instructions as poly-capable (ImmI2 = 1)
	// when every use of the shape pointer in the region is a preheader OpLoadSlotNumFloat
	// carrying a valid key constant index (ImmI2 > 0).
	if hoistReadOnly {
		shapeUses := make(map[ValID]int, 4)
		shapeAllPoly := make(map[ValID]bool, 4)
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpGuardShape && pi.ImmI == 0 {
				shapeAllPoly[pi.ID] = true
			}
		}
		if len(shapeAllPoly) > 0 {
			for i := range reg.Preheader {
				pi := &reg.Preheader[i]
				if pi.Dead {
					continue
				}
				for k := uint8(0); k < pi.NumArgs; k++ {
					a := pi.Args[k]
					if _, ok := shapeAllPoly[a]; ok {
						shapeUses[a]++
						if pi.Op != OpLoadSlotNumFloat || pi.ImmI2 <= 0 || k != 0 {
							shapeAllPoly[a] = false
						}
					}
				}
			}
			for _, blk := range reg.Blocks {
				for i := range blk.Insts {
					in := &blk.Insts[i]
					if in.Dead {
						continue
					}
					for k := uint8(0); k < in.NumArgs; k++ {
						if _, ok := shapeAllPoly[in.Args[k]]; ok {
							shapeAllPoly[in.Args[k]] = false
						}
					}
				}
			}
			for i := range reg.Preheader {
				pi := &reg.Preheader[i]
				if !pi.Dead && pi.Op == OpGuardShape && shapeAllPoly[pi.ID] && shapeUses[pi.ID] > 0 {
					pi.ImmI2 = 1
				}
			}
		}
	}
}

// hoistInvariantFieldGuards hoists shape/table-field/array-view/length guards
// (OpGuardShape, OpLoadSlotTable, OpGuardValArr, OpLenTable) from block 0 of a
// counted LoopForInt to the preheader when no store in the loop can alias or
// invalidate them, and eliminates identical guards/loads in downstream blocks.
// This unlocks nested loops over object-held arrays like `self.bodies` (NBody).
func hoistInvariantFieldGuards(reg *LoopRegion) {
	if reg == nil || reg.Kind != LoopForInt || len(reg.Blocks) == 0 || reg.Blocks[0] == nil {
		return
	}
	if len(reg.Blocks) < 2 {
		hasLoadSlotTbl := false
		for i := range reg.Blocks[0].Insts {
			in := &reg.Blocks[0].Insts[i]
			if !in.Dead && in.Op == OpLoadSlotTable {
				hasLoadSlotTbl = true
				break
			}
		}
		if !hasLoadSlotTbl {
			return
		}
	}
	type shapeSlotKey struct {
		shape uint32
		slot  int32
	}
	shapeOf := make(map[ValID]uint32, 8)
	polyShape := make(map[ValID]bool, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpGuardShape {
			if in.ImmI2 != 0 {
				polyShape[in.ID] = true
			} else {
				shapeOf[in.ID] = in.AuxU32
			}
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpGuardShape {
				if in.ImmI2 != 0 {
					polyShape[in.ID] = true
				} else {
					shapeOf[in.ID] = in.AuxU32
				}
			}
		}
	}
	unsafeAllSlots := false
	writtenShapeSlots := make(map[shapeSlotKey]bool, 8)
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpStoreSlotInt, OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt,
				OpStoreArrBool, OpStoreArrTable, OpGuardMetaNewIndexInc, OpNewTableSmall, OpStoreClosedInt:
				return
			case OpStoreSlotFloat:
				if polyShape[in.Args[0]] {
					unsafeAllSlots = true
				} else if sh, ok := shapeOf[in.Args[0]]; ok {
					writtenShapeSlots[shapeSlotKey{shape: sh, slot: in.AuxIdx}] = true
				} else {
					unsafeAllSlots = true
				}
			}
		}
	}
	inPre := make(map[ValID]bool, len(reg.Preheader))
	preCSE := make(map[cseKey]ValID, len(reg.Preheader))
	makeKey := func(in *Inst) cseKey {
		return cseKey{
			op:     in.Op,
			typ:    in.Type,
			a0:     in.Args[0],
			a1:     in.Args[1],
			immI:   in.ImmI,
			immU:   in.ImmU,
			auxIdx: in.AuxIdx,
			auxU32: in.AuxU32,
		}
	}
	isHoistableOp := func(in *Inst) bool {
		switch in.Op {
		case OpGuardShape:
			return in.NumArgs == 1 && in.ImmI2 == 0
		case OpLoadSlotTable:
			if unsafeAllSlots || in.NumArgs != 1 {
				return false
			}
			sh, ok := shapeOf[in.Args[0]]
			return ok && !writtenShapeSlots[shapeSlotKey{shape: sh, slot: in.AuxIdx}]
		case OpGuardValArr:
			return in.NumArgs == 1
		case OpLenTable:
			return in.NumArgs == 1
		}
		return false
	}
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead {
			inPre[in.ID] = true
			if isHoistableOp(in) {
				preCSE[makeKey(in)] = in.ID
			}
		}
	}
	remap := make(map[ValID]ValID, 8)
	// Hoist safe invariant guards/loads from block 0 (always executed on loop entry)
	// and deduplicate identical ops across all blocks.
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			rewriteArgs(in, remap)
			if !isHoistableOp(in) {
				continue
			}
			if !inPre[in.Args[0]] {
				continue
			}
			k := makeKey(in)
			if prev, ok := preCSE[k]; ok {
				remap[in.ID] = prev
				in.Dead = true
				continue
			}
			if bi == 0 {
				reg.Preheader = append(reg.Preheader, *in)
				inPre[in.ID] = true
				preCSE[k] = in.ID
				in.Dead = true
			}
		}
	}
	if len(remap) > 0 {
		applyRemap(reg, remap)
	}
}

// PredPeriodicAdd describes a counted LoopForInt (single-block OpSelect or 3-block diamond CFG)
// performing `if ((idx + off) & mask) == target` (power-of-2, Mod == 0) OR
// `if ((idx + off) % mod) == target` (arbitrary positive Mod in [2, 1<<30]),
// for either TInt or TFloat accumulator/invariant.
type PredPeriodicAdd struct {
	AccVar   int
	IsFloat  bool
	InvVal   ValID
	InvConst bool
	InvImm   int64
	Mask     int64
	Shift    uint8
	Mod      int64 // 0 for power-of-2 bitmask, else arbitrary positive modulus in [2, 1<<30]
	Target   int64
	IsSlot   bool
	TblVal   ValID
	ShapeRef uint32
	SlotIdx  int32
}

// MatchPredPeriodicAdd matches predicated periodic reductions emitted either as a single-block
// OpSelectF/OpSelectI loop OR as a 3-block diamond CFG (`b0: cond -> b1 | b2; b1: acc += inv -> b2; b2: backedge`).
func MatchPredPeriodicAdd(reg *LoopRegion) (PredPeriodicAdd, bool) {
	var zero PredPeriodicAdd
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return zero, false
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) || len(reg.Vars) != 2 {
		return zero, false
	}
	idxVar, accVar := -1, -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
		} else {
			accVar = i
		}
	}
	if idxVar < 0 || accVar < 0 {
		return zero, false
	}
	lv := reg.Vars[accVar]
	if (lv.Type != TInt && lv.Type != TFloat) || !lv.Written || lv.ZeroInit || lv.Synthetic {
		return zero, false
	}
	isFloat := lv.Type == TFloat

	preConstInt := make(map[ValID]int64, 8)
	preValType := make(map[ValID]Type, 8)
	preTbl := make(map[ValID]bool, 4)
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		preValType[pi.ID] = pi.Type
		if pi.Op == OpConstInt {
			preConstInt[pi.ID] = pi.ImmI
		}
		if pi.Op == OpUnboxTable {
			preTbl[pi.ID] = true
		}
	}

	parseCond := func(defs map[ValID]*Inst, constInt map[ValID]int64, cmp *Inst, invert bool) (mask int64, shift uint8, mod int64, normTarget int64, ok bool) {
		getConstInt := func(id ValID) (int64, bool) {
			if c, okC := constInt[id]; okC {
				return c, true
			}
			c, okC := preConstInt[id]
			return c, okC
		}
		isGetIdx := func(id ValID) bool {
			in := defs[id]
			return in != nil && in.Op == OpGetVar && int(in.AuxIdx) == idxVar
		}
		if cmp == nil || cmp.Op != OpCmpI || cmp.NumArgs != 2 {
			return 0, 0, 0, 0, false
		}
		cond := cmp.AuxCond
		if invert {
			cond = cond.Invert()
		}
		if cond != CmpEQ && cond != CmpNE {
			return 0, 0, 0, 0, false
		}
		var predInst *Inst
		var target int64
		var okT bool
		if c, okC := getConstInt(cmp.Args[1]); okC {
			predInst = defs[cmp.Args[0]]
			target, okT = c, true
		} else if c, okC := getConstInt(cmp.Args[0]); okC {
			predInst = defs[cmp.Args[1]]
			target, okT = c, true
		}
		if !okT || predInst == nil || predInst.NumArgs != 2 {
			return 0, 0, 0, 0, false
		}
		var idxExpr ValID = NoVal
		isMod := false
		switch predInst.Op {
		case OpAndI:
			var okM bool
			if c, okC := getConstInt(predInst.Args[1]); okC {
				idxExpr = predInst.Args[0]
				mask, okM = c, true
			} else if c, okC := getConstInt(predInst.Args[0]); okC {
				idxExpr = predInst.Args[1]
				mask, okM = c, true
			}
			if !okM || mask < 1 || mask >= (1<<20) || (mask&(mask+1)) != 0 {
				return 0, 0, 0, 0, false
			}
			if target < 0 || target > mask {
				return 0, 0, 0, 0, false
			}
			if cond == CmpNE {
				if mask != 1 {
					return 0, 0, 0, 0, false
				}
				target = 1 - target
			}
		case OpModI:
			c, okC := getConstInt(predInst.Args[1])
			if !okC || c < 2 || c > (1<<30) {
				return 0, 0, 0, 0, false
			}
			idxExpr = predInst.Args[0]
			if target < 0 || target >= c {
				return 0, 0, 0, 0, false
			}
			if cond == CmpNE {
				if c != 2 {
					return 0, 0, 0, 0, false
				}
				target = 1 - target
			}
			// Power-of-2 modulus uses the faster bitmask path!
			if (c & (c - 1)) == 0 {
				mask = c - 1
			} else {
				mod = c
				isMod = true
			}
		default:
			return 0, 0, 0, 0, false
		}
		var idxOff int64
		if isGetIdx(idxExpr) {
			idxOff = 0
		} else if d := defs[idxExpr]; d != nil && d.Op == OpAddIImm && isGetIdx(d.Args[0]) {
			idxOff = d.ImmI
		} else if d != nil && d.Op == OpAddI {
			if isGetIdx(d.Args[0]) {
				if c, okC := getConstInt(d.Args[1]); okC {
					idxOff = c
				} else {
					return 0, 0, 0, 0, false
				}
			} else if isGetIdx(d.Args[1]) {
				if c, okC := getConstInt(d.Args[0]); okC {
					idxOff = c
				} else {
					return 0, 0, 0, 0, false
				}
			} else {
				return 0, 0, 0, 0, false
			}
		} else if d != nil && d.Op == OpSubI && isGetIdx(d.Args[0]) {
			if c, okC := getConstInt(d.Args[1]); okC {
				idxOff = -c
			} else {
				return 0, 0, 0, 0, false
			}
		} else {
			return 0, 0, 0, 0, false
		}
		if isMod {
			rem := (target - (idxOff % mod)) % mod
			if rem < 0 {
				rem += mod
			}
			return 0, 0, mod, rem, true
		}
		normTarget = (target - idxOff) & mask
		shift = uint8(bits.TrailingZeros64(uint64(mask + 1)))
		return mask, shift, 0, normTarget, true
	}

	// 3-block diamond CFG: b0 (cond -> b1|b2), b1 (acc += inv -> b2), b2 (empty backedge).
	if len(reg.Blocks) == 3 {
		b0, b1, b2 := reg.Blocks[0], reg.Blocks[1], reg.Blocks[2]
		if b0 == nil || b1 == nil || b2 == nil {
			return zero, false
		}
		b1ToExit := (b1.Term.Kind == TermJump && b1.Term.Succ[0] == 2) || b1.Term.Kind == TermBackedge
		if b0.Term.Kind != TermCondBr || !b1ToExit || b2.Term.Kind != TermBackedge {
			return zero, false
		}
		invertCond := false
		if b0.Term.Succ[0] == 1 && b0.Term.Succ[1] == 2 {
			invertCond = false
		} else if b0.Term.Succ[0] == 2 && b0.Term.Succ[1] == 1 {
			invertCond = true
		} else {
			return zero, false
		}
		for i := range b2.Insts {
			if !b2.Insts[i].Dead {
				return zero, false
			}
		}
		b0Defs := make(map[ValID]*Inst, len(b0.Insts))
		b0Consts := make(map[ValID]int64, 4)
		for i := range b0.Insts {
			in := &b0.Insts[i]
			if in.Dead {
				continue
			}
			b0Defs[in.ID] = in
			switch in.Op {
			case OpConstInt:
				b0Consts[in.ID] = in.ImmI
			case OpModI:
				if !in.BCE {
					if in.NumArgs != 2 {
						return zero, false
					}
					c, ok := b0Consts[in.Args[1]]
					if !ok {
						c, ok = preConstInt[in.Args[1]]
					}
					if !ok || c == 0 {
						return zero, false
					}
				}
			case OpGetVar, OpAndI, OpAddIImm, OpAddI, OpSubI, OpCmpI:
			default:
				return zero, false
			}
		}
		cmp := b0Defs[b0.Term.CondVal]
		mask, shift, mod, normTarget, okC := parseCond(b0Defs, b0Consts, cmp, invertCond)
		if !okC {
			return zero, false
		}
		b1Defs := make(map[ValID]*Inst, len(b1.Insts))
		b1Consts := make(map[ValID]int64, 4)
		var setInst, slotLoad *Inst
		for i := range b1.Insts {
			in := &b1.Insts[i]
			if in.Dead {
				continue
			}
			b1Defs[in.ID] = in
			switch in.Op {
			case OpConstInt:
				b1Consts[in.ID] = in.ImmI
			case OpGetVar, OpAddIImm, OpAddI, OpSubI, OpAddF, OpGuardShape:
			case OpLoadSlotFloat:
				if slotLoad != nil || !isFloat {
					return zero, false
				}
				slotLoad = in
			case OpSetVar:
				if int(in.AuxIdx) != accVar || setInst != nil {
					return zero, false
				}
				setInst = in
			default:
				return zero, false
			}
		}
		if setInst == nil {
			return zero, false
		}
		isGetAcc := func(id ValID) bool {
			in := b1Defs[id]
			return in != nil && in.Op == OpGetVar && int(in.AuxIdx) == accVar
		}
		addInst := b1Defs[setInst.Args[0]]
		if addInst == nil {
			return zero, false
		}
		getB1Const := func(id ValID) (int64, bool) {
			if c, ok := b1Consts[id]; ok {
				return c, true
			}
			if c, ok := b0Consts[id]; ok {
				return c, true
			}
			c, ok := preConstInt[id]
			return c, ok
		}
		if isFloat {
			if addInst.Op != OpAddF || addInst.NumArgs != 2 {
				return zero, false
			}
			var other ValID = NoVal
			if isGetAcc(addInst.Args[0]) {
				other = addInst.Args[1]
			} else if isGetAcc(addInst.Args[1]) {
				other = addInst.Args[0]
			} else {
				return zero, false
			}
			if preValType[other] == TFloat {
				if slotLoad != nil {
					return zero, false
				}
				return PredPeriodicAdd{
					AccVar: accVar, IsFloat: true, InvVal: other,
					Mask: mask, Shift: shift, Mod: mod, Target: normTarget,
				}, true
			}
			if slotLoad != nil && other == slotLoad.ID {
				gs := b1Defs[slotLoad.Args[0]]
				if gs == nil || gs.Op != OpGuardShape || !preTbl[gs.Args[0]] {
					return zero, false
				}
				return PredPeriodicAdd{
					AccVar: accVar, IsFloat: true,
					Mask: mask, Shift: shift, Mod: mod, Target: normTarget,
					IsSlot: true, TblVal: gs.Args[0], ShapeRef: gs.AuxU32, SlotIdx: slotLoad.AuxIdx,
				}, true
			}
			return zero, false
		}
		// Integer diamond CFG.
		var invVal ValID = NoVal
		var invConst bool
		var invImm int64
		switch addInst.Op {
		case OpAddIImm:
			if !isGetAcc(addInst.Args[0]) {
				return zero, false
			}
			invConst, invImm = true, addInst.ImmI
		case OpAddI:
			var other ValID = NoVal
			if isGetAcc(addInst.Args[0]) {
				other = addInst.Args[1]
			} else if isGetAcc(addInst.Args[1]) {
				other = addInst.Args[0]
			} else {
				return zero, false
			}
			if c, ok := getB1Const(other); ok {
				invConst, invImm = true, c
			} else if preValType[other] == TInt {
				invVal = other
			} else {
				return zero, false
			}
		case OpSubI:
			if !isGetAcc(addInst.Args[0]) {
				return zero, false
			}
			if c, ok := getB1Const(addInst.Args[1]); ok {
				invConst, invImm = true, -c
			} else {
				return zero, false
			}
		default:
			return zero, false
		}
		return PredPeriodicAdd{
			AccVar: accVar, IsFloat: false, InvVal: invVal, InvConst: invConst, InvImm: invImm,
			Mask: mask, Shift: shift, Mod: mod, Target: normTarget,
		}, true
	}

	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return zero, false
	}

	blk := reg.Blocks[0]
	defs := make(map[ValID]*Inst, len(blk.Insts))
	constInt := make(map[ValID]int64, 4)
	var setInst *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		switch in.Op {
		case OpConstInt:
			constInt[in.ID] = in.ImmI
		case OpModI:
			if !in.BCE {
				if in.NumArgs != 2 {
					return zero, false
				}
				c, ok := constInt[in.Args[1]]
				if !ok {
					c, ok = preConstInt[in.Args[1]]
				}
				if !ok || c == 0 {
					return zero, false
				}
			}
		case OpGetVar, OpAndI, OpAddIImm, OpAddI, OpSubI, OpAddF, OpCmpI, OpSelectI, OpSelectF:
		case OpSetVar:
			if int(in.AuxIdx) != accVar || setInst != nil {
				return zero, false
			}
			setInst = in
		default:
			return zero, false
		}
	}
	if setInst == nil {
		return zero, false
	}
	getConstInt := func(id ValID) (int64, bool) {
		if c, ok := constInt[id]; ok {
			return c, true
		}
		c, ok := preConstInt[id]
		return c, ok
	}
	isGetVar := func(id ValID, v int) bool {
		in := defs[id]
		return in != nil && in.Op == OpGetVar && int(in.AuxIdx) == v
	}

	sel := defs[setInst.Args[0]]
	if sel == nil || sel.NumArgs != 3 {
		return zero, false
	}
	if (isFloat && sel.Op != OpSelectF) || (!isFloat && sel.Op != OpSelectI) {
		return zero, false
	}
	// Resolve (cond, addInst, swappedArms).
	var addInst *Inst
	swapped := false
	if isGetVar(sel.Args[2], accVar) {
		addInst = defs[sel.Args[1]]
	} else if isGetVar(sel.Args[1], accVar) {
		addInst = defs[sel.Args[2]]
		swapped = true
	} else {
		return zero, false
	}
	if addInst == nil {
		return zero, false
	}

	var invVal ValID = NoVal
	var invConst bool
	var invImm int64
	if isFloat {
		if addInst.Op != OpAddF || addInst.NumArgs != 2 {
			return zero, false
		}
		if isGetVar(addInst.Args[0], accVar) && preValType[addInst.Args[1]] == TFloat {
			invVal = addInst.Args[1]
		} else if isGetVar(addInst.Args[1], accVar) && preValType[addInst.Args[0]] == TFloat {
			invVal = addInst.Args[0]
		} else {
			return zero, false
		}
	} else {
		switch addInst.Op {
		case OpAddIImm:
			if !isGetVar(addInst.Args[0], accVar) {
				return zero, false
			}
			invConst = true
			invImm = addInst.ImmI
		case OpAddI:
			if isGetVar(addInst.Args[0], accVar) {
				if c, ok := getConstInt(addInst.Args[1]); ok {
					invConst, invImm = true, c
				} else if preValType[addInst.Args[1]] == TInt {
					invVal = addInst.Args[1]
				} else {
					return zero, false
				}
			} else if isGetVar(addInst.Args[1], accVar) {
				if c, ok := getConstInt(addInst.Args[0]); ok {
					invConst, invImm = true, c
				} else if preValType[addInst.Args[0]] == TInt {
					invVal = addInst.Args[0]
				} else {
					return zero, false
				}
			} else {
				return zero, false
			}
		case OpSubI:
			if !isGetVar(addInst.Args[0], accVar) {
				return zero, false
			}
			if c, ok := getConstInt(addInst.Args[1]); ok {
				invConst, invImm = true, -c
			} else {
				return zero, false
			}
		default:
			return zero, false
		}
	}

	// Parse condition via shared parseCond (supports OpAndI bitmask and OpModI arbitrary mod).
	cmp := defs[sel.Args[0]]
	mask, shift, mod, normTarget, okC := parseCond(defs, constInt, cmp, swapped)
	if !okC {
		return zero, false
	}

	// Verify no dead/side-effecting instructions slipped in; every live op is part of this pattern.
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == OpSetVar && in != setInst {
			return zero, false
		}
	}
	return PredPeriodicAdd{
		AccVar:   accVar,
		IsFloat:  isFloat,
		InvVal:   invVal,
		InvConst: invConst,
		InvImm:   invImm,
		Mask:     mask,
		Shift:    shift,
		Mod:      mod,
		Target:   normTarget,
	}, true
}

// TableSwapAddF describes a single-block step-±1 counted LoopForInt performing
// `s = s + t_0.x; t_0,...,t_{K-1} = t_1,...,t_{K-1},t_0` over K in [2, 4] TTable LoopVars
// and a TFloat accumulator.
type TableSwapAddF struct {
	AccVar   int
	TblVarA  int
	TblVarB  int
	TblVars  [4]int
	NumTbls  int
	ShapeRef uint32
	SlotIdx  int32
}

// MatchTableSwapAddF matches single-block K-periodic (2 <= K <= 4) TTable cyclic rotation reductions.
func MatchTableSwapAddF(reg *LoopRegion) (TableSwapAddF, bool) {
	var zero TableSwapAddF
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return zero, false
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return zero, false
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) {
		return zero, false
	}
	k := len(reg.Vars) - 2
	if k < 2 || k > 4 {
		return zero, false
	}
	idxVar, accVar := -1, -1
	var tblVars [4]int
	var isTblVar = make(map[int]bool, k)
	nTbl := 0
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
		} else if lv.Type == TFloat && lv.Written && !lv.ZeroInit && !lv.Synthetic && accVar < 0 {
			accVar = i
		} else if lv.Type == TTable && lv.Written && !lv.Synthetic && nTbl < k {
			tblVars[nTbl] = i
			isTblVar[i] = true
			nTbl++
		} else {
			return zero, false
		}
	}
	if idxVar < 0 || accVar < 0 || nTbl != k {
		return zero, false
	}
	blk := reg.Blocks[0]
	defs := make(map[ValID]*Inst, len(blk.Insts))
	var setAcc, ldInst *Inst
	setTbl := make(map[int]*Inst, k)
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		switch in.Op {
		case OpGetVar, OpGuardShape, OpAddF:
		case OpLoadSlotFloat:
			if ldInst != nil {
				return zero, false
			}
			ldInst = in
		case OpSetVar:
			v := int(in.AuxIdx)
			if v == accVar {
				if setAcc != nil {
					return zero, false
				}
				setAcc = in
			} else if isTblVar[v] {
				if setTbl[v] != nil {
					return zero, false
				}
				setTbl[v] = in
			} else {
				return zero, false
			}
		default:
			return zero, false
		}
	}
	if setAcc == nil || len(setTbl) != k || ldInst == nil {
		return zero, false
	}
	// Map each table var dst <- src (from OpGetVar).
	nextSrc := make(map[int]int, k)
	for _, tv := range tblVars[:k] {
		g := defs[setTbl[tv].Args[0]]
		if g == nil || g.Op != OpGetVar || !isTblVar[int(g.AuxIdx)] {
			return zero, false
		}
		nextSrc[tv] = int(g.AuxIdx)
	}
	// Verify ldInst loads from one of the table vars via OpGuardShape.
	gs := defs[ldInst.Args[0]]
	if gs == nil || gs.Op != OpGuardShape {
		return zero, false
	}
	gt := defs[gs.Args[0]]
	if gt == nil || gt.Op != OpGetVar || !isTblVar[int(gt.AuxIdx)] {
		return zero, false
	}
	// Trace the single K-cycle starting at the loaded table var: t_0 -> t_1 -> ... -> t_{K-1} -> t_0.
	var cycle [4]int
	seen := make(map[int]bool, k)
	cur := int(gt.AuxIdx)
	for step := 0; step < k; step++ {
		if seen[cur] {
			return zero, false
		}
		seen[cur] = true
		cycle[step] = cur
		cur = nextSrc[cur]
	}
	if cur != cycle[0] || len(seen) != k {
		return zero, false
	}
	// Verify acc' = acc + ld.
	add := defs[setAcc.Args[0]]
	if add == nil || add.Op != OpAddF || add.NumArgs != 2 {
		return zero, false
	}
	checkAccAdd := func(a, b ValID) bool {
		ga := defs[a]
		return ga != nil && ga.Op == OpGetVar && int(ga.AuxIdx) == accVar && b == ldInst.ID
	}
	if !checkAccAdd(add.Args[0], add.Args[1]) && !checkAccAdd(add.Args[1], add.Args[0]) {
		return zero, false
	}
	return TableSwapAddF{
		AccVar:   accVar,
		TblVarA:  cycle[0],
		TblVarB:  cycle[1],
		TblVars:  cycle,
		NumTbls:  k,
		ShapeRef: gs.AuxU32,
		SlotIdx:  ldInst.AuxIdx,
	}, true
}

// detectIdempSlotStore recognizes a single-block step-±1 counted LoopForInt whose entire
// live body is `o.x = v` where o is a Preheader OpUnboxTable and v is a Preheader TFloat/TInt.
func detectIdempSlotStore(reg *LoopRegion) {
	if plan := matchIdempSlotStore(reg); plan != nil {
		reg.IdempStore = plan
	}
}

func matchIdempSlotStore(reg *LoopRegion) *IdempSlotStorePlan {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return nil
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return nil
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) || len(reg.Vars) != 1 || !reg.Vars[0].IsForIdx {
		return nil
	}
	preTbl := make(map[ValID]bool, 4)
	preType := make(map[ValID]Type, 8)
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		preType[pi.ID] = pi.Type
		if pi.Op == OpUnboxTable {
			preTbl[pi.ID] = true
		}
	}
	blk := reg.Blocks[0]
	defs := make(map[ValID]*Inst, 4)
	var store *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		switch in.Op {
		case OpGuardShape:
		case OpStoreSlotFloat, OpStoreSlotInt:
			if store != nil {
				return nil
			}
			store = in
		default:
			return nil
		}
	}
	if store == nil {
		return nil
	}
	gs := defs[store.Args[0]]
	if gs == nil || gs.Op != OpGuardShape || !preTbl[gs.Args[0]] {
		return nil
	}
	valID := store.Args[1]
	isFloat := store.Op == OpStoreSlotFloat
	if isFloat && preType[valID] != TFloat {
		return nil
	}
	if !isFloat && preType[valID] != TInt {
		return nil
	}
	return &IdempSlotStorePlan{
		TblVal:     gs.Args[0],
		Val:        valID,
		ValIsFloat: isFloat,
		ShapeRef:   gs.AuxU32,
		SlotIdx:    store.AuxIdx,
	}
}

func isCommutative(op Op) bool {
	switch op {
	case OpAddI, OpMulI, OpAndI, OpOrI, OpXorI, OpAddF, OpMulF:
		return true
	}
	return false
}

// runBCE performs Bounds-Check Elimination for counted integer for loops (LoopForInt).
// For any array access whose index is affine `BaseOff + LoopIdx + Delta`, we aggregate
// `[minDelta, maxDelta]` per `(arrVal, BaseOff)` across the loop, emit ONE preheader
// OpGuardRange check, and mark every covered load/store with BCE = true!
func runBCE(reg *LoopRegion) {
	if reg.Kind != LoopForInt {
		return
	}
	type rangeKey struct {
		arrVal  ValID
		baseOff ValID
	}
	type rangeSpan struct {
		minDelta int64
		maxDelta int64
		instPtrs []*Inst
	}
	spans := make(map[rangeKey]*rangeSpan, 8)
	var order []rangeKey

	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable:
				arrV := in.Args[0]
				idxV := in.Args[1]
				af, ok := reg.Affine[idxV]
				if !ok || !af.Valid {
					continue
				}
				if af.Delta < -16 || af.Delta > 16 {
					continue
				}
				rk := rangeKey{arrVal: arrV, baseOff: af.BaseOff}
				sp, exists := spans[rk]
				if !exists {
					sp = &rangeSpan{minDelta: af.Delta, maxDelta: af.Delta}
					spans[rk] = sp
					order = append(order, rk)
				} else {
					if af.Delta < sp.minDelta {
						sp.minDelta = af.Delta
					}
					if af.Delta > sp.maxDelta {
						sp.maxDelta = af.Delta
					}
				}
				sp.instPtrs = append(sp.instPtrs, in)
			}
		}
	}

	for _, rk := range order {
		sp := spans[rk]
		id := reg.newVal()
		numArgs := uint8(1)
		if rk.baseOff != NoVal {
			numArgs = 2
		}
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpGuardRange,
			Type:     TUnknown,
			Args:     [3]ValID{rk.arrVal, rk.baseOff, NoVal},
			NumArgs:  numArgs,
			UpvalIdx: -1,
			ImmI:     sp.minDelta,
			ImmI2:    sp.maxDelta,
		})
		for _, p := range sp.instPtrs {
			p.BCE = true
		}
	}

	// Mask and floor-remainder indexes with positive bias share one
	// preheader length check per array, using their maximum zero-based index.
	constInt := make(map[ValID]int64, 16)
	defs := make(map[ValID]*Inst, 32)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpConstInt {
			constInt[in.ID] = in.ImmI
		}
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead {
				defs[in.ID] = in
				if in.Op == OpConstInt {
					constInt[in.ID] = in.ImmI
				}
			}
		}
	}
	maskMax := make(map[ValID]int64, 4)
	maskInsts := make(map[ValID][]*Inst, 4)
	var maskOrder []ValID
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.BCE {
				continue
			}
			switch in.Op {
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure,
				OpStoreArrInt, OpStoreArrFlt, OpStoreArrBool, OpStoreArrTable:
			default:
				continue
			}
			addIn := defs[in.Args[1]]
			if addIn == nil {
				continue
			}
			var base *Inst
			var bias int64
			if addIn.Op == OpAddIImm {
				base, bias = defs[addIn.Args[0]], addIn.ImmI
			} else if addIn.Op == OpAddI {
				if c, ok := constInt[addIn.Args[1]]; ok {
					base, bias = defs[addIn.Args[0]], c
				} else if c, ok := constInt[addIn.Args[0]]; ok {
					base, bias = defs[addIn.Args[1]], c
				}
			}
			arrV := in.Args[0]
			// A row selected inside the body has no preheader length.
			if base == nil || bias <= 0 || defs[arrV] != nil {
				continue
			}
			var mask int64 = -1
			switch base.Op {
			case OpAndI:
				if c, ok := constInt[base.Args[1]]; ok && c >= 0 {
					mask = c
				} else if c, ok := constInt[base.Args[0]]; ok && c >= 0 {
					mask = c
				}
			case OpModI:
				// Lua floor remainder lies in [0,d-1] even for negative
				// dividends. Never infer this for a dynamic or negative d.
				if d, ok := constInt[base.Args[1]]; ok && d > 0 {
					mask = d - 1
				}
			}
			// arrLen is uint32. Reject impossible spans before adding
			// the bias, including signed overflow near MaxInt64.
			if mask < 0 || mask > math.MaxUint32-bias {
				continue
			}
			mask += bias - 1
			if prev, exists := maskMax[arrV]; !exists {
				maskMax[arrV] = mask
				maskOrder = append(maskOrder, arrV)
			} else if mask > prev {
				maskMax[arrV] = mask
			}
			maskInsts[arrV] = append(maskInsts[arrV], in)
		}
	}
	for _, arrV := range maskOrder {
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpGuardMaskBound,
			Type:     TUnknown,
			Args:     [3]ValID{arrV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			ImmI:     maskMax[arrV],
		})
		for _, p := range maskInsts[arrV] {
			p.BCE = true
		}
	}

	// Cyclic closed-int interval BCE (e.g. lagged Fibonacci PRNG in scimark/MC):
	// Prove that a closed upvalue counter updated solely via
	//   next = (cur < Hi) ? cur + 1 : 1
	// stays in [1, Hi] for the entire loop once guarded in the preheader,
	// and propagate [1, Hi] through wrap-around selects
	//   h = (x - D < 1) ? (x - D) + Hi : (x - D)   (1 <= D < Hi).
	runCyclicIntervalBCE(reg, defs, constInt)
}

func matchSelectLT(sel *Inst, defs map[ValID]*Inst, constInt map[ValID]int64) (x ValID, bound int64, tVal, fVal ValID, ok bool) {
	if sel == nil || sel.Op != OpSelectI || sel.NumArgs != 3 {
		return NoVal, 0, NoVal, NoVal, false
	}
	cmp := defs[sel.Args[0]]
	if cmp == nil || cmp.Op != OpCmpI || cmp.NumArgs != 2 {
		return NoVal, 0, NoVal, NoVal, false
	}
	rhs, okR := constInt[cmp.Args[1]]
	if !okR {
		return NoVal, 0, NoVal, NoVal, false
	}
	switch cmp.AuxCond {
	case CmpLT:
		return cmp.Args[0], rhs, sel.Args[1], sel.Args[2], true
	case CmpGE:
		return cmp.Args[0], rhs, sel.Args[2], sel.Args[1], true
	case CmpLE:
		return cmp.Args[0], rhs + 1, sel.Args[1], sel.Args[2], true
	case CmpGT:
		return cmp.Args[0], rhs + 1, sel.Args[2], sel.Args[1], true
	}
	return NoVal, 0, NoVal, NoVal, false
}

func matchAddConst(id ValID, defs map[ValID]*Inst, constInt map[ValID]int64) (base ValID, delta int64, ok bool) {
	in := defs[id]
	if in == nil {
		return NoVal, 0, false
	}
	switch in.Op {
	case OpAddIImm:
		return in.Args[0], in.ImmI, true
	case OpAddI:
		if c, okC := constInt[in.Args[1]]; okC {
			return in.Args[0], c, true
		}
		if c, okC := constInt[in.Args[0]]; okC {
			return in.Args[1], c, true
		}
	case OpSubI:
		if c, okC := constInt[in.Args[1]]; okC {
			return in.Args[0], -c, true
		}
	}
	return NoVal, 0, false
}

func runCyclicIntervalBCE(reg *LoopRegion, defs map[ValID]*Inst, constInt map[ValID]int64) {
	if len(reg.Blocks) == 0 {
		return
	}
	// Reject any upvalue modified in secondary blocks (control-flow dependent updates).
	blockedUV := make(map[ValID]bool, 2)
	for bi := 1; bi < len(reg.Blocks); bi++ {
		for i := range reg.Blocks[bi].Insts {
			in := &reg.Blocks[bi].Insts[i]
			if !in.Dead && in.Op == OpStoreClosedInt {
				blockedUV[in.Args[0]] = true
			}
		}
	}
	blk := reg.Blocks[0]
	type uvState struct {
		hi    int64
		valid bool
	}
	states := make(map[ValID]*uvState, 2)
	for uv := range blockedUV {
		states[uv] = &uvState{valid: false}
	}
	valRange := make(map[ValID]int64, 8) // ValID -> proven Hi in [1, Hi]

	isCyclicStep := func(uv ValID, next ValID, hiWant int64) (int64, bool) {
		sel := defs[next]
		x, bound, tVal, fVal, ok := matchSelectLT(sel, defs, constInt)
		if !ok || bound < 2 || (hiWant != 0 && bound != hiWant) {
			return 0, false
		}
		if fv, okF := constInt[fVal]; !okF || fv != 1 {
			return 0, false
		}
		tb, td, okT := matchAddConst(tVal, defs, constInt)
		if !okT || tb != x || td != 1 {
			return 0, false
		}
		// x must be a load of uv or already proven in the same uv cyclic chain.
		if xi := defs[x]; xi != nil && xi.Op == OpLoadClosedInt && xi.Args[0] == uv {
			return bound, true
		}
		if prevHi, okP := valRange[x]; okP && prevHi == bound {
			return bound, true
		}
		return 0, false
	}

	// Pass 1: discover closed upvalues updated solely via cyclic step [1, Hi].
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == OpLoadClosedInt {
			st := states[in.Args[0]]
			if st == nil {
				st = &uvState{valid: true}
				states[in.Args[0]] = st
			}
			continue
		}
		if in.Op == OpStoreClosedInt {
			uv := in.Args[0]
			st := states[uv]
			if st == nil {
				st = &uvState{valid: true}
				states[uv] = st
			}
			if !st.valid {
				continue
			}
			hi, ok := isCyclicStep(uv, in.Args[1], st.hi)
			if !ok {
				st.valid = false
				continue
			}
			st.hi = hi
			valRange[in.Args[1]] = hi
		}
	}

	// Pass 2: propagate proven [1, Hi] bounds through wrap-around selects.
	// Note: we first seed valRange for all OpLoadClosedInt of valid cyclic upvalues.
	guardedUV := make(map[ValID]int64, 2)
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == OpLoadClosedInt {
			if st := states[in.Args[0]]; st != nil && st.valid && st.hi >= 2 {
				valRange[in.ID] = st.hi
				guardedUV[in.Args[0]] = st.hi
			}
			continue
		}
		if in.Op == OpStoreClosedInt {
			if st := states[in.Args[0]]; st != nil && st.valid && st.hi >= 2 {
				valRange[in.Args[1]] = st.hi
				guardedUV[in.Args[0]] = st.hi
			}
			continue
		}
		if in.Op == OpSelectI {
			x, bound, tVal, fVal, ok := matchSelectLT(in, defs, constInt)
			if !ok || bound != 1 || fVal != x {
				continue
			}
			src, d, okD := matchAddConst(x, defs, constInt)
			if !okD || d >= 0 {
				continue
			}
			hi, okSrc := valRange[src]
			if !okSrc || -d >= hi {
				continue
			}
			tb, td, okT := matchAddConst(tVal, defs, constInt)
			if !okT || tb != x || td != hi {
				continue
			}
			valRange[in.ID] = hi
		}
	}
	if len(guardedUV) == 0 {
		return
	}

	// Pass 3: eliminate bounds checks on array accesses indexed by proven [1, Hi] values.
	arrTypes := make(map[ValID]Type, len(reg.Preheader))
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && (in.Op == OpGuardTableArr || in.Op == OpGuardCalleeUpvalArr) {
			arrTypes[in.ID] = in.Type
		}
	}
	arrNeed := make(map[ValID]int64, 2)
	var arrOrder []ValID
	var bceInsts []*Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead || in.BCE {
			continue
		}
		switch in.Op {
		case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
		default:
			continue
		}
		hi, ok := valRange[in.Args[1]]
		if !ok || hi < 2 {
			continue
		}
		arrV := in.Args[0]
		if prev, exists := arrNeed[arrV]; !exists {
			arrNeed[arrV] = hi
			arrOrder = append(arrOrder, arrV)
		} else if hi > prev {
			arrNeed[arrV] = hi
		}
		bceInsts = append(bceInsts, in)
	}
	if len(bceInsts) == 0 {
		return
	}
	genFloatOK := make(map[ValID]bool, 2)
	for _, arrV := range arrOrder {
		if arrTypes[arrV] != TArrGenericFloat {
			continue
		}
		ok := true
		for _, rb := range reg.Blocks {
			for i := range rb.Insts {
				ri := &rb.Insts[i]
				if ri.Dead || ri.Args[0] != arrV {
					continue
				}
				if ri.Op != OpLoadArrGenericFloat && ri.Op != OpStoreArrGenericFlt && ri.Op != OpLoadArrLen {
					ok = false
					break
				}
			}
		}
		genFloatOK[arrV] = ok
	}
	for uv, hi := range guardedUV {
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       reg.newVal(),
			Op:       OpGuardIntRange,
			Type:     TUnknown,
			Args:     [3]ValID{uv, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			ImmI:     1,
			ImmI2:    hi,
		})
	}
	for _, arrV := range arrOrder {
		guardOp := OpGuardArrMinLen
		if arrTypes[arrV] == TArrGenericFloat {
			if !genFloatOK[arrV] {
				continue
			}
			guardOp = OpGuardArrGenericAllFloat
		}
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       reg.newVal(),
			Op:       guardOp,
			Type:     TUnknown,
			Args:     [3]ValID{arrV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			ImmI:     arrNeed[arrV],
		})
	}
	for _, p := range bceInsts {
		if arrTypes[p.Args[0]] == TArrGenericFloat && !genFloatOK[p.Args[0]] {
			continue
		}
		p.BCE = true
	}
}

// runNewTableSmallSRA scalar-replaces any non-escaping OpNewTableSmall (zero
// metatable, 1..2 scalar fields of type TInt/TFloat/TBool) whose produced ValID
// is used solely by same-block OpLoadSlot{Int,Float} and OpStoreSlot{Int,Float}
// instructions on constant field slots in [0, nFields) with matching types.
// Any table referenced by OpGuardShape, OpStoreArr*, OpSetVar, terminators,
// comparisons, calls, or any cross-block instruction is left untouched.
func runNewTableSmallSRA(reg *LoopRegion) bool {
	if reg == nil {
		return false
	}
	// Fast exit when no live OpNewTableSmall exists in the region.
	hasNew := false
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && blk.Insts[i].Op == OpNewTableSmall {
				hasNew = true
				break
			}
		}
		if hasNew {
			break
		}
	}
	if !hasNew {
		return false
	}

	subst := make(map[ValID]ValID, 8)
	resolve := func(v ValID) ValID {
		for {
			next, ok := subst[v]
			if !ok || next == v {
				return v
			}
			v = next
		}
	}

	changed := false
	for bi, blk := range reg.Blocks {
		for i := range blk.Insts {
			ni := &blk.Insts[i]
			if ni.Dead || ni.Op != OpNewTableSmall {
				continue
			}
			tblID := ni.ID
			nFields := int(ni.AuxIdx & 0xf)
			if nFields < 1 || nFields > 2 || int(ni.NumArgs) != 1+nFields {
				continue
			}
			var fieldTypes [2]Type
			var curVal [2]ValID
			valid := true
			for j := 0; j < nFields; j++ {
				ft := Type((ni.AuxIdx >> (4 + 4*j)) & 0xf)
				if ft != TInt && ft != TFloat && ft != TBool {
					valid = false
					break
				}
				v := resolve(ni.Args[1+j])
				if v == NoVal || v == tblID {
					valid = false
					break
				}
				fieldTypes[j] = ft
				curVal[j] = v
			}
			if !valid {
				continue
			}

			// Verify tblID never appears in any preheader, other block, or terminator.
			escapes := false
			for p := range reg.Preheader {
				in := &reg.Preheader[p]
				if in.Dead {
					continue
				}
				for a := 0; a < int(in.NumArgs); a++ {
					if in.Args[a] == tblID {
						escapes = true
						break
					}
				}
				if escapes {
					break
				}
			}
			if !escapes {
				for bj, ob := range reg.Blocks {
					if ob.Term.CondVal == tblID || ob.Term.BatchPollCnt == tblID || ob.Term.BatchPollLo == tblID {
						escapes = true
						break
					}
					if bj == bi {
						continue
					}
					for j := range ob.Insts {
						in := &ob.Insts[j]
						if in.Dead {
							continue
						}
						for a := 0; a < int(in.NumArgs); a++ {
							if in.Args[a] == tblID {
								escapes = true
								break
							}
						}
						if escapes {
							break
						}
					}
					if escapes {
						break
					}
				}
			}
			if escapes {
				continue
			}

			// Verify no instruction before i in blk references tblID, and every use
			// after i is a type-matching OpLoadSlot{Int,Float} or OpStoreSlot{Int,Float}
			// on a valid constant slot [0, nFields).
			for j := 0; j < i; j++ {
				in := &blk.Insts[j]
				if in.Dead {
					continue
				}
				for a := 0; a < int(in.NumArgs); a++ {
					if in.Args[a] == tblID {
						escapes = true
						break
					}
				}
				if escapes {
					break
				}
			}
			if escapes {
				continue
			}
			for j := i + 1; j < len(blk.Insts); j++ {
				in := &blk.Insts[j]
				if in.Dead {
					continue
				}
				usesTbl := false
				for a := 0; a < int(in.NumArgs); a++ {
					if in.Args[a] == tblID {
						usesTbl = true
						break
					}
				}
				if !usesTbl {
					continue
				}
				slot := int(in.AuxIdx)
				if slot < 0 || slot >= nFields || in.Args[0] != tblID {
					escapes = true
					break
				}
				switch in.Op {
				case OpLoadSlotInt:
					if in.NumArgs != 1 || fieldTypes[slot] != TInt {
						escapes = true
					}
				case OpLoadSlotFloat:
					if in.NumArgs != 1 || fieldTypes[slot] != TFloat {
						escapes = true
					}
				case OpStoreSlotInt:
					if in.NumArgs != 2 || fieldTypes[slot] != TInt || in.Args[1] == tblID || in.Args[1] == NoVal {
						escapes = true
					}
				case OpStoreSlotFloat:
					if in.NumArgs != 2 || fieldTypes[slot] != TFloat || in.Args[1] == tblID || in.Args[1] == NoVal {
						escapes = true
					}
				default:
					escapes = true
				}
				if escapes {
					break
				}
			}
			if escapes {
				continue
			}

			// All uses are provably safe same-block scalar slot loads/stores.
			// Forward loads to current SSA values and kill stores + OpNewTableSmall.
			for j := i + 1; j < len(blk.Insts); j++ {
				in := &blk.Insts[j]
				if in.Dead || in.NumArgs == 0 || in.Args[0] != tblID {
					continue
				}
				slot := int(in.AuxIdx)
				switch in.Op {
				case OpLoadSlotInt, OpLoadSlotFloat:
					subst[in.ID] = curVal[slot]
					in.Dead = true
				case OpStoreSlotInt, OpStoreSlotFloat:
					curVal[slot] = resolve(in.Args[1])
					in.Dead = true
				}
			}
			ni.Dead = true
			changed = true
		}
	}

	if changed && len(subst) > 0 {
		for _, blk := range reg.Blocks {
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				for a := 0; a < int(in.NumArgs); a++ {
					if r := resolve(in.Args[a]); r != in.Args[a] {
						in.Args[a] = r
					}
				}
			}
			if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
				if r := resolve(blk.Term.CondVal); r != blk.Term.CondVal {
					blk.Term.CondVal = r
				}
			}
			if r := resolve(blk.Term.BatchPollCnt); r != blk.Term.BatchPollCnt {
				blk.Term.BatchPollCnt = r
			}
			if r := resolve(blk.Term.BatchPollLo); r != blk.Term.BatchPollLo {
				blk.Term.BatchPollLo = r
			}
		}
	}
	return changed
}

func runDCE(reg *LoopRegion) {
	// First eliminate OpSetVar writes to non-LiveOut, non-for-idx LoopVars that are
	// never read by any OpGetVar in the region (e.g. dead temp register `k-1` in Sieve).
	// Removing them lets verifyOrHoistDeoptSafety see the true first observable mutation.
	varRead := make([]bool, len(reg.Vars))
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpGetVar && in.AuxIdx >= 0 && int(in.AuxIdx) < len(varRead) {
				varRead[in.AuxIdx] = true
			}
		}
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpSetVar && in.AuxIdx >= 0 && int(in.AuxIdx) < len(reg.Vars) {
				lv := &reg.Vars[in.AuxIdx]
				if !lv.LiveOut && !lv.IsForIdx && !varRead[in.AuxIdx] {
					in.Dead = true
				}
			}
		}
	}

	used := make([]bool, reg.NextVal)
	mark := func(v ValID) {
		if v >= 0 && int(v) < len(used) {
			used[v] = true
		}
	}
	for _, lv := range reg.Vars {
		mark(lv.InitVal)
	}
	// Fixed-point backward liveness over body blocks and preheader.
	for pass := 0; pass < 4; pass++ {
		changed := false
		markCh := func(v ValID) {
			if v >= 0 && int(v) < len(used) && !used[v] {
				used[v] = true
				changed = true
			}
		}
		for _, blk := range reg.Blocks {
			if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
				markCh(blk.Term.CondVal)
			}
			if blk.Term.BatchPollPC > 0 {
				if blk.Term.BatchPollCnt != NoVal {
					markCh(blk.Term.BatchPollCnt)
				}
				if blk.Term.BatchPollLo != NoVal {
					markCh(blk.Term.BatchPollLo)
				}
			}
			for i := len(blk.Insts) - 1; i >= 0; i-- {
				in := &blk.Insts[i]
				if in.Dead {
					continue
				}
				if hasSideEffect(in) || used[in.ID] {
					for k := uint8(0); k < in.NumArgs; k++ {
						markCh(in.Args[k])
					}
				}
			}
		}
		for i := len(reg.Preheader) - 1; i >= 0; i-- {
			in := &reg.Preheader[i]
			if in.Dead {
				continue
			}
			if hasSideEffect(in) || used[in.ID] {
				for k := uint8(0); k < in.NumArgs; k++ {
					markCh(in.Args[k])
				}
			}
		}
		if !changed {
			break
		}
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && !hasSideEffect(in) && !used[in.ID] {
				in.Dead = true
			}
		}
	}
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && !hasSideEffect(in) && !used[in.ID] {
			in.Dead = true
		}
	}
}

func hasSideEffect(in *Inst) bool {
	if canDeoptMidLoop(in) {
		return true
	}
	switch in.Op {
	case OpLoopCnt, OpLoopStep, OpLoopIdx,
		OpUnboxInt, OpUnboxFloat, OpUnboxNumFloat, OpUnboxBool, OpUnboxTable, OpUnboxStr,
		OpGuardTableArr, OpGuardUpvalInt, OpGuardUpvalFlt, OpGuardStrLen,
		OpSetVar, OpStoreClosedInt,
		OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable,
		OpNewTableSmall, OpGuardICAddChain,
		OpStoreSlotFloat, OpStoreSlotInt,
		OpGuardRange, OpGuardMaskBound, OpGuardArrMinLen, OpGuardArrGenericAllFloat, OpGuardArrUniformShape, OpGuardIntLELen, OpGuardIntRange,
		OpGuardInnerPoll, OpGuardDynamicRange, OpGuardDynamicRangeLen, OpGuardNotAlias,
		OpGuardShape, OpGuardShapeDyn, OpGuardSelfShape, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV, OpGuardSlotTag, OpGuardSlotCalleePro,
		OpGuardUpvalSqrt, OpGuardUpvalAbs, OpGuardRegSqrt, OpGuardRegAbs,
		OpGuardUpvalStrByte, OpGuardUpvalStrSub, OpGuardUpvalPCall, OpGuardTabUpPCall, OpGuardUpvalError,
		OpGuardRegStrByte, OpGuardRegStrSub, OpGuardRegPCall, OpGuardRegError,
		OpGuardCalleePro, OpGuardCalleeClosedInt, OpGuardCalleeUpvalArr,
		OpGuardCalleeUpvalError, OpGuardCalleeTabUpError,
		OpGuardProtoEpoch, OpGuardICCalleeAbs, OpIDivI, OpModI,
		OpLoadSlotFloat, OpLoadSlotInt, OpLoadSlotTable, OpGuardValArr:
		return true
	}
	return false
}

func rewriteArgs(in *Inst, remap map[ValID]ValID) {
	if len(remap) == 0 {
		return
	}
	for k := uint8(0); k < in.NumArgs; k++ {
		if r, ok := remap[in.Args[k]]; ok {
			in.Args[k] = r
		}
	}
}

func applyRemap(reg *LoopRegion, remap map[ValID]ValID) {
	for i := range reg.Preheader {
		rewriteArgs(&reg.Preheader[i], remap)
	}
	for i := range reg.Vars {
		if r, ok := remap[reg.Vars[i].InitVal]; ok {
			reg.Vars[i].InitVal = r
		}
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			rewriteArgs(&blk.Insts[i], remap)
		}
		if blk.Term.Kind == TermCondBr {
			if r, ok := remap[blk.Term.CondVal]; ok {
				blk.Term.CondVal = r
			}
		}
	}
	// Also update Affine map BaseOff references.
	for id, af := range reg.Affine {
		if af.BaseOff != NoVal {
			if r, ok := remap[af.BaseOff]; ok {
				af.BaseOff = r
				reg.Affine[id] = af
			}
		}
	}
}

func runPreciseNestBCEAndDCE(reg *LoopRegion) bool {
	preConsts := make(map[ValID]int64, 8)
	preArrs := make(map[ValID]bool, 8)
	preInts := make(map[ValID]bool, 8)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpConstInt:
			preConsts[in.ID] = in.ImmI
			preInts[in.ID] = true
		case OpUnboxInt:
			preInts[in.ID] = true
		case OpGuardTableArr, OpGuardCalleeUpvalArr, OpGuardValArr:
			preArrs[in.ID] = true
		}
	}

	// 1. Validate only safe array ops can deopt mid-loop, and collect per-block defs & consts.
	nBlks := len(reg.Blocks)
	valDef := make(map[ValID]*Inst, 256)
	blkConsts := make([]map[ValID]int64, nBlks)
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		cm := make(map[ValID]int64, len(preConsts)+4)
		for k, v := range preConsts {
			cm[k] = v
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			valDef[in.ID] = in
			if in.Op == OpConstInt {
				cm[in.ID] = in.ImmI
			}
			if canDeoptMidLoop(in) {
				switch in.Op {
				case OpLoadArrInt, OpStoreArrInt:
					if in.DeoptPC < 0 {
						return false
					}
				default:
					return false
				}
			}
		}
		blkConsts[bi] = cm
	}

	// Build CFG preds/succs.
	preds := make([][]int, nBlks)
	succs := make([][]int, nBlks)
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		switch blk.Term.Kind {
		case TermJump:
			s := blk.Term.Succ[0]
			if s >= 0 && s < nBlks {
				succs[bi] = append(succs[bi], s)
				preds[s] = append(preds[s], bi)
			}
		case TermCondBr:
			for _, s := range blk.Term.Succ {
				if s >= 0 && s < nBlks {
					succs[bi] = append(succs[bi], s)
					preds[s] = append(preds[s], bi)
				}
			}
		}
	}

	lastLiveInst := func(blk *Block) *Inst {
		for i := len(blk.Insts) - 1; i >= 0; i-- {
			if !blk.Insts[i].Dead {
				return &blk.Insts[i]
			}
		}
		return nil
	}

	// 2. Const-index BCE across all blocks (hoisting OpGuardArrMinLen per array).
	maxConstIdx := make(map[ValID]int64, 4)
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		cm := blkConsts[bi]
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.BCE || (in.Op != OpLoadArrInt && in.Op != OpStoreArrInt) {
				continue
			}
			if preArrs[in.Args[0]] {
				if k, ok := cm[in.Args[1]]; ok && k >= 1 && k <= 64 {
					if k > maxConstIdx[in.Args[0]] {
						maxConstIdx[in.Args[0]] = k
					}
					in.BCE = true
				}
			}
		}
	}

	// Helper to check if blk is a pure step trampoline jumping back to headBlk.
	isStepTramp := func(stepBlk int, headBlk int) (int, int, bool) {
		if stepBlk < 0 || stepBlk >= nBlks || reg.Blocks[stepBlk] == nil {
			return -1, -1, false
		}
		sb := reg.Blocks[stepBlk]
		if sb.Term.Kind != TermJump || sb.Term.Succ[0] != headBlk {
			return -1, -1, false
		}
		cntVar, idxVar := -1, -1
		for i := range sb.Insts {
			in := &sb.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpGetVar, OpConstInt:
			case OpAddIImm:
			case OpSetVar:
				src := valDef[in.Args[0]]
				if src == nil || src.Op != OpAddIImm {
					return -1, -1, false
				}
				base := valDef[src.Args[0]]
				if base == nil || base.Op != OpGetVar || base.AuxIdx != in.AuxIdx {
					return -1, -1, false
				}
				if src.ImmI == -1 {
					cntVar = int(in.AuxIdx)
				} else if src.ImmI == 1 {
					idxVar = int(in.AuxIdx)
				} else {
					return -1, -1, false
				}
			default:
				return -1, -1, false
			}
		}
		return cntVar, idxVar, cntVar >= 0 && idxVar >= 0 && cntVar != idxVar
	}

	// Resolve a ValID through unique predecessor's OpSetVar when it is an OpGetVar.
	resolveVarInPred := func(bi int, vid ValID) (ValID, int, bool) {
		d := valDef[vid]
		if d == nil || d.Op != OpGetVar {
			return vid, bi, true
		}
		if len(preds[bi]) != 1 {
			return NoVal, bi, false
		}
		pb := preds[bi][0]
		target := d.AuxIdx
		for i := len(reg.Blocks[pb].Insts) - 1; i >= 0; i-- {
			in := &reg.Blocks[pb].Insts[i]
			if !in.Dead && in.Op == OpSetVar && in.AuxIdx == target {
				return in.Args[0], pb, true
			}
		}
		return NoVal, bi, false
	}

	// 3. Counted step-1 inner For loop BCE (and strict < bound dominance).
	type innerFor struct {
		prepBlk  int
		bodyBlk  int
		afterBlk int
		cmpBlk   int
		stepBlk  int
		cntVar   int
		idxVar   int
		subVal   ValID
		loConst  int64
		hiPre    ValID // NoVal if hi comes from outerFor
		hiVar    int   // >= 0 if hi comes from OpGetVar(hiVar)
		bodySet  map[int]bool
		strictLT map[int]bool
	}
	var fors []*innerFor
	for bi, blk := range reg.Blocks {
		if blk == nil || blk.Term.Kind != TermCondBr {
			continue
		}
		cmp := lastLiveInst(blk)
		if cmp == nil || cmp.Op != OpCmpI || cmp.AuxCond != CmpLE {
			continue
		}
		loV, hiV := cmp.Args[0], cmp.Args[1]
		loRes, loBlk, okLo := resolveVarInPred(bi, loV)
		if !okLo {
			continue
		}
		loConst, ok := blkConsts[loBlk][loRes]
		if !ok || loConst < 1 {
			continue
		}
		hiRes, _, okHi := resolveVarInPred(bi, hiV)
		if !okHi {
			continue
		}
		var hiPre ValID = NoVal
		hiVar := -1
		if preInts[hiRes] {
			hiPre = hiRes
		} else if d := valDef[hiRes]; d != nil && d.Op == OpGetVar {
			hiVar = int(d.AuxIdx)
		} else {
			continue
		}
		var subVal ValID = NoVal
		cntVar, idxVar := -1, -1
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if in.Op == OpSubI && in.Args[0] == hiV && in.Args[1] == loV {
				subVal = in.ID
			} else if in.Op == OpSetVar && in.Args[0] == subVal && subVal != NoVal {
				cntVar = int(in.AuxIdx)
			} else if in.Op == OpSetVar && in.Args[0] == loV {
				idxVar = int(in.AuxIdx)
			}
		}
		if subVal == NoVal || cntVar < 0 || idxVar < 0 || cntVar == idxVar {
			continue
		}
		bodyBlk, afterBlk := blk.Term.Succ[0], blk.Term.Succ[1]
		if bodyBlk < 0 || bodyBlk >= nBlks || afterBlk < 0 || afterBlk >= nBlks {
			continue
		}
		// Collect reachable body blocks until afterBlk / TermExit / TermBackedge.
		bodySet := make(map[int]bool, 8)
		queue := []int{bodyBlk}
		bodySet[bodyBlk] = true
		for q := 0; q < len(queue); q++ {
			cur := queue[q]
			cb := reg.Blocks[cur]
			if cb == nil || cb.Term.Kind == TermExit || cb.Term.Kind == TermBackedge {
				continue
			}
			for _, s := range succs[cur] {
				if s == afterBlk || s == bi || bodySet[s] {
					continue
				}
				bodySet[s] = true
				queue = append(queue, s)
			}
		}
		sameAfter := func(a, b int) bool {
			if a == b {
				return true
			}
			return reg.Blocks[a] != nil && reg.Blocks[b] != nil &&
				reg.Blocks[a].Term.Kind == TermBackedge && reg.Blocks[b].Term.Kind == TermBackedge
		}
		// Find matching cnt != 0 -> [stepBlk, afterBlk] trampoline.
		cmpBlk, stepBlk := -1, -1
		for b := range bodySet {
			cb := reg.Blocks[b]
			if cb == nil || cb.Term.Kind != TermCondBr || !sameAfter(cb.Term.Succ[1], afterBlk) {
				continue
			}
			c2 := lastLiveInst(cb)
			if c2 == nil || c2.Op != OpCmpI || c2.AuxCond != CmpNE {
				continue
			}
			cv := valDef[c2.Args[0]]
			zr, ok := blkConsts[b][c2.Args[1]]
			if cv == nil || cv.Op != OpGetVar || int(cv.AuxIdx) != cntVar || !ok || zr != 0 {
				continue
			}
			sc, si, ok := isStepTramp(cb.Term.Succ[0], bodyBlk)
			if ok && sc == cntVar && si == idxVar {
				cmpBlk = b
				stepBlk = cb.Term.Succ[0]
				break
			}
		}
		if cmpBlk < 0 {
			continue
		}
		// Verify no other block in bodySet overwrites cntVar or idxVar.
		clean := true
		for b := range bodySet {
			if b == stepBlk {
				continue
			}
			for i := range reg.Blocks[b].Insts {
				in := &reg.Blocks[b].Insts[i]
				if !in.Dead && in.Op == OpSetVar && (int(in.AuxIdx) == cntVar || int(in.AuxIdx) == idxVar) {
					clean = false
					break
				}
			}
			if !clean {
				break
			}
		}
		if !clean {
			continue
		}
		// Ignore afterBlk-adjacent exit blocks (like B30/B32 TermBackedge) only reached via afterBlk.
		fors = append(fors, &innerFor{
			prepBlk:  bi,
			bodyBlk:  bodyBlk,
			afterBlk: afterBlk,
			cmpBlk:   cmpBlk,
			stepBlk:  stepBlk,
			cntVar:   cntVar,
			idxVar:   idxVar,
			subVal:   subVal,
			loConst:  loConst,
			hiPre:    hiPre,
			hiVar:    hiVar,
			bodySet:  bodySet,
			strictLT: make(map[int]bool, 4),
		})
	}

	// Resolve strictLT (blocks dominated by `if idx == boundVal then exit`).
	for _, f := range fors {
		if f.hiPre == NoVal {
			continue
		}
		for b := range f.bodySet {
			if b == f.stepBlk {
				continue
			}
			cb := reg.Blocks[b]
			if cb == nil || cb.Term.Kind != TermCondBr {
				continue
			}
			c := lastLiveInst(cb)
			if c == nil || c.Op != OpCmpI || (c.AuxCond != CmpEQ && c.AuxCond != CmpNE) {
				continue
			}
			iv := valDef[c.Args[0]]
			if iv == nil || iv.Op != OpGetVar || int(iv.AuxIdx) != f.idxVar || c.Args[1] != f.hiPre {
				continue
			}
			exitIdx, contIdx := 0, 1
			if c.AuxCond == CmpNE {
				exitIdx, contIdx = 1, 0
			}
			exitB := reg.Blocks[cb.Term.Succ[exitIdx]]
			if exitB == nil || (exitB.Term.Kind != TermExit && exitB.Term.Kind != TermBackedge) {
				continue
			}
			contB := cb.Term.Succ[contIdx]
			if !f.bodySet[contB] {
				continue
			}
			// Exact dominance check: mark all blocks in bodySet reachable from bodyBlk
			// without crossing the edge b -> contB. Any remaining block in bodySet
			// (other than stepBlk) is strictly dominated by b -> contB (so idx < hiPre).
			canBypass := make(map[int]bool, len(f.bodySet))
			q := []int{f.bodyBlk}
			canBypass[f.bodyBlk] = true
			for idx := 0; idx < len(q); idx++ {
				cur := q[idx]
				for _, s := range succs[cur] {
					if cur == b && s == contB {
						continue
					}
					if !f.bodySet[s] || s == f.stepBlk || canBypass[s] {
						continue
					}
					canBypass[s] = true
					q = append(q, s)
				}
			}
			for x := range f.bodySet {
				if x != f.stepBlk && !canBypass[x] {
					f.strictLT[x] = true
				}
			}
		}
	}

	// Link nested innerFor whose hiVar is an outerFor's idxVar.
	type guardKey struct{ arr, hi ValID }
	emittedGuard := make(map[guardKey]bool, 8)
	addGuardLE := func(arr, hi ValID) {
		k := guardKey{arr, hi}
		if emittedGuard[k] {
			return
		}
		emittedGuard[k] = true
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       reg.newVal(),
			Op:       OpGuardIntLELen,
			Type:     TUnknown,
			Args:     [3]ValID{arr, hi, NoVal},
			NumArgs:  2,
			UpvalIdx: -1,
		})
	}
	for _, f := range fors {
		boundVal := f.hiPre
		inOuterStrictLT := false
		if boundVal == NoVal && f.hiVar >= 0 {
			for _, outer := range fors {
				if outer != f && outer.hiPre != NoVal && outer.idxVar == f.hiVar && outer.bodySet[f.prepBlk] {
					boundVal = outer.hiPre
					inOuterStrictLT = outer.strictLT[f.prepBlk]
					break
				}
			}
		}
		if boundVal == NoVal {
			continue
		}
		// Ensure all reads/writes of arr[idx] in f.bodySet (excluding sub-fors overriding idxVar)
		// and arr[idx+1] when strictLT are marked BCE.
		for b := range f.bodySet {
			if b == f.stepBlk {
				continue
			}
			for i := range reg.Blocks[b].Insts {
				in := &reg.Blocks[b].Insts[i]
				if in.Dead || in.BCE || (in.Op != OpLoadArrInt && in.Op != OpStoreArrInt) {
					continue
				}
				if !preArrs[in.Args[0]] {
					continue
				}
				idxD := valDef[in.Args[1]]
				if idxD == nil {
					continue
				}
				if idxD.Op == OpGetVar && int(idxD.AuxIdx) == f.idxVar {
					in.BCE = true
					addGuardLE(in.Args[0], boundVal)
				} else if (f.strictLT[b] || inOuterStrictLT) && idxD.Op == OpAddIImm && idxD.ImmI == 1 {
					if base := valDef[idxD.Args[0]]; base != nil && base.Op == OpGetVar && int(base.AuxIdx) == f.idxVar {
						in.BCE = true
						addGuardLE(in.Args[0], boundVal)
					}
				}
			}
		}
		// Batch poll for pure single-block counted inner For loops (zero deopts, zero early exits).
		bb := reg.Blocks[f.bodyBlk]
		sb := reg.Blocks[f.stepBlk]
		if len(f.bodySet) == 3 && bb.Term.Kind == TermJump && bb.Term.Succ[0] == f.cmpBlk && sb.Term.PollPC > 0 && !sb.Term.PollElided {
			pure := true
			for i := range bb.Insts {
				if !bb.Insts[i].Dead && canDeoptMidLoop(&bb.Insts[i]) {
					pure = false
					break
				}
			}
			if pure {
				// Bound checked: lo >= 1 && hi <= arrLen (via at least one OpGuardIntLELen on boundVal,
				// OR we just check cnt < poll at runtime which is overflow-free for any hi >= lo >= 1).
				prep := reg.Blocks[f.prepBlk]
				prep.Term.BatchPollPC = sb.Term.PollPC
				prep.Term.BatchPollCnt = f.subVal
				prep.Term.BatchPollTwoPtr = false
				sb.Term.PollElided = true
			}
		}
	}

	// 4. Two-pointer descending inner repeat/while loop BCE (e.g. reverse q[i], q[j]).
	for bi, blk := range reg.Blocks {
		if blk == nil || blk.Term.Kind != TermCondBr || len(preds[bi]) != 2 {
			continue
		}
		cmp := lastLiveInst(blk)
		if cmp == nil || cmp.Op != OpCmpI {
			continue
		}
		var hiNewV, loNewV ValID
		if cmp.AuxCond == CmpGT {
			hiNewV, loNewV = cmp.Args[0], cmp.Args[1]
		} else if cmp.AuxCond == CmpLT {
			loNewV, hiNewV = cmp.Args[0], cmp.Args[1]
		} else {
			continue
		}
		trampBlk := blk.Term.Succ[0]
		if trampBlk < 0 || trampBlk >= nBlks || reg.Blocks[trampBlk] == nil {
			continue
		}
		tb := reg.Blocks[trampBlk]
		if tb.Term.Kind != TermJump || tb.Term.Succ[0] != bi || tb.Term.PollPC <= 0 {
			continue
		}
		loNew := valDef[loNewV]
		hiNew := valDef[hiNewV]
		if loNew == nil || loNew.Op != OpAddIImm || loNew.ImmI != 1 || hiNew == nil || hiNew.Op != OpAddIImm || hiNew.ImmI != -1 {
			continue
		}
		loBase := valDef[loNew.Args[0]]
		hiBase := valDef[hiNew.Args[0]]
		if loBase == nil || loBase.Op != OpGetVar || hiBase == nil || hiBase.Op != OpGetVar {
			continue
		}
		loVar, hiVar := int(loBase.AuxIdx), int(hiBase.AuxIdx)
		if loVar == hiVar {
			continue
		}
		// Ensure loVar and hiVar are set only to loNewV / hiNewV in blk.
		varOk := true
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpSetVar {
				if int(in.AuxIdx) == loVar && in.Args[0] != loNewV {
					varOk = false
				}
				if int(in.AuxIdx) == hiVar && in.Args[0] != hiNewV {
					varOk = false
				}
			}
		}
		if !varOk {
			continue
		}
		// Find entry predecessor (the one != trampBlk).
		pre := preds[bi][0]
		if pre == trampBlk {
			pre = preds[bi][1]
		}
		pb := reg.Blocks[pre]
		if pb == nil || pb.Term.Kind != TermJump || pb.Term.Succ[0] != bi || len(preds[pre]) != 1 {
			continue
		}
		var loInit int64 = -1
		var loVal, hiVal ValID = NoVal, NoVal
		qVar := -1
		for i := range pb.Insts {
			in := &pb.Insts[i]
			if in.Dead || in.Op != OpSetVar {
				continue
			}
			if int(in.AuxIdx) == loVar {
				if k, ok := blkConsts[pre][in.Args[0]]; ok && k >= 1 {
					loInit = k
					loVal = in.Args[0]
				}
			} else if int(in.AuxIdx) == hiVar {
				if d := valDef[in.Args[0]]; d != nil && d.Op == OpAddIImm && d.ImmI == -1 {
					if qd := valDef[d.Args[0]]; qd != nil && qd.Op == OpGetVar {
						qVar = int(qd.AuxIdx)
						hiVal = in.Args[0]
					}
				}
			}
		}
		if loInit < 1 || qVar < 0 || loVal == NoVal || hiVal == NoVal {
			continue
		}
		// Verify unique predecessor chkBlk ensures qVar >= loInit + 1.
		chk := preds[pre][0]
		cb := reg.Blocks[chk]
		if cb == nil || cb.Term.Kind != TermCondBr {
			continue
		}
		cc := lastLiveInst(cb)
		if cc == nil || cc.Op != OpCmpI {
			continue
		}
		qd := valDef[cc.Args[0]]
		boundC, ok := blkConsts[chk][cc.Args[1]]
		if qd == nil || qd.Op != OpGetVar || int(qd.AuxIdx) != qVar || !ok {
			continue
		}
		entersOnTrue := cb.Term.Succ[0] == pre && cb.Term.Succ[1] != pre
		entersOnFalse := cb.Term.Succ[1] == pre && cb.Term.Succ[0] != pre
		condOK := (entersOnTrue && ((cc.AuxCond == CmpGE && boundC >= loInit+1) || (cc.AuxCond == CmpGT && boundC >= loInit))) ||
			(entersOnFalse && ((cc.AuxCond == CmpLT && boundC >= loInit+1) || (cc.AuxCond == CmpLE && boundC >= loInit)))
		if !condOK {
			continue
		}
		// Walk single-predecessor chain up from chk to find a non-BCE array access indexed by qVar.
		var checkedArr ValID = NoVal
		cur := chk
		for step := 0; step < 4; step++ {
			curB := reg.Blocks[cur]
			if curB == nil {
				break
			}
			clobbered := false
			for i := len(curB.Insts) - 1; i >= 0; i-- {
				in := &curB.Insts[i]
				if in.Dead {
					continue
				}
				if in.Op == OpSetVar && int(in.AuxIdx) == qVar {
					clobbered = true
					break
				}
				if (in.Op == OpLoadArrInt || in.Op == OpStoreArrInt) && preArrs[in.Args[0]] {
					if idxD := valDef[in.Args[1]]; idxD != nil && idxD.Op == OpGetVar && int(idxD.AuxIdx) == qVar {
						checkedArr = in.Args[0]
						break
					}
				}
			}
			if checkedArr != NoVal || clobbered || len(preds[cur]) != 1 {
				break
			}
			cur = preds[cur][0]
		}
		if checkedArr == NoVal {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.BCE || (in.Op != OpLoadArrInt && in.Op != OpStoreArrInt) {
				continue
			}
			if in.Args[0] != checkedArr {
				continue
			}
			if idxD := valDef[in.Args[1]]; idxD != nil && idxD.Op == OpGetVar && (int(idxD.AuxIdx) == loVar || int(idxD.AuxIdx) == hiVar) {
				in.BCE = true
			}
		}
		// If all ops in blk are now BCE/pure, batch-poll at pre -> blk.
		pure := true
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && canDeoptMidLoop(&blk.Insts[i]) {
				pure = false
				break
			}
		}
		if pure && !tb.Term.PollElided {
			pb.Term.BatchPollPC = tb.Term.PollPC
			pb.Term.BatchPollCnt = hiVal
			pb.Term.BatchPollLo = loVal
			pb.Term.BatchPollTwoPtr = true
			tb.Term.PollElided = true
		}
	}

	// Emit hoisted OpGuardArrMinLen guards.
	for arrID, maxK := range maxConstIdx {
		reg.Preheader = append(reg.Preheader, Inst{
			ID:      reg.newVal(),
			Op:      OpGuardArrMinLen,
			Type:    TUnknown,
			Args:    [3]ValID{arrID, NoVal, NoVal},
			NumArgs: 1,
			ImmI:    maxK,
		})
	}

	// 5. Global backward liveness dead-OpSetVar DCE (exact via reg.LiveInPC).
	if len(reg.Vars) <= 64 && reg.LiveInPC != nil {
		hasSpecial := false
		var exitLiveAll uint64
		for vi, lv := range reg.Vars {
			if lv.Synthetic || lv.IsClosedUV {
				hasSpecial = true
				break
			}
			if lv.LiveOut {
				exitLiveAll |= 1 << uint(vi)
			}
		}
		if !hasSpecial {
			liveIn := make([]uint64, nBlks)
			liveOut := make([]uint64, nBlks)
			for {
				changed := false
				for bi := nBlks - 1; bi >= 0; bi-- {
					blk := reg.Blocks[bi]
					if blk == nil {
						continue
					}
					var out uint64
					switch blk.Term.Kind {
					case TermBackedge:
						if len(liveIn) > 0 {
							out = liveIn[0]
						}
					case TermExit:
						if m, ok := reg.LiveInPC[blk.Term.ExitTargetPC]; ok {
							out = m
						} else {
							out = exitLiveAll
						}
					default:
						for _, s := range succs[bi] {
							out |= liveIn[s]
						}
					}
					liveOut[bi] = out
					live := out
					if blk.Term.PollPC > 0 && !blk.Term.PollElided {
						live |= reg.LiveInPC[blk.Term.PollPC]
					}
					if blk.Term.BatchPollPC > 0 {
						live |= reg.LiveInPC[blk.Term.BatchPollPC]
					}
					for i := len(blk.Insts) - 1; i >= 0; i-- {
						in := &blk.Insts[i]
						if in.Dead {
							continue
						}
						if in.Op == OpSetVar {
							live &^= 1 << uint(in.AuxIdx)
						} else if in.Op == OpGetVar {
							live |= 1 << uint(in.AuxIdx)
						}
						if canDeoptMidLoop(in) {
							live |= reg.LiveInPC[in.DeoptPC]
						}
					}
					if live != liveIn[bi] {
						liveIn[bi] = live
						changed = true
					}
				}
				if !changed {
					break
				}
			}
			killed := false
			for bi, blk := range reg.Blocks {
				if blk == nil {
					continue
				}
				live := liveOut[bi]
				if blk.Term.PollPC > 0 && !blk.Term.PollElided {
					live |= reg.LiveInPC[blk.Term.PollPC]
				}
				if blk.Term.BatchPollPC > 0 {
					live |= reg.LiveInPC[blk.Term.BatchPollPC]
				}
				for i := len(blk.Insts) - 1; i >= 0; i-- {
					in := &blk.Insts[i]
					if in.Dead {
						continue
					}
					if in.Op == OpSetVar {
						bit := uint64(1) << uint(in.AuxIdx)
						if (live & bit) == 0 {
							in.Dead = true
							killed = true
							continue
						}
						live &^= bit
					} else if in.Op == OpGetVar {
						live |= 1 << uint(in.AuxIdx)
					}
					if canDeoptMidLoop(in) {
						live |= reg.LiveInPC[in.DeoptPC]
					}
				}
			}
			if killed {
				runDCE(reg)
			}
			// 6. Attach InnerCopyPlan for pure single-block counted BCE array-copy inner loops
			// `dst[i] = src[i + off]` (off in {0, 1}) whose idx/cnt are dead at afterBlk.
			for _, f := range fors {
				bb := reg.Blocks[f.bodyBlk]
				sb := reg.Blocks[f.stepBlk]
				if len(f.bodySet) != 3 || !sb.Term.PollElided || bb.Term.Kind != TermJump || bb.Term.Succ[0] != f.cmpBlk {
					continue
				}
				if f.afterBlk < 0 || f.afterBlk >= nBlks || (liveIn[f.afterBlk]&((1<<uint(f.idxVar))|(1<<uint(f.cntVar)))) != 0 {
					continue
				}
				if len(preds[f.bodyBlk]) != 2 {
					continue
				}
				var ld, st *Inst
				okCopy := true
				for i := range bb.Insts {
					in := &bb.Insts[i]
					if in.Dead {
						continue
					}
					switch in.Op {
					case OpGetVar, OpAddIImm:
					case OpLoadArrInt:
						if ld != nil || !in.BCE {
							okCopy = false
						}
						ld = in
					case OpStoreArrInt:
						if st != nil || !in.BCE {
							okCopy = false
						}
						st = in
					default:
						okCopy = false
					}
				}
				if !okCopy || ld == nil || st == nil || st.Args[2] != ld.ID {
					continue
				}
				dstIdx := valDef[st.Args[1]]
				if dstIdx == nil || dstIdx.Op != OpGetVar || int(dstIdx.AuxIdx) != f.idxVar {
					continue
				}
				var srcOff int64 = -1
				if srcIdx := valDef[ld.Args[1]]; srcIdx != nil {
					if srcIdx.Op == OpGetVar && int(srcIdx.AuxIdx) == f.idxVar {
						srcOff = 0
					} else if srcIdx.Op == OpAddIImm && srcIdx.ImmI == 1 {
						if b0 := valDef[srcIdx.Args[0]]; b0 != nil && b0.Op == OpGetVar && int(b0.AuxIdx) == f.idxVar {
							srcOff = 1
						}
					}
				}
				if srcOff < 0 {
					continue
				}
				bb.InnerCopy = &InnerCopyPlan{
					SrcArr:   ld.Args[0],
					DstArr:   st.Args[0],
					SrcOff:   srcOff,
					IdxVar:   f.idxVar,
					CntVar:   f.cntVar,
					AfterBlk: f.afterBlk,
				}
			}
		}
	}
	return true
}
