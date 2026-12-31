//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import "github.com/yuchanns/moelua/internal/jit/ir"

func instUsesVal(in *ir.Inst, id ir.ValID) bool {
	if in.Dead {
		return false
	}
	for k := uint8(0); k < in.NumArgs; k++ {
		if in.Args[k] == id {
			return true
		}
	}
	return false
}

// findUnusedFusedCmpConst returns the index of a single-use OpConstInt in blk
// whose sole consumer is the fused OpCmpI at cmpIdx (when its immediate fits [minImm, maxImm]).
// Returns -1 when no constant can be elided.
func findUnusedFusedCmpConst(blk *ir.Block, cmpIdx int, minImm, maxImm int64) int {
	if cmpIdx < 0 || cmpIdx >= len(blk.Insts) {
		return -1
	}
	c := &blk.Insts[cmpIdx]
	if c.Dead || c.Op != ir.OpCmpI || c.NumArgs < 2 {
		return -1
	}
	rID := c.Args[1]
	constIdx := -1
	for i := 0; i < cmpIdx; i++ {
		in := &blk.Insts[i]
		if !in.Dead && in.ID == rID {
			if in.Op != ir.OpConstInt || in.ImmI < minImm || in.ImmI > maxImm {
				return -1
			}
			constIdx = i
			break
		}
	}
	if constIdx < 0 {
		return -1
	}
	for i := range blk.Insts {
		if i == cmpIdx {
			continue
		}
		if instUsesVal(&blk.Insts[i], rID) {
			return -1
		}
	}
	if blk.Term.Kind == ir.TermCondBr && blk.Term.CondVal == rID {
		return -1
	}
	if blk.Term.BatchPollPC > 0 && (blk.Term.BatchPollCnt == rID || blk.Term.BatchPollLo == rID) {
		return -1
	}
	return constIdx
}

// matchInPlaceAddSetVar detects `t = v + imm; v = t` where v lives in a GPR and t is dead
// after the OpSetVar (or consumed solely by the fused OpCmpI at skipCmp with no intervening
// write to v). It also ensures the original OpGetVar result is not used after the OpSetVar.
func matchInPlaceAddSetVar(blk *ir.Block, i, skipCmp int, alloc *ir.AllocResult) (setIdx, varIdx int, imm int64, usedByCmp, ok bool) {
	in := &blk.Insts[i]
	if in.Dead || in.Op != ir.OpAddIImm || in.Type != ir.TInt || in.NumArgs < 1 {
		return 0, 0, 0, false, false
	}
	// Find the immediately following live instruction.
	j := i + 1
	for j < len(blk.Insts) && blk.Insts[j].Dead {
		j++
	}
	if j >= len(blk.Insts) {
		return 0, 0, 0, false, false
	}
	sv := &blk.Insts[j]
	if sv.Op != ir.OpSetVar || sv.Type != ir.TInt || sv.Args[0] != in.ID {
		return 0, 0, 0, false, false
	}
	v := int(sv.AuxIdx)
	if v < 0 || v >= len(alloc.VarLoc) || alloc.VarLoc[v].IsFP || alloc.VarLoc[v].Phys < 0 {
		return 0, 0, 0, false, false
	}
	// Confirm in.Args[0] came from an OpGetVar of the same variable v with no intervening write.
	gID := in.Args[0]
	getIdx := -1
	for k := i - 1; k >= 0; k-- {
		pk := &blk.Insts[k]
		if pk.Dead {
			continue
		}
		if pk.Op == ir.OpSetVar && int(pk.AuxIdx) == v {
			return 0, 0, 0, false, false
		}
		if pk.ID == gID {
			if pk.Op != ir.OpGetVar || int(pk.AuxIdx) != v {
				return 0, 0, 0, false, false
			}
			getIdx = k
			break
		}
	}
	if getIdx < 0 {
		return 0, 0, 0, false, false
	}
	// Check uses of gID and in.ID after j.
	if blk.Term.Kind == ir.TermCondBr && (blk.Term.CondVal == gID || blk.Term.CondVal == in.ID) {
		return 0, 0, 0, false, false
	}
	if blk.Term.BatchPollPC > 0 && (blk.Term.BatchPollCnt == gID || blk.Term.BatchPollCnt == in.ID || blk.Term.BatchPollLo == gID || blk.Term.BatchPollLo == in.ID) {
		return 0, 0, 0, false, false
	}
	for k := j + 1; k < len(blk.Insts); k++ {
		pk := &blk.Insts[k]
		if pk.Dead {
			continue
		}
		if instUsesVal(pk, gID) {
			return 0, 0, 0, false, false
		}
		if instUsesVal(pk, in.ID) {
			if k == skipCmp && pk.Op == ir.OpCmpI {
				// Ensure v is not rewritten between j and skipCmp.
				for m := j + 1; m < k; m++ {
					if !blk.Insts[m].Dead && blk.Insts[m].Op == ir.OpSetVar && int(blk.Insts[m].AuxIdx) == v {
						return 0, 0, 0, false, false
					}
				}
				usedByCmp = true
				continue
			}
			return 0, 0, 0, false, false
		}
	}
	return j, v, in.ImmI, usedByCmp, true
}

// matchSpilledArrIntSwap detects a BCE `a[i], a[j] = a[j], a[i]` sequence where both
// loads spilled to stack slots and the array/index operands all reside in GPRs.
// Allows zero-cost aliased OpGetVar instructions between the two loads.
func matchSpilledArrIntSwap(blk *ir.Block, i int, alloc *ir.AllocResult) (endIdx int, arrID, idxAID, idxBID ir.ValID, ok bool) {
	l0 := &blk.Insts[i]
	if l0.Dead || l0.Op != ir.OpLoadArrInt || !l0.BCE || l0.NumArgs < 2 {
		return 0, 0, 0, 0, false
	}
	if alloc.ValLoc[l0.ID].Phys >= 0 {
		return 0, 0, 0, 0, false
	}
	arr := l0.Args[0]
	idxA := l0.Args[1]
	if alloc.ValLoc[arr].Phys < 0 || alloc.ValLoc[idxA].Phys < 0 {
		return 0, 0, 0, 0, false
	}
	nextLive := func(p int) int {
		p++
		for p < len(blk.Insts) && blk.Insts[p].Dead {
			p++
		}
		return p
	}
	p := nextLive(i)
	for p < len(blk.Insts) {
		in := &blk.Insts[p]
		if in.Op == ir.OpGetVar && !in.Type.IsFPReg() && alloc.ValLoc[in.ID] == alloc.VarLoc[in.AuxIdx] {
			p = nextLive(p)
			continue
		}
		break
	}
	if p >= len(blk.Insts) {
		return 0, 0, 0, 0, false
	}
	l1 := &blk.Insts[p]
	if l1.Op != ir.OpLoadArrInt || !l1.BCE || l1.NumArgs < 2 || l1.Args[0] != arr {
		return 0, 0, 0, 0, false
	}
	if alloc.ValLoc[l1.ID].Phys >= 0 {
		return 0, 0, 0, 0, false
	}
	idxB := l1.Args[1]
	if alloc.ValLoc[idxB].Phys < 0 {
		return 0, 0, 0, 0, false
	}
	s0Idx := nextLive(p)
	if s0Idx >= len(blk.Insts) {
		return 0, 0, 0, 0, false
	}
	s0 := &blk.Insts[s0Idx]
	s1Idx := nextLive(s0Idx)
	if s1Idx >= len(blk.Insts) {
		return 0, 0, 0, 0, false
	}
	s1 := &blk.Insts[s1Idx]
	if s0.Op != ir.OpStoreArrInt || !s0.BCE || s0.NumArgs < 3 || s0.Args[0] != arr {
		return 0, 0, 0, 0, false
	}
	if s1.Op != ir.OpStoreArrInt || !s1.BCE || s1.NumArgs < 3 || s1.Args[0] != arr {
		return 0, 0, 0, 0, false
	}
	// Accept either store order (a[idxA]=l1; a[idxB]=l0) or (a[idxB]=l0; a[idxA]=l1).
	orderOK := (s0.Args[1] == idxA && s0.Args[2] == l1.ID && s1.Args[1] == idxB && s1.Args[2] == l0.ID) ||
		(s0.Args[1] == idxB && s0.Args[2] == l0.ID && s1.Args[1] == idxA && s1.Args[2] == l1.ID)
	if !orderOK {
		return 0, 0, 0, 0, false
	}
	for k := s1Idx + 1; k < len(blk.Insts); k++ {
		if instUsesVal(&blk.Insts[k], l0.ID) || instUsesVal(&blk.Insts[k], l1.ID) {
			return 0, 0, 0, 0, false
		}
	}
	if blk.Term.Kind == ir.TermCondBr && (blk.Term.CondVal == l0.ID || blk.Term.CondVal == l1.ID) {
		return 0, 0, 0, 0, false
	}
	if blk.Term.BatchPollPC > 0 && (blk.Term.BatchPollCnt == l0.ID || blk.Term.BatchPollCnt == l1.ID || blk.Term.BatchPollLo == l0.ID || blk.Term.BatchPollLo == l1.ID) {
		return 0, 0, 0, 0, false
	}
	return s1Idx, arr, idxA, idxB, true
}

// isInvariantPreheaderGuard reports whether a failing preheader guard depends solely on
// loop-invariant state (receiver table/shape/field/callee/upval/epoch), so retrying the
// exact same preheader on iteration 2..N of the same counted loop invocation cannot pass
// unless Tier-2 recompiles or a new FORPREP runs.
func isInvariantPreheaderGuard(op ir.Op) bool {
	switch op {
	case ir.OpUnboxTable, ir.OpGuardTableArr, ir.OpLenTable, ir.OpGuardShape,
		ir.OpLoadSlotFloat, ir.OpLoadSlotNumFloat, ir.OpLoadSlotInt, ir.OpLoadSlotTable,
		ir.OpGuardValArr, ir.OpGuardSlotTag, ir.OpGuardSlotCalleePro,
		ir.OpGuardMetaIndexLeaf, ir.OpLoadProtoField, ir.OpGuardMetaNewIndexInc,
		ir.OpGuardProtoEpoch, ir.OpGuardICCalleeAbs,
		ir.OpGuardCalleePro, ir.OpGuardCalleeClosedInt, ir.OpGuardCalleeUpvalArr,
		ir.OpGuardArrUniformShape, ir.OpGuardArrUniformClosure, ir.OpUnboxStr, ir.OpGuardStrLen,
		ir.OpGuardUpvalInt, ir.OpGuardUpvalFlt, ir.OpGuardUpvalSqrt, ir.OpGuardUpvalAbs,
		ir.OpGuardRegSqrt, ir.OpGuardRegAbs,
		ir.OpGuardRegStrByte, ir.OpGuardUpvalStrByte, ir.OpGuardRegStrSub, ir.OpGuardUpvalStrSub,
		ir.OpGuardRegPCall, ir.OpGuardUpvalPCall, ir.OpGuardTabUpPCall,
		ir.OpGuardRegError, ir.OpGuardUpvalError:
		return true
	}
	return false
}

// mersenneModShift reports whether k == (1<<s)-1 for s in [2, 30], returning s.
// For any x in [0, (1<<(2*s))-2], x % k == r - (r >= k ? k : 0) where r = (x & k) + (x >> s).
func mersenneModShift(k int64) (uint8, bool) {
	if k < 3 || k >= (1<<30) || (k&(k+1)) != 0 {
		return 0, false
	}
	var s uint8
	for v := k + 1; v > 1; v >>= 1 {
		s++
	}
	return s, s >= 2 && s <= 30
}

type selfFieldCheck struct {
	constIdx int32
	slot     uint8
}

// unpackSelfFieldChecks decodes up to 4 (constIdx, expectedSlot) checks packed by packSelfFieldChecks.
func unpackSelfFieldChecks(immI int64, immU uint64) []selfFieldCheck {
	var out []selfFieldCheck
	words := [2]uint64{uint64(immI), immU}
	for _, w := range words {
		for shift := uint(0); shift <= 24; shift += 24 {
			c1 := (w >> shift) & 0xFFFF
			if c1 == 0 {
				continue
			}
			sl := uint8((w >> (shift + 16)) & 0xFF)
			out = append(out, selfFieldCheck{constIdx: int32(c1 - 1), slot: sl})
		}
	}
	return out
}
