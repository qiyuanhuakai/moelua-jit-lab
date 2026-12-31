//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import "github.com/yuchanns/moelua/bytecode"

// buildJumpTargets returns a slice marking every bytecode PC reachable via a
// branch, loop backedge, or skip-next instruction so fused instruction patterns
// never span a control-flow merge point.
func buildJumpTargets(code []bytecode.Instruction) []bool {
	n := len(code)
	tgt := make([]bool, n+1)
	mark := func(pc int) {
		if pc >= 0 && pc <= n {
			tgt[pc] = true
		}
	}
	for pc := 0; pc < n; pc++ {
		w := code[pc]
		switch w.Op() {
		case bytecode.OP_JMP:
			mark(pc + 1 + w.SJ())
		case bytecode.OP_FORPREP, bytecode.OP_TFORPREP:
			mark(pc + 1 + w.Bx())
		case bytecode.OP_FORLOOP, bytecode.OP_TFORLOOP:
			mark(pc + 1 - w.Bx())
		case bytecode.OP_LFALSESKIP,
			bytecode.OP_TEST, bytecode.OP_TESTSET,
			bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE,
			bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
			mark(pc + 2)
		}
	}
	return tgt
}

// matchPreShapedNewTable detects OP_NEWTABLE A, vb, 0, 0 followed by OP_EXTRAARG
// and 1..maxFields consecutive OP_SETFIELD instructions targeting the same fresh
// table register A with no intervening jump targets or nil constants.
// At runtime the emitted code guards the exact icAddSlot chain starting from
// rootShapeRef, checks non-constant tags != tagNil, and falls back to ordinary
// NEWTABLE + SETFIELD on any mismatch (GC sweep, unwarmed IC, nil value, etc.).
func matchPreShapedNewTable(bp *boundProto, jumpTargets []bool, ipc, bufElems int) (nFields int, icSlots [8]int32, ops [8]bytecode.Instruction, ok bool) {
	if bp == nil || bp.proto == nil || len(bp.icSlots) == 0 {
		return
	}
	code := bp.proto.Code
	if ipc+2 >= len(code) || code[ipc+1].Op() != bytecode.OP_EXTRAARG {
		return
	}
	if jumpTargets != nil && jumpTargets[ipc+1] {
		return
	}
	a := code[ipc].A()
	maxFields := 2
	if bufElems > 0 {
		maxFields = 8
		if bufElems < maxFields {
			maxFields = bufElems
		}
	}
	for j := 0; j < maxFields; j++ {
		p := ipc + 2 + j
		if p >= len(code) {
			break
		}
		if jumpTargets != nil && jumpTargets[p] {
			break
		}
		wp := code[p]
		if wp.Op() != bytecode.OP_SETFIELD || wp.A() != a {
			break
		}
		if p >= len(bp.icSlots) || bp.icSlots[p] < 0 {
			break
		}
		if wp.K() {
			kIdx := wp.C()
			if kIdx < 0 || kIdx >= len(bp.consts) || bp.consts[kIdx].IsNil() {
				break
			}
		} else if wp.C() == a {
			// Self-referential field write requires the table ref to already be stored in A.
			break
		}
		icSlots[j] = bp.icSlots[p]
		ops[j] = wp
		nFields++
	}
	return nFields, icSlots, ops, nFields > 0
}
