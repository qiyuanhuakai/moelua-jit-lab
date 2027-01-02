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

type virtualProxySetMetaMatch struct {
	callIPC      int
	fnReg        int
	objReg       int
	protoIsUpval bool
	protoSrc     int
	isTail       bool
	callC        int
	icSlot       int32
}

// matchVirtualProxySetMeta detects anonymous {__index = proto} metatable literals
// passed directly as argument 2 of setmetatable(obj, {__index = proto}):
//
//	NEWTABLE R_mt, vB=1, vC=0, k=0
//	EXTRAARG 0
//	[GETUPVAL R_mt+1, U_proto | MOVE R_mt+1, R_src]
//	SETFIELD R_mt, K("__index"), R_proto
//	TAILCALL R_mt-2, B=3, C=0  |  CALL R_mt-2, B=3, C=1|2
//
// When matched, the JIT skips allocating the throwaway proxy table and attaches a
// virtual {__index = proto} proxy directly on obj (materialized lazily if observed).
func matchVirtualProxySetMeta(bp *boundProto, jumpTargets []bool, ipc int) (m virtualProxySetMetaMatch, ok bool) {
	if bp == nil || bp.proto == nil || len(bp.icSlots) == 0 {
		return m, false
	}
	code := bp.proto.Code
	w := code[ipc]
	if w.Op() != bytecode.OP_NEWTABLE || w.K() || w.VB() != 1 || w.VC() != 0 {
		return m, false
	}
	mtReg := w.A()
	if mtReg < 2 || ipc+3 >= len(code) {
		return m, false
	}
	if code[ipc+1].Op() != bytecode.OP_EXTRAARG {
		return m, false
	}
	if jumpTargets != nil && jumpTargets[ipc+1] {
		return m, false
	}
	p := ipc + 2
	if jumpTargets != nil && jumpTargets[p] {
		return m, false
	}
	hasLoader := false
	switch code[p].Op() {
	case bytecode.OP_GETUPVAL:
		if code[p].A() == mtReg+1 {
			m.protoIsUpval = true
			m.protoSrc = code[p].B()
			hasLoader = true
			p++
		}
	case bytecode.OP_MOVE:
		if code[p].A() == mtReg+1 {
			m.protoIsUpval = false
			m.protoSrc = code[p].B()
			hasLoader = true
			p++
		}
	}
	if p+1 >= len(code) {
		return m, false
	}
	if jumpTargets != nil && (jumpTargets[p] || jumpTargets[p+1]) {
		return m, false
	}
	ws := code[p]
	if ws.Op() != bytecode.OP_SETFIELD || ws.A() != mtReg || ws.K() {
		return m, false
	}
	kb := ws.B()
	if kb < 0 || kb >= len(bp.proto.Consts) {
		return m, false
	}
	if kc := bp.proto.Consts[kb]; kc.Kind != bytecode.ConstString || kc.Str != "__index" {
		return m, false
	}
	if hasLoader {
		if ws.C() != mtReg+1 {
			return m, false
		}
	} else {
		if ws.C() == mtReg {
			return m, false
		}
		m.protoSrc = ws.C()
	}
	callIPC := p + 1
	if callIPC >= len(bp.icSlots) || bp.icSlots[callIPC] < 0 {
		return m, false
	}
	wc := code[callIPC]
	fnReg := mtReg - 2
	if wc.A() != fnReg || wc.B() != 3 {
		return m, false
	}
	switch wc.Op() {
	case bytecode.OP_TAILCALL:
		if wc.C() != 0 || wc.K() {
			return m, false
		}
		m.isTail = true
	case bytecode.OP_CALL:
		if wc.C() != 1 && wc.C() != 2 {
			return m, false
		}
		m.callC = wc.C()
	default:
		return m, false
	}
	m.callIPC = callIPC
	m.fnReg = fnReg
	m.objReg = mtReg - 1
	m.icSlot = bp.icSlots[callIPC]
	return m, true
}
