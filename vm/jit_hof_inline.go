//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

type hofSlicePattern struct {
	isHasSome bool
	startKey  int // const index on slice proto for start field
	endKey    int // const index on slice proto for end field
	arrKey    int // const index on slice proto for array field
	endDelta  int8
}

// matchHOFSliceLoop symbolically verifies whether p is a pure 2-param (self, fn),
// 0-upvalue counted-slice higher-order loop:
//
//	for i = self.f_start, self.f_end [+ endDelta] do fn(self.f_arr[i]) end
//
// or:
//
//	for i = self.f_start, self.f_end [+ endDelta] do if fn(self.f_arr[i]) then return true end end; return false
func matchHOFSliceLoop(p *bytecode.Proto) (hofSlicePattern, bool) {
	var pat hofSlicePattern
	if p == nil || p.IsVararg() || p.NumParams != 2 || len(p.Upvalues) != 0 {
		return pat, false
	}
	code := p.Code
	n := len(code)
	if n < 10 || n > 24 {
		return pat, false
	}

	// Find the single OP_FORPREP / OP_FORLOOP pair.
	prepPC := -1
	loopPC := -1
	for pc, w := range code {
		switch w.Op() {
		case bytecode.OP_FORPREP:
			if prepPC >= 0 {
				return pat, false
			}
			prepPC = pc
		case bytecode.OP_FORLOOP:
			if loopPC >= 0 {
				return pat, false
			}
			loopPC = pc
		}
	}
	if prepPC < 3 || loopPC <= prepPC+3 {
		return pat, false
	}
	forBase := code[prepPC].A()
	if code[loopPC].A() != forBase {
		return pat, false
	}
	if prepPC+1+code[prepPC].Bx() != loopPC {
		return pat, false
	}
	bodyStart := prepPC + 1
	if loopPC+1-code[loopPC].Bx() != bodyStart {
		return pat, false
	}

	// Validate header [0 .. prepPC-1]: must compute R[forBase] = self.startKey,
	// R[forBase+1] = self.endKey + endDelta (endDelta in {0, -1}), R[forBase+2] = 1.
	startKey, endKey := -1, -1
	hasStepOne := false
	endDelta := int8(0)
	for pc := 0; pc < prepPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBin(op) {
			continue
		}
		switch op {
		case bytecode.OP_GETFIELD:
			if w.B() != 0 {
				return pat, false
			}
			if w.A() == forBase && startKey < 0 {
				startKey = w.C()
			} else if w.A() == forBase+1 && endKey < 0 {
				endKey = w.C()
			} else {
				return pat, false
			}
		case bytecode.OP_ADDI:
			if w.A() != forBase+1 || w.B() != forBase+1 || endKey < 0 || endDelta != 0 {
				return pat, false
			}
			sc := w.SC()
			if sc != -1 {
				return pat, false
			}
			endDelta = -1
		case bytecode.OP_SUBK:
			if w.A() != forBase+1 || w.B() != forBase+1 || endKey < 0 || endDelta != 0 {
				return pat, false
			}
			if w.C() >= len(p.Consts) || p.Consts[w.C()].Kind != bytecode.ConstInt || p.Consts[w.C()].Int != 1 {
				return pat, false
			}
			endDelta = -1
		case bytecode.OP_LOADI:
			if w.A() != forBase+2 || w.SBx() != 1 {
				return pat, false
			}
			hasStepOne = true
		default:
			return pat, false
		}
	}
	if startKey < 0 || endKey < 0 || !hasStepOne {
		return pat, false
	}

	// Validate loop body [bodyStart .. loopPC-1]:
	// Lua 5.5 stores the loop control variable `i` in R[forBase+2] (step is in R[forBase+2] before FORPREP,
	// wait: Lua 5.5 FORPREP layout is R[A]=init, R[A+1]=limit, R[A+2]=step/control var!).
	idxReg := forBase + 2
	callPC := -1
	arrKey := -1
	arrReg := -1
	elemReg := -1
	fnMoveReg := -1
	for pc := bodyStart; pc < loopPC; pc++ {
		w := code[pc]
		switch w.Op() {
		case bytecode.OP_MOVE:
			if callPC >= 0 || w.B() != 1 || fnMoveReg >= 0 {
				return pat, false
			}
			fnMoveReg = w.A()
		case bytecode.OP_GETFIELD:
			if callPC >= 0 || w.B() != 0 || arrKey >= 0 {
				return pat, false
			}
			arrKey = w.C()
			arrReg = w.A()
		case bytecode.OP_GETTABLE:
			if callPC >= 0 || arrReg < 0 || w.B() != arrReg || w.C() != idxReg || elemReg >= 0 {
				return pat, false
			}
			elemReg = w.A()
		case bytecode.OP_CALL:
			if callPC >= 0 || fnMoveReg < 0 || elemReg < 0 {
				return pat, false
			}
			if w.A() != fnMoveReg || w.B() != 2 || elemReg != fnMoveReg+1 {
				return pat, false
			}
			callPC = pc
		default:
			if callPC < 0 {
				return pat, false
			}
		}
		if callPC >= 0 {
			break
		}
	}
	if callPC < 0 || arrKey < 0 {
		return pat, false
	}
	callW := code[callPC]

	if callW.C() == 1 {
		// Void callback loop: nothing between CALL and FORLOOP, followed by RETURN0/RETURN B=1.
		if callPC+1 != loopPC {
			return pat, false
		}
		if loopPC+1 >= n {
			return pat, false
		}
		rw := code[loopPC+1]
		if rw.Op() != bytecode.OP_RETURN0 && !(rw.Op() == bytecode.OP_RETURN && rw.B() == 1) {
			return pat, false
		}
		return hofSlicePattern{
			isHasSome: false,
			startKey:  startKey,
			endKey:    endKey,
			arrKey:    arrKey,
			endDelta:  endDelta,
		}, true
	}

	return pat, false
}

// matchHOFSliceLoopFull handles both void `each` and boolean `has_some` loops cleanly.
func matchHOFSliceLoopFull(p *bytecode.Proto) (hofSlicePattern, bool) {
	if pat, ok := matchHOFSliceLoop(p); ok {
		return pat, true
	}
	var pat hofSlicePattern
	if p == nil || p.IsVararg() || p.NumParams != 2 || len(p.Upvalues) != 0 {
		return pat, false
	}
	code := p.Code
	n := len(code)
	if n < 12 || n > 24 {
		return pat, false
	}

	prepPC, loopPC := -1, -1
	for pc, w := range code {
		if w.Op() == bytecode.OP_FORPREP {
			if prepPC >= 0 {
				return pat, false
			}
			prepPC = pc
		} else if w.Op() == bytecode.OP_FORLOOP {
			if loopPC >= 0 {
				return pat, false
			}
			loopPC = pc
		}
	}
	if prepPC < 3 || loopPC <= prepPC+5 {
		return pat, false
	}
	forBase := code[prepPC].A()
	if code[loopPC].A() != forBase || prepPC+1+code[prepPC].Bx() != loopPC {
		return pat, false
	}
	bodyStart := prepPC + 1
	if loopPC+1-code[loopPC].Bx() != bodyStart {
		return pat, false
	}

	startKey, endKey := -1, -1
	hasStepOne := false
	endDelta := int8(0)
	for pc := 0; pc < prepPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBin(op) {
			continue
		}
		switch op {
		case bytecode.OP_GETFIELD:
			if w.B() != 0 {
				return pat, false
			}
			if w.A() == forBase && startKey < 0 {
				startKey = w.C()
			} else if w.A() == forBase+1 && endKey < 0 {
				endKey = w.C()
			} else {
				return pat, false
			}
		case bytecode.OP_ADDI:
			if w.A() != forBase+1 || w.B() != forBase+1 || endKey < 0 || endDelta != 0 || w.SC() != -1 {
				return pat, false
			}
			endDelta = -1
		case bytecode.OP_SUBK:
			if w.A() != forBase+1 || w.B() != forBase+1 || endKey < 0 || endDelta != 0 {
				return pat, false
			}
			if w.C() >= len(p.Consts) || p.Consts[w.C()].Kind != bytecode.ConstInt || p.Consts[w.C()].Int != 1 {
				return pat, false
			}
			endDelta = -1
		case bytecode.OP_LOADI:
			if w.A() != forBase+2 || w.SBx() != 1 {
				return pat, false
			}
			hasStepOne = true
		default:
			return pat, false
		}
	}
	if startKey < 0 || endKey < 0 || !hasStepOne {
		return pat, false
	}

	idxReg := forBase + 2
	callPC, arrKey, arrReg, elemReg, fnMoveReg := -1, -1, -1, -1, -1
	for pc := bodyStart; pc < loopPC; pc++ {
		w := code[pc]
		switch w.Op() {
		case bytecode.OP_MOVE:
			if w.B() != 1 || fnMoveReg >= 0 {
				return pat, false
			}
			fnMoveReg = w.A()
		case bytecode.OP_GETFIELD:
			if w.B() != 0 || arrKey >= 0 {
				return pat, false
			}
			arrKey = w.C()
			arrReg = w.A()
		case bytecode.OP_GETTABLE:
			if arrReg < 0 || w.B() != arrReg || w.C() != idxReg || elemReg >= 0 {
				return pat, false
			}
			elemReg = w.A()
		case bytecode.OP_CALL:
			if fnMoveReg < 0 || elemReg < 0 || w.A() != fnMoveReg || w.B() != 2 || w.C() != 2 || elemReg != fnMoveReg+1 {
				return pat, false
			}
			callPC = pc
		default:
			return pat, false
		}
		if callPC >= 0 {
			break
		}
	}
	if callPC < 0 || arrKey < 0 || callPC+5 != loopPC {
		return pat, false
	}
	// Body tail: TEST fnMoveReg, K=0; JMP -> loopPC; LOADTRUE r; RETURN1 r
	wTest := code[callPC+1]
	wJmp := code[callPC+2]
	wTrue := code[callPC+3]
	wRet1 := code[callPC+4]
	if wTest.Op() != bytecode.OP_TEST || wTest.A() != fnMoveReg || wTest.K() {
		return pat, false
	}
	if wJmp.Op() != bytecode.OP_JMP || callPC+3+wJmp.SJ() != loopPC {
		return pat, false
	}
	if wTrue.Op() != bytecode.OP_LOADTRUE {
		return pat, false
	}
	if !(wRet1.Op() == bytecode.OP_RETURN1 && wRet1.A() == wTrue.A()) &&
		!(wRet1.Op() == bytecode.OP_RETURN && wRet1.B() == 2 && wRet1.A() == wTrue.A()) {
		return pat, false
	}
	// Post-loop tail: LOADFALSE r; RETURN1 r
	if loopPC+2 >= n {
		return pat, false
	}
	wFalse := code[loopPC+1]
	wRet2 := code[loopPC+2]
	if wFalse.Op() != bytecode.OP_LOADFALSE {
		return pat, false
	}
	if !(wRet2.Op() == bytecode.OP_RETURN1 && wRet2.A() == wFalse.A()) &&
		!(wRet2.Op() == bytecode.OP_RETURN && wRet2.B() == 2 && wRet2.A() == wFalse.A()) {
		return pat, false
	}
	return hofSlicePattern{
		isHasSome: true,
		startKey:  startKey,
		endKey:    endKey,
		arrKey:    arrKey,
		endDelta:  endDelta,
	}, true
}

// matchHOFEqPredicate verifies whether cb is a 1-param, 1-upvalue pure equality predicate:
//
//	function(x) return x == uv0 end  (or uv0 == x)
func matchHOFEqPredicate(cb *bytecode.Proto) bool {
	if cb == nil || cb.IsVararg() || cb.NumParams != 1 || len(cb.Upvalues) != 1 {
		return false
	}
	code := cb.Code
	if len(code) < 6 || len(code) > 8 {
		return false
	}
	// Pattern:
	//   0: GETUPVAL r, 0
	//   1: EQ (0, r) or (r, 0), K=1 (or K=0)
	//   2: JMP +1
	//   3: LFALSESKIP dst   (when K=1: if eq -> JMP to LOADTRUE; else LFALSESKIP -> RETURN1)
	//   4: LOADTRUE dst
	//   5: RETURN1 dst
	w0, w1, w2, w3, w4, w5 := code[0], code[1], code[2], code[3], code[4], code[5]
	if w0.Op() != bytecode.OP_GETUPVAL || w0.B() != 0 || w0.A() == 0 {
		return false
	}
	uvReg := w0.A()
	if w1.Op() != bytecode.OP_EQ {
		return false
	}
	if !((w1.A() == 0 && w1.B() == uvReg) || (w1.A() == uvReg && w1.B() == 0)) {
		return false
	}
	if w2.Op() != bytecode.OP_JMP || w2.SJ() != 1 {
		return false
	}
	if w1.K() {
		if w3.Op() != bytecode.OP_LFALSESKIP || w4.Op() != bytecode.OP_LOADTRUE || w3.A() != w4.A() {
			return false
		}
		if !(w5.Op() == bytecode.OP_RETURN1 && w5.A() == w3.A()) &&
			!(w5.Op() == bytecode.OP_RETURN && w5.B() == 2 && w5.A() == w3.A()) {
			return false
		}
		return true
	}
	return false
}

type hofDelRetKind uint8

const (
	hofDelNone hofDelRetKind = iota
	hofDelTail // return self.f_inner:m2(fn)   (OP_TAILCALL)
	hofDelVoid // self.f_inner:m2(fn)          (OP_CALL C=1 + RETURN0 / RETURN B=1)
	hofDelRet1 // local r = self.f_inner:m2(fn); return r (OP_CALL C=2 + RETURN1 / RETURN B=2)
)

// matchHOFDelegator verifies whether p is a 1-hop 2-param (self, fn), 0-upvalue delegator:
//
//	self.f_inner:m2(fn)   or   return self.f_inner:m2(fn)
//
// Returns (innerFieldKeyIdx, selfPC, retKind, ok).
func matchHOFDelegator(p *bytecode.Proto) (int, int, hofDelRetKind, bool) {
	if p == nil || p.IsVararg() || p.NumParams != 2 || len(p.Upvalues) != 0 {
		return -1, -1, hofDelNone, false
	}
	code := p.Code
	if len(code) < 5 || len(code) > 7 {
		return -1, -1, hofDelNone, false
	}
	w0, w1, w2, w3 := code[0], code[1], code[2], code[3]
	if w0.Op() != bytecode.OP_GETFIELD || w0.B() != 0 {
		return -1, -1, hofDelNone, false
	}
	tReg := w0.A()
	if tReg < 2 {
		return -1, -1, hofDelNone, false
	}
	if w1.Op() != bytecode.OP_SELF || w1.A() != tReg || w1.B() != tReg {
		return -1, -1, hofDelNone, false
	}
	if w2.Op() != bytecode.OP_MOVE || w2.A() != tReg+2 || w2.B() != 1 {
		return -1, -1, hofDelNone, false
	}
	if w3.Op() == bytecode.OP_TAILCALL && !w3.K() && w3.A() == tReg && w3.B() == 3 {
		return w0.C(), 1, hofDelTail, true
	}
	if w3.Op() == bytecode.OP_CALL && w3.A() == tReg && w3.B() == 3 && (w3.C() == 1 || w3.C() == 2) {
		w4 := code[4]
		if w3.C() == 1 && (w4.Op() == bytecode.OP_RETURN0 || (w4.Op() == bytecode.OP_RETURN && w4.B() == 1)) {
			return w0.C(), 1, hofDelVoid, true
		}
		if w3.C() == 2 && ((w4.Op() == bytecode.OP_RETURN1 && w4.A() == tReg) || (w4.Op() == bytecode.OP_RETURN && w4.B() == 2 && w4.A() == tReg)) {
			return w0.C(), 1, hofDelRet1, true
		}
	}
	return -1, -1, hofDelNone, false
}

// shapeResolvesProtoMethod verifies that shRef (a table shape) has no own-slot shadowing
// methodKey, has a non-poisoned metatable whose table-only __index chain resolves methodKey
// to a Lua closure with protoIdx == wantProtoIdx, and marks every prototype table in the chain
// so any future mutation increments s.protoEpoch.
func (s *State) shapeResolvesProtoMethod(shRef arena.ObjRef, methodKey *LuaString, wantProtoIdx uint32) bool {
	if shRef == arena.NullRef || methodKey == nil || !methodKey.IsShort() {
		return false
	}
	sh := arena.AsSmall[Shape](s.arena, shRef)
	if sh.metaRef == arena.NullRef || sh.isMetaProxyPoisoned() {
		return false
	}
	if sh.lookup(s, methodKey) >= 0 {
		return false
	}
	var cur Value
	if sh.isMetaProxy() {
		cur = TableValue(arena.AsSmall[Table](s.arena, sh.metaRef))
	} else {
		mt := arena.AsSmall[Table](s.arena, sh.metaRef)
		mt.markProto(s)
		cur = s.getTM(mt, TMIndex)
	}
	for range 16 {
		if !cur.IsTable() {
			return false
		}
		t := s.asTable(cur)
		t.markProto(s)
		if v := t.RawGetStr(s, methodKey); !v.IsNil() {
			if !v.IsClosure() {
				return false
			}
			cl := s.asClosure(v)
			return cl != nil && cl.protoIdx == wantProtoIdx
		}
		if !t.hasMeta() {
			return false
		}
		if t.hasVirtualProxy() {
			cur = TableValue(arena.AsSmall[Table](s.arena, t.metaRef))
		} else {
			nextMT := arena.AsSmall[Table](s.arena, t.metaRef)
			nextMT.markProto(s)
			cur = s.getTM(nextMT, TMIndex)
		}
	}
	return false
}

// collectHOFCall inspects an OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL triple at selfPC
// and returns an *ir.HOFCall if it matches a verified counted-slice HOF pattern.
func (s *State) collectHOFCall(bp *boundProto, selfPC int, isJmpTgt []bool) *ir.HOFCall {
	p := bp.proto
	code := p.Code
	if selfPC+2 >= len(code) {
		return nil
	}
	if isJmpTgt != nil && (isJmpTgt[selfPC+1] || isJmpTgt[selfPC+2]) {
		return nil
	}
	wSelf := code[selfPC]
	wClos := code[selfPC+1]
	wCall := code[selfPC+2]
	if wSelf.Op() != bytecode.OP_SELF || wClos.Op() != bytecode.OP_CLOSURE {
		return nil
	}
	a := wSelf.A()
	if wClos.A() != a+2 {
		return nil
	}
	isTail := wCall.Op() == bytecode.OP_TAILCALL
	closeUpvals := false
	if isTail {
		if wCall.A() != a || wCall.B() != 3 {
			return nil
		}
		closeUpvals = wCall.K()
	} else if wCall.Op() == bytecode.OP_CALL {
		if wCall.A() != a || wCall.B() != 3 || (wCall.C() != 1 && wCall.C() != 2) {
			return nil
		}
	} else {
		return nil
	}
	cbIdx := wClos.Bx()
	if cbIdx < 0 || cbIdx >= len(p.Protos) {
		return nil
	}
	cbProto := p.Protos[cbIdx]

	// Harvest monomorphic method proto + up to 4 polymorphic receiver shapes from selfPC's IC.
	if selfPC >= len(bp.icSlots) || bp.icSlots[selfPC] < 0 || int(bp.icSlots[selfPC]) >= len(bp.ic) {
		return nil
	}
	ic := &bp.ic[bp.icSlots[selfPC]]
	var (
		methodCl   *Closure
		recvShapes [4]arena.ObjRef
		recvNoMeta [4]bool
		recvCount  int
	)
	addRecv := func(kind icKind, sh arena.ObjRef, noMeta bool, epoch uint64, val Value) {
		if kind != icProtoVal || sh == arena.NullRef || !val.IsClosure() {
			return
		}
		if !noMeta && epoch != s.protoEpoch {
			return
		}
		ccl := s.asClosure(val)
		if ccl == nil {
			return
		}
		if methodCl == nil {
			methodCl = ccl
		} else if ccl.protoIdx != methodCl.protoIdx {
			return
		}
		for i := range recvCount {
			if recvShapes[i] == sh {
				return
			}
		}
		if recvCount < len(recvShapes) {
			recvShapes[recvCount] = sh
			recvNoMeta[recvCount] = noMeta
			recvCount++
		}
	}
	addRecv(ic.kind, ic.shapeRef, ic.noMeta, ic.epoch, ic.val)
	if ic.polyRef != arena.NullRef {
		poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
		for pi := range int(ic.polyCount) {
			pe := &poly[pi]
			addRecv(pe.kind, pe.shapeRef, pe.noMeta, pe.epoch, pe.val)
		}
	}
	if methodCl == nil || recvCount == 0 {
		return nil
	}
	outerBP := s.boundProtoOf(methodCl)
	if outerBP == nil || outerBP.proto == nil {
		return nil
	}

	// Resolve either direct slice loop OR 1-hop delegator -> slice loop.
	var (
		hasDelegator   bool
		delRetKind     hofDelRetKind
		outerShapes    [4]ir.HOFOuterShape
		outerCount     uint8
		sliceBP        *boundProto
		sliceShapes    [4]arena.ObjRef
		sliceNoMeta    [4]bool
		sliceCount     int
		sliceMethodKey *LuaString
		innerProto     uint32
		pat            hofSlicePattern
		ok             bool
	)

	if pat, ok = matchHOFSliceLoopFull(outerBP.proto); ok {
		sliceBP = outerBP
		sliceShapes = recvShapes
		sliceNoMeta = recvNoMeta
		sliceCount = recvCount
		if kIdx := wSelf.C(); kIdx >= 0 && kIdx < len(bp.consts) && bp.consts[kIdx].IsString() {
			sliceMethodKey = s.asString(bp.consts[kIdx])
		}
	} else if innerKeyIdx, delSelfPC, dRet, isDel := matchHOFDelegator(outerBP.proto); isDel {
		delRetKind = dRet
		if innerKeyIdx < 0 || innerKeyIdx >= len(outerBP.consts) || !outerBP.consts[innerKeyIdx].IsString() {
			return nil
		}
		innerKeyStr := s.asString(outerBP.consts[innerKeyIdx])
		if innerKeyStr == nil || !innerKeyStr.IsShort() {
			return nil
		}
		if delSelfPC >= len(outerBP.icSlots) || outerBP.icSlots[delSelfPC] < 0 || int(outerBP.icSlots[delSelfPC]) >= len(outerBP.ic) {
			return nil
		}
		if kIdx := outerBP.proto.Code[delSelfPC].C(); kIdx >= 0 && kIdx < len(outerBP.consts) && outerBP.consts[kIdx].IsString() {
			sliceMethodKey = s.asString(outerBP.consts[kIdx])
		}
		dic := &outerBP.ic[outerBP.icSlots[delSelfPC]]
		var innerCl *Closure
		addSlice := func(kind icKind, sh arena.ObjRef, noMeta bool, epoch uint64, val Value) {
			if kind != icProtoVal || sh == arena.NullRef || !val.IsClosure() {
				return
			}
			if !noMeta && epoch != s.protoEpoch {
				return
			}
			icl := s.asClosure(val)
			if icl == nil {
				return
			}
			if innerCl == nil {
				innerCl = icl
			} else if icl.protoIdx != innerCl.protoIdx {
				return
			}
			for i := range sliceCount {
				if sliceShapes[i] == sh {
					return
				}
			}
			if sliceCount < len(sliceShapes) {
				sliceShapes[sliceCount] = sh
				sliceNoMeta[sliceCount] = noMeta
				sliceCount++
			}
		}
		addSlice(dic.kind, dic.shapeRef, dic.noMeta, dic.epoch, dic.val)
		if dic.polyRef != arena.NullRef {
			poly := (*[4]polyEntry)(s.arena.PtrSmall(dic.polyRef))
			for pi := range int(dic.polyCount) {
				pe := &poly[pi]
				addSlice(pe.kind, pe.shapeRef, pe.noMeta, pe.epoch, pe.val)
			}
		}
		if innerCl == nil || sliceCount == 0 {
			return nil
		}
		ibp := s.boundProtoOf(innerCl)
		if ibp == nil || ibp.proto == nil {
			return nil
		}
		pat, ok = matchHOFSliceLoopFull(ibp.proto)
		if !ok {
			return nil
		}
		// Map each outer receiver shape -> InnerSlot for innerKeyStr.
		for i := range recvCount {
			osh := arena.AsSmall[Shape](s.arena, recvShapes[i])
			sl := osh.lookup(s, innerKeyStr)
			if sl < 0 {
				continue
			}
			outerShapes[outerCount] = ir.HOFOuterShape{
				ShapeRef:  uint32(recvShapes[i]),
				InnerSlot: uint16(sl),
				NoMeta:    recvNoMeta[i],
			}
			outerCount++
		}
		if outerCount == 0 {
			return nil
		}
		hasDelegator = true
		sliceBP = ibp
		innerProto = innerCl.protoIdx
	} else {
		return nil
	}

	// Verify callback compatibility and delegator return-arity parity with the matched slice loop kind.
	var hofKind ir.HOFKind
	var targetInStack bool
	var targetIdx uint8
	if pat.isHasSome {
		if hasDelegator && delRetKind == hofDelVoid {
			return nil
		}
		if !matchHOFEqPredicate(cbProto) {
			return nil
		}
		hofKind = ir.HOFHasSomeEq
		uv := cbProto.Upvalues[0]
		targetInStack = uv.InStack != 0
		targetIdx = uv.Idx
	} else {
		if hasDelegator && delRetKind == hofDelRet1 {
			return nil
		}
		// Void `each` loop: pre-closure empty-skip works for ANY callback body!
		hofKind = ir.HOFEachEmpty
	}

	// Resolve startKey, endKey, arrKey string names on sliceBP.
	if pat.startKey >= len(sliceBP.consts) || pat.endKey >= len(sliceBP.consts) || pat.arrKey >= len(sliceBP.consts) {
		return nil
	}
	startStr := s.asString(sliceBP.consts[pat.startKey])
	endStr := s.asString(sliceBP.consts[pat.endKey])
	arrStr := s.asString(sliceBP.consts[pat.arrKey])
	if startStr == nil || !startStr.IsShort() || endStr == nil || !endStr.IsShort() || arrStr == nil || !arrStr.IsShort() {
		return nil
	}

	// Also harvest any extra slice shapes observed on sliceBP's first GETFIELD IC (e.g., empty Vector shape
	// without `storage` vs populated Vector shape with `storage`!), ONLY after proving that OP_SELF on
	// each harvested shape resolves sliceMethodKey to sliceBP (and keeping NoMeta=false so SliceEpoch is guarded).
	if sliceMethodKey != nil && len(sliceBP.icSlots) > 0 && sliceBP.icSlots[0] >= 0 && int(sliceBP.icSlots[0]) < len(sliceBP.ic) {
		sic := &sliceBP.ic[sliceBP.icSlots[0]]
		addExtraSlice := func(kind icKind, sh arena.ObjRef) {
			if kind != icOwnSlot || sh == arena.NullRef || sliceCount >= len(sliceShapes) {
				return
			}
			for i := range sliceCount {
				if sliceShapes[i] == sh {
					return
				}
			}
			if !s.shapeResolvesProtoMethod(sh, sliceMethodKey, sliceBP.protoIdx) {
				return
			}
			sliceShapes[sliceCount] = sh
			sliceNoMeta[sliceCount] = false
			sliceCount++
		}
		addExtraSlice(sic.kind, sic.shapeRef)
		if sic.polyRef != arena.NullRef {
			poly := (*[4]polyEntry)(s.arena.PtrSmall(sic.polyRef))
			for pi := range int(sic.polyCount) {
				pe := &poly[pi]
				addExtraSlice(pe.kind, pe.shapeRef)
			}
		}
	}

	// Map each slice shape -> (StartSlot, EndSlot, ArrSlot, HasArr).
	var resolvedSlices [4]ir.HOFSliceShape
	var resolvedCount uint8
	for i := range sliceCount {
		sh := arena.AsSmall[Shape](s.arena, sliceShapes[i])
		sSlot := sh.lookup(s, startStr)
		eSlot := sh.lookup(s, endStr)
		if sSlot < 0 || eSlot < 0 {
			continue
		}
		aSlot := sh.lookup(s, arrStr)
		resolvedSlices[resolvedCount] = ir.HOFSliceShape{
			ShapeRef:  uint32(sliceShapes[i]),
			StartSlot: uint16(sSlot),
			EndSlot:   uint16(eSlot),
			ArrSlot:   uint16(max(0, aSlot)),
			HasArr:    aSlot >= 0,
			NoMeta:    sliceNoMeta[i],
		}
		resolvedCount++
	}
	if resolvedCount == 0 {
		return nil
	}

	return &ir.HOFCall{
		Kind:                hofKind,
		CallPC:              selfPC + 2,
		IsTail:              isTail,
		CloseUpvals:         closeUpvals,
		CallC:               uint8(wCall.C()),
		EndDelta:            pat.endDelta,
		HasDelegator:        hasDelegator,
		OuterCount:          outerCount,
		OuterShapes:         outerShapes,
		OuterEpoch:          s.protoEpoch,
		SliceCount:          resolvedCount,
		SliceShapes:         resolvedSlices,
		SliceEpoch:          s.protoEpoch,
		TargetInStack:       targetInStack,
		TargetIdx:           targetIdx,
		OuterMethodProtoIdx: methodCl.protoIdx,
		InnerMethodProtoIdx: innerProto,
	}
}
