//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

type leafPlanKind uint8

const (
	leafPlanNone leafPlanKind = iota
	leafPlanBoolAndGetter
	leafPlanArrMultiStore
	leafPlanLinkedWalk
	leafPlanCallCmp3
	leafPlanCallArith2
	leafPlanCallFieldGet
)

type leafExprKind uint8

const (
	leafExprParam leafExprKind = iota // param[P1] + Imm
	leafExprAdd                       // param[P1] + param[P2] + Imm
	leafExprSub                       // param[P1] - param[P2] + Imm
)

type leafIndexExpr struct {
	kind leafExprKind
	p1   uint8 // 1-based param slot (1..numParams-1, excluding self=0)
	p2   uint8
	imm  int32
}

type leafClause struct {
	fieldSlot uint16 // own slot index on self
	arrKind   uint8  // arrBool or arrGeneric
	idxExpr   leafIndexExpr
}

type leafStoreOp struct {
	fieldIdx uint8 // index into plan.fields
	arrKind  uint8 // arrBool, arrInt, arrFloat
	idxExpr  leafIndexExpr
	rhsRead  bool  // true when RHS comes from reads[rhsIdx], false when from param[rhsIdx]
	rhsIdx   uint8 // param slot (1..numParams-1) or index into plan.reads
}

type leafFieldRef struct {
	shapeRef uint32
	slot     uint16
	arrKind  uint8
}

type leafReadOp struct {
	fieldIdx uint8 // index into plan.fields
	arrKind  uint8
	idxExpr  leafIndexExpr
}

// baselineLeafPlan describes a verified, zero-upvalue monomorphic leaf method
// that can be transactionally inlined directly at a baseline OP_CALL site.
type baselineLeafPlan struct {
	kind      leafPlanKind
	shapeRef  uint32
	numParams uint8
	fields    []leafFieldRef // distinct self.f_k table fields guarded in Phase 1
	clauses   []leafClause   // for leafPlanBoolAndGetter
	reads     []leafReadOp   // for leafPlanArrMultiStore
	stores    []leafStoreOp  // for leafPlanArrMultiStore
	intParams uint32         // bitmask of param slots (1..31) that must be tagInt

	// For leafPlanLinkedWalk (`while y do if not x then return true end; x=x.f; y=y.f end; return false`)
	walkNodeShape  uint32
	walkNodeSlot   uint16
	walkNilShape   uint32
	walkOwnNilSafe bool
	walkNoMeta     bool
	walkProtoEpoch uint64
	walkParamX     uint8
	walkParamY     uint8

	// For leafPlanCallArith2 (`return a <op> b`)
	arithOp   bytecode.OpCode
	arithSwap bool

	// For leafPlanCallFieldGet (`return t.f`)
	getFieldSlot   uint16
	getFieldNoMeta bool
	getFieldAbsent bool
	getFieldEpoch  uint64
}

// analyzeBaselineLeafMethod symbolically verifies a 0-upvalue leaf method prototype
// and returns a transactional inline plan (or nil if unsupported).
func analyzeBaselineLeafMethod(sc *ir.SelfCall) *baselineLeafPlan {
	if sc == nil || sc.MethodProto == nil || sc.NumParams < 1 || sc.NumParams > 16 {
		return nil
	}
	p := sc.MethodProto
	if len(p.Upvalues) != 0 || len(p.Code) == 0 || len(p.Code) > 24 {
		return nil
	}
	if plan := matchCallCmp3(sc); plan != nil {
		return plan
	}
	if plan := matchCallArith2(sc); plan != nil {
		return plan
	}
	if sc.ShapeRef == 0 || len(sc.CalleeFieldICs) == 0 {
		return nil
	}
	if plan := matchCallFieldGet(sc); plan != nil {
		return plan
	}
	if sc.NumParams < 2 {
		return nil
	}
	if plan := matchBoolAndGetter(sc); plan != nil {
		return plan
	}
	if plan := matchArrMultiStore(sc); plan != nil {
		return plan
	}
	if plan := matchLinkedWalk(sc); plan != nil {
		return plan
	}
	return nil
}

// matchCallCmp3 matches the exact 2-param 3-way numeric comparator:
//
//	if a == b then return 0
//	elseif a < b then return -1
//	elseif a > b then return 1
//	elseif a == a then return 1
//	else return -1 end
func matchCallCmp3(sc *ir.SelfCall) *baselineLeafPlan {
	if sc.NumParams != 2 {
		return nil
	}
	code := sc.MethodProto.Code
	if len(code) < 22 || len(code) > 24 {
		return nil
	}
	checkBranch := func(pc int, op bytecode.OpCode, a, b int, retVal int) bool {
		if pc+4 >= len(code) {
			return false
		}
		wCmp, wJmp, wLd, wRet := code[pc], code[pc+1], code[pc+2], code[pc+3]
		if wCmp.Op() != op || wCmp.K() || wCmp.A() != a || wCmp.B() != b {
			return false
		}
		if wJmp.Op() != bytecode.OP_JMP || (pc+2+wJmp.SJ()) != pc+5 {
			return false
		}
		if wLd.Op() != bytecode.OP_LOADI || wLd.SBx() != retVal {
			return false
		}
		if wRet.Op() != bytecode.OP_RETURN1 || wRet.A() != wLd.A() {
			return false
		}
		if code[pc+4].Op() != bytecode.OP_JMP {
			return false
		}
		return true
	}
	eqOK := checkBranch(0, bytecode.OP_EQ, 0, 1, 0) || checkBranch(0, bytecode.OP_EQ, 1, 0, 0)
	if !eqOK {
		return nil
	}
	if !checkBranch(5, bytecode.OP_LT, 0, 1, -1) {
		return nil
	}
	if !checkBranch(10, bytecode.OP_LT, 1, 0, 1) {
		return nil
	}
	if !checkBranch(15, bytecode.OP_EQ, 0, 0, 1) {
		return nil
	}
	wLd, wRet := code[20], code[21]
	if wLd.Op() != bytecode.OP_LOADI || wLd.SBx() != -1 {
		return nil
	}
	if wRet.Op() != bytecode.OP_RETURN1 || wRet.A() != wLd.A() {
		return nil
	}
	return &baselineLeafPlan{
		kind:      leafPlanCallCmp3,
		numParams: 2,
	}
}

// matchCallArith2 matches `return a <ADD|SUB|MUL> b` (or reversed for ADD/MUL).
func matchCallArith2(sc *ir.SelfCall) *baselineLeafPlan {
	if sc.NumParams != 2 {
		return nil
	}
	code := sc.MethodProto.Code
	if len(code) < 3 || len(code) > 5 {
		return nil
	}
	w0 := code[0]
	op := w0.Op()
	if op != bytecode.OP_ADD && op != bytecode.OP_SUB && op != bytecode.OP_MUL {
		return nil
	}
	swap := false
	if w0.B() == 0 && w0.C() == 1 {
		swap = false
	} else if w0.B() == 1 && w0.C() == 0 {
		swap = true
	} else {
		return nil
	}
	pc := 1
	for pc < len(code) && isMMBin(code[pc].Op()) {
		pc++
	}
	if pc >= len(code) || code[pc].Op() != bytecode.OP_RETURN1 || code[pc].A() != w0.A() {
		return nil
	}
	return &baselineLeafPlan{
		kind:      leafPlanCallArith2,
		numParams: 2,
		arithOp:   op,
		arithSwap: swap,
	}
}

// matchCallFieldGet matches `return t.f` (`GETFIELD r, 0, k; RETURN1 r`).
func matchCallFieldGet(sc *ir.SelfCall) *baselineLeafPlan {
	if sc.NumParams != 1 {
		return nil
	}
	code := sc.MethodProto.Code
	if len(code) < 2 || len(code) > 3 {
		return nil
	}
	w0, w1 := code[0], code[1]
	if w0.Op() != bytecode.OP_GETFIELD || w0.B() != 0 {
		return nil
	}
	if w1.Op() != bytecode.OP_RETURN1 || w1.A() != w0.A() {
		return nil
	}
	ff, ok := sc.CalleeFieldICs[0]
	if !ok || ff.ShapeRef != sc.ShapeRef {
		return nil
	}
	return &baselineLeafPlan{
		kind:           leafPlanCallFieldGet,
		shapeRef:       sc.ShapeRef,
		numParams:      1,
		getFieldSlot:   ff.Slot,
		getFieldNoMeta: ff.NoMeta,
		getFieldAbsent: ff.OwnNilSafe,
		getFieldEpoch:  ff.ProtoEpoch,
	}
}

func isMMBin(op bytecode.OpCode) bool {
	return op == bytecode.OP_MMBIN || op == bytecode.OP_MMBINI || op == bytecode.OP_MMBINK
}

type symValKind uint8

const (
	symNone symValKind = iota
	symSelf
	symParam
	symExpr
	symFieldTbl
	symArrRead
)

type symVal struct {
	kind     symValKind
	param    uint8
	expr     leafIndexExpr
	fieldIdx uint8
	readIdx  uint8
	arrKind  uint8
}

func addFieldRef(plan *baselineLeafPlan, ff ir.FieldFeedback, ak uint8) uint8 {
	for i, f := range plan.fields {
		if f.slot == ff.Slot && f.shapeRef == ff.ShapeRef {
			return uint8(i)
		}
	}
	plan.fields = append(plan.fields, leafFieldRef{
		shapeRef: ff.ShapeRef,
		slot:     ff.Slot,
		arrKind:  ak,
	})
	return uint8(len(plan.fields) - 1)
}

func markExprParams(plan *baselineLeafPlan, ex leafIndexExpr) {
	plan.intParams |= 1 << ex.p1
	if ex.kind == leafExprAdd || ex.kind == leafExprSub {
		plan.intParams |= 1 << ex.p2
	}
}

func evalIndexExpr(syms []symVal, w bytecode.Instruction) (leafIndexExpr, bool) {
	switch w.Op() {
	case bytecode.OP_ADD:
		b, c := syms[w.B()], syms[w.C()]
		if b.kind == symParam && c.kind == symParam {
			return leafIndexExpr{kind: leafExprAdd, p1: b.param, p2: c.param}, true
		}
		if b.kind == symExpr && b.expr.kind == leafExprParam && c.kind == symParam {
			return leafIndexExpr{kind: leafExprAdd, p1: b.expr.p1, p2: c.param, imm: b.expr.imm}, true
		}
		if c.kind == symExpr && c.expr.kind == leafExprParam && b.kind == symParam {
			return leafIndexExpr{kind: leafExprAdd, p1: b.param, p2: c.expr.p1, imm: c.expr.imm}, true
		}
	case bytecode.OP_SUB:
		b, c := syms[w.B()], syms[w.C()]
		if b.kind == symParam && c.kind == symParam {
			return leafIndexExpr{kind: leafExprSub, p1: b.param, p2: c.param}, true
		}
	case bytecode.OP_ADDI:
		b := syms[w.B()]
		sc := int32(w.SC())
		if b.kind == symParam {
			return leafIndexExpr{kind: leafExprParam, p1: b.param, imm: sc}, true
		}
		if b.kind == symExpr {
			ex := b.expr
			sum := int64(ex.imm) + int64(sc)
			if sum < -0x40000000 || sum > 0x3fffffff {
				return leafIndexExpr{}, false
			}
			ex.imm = int32(sum)
			return ex, true
		}
	}
	return leafIndexExpr{}, false
}

// matchBoolAndGetter matches:
//   return self.f1[e1] and self.f2[e2] and ... (1..4 arrBool clauses)
func matchBoolAndGetter(sc *ir.SelfCall) *baselineLeafPlan {
	code := sc.MethodProto.Code
	plan := &baselineLeafPlan{
		kind:      leafPlanBoolAndGetter,
		shapeRef:  sc.ShapeRef,
		numParams: uint8(sc.NumParams),
	}
	syms := make([]symVal, max(16, int(sc.MethodProto.MaxStackSize)+1))
	syms[0] = symVal{kind: symSelf}
	for i := 1; i < sc.NumParams; i++ {
		syms[i] = symVal{kind: symParam, param: uint8(i)}
	}
	retPC := -1
	retReg := -1
	expectTestReg := -1
	expectJmpTarget := -1

	for pc := 0; pc < len(code); pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBin(op) {
			continue
		}
		if expectJmpTarget >= 0 {
			if op != bytecode.OP_JMP {
				return nil
			}
			tgt := pc + 1 + w.SJ()
			if tgt <= pc || tgt >= len(code) {
				return nil
			}
			if retPC < 0 {
				retPC = tgt
			} else if tgt != retPC {
				return nil
			}
			expectJmpTarget = -1
			expectTestReg = -1
			continue
		}
		if pc == retPC {
			if op != bytecode.OP_RETURN1 || int(w.A()) != retReg {
				return nil
			}
			if len(plan.clauses) == 0 || len(plan.clauses) > 4 {
				return nil
			}
			return plan
		}
		a := w.A()
		if a >= len(syms) {
			return nil
		}
		switch op {
		case bytecode.OP_GETFIELD:
			if syms[w.B()].kind != symSelf {
				return nil
			}
			ff, ok := sc.CalleeFieldICs[pc]
			if !ok || ff.ShapeRef != sc.ShapeRef || ff.ValKind != ir.FieldTable ||
				(ff.ArrKind != uint8(arrBool) && ff.ArrKind != uint8(arrGeneric)) {
				return nil
			}
			fi := addFieldRef(plan, ff, ff.ArrKind)
			syms[a] = symVal{kind: symFieldTbl, fieldIdx: fi, arrKind: ff.ArrKind}
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_ADDI:
			ex, ok := evalIndexExpr(syms, w)
			if !ok {
				return nil
			}
			syms[a] = symVal{kind: symExpr, expr: ex}
		case bytecode.OP_GETTABLE:
			bt := syms[w.B()]
			if bt.kind != symFieldTbl || (bt.arrKind != uint8(arrBool) && bt.arrKind != uint8(arrGeneric)) {
				return nil
			}
			var ex leafIndexExpr
			ck := syms[w.C()]
			if ck.kind == symParam {
				ex = leafIndexExpr{kind: leafExprParam, p1: ck.param}
			} else if ck.kind == symExpr {
				ex = ck.expr
			} else {
				return nil
			}
			markExprParams(plan, ex)
			f := plan.fields[bt.fieldIdx]
			plan.clauses = append(plan.clauses, leafClause{fieldSlot: f.slot, arrKind: bt.arrKind, idxExpr: ex})
			syms[a] = symVal{kind: symArrRead, arrKind: bt.arrKind}
			expectTestReg = a
		case bytecode.OP_TEST:
			if w.A() != expectTestReg || w.K() {
				return nil
			}
			if retReg < 0 {
				retReg = a
			} else if a != retReg {
				return nil
			}
			expectJmpTarget = 1
		case bytecode.OP_RETURN1:
			if len(plan.clauses) == 0 || len(plan.clauses) > 4 {
				return nil
			}
			if retReg >= 0 && a != retReg {
				return nil
			}
			if syms[a].kind != symArrRead {
				return nil
			}
			return plan
		default:
			return nil
		}
	}
	return nil
}

// matchArrMultiStore matches 1..4 array writes on self.f_k[expr] = val (ending in RETURN0),
// where val is either a parameter register or a GETTABLE read from self.f_r[expr].
func matchArrMultiStore(sc *ir.SelfCall) *baselineLeafPlan {
	code := sc.MethodProto.Code
	plan := &baselineLeafPlan{
		kind:      leafPlanArrMultiStore,
		shapeRef:  sc.ShapeRef,
		numParams: uint8(sc.NumParams),
	}
	syms := make([]symVal, max(16, int(sc.MethodProto.MaxStackSize)+1))
	syms[0] = symVal{kind: symSelf}
	for i := 1; i < sc.NumParams; i++ {
		syms[i] = symVal{kind: symParam, param: uint8(i)}
	}
	for pc := 0; pc < len(code); pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBin(op) {
			continue
		}
		a := w.A()
		if op == bytecode.OP_RETURN0 {
			if len(plan.stores) == 0 || len(plan.stores) > 4 || len(plan.reads) > 4 || len(plan.fields) > 4 {
				return nil
			}
			return plan
		}
		if a >= len(syms) {
			return nil
		}
		switch op {
		case bytecode.OP_GETFIELD:
			if syms[w.B()].kind != symSelf {
				return nil
			}
			ff, ok := sc.CalleeFieldICs[pc]
			if !ok || ff.ShapeRef != sc.ShapeRef || ff.ValKind != ir.FieldTable {
				return nil
			}
			ak := ff.ArrKind
			if ak != uint8(arrBool) && ak != uint8(arrInt) && ak != uint8(arrFloat) && ak != uint8(arrGeneric) {
				return nil
			}
			fi := addFieldRef(plan, ff, ak)
			syms[a] = symVal{kind: symFieldTbl, fieldIdx: fi, arrKind: ak}
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_ADDI:
			ex, ok := evalIndexExpr(syms, w)
			if !ok {
				return nil
			}
			syms[a] = symVal{kind: symExpr, expr: ex}
		case bytecode.OP_GETTABLE:
			bt := syms[w.B()]
			if bt.kind != symFieldTbl {
				return nil
			}
			var ex leafIndexExpr
			ck := syms[w.C()]
			if ck.kind == symParam {
				ex = leafIndexExpr{kind: leafExprParam, p1: ck.param}
			} else if ck.kind == symExpr {
				ex = ck.expr
			} else {
				return nil
			}
			markExprParams(plan, ex)
			ri := uint8(len(plan.reads))
			plan.reads = append(plan.reads, leafReadOp{fieldIdx: bt.fieldIdx, arrKind: bt.arrKind, idxExpr: ex})
			syms[a] = symVal{kind: symArrRead, readIdx: ri, arrKind: bt.arrKind}
		case bytecode.OP_SETTABLE:
			if w.K() {
				return nil
			}
			at := syms[a]
			if at.kind != symFieldTbl {
				return nil
			}
			var ex leafIndexExpr
			bk := syms[w.B()]
			if bk.kind == symParam {
				ex = leafIndexExpr{kind: leafExprParam, p1: bk.param}
			} else if bk.kind == symExpr {
				ex = bk.expr
			} else {
				return nil
			}
			markExprParams(plan, ex)
			ck := syms[w.C()]
			switch ck.kind {
			case symParam:
				plan.stores = append(plan.stores, leafStoreOp{
					fieldIdx: at.fieldIdx,
					arrKind:  at.arrKind,
					idxExpr:  ex,
					rhsRead:  false,
					rhsIdx:   ck.param,
				})
			case symArrRead:
				if ck.arrKind != at.arrKind {
					return nil
				}
				plan.stores = append(plan.stores, leafStoreOp{
					fieldIdx: at.fieldIdx,
					arrKind:  at.arrKind,
					idxExpr:  ex,
					rhsRead:  true,
					rhsIdx:   ck.readIdx,
				})
			default:
				return nil
			}
		default:
			return nil
		}
	}
	return nil
}

// matchLinkedWalk matches a pure 2-pointer linked-list walk:
//
//	local a, b = pX, pY
//	while b do
//	    if not a then return true end
//	    a = a.<field>
//	    b = b.<field>
//	end
//	return false
//
// Both optional initial MOVEs and direct parameter use are accepted.
func matchLinkedWalk(sc *ir.SelfCall) *baselineLeafPlan {
	if sc.NumParams != 3 {
		return nil
	}
	p := sc.MethodProto
	code := p.Code
	// Expect optional 0..2 leading MOVEs aliasing params 1/2 into local regs.
	pc := 0
	regOfX, regOfY := -1, -1
	var moveDst [2]int
	var moveSrc [2]int
	nMoves := 0
	for pc < len(code) && code[pc].Op() == bytecode.OP_MOVE && nMoves < 2 {
		w := code[pc]
		if w.B() != 1 && w.B() != 2 {
			return nil
		}
		if w.A() < 3 {
			return nil
		}
		moveDst[nMoves] = w.A()
		moveSrc[nMoves] = w.B()
		nMoves++
		pc++
	}
	// Need at least 11 instructions remaining:
	//   pc+0: TEST ry, false
	//   pc+1: JMP -> falseRet (pc+9)
	//   pc+2: TEST rx, true
	//   pc+3: JMP -> step (pc+6)
	//   pc+4: LOADTRUE rt
	//   pc+5: RETURN1 rt
	//   pc+6: GETFIELD rx, rx, k
	//   pc+7: GETFIELD ry, ry, k
	//   pc+8: JMP -> pc+0
	//   pc+9: LOADFALSE rf
	//   pc+10: RETURN1 rf
	if pc+11 > len(code) {
		return nil
	}
	w0, w1, w2, w3 := code[pc], code[pc+1], code[pc+2], code[pc+3]
	w4, w5, w6, w7, w8 := code[pc+4], code[pc+5], code[pc+6], code[pc+7], code[pc+8]
	w9, w10 := code[pc+9], code[pc+10]

	if w0.Op() != bytecode.OP_TEST || w0.K() {
		return nil
	}
	if w1.Op() != bytecode.OP_JMP || (pc+2+w1.SJ()) != pc+9 {
		return nil
	}
	if w2.Op() != bytecode.OP_TEST || !w2.K() {
		return nil
	}
	if w3.Op() != bytecode.OP_JMP || (pc+4+w3.SJ()) != pc+6 {
		return nil
	}
	if w4.Op() != bytecode.OP_LOADTRUE || w5.Op() != bytecode.OP_RETURN1 || w5.A() != w4.A() {
		return nil
	}
	if w6.Op() != bytecode.OP_GETFIELD || w7.Op() != bytecode.OP_GETFIELD {
		return nil
	}
	if w8.Op() != bytecode.OP_JMP || (pc+9+w8.SJ()) != pc {
		return nil
	}
	if w9.Op() != bytecode.OP_LOADFALSE || w10.Op() != bytecode.OP_RETURN1 || w10.A() != w9.A() {
		return nil
	}

	regOfY = w0.A()
	regOfX = w2.A()
	if regOfX == regOfY {
		return nil
	}
	// Accept either order of advancing x and y.
	kIdx := w6.C()
	if w7.C() != kIdx {
		return nil
	}
	pairOK := (w6.A() == regOfX && w6.B() == regOfX && w7.A() == regOfY && w7.B() == regOfY) ||
		(w6.A() == regOfY && w6.B() == regOfY && w7.A() == regOfX && w7.B() == regOfX)
	if !pairOK {
		return nil
	}
	// Verify regOfX and regOfY map to distinct params in {1, 2}.
	resolveParam := func(reg int) uint8 {
		if nMoves == 0 && (reg == 1 || reg == 2) {
			return uint8(reg)
		}
		for i := 0; i < nMoves; i++ {
			if moveDst[i] == reg {
				return uint8(moveSrc[i])
			}
		}
		return 0
	}
	px := resolveParam(regOfX)
	py := resolveParam(regOfY)
	if px == 0 || py == 0 || px == py {
		return nil
	}

	ff1, ok1 := sc.CalleeFieldICs[pc+6]
	ff2, ok2 := sc.CalleeFieldICs[pc+7]
	if !ok1 || !ok2 {
		return nil
	}
	if ff1.ShapeRef == 0 || ff1.ShapeRef != ff2.ShapeRef || ff1.Slot != ff2.Slot || ff1.NilShapeRef != ff2.NilShapeRef {
		return nil
	}
	ownSafe := ff1.OwnNilSafe && ff2.OwnNilSafe
	if !ownSafe && ff1.NilShapeRef == 0 {
		return nil
	}
	return &baselineLeafPlan{
		kind:           leafPlanLinkedWalk,
		shapeRef:       sc.ShapeRef,
		numParams:      uint8(sc.NumParams),
		walkNodeShape:  ff1.ShapeRef,
		walkNodeSlot:   ff1.Slot,
		walkNilShape:   ff1.NilShapeRef,
		walkOwnNilSafe: ownSafe,
		walkNoMeta:     ff1.NoMeta && ff2.NoMeta,
		walkProtoEpoch: ff1.ProtoEpoch,
		walkParamX:     px,
		walkParamY:     py,
	}
}
