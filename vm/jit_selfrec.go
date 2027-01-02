//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

type selfRecCombine uint8

const (
	selfRecAdd selfRecCombine = iota
	selfRecSub
	selfRecMul
)

type selfRecBaseCmp uint8

const (
	selfRecLT selfRecBaseCmp = iota
	selfRecLE
	selfRecGT
	selfRecGE
)

// pureBinRecPlan describes a verified 1-param, non-vararg, <=1-upvalue (self-closure only)
// pure-integer binary recurrence:
//
//	if n <cmp> baseImm then return (baseConst | n) end
//	return self(n + d1) <combine> self(n + d2) + addConst
//
// where d1, d2 strictly approach baseImm (negative for LT/LE, positive for GT/GE),
// combine is wrapping int64 ADD/SUB/MUL, and addConst is an optional int8 offset
// (exact PUC Lua 5.5.1 parity).
type pureBinRecPlan struct {
	baseCmp      selfRecBaseCmp
	baseImm      int64
	baseIsConst  bool
	baseConstVal int64
	d1           int64
	d2           int64
	combine      selfRecCombine
	addConst     int64
	selfUpIdx    int // -1 if no upvalue (unused), >=0 for OP_GETUPVAL self-closure guard
	call1PC      int
	call2PC      int
	call1Reg     int // register holding result of call1 (saved across call2)
	call2Reg     int // register holding result of call2
}

func (p *pureBinRecPlan) evalBase(n int64) int64 {
	if p.baseIsConst {
		return p.baseConstVal
	}
	return n
}

func (p *pureBinRecPlan) isBase(n int64) bool {
	switch p.baseCmp {
	case selfRecLT:
		return n < p.baseImm
	case selfRecLE:
		return n <= p.baseImm
	case selfRecGT:
		return n > p.baseImm
	case selfRecGE:
		return n >= p.baseImm
	}
	return false
}

func (p *pureBinRecPlan) combineVal(a, b int64) int64 {
	var r int64
	switch p.combine {
	case selfRecAdd:
		r = a + b
	case selfRecSub:
		r = a - b
	case selfRecMul:
		r = a * b
	default:
		r = a + b
	}
	return r + p.addConst
}

// analyzePureBinRec matches pure 1-parameter binary integer self-recursive functions.
// Returns nil on any unsupported opcode, extra upvalue, vararg, or unsafe shape.
func analyzePureBinRec(bp *boundProto) *pureBinRecPlan {
	if bp == nil || bp.proto == nil || bp.isVararg || bp.numParams != 1 {
		return nil
	}
	p := bp.proto
	if len(p.Upvalues) > 1 || len(p.Code) < 12 || len(p.Code) > 24 || int(bp.maxStack) < 3 {
		return nil
	}
	code := p.Code
	// Skip MMBIN* helper when walking sequential instructions.
	nextReal := func(pc int) int {
		for pc < len(code) && isMMBin(code[pc].Op()) {
			pc++
		}
		return pc
	}

	// 1. Entry comparison on R[0] against signed immediate:
	//    OP_LTI / OP_LEI / OP_GTI / OP_GEI A=0, sB=baseImm, K=false
	//    OP_JMP sJ=1
	//    OP_RETURN1 A=0  (or OP_LOADI A=r, sBx=c; OP_RETURN1 A=r)
	pc := nextReal(0)
	if pc >= len(code) {
		return nil
	}
	w0 := code[pc]
	if w0.A() != 0 {
		return nil
	}
	var cmp selfRecBaseCmp
	switch w0.Op() {
	case bytecode.OP_LTI:
		cmp = selfRecLT
	case bytecode.OP_LEI:
		cmp = selfRecLE
	case bytecode.OP_GTI:
		cmp = selfRecGT
	case bytecode.OP_GEI:
		cmp = selfRecGE
	default:
		return nil
	}
	baseImm := int64(w0.SB())
	// In Lua 5.5, OP_LTI skips the next instruction when (R[A] < sB) == k.
	// Expect K=false so when condition is TRUE we jump past JMP(1) to the base return.
	if w0.K() {
		return nil
	}
	pcJmp := nextReal(pc + 1)
	if pcJmp >= len(code) || code[pcJmp].Op() != bytecode.OP_JMP {
		return nil
	}
	recPC := pcJmp + 1 + code[pcJmp].SJ()
	pcBase := nextReal(pcJmp + 1)
	if pcBase >= recPC || recPC >= len(code) {
		return nil
	}

	baseIsConst := false
	var baseConstVal int64
	if code[pcBase].Op() == bytecode.OP_RETURN1 && code[pcBase].A() == 0 {
		if nextReal(pcBase+1) != recPC {
			return nil
		}
	} else if code[pcBase].Op() == bytecode.OP_LOADI {
		retReg := code[pcBase].A()
		baseIsConst = true
		baseConstVal = int64(code[pcBase].SBx())
		pcRet := nextReal(pcBase + 1)
		if pcRet >= len(code) || code[pcRet].Op() != bytecode.OP_RETURN1 || code[pcRet].A() != retReg {
			return nil
		}
		if nextReal(pcRet+1) != recPC {
			return nil
		}
	} else {
		return nil
	}

	// 2. Recursive branch:
	//    GETUPVAL fn1, u
	//    ADDI     arg1, 0, d1
	//    CALL     fn1, 2, 2
	//    GETUPVAL fn2, u
	//    ADDI     arg2, 0, d2
	//    CALL     fn2, 2, 2
	//    ADD/SUB/MUL res, fn1, fn2
	//    RETURN1  res
	pc = nextReal(recPC)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_GETUPVAL {
		return nil
	}
	fn1 := code[pc].A()
	upIdx := code[pc].B()
	if fn1 == 0 || upIdx >= len(p.Upvalues) {
		return nil
	}

	pc = nextReal(pc + 1)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_ADDI || code[pc].B() != 0 || code[pc].A() != fn1+1 {
		return nil
	}
	d1 := int64(code[pc].SC())

	pc = nextReal(pc + 1)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_CALL || code[pc].A() != fn1 || code[pc].B() != 2 || code[pc].C() != 2 {
		return nil
	}
	call1PC := pc

	pc = nextReal(pc + 1)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_GETUPVAL || code[pc].B() != upIdx {
		return nil
	}
	fn2 := code[pc].A()
	if fn2 == 0 || fn2 == fn1 {
		return nil
	}

	pc = nextReal(pc + 1)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_ADDI || code[pc].B() != 0 || code[pc].A() != fn2+1 {
		return nil
	}
	d2 := int64(code[pc].SC())

	pc = nextReal(pc + 1)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_CALL || code[pc].A() != fn2 || code[pc].B() != 2 || code[pc].C() != 2 {
		return nil
	}
	call2PC := pc

	pc = nextReal(pc + 1)
	if pc >= len(code) {
		return nil
	}
	wComb := code[pc]
	if wComb.B() != fn1 || wComb.C() != fn2 {
		return nil
	}
	var comb selfRecCombine
	switch wComb.Op() {
	case bytecode.OP_ADD:
		comb = selfRecAdd
	case bytecode.OP_SUB:
		comb = selfRecSub
	case bytecode.OP_MUL:
		comb = selfRecMul
	default:
		return nil
	}
	resReg := wComb.A()
	var addConst int64

	pc = nextReal(pc + 1)
	if pc < len(code) && code[pc].Op() == bytecode.OP_ADDI && code[pc].B() == resReg {
		addConst = int64(code[pc].SC())
		resReg = code[pc].A()
		pc = nextReal(pc + 1)
	}
	if pc >= len(code) || code[pc].Op() != bytecode.OP_RETURN1 || code[pc].A() != resReg {
		return nil
	}

	// Ensure steps strictly approach baseImm (prevents wraparound surprise on extreme ints).
	if cmp == selfRecLT || cmp == selfRecLE {
		if d1 >= 0 || d2 >= 0 || d1 < -128 || d2 < -128 {
			return nil
		}
	} else {
		if d1 <= 0 || d2 <= 0 || d1 > 128 || d2 > 128 {
			return nil
		}
	}
	// Ensure baseImm +/- d doesn't overflow int64 (always true for int8 sB/sC).
	return &pureBinRecPlan{
		baseCmp:      cmp,
		baseImm:      baseImm,
		baseIsConst:  baseIsConst,
		baseConstVal: baseConstVal,
		d1:           d1,
		d2:           d2,
		combine:      comb,
		addConst:     addConst,
		selfUpIdx:    upIdx,
		call1PC:      call1PC,
		call2PC:      call2PC,
		call1Reg:     fn1,
		call2Reg:     fn2,
	}
}

type selfRec2Cmp uint8

const (
	selfRec2EQ selfRec2Cmp = iota
	selfRec2LT
	selfRec2LE
	selfRec2GT
	selfRec2GE
)

type selfRec2BaseRet uint8

const (
	selfRec2BaseConst selfRec2BaseRet = iota
	selfRec2BaseArg0
	selfRec2BaseArg1
)

type selfRec2Clause struct {
	cmp    selfRec2Cmp
	isReg  bool
	lhsReg uint8 // 0 or 1
	rhsReg uint8 // 0 or 1 (only when isReg)
	imm    int64 // signed immediate (only when !isReg)
}

// pureBinRec2Plan describes a verified 2-param, non-vararg, <=1-upvalue (self-closure only)
// pure-integer binary self-recursive function:
//
//	if c1 [or c2 [or c3]] then return (baseConst | a | b) end
//	return self(a + da1, b + db1) <combine> self(a + da2, b + db2) + addConst
//
// All arithmetic wraps modulo 2^64 (exact PUC Lua 5.5.1 int64 semantics); poll checks
// and stack/frame overflow materialize exact Lua CallFrames and fall back to baseline/Go.
type pureBinRec2Plan struct {
	clauses      [3]selfRec2Clause
	numClauses   int
	baseRet      selfRec2BaseRet
	baseConstVal int64
	da1, db1     int64
	da2, db2     int64
	combine      selfRecCombine
	addConst     int64
	selfUpIdx    int
	call1PC      int
	call2PC      int
	call1Reg     int
	call2Reg     int
}

func (p *pureBinRec2Plan) combineVal(x, y int64) int64 {
	var r int64
	switch p.combine {
	case selfRecAdd:
		r = x + y
	case selfRecSub:
		r = x - y
	case selfRecMul:
		r = x * y
	default:
		r = x + y
	}
	return r + p.addConst
}

func parseSelfRec2Clause(w bytecode.Instruction) (selfRec2Clause, bool) {
	switch w.Op() {
	case bytecode.OP_EQI:
		if w.A() > 1 {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2EQ, lhsReg: uint8(w.A()), imm: int64(w.SB())}, true
	case bytecode.OP_LTI:
		if w.A() > 1 {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2LT, lhsReg: uint8(w.A()), imm: int64(w.SB())}, true
	case bytecode.OP_LEI:
		if w.A() > 1 {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2LE, lhsReg: uint8(w.A()), imm: int64(w.SB())}, true
	case bytecode.OP_GTI:
		if w.A() > 1 {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2GT, lhsReg: uint8(w.A()), imm: int64(w.SB())}, true
	case bytecode.OP_GEI:
		if w.A() > 1 {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2GE, lhsReg: uint8(w.A()), imm: int64(w.SB())}, true
	case bytecode.OP_EQ:
		if w.A() > 1 || w.B() > 1 || w.A() == w.B() {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2EQ, isReg: true, lhsReg: uint8(w.A()), rhsReg: uint8(w.B())}, true
	case bytecode.OP_LT:
		if w.A() > 1 || w.B() > 1 || w.A() == w.B() {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2LT, isReg: true, lhsReg: uint8(w.A()), rhsReg: uint8(w.B())}, true
	case bytecode.OP_LE:
		if w.A() > 1 || w.B() > 1 || w.A() == w.B() {
			return selfRec2Clause{}, false
		}
		return selfRec2Clause{cmp: selfRec2LE, isReg: true, lhsReg: uint8(w.A()), rhsReg: uint8(w.B())}, true
	default:
		return selfRec2Clause{}, false
	}
}

// analyzePureBinRec2 matches pure 2-parameter binary integer self-recursive functions.
// Returns nil on any unsupported opcode, extra upvalue, vararg, or unsafe shape.
func analyzePureBinRec2(bp *boundProto) *pureBinRec2Plan {
	if bp == nil || bp.proto == nil || bp.isVararg || bp.numParams != 2 {
		return nil
	}
	p := bp.proto
	if len(p.Upvalues) > 1 || len(p.Code) < 14 || len(p.Code) > 36 || int(bp.maxStack) < 6 || int(bp.maxStack) > 250 {
		return nil
	}
	code := p.Code
	nextReal := func(pc int) int {
		for pc < len(code) && isMMBin(code[pc].Op()) {
			pc++
		}
		return pc
	}

	// 1. Base condition: 1..3 disjunction clauses on R[0], R[1]:
	//    clause_0 (K=true) -> JMP basePC
	//    ...
	//    clause_last (K=false) -> JMP recPC
	//    basePC: (LOADI r, c; RETURN1 r) | RETURN1 0 | RETURN1 1
	//    recPC: ...
	var clauses [3]selfRec2Clause
	numClauses := 0
	var trueJmpTargets [3]int
	numTrueJmps := 0
	pc := nextReal(0)
	recPC := -1
	for numClauses < 3 {
		if pc >= len(code) {
			return nil
		}
		w := code[pc]
		cl, ok := parseSelfRec2Clause(w)
		if !ok {
			return nil
		}
		pcJmp := nextReal(pc + 1)
		if pcJmp >= len(code) || code[pcJmp].Op() != bytecode.OP_JMP {
			return nil
		}
		target := pcJmp + 1 + code[pcJmp].SJ()
		clauses[numClauses] = cl
		numClauses++
		if w.K() {
			// True branch jumps to basePC; fallthrough evaluates next OR clause.
			trueJmpTargets[numTrueJmps] = target
			numTrueJmps++
			pc = nextReal(pcJmp + 1)
		} else {
			// False branch jumps to recPC; fallthrough is basePC.
			recPC = target
			pc = nextReal(pcJmp + 1)
			break
		}
	}
	if recPC < 0 || pc >= recPC || recPC >= len(code) {
		return nil
	}
	basePC := pc
	for i := 0; i < numTrueJmps; i++ {
		if trueJmpTargets[i] != basePC {
			return nil
		}
	}

	var baseRet selfRec2BaseRet
	var baseConstVal int64
	if code[basePC].Op() == bytecode.OP_RETURN1 && (code[basePC].A() == 0 || code[basePC].A() == 1) {
		if code[basePC].A() == 0 {
			baseRet = selfRec2BaseArg0
		} else {
			baseRet = selfRec2BaseArg1
		}
		if nextReal(basePC+1) != recPC {
			return nil
		}
	} else if code[basePC].Op() == bytecode.OP_LOADI {
		retReg := code[basePC].A()
		baseRet = selfRec2BaseConst
		baseConstVal = int64(code[basePC].SBx())
		pcRet := nextReal(basePC + 1)
		if pcRet >= len(code) || code[pcRet].Op() != bytecode.OP_RETURN1 || code[pcRet].A() != retReg {
			return nil
		}
		if nextReal(pcRet+1) != recPC {
			return nil
		}
	} else {
		return nil
	}

	// Helper to match R[dst] = R[src] + delta via ADDI or MOVE (delta=0).
	matchArgDelta := func(pc int, dst, src int) (int64, int, bool) {
		if pc >= len(code) {
			return 0, 0, false
		}
		w := code[pc]
		switch w.Op() {
		case bytecode.OP_ADDI:
			if w.A() == dst && w.B() == src {
				return int64(w.SC()), nextReal(pc + 1), true
			}
		case bytecode.OP_MOVE:
			if w.A() == dst && w.B() == src {
				return 0, nextReal(pc + 1), true
			}
		}
		return 0, 0, false
	}

	// 2. Recursive branch:
	//    GETUPVAL fn1, u
	//    arg1_0 = R[0] + da1
	//    arg1_1 = R[1] + db1
	//    CALL     fn1, 3, 2
	//    GETUPVAL fn2, u
	//    arg2_0 = R[0] + da2
	//    arg2_1 = R[1] + db2
	//    CALL     fn2, 3, 2
	//    ADD/SUB/MUL res, fn1, fn2
	//    [ADDI res, res, addConst]
	//    RETURN1  res
	pc = nextReal(recPC)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_GETUPVAL {
		return nil
	}
	fn1 := code[pc].A()
	upIdx := code[pc].B()
	if fn1 < 2 || fn1 > 28 || fn1+2 >= int(bp.maxStack) || upIdx >= len(p.Upvalues) {
		return nil
	}
	da1, pc, ok := matchArgDelta(nextReal(pc+1), fn1+1, 0)
	if !ok {
		return nil
	}
	db1, pc, ok := matchArgDelta(pc, fn1+2, 1)
	if !ok {
		return nil
	}
	if pc >= len(code) || code[pc].Op() != bytecode.OP_CALL || code[pc].A() != fn1 || code[pc].B() != 3 || code[pc].C() != 2 {
		return nil
	}
	call1PC := pc

	pc = nextReal(pc + 1)
	if pc >= len(code) || code[pc].Op() != bytecode.OP_GETUPVAL || code[pc].B() != upIdx {
		return nil
	}
	fn2 := code[pc].A()
	if fn2 < 2 || fn2 == fn1 || fn2+2 >= int(bp.maxStack) {
		return nil
	}
	da2, pc, ok := matchArgDelta(nextReal(pc+1), fn2+1, 0)
	if !ok {
		return nil
	}
	db2, pc, ok := matchArgDelta(pc, fn2+2, 1)
	if !ok {
		return nil
	}
	if pc >= len(code) || code[pc].Op() != bytecode.OP_CALL || code[pc].A() != fn2 || code[pc].B() != 3 || code[pc].C() != 2 {
		return nil
	}
	call2PC := pc

	pc = nextReal(pc + 1)
	if pc >= len(code) {
		return nil
	}
	wComb := code[pc]
	if wComb.B() != fn1 || wComb.C() != fn2 {
		return nil
	}
	var comb selfRecCombine
	switch wComb.Op() {
	case bytecode.OP_ADD:
		comb = selfRecAdd
	case bytecode.OP_SUB:
		comb = selfRecSub
	case bytecode.OP_MUL:
		comb = selfRecMul
	default:
		return nil
	}
	resReg := wComb.A()
	var addConst int64

	pc = nextReal(pc + 1)
	if pc < len(code) && code[pc].Op() == bytecode.OP_ADDI && code[pc].B() == resReg {
		addConst = int64(code[pc].SC())
		resReg = code[pc].A()
		pc = nextReal(pc + 1)
	}
	if pc >= len(code) || code[pc].Op() != bytecode.OP_RETURN1 || code[pc].A() != resReg {
		return nil
	}

	return &pureBinRec2Plan{
		clauses:      clauses,
		numClauses:   numClauses,
		baseRet:      baseRet,
		baseConstVal: baseConstVal,
		da1:          da1,
		db1:          db1,
		da2:          da2,
		db2:          db2,
		combine:      comb,
		addConst:     addConst,
		selfUpIdx:    upIdx,
		call1PC:      call1PC,
		call2PC:      call2PC,
		call1Reg:     fn1,
		call2Reg:     fn2,
	}
}

// treeBinRecPlan describes a verified 1-param, non-vararg, 1-upvalue (self-closure)
// pure read-only binary tree integer sum reduction:
//
//	Variant 0 (baseOnNil == false):
//	  if t[k1] then return c + f(t[k1]) + f(t[k2]) else return c0 end
//	Variant 1 (baseOnNil == true):
//	  if t == nil [or not t] then return c0 end; return c + f(t[k1]) + f(t[k2])
//
// Executed iteratively via an explicit ObjRef workstack in ctx.optSpill (depth <= 64);
// falls back cleanly to unmodified baseline execution on any metatable, non-table node,
// non-generic array, cycle/depth > 64, or poll exhaustion (100% PUC Lua 5.5.1 exact).
type treeBinRecPlan struct {
	baseOnNil     bool   // true: base test is t == nil / not t; false: base test is t[k1] falsy
	nilOnly       bool   // when baseOnNil: true for t == nil (EQK nil), false for not t (TEST)
	k1            uint8  // 1-based array index of first child (1..255)
	k2            uint8  // 1-based array index of second child (1..255)
	baseConst     int64  // constant returned at leaves
	internalConst int64  // constant added at each internal node
	selfUpIdx     int    // upvalue index holding self-closure
}

func analyzeTreeBinRec(bp *boundProto) *treeBinRecPlan {
	if bp == nil || bp.proto == nil || bp.isVararg || bp.numParams != 1 {
		return nil
	}
	p := bp.proto
	if len(p.Upvalues) != 1 || len(p.Code) < 12 || len(p.Code) > 30 || int(bp.maxStack) < 4 {
		return nil
	}
	code := p.Code
	nextReal := func(pc int) int {
		for pc < len(code) && isMMBin(code[pc].Op()) {
			pc++
		}
		return pc
	}
	matchIntConst := func(w bytecode.Instruction) (int64, bool) {
		switch w.Op() {
		case bytecode.OP_LOADI:
			return int64(w.SBx()), true
		case bytecode.OP_LOADK:
			idx := w.Bx()
			if idx >= 0 && idx < len(p.Consts) && p.Consts[idx].Kind == bytecode.ConstInt {
				return p.Consts[idx].Int, true
			}
		}
		return 0, false
	}
	matchBaseReturn := func(pc int) (int64, bool) {
		pc = nextReal(pc)
		if pc+1 >= len(code) {
			return 0, false
		}
		val, ok := matchIntConst(code[pc])
		if !ok {
			return 0, false
		}
		r := code[pc].A()
		pc = nextReal(pc + 1)
		if pc >= len(code) {
			return 0, false
		}
		w := code[pc]
		if w.Op() == bytecode.OP_RETURN1 && w.A() == r {
			return val, true
		}
		if w.Op() == bytecode.OP_RETURN && w.A() == r && w.B() == 2 && !w.K() {
			return val, true
		}
		return 0, false
	}
	matchAddConst := func(pc int, srcReg int) (int64, int, int, bool) {
		if pc >= len(code) {
			return 0, srcReg, pc, false
		}
		w := code[pc]
		switch w.Op() {
		case bytecode.OP_ADDI:
			if w.B() == srcReg {
				return int64(w.SC()), w.A(), nextReal(pc + 1), true
			}
		case bytecode.OP_ADDK:
			if w.B() == srcReg {
				k := w.C()
				if k >= 0 && k < len(p.Consts) && p.Consts[k].Kind == bytecode.ConstInt {
					return p.Consts[k].Int, w.A(), nextReal(pc + 1), true
				}
			}
		case bytecode.OP_SUBK:
			if w.B() == srcReg {
				k := w.C()
				if k >= 0 && k < len(p.Consts) && p.Consts[k].Kind == bytecode.ConstInt {
					return -p.Consts[k].Int, w.A(), nextReal(pc + 1), true
				}
			}
		}
		return 0, srcReg, pc, false
	}
	matchRecBody := func(pc int, checkK1 uint8, requireK1 bool) (k1, k2 uint8, internalConst int64, upIdx int, ok bool) {
		pc = nextReal(pc)
		if pc >= len(code) || code[pc].Op() != bytecode.OP_GETUPVAL {
			return 0, 0, 0, 0, false
		}
		upIdx = code[pc].B()
		fn1 := code[pc].A()
		if fn1 == 0 {
			return 0, 0, 0, 0, false
		}
		pc = nextReal(pc + 1)
		if pc >= len(code) || code[pc].Op() != bytecode.OP_GETI || code[pc].A() != fn1+1 || code[pc].B() != 0 || code[pc].C() == 0 {
			return 0, 0, 0, 0, false
		}
		k1 = uint8(code[pc].C())
		pc = nextReal(pc + 1)
		if pc >= len(code) || code[pc].Op() != bytecode.OP_CALL || code[pc].A() != fn1 || code[pc].B() != 2 || code[pc].C() != 2 {
			return 0, 0, 0, 0, false
		}
		pc = nextReal(pc + 1)
		r1 := fn1
		if c1, nr, npc, matched := matchAddConst(pc, r1); matched {
			internalConst += c1
			r1 = nr
			pc = npc
		}
		if pc >= len(code) || code[pc].Op() != bytecode.OP_GETUPVAL || code[pc].B() != upIdx {
			return 0, 0, 0, 0, false
		}
		fn2 := code[pc].A()
		if fn2 == 0 || fn2 == r1 {
			return 0, 0, 0, 0, false
		}
		pc = nextReal(pc + 1)
		if pc >= len(code) || code[pc].Op() != bytecode.OP_GETI || code[pc].A() != fn2+1 || code[pc].B() != 0 || code[pc].C() == 0 {
			return 0, 0, 0, 0, false
		}
		k2 = uint8(code[pc].C())
		if requireK1 {
			if k1 != checkK1 {
				if k2 == checkK1 {
					k1, k2 = k2, k1
				} else {
					return 0, 0, 0, 0, false
				}
			}
		}
		pc = nextReal(pc + 1)
		if pc >= len(code) || code[pc].Op() != bytecode.OP_CALL || code[pc].A() != fn2 || code[pc].B() != 2 || code[pc].C() != 2 {
			return 0, 0, 0, 0, false
		}
		pc = nextReal(pc + 1)
		if pc >= len(code) || code[pc].Op() != bytecode.OP_ADD {
			return 0, 0, 0, 0, false
		}
		wAdd := code[pc]
		if !((wAdd.B() == r1 && wAdd.C() == fn2) || (wAdd.B() == fn2 && wAdd.C() == r1)) {
			return 0, 0, 0, 0, false
		}
		resReg := wAdd.A()
		pc = nextReal(pc + 1)
		if c2, nr, npc, matched := matchAddConst(pc, resReg); matched {
			internalConst += c2
			resReg = nr
			pc = npc
		}
		if pc >= len(code) {
			return 0, 0, 0, 0, false
		}
		wRet := code[pc]
		if (wRet.Op() == bytecode.OP_RETURN1 && wRet.A() == resReg) ||
			(wRet.Op() == bytecode.OP_RETURN && wRet.A() == resReg && wRet.B() == 2 && !wRet.K()) {
			return k1, k2, internalConst, upIdx, true
		}
		return 0, 0, 0, 0, false
	}

	pc := nextReal(0)
	if pc+2 >= len(code) {
		return nil
	}
	w0 := code[pc]

	// Variant 0: GETI tmp, 0, k1; TEST tmp, K; JMP tgt
	if w0.Op() == bytecode.OP_GETI && w0.B() == 0 && w0.C() > 0 && w0.A() != 0 {
		tmpReg := w0.A()
		testK1 := uint8(w0.C())
		pc1 := nextReal(pc + 1)
		if pc1+1 >= len(code) || code[pc1].Op() != bytecode.OP_TEST || code[pc1].A() != tmpReg {
			return nil
		}
		testK := code[pc1].K()
		if code[pc1+1].Op() != bytecode.OP_JMP {
			return nil
		}
		fallPC := pc1 + 2
		jmpPC := pc1 + 2 + code[pc1+1].SJ()
		if jmpPC <= fallPC || jmpPC >= len(code) {
			return nil
		}
		// Lua OP_TEST A, K: skip next JMP if (bool(R[A]) == K) -> i.e., if K==false: fallPC when falsy?
		// Wait: Lua 5.5 OP_TEST: if (not l_isfalse(R[A])) ~= K then pc++ (skip JMP)!
		// So when K==false: truthy skips JMP (goes to fallPC = rec), falsy takes JMP (goes to jmpPC = base).
		// When K==true: falsy skips JMP (goes to fallPC = base), truthy takes JMP (goes to jmpPC = rec).
		var recPC, basePC int
		if !testK {
			recPC, basePC = fallPC, jmpPC
		} else {
			basePC, recPC = fallPC, jmpPC
		}
		baseConst, okBase := matchBaseReturn(basePC)
		if !okBase {
			return nil
		}
		k1, k2, internalConst, upIdx, okRec := matchRecBody(recPC, testK1, true)
		if !okRec {
			return nil
		}
		return &treeBinRecPlan{
			baseOnNil:     false,
			k1:            k1,
			k2:            k2,
			baseConst:     baseConst,
			internalConst: internalConst,
			selfUpIdx:     upIdx,
		}
	}

	// Variant 1a: EQK 0, K[nil], K; JMP tgt  (if t == nil then return c0 end)
	// Variant 1b: TEST 0, K; JMP tgt         (if not t then return c0 end / if t then ... else return c0 end)
	var basePC, recPC int
	nilOnly := false
	switch w0.Op() {
	case bytecode.OP_EQK:
		if w0.A() != 0 || w0.B() < 0 || w0.B() >= len(p.Consts) || p.Consts[w0.B()].Kind != bytecode.ConstNil {
			return nil
		}
		if code[pc+1].Op() != bytecode.OP_JMP {
			return nil
		}
		fallPC := pc + 2
		jmpPC := pc + 2 + code[pc+1].SJ()
		if jmpPC <= fallPC || jmpPC >= len(code) {
			return nil
		}
		// Lua 5.5 OP_EQK: if (R[A] == K[B]) ~= K then pc++ (skip JMP).
		// K==false: equal -> skip JMP (fallPC = base), not equal -> take JMP (jmpPC = rec).
		// K==true:  not equal -> skip JMP (fallPC = rec), equal -> take JMP (jmpPC = base).
		if !w0.K() {
			basePC, recPC = fallPC, jmpPC
		} else {
			recPC, basePC = fallPC, jmpPC
		}
		nilOnly = true
	case bytecode.OP_TEST:
		if w0.A() != 0 || code[pc+1].Op() != bytecode.OP_JMP {
			return nil
		}
		fallPC := pc + 2
		jmpPC := pc + 2 + code[pc+1].SJ()
		if jmpPC <= fallPC || jmpPC >= len(code) {
			return nil
		}
		if !w0.K() {
			recPC, basePC = fallPC, jmpPC
		} else {
			basePC, recPC = fallPC, jmpPC
		}
		nilOnly = false
	default:
		return nil
	}
	baseConst, okBase := matchBaseReturn(basePC)
	if !okBase {
		return nil
	}
	k1, k2, internalConst, upIdx, okRec := matchRecBody(recPC, 0, false)
	if !okRec {
		return nil
	}
	return &treeBinRecPlan{
		baseOnNil:     true,
		nilOnly:       nilOnly,
		k1:            k1,
		k2:            k2,
		baseConst:     baseConst,
		internalConst: internalConst,
		selfUpIdx:     upIdx,
	}
}

// canUseFastSelfRec reports whether bp is a clean candidate for hardware-CALL
// shadow-stack self-recursion: small non-vararg proto with no OP_CLOSURE, at least
// one fixed OP_CALL matching bp.numParams (not already an inlined leaf), and at most
// one distinct non-inlined OP_SELF method key (avoiding push/materialize thrash in
// functions that alternate self-recursion with non-inlined helper method calls).
func canUseFastSelfRec(bp *boundProto, baseCallSelf map[int]*ir.SelfCall) bool {
	if bp == nil || bp.proto == nil || bp.isVararg || bp.numParams == 0 {
		return false
	}
	code := bp.proto.Code
	if len(code) == 0 || len(code) > 64 {
		return false
	}
	wantB := int(bp.numParams) + 1
	hasSelfCandidate := false
	firstSelfKey := -1
	for pc, w := range code {
		switch w.Op() {
		case bytecode.OP_CLOSURE:
			return false
		case bytecode.OP_CALL:
			if baseCallSelf != nil && baseCallSelf[pc] != nil {
				continue
			}
			a := w.A()
			b := w.B()
			cArg := w.C()
			// Inspect the producer of the callee register R[a].
			calleeSelfMethod := false
			calleeDirect := false
			for back := pc - 1; back >= 0 && back >= pc-6; back-- {
				bw := code[back]
				op := bw.Op()
				if op == bytecode.OP_SELF && bw.A() == a {
					k := bw.C()
					if firstSelfKey < 0 {
						firstSelfKey = k
					} else if firstSelfKey != k {
						return false
					}
					if bw.B() == 0 {
						calleeSelfMethod = true
					}
					break
				}
				if (op == bytecode.OP_GETUPVAL || op == bytecode.OP_GETTABUP) && bw.A() == a {
					calleeDirect = true
					break
				}
				if op == bytecode.OP_CALL || op == bytecode.OP_TAILCALL || op == bytecode.OP_JMP ||
					op == bytecode.OP_RETURN0 || op == bytecode.OP_RETURN1 || op == bytecode.OP_RETURN {
					break
				}
			}
			if b == wantB && (cArg == 1 || cArg == 2) && (calleeSelfMethod || calleeDirect) {
				hasSelfCandidate = true
			}
		}
	}
	return hasSelfCandidate
}
