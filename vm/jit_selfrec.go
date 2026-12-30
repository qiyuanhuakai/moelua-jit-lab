//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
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
