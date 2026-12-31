package vm

import "github.com/yuchanns/moelua/bytecode"

const (
	predNone    uint8 = 0
	predEqUpval uint8 = 1 // function(x) return x == uv end  or  return uv == x
)

// classifyPredProto structurally recognizes pure 1-arg closures whose entire body
// returns raw equality against a single captured upvalue (no side effects, no varargs).
func classifyPredProto(p *bytecode.Proto) (kind, uvIdx uint8) {
	if p == nil || p.NumParams != 1 || p.IsVararg() || len(p.Upvalues) == 0 || len(p.Code) != 7 {
		return predNone, 0
	}
	c0, c1, c2 := p.Code[0], p.Code[1], p.Code[2]
	c3, c4, c5, c6 := p.Code[3], p.Code[4], p.Code[5], p.Code[6]
	if c0.Op() != bytecode.OP_GETUPVAL || c0.A() == 0 || c0.A() >= int(p.MaxStackSize) || c0.B() >= len(p.Upvalues) || c0.B() > 255 {
		return predNone, 0
	}
	uvReg := c0.A()
	if c1.Op() != bytecode.OP_EQ || !c1.K() {
		return predNone, 0
	}
	if !((c1.A() == 0 && c1.B() == uvReg) || (c1.A() == uvReg && c1.B() == 0)) {
		return predNone, 0
	}
	if c2.Op() != bytecode.OP_JMP || c2.SJ() != 1 {
		return predNone, 0
	}
	if c3.Op() != bytecode.OP_LFALSESKIP || c3.A() != uvReg {
		return predNone, 0
	}
	if c4.Op() != bytecode.OP_LOADTRUE || c4.A() != uvReg {
		return predNone, 0
	}
	if c5.Op() != bytecode.OP_RETURN1 || c5.A() != uvReg {
		return predNone, 0
	}
	if c6.Op() != bytecode.OP_RETURN0 {
		return predNone, 0
	}
	return predEqUpval, uint8(c0.B())
}

// predSearchPlan describes a counted step-+1 numeric for-loop whose body solely tests
// `if fn(arr[i]) then return <bool> end`, exiting with `return <bool>` on miss.
type predSearchPlan struct {
	forPrepPC    int
	bodyPC       int
	forLoopPC    int
	matchPC      int
	exitPC       int
	forBase      int
	fnSlot       int
	arrFromField bool
	arrSlot      int // table reg when !arrFromField, or receiver obj reg when arrFromField
	fieldPC      int // OP_GETFIELD PC (for IC lookup) when arrFromField
	fieldICSlot  int32
}

// analyzePredSearch scans bp.proto for higher-order equality-predicate search loops.
func analyzePredSearch(bp *boundProto) []*predSearchPlan {
	if bp == nil || bp.proto == nil {
		return nil
	}
	code := bp.proto.Code
	n := len(code)
	if n < 10 {
		return nil
	}
	var plans []*predSearchPlan
	for pc := 0; pc < n; pc++ {
		w := code[pc]
		if w.Op() != bytecode.OP_FORPREP {
			continue
		}
		forBase := w.A()
		endPC := pc + 1 + w.Bx()
		if endPC >= n || code[endPC].Op() != bytecode.OP_FORLOOP || code[endPC].A() != forBase {
			continue
		}
		bodyPC := pc + 1
		exitPC := endPC + 1
		if exitPC+1 >= n {
			continue
		}
		// Exit path must be `LOADFALSE/LOADTRUE r; RETURN1 r` (neither reads forBase..forBase+2).
		ex0, ex1 := code[exitPC], code[exitPC+1]
		if (ex0.Op() != bytecode.OP_LOADFALSE && ex0.Op() != bytecode.OP_LOADTRUE) ||
			ex1.Op() != bytecode.OP_RETURN1 || ex1.A() != ex0.A() {
			continue
		}

		// Match body: [MOVE fnReg, fnSrc] (GETFIELD tbl, obj, K; GETTABLE elem, tbl, idx | GETTABLE elem, arr, idx)
		// CALL fnReg, 2, 2; TEST fnReg, K=false; JMP -> endPC; LOADTRUE/LOADFALSE r; RETURN1 r.
		cur := bodyPC
		var fnReg, fnSlot int
		hasMove := false
		if cur < endPC && code[cur].Op() == bytecode.OP_MOVE {
			fnReg = code[cur].A()
			fnSlot = code[cur].B()
			if fnSlot >= forBase && fnSlot <= forBase+2 {
				continue
			}
			hasMove = true
			cur++
		}
		if cur+6 >= endPC {
			continue
		}
		if !hasMove {
			// Still need fnReg from CALL if somehow loaded earlier — skip without MOVE for simplicity.
			continue
		}
		var arrFromField bool
		var arrSlot, fieldPC int
		var fieldICSlot int32 = -1
		var elemReg int
		g0 := code[cur]
		if g0.Op() == bytecode.OP_GETFIELD {
			if cur+7 > endPC {
				continue
			}
			g1 := code[cur+1]
			if g1.Op() != bytecode.OP_GETTABLE || g1.B() != g0.A() || g1.C() != forBase+2 {
				continue
			}
			arrFromField = true
			arrSlot = g0.B()
			fieldPC = cur
			if fieldPC >= len(bp.icSlots) || bp.icSlots[fieldPC] < 0 {
				continue
			}
			fieldICSlot = bp.icSlots[fieldPC]
			elemReg = g1.A()
			cur += 2
		} else if g0.Op() == bytecode.OP_GETTABLE {
			if g0.C() != forBase+2 {
				continue
			}
			arrSlot = g0.B()
			elemReg = g0.A()
			cur++
		} else {
			continue
		}
		if arrSlot >= forBase && arrSlot <= forBase+2 {
			continue
		}
		if elemReg != fnReg+1 {
			continue
		}
		// Remaining instructions before endPC must be exactly:
		//   CALL fnReg, 2, 2
		//   TEST fnReg, K=false
		//   JMP -> endPC
		//   LOADTRUE/LOADFALSE r
		//   RETURN1 r
		if cur+5 != endPC {
			continue
		}
		cCall := code[cur]
		cTest := code[cur+1]
		cJmp := code[cur+2]
		cLoad := code[cur+3]
		cRet := code[cur+4]
		if cCall.Op() != bytecode.OP_CALL || cCall.A() != fnReg || cCall.B() != 2 || cCall.C() != 2 {
			continue
		}
		if cTest.Op() != bytecode.OP_TEST || cTest.A() != fnReg || cTest.K() {
			continue
		}
		if cJmp.Op() != bytecode.OP_JMP || cur+2+1+cJmp.SJ() != endPC {
			continue
		}
		if (cLoad.Op() != bytecode.OP_LOADTRUE && cLoad.Op() != bytecode.OP_LOADFALSE) ||
			cRet.Op() != bytecode.OP_RETURN1 || cRet.A() != cLoad.A() {
			continue
		}
		plans = append(plans, &predSearchPlan{
			forPrepPC:    pc,
			bodyPC:       bodyPC,
			forLoopPC:    endPC,
			matchPC:      cur + 3,
			exitPC:       exitPC,
			forBase:      forBase,
			fnSlot:       fnSlot,
			arrFromField: arrFromField,
			arrSlot:      arrSlot,
			fieldPC:      fieldPC,
			fieldICSlot:  fieldICSlot,
		})
	}
	return plans
}
