package ir

import "github.com/yuchanns/moelua/bytecode"

// CallbackUse is the only direct use of a traversal's callback parameter.
type CallbackUse struct {
	MovePC, CallPC int
	ArgCount       int
}

// AnalyzeCallbackEscape proves that parameter param (zero-based) of a verified
// callee is used only as the target of a fixed-arity, void call. The call site
// may repeat inside a numeric for. Neither the parameter nor its temporary may
// be stored, captured, returned, forwarded, or observed by another instruction.
//
// This is a bytecode data-flow fact, not permission to discard a closure. The
// caller still has to guard target identity, metamethods, hooks and frame
// observability, including recovery on a side exit.
func AnalyzeCallbackEscape(p *bytecode.Proto, param int) (CallbackUse, bool) {
	if p == nil || p.IsVararg() || param < 0 || param >= int(p.NumParams) {
		return CallbackUse{}, false
	}
	// Reserve the call base throughout the function, even before the MOVE.
	// An earlier read in the loop might see the previous iteration's copy.
	base := -1
	for _, w := range p.Code {
		if w.Op() == bytecode.OP_CALL {
			if base >= 0 || w.A() < int(p.NumParams) || w.B() == 0 || w.C() != 1 {
				return CallbackUse{}, false
			}
			base = w.A()
		}
	}
	if base < 0 {
		return CallbackUse{}, false
	}

	use := CallbackUse{MovePC: -1, CallPC: -1}
	prep, loop := -1, -1
	for pc := 0; pc < len(p.Code); pc++ {
		w := p.Code[pc]
		a, b := w.A(), w.B()
		switch w.Op() {
		case bytecode.OP_FORPREP:
			if prep >= 0 || use.MovePC >= 0 || a < int(p.NumParams) || a+2 >= base {
				return CallbackUse{}, false
			}
			prep, loop = pc, pc+1+w.Bx()
		case bytecode.OP_FORLOOP:
			if pc != loop || pc-w.Bx() != prep || a != p.Code[prep].A() || use.CallPC < 0 {
				return CallbackUse{}, false
			}
		case bytecode.OP_CALL:
			if use.MovePC < 0 {
				return CallbackUse{}, false
			}
			use.CallPC, use.ArgCount = pc, b-1
		case bytecode.OP_RETURN0:
			return use, pc == len(p.Code)-1 && use.CallPC >= 0 &&
				(prep < 0 || (loop < pc && p.Code[loop].Op() == bytecode.OP_FORLOOP))
		case bytecode.OP_MOVE:
			if b == param && a == base && use.MovePC < 0 {
				use.MovePC = pc
				continue
			}
			fallthrough
		case bytecode.OP_GETFIELD, bytecode.OP_GETI, bytecode.OP_LEN,
			bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT:
			if b == param || b == base {
				return CallbackUse{}, false
			}
			fallthrough
		case bytecode.OP_LOADI, bytecode.OP_LOADK, bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			if a == param || a == base {
				return CallbackUse{}, false
			}
		case bytecode.OP_GETTABLE:
			if a == param || a == base || b == param || b == base || w.C() == param || w.C() == base {
				return CallbackUse{}, false
			}
		default:
			// Binary argument preparation may invoke a metamethod. Verify
			// both encoded paths, never treat a standalone MM op as a no-op.
			if a == param || a == base || b == param || b == base || pc+1 == len(p.Code) {
				return CallbackUse{}, false
			}
			pc++
			mm := p.Code[pc]
			if mm.A() != b {
				return CallbackUse{}, false
			}
			switch w.Op() {
			case bytecode.OP_ADDI, bytecode.OP_SHLI, bytecode.OP_SHRI:
				// Subtraction may negate the immediate on just the fast path.
				if mm.Op() != bytecode.OP_MMBINI {
					return CallbackUse{}, false
				}
			case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
				bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
				if mm.Op() != bytecode.OP_MMBINK || mm.B() != w.C() {
					return CallbackUse{}, false
				}
			case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL,
				bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
				if w.C() == param || w.C() == base || mm.Op() != bytecode.OP_MMBIN || mm.B() != w.C() {
					return CallbackUse{}, false
				}
			default:
				return CallbackUse{}, false
			}
		}
	}
	return CallbackUse{}, false
}
