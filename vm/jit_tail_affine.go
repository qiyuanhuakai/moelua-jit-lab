//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// A tailExpr describes a*x + b*n + c, optionally reduced modulo a power
// of two. The zero value is an unknown register, never the integer zero.
type tailExpr struct {
	a, b, c uint64
	mask    uint64
}

type tailAffine struct {
	step      tailExpr
	stackNeed int
}

// Batch full powers only. The last partial group executes normally, as
// does the tail call at the poll boundary. The first call is never elided.
func tailBatches() [3]int { return [3]int{1024, 32, 4} }

func (p *tailAffine) batch(count int) tailExpr {
	x := p.step
	// Compose (x,n) -> (a*x+b*n+c,n-k) with itself. Reduction at the
	// output suffices since each allowed mask projects onto a lower ring.
	for k := 1; k < count; k *= 2 {
		x.a, x.b, x.c = x.a*x.a, (x.a+1)*x.b, (x.a+1)*x.c-x.b*uint64(k)
	}
	x.a &= x.mask
	x.b &= x.mask
	x.c &= x.mask
	return x
}

func analyzeTailAffine(p *bytecode.Proto, flags ir.AlgFlags) *tailAffine {
	const all = ^uint64(0)
	const enabled = ir.AlgEnabled | ir.AlgR2Affine
	if flags&(enabled|ir.AlgDryRun) != enabled || p.NumParams != 2 || p.IsVararg() || len(p.Upvalues) != 1 || len(p.Code) < 6 {
		return nil
	}
	code := p.Code
	test := code[0]
	if test.Op() != bytecode.OP_LEI || test.K() || test.A() != 0 || test.SB() != 0 ||
		code[1].Op() != bytecode.OP_JMP || code[1].SJ() != 1 ||
		code[2].Op() != bytecode.OP_RETURN1 || code[2].A() != 1 {
		return nil
	}
	var regs [256]tailExpr
	regs[0] = tailExpr{b: 1, mask: all}
	regs[1] = tailExpr{a: 1, mask: all}
	fn := -1
	for pc := 3; pc < len(code); pc++ {
		w := code[pc]
		d := w.A()
		if w.Op() == bytecode.OP_TAILCALL {
			if w.K() || w.B() != 3 || w.C() != 0 || d != fn || d+2 >= int(p.MaxStackSize) || regs[d+1] != (tailExpr{b: 1, c: all, mask: all}) || regs[d+2].mask == 0 {
				return nil
			}
			return &tailAffine{step: regs[d+2], stackNeed: int(p.MaxStackSize) + d + 3 + stackSlack}
		}
		if d == fn {
			return nil
		}
		v := regs[w.B()]
		switch w.Op() {
		case bytecode.OP_GETUPVAL:
			if fn >= 0 || w.B() != 0 {
				return nil
			}
			fn = d
			regs[d] = tailExpr{}
			continue
		case bytecode.OP_MOVE:
			if v.mask == 0 {
				return nil
			}
			regs[d] = v
			continue
		case bytecode.OP_LOADI:
			regs[d] = tailExpr{c: uint64(w.SBx()), mask: all}
			continue
		}
		if v.mask != all || pc+1 >= len(code) || !isMMBin(code[pc+1].Op()) {
			return nil
		}
		pc++
		switch w.Op() {
		case bytecode.OP_ADDI:
			v.c += uint64(w.SC())
		case bytecode.OP_ADD, bytecode.OP_SUB:
			r := regs[w.C()]
			if r.mask != all {
				return nil
			}
			if w.Op() == bytecode.OP_SUB {
				r.a, r.b, r.c = -r.a, -r.b, -r.c
			}
			v.a += r.a
			v.b += r.b
			v.c += r.c
		case bytecode.OP_MULK, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_BANDK:
			if w.C() >= len(p.Consts) || p.Consts[w.C()].Kind != bytecode.ConstInt {
				return nil
			}
			k := uint64(p.Consts[w.C()].Int)
			switch w.Op() {
			case bytecode.OP_MULK:
				v.a *= k
				v.b *= k
				v.c *= k
			case bytecode.OP_ADDK:
				v.c += k
			case bytecode.OP_SUBK:
				v.c -= k
			case bytecode.OP_BANDK:
				if k == 0 || k&(k+1) != 0 {
					return nil
				}
				v.mask = k
			}
		default:
			return nil
		}
		regs[d] = v
	}
	return nil
}
