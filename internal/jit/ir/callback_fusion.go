package ir

import "github.com/yuchanns/moelua/bytecode"

// canFuseVoidCallback admits a numeric traversal whose only callback use is
// the last operation before the backedge. Keep the closure alive and reuse
// lowerCall's prototype, capture-type and stack-alias guards. Restrict the
// update to the final instruction so no later side exit can replay it.
func (b *loopBuilder) canFuseVoidCallback(tgt *InlineTarget, pc int) bool {
	p := tgt.Proto
	if !tgt.FromLocal || b.written[tgt.LocalSlot] || b.cand.Kind != LoopForInt ||
		pc+1 != b.cand.EndPC || p == nil || p.IsVararg() ||
		len(p.Upvalues) == 0 || len(p.Upvalues) > 2 || len(tgt.UpvalKinds) != len(p.Upvalues) ||
		len(p.Code) < 2 || len(p.Code) > maxCapturedLeafCode || p.Code[len(p.Code)-1].Op() != bytecode.OP_RETURN0 {
		return false
	}
	// The captures may alias through debug.upvaluejoin. With two guarded
	// pointers promoteClosedUpvals leaves loads and the final store in the
	// loop, so both reads observe the preceding iteration's update.
	for _, kind := range tgt.UpvalKinds {
		if kind != CalleeUpvalClosedInt {
			return false
		}
	}
	store := len(p.Code) - 2
	if p.Code[store].Op() != bytecode.OP_SETUPVAL || p.Code[store].B() >= len(p.Upvalues) {
		return false
	}
	use, ok := AnalyzeCallbackEscape(b.p, int(tgt.LocalSlot))
	if !ok || use.CallPC != pc || use.MovePC < b.cand.BodyPC || use.ArgCount != tgt.NumParams {
		return false
	}
	// Arithmetic may only enter the fused region if the existing leaf
	// lowering proves a typed integer store. No nested calls or intermediate writes.
	for i := 0; i < store; i++ {
		w := p.Code[i]
		switch w.Op() {
		case bytecode.OP_GETUPVAL, bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADK, bytecode.OP_UNM:
		case bytecode.OP_MODK, bytecode.OP_IDIVK:
			// Existing leaf validation requires a nonzero integer constant,
			// excluding division errors and any numeric coercion of the divisor.
			if !isLeafSimpleOp(p, tgt.UpvalKinds, w) {
				return false
			}
			fallthrough
		case bytecode.OP_ADDI, bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL,
			bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK:
			i++
			if i >= store || !isMMBinOp(p.Code[i].Op()) {
				return false
			}
		default:
			return false
		}
	}
	return true
}
