//go:build amd64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/amd64"
)

const (
	dagX64UVSlot0 = jitCtxOptSpill + 28*8 // depth-0 callee upvals ptr
	dagX64UVSlot1 = jitCtxOptSpill + 29*8 // depth-1 callee upvals ptr
)

func dagX64Bits(regBase, r int) amd64.Mem {
	return amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((regBase+r)*16))
}

func dagX64Tag(regBase, r int) amd64.Mem {
	return amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((regBase+r)*16+8))
}

func (c *x64Baseline) emitDAGLoadReg(regBase, r int, bitsReg, tagReg amd64.Reg) {
	c.a.MOVQLoad(bitsReg, dagX64Bits(regBase, r))
	c.a.MOVQLoad(tagReg, dagX64Tag(regBase, r))
}

func (c *x64Baseline) emitDAGStoreReg(regBase, r int, bitsReg, tagReg amd64.Reg) {
	c.a.MOVQStore(dagX64Bits(regBase, r), bitsReg)
	c.a.MOVQStore(dagX64Tag(regBase, r), tagReg)
}

func (c *x64Baseline) emitDAGStoreImm(regBase, r int, bits uint64, tag uint64) {
	if bits == 0 {
		c.a.MOVQStoreImm32(dagX64Bits(regBase, r), 0)
	} else {
		c.a.MOVImm64(amd64.RAX, bits)
		c.a.MOVQStore(dagX64Bits(regBase, r), amd64.RAX)
	}
	c.a.MOVQStoreImm32(dagX64Tag(regBase, r), int32(tag))
}

// emitInlineDAG emits a general transactional DAG inline body on AMD64.
// Entry: RSI = callee *Closure; caller regs[a+1..a+nargs] hold arguments.
// When isTail is true, returns pop the current Lua frame directly (like emitReturn1/0).
// Otherwise, returns store into caller R[a] (if cArg == 2) and jump to pcLabels[ipc+1].
func (c *x64Baseline) emitInlineDAG(ipc, a, cArg int, isTail bool, plan *dagPlan, lRestore amd64.Label) {
	// Save callee upvals ptr if callee captures upvalues.
	if plan.nUpvals > 0 {
		c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, lRestore)
		c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, dagX64UVSlot0), amd64.RAX)
	}
	// Copy fixed arguments from caller R[a+1..a+numParams] into optSpill[0..numParams-1].
	for p := range plan.numParams {
		c.loadReg(a+1+p, amd64.RAX, amd64.RDX)
		c.emitDAGStoreReg(0, p, amd64.RAX, amd64.RDX)
	}

	lRet0 := c.a.NewLabel()
	lRet1 := c.a.NewLabel()
	c.emitDAGBody(plan, 0, dagX64UVSlot0, lRet0, lRet1, lRestore)

	if plan.hasReturn0 {
		c.a.Bind(lRet0)
		if isTail {
			c.emitReturn0()
		} else {
			if cArg == 2 {
				c.a.MOVQStoreImm32(c.regBits(a), 0)
				c.a.MOVQStoreImm32(c.regTag(a), int32(tagNil))
			}
			c.a.JMP(c.pcLabels[ipc+1])
		}
	}
	if plan.hasReturn1 {
		c.a.Bind(lRet1)
		// (R10, R11) holds return value.
		if isTail {
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeReg(a, amd64.R10, amd64.R11)
			}
			c.a.JMP(c.pcLabels[ipc+1])
		}
	}
}

// emitDAGBody emits the instructions of plan into optSpill[regBase .. regBase+maxStack-1].
// On RETURN0, jumps to lRet0. On RETURN1, places result in (R10, R11) and jumps to lRet1.
// On any guard miss / metamethod / cold branch, jumps to lRestore (pure / transactional).
func (c *x64Baseline) emitDAGBody(plan *dagPlan, regBase int, uvSlot int32, lRet0, lRet1, lRestore amd64.Label) {
	p := plan.proto
	code := p.Code
	sc := plan.sc
	lbls := make([]amd64.Label, len(code)+1)
	for i := range lbls {
		lbls[i] = c.a.NewLabel()
	}

	emitCondBranch := func(mpc int, w bytecode.Instruction, trueCond amd64.Cond) {
		jmpTarget := mpc + 2 + code[mpc+1].SJ()
		if w.K() {
			c.a.JCC(trueCond, lbls[jmpTarget])
			c.a.JMP(lbls[mpc+2])
		} else {
			c.a.JCC(trueCond, lbls[mpc+2])
			c.a.JMP(lbls[jmpTarget])
		}
	}
	emitBoolBranch := func(mpc int, w bytecode.Instruction, res bool) {
		jmpTarget := mpc + 2 + code[mpc+1].SJ()
		if res == w.K() {
			c.a.JMP(lbls[jmpTarget])
		} else {
			c.a.JMP(lbls[mpc+2])
		}
	}
	emitLoadDAGUpval := func(uvIdx int, bitsReg, tagReg amd64.Reg) {
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, uvSlot))
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(uvIdx*4)))
		c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RSI)
		c.a.MOVLLoad(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
		lOpen := c.a.NewLabel()
		lDone := c.a.NewLabel()
		c.a.TESTL(amd64.RSI, amd64.RSI)
		c.a.JCC(amd64.NE, lOpen)
		c.a.MOVQLoad(bitsReg, amd64.BaseDisp(amd64.RCX, jitUvClosed))
		c.a.MOVQLoad(tagReg, amd64.BaseDisp(amd64.RCX, jitUvClosed+8))
		c.a.JMP(lDone)
		c.a.Bind(lOpen)
		c.a.MOVLLoad(bitsReg, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
		c.a.CMPL(amd64.RSI, bitsReg)
		c.a.JCC(amd64.NE, lRestore)
		c.a.MOVSLQ(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
		c.a.SHLQImm(amd64.RSI, 4)
		c.a.ADDQMem(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxStack))
		c.a.MOVQLoad(bitsReg, amd64.BaseDisp(amd64.RSI, 0))
		c.a.MOVQLoad(tagReg, amd64.BaseDisp(amd64.RSI, 8))
		c.a.Bind(lDone)
	}

	for mpc := 0; mpc < len(code); mpc++ {
		c.a.Bind(lbls[mpc])
		if !plan.reach[mpc] {
			continue
		}
		if plan.hasWrites && mpc == plan.tailStart {
			// Phase 1 preflight: validate EVERY write in the straight-line tail block before mutating anything.
			c.emitDAGTailPreflight(plan, regBase, lRestore)
		}
		w := code[mpc]
		op := w.Op()
		if isMMBin(op) {
			continue
		}

		switch op {
		case bytecode.OP_MOVE:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_LOADI:
			c.emitDAGStoreImm(regBase, w.A(), uint64(int64(w.SBx())), tagInt)

		case bytecode.OP_LOADF:
			c.emitDAGStoreImm(regBase, w.A(), math.Float64bits(float64(w.SBx())), tagFloat)

		case bytecode.OP_LOADK:
			bits, tag := dagConstBitsTag(p, sc.ConstVals, w.Bx())
			c.emitDAGStoreImm(regBase, w.A(), bits, tag)

		case bytecode.OP_LOADTRUE:
			c.emitDAGStoreImm(regBase, w.A(), 0, tagTrue)

		case bytecode.OP_LOADFALSE:
			c.emitDAGStoreImm(regBase, w.A(), 0, tagFalse)

		case bytecode.OP_LOADNIL:
			for r := w.A(); r <= w.A()+w.B(); r++ {
				c.emitDAGStoreImm(regBase, r, 0, tagNil)
			}

		case bytecode.OP_LFALSESKIP:
			c.emitDAGStoreImm(regBase, w.A(), 0, tagFalse)
			c.a.JMP(lbls[mpc+2])

		case bytecode.OP_GETUPVAL:
			emitLoadDAGUpval(w.B(), amd64.RAX, amd64.RDX)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_GETTABUP:
			ff, hasEnv := sc.CalleeFieldICs[mpc]
			if !hasEnv || ff.ShapeRef == 0 || ff.MetaICSlot < 0 {
				// Cold-only path (leads directly to cold-bail CALL).
				c.a.JMP(lRestore)
				continue
			}
			// Guarded _ENV dict lookup (for hot assert() inside inlined method).
			emitLoadDAGUpval(w.B(), amd64.RAX, amd64.RDX)
			c.a.CMPQImm(amd64.RDX, int32(tagTable))
			c.a.JCC(amd64.NE, lRestore)
			c.a.CMPLImm(amd64.RAX, int32(ff.ShapeRef))
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
			c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
			c.a.JCC(amd64.E, lRestore)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lRestore)
			c.a.TESTQImm(amd64.RCX, -1<<31)
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RCX, amd64.RSI, amd64.RDX)
			c.a.MOVImm64(amd64.RAX, ff.ProtoEpoch)
			c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitThashDictGen))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitThashNodesRef))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lRestore)
			c.emitResolveFast(amd64.RCX, amd64.RSI, amd64.RDX)
			off := int32(ff.MetaICSlot) * jitHNodeSize
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, off+jitHNodeVal+jitValBits))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, off+jitHNodeVal+jitValTag))
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_GETFIELD:
			ff := sc.CalleeFieldICs[mpc]
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.CMPQImm(amd64.RDX, int32(tagTable))
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
			lCheckNilShape := c.a.NewLabel()
			lGFDone := c.a.NewLabel()
			lGFMiss := lRestore
			if ff.NilShapeRef != 0 {
				lGFMiss = lCheckNilShape
			}
			if w.B() == 0 && sc.AltShapeCount > 0 && ff.ShapeRef == sc.ShapeRef {
				allSame := true
				for ai := range int(sc.AltShapeCount) {
					if ff.AltSlots[ai] != ff.Slot {
						allSame = false
						break
					}
				}
				lGFHit := c.a.NewLabel()
				if !allSame {
					c.a.MOVImm32(amd64.RDI, uint32(ff.Slot))
				}
				c.a.CMPLImm(amd64.R8, int32(ff.ShapeRef))
				c.a.JCC(amd64.E, lGFHit)
				for ai := range int(sc.AltShapeCount) {
					if allSame {
						c.a.CMPLImm(amd64.R8, int32(sc.AltShapes[ai]))
						c.a.JCC(amd64.E, lGFHit)
					} else {
						lNext := c.a.NewLabel()
						c.a.CMPLImm(amd64.R8, int32(sc.AltShapes[ai]))
						c.a.JCC(amd64.NE, lNext)
						c.a.MOVImm32(amd64.RDI, uint32(ff.AltSlots[ai]))
						c.a.JMP(lGFHit)
						c.a.Bind(lNext)
					}
				}
				c.a.JMP(lGFMiss)
				c.a.Bind(lGFHit)
				if allSame {
					c.emitFixedTableSlot(amd64.RSI, int(ff.Slot), amd64.R10, amd64.R11)
				} else {
					c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
				}
			} else {
				c.a.CMPLImm(amd64.R8, int32(ff.ShapeRef))
				c.a.JCC(amd64.NE, lGFMiss)
				c.emitFixedTableSlot(amd64.RSI, int(ff.Slot), amd64.R10, amd64.R11)
			}
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
			if !ff.NoMeta {
				lOK := c.a.NewLabel()
				c.a.CMPQImm(amd64.RDX, int32(tagNil))
				c.a.JCC(amd64.NE, lOK)
				if !ff.OwnNilSafe {
					c.a.JMP(lRestore)
				} else {
					c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
					c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
					c.a.JCC(amd64.NE, lRestore)
				}
				c.a.Bind(lOK)
			}
			if ff.NilShapeRef != 0 {
				c.a.JMP(lGFDone)
				c.a.Bind(lCheckNilShape)
				c.a.CMPLImm(amd64.R8, int32(ff.NilShapeRef))
				c.a.JCC(amd64.NE, lRestore)
				if !ff.NoMeta {
					c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
					c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
					c.a.JCC(amd64.NE, lRestore)
				}
				c.a.XORL(amd64.RAX, amd64.RAX)
				c.a.MOVImm32(amd64.RDX, uint32(tagNil))
			}
			c.a.Bind(lGFDone)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_GETTABLE, bytecode.OP_GETI:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.CMPQImm(amd64.RDX, int32(tagTable))
			c.a.JCC(amd64.NE, lRestore)
			if op == bytecode.OP_GETI {
				c.a.MOVImm32(amd64.RDI, uint32(w.C()-1))
			} else {
				c.emitDAGLoadReg(regBase, w.C(), amd64.RDI, amd64.RCX)
				c.a.TESTQ(amd64.RCX, amd64.RCX)
				c.a.JCC(amd64.NE, lRestore)
				c.a.SUBQImm(amd64.RDI, 1)
			}
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
			lGTOOB := c.a.NewLabel()
			lGTDone := c.a.NewLabel()
			c.a.CMPQ(amd64.RDI, amd64.RCX)
			c.a.JCC(amd64.AE, lGTOOB)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.RCX, amd64.R8, amd64.R9)
			c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblArrKind))
			lGTBool := c.a.NewLabel()
			lGTGen := c.a.NewLabel()
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R9, -int32(arrInt)))
			c.a.CMPQImm(amd64.RCX, int32(tagFloat))
			c.a.JCC(amd64.A, lGTBool)
			c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.R8, amd64.RDI, 8, 0))
			c.a.MOVQ(amd64.RDX, amd64.RCX)
			c.a.JMP(lGTDone)
			c.a.Bind(lGTBool)
			c.a.CMPLImm(amd64.R9, int32(arrBool))
			c.a.JCC(amd64.NE, lGTGen)
			c.a.MOVZXBL(amd64.RDX, amd64.Indexed(amd64.R8, amd64.RDI, 1, 0))
			c.a.ADDQImm(amd64.RDX, int32(tagFalse))
			c.a.XORL(amd64.RAX, amd64.RAX)
			c.a.JMP(lGTDone)
			c.a.Bind(lGTGen)
			c.a.CMPLImm(amd64.R9, int32(arrGeneric))
			c.a.JCC(amd64.NE, lRestore)
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R8, amd64.RDI)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, 0))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, 8))
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.NE, lGTDone)
			c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
			c.a.JCC(amd64.NE, lRestore)
			c.a.JMP(lGTDone)
			c.a.Bind(lGTOOB)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
			c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
			c.a.JCC(amd64.NE, lRestore)
			c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
			c.a.JCC(amd64.NE, lRestore)
			c.a.XORL(amd64.RAX, amd64.RAX)
			c.a.MOVImm32(amd64.RDX, uint32(tagNil))
			c.a.Bind(lGTDone)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_SETFIELD:
			// Already preflight-validated at plan.tailStart! Commit directly.
			ff := sc.CalleeFieldICs[mpc]
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			if w.A() == 0 && sc.AltShapeCount > 0 && ff.ShapeRef == sc.ShapeRef {
				allSame := true
				for ai := range int(sc.AltShapeCount) {
					if ff.AltSlots[ai] != ff.Slot {
						allSame = false
						break
					}
				}
				if allSame {
					c.emitFixedTableSlot(amd64.RSI, int(ff.Slot), amd64.R10, amd64.R11)
				} else {
					c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
					c.a.MOVImm32(amd64.RDI, uint32(ff.Slot))
					for ai := range int(sc.AltShapeCount) {
						c.a.MOVImm32(amd64.R11, uint32(ff.AltSlots[ai]))
						c.a.CMPLImm(amd64.RCX, int32(sc.AltShapes[ai]))
						c.a.CMOVQ(amd64.E, amd64.RDI, amd64.R11)
					}
					c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
				}
			} else {
				c.emitFixedTableSlot(amd64.RSI, int(ff.Slot), amd64.R10, amd64.R11)
			}
			if w.K() {
				bits, tag := dagConstBitsTag(p, sc.ConstVals, w.C())
				if bits == 0 {
					c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 0), 0)
				} else {
					c.a.MOVImm64(amd64.R8, bits)
					c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.R8)
				}
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 8), int32(tag))
			} else {
				c.emitDAGLoadReg(regBase, w.C(), amd64.R8, amd64.R9)
				c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.R8)
				c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.R9)
			}

		case bytecode.OP_SETTABLE:
			// Already preflight-validated at plan.tailStart (in-bounds arrGeneric/arrInt/arrFloat/arrBool, !black, non-nil or noMeta)!
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.emitDAGLoadReg(regBase, w.B(), amd64.RDI, amd64.RCX)
			c.a.SUBQImm(amd64.RDI, 1)
			if w.K() {
				bits, tag := dagConstBitsTag(p, sc.ConstVals, w.C())
				c.a.MOVImm64(amd64.RAX, bits)
				c.a.MOVImm32(amd64.RDX, uint32(tag))
			} else {
				c.emitDAGLoadReg(regBase, w.C(), amd64.RAX, amd64.RDX)
			}
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.RCX, amd64.R8, amd64.R9)
			c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblArrKind))
			lSTBool := c.a.NewLabel()
			lSTGen := c.a.NewLabel()
			lSTDone := c.a.NewLabel()
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R9, -int32(arrInt)))
			c.a.CMPQImm(amd64.RCX, int32(tagFloat))
			c.a.JCC(amd64.A, lSTBool)
			c.a.MOVQStore(amd64.Indexed(amd64.R8, amd64.RDI, 8, 0), amd64.RAX)
			c.a.JMP(lSTDone)
			c.a.Bind(lSTBool)
			c.a.CMPLImm(amd64.R9, int32(arrBool))
			c.a.JCC(amd64.NE, lSTGen)
			c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.RDX, -int32(tagFalse)))
			c.a.MOVBStore(amd64.Indexed(amd64.R8, amd64.RDI, 1, 0), amd64.R10)
			c.a.JMP(lSTDone)
			c.a.Bind(lSTGen)
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R8, amd64.RDI)
			lSTNotNil := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.NE, lSTNotNil)
			c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblFlags))
			c.a.ORQImm(amd64.R10, 1<<jitTblFlagMayHaveNilBit)
			c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblFlags), amd64.R10)
			c.a.Bind(lSTNotNil)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, 0), amd64.RAX)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, 8), amd64.RDX)
			c.a.Bind(lSTDone)

		case bytecode.OP_ADDI:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			scImm := int32(w.SC())
			lFlt := c.a.NewLabel()
			lDone := c.a.NewLabel()
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lFlt)
			c.a.ADDQImm(amd64.RAX, scImm)
			c.a.JMP(lDone)
			c.a.Bind(lFlt)
			c.a.CMPQImm(amd64.RDX, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVQToX(amd64.XMM0, amd64.RAX)
			c.a.MOVImm64(amd64.RCX, math.Float64bits(float64(scImm)))
			c.a.MOVQToX(amd64.XMM1, amd64.RCX)
			c.a.ADDSD(amd64.XMM0, amd64.XMM1)
			c.a.MOVQFromX(amd64.RAX, amd64.XMM0)
			c.a.Bind(lDone)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.emitDAGLoadReg(regBase, w.C(), amd64.R8, amd64.R9)
			if op == bytecode.OP_DIV {
				lBothFlt := c.a.NewLabel()
				lLhsFlt := c.a.NewLabel()
				c.a.TESTQ(amd64.RDX, amd64.RDX)
				c.a.JCC(amd64.NE, lLhsFlt)
				c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
				c.a.JMP(lBothFlt)
				c.a.Bind(lLhsFlt)
				c.a.CMPQImm(amd64.RDX, int32(tagFloat))
				c.a.JCC(amd64.NE, lRestore)
				c.a.MOVQToX(amd64.XMM0, amd64.RAX)
				c.a.Bind(lBothFlt)
				lRhsFlt := c.a.NewLabel()
				lDoDiv := c.a.NewLabel()
				c.a.TESTQ(amd64.R9, amd64.R9)
				c.a.JCC(amd64.NE, lRhsFlt)
				c.a.CVTSI2SDQ(amd64.XMM1, amd64.R8)
				c.a.JMP(lDoDiv)
				c.a.Bind(lRhsFlt)
				c.a.CMPQImm(amd64.R9, int32(tagFloat))
				c.a.JCC(amd64.NE, lRestore)
				c.a.MOVQToX(amd64.XMM1, amd64.R8)
				c.a.Bind(lDoDiv)
				c.a.DIVSD(amd64.XMM0, amd64.XMM1)
				c.a.MOVQFromX(amd64.RAX, amd64.XMM0)
				c.a.MOVImm32(amd64.RDX, uint32(tagFloat))
				c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)
				continue
			}
			lFlt := c.a.NewLabel()
			lDone := c.a.NewLabel()
			c.a.MOVQ(amd64.RCX, amd64.RDX)
			c.a.ORQ(amd64.RCX, amd64.R9)
			c.a.JCC(amd64.NE, lFlt)
			switch op {
			case bytecode.OP_ADD:
				c.a.ADDQ(amd64.RAX, amd64.R8)
			case bytecode.OP_SUB:
				c.a.SUBQ(amd64.RAX, amd64.R8)
			case bytecode.OP_MUL:
				c.a.IMULQ(amd64.RAX, amd64.R8)
			}
			c.a.JMP(lDone)
			c.a.Bind(lFlt)
			lLF := c.a.NewLabel()
			lLReady := c.a.NewLabel()
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lLF)
			c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
			c.a.JMP(lLReady)
			c.a.Bind(lLF)
			c.a.CMPQImm(amd64.RDX, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVQToX(amd64.XMM0, amd64.RAX)
			c.a.Bind(lLReady)
			lRF := c.a.NewLabel()
			lRReady := c.a.NewLabel()
			c.a.TESTQ(amd64.R9, amd64.R9)
			c.a.JCC(amd64.NE, lRF)
			c.a.CVTSI2SDQ(amd64.XMM1, amd64.R8)
			c.a.JMP(lRReady)
			c.a.Bind(lRF)
			c.a.CMPQImm(amd64.R9, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVQToX(amd64.XMM1, amd64.R8)
			c.a.Bind(lRReady)
			c.emitFPBin(op, amd64.XMM0, amd64.XMM1)
			c.a.MOVQFromX(amd64.RAX, amd64.XMM0)
			c.a.MOVImm32(amd64.RDX, uint32(tagFloat))
			c.a.Bind(lDone)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			k := p.Consts[w.C()]
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			if k.Kind == bytecode.ConstInt && op != bytecode.OP_DIVK {
				lFlt := c.a.NewLabel()
				lDone := c.a.NewLabel()
				c.a.TESTQ(amd64.RDX, amd64.RDX)
				c.a.JCC(amd64.NE, lFlt)
				c.a.MOVImm64(amd64.R8, uint64(k.Int))
				switch op {
				case bytecode.OP_ADDK:
					c.a.ADDQ(amd64.RAX, amd64.R8)
				case bytecode.OP_SUBK:
					c.a.SUBQ(amd64.RAX, amd64.R8)
				case bytecode.OP_MULK:
					c.a.IMULQ(amd64.RAX, amd64.R8)
				}
				c.a.JMP(lDone)
				c.a.Bind(lFlt)
				c.a.CMPQImm(amd64.RDX, int32(tagFloat))
				c.a.JCC(amd64.NE, lRestore)
				c.a.MOVQToX(amd64.XMM0, amd64.RAX)
				c.a.MOVImm64(amd64.R8, math.Float64bits(float64(k.Int)))
				c.a.MOVQToX(amd64.XMM1, amd64.R8)
				c.emitFPBin(op, amd64.XMM0, amd64.XMM1)
				c.a.MOVQFromX(amd64.RAX, amd64.XMM0)
				c.a.Bind(lDone)
				c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			} else {
				kf := k.Float
				if k.Kind == bytecode.ConstInt {
					kf = float64(k.Int)
				}
				lLF := c.a.NewLabel()
				lReady := c.a.NewLabel()
				c.a.TESTQ(amd64.RDX, amd64.RDX)
				c.a.JCC(amd64.NE, lLF)
				c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
				c.a.JMP(lReady)
				c.a.Bind(lLF)
				c.a.CMPQImm(amd64.RDX, int32(tagFloat))
				c.a.JCC(amd64.NE, lRestore)
				c.a.MOVQToX(amd64.XMM0, amd64.RAX)
				c.a.Bind(lReady)
				c.a.MOVImm64(amd64.R8, math.Float64bits(kf))
				c.a.MOVQToX(amd64.XMM1, amd64.R8)
				c.emitFPBin(op, amd64.XMM0, amd64.XMM1)
				c.a.MOVQFromX(amd64.RAX, amd64.XMM0)
				c.a.MOVImm32(amd64.RDX, uint32(tagFloat))
				c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			}

		case bytecode.OP_MODK:
			k := p.Consts[w.C()].Int
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lRestore)
			c.emitIntFloorModPosConstRAX(k)
			c.a.XORL(amd64.RDX, amd64.RDX)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lRestore)
			c.emitDAGLoadReg(regBase, w.C(), amd64.RCX, amd64.R9)
			c.a.TESTQ(amd64.R9, amd64.R9)
			c.a.JCC(amd64.NE, lRestore)
			switch op {
			case bytecode.OP_BAND:
				c.a.ANDQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_BOR:
				c.a.ORQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_BXOR:
				c.a.XORQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_SHL:
				c.emitLuaShiftRAXByRCX(true)
			case bytecode.OP_SHR:
				c.emitLuaShiftRAXByRCX(false)
			}
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
			k := p.Consts[w.C()].Int
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVImm64(amd64.RCX, uint64(k))
			switch op {
			case bytecode.OP_BANDK:
				c.a.ANDQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_BORK:
				c.a.ORQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_BXORK:
				c.a.XORQ(amd64.RAX, amd64.RCX)
			}
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_SHLI, bytecode.OP_SHRI:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lRestore)
			scImm := int64(w.SC())
			if op == bytecode.OP_SHLI {
				// Lua 5.5 OP_SHLI: C << B (imm << reg)
				c.a.MOVQ(amd64.RCX, amd64.RAX)
				c.a.MOVImm64(amd64.RAX, uint64(scImm))
				c.emitLuaShiftRAXByRCX(true)
			} else {
				// Lua 5.5 OP_SHRI: B >> C
				c.a.MOVImm64(amd64.RCX, uint64(scImm))
				c.emitLuaShiftRAXByRCX(false)
			}
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_UNM:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			lFlt := c.a.NewLabel()
			lDone := c.a.NewLabel()
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lFlt)
			c.a.NEGQ(amd64.RAX)
			c.a.JMP(lDone)
			c.a.Bind(lFlt)
			c.a.CMPQImm(amd64.RDX, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVImm64(amd64.RCX, 1<<63)
			c.a.XORQ(amd64.RAX, amd64.RCX)
			c.a.Bind(lDone)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_BNOT:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lRestore)
			c.a.NOTQ(amd64.RAX)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_NOT:
			c.a.MOVQLoad(amd64.RAX, dagX64Tag(regBase, w.B()))
			c.a.SUBQImm(amd64.RAX, int32(tagNil))
			c.a.CMPQImm(amd64.RAX, 1)
			c.a.MOVImm32(amd64.RCX, uint32(tagFalse))
			c.a.MOVImm32(amd64.RDX, uint32(tagTrue))
			c.a.CMOVQ(amd64.BE, amd64.RCX, amd64.RDX)
			c.a.MOVQStoreImm32(dagX64Bits(regBase, w.A()), 0)
			c.a.MOVQStore(dagX64Tag(regBase, w.A()), amd64.RCX)

		case bytecode.OP_LEN:
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.a.CMPQImm(amd64.RDX, int32(tagString))
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveFast(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitStrLen))
			c.a.XORL(amd64.RDX, amd64.RDX)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)

		case bytecode.OP_EQ, bytecode.OP_EQK:
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.R8)
			if op == bytecode.OP_EQ {
				c.emitDAGLoadReg(regBase, w.B(), amd64.RCX, amd64.R9)
			} else {
				bits, tag := dagConstBitsTag(p, sc.ConstVals, w.B())
				c.a.MOVImm64(amd64.RCX, bits)
				c.a.MOVImm32(amd64.R9, uint32(tag))
			}
			lNotBothInt := c.a.NewLabel()
			lFloat := c.a.NewLabel()
			c.a.MOVQ(amd64.R10, amd64.R8)
			c.a.ORQ(amd64.R10, amd64.R9)
			c.a.JCC(amd64.NE, lNotBothInt)
			c.a.CMPQ(amd64.RAX, amd64.RCX)
			emitCondBranch(mpc, w, amd64.E)

			c.a.Bind(lNotBothInt)
			c.a.CMPQImm(amd64.R8, int32(tagFloat))
			c.a.JCC(amd64.E, lFloat)
			c.a.CMPQImm(amd64.R9, int32(tagFloat))
			c.a.JCC(amd64.E, lRestore) // mixed int/float or non-float vs float -> fallback
			lSameTag := c.a.NewLabel()
			c.a.CMPQ(amd64.R8, amd64.R9)
			c.a.JCC(amd64.E, lSameTag)
			// Different tags: bail if either could be string/frozenString pair
			c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.R8, -int32(tagFrozenString)))
			c.a.CMPQImm(amd64.R10, 1)
			c.a.JCC(amd64.BE, lRestore)
			emitBoolBranch(mpc, w, false)

			c.a.Bind(lSameTag)
			lNotEqBits := c.a.NewLabel()
			c.a.CMPQ(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotEqBits)
			emitBoolBranch(mpc, w, true)

			c.a.Bind(lNotEqBits)
			lCheckStr := c.a.NewLabel()
			c.a.CMPQImm(amd64.R8, int32(tagString))
			c.a.JCC(amd64.E, lCheckStr)
			c.a.CMPQImm(amd64.R8, int32(tagFrozenString))
			c.a.JCC(amd64.E, lRestore)
			c.a.CMPQImm(amd64.R8, int32(tagUserdata))
			c.a.JCC(amd64.E, lRestore)
			lNoEQ := c.a.NewLabel()
			c.a.CMPQImm(amd64.R8, int32(tagTable))
			c.a.JCC(amd64.NE, lNoEQ)
			for _, ref := range [...]amd64.Reg{amd64.RAX, amd64.RCX} {
				lNext := c.a.NewLabel()
				c.emitResolveSmall(ref, amd64.R10, amd64.R11)
				c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R10, jitTblMetaRef))
				c.a.TESTL(amd64.R11, amd64.R11)
				c.a.JCC(amd64.E, lNext)
				c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.R10, jitTblExtraFlags))
				c.a.TESTQImm(amd64.R10, 1<<jitTblExtraVirtualProxyBit)
				c.a.JCC(amd64.NE, lNext)
				c.a.MOVL(amd64.R10, amd64.R11)
				c.emitResolveSmall(amd64.R10, amd64.R10, amd64.R11)
				c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.R10, jitTblTMFlags))
				c.a.TESTQImm(amd64.R10, 1<<TMEq)
				c.a.JCC(amd64.E, lRestore)
				c.a.Bind(lNext)
			}
			c.a.Bind(lNoEQ)
			emitBoolBranch(mpc, w, false)

			c.a.Bind(lCheckStr)
			c.a.TESTQImm(amd64.RAX, -1<<31)
			c.a.JCC(amd64.NE, lRestore)
			c.a.TESTQImm(amd64.RCX, -1<<31)
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RDI)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrKind), uint8(gcKindShortStr))
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RCX, amd64.RSI, amd64.RDI)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrKind), uint8(gcKindShortStr))
			c.a.JCC(amd64.NE, lRestore)
			c.a.JMP(lNoEQ)

			c.a.Bind(lFloat)
			c.a.CMPQImm(amd64.R9, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVQToX(amd64.XMM0, amd64.RAX)
			c.a.MOVQToX(amd64.XMM1, amd64.RCX)
			c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
			jmpTarget := mpc + 2 + code[mpc+1].SJ()
			if w.K() {
				c.a.JCC(amd64.P, lbls[mpc+2])
				c.a.JCC(amd64.E, lbls[jmpTarget])
				c.a.JMP(lbls[mpc+2])
			} else {
				c.a.JCC(amd64.P, lbls[jmpTarget])
				c.a.JCC(amd64.E, lbls[mpc+2])
				c.a.JMP(lbls[jmpTarget])
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_LT, bytecode.OP_LE:
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.R8)
			c.emitDAGLoadReg(regBase, w.B(), amd64.RCX, amd64.R9)
			lFlt := c.a.NewLabel()
			c.a.MOVQ(amd64.R10, amd64.R8)
			c.a.ORQ(amd64.R10, amd64.R9)
			c.a.JCC(amd64.NE, lFlt)
			c.a.CMPQ(amd64.RAX, amd64.RCX)
			if op == bytecode.OP_LT {
				emitCondBranch(mpc, w, amd64.L)
			} else {
				emitCondBranch(mpc, w, amd64.LE)
			}
			c.a.Bind(lFlt)
			c.a.CMPQImm(amd64.R8, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.CMPQImm(amd64.R9, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVQToX(amd64.XMM0, amd64.RAX)
			c.a.MOVQToX(amd64.XMM1, amd64.RCX)
			c.a.UCOMISD(amd64.XMM1, amd64.XMM0) // rhs vs lhs: strict => A, non-strict => AE (NaN sets CF=1,ZF=1 => A/AE both false!)
			if op == bytecode.OP_LT {
				emitCondBranch(mpc, w, amd64.A)
			} else {
				emitCondBranch(mpc, w, amd64.AE)
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_EQI:
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			imm := int32(w.SB())
			lNotInt := c.a.NewLabel()
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lNotInt)
			c.a.CMPQImm(amd64.RAX, imm)
			emitCondBranch(mpc, w, amd64.E)
			c.a.Bind(lNotInt)
			c.a.CMPQImm(amd64.RDX, int32(tagFloat))
			c.a.JCC(amd64.E, lRestore)
			emitBoolBranch(mpc, w, false)
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			imm := int32(w.SB())
			lFlt := c.a.NewLabel()
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lFlt)
			c.a.CMPQImm(amd64.RAX, imm)
			switch op {
			case bytecode.OP_LTI:
				emitCondBranch(mpc, w, amd64.L)
			case bytecode.OP_LEI:
				emitCondBranch(mpc, w, amd64.LE)
			case bytecode.OP_GTI:
				emitCondBranch(mpc, w, amd64.G)
			case bytecode.OP_GEI:
				emitCondBranch(mpc, w, amd64.GE)
			}
			c.a.Bind(lFlt)
			c.a.CMPQImm(amd64.RDX, int32(tagFloat))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVQToX(amd64.XMM0, amd64.RAX)
			c.a.MOVImm64(amd64.RCX, math.Float64bits(float64(imm)))
			c.a.MOVQToX(amd64.XMM1, amd64.RCX)
			switch op {
			case bytecode.OP_LTI:
				c.a.UCOMISD(amd64.XMM1, amd64.XMM0)
				emitCondBranch(mpc, w, amd64.A)
			case bytecode.OP_LEI:
				c.a.UCOMISD(amd64.XMM1, amd64.XMM0)
				emitCondBranch(mpc, w, amd64.AE)
			case bytecode.OP_GTI:
				c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
				emitCondBranch(mpc, w, amd64.A)
			case bytecode.OP_GEI:
				c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
				emitCondBranch(mpc, w, amd64.AE)
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_TEST:
			c.a.MOVQLoad(amd64.RAX, dagX64Tag(regBase, w.A()))
			c.a.SUBQImm(amd64.RAX, int32(tagNil))
			c.a.CMPQImm(amd64.RAX, 1)
			jmpTarget := mpc + 2 + code[mpc+1].SJ()
			if w.K() {
				c.a.JCC(amd64.BE, lbls[mpc+2])
				c.a.JMP(lbls[jmpTarget])
			} else {
				c.a.JCC(amd64.A, lbls[mpc+2])
				c.a.JMP(lbls[jmpTarget])
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_TESTSET:
			c.a.MOVQLoad(amd64.RAX, dagX64Tag(regBase, w.B()))
			c.a.SUBQImm(amd64.RAX, int32(tagNil))
			c.a.CMPQImm(amd64.RAX, 1)
			jmpTarget := mpc + 2 + code[mpc+1].SJ()
			if w.K() {
				c.a.JCC(amd64.BE, lbls[mpc+2])
			} else {
				c.a.JCC(amd64.A, lbls[mpc+2])
			}
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.emitDAGStoreReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			c.a.JMP(lbls[jmpTarget])
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_JMP:
			c.a.JMP(lbls[mpc+1+w.SJ()])

		case bytecode.OP_SELF:
			// Copy self argument into R[a+1]. Method lookup/guard happens at the paired subCall (or coldBail).
			c.emitDAGLoadReg(regBase, w.B(), amd64.RAX, amd64.RDX)
			c.emitDAGStoreReg(regBase, w.A()+1, amd64.RAX, amd64.RDX)

		case bytecode.OP_CALL, bytecode.OP_TAILCALL:
			if plan.coldBails != nil && plan.coldBails[mpc] {
				c.a.JMP(lRestore)
				continue
			}
			if plan.assertPCs != nil && plan.assertPCs[mpc] {
				// Verify callee == ctx.assertIdx and arg0 is truthy!
				c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
				c.a.CMPQImm(amd64.RDX, int32(tagStaticNative))
				c.a.JCC(amd64.NE, lRestore)
				c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxAssertIdx))
				c.a.TESTL(amd64.RCX, amd64.RCX)
				c.a.JCC(amd64.E, lRestore)
				c.a.CMPL(amd64.RAX, amd64.RCX)
				c.a.JCC(amd64.NE, lRestore)
				c.a.MOVQLoad(amd64.RAX, dagX64Tag(regBase, w.A()+1))
				c.a.SUBQImm(amd64.RAX, int32(tagNil))
				c.a.CMPQImm(amd64.RAX, 1)
				c.a.JCC(amd64.BE, lRestore)
				continue
			}
			dsc := plan.subCalls[mpc]
			subPlan := dsc.plan
			callA := w.A()
			if dsc.isSelf {
				// Guard receiver shape (and epoch if !NoMeta) and resolve method closure if subPlan has upvalues.
				c.emitDAGLoadReg(regBase, callA+1, amd64.RAX, amd64.RDX)
				c.a.CMPQImm(amd64.RDX, int32(tagTable))
				c.a.JCC(amd64.NE, lRestore)
				c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
				c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), int32(dsc.selfFF.ShapeRef))
				c.a.JCC(amd64.NE, lRestore)
				if !dsc.selfFF.IsProtoVal {
					c.emitFixedTableSlot(amd64.RSI, int(dsc.selfFF.Slot), amd64.R10, amd64.R11)
					c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
					c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
					c.a.CMPQImm(amd64.RDX, int32(tagClosure))
					c.a.JCC(amd64.NE, lRestore)
					c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
					c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitClProtoIdx), int32(dsc.sc.MethodProtoIdx))
					c.a.JCC(amd64.NE, lRestore)
				} else {
					if !dsc.selfFF.NoMeta {
						c.a.MOVImm64(amd64.RCX, dsc.selfFF.ProtoEpoch)
						c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
						c.a.JCC(amd64.NE, lRestore)
					}
					if subPlan.nUpvals > 0 {
						// Dynamically read live method closure from s.protos[sc.MethodProtoIdx].ic[dsc.sc.ICSlot].val.
						c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxProtos))
						c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.R8, int32(sc.MethodProtoIdx)*8))
						c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.R8, jitBPIC))
						off := dsc.sc.ICSlot * jitICSize
						c.a.CMPLMemImm(amd64.BaseDisp(amd64.R8, off+jitICShapeRef), int32(dsc.selfFF.ShapeRef))
						c.a.JCC(amd64.NE, lRestore)
						c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, off+jitICKind), uint8(icProtoVal))
						c.a.JCC(amd64.NE, lRestore)
						c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, off+jitICVal))
						c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, off+jitICVal+8))
						c.a.CMPQImm(amd64.RDX, int32(tagClosure))
						c.a.JCC(amd64.NE, lRestore)
						c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
						c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitClProtoIdx), int32(dsc.sc.MethodProtoIdx))
						c.a.JCC(amd64.NE, lRestore)
					}
				}
			} else {
				// Non-self sub-call: callee closure is in optSpill[regBase + callA].
				c.emitDAGLoadReg(regBase, callA, amd64.RAX, amd64.RDX)
				c.a.CMPQImm(amd64.RDX, int32(tagClosure))
				c.a.JCC(amd64.NE, lRestore)
				c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
				c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitClProtoIdx), int32(dsc.sc.MethodProtoIdx))
				c.a.JCC(amd64.NE, lRestore)
			}
			if subPlan.nUpvals > 0 {
				c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
				c.a.TESTL(amd64.RAX, amd64.RAX)
				c.a.JCC(amd64.E, lRestore)
				c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX)
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, dagX64UVSlot1), amd64.RAX)
			}
			for sp := range subPlan.numParams {
				c.emitDAGLoadReg(regBase, callA+1+sp, amd64.RAX, amd64.RDX)
				c.emitDAGStoreReg(dsc.regBase, sp, amd64.RAX, amd64.RDX)
			}
			if dsc.isTail {
				c.emitDAGBody(subPlan, dsc.regBase, dagX64UVSlot1, lRet0, lRet1, lRestore)
			} else {
				lSubRet0 := c.a.NewLabel()
				lSubRet1 := c.a.NewLabel()
				lSubDone := c.a.NewLabel()
				c.emitDAGBody(subPlan, dsc.regBase, dagX64UVSlot1, lSubRet0, lSubRet1, lRestore)
				if subPlan.hasReturn0 {
					c.a.Bind(lSubRet0)
					if w.C() == 2 {
						c.emitDAGStoreImm(regBase, callA, 0, tagNil)
					}
					c.a.JMP(lSubDone)
				}
				if subPlan.hasReturn1 {
					c.a.Bind(lSubRet1)
					if w.C() == 2 {
						c.emitDAGStoreReg(regBase, callA, amd64.R10, amd64.R11)
					}
				}
				c.a.Bind(lSubDone)
			}

		case bytecode.OP_RETURN0:
			c.a.JMP(lRet0)

		case bytecode.OP_RETURN1:
			c.emitDAGLoadReg(regBase, w.A(), amd64.R10, amd64.R11)
			c.a.JMP(lRet1)

		case bytecode.OP_RETURN:
			if w.B() == 2 {
				c.emitDAGLoadReg(regBase, w.A(), amd64.R10, amd64.R11)
				c.a.JMP(lRet1)
			} else if w.B() == 1 {
				c.a.JMP(lRet0)
			} else {
				c.a.JMP(lRestore)
			}
		}
	}
	c.a.Bind(lbls[len(code)])
}

// emitDAGTailPreflight validates ALL SETFIELD and SETTABLE targets in plan.tailWrites
// before any mutation occurs, keeping bailout to lRestore 100% transactional.
func (c *x64Baseline) emitDAGTailPreflight(plan *dagPlan, regBase int, lRestore amd64.Label) {
	p := plan.proto
	code := p.Code
	sc := plan.sc
	for _, tw := range plan.tailWrites {
		w := code[tw.pc]
		if !tw.isTable {
			ff := tw.ff
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			c.a.CMPQImm(amd64.RDX, int32(tagTable))
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
			c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
			c.a.JCC(amd64.NE, lRestore)
			if w.A() == 0 && sc.AltShapeCount > 0 && ff.ShapeRef == sc.ShapeRef {
				allSame := true
				for ai := range int(sc.AltShapeCount) {
					if ff.AltSlots[ai] != ff.Slot {
						allSame = false
						break
					}
				}
				c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
				lPFHit := c.a.NewLabel()
				if !allSame && !ff.NoMeta {
					c.a.MOVImm32(amd64.RDI, uint32(ff.Slot))
				}
				c.a.CMPLImm(amd64.R8, int32(ff.ShapeRef))
				c.a.JCC(amd64.E, lPFHit)
				for ai := range int(sc.AltShapeCount) {
					if allSame || ff.NoMeta {
						c.a.CMPLImm(amd64.R8, int32(sc.AltShapes[ai]))
						c.a.JCC(amd64.E, lPFHit)
					} else {
						lNext := c.a.NewLabel()
						c.a.CMPLImm(amd64.R8, int32(sc.AltShapes[ai]))
						c.a.JCC(amd64.NE, lNext)
						c.a.MOVImm32(amd64.RDI, uint32(ff.AltSlots[ai]))
						c.a.JMP(lPFHit)
						c.a.Bind(lNext)
					}
				}
				c.a.JMP(lRestore)
				c.a.Bind(lPFHit)
				if !ff.NoMeta {
					if tw.forceNilEpochCheck {
						c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
						c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
						c.a.JCC(amd64.NE, lRestore)
					} else {
						lSlotOK := c.a.NewLabel()
						if allSame {
							c.emitFixedTableSlot(amd64.RSI, int(ff.Slot), amd64.R10, amd64.R11)
						} else {
							c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
						}
						c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
						c.a.JCC(amd64.NE, lSlotOK)
						if !ff.OwnNilSafe {
							c.a.JMP(lRestore)
						} else {
							c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
							c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
							c.a.JCC(amd64.NE, lRestore)
						}
						c.a.Bind(lSlotOK)
					}
				}
			} else {
				c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), int32(ff.ShapeRef))
				c.a.JCC(amd64.NE, lRestore)
				if !ff.NoMeta {
					if tw.forceNilEpochCheck {
						c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
						c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
						c.a.JCC(amd64.NE, lRestore)
					} else {
						lSlotOK := c.a.NewLabel()
						c.emitFixedTableSlot(amd64.RSI, int(ff.Slot), amd64.R10, amd64.R11)
						c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
						c.a.JCC(amd64.NE, lSlotOK)
						if !ff.OwnNilSafe {
							c.a.JMP(lRestore)
						} else {
							c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
							c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
							c.a.JCC(amd64.NE, lRestore)
						}
						c.a.Bind(lSlotOK)
					}
				}
			}
			// Check GC write barrier if RHS could be a GC object.
			if !w.K() {
				lBarOK := c.a.NewLabel()
				c.a.MOVQLoad(amd64.R9, dagX64Tag(regBase, w.C()))
				c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.R9, -int32(tagFirstGC)))
				c.a.CMPQImm(amd64.R11, int32(tagLastGC-tagFirstGC))
				c.a.JCC(amd64.A, lBarOK)
				c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
				c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
				c.a.JCC(amd64.NE, lRestore)
				c.a.Bind(lBarOK)
			} else if _, tag := dagConstBitsTag(p, sc.ConstVals, w.C()); tag >= tagFirstGC && tag <= tagLastGC {
				c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
				c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
				c.a.JCC(amd64.NE, lRestore)
			}
		} else {
			// OP_SETTABLE preflight: tbl is non-proto table, idx is int in [1, arrLen],
			// arrKind matches RHS tag, noMeta on nil slot, and !black if GC RHS.
			c.emitDAGLoadReg(regBase, w.A(), amd64.RAX, amd64.RDX)
			c.a.CMPQImm(amd64.RDX, int32(tagTable))
			c.a.JCC(amd64.NE, lRestore)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
			c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
			c.a.JCC(amd64.NE, lRestore)
			c.emitDAGLoadReg(regBase, w.B(), amd64.RDI, amd64.RCX)
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, lRestore)
			c.a.SUBQImm(amd64.RDI, 1)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
			c.a.CMPQ(amd64.RDI, amd64.RCX)
			c.a.JCC(amd64.AE, lRestore)
			if w.K() {
				_, tag := dagConstBitsTag(p, sc.ConstVals, w.C())
				c.a.MOVImm32(amd64.RDX, uint32(tag))
			} else {
				c.a.MOVQLoad(amd64.RDX, dagX64Tag(regBase, w.C()))
			}
			c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblArrKind))
			lPFBool := c.a.NewLabel()
			lPFGen := c.a.NewLabel()
			lPFOK := c.a.NewLabel()
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R9, -int32(arrInt)))
			c.a.CMPQImm(amd64.RCX, int32(tagFloat))
			c.a.JCC(amd64.A, lPFBool)
			c.a.CMPQ(amd64.RDX, amd64.RCX)
			c.a.JCC(amd64.NE, lRestore)
			c.a.JMP(lPFOK)
			c.a.Bind(lPFBool)
			c.a.CMPLImm(amd64.R9, int32(arrBool))
			c.a.JCC(amd64.NE, lPFGen)
			c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.RDX, -int32(tagFalse)))
			c.a.CMPQImm(amd64.R10, 1)
			c.a.JCC(amd64.A, lRestore)
			c.a.JMP(lPFOK)
			c.a.Bind(lPFGen)
			c.a.CMPLImm(amd64.R9, int32(arrGeneric))
			c.a.JCC(amd64.NE, lRestore)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.RCX, amd64.R8, amd64.R10)
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R8, amd64.RDI)
			if tw.requireNoMeta {
				c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
				c.a.JCC(amd64.NE, lRestore)
			} else {
				lPFMetaOK := c.a.NewLabel()
				c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, jitValTag), int32(tagNil))
				c.a.JCC(amd64.NE, lPFMetaOK)
				c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
				c.a.JCC(amd64.NE, lRestore)
				c.a.Bind(lPFMetaOK)
			}
			c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
			c.a.CMPQImm(amd64.R10, int32(tagLastGC-tagFirstGC))
			c.a.JCC(amd64.A, lPFOK)
			c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblMark))
			c.a.TESTQImm(amd64.R10, 1<<jitMarkBlackBit)
			c.a.JCC(amd64.NE, lRestore)
			c.a.Bind(lPFOK)
		}
	}
}
