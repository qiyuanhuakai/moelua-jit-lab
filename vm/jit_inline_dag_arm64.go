//go:build arm64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/arm64"
)

const (
	dagA64UVSlot0 = jitCtxOptSpill + 28*8 // depth-0 callee upvals ptr
	dagA64UVSlot1 = jitCtxOptSpill + 29*8 // depth-1 callee upvals ptr
)

func dagA64BitsOff(regBase, r int) int32 {
	return jitCtxOptSpill + int32((regBase+r)*16)
}

func dagA64TagOff(regBase, r int) int32 {
	return jitCtxOptSpill + int32((regBase+r)*16+8)
}

func (c *a64Baseline) emitDAGLoadReg(regBase, r int, bitsReg, tagReg arm64.Reg) {
	// Use LDR (not LDP) so offsets above 504 never overflow AArch64 pair immediates.
	c.a.LDR(bitsReg, a64Ctx, dagA64BitsOff(regBase, r))
	c.a.LDR(tagReg, a64Ctx, dagA64TagOff(regBase, r))
}

func (c *a64Baseline) emitDAGStoreReg(regBase, r int, bitsReg, tagReg arm64.Reg) {
	c.a.STR(bitsReg, a64Ctx, dagA64BitsOff(regBase, r))
	c.a.STR(tagReg, a64Ctx, dagA64TagOff(regBase, r))
}

func (c *a64Baseline) emitDAGStoreImm(regBase, r int, bits uint64, tag uint64) {
	if bits == 0 {
		c.a.STR(arm64.XZR, a64Ctx, dagA64BitsOff(regBase, r))
	} else {
		c.a.MOVImm64(arm64.X0, bits)
		c.a.STR(arm64.X0, a64Ctx, dagA64BitsOff(regBase, r))
	}
	if tag == 0 {
		c.a.STR(arm64.XZR, a64Ctx, dagA64TagOff(regBase, r))
	} else {
		c.a.MOVZ(arm64.X1, uint16(tag), 0)
		c.a.STR(arm64.X1, a64Ctx, dagA64TagOff(regBase, r))
	}
}

// emitInlineDAG emits a general transactional DAG inline body on ARM64.
// Entry: X7 = callee *Closure; caller regs[a+1..a+nargs] hold arguments.
func (c *a64Baseline) emitInlineDAG(ipc, a, cArg int, isTail bool, plan *dagPlan, lRestore arm64.Label) {
	if plan.nUpvals > 0 {
		c.a.LDRW(arm64.X0, arm64.X7, jitClUpvalsRef)
		c.a.CBZ(arm64.X0, lRestore)
		c.emitResolveSmall(arm64.X0, arm64.X0, arm64.X1)
		c.a.STR(arm64.X0, a64Ctx, dagA64UVSlot0)
	}
	for p := range plan.numParams {
		c.loadReg(a+1+p, arm64.X0, arm64.X1)
		c.emitDAGStoreReg(0, p, arm64.X0, arm64.X1)
	}

	lRet0 := c.a.NewLabel()
	lRet1 := c.a.NewLabel()
	c.emitDAGBody(plan, 0, dagA64UVSlot0, lRet0, lRet1, lRestore)

	if plan.hasReturn0 {
		c.a.Bind(lRet0)
		if isTail {
			c.emitReturn0()
		} else {
			if cArg == 2 {
				c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
				c.storeReg(a, arm64.XZR, arm64.X1)
			}
			c.a.B(c.pcLabels[ipc+1])
		}
	}
	if plan.hasReturn1 {
		c.a.Bind(lRet1)
		// (X14, X15) holds return value.
		if isTail {
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeReg(a, arm64.X14, arm64.X15)
			}
			c.a.B(c.pcLabels[ipc+1])
		}
	}
}

func (c *a64Baseline) emitDAGBody(plan *dagPlan, regBase int, uvSlot int32, lRet0, lRet1, lRestore arm64.Label) {
	p := plan.proto
	code := p.Code
	sc := plan.sc
	lbls := make([]arm64.Label, len(code)+1)
	for i := range lbls {
		lbls[i] = c.a.NewLabel()
	}

	emitCondBranch := func(mpc int, w bytecode.Instruction, trueCond arm64.Cond) {
		jmpTarget := mpc + 2 + code[mpc+1].SJ()
		if w.K() {
			c.a.BCond(trueCond, lbls[jmpTarget])
			c.a.B(lbls[mpc+2])
		} else {
			c.a.BCond(trueCond, lbls[mpc+2])
			c.a.B(lbls[jmpTarget])
		}
	}
	emitBoolBranch := func(mpc int, w bytecode.Instruction, res bool) {
		jmpTarget := mpc + 2 + code[mpc+1].SJ()
		if res == w.K() {
			c.a.B(lbls[jmpTarget])
		} else {
			c.a.B(lbls[mpc+2])
		}
	}
	emitLoadDAGUpval := func(uvIdx int, bitsReg, tagReg arm64.Reg) {
		c.a.LDR(arm64.X4, a64Ctx, uvSlot)
		c.a.LDRW(arm64.X4, arm64.X4, int32(uvIdx*4))
		c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
		c.a.LDRW(arm64.X5, arm64.X4, jitUvOwnerRef)
		lOpen := c.a.NewLabel()
		lDone := c.a.NewLabel()
		c.a.CBNZ(arm64.X5, lOpen)
		c.a.LDP(bitsReg, tagReg, arm64.X4, jitUvClosed)
		c.a.B(lDone)
		c.a.Bind(lOpen)
		c.a.LDRW(arm64.X6, a64Ctx, jitCtxThSelf)
		c.a.CMPW(arm64.X5, arm64.X6)
		c.a.BCond(arm64.NE, lRestore)
		c.a.LDRSW(arm64.X5, arm64.X4, jitUvStackIdx)
		c.a.ADDShift(arm64.X5, a64Stack, arm64.X5, arm64.ShiftLSL, 4)
		c.a.LDP(bitsReg, tagReg, arm64.X5, 0)
		c.a.Bind(lDone)
	}

	for mpc := 0; mpc < len(code); mpc++ {
		c.a.Bind(lbls[mpc])
		if !plan.reach[mpc] {
			continue
		}
		if plan.hasWrites && mpc == plan.tailStart {
			c.emitDAGTailPreflight(plan, regBase, lRestore)
		}
		w := code[mpc]
		op := w.Op()
		if isMMBin(op) {
			continue
		}

		switch op {
		case bytecode.OP_MOVE:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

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
			c.a.B(lbls[mpc+2])

		case bytecode.OP_GETUPVAL:
			emitLoadDAGUpval(w.B(), arm64.X0, arm64.X1)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_GETTABUP:
			ff, hasEnv := sc.CalleeFieldICs[mpc]
			if !hasEnv || ff.ShapeRef == 0 || ff.MetaICSlot < 0 {
				c.a.B(lRestore)
				continue
			}
			emitLoadDAGUpval(w.B(), arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lRestore)
			c.a.MOVImm32(arm64.X2, ff.ShapeRef)
			c.a.CMPW(arm64.X0, arm64.X2)
			c.a.BCond(arm64.NE, lRestore)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
			c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
			c.a.TBZ(arm64.X3, jitTblFlagHashBit, lRestore)
			c.a.LDRW(arm64.X3, arm64.X2, jitTblStorageRef)
			c.a.CBZ(arm64.X3, lRestore)
			c.a.TBNZ(arm64.X3, 31, lRestore)
			c.emitResolveSmall(arm64.X3, arm64.X2, arm64.X4)
			c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
			c.a.LDR(arm64.X5, arm64.X2, jitThashDictGen)
			c.a.CMP(arm64.X4, arm64.X5)
			c.a.BCond(arm64.NE, lRestore)
			c.a.LDRW(arm64.X3, arm64.X2, jitThashNodesRef)
			c.a.CBZ(arm64.X3, lRestore)
			c.emitResolveFast(arm64.X3, arm64.X2, arm64.X4)
			c.a.MOVImm64(arm64.X4, uint64(int64(ff.MetaICSlot)*int64(jitHNodeSize)))
			c.a.ADD(arm64.X2, arm64.X2, arm64.X4)
			c.a.LDP(arm64.X0, arm64.X1, arm64.X2, jitHNodeVal)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_GETFIELD:
			ff := sc.CalleeFieldICs[mpc]
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lRestore)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
			c.a.LDRW(arm64.X6, arm64.X2, jitTblShapeRef)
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
					c.a.MOVZ(arm64.X7, ff.Slot, 0)
				}
				c.a.MOVImm32(arm64.X3, ff.ShapeRef)
				c.a.CMPW(arm64.X6, arm64.X3)
				c.a.BCond(arm64.EQ, lGFHit)
				for ai := range int(sc.AltShapeCount) {
					if allSame {
						c.a.MOVImm32(arm64.X3, sc.AltShapes[ai])
						c.a.CMPW(arm64.X6, arm64.X3)
						c.a.BCond(arm64.EQ, lGFHit)
					} else {
						lNext := c.a.NewLabel()
						c.a.MOVImm32(arm64.X3, sc.AltShapes[ai])
						c.a.CMPW(arm64.X6, arm64.X3)
						c.a.BCond(arm64.NE, lNext)
						c.a.MOVZ(arm64.X7, ff.AltSlots[ai], 0)
						c.a.B(lGFHit)
						c.a.Bind(lNext)
					}
				}
				c.a.B(lGFMiss)
				c.a.Bind(lGFHit)
				if allSame {
					c.emitFixedTableSlot(arm64.X2, int(ff.Slot), arm64.X4, arm64.X5)
				} else {
					c.emitTableSlotAddr(arm64.X2, arm64.X7, arm64.X4, arm64.X5)
				}
			} else {
				c.a.MOVImm32(arm64.X3, ff.ShapeRef)
				c.a.CMPW(arm64.X6, arm64.X3)
				c.a.BCond(arm64.NE, lGFMiss)
				c.emitFixedTableSlot(arm64.X2, int(ff.Slot), arm64.X4, arm64.X5)
			}
			c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
			if !ff.NoMeta {
				lOK := c.a.NewLabel()
				c.a.CMPImm(arm64.X1, uint32(tagNil))
				c.a.BCond(arm64.NE, lOK)
				if !ff.OwnNilSafe {
					c.a.B(lRestore)
				} else {
					c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
					c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
					c.a.CMP(arm64.X4, arm64.X5)
					c.a.BCond(arm64.NE, lRestore)
				}
				c.a.Bind(lOK)
			}
			if ff.NilShapeRef != 0 {
				c.a.B(lGFDone)
				c.a.Bind(lCheckNilShape)
				c.a.MOVImm32(arm64.X3, ff.NilShapeRef)
				c.a.CMPW(arm64.X6, arm64.X3)
				c.a.BCond(arm64.NE, lRestore)
				if !ff.NoMeta {
					c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
					c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
					c.a.CMP(arm64.X4, arm64.X5)
					c.a.BCond(arm64.NE, lRestore)
				}
				c.a.MOVZ(arm64.X0, 0, 0)
				c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
			}
			c.a.Bind(lGFDone)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_GETTABLE, bytecode.OP_GETI:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lRestore)
			if op == bytecode.OP_GETI {
				c.a.MOVZ(arm64.X3, uint16(w.C()-1), 0)
			} else {
				c.emitDAGLoadReg(regBase, w.C(), arm64.X3, arm64.X4)
				c.a.CBNZ(arm64.X4, lRestore)
				c.a.SUBImm(arm64.X3, arm64.X3, 1)
			}
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
			lGTOOB := c.a.NewLabel()
			lGTDone := c.a.NewLabel()
			c.a.CMP(arm64.X3, arm64.X4)
			c.a.BCond(arm64.HS, lGTOOB)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X5, arm64.X6)
			c.a.LDRB(arm64.X6, arm64.X2, jitTblArrKind)
			lGTBool := c.a.NewLabel()
			lGTGen := c.a.NewLabel()
			c.a.SUBImm(arm64.X4, arm64.X6, uint32(arrInt))
			c.a.CMPImm(arm64.X4, uint32(tagFloat))
			c.a.BCond(arm64.HI, lGTBool)
			c.a.LDRReg(arm64.X0, arm64.X5, arm64.X3, true)
			c.a.MOV(arm64.X1, arm64.X4)
			c.a.B(lGTDone)
			c.a.Bind(lGTBool)
			c.a.CMPImm(arm64.X6, uint32(arrBool))
			c.a.BCond(arm64.NE, lGTGen)
			c.a.LDRBReg(arm64.X1, arm64.X5, arm64.X3)
			c.a.ADDImm(arm64.X1, arm64.X1, uint32(tagFalse))
			c.a.MOVZ(arm64.X0, 0, 0)
			c.a.B(lGTDone)
			c.a.Bind(lGTGen)
			c.a.CMPImm(arm64.X6, uint32(arrGeneric))
			c.a.BCond(arm64.NE, lRestore)
			c.a.ADDShift(arm64.X5, arm64.X5, arm64.X3, arm64.ShiftLSL, 4)
			c.a.LDP(arm64.X0, arm64.X1, arm64.X5, 0)
			c.a.CMPImm(arm64.X1, uint32(tagNil))
			c.a.BCond(arm64.NE, lGTDone)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
			c.a.CBNZ(arm64.X4, lRestore)
			c.a.B(lGTDone)
			c.a.Bind(lGTOOB)
			c.a.LDRB(arm64.X4, arm64.X2, jitTblFlags)
			c.branchBitSet(arm64.X4, jitTblFlagHashBit, lRestore)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
			c.a.CBNZ(arm64.X4, lRestore)
			c.a.MOVZ(arm64.X0, 0, 0)
			c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
			c.a.Bind(lGTDone)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_SETFIELD:
			ff := sc.CalleeFieldICs[mpc]
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
			if w.A() == 0 && sc.AltShapeCount > 0 && ff.ShapeRef == sc.ShapeRef {
				allSame := true
				for ai := range int(sc.AltShapeCount) {
					if ff.AltSlots[ai] != ff.Slot {
						allSame = false
						break
					}
				}
				if allSame {
					c.emitFixedTableSlot(arm64.X2, int(ff.Slot), arm64.X4, arm64.X5)
				} else {
					c.a.LDRW(arm64.X3, arm64.X2, jitTblShapeRef)
					c.a.MOVZ(arm64.X7, ff.Slot, 0)
					for ai := range int(sc.AltShapeCount) {
						c.a.MOVImm32(arm64.X5, sc.AltShapes[ai])
						c.a.CMPW(arm64.X3, arm64.X5)
						c.a.MOVZ(arm64.X5, ff.AltSlots[ai], 0)
						c.a.CSEL(arm64.X7, arm64.X5, arm64.X7, arm64.EQ)
					}
					c.emitTableSlotAddr(arm64.X2, arm64.X7, arm64.X4, arm64.X5)
				}
			} else {
				c.emitFixedTableSlot(arm64.X2, int(ff.Slot), arm64.X4, arm64.X5)
			}
			if w.K() {
				bits, tag := dagConstBitsTag(p, sc.ConstVals, w.C())
				c.a.MOVImm64(arm64.X6, bits)
				c.a.MOVZ(arm64.X7, uint16(tag), 0)
				c.a.STP(arm64.X6, arm64.X7, arm64.X4, 0)
			} else {
				c.emitDAGLoadReg(regBase, w.C(), arm64.X6, arm64.X7)
				c.a.STP(arm64.X6, arm64.X7, arm64.X4, 0)
			}

		case bytecode.OP_SETTABLE:
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
			c.emitDAGLoadReg(regBase, w.B(), arm64.X3, arm64.X4)
			c.a.SUBImm(arm64.X3, arm64.X3, 1)
			if w.K() {
				bits, tag := dagConstBitsTag(p, sc.ConstVals, w.C())
				c.a.MOVImm64(arm64.X0, bits)
				c.a.MOVZ(arm64.X1, uint16(tag), 0)
			} else {
				c.emitDAGLoadReg(regBase, w.C(), arm64.X0, arm64.X1)
			}
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X5, arm64.X6)
			c.a.LDRB(arm64.X6, arm64.X2, jitTblArrKind)
			lSTBool := c.a.NewLabel()
			lSTGen := c.a.NewLabel()
			lSTDone := c.a.NewLabel()
			c.a.SUBImm(arm64.X4, arm64.X6, uint32(arrInt))
			c.a.CMPImm(arm64.X4, uint32(tagFloat))
			c.a.BCond(arm64.HI, lSTBool)
			c.a.STRReg(arm64.X0, arm64.X5, arm64.X3, true)
			c.a.B(lSTDone)
			c.a.Bind(lSTBool)
			c.a.CMPImm(arm64.X6, uint32(arrBool))
			c.a.BCond(arm64.NE, lSTGen)
			c.a.SUBImm(arm64.X4, arm64.X1, uint32(tagFalse))
			c.a.STRBReg(arm64.X4, arm64.X5, arm64.X3)
			c.a.B(lSTDone)
			c.a.Bind(lSTGen)
			c.a.ADDShift(arm64.X5, arm64.X5, arm64.X3, arm64.ShiftLSL, 4)
			lSTNotNil := c.a.NewLabel()
			c.a.CMPImm(arm64.X1, uint32(tagNil))
			c.a.BCond(arm64.NE, lSTNotNil)
			c.a.LDRB(arm64.X4, arm64.X2, jitTblFlags)
			c.a.ORRImm(arm64.X4, arm64.X4, 1<<jitTblFlagMayHaveNilBit)
			c.a.STRB(arm64.X4, arm64.X2, jitTblFlags)
			c.a.Bind(lSTNotNil)
			c.a.STP(arm64.X0, arm64.X1, arm64.X5, 0)
			c.a.Bind(lSTDone)

		case bytecode.OP_ADDI:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			scImm := int64(w.SC())
			lFlt := c.a.NewLabel()
			lDone := c.a.NewLabel()
			c.a.CBNZ(arm64.X1, lFlt)
			if scImm >= 0 {
				c.a.ADDImm(arm64.X0, arm64.X0, uint32(scImm))
			} else {
				c.a.SUBImm(arm64.X0, arm64.X0, uint32(-scImm))
			}
			c.a.B(lDone)
			c.a.Bind(lFlt)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.FMOVToF(arm64.D0, arm64.X0)
			c.a.MOVImm64(arm64.X2, math.Float64bits(float64(scImm)))
			c.a.FMOVToF(arm64.D1, arm64.X2)
			c.a.FADD(arm64.D0, arm64.D0, arm64.D1)
			c.a.FMOVToG(arm64.X0, arm64.D0)
			c.a.Bind(lDone)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.emitDAGLoadReg(regBase, w.C(), arm64.X2, arm64.X3)
			if op == bytecode.OP_DIV {
				lLF := c.a.NewLabel()
				lLReady := c.a.NewLabel()
				c.a.CBNZ(arm64.X1, lLF)
				c.a.SCVTF(arm64.D0, arm64.X0)
				c.a.B(lLReady)
				c.a.Bind(lLF)
				c.a.CMPImm(arm64.X1, uint32(tagFloat))
				c.a.BCond(arm64.NE, lRestore)
				c.a.FMOVToF(arm64.D0, arm64.X0)
				c.a.Bind(lLReady)
				lRF := c.a.NewLabel()
				lRReady := c.a.NewLabel()
				c.a.CBNZ(arm64.X3, lRF)
				c.a.SCVTF(arm64.D1, arm64.X2)
				c.a.B(lRReady)
				c.a.Bind(lRF)
				c.a.CMPImm(arm64.X3, uint32(tagFloat))
				c.a.BCond(arm64.NE, lRestore)
				c.a.FMOVToF(arm64.D1, arm64.X2)
				c.a.Bind(lRReady)
				c.a.FDIV(arm64.D0, arm64.D0, arm64.D1)
				c.a.FMOVToG(arm64.X0, arm64.D0)
				c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
				c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)
				continue
			}
			lFlt := c.a.NewLabel()
			lDone := c.a.NewLabel()
			c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
			c.a.CBNZ(arm64.X4, lFlt)
			switch op {
			case bytecode.OP_ADD:
				c.a.ADD(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_SUB:
				c.a.SUB(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_MUL:
				c.a.MUL(arm64.X0, arm64.X0, arm64.X2)
			}
			c.a.B(lDone)
			c.a.Bind(lFlt)
			lLF := c.a.NewLabel()
			lLReady := c.a.NewLabel()
			c.a.CBNZ(arm64.X1, lLF)
			c.a.SCVTF(arm64.D0, arm64.X0)
			c.a.B(lLReady)
			c.a.Bind(lLF)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.FMOVToF(arm64.D0, arm64.X0)
			c.a.Bind(lLReady)
			lRF := c.a.NewLabel()
			lRReady := c.a.NewLabel()
			c.a.CBNZ(arm64.X3, lRF)
			c.a.SCVTF(arm64.D1, arm64.X2)
			c.a.B(lRReady)
			c.a.Bind(lRF)
			c.a.CMPImm(arm64.X3, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.FMOVToF(arm64.D1, arm64.X2)
			c.a.Bind(lRReady)
			switch op {
			case bytecode.OP_ADD:
				c.a.FADD(arm64.D0, arm64.D0, arm64.D1)
			case bytecode.OP_SUB:
				c.a.FSUB(arm64.D0, arm64.D0, arm64.D1)
			case bytecode.OP_MUL:
				c.a.FMUL(arm64.D0, arm64.D0, arm64.D1)
			}
			c.a.FMOVToG(arm64.X0, arm64.D0)
			c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
			c.a.Bind(lDone)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			k := p.Consts[w.C()]
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			if k.Kind == bytecode.ConstInt && op != bytecode.OP_DIVK {
				lFlt := c.a.NewLabel()
				lDone := c.a.NewLabel()
				c.a.CBNZ(arm64.X1, lFlt)
				c.a.MOVImm64(arm64.X2, uint64(k.Int))
				switch op {
				case bytecode.OP_ADDK:
					c.a.ADD(arm64.X0, arm64.X0, arm64.X2)
				case bytecode.OP_SUBK:
					c.a.SUB(arm64.X0, arm64.X0, arm64.X2)
				case bytecode.OP_MULK:
					c.a.MUL(arm64.X0, arm64.X0, arm64.X2)
				}
				c.a.B(lDone)
				c.a.Bind(lFlt)
				c.a.CMPImm(arm64.X1, uint32(tagFloat))
				c.a.BCond(arm64.NE, lRestore)
				c.a.FMOVToF(arm64.D0, arm64.X0)
				c.a.MOVImm64(arm64.X2, math.Float64bits(float64(k.Int)))
				c.a.FMOVToF(arm64.D1, arm64.X2)
				switch op {
				case bytecode.OP_ADDK:
					c.a.FADD(arm64.D0, arm64.D0, arm64.D1)
				case bytecode.OP_SUBK:
					c.a.FSUB(arm64.D0, arm64.D0, arm64.D1)
				case bytecode.OP_MULK:
					c.a.FMUL(arm64.D0, arm64.D0, arm64.D1)
				}
				c.a.FMOVToG(arm64.X0, arm64.D0)
				c.a.Bind(lDone)
				c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)
			} else {
				kf := k.Float
				if k.Kind == bytecode.ConstInt {
					kf = float64(k.Int)
				}
				lLF := c.a.NewLabel()
				lReady := c.a.NewLabel()
				c.a.CBNZ(arm64.X1, lLF)
				c.a.SCVTF(arm64.D0, arm64.X0)
				c.a.B(lReady)
				c.a.Bind(lLF)
				c.a.CMPImm(arm64.X1, uint32(tagFloat))
				c.a.BCond(arm64.NE, lRestore)
				c.a.FMOVToF(arm64.D0, arm64.X0)
				c.a.Bind(lReady)
				c.a.MOVImm64(arm64.X2, math.Float64bits(kf))
				c.a.FMOVToF(arm64.D1, arm64.X2)
				switch op {
				case bytecode.OP_ADDK:
					c.a.FADD(arm64.D0, arm64.D0, arm64.D1)
				case bytecode.OP_SUBK:
					c.a.FSUB(arm64.D0, arm64.D0, arm64.D1)
				case bytecode.OP_MULK:
					c.a.FMUL(arm64.D0, arm64.D0, arm64.D1)
				case bytecode.OP_DIVK:
					c.a.FDIV(arm64.D0, arm64.D0, arm64.D1)
				}
				c.a.FMOVToG(arm64.X0, arm64.D0)
				c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
				c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)
			}

		case bytecode.OP_MODK:
			k := p.Consts[w.C()].Int
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CBNZ(arm64.X1, lRestore)
			c.emitIntFloorModPosConstTo(arm64.X0, arm64.X0, arm64.X2, arm64.X3, k)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.XZR)

		case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CBNZ(arm64.X1, lRestore)
			c.emitDAGLoadReg(regBase, w.C(), arm64.X2, arm64.X3)
			c.a.CBNZ(arm64.X3, lRestore)
			switch op {
			case bytecode.OP_BAND:
				c.a.AND(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_BOR:
				c.a.ORR(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_BXOR:
				c.a.EOR(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_SHL:
				c.emitLuaShift(arm64.X5, arm64.X0, arm64.X2, true)
				c.a.MOV(arm64.X0, arm64.X5)
			case bytecode.OP_SHR:
				c.emitLuaShift(arm64.X5, arm64.X0, arm64.X2, false)
				c.a.MOV(arm64.X0, arm64.X5)
			}
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.XZR)

		case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
			k := p.Consts[w.C()].Int
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CBNZ(arm64.X1, lRestore)
			c.a.MOVImm64(arm64.X2, uint64(k))
			switch op {
			case bytecode.OP_BANDK:
				c.a.AND(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_BORK:
				c.a.ORR(arm64.X0, arm64.X0, arm64.X2)
			case bytecode.OP_BXORK:
				c.a.EOR(arm64.X0, arm64.X0, arm64.X2)
			}
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.XZR)

		case bytecode.OP_SHLI, bytecode.OP_SHRI:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CBNZ(arm64.X1, lRestore)
			c.a.MOVImm64(arm64.X2, uint64(int64(w.SC())))
			if op == bytecode.OP_SHLI {
				c.emitLuaShift(arm64.X5, arm64.X2, arm64.X0, true)
			} else {
				c.emitLuaShift(arm64.X5, arm64.X0, arm64.X2, false)
			}
			c.emitDAGStoreReg(regBase, w.A(), arm64.X5, arm64.XZR)

		case bytecode.OP_UNM:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			lFlt := c.a.NewLabel()
			lDone := c.a.NewLabel()
			c.a.CBNZ(arm64.X1, lFlt)
			c.a.NEG(arm64.X0, arm64.X0)
			c.a.B(lDone)
			c.a.Bind(lFlt)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.MOVImm64(arm64.X2, 1<<63)
			c.a.EOR(arm64.X0, arm64.X0, arm64.X2)
			c.a.Bind(lDone)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)

		case bytecode.OP_BNOT:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CBNZ(arm64.X1, lRestore)
			c.a.MVN(arm64.X0, arm64.X0)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.XZR)

		case bytecode.OP_NOT:
			c.a.LDR(arm64.X0, a64Ctx, dagA64TagOff(regBase, w.B()))
			c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
			c.a.CMPImm(arm64.X0, 1)
			c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
			c.a.MOVZ(arm64.X2, uint16(tagTrue), 0)
			c.a.CSEL(arm64.X1, arm64.X2, arm64.X1, arm64.LS)
			c.emitDAGStoreReg(regBase, w.A(), arm64.XZR, arm64.X1)

		case bytecode.OP_LEN:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagString))
			c.a.BCond(arm64.NE, lRestore)
			c.emitResolveFast(arm64.X0, arm64.X2, arm64.X3)
			c.a.LDR(arm64.X0, arm64.X2, jitStrLen)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.XZR)

		case bytecode.OP_EQ, bytecode.OP_EQK:
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			if op == bytecode.OP_EQ {
				c.emitDAGLoadReg(regBase, w.B(), arm64.X2, arm64.X3)
			} else {
				bits, tag := dagConstBitsTag(p, sc.ConstVals, w.B())
				c.a.MOVImm64(arm64.X2, bits)
				c.a.MOVZ(arm64.X3, uint16(tag), 0)
			}
			lNotBothInt := c.a.NewLabel()
			lFloat := c.a.NewLabel()
			c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
			c.a.CBNZ(arm64.X4, lNotBothInt)
			c.a.CMP(arm64.X0, arm64.X2)
			emitCondBranch(mpc, w, arm64.EQ)

			c.a.Bind(lNotBothInt)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lFloat)
			c.a.CMPImm(arm64.X3, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lRestore)
			lSameTag := c.a.NewLabel()
			c.a.CMP(arm64.X1, arm64.X3)
			c.a.BCond(arm64.EQ, lSameTag)
			c.a.SUBImm(arm64.X4, arm64.X1, uint32(tagFrozenString))
			c.a.CMPImm(arm64.X4, 1)
			c.a.BCond(arm64.LS, lRestore)
			emitBoolBranch(mpc, w, false)

			c.a.Bind(lSameTag)
			lNotEqBits := c.a.NewLabel()
			c.a.CMP(arm64.X0, arm64.X2)
			c.a.BCond(arm64.NE, lNotEqBits)
			emitBoolBranch(mpc, w, true)

			c.a.Bind(lNotEqBits)
			lCheckStr := c.a.NewLabel()
			c.a.CMPImm(arm64.X1, uint32(tagString))
			c.a.BCond(arm64.EQ, lCheckStr)
			c.a.CMPImm(arm64.X1, uint32(tagFrozenString))
			c.a.BCond(arm64.EQ, lRestore)
			c.a.CMPImm(arm64.X1, uint32(tagUserdata))
			c.a.BCond(arm64.EQ, lRestore)
			lNoEQ := c.a.NewLabel()
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lNoEQ)
			for _, ref := range [...]arm64.Reg{arm64.X0, arm64.X2} {
				lNext := c.a.NewLabel()
				c.emitResolveSmall(ref, arm64.X4, arm64.X5)
				c.a.LDRW(arm64.X5, arm64.X4, jitTblMetaRef)
				c.a.CBZ(arm64.X5, lNext)
				c.a.LDRB(arm64.X4, arm64.X4, jitTblExtraFlags)
				c.a.TBNZ(arm64.X4, jitTblExtraVirtualProxyBit, lNext)
				c.a.MOV(arm64.X4, arm64.X5)
				c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
				c.a.LDRB(arm64.X4, arm64.X4, jitTblTMFlags)
				c.a.TBZ(arm64.X4, jitTMEqBit, lRestore)
				c.a.Bind(lNext)
			}
			c.a.Bind(lNoEQ)
			emitBoolBranch(mpc, w, false)

			c.a.Bind(lCheckStr)
			c.a.TBNZ(arm64.X0, 31, lRestore)
			c.a.TBNZ(arm64.X2, 31, lRestore)
			c.emitResolveSmall(arm64.X0, arm64.X4, arm64.X5)
			c.a.LDRB(arm64.X4, arm64.X4, jitStrKind)
			c.a.CMPImm(arm64.X4, uint32(gcKindShortStr))
			c.a.BCond(arm64.NE, lRestore)
			c.emitResolveSmall(arm64.X2, arm64.X4, arm64.X5)
			c.a.LDRB(arm64.X4, arm64.X4, jitStrKind)
			c.a.CMPImm(arm64.X4, uint32(gcKindShortStr))
			c.a.BCond(arm64.NE, lRestore)
			c.a.B(lNoEQ)

			c.a.Bind(lFloat)
			c.a.CMPImm(arm64.X3, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.FMOVToF(arm64.D0, arm64.X0)
			c.a.FMOVToF(arm64.D1, arm64.X2)
			c.a.FCMP(arm64.D0, arm64.D1)
			emitCondBranch(mpc, w, arm64.EQ) // ARM64 FCMP EQ is false on NaN!
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_LT, bytecode.OP_LE:
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			c.emitDAGLoadReg(regBase, w.B(), arm64.X2, arm64.X3)
			lFlt := c.a.NewLabel()
			c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
			c.a.CBNZ(arm64.X4, lFlt)
			c.a.CMP(arm64.X0, arm64.X2)
			if op == bytecode.OP_LT {
				emitCondBranch(mpc, w, arm64.LT)
			} else {
				emitCondBranch(mpc, w, arm64.LE)
			}
			c.a.Bind(lFlt)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.CMPImm(arm64.X3, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.FMOVToF(arm64.D0, arm64.X0)
			c.a.FMOVToF(arm64.D1, arm64.X2)
			c.a.FCMP(arm64.D0, arm64.D1)
			if op == bytecode.OP_LT {
				emitCondBranch(mpc, w, arm64.MI) // MI: N=1 (true iff D0 < D1, false on NaN)
			} else {
				emitCondBranch(mpc, w, arm64.LS) // LS: C=0 || Z=1 (true iff D0 <= D1, false on NaN)
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_EQI:
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			imm := int64(w.SB())
			lNotInt := c.a.NewLabel()
			c.a.CBNZ(arm64.X1, lNotInt)
			if imm >= 0 {
				c.a.CMPImm(arm64.X0, uint32(imm))
			} else {
				c.a.CMNImm(arm64.X0, uint32(-imm))
			}
			emitCondBranch(mpc, w, arm64.EQ)
			c.a.Bind(lNotInt)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lRestore)
			emitBoolBranch(mpc, w, false)
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			imm := int64(w.SB())
			lFlt := c.a.NewLabel()
			c.a.CBNZ(arm64.X1, lFlt)
			if imm >= 0 {
				c.a.CMPImm(arm64.X0, uint32(imm))
			} else {
				c.a.CMNImm(arm64.X0, uint32(-imm))
			}
			switch op {
			case bytecode.OP_LTI:
				emitCondBranch(mpc, w, arm64.LT)
			case bytecode.OP_LEI:
				emitCondBranch(mpc, w, arm64.LE)
			case bytecode.OP_GTI:
				emitCondBranch(mpc, w, arm64.GT)
			case bytecode.OP_GEI:
				emitCondBranch(mpc, w, arm64.GE)
			}
			c.a.Bind(lFlt)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, lRestore)
			c.a.FMOVToF(arm64.D0, arm64.X0)
			c.a.MOVImm64(arm64.X2, math.Float64bits(float64(imm)))
			c.a.FMOVToF(arm64.D1, arm64.X2)
			c.a.FCMP(arm64.D0, arm64.D1)
			switch op {
			case bytecode.OP_LTI:
				emitCondBranch(mpc, w, arm64.MI)
			case bytecode.OP_LEI:
				emitCondBranch(mpc, w, arm64.LS)
			case bytecode.OP_GTI:
				emitCondBranch(mpc, w, arm64.GT) // ARM64 FCMP GT: Z=0 && N=V (false on NaN!)
			case bytecode.OP_GEI:
				emitCondBranch(mpc, w, arm64.GE) // ARM64 FCMP GE: N=V (false on NaN!)
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_TEST:
			c.a.LDR(arm64.X0, a64Ctx, dagA64TagOff(regBase, w.A()))
			c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
			c.a.CMPImm(arm64.X0, 1)
			jmpTarget := mpc + 2 + code[mpc+1].SJ()
			if w.K() {
				c.a.BCond(arm64.LS, lbls[mpc+2])
				c.a.B(lbls[jmpTarget])
			} else {
				c.a.BCond(arm64.HI, lbls[mpc+2])
				c.a.B(lbls[jmpTarget])
			}
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_TESTSET:
			c.a.LDR(arm64.X0, a64Ctx, dagA64TagOff(regBase, w.B()))
			c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
			c.a.CMPImm(arm64.X0, 1)
			jmpTarget := mpc + 2 + code[mpc+1].SJ()
			if w.K() {
				c.a.BCond(arm64.LS, lbls[mpc+2])
			} else {
				c.a.BCond(arm64.HI, lbls[mpc+2])
			}
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.emitDAGStoreReg(regBase, w.A(), arm64.X0, arm64.X1)
			c.a.B(lbls[jmpTarget])
			mpc++ // consumed fused OP_JMP

		case bytecode.OP_JMP:
			c.a.B(lbls[mpc+1+w.SJ()])

		case bytecode.OP_SELF:
			c.emitDAGLoadReg(regBase, w.B(), arm64.X0, arm64.X1)
			c.emitDAGStoreReg(regBase, w.A()+1, arm64.X0, arm64.X1)

		case bytecode.OP_CALL, bytecode.OP_TAILCALL:
			if plan.coldBails != nil && plan.coldBails[mpc] {
				c.a.B(lRestore)
				continue
			}
			if plan.assertPCs != nil && plan.assertPCs[mpc] {
				c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
				c.a.CMPImm(arm64.X1, uint32(tagStaticNative))
				c.a.BCond(arm64.NE, lRestore)
				c.a.LDRW(arm64.X2, a64Ctx, jitCtxAssertIdx)
				c.a.CBZ(arm64.X2, lRestore)
				c.a.CMPW(arm64.X0, arm64.X2)
				c.a.BCond(arm64.NE, lRestore)
				c.a.LDR(arm64.X0, a64Ctx, dagA64TagOff(regBase, w.A()+1))
				c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
				c.a.CMPImm(arm64.X0, 1)
				c.a.BCond(arm64.LS, lRestore)
				continue
			}
			dsc := plan.subCalls[mpc]
			subPlan := dsc.plan
			callA := w.A()
			if dsc.isSelf {
				c.emitDAGLoadReg(regBase, callA+1, arm64.X0, arm64.X1)
				c.a.CMPImm(arm64.X1, uint32(tagTable))
				c.a.BCond(arm64.NE, lRestore)
				c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
				c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
				c.a.MOVImm32(arm64.X5, dsc.selfFF.ShapeRef)
				c.a.CMPW(arm64.X4, arm64.X5)
				c.a.BCond(arm64.NE, lRestore)
				if !dsc.selfFF.IsProtoVal {
					c.emitFixedTableSlot(arm64.X2, int(dsc.selfFF.Slot), arm64.X4, arm64.X5)
					c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
					c.a.CMPImm(arm64.X1, uint32(tagClosure))
					c.a.BCond(arm64.NE, lRestore)
					c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X3)
					c.a.LDRW(arm64.X4, arm64.X7, jitClProtoIdx)
					c.a.MOVImm32(arm64.X5, dsc.sc.MethodProtoIdx)
					c.a.CMPW(arm64.X4, arm64.X5)
					c.a.BCond(arm64.NE, lRestore)
				} else {
					if !dsc.selfFF.NoMeta {
						c.a.MOVImm64(arm64.X4, dsc.selfFF.ProtoEpoch)
						c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
						c.a.CMP(arm64.X4, arm64.X5)
						c.a.BCond(arm64.NE, lRestore)
					}
					if subPlan.nUpvals > 0 {
						c.a.LDR(arm64.X4, a64Ctx, jitCtxProtos)
						c.a.MOVImm32(arm64.X5, sc.MethodProtoIdx)
						c.a.LDRReg(arm64.X4, arm64.X4, arm64.X5, true)
						c.a.LDR(arm64.X4, arm64.X4, jitBPIC)
						c.a.MOVImm64(arm64.X5, uint64(int64(dsc.sc.ICSlot)*int64(jitICSize)))
						c.a.ADD(arm64.X4, arm64.X4, arm64.X5)
						c.a.LDRW(arm64.X5, arm64.X4, jitICShapeRef)
						c.a.MOVImm32(arm64.X6, dsc.selfFF.ShapeRef)
						c.a.CMPW(arm64.X5, arm64.X6)
						c.a.BCond(arm64.NE, lRestore)
						c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
						c.a.CMPImm(arm64.X5, uint32(icProtoVal))
						c.a.BCond(arm64.NE, lRestore)
						c.a.LDP(arm64.X0, arm64.X1, arm64.X4, jitICVal)
						c.a.CMPImm(arm64.X1, uint32(tagClosure))
						c.a.BCond(arm64.NE, lRestore)
						c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X3)
						c.a.LDRW(arm64.X4, arm64.X7, jitClProtoIdx)
						c.a.MOVImm32(arm64.X5, dsc.sc.MethodProtoIdx)
						c.a.CMPW(arm64.X4, arm64.X5)
						c.a.BCond(arm64.NE, lRestore)
					}
				}
			} else {
				c.emitDAGLoadReg(regBase, callA, arm64.X0, arm64.X1)
				c.a.CMPImm(arm64.X1, uint32(tagClosure))
				c.a.BCond(arm64.NE, lRestore)
				c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X3)
				c.a.LDRW(arm64.X4, arm64.X7, jitClProtoIdx)
				c.a.MOVImm32(arm64.X5, dsc.sc.MethodProtoIdx)
				c.a.CMPW(arm64.X4, arm64.X5)
				c.a.BCond(arm64.NE, lRestore)
			}
			if subPlan.nUpvals > 0 {
				c.a.LDRW(arm64.X0, arm64.X7, jitClUpvalsRef)
				c.a.CBZ(arm64.X0, lRestore)
				c.emitResolveSmall(arm64.X0, arm64.X0, arm64.X1)
				c.a.STR(arm64.X0, a64Ctx, dagA64UVSlot1)
			}
			for sp := range subPlan.numParams {
				c.emitDAGLoadReg(regBase, callA+1+sp, arm64.X0, arm64.X1)
				c.emitDAGStoreReg(dsc.regBase, sp, arm64.X0, arm64.X1)
			}
			if dsc.isTail {
				c.emitDAGBody(subPlan, dsc.regBase, dagA64UVSlot1, lRet0, lRet1, lRestore)
			} else {
				lSubRet0 := c.a.NewLabel()
				lSubRet1 := c.a.NewLabel()
				lSubDone := c.a.NewLabel()
				c.emitDAGBody(subPlan, dsc.regBase, dagA64UVSlot1, lSubRet0, lSubRet1, lRestore)
				if subPlan.hasReturn0 {
					c.a.Bind(lSubRet0)
					if w.C() == 2 {
						c.emitDAGStoreImm(regBase, callA, 0, tagNil)
					}
					c.a.B(lSubDone)
				}
				if subPlan.hasReturn1 {
					c.a.Bind(lSubRet1)
					if w.C() == 2 {
						c.emitDAGStoreReg(regBase, callA, arm64.X14, arm64.X15)
					}
				}
				c.a.Bind(lSubDone)
			}

		case bytecode.OP_RETURN0:
			c.a.B(lRet0)

		case bytecode.OP_RETURN1:
			c.emitDAGLoadReg(regBase, w.A(), arm64.X14, arm64.X15)
			c.a.B(lRet1)

		case bytecode.OP_RETURN:
			if w.B() == 2 {
				c.emitDAGLoadReg(regBase, w.A(), arm64.X14, arm64.X15)
				c.a.B(lRet1)
			} else if w.B() == 1 {
				c.a.B(lRet0)
			} else {
				c.a.B(lRestore)
			}
		}
	}
	c.a.Bind(lbls[len(code)])
}

func (c *a64Baseline) emitDAGTailPreflight(plan *dagPlan, regBase int, lRestore arm64.Label) {
	p := plan.proto
	code := p.Code
	sc := plan.sc
	for _, tw := range plan.tailWrites {
		w := code[tw.pc]
		if !tw.isTable {
			ff := tw.ff
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lRestore)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
			c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
			c.branchBitSet(arm64.X3, jitTblFlagIsProtoBit, lRestore)
			c.a.LDRW(arm64.X3, arm64.X2, jitTblShapeRef)
			if w.A() == 0 && sc.AltShapeCount > 0 && ff.ShapeRef == sc.ShapeRef {
				allSame := true
				for ai := range int(sc.AltShapeCount) {
					if ff.AltSlots[ai] != ff.Slot {
						allSame = false
						break
					}
				}
				lPFHit := c.a.NewLabel()
				if !allSame && !ff.NoMeta {
					c.a.MOVZ(arm64.X7, ff.Slot, 0)
				}
				c.a.MOVImm32(arm64.X4, ff.ShapeRef)
				c.a.CMPW(arm64.X3, arm64.X4)
				c.a.BCond(arm64.EQ, lPFHit)
				for ai := range int(sc.AltShapeCount) {
					if allSame || ff.NoMeta {
						c.a.MOVImm32(arm64.X4, sc.AltShapes[ai])
						c.a.CMPW(arm64.X3, arm64.X4)
						c.a.BCond(arm64.EQ, lPFHit)
					} else {
						lNext := c.a.NewLabel()
						c.a.MOVImm32(arm64.X4, sc.AltShapes[ai])
						c.a.CMPW(arm64.X3, arm64.X4)
						c.a.BCond(arm64.NE, lNext)
						c.a.MOVZ(arm64.X7, ff.AltSlots[ai], 0)
						c.a.B(lPFHit)
						c.a.Bind(lNext)
					}
				}
				c.a.B(lRestore)
				c.a.Bind(lPFHit)
				if !ff.NoMeta {
					if tw.forceNilEpochCheck {
						c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
						c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
						c.a.CMP(arm64.X4, arm64.X5)
						c.a.BCond(arm64.NE, lRestore)
					} else {
						lSlotOK := c.a.NewLabel()
						if allSame {
							c.emitFixedTableSlot(arm64.X2, int(ff.Slot), arm64.X4, arm64.X5)
						} else {
							c.emitTableSlotAddr(arm64.X2, arm64.X7, arm64.X4, arm64.X5)
						}
						c.a.LDR(arm64.X6, arm64.X4, jitValTag)
						c.a.CMPImm(arm64.X6, uint32(tagNil))
						c.a.BCond(arm64.NE, lSlotOK)
						if !ff.OwnNilSafe {
							c.a.B(lRestore)
						} else {
							c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
							c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
							c.a.CMP(arm64.X4, arm64.X5)
							c.a.BCond(arm64.NE, lRestore)
						}
						c.a.Bind(lSlotOK)
					}
				}
			} else {
				c.a.MOVImm32(arm64.X4, ff.ShapeRef)
				c.a.CMPW(arm64.X3, arm64.X4)
				c.a.BCond(arm64.NE, lRestore)
				if !ff.NoMeta {
					if tw.forceNilEpochCheck {
						c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
						c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
						c.a.CMP(arm64.X4, arm64.X5)
						c.a.BCond(arm64.NE, lRestore)
					} else {
						lSlotOK := c.a.NewLabel()
						c.emitFixedTableSlot(arm64.X2, int(ff.Slot), arm64.X4, arm64.X5)
						c.a.LDR(arm64.X6, arm64.X4, jitValTag)
						c.a.CMPImm(arm64.X6, uint32(tagNil))
						c.a.BCond(arm64.NE, lSlotOK)
						if !ff.OwnNilSafe {
							c.a.B(lRestore)
						} else {
							c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
							c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
							c.a.CMP(arm64.X4, arm64.X5)
							c.a.BCond(arm64.NE, lRestore)
						}
						c.a.Bind(lSlotOK)
					}
				}
			}
			if !w.K() {
				lBarOK := c.a.NewLabel()
				c.a.LDR(arm64.X6, a64Ctx, dagA64TagOff(regBase, w.C()))
				c.a.SUBImm(arm64.X7, arm64.X6, uint32(tagFirstGC))
				c.a.CMPImm(arm64.X7, uint32(tagLastGC-tagFirstGC))
				c.a.BCond(arm64.HI, lBarOK)
				c.a.LDRB(arm64.X7, arm64.X2, jitTblMark)
				c.branchBitSet(arm64.X7, jitMarkBlackBit, lRestore)
				c.a.Bind(lBarOK)
			} else if _, tag := dagConstBitsTag(p, sc.ConstVals, w.C()); tag >= tagFirstGC && tag <= tagLastGC {
				c.a.LDRB(arm64.X7, arm64.X2, jitTblMark)
				c.branchBitSet(arm64.X7, jitMarkBlackBit, lRestore)
			}
		} else {
			c.emitDAGLoadReg(regBase, w.A(), arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lRestore)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
			c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
			c.branchBitSet(arm64.X3, jitTblFlagIsProtoBit, lRestore)
			c.emitDAGLoadReg(regBase, w.B(), arm64.X3, arm64.X4)
			c.a.CBNZ(arm64.X4, lRestore)
			c.a.SUBImm(arm64.X3, arm64.X3, 1)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
			c.a.CMP(arm64.X3, arm64.X4)
			c.a.BCond(arm64.HS, lRestore)
			if w.K() {
				_, tag := dagConstBitsTag(p, sc.ConstVals, w.C())
				c.a.MOVZ(arm64.X1, uint16(tag), 0)
			} else {
				c.a.LDR(arm64.X1, a64Ctx, dagA64TagOff(regBase, w.C()))
			}
			c.a.LDRB(arm64.X6, arm64.X2, jitTblArrKind)
			lPFBool := c.a.NewLabel()
			lPFGen := c.a.NewLabel()
			lPFOK := c.a.NewLabel()
			c.a.SUBImm(arm64.X4, arm64.X6, uint32(arrInt))
			c.a.CMPImm(arm64.X4, uint32(tagFloat))
			c.a.BCond(arm64.HI, lPFBool)
			c.a.CMP(arm64.X1, arm64.X4)
			c.a.BCond(arm64.NE, lRestore)
			c.a.B(lPFOK)
			c.a.Bind(lPFBool)
			c.a.CMPImm(arm64.X6, uint32(arrBool))
			c.a.BCond(arm64.NE, lPFGen)
			c.a.SUBImm(arm64.X4, arm64.X1, uint32(tagFalse))
			c.a.CMPImm(arm64.X4, 1)
			c.a.BCond(arm64.HI, lRestore)
			c.a.B(lPFOK)
			c.a.Bind(lPFGen)
			c.a.CMPImm(arm64.X6, uint32(arrGeneric))
			c.a.BCond(arm64.NE, lRestore)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X5, arm64.X7)
			c.a.ADDShift(arm64.X5, arm64.X5, arm64.X3, arm64.ShiftLSL, 4)
			if tw.requireNoMeta {
				c.a.LDRW(arm64.X7, arm64.X2, jitTblMetaRef)
				c.a.CBNZ(arm64.X7, lRestore)
			} else {
				lPFMetaOK := c.a.NewLabel()
				c.a.LDR(arm64.X7, arm64.X5, jitValTag)
				c.a.CMPImm(arm64.X7, uint32(tagNil))
				c.a.BCond(arm64.NE, lPFMetaOK)
				c.a.LDRW(arm64.X7, arm64.X2, jitTblMetaRef)
				c.a.CBNZ(arm64.X7, lRestore)
				c.a.Bind(lPFMetaOK)
			}
			c.a.SUBImm(arm64.X7, arm64.X1, uint32(tagFirstGC))
			c.a.CMPImm(arm64.X7, uint32(tagLastGC-tagFirstGC))
			c.a.BCond(arm64.HI, lPFOK)
			c.a.LDRB(arm64.X7, arm64.X2, jitTblMark)
			c.branchBitSet(arm64.X7, jitMarkBlackBit, lRestore)
			c.a.Bind(lPFOK)
		}
	}
}
