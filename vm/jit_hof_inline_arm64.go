//go:build arm64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/arm64"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// emitHOFCall emits a transactional pre-closure fast path for a verified
// OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL higher-order slice loop site on ARM64.
// Placed immediately BEFORE normal emitGetField(selfPC, w, true).
func (c *a64Baseline) emitHOFCall(ipc int, w bytecode.Instruction, hof *ir.HOFCall) {
	a := w.A()
	recvReg := w.B()
	callPC := hof.CallPC

	lMiss := c.a.NewLabel()
	lEmpty := c.a.NewLabel()

	if c.hasSelfCall {
		c.a.LDR(arm64.X4, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X4, lMiss)
	}

	// If OP_TAILCALL had K=1, ensure no TBC var or open upval lives in this frame (>= base).
	if hof.IsTail && hof.CloseUpvals {
		lNoClose := c.a.NewLabel()
		c.a.LDR(arm64.X0, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X1, a64Ctx, jitCtxBase)
		c.a.LDRSW(arm64.X2, arm64.X0, jitThTBCList)
		c.a.CMP(arm64.X2, arm64.X1)
		c.a.BCond(arm64.GE, lMiss)
		c.a.LDRW(arm64.X3, arm64.X0, jitThOpenUpval)
		c.a.CBZ(arm64.X3, lNoClose)
		c.emitResolveSmall(arm64.X3, arm64.X3, arm64.X2)
		c.a.LDRSW(arm64.X2, arm64.X3, jitUvStackIdx)
		c.a.CMP(arm64.X2, arm64.X1)
		c.a.BCond(arm64.GE, lMiss)
		c.a.Bind(lNoClose)
	}

	// Load receiver table and guard tagTable.
	c.loadReg(recvReg, arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lMiss)
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4) // X2 = outer or slice *Table

	// Optional 1-hop delegator: outer.InnerSlot -> slice *Table in X2.
	if hof.HasDelegator {
		lHaveSlice := c.a.NewLabel()
		c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
		outerLbls := make([]arm64.Label, hof.OuterCount)
		for i := range int(hof.OuterCount) {
			outerLbls[i] = c.a.NewLabel()
			c.a.MOVImm32(arm64.X5, hof.OuterShapes[i].ShapeRef)
			c.a.CMPW(arm64.X4, arm64.X5)
			c.a.BCond(arm64.EQ, outerLbls[i])
		}
		c.a.B(lMiss)
		for i := range int(hof.OuterCount) {
			os := hof.OuterShapes[i]
			c.a.Bind(outerLbls[i])
			if !os.NoMeta {
				c.a.MOVImm64(arm64.X4, hof.OuterEpoch)
				c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
				c.a.CMP(arm64.X4, arm64.X5)
				c.a.BCond(arm64.NE, lMiss)
			}
			c.emitFixedTableSlot(arm64.X2, int(os.InnerSlot), arm64.X4, arm64.X5)
			c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lMiss)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
			if i+1 < int(hof.OuterCount) {
				c.a.B(lHaveSlice)
			}
		}
		c.a.Bind(lHaveSlice)
	}

	// Match slice *Table (X2) against up to 4 slice shapes.
	var lScan arm64.Label
	if hof.Kind == ir.HOFHasSomeEq {
		lScan = c.a.NewLabel()
	}
	c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
	sliceLbls := make([]arm64.Label, hof.SliceCount)
	for i := range int(hof.SliceCount) {
		sliceLbls[i] = c.a.NewLabel()
		c.a.MOVImm32(arm64.X5, hof.SliceShapes[i].ShapeRef)
		c.a.CMPW(arm64.X4, arm64.X5)
		c.a.BCond(arm64.EQ, sliceLbls[i])
	}
	c.a.B(lMiss)

	for i := range int(hof.SliceCount) {
		ss := hof.SliceShapes[i]
		c.a.Bind(sliceLbls[i])
		if !ss.NoMeta {
			c.a.MOVImm64(arm64.X4, hof.SliceEpoch)
			c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
			c.a.CMP(arm64.X4, arm64.X5)
			c.a.BCond(arm64.NE, lMiss)
		}
		// Load start (X8, tagInt) and end (X9, tagInt).
		c.emitFixedTableSlot(arm64.X2, int(ss.StartSlot), arm64.X4, arm64.X5)
		c.a.LDP(arm64.X8, arm64.X1, arm64.X4, 0)
		c.a.CBNZ(arm64.X1, lMiss)

		c.emitFixedTableSlot(arm64.X2, int(ss.EndSlot), arm64.X4, arm64.X5)
		c.a.LDP(arm64.X9, arm64.X1, arm64.X4, 0)
		c.a.CBNZ(arm64.X1, lMiss)
		if hof.EndDelta < 0 {
			c.a.SUBImm(arm64.X9, arm64.X9, uint32(-hof.EndDelta))
		} else if hof.EndDelta > 0 {
			c.a.ADDImm(arm64.X9, arm64.X9, uint32(hof.EndDelta))
		}
		c.a.CMP(arm64.X8, arm64.X9)
		c.a.BCond(arm64.GT, lEmpty)

		if hof.Kind == ir.HOFEachEmpty {
			c.a.B(lMiss)
		} else {
			if !ss.HasArr {
				c.a.B(lMiss)
			} else {
				c.emitFixedTableSlot(arm64.X2, int(ss.ArrSlot), arm64.X4, arm64.X5)
				c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
				c.a.CMPImm(arm64.X1, uint32(tagTable))
				c.a.BCond(arm64.NE, lMiss)
				c.a.B(lScan)
			}
		}
	}

	// Empty slice fast exit (0 allocations, 0 calls!).
	c.a.Bind(lEmpty)
	if hof.Kind == ir.HOFEachEmpty {
		if hof.IsTail {
			c.emitReturn0()
		} else {
			if hof.CallC == 2 {
				c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
				c.storeReg(a, arm64.XZR, arm64.X1)
			}
			c.a.B(c.pcLabels[callPC+1])
		}
		c.a.Bind(lMiss)
		return
	}

	// HOFHasSomeEq: empty -> return false.
	lRetFalse := c.a.NewLabel()
	lRetTrue := c.a.NewLabel()
	c.a.B(lRetFalse)

	// HOFHasSomeEq non-empty scan (X0 = arrRef, X8 = start, X9 = limit, start <= limit).
	c.a.Bind(lScan)
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4) // X2 = arr *Table
	c.a.SUBImm(arm64.X8, arm64.X8, 1)                // X8 = startIdx
	c.a.SUBImm(arm64.X9, arm64.X9, 1)                // X9 = endIdx
	c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
	c.a.CMP(arm64.X8, arm64.X4)
	c.a.BCond(arm64.HS, lMiss)
	c.a.CMP(arm64.X9, arm64.X4)
	c.a.BCond(arm64.HS, lMiss)

	// Upfront poll budget check: require a64Poll > count.
	c.a.SUB(arm64.X12, arm64.X9, arm64.X8)
	c.a.ADDImm(arm64.X12, arm64.X12, 1) // X12 = count >= 1
	c.a.CMP(a64Poll, arm64.X12)
	c.a.BCond(arm64.LE, lMiss)
	c.a.STR(arm64.X12, a64Ctx, jitCtxOptSpill+0)

	// Load equality target into (X10=bits, X11=tag).
	if hof.TargetInStack {
		c.loadReg(int(hof.TargetIdx), arm64.X10, arm64.X11)
	} else {
		c.a.CBZ(a64ClUpvals, lMiss)
		c.a.LDRW(arm64.X4, a64ClUpvals, int32(hof.TargetIdx)*4)
		c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
		c.a.LDRW(arm64.X5, arm64.X4, jitUvOwnerRef)
		lUvOpen := c.a.NewLabel()
		lUvDone := c.a.NewLabel()
		c.a.CBNZ(arm64.X5, lUvOpen)
		c.a.LDP(arm64.X10, arm64.X11, arm64.X4, jitUvClosed)
		c.a.B(lUvDone)
		c.a.Bind(lUvOpen)
		c.a.LDRW(arm64.X6, a64Ctx, jitCtxThSelf)
		c.a.CMPW(arm64.X5, arm64.X6)
		c.a.BCond(arm64.NE, lMiss)
		c.a.LDRSW(arm64.X5, arm64.X4, jitUvStackIdx)
		c.a.ADDShift(arm64.X5, a64Stack, arm64.X5, arm64.ShiftLSL, 4)
		c.a.LDP(arm64.X10, arm64.X11, arm64.X5, 0)
		c.a.Bind(lUvDone)
	}

	// Resolve arrBase (X3) and switch on arrKind (X0).
	c.a.LDRW(arm64.X3, arm64.X2, jitTblArrRef)
	c.emitResolveFast(arm64.X3, arm64.X3, arm64.X4)
	c.a.LDRB(arm64.X0, arm64.X2, jitTblArrKind)

	lRetTruePoll := c.a.NewLabel()
	lRetFalsePoll := c.a.NewLabel()
	lTryFloat := c.a.NewLabel()
	lTryGen := c.a.NewLabel()

	// Case 1: arrInt.
	c.a.CMPImm(arm64.X0, uint32(arrInt))
	c.a.BCond(arm64.NE, lTryFloat)
	lArrIntNotInt := c.a.NewLabel()
	c.a.CBNZ(arm64.X11, lArrIntNotInt)
	lIntLoop := c.a.NewLabel()
	c.a.Bind(lIntLoop)
	c.a.LDRReg(arm64.X4, arm64.X3, arm64.X8, true)
	c.a.CMP(arm64.X4, arm64.X10)
	c.a.BCond(arm64.EQ, lRetTruePoll)
	c.a.ADDImm(arm64.X8, arm64.X8, 1)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LE, lIntLoop)
	c.a.B(lRetFalsePoll)
	c.a.Bind(lArrIntNotInt)
	c.a.CMPImm(arm64.X11, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lMiss)
	c.a.B(lRetFalsePoll)

	// Case 2: arrFloat.
	c.a.Bind(lTryFloat)
	c.a.CMPImm(arm64.X0, uint32(arrFloat))
	c.a.BCond(arm64.NE, lTryGen)
	lArrFltNotFlt := c.a.NewLabel()
	c.a.CMPImm(arm64.X11, uint32(tagFloat))
	c.a.BCond(arm64.NE, lArrFltNotFlt)
	c.a.FMOVToF(arm64.D0, arm64.X10)
	lFltLoop := c.a.NewLabel()
	c.a.Bind(lFltLoop)
	c.a.LDRReg(arm64.X4, arm64.X3, arm64.X8, true)
	c.a.FMOVToF(arm64.D1, arm64.X4)
	c.a.FCMP(arm64.D0, arm64.D1)
	c.a.BCond(arm64.EQ, lRetTruePoll) // ARM64 FCMP EQ is false on NaN
	c.a.ADDImm(arm64.X8, arm64.X8, 1)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LE, lFltLoop)
	c.a.B(lRetFalsePoll)
	c.a.Bind(lArrFltNotFlt)
	c.a.CBZ(arm64.X11, lMiss)
	c.a.B(lRetFalsePoll)

	// Case 3: arrGeneric (arr.metaRef == 0).
	c.a.Bind(lTryGen)
	c.a.CMPImm(arm64.X0, uint32(arrGeneric))
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
	c.a.CBNZ(arm64.X4, lMiss)

	c.a.ADDShift(arm64.X8, arm64.X3, arm64.X8, arm64.ShiftLSL, 4)
	c.a.ADDShift(arm64.X9, arm64.X3, arm64.X9, arm64.ShiftLSL, 4)

	lGenTryInt := c.a.NewLabel()
	// Subcase 3a: target is tagTable.
	c.a.CMPImm(arm64.X11, uint32(tagTable))
	c.a.BCond(arm64.NE, lGenTryInt)
	lTgtNoEQ := c.a.NewLabel()
	c.emitResolveSmall(arm64.X10, arm64.X4, arm64.X5)
	c.a.LDRW(arm64.X5, arm64.X4, jitTblMetaRef)
	c.a.CBZ(arm64.X5, lTgtNoEQ)
	c.a.LDRB(arm64.X4, arm64.X4, jitTblExtraFlags)
	c.a.TBNZ(arm64.X4, jitTblExtraVirtualProxyBit, lTgtNoEQ)
	c.a.MOV(arm64.X4, arm64.X5)
	c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
	c.a.LDRB(arm64.X4, arm64.X4, jitTblTMFlags)
	c.a.TBZ(arm64.X4, jitTMEqBit, lMiss)
	c.a.Bind(lTgtNoEQ)

	lGenTblLoop := c.a.NewLabel()
	lGenTblNext := c.a.NewLabel()
	c.a.Bind(lGenTblLoop)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X8, 0)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lGenTblNext)
	c.a.CMP(arm64.X0, arm64.X10)
	c.a.BCond(arm64.EQ, lRetTruePoll)
	c.emitResolveSmall(arm64.X0, arm64.X4, arm64.X5)
	c.a.LDRW(arm64.X5, arm64.X4, jitTblMetaRef)
	c.a.CBZ(arm64.X5, lGenTblNext)
	c.a.LDRB(arm64.X4, arm64.X4, jitTblExtraFlags)
	c.a.TBNZ(arm64.X4, jitTblExtraVirtualProxyBit, lGenTblNext)
	c.a.MOV(arm64.X4, arm64.X5)
	c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
	c.a.LDRB(arm64.X4, arm64.X4, jitTblTMFlags)
	c.a.TBZ(arm64.X4, jitTMEqBit, lMiss)
	c.a.Bind(lGenTblNext)
	c.a.ADDImm(arm64.X8, arm64.X8, 16)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LS, lGenTblLoop)
	c.a.B(lRetFalsePoll)

	// Subcase 3b: target is tagInt.
	c.a.Bind(lGenTryInt)
	c.a.CBNZ(arm64.X11, lMiss)
	lGenIntLoop := c.a.NewLabel()
	lGenIntNotInt := c.a.NewLabel()
	lGenIntNext := c.a.NewLabel()
	c.a.Bind(lGenIntLoop)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X8, 0)
	c.a.CBNZ(arm64.X1, lGenIntNotInt)
	c.a.CMP(arm64.X0, arm64.X10)
	c.a.BCond(arm64.EQ, lRetTruePoll)
	c.a.B(lGenIntNext)
	c.a.Bind(lGenIntNotInt)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lMiss)
	c.a.Bind(lGenIntNext)
	c.a.ADDImm(arm64.X8, arm64.X8, 16)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LS, lGenIntLoop)
	c.a.B(lRetFalsePoll)

	// Deduct poll count and return true/false.
	c.a.Bind(lRetTruePoll)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+0)
	c.a.SUB(a64Poll, a64Poll, arm64.X12)
	c.a.Bind(lRetTrue)
	if hof.IsTail {
		c.a.MOVZ(arm64.X14, 0, 0)
		c.a.MOVZ(arm64.X15, uint16(tagTrue), 0)
		c.emitReturn1Loaded()
	} else {
		if hof.CallC == 2 {
			c.a.MOVZ(arm64.X15, uint16(tagTrue), 0)
			c.storeReg(a, arm64.XZR, arm64.X15)
		}
		c.a.B(c.pcLabels[callPC+1])
	}

	c.a.Bind(lRetFalsePoll)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+0)
	c.a.SUB(a64Poll, a64Poll, arm64.X12)
	c.a.Bind(lRetFalse)
	if hof.IsTail {
		c.a.MOVZ(arm64.X14, 0, 0)
		c.a.MOVZ(arm64.X15, uint16(tagFalse), 0)
		c.emitReturn1Loaded()
	} else {
		if hof.CallC == 2 {
			c.a.MOVZ(arm64.X15, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X15)
		}
		c.a.B(c.pcLabels[callPC+1])
	}

	c.a.Bind(lMiss)
}
