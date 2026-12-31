//go:build arm64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/internal/jit/arm64"
)

type a64PredSearchRef struct {
	plan    *predSearchPlan
	baseLbl arm64.Label
}

func (c *a64Baseline) emitPredSearch(ref *a64PredSearchRef) {
	plan := ref.plan
	baseLbl := ref.baseLbl
	a := plan.forBase

	// 1. Check lo, hi, step are all tagInt and step == 1.
	c.loadReg(a, arm64.X6, arm64.X1)   // lo
	c.loadReg(a+1, arm64.X7, arm64.X2) // hi
	c.loadReg(a+2, arm64.X3, arm64.X4) // step
	c.a.ORR(arm64.X1, arm64.X1, arm64.X2)
	c.a.ORR(arm64.X1, arm64.X1, arm64.X4)
	c.a.CBNZ(arm64.X1, baseLbl)
	c.a.CMPImm(arm64.X3, 1)
	c.a.BCond(arm64.NE, baseLbl)
	c.a.CMP(arm64.X6, arm64.X7)
	c.a.BCond(arm64.GT, c.pcLabels[plan.exitPC])
	c.a.CMPImm(a64Poll, 0)
	c.a.BCond(arm64.LE, baseLbl)

	// Save lo/hi in free optSpill slots.
	c.a.STR(arm64.X6, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(arm64.X7, a64Ctx, jitCtxOptSpill+8)

	// 2. Guard fn is a closure whose proto is predEqUpval.
	c.loadReg(plan.fnSlot, arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagClosure))
	c.a.BCond(arm64.NE, baseLbl)
	c.a.CBZ(arm64.X0, baseLbl)
	c.branchBitSet(arm64.X0, jitArenaLargeBit, baseLbl)
	c.emitResolveSmall(arm64.X0, arm64.X5, arm64.X2) // X5 = *Closure
	c.a.LDRW(arm64.X0, arm64.X5, jitClProtoIdx)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxJITProtoCap)
	c.a.CMP(arm64.X0, arm64.X1)
	c.a.BCond(arm64.HS, baseLbl)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxProtos)
	c.a.LDRReg(arm64.X2, arm64.X2, arm64.X0, true) // X2 = *boundProto
	c.a.CBZ(arm64.X2, baseLbl)
	c.a.LDRB(arm64.X1, arm64.X2, jitBPPredKind)
	c.a.CMPImm(arm64.X1, uint32(predEqUpval))
	c.a.BCond(arm64.NE, baseLbl)

	// 3. Load target = cl.upvals[bp.predUVIdx].get() (closed or open).
	c.a.LDRB(arm64.X3, arm64.X2, jitBPPredUVIdx)
	c.a.LDRW(arm64.X0, arm64.X5, jitClUpvalsRef)
	c.a.CBZ(arm64.X0, baseLbl)
	c.emitResolveSmall(arm64.X0, arm64.X0, arm64.X2)
	c.a.ADDShift(arm64.X0, arm64.X0, arm64.X3, arm64.ShiftLSL, 2)
	c.a.LDRW(arm64.X0, arm64.X0, 0)
	c.a.CBZ(arm64.X0, baseLbl)
	c.branchBitSet(arm64.X0, jitArenaLargeBit, baseLbl)
	c.emitResolveSmall(arm64.X0, arm64.X0, arm64.X2) // X0 = *Upvalue
	lUVOpen := c.a.NewLabel()
	lUVHave := c.a.NewLabel()
	c.a.LDRW(arm64.X1, arm64.X0, jitUvOwnerRef)
	c.a.CBNZ(arm64.X1, lUVOpen)
	c.a.LDP(arm64.X8, arm64.X9, arm64.X0, jitUvClosed) // X8=targetBits, X9=targetTag
	c.a.B(lUVHave)
	c.a.Bind(lUVOpen)
	c.a.LDRW(arm64.X2, a64Ctx, jitCtxThSelf)
	c.a.CMPW(arm64.X1, arm64.X2)
	c.a.BCond(arm64.NE, baseLbl)
	c.a.LDRW(arm64.X0, arm64.X0, jitUvStackIdx)
	c.a.ADDShift(arm64.X0, a64Stack, arm64.X0, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X8, arm64.X9, arm64.X0, 0)
	c.a.Bind(lUVHave)

	// 4. Guard target safe for raw equality.
	lTargetTbl := c.a.NewLabel()
	lTargetReady := c.a.NewLabel()
	c.a.MOVZ(arm64.X10, 0, 0) // X10 = cachedMtRef
	c.a.CMPImm(arm64.X9, uint32(tagTable))
	c.a.BCond(arm64.EQ, lTargetTbl)
	c.a.CBZ(arm64.X9, lTargetReady)
	c.a.CMPImm(arm64.X9, uint32(tagNil))
	c.a.BCond(arm64.EQ, lTargetReady)
	c.a.CMPImm(arm64.X9, uint32(tagFalse))
	c.a.BCond(arm64.EQ, lTargetReady)
	c.a.CMPImm(arm64.X9, uint32(tagTrue))
	c.a.BCond(arm64.EQ, lTargetReady)
	c.a.B(baseLbl)

	c.a.Bind(lTargetTbl)
	c.a.CBZ(arm64.X8, baseLbl)
	c.branchBitSet(arm64.X8, jitArenaLargeBit, baseLbl)
	c.emitResolveSmall(arm64.X8, arm64.X0, arm64.X1)
	c.a.LDRW(arm64.X10, arm64.X0, jitTblMetaRef)
	c.a.CBZ(arm64.X10, lTargetReady)
	c.branchBitSet(arm64.X10, jitArenaLargeBit, baseLbl)
	c.emitResolveSmall(arm64.X10, arm64.X0, arm64.X1)
	c.a.LDRB(arm64.X1, arm64.X0, jitTblTMFlags)
	c.a.TSTImm(arm64.X1, uint64(1)<<jitTMEqBit)
	c.a.BCond(arm64.EQ, baseLbl)
	c.a.Bind(lTargetReady)

	// 5. Resolve array table.
	if plan.arrFromField {
		c.loadReg(plan.arrSlot, arm64.X0, arm64.X1)
		c.a.CMPImm(arm64.X1, uint32(tagTable))
		c.a.BCond(arm64.NE, baseLbl)
		c.emitResolveSmall(arm64.X0, arm64.X5, arm64.X2) // X5 = *obj
		c.a.LDR(arm64.X2, a64Ctx, jitCtxIC)
		c.a.CBZ(arm64.X2, baseLbl)
		c.a.MOVImm32(arm64.X3, uint32(plan.fieldICSlot*jitICSize))
		c.a.ADD(arm64.X2, arm64.X2, arm64.X3)
		c.a.LDRB(arm64.X3, arm64.X2, jitICKind)
		c.a.CMPImm(arm64.X3, uint32(icOwnSlot))
		c.a.BCond(arm64.NE, baseLbl)
		c.a.LDRW(arm64.X0, arm64.X5, jitTblShapeRef)
		c.a.LDRW(arm64.X3, arm64.X2, jitICShapeRef)
		c.a.CMPW(arm64.X0, arm64.X3)
		c.a.BCond(arm64.NE, baseLbl)
		c.a.LDRW(arm64.X3, arm64.X2, jitICSlot)
		c.emitTableSlotAddr(arm64.X5, arm64.X3, arm64.X4, arm64.X1)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
		c.a.CMPImm(arm64.X1, uint32(tagTable))
		c.a.BCond(arm64.NE, baseLbl)
	} else {
		c.loadReg(plan.arrSlot, arm64.X0, arm64.X1)
		c.a.CMPImm(arm64.X1, uint32(tagTable))
		c.a.BCond(arm64.NE, baseLbl)
	}
	c.a.CBZ(arm64.X0, baseLbl)
	c.branchBitSet(arm64.X0, jitArenaLargeBit, baseLbl)
	c.emitResolveSmall(arm64.X0, arm64.X5, arm64.X2) // X5 = *arr
	c.a.LDRB(arm64.X1, arm64.X5, jitTblArrKind)
	c.a.CMPImm(arm64.X1, uint32(arrGeneric))
	c.a.BCond(arm64.NE, baseLbl)
	c.a.LDRW(arm64.X1, arm64.X5, jitTblMetaRef)
	c.a.CBNZ(arm64.X1, baseLbl)
	c.a.LDRB(arm64.X1, arm64.X5, jitTblFlags)
	c.branchBitSet(arm64.X1, jitTblFlagHashBit, baseLbl)
	c.a.LDRW(arm64.X1, arm64.X5, jitTblArrLen)
	c.a.SUBImm(arm64.X2, arm64.X6, 1)
	c.a.CMP(arm64.X2, arm64.X1)
	c.a.BCond(arm64.HS, baseLbl)
	c.a.SUBImm(arm64.X3, arm64.X7, 1)
	c.a.CMP(arm64.X3, arm64.X1)
	c.a.BCond(arm64.HS, baseLbl)

	// 6. X5 = &arr[lo-1], X7 = chunkEnd = min(hi, lo + poll - 1), X6 = idx = lo.
	c.a.LDRW(arm64.X0, arm64.X5, jitTblArrRef)
	c.a.CBZ(arm64.X0, baseLbl)
	c.emitResolveFast(arm64.X0, arm64.X5, arm64.X3)
	c.a.ADDShift(arm64.X5, arm64.X5, arm64.X2, arm64.ShiftLSL, 4)

	c.a.SUB(arm64.X0, arm64.X7, arm64.X6)
	c.a.ADDImm(arm64.X0, arm64.X0, 1)
	c.a.CMP(arm64.X0, a64Poll)
	lHaveChunk := c.a.NewLabel()
	c.a.BCond(arm64.LE, lHaveChunk)
	c.a.ADD(arm64.X7, arm64.X6, a64Poll)
	c.a.SUBImm(arm64.X7, arm64.X7, 1)
	c.a.Bind(lHaveChunk)

	// 7. Scan loop (X5=ptr, X6=idx, X7=chunkEnd, X8=targetBits, X9=targetTag, X10=cachedMtRef).
	lValLoop := c.a.NewLabel()
	lTblLoop := c.a.NewLabel()
	lTblNext := c.a.NewLabel()
	lTblSlowMeta := c.a.NewLabel()
	lValNext := c.a.NewLabel()
	lValChkBits := c.a.NewLabel()
	lAfterLoop := c.a.NewLabel()
	lMatch := c.a.NewLabel()
	lDeoptCur := c.a.NewLabel()

	c.a.CMPImm(arm64.X9, uint32(tagTable))
	c.a.BCond(arm64.NE, lValLoop)

	c.a.Bind(lTblLoop)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X5, 0)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lTblNext)
	c.a.CMP(arm64.X0, arm64.X8)
	c.a.BCond(arm64.EQ, lMatch)
	c.a.CBZ(arm64.X0, lDeoptCur)
	c.branchBitSet(arm64.X0, jitArenaLargeBit, lDeoptCur)
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X1)
	c.a.LDRW(arm64.X1, arm64.X2, jitTblMetaRef)
	c.a.CMPW(arm64.X1, arm64.X10)
	c.a.BCond(arm64.NE, lTblSlowMeta)
	c.a.Bind(lTblNext)
	c.a.ADDImm(arm64.X5, arm64.X5, 16)
	c.a.ADDImm(arm64.X6, arm64.X6, 1)
	c.a.CMP(arm64.X6, arm64.X7)
	c.a.BCond(arm64.LE, lTblLoop)
	c.a.B(lAfterLoop)

	c.a.Bind(lValLoop)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X5, 0)
	c.a.CMP(arm64.X1, arm64.X9)
	c.a.BCond(arm64.EQ, lValChkBits)
	c.a.CBNZ(arm64.X9, lValNext)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lDeoptCur)
	c.a.B(lValNext)
	c.a.Bind(lValChkBits)
	c.a.CMP(arm64.X0, arm64.X8)
	c.a.BCond(arm64.EQ, lMatch)
	c.a.Bind(lValNext)
	c.a.ADDImm(arm64.X5, arm64.X5, 16)
	c.a.ADDImm(arm64.X6, arm64.X6, 1)
	c.a.CMP(arm64.X6, arm64.X7)
	c.a.BCond(arm64.LE, lValLoop)

	c.a.Bind(lAfterLoop)
	c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
	c.a.SUB(arm64.X0, arm64.X6, arm64.X0)
	c.a.SUB(a64Poll, a64Poll, arm64.X0)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
	c.a.CMP(arm64.X6, arm64.X1)
	c.a.BCond(arm64.GT, c.pcLabels[plan.exitPC])
	c.a.SUB(arm64.X0, arm64.X1, arm64.X6)
	c.storeReg(a, arm64.X0, arm64.XZR)
	c.a.MOVZ(arm64.X2, 1, 0)
	c.storeReg(a+1, arm64.X2, arm64.XZR)
	c.storeReg(a+2, arm64.X6, arm64.XZR)
	c.a.B(c.poll(plan.bodyPC))

	c.deferred = append(c.deferred, func() {
		c.a.Bind(lTblSlowMeta)
		c.a.CBZ(arm64.X1, lTblNext)
		c.branchBitSet(arm64.X1, jitArenaLargeBit, lDeoptCur)
		c.emitResolveSmall(arm64.X1, arm64.X2, arm64.X0)
		c.a.LDRB(arm64.X0, arm64.X2, jitTblTMFlags)
		c.a.TSTImm(arm64.X0, uint64(1)<<jitTMEqBit)
		c.a.BCond(arm64.NE, lTblNext)
		c.a.B(lDeoptCur)

		c.a.Bind(lMatch)
		c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
		c.a.SUB(arm64.X0, arm64.X6, arm64.X0)
		c.a.ADDImm(arm64.X0, arm64.X0, 1)
		c.a.SUB(a64Poll, a64Poll, arm64.X0)
		c.a.B(c.pcLabels[plan.matchPC])

		c.a.Bind(lDeoptCur)
		c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
		c.a.SUB(arm64.X0, arm64.X1, arm64.X6)
		c.storeReg(a, arm64.X0, arm64.XZR)
		c.a.MOVZ(arm64.X2, 1, 0)
		c.storeReg(a+1, arm64.X2, arm64.XZR)
		c.storeReg(a+2, arm64.X6, arm64.XZR)
		c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
		c.a.SUB(arm64.X0, arm64.X6, arm64.X0)
		c.a.SUB(a64Poll, a64Poll, arm64.X0)
		c.a.B(c.pcLabels[plan.bodyPC])
	})
}
