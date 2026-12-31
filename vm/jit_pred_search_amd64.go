//go:build amd64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/amd64"
)

type x64PredSearchRef struct {
	plan    *predSearchPlan
	baseLbl amd64.Label
}

func (c *x64Baseline) emitPredSearch(ref *x64PredSearchRef) {
	plan := ref.plan
	baseLbl := ref.baseLbl
	a := plan.forBase

	// 1. Check lo, hi, step are all tagInt and step == 1.
	c.loadReg(a, amd64.R8, amd64.RAX)    // lo
	c.loadReg(a+1, amd64.RDI, amd64.RCX) // hi
	c.loadReg(a+2, amd64.RSI, amd64.RDX) // step
	c.a.ORQ(amd64.RAX, amd64.RCX)
	c.a.ORQ(amd64.RAX, amd64.RDX)
	c.a.TESTQ(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.NE, baseLbl)
	c.a.CMPQImm(amd64.RSI, 1)
	c.a.JCC(amd64.NE, baseLbl)
	// Empty range: lo > hi -> exit immediately (matches FORPREP).
	c.a.CMPQ(amd64.R8, amd64.RDI)
	c.a.JCC(amd64.G, c.pcLabels[plan.exitPC])
	// Ensure poll > 0 so chunk >= 1.
	c.a.CMPQImm(x64Poll, 0)
	c.a.JCC(amd64.LE, baseLbl)

	// Save lo/hi in free optSpill slots (no OptLoop active here).
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.R8)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDI)

	// 2. Guard fn is a closure whose proto is predEqUpval.
	c.loadReg(plan.fnSlot, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagClosure))
	c.a.JCC(amd64.NE, baseLbl)
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, baseLbl)
	c.a.TESTQImm(amd64.RAX, -1<<31)
	c.a.JCC(amd64.NE, baseLbl)
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Closure
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxJITProtoCap))
	c.a.JCC(amd64.AE, baseLbl)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtos))
	c.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.RCX, amd64.RAX, 8, 0)) // RCX = *boundProto
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, baseLbl)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitBPPredKind), predEqUpval)
	c.a.JCC(amd64.NE, baseLbl)

	// 3. Load target = cl.upvals[bp.predUVIdx].get() (closed or open).
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitBPPredUVIdx))
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, baseLbl)
	c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX)
	c.a.MOVLLoad(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RDX, 4, 0))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, baseLbl)
	c.a.TESTQImm(amd64.RAX, -1<<31)
	c.a.JCC(amd64.NE, baseLbl)
	c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX) // RAX = *Upvalue
	lUVOpen := c.a.NewLabel()
	lUVHave := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitUvOwnerRef))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.NE, lUVOpen)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RAX, jitUvClosed))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RAX, jitUvClosed+8))
	c.a.JMP(lUVHave)
	c.a.Bind(lUVOpen)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	c.a.CMPL(amd64.RCX, amd64.RDX)
	c.a.JCC(amd64.NE, baseLbl)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitUvStackIdx))
	c.a.SHLQImm(amd64.RAX, 4)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.ADDQ(amd64.RCX, amd64.RAX)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RCX, 0))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RCX, 8))
	c.a.Bind(lUVHave)

	// 4. Guard target is safe for raw equality:
	//    - tagTable with metaRef==0 or mt.tmFlags&(1<<TMEq)!=0
	//    - tagInt (inner loop deopts on elem.tag == tagFloat)
	//    - tagNil / tagFalse / tagTrue
	lTargetTbl := c.a.NewLabel()
	lTargetReady := c.a.NewLabel()
	c.a.XORL(amd64.R11, amd64.R11) // cachedMtRef = 0
	c.a.CMPQImm(amd64.R10, int32(tagTable))
	c.a.JCC(amd64.E, lTargetTbl)
	c.a.TESTQ(amd64.R10, amd64.R10) // tagInt == 0
	c.a.JCC(amd64.E, lTargetReady)
	c.a.CMPQImm(amd64.R10, int32(tagNil))
	c.a.JCC(amd64.E, lTargetReady)
	c.a.CMPQImm(amd64.R10, int32(tagFalse))
	c.a.JCC(amd64.E, lTargetReady)
	c.a.CMPQImm(amd64.R10, int32(tagTrue))
	c.a.JCC(amd64.E, lTargetReady)
	c.a.JMP(baseLbl)

	c.a.Bind(lTargetTbl)
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, baseLbl)
	c.a.TESTQImm(amd64.R9, -1<<31)
	c.a.JCC(amd64.NE, baseLbl)
	c.emitResolveSmall(amd64.R9, amd64.RAX, amd64.RCX) // RAX = *Table
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.RAX, jitTblMetaRef))
	c.a.TESTL(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, lTargetReady)
	c.a.TESTQImm(amd64.R11, -1<<31)
	c.a.JCC(amd64.NE, baseLbl)
	c.emitResolveSmall(amd64.R11, amd64.RAX, amd64.RCX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblTMFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTMEqBit)
	c.a.JCC(amd64.E, baseLbl)
	c.a.Bind(lTargetReady)

	// 5. Resolve array table (either direct or via icOwnSlot GETFIELD on receiver).
	if plan.arrFromField {
		c.loadReg(plan.arrSlot, amd64.RAX, amd64.RDX)
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, baseLbl)
		c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *obj
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxIC))
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.E, baseLbl)
		c.a.ADDQImm(amd64.RDX, plan.fieldICSlot*jitICSize)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.RDX, jitICKind), uint8(icOwnSlot))
		c.a.JCC(amd64.NE, baseLbl)
		c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, jitICShapeRef))
		c.a.CMPL(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.NE, baseLbl)
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDX, jitICSlot))
		c.emitTableSlotAddr(amd64.RSI, amd64.RDX, amd64.RAX, amd64.RCX)
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, 8))
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, baseLbl)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, 0))
	} else {
		c.loadReg(plan.arrSlot, amd64.RAX, amd64.RDX)
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, baseLbl)
	}
	// RAX = arrRef; verify small, arrGeneric, no meta, no hash, 1 <= lo <= hi <= arrLen.
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, baseLbl)
	c.a.TESTQImm(amd64.RAX, -1<<31)
	c.a.JCC(amd64.NE, baseLbl)
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *arr
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrKind), uint8(arrGeneric))
	c.a.JCC(amd64.NE, baseLbl)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, baseLbl)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, baseLbl)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
	// R8 = lo, RDI = hi (lo <= hi already proved).
	c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R8, -1))
	c.a.CMPQ(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.AE, baseLbl)
	c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RDI, -1))
	c.a.CMPQ(amd64.RDX, amd64.RCX)
	c.a.JCC(amd64.AE, baseLbl)

	// 6. Compute arrBase + (lo-1)*16 in RSI, chunkEnd = min(hi, lo + poll - 1) in RDI.
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, baseLbl)
	c.emitResolveFast(amd64.RCX, amd64.RSI, amd64.RDX) // RSI = &arr[0]
	c.a.SHLQImm(amd64.RAX, 4)
	c.a.ADDQ(amd64.RSI, amd64.RAX) // RSI = &arr[lo-1]

	// chunkEnd = min(hi, lo + poll - 1) without overflow.
	c.a.MOVQ(amd64.RAX, amd64.RDI)
	c.a.SUBQ(amd64.RAX, amd64.R8) // hi - lo >= 0
	c.a.ADDQImm(amd64.RAX, 1)     // n = hi - lo + 1 >= 1
	c.a.CMPQ(amd64.RAX, x64Poll)
	lHaveChunk := c.a.NewLabel()
	c.a.JCC(amd64.LE, lHaveChunk)
	c.a.LEAQ(amd64.RDI, amd64.Indexed(amd64.R8, x64Poll, 1, -1))
	c.a.Bind(lHaveChunk)

	// 7. Branch to specialized table-equality loop vs scalar-equality loop.
	lValLoop := c.a.NewLabel()
	lTblLoop := c.a.NewLabel()
	lTblNext := c.a.NewLabel()
	lTblSlowMeta := c.a.NewLabel()
	lValNext := c.a.NewLabel()
	lValChkBits := c.a.NewLabel()
	lAfterLoop := c.a.NewLabel()
	lMatch := c.a.NewLabel()
	lDeoptCur := c.a.NewLabel()

	c.a.CMPQImm(amd64.R10, int32(tagTable))
	c.a.JCC(amd64.NE, lValLoop)

	// Table target loop: pointer-equal is immediate match; else verify elem has no __eq.
	c.a.Bind(lTblLoop)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, 8))
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lTblNext)
	c.a.CMPQ(amd64.RAX, amd64.R9)
	c.a.JCC(amd64.E, lMatch)
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lDeoptCur)
	c.a.TESTQImm(amd64.RAX, -1<<31)
	c.a.JCC(amd64.NE, lDeoptCur)
	c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblMetaRef))
	c.a.CMPL(amd64.RDX, amd64.R11)
	c.a.JCC(amd64.NE, lTblSlowMeta)
	c.a.Bind(lTblNext)
	c.a.ADDQImm(amd64.RSI, 16)
	c.a.ADDQImm(amd64.R8, 1)
	c.a.CMPQ(amd64.R8, amd64.RDI)
	c.a.JCC(amd64.LE, lTblLoop)
	c.a.JMP(lAfterLoop)

	// Scalar target loop (tagInt / tagNil / tagFalse / tagTrue).
	c.a.Bind(lValLoop)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, 8))
	c.a.CMPQ(amd64.RDX, amd64.R10)
	c.a.JCC(amd64.E, lValChkBits)
	c.a.CMPQImm(amd64.R10, int32(tagInt))
	c.a.JCC(amd64.NE, lValNext)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.E, lDeoptCur)
	c.a.JMP(lValNext)
	c.a.Bind(lValChkBits)
	c.a.CMPQ(amd64.RAX, amd64.R9)
	c.a.JCC(amd64.E, lMatch)
	c.a.Bind(lValNext)
	c.a.ADDQImm(amd64.RSI, 16)
	c.a.ADDQImm(amd64.R8, 1)
	c.a.CMPQ(amd64.R8, amd64.RDI)
	c.a.JCC(amd64.LE, lValLoop)

	// After chunk: poll -= (idx - lo). Exit if idx > hi, else poll at bodyPC.
	c.a.Bind(lAfterLoop)
	c.a.MOVQ(amd64.RAX, amd64.R8)
	c.a.SUBQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.SUBQ(x64Poll, amd64.RAX)
	c.a.CMPQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.JCC(amd64.G, c.pcLabels[plan.exitPC])
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.SUBQ(amd64.RAX, amd64.R8)
	c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
	c.a.MOVImm32(amd64.RDX, 1)
	c.storeRegTagImm(a+1, amd64.RDX, int32(tagInt))
	c.storeRegTagImm(a+2, amd64.R8, int32(tagInt))
	c.a.JMP(c.poll(plan.bodyPC))

	// Deferred cold paths (match, deopt, slow metatable check).
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lTblSlowMeta)
		c.a.TESTL(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.E, lTblNext)
		c.a.TESTQImm(amd64.RDX, -1<<31)
		c.a.JCC(amd64.NE, lDeoptCur)
		c.emitResolveSmall(amd64.RDX, amd64.RCX, amd64.RAX)
		c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitTblTMFlags))
		c.a.TESTQImm(amd64.RCX, 1<<jitTMEqBit)
		c.a.JCC(amd64.NE, lTblNext)
		c.a.JMP(lDeoptCur)

		c.a.Bind(lMatch)
		c.a.MOVQ(amd64.RAX, amd64.R8)
		c.a.SUBQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
		c.a.ADDQImm(amd64.RAX, 1)
		c.a.SUBQ(x64Poll, amd64.RAX)
		c.a.JMP(c.pcLabels[plan.matchPC])

		c.a.Bind(lDeoptCur)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
		c.a.SUBQ(amd64.RAX, amd64.R8)
		c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
		c.a.MOVImm32(amd64.RDX, 1)
		c.storeRegTagImm(a+1, amd64.RDX, int32(tagInt))
		c.storeRegTagImm(a+2, amd64.R8, int32(tagInt))
		c.a.MOVQ(amd64.RAX, amd64.R8)
		c.a.SUBQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
		c.a.SUBQ(x64Poll, amd64.RAX)
		c.a.JMP(c.pcLabels[plan.bodyPC])
	})

	_ = arena.NullRef
}
