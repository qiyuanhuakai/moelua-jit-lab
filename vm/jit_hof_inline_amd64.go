//go:build amd64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/amd64"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// emitHOFCall emits a transactional pre-closure fast path for a verified
// OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL higher-order slice loop site.
// Placed immediately BEFORE normal emitGetField(selfPC, w, true):
//   - On fast-path hit: skips OP_CLOSURE, Upvalue allocation, and Lua calls completely,
//     jumping directly to pcLabels[hof.CallPC+1] (or returning via emitReturn0/emitReturn1Loaded).
//   - On any guard miss: falls through cleanly to lMiss (normal OP_SELF) with ZERO state mutated.
func (c *x64Baseline) emitHOFCall(ipc int, w bytecode.Instruction, hof *ir.HOFCall) {
	a := w.A()
	recvReg := w.B()
	callPC := hof.CallPC

	lMiss := c.a.NewLabel()
	lEmpty := c.a.NewLabel()

	if c.hasSelfCall {
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lMiss)
	}

	// If OP_TAILCALL had K=1 (close upvals/TBC on return), ensure no TBC var or open upval
	// currently lives in this frame (>= base); our elided OP_CLOSURE never creates one.
	if hof.IsTail && hof.CloseUpvals {
		lNoClose := c.a.NewLabel()
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.MOVSLQ(amd64.RAX, amd64.BaseDisp(amd64.RDX, jitThTBCList))
		c.a.CMPQ(amd64.RAX, amd64.RDI)
		c.a.JCC(amd64.GE, lMiss)
		c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RDX, jitThOpenUpval))
		c.a.TESTL(amd64.R8, amd64.R8)
		c.a.JCC(amd64.E, lNoClose)
		c.emitResolveSmall(amd64.R8, amd64.R8, amd64.RAX)
		c.a.MOVSLQ(amd64.RAX, amd64.BaseDisp(amd64.R8, jitUvStackIdx))
		c.a.CMPQ(amd64.RAX, amd64.RDI)
		c.a.JCC(amd64.GE, lMiss)
		c.a.Bind(lNoClose)
	}

	// Load receiver table and guard tagTable.
	c.loadReg(recvReg, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = outer or slice *Table

	// Optional 1-hop delegator: outer.InnerSlot -> slice *Table in RSI.
	if hof.HasDelegator {
		lHaveSlice := c.a.NewLabel()
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
		outerLbls := make([]amd64.Label, hof.OuterCount)
		for i := range int(hof.OuterCount) {
			outerLbls[i] = c.a.NewLabel()
			c.a.CMPLImm(amd64.R9, int32(hof.OuterShapes[i].ShapeRef))
			c.a.JCC(amd64.E, outerLbls[i])
		}
		c.a.JMP(lMiss)
		for i := range int(hof.OuterCount) {
			os := hof.OuterShapes[i]
			c.a.Bind(outerLbls[i])
			if !os.NoMeta {
				c.a.MOVImm64(amd64.RCX, hof.OuterEpoch)
				c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
				c.a.JCC(amd64.NE, lMiss)
			}
			c.emitFixedTableSlot(amd64.RSI, int(os.InnerSlot), amd64.R10, amd64.R11)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
			c.a.CMPQImm(amd64.RDX, int32(tagTable))
			c.a.JCC(amd64.NE, lMiss)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			if i+1 < int(hof.OuterCount) {
				c.a.JMP(lHaveSlice)
			}
		}
		c.a.Bind(lHaveSlice)
	}

	// Match slice *Table (RSI) against up to 4 slice shapes.
	var lScan amd64.Label
	if hof.Kind == ir.HOFHasSomeEq {
		lScan = c.a.NewLabel()
	}
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	sliceLbls := make([]amd64.Label, hof.SliceCount)
	for i := range int(hof.SliceCount) {
		sliceLbls[i] = c.a.NewLabel()
		c.a.CMPLImm(amd64.R9, int32(hof.SliceShapes[i].ShapeRef))
		c.a.JCC(amd64.E, sliceLbls[i])
	}
	c.a.JMP(lMiss)

	for i := range int(hof.SliceCount) {
		ss := hof.SliceShapes[i]
		c.a.Bind(sliceLbls[i])
		if !ss.NoMeta {
			c.a.MOVImm64(amd64.RCX, hof.SliceEpoch)
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			c.a.JCC(amd64.NE, lMiss)
		}
		// Load start (R8, tagInt) and end (R9, tagInt).
		c.emitFixedTableSlot(amd64.RSI, int(ss.StartSlot), amd64.R10, amd64.R11)
		c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.R10, 0))
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, 8), 0)
		c.a.JCC(amd64.NE, lMiss)

		c.emitFixedTableSlot(amd64.RSI, int(ss.EndSlot), amd64.R10, amd64.R11)
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.R10, 0))
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, 8), 0)
		c.a.JCC(amd64.NE, lMiss)
		if hof.EndDelta != 0 {
			c.a.ADDQImm(amd64.R9, int32(hof.EndDelta))
		}
		// If start > limit: slice is empty!
		c.a.CMPQ(amd64.R8, amd64.R9)
		c.a.JCC(amd64.G, lEmpty)

		if hof.Kind == ir.HOFEachEmpty {
			c.a.JMP(lMiss)
		} else {
			// HOFHasSomeEq non-empty: load backing array table into RAX.
			if !ss.HasArr {
				c.a.JMP(lMiss)
			} else {
				c.emitFixedTableSlot(amd64.RSI, int(ss.ArrSlot), amd64.R10, amd64.R11)
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
				c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, 8), int32(tagTable))
				c.a.JCC(amd64.NE, lMiss)
				c.a.JMP(lScan)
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
				c.a.MOVQStoreImm32(c.regBits(a), 0)
				c.a.MOVQStoreImm32(c.regTag(a), int32(tagNil))
			}
			c.a.JMP(c.pcLabels[callPC+1])
		}
		c.a.Bind(lMiss)
		return
	}

	// HOFHasSomeEq: empty -> return false.
	lRetFalse := c.a.NewLabel()
	lRetTrue := c.a.NewLabel()
	c.a.JMP(lRetFalse)

	// HOFHasSomeEq non-empty scan (RAX = arrRef, R8 = start, R9 = limit, start <= limit).
	c.a.Bind(lScan)
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = arr *Table
	c.a.SUBQImm(amd64.R8, 1)                            // R8 = startIdx
	c.a.SUBQImm(amd64.R9, 1)                            // R9 = endIdx
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
	c.a.CMPQ(amd64.R8, amd64.RCX)
	c.a.JCC(amd64.AE, lMiss)
	c.a.CMPQ(amd64.R9, amd64.RCX)
	c.a.JCC(amd64.AE, lMiss)

	// Upfront poll budget check: require x64Poll > count so poll stays >= 1.
	c.a.MOVQ(amd64.RCX, amd64.R9)
	c.a.SUBQ(amd64.RCX, amd64.R8)
	c.a.ADDQImm(amd64.RCX, 1) // RCX = count >= 1
	c.a.CMPQ(x64Poll, amd64.RCX)
	c.a.JCC(amd64.LE, lMiss)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RCX)

	// Load equality target into (R10=bits, R11=tag).
	if hof.TargetInStack {
		c.loadReg(int(hof.TargetIdx), amd64.R10, amd64.R11)
	} else {
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
		c.a.TESTQ(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lMiss)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(hof.TargetIdx)*4))
		c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
		lUvOpen := c.a.NewLabel()
		lUvDone := c.a.NewLabel()
		c.a.TESTL(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.NE, lUvOpen)
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RCX, jitUvClosed))
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.RCX, jitUvClosed+8))
		c.a.JMP(lUvDone)
		c.a.Bind(lUvOpen)
		c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
		c.a.CMPL(amd64.RDX, amd64.RAX)
		c.a.JCC(amd64.NE, lMiss)
		c.a.MOVSLQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
		c.a.SHLQImm(amd64.RDX, 4)
		c.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStack))
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RDX, 0))
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.RDX, 8))
		c.a.Bind(lUvDone)
	}

	// Resolve arrBase (RDI) and switch on arrKind (RAX).
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
	c.emitResolveFast(amd64.RDI, amd64.RDI, amd64.RDX)
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitTblArrKind))

	lRetTruePoll := c.a.NewLabel()
	lRetFalsePoll := c.a.NewLabel()
	lTryFloat := c.a.NewLabel()
	lTryGen := c.a.NewLabel()

	// Case 1: arrInt (tight 4-instruction native scan!).
	c.a.CMPLImm(amd64.RAX, int32(arrInt))
	c.a.JCC(amd64.NE, lTryFloat)
	lArrIntNotInt := c.a.NewLabel()
	c.a.TESTQ(amd64.R11, amd64.R11)
	c.a.JCC(amd64.NE, lArrIntNotInt)
	lIntLoop := c.a.NewLabel()
	c.a.Bind(lIntLoop)
	c.a.CMPQMem(amd64.R10, amd64.Indexed(amd64.RDI, amd64.R8, 8, 0))
	c.a.JCC(amd64.E, lRetTruePoll)
	c.a.ADDQImm(amd64.R8, 1)
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.LE, lIntLoop)
	c.a.JMP(lRetFalsePoll)
	c.a.Bind(lArrIntNotInt)
	c.a.CMPQImm(amd64.R11, int32(tagFloat))
	c.a.JCC(amd64.E, lMiss)
	c.a.JMP(lRetFalsePoll)

	// Case 2: arrFloat.
	c.a.Bind(lTryFloat)
	c.a.CMPLImm(amd64.RAX, int32(arrFloat))
	c.a.JCC(amd64.NE, lTryGen)
	lArrFltNotFlt := c.a.NewLabel()
	c.a.CMPQImm(amd64.R11, int32(tagFloat))
	c.a.JCC(amd64.NE, lArrFltNotFlt)
	c.a.MOVQToX(amd64.XMM0, amd64.R10)
	lFltLoop := c.a.NewLabel()
	lFltNext := c.a.NewLabel()
	c.a.Bind(lFltLoop)
	c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RDI, amd64.R8, 8, 0))
	c.a.MOVQToX(amd64.XMM1, amd64.RAX)
	c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
	c.a.JCC(amd64.P, lFltNext)
	c.a.JCC(amd64.E, lRetTruePoll)
	c.a.Bind(lFltNext)
	c.a.ADDQImm(amd64.R8, 1)
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.LE, lFltLoop)
	c.a.JMP(lRetFalsePoll)
	c.a.Bind(lArrFltNotFlt)
	c.a.TESTQ(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, lMiss)
	c.a.JMP(lRetFalsePoll)

	// Case 3: arrGeneric (requires arr.metaRef == 0 so nil entries cannot trigger __index).
	c.a.Bind(lTryGen)
	c.a.CMPLImm(amd64.RAX, int32(arrGeneric))
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lMiss)

	// Convert R8/R9 to element pointers (&arr[startIdx], &arr[endIdx]).
	c.a.SHLQImm(amd64.R8, 4)
	c.a.ADDQ(amd64.R8, amd64.RDI)
	c.a.SHLQImm(amd64.R9, 4)
	c.a.ADDQ(amd64.R9, amd64.RDI)

	lGenTryInt := c.a.NewLabel()
	// Subcase 3a: target is tagTable (e.g. node_pool:has_some / IdentitySet:contains).
	c.a.CMPQImm(amd64.R11, int32(tagTable))
	c.a.JCC(amd64.NE, lGenTryInt)
	// Verify target table has no __eq metamethod.
	lTgtNoEQ := c.a.NewLabel()
	c.emitResolveSmall(amd64.R10, amd64.RCX, amd64.RDX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblMetaRef))
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lTgtNoEQ)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblExtraVirtualProxyBit)
	c.a.JCC(amd64.NE, lTgtNoEQ)
	c.a.MOVL(amd64.RCX, amd64.RDX)
	c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitTblTMFlags))
	c.a.TESTQImm(amd64.RCX, 1<<TMEq)
	c.a.JCC(amd64.E, lMiss)
	c.a.Bind(lTgtNoEQ)

	lGenTblLoop := c.a.NewLabel()
	lGenTblNext := c.a.NewLabel()
	c.a.Bind(lGenTblLoop)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, 8), int32(tagTable))
	c.a.JCC(amd64.NE, lGenTblNext)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, 0))
	c.a.CMPQ(amd64.RAX, amd64.R10)
	c.a.JCC(amd64.E, lRetTruePoll)
	// Non-identical table element: check no __eq metamethod.
	c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblMetaRef))
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lGenTblNext)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblExtraVirtualProxyBit)
	c.a.JCC(amd64.NE, lGenTblNext)
	c.a.MOVL(amd64.RCX, amd64.RDX)
	c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitTblTMFlags))
	c.a.TESTQImm(amd64.RCX, 1<<TMEq)
	c.a.JCC(amd64.E, lMiss)
	c.a.Bind(lGenTblNext)
	c.a.ADDQImm(amd64.R8, 16)
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.BE, lGenTblLoop)
	c.a.JMP(lRetFalsePoll)

	// Subcase 3b: target is tagInt.
	c.a.Bind(lGenTryInt)
	c.a.TESTQ(amd64.R11, amd64.R11)
	c.a.JCC(amd64.NE, lMiss)
	lGenIntLoop := c.a.NewLabel()
	lGenIntNotInt := c.a.NewLabel()
	lGenIntNext := c.a.NewLabel()
	c.a.Bind(lGenIntLoop)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, 8))
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lGenIntNotInt)
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R8, 0))
	c.a.JCC(amd64.E, lRetTruePoll)
	c.a.JMP(lGenIntNext)
	c.a.Bind(lGenIntNotInt)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.E, lMiss)
	c.a.Bind(lGenIntNext)
	c.a.ADDQImm(amd64.R8, 16)
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.BE, lGenIntLoop)
	c.a.JMP(lRetFalsePoll)

	// Deduct poll count and return true/false.
	c.a.Bind(lRetTruePoll)
	c.a.SUBQMem(x64Poll, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.Bind(lRetTrue)
	if hof.IsTail {
		c.a.XORL(amd64.R10, amd64.R10)
		c.a.MOVImm32(amd64.R11, uint32(tagTrue))
		c.emitReturn1Loaded()
	} else {
		if hof.CallC == 2 {
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagTrue))
		}
		c.a.JMP(c.pcLabels[callPC+1])
	}

	c.a.Bind(lRetFalsePoll)
	c.a.SUBQMem(x64Poll, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.Bind(lRetFalse)
	if hof.IsTail {
		c.a.XORL(amd64.R10, amd64.R10)
		c.a.MOVImm32(amd64.R11, uint32(tagFalse))
		c.emitReturn1Loaded()
	} else {
		if hof.CallC == 2 {
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
		}
		c.a.JMP(c.pcLabels[callPC+1])
	}

	c.a.Bind(lMiss)
}
