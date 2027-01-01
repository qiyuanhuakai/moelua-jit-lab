//go:build amd64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math/bits"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/amd64"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// Allocatable register banks for AMD64 Tier-2 optimizing loop IR.
// RBX=ctx, R12=regs, R13=pagePtrs, R14=g, R15=poll, RBP/RSP stay pinned to baseline.
// RAX, RCX, RDX are reserved emitter scratch GPRs (free for IDIV/CQO, shifts via CL, spills, resolveFast).
// XMM0..XMM11 are allocatable FP regs; XMM12..XMM14 are scratch; XMM15 stays zero (Go ABIInternal).
var (
	x64OptGPRs = [6]amd64.Reg{
		amd64.RSI, amd64.RDI, amd64.R8, amd64.R9, amd64.R10, amd64.R11,
	}
	x64OptFPs = [12]amd64.XReg{
		amd64.XMM0, amd64.XMM1, amd64.XMM2, amd64.XMM3,
		amd64.XMM4, amd64.XMM5, amd64.XMM6, amd64.XMM7,
		amd64.XMM8, amd64.XMM9, amd64.XMM10, amd64.XMM11,
	}
	x64AllScratchFPs = [14]amd64.XReg{
		amd64.XMM0, amd64.XMM1, amd64.XMM2, amd64.XMM3,
		amd64.XMM4, amd64.XMM5, amd64.XMM6, amd64.XMM7,
		amd64.XMM8, amd64.XMM9, amd64.XMM10, amd64.XMM11,
		amd64.XMM12, amd64.XMM13,
	}
)

const (
	x64OptNumGPR    = len(x64OptGPRs)
	x64OptNumFP     = len(x64OptFPs)
	x64OptMaxSpills = 32
)

type x64OptLoopRef struct {
	reg       *ir.LoopRegion
	entryLbl  amd64.Label
	resumeLbl amd64.Label
	baseLbl   amd64.Label
}

type x64OptEmit struct {
	c               *x64Baseline
	a               *amd64.Assembler
	reg             *ir.LoopRegion
	alloc           *ir.AllocResult
	ref             *x64OptLoopRef
	preFail         amd64.Label
	preFailBlock    amd64.Label
	hasPreFailBlock bool
	preFailBlockAll bool
	seqNeedGrow     amd64.Label
	seqAppendActive bool
	tailPeelActive  bool
	deopt           amd64.Label
	pollLbl         amd64.Label

	cntVal   ir.ValID
	stepVal  ir.ValID
	idxVar   int
	fusedLoc map[ir.ValID]ir.RegLoc
}

func (c *x64Baseline) emitAllOptLoops() {
	for _, ref := range c.optLoops {
		e := &x64OptEmit{
			c:       c,
			a:       c.a,
			reg:     ref.reg,
			alloc:   ref.reg.Alloc,
			ref:     ref,
			cntVal:  ir.NoVal,
			stepVal: ir.NoVal,
			idxVar:  -1,
		}
		e.emit()
	}
}

func (e *x64OptEmit) spillMem(slot int8) amd64.Mem {
	if slot < 0 || slot >= x64OptMaxSpills {
		panic("jit/amd64: invalid optSpill slot")
	}
	return amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(slot)*8)
}

func (e *x64OptEmit) loadG(loc ir.RegLoc, scratch amd64.Reg) amd64.Reg {
	if loc.Phys >= 0 {
		return x64OptGPRs[loc.Phys]
	}
	e.a.MOVQLoad(scratch, e.spillMem(loc.Spill))
	return scratch
}

func (e *x64OptEmit) storeG(loc ir.RegLoc, src amd64.Reg) {
	if loc.Phys >= 0 {
		dst := x64OptGPRs[loc.Phys]
		if dst != src {
			e.a.MOVQ(dst, src)
		}
		return
	}
	e.a.MOVQStore(e.spillMem(loc.Spill), src)
}

func (e *x64OptEmit) loadF(loc ir.RegLoc, scratch amd64.XReg) amd64.XReg {
	if loc.Phys >= 0 {
		return x64OptFPs[loc.Phys]
	}
	e.a.MOVSDLoad(scratch, e.spillMem(loc.Spill))
	return scratch
}

func (e *x64OptEmit) dstG(loc ir.RegLoc, scratch amd64.Reg) amd64.Reg {
	if loc.Phys >= 0 {
		return x64OptGPRs[loc.Phys]
	}
	return scratch
}

func (e *x64OptEmit) dstF(loc ir.RegLoc, scratch amd64.XReg) amd64.XReg {
	if loc.Phys >= 0 {
		return x64OptFPs[loc.Phys]
	}
	return scratch
}

func (e *x64OptEmit) storeF(loc ir.RegLoc, src amd64.XReg) {
	if loc.Phys >= 0 {
		dst := x64OptFPs[loc.Phys]
		if dst != src {
			e.a.MOVAPD(dst, src)
		}
		return
	}
	e.a.MOVSDStore(e.spillMem(loc.Spill), src)
}

func (e *x64OptEmit) emit() {
	for i := range e.reg.Preheader {
		switch e.reg.Preheader[i].Op {
		case ir.OpLoopCnt:
			e.cntVal = e.reg.Preheader[i].ID
		case ir.OpLoopStep:
			e.stepVal = e.reg.Preheader[i].ID
		}
	}
	for i, lv := range e.reg.Vars {
		if lv.IsForIdx {
			e.idxVar = i
			break
		}
	}
	if e.reg.Kind == ir.LoopForInt {
		e.emitForIntLoop()
	} else {
		e.emitWhileLoop()
	}
}

func (e *x64OptEmit) emitForIntLoop() {
	a := int(e.reg.ForBase)
	e.preFail = e.a.NewLabel()
	e.seqNeedGrow = e.a.NewLabel()
	e.seqAppendActive = e.reg.SeqAppend != nil && e.reg.Alg == nil && e.alloc.UsedSpills <= 30
	e.tailPeelActive = e.reg.TailPeelBCE != nil && !e.seqAppendActive && e.reg.Alg == nil && e.alloc.UsedSpills <= 30
	lEarlyPreFail := e.a.NewLabel()
	lBodyFail := e.c.pcLabels[e.reg.BodyPC]
	e.deopt = e.a.NewLabel()
	e.pollLbl = e.a.NewLabel()

	// --- Entry from OP_FORPREP ---
	e.a.Bind(e.ref.entryLbl)
	useBlockedFor := e.reg.HasInvariantReceiver || hasArrStore(e.reg) || hasGuardShape(e.reg)
	if useBlockedFor {
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), 0)
	}
	e.c.loadReg(a, amd64.RSI, amd64.RAX)
	e.c.loadReg(a+1, amd64.RDI, amd64.RCX)
	e.c.loadReg(a+2, amd64.R8, amd64.RDX)
	e.a.ORQ(amd64.RAX, amd64.RCX)
	e.a.ORQ(amd64.RAX, amd64.RDX)
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.NE, e.ref.baseLbl)

	lCommon := e.a.NewLabel()
	if e.reg.HasConstStep && e.reg.ConstStep == 1 {
		e.a.CMPQImm(amd64.R8, 1)
		e.a.JCC(amd64.NE, e.ref.baseLbl)
		e.a.CMPQ(amd64.RSI, amd64.RDI)
		e.a.JCC(amd64.G, e.c.pcLabels[e.reg.ExitPC])
		e.a.MOVQ(amd64.RAX, amd64.RDI)
		e.a.SUBQ(amd64.RAX, amd64.RSI)
		e.a.JMP(lCommon)
	} else if e.reg.HasConstStep && e.reg.ConstStep == -1 {
		e.a.CMPQImm(amd64.R8, -1)
		e.a.JCC(amd64.NE, e.ref.baseLbl)
		e.a.CMPQ(amd64.RSI, amd64.RDI)
		e.a.JCC(amd64.L, e.c.pcLabels[e.reg.ExitPC])
		e.a.MOVQ(amd64.RAX, amd64.RSI)
		e.a.SUBQ(amd64.RAX, amd64.RDI)
		e.a.JMP(lCommon)
	} else {
		e.a.TESTQ(amd64.R8, amd64.R8)
		e.a.JCC(amd64.E, e.ref.baseLbl)

		lNeg := e.a.NewLabel()
		lStepNot1 := e.a.NewLabel()
		lStorePrep := e.a.NewLabel()
		e.a.CMPQImm(amd64.R8, 0)
		e.a.JCC(amd64.L, lNeg)
		e.a.CMPQ(amd64.RSI, amd64.RDI)
		e.a.JCC(amd64.G, e.c.pcLabels[e.reg.ExitPC])
		e.a.MOVQ(amd64.RAX, amd64.RDI)
		e.a.SUBQ(amd64.RAX, amd64.RSI)
		e.a.CMPQImm(amd64.R8, 1)
		e.a.JCC(amd64.NE, lStepNot1)
		e.a.JMP(lStorePrep)
		e.a.Bind(lStepNot1)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.a.DIVQ(amd64.R8)
		e.a.JMP(lStorePrep)

		e.a.Bind(lNeg)
		e.a.CMPQ(amd64.RSI, amd64.RDI)
		e.a.JCC(amd64.L, e.c.pcLabels[e.reg.ExitPC])
		e.a.MOVQ(amd64.RAX, amd64.RSI)
		e.a.SUBQ(amd64.RAX, amd64.RDI)
		e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R8, 1))
		e.a.NEGQ(amd64.RCX)
		e.a.ADDQImm(amd64.RCX, 1)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.a.DIVQ(amd64.RCX)

		e.a.Bind(lStorePrep)
		// Defer storing R[a..a+2] to lEarlyPreFail/preFail/pollLbl/deopt (dead on normal exit!).
		e.a.JMP(lCommon)
	}

	// --- OSR Re-entry from baseline OP_FORLOOP ---
	e.a.Bind(e.ref.resumeLbl)
	if useBlockedFor {
		e.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), int32(e.reg.EndPC+1))
		e.a.JCC(amd64.E, lBodyFail)
	}
	e.c.loadReg(a, amd64.RAX, amd64.RCX)
	e.c.loadReg(a+1, amd64.R8, amd64.RDX)
	e.c.loadReg(a+2, amd64.RSI, amd64.RDI)
	e.a.ORQ(amd64.RCX, amd64.RDX)
	e.a.ORQ(amd64.RCX, amd64.RDI)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.NE, lBodyFail)
	if e.reg.HasConstStep {
		e.a.MOVImm64(amd64.RCX, uint64(e.reg.ConstStep))
		e.a.CMPQ(amd64.R8, amd64.RCX)
		e.a.JCC(amd64.NE, lBodyFail)
	}

	// Common preheader: RAX=cnt, R8=step, RSI=idx
	e.a.Bind(lCommon)
	// Ensure at least 1 poll unit before entering iteration 1 so pollLbl can never
	// materialize ZeroInit LoopVars before the first iteration executes.
	e.a.CMPQImm(x64Poll, 0)
	e.a.JCC(amd64.LE, lEarlyPreFail)
	e.a.MOVImm64(amd64.RCX, uint64(1)<<60)
	e.a.CMPQ(amd64.RAX, amd64.RCX)
	e.a.JCC(amd64.AE, lEarlyPreFail)

	// Move idx->RDX and step->RCX so storing into allocated x64OptGPRs never clobbers RSI/R8.
	e.a.MOVQ(amd64.RDX, amd64.RSI)
	e.a.MOVQ(amd64.RCX, amd64.R8)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if !e.reg.HasConstStep && e.stepVal != ir.NoVal {
		e.storeG(e.alloc.ValLoc[e.stepVal], amd64.RCX)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], amd64.RDX)

	e.preFailBlock = e.a.NewLabel()
	e.hasPreFailBlock = useBlockedFor
	e.preFailBlockAll = hasArrStore(e.reg)
	e.emitPreheader(e.preFail)
	if e.tailPeelActive {
		tp := e.reg.TailPeelBCE
		startR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
		if startR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, startR)
		}
		offR := e.loadG(e.alloc.ValLoc[tp.SubOff], amd64.RCX)
		e.a.SUBQ(amd64.RAX, offR) // RAX = hi = start - off
		e.a.JCC(amd64.O, e.preFail)
		e.a.CMPQImm(amd64.RAX, 1)
		e.a.JCC(amd64.L, e.preFail)
		lenR := e.loadG(e.alloc.LenLoc[tp.ArrVal], amd64.RDX)
		e.a.CMPQ(amd64.RAX, lenR)
		e.a.JCC(amd64.G, e.preFail)
		cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RCX) // cnt = total_iters - 1 >= 0
		e.a.CMPQ(cntR, amd64.RAX)
		e.a.JCC(amd64.A, e.preFail) // cnt > hi => lo < 0
		e.a.SETCC(amd64.E, amd64.RDX)
		e.a.MOVZXBQReg(amd64.RDX, amd64.RDX) // peelRem = (cnt == hi) ? 1 : 0
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
	}
	if useBlockedFor && !hasGuardSelfShape(e.reg) {
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), 0)
	}

	for i, lv := range e.reg.Vars {
		if lv.IsForIdx {
			continue
		}
		e.copyValToLoc(lv.InitVal, e.alloc.VarLoc[i], lv.Type.IsFPReg())
	}

	// rem = cnt + 1
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.ADDQImm(remR, 1)
	skipIter1Mat := e.reg.HasNumFloatInit || hasZeroInitVar(e.reg)
	if skipIter1Mat && e.tailPeelActive {
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptInitRem), remR)
	}
	if e.seqAppendActive {
		// Cap rem to capAvail (optSpill[31]); stash excess in optSpill[31] for Tier-1 grow step.
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.XORL(amd64.RDX, amd64.RDX)
		lNoCap := e.a.NewLabel()
		e.a.CMPQ(remR, amd64.RCX)
		e.a.JCC(amd64.BE, lNoCap)
		e.a.MOVQ(amd64.RDX, remR)
		e.a.SUBQ(amd64.RDX, amd64.RCX)
		e.a.MOVQ(remR, amd64.RCX)
		e.a.Bind(lNoCap)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
	} else if e.tailPeelActive {
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.SUBQ(remR, amd64.RCX)
	}
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	if skipIter1Mat && !e.tailPeelActive {
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptInitRem), remR)
	}

	// --- Strip-mined Outer Chunk Loop ---
	lChunkTop := e.a.NewLabel()
	lScalarLoop := e.a.NewLabel()
	lChunkDone := e.a.NewLabel()

	e.a.Bind(lChunkTop)
	e.a.CMPQImm(x64Poll, 0)
	e.a.JCC(amd64.LE, e.pollLbl)

	if e.reg.HasInnerFor {
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem), 0)
	} else {
		remCur := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
		e.a.MOVQ(amd64.RAX, remCur)
		e.a.CMPQ(amd64.RAX, x64Poll)
		e.a.CMOVQ(amd64.G, amd64.RAX, x64Poll)
		e.a.MOVQ(amd64.RCX, remCur)
		e.a.SUBQ(amd64.RCX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem), amd64.RCX)
		e.a.SUBQ(x64Poll, amd64.RAX)
		e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	}

	if e.reg.Alg != nil {
		startLen := e.a.Len()
		switch e.reg.Alg.Kind {
		case ir.AlgR1IntArithRed:
			e.emitAlgR1(e.reg.Alg, lScalarLoop, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR1IntArithRed, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		case ir.AlgR2AffineRecur:
			if e.alloc.UsedSpills <= 26 {
				e.emitAlgR2(e.reg.Alg, lScalarLoop, lChunkDone)
				if e.c.algSink != nil {
					e.c.algSink.RecordEmit(ir.AlgR2AffineRecur, e.a.Len()-startLen, ir.AlgRejectNone)
				}
			} else if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR2AffineRecur, 0, ir.AlgRejectRegPressure)
			}
		case ir.AlgR3LinRec2Recur:
			if e.tryEmitAlgR3Subring(e.reg.Alg, lScalarLoop, lChunkDone) {
				if e.c.algSink != nil {
					e.c.algSink.RecordEmit(ir.AlgR3LinRec2Recur, e.a.Len()-startLen, ir.AlgRejectNone)
				}
			} else if e.alloc.UsedSpills <= 17 {
				e.emitAlgR3(e.reg.Alg, lScalarLoop, lChunkDone)
				if e.c.algSink != nil {
					e.c.algSink.RecordEmit(ir.AlgR3LinRec2Recur, e.a.Len()-startLen, ir.AlgRejectNone)
				}
			} else if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR3LinRec2Recur, 0, ir.AlgRejectRegPressure)
			}
		case ir.AlgR4ExactFloatRed:
			e.emitAlgR4(e.reg.Alg, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR4ExactFloatRed, e.a.Len()-startLen, ir.AlgRejectNone)
			}
			if u := canUnroll(e.reg); u > 0 {
				e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
			}
		case ir.AlgR5DenseIntArrRed:
			if e.alloc.UsedSpills <= 25 {
				e.emitAlgR5(e.reg.Alg, lChunkDone)
				if e.c.algSink != nil {
					e.c.algSink.RecordEmit(ir.AlgR5DenseIntArrRed, e.a.Len()-startLen, ir.AlgRejectNone)
				}
			} else if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR5DenseIntArrRed, 0, ir.AlgRejectRegPressure)
			}
		case ir.AlgR6PeriodicDeadStore:
			e.emitAlgR6(e.reg.Alg, lScalarLoop)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR6PeriodicDeadStore, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		}
	} else if e.reg.Vec != nil {
		e.emitSSE2VecLoop(lScalarLoop, lChunkDone)
	} else if e.reg.PeriodicStrByte != nil && e.alloc.ValLoc[e.reg.PeriodicStrByte.StrVal].Phys >= 0 {
		startLen := e.a.Len()
		e.emitPeriodicStrByte(e.reg.PeriodicStrByte, lScalarLoop, lChunkDone)
		if e.c.algSink != nil {
			kind := ir.AlgR1IntArithRed
			if e.reg.PeriodicStrByte.IsFloat {
				kind = ir.AlgR4ExactFloatRed
			}
			e.c.algSink.RecordEmit(kind, e.a.Len()-startLen, ir.AlgRejectNone)
		}
	} else if ps := e.reg.PeriodicSeq; ps != nil {
		needSpills := 24
		if ps.HasSeq2 {
			needSpills = 19
		}
		lenOK := (ps.SrcKind == ir.PeriodicSrcStrByte || e.alloc.LenLoc[ps.SrcVal].Phys >= 0 || e.alloc.LenLoc[ps.SrcVal].Spill >= 0) &&
			(!ps.HasLut || e.alloc.LenLoc[ps.LutVal].Phys >= 0 || e.alloc.LenLoc[ps.LutVal].Spill >= 0) &&
			(!ps.HasSeq2 || ps.Src2Kind == ir.PeriodicSrcStrByte || e.alloc.LenLoc[ps.Src2Val].Phys >= 0 || e.alloc.LenLoc[ps.Src2Val].Spill >= 0)
		// Defense-in-depth: emitPeriodicSeq uses R11 as loop cursor; verify R11 is unpinned.
		noR11Conflict := true
		checkLoc := func(loc ir.RegLoc) {
			if !loc.IsFP && loc.Phys == 5 {
				noR11Conflict = false
			}
		}
		for _, loc := range e.alloc.VarLoc {
			checkLoc(loc)
		}
		checkLoc(e.alloc.ValLoc[e.cntVal])
		checkLoc(e.alloc.ValLoc[ps.SrcVal])
		if ps.SrcKind != ir.PeriodicSrcStrByte {
			checkLoc(e.alloc.LenLoc[ps.SrcVal])
		}
		if ps.HasLut {
			checkLoc(e.alloc.ValLoc[ps.LutVal])
			checkLoc(e.alloc.LenLoc[ps.LutVal])
		}
		if ps.HasSeq2 {
			checkLoc(e.alloc.ValLoc[ps.Src2Val])
			if ps.Src2Kind != ir.PeriodicSrcStrByte {
				checkLoc(e.alloc.LenLoc[ps.Src2Val])
			}
			if !ps.HasConstP2 {
				checkLoc(e.alloc.ValLoc[ps.Period2Val])
			}
		}
		if !ps.HasConstP {
			checkLoc(e.alloc.ValLoc[ps.PeriodVal])
		}
		if e.alloc.UsedSpills <= needSpills && lenOK && noR11Conflict {
			startLen := e.a.Len()
			e.emitPeriodicSeq(ps, lScalarLoop, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR7PeriodicSeqRed, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		} else if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR7PeriodicSeqRed, 0, ir.AlgRejectRegPressure)
		}
	} else if pa := e.reg.PeriodicAdd; pa != nil && e.alloc.ValLoc[pa.ArrVal].Phys >= 0 && (!pa.IsTableField || e.alloc.UsedSpills <= 31) {
		startLen := e.a.Len()
		e.emitPeriodicAddFArrFast(*pa, lChunkDone)
		if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR4ExactFloatRed, e.a.Len()-startLen, ir.AlgRejectNone)
		}
		if u := canUnroll(e.reg); u > 0 {
			e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
		}
	} else if e.reg.ZeroBody {
		startLen := e.a.Len()
		e.emitZeroBodyLoop(lChunkDone)
		if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR1IntArithRed, e.a.Len()-startLen, ir.AlgRejectNone)
		}
	} else if e.reg.IdempStore != nil {
		e.emitIdempSlotStore(e.reg.IdempStore, lChunkDone)
		if u := canUnroll(e.reg); u > 0 {
			e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
		}
	} else if e.reg.MetaNewInc != nil {
		startLen := e.a.Len()
		e.emitMetaNewIndexIncFast(e.reg.MetaNewInc, lChunkDone)
		if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR1IntArithRed, e.a.Len()-startLen, ir.AlgRejectNone)
		}
	} else if e.c.algFlags&ir.AlgEnabled != 0 && e.c.algFlags&ir.AlgR3LinRec2 != 0 && e.c.algFlags&ir.AlgDryRun == 0 {
		if shiftV, addV, ok := matchFibRecurrence(e.reg); ok &&
			e.alloc.VarLoc[shiftV].Phys >= 0 && e.alloc.VarLoc[addV].Phys >= 0 &&
			e.alloc.VarLoc[shiftV] != e.alloc.VarLoc[addV] &&
			e.alloc.ValLoc[e.cntVal] != e.alloc.VarLoc[shiftV] &&
			e.alloc.ValLoc[e.cntVal] != e.alloc.VarLoc[addV] &&
			e.alloc.VarLoc[e.idxVar] != e.alloc.VarLoc[shiftV] &&
			e.alloc.VarLoc[e.idxVar] != e.alloc.VarLoc[addV] {
			startLen := e.a.Len()
			e.emitFib2xLoop(shiftV, addV, lScalarLoop, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR3LinRec2Recur, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		} else if u := canUnroll(e.reg); u > 0 {
			e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
		}
	} else if u := canUnroll(e.reg); u > 0 {
		e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
	}

	e.a.Bind(lScalarLoop)
	blockLabels := make([]amd64.Label, len(e.reg.Blocks))
	for i := range e.reg.Blocks {
		blockLabels[i] = e.a.NewLabel()
	}
	for i, blk := range e.reg.Blocks {
		e.a.Bind(blockLabels[i])
		if i == 2 && e.reg.InnerRowVec != nil {
			e.emitInnerRowVec(e.reg.InnerRowVec, blockLabels[3])
			continue
		}
		if i == 2 && e.reg.InnerGatherDot != nil && e.alloc.UsedSpills <= 28 &&
			e.alloc.VarLoc[e.reg.InnerGatherDot.SumVar].Phys >= 0 {
			e.emitInnerGatherDot(e.reg.InnerGatherDot, blockLabels[3])
			continue
		}
		if i == 2 && e.reg.InnerRowSOR != nil && e.alloc.UsedSpills <= 24 {
			e.emitInnerRowSOR(e.reg.InnerRowSOR, blockLabels[3])
			continue
		}
		cmpIdx, notIdx, invert := findFusedCond(blk)
		e.emitBlockInsts(blk, cmpIdx, notIdx)
		e.emitBlockTerm(blk, blockLabels, lScalarLoop, lChunkDone, true, cmpIdx, invert)
	}

	e.a.Bind(lChunkDone)
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
	lFinish := e.a.NewLabel()
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lFinish)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.JMP(lChunkTop)

	e.a.Bind(lFinish)
	if e.seqAppendActive || e.tailPeelActive {
		if e.seqAppendActive {
			e.emitSeqAppendCommitLen()
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		lRemAllDone := e.a.NewLabel()
		e.a.TESTQ(amd64.RAX, amd64.RAX)
		e.a.JCC(amd64.E, lRemAllDone)
		e.a.SUBQImm(amd64.RAX, 1)
		e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
		e.emitStoreForStepAndIdx(a)
		e.emitMaterializeVars(false)
		e.a.JMP(e.c.pcLabels[e.reg.BodyPC])
		e.a.Bind(lRemAllDone)
	}
	e.emitMaterializeVars(true)
	e.a.JMP(e.c.pcLabels[e.reg.ExitPC])

	e.a.Bind(e.pollLbl)
	if e.seqAppendActive {
		e.emitSeqAppendCommitLen()
	}
	remP := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if e.seqAppendActive || e.tailPeelActive {
		if remP != amd64.RAX {
			e.a.MOVQ(amd64.RAX, remP)
		}
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.SUBQImm(amd64.RAX, 1)
	} else {
		e.a.LEAQ(amd64.RAX, amd64.BaseDisp(remP, -1))
	}
	e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
	e.emitStoreForStepAndIdx(a)
	e.emitMaterializeVars(false)
	e.a.JMP(e.c.poll(e.reg.BodyPC))

	e.a.Bind(e.deopt)
	if e.seqAppendActive {
		e.emitSeqAppendCommitLen()
	}
	if useBlockedFor {
		if hasGuardSelfShape(e.reg) {
			// Allow up to 3 deopts per FORPREP invocation so dynamic OP_SELF ICs
			// (1-way or 2-way polymorphic) can warm newly allocated class shapes in baseline.
			lStrikeDone := e.a.NewLabel()
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxBlockedFor))
			e.a.CMPQImm(amd64.RAX, -2)
			lDoBlock := e.a.NewLabel()
			e.a.JCC(amd64.LE, lDoBlock)
			e.a.SUBQImm(amd64.RAX, 1)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), amd64.RAX)
			e.a.JMP(lStrikeDone)
			e.a.Bind(lDoBlock)
			e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), int32(e.reg.EndPC+1))
			e.a.Bind(lStrikeDone)
		} else {
			e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), int32(e.reg.EndPC+1))
		}
	}
	remD := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if remD != amd64.RAX {
		e.a.MOVQ(amd64.RAX, remD)
	}
	e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
	if e.seqAppendActive || e.tailPeelActive {
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
	}
	if skipIter1Mat {
		lDoMat := e.a.NewLabel()
		e.a.CMPQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptInitRem))
		e.a.JCC(amd64.NE, lDoMat)
		// Iteration-1 deopt before any mutation: skip materializing converted float or
		// ZeroInit LoopVars so incoming Lua values stay bit-exact!
		e.a.SUBQImm(amd64.RAX, 1)
		e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
		e.emitStoreForStepAndIdx(a)
		e.a.JMP(e.c.pcLabels[e.reg.BodyPC])
		e.a.Bind(lDoMat)
	}
	e.a.SUBQImm(amd64.RAX, 1)
	e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
	e.emitStoreForStepAndIdx(a)
	e.emitMaterializeVars(false)
	e.a.JMP(e.c.pcLabels[e.reg.BodyPC])

	e.a.Bind(lEarlyPreFail)
	e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
	e.c.storeRegTagImm(a+1, amd64.R8, int32(tagInt))
	e.c.storeRegTagImm(a+2, amd64.RSI, int32(tagInt))
	e.a.JMP(lBodyFail)

	e.a.Bind(e.seqNeedGrow)
	cntNG := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.c.storeRegTagImm(a, cntNG, int32(tagInt))
	e.emitStoreForStepAndIdx(a)
	e.a.JMP(lBodyFail)

	e.a.Bind(e.preFailBlock)
	if useBlockedFor {
		if hasGuardSelfShape(e.reg) {
			lStrikeDone := e.a.NewLabel()
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxBlockedFor))
			e.a.CMPQImm(amd64.RAX, -3)
			lDoBlock := e.a.NewLabel()
			e.a.JCC(amd64.LE, lDoBlock)
			e.a.SUBQImm(amd64.RAX, 1)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), amd64.RAX)
			e.a.JMP(lStrikeDone)
			e.a.Bind(lDoBlock)
			e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), int32(e.reg.EndPC+1))
			e.a.Bind(lStrikeDone)
		} else {
			lFirstStrike := e.a.NewLabel()
			e.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), 0)
			e.a.JCC(amd64.E, lFirstStrike)
			e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), int32(e.reg.EndPC+1))
			e.a.JMP(e.preFail)
			e.a.Bind(lFirstStrike)
			e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxBlockedFor), -int32(e.reg.EndPC+1))
		}
	}
	e.a.Bind(e.preFail)
	cntPF := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.c.storeRegTagImm(a, cntPF, int32(tagInt))
	e.emitStoreForStepAndIdx(a)
	e.a.JMP(lBodyFail)
}

func (e *x64OptEmit) emitStoreForStepAndIdx(forBase int) {
	if e.reg.HasConstStep {
		e.a.MOVImm64(amd64.RAX, uint64(e.reg.ConstStep))
		e.c.storeRegTagImm(forBase+1, amd64.RAX, int32(tagInt))
	} else {
		stepR := e.loadG(e.alloc.ValLoc[e.stepVal], amd64.RAX)
		e.c.storeRegTagImm(forBase+1, stepR, int32(tagInt))
	}
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	e.c.storeRegTagImm(forBase+2, idxR, int32(tagInt))
}

func (e *x64OptEmit) emitWhileLoop() {
	e.preFail = e.ref.baseLbl
	e.deopt = e.a.NewLabel()
	e.pollLbl = e.a.NewLabel()

	e.a.Bind(e.ref.entryLbl)
	e.emitPreheader(e.preFail)
	for i, lv := range e.reg.Vars {
		e.copyValToLoc(lv.InitVal, e.alloc.VarLoc[i], lv.Type.IsFPReg())
	}
	hasZI := hasZeroInitVar(e.reg)
	if hasZI {
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptInitRem), 1)
	}

	blockLabels := make([]amd64.Label, len(e.reg.Blocks))
	for i := range e.reg.Blocks {
		blockLabels[i] = e.a.NewLabel()
	}
	lBack := e.a.NewLabel()

	for i, blk := range e.reg.Blocks {
		e.a.Bind(blockLabels[i])
		cmpIdx, notIdx, invert := findFusedCond(blk)
		if blk.InnerCopy != nil {
			ic := blk.InnerCopy
			srcR := e.loadG(e.alloc.ValLoc[ic.SrcArr], amd64.RAX)
			if srcR != amd64.RAX {
				e.a.MOVQ(amd64.RAX, srcR)
			}
			dstR := e.loadG(e.alloc.ValLoc[ic.DstArr], amd64.RDX)
			if dstR != amd64.RDX {
				e.a.MOVQ(amd64.RDX, dstR)
			}
			idxR := e.loadG(e.alloc.VarLoc[ic.IdxVar], amd64.RCX)
			if idxR != amd64.RCX {
				e.a.MOVQ(amd64.RCX, idxR)
			}
			cntR := e.loadG(e.alloc.VarLoc[ic.CntVar], amd64.R11)
			if cntR != amd64.R11 {
				e.a.MOVQ(amd64.R11, cntR)
			}
			srcDisp := int32((ic.SrcOff - 1) * 8)
			lVec := e.a.NewLabel()
			lTail := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPQImm(amd64.R11, 1)
			e.a.JCC(amd64.L, lTail)
			e.a.Bind(lVec)
			e.a.MOVDQULoad(amd64.XMM12, amd64.Indexed(amd64.RAX, amd64.RCX, 8, srcDisp))
			e.a.MOVDQUStore(amd64.Indexed(amd64.RDX, amd64.RCX, 8, -8), amd64.XMM12)
			e.a.ADDQImm(amd64.RCX, 2)
			e.a.SUBQImm(amd64.R11, 2)
			e.a.CMPQImm(amd64.R11, 1)
			e.a.JCC(amd64.GE, lVec)
			e.a.Bind(lTail)
			e.a.CMPQImm(amd64.R11, 0)
			e.a.JCC(amd64.L, lDone)
			e.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.RAX, amd64.RCX, 8, srcDisp))
			e.a.MOVQStore(amd64.Indexed(amd64.RDX, amd64.RCX, 8, -8), amd64.R11)
			e.a.Bind(lDone)
			e.a.JMP(blockLabels[ic.AfterBlk])
			continue
		}
		e.emitBlockInsts(blk, cmpIdx, notIdx)
		e.emitBlockTerm(blk, blockLabels, lBack, lBack, false, cmpIdx, invert)
	}

	e.a.Bind(lBack)
	if hasZI {
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptInitRem), 0)
	}
	e.a.SUBQImm(x64Poll, 1)
	e.a.JCC(amd64.LE, e.pollLbl)
	e.a.JMP(blockLabels[0])

	e.a.Bind(e.pollLbl)
	e.emitMaterializeVars(false)
	e.a.JMP(e.c.poll(e.reg.EntryPC))

	e.a.Bind(e.deopt)
	if hasZI {
		e.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptInitRem), 0)
		e.a.JCC(amd64.NE, e.ref.baseLbl)
	}
	e.emitMaterializeVars(false)
	e.a.JMP(e.ref.baseLbl)
}

func (e *x64OptEmit) emitMaterializeVars(onlyLiveOut bool) {
	for i, lv := range e.reg.Vars {
		if lv.IsClosedUV {
			if !lv.Written {
				continue
			}
			uvR := e.loadG(e.alloc.ValLoc[lv.ClosedUV], amd64.RCX)
			vR := e.loadG(e.alloc.VarLoc[i], amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(uvR, 0), vR)
			continue
		}
		if lv.IsForIdx || lv.Synthetic || lv.Type.IsArray() || !lv.Written {
			continue
		}
		if onlyLiveOut && !lv.LiveOut {
			continue
		}
		loc := e.alloc.VarLoc[i]
		switch lv.Type {
		case ir.TInt:
			r := e.loadG(loc, amd64.RAX)
			e.c.storeRegTagImm(int(lv.Slot), r, int32(tagInt))
		case ir.TFloat:
			f := e.loadF(loc, amd64.XMM12)
			e.a.MOVQFromX(amd64.RAX, f)
			e.c.storeRegTagImm(int(lv.Slot), amd64.RAX, int32(tagFloat))
		case ir.TBool:
			r := e.loadG(loc, amd64.RAX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(r, int32(tagFalse)))
			e.a.XORL(amd64.RAX, amd64.RAX)
			e.c.storeReg(int(lv.Slot), amd64.RAX, amd64.RCX)
		case ir.TTable:
			r := e.loadG(loc, amd64.RAX)
			if lv.ZeroInit {
				lSkipTbl := e.a.NewLabel()
				e.a.TESTQ(r, r)
				e.a.JCC(amd64.E, lSkipTbl)
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(r, jitTblSelf))
				e.c.storeRegTagImm(int(lv.Slot), amd64.RAX, int32(tagTable))
				e.a.Bind(lSkipTbl)
			} else {
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(r, jitTblSelf))
				e.c.storeRegTagImm(int(lv.Slot), amd64.RAX, int32(tagTable))
			}
		}
	}
}

func (e *x64OptEmit) copyValToLoc(srcID ir.ValID, dst ir.RegLoc, isFP bool) {
	src := e.alloc.ValLoc[srcID]
	if src == dst {
		return
	}
	if isFP {
		f := e.loadF(src, amd64.XMM12)
		e.storeF(dst, f)
	} else {
		r := e.loadG(src, amd64.RAX)
		e.storeG(dst, r)
	}
}

// --- Preheader Guards & Hoisting ---

func (e *x64OptEmit) emitGuardMetaIndexCore(tblR amd64.Reg, shapeRef uint32, icSlot, polyIdx, slot int32, protoIdx uint32, fail amd64.Label) {
	_ = shapeRef
	e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
	e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	e.a.JCC(amd64.NE, fail)
	e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
	e.a.JCC(amd64.E, fail)
	if slot >= 0 {
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblSlotsLen))
		e.a.CMPQImm(amd64.RCX, slot)
		e.a.JCC(amd64.BE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lExt)
		e.a.LEAQ(amd64.RCX, amd64.BaseDisp(tblR, jitTblInlineSlots))
		e.a.JMP(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
		e.a.Bind(lBase)
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, slot*16+jitValTag), int32(tagNil))
		e.a.JCC(amd64.NE, fail)
	}
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitBPIC))
	e.a.ADDQImm(amd64.RCX, icSlot*jitICSize)
	if polyIdx < 0 {
		e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitICKind), uint8(icMetaIndex))
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblShapeRef))
		e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICShapeRef))
		e.a.CMPL(amd64.RDX, amd64.RAX)
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICSlot))
		e.a.CMPLImm(amd64.RDX, slot)
		e.a.JCC(amd64.NE, fail)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICEpoch))
		e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		e.a.JCC(amd64.NE, fail)
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitICVal+jitValTag), int32(tagClosure))
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitICVal+jitValBits))
	} else {
		e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICPolyCount))
		e.a.CMPQImm(amd64.RDX, polyIdx)
		e.a.JCC(amd64.BE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitICPolyRef))
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.E, fail)
		e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
		e.a.ADDQImm(amd64.RCX, polyIdx*jitPolySize)
		e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitPolyKind), uint8(icMetaIndex))
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblShapeRef))
		e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitPolyShapeRef))
		e.a.CMPL(amd64.RDX, amd64.RAX)
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitPolySlot))
		e.a.CMPLImm(amd64.RDX, slot)
		e.a.JCC(amd64.NE, fail)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitPolyEpoch))
		e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		e.a.JCC(amd64.NE, fail)
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitPolyVal+jitValTag), int32(tagClosure))
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitPolyVal+jitValBits))
	}
	e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitClProtoIdx))
	e.a.MOVImm64(amd64.RDX, uint64(protoIdx))
	e.a.CMPL(amd64.RCX, amd64.RDX)
	e.a.JCC(amd64.NE, fail)
}

func (e *x64OptEmit) emitLoadProtoField(tblR amd64.Reg, loc ir.RegLoc, hasLoc bool, icSlot, constIdx int32, wantFloat, allowWiden bool, fail amd64.Label) {
	lProxyWalk := e.a.NewLabel()
	lCheckVal := e.a.NewLabel()
	lDone := e.a.NewLabel()

	// Save *Table in optVecTmp so fast path and proxy fallback can freely use RAX/RCX/RDX.
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), tblR)

	// Fast path: check warmed icProtoVal in bp.ic[icSlot].
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitBPIC))
	e.a.ADDQImm(amd64.RCX, icSlot*jitICSize)
	e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitICKind), uint8(icProtoVal))
	e.a.JCC(amd64.NE, lProxyWalk)
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblShapeRef))
	e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICShapeRef))
	e.a.CMPL(amd64.RDX, amd64.RAX)
	e.a.JCC(amd64.NE, lProxyWalk)
	lEpochOK := e.a.NewLabel()
	e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitICNoMeta), 0)
	e.a.JCC(amd64.NE, lEpochOK)
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICEpoch))
	e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
	e.a.JCC(amd64.NE, lProxyWalk)
	e.a.Bind(lEpochOK)
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICVal+jitValBits))
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICVal+jitValTag))
	e.a.JMP(lCheckVal)

	// Fallback: dynamic unpoisoned metaProxy walk (handles fresh proto tables across calls).
	e.a.Bind(lProxyWalk)
	if constIdx < 0 || e.alloc.UsedSpills > 30 {
		e.a.JMP(fail)
	} else {
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp)) // RAX = *Table (receiver)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
		e.a.TESTQImm(amd64.RCX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagHashBit))
		e.a.JCC(amd64.NE, fail)
		e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblMetaRef), 0)
		e.a.JCC(amd64.E, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.E, fail)
		e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX) // RCX = *Shape (receiver)
		e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitShapeFlags))
		e.a.ANDQImm(amd64.RDX, int32(shapeFlagMetaProxy|shapeFlagMetaProxyPoisoned))
		e.a.CMPQImm(amd64.RDX, int32(shapeFlagMetaProxy))
		e.a.JCC(amd64.NE, fail)
		// Save protoRef = sh.metaRef in optSpill[30].
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitShapeMetaRef))
		e.a.TESTL(amd64.RDX, amd64.RDX)
		e.a.JCC(amd64.E, fail)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RDX)
		// Verify key is absent (or tagNil) on receiver. Fast skip if receiver shape is empty (length == 0).
		lCheckProto := e.a.NewLabel()
		e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitShapeLength))
		e.a.TESTL(amd64.RDX, amd64.RDX)
		e.a.JCC(amd64.E, lCheckProto)

		e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), 32)
		lOwnWalk := e.a.NewLabel()
		lOwnNext := e.a.NewLabel()
		lOwnFound := e.a.NewLabel()
		e.a.Bind(lOwnWalk)
		e.a.TESTL(amd64.RAX, amd64.RAX)
		e.a.JCC(amd64.E, lCheckProto)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.SUBQImm(amd64.RDX, 1)
		e.a.JCC(amd64.B, fail)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
		e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = *Shape
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, constIdx*16+jitValTag))
		e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValTag))
		e.a.JCC(amd64.NE, lOwnNext)
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, constIdx*16+jitValBits))
		e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValBits))
		e.a.JCC(amd64.E, lOwnFound)
		e.a.Bind(lOwnNext)
		e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitShapeParentRef))
		e.a.JMP(lOwnWalk)
		e.a.Bind(lOwnFound)
		// Key exists in receiver's shape: must have tagNil (non-nil shadows __index).
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeSlot))
		e.a.CMPQImm(amd64.RCX, 128)
		e.a.JCC(amd64.AE, fail)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp)) // RAX = *Table (receiver)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblSlotsLen))
		e.a.CMPL(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.AE, fail)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
		lOwnExt := e.a.NewLabel()
		lOwnBase := e.a.NewLabel()
		e.a.TESTL(amd64.RDX, amd64.RDX)
		e.a.JCC(amd64.NE, lOwnExt)
		e.a.ADDQImm(amd64.RAX, jitTblInlineSlots)
		e.a.JMP(lOwnBase)
		e.a.Bind(lOwnExt)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RCX)
		e.a.MOVQ(amd64.RCX, amd64.RDX)
		e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.Bind(lOwnBase)
		e.a.SHLQImm(amd64.RCX, 4)
		e.a.ADDQ(amd64.RAX, amd64.RCX)
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitValTag), int32(tagNil))
		e.a.JCC(amd64.NE, fail)

		// Now resolve proto = *Table(optSpill[30]) and look up constIdx in proto's shape chain.
		e.a.Bind(lCheckProto)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = *Table (proto)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
		e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
		e.a.JCC(amd64.NE, fail)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
		e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
		e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), 32)
		lPWalk := e.a.NewLabel()
		lPNext := e.a.NewLabel()
		lPFound := e.a.NewLabel()
		e.a.Bind(lPWalk)
		e.a.TESTL(amd64.RAX, amd64.RAX)
		e.a.JCC(amd64.E, fail)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.SUBQImm(amd64.RDX, 1)
		e.a.JCC(amd64.B, fail)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
		e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = *Shape
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, constIdx*16+jitValTag))
		e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValTag))
		e.a.JCC(amd64.NE, lPNext)
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, constIdx*16+jitValBits))
		e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValBits))
		e.a.JCC(amd64.E, lPFound)
		e.a.Bind(lPNext)
		e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitShapeParentRef))
		e.a.JMP(lPWalk)
		e.a.Bind(lPFound)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeSlot))
		e.a.CMPQImm(amd64.RCX, 128)
		e.a.JCC(amd64.AE, fail)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp)) // RAX = *Table (proto)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblSlotsLen))
		e.a.CMPL(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.AE, fail)
		e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
		lPExt := e.a.NewLabel()
		lPBase := e.a.NewLabel()
		e.a.TESTL(amd64.RDX, amd64.RDX)
		e.a.JCC(amd64.NE, lPExt)
		e.a.ADDQImm(amd64.RAX, jitTblInlineSlots)
		e.a.JMP(lPBase)
		e.a.Bind(lPExt)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RCX)
		e.a.MOVQ(amd64.RCX, amd64.RDX)
		e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.Bind(lPBase)
		e.a.SHLQImm(amd64.RCX, 4)
		e.a.ADDQ(amd64.RAX, amd64.RCX)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitValTag))
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitValBits))
	}

	// lCheckVal: RAX = bits, RDX = tag
	e.a.Bind(lCheckVal)
	if wantFloat {
		lNotFlt := e.a.NewLabel()
		e.a.CMPQImm(amd64.RDX, int32(tagFloat))
		e.a.JCC(amd64.NE, lNotFlt)
		if hasLoc {
			e.a.MOVQToX(amd64.XMM12, amd64.RAX)
			e.storeF(loc, amd64.XMM12)
		}
		e.a.JMP(lDone)
		e.a.Bind(lNotFlt)
		if allowWiden {
			e.a.CMPQImm(amd64.RDX, int32(tagInt))
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.a.XORPD(amd64.XMM12, amd64.XMM12)
				e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			}
		} else {
			e.a.JMP(fail)
		}
	} else {
		e.a.CMPQImm(amd64.RDX, int32(tagInt))
		e.a.JCC(amd64.NE, fail)
		if hasLoc {
			e.storeG(loc, amd64.RAX)
		}
	}
	e.a.Bind(lDone)
}

func (e *x64OptEmit) emitGuardCalleeClosedInt(clR amd64.Reg, loc ir.RegLoc, hasLoc bool, uvIdx int32, touchedMask uint64, fail amd64.Label) {
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(clR, jitClUpvalsRef))
	e.a.TESTL(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, fail)
	e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, uvIdx*4))
	e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX) // RCX = *Upvalue
	lOpenUV := e.a.NewLabel()
	lHavePtr := e.a.NewLabel()
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
	e.a.TESTL(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.NE, lOpenUV)
	e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitUvClosed))
	e.a.JMP(lHavePtr)
	e.a.Bind(lOpenUV)
	e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	e.a.CMPL(amd64.RDX, amd64.RAX)
	e.a.JCC(amd64.NE, fail)
	e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	lOpenOK := e.a.NewLabel()
	e.a.CMPQ(amd64.RAX, amd64.RDX)
	e.a.JCC(amd64.B, lOpenOK)
	// Same-frame open upvalue: allow iff slot < 64 and not touched directly by the loop.
	e.a.MOVQ(amd64.RCX, amd64.RAX)
	e.a.SUBQ(amd64.RCX, amd64.RDX)
	e.a.CMPQImm(amd64.RCX, 64)
	e.a.JCC(amd64.AE, fail)
	e.a.MOVImm64(amd64.RDX, touchedMask)
	e.a.SHRQCL(amd64.RDX)
	e.a.TESTQImm(amd64.RDX, 1)
	e.a.JCC(amd64.NE, fail)
	e.a.Bind(lOpenOK)
	e.a.SHLQImm(amd64.RAX, 4)
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStack))
	e.a.ADDQ(amd64.RCX, amd64.RAX) // RCX = &stack[uv.stackIdx]
	e.a.Bind(lHavePtr)
	e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, 8), int32(tagInt))
	e.a.JCC(amd64.NE, fail)
	if hasLoc {
		e.storeG(loc, amd64.RCX)
	}
}

func (e *x64OptEmit) emitPreheader(defaultFail amd64.Label) {
	for i := range e.reg.Preheader {
		in := &e.reg.Preheader[i]
		if in.Dead {
			continue
		}
		fail := defaultFail
		if e.hasPreFailBlock && (e.preFailBlockAll || isInvariantPreheaderGuard(in.Op)) {
			fail = e.preFailBlock
		}
		loc := e.alloc.ValLoc[in.ID]
		hasLoc := loc.Phys >= 0 || loc.Spill >= 0
		switch in.Op {
		case ir.OpLoopCnt, ir.OpLoopStep, ir.OpLoopIdx, ir.OpLoadArrLen:
		case ir.OpConstInt:
			if hasLoc {
				e.a.MOVImm64(amd64.RAX, uint64(in.ImmI))
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpConstFloat:
			if hasLoc {
				e.a.MOVImm64(amd64.RAX, in.ImmU)
				e.a.MOVQToX(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpConstBool:
			if hasLoc {
				e.a.MOVImm64(amd64.RAX, uint64(in.ImmI))
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpModI:
			if hasLoc && in.ImmI > 0 {
				l := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.CQO()
				e.a.MOVImm64(amd64.RCX, uint64(in.ImmI))
				e.a.IDIVQ(amd64.RCX) // RDX = trunc rem in [-(K-1), K-1]
				e.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.RCX, 1, 0))
				e.a.TESTQ(amd64.RDX, amd64.RDX)
				e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
				e.storeG(loc, amd64.RDX)
			}
		case ir.OpSqrtF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
				if l != amd64.XMM12 {
					e.a.MOVAPD(amd64.XMM12, l)
				}
				e.a.SQRTSD(amd64.XMM12, amd64.XMM12)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpIntToFloat:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				e.a.XORPD(amd64.XMM12, amd64.XMM12)
				e.a.CVTSI2SDQ(amd64.XMM12, l)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpAddI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.ADDQ(amd64.RAX, r)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpAddIImm:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.MOVImm64(amd64.RCX, uint64(in.ImmI))
				e.a.ADDQ(amd64.RAX, amd64.RCX)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpSubI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.SUBQ(amd64.RAX, r)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpMulI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.IMULQ(amd64.RAX, r)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpNegI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.NEGQ(amd64.RAX)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpAndI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.ANDQ(amd64.RAX, r)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpOrI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.ORQ(amd64.RAX, r)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpXorI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.XORQ(amd64.RAX, r)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpShlI, ir.OpShrI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				e.emitLuaShift(in.Op == ir.OpShlI, l, r, loc)
			}
		case ir.OpBNotI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.NOTQ(amd64.RAX)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpSarI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.SARQImm(amd64.RAX, uint8(in.ImmI))
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpAbsI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.MOVQ(amd64.RCX, amd64.RAX)
				e.a.NEGQ(amd64.RCX)
				e.a.TESTQ(amd64.RAX, amd64.RAX)
				e.a.CMOVQ(amd64.L, amd64.RAX, amd64.RCX)
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpAddF:
			if hasLoc {
				e.emitFPBinOp(in, loc, e.a.ADDSD)
			}
		case ir.OpSubF:
			if hasLoc {
				e.emitFPBinOp(in, loc, e.a.SUBSD)
			}
		case ir.OpMulF:
			if hasLoc {
				e.emitFPBinOp(in, loc, e.a.MULSD)
			}
		case ir.OpDivF:
			if hasLoc {
				e.emitFPBinOp(in, loc, e.a.DIVSD)
			}
		case ir.OpNegF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
				if l != amd64.XMM12 {
					e.a.MOVAPD(amd64.XMM12, l)
				}
				e.a.MOVImm64(amd64.RAX, 0x8000000000000000)
				e.a.MOVQToX(amd64.XMM13, amd64.RAX)
				e.a.XORPD(amd64.XMM12, amd64.XMM13)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpAbsF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
				if l != amd64.XMM12 {
					e.a.MOVAPD(amd64.XMM12, l)
				}
				e.a.MOVImm64(amd64.RAX, 0x7FFFFFFFFFFFFFFF)
				e.a.MOVQToX(amd64.XMM13, amd64.RAX)
				e.a.ANDPD(amd64.XMM12, amd64.XMM13)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpGuardSlotTag:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			wantTag := int32(tagInt)
			if in.Type == ir.TFloat {
				wantTag = int32(tagFloat)
			}
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), wantTag)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardSlotCalleePro:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, off+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpUnboxInt:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.TESTQ(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpUnboxFloat:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.CMPQImm(amd64.RCX, int32(tagFloat))
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.a.MOVQToX(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpUnboxNumFloat:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			lFloat := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPQImm(amd64.RCX, int32(tagFloat))
			e.a.JCC(amd64.E, lFloat)
			e.a.TESTQ(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			}
			e.a.JMP(lDone)
			e.a.Bind(lFloat)
			if hasLoc {
				e.a.MOVQToX(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			}
			e.a.Bind(lDone)
		case ir.OpUnboxTable:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.CMPQImm(amd64.RCX, int32(tagTable))
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
				e.storeG(loc, amd64.RCX)
			}
		case ir.OpLenTable:
			var tblR amd64.Reg
			if in.NumArgs == 1 {
				tblR = e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RCX)
			} else {
				e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
				e.a.CMPQImm(amd64.RCX, int32(tagTable))
				e.a.JCC(amd64.NE, fail)
				e.c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
				tblR = amd64.RCX
			}
			e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(tblR, jitTblFlags))
			e.a.TESTQImm(amd64.RDX, (1<<jitTblFlagHashBit)|(1<<jitTblFlagMayHaveNilBit))
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(tblR, jitTblArrLen))
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpUnboxBool:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.SUBQImm(amd64.RCX, int32(tagFalse))
			e.a.CMPQImm(amd64.RCX, 1)
			e.a.JCC(amd64.A, fail)
			if hasLoc {
				e.storeG(loc, amd64.RCX)
			}
		case ir.OpGuardUpvalInt:
			e.emitLoadUpvalPre(int(in.AuxIdx), amd64.RAX, amd64.RCX, fail)
			e.a.TESTQ(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardUpvalFlt:
			e.emitLoadUpvalPre(int(in.AuxIdx), amd64.RAX, amd64.RCX, fail)
			e.a.CMPQImm(amd64.RCX, int32(tagFloat))
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.a.MOVQToX(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpGuardUpvalSqrt:
			e.emitLoadUpvalPre(int(in.AuxIdx), amd64.RAX, amd64.RCX, fail)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxSqrtIdx))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardUpvalAbs:
			e.emitLoadUpvalPre(int(in.AuxIdx), amd64.RAX, amd64.RCX, fail)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxAbsIdx))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardRegSqrt:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxSqrtIdx))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardRegAbs:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxAbsIdx))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardUpvalStrByte, ir.OpGuardUpvalStrSub, ir.OpGuardUpvalPCall, ir.OpGuardUpvalError:
			e.emitLoadUpvalPre(int(in.AuxIdx), amd64.RAX, amd64.RCX, fail)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			off := jitCtxStrByteIdx
			if in.Op == ir.OpGuardUpvalStrSub {
				off = jitCtxStrSubIdx
			} else if in.Op == ir.OpGuardUpvalPCall {
				off = jitCtxPCallIdx
			} else if in.Op == ir.OpGuardUpvalError {
				off = jitCtxErrorIdx
			}
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, off))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardTabUpPCall:
			e.emitLoadUpvalPre(int(in.UpvalIdx), amd64.RAX, amd64.RCX, fail)
			e.a.CMPQImm(amd64.RCX, int32(tagTable))
			e.a.JCC(amd64.NE, fail)
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX) // RAX = *Table (_ENV)
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxIC))
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.ADDQImm(amd64.RDX, in.AuxIdx*jitICSize) // RDX = *ICEntry
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RDX)
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RDX, jitICKind), uint8(icEnvSlot))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDX, jitICHolderRef))
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblSelf))
			e.a.CMPL(amd64.RDX, amd64.RCX)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
			e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
			e.a.JCC(amd64.E, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, fail)
			e.a.TESTQImm(amd64.RAX, -1<<31)
			e.a.JCC(amd64.NE, fail)
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX) // RAX = *tableHash
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitThashDictGen))
			e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RDX, jitICEpoch))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitThashNodesRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RCX) // RAX = *hashNode[0]
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, jitICSlot))
			e.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RCX, amd64.RCX, 4, 0))
			e.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RCX, 8, 0))
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitHNodeVal+8), int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitHNodeVal))
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxPCallIdx))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardRegStrByte, ir.OpGuardRegStrSub, ir.OpGuardRegPCall, ir.OpGuardRegError:
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			off := jitCtxStrByteIdx
			if in.Op == ir.OpGuardRegStrSub {
				off = jitCtxStrSubIdx
			} else if in.Op == ir.OpGuardRegPCall {
				off = jitCtxPCallIdx
			} else if in.Op == ir.OpGuardRegError {
				off = jitCtxErrorIdx
			}
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, off))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpUnboxStr:
			if in.UpvalIdx >= 0 {
				e.emitLoadUpvalPre(int(in.AuxIdx), amd64.RAX, amd64.RCX, fail)
			} else {
				e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			}
			e.a.CMPQImm(amd64.RCX, int32(tagString))
			e.a.JCC(amd64.NE, fail)
			e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitStrFlags))
			e.a.TESTQImm(amd64.RCX, int32(jitStrFlagExternal))
			e.a.JCC(amd64.NE, fail)
			e.storeG(loc, amd64.RAX)
		case ir.OpGuardStrLen:
			sR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(sR, jitStrLen))
			e.a.CMPQImm(amd64.RCX, int32(in.ImmI))
			e.a.JCC(amd64.L, fail)
		case ir.OpGuardICAddChain:
			if in.AuxIdx < 0 || int(in.AuxIdx) >= len(e.c.bp.icSlots) || e.c.bp.icSlots[in.AuxIdx] < 0 {
				e.a.JMP(fail)
				break
			}
			if in.ImmI >= 0 && (int(in.ImmI) >= len(e.c.bp.icSlots) || e.c.bp.icSlots[in.ImmI] < 0) {
				e.a.JMP(fail)
				break
			}
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxIC))
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxRootShapeRef))
			checkOne := func(pc, slotIdx int) {
				off := e.c.bp.icSlots[pc] * jitICSize
				e.a.CMPBMemImm(amd64.BaseDisp(amd64.RDX, off+jitICKind), uint8(icAddSlot))
				e.a.JCC(amd64.NE, fail)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, off+jitICShapeRef))
				e.a.CMPL(amd64.RAX, amd64.RCX)
				e.a.JCC(amd64.NE, fail)
				e.a.CMPLMemImm(amd64.BaseDisp(amd64.RDX, off+jitICSlot), int32(slotIdx))
				e.a.JCC(amd64.NE, fail)
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDX, off+jitICTargetShape))
				e.a.TESTL(amd64.RAX, amd64.RAX)
				e.a.JCC(amd64.E, fail)
			}
			checkOne(int(in.AuxIdx), 0)
			if in.ImmI >= 0 {
				checkOne(int(in.ImmI), 1)
			}
			e.storeG(loc, amd64.RAX)
		case ir.OpGuardCalleePro:
			if in.UpvalIdx >= 0 {
				e.emitLoadUpvalPre(int(in.UpvalIdx), amd64.RAX, amd64.RCX, fail)
			} else {
				e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			}
			e.a.CMPQImm(amd64.RCX, int32(tagClosure))
			e.a.JCC(amd64.NE, fail)
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardCalleeUpvalError, ir.OpGuardCalleeTabUpError:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			uvIdx := int32(in.AuxIdx)
			if in.Op == ir.OpGuardCalleeTabUpError {
				uvIdx = int32(in.UpvalIdx)
			}
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(clR, jitClUpvalsRef))
			e.a.TESTL(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, uvIdx*4))
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX) // RCX = *Upvalue
			lOpenUV := e.a.NewLabel()
			lHavePtr := e.a.NewLabel()
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.NE, lOpenUV)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitUvClosed))
			e.a.JMP(lHavePtr)
			e.a.Bind(lOpenUV)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
			e.a.CMPL(amd64.RDX, amd64.RAX)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
			if in.ImmI >= 0 {
				lOpenOK := e.a.NewLabel()
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.JCC(amd64.B, lOpenOK)
				e.a.ADDQImm(amd64.RDX, int32(in.ImmI))
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.JCC(amd64.NE, fail)
				e.a.Bind(lOpenOK)
			} else {
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.JCC(amd64.AE, fail)
			}
			e.a.SHLQImm(amd64.RAX, 4)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStack))
			e.a.ADDQ(amd64.RCX, amd64.RAX) // RCX = *Value
			e.a.Bind(lHavePtr)
			if in.Op == ir.OpGuardCalleeUpvalError {
				e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, 8), int32(tagStaticNative))
				e.a.JCC(amd64.NE, fail)
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
				e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxErrorIdx))
				e.a.TESTL(amd64.RDX, amd64.RDX)
				e.a.JCC(amd64.E, fail)
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.JCC(amd64.NE, fail)
			} else {
				// RCX = *Value holding callee _ENV table.
				e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, 8), int32(tagTable))
				e.a.JCC(amd64.NE, fail)
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
				e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = *Table
				e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
				e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
				e.a.JCC(amd64.E, fail)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
				e.a.TESTL(amd64.RCX, amd64.RCX)
				e.a.JCC(amd64.E, fail)
				e.a.TESTQImm(amd64.RCX, -1<<31)
				e.a.JCC(amd64.NE, fail)
				e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX) // RAX = *tableHash
				minLsize := int32(bits.Len32(uint32(in.AuxIdx)))
				if minLsize > 0 {
					e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitThashLsize))
					e.a.CMPQImm(amd64.RCX, minLsize)
					e.a.JCC(amd64.B, fail)
				}
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitThashNodesRef))
				e.a.TESTL(amd64.RAX, amd64.RAX)
				e.a.JCC(amd64.E, fail)
				e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = &nodes[0]
				if byteOff := int64(in.AuxIdx) * int64(jitHNodeSize); byteOff != 0 {
					e.a.MOVImm64(amd64.RCX, uint64(byteOff))
					e.a.ADDQ(amd64.RAX, amd64.RCX)
				}
				e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitHNodeKey+jitValTag), int32(in.ImmU))
				e.a.JCC(amd64.NE, fail)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitHNodeKey+jitValBits))
				e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
				e.a.CMPQ(amd64.RCX, amd64.RDX)
				e.a.JCC(amd64.NE, fail)
				e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitHNodeVal+jitValTag), int32(tagStaticNative))
				e.a.JCC(amd64.NE, fail)
				e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitHNodeVal+jitValBits))
				e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxErrorIdx))
				e.a.TESTL(amd64.RDX, amd64.RDX)
				e.a.JCC(amd64.E, fail)
				e.a.CMPQ(amd64.RCX, amd64.RDX)
				e.a.JCC(amd64.NE, fail)
			}
		case ir.OpLoadUniformClosureUV:
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, fail)
			}
			cacheOff := jitCtxOptUVCache0
			if in.AuxIdx == 1 {
				cacheOff = jitCtxOptUVCache1
			}
			e.a.MOVQLoad(amd64.RAX, amd64.Indexed(x64Ctx, amd64.RCX, 8, cacheOff))
			e.storeG(loc, amd64.RAX)
		case ir.OpGuardCalleeClosedInt:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.emitGuardCalleeClosedInt(clR, loc, hasLoc, in.AuxIdx, in.ImmU, fail)
		case ir.OpGuardCalleeUpvalArr:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(clR, jitClUpvalsRef))
			e.a.TESTL(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(in.AuxIdx*4)))
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
			e.a.CMPLMemImm(amd64.BaseDisp(amd64.RCX, jitUvOwnerRef), 0)
			e.a.JCC(amd64.NE, fail)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitUvClosed+8), int32(tagTable))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitUvClosed))
			e.c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitTblArrKind), in.Type.ExpectedArrKind())
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblArrLen))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, amd64.RDX)
			}
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitTblArrRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpLoadClosedInt:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(uvR, 0))
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardArrMinLen:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RAX)
			e.a.MOVImm64(amd64.RCX, uint64(in.ImmI))
			e.a.CMPQ(lenR, amd64.RCX)
			e.a.JCC(amd64.L, fail)
		case ir.OpGuardArrGenericAllFloat:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RAX)
			e.a.MOVImm64(amd64.RCX, uint64(in.ImmI))
			e.a.CMPQ(lenR, amd64.RCX)
			e.a.JCC(amd64.L, fail)
			if in.ImmI > 0 {
				baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RDX)
				if baseR != amd64.RDX {
					e.a.MOVQ(amd64.RDX, baseR)
				}
				lChk := e.a.NewLabel()
				e.a.Bind(lChk)
				e.a.CMPQMemImm(amd64.BaseDisp(amd64.RDX, jitValTag), int32(tagFloat))
				e.a.JCC(amd64.NE, fail)
				e.a.ADDQImm(amd64.RDX, 16)
				e.a.SUBQImm(amd64.RCX, 1)
				e.a.JCC(amd64.NE, lChk)
			}
		case ir.OpGuardICCalleeAbs:
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitBPIC))
			e.a.ADDQImm(amd64.RAX, int32(in.AuxIdx)*jitICSize)
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RAX, jitICKind), uint8(icProtoVal))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitICShapeRef))
			e.a.MOVImm64(amd64.RDX, uint64(uint32(in.ImmI2)))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitICVal+jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitICVal+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClUpvalsRef))
			e.a.TESTL(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(in.ImmI*4)))
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
			lOpenA := e.a.NewLabel()
			lHaveA := e.a.NewLabel()
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.NE, lOpenA)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitUvClosed))
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitUvClosed+8))
			e.a.JMP(lHaveA)
			e.a.Bind(lOpenA)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
			e.a.CMPL(amd64.RDX, amd64.RAX)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
			e.a.SHLQImm(amd64.RAX, 4)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStack))
			e.a.ADDQ(amd64.RCX, amd64.RAX)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, 8))
			e.a.Bind(lHaveA)
			e.a.CMPQImm(amd64.RCX, int32(tagStaticNative))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxAbsIdx))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardIntRange:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(uvR, 0))
			e.a.MOVImm64(amd64.RDX, uint64(in.ImmI))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.L, fail)
			e.a.MOVImm64(amd64.RDX, uint64(in.ImmI2))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.G, fail)
		case ir.OpGuardIntLELen:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RCX)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
			e.a.CMPQ(hiR, lenR)
			e.a.JCC(amd64.A, fail)
		case ir.OpGuardArrUniformClosure:
			if e.alloc.UsedSpills > 28 {
				e.a.JMP(fail)
				continue
			}
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RCX)
			if lenR != amd64.RCX {
				e.a.MOVQ(amd64.RCX, lenR)
			}
			e.a.TESTQ(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.E, fail)
			maxLen := in.ImmI2
			if maxLen <= 0 || maxLen > 32 {
				maxLen = 32
			}
			e.a.CMPQImm(amd64.RCX, int32(maxLen))
			e.a.JCC(amd64.A, fail)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RCX) // arrLen
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), baseR) // arrBase
			e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), 0) // k = 0
			lUCLoop := e.a.NewLabel()
			e.a.Bind(lUCLoop)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8)) // k
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8)) // arrBase
			e.a.ADDQ(amd64.RAX, amd64.RCX)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = *Closure
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX) // save *Closure
			// Cache uv[0] (and uv[1] if AuxIdx >= 2).
			e.emitGuardCalleeClosedInt(amd64.RAX, ir.RegLoc{}, false, 0, in.ImmU, fail)
			// RCX = &uv0 Value (tagInt verified); load int64 and store to optUVCache0[k].
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
			e.a.MOVQStore(amd64.Indexed(x64Ctx, amd64.RDX, 8, jitCtxOptUVCache0), amd64.RAX)
			if in.AuxIdx >= 2 {
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
				e.emitGuardCalleeClosedInt(amd64.RAX, ir.RegLoc{}, false, 1, in.ImmU, fail)
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
				e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
				e.a.MOVQStore(amd64.Indexed(x64Ctx, amd64.RDX, 8, jitCtxOptUVCache1), amd64.RAX)
			}
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
			e.a.ADDQImm(amd64.RCX, 1)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), amd64.RCX)
			e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
			e.a.JCC(amd64.B, lUCLoop)
		case ir.OpGuardArrUniformShape:
			maxSpills := 30
			if in.NumArgs >= 2 {
				maxSpills = 28
			}
			if e.alloc.UsedSpills > maxSpills {
				e.a.JMP(fail)
				continue
			}
			if in.NumArgs >= 2 {
				s1R := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8), s1R)
			}
			if in.NumArgs == 3 {
				s2R := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RAX)
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), s2R)
			}
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RCX)
			if lenR != amd64.RCX {
				e.a.MOVQ(amd64.RCX, lenR)
			}
			e.a.TESTQ(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.E, fail)
			if in.ImmI2 > 0 {
				e.a.CMPQImm(amd64.RCX, int32(in.ImmI2))
				e.a.JCC(amd64.A, fail)
			}
			if in.ImmI&4 != 0 {
				e.a.CMPQImm(amd64.RCX, 32)
				e.a.JCC(amd64.A, fail)
			}
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if baseR != amd64.RAX {
				e.a.MOVQ(amd64.RAX, baseR)
			}
			// Keep scan pointer (R8) and countdown (R9) in registers across the loop,
			// saving/restoring R8 and R9 once around the scan.
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.R8)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.R9)
			e.a.MOVQ(amd64.R8, amd64.RAX)
			e.a.MOVQ(amd64.R9, amd64.RCX)
			lLoop := e.a.NewLabel()
			lExt := e.a.NewLabel()
			lSlots := e.a.NewLabel()
			lFail := e.a.NewLabel()
			e.a.Bind(lLoop)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, jitValTag), int32(tagTable))
			e.a.JCC(amd64.NE, lFail)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
			e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
			e.a.JCC(amd64.NE, lFail)
			if in.ImmI&1 != 0 {
				e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblMetaRef), 0)
				e.a.JCC(amd64.NE, lFail)
			}
			wantTag := int32(tagFloat)
			if in.ImmI&2 != 0 {
				wantTag = int32(tagInt)
			}
			if in.NumArgs == 3 {
				lCheckS2 := e.a.NewLabel()
				lNextElem := e.a.NewLabel()
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
				e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
				e.a.CMPL(amd64.RCX, amd64.RDX)
				e.a.JCC(amd64.NE, lCheckS2)
				if in.ImmI&8 != 0 {
					e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblStorageRef), 0)
					e.a.JCC(amd64.NE, lFail)
					e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
				} else {
					lE1, lS1 := e.a.NewLabel(), e.a.NewLabel()
					e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
					e.a.TESTL(amd64.RCX, amd64.RCX)
					e.a.JCC(amd64.NE, lE1)
					e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
					e.a.JMP(lS1)
					e.a.Bind(lE1)
					e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
					e.a.Bind(lS1)
				}
				m1 := uint32(in.ImmU)
				for s := int32(0); s < 32 && m1 != 0; s++ {
					if m1&(1<<uint(s)) != 0 {
						e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, s*16+jitValTag), wantTag)
						e.a.JCC(amd64.NE, lFail)
						m1 &^= 1 << uint(s)
					}
				}
				e.a.JMP(lNextElem)
				e.a.Bind(lCheckS2)
				e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
				e.a.CMPL(amd64.RCX, amd64.RDX)
				e.a.JCC(amd64.NE, lFail)
				if in.ImmI&8 != 0 {
					e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblStorageRef), 0)
					e.a.JCC(amd64.NE, lFail)
					e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
				} else {
					lE2, lS2 := e.a.NewLabel(), e.a.NewLabel()
					e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
					e.a.TESTL(amd64.RCX, amd64.RCX)
					e.a.JCC(amd64.NE, lE2)
					e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
					e.a.JMP(lS2)
					e.a.Bind(lE2)
					e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
					e.a.Bind(lS2)
				}
				m2 := uint32(in.ImmU >> 32)
				for s := int32(0); s < 32 && m2 != 0; s++ {
					if m2&(1<<uint(s)) != 0 {
						e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, s*16+jitValTag), wantTag)
						e.a.JCC(amd64.NE, lFail)
						m2 &^= 1 << uint(s)
					}
				}
				e.a.Bind(lNextElem)
				_ = lExt
				_ = lSlots
			} else {
				if in.NumArgs == 2 {
					e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
					e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
					e.a.CMPL(amd64.RCX, amd64.RDX)
				} else if in.AuxU32 <= 0x7fffffff {
					e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblShapeRef), int32(in.AuxU32))
				} else {
					e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
					e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
					e.a.CMPQ(amd64.RCX, amd64.RDX)
				}
				e.a.JCC(amd64.NE, lFail)
				if in.ImmI&8 != 0 {
					e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblStorageRef), 0)
					e.a.JCC(amd64.NE, lFail)
					e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
					_ = lExt
					_ = lSlots
				} else {
					e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblStorageRef), 0)
					e.a.JCC(amd64.NE, lExt)
					e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
					e.a.Bind(lSlots)
					e.c.deferred = append(e.c.deferred, func() {
						e.a.Bind(lExt)
						e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
						e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
						e.a.JMP(lSlots)
					})
				}
				mask := in.ImmU
				for s := int32(0); s < 64 && mask != 0; s++ {
					if mask&(1<<uint(s)) != 0 {
						e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, s*16+jitValTag), wantTag)
						e.a.JCC(amd64.NE, lFail)
						mask &^= 1 << uint(s)
					}
				}
			}
			e.a.ADDQImm(amd64.R8, 16)
			e.a.SUBQImm(amd64.R9, 1)
			e.a.JCC(amd64.NE, lLoop)
			e.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
			e.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
			if in.ImmI&4 != 0 {
				// Pairwise-distinct table element check (len <= 32) so bodies[i] != bodies[j] for i != j.
				lenD := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RCX)
				if lenD != amd64.RCX {
					e.a.MOVQ(amd64.RCX, lenD)
				}
				baseD := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				if baseD != amd64.RAX {
					e.a.MOVQ(amd64.RAX, baseD)
				}
				lDistDone := e.a.NewLabel()
				e.a.SUBQImm(amd64.RCX, 1)
				e.a.JCC(amd64.LE, lDistDone)
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.R8)
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.R9)
				e.a.MOVQ(amd64.R8, amd64.RAX)
				e.a.MOVQ(amd64.R9, amd64.RCX)
				lDistOuter := e.a.NewLabel()
				lDistInner := e.a.NewLabel()
				e.a.Bind(lDistOuter)
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitValBits))
				e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R8, 16))
				e.a.MOVQ(amd64.RDX, amd64.R9)
				e.a.Bind(lDistInner)
				e.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitValBits))
				e.a.JCC(amd64.E, lFail)
				e.a.ADDQImm(amd64.RCX, 16)
				e.a.SUBQImm(amd64.RDX, 1)
				e.a.JCC(amd64.NE, lDistInner)
				e.a.ADDQImm(amd64.R8, 16)
				e.a.SUBQImm(amd64.R9, 1)
				e.a.JCC(amd64.NE, lDistOuter)
				e.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
				e.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
				e.a.Bind(lDistDone)
			}
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lFail)
				e.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
				e.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
				e.a.JMP(fail)
			})
		case ir.OpGuardProtoEpoch:
			e.a.MOVImm64(amd64.RDX, in.ImmU)
			e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			e.a.JCC(amd64.NE, fail)
		case ir.OpGuardSelfShape:
			if e.alloc.UsedSpills > 29 {
				e.a.JMP(fail)
				continue
			}
			lCheckPoly := e.a.NewLabel()
			lFoundShape := e.a.NewLabel()

			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitBPIC))
			e.a.ADDQImm(amd64.RCX, in.AuxIdx*jitICSize)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RCX)
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitICKind), uint8(icProtoVal))
			e.a.JCC(amd64.NE, lCheckPoly)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICShapeRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, lCheckPoly)
			lPrimEpOK := e.a.NewLabel()
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitICNoMeta), 0)
			e.a.JCC(amd64.NE, lPrimEpOK)
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICEpoch))
			e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			e.a.JCC(amd64.NE, lCheckPoly)
			e.a.Bind(lPrimEpOK)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitICVal+jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, lCheckPoly)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICVal+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPL(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, lCheckPoly)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICShapeRef))
			e.a.JMP(lFoundShape)

			e.a.Bind(lCheckPoly)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
			e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICPolyCount))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitICPolyRef))
			e.a.TESTL(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
			// Scan backwards (polyCount-1 down to 0) so the most recently displaced entry wins!
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
			e.a.SUBQImm(amd64.RDX, 1)
			e.a.IMULQImm(amd64.RDX, amd64.RDX, jitPolySize)
			e.a.ADDQ(amd64.RCX, amd64.RDX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RCX)
			lPolyLoop := e.a.NewLabel()
			lPolyNext := e.a.NewLabel()
			e.a.Bind(lPolyLoop)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitPolyKind), uint8(icProtoVal))
			e.a.JCC(amd64.NE, lPolyNext)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitPolyShapeRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, lPolyNext)
			lPolyEpOK := e.a.NewLabel()
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitPolyNoMeta), 0)
			e.a.JCC(amd64.NE, lPolyEpOK)
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitPolyEpoch))
			e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			e.a.JCC(amd64.NE, lPolyNext)
			e.a.Bind(lPolyEpOK)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitPolyVal+jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, lPolyNext)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitPolyVal+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPL(amd64.RAX, amd64.RDX)
			e.a.JCC(amd64.NE, lPolyNext)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitPolyShapeRef))
			e.a.JMP(lFoundShape)
			e.a.Bind(lPolyNext)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
			e.a.SUBQImm(amd64.RCX, jitPolySize)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RCX)
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
			e.a.SUBQImm(amd64.RDX, 1)
			e.a.JCC(amd64.E, fail)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
			e.a.JMP(lPolyLoop)

			e.a.Bind(lFoundShape)
			checks := unpackSelfFieldChecks(in.ImmI, in.ImmU)
			if len(checks) > 0 {
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxProtos))
				e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
				e.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RDX, 8, 0))
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitBPConsts))
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
				for _, chk := range checks {
					e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
					e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), 32)
					lFWalk := e.a.NewLabel()
					lFNext := e.a.NewLabel()
					lFFound := e.a.NewLabel()
					e.a.Bind(lFWalk)
					e.a.TESTL(amd64.RAX, amd64.RAX)
					e.a.JCC(amd64.E, fail)
					e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
					e.a.SUBQImm(amd64.RDX, 1)
					e.a.JCC(amd64.B, fail)
					e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
					e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
					e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
					e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, chk.constIdx*16+jitValTag))
					e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValTag))
					e.a.JCC(amd64.NE, lFNext)
					e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, chk.constIdx*16+jitValBits))
					e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValBits))
					e.a.JCC(amd64.E, lFFound)
					e.a.Bind(lFNext)
					e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitShapeParentRef))
					e.a.JMP(lFWalk)
					e.a.Bind(lFFound)
					e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeSlot))
					e.a.CMPLImm(amd64.RCX, int32(chk.slot))
					e.a.JCC(amd64.NE, fail)
				}
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
			}
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardTableArr:
			if in.UpvalIdx >= 0 {
				e.emitLoadUpvalPre(int(in.UpvalIdx), amd64.RAX, amd64.RCX, fail)
			} else {
				e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
			}
			e.a.CMPQImm(amd64.RCX, int32(tagTable))
			e.a.JCC(amd64.NE, fail)
			e.c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
			if e.seqAppendActive && in.ID == e.reg.SeqAppend.ArrVal {
				lKindOK := e.a.NewLabel()
				e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitTblArrKind), in.Type.ExpectedArrKind())
				e.a.JCC(amd64.E, lKindOK)
				e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitTblArrKind), uint8(arrEmpty))
				e.a.JCC(amd64.E, e.seqNeedGrow)
				e.a.JMP(fail)
				e.a.Bind(lKindOK)
				e.a.CMPLMemImm(amd64.BaseDisp(amd64.RCX, jitTblMetaRef), 0)
				e.a.JCC(amd64.NE, fail)
				e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblFlags))
				e.a.TESTQImm(amd64.RDX, 1<<jitTblFlagHashBit)
				e.a.JCC(amd64.NE, fail)
				e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitTblArrRef))
				e.a.TESTL(amd64.RAX, amd64.RAX)
				e.a.JCC(amd64.E, e.seqNeedGrow)
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RCX)
				e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX)
				if hasLoc {
					e.storeG(loc, amd64.RAX)
				}
				e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
				initR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
				if initR != amd64.RAX {
					e.a.MOVQ(amd64.RAX, initR)
				}
				if delta := e.reg.SeqAppend.Delta - 1; delta != 0 {
					e.a.ADDQImm(amd64.RAX, int32(delta))
				}
				e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblArrLen))
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.JCC(amd64.A, fail)
				e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblArrCap))
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.JCC(amd64.AE, e.seqNeedGrow)
				e.a.SUBQ(amd64.RDX, amd64.RAX)
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
				lenLoc := e.alloc.LenLoc[in.ID]
				if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
					e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblArrLen))
					e.storeG(lenLoc, amd64.RDX)
				}
				continue
			}
			e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitTblArrKind), in.Type.ExpectedArrKind())
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblArrLen))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, amd64.RDX)
			}
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitTblArrRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardRange:
			if e.seqAppendActive && in.Args[0] == e.reg.SeqAppend.ArrVal {
				continue
			}
			e.emitGuardRange(in, fail)
		case ir.OpGuardMaskBound:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RAX)
			e.a.MOVImm64(amd64.RCX, uint64(in.ImmI))
			e.a.CMPQ(lenR, amd64.RCX)
			e.a.JCC(amd64.LE, fail)
		case ir.OpLoadArrTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, fail)
			}
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.ADDQ(amd64.RCX, baseR)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitValTag), int32(tagTable))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardShapeDyn:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RDX)
			e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
			e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
			e.a.JCC(amd64.NE, fail)
			if in.ImmI != 0 {
				e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
				e.a.JCC(amd64.NE, fail)
			}
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
			e.a.CMPL(amd64.RCX, shapeR)
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
			lExt := e.a.NewLabel()
			lShapeStore := e.a.NewLabel()
			e.a.TESTL(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.NE, lExt)
			e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tblR, jitTblInlineSlots))
			e.a.JMP(lShapeStore)
			e.a.Bind(lExt)
			e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
			e.a.Bind(lShapeStore)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardShape:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			lShapeOK := e.a.NewLabel()
			lShapeDone := e.a.NewLabel()
			e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
			e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
			e.a.JCC(amd64.NE, fail)
			if in.ImmI != 0 {
				e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
				e.a.JCC(amd64.NE, fail)
			}
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			if in.ImmI2 != 0 {
				e.a.JCC(amd64.E, lShapeOK)
				if hasLoc {
					e.a.XORL(amd64.RAX, amd64.RAX)
					e.storeG(loc, amd64.RAX)
				}
				e.a.JMP(lShapeDone)
			} else {
				e.a.JCC(amd64.NE, fail)
			}
			e.a.Bind(lShapeOK)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
			lExt := e.a.NewLabel()
			lShapeStore := e.a.NewLabel()
			e.a.TESTL(amd64.RCX, amd64.RCX)
			e.a.JCC(amd64.NE, lExt)
			e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tblR, jitTblInlineSlots))
			e.a.JMP(lShapeStore)
			e.a.Bind(lExt)
			e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
			e.a.Bind(lShapeStore)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
			e.a.Bind(lShapeDone)
		case ir.OpLoadSlotFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			if !in.BCE {
				e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagFloat))
				e.a.JCC(amd64.NE, fail)
			}
			if hasLoc {
				e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(baseR, off+jitValBits))
				e.storeF(loc, amd64.XMM12)
			}
		case ir.OpGuardMetaIndexLeaf:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.emitGuardMetaIndexCore(tblR, in.AuxU32, in.AuxIdx, -1, int32(in.ImmI), uint32(in.ImmI2), fail)
			if hasLoc {
				e.a.MOVImm64(amd64.RAX, in.ImmU)
				if in.Type == ir.TFloat {
					e.a.MOVQToX(amd64.XMM12, amd64.RAX)
					e.storeF(loc, amd64.XMM12)
				} else {
					e.storeG(loc, amd64.RAX)
				}
			}
		case ir.OpLoadProtoField:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.emitLoadProtoField(tblR, loc, hasLoc, in.AuxIdx, int32(in.ImmI2-1), in.Type == ir.TFloat, in.ImmI != 0, fail)
		case ir.OpLoadSlotNumFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			lDone := e.a.NewLabel()
			lInt := e.a.NewLabel()
			lPoly := e.a.NewLabel()
			lLoadAt := e.a.NewLabel()
			if in.ImmI2 > 0 && in.NumArgs >= 2 {
				e.a.TESTQ(baseR, baseR)
				e.a.JCC(amd64.E, lPoly)
			}
			off := in.AuxIdx * 16
			if off != 0 {
				e.a.LEAQ(amd64.RAX, amd64.BaseDisp(baseR, off))
			} else if baseR != amd64.RAX {
				e.a.MOVQ(amd64.RAX, baseR)
			}
			e.a.Bind(lLoadAt)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitValTag), int32(tagFloat))
			e.a.JCC(amd64.NE, lInt)
			if hasLoc {
				e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(amd64.RAX, jitValBits))
				e.storeF(loc, amd64.XMM12)
			}
			e.a.JMP(lDone)
			mf, hasMF := e.reg.MetaIdxFallbacks[in.ID]
			lMetaOnly := e.a.NewLabel()
			e.a.Bind(lInt)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitValTag), int32(tagInt))
			if in.ImmI2 > 0 && in.NumArgs >= 2 && hasMF {
				e.a.JCC(amd64.NE, lMetaOnly)
			} else {
				e.a.JCC(amd64.NE, fail)
			}
			if hasLoc {
				e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitValBits))
				e.a.XORPD(amd64.XMM12, amd64.XMM12)
				e.a.CVTSI2SDQ(amd64.XMM12, amd64.RCX)
				e.storeF(loc, amd64.XMM12)
			}
			e.a.JMP(lDone)
			if in.ImmI2 > 0 && in.NumArgs >= 2 {
				if hasMF {
					e.a.Bind(lMetaOnly)
					tblR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
					e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
					e.a.JCC(amd64.E, fail)
					e.emitGuardMetaIndexCore(tblR, mf.ShapeRef, mf.ICSlot, mf.PolyIdx, mf.Slot, mf.ProtoIdx, fail)
					if hasLoc {
						e.a.MOVImm64(amd64.RAX, mf.ConstBits)
						if mf.IsFloat {
							e.a.MOVQToX(amd64.XMM12, amd64.RAX)
						} else {
							e.a.XORPD(amd64.XMM12, amd64.XMM12)
							e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
						}
						e.storeF(loc, amd64.XMM12)
					}
					e.a.JMP(lDone)
				}
				e.a.Bind(lPoly)
				if e.alloc.UsedSpills > 31 {
					e.a.JMP(fail)
				} else {
					constIdx := int32(in.ImmI2 - 1)
					tblR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
					if hasMF {
						lNoMeta := e.a.NewLabel()
						e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
						e.a.JCC(amd64.E, lNoMeta)
						e.emitGuardMetaIndexCore(tblR, mf.ShapeRef, mf.ICSlot, mf.PolyIdx, mf.Slot, mf.ProtoIdx, fail)
						if hasLoc {
							e.a.MOVImm64(amd64.RAX, mf.ConstBits)
							if mf.IsFloat {
								e.a.MOVQToX(amd64.XMM12, amd64.RAX)
							} else {
								e.a.XORPD(amd64.XMM12, amd64.XMM12)
								e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
							}
							e.storeF(loc, amd64.XMM12)
						}
						e.a.JMP(lDone)
						e.a.Bind(lNoMeta)
					} else {
						e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
						e.a.JCC(amd64.NE, fail)
					}
					e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), tblR)
					e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(tblR, jitTblShapeRef))
					e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), 32)
					lWalk := e.a.NewLabel()
					lNext := e.a.NewLabel()
					lFound := e.a.NewLabel()
					e.a.Bind(lWalk)
					e.a.TESTL(amd64.RAX, amd64.RAX)
					e.a.JCC(amd64.E, fail)
					e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
					e.a.SUBQImm(amd64.RDX, 1)
					e.a.JCC(amd64.B, fail)
					e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
					e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // RAX = *Shape
					// Compare sh.keyVal against consts[constIdx].
					e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
					e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, constIdx*16+jitValTag))
					e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValTag))
					e.a.JCC(amd64.NE, lNext)
					e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, constIdx*16+jitValBits))
					e.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeKeyVal+jitValBits))
					e.a.JCC(amd64.E, lFound)
					e.a.Bind(lNext)
					e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitShapeParentRef))
					e.a.JMP(lWalk)
					e.a.Bind(lFound)
					e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitShapeSlot)) // RCX = slot (int8 -> 0..255)
					e.a.CMPQImm(amd64.RCX, 128)
					e.a.JCC(amd64.AE, fail)
					e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp)) // RAX = *Table
					e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblSlotsLen))
					e.a.CMPL(amd64.RCX, amd64.RDX)
					e.a.JCC(amd64.AE, fail)
					e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
					lPExt := e.a.NewLabel()
					lPBase := e.a.NewLabel()
					e.a.TESTL(amd64.RDX, amd64.RDX)
					e.a.JCC(amd64.NE, lPExt)
					e.a.ADDQImm(amd64.RAX, jitTblInlineSlots)
					e.a.JMP(lPBase)
					e.a.Bind(lPExt)
					e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RCX)
					e.a.MOVQ(amd64.RCX, amd64.RDX)
					e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
					e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
					e.a.Bind(lPBase)
					e.a.SHLQImm(amd64.RCX, 4)
					e.a.ADDQ(amd64.RAX, amd64.RCX)
					e.a.JMP(lLoadAt)
				}
			}
			e.a.Bind(lDone)
		case ir.OpLoadSlotInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			if !in.BCE {
				e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagInt))
				e.a.JCC(amd64.NE, fail)
			}
			if hasLoc {
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, off+jitValBits))
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpLoadSlotTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagTable))
			e.a.JCC(amd64.NE, fail)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, off+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		case ir.OpGuardValArr:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.CMPBMemImm(amd64.BaseDisp(tblR, jitTblArrKind), in.Type.ExpectedArrKind())
			e.a.JCC(amd64.NE, fail)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblArrLen))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, fail)
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, amd64.RDX)
			}
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(tblR, jitTblArrRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, fail)
			e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX)
			if hasLoc {
				e.storeG(loc, amd64.RAX)
			}
		}
	}
}

func (e *x64OptEmit) emitLoadUpvalPre(uvIdx int, bitsReg, tagReg amd64.Reg, fail amd64.Label) {
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, fail)
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDX, int32(uvIdx*4)))
	e.c.emitResolveSmall(amd64.RDX, amd64.RDX, bitsReg)
	e.a.MOVLLoad(tagReg, amd64.BaseDisp(amd64.RDX, jitUvOwnerRef))
	lOpen := e.a.NewLabel()
	lDone := e.a.NewLabel()
	e.a.TESTL(tagReg, tagReg)
	e.a.JCC(amd64.NE, lOpen)
	e.a.MOVQLoad(bitsReg, amd64.BaseDisp(amd64.RDX, jitUvClosed))
	e.a.MOVQLoad(tagReg, amd64.BaseDisp(amd64.RDX, jitUvClosed+8))
	e.a.JMP(lDone)
	e.a.Bind(lOpen)
	e.a.MOVLLoad(bitsReg, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	e.a.CMPL(tagReg, bitsReg)
	e.a.JCC(amd64.NE, fail)
	e.a.MOVLLoad(bitsReg, amd64.BaseDisp(amd64.RDX, jitUvStackIdx))
	e.a.SHLQImm(bitsReg, 4)
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStack))
	e.a.ADDQ(amd64.RDX, bitsReg)
	e.a.MOVQLoad(bitsReg, amd64.BaseDisp(amd64.RDX, 0))
	e.a.MOVQLoad(tagReg, amd64.BaseDisp(amd64.RDX, 8))
	e.a.Bind(lDone)
}

func (e *x64OptEmit) emitSeqAppendCommitLen() {
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if idxR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, idxR)
	}
	if delta := e.reg.SeqAppend.Delta - 1; delta != 0 {
		e.a.ADDQImm(amd64.RAX, int32(delta))
	}
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RDX, jitTblArrLen))
	e.a.CMPQ(amd64.RAX, amd64.RCX)
	lSkip := e.a.NewLabel()
	e.a.JCC(amd64.BE, lSkip)
	e.a.MOVLStore(amd64.BaseDisp(amd64.RDX, jitTblArrLen), amd64.RAX)
	e.a.Bind(lSkip)
}

func (e *x64OptEmit) emitGuardRange(in *ir.Inst, fail amd64.Label) {
	arrLen := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RCX)
	if arrLen != amd64.RCX {
		e.a.MOVQ(amd64.RCX, arrLen)
	}
	initR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if initR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, initR)
	}
	if in.NumArgs >= 2 && in.Args[1] != ir.NoVal {
		offR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RDX)
		e.a.ADDQ(amd64.RAX, offR)
	}
	e.a.MOVQ(amd64.RDX, amd64.RAX)
	e.a.ADDQImm(amd64.RAX, int32(in.ImmI-1))
	e.a.CMPQ(amd64.RAX, amd64.RCX)
	e.a.JCC(amd64.AE, fail)

	e.a.ADDQImm(amd64.RDX, int32(in.ImmI2-1))
	if in.ImmI2 != in.ImmI {
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.AE, fail)
	}

	if e.reg.HasConstStep && e.reg.ConstStep == 1 {
		e.a.SUBQ(amd64.RCX, amd64.RDX)
		cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
		e.a.CMPQ(cntR, amd64.RCX)
		e.a.JCC(amd64.AE, fail)
		return
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem), amd64.RAX)
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.CMPQImm(cntR, 0x7FFFFFFF)
	e.a.JCC(amd64.A, fail)
	if e.reg.HasConstStep {
		e.a.MOVImm64(amd64.RAX, uint64(e.reg.ConstStep))
	} else {
		stR := e.loadG(e.alloc.ValLoc[e.stepVal], amd64.RAX)
		if stR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, stR)
		}
	}
	lNeg := e.a.NewLabel()
	lDone := e.a.NewLabel()
	e.a.CMPQImm(amd64.RAX, 0)
	e.a.JCC(amd64.L, lNeg)
	e.a.SUBQ(amd64.RCX, amd64.RDX)
	e.a.CMPQImm(amd64.RAX, 0x7FFFFFFF)
	e.a.JCC(amd64.A, fail)
	cntR2 := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.IMULQ(amd64.RAX, cntR2)
	e.a.CMPQ(amd64.RAX, amd64.RCX)
	e.a.JCC(amd64.AE, fail)
	e.a.JMP(lDone)

	e.a.Bind(lNeg)
	e.a.NEGQ(amd64.RAX)
	e.a.CMPQImm(amd64.RAX, 0x7FFFFFFF)
	e.a.JCC(amd64.A, fail)
	cntR3 := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.IMULQ(amd64.RAX, cntR3)
	e.a.CMPQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
	e.a.JCC(amd64.A, fail)
	e.a.Bind(lDone)
}

// --- 2-Wide AMD64 SSE2 SIMD Main Loop ---

func (e *x64OptEmit) emitSSE2VecLoop(lScalar, lChunkDone amd64.Label) {
	plan := e.reg.Vec
	usedFP := make(map[amd64.XReg]bool)
	for i, lv := range e.reg.Vars {
		if lv.Type.IsFPReg() && e.alloc.VarLoc[i].Phys >= 0 {
			usedFP[x64OptFPs[e.alloc.VarLoc[i].Phys]] = true
		}
	}
	for i := range e.reg.Preheader {
		loc := e.alloc.ValLoc[e.reg.Preheader[i].ID]
		if loc.IsFP && loc.Phys >= 0 {
			usedFP[x64OptFPs[loc.Phys]] = true
		}
	}
	var freeV []amd64.XReg
	for _, r := range x64AllScratchFPs {
		if !usedFP[r] {
			freeV = append(freeV, r)
		}
	}
	// Reserve 1 extra XMM scratch (XMM14 is always reserved outside x64AllScratchFPs!).
	if len(freeV) < plan.NumVRegs {
		return
	}
	usedGPR := make(map[amd64.Reg]bool)
	for i, lv := range e.reg.Vars {
		if !lv.Type.IsFPReg() && e.alloc.VarLoc[i].Phys >= 0 {
			usedGPR[x64OptGPRs[e.alloc.VarLoc[i].Phys]] = true
		}
	}
	for i := range e.reg.Preheader {
		loc := e.alloc.ValLoc[e.reg.Preheader[i].ID]
		if !loc.IsFP && loc.Phys >= 0 {
			usedGPR[x64OptGPRs[loc.Phys]] = true
		}
		lloc := e.alloc.LenLoc[e.reg.Preheader[i].ID]
		if lloc.Phys >= 0 {
			usedGPR[x64OptGPRs[lloc.Phys]] = true
		}
	}
	if (plan.HasIntMul || plan.HasI64ToF64) && len(plan.Ptrs) > 2 {
		return
	}
	var freeG []amd64.Reg
	if !plan.HasIntMul && !plan.HasI64ToF64 {
		freeG = append(freeG, amd64.RAX, amd64.RDX)
	}
	for _, r := range x64OptGPRs {
		if !usedGPR[r] {
			freeG = append(freeG, r)
		}
	}
	if len(freeG) < len(plan.Ptrs) {
		return
	}
	vreg := func(vr int) amd64.XReg { return freeV[vr] }
	ptrRegs := freeG[:len(plan.Ptrs)]

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.CMPQImm(remR, 2)
	e.a.JCC(amd64.L, lScalar)

	// Runtime alias checks before initializing ptrRegs.
	for _, ac := range plan.AliasChecks {
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RCX)
		e.emitVecElemPtr(amd64.RAX, ac.DstArr, ac.DstOff, ac.DstDel, idxR, amd64.RCX)
		e.a.MOVQToX(amd64.XMM14, amd64.RAX)
		idxR2 := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RCX)
		e.emitVecElemPtr(amd64.RDX, ac.SrcArr, ac.SrcOff, ac.SrcDel, idxR2, amd64.RCX)
		e.a.MOVQFromX(amd64.RAX, amd64.XMM14)
		lOK := e.a.NewLabel()
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.E, lOK)
		remCur := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RCX)
		if remCur != amd64.RCX {
			e.a.MOVQ(amd64.RCX, remCur)
		}
		e.a.SHLQImm(amd64.RCX, 3)
		e.a.ADDQ(amd64.RAX, amd64.RCX)
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.BE, lOK)
		e.a.SUBQ(amd64.RAX, amd64.RCX)
		e.a.ADDQ(amd64.RDX, amd64.RCX)
		e.a.CMPQ(amd64.RDX, amd64.RAX)
		e.a.JCC(amd64.BE, lOK)
		e.a.JMP(lScalar)
		e.a.Bind(lOK)
	}

	// Broadcast splats.
	for _, sp := range plan.Splats {
		vd := vreg(sp.VReg)
		if sp.IsConst {
			e.a.MOVImm64(amd64.RAX, sp.ConstBits)
			e.a.MOVQToX(vd, amd64.RAX)
			if sp.IsFloat {
				e.a.UNPCKLPD(vd, vd)
			} else {
				e.a.PUNPCKLQDQ(vd, vd)
			}
			continue
		}
		sloc := e.alloc.ValLoc[sp.ScalarVal]
		if sp.IsFloat {
			sf := e.loadF(sloc, amd64.XMM14)
			if vd != sf {
				e.a.MOVAPD(vd, sf)
			}
			e.a.UNPCKLPD(vd, vd)
		} else {
			sr := e.loadG(sloc, amd64.RAX)
			e.a.MOVQToX(vd, sr)
			e.a.PUNPCKLQDQ(vd, vd)
		}
	}

	for _, acc := range plan.IntAccums {
		e.a.PXOR(vreg(acc.VReg), vreg(acc.VReg))
	}

	if plan.UsesInd {
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
		if idxR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, idxR)
		}
		e.a.MOVQToX(vreg(plan.IndVReg), amd64.RAX)
		e.a.ADDQImm(amd64.RAX, 1)
		e.a.MOVQToX(amd64.XMM14, amd64.RAX)
		e.a.UNPCKLPD(vreg(plan.IndVReg), amd64.XMM14)
		e.a.MOVImm64(amd64.RAX, 2)
		e.a.MOVQToX(vreg(plan.IndStepVReg), amd64.RAX)
		e.a.PUNPCKLQDQ(vreg(plan.IndStepVReg), vreg(plan.IndStepVReg))
	}

	// Initialize VecPtrs in reverse so RAX/RDX (indices 0,1) are written last after scratch use!
	for i := len(plan.Ptrs) - 1; i >= 0; i-- {
		p := plan.Ptrs[i]
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RCX)
		e.emitVecElemPtr(ptrRegs[i], p.ArrVal, p.BaseOff, p.Delta, idxR, amd64.RCX)
	}

	// Load pairs = rem >> 1 into RCX and save into XMM14 (Wait: VAccumF64/VNegF64/VAbsF64 may need XMM14!
	// Even better: compute doneElems = (rem &^ 1) and advance rem & idx BEFORE initializing ptrRegs!)
	// Actually we already initialized ptrRegs using original idx, so let's keep pairs in RCX and update rem/idx
	// AFTER the loop by saving original pairs in RAX? No, RAX may be ptrRegs[0].
	// Solution: recompute pairsAfter = rem >> 1 AFTER lVecLoop (rem wasn't mutated during lVecLoop!!).
	remCur := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RCX)
	if remCur != amd64.RCX {
		e.a.MOVQ(amd64.RCX, remCur)
	}
	e.a.SHRQImm(amd64.RCX, 1)

	emitBinF := func(vi ir.VecInst, fn func(d, s amd64.XReg)) {
		d, s1, s2 := vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2)
		if d != s1 {
			e.a.MOVAPD(d, s1)
		}
		fn(d, s2)
	}
	emitBinI := func(vi ir.VecInst, fn func(d, s amd64.XReg)) {
		d, s1, s2 := vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2)
		if d != s1 {
			e.a.MOVDQA(d, s1)
		}
		fn(d, s2)
	}
	lVecDone := e.a.NewLabel()
	if canUnrollVec2x(plan) {
		lVec4Loop := e.a.NewLabel()
		lVecTail2 := e.a.NewLabel()
		e.a.CMPQImm(amd64.RCX, 2)
		e.a.JCC(amd64.B, lVecTail2)
		e.a.Bind(lVec4Loop)
		for _, disp := range [2]int32{0, 16} {
			for _, vi := range plan.Body {
				switch vi.Op {
				case ir.VLoadF64:
					e.a.MOVUPDLoad(vreg(vi.Dst), amd64.BaseDisp(ptrRegs[vi.Src1], disp))
				case ir.VLoadI64:
					e.a.MOVDQULoad(vreg(vi.Dst), amd64.BaseDisp(ptrRegs[vi.Src1], disp))
				case ir.VStoreF64:
					e.a.MOVUPDStore(amd64.BaseDisp(ptrRegs[vi.Src1], disp), vreg(vi.Src2))
				case ir.VStoreI64:
					e.a.MOVDQUStore(amd64.BaseDisp(ptrRegs[vi.Src1], disp), vreg(vi.Src2))
				case ir.VAddF64:
					emitBinF(vi, func(d, s amd64.XReg) { e.a.ADDPD(d, s) })
				case ir.VSubF64:
					emitBinF(vi, func(d, s amd64.XReg) { e.a.SUBPD(d, s) })
				case ir.VMulF64:
					emitBinF(vi, func(d, s amd64.XReg) { e.a.MULPD(d, s) })
				case ir.VDivF64:
					emitBinF(vi, func(d, s amd64.XReg) { e.a.DIVPD(d, s) })
				case ir.VAddI64:
					emitBinI(vi, func(d, s amd64.XReg) { e.a.PADDQ(d, s) })
				case ir.VSubI64:
					emitBinI(vi, func(d, s amd64.XReg) { e.a.PSUBQ(d, s) })
				case ir.VAndI64:
					emitBinI(vi, func(d, s amd64.XReg) { e.a.PAND(d, s) })
				case ir.VOrI64:
					emitBinI(vi, func(d, s amd64.XReg) { e.a.POR(d, s) })
				case ir.VXorI64:
					emitBinI(vi, func(d, s amd64.XReg) { e.a.PXOR(d, s) })
				}
			}
		}
		for _, pr := range ptrRegs {
			e.a.ADDQImm(pr, 32)
		}
		e.a.SUBQImm(amd64.RCX, 2)
		e.a.CMPQImm(amd64.RCX, 2)
		e.a.JCC(amd64.AE, lVec4Loop)
		e.a.Bind(lVecTail2)
		e.a.TESTQ(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.E, lVecDone)
	}

	lVecLoop := e.a.NewLabel()
	e.a.Bind(lVecLoop)
	for bi := 0; bi < len(plan.Body); bi++ {
		vi := plan.Body[bi]
		// Fuse VMulI64 immediately followed by VI64ToF64 into direct GPR multiply -> CVTSI2SDQ,
		// eliminating the memory spill and XMM<->GPR round-trip (100% exact 64-bit wraparound).
		if vi.Op == ir.VMulI64 && bi+1 < len(plan.Body) && plan.Body[bi+1].Op == ir.VI64ToF64 &&
			plan.Body[bi+1].Src1 == vi.Dst && (plan.Body[bi+1].Dst == vi.Dst || x64VecRegDeadAfter(plan.Body[bi+2:], vi.Dst)) {
			s1, s2, d2 := vreg(vi.Src1), vreg(vi.Src2), vreg(plan.Body[bi+1].Dst)
			// Compute lane 1 FIRST into XMM14 so d2 may alias s1 or s2 safely.
			e.a.MOVDQA(amd64.XMM14, s1)
			e.a.PUNPCKHQDQ(amd64.XMM14, amd64.XMM14)
			e.a.MOVQFromX(amd64.RAX, amd64.XMM14)
			e.a.MOVDQA(amd64.XMM14, s2)
			e.a.PUNPCKHQDQ(amd64.XMM14, amd64.XMM14)
			e.a.MOVQFromX(amd64.RDX, amd64.XMM14)
			e.a.IMULQ(amd64.RAX, amd64.RDX)
			e.a.XORPD(amd64.XMM14, amd64.XMM14)
			e.a.CVTSI2SDQ(amd64.XMM14, amd64.RAX)
			// Compute lane 0 into d2, then pack [lane0, lane1].
			e.a.MOVQFromX(amd64.RAX, s1)
			e.a.MOVQFromX(amd64.RDX, s2)
			e.a.IMULQ(amd64.RAX, amd64.RDX)
			e.a.XORPD(d2, d2)
			e.a.CVTSI2SDQ(d2, amd64.RAX)
			e.a.UNPCKLPD(d2, amd64.XMM14)
			bi++
			continue
		}
		switch vi.Op {
		case ir.VLoadF64:
			e.a.MOVUPDLoad(vreg(vi.Dst), amd64.BaseDisp(ptrRegs[vi.Src1], 0))
		case ir.VLoadI64:
			e.a.MOVDQULoad(vreg(vi.Dst), amd64.BaseDisp(ptrRegs[vi.Src1], 0))
		case ir.VStoreF64:
			e.a.MOVUPDStore(amd64.BaseDisp(ptrRegs[vi.Src1], 0), vreg(vi.Src2))
		case ir.VStoreI64:
			e.a.MOVDQUStore(amd64.BaseDisp(ptrRegs[vi.Src1], 0), vreg(vi.Src2))
		case ir.VAddF64:
			emitBinF(vi, func(d, s amd64.XReg) { e.a.ADDPD(d, s) })
		case ir.VSubF64:
			emitBinF(vi, func(d, s amd64.XReg) { e.a.SUBPD(d, s) })
		case ir.VMulF64:
			emitBinF(vi, func(d, s amd64.XReg) { e.a.MULPD(d, s) })
		case ir.VDivF64:
			emitBinF(vi, func(d, s amd64.XReg) { e.a.DIVPD(d, s) })
		case ir.VNegF64:
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RCX)
			e.a.MOVImm64(amd64.RCX, 0x8000000000000000)
			e.a.MOVQToX(amd64.XMM14, amd64.RCX)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
			e.a.UNPCKLPD(amd64.XMM14, amd64.XMM14)
			if vreg(vi.Dst) != vreg(vi.Src1) {
				e.a.MOVAPD(vreg(vi.Dst), vreg(vi.Src1))
			}
			e.a.XORPD(vreg(vi.Dst), amd64.XMM14)
		case ir.VSqrtF64:
			e.a.SQRTPD(vreg(vi.Dst), vreg(vi.Src1))
		case ir.VAbsF64:
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RCX)
			e.a.MOVImm64(amd64.RCX, 0x7FFFFFFFFFFFFFFF)
			e.a.MOVQToX(amd64.XMM14, amd64.RCX)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
			e.a.UNPCKLPD(amd64.XMM14, amd64.XMM14)
			if vreg(vi.Dst) != vreg(vi.Src1) {
				e.a.MOVAPD(vreg(vi.Dst), vreg(vi.Src1))
			}
			e.a.ANDPD(vreg(vi.Dst), amd64.XMM14)
		case ir.VAddI64:
			emitBinI(vi, func(d, s amd64.XReg) { e.a.PADDQ(d, s) })
		case ir.VSubI64:
			emitBinI(vi, func(d, s amd64.XReg) { e.a.PSUBQ(d, s) })
		case ir.VMulI64:
			s1, s2, d := vreg(vi.Src1), vreg(vi.Src2), vreg(vi.Dst)
			e.a.MOVQFromX(amd64.RAX, s1)
			e.a.MOVQFromX(amd64.RDX, s2)
			e.a.IMULQ(amd64.RAX, amd64.RDX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
			e.a.MOVDQA(amd64.XMM14, s1)
			e.a.PUNPCKHQDQ(amd64.XMM14, amd64.XMM14)
			e.a.MOVQFromX(amd64.RAX, amd64.XMM14)
			e.a.MOVDQA(amd64.XMM14, s2)
			e.a.PUNPCKHQDQ(amd64.XMM14, amd64.XMM14)
			e.a.MOVQFromX(amd64.RDX, amd64.XMM14)
			e.a.IMULQ(amd64.RAX, amd64.RDX)
			e.a.MOVQToX(amd64.XMM14, amd64.RAX)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
			e.a.MOVQToX(d, amd64.RAX)
			e.a.PUNPCKLQDQ(d, amd64.XMM14)
		case ir.VI64ToF64:
			s1, d := vreg(vi.Src1), vreg(vi.Dst)
			e.a.MOVQFromX(amd64.RAX, s1)
			e.a.MOVDQA(amd64.XMM14, s1)
			e.a.PUNPCKHQDQ(amd64.XMM14, amd64.XMM14)
			e.a.MOVQFromX(amd64.RDX, amd64.XMM14)
			e.a.XORPD(d, d)
			e.a.CVTSI2SDQ(d, amd64.RAX)
			e.a.XORPD(amd64.XMM14, amd64.XMM14)
			e.a.CVTSI2SDQ(amd64.XMM14, amd64.RDX)
			e.a.UNPCKLPD(d, amd64.XMM14)
		case ir.VAndI64:
			emitBinI(vi, func(d, s amd64.XReg) { e.a.PAND(d, s) })
		case ir.VOrI64:
			emitBinI(vi, func(d, s amd64.XReg) { e.a.POR(d, s) })
		case ir.VXorI64:
			emitBinI(vi, func(d, s amd64.XReg) { e.a.PXOR(d, s) })
		case ir.VAccumF64:
			// Exact left-to-right IEEE-754 order: acc = (acc + lane0) + lane1!
			vloc := e.alloc.VarLoc[vi.VarIdx]
			srcV := vreg(vi.Src1)
			if vloc.Phys >= 0 {
				accF := x64OptFPs[vloc.Phys]
				e.a.ADDSD(accF, srcV)
				e.a.MOVAPD(amd64.XMM14, srcV)
				e.a.UNPCKHPD(amd64.XMM14, amd64.XMM14)
				e.a.ADDSD(accF, amd64.XMM14)
			} else {
				e.a.MOVSDLoad(amd64.XMM14, e.spillMem(vloc.Spill))
				e.a.ADDSD(amd64.XMM14, srcV)
				e.a.MOVSDStore(e.spillMem(vloc.Spill), amd64.XMM14)
				e.a.MOVAPD(amd64.XMM14, srcV)
				e.a.UNPCKHPD(amd64.XMM14, amd64.XMM14)
				e.a.ADDSDMem(amd64.XMM14, e.spillMem(vloc.Spill))
				e.a.MOVSDStore(e.spillMem(vloc.Spill), amd64.XMM14)
			}
		case ir.VAccumI64:
			e.a.PADDQ(vreg(vi.Dst), vreg(vi.Src1))
		}
	}
	for _, pr := range ptrRegs {
		e.a.ADDQImm(pr, 16)
	}
	if plan.UsesInd {
		e.a.PADDQ(vreg(plan.IndVReg), vreg(plan.IndStepVReg))
	}
	e.a.SUBQImm(amd64.RCX, 1)
	e.a.JCC(amd64.NE, lVecLoop)
	e.a.Bind(lVecDone)

	// Now all ptrRegs are dead; RAX, RCX, RDX are 100% free again!
	// Fold 2-wide int64 accumulators horizontally into their scalar LoopVars.
	for _, acc := range plan.IntAccums {
		av := vreg(acc.VReg)
		e.a.MOVDQA(amd64.XMM14, av)
		e.a.PUNPCKHQDQ(amd64.XMM14, amd64.XMM14)
		e.a.PADDQ(amd64.XMM14, av)
		e.a.MOVQFromX(amd64.RAX, amd64.XMM14)
		vloc := e.alloc.VarLoc[acc.VarIdx]
		cur := e.loadG(vloc, amd64.RDX)
		e.a.ADDQ(cur, amd64.RAX)
		e.storeG(vloc, cur)
	}

	// Advance idx += (rem &^ 1) and update rem = rem & 1!
	remEnd := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.MOVQ(amd64.RCX, remEnd)
	e.a.ANDQImm(amd64.RCX, -2) // doneElems = rem &^ 1
	idxDst := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RDX)
	e.a.ADDQ(idxDst, amd64.RCX)
	e.storeG(e.alloc.VarLoc[e.idxVar], idxDst)

	e.a.MOVQ(amd64.RAX, remEnd)
	e.a.ANDQImm(amd64.RAX, 1) // tail rem (0 or 1)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lChunkDone)
}

func (e *x64OptEmit) emitVecElemPtr(dst amd64.Reg, arrVal, baseOff ir.ValID, delta int64, idxReg, tmp amd64.Reg) {
	// dst = arrBase + (baseOff + idx + delta - 1) * 8
	if tmp != idxReg {
		e.a.MOVQ(tmp, idxReg)
	}
	if baseOff != ir.NoVal {
		offR := e.loadG(e.alloc.ValLoc[baseOff], dst)
		e.a.ADDQ(tmp, offR)
	}
	if adj := delta - 1; adj != 0 {
		e.a.ADDQImm(tmp, int32(adj))
	}
	baseR := e.loadG(e.alloc.ValLoc[arrVal], dst)
	e.a.LEAQ(dst, amd64.Indexed(baseR, tmp, 8, 0))
}

// --- Scalar Body Lowering ---

func (e *x64OptEmit) constInt(blk *ir.Block, id ir.ValID) (int64, bool) {
	for i := range e.reg.Preheader {
		in := &e.reg.Preheader[i]
		if in.ID == id && in.Op == ir.OpConstInt {
			return in.ImmI, true
		}
	}
	if blk != nil {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.ID == id && in.Op == ir.OpConstInt {
				return in.ImmI, true
			}
		}
	}
	return 0, false
}

func (e *x64OptEmit) emitBlockInsts(blk *ir.Block, skipCmp, skipNot int) {
	if len(e.fusedLoc) > 0 {
		clear(e.fusedLoc)
	}
	skipConst := findUnusedFusedCmpConst(blk, skipCmp, -0x80000000, 0x7fffffff)
	fusedSel, skipSel := findFusedSelectCmps(blk, e.reg, e.alloc, skipCmp, skipNot, false)
	for i := 0; i < len(blk.Insts); i++ {
		if i == skipCmp || i == skipNot || i == skipConst || skipSel[i] {
			continue
		}
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		loc := e.alloc.ValLoc[in.ID]
		switch in.Op {
		case ir.OpConstInt:
			e.a.MOVImm64(amd64.RAX, uint64(in.ImmI))
			e.storeG(loc, amd64.RAX)
		case ir.OpConstFloat:
			e.a.MOVImm64(amd64.RAX, in.ImmU)
			e.a.MOVQToX(amd64.XMM12, amd64.RAX)
			e.storeF(loc, amd64.XMM12)
		case ir.OpConstBool:
			e.a.MOVImm64(amd64.RAX, uint64(in.ImmI))
			e.storeG(loc, amd64.RAX)

		case ir.OpGetVar:
			vloc := e.alloc.VarLoc[in.AuxIdx]
			if vloc == loc {
				continue
			}
			if in.Type.IsFPReg() {
				e.storeF(loc, e.loadF(vloc, amd64.XMM12))
			} else {
				e.storeG(loc, e.loadG(vloc, amd64.RAX))
			}

		case ir.OpSetVar:
			vloc := e.alloc.VarLoc[in.AuxIdx]
			if in.Type.IsFPReg() {
				e.storeF(vloc, e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12))
			} else {
				e.storeG(vloc, e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX))
			}

		case ir.OpAddI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			d := e.dstG(loc, amd64.RAX)
			e.a.LEAQ(d, amd64.Indexed(l, r, 1, 0))
			e.storeG(loc, d)
		case ir.OpSubI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.SUBQ(amd64.RAX, r)
			e.storeG(loc, amd64.RAX)
		case ir.OpMulI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.IMULQ(amd64.RAX, r)
			e.storeG(loc, amd64.RAX)
		case ir.OpAddIImm:
			if setIdx, v, imm, usedByCmp, ok := matchInPlaceAddSetVar(blk, i, skipCmp, e.alloc); ok && imm >= -0x7fffffff && imm <= 0x7fffffff {
				r := x64OptGPRs[e.alloc.VarLoc[v].Phys]
				if imm > 0 {
					e.a.ADDQImm(r, int32(imm))
				} else if imm < 0 {
					e.a.SUBQImm(r, int32(-imm))
				}
				if usedByCmp {
					if e.fusedLoc == nil {
						e.fusedLoc = make(map[ir.ValID]ir.RegLoc, 2)
					}
					e.fusedLoc[in.ID] = e.alloc.VarLoc[v]
				}
				i = setIdx
				continue
			}
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			d := e.dstG(loc, amd64.RAX)
			if in.ImmI >= -0x80000000 && in.ImmI <= 0x7fffffff {
				e.a.LEAQ(d, amd64.BaseDisp(l, int32(in.ImmI)))
			} else {
				e.a.MOVImm64(amd64.RCX, uint64(in.ImmI))
				e.a.LEAQ(d, amd64.Indexed(l, amd64.RCX, 1, 0))
			}
			e.storeG(loc, d)
		case ir.OpIDivI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if r != amd64.RCX {
				e.a.MOVQ(amd64.RCX, r)
			}
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			if !in.BCE {
				e.a.TESTQ(amd64.RCX, amd64.RCX)
				e.a.JCC(amd64.E, e.deopt)
			}
			// Guard MinInt64 // -1 (x86-64 IDIV traps with #DE!)
			lNotNeg1 := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPQImm(amd64.RCX, -1)
			e.a.JCC(amd64.NE, lNotNeg1)
			e.a.NEGQ(amd64.RAX)
			e.a.JMP(lDone)
			e.a.Bind(lNotNeg1)
			e.a.CQO()
			e.a.IDIVQ(amd64.RCX) // RAX = q, RDX = rem
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, lDone)
			e.a.XORQ(amd64.RDX, amd64.RCX)
			e.a.JCC(amd64.NS, lDone)
			e.a.SUBQImm(amd64.RAX, 1)
			e.a.Bind(lDone)
			e.storeG(loc, amd64.RAX)
		case ir.OpModI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if k, ok := e.constInt(blk, in.Args[1]); ok && k > 0 {
				if k == 1 {
					e.a.XORL(amd64.RAX, amd64.RAX)
					e.storeG(loc, amd64.RAX)
					break
				}
				if l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				if (k & (k - 1)) == 0 {
					e.a.MOVImm64(amd64.RCX, uint64(k-1))
					e.a.ANDQ(amd64.RAX, amd64.RCX)
					e.storeG(loc, amd64.RAX)
					break
				}
				origLoc := e.alloc.ValLoc[in.Args[0]]
				var lModDone amd64.Label
				hasFastMod := false
				if ms, okM := mersenneModShift(k); okM {
					hasFastMod = true
					lSlowMod := e.a.NewLabel()
					lModDone = e.a.NewLabel()
					e.a.MOVImm64(amd64.RCX, (uint64(1)<<(2*ms))-1)
					e.a.CMPQ(amd64.RAX, amd64.RCX)
					e.a.JCC(amd64.AE, lSlowMod)
					e.a.MOVQ(amd64.RDX, amd64.RAX)
					e.a.SHRQImm(amd64.RDX, ms)
					e.a.MOVImm64(amd64.RCX, uint64(k))
					e.a.ANDQ(amd64.RAX, amd64.RCX)
					e.a.ADDQ(amd64.RAX, amd64.RDX)
					e.a.MOVQ(amd64.RDX, amd64.RAX)
					e.a.SUBQ(amd64.RDX, amd64.RCX)
					e.a.CMOVQ(amd64.NS, amd64.RAX, amd64.RDX)
					e.a.JMP(lModDone)
					e.a.Bind(lSlowMod)
				} else if k >= 3 && k < (int64(1)<<62) {
					hasFastMod = true
					lSlowMod := e.a.NewLabel()
					lModDone = e.a.NewLabel()
					if k <= 0x3fffffff && isAdditiveModInput(blk, in.Args[0]) {
						lMulMod := e.a.NewLabel()
						e.a.CMPQImm(amd64.RAX, int32(2*k))
						e.a.JCC(amd64.AE, lMulMod)
						e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RAX, -int32(k)))
						e.a.CMPQImm(amd64.RAX, int32(k))
						e.a.CMOVQ(amd64.AE, amd64.RAX, amd64.RDX)
						e.a.JMP(lModDone)
						e.a.Bind(lMulMod)
					}
					um, ush := ir.MagicUnsignedDivNonNeg(k)
					e.a.TESTQ(amd64.RAX, amd64.RAX)
					e.a.JCC(amd64.S, lSlowMod)
					e.a.MOVImm64(amd64.RCX, um)
					e.a.MUL1Q(amd64.RCX) // RDX = umulh(x, um)
					if ush > 0 {
						e.a.SHRQImm(amd64.RDX, ush)
					}
					if k <= 0x7fffffff {
						e.a.IMULQImm(amd64.RDX, amd64.RDX, int32(k))
					} else {
						e.a.MOVImm64(amd64.RCX, uint64(k))
						e.a.IMULQ(amd64.RDX, amd64.RCX)
					}
					xFast := e.loadG(origLoc, amd64.RAX)
					if xFast != amd64.RAX {
						e.a.MOVQ(amd64.RAX, xFast)
					}
					e.a.SUBQ(amd64.RAX, amd64.RDX)
					e.a.JMP(lModDone)
					e.a.Bind(lSlowMod)
				}
				m, addD, sh := ir.MagicSignedDivPos(k)
				if !hasFastMod && l != amd64.RAX {
					e.a.MOVQ(amd64.RAX, l)
				}
				e.a.MOVImm64(amd64.RCX, uint64(m))
				e.a.IMUL1Q(amd64.RCX) // RDX = smulh(x, m)
				if addD {
					x2 := e.loadG(origLoc, amd64.RAX)
					e.a.ADDQ(amd64.RDX, x2)
				}
				if sh > 0 {
					e.a.SARQImm(amd64.RDX, sh)
				}
				x3 := e.loadG(origLoc, amd64.RAX)
				if x3 != amd64.RCX {
					e.a.MOVQ(amd64.RCX, x3)
				}
				e.a.SHRQImm(amd64.RCX, 63)
				e.a.ADDQ(amd64.RDX, amd64.RCX) // RDX = trunc(x / k)
				e.a.MOVImm64(amd64.RCX, uint64(k))
				e.a.IMULQ(amd64.RDX, amd64.RCX) // RDX = trunc(x / k) * k
				x4 := e.loadG(origLoc, amd64.RAX)
				if x4 != amd64.RAX {
					e.a.MOVQ(amd64.RAX, x4)
				}
				e.a.SUBQ(amd64.RAX, amd64.RDX) // RAX = truncated rem in [-(k-1), k-1]
				e.a.ADDQ(amd64.RCX, amd64.RAX)
				e.a.TESTQ(amd64.RAX, amd64.RAX)
				e.a.CMOVQ(amd64.L, amd64.RAX, amd64.RCX)
				if hasFastMod {
					e.a.Bind(lModDone)
				}
				e.storeG(loc, amd64.RAX)
				break
			}
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if r != amd64.RCX {
				e.a.MOVQ(amd64.RCX, r)
			}
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			if !in.BCE {
				e.a.TESTQ(amd64.RCX, amd64.RCX)
				e.a.JCC(amd64.E, e.deopt)
			}
			lNotNeg1 := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPQImm(amd64.RCX, -1)
			e.a.JCC(amd64.NE, lNotNeg1)
			e.a.XORL(amd64.RDX, amd64.RDX)
			e.a.JMP(lDone)
			e.a.Bind(lNotNeg1)
			e.a.CQO()
			e.a.IDIVQ(amd64.RCX) // RDX = rem
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, lDone)
			e.a.MOVQ(amd64.RAX, amd64.RDX)
			e.a.XORQ(amd64.RAX, amd64.RCX)
			e.a.JCC(amd64.NS, lDone)
			e.a.ADDQ(amd64.RDX, amd64.RCX)
			e.a.Bind(lDone)
			e.storeG(loc, amd64.RDX)
		case ir.OpLoadClosedInt:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(uvR, 0))
			e.storeG(loc, amd64.RAX)
		case ir.OpStoreClosedInt:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RCX)
			vR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(uvR, 0), vR)
		case ir.OpSelectI:
			tLoc := e.alloc.ValLoc[in.Args[1]]
			fLoc := e.alloc.ValLoc[in.Args[2]]
			if fi, ok := fusedSel[i]; ok {
				if fi.invert {
					tLoc, fLoc = fLoc, tLoc
				}
				cmp := &blk.Insts[fi.cmpIdx]
				var posCond, negCond amd64.Cond
				if cmp.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(cmp.Args[0], cmp.Args[1], blk)
					posCond = mapX64IntCond(cmp.AuxCond)
					negCond = mapX64NegIntCond(cmp.AuxCond)
				} else {
					// OpCmpF (LT, LE, GT, GE): NaN sets CF=1,ZF=1,PF=1 so A/AE are false and B/BE are true.
					l := e.loadF(e.alloc.ValLoc[cmp.Args[0]], amd64.XMM12)
					r := e.loadF(e.alloc.ValLoc[cmp.Args[1]], amd64.XMM13)
					switch cmp.AuxCond {
					case ir.CmpGT:
						e.a.UCOMISD(l, r)
						posCond, negCond = amd64.A, amd64.BE
					case ir.CmpGE:
						e.a.UCOMISD(l, r)
						posCond, negCond = amd64.AE, amd64.B
					case ir.CmpLT:
						e.a.UCOMISD(r, l)
						posCond, negCond = amd64.A, amd64.BE
					default: // CmpLE
						e.a.UCOMISD(r, l)
						posCond, negCond = amd64.AE, amd64.B
					}
				}
				if loc.Phys >= 0 && loc == tLoc {
					fR := e.loadG(fLoc, amd64.RDX)
					e.a.CMOVQ(negCond, x64OptGPRs[loc.Phys], fR)
					continue
				}
				if loc.Phys >= 0 && loc == fLoc {
					tR := e.loadG(tLoc, amd64.RDX)
					e.a.CMOVQ(posCond, x64OptGPRs[loc.Phys], tR)
					continue
				}
				tR := e.loadG(tLoc, amd64.RAX)
				fR := e.loadG(fLoc, amd64.RDX)
				if tR != amd64.RAX {
					e.a.MOVQ(amd64.RAX, tR)
				}
				e.a.CMOVQ(negCond, amd64.RAX, fR)
				e.storeG(loc, amd64.RAX)
				continue
			}
			cLoc := e.alloc.ValLoc[in.Args[0]]
			cR := e.loadG(cLoc, amd64.RCX)
			if loc.Phys >= 0 && loc == tLoc && loc != cLoc {
				fR := e.loadG(fLoc, amd64.RDX)
				e.a.TESTQ(cR, cR)
				e.a.CMOVQ(amd64.E, x64OptGPRs[loc.Phys], fR)
				continue
			}
			if loc.Phys >= 0 && loc == fLoc && loc != cLoc {
				tR := e.loadG(tLoc, amd64.RDX)
				e.a.TESTQ(cR, cR)
				e.a.CMOVQ(amd64.NE, x64OptGPRs[loc.Phys], tR)
				continue
			}
			e.a.TESTQ(cR, cR)
			tR := e.loadG(tLoc, amd64.RAX)
			fR := e.loadG(fLoc, amd64.RDX)
			if tR != amd64.RAX {
				e.a.MOVQ(amd64.RAX, tR)
			}
			e.a.CMOVQ(amd64.E, amd64.RAX, fR)
			e.storeG(loc, amd64.RAX)
		case ir.OpSelectF:
			tLoc := e.alloc.ValLoc[in.Args[1]]
			fLoc := e.alloc.ValLoc[in.Args[2]]
			// Compute 64-bit all-1s/all-0s mask in XMM14 (100% branchless, IEEE-754 NaN & -0.0 exact).
			if fi, ok := fusedSel[i]; ok {
				if fi.invert {
					tLoc, fLoc = fLoc, tLoc
				}
				cmp := &blk.Insts[fi.cmpIdx]
				if cmp.Op == ir.OpCmpF {
					l := e.loadF(e.alloc.ValLoc[cmp.Args[0]], amd64.XMM12)
					r := e.loadF(e.alloc.ValLoc[cmp.Args[1]], amd64.XMM13)
					switch cmp.AuxCond {
					case ir.CmpEQ:
						e.a.MOVAPD(amd64.XMM14, l)
						e.a.CMPSD(amd64.XMM14, r, amd64.CmpSDEQ)
					case ir.CmpNE:
						e.a.MOVAPD(amd64.XMM14, l)
						e.a.CMPSD(amd64.XMM14, r, amd64.CmpSDNEQ)
					case ir.CmpLT:
						e.a.MOVAPD(amd64.XMM14, l)
						e.a.CMPSD(amd64.XMM14, r, amd64.CmpSDLT)
					case ir.CmpLE:
						e.a.MOVAPD(amd64.XMM14, l)
						e.a.CMPSD(amd64.XMM14, r, amd64.CmpSDLE)
					case ir.CmpGT:
						e.a.MOVAPD(amd64.XMM14, r)
						e.a.CMPSD(amd64.XMM14, l, amd64.CmpSDLT)
					default: // CmpGE
						e.a.MOVAPD(amd64.XMM14, r)
						e.a.CMPSD(amd64.XMM14, l, amd64.CmpSDLE)
					}
				} else {
					e.emitCmpIImmOrReg(cmp.Args[0], cmp.Args[1], blk)
					e.a.SETCC(mapX64IntCond(cmp.AuxCond), amd64.RAX)
					e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
					e.a.NEGQ(amd64.RAX)
					e.a.MOVQToX(amd64.XMM14, amd64.RAX)
				}
			} else {
				cR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RCX)
				e.a.XORQ(amd64.RAX, amd64.RAX)
				e.a.TESTQ(cR, cR)
				e.a.SETCC(amd64.NE, amd64.RAX)
				e.a.NEGQ(amd64.RAX)
				e.a.MOVQToX(amd64.XMM14, amd64.RAX)
			}
			tF := e.loadF(tLoc, amd64.XMM12)
			fF := e.loadF(fLoc, amd64.XMM13)
			d := amd64.XMM12
			if loc.Phys >= 0 && x64OptFPs[loc.Phys] != fF {
				d = x64OptFPs[loc.Phys]
			}
			if tF != d {
				e.a.MOVAPD(d, tF)
			}
			e.a.ANDPD(d, amd64.XMM14)
			e.a.ANDNPD(amd64.XMM14, fF)
			e.a.ORPD(d, amd64.XMM14)
			e.storeF(loc, d)
		case ir.OpGuardInnerPoll:
			loR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if hiR != amd64.RCX {
				e.a.MOVQ(amd64.RCX, hiR)
			}
			e.a.SUBQ(amd64.RCX, loR)
			if in.ImmI != 0 {
				e.a.JCC(amd64.L, e.deopt)
			} else {
				lEmpty := e.a.NewLabel()
				e.a.JCC(amd64.L, lEmpty)
				e.a.ADDQImm(amd64.RCX, 1)
				e.a.CMPQ(amd64.RCX, x64Poll)
				e.a.JCC(amd64.AE, e.pollLbl)
				e.a.SUBQ(x64Poll, amd64.RCX)
				e.a.Bind(lEmpty)
				continue
			}
			e.a.ADDQImm(amd64.RCX, 1)
			e.a.CMPQ(amd64.RCX, x64Poll)
			e.a.JCC(amd64.AE, e.pollLbl)
			e.a.SUBQ(x64Poll, amd64.RCX)
		case ir.OpGuardDynamicRange, ir.OpGuardDynamicRangeLen:
			length := e.alloc.ValLoc[in.Args[0]]
			if in.Op == ir.OpGuardDynamicRange {
				length = e.alloc.LenLoc[in.Args[0]]
			}

			lenR := e.loadG(length, amd64.RDX)
			if in.ImmI == ir.RangeOrdered || in.ImmI == ir.RangePositive {
				if in.ImmI == ir.RangeOrdered {
					loR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
					e.a.CMPQImm(loR, 1)
					e.a.JCC(amd64.L, e.deopt)
				}
				hiR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RCX)
				e.a.CMPQ(hiR, lenR)
				e.a.JCC(amd64.A, e.deopt)
				continue
			}
			loR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RAX)
			e.a.LEAQ(amd64.RAX, amd64.BaseDisp(loR, -1))
			e.a.CMPQ(amd64.RAX, lenR)
			e.a.JCC(amd64.AE, e.deopt)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(hiR, -1))
			e.a.CMPQ(amd64.RCX, lenR)
			e.a.JCC(amd64.AE, e.deopt)
		case ir.OpGuardNotAlias:
			aR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			bR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.CMPQ(aR, bR)
			e.a.JCC(amd64.E, e.deopt)
		case ir.OpLoadArrLen:
			src := e.alloc.LenLoc[in.Args[0]]
			if src != loc {
				r := e.loadG(src, amd64.RAX)
				e.storeG(loc, r)
			}
		case ir.OpLenTable:
			var tblR amd64.Reg
			if in.NumArgs == 1 {
				tblR = e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RCX)
			} else {
				e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RCX)
				e.a.CMPQImm(amd64.RCX, int32(tagTable))
				e.a.JCC(amd64.NE, e.deopt)
				e.c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RDX)
				tblR = amd64.RCX
			}
			e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(tblR, jitTblFlags))
			e.a.TESTQImm(amd64.RDX, (1<<jitTblFlagHashBit)|(1<<jitTblFlagMayHaveNilBit))
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(tblR, jitTblArrLen))
			e.storeG(loc, amd64.RAX)
		case ir.OpNegI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.NEGQ(amd64.RAX)
			e.storeG(loc, amd64.RAX)
		case ir.OpBNotI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.NOTQ(amd64.RAX)
			e.storeG(loc, amd64.RAX)
		case ir.OpAndI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.ANDQ(amd64.RAX, r)
			e.storeG(loc, amd64.RAX)
		case ir.OpOrI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.ORQ(amd64.RAX, r)
			e.storeG(loc, amd64.RAX)
		case ir.OpXorI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.XORQ(amd64.RAX, r)
			e.storeG(loc, amd64.RAX)
		case ir.OpShlI, ir.OpShrI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.emitLuaShift(in.Op == ir.OpShlI, l, r, loc)
		case ir.OpSarI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.SARQImm(amd64.RAX, uint8(in.ImmI))
			e.storeG(loc, amd64.RAX)
		case ir.OpIntToFloat:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if loc.Phys >= 0 {
				d := x64OptFPs[loc.Phys]
				e.a.XORPD(d, d)
				e.a.CVTSI2SDQ(d, l)
				break
			}
			e.a.XORPD(amd64.XMM12, amd64.XMM12)
			e.a.CVTSI2SDQ(amd64.XMM12, l)
			e.storeF(loc, amd64.XMM12)
		case ir.OpAbsI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.MOVQ(amd64.RCX, amd64.RAX)
			e.a.NEGQ(amd64.RCX)
			e.a.TESTQ(amd64.RAX, amd64.RAX)
			e.a.CMOVQ(amd64.L, amd64.RAX, amd64.RCX)
			e.storeG(loc, amd64.RAX)

		case ir.OpLoadStrByte:
			sR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			iR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if iR != amd64.RCX {
				e.a.MOVQ(amd64.RCX, iR)
			}
			if !in.BCE {
				e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(sR, jitStrLen))
				lNonNeg := e.a.NewLabel()
				e.a.TESTQ(amd64.RCX, amd64.RCX)
				e.a.JCC(amd64.GE, lNonNeg)
				e.a.ADDQ(amd64.RCX, amd64.RDX)
				e.a.ADDQImm(amd64.RCX, 1)
				e.a.Bind(lNonNeg)
				e.a.SUBQImm(amd64.RCX, 1)
				e.a.CMPQ(amd64.RCX, amd64.RDX)
				e.a.JCC(amd64.AE, e.deopt)
				e.a.MOVZXBL(amd64.RAX, amd64.Indexed(sR, amd64.RCX, 1, jitStrHeaderSize))
			} else {
				e.a.MOVZXBL(amd64.RAX, amd64.Indexed(sR, amd64.RCX, 1, jitStrHeaderSize-1))
			}
			e.storeG(loc, amd64.RAX)

		case ir.OpAddF:
			e.emitFPBinOp(in, loc, e.a.ADDSD)
		case ir.OpSubF:
			e.emitFPBinOp(in, loc, e.a.SUBSD)
		case ir.OpMulF:
			if bits, ok := e.constFloatBitsPre(in.Args[1]); ok && bits == 0x4000000000000000 {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
				if loc.Phys >= 0 {
					d := x64OptFPs[loc.Phys]
					if d != l {
						e.a.MOVAPD(d, l)
					}
					e.a.ADDSD(d, d)
					break
				}
				if l != amd64.XMM12 {
					e.a.MOVAPD(amd64.XMM12, l)
				}
				e.a.ADDSD(amd64.XMM12, amd64.XMM12)
				e.storeF(loc, amd64.XMM12)
				break
			}
			if bits, ok := e.constFloatBitsPre(in.Args[0]); ok && bits == 0x4000000000000000 {
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM12)
				if loc.Phys >= 0 {
					d := x64OptFPs[loc.Phys]
					if d != r {
						e.a.MOVAPD(d, r)
					}
					e.a.ADDSD(d, d)
					break
				}
				if r != amd64.XMM12 {
					e.a.MOVAPD(amd64.XMM12, r)
				}
				e.a.ADDSD(amd64.XMM12, amd64.XMM12)
				e.storeF(loc, amd64.XMM12)
				break
			}
			e.emitFPBinOp(in, loc, e.a.MULSD)
		case ir.OpDivF:
			e.emitFPBinOp(in, loc, e.a.DIVSD)
		case ir.OpNegF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
			if l != amd64.XMM12 {
				e.a.MOVAPD(amd64.XMM12, l)
			}
			e.a.MOVImm64(amd64.RAX, 0x8000000000000000)
			e.a.MOVQToX(amd64.XMM13, amd64.RAX)
			e.a.XORPD(amd64.XMM12, amd64.XMM13)
			e.storeF(loc, amd64.XMM12)
		case ir.OpSqrtF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
			d := e.dstF(loc, amd64.XMM12)
			// Legacy SQRTSD preserves the destination's upper lane. Break
			// its dependency on the previous iteration when the source is
			// distinct. Scalar values only use the low lane.
			if d != l {
				e.a.XORPD(d, d)
			}
			e.a.SQRTSD(d, l)
			e.storeF(loc, d)
		case ir.OpAbsF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
			if l != amd64.XMM12 {
				e.a.MOVAPD(amd64.XMM12, l)
			}
			e.a.MOVImm64(amd64.RAX, 0x7FFFFFFFFFFFFFFF)
			e.a.MOVQToX(amd64.XMM13, amd64.RAX)
			e.a.ANDPD(amd64.XMM12, amd64.XMM13)
			e.storeF(loc, amd64.XMM12)

		case ir.OpNotB:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if l != amd64.RAX {
				e.a.MOVQ(amd64.RAX, l)
			}
			e.a.XORQImm(amd64.RAX, 1)
			e.storeG(loc, amd64.RAX)
		case ir.OpCmpI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if c, ok := e.constIntPre(in.Args[1]); ok && c >= -0x80000000 && c <= 0x7fffffff {
				if c == 0 {
					e.a.TESTQ(l, l)
				} else {
					e.a.CMPQImm(l, int32(c))
				}
			} else {
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				e.a.CMPQ(l, r)
			}
			e.a.SETCC(mapX64IntCond(in.AuxCond), amd64.RAX)
			e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
			e.storeG(loc, amd64.RAX)
		case ir.OpCmpF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM13)
			e.emitCmpF(in.AuxCond, l, r, loc)

		case ir.OpLoadArrInt:
			if endIdx, arrID, idxAID, idxBID, ok := matchSpilledArrIntSwap(blk, i, e.alloc); ok {
				baseR := x64OptGPRs[e.alloc.ValLoc[arrID].Phys]
				idxAR := x64OptGPRs[e.alloc.ValLoc[idxAID].Phys]
				idxBR := x64OptGPRs[e.alloc.ValLoc[idxBID].Phys]
				e.a.MOVQLoad(amd64.RAX, amd64.Indexed(baseR, idxAR, 8, -8))
				e.a.MOVQLoad(amd64.RCX, amd64.Indexed(baseR, idxBR, 8, -8))
				e.a.MOVQStore(amd64.Indexed(baseR, idxAR, 8, -8), amd64.RCX)
				e.a.MOVQStore(amd64.Indexed(baseR, idxBR, 8, -8), amd64.RAX)
				i = endIdx
				continue
			}
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if in.BCE {
				d := e.dstG(loc, amd64.RAX)
				if k, ok := e.constInt(blk, in.Args[1]); ok && k >= 1 && k <= 512 {
					e.a.MOVQLoad(d, amd64.BaseDisp(baseR, int32((k-1)*8)))
					e.storeG(loc, d)
					continue
				}
				idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				e.a.MOVQLoad(d, amd64.Indexed(baseR, idxR, 8, -8))
				e.storeG(loc, d)
				continue
			}
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
			e.a.CMPQ(amd64.RCX, lenR)
			deoptLbl := e.preciseDeoptLbl(in)
			if tblSlot, ok := e.findArrIntKey0Slot(in); ok {
				lSlowIdx0 := e.a.NewLabel()
				lAfterLoad := e.a.NewLabel()
				e.a.JCC(amd64.AE, lSlowIdx0)
				e.a.MOVQLoad(amd64.RAX, amd64.Indexed(baseR, amd64.RCX, 8, 0))
				e.a.Bind(lAfterLoad)
				e.storeG(loc, amd64.RAX)
				e.c.deferred = append(e.c.deferred, func() {
					e.a.Bind(lSlowIdx0)
					// Fast path for integer key 0 stored in table hash (e.g. 0-indexed DP base case v[0]=0).
					// RCX == idx - 1, so idx == 0 iff RCX == -1. Only scratch RAX/RCX/RDX are clobbered.
					e.a.CMPQImm(amd64.RCX, -1)
					e.a.JCC(amd64.NE, deoptLbl)
					e.a.MOVLLoad(amd64.RAX, e.c.regBits(tblSlot))
					e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // *Table
					e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
					e.a.TESTQImm(amd64.RDX, 1<<jitTblFlagHashBit)
					e.a.JCC(amd64.E, deoptLbl)
					e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
					e.a.TESTL(amd64.RAX, amd64.RAX)
					e.a.JCC(amd64.E, deoptLbl)
					e.a.TESTQImm(amd64.RAX, -1<<31)
					e.a.JCC(amd64.NE, deoptLbl)
					e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX) // *tableHash
					e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitThashNodesRef))
					e.a.TESTL(amd64.RAX, amd64.RAX)
					e.a.JCC(amd64.E, deoptLbl)
					e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX) // &nodes[0] (hashIntPos(0, mod) == 0)
					lWalk := e.a.NewLabel()
					lHit := e.a.NewLabel()
					e.a.Bind(lWalk)
					e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitHNodeKey))
					e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitHNodeKey+8))
					e.a.ORQ(amd64.RCX, amd64.RDX)
					e.a.JCC(amd64.E, lHit)
					e.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitHNodeNext))
					e.a.TESTQ(amd64.RCX, amd64.RCX)
					e.a.JCC(amd64.E, deoptLbl)
					e.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RCX, amd64.RCX, 4, 0))
					e.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RCX, 8, 0))
					e.a.JMP(lWalk)
					e.a.Bind(lHit)
					e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitHNodeVal+8), int32(tagInt))
					e.a.JCC(amd64.NE, deoptLbl)
					e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitHNodeVal))
					e.a.JMP(lAfterLoad)
				})
				continue
			}
			e.a.JCC(amd64.AE, deoptLbl)
			e.a.MOVQLoad(amd64.RAX, amd64.Indexed(baseR, amd64.RCX, 8, 0))
			e.storeG(loc, amd64.RAX)

		case ir.OpLoadArrFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			d := e.dstF(loc, amd64.XMM12)
			if in.BCE {
				e.a.MOVSDLoad(d, amd64.Indexed(baseR, idxR, 8, -8))
				e.storeF(loc, d)
				continue
			}
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
			e.a.CMPQ(amd64.RCX, lenR)
			e.a.JCC(amd64.AE, e.deopt)
			e.a.MOVSDLoad(d, amd64.Indexed(baseR, amd64.RCX, 8, 0))
			e.storeF(loc, d)

		case ir.OpLoadArrGenericFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, e.deopt)
			}
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.ADDQ(amd64.RCX, baseR)
			if !in.BCE {
				e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitValTag), int32(tagFloat))
				e.a.JCC(amd64.NE, e.deopt)
			}
			d := e.dstF(loc, amd64.XMM12)
			e.a.MOVSDLoad(d, amd64.BaseDisp(amd64.RCX, jitValBits))
			e.storeF(loc, d)

		case ir.OpLoadArrBool:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, e.deopt)
			}
			e.a.MOVZXBL(amd64.RAX, amd64.Indexed(baseR, amd64.RCX, 1, 0))
			e.storeG(loc, amd64.RAX)

		case ir.OpLoadArrTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if in.BCE {
				if idxR != amd64.RCX {
					e.a.MOVQ(amd64.RCX, idxR)
				}
				e.a.SHLQImm(amd64.RCX, 4)
				d := e.dstG(loc, amd64.RAX)
				e.a.MOVQLoad(d, amd64.Indexed(baseR, amd64.RCX, 1, jitValBits-16))
				e.c.emitResolveSmall(d, d, amd64.RDX)
				e.storeG(loc, d)
				continue
			}
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
			e.a.CMPQ(amd64.RCX, lenR)
			e.a.JCC(amd64.AE, e.deopt)
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.ADDQ(amd64.RCX, baseR)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitValTag), int32(tagTable))
			e.a.JCC(amd64.NE, e.deopt)
			d := e.dstG(loc, amd64.RAX)
			e.a.MOVQLoad(d, amd64.BaseDisp(amd64.RCX, jitValBits))
			e.c.emitResolveSmall(d, d, amd64.RDX)
			e.storeG(loc, d)

		case ir.OpLoadArrClosure:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, e.deopt)
			}
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.ADDQ(amd64.RCX, baseR)
			e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, e.deopt)
			e.storeG(loc, amd64.RAX)

		case ir.OpLoadUniformClosureUV:
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, e.deopt)
			}
			cacheOff := jitCtxOptUVCache0
			if in.AuxIdx == 1 {
				cacheOff = jitCtxOptUVCache1
			}
			e.a.MOVQLoad(amd64.RAX, amd64.Indexed(x64Ctx, amd64.RCX, 8, cacheOff))
			e.storeG(loc, amd64.RAX)

		case ir.OpGuardCalleeClosedInt:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.emitGuardCalleeClosedInt(clR, loc, true, in.AuxIdx, in.ImmU, e.deopt)

		case ir.OpNewTableSmall:
			nFields := int(in.AuxIdx & 0xf)
			// Save all allocatable Tier-2 GPRs (6 regs = 48B, keeps RSP 16B aligned).
			for _, r := range x64OptGPRs {
				e.a.PUSHQ(r)
			}
			e.c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblSmall)
			e.a.CALLReg(amd64.RCX)
			for i := len(x64OptGPRs) - 1; i >= 0; i-- {
				e.a.POPQ(x64OptGPRs[i])
			}
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, e.deopt)
			e.c.emitResolveSmall(amd64.RAX, amd64.RDX, amd64.RCX) // RDX = *Table, RAX = tblRef
			shapeR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RCX)
			e.a.MOVLStore(amd64.BaseDisp(amd64.RDX, jitTblShapeRef), shapeR)
			e.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RDX, jitTblSlotsLen), uint8(nFields))
			for j := 0; j < nFields; j++ {
				ft := ir.Type((in.AuxIdx >> (4 + 4*j)) & 0xf)
				off := int32(jitTblInlineSlots) + int32(j)*16
				switch ft {
				case ir.TInt:
					vr := e.loadG(e.alloc.ValLoc[in.Args[1+j]], amd64.RCX)
					e.a.MOVQStore(amd64.BaseDisp(amd64.RDX, off), vr)
					e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, off+8), int32(tagInt))
				case ir.TFloat:
					fr := e.loadF(e.alloc.ValLoc[in.Args[1+j]], amd64.XMM14)
					e.a.MOVSDStore(amd64.BaseDisp(amd64.RDX, off), fr)
					e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, off+8), int32(tagFloat))
				case ir.TBool:
					vr := e.loadG(e.alloc.ValLoc[in.Args[1+j]], amd64.RCX)
					e.a.LEAQ(amd64.RCX, amd64.BaseDisp(vr, int32(tagFalse)))
					e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, off), 0)
					e.a.MOVQStore(amd64.BaseDisp(amd64.RDX, off+8), amd64.RCX)
				}
			}
			e.storeG(loc, amd64.RAX)

		case ir.OpStoreArrTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, e.deopt)
			}
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.ADDQ(amd64.RCX, baseR) // RCX = &arr[idx-1]
			valR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 0), valR)
			e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, 8), int32(tagTable))
			// Check BarrierBack on destination table `a` (stored in Lua reg in.Slot).
			e.c.loadReg(int(in.Slot), amd64.RAX, amd64.RDX)
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblMark))
			lBarDone := e.a.NewLabel()
			e.a.TESTQImm(amd64.RDX, 1<<jitMarkBlackBit)
			e.a.JCC(amd64.E, lBarDone)
			for _, r := range x64OptGPRs {
				e.a.PUSHQ(r)
			}
			e.a.MOVQ(amd64.RSI, amd64.RAX)
			e.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
			e.c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
			e.a.CALLReg(amd64.R11)
			for i := len(x64OptGPRs) - 1; i >= 0; i-- {
				e.a.POPQ(x64OptGPRs[i])
			}
			e.a.Bind(lBarDone)

		case ir.OpStoreArrInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if in.BCE {
				if k, ok := e.constInt(blk, in.Args[1]); ok && k >= 1 && k <= 512 {
					valR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RDX)
					e.a.MOVQStore(amd64.BaseDisp(baseR, int32((k-1)*8)), valR)
					continue
				}
				idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
				valR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RDX)
				e.a.MOVQStore(amd64.Indexed(baseR, idxR, 8, -8), valR)
				continue
			}
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
			e.a.CMPQ(amd64.RCX, lenR)
			if (e.reg.HasInnerWhile || e.reg.PreciseDeopt) && in.DeoptPC >= 0 && in.DeoptPC < len(e.c.bp.proto.Code) {
				lStDeopt := e.a.NewLabel()
				e.a.JCC(amd64.AE, lStDeopt)
				inCopy := *in
				e.c.deferred = append(e.c.deferred, func() {
					e.a.Bind(lStDeopt)
					e.emitMaterializeVars(false)
					w := e.c.bp.proto.Code[inCopy.DeoptPC]
					if w.Op() == bytecode.OP_SETTABLE {
						idxD := e.loadG(e.alloc.ValLoc[inCopy.Args[1]], amd64.RAX)
						e.c.storeRegTagImm(int(w.B()), idxD, int32(tagInt))
						if !w.K() {
							valD := e.loadG(e.alloc.ValLoc[inCopy.Args[2]], amd64.RAX)
							e.c.storeRegTagImm(int(w.C()), valD, int32(tagInt))
						}
					} else if w.Op() == bytecode.OP_SETI && !w.K() {
						valD := e.loadG(e.alloc.ValLoc[inCopy.Args[2]], amd64.RAX)
						e.c.storeRegTagImm(int(w.C()), valD, int32(tagInt))
					}
					if e.reg.Kind == ir.LoopForInt {
						a := int(e.reg.ForBase)
						remD := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
						if remD != amd64.RAX {
							e.a.MOVQ(amd64.RAX, remD)
						}
						e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
						e.a.SUBQImm(amd64.RAX, 1)
						e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
						e.emitStoreForStepAndIdx(a)
					}
					e.a.JMP(e.c.pcLabels[inCopy.DeoptPC])
				})
			} else {
				e.a.JCC(amd64.AE, e.deopt)
			}
			valR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RDX)
			e.a.MOVQStore(amd64.Indexed(baseR, amd64.RCX, 8, 0), valR)

		case ir.OpStoreArrFlt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			if in.BCE {
				valF := e.loadF(e.alloc.ValLoc[in.Args[2]], amd64.XMM12)
				e.a.MOVSDStore(amd64.Indexed(baseR, idxR, 8, -8), valF)
				continue
			}
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
			e.a.CMPQ(amd64.RCX, lenR)
			e.a.JCC(amd64.AE, e.deopt)
			valF := e.loadF(e.alloc.ValLoc[in.Args[2]], amd64.XMM12)
			e.a.MOVSDStore(amd64.Indexed(baseR, amd64.RCX, 8, 0), valF)

		case ir.OpStoreArrGenericFlt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				e.a.JCC(amd64.AE, e.deopt)
			}
			e.a.SHLQImm(amd64.RCX, 4)
			e.a.ADDQ(amd64.RCX, baseR)
			valF := e.loadF(e.alloc.ValLoc[in.Args[2]], amd64.XMM12)
			e.a.MOVSDStore(amd64.BaseDisp(amd64.RCX, jitValBits), valF)
			e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitValTag), int32(tagFloat))

		case ir.OpStoreArrBool:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			e.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxR, -1))
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], amd64.RDX)
				e.a.CMPQ(amd64.RCX, lenR)
				if e.reg.HasInnerWhile && in.DeoptPC >= 0 && in.DeoptPC < len(e.c.bp.proto.Code) {
					lStDeopt := e.a.NewLabel()
					e.a.JCC(amd64.AE, lStDeopt)
					inCopy := *in
					e.c.deferred = append(e.c.deferred, func() {
						e.a.Bind(lStDeopt)
						w := e.c.bp.proto.Code[inCopy.DeoptPC]
						if w.Op() == bytecode.OP_SETTABLE {
							idxD := e.loadG(e.alloc.ValLoc[inCopy.Args[1]], amd64.RAX)
							e.c.storeRegTagImm(int(w.B()), idxD, int32(tagInt))
						}
						if e.reg.Kind == ir.LoopForInt {
							a := int(e.reg.ForBase)
							remD := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
							if remD != amd64.RAX {
								e.a.MOVQ(amd64.RAX, remD)
							}
							e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
							e.a.SUBQImm(amd64.RAX, 1)
							e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
							e.emitStoreForStepAndIdx(a)
						}
						e.emitMaterializeVars(false)
						e.a.JMP(e.c.pcLabels[inCopy.DeoptPC])
					})
				} else {
					e.a.JCC(amd64.AE, e.deopt)
				}
			}
			valR := e.loadG(e.alloc.ValLoc[in.Args[2]], amd64.RDX)
			e.a.MOVBStore(amd64.Indexed(baseR, amd64.RCX, 1, 0), valR)

		case ir.OpGuardShape:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if !in.BCE {
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
				e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
				e.a.CMPQ(amd64.RCX, amd64.RDX)
				e.a.JCC(amd64.NE, e.deopt)
				e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
				e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
				e.a.JCC(amd64.NE, e.deopt)
				if in.ImmI != 0 {
					// Reject tables with metatables before any OpStoreSlot* (preserves __newindex on nil own slots).
					e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
					e.a.JCC(amd64.NE, e.deopt)
				}
			}
			d := e.dstG(loc, amd64.RAX)
			lExt := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblStorageRef), 0)
			e.a.JCC(amd64.NE, lExt)
			e.a.LEAQ(d, amd64.BaseDisp(tblR, jitTblInlineSlots))
			e.a.Bind(lDone)
			e.storeG(loc, d)
			tblRCopy := tblR
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lExt)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblRCopy, jitTblStorageRef))
				e.c.emitResolveSmall(amd64.RCX, d, amd64.RDX)
				e.a.JMP(lDone)
			})

		case ir.OpGuardShapeDyn:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			if !in.BCE {
				shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RDX)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
				e.a.CMPL(amd64.RCX, shapeR)
				e.a.JCC(amd64.NE, e.deopt)
				e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
				e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
				e.a.JCC(amd64.NE, e.deopt)
				if in.ImmI != 0 {
					e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
					e.a.JCC(amd64.NE, e.deopt)
				}
			}
			d := e.dstG(loc, amd64.RAX)
			lExt := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblStorageRef), 0)
			e.a.JCC(amd64.NE, lExt)
			e.a.LEAQ(d, amd64.BaseDisp(tblR, jitTblInlineSlots))
			e.a.Bind(lDone)
			e.storeG(loc, d)
			tblRCopy := tblR
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lExt)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblRCopy, jitTblStorageRef))
				e.c.emitResolveSmall(amd64.RCX, d, amd64.RDX)
				e.a.JMP(lDone)
			})

		case ir.OpCmpShapeDyn:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RDX)
			lFalse := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
			e.a.CMPL(amd64.RCX, shapeR)
			e.a.JCC(amd64.NE, lFalse)
			e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
			e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
			e.a.JCC(amd64.NE, lFalse)
			e.a.MOVImm64(amd64.RAX, 1)
			e.a.JMP(lDone)
			e.a.Bind(lFalse)
			e.a.XORL(amd64.RAX, amd64.RAX)
			e.a.Bind(lDone)
			e.storeG(loc, amd64.RAX)

		case ir.OpGuardSlotTag:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			wantTag := int32(tagInt)
			if in.Type == ir.TFloat {
				wantTag = int32(tagFloat)
			}
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), wantTag)
			e.a.JCC(amd64.NE, e.deopt)

		case ir.OpGuardSlotCalleePro:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagClosure))
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, off+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitClProtoIdx))
			e.a.MOVImm64(amd64.RDX, uint64(in.AuxU32))
			e.a.CMPQ(amd64.RCX, amd64.RDX)
			e.a.JCC(amd64.NE, e.deopt)

		case ir.OpLoadSlotFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			if !in.BCE {
				// Require strict tagFloat (deopt on tagInt so plain field copies preserve integer values).
				e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagFloat))
				e.a.JCC(amd64.NE, e.deopt)
			}
			d := e.dstF(loc, amd64.XMM12)
			e.a.MOVSDLoad(d, amd64.BaseDisp(baseR, off+jitValBits))
			e.storeF(loc, d)

		case ir.OpGuardMetaIndexLeaf:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.emitGuardMetaIndexCore(tblR, in.AuxU32, in.AuxIdx, -1, int32(in.ImmI), uint32(in.ImmI2), e.deopt)
			e.a.MOVImm64(amd64.RAX, in.ImmU)
			if in.Type == ir.TFloat {
				e.a.MOVQToX(amd64.XMM12, amd64.RAX)
				e.storeF(loc, amd64.XMM12)
			} else {
				e.storeG(loc, amd64.RAX)
			}

		case ir.OpLoadProtoField:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.emitLoadProtoField(tblR, loc, true, in.AuxIdx, int32(in.ImmI2-1), in.Type == ir.TFloat, in.ImmI != 0, e.deopt)

		case ir.OpGuardMetaNewIndexInc:
			valID := ir.NoVal
			valIsFloat := false
			if in.NumArgs >= 2 && in.Args[1] != ir.NoVal {
				valID = in.Args[1]
				valIsFloat = e.alloc.ValLoc[valID].IsFP
			}
			e.emitMetaNewIndexIncStep(in.Args[0], valID, valIsFloat, in.AuxU32, uint32(uint64(in.ImmI2)>>32), in.AuxIdx, int32(in.ImmI), uint32(in.ImmI2), int64(in.ImmU), false, 0, e.deopt)

		case ir.OpLoadSlotNumFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			lInt := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagFloat))
			e.a.JCC(amd64.NE, lInt)
			e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(baseR, off+jitValBits))
			e.a.JMP(lDone)
			e.a.Bind(lInt)
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagInt))
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(baseR, off+jitValBits))
			e.a.XORPD(amd64.XMM12, amd64.XMM12)
			e.a.CVTSI2SDQ(amd64.XMM12, amd64.RCX)
			e.a.Bind(lDone)
			e.storeF(loc, amd64.XMM12)

		case ir.OpLoadSlotInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			if !in.BCE {
				e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagInt))
				e.a.JCC(amd64.NE, e.deopt)
			}
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, off+jitValBits))
			e.storeG(loc, amd64.RAX)

		case ir.OpLoadSlotTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			off := in.AuxIdx * 16
			e.a.CMPQMemImm(amd64.BaseDisp(baseR, off+jitValTag), int32(tagTable))
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, off+jitValBits))
			e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
			e.storeG(loc, amd64.RAX)

		case ir.OpGuardValArr:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			e.a.CMPBMemImm(amd64.BaseDisp(tblR, jitTblArrKind), in.Type.ExpectedArrKind())
			e.a.JCC(amd64.NE, e.deopt)
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblArrLen))
			e.a.TESTL(amd64.RDX, amd64.RDX)
			e.a.JCC(amd64.E, e.deopt)
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, amd64.RDX)
			}
			e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(tblR, jitTblArrRef))
			e.a.TESTL(amd64.RAX, amd64.RAX)
			e.a.JCC(amd64.E, e.deopt)
			e.c.emitResolveFast(amd64.RAX, amd64.RAX, amd64.RDX)
			e.storeG(loc, amd64.RAX)

		case ir.OpStoreSlotFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			valF := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM12)
			off := in.AuxIdx * 16
			e.a.MOVSDStore(amd64.BaseDisp(baseR, off+jitValBits), valF)
			if !in.BCE {
				e.a.MOVQStoreImm32(amd64.BaseDisp(baseR, off+jitValTag), int32(tagFloat))
			}

		case ir.OpStoreSlotInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
			valR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RCX)
			off := in.AuxIdx * 16
			e.a.MOVQStore(amd64.BaseDisp(baseR, off+jitValBits), valR)
			if !in.BCE {
				e.a.MOVQStoreImm32(amd64.BaseDisp(baseR, off+jitValTag), int32(tagInt))
			}
		}
	}
}

func (e *x64OptEmit) emitCmpF(cc ir.CmpCond, l, r amd64.XReg, loc ir.RegLoc) {
	// NaN-safe IEEE-754 float64 comparisons via UCOMISD.
	switch cc {
	case ir.CmpEQ:
		e.a.UCOMISD(l, r)
		e.a.SETCC(amd64.E, amd64.RAX)
		e.a.SETCC(amd64.NP, amd64.RCX)
		e.a.ANDQ(amd64.RAX, amd64.RCX)
		e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
	case ir.CmpNE:
		e.a.UCOMISD(l, r)
		e.a.SETCC(amd64.NE, amd64.RAX)
		e.a.SETCC(amd64.P, amd64.RCX)
		e.a.ORQ(amd64.RAX, amd64.RCX)
		e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
	case ir.CmpGT:
		e.a.UCOMISD(l, r)
		e.a.SETCC(amd64.A, amd64.RAX)
		e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
	case ir.CmpGE:
		e.a.UCOMISD(l, r)
		e.a.SETCC(amd64.AE, amd64.RAX)
		e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
	case ir.CmpLT:
		e.a.UCOMISD(r, l)
		e.a.SETCC(amd64.A, amd64.RAX)
		e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
	case ir.CmpLE:
		e.a.UCOMISD(r, l)
		e.a.SETCC(amd64.AE, amd64.RAX)
		e.a.MOVZXBQReg(amd64.RAX, amd64.RAX)
	}
	e.storeG(loc, amd64.RAX)
}

func (e *x64OptEmit) emitLuaShift(isLeft bool, valR, amtR amd64.Reg, loc ir.RegLoc) {
	if valR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, valR)
	}
	if amtR != amd64.RCX {
		e.a.MOVQ(amd64.RCX, amtR)
	}
	lNeg := e.a.NewLabel()
	lZero := e.a.NewLabel()
	lDone := e.a.NewLabel()
	e.a.CMPQImm(amd64.RCX, 0)
	e.a.JCC(amd64.L, lNeg)
	e.a.CMPQImm(amd64.RCX, 64)
	e.a.JCC(amd64.GE, lZero)
	if isLeft {
		e.a.SHLQCL(amd64.RAX)
	} else {
		e.a.SHRQCL(amd64.RAX)
	}
	e.a.JMP(lDone)
	e.a.Bind(lNeg)
	e.a.NEGQ(amd64.RCX)
	e.a.CMPQImm(amd64.RCX, 64)
	e.a.JCC(amd64.AE, lZero)
	if isLeft {
		e.a.SHRQCL(amd64.RAX)
	} else {
		e.a.SHLQCL(amd64.RAX)
	}
	e.a.JMP(lDone)
	e.a.Bind(lZero)
	e.a.XORL(amd64.RAX, amd64.RAX)
	e.a.Bind(lDone)
	e.storeG(loc, amd64.RAX)
}

func (e *x64OptEmit) constIntPre(id ir.ValID) (int64, bool) {
	if id == ir.NoVal {
		return 0, false
	}
	for i := range e.reg.Preheader {
		in := &e.reg.Preheader[i]
		if !in.Dead && in.ID == id && in.Op == ir.OpConstInt {
			return in.ImmI, true
		}
	}
	return 0, false
}

func (e *x64OptEmit) constFloatBitsPre(id ir.ValID) (uint64, bool) {
	if id == ir.NoVal {
		return 0, false
	}
	for i := range e.reg.Preheader {
		in := &e.reg.Preheader[i]
		if !in.Dead && in.ID == id && in.Op == ir.OpConstFloat {
			return in.ImmU, true
		}
	}
	return 0, false
}

func (e *x64OptEmit) emitCmpIImmOrReg(lID, rID ir.ValID, blk *ir.Block) {
	lLoc := e.alloc.ValLoc[lID]
	if fl, ok := e.fusedLoc[lID]; ok {
		lLoc = fl
	}
	l := e.loadG(lLoc, amd64.RAX)
	if c, ok := e.constIntPre(rID); ok && c >= -0x80000000 && c <= 0x7fffffff {
		if c == 0 {
			e.a.TESTQ(l, l)
		} else {
			e.a.CMPQImm(l, int32(c))
		}
		return
	}
	if blk != nil {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.ID == rID && in.Op == ir.OpConstInt && in.ImmI >= -0x80000000 && in.ImmI <= 0x7fffffff {
				if in.ImmI == 0 {
					e.a.TESTQ(l, l)
				} else {
					e.a.CMPQImm(l, int32(in.ImmI))
				}
				return
			}
		}
	}
	rLoc := e.alloc.ValLoc[rID]
	if fl, ok := e.fusedLoc[rID]; ok {
		rLoc = fl
	}
	r := e.loadG(rLoc, amd64.RCX)
	e.a.CMPQ(l, r)
}

func (e *x64OptEmit) emitFPBinOp(in *ir.Inst, loc ir.RegLoc, op func(dst, src amd64.XReg)) {
	l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
	r := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM13)
	if loc.Phys >= 0 {
		d := x64OptFPs[loc.Phys]
		if d != r {
			if d != l {
				e.a.MOVAPD(d, l)
			}
			op(d, r)
			return
		}
	}
	if l != amd64.XMM12 {
		e.a.MOVAPD(amd64.XMM12, l)
	}
	op(amd64.XMM12, r)
	e.storeF(loc, amd64.XMM12)
}

func findFusedCond(blk *ir.Block) (cmpIdx, notIdx int, invert bool) {
	cmpIdx, notIdx = -1, -1
	if blk.Term.Kind != ir.TermCondBr || blk.Term.CondVal == ir.NoVal {
		return
	}
	condVal := blk.Term.CondVal
	i := len(blk.Insts) - 1
	for i >= 0 && blk.Insts[i].Dead {
		i--
	}
	if i >= 0 && blk.Insts[i].ID == condVal && blk.Insts[i].Op == ir.OpNotB {
		notIdx = i
		condVal = blk.Insts[i].Args[0]
		invert = true
		i--
		for i >= 0 && blk.Insts[i].Dead {
			i--
		}
	}
	if i >= 0 && blk.Insts[i].ID == condVal && (blk.Insts[i].Op == ir.OpCmpF || blk.Insts[i].Op == ir.OpCmpI || blk.Insts[i].Op == ir.OpCmpShapeDyn) {
		for j := i + 1; j < len(blk.Insts); j++ {
			if j == notIdx || blk.Insts[j].Dead {
				continue
			}
			for k := uint8(0); k < blk.Insts[j].NumArgs; k++ {
				if blk.Insts[j].Args[k] == condVal {
					return -1, -1, false
				}
			}
		}
		return i, notIdx, invert
	}
	return -1, -1, false
}

func isEmptyBackedgeBlock(blk *ir.Block) bool {
	if blk.Term.Kind != ir.TermBackedge {
		return false
	}
	for i := range blk.Insts {
		if !blk.Insts[i].Dead {
			return false
		}
	}
	return true
}

func idxUsedInBody(reg *ir.LoopRegion) bool {
	idxVar := -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
			break
		}
	}
	if idxVar < 0 {
		return false
	}
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == ir.OpGetVar && int(in.AuxIdx) == idxVar {
				return true
			}
		}
	}
	return false
}

func isZeroBodyLoop(reg *ir.LoopRegion) bool {
	if reg.Kind != ir.LoopForInt || reg.Vec != nil || len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != ir.TermBackedge {
		return false
	}
	for i := range reg.Blocks[0].Insts {
		if !reg.Blocks[0].Insts[i].Dead {
			return false
		}
	}
	return true
}

func matchFibRecurrence(reg *ir.LoopRegion) (shiftVar, addVar int, ok bool) {
	if reg.Kind != ir.LoopForInt || reg.Vec != nil || len(reg.Blocks) != 1 {
		return 0, 0, false
	}
	blk := reg.Blocks[0]
	if blk.Term.Kind != ir.TermBackedge || !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) {
		return 0, 0, false
	}
	if idxUsedInBody(reg) {
		return 0, 0, false
	}
	// Classify kill-before-use non-live-out loop-local TInt temporaries vs state vars.
	firstOp := make(map[int]ir.Op, len(reg.Vars))
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == ir.OpGetVar || in.Op == ir.OpSetVar {
			vi := int(in.AuxIdx)
			if _, seen := firstOp[vi]; !seen {
				firstOp[vi] = in.Op
			}
		}
	}
	isTemp := make(map[int]bool, len(reg.Vars))
	for i, lv := range reg.Vars {
		if !lv.IsForIdx && lv.Type == ir.TInt && !lv.LiveOut && firstOp[i] == ir.OpSetVar {
			isTemp[i] = true
		}
	}
	getVarOf := make(map[ir.ValID]int, 4)
	addOf := make(map[ir.ValID][2]int, 2)
	tempGet := make(map[int]int, len(isTemp))
	tempAdd := make(map[int][2]int, len(isTemp))
	var setCount int
	var sDst, sSrc, aDst int
	var aPair [2]int
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case ir.OpGetVar:
			vi := int(in.AuxIdx)
			if vi < 0 || vi >= len(reg.Vars) || reg.Vars[vi].IsForIdx || reg.Vars[vi].Type != ir.TInt {
				return 0, 0, false
			}
			if isTemp[vi] {
				if sv, ok := tempGet[vi]; ok {
					getVarOf[in.ID] = sv
				} else if ap, ok := tempAdd[vi]; ok {
					addOf[in.ID] = ap
				} else {
					return 0, 0, false
				}
			} else {
				getVarOf[in.ID] = vi
			}
		case ir.OpAddI:
			v0, ok0 := getVarOf[in.Args[0]]
			v1, ok1 := getVarOf[in.Args[1]]
			if !ok0 || !ok1 {
				return 0, 0, false
			}
			addOf[in.ID] = [2]int{v0, v1}
		case ir.OpSetVar:
			dst := int(in.AuxIdx)
			if dst < 0 || dst >= len(reg.Vars) || reg.Vars[dst].IsForIdx || reg.Vars[dst].Type != ir.TInt {
				return 0, 0, false
			}
			if isTemp[dst] {
				delete(tempGet, dst)
				delete(tempAdd, dst)
				if sv, isGet := getVarOf[in.Args[0]]; isGet {
					tempGet[dst] = sv
				} else if ap, isAdd := addOf[in.Args[0]]; isAdd {
					tempAdd[dst] = ap
				} else {
					return 0, 0, false
				}
				continue
			}
			setCount++
			if sv, isGet := getVarOf[in.Args[0]]; isGet {
				sDst, sSrc = dst, sv
			} else if ap, isAdd := addOf[in.Args[0]]; isAdd {
				aDst, aPair = dst, ap
			} else {
				return 0, 0, false
			}
		default:
			return 0, 0, false
		}
	}
	if setCount != 2 || sDst == aDst || sSrc != aDst {
		return 0, 0, false
	}
	if !((aPair[0] == sDst && aPair[1] == aDst) || (aPair[0] == aDst && aPair[1] == sDst)) {
		return 0, 0, false
	}
	return sDst, aDst, true
}

func (e *x64OptEmit) emitZeroBodyLoop(lChunkDone amd64.Label) {
	if e.reg.ZeroBodyTrace {
		e.emitAlgBumpStat(0)
	}
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if e.reg.Vars[e.idxVar].LiveOut {
		if e.reg.HasConstStep && (e.reg.ConstStep == 1 || e.reg.ConstStep == -1) {
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
			if e.reg.ConstStep == 1 {
				e.a.ADDQ(idxR, remR)
			} else {
				e.a.SUBQ(idxR, remR)
			}
			e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		} else {
			e.a.MOVQ(amd64.RCX, remR)
			if e.reg.HasConstStep {
				e.a.MOVImm64(amd64.RDX, uint64(e.reg.ConstStep))
				e.a.IMULQ(amd64.RCX, amd64.RDX)
			} else {
				stepR := e.loadG(e.alloc.ValLoc[e.stepVal], amd64.RDX)
				e.a.IMULQ(amd64.RCX, stepR)
			}
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
			e.a.ADDQ(idxR, amd64.RCX)
			e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		}
	}
	e.a.JMP(lChunkDone)
}

func (e *x64OptEmit) emitFib2xLoop(shiftV, addV int, lScalar, lChunkDone amd64.Label) {
	r0 := x64OptGPRs[e.alloc.VarLoc[shiftV].Phys]
	r1 := x64OptGPRs[e.alloc.VarLoc[addV].Phys]

	// Exact 64-bit modular 2x2 matrix exponentiation M^rem mod 2^64 when rem >= 8.
	if e.alloc.ValLoc[e.cntVal].Phys >= 0 {
		busy := make(map[amd64.Reg]bool, 6)
		busy[r0] = true
		busy[r1] = true
		busy[x64OptGPRs[e.alloc.ValLoc[e.cntVal].Phys]] = true
		if e.alloc.VarLoc[e.idxVar].Phys >= 0 {
			busy[x64OptGPRs[e.alloc.VarLoc[e.idxVar].Phys]] = true
		}
		var free []amd64.Reg
		for _, g := range x64OptGPRs {
			if !busy[g] {
				free = append(free, g)
			}
		}
		if len(free) >= 2 {
			b0, b1 := free[0], free[1]
			remR := x64OptGPRs[e.alloc.ValLoc[e.cntVal].Phys]
			lSmall := e.a.NewLabel()
			lMatTop := e.a.NewLabel()
			lSkipMul := e.a.NewLabel()
			e.a.CMPQImm(remR, 8)
			e.a.JCC(amd64.B, lSmall)

			// Advance idx by ConstStep * remR up front (all remR steps consumed).
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
			if e.reg.ConstStep > 0 {
				e.a.ADDQ(idxR, remR)
			} else {
				e.a.SUBQ(idxR, remR)
			}
			e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

			e.a.XORL(b0, b0)
			e.a.MOVImm32(b1, 1)
			e.a.Bind(lMatTop)
			e.a.TESTQImm(remR, 1)
			e.a.JCC(amd64.E, lSkipMul)
			// t0 = b0*r0 + b1*r1 (RCX)
			e.a.MOVQ(amd64.RAX, b0)
			e.a.IMULQ(amd64.RAX, r0)
			e.a.MOVQ(amd64.RDX, b1)
			e.a.IMULQ(amd64.RDX, r1)
			e.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RAX, amd64.RDX, 1, 0))
			// t1 = b1*(r0 + r1) + b0*r1 (RAX)
			e.a.LEAQ(amd64.RAX, amd64.Indexed(r0, r1, 1, 0))
			e.a.IMULQ(amd64.RAX, b1)
			e.a.MOVQ(amd64.RDX, b0)
			e.a.IMULQ(amd64.RDX, r1)
			e.a.ADDQ(amd64.RAX, amd64.RDX)
			e.a.MOVQ(r0, amd64.RCX)
			e.a.MOVQ(r1, amd64.RAX)
			e.a.Bind(lSkipMul)
			e.a.SHRQImm(remR, 1)
			e.a.TESTQ(remR, remR)
			e.a.JCC(amd64.E, lChunkDone)
			// nb0 = b0*b0 + b1*b1 (RCX)
			e.a.MOVQ(amd64.RAX, b0)
			e.a.IMULQ(amd64.RAX, b0)
			e.a.MOVQ(amd64.RDX, b1)
			e.a.IMULQ(amd64.RDX, b1)
			e.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RAX, amd64.RDX, 1, 0))
			// nb1 = b1*(2*b0 + b1) (RAX)
			e.a.LEAQ(amd64.RAX, amd64.Indexed(b1, b0, 2, 0))
			e.a.IMULQ(amd64.RAX, b1)
			e.a.MOVQ(b0, amd64.RCX)
			e.a.MOVQ(b1, amd64.RAX)
			e.a.JMP(lMatTop)
			e.a.Bind(lSmall)
		}
	}

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.MOVQ(amd64.RCX, remR) // save startRem in RCX
	lTop := e.a.NewLabel()
	lFixup := e.a.NewLabel()
	e.a.SUBQImm(remR, 2)
	e.a.JCC(amd64.B, lFixup)
	e.a.Bind(lTop)
	e.a.ADDQ(r0, r1)
	e.a.ADDQ(r1, r0)
	e.a.SUBQImm(remR, 2)
	e.a.JCC(amd64.AE, lTop)
	e.a.Bind(lFixup)
	e.a.ADDQImm(remR, 2)
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.SUBQ(amd64.RCX, remR) // done = startRem - rem
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if e.reg.ConstStep > 0 {
		e.a.ADDQ(idxR, amd64.RCX)
	} else {
		e.a.SUBQ(idxR, amd64.RCX)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	e.a.TESTQ(remR, remR)
	e.a.JCC(amd64.E, lChunkDone)
}

func hasZeroInitVar(reg *ir.LoopRegion) bool {
	for _, lv := range reg.Vars {
		if lv.ZeroInit {
			return true
		}
	}
	return false
}

func hasGuardShape(reg *ir.LoopRegion) bool {
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && (blk.Insts[i].Op == ir.OpGuardShape || blk.Insts[i].Op == ir.OpGuardShapeDyn) {
				return true
			}
		}
	}
	return false
}

func hasGuardSelfShape(reg *ir.LoopRegion) bool {
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead && reg.Preheader[i].Op == ir.OpGuardSelfShape {
			return true
		}
	}
	return false
}

func hasArrStore(reg *ir.LoopRegion) bool {
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case ir.OpStoreArrInt, ir.OpStoreArrFlt, ir.OpStoreArrGenericFlt, ir.OpStoreArrBool:
				return true
			}
		}
	}
	return false
}

// emitPureAddFInvFast folds exact IEEE-754 dyadic `acc = acc + inv` chunks in O(1)
// when low 36 mantissa bits of inv and low 20 mantissa bits of non-zero acc are 0,
// exponents lie in [500, 1500], and -2 <= es - ex <= 34 across rem in [4, 65536].
// Worst-case bit span with carry is 52 <= 53, guaranteeing 0 rounding on every
// intermediate sum. Uses only scratch GPRs RAX/RCX/RDX (never clobbers x64OptGPRs).
func (e *x64OptEmit) emitAlgR4(p *ir.AlgPlan, lChunkDone amd64.Label) {
	switch p.R4Kind {
	case ir.AlgR4PureAddFInv:
		e.emitPureAddFInvFast(p.R4AccVar, p.R4InvVal, p.Trace, lChunkDone)
	case ir.AlgR4PureAddFIdx:
		e.emitPureAddFIdxFast(p.R4AccVar, p.R4Offset, p.Trace, lChunkDone)
	case ir.AlgR4SlotAddFInv:
		e.emitSlotAddFInvFast(p.R4Slot, p.Trace, lChunkDone)
	case ir.AlgR4PredAddFInv:
		e.emitPredAddFInvFast(p, lChunkDone)
	case ir.AlgR4SwapAddF:
		e.emitSwapAddFFast(p, lChunkDone)
	}
}

// emitPredHitCount computes exact k_true into RAX for step in {+1, -1}, clobbering RAX, RCX, RDX.
// Supports both power-of-2 bitmasks (PredMod == 0) and arbitrary positive moduli (PredMod in [2, 1<<30]).
func (e *x64OptEmit) emitPredHitCount(p *ir.AlgPlan) {
	if p.PredMod > 0 {
		lIdxPos := e.a.NewLabel()
		lDPos := e.a.NewLabel()
		lNoExtra := e.a.NewLabel()
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
		if remR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, remR)
		}
		e.a.CQO()
		e.a.MOVImm64(amd64.RCX, uint64(p.PredMod))
		e.a.IDIVQ(amd64.RCX) // RAX = q, RDX = r in [0, m-1]
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
		e.a.MOVQToX(amd64.XMM14, amd64.RDX)

		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
		if idxR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, idxR)
		}
		e.a.CQO()
		e.a.IDIVQ(amd64.RCX) // RDX = idx % m (signed)
		e.a.TESTQ(amd64.RDX, amd64.RDX)
		e.a.JCC(amd64.NS, lIdxPos)
		e.a.ADDQ(amd64.RDX, amd64.RCX)
		e.a.Bind(lIdxPos) // RDX = idxMod in [0, m-1]

		e.a.MOVImm64(amd64.RAX, uint64(p.PredTarget))
		if p.ConstStep == 1 {
			e.a.SUBQ(amd64.RAX, amd64.RDX) // target - idxMod
		} else {
			e.a.SUBQ(amd64.RDX, amd64.RAX) // idxMod - target
			e.a.MOVQ(amd64.RAX, amd64.RDX)
		}
		e.a.TESTQ(amd64.RAX, amd64.RAX)
		e.a.JCC(amd64.NS, lDPos)
		e.a.ADDQ(amd64.RAX, amd64.RCX)
		e.a.Bind(lDPos) // RAX = d in [0, m-1]

		e.a.MOVQFromX(amd64.RDX, amd64.XMM14) // RDX = r
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp)) // RAX = q
		e.a.JCC(amd64.AE, lNoExtra)
		e.a.ADDQImm(amd64.RAX, 1)
		e.a.Bind(lNoExtra)
		return
	}
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if remR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, remR)
	}
	e.a.MOVQ(amd64.RDX, amd64.RAX)
	e.a.SHRQImm(amd64.RAX, p.PredShift) // RAX = rem >> p
	e.a.MOVImm64(amd64.RCX, uint64(p.PredMask))
	e.a.ANDQ(amd64.RDX, amd64.RCX) // RDX = rem & mask
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)

	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if idxR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, idxR)
	}
	e.a.ANDQ(amd64.RAX, amd64.RCX) // RAX = idx & mask
	e.a.MOVImm64(amd64.RCX, uint64(p.PredTarget))
	if p.ConstStep == 1 {
		e.a.SUBQ(amd64.RCX, amd64.RAX) // RCX = target - (idx & mask)
	} else {
		e.a.SUBQ(amd64.RAX, amd64.RCX) // RAX = (idx & mask) - target
		e.a.MOVQ(amd64.RCX, amd64.RAX)
	}
	e.a.MOVImm64(amd64.RAX, uint64(p.PredMask))
	e.a.ANDQ(amd64.RCX, amd64.RAX) // RCX = d
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.CMPQ(amd64.RCX, amd64.RDX)
	lNoExtra := e.a.NewLabel()
	e.a.JCC(amd64.AE, lNoExtra)
	e.a.ADDQImm(amd64.RAX, 1)
	e.a.Bind(lNoExtra)
}

func (e *x64OptEmit) emitPredAddFInvFast(p *ir.AlgPlan, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	lExact := e.a.NewLabel()
	lPredFinish := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 4)
	e.a.JCC(amd64.B, lFallback)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lFallback)

	// RAX = exact hit count k_true in [0, rem].
	e.emitPredHitCount(p)
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lPredFinish)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)

	var xF amd64.XReg
	if p.PredIsSlot {
		tblR := e.loadG(e.alloc.ValLoc[p.PredTblVal], amd64.RAX)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
		e.a.MOVImm64(amd64.RDX, uint64(p.PredShape))
		e.a.CMPQ(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
		e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lExt)
		e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tblR, jitTblInlineSlots))
		e.a.JMP(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
		e.a.Bind(lBase)
		off := p.PredSlotIdx * 16
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagFloat))
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(amd64.RAX, off+jitValBits))
		xF = amd64.XMM12
	} else {
		xF = e.loadF(e.alloc.ValLoc[p.R4InvVal], amd64.XMM12)
	}
	e.a.MOVQFromX(amd64.RAX, xF)
	e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
	e.a.TESTQ(amd64.RAX, amd64.RDX)
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RAX, 52)
	e.a.ANDLImm(amd64.RAX, 0x7FF)
	e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, -500))
	e.a.CMPQImm(amd64.RCX, 1000)
	e.a.JCC(amd64.A, lFallback)

	sF := e.loadF(e.alloc.VarLoc[p.R4AccVar], amd64.XMM13)
	e.a.MOVQFromX(amd64.RCX, sF)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, lExact)
	e.a.TESTQImm(amd64.RCX, 0xFFFFF)
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lFallback)
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.ADDQImm(amd64.RCX, 2)
	e.a.CMPQImm(amd64.RCX, 36)
	e.a.JCC(amd64.A, lFallback)

	e.a.Bind(lExact)
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.CVTSI2SDQ(amd64.XMM14, amd64.RDX)
	e.a.MULSD(amd64.XMM14, xF)
	e.a.ADDSD(sF, amd64.XMM14)
	e.storeF(e.alloc.VarLoc[p.R4AccVar], sF)

	e.a.Bind(lPredFinish)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
	if idxR == amd64.RAX {
		// Unreachable: idxR is in RAX only if spilled, reload cleanly.
		idxR = e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
	}
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, remR)
	} else {
		e.a.SUBQ(idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if p.Trace {
		e.emitAlgBumpStat(6)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *x64OptEmit) emitSwapRotKFast(p *ir.AlgPlan, lChunkDone amd64.Label) {
	k := p.SwapK
	lFallback := e.a.NewLabel()
	lSeq := e.a.NewLabel()
	lSeqTop := e.a.NewLabel()
	lTail := e.a.NewLabel()
	lDone := e.a.NewLabel()
	lDyadicSOK := e.a.NewLabel()

	if e.alloc.UsedSpills > 24 {
		if p.Trace {
			e.emitAlgBumpStat(7)
		}
		return
	}
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, int32(k))
	e.a.JCC(amd64.B, lFallback)

	// Guard all K tables have expected ShapeRef, !isProto, and tagFloat at SwapSlot;
	// store x_0..x_{K-1} into optSpill[28..28+K-1].
	for i := 0; i < k; i++ {
		tblR := e.loadG(e.alloc.VarLoc[p.SwapTbls[i]], amd64.RAX)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
		e.a.MOVImm64(amd64.RDX, uint64(p.SwapShape))
		e.a.CMPQ(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
		e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lExt)
		e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tblR, jitTblInlineSlots))
		e.a.JMP(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
		e.a.Bind(lBase)
		off := p.SwapSlot * 16
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagFloat))
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, off+jitValBits))
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)), amd64.RDX)
	}

	sF := e.loadF(e.alloc.VarLoc[p.R4AccVar], amd64.XMM14)
	if sF != amd64.XMM14 {
		e.a.MOVAPD(amd64.XMM14, sF)
	}

	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, int32(k))
	e.a.JCC(amd64.B, lSeq)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lSeq)

	// Guard all x_i: low 36 bits == 0, e_i in [500, 1500], maxE - minE <= 1.
	// Keep minE in optSpill[24], maxE in optSpill[25].
	for i := 0; i < k; i++ {
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)))
		e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
		e.a.TESTQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.NE, lSeq)
		e.a.SHRQImm(amd64.RAX, 52)
		e.a.ANDLImm(amd64.RAX, 0x7FF)
		e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, -500))
		e.a.CMPQImm(amd64.RCX, 1000)
		e.a.JCC(amd64.A, lSeq)
		if i == 0 {
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8), amd64.RAX)
		} else {
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
			e.a.CMPQ(amd64.RAX, amd64.RCX)
			e.a.CMOVQ(amd64.L, amd64.RCX, amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RCX)
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8))
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.CMOVQ(amd64.G, amd64.RDX, amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8), amd64.RDX)
			e.a.SUBQ(amd64.RDX, amd64.RCX)
			e.a.CMPQImm(amd64.RDX, 1)
			e.a.JCC(amd64.A, lSeq)
		}
	}

	// Check s: +0.0 OR (low 20 bits == 0, es in [500, 1500], -2 <= es - minE <= 32).
	e.a.MOVQFromX(amd64.RCX, amd64.XMM14)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, lDyadicSOK)
	e.a.TESTQImm(amd64.RCX, 0xFFFFF)
	e.a.JCC(amd64.NE, lSeq)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lSeq)
	e.a.SUBQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
	e.a.ADDQImm(amd64.RCX, 2)
	e.a.CMPQImm(amd64.RCX, 34)
	e.a.JCC(amd64.A, lSeq)

	e.a.Bind(lDyadicSOK)
	e.a.MOVSDLoad(amd64.XMM13, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
	for i := 1; i < k; i++ {
		e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)))
		e.a.ADDSD(amd64.XMM13, amd64.XMM12)
	}
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if remR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, remR)
	}
	if k == 4 {
		e.a.SHRQImm(amd64.RAX, 2)
	} else {
		e.a.CQO()
		e.a.MOVImm64(amd64.RCX, uint64(k))
		e.a.IDIVQ(amd64.RCX)
	}
	e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
	e.a.MULSD(amd64.XMM12, amd64.XMM13)
	e.a.ADDSD(amd64.XMM14, amd64.XMM12)
	e.a.JMP(lTail)

	e.a.Bind(lSeq)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if remR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, remR)
	}
	if k == 4 {
		e.a.SHRQImm(amd64.RAX, 2)
	} else {
		e.a.CQO()
		e.a.MOVImm64(amd64.RCX, uint64(k))
		e.a.IDIVQ(amd64.RCX)
	}
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lTail)
	e.a.Bind(lSeqTop)
	for i := 0; i < k; i++ {
		e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)))
		e.a.ADDSD(amd64.XMM14, amd64.XMM12)
	}
	e.a.SUBQImm(amd64.RAX, 1)
	e.a.JCC(amd64.NE, lSeqTop)

	e.a.Bind(lTail)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if remR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, remR)
	}
	if k == 4 {
		e.a.ANDLImm(amd64.RAX, 3)
		e.a.MOVQ(amd64.RDX, amd64.RAX)
	} else {
		e.a.CQO()
		e.a.MOVImm64(amd64.RCX, uint64(k))
		e.a.IDIVQ(amd64.RCX) // RDX = tail in [0, K-1]
	}
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lDone)
	// Save old table pointers into optSpill[24..24+K-1].
	for i := 0; i < k; i++ {
		ti := e.loadG(e.alloc.VarLoc[p.SwapTbls[i]], amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((24+i)*8)), ti)
	}
	for t := 1; t < k; t++ {
		lNext := e.a.NewLabel()
		e.a.CMPQImm(amd64.RDX, int32(t))
		e.a.JCC(amd64.NE, lNext)
		for j := 0; j < t; j++ {
			e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+j)*8)))
			e.a.ADDSD(amd64.XMM14, amd64.XMM12)
		}
		for i := 0; i < k; i++ {
			e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((24+(i+t)%k)*8)))
			e.storeG(e.alloc.VarLoc[p.SwapTbls[i]], amd64.RAX)
		}
		e.a.JMP(lDone)
		e.a.Bind(lNext)
	}

	e.a.Bind(lDone)
	e.storeF(e.alloc.VarLoc[p.R4AccVar], amd64.XMM14)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, remR)
	} else {
		e.a.SUBQ(idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if p.Trace {
		e.emitAlgBumpStat(6)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *x64OptEmit) emitSwapAddFFast(p *ir.AlgPlan, lChunkDone amd64.Label) {
	if p.SwapK > 2 {
		e.emitSwapRotKFast(p, lChunkDone)
		return
	}
	lFallback := e.a.NewLabel()
	lSeq := e.a.NewLabel()
	lSeqTop := e.a.NewLabel()
	lOdd := e.a.NewLabel()
	lDone := e.a.NewLabel()
	lDyadicOK := e.a.NewLabel()
	lDyadicSOK := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 2)
	e.a.JCC(amd64.B, lFallback)

	// Guard both tblA and tblB have expected ShapeRef, !isProto, and tagFloat at SwapSlot.
	loadSlotFlt := func(tblVar int, dst amd64.XReg) {
		tblR := e.loadG(e.alloc.VarLoc[tblVar], amd64.RAX)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
		e.a.MOVImm64(amd64.RDX, uint64(p.SwapShape))
		e.a.CMPQ(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
		e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lExt)
		e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tblR, jitTblInlineSlots))
		e.a.JMP(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
		e.a.Bind(lBase)
		off := p.SwapSlot * 16
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagFloat))
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVSDLoad(dst, amd64.BaseDisp(amd64.RAX, off+jitValBits))
	}
	loadSlotFlt(p.SwapTblA, amd64.XMM12) // xa
	loadSlotFlt(p.SwapTblB, amd64.XMM13) // xb
	sF := e.loadF(e.alloc.VarLoc[p.R4AccVar], amd64.XMM14)
	if sF != amd64.XMM14 {
		e.a.MOVAPD(amd64.XMM14, sF)
	}

	// Fast dyadic pair reduction when 4 <= rem <= 65536.
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 4)
	e.a.JCC(amd64.B, lSeq)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lSeq)

	// Check xa: low 36 bits == 0, ea in [500, 1500].
	e.a.MOVQFromX(amd64.RAX, amd64.XMM12)
	e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
	e.a.TESTQ(amd64.RAX, amd64.RDX)
	e.a.JCC(amd64.NE, lSeq)
	e.a.SHRQImm(amd64.RAX, 52)
	e.a.ANDLImm(amd64.RAX, 0x7FF)
	e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, -500))
	e.a.CMPQImm(amd64.RCX, 1000)
	e.a.JCC(amd64.A, lSeq)

	// Check xb: low 36 bits == 0, eb in [500, 1500], |ea - eb| <= 1.
	e.a.MOVQFromX(amd64.RCX, amd64.XMM13)
	e.a.TESTQ(amd64.RCX, amd64.RDX)
	e.a.JCC(amd64.NE, lSeq)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lSeq)
	e.a.MOVQ(amd64.RDX, amd64.RAX)
	e.a.SUBQ(amd64.RDX, amd64.RCX)
	e.a.ADDQImm(amd64.RDX, 1)
	e.a.CMPQImm(amd64.RDX, 2)
	e.a.JCC(amd64.A, lSeq)
	// RAX = min(ea, eb).
	e.a.CMPQ(amd64.RCX, amd64.RAX)
	e.a.CMOVQ(amd64.L, amd64.RAX, amd64.RCX)

	// Check s: +0.0 OR (low 20 bits == 0, es in [500, 1500], -2 <= es - minE <= 34).
	e.a.MOVQFromX(amd64.RCX, amd64.XMM14)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, lDyadicSOK)
	e.a.TESTQImm(amd64.RCX, 0xFFFFF)
	e.a.JCC(amd64.NE, lSeq)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lSeq)
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.ADDQImm(amd64.RCX, 2)
	e.a.CMPQImm(amd64.RCX, 36)
	e.a.JCC(amd64.A, lSeq)

	e.a.Bind(lDyadicSOK)
	e.a.MOVSDStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.XMM12) // save xa for odd tail
	e.a.ADDSD(amd64.XMM13, amd64.XMM12)                                 // pairSum = xb + xa (exact)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if remR != amd64.RDX {
		e.a.MOVQ(amd64.RDX, remR)
	}
	e.a.SHRQImm(amd64.RDX, 1) // pairs = rem >> 1
	e.a.CVTSI2SDQ(amd64.XMM12, amd64.RDX)
	e.a.MULSD(amd64.XMM12, amd64.XMM13) // pairs * pairSum (exact)
	e.a.ADDSD(amd64.XMM14, amd64.XMM12) // s += pairs * pairSum (exact)
	e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.JMP(lOdd)

	e.a.Bind(lSeq)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if remR != amd64.RDX {
		e.a.MOVQ(amd64.RDX, remR)
	}
	e.a.SHRQImm(amd64.RDX, 1)
	e.a.Bind(lSeqTop)
	e.a.ADDSD(amd64.XMM14, amd64.XMM12)
	e.a.ADDSD(amd64.XMM14, amd64.XMM13)
	e.a.SUBQImm(amd64.RDX, 1)
	e.a.JCC(amd64.NE, lSeqTop)

	e.a.Bind(lOdd)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.TESTQImm(remR, 1)
	e.a.JCC(amd64.E, lDone)
	e.a.ADDSD(amd64.XMM14, amd64.XMM12) // odd tail: s += xa
	tA := e.loadG(e.alloc.VarLoc[p.SwapTblA], amd64.RAX)
	if tA != amd64.RAX {
		e.a.MOVQ(amd64.RAX, tA)
	}
	tB := e.loadG(e.alloc.VarLoc[p.SwapTblB], amd64.RCX)
	if tB != amd64.RCX {
		e.a.MOVQ(amd64.RCX, tB)
	}
	e.storeG(e.alloc.VarLoc[p.SwapTblA], amd64.RCX)
	e.storeG(e.alloc.VarLoc[p.SwapTblB], amd64.RAX)

	e.a.Bind(lDone)
	e.storeF(e.alloc.VarLoc[p.R4AccVar], amd64.XMM14)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, remR)
	} else {
		e.a.SUBQ(idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if p.Trace {
		e.emitAlgBumpStat(6)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lDyadicOK)
	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *x64OptEmit) emitMetaNewIndexIncStep(tblVal, valVal ir.ValID, valIsFloat bool, shapeRef, ownShapeRef uint32, icSlot, slot int32, protoIdx uint32, delta int64, isChunkFast bool, lChunkDone, fail amd64.Label) {
	_ = shapeRef
	lMetaPath := e.a.NewLabel()
	lStepDone := e.a.NewLabel()
	lOwnStore := e.a.NewLabel()
	lTryMeta := e.a.NewLabel()
	tblR := e.loadG(e.alloc.ValLoc[tblVal], amd64.RAX)
	e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
	e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	e.a.JCC(amd64.NE, fail)
	if ownShapeRef != 0 && slot >= 0 && valVal != ir.NoVal {
		e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
		e.a.JCC(amd64.NE, lTryMeta)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
		e.a.MOVImm64(amd64.RDX, uint64(ownShapeRef))
		e.a.CMPL(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.NE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblSlotsLen))
		e.a.CMPQImm(amd64.RCX, slot)
		e.a.JCC(amd64.BE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
		lOExt := e.a.NewLabel()
		lOBase := e.a.NewLabel()
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lOExt)
		e.a.LEAQ(amd64.RCX, amd64.BaseDisp(tblR, jitTblInlineSlots))
		e.a.JMP(lOBase)
		e.a.Bind(lOExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
		e.a.Bind(lOBase)
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, slot*16+jitValTag), int32(tagNil))
		e.a.JCC(amd64.E, fail)
		e.a.JMP(lOwnStore)
	}

	e.a.Bind(lTryMeta)
	e.a.CMPLMemImm(amd64.BaseDisp(tblR, jitTblMetaRef), 0)
	e.a.JCC(amd64.E, fail)
	if slot >= 0 {
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblSlotsLen))
		e.a.CMPQImm(amd64.RCX, slot)
		e.a.JCC(amd64.BE, fail)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lExt)
		e.a.LEAQ(amd64.RCX, amd64.BaseDisp(tblR, jitTblInlineSlots))
		e.a.JMP(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
		e.a.Bind(lBase)
		off := slot * 16
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, off+jitValTag), int32(tagNil))
		e.a.JCC(amd64.E, lMetaPath)
		if valVal == ir.NoVal {
			e.a.JMP(fail)
		} else {
			e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblShapeRef))
			lMetaShapeOK := e.a.NewLabel()
			e.a.MOVImm64(amd64.RAX, uint64(shapeRef))
			e.a.CMPL(amd64.RDX, amd64.RAX)
			e.a.JCC(amd64.E, lMetaShapeOK)
			e.a.JMP(fail)
			e.a.Bind(lMetaShapeOK)
			e.a.Bind(lOwnStore)
			if valIsFloat {
				valF := e.loadF(e.alloc.ValLoc[valVal], amd64.XMM12)
				e.a.MOVSDStore(amd64.BaseDisp(amd64.RCX, off+jitValBits), valF)
				e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off+jitValTag), int32(tagFloat))
			} else {
				valR := e.loadG(e.alloc.ValLoc[valVal], amd64.RDX)
				e.a.MOVQStore(amd64.BaseDisp(amd64.RCX, off+jitValBits), valR)
				e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off+jitValTag), int32(tagInt))
			}
			e.a.JMP(lStepDone)
		}
	}

	e.a.Bind(lMetaPath)
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitBPIC))
	e.a.ADDQImm(amd64.RCX, icSlot*jitICSize)
	e.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitICKind), uint8(icMetaNewIndex))
	e.a.JCC(amd64.NE, fail)
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(tblR, jitTblShapeRef))
	e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitICShapeRef))
	e.a.CMPL(amd64.RDX, amd64.RAX)
	if isChunkFast {
		lShapeRefresh := e.a.NewLabel()
		lShapeOK := e.a.NewLabel()
		e.a.JCC(amd64.E, lShapeOK)
		e.a.Bind(lShapeRefresh)
		cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
		if cntR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, cntR)
		}
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
		e.a.SUBQImm(amd64.RAX, 1)
		e.c.storeRegTagImm(int(e.reg.ForBase), amd64.RAX, int32(tagInt))
		e.emitStoreForStepAndIdx(int(e.reg.ForBase))
		e.a.JMP(e.c.pcLabels[e.reg.BodyPC])
		e.a.Bind(lShapeOK)
	} else {
		e.a.JCC(amd64.NE, fail)
	}
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICSlot))
	e.a.CMPLImm(amd64.RDX, slot)
	e.a.JCC(amd64.NE, fail)
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitICEpoch))
	e.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
	e.a.JCC(amd64.NE, fail)
	e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitICVal+jitValTag), int32(tagClosure))
	e.a.JCC(amd64.NE, fail)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitICVal+jitValBits))
	e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitClProtoIdx))
	e.a.MOVImm64(amd64.RDX, uint64(protoIdx))
	e.a.CMPL(amd64.RAX, amd64.RDX)
	e.a.JCC(amd64.NE, fail)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitClUpvalsRef))
	e.a.TESTL(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, fail)
	e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, 0))
	e.a.TESTL(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, fail)
	e.c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RDX)
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
	lUvOpen := e.a.NewLabel()
	lUvReady := e.a.NewLabel()
	e.a.TESTL(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.NE, lUvOpen)
	e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitUvClosed))
	e.a.JMP(lUvReady)
	e.a.Bind(lUvOpen)
	e.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	e.a.CMPL(amd64.RDX, amd64.RAX)
	e.a.JCC(amd64.NE, fail)
	e.a.MOVSLQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
	e.a.SHLQImm(amd64.RDX, 4)
	e.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStack))
	e.a.MOVQ(amd64.RCX, amd64.RDX)
	e.a.Bind(lUvReady)
	e.a.CMPQMemImm(amd64.BaseDisp(amd64.RCX, jitValTag), int32(tagInt))
	e.a.JCC(amd64.NE, fail)
	if isChunkFast {
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
		if remR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, remR)
		}
		if delta != 1 {
			e.a.MOVImm64(amd64.RDX, uint64(delta))
			e.a.IMULQ(amd64.RAX, amd64.RDX)
		}
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitValBits))
		e.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitValBits), amd64.RAX)
	} else {
		e.a.MOVImm64(amd64.RAX, uint64(delta))
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitValBits))
		e.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitValBits), amd64.RAX)
	}

	e.a.Bind(lStepDone)
	if isChunkFast {
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
		if e.reg.ConstStep == 1 {
			e.a.ADDQ(idxR, remR)
		} else {
			e.a.SUBQ(idxR, remR)
		}
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
		e.a.JMP(lChunkDone)
	}
}

func (e *x64OptEmit) emitMetaNewIndexIncFast(mni *ir.MetaNewIndexPlan, lChunkDone amd64.Label) {
	lSkip := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 2)
	e.a.JCC(amd64.B, lSkip)
	e.emitMetaNewIndexIncStep(mni.TblVal, mni.Val, mni.ValIsFloat, mni.ShapeRef, mni.OwnShapeRef, mni.ICSlot, mni.Slot, mni.ProtoIdx, mni.Delta, true, lChunkDone, e.deopt)
	e.a.Bind(lSkip)
}

func (e *x64OptEmit) emitIdempSlotStore(is *ir.IdempSlotStorePlan, lChunkDone amd64.Label) {
	lSkip := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 2)
	e.a.JCC(amd64.B, lSkip)

	tblR := e.loadG(e.alloc.ValLoc[is.TblVal], amd64.RAX)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
	e.a.MOVImm64(amd64.RDX, uint64(is.ShapeRef))
	e.a.CMPQ(amd64.RCX, amd64.RDX)
	e.a.JCC(amd64.NE, e.deopt)
	e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
	e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	e.a.JCC(amd64.NE, e.deopt)
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblStorageRef))
	lExt := e.a.NewLabel()
	lBase := e.a.NewLabel()
	e.a.TESTL(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.NE, lExt)
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tblR, jitTblInlineSlots))
	e.a.JMP(lBase)
	e.a.Bind(lExt)
	e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
	e.a.Bind(lBase)

	off := is.SlotIdx * 16
	// Require non-nil own slot so __newindex can never be skipped.
	e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagNil))
	e.a.JCC(amd64.E, e.deopt)

	if is.ValIsFloat {
		valF := e.loadF(e.alloc.ValLoc[is.Val], amd64.XMM12)
		e.a.MOVSDStore(amd64.BaseDisp(amd64.RAX, off+jitValBits), valF)
		e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagFloat))
	} else {
		valR := e.loadG(e.alloc.ValLoc[is.Val], amd64.RCX)
		e.a.MOVQStore(amd64.BaseDisp(amd64.RAX, off+jitValBits), valR)
		e.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagInt))
	}

	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, remR)
	} else {
		e.a.SUBQ(idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.JMP(lChunkDone)
	e.a.Bind(lSkip)
}

func (e *x64OptEmit) emitPureAddFInvFast(accVar int, invVal ir.ValID, trace bool, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	lExact := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 4)
	e.a.JCC(amd64.B, lFallback)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lFallback)

	xF := e.loadF(e.alloc.ValLoc[invVal], amd64.XMM12)
	e.a.MOVQFromX(amd64.RAX, xF)
	e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
	e.a.TESTQ(amd64.RAX, amd64.RDX)
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RAX, 52)
	e.a.ANDLImm(amd64.RAX, 0x7FF)
	e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, -500))
	e.a.CMPQImm(amd64.RCX, 1000)
	e.a.JCC(amd64.A, lFallback)

	sF := e.loadF(e.alloc.VarLoc[accVar], amd64.XMM13)
	e.a.MOVQFromX(amd64.RCX, sF)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, lExact)
	e.a.TESTQImm(amd64.RCX, 0xFFFFF)
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lFallback)
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.ADDQImm(amd64.RCX, 2)
	e.a.CMPQImm(amd64.RCX, 36)
	e.a.JCC(amd64.A, lFallback)

	e.a.Bind(lExact)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CVTSI2SDQ(amd64.XMM14, remR)
	e.a.MULSD(amd64.XMM14, xF)
	e.a.ADDSD(sF, amd64.XMM14)
	e.storeF(e.alloc.VarLoc[accVar], sF)

	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, remR)
	} else {
		e.a.SUBQ(idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	if trace {
		e.emitAlgBumpStat(6)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if trace {
		e.emitAlgBumpStat(7)
	}
}

func x64VecRegDeadAfter(rest []ir.VecInst, vr int) bool {
	for _, vi := range rest {
		switch vi.Op {
		case ir.VLoadF64, ir.VLoadI64:
			if vi.Dst == vr {
				return true
			}
		case ir.VStoreF64, ir.VStoreI64:
			if vi.Src2 == vr {
				return false
			}
		case ir.VAccumF64, ir.VAccumI64:
			if vi.Src1 == vr {
				return false
			}
		default:
			if vi.Src1 == vr || vi.Src2 == vr {
				return false
			}
			if vi.Dst == vr {
				return true
			}
		}
	}
	return true
}

func canUnrollVec2x(plan *ir.VecPlan) bool {
	if plan == nil || plan.UsesInd || len(plan.Body) == 0 || len(plan.Body) > 8 {
		return false
	}
	for _, vi := range plan.Body {
		switch vi.Op {
		case ir.VLoadF64, ir.VLoadI64, ir.VStoreF64, ir.VStoreI64,
			ir.VAddF64, ir.VSubF64, ir.VMulF64, ir.VDivF64,
			ir.VAddI64, ir.VSubI64, ir.VAndI64, ir.VOrI64, ir.VXorI64:
		default:
			return false
		}
	}
	return true
}

// emitPeriodicAddFArrFast folds exact IEEE-754 dyadic periodic array summation
// `acc = acc + a[((idx + c) << shift) & mask + 1]` in O(Period) per chunk when
// all non-zero elements share one exponent e0 in [500, 1500], low 36 mantissa bits == 0,
// non-zero acc has low 20 mantissa bits == 0, es in [500, 1500], and -2 <= es - e0 <= 34.
// Falls through cleanly on any non-exact input or < Period remainder.
func (e *x64OptEmit) emitPeriodicAddFArrFast(pa ir.PeriodicAddFArr, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	lScanTop := e.a.NewLabel()
	lChkE0 := e.a.NewLabel()
	lElemZero := e.a.NewLabel()
	lExact := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, int32(2*pa.Period))
	e.a.JCC(amd64.B, lFallback)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lFallback)

	baseR := x64OptGPRs[e.alloc.ValLoc[pa.ArrVal].Phys]
	lScalarScan := e.a.NewLabel()
	lAccCheck := e.a.NewLabel()

	if !pa.IsTableField && (pa.Stride == 1 || pa.Stride == 2) && pa.Period >= 4 && pa.Period%2 == 0 {
		// 2-wide SSE2 branchless fast scan for homogeneous exact-dyadic periods:
		// verifies every element has low36 == 0 and exponent == e0 in [500, 1500].
		// Any 0, -0.0, NaN, Inf, subnormal, non-dyadic, or mixed exponent falls through
		// cleanly to lScalarScan (exact original semantics).
		lVecLoop := e.a.NewLabel()
		lVecFail := e.a.NewLabel()
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(baseR, 0))
		e.a.TESTQ(amd64.RAX, amd64.RAX)
		e.a.JCC(amd64.E, lScalarScan)
		e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
		e.a.TESTQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.NE, lFallback)
		e.a.SHRQImm(amd64.RAX, 52)
		e.a.ANDLImm(amd64.RAX, 0x7FF)
		e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RAX, -500))
		e.a.CMPQImm(amd64.RDX, 1000)
		e.a.JCC(amd64.A, lFallback)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)

		saveBytes := int32(32)
		if pa.Stride == 2 {
			saveBytes = 48
		}
		e.a.SUBQImm(amd64.RSP, saveBytes)
		e.a.MOVDQUStore(amd64.BaseDisp(amd64.RSP, 0), amd64.XMM0)
		e.a.MOVDQUStore(amd64.BaseDisp(amd64.RSP, 16), amd64.XMM1)
		if pa.Stride == 2 {
			e.a.MOVDQUStore(amd64.BaseDisp(amd64.RSP, 32), amd64.XMM2)
		}

		// XMM0 = {expAndLowMask, expAndLowMask}, XMM1 = {e0<<52, e0<<52}
		// XMM13 = bad bits, XMM14 = 2-lane float64 sum.
		e.a.MOVImm64(amd64.RDX, uint64(0x7FF0000FFFFFFFFF))
		e.a.MOVQToX(amd64.XMM0, amd64.RDX)
		e.a.PUNPCKLQDQ(amd64.XMM0, amd64.XMM0)
		e.a.SHLQImm(amd64.RAX, 52)
		e.a.MOVQToX(amd64.XMM1, amd64.RAX)
		e.a.PUNPCKLQDQ(amd64.XMM1, amd64.XMM1)
		e.a.PXOR(amd64.XMM13, amd64.XMM13)
		e.a.XORPD(amd64.XMM14, amd64.XMM14)
		e.a.XORL(amd64.RCX, amd64.RCX)

		e.a.Bind(lVecLoop)
		if pa.Stride == 1 {
			e.a.MOVUPDLoad(amd64.XMM12, amd64.Indexed(baseR, amd64.RCX, 1, 0))
		} else {
			// Load exact two 8-byte scalars (zero over-read past element (Period-1)*2).
			e.a.MOVSDLoad(amd64.XMM12, amd64.Indexed(baseR, amd64.RCX, 1, 0))
			e.a.MOVSDLoad(amd64.XMM2, amd64.Indexed(baseR, amd64.RCX, 1, 16))
			e.a.UNPCKLPD(amd64.XMM12, amd64.XMM2)
		}
		e.a.ADDPD(amd64.XMM14, amd64.XMM12)
		e.a.PAND(amd64.XMM12, amd64.XMM0)
		e.a.PXOR(amd64.XMM12, amd64.XMM1)
		e.a.POR(amd64.XMM13, amd64.XMM12)
		if pa.Stride == 1 {
			e.a.ADDQImm(amd64.RCX, 16)
			e.a.CMPQImm(amd64.RCX, int32(pa.Period*8))
		} else {
			e.a.ADDQImm(amd64.RCX, 32)
			e.a.CMPQImm(amd64.RCX, int32(pa.Period*16))
		}
		e.a.JCC(amd64.B, lVecLoop)

		e.a.MOVQFromX(amd64.RAX, amd64.XMM13)
		e.a.PUNPCKHQDQ(amd64.XMM13, amd64.XMM13)
		e.a.MOVQFromX(amd64.RDX, amd64.XMM13)
		e.a.ORQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.NE, lVecFail)

		e.a.MOVAPD(amd64.XMM12, amd64.XMM14)
		e.a.UNPCKHPD(amd64.XMM12, amd64.XMM12)
		e.a.ADDSD(amd64.XMM14, amd64.XMM12)
		e.a.MOVDQULoad(amd64.XMM0, amd64.BaseDisp(amd64.RSP, 0))
		e.a.MOVDQULoad(amd64.XMM1, amd64.BaseDisp(amd64.RSP, 16))
		if pa.Stride == 2 {
			e.a.MOVDQULoad(amd64.XMM2, amd64.BaseDisp(amd64.RSP, 32))
		}
		e.a.ADDQImm(amd64.RSP, saveBytes)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
		e.a.JMP(lAccCheck)

		e.a.Bind(lVecFail)
		e.a.MOVDQULoad(amd64.XMM0, amd64.BaseDisp(amd64.RSP, 0))
		e.a.MOVDQULoad(amd64.XMM1, amd64.BaseDisp(amd64.RSP, 16))
		if pa.Stride == 2 {
			e.a.MOVDQULoad(amd64.XMM2, amd64.BaseDisp(amd64.RSP, 32))
		}
		e.a.ADDQImm(amd64.RSP, saveBytes)
	}

	e.a.Bind(lScalarScan)
	e.a.XORPD(amd64.XMM14, amd64.XMM14)
	e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), -1)
	e.a.XORL(amd64.RCX, amd64.RCX)

	e.a.Bind(lScanTop)
	if pa.IsTableField {
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RCX)
		e.a.LEAQ(amd64.RAX, amd64.Indexed(baseR, amd64.RCX, 1, 0))
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, jitValTag), int32(tagTable))
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitValBits))
		e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblShapeRef))
		e.a.MOVImm64(amd64.RDX, uint64(pa.ShapeRef))
		e.a.CMPQ(amd64.RCX, amd64.RDX)
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
		e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
		e.a.JCC(amd64.NE, lFallback)
		lExt := e.a.NewLabel()
		lSlots := e.a.NewLabel()
		e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblStorageRef))
		e.a.TESTL(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.NE, lExt)
		e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlots))
		e.a.JMP(lSlots)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
		e.a.Bind(lSlots)
		off := pa.FieldSlot * 16
		e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagFloat))
		e.a.JCC(amd64.NE, lFallback)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, off+jitValBits))
	} else {
		e.a.MOVQLoad(amd64.RAX, amd64.Indexed(baseR, amd64.RCX, 1, 0))
	}
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lElemZero)
	e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
	e.a.TESTQ(amd64.RAX, amd64.RDX)
	e.a.JCC(amd64.NE, lFallback)
	e.a.MOVQToX(amd64.XMM12, amd64.RAX)
	e.a.ADDSD(amd64.XMM14, amd64.XMM12)
	e.a.SHRQImm(amd64.RAX, 52)
	e.a.ANDLImm(amd64.RAX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RAX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lFallback)
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.CMPQImm(amd64.RDX, -1)
	e.a.JCC(amd64.NE, lChkE0)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
	e.a.JMP(lElemZero)
	e.a.Bind(lChkE0)
	if pa.IsTableField {
		e.a.SUBQ(amd64.RAX, amd64.RDX)
		e.a.ADDQImm(amd64.RAX, 4)
		e.a.CMPQImm(amd64.RAX, 8)
		e.a.JCC(amd64.A, lFallback)
	} else {
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.NE, lFallback)
	}
	e.a.Bind(lElemZero)
	if pa.IsTableField {
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.ADDQImm(amd64.RCX, int32(pa.Stride*16))
		e.a.CMPQImm(amd64.RCX, int32(pa.Period*pa.Stride*16))
	} else {
		e.a.ADDQImm(amd64.RCX, int32(pa.Stride*8))
		e.a.CMPQImm(amd64.RCX, int32(pa.Period*pa.Stride*8))
	}
	e.a.JCC(amd64.B, lScanTop)

	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.CMPQImm(amd64.RAX, -1)
	e.a.JCC(amd64.E, lFallback)

	e.a.Bind(lAccCheck)

	sF := e.loadF(e.alloc.VarLoc[pa.AccVar], amd64.XMM13)
	e.a.MOVQFromX(amd64.RCX, sF)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, lExact)
	if pa.IsTableField {
		e.a.TESTQImm(amd64.RCX, 0xFFFFFF)
	} else {
		e.a.TESTQImm(amd64.RCX, 0xFFFFF)
	}
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lFallback)
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.ADDQImm(amd64.RCX, 2)
	if pa.IsTableField {
		e.a.CMPQImm(amd64.RCX, 30)
	} else {
		e.a.CMPQImm(amd64.RCX, 36)
	}
	e.a.JCC(amd64.A, lFallback)

	e.a.Bind(lExact)
	if pa.Trace {
		e.emitAlgBumpStat(6)
	}
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.MOVQ(amd64.RAX, remR)
	e.a.SHRQImm(amd64.RAX, pa.PeriodShift)
	e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
	e.a.MULSD(amd64.XMM12, amd64.XMM14)
	e.a.ADDSD(sF, amd64.XMM12)
	e.storeF(e.alloc.VarLoc[pa.AccVar], sF)

	e.a.SHLQImm(amd64.RAX, pa.PeriodShift)
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RCX)
	e.a.ADDQ(idxR, amd64.RAX)
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.SUBQ(remR, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.TESTQ(remR, remR)
	e.a.JCC(amd64.E, lChunkDone)

	if pa.Trace {
		lAfterFast := e.a.NewLabel()
		e.a.JMP(lAfterFast)
		e.a.Bind(lFallback)
		e.emitAlgBumpStat(7)
		e.a.Bind(lAfterFast)
	} else {
		e.a.Bind(lFallback)
	}
}

func canUnroll(reg *ir.LoopRegion) int {
	if reg.Kind != ir.LoopForInt || reg.Vec != nil || len(reg.Blocks) != 1 {
		return 0
	}
	if reg.Blocks[0].Term.Kind != ir.TermBackedge || !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) {
		return 0
	}
	live := 0
	for i := range reg.Blocks[0].Insts {
		in := &reg.Blocks[0].Insts[i]
		if in.Dead {
			continue
		}
		live++
		if live > 18 {
			return 0
		}
		switch in.Op {
		case ir.OpIDivI, ir.OpModI, ir.OpLenTable, ir.OpLoadArrTable, ir.OpLoadArrClosure, ir.OpLoadUniformClosureUV, ir.OpGuardCalleeClosedInt, ir.OpGuardShape, ir.OpGuardShapeDyn, ir.OpLoadSlotTable, ir.OpGuardValArr, ir.OpGuardSlotTag, ir.OpGuardSlotCalleePro, ir.OpGuardMetaIndexLeaf, ir.OpLoadProtoField, ir.OpGuardMetaNewIndexInc, ir.OpNewTableSmall, ir.OpStoreArrTable:
			return 0
		case ir.OpLoadSlotFloat, ir.OpLoadSlotNumFloat, ir.OpLoadSlotInt, ir.OpLoadArrInt, ir.OpLoadArrFloat, ir.OpLoadArrGenericFloat, ir.OpLoadArrBool, ir.OpStoreArrInt, ir.OpStoreArrFlt, ir.OpStoreArrGenericFlt, ir.OpStoreArrBool:
			if !in.BCE {
				return 0
			}
		}
	}
	if live == 0 {
		return 0
	}
	if live <= 10 {
		return 4
	}
	return 2
}

func (e *x64OptEmit) emitInnerRowVec(rv *ir.InnerRowVecPlan, lDone amd64.Label) {
	// Compute dstPtr -> RAX, srcPtr -> RCX, count = hi - lo + 1 -> RDX.
	// Only RAX/RCX/RDX and XMM12..XMM14 are modified; all x64OptGPRs/x64OptFPs remain intact.
	loR := e.loadG(e.alloc.VarLoc[rv.IdxVar], amd64.RAX)
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(loR, -1))
	e.a.SHLQImm(amd64.RAX, 3) // byte offset = (lo - 1) * 8
	srcBase := e.loadG(e.alloc.VarLoc[rv.SrcArrVar], amd64.RCX)
	if srcBase != amd64.RCX {
		e.a.MOVQ(amd64.RCX, srcBase)
	}
	e.a.ADDQ(amd64.RCX, amd64.RAX) // RCX = srcPtr
	dstBase := e.loadG(e.alloc.VarLoc[rv.DstArrVar], amd64.RDX)
	e.a.ADDQ(amd64.RAX, dstBase) // RAX = dstPtr
	hiR := e.loadG(e.alloc.VarLoc[rv.HiVar], amd64.RDX)
	if hiR != amd64.RDX {
		e.a.MOVQ(amd64.RDX, hiR)
	}
	loR2 := e.loadG(e.alloc.VarLoc[rv.IdxVar], amd64.RDX)
	if loR2 == amd64.RDX {
		// Spill edge case: reload hi into jitCtxOptVecTmp before loading lo into RDX.
		hiTmp := e.loadG(e.alloc.VarLoc[rv.HiVar], amd64.RDX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), hiTmp)
		loTmp := e.loadG(e.alloc.VarLoc[rv.IdxVar], amd64.RDX)
		e.a.NEGQ(loTmp)
		e.a.ADDQMem(loTmp, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
		e.a.ADDQImm(loTmp, 1)
		if loTmp != amd64.RDX {
			e.a.MOVQ(amd64.RDX, loTmp)
		}
	} else {
		e.a.SUBQ(amd64.RDX, loR2)
		e.a.ADDQImm(amd64.RDX, 1)
	}
	// At this point: RAX = dstPtr, RCX = srcPtr, RDX = count (guaranteed >= 1 by b0 check).
	isDaxpy := rv.Kind == ir.InnerRowVecDaxpy
	if isDaxpy {
		sf := e.loadF(e.alloc.VarLoc[rv.ScaleVar], amd64.XMM12)
		if sf != amd64.XMM12 {
			e.a.MOVAPD(amd64.XMM12, sf)
		}
		e.a.UNPCKLPD(amd64.XMM12, amd64.XMM12)
	}

	lLoop4 := e.a.NewLabel()
	lTail2 := e.a.NewLabel()
	lTail1 := e.a.NewLabel()

	e.a.CMPQImm(amd64.RDX, 4)
	e.a.JCC(amd64.B, lTail2)
	e.a.Bind(lLoop4)
	for _, disp := range [2]int32{0, 16} {
		if isDaxpy {
			e.a.MOVUPDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RAX, disp))
			e.a.MOVUPDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, disp))
			e.a.MULPD(amd64.XMM14, amd64.XMM12)
			if rv.Sub {
				e.a.SUBPD(amd64.XMM13, amd64.XMM14)
			} else {
				e.a.ADDPD(amd64.XMM13, amd64.XMM14)
			}
			e.a.MOVUPDStore(amd64.BaseDisp(amd64.RAX, disp), amd64.XMM13)
		} else {
			e.a.MOVUPDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RCX, disp))
			e.a.MOVUPDStore(amd64.BaseDisp(amd64.RAX, disp), amd64.XMM13)
		}
	}
	e.a.ADDQImm(amd64.RAX, 32)
	e.a.ADDQImm(amd64.RCX, 32)
	e.a.SUBQImm(amd64.RDX, 4)
	e.a.CMPQImm(amd64.RDX, 4)
	e.a.JCC(amd64.AE, lLoop4)

	e.a.Bind(lTail2)
	e.a.CMPQImm(amd64.RDX, 2)
	e.a.JCC(amd64.B, lTail1)
	if isDaxpy {
		e.a.MOVUPDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RAX, 0))
		e.a.MOVUPDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, 0))
		e.a.MULPD(amd64.XMM14, amd64.XMM12)
		if rv.Sub {
			e.a.SUBPD(amd64.XMM13, amd64.XMM14)
		} else {
			e.a.ADDPD(amd64.XMM13, amd64.XMM14)
		}
		e.a.MOVUPDStore(amd64.BaseDisp(amd64.RAX, 0), amd64.XMM13)
	} else {
		e.a.MOVUPDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RCX, 0))
		e.a.MOVUPDStore(amd64.BaseDisp(amd64.RAX, 0), amd64.XMM13)
	}
	e.a.ADDQImm(amd64.RAX, 16)
	e.a.ADDQImm(amd64.RCX, 16)
	e.a.SUBQImm(amd64.RDX, 2)

	e.a.Bind(lTail1)
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lDone)
	if isDaxpy {
		e.a.MOVSDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RAX, 0))
		e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, 0))
		e.a.MULSD(amd64.XMM14, amd64.XMM12)
		if rv.Sub {
			e.a.SUBSD(amd64.XMM13, amd64.XMM14)
		} else {
			e.a.ADDSD(amd64.XMM13, amd64.XMM14)
		}
		e.a.MOVSDStore(amd64.BaseDisp(amd64.RAX, 0), amd64.XMM13)
	} else {
		e.a.MOVSDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RCX, 0))
		e.a.MOVSDStore(amd64.BaseDisp(amd64.RAX, 0), amd64.XMM13)
	}
	e.a.JMP(lDone)
}

func (e *x64OptEmit) emitInnerGatherDot(gd *ir.InnerGatherDotPlan, lDone amd64.Label) {
	// Compute RAX = colPtr, RCX = valPtr, RDX = count while all allocated regs are live
	// (no optSpill save/reload needed for lo, hi, colB, valB).
	loLoc := e.alloc.VarLoc[gd.IdxVar]
	hiLoc := e.alloc.VarLoc[gd.HiVar]
	colLoc := e.alloc.ValLoc[gd.ColArrVal]
	valLoc := e.alloc.ValLoc[gd.ValArrVal]
	vxLoc := e.alloc.ValLoc[gd.VxArrVal]
	vxLenLoc := e.alloc.LenLoc[gd.VxArrVal]

	loR := e.loadG(loLoc, amd64.RAX)
	hiR := e.loadG(hiLoc, amd64.RDX)
	if hiR != amd64.RDX {
		e.a.MOVQ(amd64.RDX, hiR)
	}
	e.a.SUBQ(amd64.RDX, loR)
	e.a.ADDQImm(amd64.RDX, 1) // RDX = count >= 1

	// RAX = (lo - 1) * 8; reload lo only if it was spilled into RAX.
	if loLoc.Phys < 0 {
		loR = e.loadG(loLoc, amd64.RAX)
	} else if loR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, loR)
	}
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RAX, -1))
	e.a.SHLQImm(amd64.RAX, 3)

	// RCX = valB + (lo - 1)*8; RAX = colB + (lo - 1)*8.
	valB := e.loadG(valLoc, amd64.RCX)
	if valB != amd64.RCX {
		e.a.MOVQ(amd64.RCX, valB)
	}
	e.a.ADDQ(amd64.RCX, amd64.RAX)
	// Load colB into a scratch reg via RDX? Keep count in optSpill[31] only if colB is spilled.
	if colLoc.Phys >= 0 {
		e.a.ADDQ(amd64.RAX, x64OptGPRs[colLoc.Phys])
	} else {
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
		colB := e.loadG(colLoc, amd64.RDX)
		e.a.ADDQ(amd64.RAX, colB)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
	}

	// Keep vxBase/vxLen in their allocated GPRs when resident; otherwise allocate from free x64OptGPRs.
	var saved [4]amd64.Reg
	nSaved := 0
	used := [6]bool{}
	var vxReg, vxLenReg amd64.Reg
	pickFree := func() amd64.Reg {
		for idx, r := range x64OptGPRs {
			if !used[idx] {
				used[idx] = true
				saved[nSaved] = r
				nSaved++
				return r
			}
		}
		panic("jit/amd64: emitInnerGatherDot out of GPRs")
	}
	if vxLoc.Phys >= 0 {
		used[vxLoc.Phys] = true
		vxReg = x64OptGPRs[vxLoc.Phys]
	}
	if vxLenLoc.Phys >= 0 {
		used[vxLenLoc.Phys] = true
		vxLenReg = x64OptGPRs[vxLenLoc.Phys]
	}
	if vxLoc.Phys < 0 {
		vxReg = pickFree()
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+nSaved-1)*8)), vxReg)
		e.a.MOVQLoad(vxReg, e.spillMem(vxLoc.Spill))
	}
	if vxLenLoc.Phys < 0 {
		vxLenReg = pickFree()
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+nSaved-1)*8)), vxLenReg)
		e.a.MOVQLoad(vxLenReg, e.spillMem(vxLenLoc.Spill))
	}
	k0 := pickFree()
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+nSaved-1)*8)), k0)
	k1 := pickFree()
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+nSaved-1)*8)), k1)

	sumF := x64OptFPs[e.alloc.VarLoc[gd.SumVar].Phys]
	lLoop2 := e.a.NewLabel()
	lTail := e.a.NewLabel()
	lRestoreExit := e.a.NewLabel()
	lDotDeopt := e.a.NewLabel()

	// 4x unrolled gather-dot loop (reusing k0/k1) preserving exact left-to-right IEEE-754 order.
	lLoop4 := e.a.NewLabel()
	e.a.CMPQImm(amd64.RDX, 4)
	e.a.JCC(amd64.B, lLoop2)
	e.a.Bind(lLoop4)
	for _, baseDisp := range [2]int32{0, 16} {
		e.a.MOVQLoad(k0, amd64.BaseDisp(amd64.RAX, baseDisp))
		e.a.MOVQLoad(k1, amd64.BaseDisp(amd64.RAX, baseDisp+8))
		e.a.SUBQImm(k0, 1)
		e.a.SUBQImm(k1, 1)
		e.a.CMPQ(k0, vxLenReg)
		e.a.JCC(amd64.AE, lDotDeopt)
		e.a.CMPQ(k1, vxLenReg)
		e.a.JCC(amd64.AE, lDotDeopt)
		e.a.MOVSDLoad(amd64.XMM12, amd64.Indexed(vxReg, k0, 8, 0))
		e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, baseDisp))
		e.a.MULSD(amd64.XMM12, amd64.XMM14)
		e.a.MOVSDLoad(amd64.XMM13, amd64.Indexed(vxReg, k1, 8, 0))
		e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, baseDisp+8))
		e.a.MULSD(amd64.XMM13, amd64.XMM14)
		e.a.ADDSD(sumF, amd64.XMM12)
		e.a.ADDSD(sumF, amd64.XMM13)
	}
	e.a.ADDQImm(amd64.RAX, 32)
	e.a.ADDQImm(amd64.RCX, 32)
	e.a.SUBQImm(amd64.RDX, 4)
	e.a.CMPQImm(amd64.RDX, 4)
	e.a.JCC(amd64.AE, lLoop4)

	// 2x tail preserving exact left-to-right IEEE-754 addition order.
	e.a.Bind(lLoop2)
	e.a.CMPQImm(amd64.RDX, 2)
	e.a.JCC(amd64.B, lTail)
	e.a.MOVQLoad(k0, amd64.BaseDisp(amd64.RAX, 0))
	e.a.MOVQLoad(k1, amd64.BaseDisp(amd64.RAX, 8))
	e.a.SUBQImm(k0, 1)
	e.a.SUBQImm(k1, 1)
	e.a.CMPQ(k0, vxLenReg)
	e.a.JCC(amd64.AE, lDotDeopt)
	e.a.CMPQ(k1, vxLenReg)
	e.a.JCC(amd64.AE, lDotDeopt)
	e.a.MOVSDLoad(amd64.XMM12, amd64.Indexed(vxReg, k0, 8, 0))
	e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, 0))
	e.a.MULSD(amd64.XMM12, amd64.XMM14)
	e.a.MOVSDLoad(amd64.XMM13, amd64.Indexed(vxReg, k1, 8, 0))
	e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, 8))
	e.a.MULSD(amd64.XMM13, amd64.XMM14)
	e.a.ADDSD(sumF, amd64.XMM12)
	e.a.ADDSD(sumF, amd64.XMM13)
	e.a.ADDQImm(amd64.RAX, 16)
	e.a.ADDQImm(amd64.RCX, 16)
	e.a.SUBQImm(amd64.RDX, 2)

	e.a.Bind(lTail)
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lRestoreExit)
	e.a.MOVQLoad(k0, amd64.BaseDisp(amd64.RAX, 0))
	e.a.SUBQImm(k0, 1)
	e.a.CMPQ(k0, vxLenReg)
	e.a.JCC(amd64.AE, lDotDeopt)
	e.a.MOVSDLoad(amd64.XMM12, amd64.Indexed(vxReg, k0, 8, 0))
	e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RCX, 0))
	e.a.MULSD(amd64.XMM12, amd64.XMM14)
	e.a.ADDSD(sumF, amd64.XMM12)

	e.a.Bind(lRestoreExit)
	for i := 0; i < nSaved; i++ {
		e.a.MOVQLoad(saved[i], amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)))
	}
	e.a.JMP(lDone)

	e.c.deferred = append(e.c.deferred, func() {
		e.a.Bind(lDotDeopt)
		for i := 0; i < nSaved; i++ {
			e.a.MOVQLoad(saved[i], amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)))
		}
		e.a.JMP(e.deopt)
	})
}

func (e *x64OptEmit) emitInnerRowSOR(sr *ir.InnerRowSORPlan, lDone amd64.Label) {
	// Save only the GPRs/XMMs we actually clobber: RSI/RDI (for vnPtr + setup offset) and XMM2/XMM3
	// (ping-pong vPrev/vCur alongside XMM12/XMM13, with XMM14 scratch). Save XMM0/XMM1 only if om4/om1
	// cannot stay resident in XMM4..XMM11.
	om4Loc := e.alloc.ValLoc[sr.Om4Val]
	om1Loc := e.alloc.ValLoc[sr.Om1Val]
	saveOm0 := om4Loc.Phys < 0 || om4Loc.Phys < 4
	saveOm1 := om1Loc.Phys < 0 || om1Loc.Phys < 4

	var savedGPR [2]amd64.Reg
	nSavedGPR := 2
	savedGPR[0] = amd64.RSI
	savedGPR[1] = amd64.RDI
	for i := range nSavedGPR {
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)), savedGPR[i])
	}
	e.a.MOVSDStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8), amd64.XMM2)
	e.a.MOVSDStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8), amd64.XMM3)
	if saveOm0 {
		e.a.MOVSDStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.XMM0)
	}
	if saveOm1 {
		e.a.MOVSDStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8), amd64.XMM1)
	}
	loadSavedG := func(loc ir.RegLoc, dst amd64.Reg) amd64.Reg {
		if loc.Phys >= 0 && loc.Phys < 2 {
			e.a.MOVQLoad(dst, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+int(loc.Phys))*8)))
			return dst
		}
		return e.loadG(loc, dst)
	}
	loadSavedF := func(loc ir.RegLoc, dst amd64.XReg) amd64.XReg {
		if loc.Phys >= 0 && loc.Phys < 4 {
			e.a.MOVSDLoad(dst, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((24+int(loc.Phys))*8)))
			return dst
		}
		return e.loadF(loc, dst)
	}

	var om4F, om1F amd64.XReg
	if saveOm0 {
		om4F = amd64.XMM0
		src := loadSavedF(om4Loc, amd64.XMM0)
		if src != amd64.XMM0 {
			e.a.MOVAPD(amd64.XMM0, src)
		}
	} else {
		om4F = x64OptFPs[om4Loc.Phys]
	}
	if saveOm1 {
		om1F = amd64.XMM1
		src := loadSavedF(om1Loc, amd64.XMM1)
		if src != amd64.XMM1 {
			e.a.MOVAPD(amd64.XMM1, src)
		}
	} else {
		om1F = x64OptFPs[om1Loc.Phys]
	}

	// RAX = vPtr (&v[lo]), RCX = vpPtr (&vp[lo]), RSI = vnPtr (&vn[lo]), RDX = count.
	loR := loadSavedG(e.alloc.VarLoc[sr.IdxVar], amd64.RDI)
	e.a.LEAQ(amd64.RDI, amd64.BaseDisp(loR, -1))
	e.a.SHLQImm(amd64.RDI, 3) // RDI = (lo - 1) * 8

	vB := loadSavedG(e.alloc.VarLoc[sr.VArrVar], amd64.RAX)
	if vB != amd64.RAX {
		e.a.MOVQ(amd64.RAX, vB)
	}
	e.a.ADDQ(amd64.RAX, amd64.RDI)

	vpB := loadSavedG(e.alloc.VarLoc[sr.VpArrVar], amd64.RCX)
	if vpB != amd64.RCX {
		e.a.MOVQ(amd64.RCX, vpB)
	}
	e.a.ADDQ(amd64.RCX, amd64.RDI)

	vnB := loadSavedG(e.alloc.VarLoc[sr.VnArrVar], amd64.RSI)
	if vnB != amd64.RSI {
		e.a.MOVQ(amd64.RSI, vnB)
	}
	e.a.ADDQ(amd64.RSI, amd64.RDI)

	hiR := loadSavedG(e.alloc.VarLoc[sr.HiVar], amd64.RDX)
	if hiR != amd64.RDX {
		e.a.MOVQ(amd64.RDX, hiR)
	}
	loR2 := loadSavedG(e.alloc.VarLoc[sr.IdxVar], amd64.RDI)
	e.a.SUBQ(amd64.RDX, loR2)
	e.a.ADDQImm(amd64.RDX, 1) // count >= 1

	// XMM2 = vPrev = v[lo-1], XMM3 = vCur = v[lo].
	e.a.MOVSDLoad(amd64.XMM2, amd64.BaseDisp(amd64.RAX, -8))
	e.a.MOVSDLoad(amd64.XMM3, amd64.BaseDisp(amd64.RAX, 0))

	// Exact non-FMA IEEE-754 order: om4 * ((vp[x] + vn[x]) + (vPrev + vNext)) + om1 * vCur.
	// Ping-pong (XMM2,XMM3) <-> (XMM12,XMM13) so even step pairs avoid vPrev/vCur wrap copies.
	emitStepPP := func(disp int32, vPrev, vCur, vNew, vNext amd64.XReg) {
		e.a.MOVSDLoad(vNew, amd64.BaseDisp(amd64.RCX, disp))
		e.a.MOVSDLoad(amd64.XMM14, amd64.BaseDisp(amd64.RSI, disp))
		e.a.ADDSD(vNew, amd64.XMM14) // vp[x] + vn[x]
		e.a.MOVSDLoad(vNext, amd64.BaseDisp(amd64.RAX, disp+8))
		e.a.MOVAPD(amd64.XMM14, vPrev)
		e.a.ADDSD(amd64.XMM14, vNext) // vPrev + vNext
		e.a.ADDSD(vNew, amd64.XMM14)  // (vp+vn) + (vPrev+vNext)
		e.a.MULSD(vNew, om4F)         // om4 * ...
		e.a.MULSD(vCur, om1F)         // om1 * vCur
		e.a.ADDSD(vNew, vCur)         // vNew
		e.a.MOVSDStore(amd64.BaseDisp(amd64.RAX, disp), vNew)
	}

	lLoop4 := e.a.NewLabel()
	lTail2 := e.a.NewLabel()
	lTail1 := e.a.NewLabel()
	lExit := e.a.NewLabel()

	e.a.CMPQImm(amd64.RDX, 4)
	e.a.JCC(amd64.B, lTail2)
	e.a.Bind(lLoop4)
	emitStepPP(0, amd64.XMM2, amd64.XMM3, amd64.XMM12, amd64.XMM13)
	emitStepPP(8, amd64.XMM12, amd64.XMM13, amd64.XMM2, amd64.XMM3)
	emitStepPP(16, amd64.XMM2, amd64.XMM3, amd64.XMM12, amd64.XMM13)
	emitStepPP(24, amd64.XMM12, amd64.XMM13, amd64.XMM2, amd64.XMM3)
	e.a.ADDQImm(amd64.RAX, 32)
	e.a.ADDQImm(amd64.RCX, 32)
	e.a.ADDQImm(amd64.RSI, 32)
	e.a.SUBQImm(amd64.RDX, 4)
	e.a.CMPQImm(amd64.RDX, 4)
	e.a.JCC(amd64.AE, lLoop4)

	e.a.Bind(lTail2)
	e.a.CMPQImm(amd64.RDX, 2)
	e.a.JCC(amd64.B, lTail1)
	emitStepPP(0, amd64.XMM2, amd64.XMM3, amd64.XMM12, amd64.XMM13)
	emitStepPP(8, amd64.XMM12, amd64.XMM13, amd64.XMM2, amd64.XMM3)
	e.a.ADDQImm(amd64.RAX, 16)
	e.a.ADDQImm(amd64.RCX, 16)
	e.a.ADDQImm(amd64.RSI, 16)
	e.a.SUBQImm(amd64.RDX, 2)

	e.a.Bind(lTail1)
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lExit)
	emitStepPP(0, amd64.XMM2, amd64.XMM3, amd64.XMM12, amd64.XMM13)

	e.a.Bind(lExit)
	if saveOm1 {
		e.a.MOVSDLoad(amd64.XMM1, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8))
	}
	if saveOm0 {
		e.a.MOVSDLoad(amd64.XMM0, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
	}
	e.a.MOVSDLoad(amd64.XMM3, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
	e.a.MOVSDLoad(amd64.XMM2, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
	for i := range nSavedGPR {
		e.a.MOVQLoad(savedGPR[i], amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32((28+i)*8)))
	}
	e.a.JMP(lDone)
}

func (e *x64OptEmit) emitPureAddFIdxFast(accVar int, c int64, trace bool, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 4)
	e.a.JCC(amd64.B, lFallback)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lFallback)

	// Guard |idx| <= 1<<24.
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(idxR, 1<<24))
	e.a.MOVImm64(amd64.RCX, 2<<24)
	e.a.CMPQ(amd64.RAX, amd64.RCX)
	e.a.JCC(amd64.A, lFallback)

	// Guard s is exact integer with |int64(s)| <= 1<<50 and NOT -0.0.
	sF := e.loadF(e.alloc.VarLoc[accVar], amd64.XMM13)
	e.a.CVTTSD2SIQ(amd64.RAX, sF)
	e.a.MOVQ(amd64.RDX, amd64.RAX)
	e.a.MOVImm64(amd64.RCX, 1<<50)
	e.a.ADDQ(amd64.RDX, amd64.RCX)
	e.a.MOVImm64(amd64.RCX, 2<<50)
	e.a.CMPQ(amd64.RDX, amd64.RCX)
	e.a.JCC(amd64.A, lFallback)
	e.a.CVTSI2SDQ(amd64.XMM12, amd64.RAX)
	e.a.MOVQFromX(amd64.RDX, amd64.XMM12)
	e.a.MOVQFromX(amd64.RCX, sF)
	e.a.CMPQ(amd64.RDX, amd64.RCX)
	e.a.JCC(amd64.NE, lFallback)

	// Exact integer delta: si + rem * (idx + c) + step * (rem*(rem-1)/2).
	// Save si in optVecTmp so RAX/RCX/RDX are all free.
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RCX)
	if remR != amd64.RCX {
		e.a.MOVQ(amd64.RCX, remR)
	}
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -1))
	e.a.IMULQ(amd64.RDX, amd64.RCX)
	e.a.SHRQImm(amd64.RDX, 1) // RDX = tri

	idxR = e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if c != 0 {
		e.a.LEAQ(amd64.RAX, amd64.BaseDisp(idxR, int32(c)))
	} else if idxR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, idxR)
	}
	e.a.IMULQ(amd64.RAX, amd64.RCX) // RAX = rem * (idx + c)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(amd64.RAX, amd64.RDX)
	} else {
		e.a.SUBQ(amd64.RAX, amd64.RDX)
	}
	e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.CVTSI2SDQ(sF, amd64.RAX)
	e.storeF(e.alloc.VarLoc[accVar], sF)

	idxR = e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, amd64.RCX)
	} else {
		e.a.SUBQ(idxR, amd64.RCX)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	e.a.XORL(amd64.RAX, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if trace {
		e.emitAlgBumpStat(6)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *x64OptEmit) emitSlotAddFInvFast(sa ir.SlotAddFInv, trace bool, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CMPQImm(remR, 4)
	e.a.JCC(amd64.B, lFallback)
	e.a.CMPQImm(remR, 65536)
	e.a.JCC(amd64.A, lFallback)

	tbl1 := e.loadG(e.alloc.ValLoc[sa.Tbl1Val], amd64.RAX)
	if sa.Tbl1Val != sa.Tbl2Val {
		tbl2 := e.loadG(e.alloc.ValLoc[sa.Tbl2Val], amd64.RCX)
		e.a.CMPQ(tbl1, tbl2)
		e.a.JCC(amd64.NE, lFallback)
	}
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tbl1, jitTblShapeRef))
	e.a.MOVImm64(amd64.RDX, uint64(sa.ShapeRef))
	e.a.CMPQ(amd64.RCX, amd64.RDX)
	e.a.JCC(amd64.NE, lFallback)
	e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tbl1, jitTblFlags))
	e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	e.a.JCC(amd64.NE, lFallback)
	e.a.CMPLMemImm(amd64.BaseDisp(tbl1, jitTblMetaRef), 0)
	e.a.JCC(amd64.NE, lFallback)

	// Resolve slotsBase -> RAX.
	e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tbl1, jitTblStorageRef))
	lExt := e.a.NewLabel()
	lSlotsOK := e.a.NewLabel()
	e.a.TESTL(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.NE, lExt)
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(tbl1, jitTblInlineSlots))
	e.a.JMP(lSlotsOK)
	e.a.Bind(lExt)
	e.c.emitResolveSmall(amd64.RCX, amd64.RAX, amd64.RDX)
	e.a.Bind(lSlotsOK)

	off := sa.SlotIdx * 16
	e.a.CMPQMemImm(amd64.BaseDisp(amd64.RAX, off+jitValTag), int32(tagFloat))
	e.a.JCC(amd64.NE, lFallback)

	// Exact IEEE-754 dyadic non-rounding guard (same as emitPureAddFInvFast).
	invF := e.loadF(e.alloc.ValLoc[sa.InvVal], amd64.XMM12)
	e.a.MOVQFromX(amd64.RCX, invF)
	e.a.MOVImm64(amd64.RDX, 0xFFFFFFFFF)
	e.a.TESTQ(amd64.RCX, amd64.RDX)
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RCX, 52)
	e.a.ANDLImm(amd64.RCX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lFallback)
	// RCX = ex. Save slotsBase in optVecTmp.
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)
	e.a.MOVSDLoad(amd64.XMM13, amd64.BaseDisp(amd64.RAX, off+jitValBits))
	e.a.MOVQFromX(amd64.RAX, amd64.XMM13)
	lExact := e.a.NewLabel()
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lExact)
	e.a.TESTQImm(amd64.RAX, 0xFFFFF)
	e.a.JCC(amd64.NE, lFallback)
	e.a.SHRQImm(amd64.RAX, 52)
	e.a.ANDLImm(amd64.RAX, 0x7FF)
	e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RAX, -500))
	e.a.CMPQImm(amd64.RDX, 1000)
	e.a.JCC(amd64.A, lFallback)
	e.a.SUBQ(amd64.RAX, amd64.RCX)
	e.a.ADDQImm(amd64.RAX, 2)
	e.a.CMPQImm(amd64.RAX, 36)
	e.a.JCC(amd64.A, lFallback)

	e.a.Bind(lExact)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.CVTSI2SDQ(amd64.XMM14, remR)
	e.a.MULSD(amd64.XMM14, invF)
	e.a.ADDSD(amd64.XMM13, amd64.XMM14)
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	e.a.MOVSDStore(amd64.BaseDisp(amd64.RAX, off+jitValBits), amd64.XMM13)

	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RCX)
	if e.reg.ConstStep == 1 {
		e.a.ADDQ(idxR, remR)
	} else {
		e.a.SUBQ(idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	e.a.XORL(amd64.RAX, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if trace {
		e.emitAlgBumpStat(6)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *x64OptEmit) emitAlgBumpStat(slot int32) {
	lSkip := e.a.NewLabel()
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxAlgStatsPtr))
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lSkip)
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, slot*8))
	e.a.ADDQImm(amd64.RCX, 1)
	e.a.MOVQStore(amd64.BaseDisp(amd64.RAX, slot*8), amd64.RCX)
	e.a.Bind(lSkip)
}

func (e *x64OptEmit) emitAlgR6(p *ir.AlgPlan, lScalarLoop amd64.Label) {
	// Verify destination table is a plain dense array (no hash, no proto, no metatable)
	// covering [R6Base, R6Base + R6Period - 1]. On any miss, fall straight through with 0 skips.
	e.c.loadReg(int(p.R6ArrSlot), amd64.RAX, amd64.RDX)
	e.a.CMPQImm(amd64.RDX, int32(tagTable))
	e.a.JCC(amd64.NE, lScalarLoop)
	e.c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RDX)
	e.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblFlags))
	e.a.TESTQImm(amd64.RDX, (1<<jitTblFlagHashBit)|(1<<jitTblFlagIsProtoBit))
	e.a.JCC(amd64.NE, lScalarLoop)
	e.a.CMPLMemImm(amd64.BaseDisp(amd64.RAX, jitTblMetaRef), 0)
	e.a.JCC(amd64.NE, lScalarLoop)
	e.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitTblArrLen))
	needLen := int32(p.R6Base + p.R6Period - 1)
	e.a.CMPLImm(amd64.RDX, needLen)
	e.a.JCC(amd64.B, lScalarLoop)

	// If rem <= keep, run the full chunk. The physical ring still has P slots.
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.MOVImm64(amd64.RDX, uint64(ir.R6TailLen(p.R6Period)))
	e.a.CMPQ(remR, amd64.RDX)
	e.a.JCC(amd64.BE, lScalarLoop)

	// skip = rem - keep; rem = keep; idx += step * skip
	e.a.MOVQ(amd64.RCX, remR)
	e.a.SUBQ(amd64.RCX, amd64.RDX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
	if idxR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, idxR)
	}
	if p.ConstStep == 1 {
		e.a.ADDQ(amd64.RAX, amd64.RCX)
	} else {
		e.a.SUBQ(amd64.RAX, amd64.RCX)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
	if p.Trace {
		e.emitAlgBumpStat(10)
	}
}

func (e *x64OptEmit) emitAlgR1(p *ir.AlgPlan, lScalarLoop, lChunkDone amd64.Label) {
	if p.PredPeriodic {
		lFallback := e.a.NewLabel()
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
		e.a.CMPQImm(remR, int32(p.MinSteps))
		e.a.JCC(amd64.B, lFallback)
		e.emitPredHitCount(p) // RAX = k_true
		if p.PredInvConst {
			if p.PredInvImm != 0 {
				e.a.MOVImm64(amd64.RCX, uint64(p.PredInvImm))
				e.a.IMULQ(amd64.RAX, amd64.RCX)
				sR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RCX)
				e.a.ADDQ(amd64.RAX, sR)
				e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
			}
		} else {
			vR := e.loadG(e.alloc.ValLoc[p.PredInvVal], amd64.RCX)
			e.a.IMULQ(amd64.RAX, vR)
			sR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RCX)
			e.a.ADDQ(amd64.RAX, sR)
			e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
		}
		remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
		if p.ConstStep == 1 {
			e.a.ADDQ(idxR, remR)
		} else {
			e.a.SUBQ(idxR, remR)
		}
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
		if p.Trace {
			e.emitAlgBumpStat(0)
		}
		e.a.JMP(lChunkDone)
		e.a.Bind(lFallback)
		if p.Trace {
			e.emitAlgBumpStat(1)
		}
		return
	}
	lFallback := e.a.NewLabel()
	lEven := e.a.NewLabel()
	lMulT := e.a.NewLabel()

	kR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	e.a.CMPQImm(amd64.RAX, int32(p.MinSteps))
	e.a.JCC(amd64.B, lFallback)

	if p.R1AConst && p.R1AImm == 0 {
		if !(p.R1BConst && p.R1BImm == 0) {
			if p.R1BConst {
				e.a.MOVImm64(amd64.RCX, uint64(p.R1BImm))
				e.a.IMULQ(amd64.RAX, amd64.RCX)
			} else {
				bR := e.loadG(e.alloc.ValLoc[p.R1BVal], amd64.RCX)
				e.a.IMULQ(amd64.RAX, bR)
			}
			sR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RCX)
			e.a.ADDQ(amd64.RAX, sR)
			e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
		}
	} else {
		if p.R1AConst {
			e.a.MOVImm64(amd64.RAX, uint64(p.R1AImm))
		} else {
			aR := e.loadG(e.alloc.ValLoc[p.R1AVal], amd64.RAX)
			if aR != amd64.RAX {
				e.a.MOVQ(amd64.RAX, aR)
			}
		}
		iR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RCX)
		e.a.IMULQ(amd64.RAX, iR)
		if p.R1BConst {
			if p.R1BImm != 0 {
				e.a.MOVImm64(amd64.RCX, uint64(p.R1BImm))
				e.a.ADDQ(amd64.RAX, amd64.RCX)
			}
		} else {
			bR := e.loadG(e.alloc.ValLoc[p.R1BVal], amd64.RCX)
			e.a.ADDQ(amd64.RAX, bR)
		}
		kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, kR)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.RAX)

		// Exact T(k) = k*(k-1)/2 mod 2^64 (halve the even factor before multiplying).
		kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
		if kR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, kR)
		}
		e.a.MOVQ(amd64.RCX, amd64.RAX)
		e.a.SUBQImm(amd64.RCX, 1)
		e.a.TESTQImm(amd64.RAX, 1)
		e.a.JCC(amd64.E, lEven)
		e.a.SHRQImm(amd64.RCX, 1)
		e.a.JMP(lMulT)
		e.a.Bind(lEven)
		e.a.SHRQImm(amd64.RAX, 1)
		e.a.Bind(lMulT)
		e.a.IMULQ(amd64.RAX, amd64.RCX)

		if p.R1AConst {
			if p.R1AImm == -1 {
				e.a.NEGQ(amd64.RAX)
			} else if p.R1AImm != 1 {
				e.a.MOVImm64(amd64.RCX, uint64(p.R1AImm))
				e.a.IMULQ(amd64.RAX, amd64.RCX)
			}
		} else {
			aR := e.loadG(e.alloc.ValLoc[p.R1AVal], amd64.RCX)
			e.a.IMULQ(amd64.RAX, aR)
		}
		if p.HasConstStep {
			if p.ConstStep == -1 {
				e.a.NEGQ(amd64.RAX)
			} else if p.ConstStep != 1 {
				e.a.MOVImm64(amd64.RCX, uint64(p.ConstStep))
				e.a.IMULQ(amd64.RAX, amd64.RCX)
			}
		} else {
			dR := e.loadG(e.alloc.ValLoc[p.StepVal], amd64.RCX)
			e.a.IMULQ(amd64.RAX, dR)
		}
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
		sR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RCX)
		e.a.ADDQ(amd64.RAX, sR)
		e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
	}

	kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	if p.HasConstStep {
		if p.ConstStep == -1 {
			e.a.NEGQ(amd64.RAX)
		} else if p.ConstStep != 1 {
			e.a.MOVImm64(amd64.RCX, uint64(p.ConstStep))
			e.a.IMULQ(amd64.RAX, amd64.RCX)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RCX)
	e.a.ADDQ(amd64.RAX, iR)
	e.storeG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)

	e.a.XORL(amd64.RAX, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if p.Trace {
		e.emitAlgBumpStat(0)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(1)
	}
	e.a.JMP(lScalarLoop)
}

func (e *x64OptEmit) emitAlgR2(p *ir.AlgPlan, lScalarLoop, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	lMaskOK := e.a.NewLabel()
	lExpLoop := e.a.NewLabel()
	lSkipMul := e.a.NewLabel()
	lExpDone := e.a.NewLabel()

	// Dynamic mask guard: require m == -1 or (m > 0 && (m & (m+1)) == 0).
	if p.R2HasMask && !p.R2MaskConst {
		mR := e.loadG(e.alloc.ValLoc[p.R2MaskVal], amd64.RAX)
		if mR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, mR)
		}
		e.a.CMPQImm(amd64.RAX, -1)
		e.a.JCC(amd64.E, lMaskOK)
		e.a.TESTQ(amd64.RAX, amd64.RAX)
		e.a.JCC(amd64.LE, lFallback)
		e.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, 1))
		e.a.TESTQ(amd64.RAX, amd64.RCX)
		e.a.JCC(amd64.NE, lFallback)
		e.a.Bind(lMaskOK)
	}

	kR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	e.a.CMPQImm(amd64.RAX, int32(p.MinSteps))
	e.a.JCC(amd64.B, lFallback)

	// Stash a -> optSpill[26], c -> optSpill[27] before saving RSI/RDI/R8/R9.
	if p.R2AConst {
		e.a.MOVImm64(amd64.RAX, uint64(p.R2AImm))
	} else {
		aR := e.loadG(e.alloc.ValLoc[p.R2AVal], amd64.RAX)
		if aR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, aR)
		}
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8), amd64.RAX)
	if p.R2CConst {
		e.a.MOVImm64(amd64.RAX, uint64(p.R2CImm))
	} else {
		cR := e.loadG(e.alloc.ValLoc[p.R2CVal], amd64.RAX)
		if cR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, cR)
		}
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8), amd64.RAX)

	kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RCX)
	if kR != amd64.RCX {
		e.a.MOVQ(amd64.RCX, kR)
	}

	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8), amd64.RSI)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), amd64.RDI)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.R8)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.R9)

	// R8=curA, R9=curB, RSI=resA=1, RDI=resB=0, RCX=n>=1.
	e.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
	e.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
	e.a.MOVImm64(amd64.RSI, 1)
	e.a.XORL(amd64.RDI, amd64.RDI)

	e.a.Bind(lExpLoop)
	e.a.TESTQImm(amd64.RCX, 1)
	e.a.JCC(amd64.E, lSkipMul)
	e.a.IMULQ(amd64.RDI, amd64.R8)
	e.a.ADDQ(amd64.RDI, amd64.R9)
	e.a.IMULQ(amd64.RSI, amd64.R8)
	e.a.Bind(lSkipMul)
	e.a.SHRQImm(amd64.RCX, 1)
	e.a.JCC(amd64.E, lExpDone)
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R8, 1))
	e.a.IMULQ(amd64.R9, amd64.RAX)
	e.a.IMULQ(amd64.R8, amd64.R8)
	e.a.JMP(lExpLoop)

	e.a.Bind(lExpDone)
	e.a.MOVQ(amd64.RAX, amd64.RSI)
	e.a.MOVQ(amd64.RDX, amd64.RDI)
	e.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
	e.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
	e.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
	e.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))

	// RAX = (x * resA + resB) [& mask]
	xR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RCX)
	e.a.IMULQ(amd64.RAX, xR)
	e.a.ADDQ(amd64.RAX, amd64.RDX)
	if p.R2HasMask {
		if p.R2MaskConst {
			e.a.MOVImm64(amd64.RCX, p.R2MaskImm)
			e.a.ANDQ(amd64.RAX, amd64.RCX)
		} else {
			mR := e.loadG(e.alloc.ValLoc[p.R2MaskVal], amd64.RCX)
			e.a.ANDQ(amd64.RAX, mR)
		}
	}
	e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)

	// Update idx = i0 + k * d (mod 2^64).
	kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	if p.HasConstStep {
		if p.ConstStep == -1 {
			e.a.NEGQ(amd64.RAX)
		} else if p.ConstStep != 1 {
			e.a.MOVImm64(amd64.RCX, uint64(p.ConstStep))
			e.a.IMULQ(amd64.RAX, amd64.RCX)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RCX)
	e.a.ADDQ(amd64.RAX, iR)
	e.storeG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)

	e.a.XORL(amd64.RAX, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if p.Trace {
		e.emitAlgBumpStat(2)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(3)
	}
	e.a.JMP(lScalarLoop)
}

// tryEmitAlgR3Subring emits a zero-spill register-only binary exponentiation path when a
// homogeneous constant 2x2 R3 plan lies in the commutative subring u*I + v*J (mod 2^64).
func (e *x64OptEmit) tryEmitAlgR3Subring(p *ir.AlgPlan, lScalarLoop, lChunkDone amd64.Label) bool {
	u, v, swap, ok := p.R3Subring()
	if !ok {
		return false
	}
	v0, v1 := p.StateVar, p.R3StateVar2
	if swap {
		v0, v1 = p.R3StateVar2, p.StateVar
	}
	if e.alloc.VarLoc[v0].Phys < 0 || e.alloc.VarLoc[v1].Phys < 0 || e.alloc.ValLoc[e.cntVal].Phys < 0 {
		return false
	}
	r0 := x64OptGPRs[e.alloc.VarLoc[v0].Phys]
	r1 := x64OptGPRs[e.alloc.VarLoc[v1].Phys]
	remR := x64OptGPRs[e.alloc.ValLoc[e.cntVal].Phys]
	if r0 == r1 || r0 == remR || r1 == remR {
		return false
	}
	busy := map[amd64.Reg]bool{r0: true, r1: true, remR: true}
	if e.alloc.VarLoc[p.IdxVar].Phys >= 0 {
		idxG := x64OptGPRs[e.alloc.VarLoc[p.IdxVar].Phys]
		if idxG == r0 || idxG == r1 || idxG == remR {
			return false
		}
		busy[idxG] = true
	}
	var free []amd64.Reg
	for _, g := range x64OptGPRs {
		if !busy[g] {
			free = append(free, g)
		}
	}
	if len(free) < 2 {
		return false
	}
	b0, b1 := free[0], free[1]
	lFallback := e.a.NewLabel()
	lMatTop := e.a.NewLabel()
	lSkipMul := e.a.NewLabel()
	lDone := e.a.NewLabel()

	e.a.CMPQImm(remR, int32(p.MinSteps))
	e.a.JCC(amd64.B, lFallback)

	// Advance idx = i0 + remR * d up front (all remR steps consumed).
	if p.HasConstStep {
		idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)
		if p.ConstStep == 1 {
			e.a.ADDQ(idxR, remR)
		} else if p.ConstStep == -1 {
			e.a.SUBQ(idxR, remR)
		} else {
			e.a.MOVQ(amd64.RCX, remR)
			e.a.MOVImm64(amd64.RDX, uint64(p.ConstStep))
			e.a.IMULQ(amd64.RCX, amd64.RDX)
			e.a.ADDQ(idxR, amd64.RCX)
		}
		e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	} else {
		e.a.MOVQ(amd64.RAX, remR)
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, dR)
		idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RCX)
		e.a.ADDQ(idxR, amd64.RAX)
		e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	}

	if u == 0 {
		e.a.XORL(b0, b0)
	} else {
		e.a.MOVImm64(b0, uint64(u))
	}
	if v == 1 {
		e.a.MOVImm32(b1, 1)
	} else if v == 0 {
		e.a.XORL(b1, b1)
	} else {
		e.a.MOVImm64(b1, uint64(v))
	}
	e.a.Bind(lMatTop)
	e.a.TESTQImm(remR, 1)
	e.a.JCC(amd64.E, lSkipMul)
	// t0 = b0*r0 + b1*r1 (RCX)
	e.a.MOVQ(amd64.RAX, b0)
	e.a.IMULQ(amd64.RAX, r0)
	e.a.MOVQ(amd64.RDX, b1)
	e.a.IMULQ(amd64.RDX, r1)
	e.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RAX, amd64.RDX, 1, 0))
	// t1 = b1*(r0 + r1) + b0*r1 (RAX)
	e.a.LEAQ(amd64.RAX, amd64.Indexed(r0, r1, 1, 0))
	e.a.IMULQ(amd64.RAX, b1)
	e.a.MOVQ(amd64.RDX, b0)
	e.a.IMULQ(amd64.RDX, r1)
	e.a.ADDQ(amd64.RAX, amd64.RDX)
	e.a.MOVQ(r0, amd64.RCX)
	e.a.MOVQ(r1, amd64.RAX)
	e.a.Bind(lSkipMul)
	e.a.SHRQImm(remR, 1)
	e.a.TESTQ(remR, remR)
	e.a.JCC(amd64.E, lDone)
	// nb0 = b0*b0 + b1*b1 (RCX)
	e.a.MOVQ(amd64.RAX, b0)
	e.a.IMULQ(amd64.RAX, b0)
	e.a.MOVQ(amd64.RDX, b1)
	e.a.IMULQ(amd64.RDX, b1)
	e.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RAX, amd64.RDX, 1, 0))
	// nb1 = b1*(2*b0 + b1) (RAX)
	e.a.LEAQ(amd64.RAX, amd64.Indexed(b1, b0, 2, 0))
	e.a.IMULQ(amd64.RAX, b1)
	e.a.MOVQ(b0, amd64.RCX)
	e.a.MOVQ(b1, amd64.RAX)
	e.a.JMP(lMatTop)

	e.a.Bind(lDone)
	if p.Trace {
		e.emitAlgBumpStat(4)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(5)
	}
	e.a.JMP(lScalarLoop)
	return true
}

func (e *x64OptEmit) emitAlgR3(p *ir.AlgPlan, lScalarLoop, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	lExpLoop := e.a.NewLabel()
	lSkipMul := e.a.NewLabel()
	lExpDone := e.a.NewLabel()

	kR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	e.a.CMPQImm(amd64.RAX, int32(p.MinSteps))
	e.a.JCC(amd64.B, lFallback)

	// Dedicated scratch slots optSpill[17..31] (guaranteed free by UsedSpills <= 17):
	//   17: a (reused as temp ne during square), 18: b, 19: c, 20: d, 21: e, 22: f,
	//   23: x (and final newX), 24: y (and final newY), 25: k,
	//   26..31: saved RSI, RDI, R8, R9, R10, R11.
	stash := func(isConst bool, imm int64, val ir.ValID, slot int8) {
		if isConst {
			e.a.MOVImm64(amd64.RAX, uint64(imm))
		} else {
			r := e.loadG(e.alloc.ValLoc[val], amd64.RAX)
			if r != amd64.RAX {
				e.a.MOVQ(amd64.RAX, r)
			}
		}
		e.a.MOVQStore(e.spillMem(slot), amd64.RAX)
	}
	stash(p.R3AConst, p.R3AImm, p.R3AVal, 17)
	stash(p.R3BConst, p.R3BImm, p.R3BVal, 18)
	stash(p.R3CConst, p.R3CImm, p.R3CVal, 19)
	stash(p.R3DConst, p.R3DImm, p.R3DVal, 20)
	if p.R3HasAffine {
		stash(p.R3EConst, p.R3EImm, p.R3EVal, 21)
		stash(p.R3FConst, p.R3FImm, p.R3FVal, 22)
	}
	xR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
	if xR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, xR)
	}
	e.a.MOVQStore(e.spillMem(23), amd64.RAX)
	yR := e.loadG(e.alloc.VarLoc[p.R3StateVar2], amd64.RAX)
	if yR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, yR)
	}
	e.a.MOVQStore(e.spillMem(24), amd64.RAX)
	kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	e.a.MOVQStore(e.spillMem(25), amd64.RAX)

	e.a.MOVQStore(e.spillMem(26), amd64.RSI)
	e.a.MOVQStore(e.spillMem(27), amd64.RDI)
	e.a.MOVQStore(e.spillMem(28), amd64.R8)
	e.a.MOVQStore(e.spillMem(29), amd64.R9)
	e.a.MOVQStore(e.spillMem(30), amd64.R10)
	e.a.MOVQStore(e.spillMem(31), amd64.R11)

	// R8=a, R9=b, R10=c, R11=d, RSI=x, RDI=y, RCX=k>=MinSteps.
	e.a.MOVQLoad(amd64.R8, e.spillMem(17))
	e.a.MOVQLoad(amd64.R9, e.spillMem(18))
	e.a.MOVQLoad(amd64.R10, e.spillMem(19))
	e.a.MOVQLoad(amd64.R11, e.spillMem(20))
	e.a.MOVQLoad(amd64.RSI, e.spillMem(23))
	e.a.MOVQLoad(amd64.RDI, e.spillMem(24))
	e.a.MOVQLoad(amd64.RCX, e.spillMem(25))

	e.a.Bind(lExpLoop)
	e.a.TESTQImm(amd64.RCX, 1)
	e.a.JCC(amd64.E, lSkipMul)
	// nx = a*x + b*y (+ e)
	e.a.MOVQ(amd64.RAX, amd64.R8)
	e.a.IMULQ(amd64.RAX, amd64.RSI)
	e.a.MOVQ(amd64.RDX, amd64.R9)
	e.a.IMULQ(amd64.RDX, amd64.RDI)
	e.a.ADDQ(amd64.RAX, amd64.RDX)
	if p.R3HasAffine {
		e.a.ADDQMem(amd64.RAX, e.spillMem(21))
	}
	// ny = c*x + d*y (+ f)
	e.a.MOVQ(amd64.RDX, amd64.R10)
	e.a.IMULQ(amd64.RDX, amd64.RSI)
	e.a.MOVQ(amd64.RSI, amd64.R11)
	e.a.IMULQ(amd64.RSI, amd64.RDI)
	e.a.ADDQ(amd64.RDX, amd64.RSI)
	if p.R3HasAffine {
		e.a.ADDQMem(amd64.RDX, e.spillMem(22))
	}
	e.a.MOVQ(amd64.RSI, amd64.RAX)
	e.a.MOVQ(amd64.RDI, amd64.RDX)

	e.a.Bind(lSkipMul)
	e.a.SHRQImm(amd64.RCX, 1)
	e.a.JCC(amd64.E, lExpDone)

	if p.R3HasAffine {
		// ne = a*e + b*f + e (stashed in optSpill[17])
		e.a.MOVQLoad(amd64.RAX, e.spillMem(21))
		e.a.IMULQ(amd64.RAX, amd64.R8)
		e.a.MOVQLoad(amd64.RDX, e.spillMem(22))
		e.a.IMULQ(amd64.RDX, amd64.R9)
		e.a.ADDQ(amd64.RAX, amd64.RDX)
		e.a.ADDQMem(amd64.RAX, e.spillMem(21))
		e.a.MOVQStore(e.spillMem(17), amd64.RAX)
		// nf = c*e + d*f + f
		e.a.MOVQLoad(amd64.RAX, e.spillMem(21))
		e.a.IMULQ(amd64.RAX, amd64.R10)
		e.a.MOVQLoad(amd64.RDX, e.spillMem(22))
		e.a.IMULQ(amd64.RDX, amd64.R11)
		e.a.ADDQ(amd64.RAX, amd64.RDX)
		e.a.ADDQMem(amd64.RAX, e.spillMem(22))
		e.a.MOVQStore(e.spillMem(22), amd64.RAX)
		e.a.MOVQLoad(amd64.RAX, e.spillMem(17))
		e.a.MOVQStore(e.spillMem(21), amd64.RAX)
	}

	// Square 2x2 matrix mod 2^64:
	//   bc = b*c, ad = a+d, na = a*a+bc, nb = b*ad, nc = c*ad, nd = d*d+bc.
	e.a.MOVQ(amd64.RAX, amd64.R9)
	e.a.IMULQ(amd64.RAX, amd64.R10)
	e.a.LEAQ(amd64.RDX, amd64.Indexed(amd64.R8, amd64.R11, 1, 0))
	e.a.IMULQ(amd64.R8, amd64.R8)
	e.a.ADDQ(amd64.R8, amd64.RAX)
	e.a.IMULQ(amd64.R9, amd64.RDX)
	e.a.IMULQ(amd64.R10, amd64.RDX)
	e.a.IMULQ(amd64.R11, amd64.R11)
	e.a.ADDQ(amd64.R11, amd64.RAX)
	e.a.JMP(lExpLoop)

	e.a.Bind(lExpDone)
	e.a.MOVQStore(e.spillMem(23), amd64.RSI)
	e.a.MOVQStore(e.spillMem(24), amd64.RDI)
	e.a.MOVQLoad(amd64.RSI, e.spillMem(26))
	e.a.MOVQLoad(amd64.RDI, e.spillMem(27))
	e.a.MOVQLoad(amd64.R8, e.spillMem(28))
	e.a.MOVQLoad(amd64.R9, e.spillMem(29))
	e.a.MOVQLoad(amd64.R10, e.spillMem(30))
	e.a.MOVQLoad(amd64.R11, e.spillMem(31))

	e.a.MOVQLoad(amd64.RAX, e.spillMem(23))
	e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
	e.a.MOVQLoad(amd64.RAX, e.spillMem(24))
	e.storeG(e.alloc.VarLoc[p.R3StateVar2], amd64.RAX)

	// Update idx = i0 + k * d (mod 2^64).
	kR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if kR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, kR)
	}
	if p.HasConstStep {
		if p.ConstStep == -1 {
			e.a.NEGQ(amd64.RAX)
		} else if p.ConstStep != 1 {
			e.a.MOVImm64(amd64.RCX, uint64(p.ConstStep))
			e.a.IMULQ(amd64.RAX, amd64.RCX)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RCX)
	e.a.ADDQ(amd64.RAX, iR)
	e.storeG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)

	e.a.XORL(amd64.RAX, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if p.Trace {
		e.emitAlgBumpStat(4)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(5)
	}
	e.a.JMP(lScalarLoop)
}

func (e *x64OptEmit) emitAlgR5(p *ir.AlgPlan, lChunkDone amd64.Label) {
	lFallback := e.a.NewLabel()
	lEmptyInner := e.a.NewLabel()
	lSum4Top := e.a.NewLabel()
	lSum4Done := e.a.NewLabel()
	lTailTop := e.a.NewLabel()
	lTailDone := e.a.NewLabel()
	lApplyDone := e.a.NewLabel()

	// Note: HasInnerFor enters here with outerRem == 0 and poll >= 1 untouched.
	// Guard 1: require rem >= MinSteps (2).
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	e.a.CMPQImm(remR, int32(p.MinSteps))
	e.a.JCC(amd64.B, lFallback)

	// Load lo2, hi2; if lo2 > hi2 (empty inner loop), never touch array `a`.
	loR := e.loadG(e.alloc.ValLoc[p.R5LoVal], amd64.RAX)
	hiR := e.loadG(e.alloc.ValLoc[p.R5HiVal], amd64.RCX)
	e.a.CMPQ(loR, hiR)
	e.a.JCC(amd64.G, lEmptyInner)

	// Guard 2: unsigned bounds check (lo-1) < len && (hi-1) < len.
	lenR := e.loadG(e.alloc.LenLoc[p.R5ArrVal], amd64.RDX)
	e.a.LEAQ(amd64.RAX, amd64.BaseDisp(loR, -1))
	e.a.CMPQ(amd64.RAX, lenR)
	e.a.JCC(amd64.AE, lFallback)
	e.a.LEAQ(amd64.RCX, amd64.BaseDisp(hiR, -1))
	e.a.CMPQ(amd64.RCX, lenR)
	e.a.JCC(amd64.AE, lFallback)

	// All guards passed! Compute count = hi - lo + 1 (>= 1) -> optSpill[25],
	// ptr = arrBase + (lo - 1)*8 -> optSpill[26].
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.ADDQImm(amd64.RCX, 1)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8), amd64.RCX)
	e.a.SHLQImm(amd64.RAX, 3)
	baseR := e.loadG(e.alloc.ValLoc[p.R5ArrVal], amd64.RDX)
	e.a.ADDQ(amd64.RAX, baseR)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8), amd64.RAX)

	// Strip-mine outer chunk = min(rem, x64Poll); outerRem = rem - chunk; x64Poll -= chunk.
	remCur := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.MOVQ(amd64.RAX, remCur)
	e.a.CMPQ(amd64.RAX, x64Poll)
	e.a.CMOVQ(amd64.A, amd64.RAX, x64Poll)
	e.a.MOVQ(amd64.RCX, remCur)
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem), amd64.RCX)
	e.a.SUBQ(x64Poll, amd64.RAX)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8), amd64.RAX)

	// Save RSI/RDI/R8/R9 and sum a[lo..hi] once in exact 64-bit wrapping arithmetic (4x unrolled).
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8), amd64.RSI)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), amd64.RDI)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.R8)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.R9)

	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8))
	e.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
	e.a.XORL(amd64.RAX, amd64.RAX)
	e.a.XORL(amd64.RDI, amd64.RDI)
	e.a.XORL(amd64.R8, amd64.R8)
	e.a.XORL(amd64.R9, amd64.R9)

	e.a.Bind(lSum4Top)
	e.a.CMPQImm(amd64.RCX, 4)
	e.a.JCC(amd64.B, lSum4Done)
	e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	e.a.ADDQMem(amd64.RDI, amd64.BaseDisp(amd64.RSI, 8))
	e.a.ADDQMem(amd64.R8, amd64.BaseDisp(amd64.RSI, 16))
	e.a.ADDQMem(amd64.R9, amd64.BaseDisp(amd64.RSI, 24))
	e.a.ADDQImm(amd64.RSI, 32)
	e.a.SUBQImm(amd64.RCX, 4)
	e.a.JMP(lSum4Top)

	e.a.Bind(lSum4Done)
	e.a.ADDQ(amd64.RAX, amd64.RDI)
	e.a.ADDQ(amd64.R8, amd64.R9)
	e.a.ADDQ(amd64.RAX, amd64.R8)

	e.a.Bind(lTailTop)
	e.a.TESTQ(amd64.RCX, amd64.RCX)
	e.a.JCC(amd64.E, lTailDone)
	e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	e.a.ADDQImm(amd64.RSI, 8)
	e.a.SUBQImm(amd64.RCX, 1)
	e.a.JMP(lTailTop)

	e.a.Bind(lTailDone)
	e.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
	e.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
	e.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
	e.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))

	// Apply scale and outer chunk: s = s + chunk * scale * innerSum (mod 2^64).
	if p.R5ScaleConst {
		if p.R5ScaleImm == -1 {
			e.a.NEGQ(amd64.RAX)
		} else if p.R5ScaleImm != 1 {
			e.a.MOVImm64(amd64.RCX, uint64(p.R5ScaleImm))
			e.a.IMULQ(amd64.RAX, amd64.RCX)
		}
	} else {
		scR := e.loadG(e.alloc.ValLoc[p.R5ScaleVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, scR)
	}
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
	e.a.IMULQ(amd64.RAX, amd64.RCX)
	sR := e.loadG(e.alloc.VarLoc[p.StateVar], amd64.RDX)
	e.a.ADDQ(amd64.RAX, sR)
	e.storeG(e.alloc.VarLoc[p.StateVar], amd64.RAX)
	e.a.JMP(lApplyDone)

	// Empty inner loop (lo2 > hi2): strip-mine outer chunk without touching `a` or `s`.
	e.a.Bind(lEmptyInner)
	remCur = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.MOVQ(amd64.RAX, remCur)
	e.a.CMPQ(amd64.RAX, x64Poll)
	e.a.CMOVQ(amd64.A, amd64.RAX, x64Poll)
	e.a.MOVQ(amd64.RCX, remCur)
	e.a.SUBQ(amd64.RCX, amd64.RAX)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem), amd64.RCX)
	e.a.SUBQ(x64Poll, amd64.RAX)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8), amd64.RAX)

	e.a.Bind(lApplyDone)
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
	if p.HasConstStep {
		if p.ConstStep == -1 {
			e.a.NEGQ(amd64.RAX)
		} else if p.ConstStep != 1 {
			e.a.MOVImm64(amd64.RCX, uint64(p.ConstStep))
			e.a.IMULQ(amd64.RAX, amd64.RCX)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], amd64.RCX)
		e.a.IMULQ(amd64.RAX, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], amd64.RCX)
	e.a.ADDQ(amd64.RAX, iR)
	e.storeG(e.alloc.VarLoc[p.IdxVar], amd64.RAX)

	e.a.XORL(amd64.RAX, amd64.RAX)
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if p.Trace {
		e.emitAlgBumpStat(8)
	}
	e.a.JMP(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(9)
	}
}

func (e *x64OptEmit) emitUnrollLoop(factor int, lScalar, lChunkDone amd64.Label) {
	blk := e.reg.Blocks[0]
	useIdx := idxUsedInBody(e.reg)
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	lTop := e.a.NewLabel()
	lFixup := e.a.NewLabel()
	e.a.SUBQImm(remR, int32(factor))
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.JCC(amd64.B, lFixup)
	e.a.Bind(lTop)
	for k := 0; k < factor; k++ {
		e.emitBlockInsts(blk, -1, -1)
		if useIdx {
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
			e.a.ADDQImm(idxR, int32(e.reg.ConstStep))
			e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		}
	}
	if !useIdx {
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
		e.a.ADDQImm(idxR, int32(e.reg.ConstStep*int64(factor)))
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	}
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.SUBQImm(remR, int32(factor))
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.JCC(amd64.AE, lTop)
	e.a.Bind(lFixup)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.ADDQImm(remR, int32(factor))
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.TESTQ(remR, remR)
	e.a.JCC(amd64.E, lChunkDone)
}

func (e *x64OptEmit) emitBackedge(lLoopTop, lChunkDone amd64.Label, isFor bool) {
	if !isFor {
		e.a.JMP(lLoopTop)
		return
	}
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
	if e.reg.HasConstStep {
		st := e.reg.ConstStep
		if st >= -0x80000000 && st <= 0x7fffffff {
			e.a.ADDQImm(idxR, int32(st))
		} else {
			e.a.MOVImm64(amd64.RCX, uint64(st))
			e.a.ADDQ(idxR, amd64.RCX)
		}
	} else {
		stepR := e.loadG(e.alloc.ValLoc[e.stepVal], amd64.RCX)
		e.a.ADDQ(idxR, stepR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.SUBQImm(remR, 1)
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.JCC(amd64.E, lChunkDone)
	if e.reg.HasInnerFor {
		e.a.SUBQImm(x64Poll, 1)
		e.a.JCC(amd64.LE, e.pollLbl)
	}
	e.a.JMP(lLoopTop)
}

func isX64InnerStepTrampoline(blk *ir.Block, headBlk int) bool {
	if blk.Term.Kind != ir.TermJump || blk.Term.Succ[0] != headBlk || len(blk.Insts) > 8 {
		return false
	}
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case ir.OpGetVar, ir.OpSetVar, ir.OpAddIImm, ir.OpConstInt:
		default:
			return false
		}
	}
	return true
}

func isEmptyBackedgeOrPollTramp(blk *ir.Block) bool {
	if blk.Term.Kind != ir.TermJump {
		return false
	}
	for i := range blk.Insts {
		if !blk.Insts[i].Dead {
			return false
		}
	}
	return true
}

// findArrIntKey0Slot returns the invariant local table slot for in.Args[0]
// when it is sound to handle idx == 0 via the table's hash part instead of deopting.
// Soundness requires that no other BCE=true access on the same array relies on
// `in`'s bounds check (i.e. every BCE=true access on arrID is independently proven
// in-bounds by a preheader OpGuardRange).
func (e *x64OptEmit) findArrIntKey0Slot(in *ir.Inst) (int, bool) {
	arrID := in.Args[0]
	tblSlot := -1
	hasRange := false
	var minD, maxD int64
	for i := range e.reg.Preheader {
		pi := &e.reg.Preheader[i]
		if pi.Dead {
			continue
		}
		if pi.ID == arrID {
			if pi.Op != ir.OpGuardTableArr || pi.Type != ir.TArrInt || pi.NumArgs != 0 || pi.UpvalIdx >= 0 {
				return 0, false
			}
			for _, lv := range e.reg.Vars {
				if !lv.Synthetic && lv.Slot == pi.Slot {
					return 0, false
				}
			}
			tblSlot = int(pi.Slot)
		} else if pi.Op == ir.OpGuardRange && pi.NumArgs == 1 && pi.Args[0] == arrID {
			if !hasRange {
				minD, maxD = pi.ImmI, pi.ImmI2
				hasRange = true
			} else {
				if pi.ImmI < minD {
					minD = pi.ImmI
				}
				if pi.ImmI2 > maxD {
					maxD = pi.ImmI2
				}
			}
		}
	}
	if tblSlot < 0 {
		return 0, false
	}
	for _, blk := range e.reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			o := &blk.Insts[i]
			if o.Dead || o.ID == in.ID || !o.BCE || o.Args[0] != arrID {
				continue
			}
			switch o.Op {
			case ir.OpLoadArrInt, ir.OpStoreArrInt:
				af, ok := e.reg.Affine[o.Args[1]]
				if !hasRange || !ok || !af.Valid || af.BaseOff != ir.NoVal || af.Delta < minD || af.Delta > maxD {
					return 0, false
				}
			}
		}
	}
	return tblSlot, true
}

func (e *x64OptEmit) preciseDeoptLbl(in *ir.Inst) amd64.Label {
	if !e.reg.PreciseDeopt || in.DeoptPC < 0 || in.DeoptPC >= len(e.c.bp.proto.Code) {
		return e.deopt
	}
	l := e.a.NewLabel()
	inCopy := *in
	e.c.deferred = append(e.c.deferred, func() {
		e.a.Bind(l)
		e.emitMaterializeVars(false)
		w := e.c.bp.proto.Code[inCopy.DeoptPC]
		if w.Op() == bytecode.OP_GETTABLE {
			idxD := e.loadG(e.alloc.ValLoc[inCopy.Args[1]], amd64.RAX)
			e.c.storeRegTagImm(int(w.C()), idxD, int32(tagInt))
		}
		e.a.JMP(e.c.pcLabels[inCopy.DeoptPC])
	})
	return l
}

func (e *x64OptEmit) emitBlockTerm(blk *ir.Block, blockLabels []amd64.Label, lLoopTop, lChunkDone amd64.Label, isFor bool, cmpIdx int, invert bool) {
	emitInnerPollExit := func() {
		if isFor {
			a := int(e.reg.ForBase)
			remD := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
			if remD != amd64.RAX {
				e.a.MOVQ(amd64.RAX, remD)
			}
			e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
			e.a.SUBQImm(amd64.RAX, 1)
			e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
			e.emitStoreForStepAndIdx(a)
		}
		e.emitMaterializeVars(false)
		e.a.JMP(e.c.poll(e.reg.InnerWhileHeadPC))
	}
	emitBatchPoll := func() {
		if blk.Term.BatchPollPC <= 0 {
			return
		}
		batchPC := blk.Term.BatchPollPC
		lBatchPoll := e.a.NewLabel()
		if blk.Term.BatchPollTwoPtr {
			hiR := e.loadG(e.alloc.ValLoc[blk.Term.BatchPollCnt], amd64.RAX)
			loR := e.loadG(e.alloc.ValLoc[blk.Term.BatchPollLo], amd64.RCX)
			if hiR != amd64.RAX {
				e.a.MOVQ(amd64.RAX, hiR)
			}
			e.a.SUBQ(amd64.RAX, loR)
			e.a.SUBQImm(amd64.RAX, 1)
			e.a.SHRQImm(amd64.RAX, 1)
			e.a.CMPQ(amd64.RAX, x64Poll)
			e.a.JCC(amd64.GE, lBatchPoll)
			e.a.SUBQ(x64Poll, amd64.RAX)
			e.a.SUBQImm(x64Poll, 1)
		} else {
			cntR := e.loadG(e.alloc.ValLoc[blk.Term.BatchPollCnt], amd64.RAX)
			e.a.CMPQ(cntR, x64Poll)
			e.a.JCC(amd64.GE, lBatchPoll)
			e.a.SUBQ(x64Poll, cntR)
			e.a.SUBQImm(x64Poll, 1)
		}
		e.c.deferred = append(e.c.deferred, func() {
			e.a.Bind(lBatchPoll)
			if isFor {
				a := int(e.reg.ForBase)
				remD := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
				if remD != amd64.RAX {
					e.a.MOVQ(amd64.RAX, remD)
				}
				e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
				e.a.SUBQImm(amd64.RAX, 1)
				e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
				e.emitStoreForStepAndIdx(a)
			}
			e.emitMaterializeVars(false)
			e.a.JMP(e.c.poll(batchPC))
		})
	}
	emitFallthrough := func(targetBlk int) {
		if isEmptyBackedgeBlock(e.reg.Blocks[targetBlk]) {
			e.emitBackedge(lLoopTop, lChunkDone, isFor)
			return
		}
		if blk.Term.BatchPollPC > 0 && targetBlk == blk.Term.Succ[0] {
			emitBatchPoll()
		}
		if e.reg.HasInnerWhile && targetBlk == e.reg.InnerWhileHeadBlk && blk.ID < e.reg.InnerWhileHeadBlk && e.reg.InnerWhileConstIters > 0 {
			lInnerPoll := e.a.NewLabel()
			e.a.SUBQImm(x64Poll, int32(e.reg.InnerWhileConstIters))
			e.a.JCC(amd64.LE, lInnerPoll)
			if targetBlk != blk.ID+1 {
				e.a.JMP(blockLabels[targetBlk])
			}
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lInnerPoll)
				emitInnerPollExit()
			})
			return
		}
		if e.reg.HasInnerWhile && targetBlk == e.reg.InnerWhileHeadBlk && blk.ID >= e.reg.InnerWhileHeadBlk {
			if e.reg.InnerWhileConstIters > 0 || blk.Term.PollElided {
				if targetBlk != blk.ID+1 {
					e.a.JMP(blockLabels[targetBlk])
				}
				return
			}
			lInnerPoll := e.a.NewLabel()
			e.a.SUBQImm(x64Poll, 1)
			e.a.JCC(amd64.G, blockLabels[targetBlk])
			e.a.JMP(lInnerPoll)
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lInnerPoll)
				emitInnerPollExit()
			})
			return
		}
		if blk.Term.PollPC > 0 && !blk.Term.PollElided {
			pollPC := blk.Term.PollPC
			lInnerPoll := e.a.NewLabel()
			e.a.SUBQImm(x64Poll, 1)
			e.a.JCC(amd64.G, blockLabels[targetBlk])
			e.a.JMP(lInnerPoll)
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lInnerPoll)
				if isFor {
					a := int(e.reg.ForBase)
					remD := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
					if remD != amd64.RAX {
						e.a.MOVQ(amd64.RAX, remD)
					}
					e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptOuterRem))
					e.a.SUBQImm(amd64.RAX, 1)
					e.c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
					e.emitStoreForStepAndIdx(a)
				}
				e.emitMaterializeVars(false)
				e.a.JMP(e.c.poll(pollPC))
			})
			return
		}
		if targetBlk != blk.ID+1 {
			e.a.JMP(blockLabels[targetBlk])
		}
	}
	resolveTargetLbl := func(targetBlk int) amd64.Label {
		if e.reg.HasInnerWhile && targetBlk == e.reg.InnerWhileHeadBlk && blk.ID < e.reg.InnerWhileHeadBlk && e.reg.InnerWhileConstIters > 0 {
			lWrap := e.a.NewLabel()
			lInnerPoll := e.a.NewLabel()
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lWrap)
				e.a.SUBQImm(x64Poll, int32(e.reg.InnerWhileConstIters))
				e.a.JCC(amd64.LE, lInnerPoll)
				e.a.JMP(blockLabels[targetBlk])
				e.a.Bind(lInnerPoll)
				emitInnerPollExit()
			})
			return lWrap
		}
		if e.reg.HasInnerWhile && targetBlk == e.reg.InnerWhileHeadBlk && blk.ID >= e.reg.InnerWhileHeadBlk && e.reg.InnerWhileConstIters == 0 && !blk.Term.PollElided {
			lWrap := e.a.NewLabel()
			lInnerPoll := e.a.NewLabel()
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lWrap)
				e.a.SUBQImm(x64Poll, 1)
				e.a.JCC(amd64.G, blockLabels[targetBlk])
				e.a.Bind(lInnerPoll)
				emitInnerPollExit()
			})
			return lWrap
		}
		return blockLabels[targetBlk]
	}
	emitInlineInnerBackedge := func() {
		if e.reg.InnerWhileConstIters > 0 {
			e.a.JMP(blockLabels[blk.ID])
			return
		}
		lInnerPoll := e.a.NewLabel()
		e.a.SUBQImm(x64Poll, 1)
		e.a.JCC(amd64.G, blockLabels[blk.ID])
		e.a.JMP(lInnerPoll)
		e.c.deferred = append(e.c.deferred, func() {
			e.a.Bind(lInnerPoll)
			emitInnerPollExit()
		})
	}
	switch blk.Term.Kind {
	case ir.TermJump:
		emitFallthrough(blk.Term.Succ[0])
	case ir.TermCondBr:
		inlineSelf := e.reg.HasInnerWhile && blk.ID == e.reg.InnerWhileHeadBlk &&
			(blk.Term.Succ[0] == blk.ID || blk.Term.Succ[1] == blk.ID)
		if cmpIdx >= 0 {
			trueBlk, falseBlk := blk.Term.Succ[0], blk.Term.Succ[1]
			if invert {
				trueBlk, falseBlk = falseBlk, trueBlk
			}
			in := &blk.Insts[cmpIdx]
			if in.Op == ir.OpCmpShapeDyn {
				tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], amd64.RAX)
				shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], amd64.RDX)
				falseLbl := resolveTargetLbl(falseBlk)
				e.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblR, jitTblShapeRef))
				e.a.CMPL(amd64.RCX, shapeR)
				e.a.JCC(amd64.NE, falseLbl)
				if !in.BCE {
					e.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblR, jitTblFlags))
					e.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
					e.a.JCC(amd64.NE, falseLbl)
				}
				emitFallthrough(trueBlk)
				return
			}
			if inlineSelf && trueBlk == blk.ID && falseBlk != blk.ID {
				exitLbl := blockLabels[falseBlk]
				if in.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.JCC(mapX64NegIntCond(in.AuxCond), exitLbl)
					emitInlineInnerBackedge()
					return
				}
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM13)
				switch in.AuxCond {
				case ir.CmpGT:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.BE, exitLbl)
				case ir.CmpGE:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.B, exitLbl)
				case ir.CmpLT:
					e.a.UCOMISD(r, l)
					e.a.JCC(amd64.BE, exitLbl)
				case ir.CmpLE:
					e.a.UCOMISD(r, l)
					e.a.JCC(amd64.B, exitLbl)
				case ir.CmpEQ:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.P, exitLbl)
					e.a.JCC(amd64.NE, exitLbl)
				case ir.CmpNE:
					e.a.UCOMISD(l, r)
					lBack := e.a.NewLabel()
					e.a.JCC(amd64.P, lBack)
					e.a.JCC(amd64.E, exitLbl)
					e.a.Bind(lBack)
				}
				emitInlineInnerBackedge()
				return
			}
			if inlineSelf && falseBlk == blk.ID && trueBlk != blk.ID {
				exitLbl := blockLabels[trueBlk]
				if in.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.JCC(mapX64IntCond(in.AuxCond), exitLbl)
					emitInlineInnerBackedge()
					return
				}
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM13)
				switch in.AuxCond {
				case ir.CmpGT:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.A, exitLbl)
				case ir.CmpGE:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.AE, exitLbl)
				case ir.CmpLT:
					e.a.UCOMISD(r, l)
					e.a.JCC(amd64.A, exitLbl)
				case ir.CmpLE:
					e.a.UCOMISD(r, l)
					e.a.JCC(amd64.AE, exitLbl)
				case ir.CmpEQ:
					e.a.UCOMISD(l, r)
					lSkip := e.a.NewLabel()
					e.a.JCC(amd64.P, lSkip)
					e.a.JCC(amd64.E, exitLbl)
					e.a.Bind(lSkip)
				case ir.CmpNE:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.P, exitLbl)
					e.a.JCC(amd64.NE, exitLbl)
				}
				emitInlineInnerBackedge()
				return
			}
			if in.Op == ir.OpCmpI {
				if e.reg.HasInnerWhile && blk.ID > e.reg.InnerWhileHeadBlk && isX64InnerStepTrampoline(e.reg.Blocks[trueBlk], e.reg.InnerWhileHeadBlk) {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.JCC(mapX64NegIntCond(in.AuxCond), blockLabels[falseBlk])
					e.emitBlockInsts(e.reg.Blocks[trueBlk], -1, -1)
					if e.reg.InnerWhileConstIters > 0 || e.reg.Blocks[trueBlk].Term.PollElided {
						e.a.JMP(blockLabels[e.reg.InnerWhileHeadBlk])
					} else {
						lInnerPoll := e.a.NewLabel()
						e.a.SUBQImm(x64Poll, 1)
						e.a.JCC(amd64.G, blockLabels[e.reg.InnerWhileHeadBlk])
						e.a.JMP(lInnerPoll)
						e.c.deferred = append(e.c.deferred, func() {
							e.a.Bind(lInnerPoll)
							emitInnerPollExit()
						})
					}
					return
				}
				if e.reg.PreciseDeopt && !invert && blk.Term.Succ[0] != blk.ID && e.reg.Blocks[trueBlk].Term.PollPC > 0 && isX64InnerStepTrampoline(e.reg.Blocks[trueBlk], e.reg.Blocks[trueBlk].Term.Succ[0]) {
					sb := e.reg.Blocks[trueBlk]
					hdrBlk := sb.Term.Succ[0]
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.JCC(mapX64NegIntCond(in.AuxCond), blockLabels[falseBlk])
					e.emitBlockInsts(sb, -1, -1)
					if sb.Term.PollElided {
						e.a.JMP(blockLabels[hdrBlk])
					} else {
						pollPC := sb.Term.PollPC
						lInnerPoll := e.a.NewLabel()
						e.a.SUBQImm(x64Poll, 1)
						e.a.JCC(amd64.G, blockLabels[hdrBlk])
						e.a.JMP(lInnerPoll)
						e.c.deferred = append(e.c.deferred, func() {
							e.a.Bind(lInnerPoll)
							e.emitMaterializeVars(false)
							e.a.JMP(e.c.poll(pollPC))
						})
					}
					return
				}
				if e.reg.PreciseDeopt && !invert && blk.Term.Succ[0] != blk.ID && e.reg.Blocks[trueBlk].Term.PollPC > 0 && e.reg.Blocks[trueBlk].Term.PollElided && isEmptyBackedgeOrPollTramp(e.reg.Blocks[trueBlk]) {
					hdrBlk := e.reg.Blocks[trueBlk].Term.Succ[0]
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.JCC(mapX64IntCond(in.AuxCond), blockLabels[hdrBlk])
					emitFallthrough(falseBlk)
					return
				}
				if trueBlk == blk.ID+1 && falseBlk != blk.ID+1 {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.JCC(mapX64NegIntCond(in.AuxCond), resolveTargetLbl(falseBlk))
					emitFallthrough(trueBlk)
					return
				}
				e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
				e.a.JCC(mapX64IntCond(in.AuxCond), resolveTargetLbl(trueBlk))
				emitFallthrough(falseBlk)
				return
			}
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], amd64.XMM12)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], amd64.XMM13)
			if trueBlk == blk.ID+1 && falseBlk != blk.ID+1 {
				ftLbl := resolveTargetLbl(falseBlk)
				switch in.AuxCond {
				case ir.CmpGT:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.BE, ftLbl)
				case ir.CmpGE:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.B, ftLbl)
				case ir.CmpLT:
					e.a.UCOMISD(r, l)
					e.a.JCC(amd64.BE, ftLbl)
				case ir.CmpLE:
					e.a.UCOMISD(r, l)
					e.a.JCC(amd64.B, ftLbl)
				case ir.CmpEQ:
					e.a.UCOMISD(l, r)
					e.a.JCC(amd64.P, ftLbl)
					e.a.JCC(amd64.NE, ftLbl)
				case ir.CmpNE:
					e.a.UCOMISD(l, r)
					lSkip := e.a.NewLabel()
					e.a.JCC(amd64.P, lSkip)
					e.a.JCC(amd64.E, ftLbl)
					e.a.Bind(lSkip)
				}
				emitFallthrough(trueBlk)
				return
			}
			switch in.AuxCond {
			case ir.CmpGT:
				e.a.UCOMISD(l, r)
				e.a.JCC(amd64.A, resolveTargetLbl(trueBlk))
			case ir.CmpGE:
				e.a.UCOMISD(l, r)
				e.a.JCC(amd64.AE, resolveTargetLbl(trueBlk))
			case ir.CmpLT:
				e.a.UCOMISD(r, l)
				e.a.JCC(amd64.A, resolveTargetLbl(trueBlk))
			case ir.CmpLE:
				e.a.UCOMISD(r, l)
				e.a.JCC(amd64.AE, resolveTargetLbl(trueBlk))
			case ir.CmpEQ:
				e.a.UCOMISD(l, r)
				lSkip := e.a.NewLabel()
				e.a.JCC(amd64.P, lSkip)
				e.a.JCC(amd64.E, resolveTargetLbl(trueBlk))
				e.a.Bind(lSkip)
			case ir.CmpNE:
				e.a.UCOMISD(l, r)
				e.a.JCC(amd64.P, resolveTargetLbl(trueBlk))
				e.a.JCC(amd64.NE, resolveTargetLbl(trueBlk))
			}
			emitFallthrough(falseBlk)
			return
		}
		cr := e.loadG(e.alloc.ValLoc[blk.Term.CondVal], amd64.RAX)
		e.a.TESTQ(cr, cr)
		if inlineSelf && blk.Term.Succ[0] == blk.ID && blk.Term.Succ[1] != blk.ID {
			e.a.JCC(amd64.E, blockLabels[blk.Term.Succ[1]])
			emitInlineInnerBackedge()
			return
		}
		if inlineSelf && blk.Term.Succ[1] == blk.ID && blk.Term.Succ[0] != blk.ID {
			e.a.JCC(amd64.NE, blockLabels[blk.Term.Succ[0]])
			emitInlineInnerBackedge()
			return
		}
		if blk.Term.Succ[0] == blk.ID+1 && blk.Term.Succ[1] != blk.ID+1 {
			e.a.JCC(amd64.E, resolveTargetLbl(blk.Term.Succ[1]))
			emitFallthrough(blk.Term.Succ[0])
			return
		}
		e.a.JCC(amd64.NE, resolveTargetLbl(blk.Term.Succ[0]))
		emitFallthrough(blk.Term.Succ[1])
	case ir.TermExit:
		if isFor && blk.Term.NeedForIdx && e.idxVar >= 0 {
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], amd64.RAX)
			e.c.storeRegTagImm(int(e.reg.ForBase+2), idxR, int32(tagInt))
		}
		e.emitMaterializeVars(true)
		e.a.JMP(e.c.pcLabels[blk.Term.ExitTargetPC])
	case ir.TermBackedge:
		e.emitBackedge(lLoopTop, lChunkDone, isFor)
	}
}

func mapX64NegIntCond(c ir.CmpCond) amd64.Cond {
	switch c {
	case ir.CmpEQ:
		return amd64.NE
	case ir.CmpNE:
		return amd64.E
	case ir.CmpLT:
		return amd64.GE
	case ir.CmpLE:
		return amd64.G
	case ir.CmpGT:
		return amd64.LE
	default:
		return amd64.L
	}
}

func mapX64IntCond(c ir.CmpCond) amd64.Cond {
	switch c {
	case ir.CmpEQ:
		return amd64.E
	case ir.CmpNE:
		return amd64.NE
	case ir.CmpLT:
		return amd64.L
	case ir.CmpLE:
		return amd64.LE
	case ir.CmpGT:
		return amd64.G
	default:
		return amd64.GE
	}
}

// emitPeriodicStrByte accumulates full periods of unsigned bytes from a
// preheader-guarded non-external string in O(Period) per VM poll chunk while
// preserving bit-exact IEEE-754 float64 semantics and falling through to the
// scalar loop for the <= Period-1 tail (or when |acc|+total > 2^53 / step != 1).
func (e *x64OptEmit) emitPeriodicStrByte(ps *ir.PeriodicStrBytePlan, lScalarLoop, lChunkDone amd64.Label) {
	lSkip := e.a.NewLabel()
	if e.reg.HasConstStep {
		if e.reg.ConstStep != 1 {
			return
		}
	} else if e.stepVal != ir.NoVal {
		stR := e.loadG(e.alloc.ValLoc[e.stepVal], amd64.RAX)
		e.a.CMPQImm(stR, 1)
		e.a.JCC(amd64.NE, lSkip)
	} else {
		return
	}

	strR := e.loadG(e.alloc.ValLoc[ps.StrVal], amd64.R11)
	if strR == amd64.RAX || strR == amd64.RCX || strR == amd64.RDX {
		e.a.MOVQ(amd64.R11, strR)
		strR = amd64.R11
	}

	// cnt -> nFull (RAX), rem (RDX).
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if cntR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, cntR)
	}
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.LE, lChunkDone)
	e.a.MOVImm64(amd64.RCX, uint64(ps.Period))
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.a.DIVQ(amd64.RCX) // RAX = nFull, RDX = rem
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lSkip)
	if ps.IsFloat {
		e.a.MOVImm64(amd64.RCX, uint64(1)<<36)
		e.a.CMPQ(amd64.RAX, amd64.RCX)
		e.a.JCC(amd64.A, lSkip)
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX) // nFull
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX) // rem
	if ps.OffDelta != 0 && (ps.Period&(ps.Period-1)) != 0 {
		// Non-power-of-two period requires idx + OffDelta .. idx + nFull*Period - 1 + OffDelta
		// not to wrap across signed int64 overflow (2^64 % Period != 0).
		idxR := e.loadG(e.alloc.VarLoc[ps.IdxVar], amd64.RDX)
		if idxR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, idxR)
		}
		e.a.MOVImm64(amd64.RCX, uint64(ps.OffDelta))
		e.a.ADDQ(amd64.RDX, amd64.RCX) // RDX = x0 = idx + OffDelta
		e.a.JCC(amd64.O, lSkip)
		e.a.IMULQImm(amd64.RAX, amd64.RAX, int32(ps.Period)) // RAX = nFull * Period
		e.a.SUBQImm(amd64.RAX, 1)                            // RAX = span >= 0
		e.a.ADDQ(amd64.RDX, amd64.RAX)                       // RDX = x0 + span
		e.a.JCC(amd64.O, lSkip)
	}

	// Sum bytes [0 .. Period-1] into RAX (uint64, exact).
	e.a.XORL(amd64.RAX, amd64.RAX)
	e.a.XORL(amd64.RCX, amd64.RCX)
	lSum := e.a.NewLabel()
	e.a.Bind(lSum)
	e.a.MOVZXBL(amd64.RDX, amd64.Indexed(strR, amd64.RCX, 1, jitStrHeaderSize))
	e.a.ADDQ(amd64.RAX, amd64.RDX)
	e.a.ADDQImm(amd64.RCX, 1)
	e.a.CMPQImm(amd64.RCX, int32(ps.Period))
	e.a.JCC(amd64.L, lSum)

	// total = nFull * periodSum -> RAX.
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
	e.a.IMULQ(amd64.RAX, amd64.RCX)

	accLoc := e.alloc.VarLoc[ps.AccVar]
	if ps.IsFloat {
		accF := e.loadF(accLoc, amd64.XMM12)
		if accF != amd64.XMM12 {
			e.a.MOVAPD(amd64.XMM12, accF)
		}
		// Reject NaN, ±Inf, -0.0, and any fractional float by bit-comparing acc with float64(int64(acc)).
		e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM12)
		e.a.CVTSI2SDQ(amd64.XMM13, amd64.RDX)
		e.a.MOVQFromX(amd64.RDX, amd64.XMM12)
		e.a.MOVQFromX(amd64.RCX, amd64.XMM13)
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.NE, lSkip)
		// Guard |acc| + float64(total) <= 2^53 (0x4340000000000000) without clobbering XMM15.
		e.a.MOVImm64(amd64.RCX, 0x7fffffffffffffff)
		e.a.ANDQ(amd64.RDX, amd64.RCX)
		e.a.MOVQToX(amd64.XMM13, amd64.RDX)         // |acc|
		e.a.CVTSI2SDQ(amd64.XMM14, amd64.RAX)       // float64(total)
		e.a.ADDSD(amd64.XMM13, amd64.XMM14)         // |acc| + float64(total)
		e.a.MOVImm64(amd64.RCX, 0x4340000000000000) // 2^53
		e.a.MOVQToX(amd64.XMM14, amd64.RCX)
		e.a.UCOMISD(amd64.XMM13, amd64.XMM14)
		e.a.JCC(amd64.P, lSkip)
		e.a.JCC(amd64.A, lSkip)
		e.a.CVTSI2SDQ(amd64.XMM14, amd64.RAX) // reload float64(total)
		e.a.ADDSD(amd64.XMM12, amd64.XMM14)
		e.storeF(accLoc, amd64.XMM12)
	} else {
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.ADDQ(amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	}

	// idx += nFull * Period; cnt = rem.
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
	e.a.IMULQImm(amd64.RAX, amd64.RAX, int32(ps.Period))
	idxLoc := e.alloc.VarLoc[ps.IdxVar]
	idxR := e.loadG(idxLoc, amd64.RCX)
	if idxR != amd64.RCX {
		e.a.MOVQ(amd64.RCX, idxR)
	}
	e.a.ADDQ(amd64.RCX, amd64.RAX)
	e.storeG(idxLoc, amd64.RCX)

	if ps.Trace {
		execSlot := int32(0)
		if ps.IsFloat {
			execSlot = 6
		}
		e.emitAlgBumpStat(execSlot)
	}
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lChunkDone)
	e.a.JMP(lScalarLoop)

	e.a.Bind(lSkip)
	if ps.Trace {
		fbSlot := int32(1)
		if ps.IsFloat {
			fbSlot = 7
		}
		e.emitAlgBumpStat(fbSlot)
	}
}

// emitPeriodicSeq reduces full periods of a string.byte or dense arrInt source
// across arbitrary period P (1 <= P <= 4096, constant or runtime), non-zero
// constant stride, and sum/xor/min/max/exact-float-sum operations.
// Uses optSpill[25..31] (guaranteed free by UsedSpills <= 25):
//   [25]=stepMod, [26]=P, [27]=nFull, [28]=rem, [29]=srcBase, [30]=pAcc, [31]=pAbs.
func (e *x64OptEmit) emitPeriodicSeq(ps *ir.PeriodicSeqPlan, lScalarLoop, lChunkDone amd64.Label) {
	if ps.HasSeq2 {
		e.emitPeriodicSeq2(ps, lScalarLoop, lChunkDone)
		return
	}
	lSkip := e.a.NewLabel()

	// 1. Load cnt; exit early if <= 0.
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if cntR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, cntR)
	}
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.LE, lChunkDone)

	// 2. Load & validate period P -> RCX; compute nFull (RAX), rem (RDX).
	if ps.HasConstP {
		e.a.MOVImm64(amd64.RCX, uint64(ps.Period))
	} else {
		pR := e.loadG(e.alloc.ValLoc[ps.PeriodVal], amd64.RCX)
		if pR != amd64.RCX {
			e.a.MOVQ(amd64.RCX, pR)
		}
		// Require 1 <= P <= 4096.
		e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -1))
		e.a.CMPQImm(amd64.RDX, 4096)
		e.a.JCC(amd64.AE, lSkip)
		// Require cnt >= 2*P for runtime P.
		e.a.LEAQ(amd64.RDX, amd64.Indexed(amd64.RCX, amd64.RCX, 1, 0))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.B, lSkip)
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8), amd64.RCX)
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.a.DIVQ(amd64.RCX) // RAX = nFull, RDX = rem
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lSkip)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8), amd64.RAX)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8), amd64.RDX)

	// 3. Guard source length >= base + P - 1; save srcBase -> [29].
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8)) // P
	if ps.Base-1 != 0 {
		e.a.MOVImm64(amd64.RAX, uint64(ps.Base-1))
		e.a.ADDQ(amd64.RCX, amd64.RAX)
	}
	if ps.SrcKind == ir.PeriodicSrcStrByte {
		srcR := e.loadG(e.alloc.ValLoc[ps.SrcVal], amd64.R11)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(srcR, jitStrLen))
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.B, lSkip)
		e.a.MOVImm64(amd64.RDX, uint64(jitStrHeaderSize)+uint64(ps.Base-1))
		e.a.ADDQ(amd64.RDX, srcR)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), amd64.RDX)
	} else {
		lenR := e.loadG(e.alloc.LenLoc[ps.SrcVal], amd64.RDX)
		e.a.CMPQ(lenR, amd64.RCX)
		e.a.JCC(amd64.B, lSkip)
		baseR := e.loadG(e.alloc.ValLoc[ps.SrcVal], amd64.R11)
		e.a.MOVImm64(amd64.RDX, uint64(ps.Base-1)*8)
		e.a.ADDQ(amd64.RDX, baseR)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8), amd64.RDX)
	}

	// 4. For FloatSum, reject non-exact / -0.0 / NaN / ±Inf acc before running period loop.
	//    For float-element FloatSum, select exact dyadic scale K in {2^16, 1.0} in XMM14 so
	//    both dyadic fractions (e.g. 0.5, 1.5, 0.25, k/2^16) and large integers up to 2^53
	//    reduce with zero IEEE-754 rounding error.
	//    For FloatMin/FloatMax, reject NaN or -0.0 acc (strict total order without tie ambiguity).
	isFltElem := ps.SrcKind == ir.PeriodicSrcArrFloat || (ps.HasLut && ps.LutIsFlt)
	accLoc := e.alloc.VarLoc[ps.AccVar]
	if ps.OpKind == ir.PeriodicOpFloatSum {
		accF := e.loadF(accLoc, amd64.XMM12)
		if accF != amd64.XMM12 {
			e.a.MOVAPD(amd64.XMM12, accF)
		}
		if isFltElem {
			// Choose scale K = 2^16 (0x40f0...) when |acc| < 2^36 and (if direct float array) |a[0]| < 2^31;
			// otherwise K = 1.0 (0x3ff0...) to preserve exact integer summation up to 2^53.
			e.a.MOVQFromX(amd64.RAX, amd64.XMM12)
			e.a.MOVImm64(amd64.RDX, 0x7fffffffffffffff)
			e.a.ANDQ(amd64.RAX, amd64.RDX)
			e.a.MOVImm64(amd64.RCX, 0x40f0000000000000) // 2^16
			e.a.MOVImm64(amd64.RDX, 0x4230000000000000) // 2^36
			e.a.CMPQ(amd64.RAX, amd64.RDX)
			e.a.MOVImm64(amd64.RDX, 0x3ff0000000000000) // 1.0
			e.a.CMOVQ(amd64.AE, amd64.RCX, amd64.RDX)
			if !ps.HasLut {
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
				e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RAX, 0))
				e.a.MOVImm64(amd64.RDX, 0x7fffffffffffffff)
				e.a.ANDQ(amd64.RAX, amd64.RDX)
				e.a.MOVImm64(amd64.RDX, 0x41e0000000000000) // 2^31
				e.a.CMPQ(amd64.RAX, amd64.RDX)
				e.a.MOVImm64(amd64.RDX, 0x3ff0000000000000) // 1.0
				e.a.CMOVQ(amd64.AE, amd64.RCX, amd64.RDX)
			}
			e.a.MOVQToX(amd64.XMM14, amd64.RCX) // XMM14 = scale K
			e.a.MOVAPD(amd64.XMM13, amd64.XMM12)
			e.a.MULSD(amd64.XMM13, amd64.XMM14)
			e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM13)
			e.a.CVTSI2SDQ(amd64.XMM13, amd64.RDX)
			e.a.DIVSD(amd64.XMM13, amd64.XMM14)
		} else {
			e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM12)
			e.a.CVTSI2SDQ(amd64.XMM13, amd64.RDX)
		}
		e.a.MOVQFromX(amd64.RDX, amd64.XMM12)
		e.a.MOVQFromX(amd64.RCX, amd64.XMM13)
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.NE, lSkip)
	} else if ps.OpKind == ir.PeriodicOpFloatMin || ps.OpKind == ir.PeriodicOpFloatMax {
		accF := e.loadF(accLoc, amd64.XMM12)
		e.a.UCOMISD(accF, accF)
		e.a.JCC(amd64.P, lSkip)
		e.a.MOVQFromX(amd64.RDX, accF)
		e.a.MOVImm64(amd64.RCX, 0x8000000000000000)
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.E, lSkip)
	}

	// 5. Load idx0; compute x0 = idx0 + OffDelta (overflow-checked if !IsPow2).
	idxLoc := e.alloc.VarLoc[ps.IdxVar]
	idxR := e.loadG(idxLoc, amd64.RAX)
	if idxR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, idxR)
	}
	if ps.OffDelta != 0 {
		e.a.MOVImm64(amd64.RCX, uint64(ps.OffDelta))
		e.a.ADDQ(amd64.RAX, amd64.RCX)
		if !ps.IsPow2 {
			e.a.JCC(amd64.O, lSkip)
		}
	}
	// Non-power-of-two P requires x0 + (nExec - 1)*Step not to overflow signed int64.
	if !ps.IsPow2 {
		e.a.MOVQ(amd64.R11, amd64.RAX) // save x0
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
		e.a.IMULQ(amd64.RDX, amd64.RCX) // nExec = nFull * P
		e.a.SUBQImm(amd64.RDX, 1)       // nExec - 1 >= 0
		e.a.MOVImm64(amd64.RCX, uint64(ps.Step))
		e.a.IMULQ(amd64.RDX, amd64.RCX) // span = (nExec - 1)*Step
		e.a.JCC(amd64.O, lSkip)
		e.a.ADDQ(amd64.RDX, amd64.R11) // xEnd = x0 + span
		e.a.JCC(amd64.O, lSkip)
		e.a.MOVQ(amd64.RAX, amd64.R11) // restore x0
	}

	// 6. Compute r0 = floorMod(x0, P) -> R11, stepMod = floorMod(Step, P) -> [25].
	if ps.IsPow2 {
		mask := uint64(ps.Period - 1)
		e.a.MOVImm64(amd64.RCX, mask)
		e.a.ANDQ(amd64.RAX, amd64.RCX)
		e.a.MOVQ(amd64.R11, amd64.RAX)
		e.a.MOVImm64(amd64.RCX, uint64(ps.Step)&mask)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8), amd64.RCX)
	} else {
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8)) // P
		e.a.CQO()
		e.a.IDIVQ(amd64.RCX)
		e.a.LEAQ(amd64.R11, amd64.Indexed(amd64.RDX, amd64.RCX, 1, 0))
		e.a.TESTQ(amd64.RDX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.R11)
		e.a.MOVQ(amd64.R11, amd64.RDX) // R11 = r0 in [0, P-1]

		e.a.MOVImm64(amd64.RAX, uint64(ps.Step))
		e.a.CQO()
		e.a.IDIVQ(amd64.RCX)
		e.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.RCX, 1, 0))
		e.a.TESTQ(amd64.RDX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8), amd64.RDX)
	}

	// 7. Period loop (P iterations): R11 = r, RCX = remaining count, [30]=pAcc, [31]=pAbs.
	e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), 0)
	e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), 0)
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8)) // k = P
	mayBeNeg := ps.SrcKind == ir.PeriodicSrcArrInt || (ps.HasLut && !ps.LutIsFlt)
	loadElem := func(dst amd64.Reg) {
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
		if ps.SrcKind == ir.PeriodicSrcStrByte {
			e.a.MOVZXBL(dst, amd64.Indexed(amd64.RDX, amd64.R11, 1, 0))
		} else {
			e.a.MOVQLoad(dst, amd64.Indexed(amd64.RDX, amd64.R11, 8, 0))
		}
		if ps.HasLut {
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RCX)
			e.a.LEAQ(amd64.RDX, amd64.BaseDisp(dst, -1))
			lutLenR := e.loadG(e.alloc.LenLoc[ps.LutVal], amd64.RCX)
			e.a.CMPQ(amd64.RDX, lutLenR)
			e.a.JCC(amd64.AE, lSkip)
			lutBaseR := e.loadG(e.alloc.ValLoc[ps.LutVal], amd64.RCX)
			e.a.MOVQLoad(dst, amd64.Indexed(lutBaseR, amd64.RDX, 8, 0))
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
		}
	}
	advanceR := func() {
		e.a.ADDQMem(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8))
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
		e.a.MOVQ(amd64.RAX, amd64.R11)
		e.a.SUBQ(amd64.RAX, amd64.RDX)
		e.a.CMPQ(amd64.R11, amd64.RDX)
		e.a.CMOVQ(amd64.AE, amd64.R11, amd64.RAX)
	}

	lLoopDone := e.a.NewLabel()
	if ps.OpKind == ir.PeriodicOpIntMin || ps.OpKind == ir.PeriodicOpIntMax {
		loadElem(amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
		advanceR()
		e.a.SUBQImm(amd64.RCX, 1)
		e.a.JCC(amd64.E, lLoopDone)
	} else if ps.OpKind == ir.PeriodicOpFloatMin || ps.OpKind == ir.PeriodicOpFloatMax {
		loadElem(amd64.RAX)
		e.a.MOVQToX(amd64.XMM12, amd64.RAX)
		e.a.UCOMISD(amd64.XMM12, amd64.XMM12)
		e.a.JCC(amd64.P, lSkip)
		e.a.MOVImm64(amd64.RDX, 0x8000000000000000)
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.E, lSkip)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
		advanceR()
		e.a.SUBQImm(amd64.RCX, 1)
		e.a.JCC(amd64.E, lLoopDone)
	}
	lLoop := e.a.NewLabel()
	e.a.Bind(lLoop)
	loadElem(amd64.RAX)
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
	case ir.PeriodicOpIntXor:
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.XORQ(amd64.RAX, amd64.RDX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
	case ir.PeriodicOpIntMin:
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RDX)
	case ir.PeriodicOpIntMax:
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.G, amd64.RDX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RDX)
	case ir.PeriodicOpFloatMin, ir.PeriodicOpFloatMax:
		e.a.MOVQToX(amd64.XMM12, amd64.RAX)
		e.a.UCOMISD(amd64.XMM12, amd64.XMM12)
		e.a.JCC(amd64.P, lSkip)
		e.a.MOVImm64(amd64.RDX, 0x8000000000000000)
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.E, lSkip)
		e.a.MOVSDLoad(amd64.XMM13, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.UCOMISD(amd64.XMM12, amd64.XMM13)
		lKeep := e.a.NewLabel()
		if ps.OpKind == ir.PeriodicOpFloatMin {
			e.a.JCC(amd64.AE, lKeep)
		} else {
			e.a.JCC(amd64.BE, lKeep)
		}
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
		e.a.Bind(lKeep)
	case ir.PeriodicOpFloatSum:
		if isFltElem {
			// Save remaining counter RCX in optSpill[24] while validating float64 element bits.
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RCX)
			// Require element is an exact non-(-0.0) finite multiple of 1/K with |v*K| <= 2^53.
			e.a.MOVQToX(amd64.XMM12, amd64.RAX)
			e.a.MOVAPD(amd64.XMM13, amd64.XMM12)
			e.a.MULSD(amd64.XMM13, amd64.XMM14)
			e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM13)
			e.a.CVTSI2SDQ(amd64.XMM13, amd64.RDX)
			e.a.DIVSD(amd64.XMM13, amd64.XMM14)
			e.a.MOVQFromX(amd64.RAX, amd64.XMM12)
			e.a.MOVQFromX(amd64.RCX, amd64.XMM13)
			e.a.CMPQ(amd64.RAX, amd64.RCX)
			e.a.JCC(amd64.NE, lSkip)
			e.a.MOVQ(amd64.RAX, amd64.RDX) // signed int64 (v * K)
			e.a.MOVQ(amd64.RCX, amd64.RDX)
			e.a.NEGQ(amd64.RCX)
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RCX) // |v|
			e.a.MOVImm64(amd64.RCX, uint64(1)<<53)
			e.a.CMPQ(amd64.RDX, amd64.RCX)
			e.a.JCC(amd64.A, lSkip)
			e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
			e.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
			e.a.JCC(amd64.C, lSkip)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
			break
		}
		// Track signed pSum (RAX -> [30]) and unsigned pAbs (RDX -> [31], carry -> lSkip).
		e.a.MOVQ(amd64.RDX, amd64.RAX)
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
		if mayBeNeg {
			e.a.MOVQ(amd64.RAX, amd64.RDX)
			e.a.NEGQ(amd64.RAX)
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
		}
		e.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.JCC(amd64.C, lSkip)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
	}
	advanceR()
	e.a.SUBQImm(amd64.RCX, 1)
	e.a.JCC(amd64.NE, lLoop)
	e.a.Bind(lLoopDone)

	// 8. Combine nFull full periods into acc.
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8)) // nFull
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8)) // pSum
		e.a.IMULQ(amd64.RAX, amd64.RCX)
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.ADDQ(amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	case ir.PeriodicOpIntXor:
		lEven := e.a.NewLabel()
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.TESTQImm(amd64.RAX, 1)
		e.a.JCC(amd64.E, lEven)
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.XORQ(amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
		e.a.Bind(lEven)
	case ir.PeriodicOpIntMin:
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	case ir.PeriodicOpIntMax:
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.G, amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	case ir.PeriodicOpFloatMin, ir.PeriodicOpFloatMax:
		accF := e.loadF(accLoc, amd64.XMM13)
		e.a.MOVSDLoad(amd64.XMM12, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.UCOMISD(amd64.XMM12, accF)
		lNoUpd := e.a.NewLabel()
		if ps.OpKind == ir.PeriodicOpFloatMin {
			e.a.JCC(amd64.AE, lNoUpd)
		} else {
			e.a.JCC(amd64.BE, lNoUpd)
		}
		e.storeF(accLoc, amd64.XMM12)
		e.a.Bind(lNoUpd)
	case ir.PeriodicOpFloatSum:
		// Exact integer proof: pAbs <= 2^53, nFull*pAbs <= 2^53, |acc| + nFull*pAbs <= 2^53.
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8)) // pAbs
		e.a.MOVImm64(amd64.R11, uint64(1)<<53)
		e.a.CMPQ(amd64.RCX, amd64.R11)
		e.a.JCC(amd64.A, lSkip)
		lAbsZero := e.a.NewLabel()
		lMulOK := e.a.NewLabel()
		e.a.TESTQ(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.E, lAbsZero)
		// Compute maxN = (2^53) / pAbs; require nFull <= maxN.
		e.a.MOVQ(amd64.RAX, amd64.R11)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.a.DIVQ(amd64.RCX)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8)) // nFull
		e.a.CMPQ(amd64.RDX, amd64.RAX)
		e.a.JCC(amd64.A, lSkip)
		e.a.MOVQ(amd64.RAX, amd64.RDX)
		e.a.IMULQ(amd64.RAX, amd64.RCX) // exact mul = nFull * pAbs <= 2^53
		e.a.JMP(lMulOK)
		e.a.Bind(lAbsZero)
		e.a.XORL(amd64.RAX, amd64.RAX)
		e.a.Bind(lMulOK)
		accF := e.loadF(accLoc, amd64.XMM12)
		if accF != amd64.XMM12 {
			e.a.MOVAPD(amd64.XMM12, accF)
		}
		if isFltElem {
			e.a.MOVAPD(amd64.XMM13, amd64.XMM12)
			e.a.MULSD(amd64.XMM13, amd64.XMM14)
			e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM13)
		} else {
			e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM12)
		}
		e.a.MOVQ(amd64.RCX, amd64.RDX)
		e.a.NEGQ(amd64.RCX)
		e.a.TESTQ(amd64.RDX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RCX) // |int64(acc * K)|
		e.a.ADDQ(amd64.RAX, amd64.RDX)           // |acc*K| + nFull*pAbs
		e.a.JCC(amd64.C, lSkip)
		e.a.CMPQ(amd64.RAX, amd64.R11)
		e.a.JCC(amd64.A, lSkip)
		// Exact int64 scaled delta = nFull * pSum (|delta| <= 2^53).
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.IMULQ(amd64.RAX, amd64.RCX)
		e.a.CVTSI2SDQ(amd64.XMM13, amd64.RAX)
		if isFltElem {
			e.a.DIVSD(amd64.XMM13, amd64.XMM14)
		}
		e.a.ADDSD(amd64.XMM12, amd64.XMM13)
		e.storeF(accLoc, amd64.XMM12)
	}

	// 9. Advance idx += (nFull * P) * Step, update cnt = rem, bump trace counter.
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
	e.a.IMULQ(amd64.RAX, amd64.RCX)
	if ps.Step != 1 {
		e.a.MOVImm64(amd64.RCX, uint64(ps.Step))
		e.a.IMULQ(amd64.RAX, amd64.RCX)
	}
	idxR = e.loadG(idxLoc, amd64.RCX)
	if idxR != amd64.RCX {
		e.a.MOVQ(amd64.RCX, idxR)
	}
	e.a.ADDQ(amd64.RCX, amd64.RAX)
	e.storeG(idxLoc, amd64.RCX)

	if ps.Trace {
		e.emitAlgBumpStat(12)
	}
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lChunkDone)
	e.a.JMP(lScalarLoop)

	e.a.Bind(lSkip)
	if ps.Trace {
		e.emitAlgBumpStat(13)
	}
}

// emitPeriodicSeq2 reduces full periods of f(seq1(i), seq2(i)) with combined period P = lcm(P1, P2).
// Uses optSpill[19..31] (requires UsedSpills <= 19):
//   [19]=P_lcm, [20]=P2, [21]=r2, [22]=step2Mod, [23]=src2Base, [24]=k,
//   [25]=step1Mod, [26]=P1, [27]=nFull, [28]=rem, [29]=src1Base, [30]=pAcc, [31]=pAbs.
func (e *x64OptEmit) emitPeriodicSeq2(ps *ir.PeriodicSeqPlan, lScalarLoop, lChunkDone amd64.Label) {
	lSkip := e.a.NewLabel()

	// 1. Load cnt; exit early if <= 0.
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if cntR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, cntR)
	}
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.LE, lChunkDone)

	// 2. Load & validate P1 -> [26], P2 -> [20].
	if ps.HasConstP {
		e.a.MOVImm64(amd64.RCX, uint64(ps.Period))
	} else {
		pR := e.loadG(e.alloc.ValLoc[ps.PeriodVal], amd64.RCX)
		if pR != amd64.RCX {
			e.a.MOVQ(amd64.RCX, pR)
		}
		e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -1))
		e.a.CMPQImm(amd64.RDX, 4096)
		e.a.JCC(amd64.AE, lSkip)
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8), amd64.RCX)
	if ps.HasConstP2 {
		e.a.MOVImm64(amd64.RCX, uint64(ps.Period2))
	} else {
		pR := e.loadG(e.alloc.ValLoc[ps.Period2Val], amd64.RCX)
		if pR != amd64.RCX {
			e.a.MOVQ(amd64.RCX, pR)
		}
		e.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RCX, -1))
		e.a.CMPQImm(amd64.RDX, 4096)
		e.a.JCC(amd64.AE, lSkip)
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+20*8), amd64.RCX)

	// 3. Compute P_lcm = lcm(P1, P2) -> [19] (Euclidean gcd; reject > 4096).
	if ps.HasConstP && ps.HasConstP2 {
		g := ps.Period
		b := ps.Period2
		for b != 0 {
			g, b = b, g%b
		}
		pLCM := (ps.Period / g) * ps.Period2
		e.a.MOVImm64(amd64.RCX, uint64(pLCM))
	} else {
		// RA = P1, R11 = P2; Euclidean loop: while R11 != 0 { RAX, R11 = R11, RAX % R11 }
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
		e.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+20*8))
		lGcd := e.a.NewLabel()
		lGcdDone := e.a.NewLabel()
		e.a.Bind(lGcd)
		e.a.TESTQ(amd64.R11, amd64.R11)
		e.a.JCC(amd64.E, lGcdDone)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.a.DIVQ(amd64.R11) // RDX = RAX % R11
		e.a.MOVQ(amd64.RAX, amd64.R11)
		e.a.MOVQ(amd64.R11, amd64.RDX)
		e.a.JMP(lGcd)
		e.a.Bind(lGcdDone)
		// RAX = gcd(P1, P2) >= 1. P_lcm = (P1 / gcd) * P2 (cannot overflow for P1,P2 <= 4096).
		e.a.MOVQ(amd64.RCX, amd64.RAX)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.a.DIVQ(amd64.RCX)
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+20*8))
		e.a.IMULQ(amd64.RCX, amd64.RAX)
		e.a.CMPQImm(amd64.RCX, 4096)
		e.a.JCC(amd64.A, lSkip)
	}
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+19*8), amd64.RCX)

	// Reload cnt -> RAX; require cnt >= 2*P_lcm when either P is runtime; compute nFull, rem.
	cntR = e.loadG(e.alloc.ValLoc[e.cntVal], amd64.RAX)
	if cntR != amd64.RAX {
		e.a.MOVQ(amd64.RAX, cntR)
	}
	if !ps.HasConstP || !ps.HasConstP2 {
		e.a.LEAQ(amd64.RDX, amd64.Indexed(amd64.RCX, amd64.RCX, 1, 0))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.B, lSkip)
	}
	e.a.XORL(amd64.RDX, amd64.RDX)
	e.a.DIVQ(amd64.RCX) // RAX = nFull, RDX = rem
	e.a.TESTQ(amd64.RAX, amd64.RAX)
	e.a.JCC(amd64.E, lSkip)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8), amd64.RAX)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8), amd64.RDX)

	// 4. Guard both source lengths >= base + P - 1; save src1Base -> [29], src2Base -> [23].
	guardSrc := func(kind ir.PeriodicSrcKind, val ir.ValID, base int64, pSlot, baseSlot int32) {
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, pSlot))
		if base-1 != 0 {
			e.a.MOVImm64(amd64.RAX, uint64(base-1))
			e.a.ADDQ(amd64.RCX, amd64.RAX)
		}
		if kind == ir.PeriodicSrcStrByte {
			srcR := e.loadG(e.alloc.ValLoc[val], amd64.R11)
			e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(srcR, jitStrLen))
			e.a.CMPQ(amd64.RDX, amd64.RCX)
			e.a.JCC(amd64.B, lSkip)
			e.a.MOVImm64(amd64.RDX, uint64(jitStrHeaderSize)+uint64(base-1))
			e.a.ADDQ(amd64.RDX, srcR)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, baseSlot), amd64.RDX)
		} else {
			lenR := e.loadG(e.alloc.LenLoc[val], amd64.RDX)
			e.a.CMPQ(lenR, amd64.RCX)
			e.a.JCC(amd64.B, lSkip)
			baseR := e.loadG(e.alloc.ValLoc[val], amd64.R11)
			e.a.MOVImm64(amd64.RDX, uint64(base-1)*8)
			e.a.ADDQ(amd64.RDX, baseR)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, baseSlot), amd64.RDX)
		}
	}
	guardSrc(ps.SrcKind, ps.SrcVal, ps.Base, jitCtxOptSpill+26*8, jitCtxOptSpill+29*8)
	guardSrc(ps.Src2Kind, ps.Src2Val, ps.Base2, jitCtxOptSpill+20*8, jitCtxOptSpill+23*8)

	// 5. For FloatSum, reject non-integer / -0.0 / NaN / ±Inf acc.
	accLoc := e.alloc.VarLoc[ps.AccVar]
	if ps.OpKind == ir.PeriodicOpFloatSum {
		accF := e.loadF(accLoc, amd64.XMM12)
		if accF != amd64.XMM12 {
			e.a.MOVSD(amd64.XMM12, accF)
		}
		e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM12)
		e.a.CVTSI2SDQ(amd64.XMM13, amd64.RDX)
		e.a.MOVQFromX(amd64.RDX, amd64.XMM12)
		e.a.MOVQFromX(amd64.RCX, amd64.XMM13)
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.NE, lSkip)
	}

	// 6. Compute initial phase & stepMod for BOTH sequences with exact wrap-free guards.
	idxLoc := e.alloc.VarLoc[ps.IdxVar]
	if !ps.IsPow2 || !ps.IsPow2_2 {
		// Precompute span = (nFull * P_lcm - 1) * Step; check signed int64 overflow once.
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+19*8))
		e.a.IMULQ(amd64.RDX, amd64.RCX)
		e.a.SUBQImm(amd64.RDX, 1)
		e.a.MOVImm64(amd64.RCX, uint64(ps.Step))
		e.a.IMULQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.O, lSkip)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RDX) // temp save span
	}
	initPhase := func(offDelta int64, isPow2 bool, period int64, pSlot, stepSlot int32, rOutSlot int32) {
		idxR := e.loadG(idxLoc, amd64.RAX)
		if idxR != amd64.RAX {
			e.a.MOVQ(amd64.RAX, idxR)
		}
		if offDelta != 0 {
			e.a.MOVImm64(amd64.RCX, uint64(offDelta))
			e.a.ADDQ(amd64.RAX, amd64.RCX)
			if !isPow2 {
				e.a.JCC(amd64.O, lSkip)
			}
		}
		if !isPow2 {
			// xEnd = x0 + span must not overflow signed int64.
			e.a.MOVQ(amd64.RDX, amd64.RAX)
			e.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
			e.a.JCC(amd64.O, lSkip)
		}
		if isPow2 {
			mask := uint64(period - 1)
			e.a.MOVImm64(amd64.RCX, mask)
			e.a.ANDQ(amd64.RAX, amd64.RCX)
			if rOutSlot >= 0 {
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, rOutSlot), amd64.RAX)
			} else {
				e.a.MOVQ(amd64.R11, amd64.RAX)
			}
			e.a.MOVImm64(amd64.RCX, uint64(ps.Step)&mask)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, stepSlot), amd64.RCX)
		} else {
			e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, pSlot))
			e.a.CQO()
			e.a.IDIVQ(amd64.RCX)
			e.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.RCX, 1, 0))
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
			if rOutSlot >= 0 {
				e.a.MOVQStore(amd64.BaseDisp(x64Ctx, rOutSlot), amd64.RDX)
			} else {
				e.a.MOVQ(amd64.R11, amd64.RDX)
			}
			e.a.MOVImm64(amd64.RAX, uint64(ps.Step))
			e.a.CQO()
			e.a.IDIVQ(amd64.RCX)
			e.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.RCX, 1, 0))
			e.a.TESTQ(amd64.RDX, amd64.RDX)
			e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
			e.a.MOVQStore(amd64.BaseDisp(x64Ctx, stepSlot), amd64.RDX)
		}
	}
	initPhase(ps.OffDelta, ps.IsPow2, ps.Period, jitCtxOptSpill+26*8, jitCtxOptSpill+25*8, -1)
	initPhase(ps.Off2Delta, ps.IsPow2_2, ps.Period2, jitCtxOptSpill+20*8, jitCtxOptSpill+22*8, jitCtxOptSpill+21*8)

	// 7. Combined period loop (P_lcm iterations): R11 = r1, [21] = r2, [24] = k, [30] = pAcc, [31] = pAbs.
	e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), 0)
	e.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), 0)
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+19*8))
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RCX)

	loadComb := func() {
		// v1 -> RAX
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+29*8))
		if ps.SrcKind == ir.PeriodicSrcStrByte {
			e.a.MOVZXBL(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.R11, 1, 0))
		} else {
			e.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.R11, 8, 0))
		}
		// v2 -> RCX
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+23*8))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+21*8))
		if ps.Src2Kind == ir.PeriodicSrcStrByte {
			e.a.MOVZXBL(amd64.RCX, amd64.Indexed(amd64.RDX, amd64.RCX, 1, 0))
		} else {
			e.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.RDX, amd64.RCX, 8, 0))
		}
		switch ps.CombKind {
		case ir.PeriodicCombAdd:
			e.a.ADDQ(amd64.RAX, amd64.RCX)
			if ps.OpKind == ir.PeriodicOpFloatSum {
				e.a.JCC(amd64.O, lSkip)
			}
		case ir.PeriodicCombSub:
			e.a.SUBQ(amd64.RAX, amd64.RCX)
			if ps.OpKind == ir.PeriodicOpFloatSum {
				e.a.JCC(amd64.O, lSkip)
			}
		case ir.PeriodicCombMul:
			e.a.IMULQ(amd64.RAX, amd64.RCX)
			if ps.OpKind == ir.PeriodicOpFloatSum {
				e.a.JCC(amd64.O, lSkip)
			}
		case ir.PeriodicCombXor:
			e.a.XORQ(amd64.RAX, amd64.RCX)
		case ir.PeriodicCombAnd:
			e.a.ANDQ(amd64.RAX, amd64.RCX)
		case ir.PeriodicCombOr:
			e.a.ORQ(amd64.RAX, amd64.RCX)
		}
	}
	advanceBoth := func() {
		// r1 = (r1 + step1Mod) mod P1
		e.a.ADDQMem(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+25*8))
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+26*8))
		e.a.MOVQ(amd64.RAX, amd64.R11)
		e.a.SUBQ(amd64.RAX, amd64.RDX)
		e.a.CMPQ(amd64.R11, amd64.RDX)
		e.a.CMOVQ(amd64.AE, amd64.R11, amd64.RAX)
		// r2 = (r2 + step2Mod) mod P2
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+21*8))
		e.a.ADDQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+22*8))
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+20*8))
		e.a.MOVQ(amd64.RAX, amd64.RCX)
		e.a.SUBQ(amd64.RAX, amd64.RDX)
		e.a.CMPQ(amd64.RCX, amd64.RDX)
		e.a.CMOVQ(amd64.AE, amd64.RCX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+21*8), amd64.RCX)
	}

	lLoopDone := e.a.NewLabel()
	if ps.OpKind == ir.PeriodicOpIntMin || ps.OpKind == ir.PeriodicOpIntMax {
		loadComb()
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
		advanceBoth()
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
		e.a.SUBQImm(amd64.RCX, 1)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RCX)
		e.a.JCC(amd64.E, lLoopDone)
	}
	lLoop := e.a.NewLabel()
	e.a.Bind(lLoop)
	loadComb()
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
	case ir.PeriodicOpIntXor:
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.XORQ(amd64.RAX, amd64.RDX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
	case ir.PeriodicOpIntMin:
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RDX)
	case ir.PeriodicOpIntMax:
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.G, amd64.RDX, amd64.RAX)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RDX)
	case ir.PeriodicOpFloatSum:
		e.a.MOVQ(amd64.RDX, amd64.RAX)
		e.a.MOVQ(amd64.RCX, amd64.RDX)
		e.a.NEGQ(amd64.RCX)
		e.a.TESTQ(amd64.RDX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RCX) // |v|
		e.a.MOVImm64(amd64.RCX, uint64(1)<<53)
		e.a.CMPQ(amd64.RDX, amd64.RCX)
		e.a.JCC(amd64.A, lSkip)
		e.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RAX)
		e.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.JCC(amd64.C, lSkip)
		e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8), amd64.RDX)
	}
	advanceBoth()
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8))
	e.a.SUBQImm(amd64.RCX, 1)
	e.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24*8), amd64.RCX)
	e.a.JCC(amd64.NE, lLoop)
	e.a.Bind(lLoopDone)

	// 8. Combine nFull full periods into acc.
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.IMULQ(amd64.RAX, amd64.RCX)
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.ADDQ(amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	case ir.PeriodicOpIntXor:
		lEven := e.a.NewLabel()
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.TESTQImm(amd64.RAX, 1)
		e.a.JCC(amd64.E, lEven)
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.XORQ(amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
		e.a.Bind(lEven)
	case ir.PeriodicOpIntMin:
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	case ir.PeriodicOpIntMax:
		accR := e.loadG(accLoc, amd64.RDX)
		if accR != amd64.RDX {
			e.a.MOVQ(amd64.RDX, accR)
		}
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.CMPQ(amd64.RAX, amd64.RDX)
		e.a.CMOVQ(amd64.G, amd64.RDX, amd64.RAX)
		e.storeG(accLoc, amd64.RDX)
	case ir.PeriodicOpFloatSum:
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+31*8))
		e.a.MOVImm64(amd64.R11, uint64(1)<<53)
		e.a.CMPQ(amd64.RCX, amd64.R11)
		e.a.JCC(amd64.A, lSkip)
		lAbsZero := e.a.NewLabel()
		lMulOK := e.a.NewLabel()
		e.a.TESTQ(amd64.RCX, amd64.RCX)
		e.a.JCC(amd64.E, lAbsZero)
		e.a.MOVQ(amd64.RAX, amd64.R11)
		e.a.XORL(amd64.RDX, amd64.RDX)
		e.a.DIVQ(amd64.RCX)
		e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.CMPQ(amd64.RDX, amd64.RAX)
		e.a.JCC(amd64.A, lSkip)
		e.a.MOVQ(amd64.RAX, amd64.RDX)
		e.a.IMULQ(amd64.RAX, amd64.RCX)
		e.a.JMP(lMulOK)
		e.a.Bind(lAbsZero)
		e.a.XORL(amd64.RAX, amd64.RAX)
		e.a.Bind(lMulOK)
		accF := e.loadF(accLoc, amd64.XMM12)
		if accF != amd64.XMM12 {
			e.a.MOVSD(amd64.XMM12, accF)
		}
		e.a.CVTTSD2SIQ(amd64.RDX, amd64.XMM12)
		e.a.MOVQ(amd64.RCX, amd64.RDX)
		e.a.NEGQ(amd64.RCX)
		e.a.TESTQ(amd64.RDX, amd64.RDX)
		e.a.CMOVQ(amd64.L, amd64.RDX, amd64.RCX)
		e.a.ADDQ(amd64.RAX, amd64.RDX)
		e.a.JCC(amd64.C, lSkip)
		e.a.CMPQ(amd64.RAX, amd64.R11)
		e.a.JCC(amd64.A, lSkip)
		e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
		e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
		e.a.IMULQ(amd64.RAX, amd64.RCX)
		e.a.CVTSI2SDQ(amd64.XMM13, amd64.RAX)
		e.a.ADDSD(amd64.XMM12, amd64.XMM13)
		e.storeF(accLoc, amd64.XMM12)
	}

	// 9. Advance idx += (nFull * P_lcm) * Step, update cnt = rem, bump trace counter.
	e.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+27*8))
	e.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+19*8))
	e.a.IMULQ(amd64.RAX, amd64.RCX)
	if ps.Step != 1 {
		e.a.MOVImm64(amd64.RCX, uint64(ps.Step))
		e.a.IMULQ(amd64.RAX, amd64.RCX)
	}
	idxR := e.loadG(idxLoc, amd64.RCX)
	if idxR != amd64.RCX {
		e.a.MOVQ(amd64.RCX, idxR)
	}
	e.a.ADDQ(amd64.RCX, amd64.RAX)
	e.storeG(idxLoc, amd64.RCX)

	if ps.Trace {
		e.emitAlgBumpStat(12)
	}
	e.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+28*8))
	e.storeG(e.alloc.ValLoc[e.cntVal], amd64.RDX)
	e.a.TESTQ(amd64.RDX, amd64.RDX)
	e.a.JCC(amd64.E, lChunkDone)
	e.a.JMP(lScalarLoop)

	e.a.Bind(lSkip)
	if ps.Trace {
		e.emitAlgBumpStat(13)
	}
}
