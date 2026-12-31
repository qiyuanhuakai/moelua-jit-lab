//go:build arm64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math/bits"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/arm64"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// Allocatable register banks for ARM64 Tier-2 optimizing loop IR.
// X19..X27 stay pinned to baseline jitExecCtx; X12..X17 are reserved emitter scratch GPRs.
// D8..D15 are AAPCS64 callee-saved and never touched; D24..D31 are reserved scratch/SIMD regs.
var (
	a64OptGPRs = [12]arm64.Reg{
		arm64.X0, arm64.X1, arm64.X2, arm64.X3,
		arm64.X4, arm64.X5, arm64.X6, arm64.X7,
		arm64.X8, arm64.X9, arm64.X10, arm64.X11,
	}
	a64OptFPs = [16]arm64.FReg{
		arm64.D0, arm64.D1, arm64.D2, arm64.D3,
		arm64.D4, arm64.D5, arm64.D6, arm64.D7,
		arm64.D16, arm64.D17, arm64.D18, arm64.D19,
		arm64.D20, arm64.D21, arm64.D22, arm64.D23,
	}
	a64AllScratchFPs = [24]arm64.FReg{
		arm64.D0, arm64.D1, arm64.D2, arm64.D3,
		arm64.D4, arm64.D5, arm64.D6, arm64.D7,
		arm64.D16, arm64.D17, arm64.D18, arm64.D19,
		arm64.D20, arm64.D21, arm64.D22, arm64.D23,
		arm64.D24, arm64.D25, arm64.D26, arm64.D27,
		arm64.D28, arm64.D29, arm64.D30, arm64.D31,
	}
)

const (
	a64OptNumGPR    = len(a64OptGPRs)
	a64OptNumFP     = len(a64OptFPs)
	a64OptMaxSpills = 32
)

type a64OptLoopRef struct {
	reg       *ir.LoopRegion
	entryLbl  arm64.Label // jumped to from OP_FORPREP / while header
	resumeLbl arm64.Label // jumped to from OP_FORLOOP backedge (OSR re-entry after poll/deopt)
	baseLbl   arm64.Label // baseline instruction at EntryPC (fallback when entry check fails)
}

type a64OptEmit struct {
	c               *a64Baseline
	a               *arm64.Assembler
	reg             *ir.LoopRegion
	alloc           *ir.AllocResult
	ref             *a64OptLoopRef
	preFail         arm64.Label
	preFailBlock    arm64.Label
	hasPreFailBlock bool
	preFailBlockAll bool
	seqNeedGrow     arm64.Label
	seqAppendActive bool
	tailPeelActive  bool
	deopt           arm64.Label
	pollLbl         arm64.Label

	cntVal   ir.ValID
	stepVal  ir.ValID
	idxVar   int // index into reg.Vars of IsForIdx var (-1 for LoopWhile)
	fusedLoc map[ir.ValID]ir.RegLoc
}

func (c *a64Baseline) emitAllOptLoops() {
	for _, ref := range c.optLoops {
		e := &a64OptEmit{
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

func (e *a64OptEmit) spillOff(slot int8) int32 {
	if slot < 0 || slot >= a64OptMaxSpills {
		panic("jit/arm64: invalid optSpill slot")
	}
	return jitCtxOptSpill + int32(slot)*8
}

func (e *a64OptEmit) loadG(loc ir.RegLoc, scratch arm64.Reg) arm64.Reg {
	if loc.Phys >= 0 {
		return a64OptGPRs[loc.Phys]
	}
	e.a.LDR(scratch, a64Ctx, e.spillOff(loc.Spill))
	return scratch
}

func (e *a64OptEmit) dstG(loc ir.RegLoc, scratch arm64.Reg) arm64.Reg {
	if loc.Phys >= 0 {
		return a64OptGPRs[loc.Phys]
	}
	return scratch
}

func (e *a64OptEmit) storeG(loc ir.RegLoc, src arm64.Reg) {
	if loc.Phys >= 0 {
		dst := a64OptGPRs[loc.Phys]
		if dst != src {
			e.a.MOV(dst, src)
		}
		return
	}
	e.a.STR(src, a64Ctx, e.spillOff(loc.Spill))
}

func (e *a64OptEmit) loadF(loc ir.RegLoc, scratch arm64.FReg) arm64.FReg {
	if loc.Phys >= 0 {
		return a64OptFPs[loc.Phys]
	}
	e.a.LDRD(scratch, a64Ctx, e.spillOff(loc.Spill))
	return scratch
}

func (e *a64OptEmit) dstF(loc ir.RegLoc, scratch arm64.FReg) arm64.FReg {
	if loc.Phys >= 0 {
		return a64OptFPs[loc.Phys]
	}
	return scratch
}

func (e *a64OptEmit) storeF(loc ir.RegLoc, src arm64.FReg) {
	if loc.Phys >= 0 {
		dst := a64OptFPs[loc.Phys]
		if dst != src {
			e.a.FMOV(dst, src)
		}
		return
	}
	e.a.STRD(src, a64Ctx, e.spillOff(loc.Spill))
}

func (e *a64OptEmit) emit() {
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

func (e *a64OptEmit) emitForIntLoop() {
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
	// Perform exact Lua 5.5 integer FORPREP setup, storing R[A..A+2] so any subsequent preheader
	// guard failure can jump directly to baseline BodyPC with zero cleanup.
	e.a.Bind(e.ref.entryLbl)
	useBlockedFor := e.reg.HasInvariantReceiver || hasArrStoreA64(e.reg) || hasGuardShapeA64(e.reg)
	if useBlockedFor {
		e.a.STR(arm64.XZR, a64Ctx, jitCtxBlockedFor)
	}
	e.c.loadReg(a, arm64.X12, arm64.X13)   // init
	e.c.loadReg(a+1, arm64.X14, arm64.X15) // lim
	e.c.loadReg(a+2, arm64.X16, arm64.X17) // step
	e.a.ORR(arm64.X13, arm64.X13, arm64.X15)
	e.a.ORR(arm64.X13, arm64.X13, arm64.X17)
	e.a.CBNZ(arm64.X13, e.ref.baseLbl) // non-int -> baseline OP_FORPREP

	lCommon := e.a.NewLabel()
	if e.reg.HasConstStep && e.reg.ConstStep == 1 {
		e.a.CMPImm(arm64.X16, 1)
		e.a.BCond(arm64.NE, e.ref.baseLbl)
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.GT, e.c.pcLabels[e.reg.ExitPC])
		e.a.SUB(arm64.X13, arm64.X14, arm64.X12)
		e.a.B(lCommon)
	} else if e.reg.HasConstStep && e.reg.ConstStep == -1 {
		e.a.ADDImm(arm64.X15, arm64.X16, 1)
		e.a.CBNZ(arm64.X15, e.ref.baseLbl)
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.LT, e.c.pcLabels[e.reg.ExitPC])
		e.a.SUB(arm64.X13, arm64.X12, arm64.X14)
		e.a.B(lCommon)
	} else {
		e.a.CBZ(arm64.X16, e.ref.baseLbl) // step == 0 -> baseline raises error

		lNeg := e.a.NewLabel()
		lStepNot1 := e.a.NewLabel()
		lStorePrep := e.a.NewLabel()
		e.a.CMPImm(arm64.X16, 0)
		e.a.BCond(arm64.LT, lNeg)
		// step > 0: 0 trips if init > lim
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.GT, e.c.pcLabels[e.reg.ExitPC])
		e.a.SUB(arm64.X13, arm64.X14, arm64.X12) // cnt = uint64(lim - init)
		e.a.CMPImm(arm64.X16, 1)
		e.a.BCond(arm64.NE, lStepNot1)
		e.a.B(lStorePrep)
		e.a.Bind(lStepNot1)
		e.a.UDIV(arm64.X13, arm64.X13, arm64.X16)
		e.a.B(lStorePrep)

		e.a.Bind(lNeg)
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.LT, e.c.pcLabels[e.reg.ExitPC])
		e.a.SUB(arm64.X13, arm64.X12, arm64.X14) // cnt = uint64(init - lim)
		e.a.ADDImm(arm64.X15, arm64.X16, 1)
		e.a.NEG(arm64.X15, arm64.X15)
		e.a.ADDImm(arm64.X15, arm64.X15, 1)
		e.a.UDIV(arm64.X13, arm64.X13, arm64.X15)

		e.a.Bind(lStorePrep)
		// Defer storing R[A..A+2] to lEarlyPreFail/preFail/pollLbl/deopt (dead on normal exit!).
		e.a.B(lCommon)
	}

	// --- OSR Re-entry from baseline OP_FORLOOP backedge (after poll/deopt) ---
	e.a.Bind(e.ref.resumeLbl)
	if useBlockedFor {
		e.a.LDR(arm64.X12, a64Ctx, jitCtxBlockedFor)
		e.a.MOVImm64(arm64.X13, uint64(e.reg.EndPC+1))
		e.a.CMP(arm64.X12, arm64.X13)
		e.a.BCond(arm64.EQ, lBodyFail)
	}
	e.c.loadReg(a, arm64.X13, arm64.X15)   // cnt
	e.c.loadReg(a+1, arm64.X16, arm64.X17) // step
	e.c.loadReg(a+2, arm64.X12, arm64.X14) // idx
	e.a.ORR(arm64.X15, arm64.X15, arm64.X17)
	e.a.ORR(arm64.X15, arm64.X15, arm64.X14)
	e.a.CBNZ(arm64.X15, lBodyFail)
	if e.reg.HasConstStep {
		e.a.MOVImm64(arm64.X14, uint64(e.reg.ConstStep))
		e.a.CMP(arm64.X16, arm64.X14)
		e.a.BCond(arm64.NE, lBodyFail)
	}

	// Common preheader: X13=cnt, X16=step, X12=idx
	e.a.Bind(lCommon)
	// Ensure at least 1 poll unit before entering iteration 1 so pollLbl can never
	// materialize ZeroInit LoopVars before the first iteration executes.
	e.a.CMPImm(a64Poll, 0)
	e.a.BCond(arm64.LE, lEarlyPreFail)
	// Guard cnt < (1<<60) so rem = cnt + 1 never overflows int64.
	e.a.MOVImm64(arm64.X14, uint64(1)<<60)
	e.a.CMP(arm64.X13, arm64.X14)
	e.a.BCond(arm64.HS, lEarlyPreFail)

	// Store cnt (temporarily in LoopCnt loc), step (in LoopStep loc if dynamic), idx (in idxVar loc).
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X13)
	if !e.reg.HasConstStep && e.stepVal != ir.NoVal {
		e.storeG(e.alloc.ValLoc[e.stepVal], arm64.X16)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], arm64.X12)

	// Run all preheader guards, unboxing, array hoisting, and BCE range checks!
	// Note: OpGuardRange sees cnt in LoopCnt loc and init in idxVar loc.
	e.preFailBlock = e.a.NewLabel()
	e.hasPreFailBlock = useBlockedFor
	e.preFailBlockAll = hasArrStoreA64(e.reg)
	e.emitPreheader(e.preFail)
	if e.tailPeelActive {
		tp := e.reg.TailPeelBCE
		startR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
		offR := e.loadG(e.alloc.ValLoc[tp.SubOff], arm64.X13)
		e.a.SUBS(arm64.X12, startR, offR) // X12 = hi = start - off
		e.a.BCond(arm64.VS, e.preFail)
		e.a.CMPImm(arm64.X12, 1)
		e.a.BCond(arm64.LT, e.preFail)
		lenR := e.loadG(e.alloc.LenLoc[tp.ArrVal], arm64.X14)
		e.a.CMP(arm64.X12, lenR)
		e.a.BCond(arm64.GT, e.preFail)
		cntR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X13) // cnt = total_iters - 1 >= 0
		e.a.CMP(cntR, arm64.X12)
		e.a.BCond(arm64.HI, e.preFail) // cnt > hi => lo < 0
		e.a.CSET(arm64.X14, arm64.EQ)  // peelRem = (cnt == hi) ? 1 : 0
		e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+31*8)
	}
	if useBlockedFor && !hasGuardSelfShapeA64(e.reg) {
		e.a.STR(arm64.XZR, a64Ctx, jitCtxBlockedFor)
	}

	// Initialize non-index LoopVars from their preheader InitVal.
	for i, lv := range e.reg.Vars {
		if lv.IsForIdx {
			continue
		}
		e.copyValToLoc(lv.InitVal, e.alloc.VarLoc[i], lv.Type.IsFPReg())
	}

	// Convert cnt -> rem = cnt + 1 (total remaining iterations >= 1) in LoopCnt loc.
	remReg := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.ADDImm(remReg, remReg, 1)
	skipIter1Mat := e.reg.HasNumFloatInit || hasZeroInitVarA64(e.reg)
	if skipIter1Mat && e.tailPeelActive {
		e.a.STR(remReg, a64Ctx, jitCtxOptInitRem)
	}
	if e.seqAppendActive {
		// Cap rem to capAvail (optSpill[31]); stash excess in optSpill[31] for Tier-1 grow step.
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8)
		e.a.MOVImm32(arm64.X14, 0)
		lNoCap := e.a.NewLabel()
		e.a.CMP(remReg, arm64.X13)
		e.a.BCond(arm64.LS, lNoCap)
		e.a.SUB(arm64.X14, remReg, arm64.X13)
		e.a.MOV(remReg, arm64.X13)
		e.a.Bind(lNoCap)
		e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+31*8)
	} else if e.tailPeelActive {
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8)
		e.a.SUB(remReg, remReg, arm64.X13)
	}
	e.storeG(e.alloc.ValLoc[e.cntVal], remReg)
	if skipIter1Mat && !e.tailPeelActive {
		e.a.STR(remReg, a64Ctx, jitCtxOptInitRem)
	}

	// --- Strip-mined Outer Chunk Loop ---
	lChunkTop := e.a.NewLabel()
	lScalarLoop := e.a.NewLabel()
	lChunkDone := e.a.NewLabel()

	e.a.Bind(lChunkTop)
	e.a.CMPImm(a64Poll, 0)
	e.a.BCond(arm64.LE, e.pollLbl)

	if e.reg.HasInnerFor {
		e.a.STR(arm64.XZR, a64Ctx, jitCtxOptOuterRem)
	} else {
		// chunk (X12) = min(rem, a64Poll); outerRem = rem - chunk; a64Poll -= chunk; rem = chunk
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X13)
		e.a.CMP(remR, a64Poll)
		e.a.CSEL(arm64.X12, remR, a64Poll, arm64.LE) // X12 = chunk
		e.a.SUB(arm64.X14, remR, arm64.X12)          // X14 = outerRem
		e.a.STR(arm64.X14, a64Ctx, jitCtxOptOuterRem)
		e.a.SUB(a64Poll, a64Poll, arm64.X12)
		e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	}

	// --- Optional 2-wide NEON SIMD Vector Loop ---
	if e.reg.Alg != nil {
		startLen := e.a.Len()
		switch e.reg.Alg.Kind {
		case ir.AlgR1IntArithRed:
			e.emitAlgR1(e.reg.Alg, lScalarLoop, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR1IntArithRed, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		case ir.AlgR2AffineRecur:
			e.emitAlgR2(e.reg.Alg, lScalarLoop, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR2AffineRecur, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		case ir.AlgR3LinRec2Recur:
			if e.tryEmitAlgR3Subring(e.reg.Alg, lScalarLoop, lChunkDone) {
				if e.c.algSink != nil {
					e.c.algSink.RecordEmit(ir.AlgR3LinRec2Recur, e.a.Len()-startLen, ir.AlgRejectNone)
				}
			} else if e.alloc.UsedSpills <= 19 {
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
			if u := canA64Unroll(e.reg); u > 0 {
				e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
			}
		case ir.AlgR5DenseIntArrRed:
			e.emitAlgR5(e.reg.Alg, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR5DenseIntArrRed, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		case ir.AlgR6PeriodicDeadStore:
			e.emitAlgR6(e.reg.Alg, lScalarLoop)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR6PeriodicDeadStore, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		}
	} else if e.reg.Vec != nil {
		e.emitNEONVecLoop(lScalarLoop, lChunkDone)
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
		needSpills := 25
		if ps.HasSeq2 {
			needSpills = 19
		} else if ps.HasLut || ps.SrcKind == ir.PeriodicSrcArrFloat {
			needSpills = 24
		}
		lenOK := (ps.SrcKind == ir.PeriodicSrcStrByte || e.alloc.LenLoc[ps.SrcVal].Phys >= 0 || e.alloc.LenLoc[ps.SrcVal].Spill >= 0) &&
			(!ps.HasLut || e.alloc.LenLoc[ps.LutVal].Phys >= 0 || e.alloc.LenLoc[ps.LutVal].Spill >= 0) &&
			(!ps.HasSeq2 || ps.Src2Kind == ir.PeriodicSrcStrByte || e.alloc.LenLoc[ps.Src2Val].Phys >= 0 || e.alloc.LenLoc[ps.Src2Val].Spill >= 0)
		if e.alloc.UsedSpills <= needSpills && lenOK {
			startLen := e.a.Len()
			e.emitPeriodicSeq(ps, lScalarLoop, lChunkDone)
			if e.c.algSink != nil {
				e.c.algSink.RecordEmit(ir.AlgR7PeriodicSeqRed, e.a.Len()-startLen, ir.AlgRejectNone)
			}
		} else if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR7PeriodicSeqRed, 0, ir.AlgRejectRegPressure)
		}
	} else if pa := e.reg.PeriodicAdd; pa != nil && e.alloc.ValLoc[pa.ArrVal].Phys >= 0 {
		startLen := e.a.Len()
		e.emitPeriodicAddFArrFast(*pa, lChunkDone)
		if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR4ExactFloatRed, e.a.Len()-startLen, ir.AlgRejectNone)
		}
		if u := canA64Unroll(e.reg); u > 0 {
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
		if u := canA64Unroll(e.reg); u > 0 {
			e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
		}
	} else if e.reg.MetaNewInc != nil {
		startLen := e.a.Len()
		e.emitMetaNewIndexIncFast(e.reg.MetaNewInc, lChunkDone)
		if e.c.algSink != nil {
			e.c.algSink.RecordEmit(ir.AlgR1IntArithRed, e.a.Len()-startLen, ir.AlgRejectNone)
		}
	} else if e.c.algFlags&ir.AlgEnabled != 0 && e.c.algFlags&ir.AlgR3LinRec2 != 0 && e.c.algFlags&ir.AlgDryRun == 0 {
		if shiftV, addV, ok := matchFibRecurrenceA64(e.reg); ok &&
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
		} else if u := canA64Unroll(e.reg); u > 0 {
			e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
		}
	} else if u := canA64Unroll(e.reg); u > 0 {
		e.emitUnrollLoop(u, lScalarLoop, lChunkDone)
	}

	// --- Scalar Optimized Loop Body ---
	e.a.Bind(lScalarLoop)
	blockLabels := make([]arm64.Label, len(e.reg.Blocks))
	for i := range e.reg.Blocks {
		blockLabels[i] = e.a.NewLabel()
	}
	for i, blk := range e.reg.Blocks {
		e.a.Bind(blockLabels[i])
		if i == 2 && e.reg.InnerRowVec != nil {
			e.emitInnerRowVec(e.reg.InnerRowVec, blockLabels[3])
			continue
		}
		if i == 2 && e.reg.InnerGatherDot != nil &&
			e.alloc.VarLoc[e.reg.InnerGatherDot.SumVar].Phys >= 0 {
			e.emitInnerGatherDot(e.reg.InnerGatherDot, blockLabels[3])
			continue
		}
		if i == 2 && e.reg.InnerRowSOR != nil {
			e.emitInnerRowSOR(e.reg.InnerRowSOR, blockLabels[3])
			continue
		}
		cmpIdx, notIdx, invert := findA64FusedCond(blk)
		e.emitBlockInsts(blk, cmpIdx, notIdx)
		e.emitBlockTerm(blk, blockLabels, lScalarLoop, lChunkDone, true, cmpIdx, invert)
	}

	// --- Chunk Done ---
	e.a.Bind(lChunkDone)
	e.a.LDR(arm64.X12, a64Ctx, jitCtxOptOuterRem)
	lFinish := e.a.NewLabel()
	e.a.CBZ(arm64.X12, lFinish)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.B(lChunkTop)

	// Normal loop completion: materialize LiveOut LoopVars -> ExitPC.
	e.a.Bind(lFinish)
	if e.seqAppendActive || e.tailPeelActive {
		if e.seqAppendActive {
			e.emitSeqAppendCommitLen()
		}
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+31*8)
		lRemAllDone := e.a.NewLabel()
		e.a.CBZ(arm64.X12, lRemAllDone)
		e.a.SUBImm(arm64.X12, arm64.X12, 1)
		e.c.storeReg(a, arm64.X12, arm64.XZR)
		e.emitStoreForStepAndIdx(a)
		e.emitMaterializeVars(false)
		e.a.B(e.c.pcLabels[e.reg.BodyPC])
		e.a.Bind(lRemAllDone)
	}
	e.emitMaterializeVars(true)
	e.a.B(e.c.pcLabels[e.reg.ExitPC])

	// Poll safepoint: rem is total remaining (>=1), idx is next iteration's idx.
	e.a.Bind(e.pollLbl)
	if e.seqAppendActive {
		e.emitSeqAppendCommitLen()
	}
	remP := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if e.seqAppendActive || e.tailPeelActive {
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8)
		e.a.ADD(arm64.X12, remP, arm64.X13)
		e.a.SUBImm(arm64.X12, arm64.X12, 1)
	} else {
		e.a.SUBImm(arm64.X12, remP, 1) // R[A] = rem - 1
	}
	e.c.storeReg(a, arm64.X12, arm64.XZR)
	e.emitStoreForStepAndIdx(a)
	e.emitMaterializeVars(false)
	e.a.B(e.c.poll(e.reg.BodyPC))

	// Mid-loop deopt (guaranteed before any mutation in current iteration!):
	// totalRem = rem + outerRem; replay iteration cleanly in baseline at BodyPC.
	e.a.Bind(e.deopt)
	if e.seqAppendActive {
		e.emitSeqAppendCommitLen()
	}
	if useBlockedFor {
		if hasGuardSelfShapeA64(e.reg) {
			lStrikeDone := e.a.NewLabel()
			lDoBlock := e.a.NewLabel()
			e.a.LDR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.MOVImm64(arm64.X13, ^uint64(1)) // -2
			e.a.CMP(arm64.X12, arm64.X13)
			e.a.BCond(arm64.LE, lDoBlock)
			e.a.SUBImm(arm64.X12, arm64.X12, 1)
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.B(lStrikeDone)
			e.a.Bind(lDoBlock)
			e.a.MOVImm64(arm64.X12, uint64(e.reg.EndPC+1))
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.Bind(lStrikeDone)
		} else {
			e.a.MOVImm64(arm64.X12, uint64(e.reg.EndPC+1))
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
		}
	}
	remD := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
	e.a.ADD(arm64.X12, remD, arm64.X13)
	if e.seqAppendActive || e.tailPeelActive {
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8)
		e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
	}
	if skipIter1Mat {
		lDoMat := e.a.NewLabel()
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptInitRem)
		e.a.CMP(arm64.X12, arm64.X13)
		e.a.BCond(arm64.NE, lDoMat)
		e.a.SUBImm(arm64.X12, arm64.X12, 1)
		e.c.storeReg(a, arm64.X12, arm64.XZR)
		e.emitStoreForStepAndIdx(a)
		e.a.B(e.c.pcLabels[e.reg.BodyPC])
		e.a.Bind(lDoMat)
	}
	e.a.SUBImm(arm64.X12, arm64.X12, 1)
	e.c.storeReg(a, arm64.X12, arm64.XZR)
	e.emitStoreForStepAndIdx(a)
	e.emitMaterializeVars(false)
	e.a.B(e.c.pcLabels[e.reg.BodyPC])

	e.a.Bind(lEarlyPreFail)
	e.c.storeReg(a, arm64.X13, arm64.XZR)
	e.c.storeReg(a+1, arm64.X16, arm64.XZR)
	e.c.storeReg(a+2, arm64.X12, arm64.XZR)
	e.a.B(lBodyFail)

	e.a.Bind(e.seqNeedGrow)
	cntNG := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.c.storeReg(a, cntNG, arm64.XZR)
	e.emitStoreForStepAndIdx(a)
	e.a.B(lBodyFail)

	e.a.Bind(e.preFailBlock)
	if useBlockedFor {
		if hasGuardSelfShapeA64(e.reg) {
			lStrikeDone := e.a.NewLabel()
			lDoBlock := e.a.NewLabel()
			e.a.LDR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.MOVImm64(arm64.X13, ^uint64(2)) // -3
			e.a.CMP(arm64.X12, arm64.X13)
			e.a.BCond(arm64.LE, lDoBlock)
			e.a.SUBImm(arm64.X12, arm64.X12, 1)
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.B(lStrikeDone)
			e.a.Bind(lDoBlock)
			e.a.MOVImm64(arm64.X12, uint64(e.reg.EndPC+1))
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.Bind(lStrikeDone)
		} else {
			lFirstStrike := e.a.NewLabel()
			e.a.LDR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.CBZ(arm64.X12, lFirstStrike)
			e.a.MOVImm64(arm64.X12, uint64(e.reg.EndPC+1))
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
			e.a.B(e.preFail)
			e.a.Bind(lFirstStrike)
			e.a.MOVImm64(arm64.X12, uint64(-int64(e.reg.EndPC+1)))
			e.a.STR(arm64.X12, a64Ctx, jitCtxBlockedFor)
		}
	}
	e.a.Bind(e.preFail)
	cntPF := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.c.storeReg(a, cntPF, arm64.XZR)
	e.emitStoreForStepAndIdx(a)
	e.a.B(lBodyFail)
}

func (e *a64OptEmit) emitStoreForStepAndIdx(forBase int) {
	if e.reg.HasConstStep {
		e.a.MOVImm64(arm64.X13, uint64(e.reg.ConstStep))
	} else {
		e.a.MOV(arm64.X13, e.loadG(e.alloc.ValLoc[e.stepVal], arm64.X13))
	}
	e.c.storeReg(forBase+1, arm64.X13, arm64.XZR)
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X14)
	e.c.storeReg(forBase+2, idxR, arm64.XZR)
}

func (e *a64OptEmit) emitWhileLoop() {
	e.preFail = e.ref.baseLbl
	e.deopt = e.a.NewLabel()
	e.pollLbl = e.a.NewLabel()

	e.a.Bind(e.ref.entryLbl)
	e.emitPreheader(e.preFail)
	for i, lv := range e.reg.Vars {
		e.copyValToLoc(lv.InitVal, e.alloc.VarLoc[i], lv.Type.IsFPReg())
	}
	hasZI := hasZeroInitVarA64(e.reg)
	if hasZI {
		e.a.MOVZ(arm64.X12, 1, 0)
		e.a.STR(arm64.X12, a64Ctx, jitCtxOptInitRem)
	}

	blockLabels := make([]arm64.Label, len(e.reg.Blocks))
	for i := range e.reg.Blocks {
		blockLabels[i] = e.a.NewLabel()
	}
	lBack := e.a.NewLabel()

	for i, blk := range e.reg.Blocks {
		e.a.Bind(blockLabels[i])
		cmpIdx, notIdx, invert := findA64FusedCond(blk)
		if blk.InnerCopy != nil {
			ic := blk.InnerCopy
			srcR := e.loadG(e.alloc.ValLoc[ic.SrcArr], arm64.X12)
			if srcR != arm64.X12 {
				e.a.MOV(arm64.X12, srcR)
			}
			dstR := e.loadG(e.alloc.ValLoc[ic.DstArr], arm64.X13)
			if dstR != arm64.X13 {
				e.a.MOV(arm64.X13, dstR)
			}
			idxR := e.loadG(e.alloc.VarLoc[ic.IdxVar], arm64.X14)
			e.a.SUBImm(arm64.X14, idxR, 1)
			e.a.ADDShift(arm64.X13, arm64.X13, arm64.X14, arm64.ShiftLSL, 3)
			e.a.ADDShift(arm64.X12, arm64.X12, arm64.X14, arm64.ShiftLSL, 3)
			if ic.SrcOff == 1 {
				e.a.ADDImm(arm64.X12, arm64.X12, 8)
			}
			cntR := e.loadG(e.alloc.VarLoc[ic.CntVar], arm64.X15)
			if cntR != arm64.X15 {
				e.a.MOV(arm64.X15, cntR)
			}
			lVec := e.a.NewLabel()
			lTail := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPImm(arm64.X15, 1)
			e.a.BCond(arm64.LT, lTail)
			e.a.Bind(lVec)
			e.a.LDP(arm64.X16, arm64.X17, arm64.X12, 0)
			e.a.STP(arm64.X16, arm64.X17, arm64.X13, 0)
			e.a.ADDImm(arm64.X12, arm64.X12, 16)
			e.a.ADDImm(arm64.X13, arm64.X13, 16)
			e.a.SUBImm(arm64.X15, arm64.X15, 2)
			e.a.CMPImm(arm64.X15, 1)
			e.a.BCond(arm64.GE, lVec)
			e.a.Bind(lTail)
			e.a.CMPImm(arm64.X15, 0)
			e.a.BCond(arm64.LT, lDone)
			e.a.LDR(arm64.X16, arm64.X12, 0)
			e.a.STR(arm64.X16, arm64.X13, 0)
			e.a.Bind(lDone)
			e.a.B(blockLabels[ic.AfterBlk])
			continue
		}
		e.emitBlockInsts(blk, cmpIdx, notIdx)
		e.emitBlockTerm(blk, blockLabels, lBack, lBack, false, cmpIdx, invert)
	}

	e.a.Bind(lBack)
	if hasZI {
		e.a.STR(arm64.XZR, a64Ctx, jitCtxOptInitRem)
	}
	e.a.SUBSImm(a64Poll, a64Poll, 1)
	e.a.BCond(arm64.LE, e.pollLbl)
	e.a.B(blockLabels[0])

	e.a.Bind(e.pollLbl)
	e.emitMaterializeVars(false)
	e.a.B(e.c.poll(e.reg.EntryPC))

	e.a.Bind(e.deopt)
	if hasZI {
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptInitRem)
		e.a.CBNZ(arm64.X12, e.ref.baseLbl)
	}
	e.emitMaterializeVars(false)
	e.a.B(e.ref.baseLbl)
}

func (e *a64OptEmit) emitMaterializeVars(onlyLiveOut bool) {
	for i, lv := range e.reg.Vars {
		if lv.IsClosedUV {
			if !lv.Written {
				continue
			}
			uvR := e.loadG(e.alloc.ValLoc[lv.ClosedUV], arm64.X12)
			vR := e.loadG(e.alloc.VarLoc[i], arm64.X13)
			e.a.STR(vR, uvR, 0)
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
			r := e.loadG(loc, arm64.X12)
			e.c.storeReg(int(lv.Slot), r, arm64.XZR)
		case ir.TFloat:
			f := e.loadF(loc, arm64.D24)
			e.a.FMOVToG(arm64.X12, f)
			e.a.MOVZ(arm64.X13, uint16(tagFloat), 0)
			e.c.storeReg(int(lv.Slot), arm64.X12, arm64.X13)
		case ir.TBool:
			r := e.loadG(loc, arm64.X12)
			e.a.ADDImm(arm64.X13, r, uint32(tagFalse))
			e.c.storeReg(int(lv.Slot), arm64.XZR, arm64.X13)
		case ir.TTable:
			r := e.loadG(loc, arm64.X12)
			if lv.ZeroInit {
				lSkipTbl := e.a.NewLabel()
				e.a.CBZ(r, lSkipTbl)
				e.a.LDRW(arm64.X12, r, jitTblSelf)
				e.a.MOVZ(arm64.X13, uint16(tagTable), 0)
				e.c.storeReg(int(lv.Slot), arm64.X12, arm64.X13)
				e.a.Bind(lSkipTbl)
			} else {
				e.a.LDRW(arm64.X12, r, jitTblSelf)
				e.a.MOVZ(arm64.X13, uint16(tagTable), 0)
				e.c.storeReg(int(lv.Slot), arm64.X12, arm64.X13)
			}
		}
	}
}

func (e *a64OptEmit) copyValToLoc(srcID ir.ValID, dst ir.RegLoc, isFP bool) {
	src := e.alloc.ValLoc[srcID]
	if src == dst {
		return
	}
	if isFP {
		f := e.loadF(src, arm64.D24)
		e.storeF(dst, f)
	} else {
		r := e.loadG(src, arm64.X12)
		e.storeG(dst, r)
	}
}

// --- Preheader Guards & Hoisting ---

func (e *a64OptEmit) emitGuardMetaIndexCore(tblR arm64.Reg, shapeRef uint32, icSlot, polyIdx, slot int32, protoIdx uint32, fail arm64.Label) {
	_ = shapeRef
	e.a.LDRB(arm64.X13, tblR, jitTblFlags)
	e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, fail)
	e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
	e.a.CBZ(arm64.X13, fail)
	if slot >= 0 {
		e.a.LDRW(arm64.X13, tblR, jitTblSlotsLen)
		e.a.MOVImm32(arm64.X14, uint32(slot))
		e.a.CMPW(arm64.X14, arm64.X13)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X13, lExt)
		e.a.ADDImm(arm64.X13, tblR, uint32(jitTblInlineSlots))
		e.a.B(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
		e.a.Bind(lBase)
		off := slot * 16
		if off <= 504 {
			e.a.LDR(arm64.X14, arm64.X13, off+jitValTag)
		} else {
			e.a.ADDImm(arm64.X13, arm64.X13, uint32(off))
			e.a.LDR(arm64.X14, arm64.X13, jitValTag)
		}
		e.a.CMPImm(arm64.X14, uint32(tagNil))
		e.a.BCond(arm64.NE, fail)
	}
	e.a.LDR(arm64.X13, a64Ctx, jitCtxCurBP)
	e.a.LDR(arm64.X13, arm64.X13, jitBPIC)
	e.a.MOVImm64(arm64.X14, uint64(int64(icSlot)*int64(jitICSize)))
	e.a.ADD(arm64.X13, arm64.X13, arm64.X14)
	if polyIdx < 0 {
		e.a.LDRB(arm64.X14, arm64.X13, jitICKind)
		e.a.CMPImm(arm64.X14, uint32(icMetaIndex))
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X14, arm64.X13, jitICShapeRef)
		e.a.LDRW(arm64.X15, tblR, jitTblShapeRef)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X14, arm64.X13, jitICSlot)
		e.a.MOVImm32(arm64.X15, uint32(slot))
		e.a.CMPW(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, fail)
		e.a.LDR(arm64.X14, arm64.X13, jitICEpoch)
		e.a.LDR(arm64.X15, a64Ctx, jitCtxProtoEpoch)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, fail)
		e.a.LDP(arm64.X13, arm64.X14, arm64.X13, jitICVal)
	} else {
		e.a.LDRB(arm64.X14, arm64.X13, jitICPolyCount)
		e.a.CMPImm(arm64.X14, uint32(polyIdx))
		e.a.BCond(arm64.LS, fail)
		e.a.LDRW(arm64.X13, arm64.X13, jitICPolyRef)
		e.a.CBZ(arm64.X13, fail)
		e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
		e.a.MOVImm64(arm64.X14, uint64(int64(polyIdx)*int64(jitPolySize)))
		e.a.ADD(arm64.X13, arm64.X13, arm64.X14)
		e.a.LDRB(arm64.X14, arm64.X13, jitPolyKind)
		e.a.CMPImm(arm64.X14, uint32(icMetaIndex))
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X14, arm64.X13, jitPolyShapeRef)
		e.a.LDRW(arm64.X15, tblR, jitTblShapeRef)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X14, arm64.X13, jitPolySlot)
		e.a.MOVImm32(arm64.X15, uint32(slot))
		e.a.CMPW(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, fail)
		e.a.LDR(arm64.X14, arm64.X13, jitPolyEpoch)
		e.a.LDR(arm64.X15, a64Ctx, jitCtxProtoEpoch)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, fail)
		e.a.LDP(arm64.X13, arm64.X14, arm64.X13, jitPolyVal)
	}
	e.a.CMPImm(arm64.X14, uint32(tagClosure))
	e.a.BCond(arm64.NE, fail)
	e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRW(arm64.X13, arm64.X13, jitClProtoIdx)
	e.a.MOVImm32(arm64.X14, protoIdx)
	e.a.CMP(arm64.X13, arm64.X14)
	e.a.BCond(arm64.NE, fail)
}

func (e *a64OptEmit) emitLoadProtoField(tblR arm64.Reg, loc ir.RegLoc, hasLoc bool, icSlot, constIdx int32, wantFloat, allowWiden bool, fail arm64.Label) {
	lProxyWalk := e.a.NewLabel()
	lCheckVal := e.a.NewLabel()
	lDone := e.a.NewLabel()

	// Save *Table in optVecTmp so fast path and proxy fallback can freely use X12..X17.
	e.a.STR(tblR, a64Ctx, jitCtxOptVecTmp)

	// Fast path: check warmed icProtoVal in bp.ic[icSlot].
	e.a.LDR(arm64.X13, a64Ctx, jitCtxCurBP)
	e.a.LDR(arm64.X13, arm64.X13, jitBPIC)
	e.a.MOVImm64(arm64.X14, uint64(int64(icSlot)*int64(jitICSize)))
	e.a.ADD(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRB(arm64.X14, arm64.X13, jitICKind)
	e.a.CMPImm(arm64.X14, uint32(icProtoVal))
	e.a.BCond(arm64.NE, lProxyWalk)
	e.a.LDRW(arm64.X14, tblR, jitTblShapeRef)
	e.a.LDRW(arm64.X15, arm64.X13, jitICShapeRef)
	e.a.CMPW(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, lProxyWalk)
	lEpochOK := e.a.NewLabel()
	e.a.LDRB(arm64.X14, arm64.X13, jitICNoMeta)
	e.a.CBNZ(arm64.X14, lEpochOK)
	e.a.LDR(arm64.X14, arm64.X13, jitICEpoch)
	e.a.LDR(arm64.X15, a64Ctx, jitCtxProtoEpoch)
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, lProxyWalk)
	e.a.Bind(lEpochOK)
	e.a.LDP(arm64.X13, arm64.X14, arm64.X13, jitICVal) // X13=bits, X14=tag
	e.a.B(lCheckVal)

	// Fallback: dynamic unpoisoned metaProxy walk (handles fresh proto tables across calls).
	e.a.Bind(lProxyWalk)
	if constIdx < 0 || e.alloc.UsedSpills > 30 {
		e.a.B(fail)
	} else {
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptVecTmp) // X12 = *Table (receiver)
		e.a.LDRB(arm64.X13, arm64.X12, jitTblFlags)
		e.a.MOVZ(arm64.X14, uint16((1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagHashBit)), 0)
		e.a.TST(arm64.X13, arm64.X14)
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X13, arm64.X12, jitTblMetaRef)
		e.a.CBZ(arm64.X13, fail)
		e.a.LDRW(arm64.X13, arm64.X12, jitTblShapeRef)
		e.a.CBZ(arm64.X13, fail)
		e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14) // X13 = *Shape (receiver)
		e.a.LDRB(arm64.X14, arm64.X13, jitShapeFlags)
		e.a.MOVZ(arm64.X15, uint16(shapeFlagMetaProxy|shapeFlagMetaProxyPoisoned), 0)
		e.a.AND(arm64.X14, arm64.X14, arm64.X15)
		e.a.CMPImm(arm64.X14, uint32(shapeFlagMetaProxy))
		e.a.BCond(arm64.NE, fail)
		// Save protoRef = sh.metaRef in optSpill[30].
		e.a.LDRW(arm64.X14, arm64.X13, jitShapeMetaRef)
		e.a.CBZ(arm64.X14, fail)
		e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+30*8)

		// Load key = consts[constIdx] into X14=bits, X15=tag.
		e.a.LDR(arm64.X14, a64Ctx, jitCtxConsts)
		e.a.MOVImm64(arm64.X15, uint64(int64(constIdx)*16))
		e.a.ADD(arm64.X14, arm64.X14, arm64.X15)
		e.a.LDP(arm64.X14, arm64.X15, arm64.X14, 0)

		// Verify key is absent (or tagNil) on receiver. Fast skip if receiver shape length == 0.
		lCheckProto := e.a.NewLabel()
		e.a.LDRB(arm64.X16, arm64.X13, jitShapeLength)
		e.a.CBZ(arm64.X16, lCheckProto)

		e.a.LDRW(arm64.X13, arm64.X12, jitTblShapeRef)
		e.a.MOVZ(arm64.X17, 32, 0)
		lOwnWalk := e.a.NewLabel()
		lOwnNext := e.a.NewLabel()
		lOwnFound := e.a.NewLabel()
		e.a.Bind(lOwnWalk)
		e.a.CBZ(arm64.X13, lCheckProto)
		e.a.SUBSImm(arm64.X17, arm64.X17, 1)
		e.a.BCond(arm64.LT, fail)
		e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X16) // X13 = *Shape
		e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValTag)
		e.a.CMP(arm64.X16, arm64.X15)
		e.a.BCond(arm64.NE, lOwnNext)
		e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValBits)
		e.a.CMP(arm64.X16, arm64.X14)
		e.a.BCond(arm64.EQ, lOwnFound)
		e.a.Bind(lOwnNext)
		e.a.LDRW(arm64.X13, arm64.X13, jitShapeParentRef)
		e.a.B(lOwnWalk)
		e.a.Bind(lOwnFound)
		e.a.LDRB(arm64.X16, arm64.X13, jitShapeSlot)
		e.a.CMPImm(arm64.X16, 128)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X17, arm64.X12, jitTblSlotsLen)
		e.a.CMPW(arm64.X16, arm64.X17)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X17, arm64.X12, jitTblStorageRef)
		lOwnExt := e.a.NewLabel()
		lOwnBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X17, lOwnExt)
		e.a.ADDImm(arm64.X13, arm64.X12, uint32(jitTblInlineSlots))
		e.a.B(lOwnBase)
		e.a.Bind(lOwnExt)
		e.c.emitResolveSmall(arm64.X17, arm64.X13, arm64.X17)
		e.a.Bind(lOwnBase)
		e.a.ADDShift(arm64.X13, arm64.X13, arm64.X16, arm64.ShiftLSL, 4)
		e.a.LDR(arm64.X16, arm64.X13, jitValTag)
		e.a.CMPImm(arm64.X16, uint32(tagNil))
		e.a.BCond(arm64.NE, fail)

		// Now resolve proto = *Table(optSpill[30]) and look up constIdx in proto's shape chain.
		// X14=keyBits, X15=keyTag are still live!
		e.a.Bind(lCheckProto)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X16) // X12 = *Table (proto)
		e.a.LDRB(arm64.X13, arm64.X12, jitTblFlags)
		e.a.MOVZ(arm64.X16, uint16(1<<jitTblFlagHashBit), 0)
		e.a.TST(arm64.X13, arm64.X16)
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X13, arm64.X12, jitTblShapeRef)
		e.a.MOVZ(arm64.X17, 32, 0)
		lPWalk := e.a.NewLabel()
		lPNext := e.a.NewLabel()
		lPFound := e.a.NewLabel()
		e.a.Bind(lPWalk)
		e.a.CBZ(arm64.X13, fail)
		e.a.SUBSImm(arm64.X17, arm64.X17, 1)
		e.a.BCond(arm64.LT, fail)
		e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X16) // X13 = *Shape
		e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValTag)
		e.a.CMP(arm64.X16, arm64.X15)
		e.a.BCond(arm64.NE, lPNext)
		e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValBits)
		e.a.CMP(arm64.X16, arm64.X14)
		e.a.BCond(arm64.EQ, lPFound)
		e.a.Bind(lPNext)
		e.a.LDRW(arm64.X13, arm64.X13, jitShapeParentRef)
		e.a.B(lPWalk)
		e.a.Bind(lPFound)
		e.a.LDRB(arm64.X14, arm64.X13, jitShapeSlot)
		e.a.CMPImm(arm64.X14, 128)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X15, arm64.X12, jitTblSlotsLen)
		e.a.CMPW(arm64.X14, arm64.X15)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X15, arm64.X12, jitTblStorageRef)
		lPExt := e.a.NewLabel()
		lPBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X15, lPExt)
		e.a.ADDImm(arm64.X12, arm64.X12, uint32(jitTblInlineSlots))
		e.a.B(lPBase)
		e.a.Bind(lPExt)
		e.c.emitResolveSmall(arm64.X15, arm64.X12, arm64.X16)
		e.a.Bind(lPBase)
		e.a.ADDShift(arm64.X12, arm64.X12, arm64.X14, arm64.ShiftLSL, 4)
		e.a.LDP(arm64.X13, arm64.X14, arm64.X12, 0) // X13=bits, X14=tag
	}

	// lCheckVal: X13=bits, X14=tag
	e.a.Bind(lCheckVal)
	if wantFloat {
		lNotFlt := e.a.NewLabel()
		e.a.CMPImm(arm64.X14, uint32(tagFloat))
		e.a.BCond(arm64.NE, lNotFlt)
		if hasLoc {
			d := e.dstF(loc, arm64.D24)
			e.a.FMOVToF(d, arm64.X13)
			e.storeF(loc, d)
		}
		e.a.B(lDone)
		e.a.Bind(lNotFlt)
		if allowWiden {
			e.a.CMPImm(arm64.X14, uint32(tagInt))
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.SCVTF(d, arm64.X13)
				e.storeF(loc, d)
			}
		} else {
			e.a.B(fail)
		}
	} else {
		e.a.CMPImm(arm64.X14, uint32(tagInt))
		e.a.BCond(arm64.NE, fail)
		if hasLoc {
			e.storeG(loc, arm64.X13)
		}
	}
	e.a.Bind(lDone)
}

func (e *a64OptEmit) emitGuardCalleeClosedInt(clR arm64.Reg, loc ir.RegLoc, hasLoc bool, uvIdx int32, touchedMask uint64, fail arm64.Label) {
	e.a.LDRW(arm64.X13, clR, jitClUpvalsRef)
	e.a.CBZ(arm64.X13, fail)
	e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRW(arm64.X13, arm64.X13, uvIdx*4)
	e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14) // X13 = *Upvalue
	lOpenUV := e.a.NewLabel()
	lHavePtr := e.a.NewLabel()
	e.a.LDRW(arm64.X14, arm64.X13, jitUvOwnerRef)
	e.a.CBNZ(arm64.X14, lOpenUV)
	e.a.ADDImm(arm64.X13, arm64.X13, uint32(jitUvClosed))
	e.a.B(lHavePtr)
	e.a.Bind(lOpenUV)
	e.a.LDRW(arm64.X15, a64Ctx, jitCtxThSelf)
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, fail)
	e.a.LDRW(arm64.X14, arm64.X13, jitUvStackIdx)
	e.a.LDR(arm64.X15, a64Ctx, jitCtxBase)
	lOpenOK := e.a.NewLabel()
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.LO, lOpenOK)
	// Same-frame open upvalue: allow iff slot < 64 and not touched directly by the loop.
	e.a.SUB(arm64.X15, arm64.X14, arm64.X15)
	e.a.CMPImm(arm64.X15, 64)
	e.a.BCond(arm64.HS, fail)
	e.a.MOVImm64(arm64.X12, touchedMask)
	e.a.LSR(arm64.X12, arm64.X12, arm64.X15)
	e.a.LSLImm(arm64.X12, arm64.X12, 63)
	e.a.CBNZ(arm64.X12, fail)
	e.a.Bind(lOpenOK)
	e.a.ADDShift(arm64.X13, a64Stack, arm64.X14, arm64.ShiftLSL, 4)
	e.a.Bind(lHavePtr)
	e.a.LDR(arm64.X14, arm64.X13, 8)
	e.a.CMPImm(arm64.X14, uint32(tagInt))
	e.a.BCond(arm64.NE, fail)
	if hasLoc {
		e.storeG(loc, arm64.X13)
	}
}

func (e *a64OptEmit) emitPreheader(defaultFail arm64.Label) {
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
		case ir.OpLoopCnt, ir.OpLoopStep, ir.OpLoopIdx:
			// Already loaded before emitPreheader.
		case ir.OpConstInt:
			if hasLoc {
				d := e.dstG(loc, arm64.X12)
				e.a.MOVImm64(d, uint64(in.ImmI))
				e.storeG(loc, d)
			}
		case ir.OpConstFloat:
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.MOVImm64(arm64.X12, in.ImmU)
				e.a.FMOVToF(d, arm64.X12)
				e.storeF(loc, d)
			}
		case ir.OpConstBool:
			if hasLoc {
				d := e.dstG(loc, arm64.X12)
				e.a.MOVZ(d, uint16(in.ImmI), 0)
				e.storeG(loc, d)
			}
		case ir.OpModI:
			if hasLoc && in.ImmI > 0 {
				l := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
				e.a.MOVImm64(arm64.X13, uint64(in.ImmI))
				e.a.SDIV(arm64.X14, l, arm64.X13)
				e.a.MSUB(arm64.X15, arm64.X14, arm64.X13, l)
				e.a.ADD(arm64.X14, arm64.X15, arm64.X13)
				e.a.CMPImm(arm64.X15, 0)
				d := e.dstG(loc, arm64.X15)
				e.a.CSEL(d, arm64.X14, arm64.X15, arm64.LT)
				e.storeG(loc, d)
			}
		case ir.OpSqrtF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				d := e.dstF(loc, arm64.D26)
				e.a.FSQRT(d, l)
				e.storeF(loc, d)
			}
		case ir.OpIntToFloat:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				d := e.dstF(loc, arm64.D24)
				e.a.SCVTF(d, l)
				e.storeF(loc, d)
			}
		case ir.OpAddI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				d := e.dstG(loc, arm64.X14)
				e.a.ADD(d, l, r)
				e.storeG(loc, d)
			}
		case ir.OpAddIImm:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				e.a.MOVImm64(arm64.X13, uint64(in.ImmI))
				d := e.dstG(loc, arm64.X14)
				e.a.ADD(d, l, arm64.X13)
				e.storeG(loc, d)
			}
		case ir.OpSubI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				d := e.dstG(loc, arm64.X14)
				e.a.SUB(d, l, r)
				e.storeG(loc, d)
			}
		case ir.OpMulI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				d := e.dstG(loc, arm64.X14)
				e.a.MUL(d, l, r)
				e.storeG(loc, d)
			}
		case ir.OpNegI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				d := e.dstG(loc, arm64.X14)
				e.a.NEG(d, l)
				e.storeG(loc, d)
			}
		case ir.OpAndI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				d := e.dstG(loc, arm64.X14)
				e.a.AND(d, l, r)
				e.storeG(loc, d)
			}
		case ir.OpOrI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				d := e.dstG(loc, arm64.X14)
				e.a.ORR(d, l, r)
				e.storeG(loc, d)
			}
		case ir.OpXorI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				d := e.dstG(loc, arm64.X14)
				e.a.EOR(d, l, r)
				e.storeG(loc, d)
			}
		case ir.OpShlI, ir.OpShrI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
				e.emitLuaShift(in.Op == ir.OpShlI, l, r, loc)
			}
		case ir.OpBNotI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				d := e.dstG(loc, arm64.X14)
				e.a.MVN(d, l)
				e.storeG(loc, d)
			}
		case ir.OpSarI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				d := e.dstG(loc, arm64.X14)
				e.a.ASRImm(d, l, uint8(in.ImmI))
				e.storeG(loc, d)
			}
		case ir.OpAbsI:
			if hasLoc {
				l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				d := e.dstG(loc, arm64.X14)
				e.a.CMPImm(l, 0)
				e.a.CNEG(d, l, arm64.LT)
				e.storeG(loc, d)
			}
		case ir.OpAddF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
				d := e.dstF(loc, arm64.D26)
				e.a.FADD(d, l, r)
				e.storeF(loc, d)
			}
		case ir.OpSubF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
				d := e.dstF(loc, arm64.D26)
				e.a.FSUB(d, l, r)
				e.storeF(loc, d)
			}
		case ir.OpMulF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
				d := e.dstF(loc, arm64.D26)
				e.a.FMUL(d, l, r)
				e.storeF(loc, d)
			}
		case ir.OpDivF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
				d := e.dstF(loc, arm64.D26)
				e.a.FDIV(d, l, r)
				e.storeF(loc, d)
			}
		case ir.OpNegF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				d := e.dstF(loc, arm64.D26)
				e.a.FNEG(d, l)
				e.storeF(loc, d)
			}
		case ir.OpAbsF:
			if hasLoc {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				d := e.dstF(loc, arm64.D26)
				e.a.FABS(d, l)
				e.storeF(loc, d)
			}
		case ir.OpGuardSlotTag:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			if in.Type == ir.TFloat {
				e.a.CMPImm(arm64.X14, uint32(tagFloat))
				e.a.BCond(arm64.NE, fail)
			} else {
				e.a.CBNZ(arm64.X14, fail)
			}
		case ir.OpGuardSlotCalleePro:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			e.a.CMPImm(arm64.X14, uint32(tagClosure))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			e.a.LDRW(arm64.X14, arm64.X13, jitClProtoIdx)
			e.a.MOVImm32(arm64.X15, in.AuxU32)
			e.a.CMP(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, fail)
		case ir.OpUnboxInt:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.CBNZ(arm64.X13, fail)
			if hasLoc {
				e.storeG(loc, arm64.X12)
			}
		case ir.OpUnboxFloat:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.CMPImm(arm64.X13, uint32(tagFloat))
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.FMOVToF(d, arm64.X12)
				e.storeF(loc, d)
			}
		case ir.OpUnboxNumFloat:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			lFloat := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CMPImm(arm64.X13, uint32(tagFloat))
			e.a.BCond(arm64.EQ, lFloat)
			e.a.CBNZ(arm64.X13, fail) // not tagInt either
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.SCVTF(d, arm64.X12)
				e.storeF(loc, d)
			}
			e.a.B(lDone)
			e.a.Bind(lFloat)
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.FMOVToF(d, arm64.X12)
				e.storeF(loc, d)
			}
			e.a.Bind(lDone)
		case ir.OpUnboxTable:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.CMPImm(arm64.X13, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				e.c.emitResolveSmall(arm64.X12, arm64.X14, arm64.X15)
				e.storeG(loc, arm64.X14)
			}
		case ir.OpLenTable:
			var tblR arm64.Reg
			if in.NumArgs == 1 {
				tblR = e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X14)
			} else {
				e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
				e.a.CMPImm(arm64.X13, uint32(tagTable))
				e.a.BCond(arm64.NE, fail)
				e.c.emitResolveSmall(arm64.X12, arm64.X14, arm64.X15)
				tblR = arm64.X14
			}
			e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
			e.a.CBNZ(arm64.X13, fail)
			e.a.LDRB(arm64.X13, tblR, jitTblFlags)
			e.c.branchBitSet(arm64.X13, jitTblFlagHashBit, fail)
			e.c.branchBitSet(arm64.X13, jitTblFlagMayHaveNilBit, fail)
			if hasLoc {
				e.a.LDRW(arm64.X12, tblR, jitTblArrLen)
				e.storeG(loc, arm64.X12)
			}
		case ir.OpUnboxBool:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.SUBImm(arm64.X13, arm64.X13, uint32(tagFalse))
			e.a.CMPImm(arm64.X13, 1)
			e.a.BCond(arm64.HI, fail)
			if hasLoc {
				e.storeG(loc, arm64.X13)
			}
		case ir.OpGuardUpvalInt:
			e.emitLoadUpvalPre(int(in.AuxIdx), arm64.X12, arm64.X13, fail)
			e.a.CBNZ(arm64.X13, fail)
			if hasLoc {
				e.storeG(loc, arm64.X12)
			}
		case ir.OpGuardUpvalFlt:
			e.emitLoadUpvalPre(int(in.AuxIdx), arm64.X12, arm64.X13, fail)
			e.a.CMPImm(arm64.X13, uint32(tagFloat))
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.FMOVToF(d, arm64.X12)
				e.storeF(loc, d)
			}
		case ir.OpGuardUpvalSqrt:
			e.emitLoadUpvalPre(int(in.AuxIdx), arm64.X12, arm64.X13, fail)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, a64Ctx, jitCtxSqrtIdx)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardUpvalAbs:
			e.emitLoadUpvalPre(int(in.AuxIdx), arm64.X12, arm64.X13, fail)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, a64Ctx, jitCtxAbsIdx)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardRegSqrt:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, a64Ctx, jitCtxSqrtIdx)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardRegAbs:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, a64Ctx, jitCtxAbsIdx)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardUpvalStrByte, ir.OpGuardUpvalStrSub, ir.OpGuardUpvalPCall, ir.OpGuardUpvalError:
			e.emitLoadUpvalPre(int(in.AuxIdx), arm64.X12, arm64.X13, fail)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			off := jitCtxStrByteIdx
			if in.Op == ir.OpGuardUpvalStrSub {
				off = jitCtxStrSubIdx
			} else if in.Op == ir.OpGuardUpvalPCall {
				off = jitCtxPCallIdx
			} else if in.Op == ir.OpGuardUpvalError {
				off = jitCtxErrorIdx
			}
			e.a.LDRW(arm64.X14, a64Ctx, off)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardTabUpPCall:
			e.emitLoadUpvalPre(int(in.UpvalIdx), arm64.X12, arm64.X13, fail)
			e.a.CMPImm(arm64.X13, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X15, arm64.X14) // X15 = *Table (_ENV)
			e.a.LDR(arm64.X16, a64Ctx, jitCtxIC)
			e.a.CBZ(arm64.X16, fail)
			e.a.MOVImm32(arm64.X12, uint32(in.AuxIdx*jitICSize))
			e.a.ADD(arm64.X16, arm64.X16, arm64.X12)
			e.a.LDRB(arm64.X12, arm64.X16, jitICKind)
			e.a.CMPImm(arm64.X12, uint32(icEnvSlot))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X12, arm64.X16, jitICHolderRef)
			e.a.LDRW(arm64.X13, arm64.X15, jitTblSelf)
			e.a.CMPW(arm64.X12, arm64.X13)
			e.a.BCond(arm64.NE, fail)
			e.a.LDRB(arm64.X12, arm64.X15, jitTblFlags)
			e.a.TSTImm(arm64.X12, 1<<jitTblFlagHashBit)
			e.a.BCond(arm64.EQ, fail)
			e.a.LDRW(arm64.X12, arm64.X15, jitTblStorageRef)
			e.a.CBZ(arm64.X12, fail)
			e.c.branchBitSet(arm64.X12, jitArenaLargeBit, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X15, arm64.X14) // X15 = *tableHash
			e.a.LDR(arm64.X13, arm64.X15, jitThashDictGen)
			e.a.LDR(arm64.X14, arm64.X16, jitICEpoch)
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X12, arm64.X15, jitThashNodesRef)
			e.a.CBZ(arm64.X12, fail)
			e.c.emitResolveFast(arm64.X12, arm64.X15, arm64.X14) // X15 = *hashNode[0]
			e.a.LDRW(arm64.X13, arm64.X16, jitICSlot)
			e.a.ADDShift(arm64.X14, arm64.X13, arm64.X13, arm64.ShiftLSL, 2)
			e.a.ADDShift(arm64.X15, arm64.X15, arm64.X14, arm64.ShiftLSL, 3)
			e.a.LDP(arm64.X12, arm64.X13, arm64.X15, jitHNodeVal)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, a64Ctx, jitCtxPCallIdx)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardRegStrByte, ir.OpGuardRegStrSub, ir.OpGuardRegPCall, ir.OpGuardRegError:
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			off := jitCtxStrByteIdx
			if in.Op == ir.OpGuardRegStrSub {
				off = jitCtxStrSubIdx
			} else if in.Op == ir.OpGuardRegPCall {
				off = jitCtxPCallIdx
			} else if in.Op == ir.OpGuardRegError {
				off = jitCtxErrorIdx
			}
			e.a.LDRW(arm64.X14, a64Ctx, off)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpUnboxStr:
			if in.UpvalIdx >= 0 {
				e.emitLoadUpvalPre(int(in.AuxIdx), arm64.X12, arm64.X13, fail)
			} else {
				e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			}
			e.a.CMPImm(arm64.X13, uint32(tagString))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveFast(arm64.X12, arm64.X12, arm64.X14)
			e.a.LDRB(arm64.X13, arm64.X12, jitStrFlags)
			e.c.branchBitSet(arm64.X13, 1, fail)
			e.storeG(loc, arm64.X12)
		case ir.OpGuardStrLen:
			sR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.LDR(arm64.X13, sR, jitStrLen)
			e.a.CMPImm(arm64.X13, uint32(in.ImmI))
			e.a.BCond(arm64.LT, fail)
		case ir.OpGuardICAddChain:
			if in.AuxIdx < 0 || int(in.AuxIdx) >= len(e.c.bp.icSlots) || e.c.bp.icSlots[in.AuxIdx] < 0 {
				e.a.B(fail)
				break
			}
			if in.ImmI >= 0 && (int(in.ImmI) >= len(e.c.bp.icSlots) || e.c.bp.icSlots[in.ImmI] < 0) {
				e.a.B(fail)
				break
			}
			e.a.LDR(arm64.X13, a64Ctx, jitCtxIC)
			e.a.CBZ(arm64.X13, fail)
			e.a.LDRW(arm64.X12, a64Ctx, jitCtxRootShapeRef)
			checkOne := func(pc, slotIdx int) {
				off := e.c.bp.icSlots[pc] * jitICSize
				e.a.MOVImm32(arm64.X15, uint32(off))
				e.a.ADD(arm64.X15, arm64.X13, arm64.X15)
				e.a.LDRB(arm64.X14, arm64.X15, jitICKind)
				e.a.CMPImm(arm64.X14, uint32(icAddSlot))
				e.a.BCond(arm64.NE, fail)
				e.a.LDRW(arm64.X14, arm64.X15, jitICShapeRef)
				e.a.CMPW(arm64.X12, arm64.X14)
				e.a.BCond(arm64.NE, fail)
				e.a.LDRW(arm64.X14, arm64.X15, jitICSlot)
				e.a.CMPImm(arm64.X14, uint32(slotIdx))
				e.a.BCond(arm64.NE, fail)
				e.a.LDRW(arm64.X12, arm64.X15, jitICTargetShape)
				e.a.CBZ(arm64.X12, fail)
			}
			checkOne(int(in.AuxIdx), 0)
			if in.ImmI >= 0 {
				checkOne(int(in.ImmI), 1)
			}
			e.storeG(loc, arm64.X12)
		case ir.OpGuardCalleePro:
			if in.UpvalIdx >= 0 {
				e.emitLoadUpvalPre(int(in.UpvalIdx), arm64.X12, arm64.X13, fail)
			} else {
				e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			}
			e.a.CMPImm(arm64.X13, uint32(tagClosure))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X14)
			e.a.LDRW(arm64.X13, arm64.X12, jitClProtoIdx)
			e.a.MOVImm32(arm64.X14, in.AuxU32)
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				e.storeG(loc, arm64.X12)
			}
		case ir.OpGuardCalleeUpvalError, ir.OpGuardCalleeTabUpError:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			uvIdx := int32(in.AuxIdx)
			if in.Op == ir.OpGuardCalleeTabUpError {
				uvIdx = int32(in.UpvalIdx)
			}
			e.a.LDRW(arm64.X13, clR, jitClUpvalsRef)
			e.a.CBZ(arm64.X13, fail)
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			e.a.LDRW(arm64.X13, arm64.X13, uvIdx*4)
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14) // X13 = *Upvalue
			lOpenUV := e.a.NewLabel()
			lHavePtr := e.a.NewLabel()
			e.a.LDRW(arm64.X14, arm64.X13, jitUvOwnerRef)
			e.a.CBNZ(arm64.X14, lOpenUV)
			e.a.ADDImm(arm64.X13, arm64.X13, uint32(jitUvClosed))
			e.a.B(lHavePtr)
			e.a.Bind(lOpenUV)
			e.a.LDRW(arm64.X15, a64Ctx, jitCtxThSelf)
			e.a.CMP(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, arm64.X13, jitUvStackIdx)
			e.a.LDR(arm64.X15, a64Ctx, jitCtxBase)
			if in.ImmI >= 0 {
				lOpenOK := e.a.NewLabel()
				e.a.CMP(arm64.X14, arm64.X15)
				e.a.BCond(arm64.LO, lOpenOK)
				e.a.ADDImm(arm64.X15, arm64.X15, uint32(in.ImmI))
				e.a.CMP(arm64.X14, arm64.X15)
				e.a.BCond(arm64.NE, fail)
				e.a.Bind(lOpenOK)
			} else {
				e.a.CMP(arm64.X14, arm64.X15)
				e.a.BCond(arm64.HS, fail)
			}
			e.a.ADDShift(arm64.X13, a64Stack, arm64.X14, arm64.ShiftLSL, 4) // X13 = *Value
			e.a.Bind(lHavePtr)
			if in.Op == ir.OpGuardCalleeUpvalError {
				e.a.LDP(arm64.X12, arm64.X14, arm64.X13, 0)
				e.a.CMPImm(arm64.X14, uint32(tagStaticNative))
				e.a.BCond(arm64.NE, fail)
				e.a.LDRW(arm64.X15, a64Ctx, jitCtxErrorIdx)
				e.a.CBZ(arm64.X15, fail)
				e.a.CMP(arm64.X12, arm64.X15)
				e.a.BCond(arm64.NE, fail)
			} else {
				// X13 = *Value holding callee _ENV table.
				e.a.LDP(arm64.X12, arm64.X14, arm64.X13, 0)
				e.a.CMPImm(arm64.X14, uint32(tagTable))
				e.a.BCond(arm64.NE, fail)
				e.c.emitResolveSmall(arm64.X12, arm64.X15, arm64.X14) // X15 = *Table
				e.a.LDRB(arm64.X12, arm64.X15, jitTblFlags)
				e.a.TSTImm(arm64.X12, 1<<jitTblFlagHashBit)
				e.a.BCond(arm64.EQ, fail)
				e.a.LDRW(arm64.X12, arm64.X15, jitTblStorageRef)
				e.a.CBZ(arm64.X12, fail)
				e.c.branchBitSet(arm64.X12, jitArenaLargeBit, fail)
				e.c.emitResolveSmall(arm64.X12, arm64.X15, arm64.X14) // X15 = *tableHash
				minLsize := uint32(bits.Len32(uint32(in.AuxIdx)))
				if minLsize > 0 {
					e.a.LDRB(arm64.X12, arm64.X15, jitThashLsize)
					e.a.CMPImm(arm64.X12, minLsize)
					e.a.BCond(arm64.LO, fail)
				}
				e.a.LDRW(arm64.X12, arm64.X15, jitThashNodesRef)
				e.a.CBZ(arm64.X12, fail)
				e.c.emitResolveFast(arm64.X12, arm64.X15, arm64.X14) // X15 = &nodes[0]
				if byteOff := int64(in.AuxIdx) * int64(jitHNodeSize); byteOff != 0 {
					e.a.MOVImm64(arm64.X13, uint64(byteOff))
					e.a.ADD(arm64.X15, arm64.X15, arm64.X13)
				}
				e.a.LDP(arm64.X12, arm64.X13, arm64.X15, jitHNodeKey)
				e.a.CMPImm(arm64.X13, uint32(in.ImmU))
				e.a.BCond(arm64.NE, fail)
				e.a.MOVImm32(arm64.X14, in.AuxU32)
				e.a.CMPW(arm64.X12, arm64.X14)
				e.a.BCond(arm64.NE, fail)
				e.a.LDP(arm64.X12, arm64.X13, arm64.X15, jitHNodeVal)
				e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
				e.a.BCond(arm64.NE, fail)
				e.a.LDRW(arm64.X14, a64Ctx, jitCtxErrorIdx)
				e.a.CBZ(arm64.X14, fail)
				e.a.CMP(arm64.X12, arm64.X14)
				e.a.BCond(arm64.NE, fail)
			}
		case ir.OpLoadUniformClosureUV:
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, fail)
			}
			cacheOff := jitCtxOptUVCache0
			if in.AuxIdx == 1 {
				cacheOff = jitCtxOptUVCache1
			}
			e.a.ADDImm(arm64.X15, a64Ctx, uint32(cacheOff))
			e.a.ADDShift(arm64.X15, arm64.X15, arm64.X14, arm64.ShiftLSL, 3)
			d := e.dstG(loc, arm64.X14)
			e.a.LDR(d, arm64.X15, 0)
			e.storeG(loc, d)
		case ir.OpGuardCalleeClosedInt:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.emitGuardCalleeClosedInt(clR, loc, hasLoc, in.AuxIdx, in.ImmU, fail)
		case ir.OpGuardCalleeUpvalArr:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.LDRW(arm64.X13, clR, jitClUpvalsRef)
			e.a.CBZ(arm64.X13, fail)
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			e.a.LDRW(arm64.X13, arm64.X13, int32(in.AuxIdx*4))
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			e.a.LDRW(arm64.X14, arm64.X13, jitUvOwnerRef)
			e.a.CBNZ(arm64.X14, fail)
			e.a.LDP(arm64.X12, arm64.X14, arm64.X13, jitUvClosed)
			e.a.CMPImm(arm64.X14, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X14, arm64.X15)
			e.a.LDRB(arm64.X13, arm64.X14, jitTblArrKind)
			e.a.CMPImm(arm64.X13, uint32(in.Type.ExpectedArrKind()))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X15, arm64.X14, jitTblArrLen)
			e.a.CBZ(arm64.X15, fail)
			e.a.LDRW(arm64.X12, arm64.X14, jitTblArrRef)
			e.a.CBZ(arm64.X12, fail)
			e.c.emitResolveFast(arm64.X12, arm64.X12, arm64.X13)
			if hasLoc {
				e.storeG(loc, arm64.X12)
			}
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, arm64.X15)
			}
		case ir.OpLoadClosedInt:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.LDR(arm64.X13, uvR, 0)
			if hasLoc {
				e.storeG(loc, arm64.X13)
			}
		case ir.OpGuardArrMinLen:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X12)
			e.a.MOVImm64(arm64.X13, uint64(in.ImmI))
			e.a.CMP(lenR, arm64.X13)
			e.a.BCond(arm64.LT, fail)
		case ir.OpGuardArrGenericAllFloat:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X12)
			e.a.MOVImm64(arm64.X13, uint64(in.ImmI))
			e.a.CMP(lenR, arm64.X13)
			e.a.BCond(arm64.LT, fail)
			if in.ImmI > 0 {
				baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X14)
				if baseR != arm64.X14 {
					e.a.MOV(arm64.X14, baseR)
				}
				lChk := e.a.NewLabel()
				e.a.Bind(lChk)
				e.a.LDR(arm64.X15, arm64.X14, jitValTag)
				e.a.CMPImm(arm64.X15, uint32(tagFloat))
				e.a.BCond(arm64.NE, fail)
				e.a.ADDImm(arm64.X14, arm64.X14, 16)
				e.a.SUBSImm(arm64.X13, arm64.X13, 1)
				e.a.BCond(arm64.NE, lChk)
			}
		case ir.OpGuardICCalleeAbs:
			e.a.LDR(arm64.X12, a64Ctx, jitCtxCurBP)
			e.a.LDR(arm64.X12, arm64.X12, jitBPIC)
			e.a.MOVImm64(arm64.X13, uint64(int64(in.AuxIdx)*int64(jitICSize)))
			e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
			e.a.LDRB(arm64.X13, arm64.X12, jitICKind)
			e.a.CMPImm(arm64.X13, uint32(icProtoVal))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X13, arm64.X12, jitICShapeRef)
			e.a.MOVImm32(arm64.X14, uint32(in.ImmI2))
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.NE, fail)
			e.a.LDP(arm64.X13, arm64.X14, arm64.X12, jitICVal)
			e.a.CMPImm(arm64.X14, uint32(tagClosure))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X13, arm64.X12, arm64.X14)
			e.a.LDRW(arm64.X13, arm64.X12, jitClProtoIdx)
			e.a.MOVImm32(arm64.X14, in.AuxU32)
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X13, arm64.X12, jitClUpvalsRef)
			e.a.CBZ(arm64.X13, fail)
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			e.a.LDRW(arm64.X13, arm64.X13, int32(in.ImmI*4))
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			lOpenA := e.a.NewLabel()
			lHaveA := e.a.NewLabel()
			e.a.LDRW(arm64.X14, arm64.X13, jitUvOwnerRef)
			e.a.CBNZ(arm64.X14, lOpenA)
			e.a.LDP(arm64.X12, arm64.X13, arm64.X13, jitUvClosed)
			e.a.B(lHaveA)
			e.a.Bind(lOpenA)
			e.a.LDRW(arm64.X15, a64Ctx, jitCtxThSelf)
			e.a.CMP(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, arm64.X13, jitUvStackIdx)
			e.a.ADDShift(arm64.X13, a64Stack, arm64.X14, arm64.ShiftLSL, 4)
			e.a.LDP(arm64.X12, arm64.X13, arm64.X13, 0)
			e.a.Bind(lHaveA)
			e.a.CMPImm(arm64.X13, uint32(tagStaticNative))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X14, a64Ctx, jitCtxAbsIdx)
			e.a.CBZ(arm64.X14, fail)
			e.a.CMP(arm64.X12, arm64.X14)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardIntRange:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.LDR(arm64.X13, uvR, 0)
			e.a.MOVImm64(arm64.X14, uint64(in.ImmI))
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.LT, fail)
			e.a.MOVImm64(arm64.X14, uint64(in.ImmI2))
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.GT, fail)
		case ir.OpGuardIntLELen:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X13)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X12)
			e.a.CMP(hiR, lenR)
			e.a.BCond(arm64.HI, fail)
		case ir.OpGuardArrUniformClosure:
			if e.alloc.UsedSpills > 28 {
				e.a.B(fail)
				continue
			}
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X13)
			e.a.CBZ(lenR, fail)
			maxLen := in.ImmI2
			if maxLen <= 0 || maxLen > 32 {
				maxLen = 32
			}
			e.a.CMPImm(lenR, uint32(maxLen))
			e.a.BCond(arm64.HI, fail)
			e.a.STR(lenR, a64Ctx, jitCtxOptSpill+31*8) // arrLen
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.STR(baseR, a64Ctx, jitCtxOptSpill+30*8) // arrBase
			e.a.STR(arm64.XZR, a64Ctx, jitCtxOptSpill+29*8) // k = 0
			lUCLoop := e.a.NewLabel()
			e.a.Bind(lUCLoop)
			e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+29*8) // k
			e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8) // arrBase
			e.a.ADDShift(arm64.X12, arm64.X12, arm64.X13, arm64.ShiftLSL, 4)
			e.a.LDP(arm64.X12, arm64.X14, arm64.X12, 0)
			e.a.CMPImm(arm64.X14, uint32(tagClosure))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X14) // X12 = *Closure
			e.a.LDRW(arm64.X13, arm64.X12, jitClProtoIdx)
			e.a.MOVImm32(arm64.X14, in.AuxU32)
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.NE, fail)
			e.a.STR(arm64.X12, a64Ctx, jitCtxOptVecTmp) // save *Closure
			e.emitGuardCalleeClosedInt(arm64.X12, ir.RegLoc{}, false, 0, in.ImmU, fail)
			// X13 = &uv0 Value (tagInt verified); load int64 and store to optUVCache0[k].
			e.a.LDR(arm64.X12, arm64.X13, 0)
			e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+29*8)
			e.a.ADDImm(arm64.X15, a64Ctx, uint32(jitCtxOptUVCache0))
			e.a.ADDShift(arm64.X15, arm64.X15, arm64.X14, arm64.ShiftLSL, 3)
			e.a.STR(arm64.X12, arm64.X15, 0)
			if in.AuxIdx >= 2 {
				e.a.LDR(arm64.X12, a64Ctx, jitCtxOptVecTmp)
				e.emitGuardCalleeClosedInt(arm64.X12, ir.RegLoc{}, false, 1, in.ImmU, fail)
				e.a.LDR(arm64.X12, arm64.X13, 0)
				e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+29*8)
				e.a.ADDImm(arm64.X15, a64Ctx, uint32(jitCtxOptUVCache1))
				e.a.ADDShift(arm64.X15, arm64.X15, arm64.X14, arm64.ShiftLSL, 3)
				e.a.STR(arm64.X12, arm64.X15, 0)
			}
			e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+29*8)
			e.a.ADDImm(arm64.X13, arm64.X13, 1)
			e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+29*8)
			e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+31*8)
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.LO, lUCLoop)
		case ir.OpGuardArrUniformShape:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X13)
			if lenR != arm64.X13 {
				e.a.MOV(arm64.X13, lenR)
			}
			e.a.CBZ(arm64.X13, fail)
			if in.ImmI2 > 0 {
				e.a.MOVImm64(arm64.X14, uint64(in.ImmI2))
				e.a.CMP(arm64.X13, arm64.X14)
				e.a.BCond(arm64.HI, fail)
			}
			if in.ImmI&4 != 0 {
				e.a.CMPImm(arm64.X13, 32)
				e.a.BCond(arm64.HI, fail)
			}
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			if baseR != arm64.X12 {
				e.a.MOV(arm64.X12, baseR)
			}
			lLoop := e.a.NewLabel()
			lExt := e.a.NewLabel()
			lSlots := e.a.NewLabel()
			e.a.Bind(lLoop)
			e.a.LDP(arm64.X14, arm64.X15, arm64.X12, 0)
			e.a.CMPImm(arm64.X15, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X14, arm64.X14, arm64.X15)
			e.a.LDRB(arm64.X15, arm64.X14, jitTblFlags)
			e.c.branchBitSet(arm64.X15, jitTblFlagIsProtoBit, fail)
			if in.ImmI&1 != 0 {
				e.a.LDRW(arm64.X15, arm64.X14, jitTblMetaRef)
				e.a.CBNZ(arm64.X15, fail)
			}
			wantTag := uint32(tagFloat)
			if in.ImmI&2 != 0 {
				wantTag = uint32(tagInt)
			}
			emitCheckMask := func(mask uint64) {
				for s := int32(0); s < 64 && mask != 0; s++ {
					if mask&(1<<uint(s)) != 0 {
						off := s*16 + jitValTag
						if off <= 32760 {
							e.a.LDR(arm64.X15, arm64.X14, off)
						} else {
							e.a.MOVImm32(arm64.X16, uint32(off))
							e.a.LDRReg(arm64.X15, arm64.X14, arm64.X16, false)
						}
						if wantTag == 0 {
							e.a.CBNZ(arm64.X15, fail)
						} else {
							e.a.CMPImm(arm64.X15, wantTag)
							e.a.BCond(arm64.NE, fail)
						}
						mask &^= 1 << uint(s)
					}
				}
			}
			if in.NumArgs == 3 {
				lCheckS2 := e.a.NewLabel()
				lNextElem := e.a.NewLabel()
				e.a.LDRW(arm64.X15, arm64.X14, jitTblShapeRef)
				s1R := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X16)
				e.a.CMPW(arm64.X15, s1R)
				e.a.BCond(arm64.NE, lCheckS2)
				if in.ImmI&8 != 0 {
					e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
					e.a.CBNZ(arm64.X15, fail)
					e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
				} else {
					lE1, lS1 := e.a.NewLabel(), e.a.NewLabel()
					e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
					e.a.CBNZ(arm64.X15, lE1)
					e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
					e.a.B(lS1)
					e.a.Bind(lE1)
					e.c.emitResolveSmall(arm64.X15, arm64.X14, arm64.X16)
					e.a.Bind(lS1)
				}
				emitCheckMask(uint64(uint32(in.ImmU)))
				e.a.B(lNextElem)
				e.a.Bind(lCheckS2)
				s2R := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X16)
				e.a.CMPW(arm64.X15, s2R)
				e.a.BCond(arm64.NE, fail)
				if in.ImmI&8 != 0 {
					e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
					e.a.CBNZ(arm64.X15, fail)
					e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
				} else {
					lE2, lS2 := e.a.NewLabel(), e.a.NewLabel()
					e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
					e.a.CBNZ(arm64.X15, lE2)
					e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
					e.a.B(lS2)
					e.a.Bind(lE2)
					e.c.emitResolveSmall(arm64.X15, arm64.X14, arm64.X16)
					e.a.Bind(lS2)
				}
				emitCheckMask(uint64(uint32(in.ImmU >> 32)))
				e.a.Bind(lNextElem)
				_ = lExt
				_ = lSlots
			} else {
				e.a.LDRW(arm64.X15, arm64.X14, jitTblShapeRef)
				if in.NumArgs == 2 {
					s1R := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X16)
					e.a.CMPW(arm64.X15, s1R)
				} else {
					e.a.MOVImm32(arm64.X16, in.AuxU32)
					e.a.CMP(arm64.X15, arm64.X16)
				}
				e.a.BCond(arm64.NE, fail)
				if in.ImmI&8 != 0 {
					e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
					e.a.CBNZ(arm64.X15, fail)
					e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
					_ = lExt
					_ = lSlots
				} else {
					e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
					e.a.CBNZ(arm64.X15, lExt)
					e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
					e.a.B(lSlots)
					e.a.Bind(lExt)
					e.c.emitResolveSmall(arm64.X15, arm64.X14, arm64.X16)
					e.a.Bind(lSlots)
				}
				emitCheckMask(in.ImmU)
			}
			e.a.ADDImm(arm64.X12, arm64.X12, 16)
			e.a.SUBSImm(arm64.X13, arm64.X13, 1)
			e.a.BCond(arm64.NE, lLoop)
			if in.ImmI&4 != 0 {
				// Pairwise-distinct table element check (len <= 32) so bodies[i] != bodies[j] for i != j.
				lenD := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X13)
				if lenD != arm64.X13 {
					e.a.MOV(arm64.X13, lenD)
				}
				baseD := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				if baseD != arm64.X12 {
					e.a.MOV(arm64.X12, baseD)
				}
				lDistDone := e.a.NewLabel()
				e.a.SUBSImm(arm64.X13, arm64.X13, 1)
				e.a.BCond(arm64.LE, lDistDone)
				lDistOuter := e.a.NewLabel()
				lDistInner := e.a.NewLabel()
				e.a.Bind(lDistOuter)
				e.a.LDR(arm64.X14, arm64.X12, jitValBits)
				e.a.ADDImm(arm64.X15, arm64.X12, 16)
				e.a.MOV(arm64.X16, arm64.X13)
				e.a.Bind(lDistInner)
				e.a.LDR(arm64.X17, arm64.X15, jitValBits)
				e.a.CMP(arm64.X14, arm64.X17)
				e.a.BCond(arm64.EQ, fail)
				e.a.ADDImm(arm64.X15, arm64.X15, 16)
				e.a.SUBSImm(arm64.X16, arm64.X16, 1)
				e.a.BCond(arm64.NE, lDistInner)
				e.a.ADDImm(arm64.X12, arm64.X12, 16)
				e.a.SUBSImm(arm64.X13, arm64.X13, 1)
				e.a.BCond(arm64.NE, lDistOuter)
				e.a.Bind(lDistDone)
			}
		case ir.OpGuardProtoEpoch:
			e.a.LDR(arm64.X12, a64Ctx, jitCtxProtoEpoch)
			e.a.MOVImm64(arm64.X13, in.ImmU)
			e.a.CMP(arm64.X12, arm64.X13)
			e.a.BCond(arm64.NE, fail)
		case ir.OpGuardSelfShape:
			if e.alloc.UsedSpills > 29 {
				e.a.B(fail)
				continue
			}
			lCheckPoly := e.a.NewLabel()
			lFoundShape := e.a.NewLabel()

			e.a.LDR(arm64.X12, a64Ctx, jitCtxCurBP)
			e.a.LDR(arm64.X12, arm64.X12, jitBPIC)
			e.a.MOVImm64(arm64.X13, uint64(int64(in.AuxIdx)*int64(jitICSize)))
			e.a.ADD(arm64.X12, arm64.X12, arm64.X13) // X12 = icPtr
			e.a.LDRB(arm64.X13, arm64.X12, jitICKind)
			e.a.CMPImm(arm64.X13, uint32(icProtoVal))
			e.a.BCond(arm64.NE, lCheckPoly)
			e.a.LDRW(arm64.X13, arm64.X12, jitICShapeRef)
			e.a.CBZ(arm64.X13, lCheckPoly)
			lPrimEpOK := e.a.NewLabel()
			e.a.LDRB(arm64.X14, arm64.X12, jitICNoMeta)
			e.a.CBNZ(arm64.X14, lPrimEpOK)
			e.a.LDR(arm64.X14, arm64.X12, jitICEpoch)
			e.a.LDR(arm64.X15, a64Ctx, jitCtxProtoEpoch)
			e.a.CMP(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, lCheckPoly)
			e.a.Bind(lPrimEpOK)
			e.a.LDP(arm64.X14, arm64.X15, arm64.X12, jitICVal)
			e.a.CMPImm(arm64.X15, uint32(tagClosure))
			e.a.BCond(arm64.NE, lCheckPoly)
			e.c.emitResolveSmall(arm64.X14, arm64.X14, arm64.X15)
			e.a.LDRW(arm64.X14, arm64.X14, jitClProtoIdx)
			e.a.MOVImm32(arm64.X15, in.AuxU32)
			e.a.CMPW(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, lCheckPoly)
			e.a.MOV(arm64.X12, arm64.X13) // X12 = live shapeRef
			e.a.B(lFoundShape)

			e.a.Bind(lCheckPoly)
			e.a.LDRB(arm64.X17, arm64.X12, jitICPolyCount)
			e.a.CBZ(arm64.X17, fail)
			e.a.LDRW(arm64.X12, arm64.X12, jitICPolyRef)
			e.a.CBZ(arm64.X12, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X13) // X12 = polyPtr
			// Scan backwards (polyCount-1 down to 0) so the most recently displaced entry wins!
			e.a.SUBImm(arm64.X13, arm64.X17, 1)
			e.a.MOVImm64(arm64.X14, uint64(jitPolySize))
			e.a.MADD(arm64.X12, arm64.X13, arm64.X14, arm64.X12)
			lPolyLoop := e.a.NewLabel()
			lPolyNext := e.a.NewLabel()
			e.a.Bind(lPolyLoop)
			e.a.LDRB(arm64.X13, arm64.X12, jitPolyKind)
			e.a.CMPImm(arm64.X13, uint32(icProtoVal))
			e.a.BCond(arm64.NE, lPolyNext)
			e.a.LDRW(arm64.X13, arm64.X12, jitPolyShapeRef)
			e.a.CBZ(arm64.X13, lPolyNext)
			lPolyEpOK := e.a.NewLabel()
			e.a.LDRB(arm64.X14, arm64.X12, jitPolyNoMeta)
			e.a.CBNZ(arm64.X14, lPolyEpOK)
			e.a.LDR(arm64.X14, arm64.X12, jitPolyEpoch)
			e.a.LDR(arm64.X15, a64Ctx, jitCtxProtoEpoch)
			e.a.CMP(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, lPolyNext)
			e.a.Bind(lPolyEpOK)
			e.a.LDP(arm64.X14, arm64.X15, arm64.X12, jitPolyVal)
			e.a.CMPImm(arm64.X15, uint32(tagClosure))
			e.a.BCond(arm64.NE, lPolyNext)
			e.c.emitResolveSmall(arm64.X14, arm64.X14, arm64.X15)
			e.a.LDRW(arm64.X14, arm64.X14, jitClProtoIdx)
			e.a.MOVImm32(arm64.X15, in.AuxU32)
			e.a.CMPW(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, lPolyNext)
			e.a.MOV(arm64.X12, arm64.X13) // X12 = live shapeRef
			e.a.B(lFoundShape)
			e.a.Bind(lPolyNext)
			e.a.SUBImm(arm64.X12, arm64.X12, uint32(jitPolySize))
			e.a.SUBSImm(arm64.X17, arm64.X17, 1)
			e.a.BCond(arm64.NE, lPolyLoop)
			e.a.B(fail)

			e.a.Bind(lFoundShape)
			checks := unpackSelfFieldChecks(in.ImmI, in.ImmU)
			if len(checks) > 0 {
				e.a.STR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
				e.a.LDR(arm64.X13, a64Ctx, jitCtxProtos)
				e.a.MOVImm32(arm64.X14, in.AuxU32)
				e.a.ADDShift(arm64.X13, arm64.X13, arm64.X14, arm64.ShiftLSL, 3)
				e.a.LDR(arm64.X13, arm64.X13, 0)
				e.a.LDR(arm64.X13, arm64.X13, jitBPConsts)
				e.a.STR(arm64.X13, a64Ctx, jitCtxOptVecTmp)
				for _, chk := range checks {
					e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+30*8)
					e.a.LDR(arm64.X14, a64Ctx, jitCtxOptVecTmp)
					e.a.MOVImm64(arm64.X15, uint64(int64(chk.constIdx)*16))
					e.a.ADD(arm64.X14, arm64.X14, arm64.X15)
					e.a.LDP(arm64.X14, arm64.X15, arm64.X14, 0)
					e.a.MOVZ(arm64.X17, 32, 0)
					lFWalk := e.a.NewLabel()
					lFNext := e.a.NewLabel()
					lFFound := e.a.NewLabel()
					e.a.Bind(lFWalk)
					e.a.CBZ(arm64.X13, fail)
					e.a.SUBSImm(arm64.X17, arm64.X17, 1)
					e.a.BCond(arm64.LT, fail)
					e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X16)
					e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValTag)
					e.a.CMP(arm64.X16, arm64.X15)
					e.a.BCond(arm64.NE, lFNext)
					e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValBits)
					e.a.CMP(arm64.X16, arm64.X14)
					e.a.BCond(arm64.EQ, lFFound)
					e.a.Bind(lFNext)
					e.a.LDRW(arm64.X13, arm64.X13, jitShapeParentRef)
					e.a.B(lFWalk)
					e.a.Bind(lFFound)
					e.a.LDRB(arm64.X16, arm64.X13, jitShapeSlot)
					e.a.CMPImm(arm64.X16, uint32(chk.slot))
					e.a.BCond(arm64.NE, fail)
				}
				e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
			}
			if hasLoc {
				e.storeG(loc, arm64.X12)
			}
		case ir.OpGuardTableArr:
			if in.UpvalIdx >= 0 {
				e.emitLoadUpvalPre(int(in.UpvalIdx), arm64.X12, arm64.X13, fail)
			} else {
				e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			}
			e.a.CMPImm(arm64.X13, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			e.c.emitResolveSmall(arm64.X12, arm64.X14, arm64.X15) // X14 = *Table
			if e.seqAppendActive && in.ID == e.reg.SeqAppend.ArrVal {
				lKindOK := e.a.NewLabel()
				e.a.LDRB(arm64.X13, arm64.X14, jitTblArrKind)
				e.a.CMPImm(arm64.X13, uint32(in.Type.ExpectedArrKind()))
				e.a.BCond(arm64.EQ, lKindOK)
				e.a.CMPImm(arm64.X13, uint32(arrEmpty))
				e.a.BCond(arm64.EQ, e.seqNeedGrow)
				e.a.B(fail)
				e.a.Bind(lKindOK)
				e.a.LDRW(arm64.X13, arm64.X14, jitTblMetaRef)
				e.a.CBNZ(arm64.X13, fail)
				e.a.LDRB(arm64.X13, arm64.X14, jitTblFlags)
				e.c.branchBitSet(arm64.X13, jitTblFlagHashBit, fail)
				e.a.LDRW(arm64.X12, arm64.X14, jitTblArrRef)
				e.a.CBZ(arm64.X12, e.seqNeedGrow)
				e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+30*8)
				e.c.emitResolveFast(arm64.X12, arm64.X12, arm64.X13) // X12 = arrBase
				if hasLoc {
					e.storeG(loc, arm64.X12)
				}
				e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+30*8)
				initR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
				e.a.MOV(arm64.X12, initR)
				if delta := e.reg.SeqAppend.Delta - 1; delta != 0 {
					e.a.MOVImm64(arm64.X13, uint64(delta))
					e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
				}
				e.a.LDRW(arm64.X15, arm64.X14, jitTblArrLen)
				e.a.CMP(arm64.X12, arm64.X15)
				e.a.BCond(arm64.HI, fail)
				e.a.LDRW(arm64.X13, arm64.X14, jitTblArrCap)
				e.a.CMP(arm64.X12, arm64.X13)
				e.a.BCond(arm64.HS, e.seqNeedGrow)
				e.a.SUB(arm64.X13, arm64.X13, arm64.X12)
				e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8)
				lenLoc := e.alloc.LenLoc[in.ID]
				if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
					e.storeG(lenLoc, arm64.X15)
				}
				continue
			}
			e.a.LDRB(arm64.X13, arm64.X14, jitTblArrKind)
			e.a.CMPImm(arm64.X13, uint32(in.Type.ExpectedArrKind()))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X15, arm64.X14, jitTblArrLen) // X15 = arrLen
			e.a.CBZ(arm64.X15, fail)
			e.a.LDRW(arm64.X12, arm64.X14, jitTblArrRef)
			e.a.CBZ(arm64.X12, fail)
			e.c.emitResolveFast(arm64.X12, arm64.X12, arm64.X13) // X12 = arrBase
			if hasLoc {
				e.storeG(loc, arm64.X12)
			}
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, arm64.X15)
			}
		case ir.OpLoadArrLen:
			// Already stored into LenLoc[in.Args[0]] (which aliases ValLoc[in.ID]) by OpGuardTableArr.
		case ir.OpGuardRange:
			if e.seqAppendActive && in.Args[0] == e.reg.SeqAppend.ArrVal {
				continue
			}
			e.emitGuardRange(in, fail)
		case ir.OpGuardMaskBound:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X12)
			e.a.MOVImm64(arm64.X13, uint64(in.ImmI))
			e.a.CMP(lenR, arm64.X13)
			e.a.BCond(arm64.LE, fail)
		case ir.OpLoadArrTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, fail)
			}
			e.a.ADDShift(arm64.X14, baseR, arm64.X14, arm64.ShiftLSL, 4)
			e.a.LDP(arm64.X15, arm64.X16, arm64.X14, 0)
			e.a.CMPImm(arm64.X16, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				d := e.dstG(loc, arm64.X15)
				e.c.emitResolveSmall(arm64.X15, d, arm64.X16)
				e.storeG(loc, d)
			}
		case ir.OpGuardShapeDyn:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X14)
			e.a.LDRB(arm64.X13, tblR, jitTblFlags)
			e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, fail)
			if in.ImmI != 0 {
				e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
				e.a.CBNZ(arm64.X13, fail)
			}
			e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
			e.a.CMPW(arm64.X13, shapeR)
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				d := e.dstG(loc, arm64.X15)
				e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
				lExt := e.a.NewLabel()
				lShapeStore := e.a.NewLabel()
				e.a.CBNZ(arm64.X13, lExt)
				e.a.ADDImm(d, tblR, uint32(jitTblInlineSlots))
				e.a.B(lShapeStore)
				e.a.Bind(lExt)
				e.c.emitResolveSmall(arm64.X13, d, arm64.X14)
				e.a.Bind(lShapeStore)
				e.storeG(loc, d)
			}
		case ir.OpGuardShape:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			lShapeOK := e.a.NewLabel()
			lShapeDone := e.a.NewLabel()
			e.a.LDRB(arm64.X13, tblR, jitTblFlags)
			e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, fail)
			if in.ImmI != 0 {
				e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
				e.a.CBNZ(arm64.X13, fail)
			}
			e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
			e.a.MOVImm32(arm64.X14, in.AuxU32)
			e.a.CMP(arm64.X13, arm64.X14)
			if in.ImmI2 != 0 {
				e.a.BCond(arm64.EQ, lShapeOK)
				if hasLoc {
					e.storeG(loc, arm64.XZR)
				}
				e.a.B(lShapeDone)
			} else {
				e.a.BCond(arm64.NE, fail)
			}
			e.a.Bind(lShapeOK)
			if hasLoc {
				d := e.dstG(loc, arm64.X15)
				e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
				lExt := e.a.NewLabel()
				lShapeStore := e.a.NewLabel()
				e.a.CBNZ(arm64.X13, lExt)
				e.a.ADDImm(d, tblR, uint32(jitTblInlineSlots))
				e.a.B(lShapeStore)
				e.a.Bind(lExt)
				e.c.emitResolveSmall(arm64.X13, d, arm64.X14)
				e.a.Bind(lShapeStore)
				e.storeG(loc, d)
			}
			e.a.Bind(lShapeDone)
		case ir.OpLoadSlotFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			if !in.BCE {
				e.a.CMPImm(arm64.X14, uint32(tagFloat))
				e.a.BCond(arm64.NE, fail)
			}
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.FMOVToF(d, arm64.X13)
				e.storeF(loc, d)
			}
		case ir.OpGuardMetaIndexLeaf:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.emitGuardMetaIndexCore(tblR, in.AuxU32, in.AuxIdx, -1, int32(in.ImmI), uint32(in.ImmI2), fail)
			if hasLoc {
				e.a.MOVImm64(arm64.X13, in.ImmU)
				if in.Type == ir.TFloat {
					d := e.dstF(loc, arm64.D24)
					e.a.FMOVToF(d, arm64.X13)
					e.storeF(loc, d)
				} else {
					e.storeG(loc, arm64.X13)
				}
			}
		case ir.OpLoadProtoField:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.emitLoadProtoField(tblR, loc, hasLoc, in.AuxIdx, int32(in.ImmI2-1), in.Type == ir.TFloat, in.ImmI != 0, fail)
		case ir.OpLoadSlotNumFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			lDone := e.a.NewLabel()
			lInt := e.a.NewLabel()
			lPoly := e.a.NewLabel()
			lHaveVal := e.a.NewLabel()
			if in.ImmI2 > 0 && in.NumArgs >= 2 {
				e.a.CBZ(baseR, lPoly)
			}
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			e.a.Bind(lHaveVal)
			e.a.CMPImm(arm64.X14, uint32(tagFloat))
			e.a.BCond(arm64.NE, lInt)
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.FMOVToF(d, arm64.X13)
				e.storeF(loc, d)
			}
			e.a.B(lDone)
			mf, hasMF := e.reg.MetaIdxFallbacks[in.ID]
			lMetaOnly := e.a.NewLabel()
			e.a.Bind(lInt)
			if in.ImmI2 > 0 && in.NumArgs >= 2 && hasMF {
				e.a.CBNZ(arm64.X14, lMetaOnly)
			} else {
				e.a.CBNZ(arm64.X14, fail)
			}
			if hasLoc {
				d := e.dstF(loc, arm64.D24)
				e.a.SCVTF(d, arm64.X13)
				e.storeF(loc, d)
			}
			e.a.B(lDone)
			if in.ImmI2 > 0 && in.NumArgs >= 2 {
				if hasMF {
					e.a.Bind(lMetaOnly)
					tblR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X12)
					e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
					e.a.CBZ(arm64.X13, fail)
					e.emitGuardMetaIndexCore(tblR, mf.ShapeRef, mf.ICSlot, mf.PolyIdx, mf.Slot, mf.ProtoIdx, fail)
					if hasLoc {
						d := e.dstF(loc, arm64.D24)
						e.a.MOVImm64(arm64.X13, mf.ConstBits)
						if mf.IsFloat {
							e.a.FMOVToF(d, arm64.X13)
						} else {
							e.a.SCVTF(d, arm64.X13)
						}
						e.storeF(loc, d)
					}
					e.a.B(lDone)
				}
				e.a.Bind(lPoly)
				constIdx := int32(in.ImmI2 - 1)
				tblR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X12)
				if hasMF {
					lNoMeta := e.a.NewLabel()
					e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
					e.a.CBZ(arm64.X13, lNoMeta)
					e.emitGuardMetaIndexCore(tblR, mf.ShapeRef, mf.ICSlot, mf.PolyIdx, mf.Slot, mf.ProtoIdx, fail)
					if hasLoc {
						d := e.dstF(loc, arm64.D24)
						e.a.MOVImm64(arm64.X13, mf.ConstBits)
						if mf.IsFloat {
							e.a.FMOVToF(d, arm64.X13)
						} else {
							e.a.SCVTF(d, arm64.X13)
						}
						e.storeF(loc, d)
					}
					e.a.B(lDone)
					e.a.Bind(lNoMeta)
				} else {
					e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
					e.a.CBNZ(arm64.X13, fail)
				}
				e.a.STR(tblR, a64Ctx, jitCtxOptVecTmp)
				e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
				e.a.LDR(arm64.X14, a64Ctx, jitCtxConsts)
				e.a.MOVImm64(arm64.X15, uint64(int64(constIdx)*16))
				e.a.ADD(arm64.X14, arm64.X14, arm64.X15)
				e.a.LDP(arm64.X14, arm64.X15, arm64.X14, 0) // X14=keyBits, X15=keyTag
				e.a.MOVZ(arm64.X17, 32, 0)
				lWalk := e.a.NewLabel()
				lNext := e.a.NewLabel()
				lFound := e.a.NewLabel()
				e.a.Bind(lWalk)
				e.a.CBZ(arm64.X13, fail)
				e.a.SUBSImm(arm64.X17, arm64.X17, 1)
				e.a.BCond(arm64.LT, fail)
				e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X16) // X13 = *Shape
				e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValTag)
				e.a.CMP(arm64.X16, arm64.X15)
				e.a.BCond(arm64.NE, lNext)
				e.a.LDR(arm64.X16, arm64.X13, jitShapeKeyVal+jitValBits)
				e.a.CMP(arm64.X16, arm64.X14)
				e.a.BCond(arm64.EQ, lFound)
				e.a.Bind(lNext)
				e.a.LDRW(arm64.X13, arm64.X13, jitShapeParentRef)
				e.a.B(lWalk)
				e.a.Bind(lFound)
				e.a.LDRB(arm64.X14, arm64.X13, jitShapeSlot) // X14 = slot (int8 -> 0..255)
				e.a.CMPImm(arm64.X14, 128)
				e.a.BCond(arm64.HS, fail)
				e.a.LDR(arm64.X12, a64Ctx, jitCtxOptVecTmp) // X12 = *Table
				e.a.LDRW(arm64.X15, arm64.X12, jitTblSlotsLen)
				e.a.CMPW(arm64.X14, arm64.X15)
				e.a.BCond(arm64.HS, fail)
				e.a.LDRW(arm64.X15, arm64.X12, jitTblStorageRef)
				lPExt := e.a.NewLabel()
				lPBase := e.a.NewLabel()
				e.a.CBNZ(arm64.X15, lPExt)
				e.a.ADDImm(arm64.X12, arm64.X12, uint32(jitTblInlineSlots))
				e.a.B(lPBase)
				e.a.Bind(lPExt)
				e.c.emitResolveSmall(arm64.X15, arm64.X12, arm64.X16)
				e.a.Bind(lPBase)
				e.a.ADDShift(arm64.X12, arm64.X12, arm64.X14, arm64.ShiftLSL, 4)
				e.a.LDP(arm64.X13, arm64.X14, arm64.X12, 0)
				e.a.B(lHaveVal)
			}
			e.a.Bind(lDone)
		case ir.OpLoadSlotInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			if !in.BCE {
				e.a.CBNZ(arm64.X14, fail)
			}
			if hasLoc {
				e.storeG(loc, arm64.X13)
			}
		case ir.OpLoadSlotTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			e.a.CMPImm(arm64.X14, uint32(tagTable))
			e.a.BCond(arm64.NE, fail)
			if hasLoc {
				d := e.dstG(loc, arm64.X15)
				e.c.emitResolveSmall(arm64.X13, d, arm64.X14)
				e.storeG(loc, d)
			}
		case ir.OpGuardValArr:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.LDRB(arm64.X13, tblR, jitTblArrKind)
			e.a.CMPImm(arm64.X13, uint32(in.Type.ExpectedArrKind()))
			e.a.BCond(arm64.NE, fail)
			e.a.LDRW(arm64.X15, tblR, jitTblArrLen)
			e.a.CBZ(arm64.X15, fail)
			e.a.LDRW(arm64.X13, tblR, jitTblArrRef)
			e.a.CBZ(arm64.X13, fail)
			if hasLoc {
				d := e.dstG(loc, arm64.X14)
				e.c.emitResolveFast(arm64.X13, d, arm64.X16)
				e.storeG(loc, d)
			}
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, arm64.X15)
			}
		}
	}
}

func (e *a64OptEmit) emitLoadUpvalPre(uvIdx int, bitsReg, tagReg arm64.Reg, fail arm64.Label) {
	e.a.CBZ(a64ClUpvals, fail)
	e.a.LDRW(arm64.X14, a64ClUpvals, int32(uvIdx*4))
	e.c.emitResolveSmall(arm64.X14, arm64.X14, arm64.X15)
	e.a.LDRW(arm64.X15, arm64.X14, jitUvOwnerRef)
	lOpen := e.a.NewLabel()
	lDone := e.a.NewLabel()
	e.a.CBNZ(arm64.X15, lOpen)
	e.a.LDP(bitsReg, tagReg, arm64.X14, jitUvClosed)
	e.a.B(lDone)
	e.a.Bind(lOpen)
	e.a.LDRW(arm64.X16, a64Ctx, jitCtxThSelf)
	e.a.CMP(arm64.X15, arm64.X16)
	e.a.BCond(arm64.NE, fail)
	e.a.LDRW(arm64.X15, arm64.X14, jitUvStackIdx)
	e.a.ADDShift(arm64.X15, a64Stack, arm64.X15, arm64.ShiftLSL, 4)
	e.a.LDP(bitsReg, tagReg, arm64.X15, 0)
	e.a.Bind(lDone)
}

func (e *a64OptEmit) emitSeqAppendCommitLen() {
	e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+30*8)
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
	e.a.MOV(arm64.X12, idxR)
	if delta := e.reg.SeqAppend.Delta - 1; delta != 0 {
		e.a.MOVImm64(arm64.X13, uint64(delta))
		e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
	}
	e.a.LDRW(arm64.X15, arm64.X14, jitTblArrLen)
	e.a.CMP(arm64.X12, arm64.X15)
	lSkip := e.a.NewLabel()
	e.a.BCond(arm64.LS, lSkip)
	e.a.STRW(arm64.X12, arm64.X14, jitTblArrLen)
	e.a.Bind(lSkip)
}

func (e *a64OptEmit) emitGuardRange(in *ir.Inst, fail arm64.Label) {
	// Verify every access `baseOff + (init + k*step) + delta` for 0 <= k <= cnt and
	// minDelta <= delta <= maxDelta lies in [1, arrLen] with zero 64-bit overflow!
	arrLen := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X12)
	if arrLen != arm64.X12 {
		e.a.MOV(arm64.X12, arrLen)
	}
	initR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
	e.a.MOV(arm64.X13, initR)
	if in.NumArgs >= 2 && in.Args[1] != ir.NoVal {
		offR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X14)
		e.a.ADD(arm64.X13, arm64.X13, offR)
	}
	// X14 = firstMin - 1 = (baseOff + init + minDelta - 1)
	// X15 = firstMax - 1 = (baseOff + init + maxDelta - 1)
	e.a.MOVImm64(arm64.X14, uint64(in.ImmI-1))
	e.a.ADD(arm64.X14, arm64.X13, arm64.X14)
	e.a.CMP(arm64.X14, arm64.X12)
	e.a.BCond(arm64.HS, fail) // firstMin < 1 || firstMin > arrLen

	if in.ImmI2 != in.ImmI {
		e.a.MOVImm64(arm64.X15, uint64(in.ImmI2-1))
		e.a.ADD(arm64.X15, arm64.X13, arm64.X15)
		e.a.CMP(arm64.X15, arm64.X12)
		e.a.BCond(arm64.HS, fail)
	} else {
		e.a.MOV(arm64.X15, arm64.X14)
	}

	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X16)
	if e.reg.HasConstStep && e.reg.ConstStep == 1 {
		// Need cnt < arrLen - (firstMax - 1)  <==>  (firstMax - 1) + cnt < arrLen (overflow-free!)
		e.a.SUB(arm64.X17, arm64.X12, arm64.X15) // arrLen - (firstMax-1) >= 1
		e.a.CMP(cntR, arm64.X17)
		e.a.BCond(arm64.HS, fail)
		return
	}
	// General positive/negative step check: require |step| <= 0x7FFFFFFF && cnt <= 0x7FFFFFFF.
	var stepR arm64.Reg
	if e.reg.HasConstStep {
		e.a.MOVImm64(arm64.X17, uint64(e.reg.ConstStep))
		stepR = arm64.X17
	} else {
		stepR = e.loadG(e.alloc.ValLoc[e.stepVal], arm64.X17)
	}
	e.a.MOVImm32(arm64.X13, 0x7FFFFFFF)
	e.a.CMP(cntR, arm64.X13)
	e.a.BCond(arm64.HI, fail)

	lNeg := e.a.NewLabel()
	lDone := e.a.NewLabel()
	e.a.CMPImm(stepR, 0)
	e.a.BCond(arm64.LT, lNeg)
	// step > 0
	e.a.CMP(stepR, arm64.X13)
	e.a.BCond(arm64.HI, fail)
	e.a.MUL(arm64.X13, cntR, stepR)          // span <= 2^62
	e.a.SUB(arm64.X17, arm64.X12, arm64.X15) // arrLen - (firstMax - 1)
	e.a.CMP(arm64.X13, arm64.X17)
	e.a.BCond(arm64.HS, fail)
	e.a.B(lDone)

	e.a.Bind(lNeg)
	e.a.NEG(arm64.X17, stepR)
	e.a.CMP(arm64.X17, arm64.X13)
	e.a.BCond(arm64.HI, fail)
	e.a.MUL(arm64.X13, cntR, arm64.X17) // span <= 2^62
	e.a.CMP(arm64.X13, arm64.X14)       // need span <= firstMin - 1
	e.a.BCond(arm64.HI, fail)
	e.a.Bind(lDone)
}

// --- 2-Wide ARM64 NEON SIMD Main Loop ---

func (e *a64OptEmit) emitNEONVecLoop(lScalar, lChunkDone arm64.Label) {
	plan := e.reg.Vec
	// Need at least 2 iterations in current chunk.
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 2)
	e.a.BCond(arm64.LT, lScalar)

	// Pick free 128-bit NEON registers not used by any pinned FP LoopVar or Preheader value
	// that the scalar tail epilogue still needs!
	usedFP := make(map[arm64.FReg]bool)
	for i, lv := range e.reg.Vars {
		if lv.Type.IsFPReg() && e.alloc.VarLoc[i].Phys >= 0 {
			usedFP[a64OptFPs[e.alloc.VarLoc[i].Phys]] = true
		}
	}
	for i := range e.reg.Preheader {
		loc := e.alloc.ValLoc[e.reg.Preheader[i].ID]
		if loc.IsFP && loc.Phys >= 0 {
			usedFP[a64OptFPs[loc.Phys]] = true
		}
	}
	var freeV []arm64.FReg
	for _, r := range a64AllScratchFPs {
		if !usedFP[r] && r != arm64.D30 && r != arm64.D31 { // reserve D30/D31 as lane-extract/spill scratch
			freeV = append(freeV, r)
		}
	}
	if len(freeV) < plan.NumVRegs || len(plan.Ptrs) > 4 || ((plan.HasIntMul || plan.HasI64ToF64) && len(plan.Ptrs) > 2) {
		// Not enough free NEON regs/ptr regs without clobbering scalar tail -> fall straight to scalar!
		return
	}
	vreg := func(vr int) arm64.FReg { return freeV[vr] }

	// Runtime preheader alias checks: if ANY pair overlaps dangerously, jump to lScalar!
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X17)
	for _, ac := range plan.AliasChecks {
		// p1 (X12) = dstBase + (dstOff + idx + dstDel - 1) * 8
		e.emitVecElemPtr(arm64.X12, ac.DstArr, ac.DstOff, ac.DstDel, idxR, arm64.X15)
		// p2 (X13) = srcBase + (srcOff + idx + srcDel - 1) * 8
		e.emitVecElemPtr(arm64.X13, ac.SrcArr, ac.SrcOff, ac.SrcDel, idxR, arm64.X15)
		lOK := e.a.NewLabel()
		e.a.CMP(arm64.X12, arm64.X13)
		e.a.BCond(arm64.EQ, lOK) // exact same address: elementwise safe!
		remCur := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
		e.a.LSLImm(arm64.X14, remCur, 3) // bytes = rem * 8
		e.a.ADD(arm64.X15, arm64.X12, arm64.X14)
		e.a.CMP(arm64.X15, arm64.X13)
		e.a.BCond(arm64.LS, lOK) // p1 + bytes <= p2
		e.a.ADD(arm64.X15, arm64.X13, arm64.X14)
		e.a.CMP(arm64.X15, arm64.X12)
		e.a.BCond(arm64.LS, lOK) // p2 + bytes <= p1
		e.a.B(lScalar)           // overlap -> run scalar loop!
		e.a.Bind(lOK)
	}

	// Broadcast loop-invariant splats into NEON vector registers.
	for _, sp := range plan.Splats {
		vd := vreg(sp.VReg)
		if sp.IsConst {
			e.a.MOVImm64(arm64.X12, sp.ConstBits)
			e.a.DUP2DGPR(vd, arm64.X12)
			continue
		}
		sloc := e.alloc.ValLoc[sp.ScalarVal]
		if sp.IsFloat {
			sf := e.loadF(sloc, arm64.D31)
			e.a.DUP2DElem0(vd, sf)
		} else {
			sr := e.loadG(sloc, arm64.X12)
			e.a.DUP2DGPR(vd, sr)
		}
	}

	// Zero-init 2-wide int64 vector accumulators.
	for _, acc := range plan.IntAccums {
		e.a.MOVI2DZero(vreg(acc.VReg))
	}

	if plan.UsesInd {
		e.a.FMOVToF(vreg(plan.IndVReg), idxR)
		e.a.ADDImm(arm64.X13, idxR, 1)
		e.a.INSD1(vreg(plan.IndVReg), arm64.X13)
		e.a.MOVZ(arm64.X12, 2, 0)
		e.a.DUP2DGPR(vreg(plan.IndStepVReg), arm64.X12)
	}

	// Initialize up to 4 advancing array pointers in reserved scratch GPRs X12..X15!
	ptrRegs := [4]arm64.Reg{arm64.X12, arm64.X13, arm64.X14, arm64.X15}
	for i, p := range plan.Ptrs {
		e.emitVecElemPtr(ptrRegs[i], p.ArrVal, p.BaseOff, p.Delta, idxR, arm64.X16)
	}

	// pairs (X16) = rem >> 1; doneElems = pairs << 1; rem -= doneElems; idx += doneElems
	remCur := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X17)
	e.a.LSRImm(arm64.X16, remCur, 1)                              // pairs >= 1
	e.a.SUBShift(arm64.X17, remCur, arm64.X16, arm64.ShiftLSL, 1) // tail rem (0 or 1); safe when remCur == X17
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X17)
	// Advance idx by pairs*2 right now so idx is exact after the vector loop!
	idxDst := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X17)
	e.a.ADDShift(idxDst, idxDst, arm64.X16, arm64.ShiftLSL, 1)
	e.storeG(e.alloc.VarLoc[e.idxVar], idxDst)

	lVecDone := e.a.NewLabel()
	if canUnrollVec2xA64(plan) {
		lVec4Loop := e.a.NewLabel()
		lVecTail2 := e.a.NewLabel()
		e.a.CMPImm(arm64.X16, 2)
		e.a.BCond(arm64.LO, lVecTail2)
		e.a.Bind(lVec4Loop)
		for _, disp := range [2]int32{0, 16} {
			for _, vi := range plan.Body {
				switch vi.Op {
				case ir.VLoadF64, ir.VLoadI64:
					e.a.LDRQ(vreg(vi.Dst), ptrRegs[vi.Src1], disp)
				case ir.VStoreF64, ir.VStoreI64:
					e.a.STRQ(vreg(vi.Src2), ptrRegs[vi.Src1], disp)
				case ir.VAddF64:
					e.a.FADD2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VSubF64:
					e.a.FSUB2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VMulF64:
					e.a.FMUL2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VDivF64:
					e.a.FDIV2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VAddI64:
					e.a.ADD2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VSubI64:
					e.a.SUB2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VAndI64:
					e.a.AND16B(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VOrI64:
					e.a.ORR16B(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				case ir.VXorI64:
					e.a.EOR16B(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
				}
			}
		}
		for i := range plan.Ptrs {
			e.a.ADDImm(ptrRegs[i], ptrRegs[i], 32)
		}
		e.a.SUBImm(arm64.X16, arm64.X16, 2)
		e.a.CMPImm(arm64.X16, 2)
		e.a.BCond(arm64.HS, lVec4Loop)
		e.a.Bind(lVecTail2)
		e.a.CBZ(arm64.X16, lVecDone)
	}

	// Tight 2-wide NEON loop!
	lVecLoop := e.a.NewLabel()
	e.a.Bind(lVecLoop)
	for bi := 0; bi < len(plan.Body); bi++ {
		vi := plan.Body[bi]
		// Fuse VMulI64 immediately followed by VI64ToF64 into scalar MUL -> SCVTF (exact 64-bit wraparound).
		if vi.Op == ir.VMulI64 && bi+1 < len(plan.Body) && plan.Body[bi+1].Op == ir.VI64ToF64 &&
			plan.Body[bi+1].Src1 == vi.Dst && (plan.Body[bi+1].Dst == vi.Dst || a64VecRegDeadAfter(plan.Body[bi+2:], vi.Dst)) {
			s1, s2, d2 := vreg(vi.Src1), vreg(vi.Src2), vreg(plan.Body[bi+1].Dst)
			// Lane 1 first into D31 so d2 may alias s1 or s2 safely.
			e.a.UMOVD1(arm64.X14, s1)
			e.a.UMOVD1(arm64.X15, s2)
			e.a.MUL(arm64.X14, arm64.X14, arm64.X15)
			e.a.SCVTF(arm64.D31, arm64.X14)
			// Lane 0 into d2, then insert lane 1.
			e.a.FMOVToG(arm64.X14, s1)
			e.a.FMOVToG(arm64.X15, s2)
			e.a.MUL(arm64.X14, arm64.X14, arm64.X15)
			e.a.SCVTF(d2, arm64.X14)
			e.a.FMOVToG(arm64.X14, arm64.D31)
			e.a.INSD1(d2, arm64.X14)
			bi++
			continue
		}
		switch vi.Op {
		case ir.VLoadF64, ir.VLoadI64:
			e.a.LDRQ(vreg(vi.Dst), ptrRegs[vi.Src1], 0)
		case ir.VStoreF64, ir.VStoreI64:
			e.a.STRQ(vreg(vi.Src2), ptrRegs[vi.Src1], 0)
		case ir.VAddF64:
			e.a.FADD2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VSubF64:
			e.a.FSUB2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VMulF64:
			e.a.FMUL2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VDivF64:
			e.a.FDIV2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VNegF64:
			e.a.FNEG2D(vreg(vi.Dst), vreg(vi.Src1))
		case ir.VSqrtF64:
			e.a.FSQRT2D(vreg(vi.Dst), vreg(vi.Src1))
		case ir.VAbsF64:
			e.a.FABS2D(vreg(vi.Dst), vreg(vi.Src1))
		case ir.VAddI64:
			e.a.ADD2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VSubI64:
			e.a.SUB2D(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VMulI64:
			s1, s2, d := vreg(vi.Src1), vreg(vi.Src2), vreg(vi.Dst)
			e.a.FMOVToG(arm64.X14, s1)
			e.a.FMOVToG(arm64.X15, s2)
			e.a.MUL(arm64.X14, arm64.X14, arm64.X15)
			e.a.UMOVD1(arm64.X15, s1)
			e.a.UMOVD1(arm64.X17, s2)
			e.a.MUL(arm64.X15, arm64.X15, arm64.X17)
			e.a.FMOVToF(d, arm64.X14)
			e.a.INSD1(d, arm64.X15)
		case ir.VI64ToF64:
			e.a.SCVTF2D(vreg(vi.Dst), vreg(vi.Src1))
		case ir.VAndI64:
			e.a.AND16B(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VOrI64:
			e.a.ORR16B(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VXorI64:
			e.a.EOR16B(vreg(vi.Dst), vreg(vi.Src1), vreg(vi.Src2))
		case ir.VAccumF64:
			// Exact left-to-right IEEE-754 order: acc = (acc + lane0) + lane1!
			vloc := e.alloc.VarLoc[vi.VarIdx]
			accF := e.loadF(vloc, arm64.D30)
			srcV := vreg(vi.Src1)
			e.a.FADD(accF, accF, srcV) // lane 0 (D alias of V)
			e.a.DUPD1(arm64.D31, srcV) // lane 1 -> D31
			e.a.FADD(accF, accF, arm64.D31)
			if vloc.Phys < 0 {
				e.storeF(vloc, accF)
			}
		case ir.VAccumI64:
			e.a.ADD2D(vreg(vi.Dst), vreg(vi.Dst), vreg(vi.Src1))
		}
	}
	for i := range plan.Ptrs {
		e.a.ADDImm(ptrRegs[i], ptrRegs[i], 16)
	}
	if plan.UsesInd {
		e.a.ADD2D(vreg(plan.IndVReg), vreg(plan.IndVReg), vreg(plan.IndStepVReg))
	}
	e.a.SUBSImm(arm64.X16, arm64.X16, 1)
	e.a.BCond(arm64.NE, lVecLoop)
	e.a.Bind(lVecDone)

	// Fold 2-wide int64 vector accumulators horizontally into their scalar LoopVars.
	for _, acc := range plan.IntAccums {
		e.a.ADDPD(arm64.D31, vreg(acc.VReg))
		e.a.FMOVToG(arm64.X12, arm64.D31)
		vloc := e.alloc.VarLoc[acc.VarIdx]
		cur := e.loadG(vloc, arm64.X13)
		e.a.ADD(cur, cur, arm64.X12)
		e.storeG(vloc, cur)
	}

	// If tail rem == 0, skip scalar epilogue directly to lChunkDone!
	tailR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CBZ(tailR, lChunkDone)
}

func (e *a64OptEmit) emitVecElemPtr(dst arm64.Reg, arrVal, baseOff ir.ValID, delta int64, idxReg, tmp arm64.Reg) {
	// dst = arrBase + (baseOff + idx + delta - 1) * 8
	e.a.MOV(tmp, idxReg)
	if baseOff != ir.NoVal {
		offR := e.loadG(e.alloc.ValLoc[baseOff], dst)
		e.a.ADD(tmp, tmp, offR)
	}
	adj := delta - 1
	if adj > 0 && adj < 4096 {
		e.a.ADDImm(tmp, tmp, uint32(adj))
	} else if adj < 0 && adj > -4096 {
		e.a.SUBImm(tmp, tmp, uint32(-adj))
	} else if adj != 0 {
		e.a.MOVImm64(dst, uint64(adj))
		e.a.ADD(tmp, tmp, dst)
	}
	baseR := e.loadG(e.alloc.ValLoc[arrVal], dst)
	e.a.ADDShift(dst, baseR, tmp, arm64.ShiftLSL, 3)
}

// --- Scalar Body Lowering ---

func (e *a64OptEmit) constInt(blk *ir.Block, id ir.ValID) (int64, bool) {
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

func (e *a64OptEmit) emitBlockInsts(blk *ir.Block, skipCmp, skipNot int) {
	if len(e.fusedLoc) > 0 {
		clear(e.fusedLoc)
	}
	skipConst := findUnusedFusedCmpConst(blk, skipCmp, 0, 4095)
	fusedSel, skipSel := findFusedSelectCmps(blk, e.reg, e.alloc, skipCmp, skipNot, true)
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
			d := e.dstG(loc, arm64.X12)
			e.a.MOVImm64(d, uint64(in.ImmI))
			e.storeG(loc, d)
		case ir.OpConstFloat:
			d := e.dstF(loc, arm64.D24)
			e.a.MOVImm64(arm64.X12, in.ImmU)
			e.a.FMOVToF(d, arm64.X12)
			e.storeF(loc, d)
		case ir.OpConstBool:
			d := e.dstG(loc, arm64.X12)
			e.a.MOVZ(d, uint16(in.ImmI), 0)
			e.storeG(loc, d)

		case ir.OpGetVar:
			vloc := e.alloc.VarLoc[in.AuxIdx]
			if vloc == loc {
				continue // zero-cost aliased register!
			}
			if in.Type.IsFPReg() {
				e.storeF(loc, e.loadF(vloc, arm64.D24))
			} else {
				e.storeG(loc, e.loadG(vloc, arm64.X12))
			}

		case ir.OpSetVar:
			vloc := e.alloc.VarLoc[in.AuxIdx]
			if in.Type.IsFPReg() {
				e.storeF(vloc, e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24))
			} else {
				e.storeG(vloc, e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12))
			}

		case ir.OpAddI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			d := e.dstG(loc, arm64.X14)
			e.a.ADD(d, l, r)
			e.storeG(loc, d)
		case ir.OpSubI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			d := e.dstG(loc, arm64.X14)
			e.a.SUB(d, l, r)
			e.storeG(loc, d)
		case ir.OpMulI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			d := e.dstG(loc, arm64.X14)
			e.a.MUL(d, l, r)
			e.storeG(loc, d)
		case ir.OpAddIImm:
			if setIdx, v, imm, usedByCmp, ok := matchInPlaceAddSetVar(blk, i, skipCmp, e.alloc); ok && imm > -4096 && imm < 4096 {
				r := a64OptGPRs[e.alloc.VarLoc[v].Phys]
				if imm > 0 {
					e.a.ADDImm(r, r, uint32(imm))
				} else if imm < 0 {
					e.a.SUBImm(r, r, uint32(-imm))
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
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			if in.ImmI >= 0 && in.ImmI < 4096 {
				e.a.ADDImm(d, l, uint32(in.ImmI))
			} else if in.ImmI < 0 && in.ImmI > -4096 {
				e.a.SUBImm(d, l, uint32(-in.ImmI))
			} else {
				e.a.MOVImm64(arm64.X13, uint64(in.ImmI))
				e.a.ADD(d, l, arm64.X13)
			}
			e.storeG(loc, d)
		case ir.OpIDivI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			if !in.BCE {
				e.a.CBZ(r, e.deopt)
			}
			e.a.MOV(arm64.X14, l)
			e.a.MOV(arm64.X15, r)
			e.a.SDIV(arm64.X16, arm64.X14, arm64.X15)
			e.a.MSUB(arm64.X17, arm64.X16, arm64.X15, arm64.X14) // rem = l - q*r
			lDone := e.a.NewLabel()
			e.a.CBZ(arm64.X17, lDone)
			e.a.EOR(arm64.X17, arm64.X17, arm64.X15)
			e.a.TBZ(arm64.X17, 63, lDone)
			e.a.SUBImm(arm64.X16, arm64.X16, 1)
			e.a.Bind(lDone)
			e.storeG(loc, arm64.X16)
		case ir.OpModI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			if k, ok := e.constInt(blk, in.Args[1]); ok && k > 0 {
				if k == 1 {
					e.a.MOVZ(arm64.X16, 0, 0)
					e.storeG(loc, arm64.X16)
					break
				}
				if (k & (k - 1)) == 0 {
					e.a.MOVImm64(arm64.X15, uint64(k-1))
					e.a.AND(arm64.X16, l, arm64.X15)
					e.storeG(loc, arm64.X16)
					break
				}
				var lModDone arm64.Label
				hasFastMod := false
				if ms, okM := mersenneModShift(k); okM {
					hasFastMod = true
					lSlowMod := e.a.NewLabel()
					lModDone = e.a.NewLabel()
					e.a.MOVImm64(arm64.X15, (uint64(1)<<(2*ms))-1)
					e.a.CMP(l, arm64.X15)
					e.a.BCond(arm64.HS, lSlowMod)
					e.a.LSRImm(arm64.X14, l, ms)
					e.a.MOVImm64(arm64.X15, uint64(k))
					e.a.AND(arm64.X16, l, arm64.X15)
					e.a.ADD(arm64.X16, arm64.X16, arm64.X14)
					e.a.SUB(arm64.X17, arm64.X16, arm64.X15)
					e.a.CMP(arm64.X16, arm64.X15)
					e.a.CSEL(arm64.X16, arm64.X17, arm64.X16, arm64.GE)
					e.a.B(lModDone)
					e.a.Bind(lSlowMod)
				} else if k >= 3 && k < (int64(1)<<62) {
					hasFastMod = true
					lSlowMod := e.a.NewLabel()
					lModDone = e.a.NewLabel()
					if k <= 0x3fffffff && isAdditiveModInput(blk, in.Args[0]) {
						lMulMod := e.a.NewLabel()
						e.a.MOVImm32(arm64.X13, uint32(2*k))
						e.a.CMP(l, arm64.X13)
						e.a.BCond(arm64.HS, lMulMod)
						e.a.MOVImm32(arm64.X13, uint32(k))
						e.a.SUB(arm64.X14, l, arm64.X13)
						e.a.CMP(l, arm64.X13)
						e.a.CSEL(arm64.X16, arm64.X14, l, arm64.HS)
						e.a.B(lModDone)
						e.a.Bind(lMulMod)
					}
					um, ush := ir.MagicUnsignedDivNonNeg(k)
					e.a.TBNZ(l, 63, lSlowMod)
					e.a.MOVImm64(arm64.X13, um)
					e.a.UMULH(arm64.X14, l, arm64.X13)
					if ush > 0 {
						e.a.LSRImm(arm64.X14, arm64.X14, ush)
					}
					e.a.MOVImm64(arm64.X15, uint64(k))
					e.a.MSUB(arm64.X16, arm64.X14, arm64.X15, l)
					e.a.B(lModDone)
					e.a.Bind(lSlowMod)
				}
				m, addD, sh := ir.MagicSignedDivPos(k)
				e.a.MOVImm64(arm64.X13, uint64(m))
				e.a.SMULH(arm64.X14, l, arm64.X13)
				if addD {
					e.a.ADD(arm64.X14, arm64.X14, l)
				}
				if sh > 0 {
					e.a.ASRImm(arm64.X14, arm64.X14, sh)
				}
				e.a.LSRImm(arm64.X15, l, 63)
				e.a.ADD(arm64.X14, arm64.X14, arm64.X15) // X14 = trunc(x / k)
				e.a.MOVImm64(arm64.X15, uint64(k))
				e.a.MSUB(arm64.X16, arm64.X14, arm64.X15, l) // X16 = truncated rem
				e.a.ADD(arm64.X17, arm64.X16, arm64.X15)
				e.a.CMPImm(arm64.X16, 0)
				e.a.CSEL(arm64.X16, arm64.X17, arm64.X16, arm64.LT)
				if hasFastMod {
					e.a.Bind(lModDone)
				}
				e.storeG(loc, arm64.X16)
				break
			}
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			if !in.BCE {
				e.a.CBZ(r, e.deopt)
			}
			e.a.MOV(arm64.X14, l)
			e.a.MOV(arm64.X15, r)
			e.a.SDIV(arm64.X16, arm64.X14, arm64.X15)
			e.a.MSUB(arm64.X16, arm64.X16, arm64.X15, arm64.X14) // rem
			lDone := e.a.NewLabel()
			e.a.CBZ(arm64.X16, lDone)
			e.a.EOR(arm64.X17, arm64.X16, arm64.X15)
			e.a.TBZ(arm64.X17, 63, lDone)
			e.a.ADD(arm64.X16, arm64.X16, arm64.X15)
			e.a.Bind(lDone)
			e.storeG(loc, arm64.X16)
		case ir.OpLoadClosedInt:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			e.a.LDR(d, uvR, 0)
			e.storeG(loc, d)
		case ir.OpStoreClosedInt:
			uvR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			vR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.STR(vR, uvR, 0)
		case ir.OpSelectI:
			tLoc := e.alloc.ValLoc[in.Args[1]]
			fLoc := e.alloc.ValLoc[in.Args[2]]
			if fi, ok := fusedSel[i]; ok {
				if fi.invert {
					tLoc, fLoc = fLoc, tLoc
				}
				cmp := &blk.Insts[fi.cmpIdx]
				var cond arm64.Cond
				if cmp.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(cmp.Args[0], cmp.Args[1], blk)
					cond = mapA64IntCond(cmp.AuxCond)
				} else {
					l := e.loadF(e.alloc.ValLoc[cmp.Args[0]], arm64.D24)
					r := e.loadF(e.alloc.ValLoc[cmp.Args[1]], arm64.D25)
					e.a.FCMP(l, r)
					cond = mapA64FPCond(cmp.AuxCond)
				}
				tR := e.loadG(tLoc, arm64.X14)
				fR := e.loadG(fLoc, arm64.X15)
				d := e.dstG(loc, arm64.X12)
				e.a.CSEL(d, tR, fR, cond)
				e.storeG(loc, d)
				continue
			}
			cR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			tR := e.loadG(tLoc, arm64.X13)
			fR := e.loadG(fLoc, arm64.X14)
			d := e.dstG(loc, arm64.X15)
			e.a.CMPImm(cR, 0)
			e.a.CSEL(d, tR, fR, arm64.NE)
			e.storeG(loc, d)
		case ir.OpSelectF:
			tLoc := e.alloc.ValLoc[in.Args[1]]
			fLoc := e.alloc.ValLoc[in.Args[2]]
			if fi, ok := fusedSel[i]; ok {
				if fi.invert {
					tLoc, fLoc = fLoc, tLoc
				}
				cmp := &blk.Insts[fi.cmpIdx]
				var cond arm64.Cond
				if cmp.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(cmp.Args[0], cmp.Args[1], blk)
					cond = mapA64IntCond(cmp.AuxCond)
				} else {
					l := e.loadF(e.alloc.ValLoc[cmp.Args[0]], arm64.D24)
					r := e.loadF(e.alloc.ValLoc[cmp.Args[1]], arm64.D25)
					e.a.FCMP(l, r)
					cond = mapA64FPCond(cmp.AuxCond)
				}
				tF := e.loadF(tLoc, arm64.D24)
				fF := e.loadF(fLoc, arm64.D25)
				d := e.dstF(loc, arm64.D26)
				e.a.FCSEL(d, tF, fF, cond)
				e.storeF(loc, d)
				continue
			}
			cR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			tF := e.loadF(tLoc, arm64.D24)
			fF := e.loadF(fLoc, arm64.D25)
			d := e.dstF(loc, arm64.D26)
			e.a.CMPImm(cR, 0)
			e.a.FCSEL(d, tF, fF, arm64.NE)
			e.storeF(loc, d)
		case ir.OpGuardInnerPoll:
			loR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBS(arm64.X14, hiR, loR)
			if in.ImmI != 0 {
				e.a.BCond(arm64.LT, e.deopt)
			} else {
				lEmpty := e.a.NewLabel()
				e.a.BCond(arm64.LT, lEmpty)
				e.a.ADDImm(arm64.X14, arm64.X14, 1)
				e.a.CMP(arm64.X14, a64Poll)
				e.a.BCond(arm64.HS, e.pollLbl)
				e.a.SUB(a64Poll, a64Poll, arm64.X14)
				e.a.Bind(lEmpty)
				continue
			}
			e.a.ADDImm(arm64.X14, arm64.X14, 1)
			e.a.CMP(arm64.X14, a64Poll)
			e.a.BCond(arm64.HS, e.pollLbl)
			e.a.SUB(a64Poll, a64Poll, arm64.X14)
		case ir.OpGuardDynamicRange:
			lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
			loR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X12)
			e.a.SUBImm(arm64.X14, loR, 1)
			e.a.CMP(arm64.X14, lenR)
			e.a.BCond(arm64.HS, e.deopt)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X13)
			e.a.SUBImm(arm64.X14, hiR, 1)
			e.a.CMP(arm64.X14, lenR)
			e.a.BCond(arm64.HS, e.deopt)
		case ir.OpGuardDynamicRangeLen:
			lenR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X15)
			loR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X12)
			e.a.SUBImm(arm64.X14, loR, 1)
			e.a.CMP(arm64.X14, lenR)
			e.a.BCond(arm64.HS, e.deopt)
			hiR := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X13)
			e.a.SUBImm(arm64.X14, hiR, 1)
			e.a.CMP(arm64.X14, lenR)
			e.a.BCond(arm64.HS, e.deopt)
		case ir.OpGuardNotAlias:
			aR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			bR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.CMP(aR, bR)
			e.a.BCond(arm64.EQ, e.deopt)
		case ir.OpLoadArrLen:
			src := e.alloc.LenLoc[in.Args[0]]
			if src != loc {
				r := e.loadG(src, arm64.X12)
				e.storeG(loc, r)
			}
		case ir.OpLenTable:
			var tblR arm64.Reg
			if in.NumArgs == 1 {
				tblR = e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X14)
			} else {
				e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
				e.a.CMPImm(arm64.X13, uint32(tagTable))
				e.a.BCond(arm64.NE, e.deopt)
				e.c.emitResolveSmall(arm64.X12, arm64.X14, arm64.X15)
				tblR = arm64.X14
			}
			e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
			e.a.CBNZ(arm64.X13, e.deopt)
			e.a.LDRB(arm64.X13, tblR, jitTblFlags)
			e.c.branchBitSet(arm64.X13, jitTblFlagHashBit, e.deopt)
			e.c.branchBitSet(arm64.X13, jitTblFlagMayHaveNilBit, e.deopt)
			e.a.LDRW(arm64.X12, tblR, jitTblArrLen)
			e.storeG(loc, arm64.X12)
		case ir.OpNegI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			e.a.NEG(d, l)
			e.storeG(loc, d)
		case ir.OpBNotI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			e.a.MVN(d, l)
			e.storeG(loc, d)
		case ir.OpAndI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			d := e.dstG(loc, arm64.X14)
			e.a.AND(d, l, r)
			e.storeG(loc, d)
		case ir.OpOrI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			d := e.dstG(loc, arm64.X14)
			e.a.ORR(d, l, r)
			e.storeG(loc, d)
		case ir.OpXorI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			d := e.dstG(loc, arm64.X14)
			e.a.EOR(d, l, r)
			e.storeG(loc, d)
		case ir.OpShlI, ir.OpShrI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			r := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.emitLuaShift(in.Op == ir.OpShlI, l, r, loc)
		case ir.OpSarI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			e.a.ASRImm(d, l, uint8(in.ImmI))
			e.storeG(loc, d)
		case ir.OpIntToFloat:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstF(loc, arm64.D24)
			e.a.SCVTF(d, l)
			e.storeF(loc, d)
		case ir.OpAbsI:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			e.a.CMPImm(l, 0)
			e.a.CNEG(d, l, arm64.LT)
			e.storeG(loc, d)

		case ir.OpLoadStrByte:
			sR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			iR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			if iR != arm64.X13 {
				e.a.MOV(arm64.X13, iR)
			}
			d := e.dstG(loc, arm64.X14)
			if !in.BCE {
				e.a.LDR(arm64.X15, sR, jitStrLen)
				lNonNeg := e.a.NewLabel()
				e.a.CMPImm(arm64.X13, 0)
				e.a.BCond(arm64.GE, lNonNeg)
				e.a.ADD(arm64.X13, arm64.X13, arm64.X15)
				e.a.ADDImm(arm64.X13, arm64.X13, 1)
				e.a.Bind(lNonNeg)
				e.a.SUBImm(arm64.X13, arm64.X13, 1)
				e.a.CMP(arm64.X13, arm64.X15)
				e.a.BCond(arm64.HS, e.deopt)
				e.a.ADDImm(arm64.X15, sR, uint32(jitStrHeaderSize))
				e.a.LDRBReg(d, arm64.X15, arm64.X13)
			} else {
				e.a.ADDImm(arm64.X15, sR, uint32(jitStrHeaderSize-1))
				e.a.LDRBReg(d, arm64.X15, arm64.X13)
			}
			e.storeG(loc, d)

		case ir.OpAddF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
			d := e.dstF(loc, arm64.D26)
			e.a.FADD(d, l, r)
			e.storeF(loc, d)
		case ir.OpSubF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
			d := e.dstF(loc, arm64.D26)
			e.a.FSUB(d, l, r)
			e.storeF(loc, d)
		case ir.OpMulF:
			if bits, ok := e.constFloatBitsPre(in.Args[1]); ok && bits == 0x4000000000000000 {
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				d := e.dstF(loc, arm64.D26)
				e.a.FADD(d, l, l)
				e.storeF(loc, d)
				break
			}
			if bits, ok := e.constFloatBitsPre(in.Args[0]); ok && bits == 0x4000000000000000 {
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D24)
				d := e.dstF(loc, arm64.D26)
				e.a.FADD(d, r, r)
				e.storeF(loc, d)
				break
			}
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
			d := e.dstF(loc, arm64.D26)
			e.a.FMUL(d, l, r)
			e.storeF(loc, d)
		case ir.OpDivF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
			d := e.dstF(loc, arm64.D26)
			e.a.FDIV(d, l, r)
			e.storeF(loc, d)
		case ir.OpNegF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			d := e.dstF(loc, arm64.D26)
			e.a.FNEG(d, l)
			e.storeF(loc, d)
		case ir.OpSqrtF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			d := e.dstF(loc, arm64.D26)
			e.a.FSQRT(d, l)
			e.storeF(loc, d)
		case ir.OpAbsF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			d := e.dstF(loc, arm64.D26)
			e.a.FABS(d, l)
			e.storeF(loc, d)

		case ir.OpNotB:
			l := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			d := e.dstG(loc, arm64.X14)
			e.a.EORImm(d, l, 1)
			e.storeG(loc, d)
		case ir.OpCmpI:
			d := e.dstG(loc, arm64.X14)
			e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
			e.a.CSET(d, mapA64IntCond(in.AuxCond))
			e.storeG(loc, d)
		case ir.OpCmpF:
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
			d := e.dstG(loc, arm64.X14)
			e.a.FCMP(l, r)
			e.a.CSET(d, mapA64FPCond(in.AuxCond))
			e.storeG(loc, d)

		case ir.OpLoadArrInt:
			if endIdx, arrID, idxAID, idxBID, ok := matchSpilledArrIntSwap(blk, i, e.alloc); ok {
				baseR := a64OptGPRs[e.alloc.ValLoc[arrID].Phys]
				idxAR := a64OptGPRs[e.alloc.ValLoc[idxAID].Phys]
				idxBR := a64OptGPRs[e.alloc.ValLoc[idxBID].Phys]
				e.a.SUBImm(arm64.X14, idxAR, 1)
				e.a.SUBImm(arm64.X16, idxBR, 1)
				e.a.LDRReg(arm64.X12, baseR, arm64.X14, true)
				e.a.LDRReg(arm64.X15, baseR, arm64.X16, true)
				e.a.STRReg(arm64.X15, baseR, arm64.X14, true)
				e.a.STRReg(arm64.X12, baseR, arm64.X16, true)
				i = endIdx
				continue
			}
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			if in.BCE {
				if k, ok := e.constInt(blk, in.Args[1]); ok && k >= 1 && k <= 512 {
					d := e.dstG(loc, arm64.X15)
					e.a.LDR(d, baseR, int32((k-1)*8))
					e.storeG(loc, d)
					continue
				}
			}
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			d := e.dstG(loc, arm64.X15)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				deoptLbl := e.preciseDeoptLbl(in)
				if tblSlot, ok := e.findArrIntKey0Slot(in); ok {
					lSlowIdx0 := e.a.NewLabel()
					lAfterLoad := e.a.NewLabel()
					e.a.BCond(arm64.HS, lSlowIdx0)
					e.a.LDRReg(d, baseR, arm64.X14, true)
					e.a.Bind(lAfterLoad)
					e.storeG(loc, d)
					e.c.deferred = append(e.c.deferred, func() {
						e.a.Bind(lSlowIdx0)
						// Fast path for integer key 0 stored in table hash (e.g. 0-indexed DP base case v[0]=0).
						// X14 == idx - 1, so idx == 0 iff X14 + 1 == 0. Only scratch X12..X14 clobbered before lHit.
						e.a.ADDImm(arm64.X14, arm64.X14, 1)
						e.a.CBNZ(arm64.X14, deoptLbl)
						e.a.LDRW(arm64.X12, a64Regs, int32(tblSlot*16))
						e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X13) // *Table
						e.a.LDRB(arm64.X13, arm64.X12, jitTblFlags)
						e.a.TSTImm(arm64.X13, 1<<jitTblFlagHashBit)
						e.a.BCond(arm64.EQ, deoptLbl)
						e.a.LDRW(arm64.X12, arm64.X12, jitTblStorageRef)
						e.a.CBZ(arm64.X12, deoptLbl)
						e.c.branchBitSet(arm64.X12, jitArenaLargeBit, deoptLbl)
						e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X13) // *tableHash
						e.a.LDRW(arm64.X12, arm64.X12, jitThashNodesRef)
						e.a.CBZ(arm64.X12, deoptLbl)
						e.c.emitResolveFast(arm64.X12, arm64.X12, arm64.X13) // &nodes[0] (hashIntPos(0, mod) == 0)
						lWalk := e.a.NewLabel()
						lHit := e.a.NewLabel()
						e.a.Bind(lWalk)
						e.a.LDP(arm64.X13, arm64.X14, arm64.X12, jitHNodeKey)
						e.a.ORR(arm64.X13, arm64.X13, arm64.X14)
						e.a.CBZ(arm64.X13, lHit)
						e.a.LDRSW(arm64.X13, arm64.X12, jitHNodeNext)
						e.a.CBZ(arm64.X13, deoptLbl)
						e.a.ADDShift(arm64.X14, arm64.X13, arm64.X13, arm64.ShiftLSL, 2)
						e.a.ADDShift(arm64.X12, arm64.X12, arm64.X14, arm64.ShiftLSL, 3)
						e.a.B(lWalk)
						e.a.Bind(lHit)
						e.a.LDP(arm64.X13, arm64.X14, arm64.X12, jitHNodeVal)
						e.a.CBNZ(arm64.X14, deoptLbl)
						e.a.MOV(d, arm64.X13)
						e.a.B(lAfterLoad)
					})
					continue
				}
				e.a.BCond(arm64.HS, deoptLbl)
			}
			e.a.LDRReg(d, baseR, arm64.X14, true)
			e.storeG(loc, d)

		case ir.OpLoadArrFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			d := e.dstF(loc, arm64.D24)
			e.a.LDRDReg(d, baseR, arm64.X14, true)
			e.storeF(loc, d)

		case ir.OpLoadArrGenericFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			e.a.ADDShift(arm64.X14, baseR, arm64.X14, arm64.ShiftLSL, 4)
			if !in.BCE {
				e.a.LDR(arm64.X15, arm64.X14, jitValTag)
				e.a.CMPImm(arm64.X15, uint32(tagFloat))
				e.a.BCond(arm64.NE, e.deopt)
			}
			d := e.dstF(loc, arm64.D24)
			e.a.LDRD(d, arm64.X14, jitValBits)
			e.storeF(loc, d)

		case ir.OpLoadArrBool:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			d := e.dstG(loc, arm64.X15)
			e.a.LDRBReg(d, baseR, arm64.X14)
			e.storeG(loc, d)

		case ir.OpLoadArrTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			e.a.ADDShift(arm64.X14, baseR, arm64.X14, arm64.ShiftLSL, 4)
			if !in.BCE {
				e.a.LDP(arm64.X15, arm64.X16, arm64.X14, 0)
				e.a.CMPImm(arm64.X16, uint32(tagTable))
				e.a.BCond(arm64.NE, e.deopt)
			} else {
				e.a.LDR(arm64.X15, arm64.X14, 0)
			}
			d := e.dstG(loc, arm64.X15)
			e.c.emitResolveSmall(arm64.X15, d, arm64.X16)
			e.storeG(loc, d)

		case ir.OpLoadArrClosure:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			e.a.ADDShift(arm64.X14, baseR, arm64.X14, arm64.ShiftLSL, 4)
			e.a.LDP(arm64.X15, arm64.X16, arm64.X14, 0)
			e.a.CMPImm(arm64.X16, uint32(tagClosure))
			e.a.BCond(arm64.NE, e.deopt)
			e.c.emitResolveSmall(arm64.X15, arm64.X15, arm64.X16)
			e.a.LDRW(arm64.X16, arm64.X15, jitClProtoIdx)
			e.a.MOVImm32(arm64.X14, in.AuxU32)
			e.a.CMP(arm64.X16, arm64.X14)
			e.a.BCond(arm64.NE, e.deopt)
			e.storeG(loc, arm64.X15)

		case ir.OpLoadUniformClosureUV:
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			cacheOff := jitCtxOptUVCache0
			if in.AuxIdx == 1 {
				cacheOff = jitCtxOptUVCache1
			}
			e.a.ADDImm(arm64.X15, a64Ctx, uint32(cacheOff))
			e.a.ADDShift(arm64.X15, arm64.X15, arm64.X14, arm64.ShiftLSL, 3)
			d := e.dstG(loc, arm64.X14)
			e.a.LDR(d, arm64.X15, 0)
			e.storeG(loc, d)

		case ir.OpGuardCalleeClosedInt:
			clR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.emitGuardCalleeClosedInt(clR, loc, true, in.AuxIdx, in.ImmU, e.deopt)

		case ir.OpNewTableSmall:
			nFields := int(in.AuxIdx & 0xf)
			// Save all 12 allocatable Tier-2 GPRs (X0..X11 = 96B, SP stays 16B aligned).
			e.a.SUBImm(arm64.SP, arm64.SP, 96)
			for i := 0; i < 12; i += 2 {
				e.a.STP(a64OptGPRs[i], a64OptGPRs[i+1], arm64.SP, int32(i*8))
			}
			e.c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblSmall)
			e.a.BLR(arm64.X16)
			e.a.MOV(arm64.X15, arm64.X0) // tblRef in scratch X15
			for i := 0; i < 12; i += 2 {
				e.a.LDP(a64OptGPRs[i], a64OptGPRs[i+1], arm64.SP, int32(i*8))
			}
			e.a.ADDImm(arm64.SP, arm64.SP, 96)
			e.a.CBZ(arm64.X15, e.deopt)
			e.c.emitResolveSmall(arm64.X15, arm64.X14, arm64.X12) // X14 = *Table, X15 = tblRef
			shapeR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.STRW(shapeR, arm64.X14, jitTblShapeRef)
			e.a.MOVZ(arm64.X12, uint16(nFields), 0)
			e.a.STRB(arm64.X12, arm64.X14, jitTblSlotsLen)
			for j := 0; j < nFields; j++ {
				ft := ir.Type((in.AuxIdx >> (4 + 4*j)) & 0xf)
				off := int32(jitTblInlineSlots) + int32(j)*16
				switch ft {
				case ir.TInt:
					vr := e.loadG(e.alloc.ValLoc[in.Args[1+j]], arm64.X12)
					e.a.STR(vr, arm64.X14, off)
					e.a.STR(arm64.XZR, arm64.X14, off+8) // tagInt == 0
				case ir.TFloat:
					fr := e.loadF(e.alloc.ValLoc[in.Args[1+j]], arm64.D24)
					e.a.FMOVToG(arm64.X12, fr)
					e.a.MOVZ(arm64.X13, uint16(tagFloat), 0)
					e.a.STP(arm64.X12, arm64.X13, arm64.X14, off)
				case ir.TBool:
					vr := e.loadG(e.alloc.ValLoc[in.Args[1+j]], arm64.X12)
					e.a.ADDImm(arm64.X13, vr, uint32(tagFalse))
					e.a.STP(arm64.XZR, arm64.X13, arm64.X14, off)
				}
			}
			e.storeG(loc, arm64.X15)

		case ir.OpStoreArrTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			e.a.ADDShift(arm64.X14, baseR, arm64.X14, arm64.ShiftLSL, 4)
			valR := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X12)
			e.a.MOVZ(arm64.X13, uint16(tagTable), 0)
			e.a.STP(valR, arm64.X13, arm64.X14, 0)
			// Check BarrierBack on destination table `a` (stored in Lua reg in.Slot).
			e.c.loadReg(int(in.Slot), arm64.X12, arm64.X13)
			e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X13)
			e.a.LDRB(arm64.X13, arm64.X12, jitTblMark)
			lBarDone := e.a.NewLabel()
			e.a.TBZ(arm64.X13, jitMarkBlackBit, lBarDone)
			e.a.SUBImm(arm64.SP, arm64.SP, 96)
			for i := 0; i < 12; i += 2 {
				e.a.STP(a64OptGPRs[i], a64OptGPRs[i+1], arm64.SP, int32(i*8))
			}
			e.a.MOV(arm64.X2, arm64.X12)
			e.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
			e.c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
			e.a.BLR(arm64.X16)
			for i := 0; i < 12; i += 2 {
				e.a.LDP(a64OptGPRs[i], a64OptGPRs[i+1], arm64.SP, int32(i*8))
			}
			e.a.ADDImm(arm64.SP, arm64.SP, 96)
			e.a.Bind(lBarDone)

		case ir.OpStoreArrInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			if in.BCE {
				if k, ok := e.constInt(blk, in.Args[1]); ok && k >= 1 && k <= 512 {
					valR := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X15)
					e.a.STR(valR, baseR, int32((k-1)*8))
					continue
				}
			}
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				if (e.reg.HasInnerWhile || e.reg.PreciseDeopt) && in.DeoptPC >= 0 && in.DeoptPC < len(e.c.bp.proto.Code) {
					lStDeopt := e.a.NewLabel()
					e.a.BCond(arm64.HS, lStDeopt)
					inCopy := *in
					e.c.deferred = append(e.c.deferred, func() {
						e.a.Bind(lStDeopt)
						e.emitMaterializeVars(false)
						w := e.c.bp.proto.Code[inCopy.DeoptPC]
						if w.Op() == bytecode.OP_SETTABLE {
							idxD := e.loadG(e.alloc.ValLoc[inCopy.Args[1]], arm64.X12)
							e.c.storeReg(int(w.B()), idxD, arm64.XZR)
							if !w.K() {
								valD := e.loadG(e.alloc.ValLoc[inCopy.Args[2]], arm64.X12)
								e.c.storeReg(int(w.C()), valD, arm64.XZR)
							}
						} else if w.Op() == bytecode.OP_SETI && !w.K() {
							valD := e.loadG(e.alloc.ValLoc[inCopy.Args[2]], arm64.X12)
							e.c.storeReg(int(w.C()), valD, arm64.XZR)
						}
						if e.reg.Kind == ir.LoopForInt {
							a := int(e.reg.ForBase)
							remD := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
							e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
							e.a.ADD(arm64.X12, remD, arm64.X13)
							e.a.SUBImm(arm64.X12, arm64.X12, 1)
							e.c.storeReg(a, arm64.X12, arm64.XZR)
							e.emitStoreForStepAndIdx(a)
						}
						e.a.B(e.c.pcLabels[inCopy.DeoptPC])
					})
				} else {
					e.a.BCond(arm64.HS, e.deopt)
				}
			}
			valR := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X15)
			e.a.STRReg(valR, baseR, arm64.X14, true)

		case ir.OpStoreArrFlt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			valF := e.loadF(e.alloc.ValLoc[in.Args[2]], arm64.D24)
			e.a.STRDReg(valF, baseR, arm64.X14, true)

		case ir.OpStoreArrGenericFlt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				e.a.BCond(arm64.HS, e.deopt)
			}
			e.a.ADDShift(arm64.X14, baseR, arm64.X14, arm64.ShiftLSL, 4)
			valF := e.loadF(e.alloc.ValLoc[in.Args[2]], arm64.D24)
			e.a.STRD(valF, arm64.X14, jitValBits)
			e.a.MOVImm32(arm64.X15, uint32(tagFloat))
			e.a.STR(arm64.X15, arm64.X14, jitValTag)

		case ir.OpStoreArrBool:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			idxR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			e.a.SUBImm(arm64.X14, idxR, 1)
			if !in.BCE {
				lenR := e.loadG(e.alloc.LenLoc[in.Args[0]], arm64.X15)
				e.a.CMP(arm64.X14, lenR)
				if e.reg.HasInnerWhile && in.DeoptPC >= 0 && in.DeoptPC < len(e.c.bp.proto.Code) {
					lStDeopt := e.a.NewLabel()
					e.a.BCond(arm64.HS, lStDeopt)
					inCopy := *in
					e.c.deferred = append(e.c.deferred, func() {
						e.a.Bind(lStDeopt)
						w := e.c.bp.proto.Code[inCopy.DeoptPC]
						if w.Op() == bytecode.OP_SETTABLE {
							idxD := e.loadG(e.alloc.ValLoc[inCopy.Args[1]], arm64.X12)
							e.c.storeReg(int(w.B()), idxD, arm64.XZR)
						}
						if e.reg.Kind == ir.LoopForInt {
							a := int(e.reg.ForBase)
							remD := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
							e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
							e.a.ADD(arm64.X12, remD, arm64.X13)
							e.a.SUBImm(arm64.X12, arm64.X12, 1)
							e.c.storeReg(a, arm64.X12, arm64.XZR)
							e.emitStoreForStepAndIdx(a)
						}
						e.emitMaterializeVars(false)
						e.a.B(e.c.pcLabels[inCopy.DeoptPC])
					})
				} else {
					e.a.BCond(arm64.HS, e.deopt)
				}
			}
			valR := e.loadG(e.alloc.ValLoc[in.Args[2]], arm64.X15)
			e.a.STRBReg(valR, baseR, arm64.X14)

		case ir.OpGuardShape:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			if !in.BCE {
				e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
				e.a.MOVImm32(arm64.X14, in.AuxU32)
				e.a.CMP(arm64.X13, arm64.X14)
				e.a.BCond(arm64.NE, e.deopt)
				// Also ensure non-prototype table (hdr.Flags & 1 == 0) so field writes never need protoEpoch bump.
				e.a.LDRB(arm64.X13, tblR, jitTblFlags)
				e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, e.deopt)
				if in.ImmI != 0 {
					// Reject tables with metatables before any OpStoreSlot* (preserves __newindex on nil own slots).
					e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
					e.a.CBNZ(arm64.X13, e.deopt)
				}
			}
			// Resolve slotsBase pointer once (inlineSlots or PtrSmall(slotsRef)), deferring external path!
			d := e.dstG(loc, arm64.X15)
			e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
			lExt := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.CBNZ(arm64.X13, lExt)
			e.a.ADDImm(d, tblR, uint32(jitTblInlineSlots))
			e.a.Bind(lDone)
			e.storeG(loc, d)
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lExt)
				e.c.emitResolveSmall(arm64.X13, d, arm64.X14)
				e.a.B(lDone)
			})

		case ir.OpGuardShapeDyn:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			if !in.BCE {
				shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X14)
				e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
				e.a.CMPW(arm64.X13, shapeR)
				e.a.BCond(arm64.NE, e.deopt)
				e.a.LDRB(arm64.X13, tblR, jitTblFlags)
				e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, e.deopt)
				if in.ImmI != 0 {
					e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
					e.a.CBNZ(arm64.X13, e.deopt)
				}
			}
			d := e.dstG(loc, arm64.X15)
			if in.ImmI2 != 0 {
				e.a.ADDImm(d, tblR, uint32(jitTblInlineSlots))
				e.storeG(loc, d)
			} else {
				e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
				lExt := e.a.NewLabel()
				lDone := e.a.NewLabel()
				e.a.CBNZ(arm64.X13, lExt)
				e.a.ADDImm(d, tblR, uint32(jitTblInlineSlots))
				e.a.B(lDone)
				e.a.Bind(lExt)
				e.c.emitResolveSmall(arm64.X13, d, arm64.X14)
				e.a.Bind(lDone)
				e.storeG(loc, d)
			}

		case ir.OpCmpShapeDyn:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X14)
			d := e.dstG(loc, arm64.X15)
			lFalse := e.a.NewLabel()
			lDone := e.a.NewLabel()
			e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
			e.a.CMPW(arm64.X13, shapeR)
			e.a.BCond(arm64.NE, lFalse)
			e.a.LDRB(arm64.X13, tblR, jitTblFlags)
			e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, lFalse)
			e.a.MOVZ(d, 1, 0)
			e.a.B(lDone)
			e.a.Bind(lFalse)
			e.a.MOVZ(d, 0, 0)
			e.a.Bind(lDone)
			e.storeG(loc, d)

		case ir.OpGuardSlotTag:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			if in.Type == ir.TFloat {
				e.a.CMPImm(arm64.X14, uint32(tagFloat))
				e.a.BCond(arm64.NE, e.deopt)
			} else {
				e.a.CBNZ(arm64.X14, e.deopt)
			}

		case ir.OpGuardSlotCalleePro:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			e.a.CMPImm(arm64.X14, uint32(tagClosure))
			e.a.BCond(arm64.NE, e.deopt)
			e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
			e.a.LDRW(arm64.X14, arm64.X13, jitClProtoIdx)
			e.a.MOVImm32(arm64.X15, in.AuxU32)
			e.a.CMP(arm64.X14, arm64.X15)
			e.a.BCond(arm64.NE, e.deopt)

		case ir.OpLoadSlotFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			d := e.dstF(loc, arm64.D24)
			if in.BCE && off <= 32760 {
				e.a.LDRD(d, baseR, off)
				e.storeF(loc, d)
				continue
			}
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			if !in.BCE {
				// Require strict tagFloat (deopt on tagInt so plain field copies preserve integer values).
				e.a.CMPImm(arm64.X14, uint32(tagFloat))
				e.a.BCond(arm64.NE, e.deopt)
			}
			e.a.FMOVToF(d, arm64.X13)
			e.storeF(loc, d)

		case ir.OpGuardMetaIndexLeaf:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.emitGuardMetaIndexCore(tblR, in.AuxU32, in.AuxIdx, -1, int32(in.ImmI), uint32(in.ImmI2), e.deopt)
			e.a.MOVImm64(arm64.X13, in.ImmU)
			if in.Type == ir.TFloat {
				d := e.dstF(loc, arm64.D24)
				e.a.FMOVToF(d, arm64.X13)
				e.storeF(loc, d)
			} else {
				e.storeG(loc, arm64.X13)
			}

		case ir.OpLoadProtoField:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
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
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			lInt := e.a.NewLabel()
			lDone := e.a.NewLabel()
			d := e.dstF(loc, arm64.D24)
			e.a.CMPImm(arm64.X14, uint32(tagFloat))
			e.a.BCond(arm64.NE, lInt)
			e.a.FMOVToF(d, arm64.X13)
			e.a.B(lDone)
			e.a.Bind(lInt)
			e.a.CBNZ(arm64.X14, e.deopt)
			e.a.SCVTF(d, arm64.X13)
			e.a.Bind(lDone)
			e.storeF(loc, d)

		case ir.OpLoadSlotInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			if !in.BCE {
				e.a.CBNZ(arm64.X14, e.deopt)
			}
			e.storeG(loc, arm64.X13)

		case ir.OpLoadSlotTable:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			off := in.AuxIdx * 16
			if off <= 504 {
				e.a.LDP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
			}
			e.a.CMPImm(arm64.X14, uint32(tagTable))
			e.a.BCond(arm64.NE, e.deopt)
			d := e.dstG(loc, arm64.X15)
			e.c.emitResolveSmall(arm64.X13, d, arm64.X14)
			e.storeG(loc, d)

		case ir.OpGuardValArr:
			tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			e.a.LDRB(arm64.X13, tblR, jitTblArrKind)
			e.a.CMPImm(arm64.X13, uint32(in.Type.ExpectedArrKind()))
			e.a.BCond(arm64.NE, e.deopt)
			e.a.LDRW(arm64.X15, tblR, jitTblArrLen)
			e.a.CBZ(arm64.X15, e.deopt)
			e.a.LDRW(arm64.X13, tblR, jitTblArrRef)
			e.a.CBZ(arm64.X13, e.deopt)
			d := e.dstG(loc, arm64.X14)
			e.c.emitResolveFast(arm64.X13, d, arm64.X16)
			e.storeG(loc, d)
			lenLoc := e.alloc.LenLoc[in.ID]
			if lenLoc.Phys >= 0 || lenLoc.Spill >= 0 {
				e.storeG(lenLoc, arm64.X15)
			}

		case ir.OpStoreSlotFloat:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			valF := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D24)
			off := in.AuxIdx * 16
			if in.BCE && off <= 32760 {
				e.a.STRD(valF, baseR, off)
				continue
			}
			e.a.FMOVToG(arm64.X13, valF)
			e.a.MOVZ(arm64.X14, uint16(tagFloat), 0)
			if off <= 504 {
				e.a.STP(arm64.X13, arm64.X14, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.STP(arm64.X13, arm64.X14, arm64.X15, 0)
			}

		case ir.OpStoreSlotInt:
			baseR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
			valR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X13)
			off := in.AuxIdx * 16
			if in.BCE && off <= 32760 {
				e.a.STR(valR, baseR, off)
				continue
			}
			if off <= 504 {
				e.a.STP(valR, arm64.XZR, baseR, off)
			} else {
				e.a.ADDImm(arm64.X15, baseR, uint32(off))
				e.a.STP(valR, arm64.XZR, arm64.X15, 0)
			}
		}
	}
}

func (e *a64OptEmit) emitLuaShift(isLeft bool, valR, amtR arm64.Reg, loc ir.RegLoc) {
	e.a.MOV(arm64.X14, valR)
	e.a.MOV(arm64.X15, amtR)
	lNeg := e.a.NewLabel()
	lZero := e.a.NewLabel()
	lDone := e.a.NewLabel()
	e.a.CMPImm(arm64.X15, 0)
	e.a.BCond(arm64.LT, lNeg)
	e.a.CMPImm(arm64.X15, 64)
	e.a.BCond(arm64.GE, lZero)
	if isLeft {
		e.a.LSL(arm64.X16, arm64.X14, arm64.X15)
	} else {
		e.a.LSR(arm64.X16, arm64.X14, arm64.X15)
	}
	e.a.B(lDone)
	e.a.Bind(lNeg)
	e.a.NEG(arm64.X15, arm64.X15)
	e.a.CMPImm(arm64.X15, 64)
	e.a.BCond(arm64.HS, lZero) // HS handles MinInt64 (-MinInt64 == MinInt64 >= 64 unsigned!)
	if isLeft {
		e.a.LSR(arm64.X16, arm64.X14, arm64.X15)
	} else {
		e.a.LSL(arm64.X16, arm64.X14, arm64.X15)
	}
	e.a.B(lDone)
	e.a.Bind(lZero)
	e.a.MOVZ(arm64.X16, 0, 0)
	e.a.Bind(lDone)
	e.storeG(loc, arm64.X16)
}

func findA64FusedCond(blk *ir.Block) (cmpIdx, notIdx int, invert bool) {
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

func isA64EmptyBackedgeOrPollTramp(blk *ir.Block) bool {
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

func isA64EmptyBackedgeBlock(blk *ir.Block) bool {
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

func idxUsedInBodyA64(reg *ir.LoopRegion) bool {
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

func isZeroBodyLoopA64(reg *ir.LoopRegion) bool {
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

func matchFibRecurrenceA64(reg *ir.LoopRegion) (shiftVar, addVar int, ok bool) {
	if reg.Kind != ir.LoopForInt || reg.Vec != nil || len(reg.Blocks) != 1 {
		return 0, 0, false
	}
	blk := reg.Blocks[0]
	if blk.Term.Kind != ir.TermBackedge || !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) {
		return 0, 0, false
	}
	if idxUsedInBodyA64(reg) {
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

func (e *a64OptEmit) emitZeroBodyLoop(lChunkDone arm64.Label) {
	if e.reg.ZeroBodyTrace {
		e.emitAlgBumpStat(0)
	}
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	if e.reg.Vars[e.idxVar].LiveOut {
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
		if e.reg.HasConstStep && e.reg.ConstStep == 1 {
			e.a.ADD(idxR, idxR, remR)
		} else if e.reg.HasConstStep && e.reg.ConstStep == -1 {
			e.a.SUB(idxR, idxR, remR)
		} else {
			if e.reg.HasConstStep {
				e.a.MOVImm64(arm64.X13, uint64(e.reg.ConstStep))
				e.a.MUL(arm64.X13, remR, arm64.X13)
			} else {
				stepR := e.loadG(e.alloc.ValLoc[e.stepVal], arm64.X13)
				e.a.MUL(arm64.X13, remR, stepR)
			}
			e.a.ADD(idxR, idxR, arm64.X13)
		}
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	}
	e.a.B(lChunkDone)
}

func (e *a64OptEmit) emitFib2xLoop(shiftV, addV int, lScalar, lChunkDone arm64.Label) {
	r0 := a64OptGPRs[e.alloc.VarLoc[shiftV].Phys]
	r1 := a64OptGPRs[e.alloc.VarLoc[addV].Phys]
	// Exact 64-bit modular 2x2 matrix exponentiation M^rem mod 2^64 when rem >= 8.
	{
		rem0 := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
		lSmall := e.a.NewLabel()
		lMatTop := e.a.NewLabel()
		lSkipMul := e.a.NewLabel()
		e.a.CMPImm(rem0, 8)
		e.a.BCond(arm64.LO, lSmall)

		e.a.MOV(arm64.X14, rem0) // n = rem0
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X15)
		if e.reg.ConstStep > 0 {
			e.a.ADD(idxR, idxR, arm64.X14)
		} else {
			e.a.SUB(idxR, idxR, arm64.X14)
		}
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

		// X12=b0, X13=b1, X14=n; scratch X15, X16, X17
		e.a.MOVZ(arm64.X12, 0, 0)
		e.a.MOVZ(arm64.X13, 1, 0)
		e.a.Bind(lMatTop)
		e.a.TBZ(arm64.X14, 0, lSkipMul)
		// t0 = b0*r0 + b1*r1 (X15)
		e.a.MUL(arm64.X15, arm64.X12, r0)
		e.a.MUL(arm64.X16, arm64.X13, r1)
		e.a.ADD(arm64.X15, arm64.X15, arm64.X16)
		// t1 = b1*(r0 + r1) + b0*r1 (X16)
		e.a.ADD(arm64.X16, r0, r1)
		e.a.MUL(arm64.X16, arm64.X16, arm64.X13)
		e.a.MUL(arm64.X17, arm64.X12, r1)
		e.a.ADD(arm64.X16, arm64.X16, arm64.X17)
		e.a.MOV(r0, arm64.X15)
		e.a.MOV(r1, arm64.X16)
		e.a.Bind(lSkipMul)
		e.a.LSRImm(arm64.X14, arm64.X14, 1)
		e.a.CBZ(arm64.X14, lChunkDone)
		// nb0 = b0*b0 + b1*b1 (X15)
		e.a.MUL(arm64.X15, arm64.X12, arm64.X12)
		e.a.MUL(arm64.X16, arm64.X13, arm64.X13)
		e.a.ADD(arm64.X15, arm64.X15, arm64.X16)
		// nb1 = b1*(2*b0 + b1) (X16)
		e.a.ADDShift(arm64.X16, arm64.X13, arm64.X12, arm64.ShiftLSL, 1)
		e.a.MUL(arm64.X16, arm64.X16, arm64.X13)
		e.a.MOV(arm64.X12, arm64.X15)
		e.a.MOV(arm64.X13, arm64.X16)
		e.a.B(lMatTop)
		e.a.Bind(lSmall)
	}
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.MOV(arm64.X15, remR) // save startRem
	lTop := e.a.NewLabel()
	lFixup := e.a.NewLabel()
	e.a.SUBSImm(remR, remR, 2)
	e.a.BCond(arm64.LO, lFixup)
	e.a.Bind(lTop)
	e.a.ADD(r0, r0, r1)
	e.a.ADD(r1, r1, r0)
	e.a.SUBSImm(remR, remR, 2)
	e.a.BCond(arm64.HS, lTop)
	e.a.Bind(lFixup)
	e.a.ADDImm(remR, remR, 2)
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.SUB(arm64.X15, arm64.X15, remR) // done = startRem - rem
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
	if e.reg.ConstStep > 0 {
		e.a.ADD(idxR, idxR, arm64.X15)
	} else {
		e.a.SUB(idxR, idxR, arm64.X15)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	e.a.CBZ(remR, lChunkDone)
}

func hasZeroInitVarA64(reg *ir.LoopRegion) bool {
	for _, lv := range reg.Vars {
		if lv.ZeroInit {
			return true
		}
	}
	return false
}

func hasGuardShapeA64(reg *ir.LoopRegion) bool {
	for _, blk := range reg.Blocks {
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && (blk.Insts[i].Op == ir.OpGuardShape || blk.Insts[i].Op == ir.OpGuardShapeDyn) {
				return true
			}
		}
	}
	return false
}

func hasGuardSelfShapeA64(reg *ir.LoopRegion) bool {
	for i := range reg.Preheader {
		if !reg.Preheader[i].Dead && reg.Preheader[i].Op == ir.OpGuardSelfShape {
			return true
		}
	}
	return false
}

func hasArrStoreA64(reg *ir.LoopRegion) bool {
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
// intermediate sum.
func (e *a64OptEmit) emitAlgR4(p *ir.AlgPlan, lChunkDone arm64.Label) {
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

// emitPredHitCount computes exact k_true into X12 for step in {+1, -1}, clobbering X12..X16.
// Supports both power-of-2 bitmasks (PredMod == 0) and arbitrary positive moduli (PredMod in [2, 1<<30]).
func (e *a64OptEmit) emitPredHitCount(p *ir.AlgPlan) {
	if p.PredMod > 0 {
		lIdxPos := e.a.NewLabel()
		lDPos := e.a.NewLabel()
		lNoExtra := e.a.NewLabel()
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
		e.a.MOVImm64(arm64.X14, uint64(p.PredMod))
		e.a.SDIV(arm64.X13, remR, arm64.X14)              // X13 = q
		e.a.MSUB(arm64.X15, arm64.X13, arm64.X14, remR)   // X15 = r in [0, m-1]

		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
		e.a.SDIV(arm64.X16, idxR, arm64.X14)
		e.a.MSUB(arm64.X16, arm64.X16, arm64.X14, idxR)   // X16 = idx % m (signed)
		e.a.TBZ(arm64.X16, 63, lIdxPos)
		e.a.ADD(arm64.X16, arm64.X16, arm64.X14)
		e.a.Bind(lIdxPos)                                 // X16 = idxMod in [0, m-1]

		e.a.MOVImm64(arm64.X12, uint64(p.PredTarget))
		if p.ConstStep == 1 {
			e.a.SUB(arm64.X12, arm64.X12, arm64.X16)      // target - idxMod
		} else {
			e.a.SUB(arm64.X12, arm64.X16, arm64.X12)      // idxMod - target
		}
		e.a.TBZ(arm64.X12, 63, lDPos)
		e.a.ADD(arm64.X12, arm64.X12, arm64.X14)
		e.a.Bind(lDPos)                                   // X12 = d in [0, m-1]

		e.a.CMP(arm64.X12, arm64.X15)
		e.a.BCond(arm64.HS, lNoExtra)
		e.a.ADDImm(arm64.X13, arm64.X13, 1)
		e.a.Bind(lNoExtra)
		e.a.MOV(arm64.X12, arm64.X13)
		return
	}
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if remR != arm64.X12 {
		e.a.MOV(arm64.X12, remR)
	}
	e.a.LSRImm(arm64.X13, arm64.X12, p.PredShift) // X13 = rem >> p
	e.a.MOVImm64(arm64.X14, uint64(p.PredMask))
	e.a.AND(arm64.X15, arm64.X12, arm64.X14) // X15 = rem & mask

	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
	e.a.AND(arm64.X12, idxR, arm64.X14) // X12 = idx & mask
	e.a.MOVImm64(arm64.X16, uint64(p.PredTarget))
	if p.ConstStep == 1 {
		e.a.SUB(arm64.X12, arm64.X16, arm64.X12) // target - (idx & mask)
	} else {
		e.a.SUB(arm64.X12, arm64.X12, arm64.X16) // (idx & mask) - target
	}
	e.a.AND(arm64.X12, arm64.X12, arm64.X14) // X12 = d
	e.a.CMP(arm64.X12, arm64.X15)
	lNoExtra := e.a.NewLabel()
	e.a.BCond(arm64.HS, lNoExtra)
	e.a.ADDImm(arm64.X13, arm64.X13, 1)
	e.a.Bind(lNoExtra)
	e.a.MOV(arm64.X12, arm64.X13)
}

func (e *a64OptEmit) emitPredAddFInvFast(p *ir.AlgPlan, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	lExact := e.a.NewLabel()
	lPredFinish := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 4)
	e.a.BCond(arm64.LO, lFallback)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lFallback)

	// X12 = exact hit count k_true in [0, rem].
	e.emitPredHitCount(p)
	e.a.CBZ(arm64.X12, lPredFinish)

	var xF arm64.FReg
	if p.PredIsSlot {
		tblR := e.loadG(e.alloc.ValLoc[p.PredTblVal], arm64.X13)
		e.a.LDRW(arm64.X14, tblR, jitTblShapeRef)
		e.a.MOVImm32(arm64.X15, p.PredShape)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, lFallback)
		e.a.LDRB(arm64.X14, tblR, jitTblFlags)
		e.c.branchBitSet(arm64.X14, jitTblFlagIsProtoBit, lFallback)
		e.a.LDRW(arm64.X14, tblR, jitTblStorageRef)
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X14, lExt)
		e.a.ADDImm(arm64.X15, tblR, uint32(jitTblInlineSlots))
		e.a.B(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(arm64.X14, arm64.X15, arm64.X16)
		e.a.Bind(lBase)
		off := p.PredSlotIdx * 16
		if off <= 504 {
			e.a.LDP(arm64.X13, arm64.X14, arm64.X15, off)
		} else {
			e.a.ADDImm(arm64.X15, arm64.X15, uint32(off))
			e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
		}
		e.a.CMPImm(arm64.X14, uint32(tagFloat))
		e.a.BCond(arm64.NE, lFallback)
		e.a.FMOVToF(arm64.D28, arm64.X13)
		xF = arm64.D28
	} else {
		xF = e.loadF(e.alloc.ValLoc[p.R4InvVal], arm64.D28)
	}
	e.a.FMOVToG(arm64.X13, xF)
	e.a.ANDImm(arm64.X14, arm64.X13, 0xFFFFFFFFF)
	e.a.CBNZ(arm64.X14, lFallback)
	e.a.LSRImm(arm64.X13, arm64.X13, 52)
	e.a.ANDImm(arm64.X13, arm64.X13, 0x7FF)
	e.a.SUBImm(arm64.X14, arm64.X13, 500)
	e.a.CMPImm(arm64.X14, 1000)
	e.a.BCond(arm64.HI, lFallback)

	sF := e.loadF(e.alloc.VarLoc[p.R4AccVar], arm64.D29)
	e.a.FMOVToG(arm64.X14, sF)
	e.a.CBZ(arm64.X14, lExact)
	e.a.ANDImm(arm64.X15, arm64.X14, 0xFFFFF)
	e.a.CBNZ(arm64.X15, lFallback)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lFallback)
	e.a.SUB(arm64.X14, arm64.X14, arm64.X13)
	e.a.ADDImm(arm64.X14, arm64.X14, 2)
	e.a.CMPImm(arm64.X14, 36)
	e.a.BCond(arm64.HI, lFallback)

	e.a.Bind(lExact)
	e.a.SCVTF(arm64.D30, arm64.X12)
	e.a.FMUL(arm64.D30, arm64.D30, xF)
	e.a.FADD(sF, sF, arm64.D30)
	e.storeF(e.alloc.VarLoc[p.R4AccVar], sF)

	e.a.Bind(lPredFinish)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X13)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(6)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *a64OptEmit) emitSwapRotKFast(p *ir.AlgPlan, lChunkDone arm64.Label) {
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
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, uint32(k))
	e.a.BCond(arm64.LO, lFallback)

	// Guard all K tables have expected ShapeRef, !isProto, and tagFloat at SwapSlot;
	// store x_0..x_{K-1} into optSpill[28..28+K-1].
	for i := 0; i < k; i++ {
		tblR := e.loadG(e.alloc.VarLoc[p.SwapTbls[i]], arm64.X12)
		e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
		e.a.MOVImm32(arm64.X14, p.SwapShape)
		e.a.CMP(arm64.X13, arm64.X14)
		e.a.BCond(arm64.NE, lFallback)
		e.a.LDRB(arm64.X13, tblR, jitTblFlags)
		e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, lFallback)
		e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X13, lExt)
		e.a.ADDImm(arm64.X15, tblR, uint32(jitTblInlineSlots))
		e.a.B(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(arm64.X13, arm64.X15, arm64.X14)
		e.a.Bind(lBase)
		off := p.SwapSlot * 16
		if off <= 504 {
			e.a.LDP(arm64.X13, arm64.X14, arm64.X15, off)
		} else {
			e.a.ADDImm(arm64.X15, arm64.X15, uint32(off))
			e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
		}
		e.a.CMPImm(arm64.X14, uint32(tagFloat))
		e.a.BCond(arm64.NE, lFallback)
		e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+int32((28+i)*8))
	}

	sF := e.loadF(e.alloc.VarLoc[p.R4AccVar], arm64.D30)
	if sF != arm64.D30 {
		e.a.FMOV(arm64.D30, sF)
	}

	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, uint32(k))
	e.a.BCond(arm64.LO, lSeq)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lSeq)

	// Guard all x_i: low 36 bits == 0, e_i in [500, 1500], maxE - minE <= 1.
	for i := 0; i < k; i++ {
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+int32((28+i)*8))
		e.a.ANDImm(arm64.X14, arm64.X13, 0xFFFFFFFFF)
		e.a.CBNZ(arm64.X14, lSeq)
		e.a.LSRImm(arm64.X13, arm64.X13, 52)
		e.a.ANDImm(arm64.X13, arm64.X13, 0x7FF)
		e.a.SUBImm(arm64.X14, arm64.X13, 500)
		e.a.CMPImm(arm64.X14, 1000)
		e.a.BCond(arm64.HI, lSeq)
		if i == 0 {
			e.a.MOV(arm64.X15, arm64.X13) // minE
			e.a.MOV(arm64.X16, arm64.X13) // maxE
		} else {
			e.a.CMP(arm64.X13, arm64.X15)
			e.a.CSEL(arm64.X15, arm64.X13, arm64.X15, arm64.LT)
			e.a.CMP(arm64.X13, arm64.X16)
			e.a.CSEL(arm64.X16, arm64.X13, arm64.X16, arm64.GT)
			e.a.SUB(arm64.X14, arm64.X16, arm64.X15)
			e.a.CMPImm(arm64.X14, 1)
			e.a.BCond(arm64.HI, lSeq)
		}
	}

	// Check s: +0.0 OR (low 20 bits == 0, es in [500, 1500], -2 <= es - minE <= 32).
	e.a.FMOVToG(arm64.X14, arm64.D30)
	e.a.CBZ(arm64.X14, lDyadicSOK)
	e.a.ANDImm(arm64.X13, arm64.X14, 0xFFFFF)
	e.a.CBNZ(arm64.X13, lSeq)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X13, arm64.X14, 500)
	e.a.CMPImm(arm64.X13, 1000)
	e.a.BCond(arm64.HI, lSeq)
	e.a.SUB(arm64.X14, arm64.X14, arm64.X15)
	e.a.ADDImm(arm64.X14, arm64.X14, 2)
	e.a.CMPImm(arm64.X14, 34)
	e.a.BCond(arm64.HI, lSeq)

	e.a.Bind(lDyadicSOK)
	e.a.LDRD(arm64.D29, a64Ctx, jitCtxOptSpill+28*8)
	for i := 1; i < k; i++ {
		e.a.LDRD(arm64.D28, a64Ctx, jitCtxOptSpill+int32((28+i)*8))
		e.a.FADD(arm64.D29, arm64.D29, arm64.D28)
	}
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if k == 4 {
		e.a.LSRImm(arm64.X13, remR, 2)
	} else {
		e.a.MOVImm64(arm64.X14, uint64(k))
		e.a.SDIV(arm64.X13, remR, arm64.X14)
	}
	e.a.SCVTF(arm64.D31, arm64.X13)
	e.a.FMUL(arm64.D31, arm64.D31, arm64.D29)
	e.a.FADD(arm64.D30, arm64.D30, arm64.D31)
	e.a.B(lTail)

	e.a.Bind(lSeq)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if k == 4 {
		e.a.LSRImm(arm64.X13, remR, 2)
	} else {
		e.a.MOVImm64(arm64.X14, uint64(k))
		e.a.SDIV(arm64.X13, remR, arm64.X14)
	}
	e.a.CBZ(arm64.X13, lTail)
	e.a.Bind(lSeqTop)
	for i := 0; i < k; i++ {
		e.a.LDRD(arm64.D28, a64Ctx, jitCtxOptSpill+int32((28+i)*8))
		e.a.FADD(arm64.D30, arm64.D30, arm64.D28)
	}
	e.a.SUBSImm(arm64.X13, arm64.X13, 1)
	e.a.BCond(arm64.NE, lSeqTop)

	e.a.Bind(lTail)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if k == 4 {
		e.a.ANDImm(arm64.X15, remR, 3)
	} else {
		e.a.MOVImm64(arm64.X14, uint64(k))
		e.a.SDIV(arm64.X13, remR, arm64.X14)
		e.a.MSUB(arm64.X15, arm64.X13, arm64.X14, remR)
	}
	e.a.CBZ(arm64.X15, lDone)
	for i := 0; i < k; i++ {
		ti := e.loadG(e.alloc.VarLoc[p.SwapTbls[i]], arm64.X12)
		e.a.STR(ti, a64Ctx, jitCtxOptSpill+int32((24+i)*8))
	}
	for t := 1; t < k; t++ {
		lNext := e.a.NewLabel()
		e.a.CMPImm(arm64.X15, uint32(t))
		e.a.BCond(arm64.NE, lNext)
		for j := 0; j < t; j++ {
			e.a.LDRD(arm64.D28, a64Ctx, jitCtxOptSpill+int32((28+j)*8))
			e.a.FADD(arm64.D30, arm64.D30, arm64.D28)
		}
		for i := 0; i < k; i++ {
			e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+int32((24+(i+t)%k)*8))
			e.storeG(e.alloc.VarLoc[p.SwapTbls[i]], arm64.X12)
		}
		e.a.B(lDone)
		e.a.Bind(lNext)
	}

	e.a.Bind(lDone)
	e.storeF(e.alloc.VarLoc[p.R4AccVar], arm64.D30)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X13)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(6)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *a64OptEmit) emitSwapAddFFast(p *ir.AlgPlan, lChunkDone arm64.Label) {
	if p.SwapK > 2 {
		e.emitSwapRotKFast(p, lChunkDone)
		return
	}
	lFallback := e.a.NewLabel()
	lSeq := e.a.NewLabel()
	lSeqTop := e.a.NewLabel()
	lOdd := e.a.NewLabel()
	lDone := e.a.NewLabel()
	lDyadicSOK := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 2)
	e.a.BCond(arm64.LO, lFallback)

	loadSlotFlt := func(tblVar int, dst arm64.FReg) {
		tblR := e.loadG(e.alloc.VarLoc[tblVar], arm64.X12)
		e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
		e.a.MOVImm32(arm64.X14, p.SwapShape)
		e.a.CMP(arm64.X13, arm64.X14)
		e.a.BCond(arm64.NE, lFallback)
		e.a.LDRB(arm64.X13, tblR, jitTblFlags)
		e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, lFallback)
		e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X13, lExt)
		e.a.ADDImm(arm64.X15, tblR, uint32(jitTblInlineSlots))
		e.a.B(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(arm64.X13, arm64.X15, arm64.X14)
		e.a.Bind(lBase)
		off := p.SwapSlot * 16
		if off <= 504 {
			e.a.LDP(arm64.X13, arm64.X14, arm64.X15, off)
		} else {
			e.a.ADDImm(arm64.X15, arm64.X15, uint32(off))
			e.a.LDP(arm64.X13, arm64.X14, arm64.X15, 0)
		}
		e.a.CMPImm(arm64.X14, uint32(tagFloat))
		e.a.BCond(arm64.NE, lFallback)
		e.a.FMOVToF(dst, arm64.X13)
	}
	loadSlotFlt(p.SwapTblA, arm64.D28) // xa
	loadSlotFlt(p.SwapTblB, arm64.D29) // xb
	sF := e.loadF(e.alloc.VarLoc[p.R4AccVar], arm64.D30)
	if sF != arm64.D30 {
		e.a.FMOV(arm64.D30, sF)
	}

	// Fast dyadic pair reduction when 4 <= rem <= 65536.
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 4)
	e.a.BCond(arm64.LO, lSeq)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lSeq)

	// Check xa: low 36 bits == 0, ea in [500, 1500].
	e.a.FMOVToG(arm64.X13, arm64.D28)
	e.a.ANDImm(arm64.X14, arm64.X13, 0xFFFFFFFFF)
	e.a.CBNZ(arm64.X14, lSeq)
	e.a.LSRImm(arm64.X13, arm64.X13, 52)
	e.a.ANDImm(arm64.X13, arm64.X13, 0x7FF)
	e.a.SUBImm(arm64.X14, arm64.X13, 500)
	e.a.CMPImm(arm64.X14, 1000)
	e.a.BCond(arm64.HI, lSeq)

	// Check xb: low 36 bits == 0, eb in [500, 1500], |ea - eb| <= 1.
	e.a.FMOVToG(arm64.X14, arm64.D29)
	e.a.ANDImm(arm64.X15, arm64.X14, 0xFFFFFFFFF)
	e.a.CBNZ(arm64.X15, lSeq)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lSeq)
	e.a.SUB(arm64.X15, arm64.X13, arm64.X14)
	e.a.ADDImm(arm64.X15, arm64.X15, 1)
	e.a.CMPImm(arm64.X15, 2)
	e.a.BCond(arm64.HI, lSeq)
	// X13 = min(ea, eb).
	e.a.CMP(arm64.X14, arm64.X13)
	e.a.CSEL(arm64.X13, arm64.X14, arm64.X13, arm64.LT)

	// Check s: +0.0 OR (low 20 bits == 0, es in [500, 1500], -2 <= es - minE <= 34).
	e.a.FMOVToG(arm64.X14, arm64.D30)
	e.a.CBZ(arm64.X14, lDyadicSOK)
	e.a.ANDImm(arm64.X15, arm64.X14, 0xFFFFF)
	e.a.CBNZ(arm64.X15, lSeq)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lSeq)
	e.a.SUB(arm64.X14, arm64.X14, arm64.X13)
	e.a.ADDImm(arm64.X14, arm64.X14, 2)
	e.a.CMPImm(arm64.X14, 36)
	e.a.BCond(arm64.HI, lSeq)

	e.a.Bind(lDyadicSOK)
	e.a.FADD(arm64.D29, arm64.D29, arm64.D28) // pairSum = xb + xa (exact)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.LSRImm(arm64.X13, remR, 1) // pairs = rem >> 1
	e.a.SCVTF(arm64.D31, arm64.X13)
	e.a.FMUL(arm64.D31, arm64.D31, arm64.D29)
	e.a.FADD(arm64.D30, arm64.D30, arm64.D31)
	e.a.B(lOdd)

	e.a.Bind(lSeq)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.LSRImm(arm64.X13, remR, 1)
	e.a.Bind(lSeqTop)
	e.a.FADD(arm64.D30, arm64.D30, arm64.D28)
	e.a.FADD(arm64.D30, arm64.D30, arm64.D29)
	e.a.SUBSImm(arm64.X13, arm64.X13, 1)
	e.a.BCond(arm64.NE, lSeqTop)

	e.a.Bind(lOdd)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.ANDImm(arm64.X13, remR, 1)
	e.a.CBZ(arm64.X13, lDone)
	e.a.FADD(arm64.D30, arm64.D30, arm64.D28) // odd tail: s += xa
	tA := e.loadG(e.alloc.VarLoc[p.SwapTblA], arm64.X12)
	if tA != arm64.X12 {
		e.a.MOV(arm64.X12, tA)
	}
	tB := e.loadG(e.alloc.VarLoc[p.SwapTblB], arm64.X14)
	if tB != arm64.X14 {
		e.a.MOV(arm64.X14, tB)
	}
	e.storeG(e.alloc.VarLoc[p.SwapTblA], arm64.X14)
	e.storeG(e.alloc.VarLoc[p.SwapTblB], arm64.X12)

	e.a.Bind(lDone)
	e.storeF(e.alloc.VarLoc[p.R4AccVar], arm64.D30)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X13)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(6)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *a64OptEmit) emitMetaNewIndexIncStep(tblVal, valVal ir.ValID, valIsFloat bool, shapeRef, ownShapeRef uint32, icSlot, slot int32, protoIdx uint32, delta int64, isChunkFast bool, lChunkDone, fail arm64.Label) {
	_ = shapeRef
	lMetaPath := e.a.NewLabel()
	lStepDone := e.a.NewLabel()
	lOwnStore := e.a.NewLabel()
	lTryMeta := e.a.NewLabel()
	tblR := e.loadG(e.alloc.ValLoc[tblVal], arm64.X12)
	e.a.LDRB(arm64.X13, tblR, jitTblFlags)
	e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, fail)
	if ownShapeRef != 0 && slot >= 0 && valVal != ir.NoVal {
		e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
		e.a.CBNZ(arm64.X13, lTryMeta)
		e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
		e.a.MOVImm32(arm64.X14, ownShapeRef)
		e.a.CMP(arm64.X13, arm64.X14)
		e.a.BCond(arm64.NE, fail)
		e.a.LDRW(arm64.X13, tblR, jitTblSlotsLen)
		e.a.MOVImm32(arm64.X14, uint32(slot))
		e.a.CMPW(arm64.X14, arm64.X13)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
		lOExt := e.a.NewLabel()
		lOBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X13, lOExt)
		e.a.ADDImm(arm64.X15, tblR, uint32(jitTblInlineSlots))
		e.a.B(lOBase)
		e.a.Bind(lOExt)
		e.c.emitResolveSmall(arm64.X13, arm64.X15, arm64.X14)
		e.a.Bind(lOBase)
		oOff := slot * 16
		if oOff > 504 {
			e.a.ADDImm(arm64.X15, arm64.X15, uint32(oOff))
			oOff = 0
		}
		e.a.LDR(arm64.X14, arm64.X15, oOff+jitValTag)
		e.a.CMPImm(arm64.X14, uint32(tagNil))
		e.a.BCond(arm64.EQ, fail)
		e.a.B(lOwnStore)
	}

	e.a.Bind(lTryMeta)
	e.a.LDRW(arm64.X13, tblR, jitTblMetaRef)
	e.a.CBZ(arm64.X13, fail)
	if slot >= 0 {
		e.a.LDRW(arm64.X13, tblR, jitTblSlotsLen)
		e.a.MOVImm32(arm64.X14, uint32(slot))
		e.a.CMPW(arm64.X14, arm64.X13)
		e.a.BCond(arm64.HS, fail)
		e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
		lExt := e.a.NewLabel()
		lBase := e.a.NewLabel()
		e.a.CBNZ(arm64.X13, lExt)
		e.a.ADDImm(arm64.X15, tblR, uint32(jitTblInlineSlots))
		e.a.B(lBase)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(arm64.X13, arm64.X15, arm64.X14)
		e.a.Bind(lBase)
		off := slot * 16
		if off > 504 {
			e.a.ADDImm(arm64.X15, arm64.X15, uint32(off))
			off = 0
		}
		e.a.LDR(arm64.X14, arm64.X15, off+jitValTag)
		e.a.CMPImm(arm64.X14, uint32(tagNil))
		e.a.BCond(arm64.EQ, lMetaPath)
		if valVal == ir.NoVal {
			e.a.B(fail)
		} else {
			e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
			e.a.MOVImm32(arm64.X14, shapeRef)
			e.a.CMP(arm64.X13, arm64.X14)
			e.a.BCond(arm64.NE, fail)
			storeOff := slot * 16
			if storeOff > 504 {
				storeOff = 0
			}
			e.a.Bind(lOwnStore)
			if valIsFloat {
				valF := e.loadF(e.alloc.ValLoc[valVal], arm64.D24)
				e.a.FMOVToG(arm64.X13, valF)
				e.a.MOVZ(arm64.X14, uint16(tagFloat), 0)
				e.a.STP(arm64.X13, arm64.X14, arm64.X15, storeOff)
			} else {
				valR := e.loadG(e.alloc.ValLoc[valVal], arm64.X13)
				e.a.STP(valR, arm64.XZR, arm64.X15, storeOff)
			}
			e.a.B(lStepDone)
		}
	}

	e.a.Bind(lMetaPath)
	e.a.LDR(arm64.X13, a64Ctx, jitCtxCurBP)
	e.a.LDR(arm64.X13, arm64.X13, jitBPIC)
	e.a.MOVImm64(arm64.X14, uint64(int64(icSlot)*int64(jitICSize)))
	e.a.ADD(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRB(arm64.X14, arm64.X13, jitICKind)
	e.a.CMPImm(arm64.X14, uint32(icMetaNewIndex))
	e.a.BCond(arm64.NE, fail)
	e.a.LDRW(arm64.X14, arm64.X13, jitICShapeRef)
	e.a.LDRW(arm64.X15, tblR, jitTblShapeRef)
	e.a.CMP(arm64.X14, arm64.X15)
	if isChunkFast {
		lShapeOK := e.a.NewLabel()
		e.a.BCond(arm64.EQ, lShapeOK)
		cntR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
		if cntR != arm64.X12 {
			e.a.MOV(arm64.X12, cntR)
		}
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
		e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
		e.a.SUBImm(arm64.X12, arm64.X12, 1)
		e.c.storeReg(int(e.reg.ForBase), arm64.X12, arm64.XZR)
		e.emitStoreForStepAndIdx(int(e.reg.ForBase))
		e.a.B(e.c.pcLabels[e.reg.BodyPC])
		e.a.Bind(lShapeOK)
	} else {
		e.a.BCond(arm64.NE, fail)
	}
	e.a.LDRW(arm64.X14, arm64.X13, jitICSlot)
	e.a.MOVImm32(arm64.X15, uint32(slot))
	e.a.CMPW(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, fail)
	e.a.LDR(arm64.X14, arm64.X13, jitICEpoch)
	e.a.LDR(arm64.X15, a64Ctx, jitCtxProtoEpoch)
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, fail)
	e.a.LDP(arm64.X13, arm64.X14, arm64.X13, jitICVal)
	e.a.CMPImm(arm64.X14, uint32(tagClosure))
	e.a.BCond(arm64.NE, fail)
	e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRW(arm64.X14, arm64.X13, jitClProtoIdx)
	e.a.MOVImm32(arm64.X15, protoIdx)
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, fail)
	e.a.LDRW(arm64.X13, arm64.X13, jitClUpvalsRef)
	e.a.CBZ(arm64.X13, fail)
	e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRW(arm64.X13, arm64.X13, 0)
	e.a.CBZ(arm64.X13, fail)
	e.c.emitResolveSmall(arm64.X13, arm64.X13, arm64.X14)
	e.a.LDRW(arm64.X14, arm64.X13, jitUvOwnerRef)
	lUvOpen := e.a.NewLabel()
	lUvReady := e.a.NewLabel()
	e.a.CBNZ(arm64.X14, lUvOpen)
	e.a.ADDImm(arm64.X13, arm64.X13, uint32(jitUvClosed))
	e.a.B(lUvReady)
	e.a.Bind(lUvOpen)
	e.a.LDRW(arm64.X15, a64Ctx, jitCtxThSelf)
	e.a.CMPW(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, fail)
	e.a.LDRSW(arm64.X14, arm64.X13, jitUvStackIdx)
	e.a.ADDShift(arm64.X13, a64Stack, arm64.X14, arm64.ShiftLSL, 4)
	e.a.Bind(lUvReady)
	e.a.LDR(arm64.X14, arm64.X13, jitValTag)
	e.a.CBNZ(arm64.X14, fail)
	e.a.LDR(arm64.X14, arm64.X13, jitValBits)
	if isChunkFast {
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
		if delta == 1 {
			e.a.ADD(arm64.X14, arm64.X14, remR)
		} else {
			e.a.MOVImm64(arm64.X15, uint64(delta))
			e.a.MUL(arm64.X15, arm64.X15, remR)
			e.a.ADD(arm64.X14, arm64.X14, arm64.X15)
		}
		e.a.STR(arm64.X14, arm64.X13, jitValBits)
	} else {
		e.a.MOVImm64(arm64.X15, uint64(delta))
		e.a.ADD(arm64.X14, arm64.X14, arm64.X15)
		e.a.STR(arm64.X14, arm64.X13, jitValBits)
	}

	e.a.Bind(lStepDone)
	if isChunkFast {
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
		if e.reg.ConstStep == 1 {
			e.a.ADD(idxR, idxR, remR)
		} else {
			e.a.SUB(idxR, idxR, remR)
		}
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
		e.a.B(lChunkDone)
	}
}

func (e *a64OptEmit) emitMetaNewIndexIncFast(mni *ir.MetaNewIndexPlan, lChunkDone arm64.Label) {
	lSkip := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 2)
	e.a.BCond(arm64.LO, lSkip)
	e.emitMetaNewIndexIncStep(mni.TblVal, mni.Val, mni.ValIsFloat, mni.ShapeRef, mni.OwnShapeRef, mni.ICSlot, mni.Slot, mni.ProtoIdx, mni.Delta, true, lChunkDone, e.deopt)
	e.a.Bind(lSkip)
}

func (e *a64OptEmit) emitIdempSlotStore(is *ir.IdempSlotStorePlan, lChunkDone arm64.Label) {
	lSkip := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 2)
	e.a.BCond(arm64.LO, lSkip)

	tblR := e.loadG(e.alloc.ValLoc[is.TblVal], arm64.X12)
	e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
	e.a.MOVImm32(arm64.X14, is.ShapeRef)
	e.a.CMP(arm64.X13, arm64.X14)
	e.a.BCond(arm64.NE, e.deopt)
	e.a.LDRB(arm64.X13, tblR, jitTblFlags)
	e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, e.deopt)
	e.a.LDRW(arm64.X13, tblR, jitTblStorageRef)
	lExt := e.a.NewLabel()
	lBase := e.a.NewLabel()
	e.a.CBNZ(arm64.X13, lExt)
	e.a.ADDImm(arm64.X15, tblR, uint32(jitTblInlineSlots))
	e.a.B(lBase)
	e.a.Bind(lExt)
	e.c.emitResolveSmall(arm64.X13, arm64.X15, arm64.X14)
	e.a.Bind(lBase)

	off := is.SlotIdx * 16
	if off <= 504 {
		e.a.LDR(arm64.X14, arm64.X15, off+jitValTag)
	} else {
		e.a.ADDImm(arm64.X15, arm64.X15, uint32(off))
		e.a.LDR(arm64.X14, arm64.X15, jitValTag)
		off = 0
	}
	// Require non-nil own slot so __newindex can never be skipped.
	e.a.CMPImm(arm64.X14, uint32(tagNil))
	e.a.BCond(arm64.EQ, e.deopt)

	if is.ValIsFloat {
		valF := e.loadF(e.alloc.ValLoc[is.Val], arm64.D24)
		e.a.FMOVToG(arm64.X13, valF)
		e.a.MOVZ(arm64.X14, uint16(tagFloat), 0)
		e.a.STP(arm64.X13, arm64.X14, arm64.X15, off)
	} else {
		valR := e.loadG(e.alloc.ValLoc[is.Val], arm64.X13)
		e.a.STP(valR, arm64.XZR, arm64.X15, off)
	}

	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	e.a.B(lChunkDone)
	e.a.Bind(lSkip)
}

func (e *a64OptEmit) emitPureAddFInvFast(accVar int, invVal ir.ValID, trace bool, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	lExact := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 4)
	e.a.BCond(arm64.LO, lFallback)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lFallback)

	xF := e.loadF(e.alloc.ValLoc[invVal], arm64.D28)
	e.a.FMOVToG(arm64.X13, xF)
	e.a.ANDImm(arm64.X14, arm64.X13, 0xFFFFFFFFF)
	e.a.CBNZ(arm64.X14, lFallback)
	e.a.LSRImm(arm64.X13, arm64.X13, 52)
	e.a.ANDImm(arm64.X13, arm64.X13, 0x7FF)
	e.a.SUBImm(arm64.X14, arm64.X13, 500)
	e.a.CMPImm(arm64.X14, 1000)
	e.a.BCond(arm64.HI, lFallback)

	sF := e.loadF(e.alloc.VarLoc[accVar], arm64.D29)
	e.a.FMOVToG(arm64.X14, sF)
	e.a.CBZ(arm64.X14, lExact)
	e.a.ANDImm(arm64.X15, arm64.X14, 0xFFFFF)
	e.a.CBNZ(arm64.X15, lFallback)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lFallback)
	e.a.SUB(arm64.X14, arm64.X14, arm64.X13)
	e.a.ADDImm(arm64.X14, arm64.X14, 2)
	e.a.CMPImm(arm64.X14, 36)
	e.a.BCond(arm64.HI, lFallback)

	e.a.Bind(lExact)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.SCVTF(arm64.D30, remR)
	e.a.FMUL(arm64.D30, arm64.D30, xF)
	e.a.FADD(sF, sF, arm64.D30)
	e.storeF(e.alloc.VarLoc[accVar], sF)

	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if trace {
		e.emitAlgBumpStat(6)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if trace {
		e.emitAlgBumpStat(7)
	}
}

func a64VecRegDeadAfter(rest []ir.VecInst, vr int) bool {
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

func canUnrollVec2xA64(plan *ir.VecPlan) bool {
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

func (e *a64OptEmit) emitPeriodicAddFArrFast(pa ir.PeriodicAddFArr, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	lScanTop := e.a.NewLabel()
	lChkE0 := e.a.NewLabel()
	lElemZero := e.a.NewLabel()
	lExact := e.a.NewLabel()

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.MOVImm32(arm64.X13, uint32(2*pa.Period))
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.LO, lFallback)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lFallback)

	baseR := a64OptGPRs[e.alloc.ValLoc[pa.ArrVal].Phys]
	lScalarScan := e.a.NewLabel()
	lAccCheck := e.a.NewLabel()

	if !pa.IsTableField && (pa.Stride == 1 || pa.Stride == 2) && pa.Period >= 4 && pa.Period%2 == 0 {
		// 2-wide NEON branchless fast scan for homogeneous exact-dyadic periods:
		// verifies every element has low36 == 0 and exponent == e0 in [500, 1500].
		// Any 0, -0.0, NaN, Inf, subnormal, non-dyadic, or mixed exponent falls through
		// cleanly to lScalarScan (exact original semantics).
		lVecLoop := e.a.NewLabel()
		e.a.LDR(arm64.X14, baseR, 0)
		e.a.CBZ(arm64.X14, lScalarScan)
		e.a.MOVImm64(arm64.X15, 0xFFFFFFFFF)
		e.a.AND(arm64.X15, arm64.X14, arm64.X15)
		e.a.CBNZ(arm64.X15, lFallback)
		e.a.LSRImm(arm64.X14, arm64.X14, 52)
		e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
		e.a.SUBImm(arm64.X15, arm64.X14, 500)
		e.a.CMPImm(arm64.X15, 1000)
		e.a.BCond(arm64.HI, lFallback)
		e.a.STR(arm64.X14, a64Ctx, jitCtxOptVecTmp)

		// D24 = {expAndLowMask, expAndLowMask}, D25 = {e0<<52, e0<<52},
		// D26 = bad bits, D30 = 2-lane float64 sum.
		e.a.MOVImm64(arm64.X15, uint64(0x7FF0000FFFFFFFFF))
		e.a.DUP2DGPR(arm64.D24, arm64.X15)
		e.a.LSLImm(arm64.X14, arm64.X14, 52)
		e.a.DUP2DGPR(arm64.D25, arm64.X14)
		e.a.MOVI2DZero(arm64.D26)
		e.a.MOVI2DZero(arm64.D30)
		e.a.MOVImm32(arm64.X12, 0)
		if pa.Stride == 1 {
			e.a.MOVImm32(arm64.X16, uint32(pa.Period*8))
		} else {
			e.a.MOVImm32(arm64.X16, uint32(pa.Period*16))
		}

		e.a.Bind(lVecLoop)
		if pa.Stride == 1 {
			e.a.LDRQReg(arm64.D28, baseR, arm64.X12)
			e.a.ADDImm(arm64.X12, arm64.X12, 16)
		} else {
			// Load exact two 8-byte scalars (zero over-read past element (Period-1)*2).
			e.a.ADD(arm64.X13, baseR, arm64.X12)
			e.a.LDR(arm64.X14, arm64.X13, 0)
			e.a.LDR(arm64.X15, arm64.X13, 16)
			e.a.FMOVToF(arm64.D28, arm64.X14)
			e.a.INSD1(arm64.D28, arm64.X15)
			e.a.ADDImm(arm64.X12, arm64.X12, 32)
		}
		e.a.FADD2D(arm64.D30, arm64.D30, arm64.D28)
		e.a.AND16B(arm64.D28, arm64.D28, arm64.D24)
		e.a.EOR16B(arm64.D28, arm64.D28, arm64.D25)
		e.a.ORR16B(arm64.D26, arm64.D26, arm64.D28)
		e.a.CMP(arm64.X12, arm64.X16)
		e.a.BCond(arm64.LO, lVecLoop)

		e.a.FMOVToG(arm64.X14, arm64.D26)
		e.a.UMOVD1(arm64.X15, arm64.D26)
		e.a.ORR(arm64.X14, arm64.X14, arm64.X15)
		e.a.CBNZ(arm64.X14, lScalarScan)
		e.a.FADDPD(arm64.D30, arm64.D30)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptVecTmp)
		e.a.B(lAccCheck)
	}

	e.a.Bind(lScalarScan)
	e.a.FMOVToF(arm64.D30, arm64.XZR)
	e.a.MOVImm64(arm64.X13, ^uint64(0))
	e.a.STR(arm64.X13, a64Ctx, jitCtxOptVecTmp)
	e.a.MOVImm32(arm64.X12, 0)

	e.a.Bind(lScanTop)
	e.a.ADD(arm64.X13, baseR, arm64.X12)
	if pa.IsTableField {
		e.a.LDP(arm64.X14, arm64.X15, arm64.X13, 0)
		e.a.CMPImm(arm64.X15, uint32(tagTable))
		e.a.BCond(arm64.NE, lFallback)
		e.c.emitResolveSmall(arm64.X14, arm64.X14, arm64.X15)
		e.a.LDRW(arm64.X15, arm64.X14, jitTblShapeRef)
		e.a.MOVImm32(arm64.X16, pa.ShapeRef)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.BCond(arm64.NE, lFallback)
		e.a.LDRB(arm64.X15, arm64.X14, jitTblFlags)
		e.c.branchBitSet(arm64.X15, jitTblFlagIsProtoBit, lFallback)
		lExt := e.a.NewLabel()
		lSlots := e.a.NewLabel()
		e.a.LDRW(arm64.X15, arm64.X14, jitTblStorageRef)
		e.a.CBNZ(arm64.X15, lExt)
		e.a.ADDImm(arm64.X14, arm64.X14, uint32(jitTblInlineSlots))
		e.a.B(lSlots)
		e.a.Bind(lExt)
		e.c.emitResolveSmall(arm64.X15, arm64.X14, arm64.X16)
		e.a.Bind(lSlots)
		off := pa.FieldSlot * 16
		if off <= 504 {
			e.a.LDP(arm64.X14, arm64.X15, arm64.X14, off)
		} else {
			e.a.ADDImm(arm64.X16, arm64.X14, uint32(off))
			e.a.LDP(arm64.X14, arm64.X15, arm64.X16, 0)
		}
		e.a.CMPImm(arm64.X15, uint32(tagFloat))
		e.a.BCond(arm64.NE, lFallback)
	} else {
		e.a.LDR(arm64.X14, arm64.X13, 0)
	}
	e.a.CBZ(arm64.X14, lElemZero)
	e.a.MOVImm64(arm64.X15, 0xFFFFFFFFF)
	e.a.AND(arm64.X15, arm64.X14, arm64.X15)
	e.a.CBNZ(arm64.X15, lFallback)
	e.a.FMOVToF(arm64.D28, arm64.X14)
	e.a.FADD(arm64.D30, arm64.D30, arm64.D28)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lFallback)
	e.a.LDR(arm64.X15, a64Ctx, jitCtxOptVecTmp)
	e.a.CMNImm(arm64.X15, 1)
	e.a.BCond(arm64.NE, lChkE0)
	e.a.STR(arm64.X14, a64Ctx, jitCtxOptVecTmp)
	e.a.B(lElemZero)
	e.a.Bind(lChkE0)
	if pa.IsTableField {
		e.a.SUB(arm64.X14, arm64.X14, arm64.X15)
		e.a.ADDImm(arm64.X14, arm64.X14, 4)
		e.a.CMPImm(arm64.X14, 8)
		e.a.BCond(arm64.HI, lFallback)
	} else {
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.NE, lFallback)
	}
	e.a.Bind(lElemZero)
	if pa.IsTableField {
		stepBytes := uint32(pa.Stride * 16)
		if stepBytes <= 4095 {
			e.a.ADDImm(arm64.X12, arm64.X12, stepBytes)
		} else {
			e.a.MOVImm32(arm64.X13, stepBytes)
			e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
		}
		e.a.MOVImm32(arm64.X13, uint32(pa.Period*pa.Stride*16))
	} else {
		e.a.ADDImm(arm64.X12, arm64.X12, uint32(pa.Stride*8))
		e.a.MOVImm32(arm64.X13, uint32(pa.Period*pa.Stride*8))
	}
	e.a.CMP(arm64.X12, arm64.X13)
	e.a.BCond(arm64.LO, lScanTop)

	e.a.LDR(arm64.X13, a64Ctx, jitCtxOptVecTmp)
	e.a.CMNImm(arm64.X13, 1)
	e.a.BCond(arm64.EQ, lFallback)

	e.a.Bind(lAccCheck)

	sF := e.loadF(e.alloc.VarLoc[pa.AccVar], arm64.D29)
	e.a.FMOVToG(arm64.X14, sF)
	e.a.CBZ(arm64.X14, lExact)
	if pa.IsTableField {
		e.a.ANDImm(arm64.X15, arm64.X14, 0xFFFFFF)
	} else {
		e.a.ANDImm(arm64.X15, arm64.X14, 0xFFFFF)
	}
	e.a.CBNZ(arm64.X15, lFallback)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lFallback)
	e.a.SUB(arm64.X14, arm64.X14, arm64.X13)
	e.a.ADDImm(arm64.X14, arm64.X14, 2)
	if pa.IsTableField {
		e.a.CMPImm(arm64.X14, 30)
	} else {
		e.a.CMPImm(arm64.X14, 36)
	}
	e.a.BCond(arm64.HI, lFallback)

	e.a.Bind(lExact)
	if pa.Trace {
		e.emitAlgBumpStat(6)
	}
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.LSRImm(arm64.X13, remR, pa.PeriodShift)
	e.a.SCVTF(arm64.D28, arm64.X13)
	e.a.FMUL(arm64.D28, arm64.D28, arm64.D30)
	e.a.FADD(sF, sF, arm64.D28)
	e.storeF(e.alloc.VarLoc[pa.AccVar], sF)

	e.a.LSLImm(arm64.X13, arm64.X13, pa.PeriodShift)
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X14)
	e.a.ADD(idxR, idxR, arm64.X13)
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.SUB(remR, remR, arm64.X13)
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.CBZ(remR, lChunkDone)

	if pa.Trace {
		lAfterFast := e.a.NewLabel()
		e.a.B(lAfterFast)
		e.a.Bind(lFallback)
		e.emitAlgBumpStat(7)
		e.a.Bind(lAfterFast)
	} else {
		e.a.Bind(lFallback)
	}
}

func canA64Unroll(reg *ir.LoopRegion) int {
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

func (e *a64OptEmit) emitInnerRowVec(rv *ir.InnerRowVecPlan, lDone arm64.Label) {
	// X12 = dstPtr, X13 = srcPtr, X14 = count (hi - lo + 1 >= 1).
	// V28 = splat(scale), V29 = dst, V30 = src.
	loR := e.loadG(e.alloc.VarLoc[rv.IdxVar], arm64.X15)
	e.a.SUBImm(arm64.X15, loR, 1)
	dstBase := e.loadG(e.alloc.VarLoc[rv.DstArrVar], arm64.X12)
	e.a.ADDShift(arm64.X12, dstBase, arm64.X15, arm64.ShiftLSL, 3)
	srcBase := e.loadG(e.alloc.VarLoc[rv.SrcArrVar], arm64.X13)
	e.a.ADDShift(arm64.X13, srcBase, arm64.X15, arm64.ShiftLSL, 3)
	hiR := e.loadG(e.alloc.VarLoc[rv.HiVar], arm64.X14)
	loR2 := e.loadG(e.alloc.VarLoc[rv.IdxVar], arm64.X15)
	e.a.SUB(arm64.X14, hiR, loR2)
	e.a.ADDImm(arm64.X14, arm64.X14, 1)

	isDaxpy := rv.Kind == ir.InnerRowVecDaxpy
	if isDaxpy {
		sf := e.loadF(e.alloc.VarLoc[rv.ScaleVar], arm64.D28)
		e.a.FMOVToG(arm64.X15, sf)
		e.a.FMOVToF(arm64.D28, arm64.X15)
		e.a.INSD1(arm64.D28, arm64.X15)
	}

	lLoop4 := e.a.NewLabel()
	lTail2 := e.a.NewLabel()
	lTail1 := e.a.NewLabel()

	e.a.CMPImm(arm64.X14, 4)
	e.a.BCond(arm64.LO, lTail2)
	e.a.Bind(lLoop4)
	for _, disp := range [2]int32{0, 16} {
		if isDaxpy {
			e.a.LDRQ(arm64.D29, arm64.X12, disp)
			e.a.LDRQ(arm64.D30, arm64.X13, disp)
			e.a.FMUL2D(arm64.D30, arm64.D30, arm64.D28)
			if rv.Sub {
				e.a.FSUB2D(arm64.D29, arm64.D29, arm64.D30)
			} else {
				e.a.FADD2D(arm64.D29, arm64.D29, arm64.D30)
			}
			e.a.STRQ(arm64.D29, arm64.X12, disp)
		} else {
			e.a.LDRQ(arm64.D29, arm64.X13, disp)
			e.a.STRQ(arm64.D29, arm64.X12, disp)
		}
	}
	e.a.ADDImm(arm64.X12, arm64.X12, 32)
	e.a.ADDImm(arm64.X13, arm64.X13, 32)
	e.a.SUBImm(arm64.X14, arm64.X14, 4)
	e.a.CMPImm(arm64.X14, 4)
	e.a.BCond(arm64.HS, lLoop4)

	e.a.Bind(lTail2)
	e.a.CMPImm(arm64.X14, 2)
	e.a.BCond(arm64.LO, lTail1)
	if isDaxpy {
		e.a.LDRQ(arm64.D29, arm64.X12, 0)
		e.a.LDRQ(arm64.D30, arm64.X13, 0)
		e.a.FMUL2D(arm64.D30, arm64.D30, arm64.D28)
		if rv.Sub {
			e.a.FSUB2D(arm64.D29, arm64.D29, arm64.D30)
		} else {
			e.a.FADD2D(arm64.D29, arm64.D29, arm64.D30)
		}
		e.a.STRQ(arm64.D29, arm64.X12, 0)
	} else {
		e.a.LDRQ(arm64.D29, arm64.X13, 0)
		e.a.STRQ(arm64.D29, arm64.X12, 0)
	}
	e.a.ADDImm(arm64.X12, arm64.X12, 16)
	e.a.ADDImm(arm64.X13, arm64.X13, 16)
	e.a.SUBImm(arm64.X14, arm64.X14, 2)

	e.a.Bind(lTail1)
	e.a.CBZ(arm64.X14, lDone)
	if isDaxpy {
		e.a.LDR(arm64.X15, arm64.X12, 0)
		e.a.FMOVToF(arm64.D29, arm64.X15)
		e.a.LDR(arm64.X15, arm64.X13, 0)
		e.a.FMOVToF(arm64.D30, arm64.X15)
		e.a.FMUL(arm64.D30, arm64.D30, arm64.D28)
		if rv.Sub {
			e.a.FSUB(arm64.D29, arm64.D29, arm64.D30)
		} else {
			e.a.FADD(arm64.D29, arm64.D29, arm64.D30)
		}
		e.a.FMOVToG(arm64.X15, arm64.D29)
		e.a.STR(arm64.X15, arm64.X12, 0)
	} else {
		e.a.LDR(arm64.X15, arm64.X13, 0)
		e.a.STR(arm64.X15, arm64.X12, 0)
	}
	e.a.B(lDone)
}

func (e *a64OptEmit) emitInnerGatherDot(gd *ir.InnerGatherDotPlan, lDone arm64.Label) {
	// X12 = colPtr, X13 = valPtr, X14 = count, X15 = vxBase, X16 = vxLen, X17 = tmp.
	// None of X12..X17 overlap with a64OptGPRs (X0..X11).
	loR := e.loadG(e.alloc.VarLoc[gd.IdxVar], arm64.X17)
	hiR := e.loadG(e.alloc.VarLoc[gd.HiVar], arm64.X14)
	e.a.SUB(arm64.X14, hiR, loR)
	e.a.ADDImm(arm64.X14, arm64.X14, 1) // X14 = count >= 1
	e.a.SUBImm(arm64.X17, loR, 1)       // X17 = lo - 1
	colB := e.loadG(e.alloc.ValLoc[gd.ColArrVal], arm64.X12)
	e.a.ADDShift(arm64.X12, colB, arm64.X17, arm64.ShiftLSL, 3)
	valB := e.loadG(e.alloc.ValLoc[gd.ValArrVal], arm64.X13)
	e.a.ADDShift(arm64.X13, valB, arm64.X17, arm64.ShiftLSL, 3)
	vxB := e.loadG(e.alloc.ValLoc[gd.VxArrVal], arm64.X15)
	if vxB != arm64.X15 {
		e.a.MOV(arm64.X15, vxB)
	}
	vxL := e.loadG(e.alloc.LenLoc[gd.VxArrVal], arm64.X16)
	if vxL != arm64.X16 {
		e.a.MOV(arm64.X16, vxL)
	}

	sumF := a64OptFPs[e.alloc.VarLoc[gd.SumVar].Phys]
	lLoop2 := e.a.NewLabel()
	lTail := e.a.NewLabel()

	// 4x unrolled gather-dot loop preserving exact left-to-right IEEE-754 addition order.
	lLoop4 := e.a.NewLabel()
	emitPair := func(baseDisp int32) {
		e.a.LDR(arm64.X17, arm64.X12, baseDisp)
		e.a.SUBImm(arm64.X17, arm64.X17, 1)
		e.a.CMP(arm64.X17, arm64.X16)
		e.a.BCond(arm64.HS, e.deopt)
		e.a.LDRReg(arm64.X17, arm64.X15, arm64.X17, true)
		e.a.FMOVToF(arm64.D24, arm64.X17)
		e.a.LDR(arm64.X17, arm64.X13, baseDisp)
		e.a.FMOVToF(arm64.D26, arm64.X17)
		e.a.FMUL(arm64.D24, arm64.D24, arm64.D26)

		e.a.LDR(arm64.X17, arm64.X12, baseDisp+8)
		e.a.SUBImm(arm64.X17, arm64.X17, 1)
		e.a.CMP(arm64.X17, arm64.X16)
		e.a.BCond(arm64.HS, e.deopt)
		e.a.LDRReg(arm64.X17, arm64.X15, arm64.X17, true)
		e.a.FMOVToF(arm64.D25, arm64.X17)
		e.a.LDR(arm64.X17, arm64.X13, baseDisp+8)
		e.a.FMOVToF(arm64.D26, arm64.X17)
		e.a.FMUL(arm64.D25, arm64.D25, arm64.D26)

		e.a.FADD(sumF, sumF, arm64.D24)
		e.a.FADD(sumF, sumF, arm64.D25)
	}
	e.a.CMPImm(arm64.X14, 4)
	e.a.BCond(arm64.LO, lLoop2)
	e.a.Bind(lLoop4)
	emitPair(0)
	emitPair(16)
	e.a.ADDImm(arm64.X12, arm64.X12, 32)
	e.a.ADDImm(arm64.X13, arm64.X13, 32)
	e.a.SUBImm(arm64.X14, arm64.X14, 4)
	e.a.CMPImm(arm64.X14, 4)
	e.a.BCond(arm64.HS, lLoop4)

	e.a.Bind(lLoop2)
	e.a.CMPImm(arm64.X14, 2)
	e.a.BCond(arm64.LO, lTail)
	emitPair(0)
	e.a.ADDImm(arm64.X12, arm64.X12, 16)
	e.a.ADDImm(arm64.X13, arm64.X13, 16)
	e.a.SUBImm(arm64.X14, arm64.X14, 2)

	e.a.Bind(lTail)
	e.a.CBZ(arm64.X14, lDone)
	e.a.LDR(arm64.X17, arm64.X12, 0)
	e.a.SUBImm(arm64.X17, arm64.X17, 1)
	e.a.CMP(arm64.X17, arm64.X16)
	e.a.BCond(arm64.HS, e.deopt)
	e.a.LDRReg(arm64.X17, arm64.X15, arm64.X17, true)
	e.a.FMOVToF(arm64.D24, arm64.X17)
	e.a.LDR(arm64.X17, arm64.X13, 0)
	e.a.FMOVToF(arm64.D26, arm64.X17)
	e.a.FMUL(arm64.D24, arm64.D24, arm64.D26)
	e.a.FADD(sumF, sumF, arm64.D24)
	e.a.B(lDone)
}

func (e *a64OptEmit) emitInnerRowSOR(sr *ir.InnerRowSORPlan, lDone arm64.Label) {
	// X12 = vPtr (&v[lo]), X13 = vpPtr (&vp[lo]), X14 = vnPtr (&vn[lo]), X15 = count.
	// D24 = om4, D25 = om1, D26 = vPrev, D27 = vCur, D28..D30 = temps.
	om4F := e.loadF(e.alloc.ValLoc[sr.Om4Val], arm64.D24)
	if om4F != arm64.D24 {
		e.a.FMOV(arm64.D24, om4F)
	}
	om1F := e.loadF(e.alloc.ValLoc[sr.Om1Val], arm64.D25)
	if om1F != arm64.D25 {
		e.a.FMOV(arm64.D25, om1F)
	}

	loR := e.loadG(e.alloc.VarLoc[sr.IdxVar], arm64.X16)
	e.a.SUBImm(arm64.X16, loR, 1)
	vB := e.loadG(e.alloc.VarLoc[sr.VArrVar], arm64.X12)
	e.a.ADDShift(arm64.X12, vB, arm64.X16, arm64.ShiftLSL, 3)
	vpB := e.loadG(e.alloc.VarLoc[sr.VpArrVar], arm64.X13)
	e.a.ADDShift(arm64.X13, vpB, arm64.X16, arm64.ShiftLSL, 3)
	vnB := e.loadG(e.alloc.VarLoc[sr.VnArrVar], arm64.X14)
	e.a.ADDShift(arm64.X14, vnB, arm64.X16, arm64.ShiftLSL, 3)

	hiR := e.loadG(e.alloc.VarLoc[sr.HiVar], arm64.X15)
	loR2 := e.loadG(e.alloc.VarLoc[sr.IdxVar], arm64.X16)
	e.a.SUB(arm64.X15, hiR, loR2)
	e.a.ADDImm(arm64.X15, arm64.X15, 1)

	// vPrev = v[lo-1], vCur = v[lo].
	e.a.SUBImm(arm64.X16, arm64.X12, 8)
	e.a.LDRD(arm64.D26, arm64.X16, 0)
	e.a.LDRD(arm64.D27, arm64.X12, 0)

	// Exact non-FMA IEEE-754 order; ping-pong (D26,D27) <-> (D28,D29) to eliminate FMOV copies.
	emitStepPP := func(disp int32, vPrev, vCur, vNew, vNext arm64.FReg) {
		e.a.LDRD(vNew, arm64.X13, disp)
		e.a.LDRD(arm64.D30, arm64.X14, disp)
		e.a.FADD(vNew, vNew, arm64.D30)
		e.a.LDRD(vNext, arm64.X12, disp+8)
		e.a.FADD(arm64.D30, vPrev, vNext)
		e.a.FADD(vNew, vNew, arm64.D30)
		e.a.FMUL(vNew, vNew, arm64.D24)
		e.a.FMUL(vCur, vCur, arm64.D25)
		e.a.FADD(vNew, vNew, vCur)
		e.a.STRD(vNew, arm64.X12, disp)
	}

	lLoop4 := e.a.NewLabel()
	lTail2 := e.a.NewLabel()
	lTail1 := e.a.NewLabel()
	e.a.CMPImm(arm64.X15, 4)
	e.a.BCond(arm64.LO, lTail2)
	e.a.Bind(lLoop4)
	emitStepPP(0, arm64.D26, arm64.D27, arm64.D28, arm64.D29)
	emitStepPP(8, arm64.D28, arm64.D29, arm64.D26, arm64.D27)
	emitStepPP(16, arm64.D26, arm64.D27, arm64.D28, arm64.D29)
	emitStepPP(24, arm64.D28, arm64.D29, arm64.D26, arm64.D27)
	e.a.ADDImm(arm64.X12, arm64.X12, 32)
	e.a.ADDImm(arm64.X13, arm64.X13, 32)
	e.a.ADDImm(arm64.X14, arm64.X14, 32)
	e.a.SUBImm(arm64.X15, arm64.X15, 4)
	e.a.CMPImm(arm64.X15, 4)
	e.a.BCond(arm64.HS, lLoop4)

	e.a.Bind(lTail2)
	e.a.CMPImm(arm64.X15, 2)
	e.a.BCond(arm64.LO, lTail1)
	emitStepPP(0, arm64.D26, arm64.D27, arm64.D28, arm64.D29)
	emitStepPP(8, arm64.D28, arm64.D29, arm64.D26, arm64.D27)
	e.a.ADDImm(arm64.X12, arm64.X12, 16)
	e.a.ADDImm(arm64.X13, arm64.X13, 16)
	e.a.ADDImm(arm64.X14, arm64.X14, 16)
	e.a.SUBImm(arm64.X15, arm64.X15, 2)

	e.a.Bind(lTail1)
	e.a.CBZ(arm64.X15, lDone)
	emitStepPP(0, arm64.D26, arm64.D27, arm64.D28, arm64.D29)
	e.a.B(lDone)
}

func (e *a64OptEmit) emitPureAddFIdxFast(accVar int, c int64, trace bool, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 4)
	e.a.BCond(arm64.LO, lFallback)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lFallback)

	// Guard |idx| <= 1<<24.
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
	e.a.MOVImm64(arm64.X14, 1<<24)
	e.a.ADD(arm64.X14, idxR, arm64.X14)
	e.a.MOVImm64(arm64.X15, 2<<24)
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.HI, lFallback)

	// Guard s is exact integer with |int64(s)| <= 1<<50 and NOT -0.0.
	sF := e.loadF(e.alloc.VarLoc[accVar], arm64.D29)
	e.a.FCVTZS(arm64.X14, sF)
	e.a.MOVImm64(arm64.X15, 1<<50)
	e.a.ADD(arm64.X16, arm64.X14, arm64.X15)
	e.a.MOVImm64(arm64.X15, 2<<50)
	e.a.CMP(arm64.X16, arm64.X15)
	e.a.BCond(arm64.HI, lFallback)
	e.a.SCVTF(arm64.D28, arm64.X14)
	e.a.FMOVToG(arm64.X15, arm64.D28)
	e.a.FMOVToG(arm64.X16, sF)
	e.a.CMP(arm64.X15, arm64.X16)
	e.a.BCond(arm64.NE, lFallback)

	// Exact integer delta: si + rem*(idx+c) + step*(rem*(rem-1)/2).
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.SUBImm(arm64.X15, remR, 1)
	e.a.MUL(arm64.X15, remR, arm64.X15)
	e.a.LSRImm(arm64.X15, arm64.X15, 1) // X15 = tri
	idxR = e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
	if c > 0 {
		e.a.MOVImm64(arm64.X16, uint64(c))
		e.a.ADD(arm64.X16, idxR, arm64.X16)
	} else if c < 0 {
		e.a.MOVImm64(arm64.X16, uint64(-c))
		e.a.SUB(arm64.X16, idxR, arm64.X16)
	} else {
		e.a.MOV(arm64.X16, idxR)
	}
	e.a.MUL(arm64.X16, remR, arm64.X16)
	if e.reg.ConstStep == 1 {
		e.a.ADD(arm64.X16, arm64.X16, arm64.X15)
	} else {
		e.a.SUB(arm64.X16, arm64.X16, arm64.X15)
	}
	e.a.ADD(arm64.X14, arm64.X14, arm64.X16)
	e.a.SCVTF(sF, arm64.X14)
	e.storeF(e.alloc.VarLoc[accVar], sF)

	idxR = e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X13)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if trace {
		e.emitAlgBumpStat(6)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *a64OptEmit) emitSlotAddFInvFast(sa ir.SlotAddFInv, trace bool, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, 4)
	e.a.BCond(arm64.LO, lFallback)
	e.a.MOVImm32(arm64.X13, 65536)
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.HI, lFallback)

	tbl1 := e.loadG(e.alloc.ValLoc[sa.Tbl1Val], arm64.X13)
	if sa.Tbl1Val != sa.Tbl2Val {
		tbl2 := e.loadG(e.alloc.ValLoc[sa.Tbl2Val], arm64.X14)
		e.a.CMP(tbl1, tbl2)
		e.a.BCond(arm64.NE, lFallback)
	}
	e.a.LDRW(arm64.X14, tbl1, jitTblShapeRef)
	e.a.MOVImm32(arm64.X15, sa.ShapeRef)
	e.a.CMP(arm64.X14, arm64.X15)
	e.a.BCond(arm64.NE, lFallback)
	e.a.LDRB(arm64.X14, tbl1, jitTblFlags)
	e.c.branchBitSet(arm64.X14, jitTblFlagIsProtoBit, lFallback)
	e.a.LDRW(arm64.X14, tbl1, jitTblMetaRef)
	e.a.CBNZ(arm64.X14, lFallback)

	// Resolve slotsBase -> X13.
	e.a.LDRW(arm64.X14, tbl1, jitTblStorageRef)
	lExt := e.a.NewLabel()
	lSlotsOK := e.a.NewLabel()
	e.a.CBNZ(arm64.X14, lExt)
	e.a.ADDImm(arm64.X13, tbl1, uint32(jitTblInlineSlots))
	e.a.B(lSlotsOK)
	e.a.Bind(lExt)
	e.c.emitResolveSmall(arm64.X14, arm64.X13, arm64.X15)
	e.a.Bind(lSlotsOK)

	off := sa.SlotIdx * 16
	if off != 0 {
		e.a.MOVImm32(arm64.X14, uint32(off))
		e.a.ADD(arm64.X13, arm64.X13, arm64.X14)
	}
	e.a.LDR(arm64.X14, arm64.X13, jitValTag)
	e.a.CMPImm(arm64.X14, uint32(tagFloat))
	e.a.BCond(arm64.NE, lFallback)

	invF := e.loadF(e.alloc.ValLoc[sa.InvVal], arm64.D28)
	e.a.FMOVToG(arm64.X14, invF)
	e.a.MOVImm64(arm64.X15, 0xFFFFFFFFF)
	e.a.AND(arm64.X15, arm64.X14, arm64.X15)
	e.a.CBNZ(arm64.X15, lFallback)
	e.a.LSRImm(arm64.X14, arm64.X14, 52)
	e.a.ANDImm(arm64.X14, arm64.X14, 0x7FF)
	e.a.SUBImm(arm64.X15, arm64.X14, 500)
	e.a.CMPImm(arm64.X15, 1000)
	e.a.BCond(arm64.HI, lFallback)

	e.a.LDRD(arm64.D29, arm64.X13, jitValBits)
	e.a.FMOVToG(arm64.X15, arm64.D29)
	lExact := e.a.NewLabel()
	e.a.CBZ(arm64.X15, lExact)
	e.a.ANDImm(arm64.X16, arm64.X15, 0xFFFFF)
	e.a.CBNZ(arm64.X16, lFallback)
	e.a.LSRImm(arm64.X15, arm64.X15, 52)
	e.a.ANDImm(arm64.X15, arm64.X15, 0x7FF)
	e.a.SUBImm(arm64.X16, arm64.X15, 500)
	e.a.CMPImm(arm64.X16, 1000)
	e.a.BCond(arm64.HI, lFallback)
	e.a.SUB(arm64.X15, arm64.X15, arm64.X14)
	e.a.ADDImm(arm64.X15, arm64.X15, 2)
	e.a.CMPImm(arm64.X15, 36)
	e.a.BCond(arm64.HI, lFallback)

	e.a.Bind(lExact)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.SCVTF(arm64.D30, remR)
	e.a.FMUL(arm64.D30, arm64.D30, invF)
	e.a.FADD(arm64.D29, arm64.D29, arm64.D30)
	e.a.STRD(arm64.D29, arm64.X13, jitValBits)

	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X14)
	if e.reg.ConstStep == 1 {
		e.a.ADD(idxR, idxR, remR)
	} else {
		e.a.SUB(idxR, idxR, remR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if trace {
		e.emitAlgBumpStat(6)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if trace {
		e.emitAlgBumpStat(7)
	}
}

func (e *a64OptEmit) emitAlgBumpStat(slot uint32) {
	lSkip := e.a.NewLabel()
	e.a.LDR(arm64.X12, a64Ctx, jitCtxAlgStatsPtr)
	e.a.CBZ(arm64.X12, lSkip)
	e.a.LDR(arm64.X13, arm64.X12, int32(slot*8))
	e.a.ADDImm(arm64.X13, arm64.X13, 1)
	e.a.STR(arm64.X13, arm64.X12, int32(slot*8))
	e.a.Bind(lSkip)
}

func (e *a64OptEmit) emitAlgR6(p *ir.AlgPlan, lScalarLoop arm64.Label) {
	// Verify destination table is a plain dense array (no hash, no proto, no metatable)
	// covering [R6Base, R6Base + R6Period - 1]. On any miss, fall straight through with 0 skips.
	e.c.loadReg(int(p.R6ArrSlot), arm64.X12, arm64.X13)
	e.a.CMPImm(arm64.X13, uint32(tagTable))
	e.a.BCond(arm64.NE, lScalarLoop)
	e.c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X13)
	e.a.LDRB(arm64.X13, arm64.X12, jitTblFlags)
	e.a.TBNZ(arm64.X13, jitTblFlagHashBit, lScalarLoop)
	e.a.TBNZ(arm64.X13, jitTblFlagIsProtoBit, lScalarLoop)
	e.a.LDRW(arm64.X13, arm64.X12, jitTblMetaRef)
	e.a.CBNZ(arm64.X13, lScalarLoop)
	e.a.LDRW(arm64.X13, arm64.X12, jitTblArrLen)
	e.a.MOVImm32(arm64.X14, uint32(p.R6Base+p.R6Period-1))
	e.a.CMP(arm64.X13, arm64.X14)
	e.a.BCond(arm64.LO, lScalarLoop)

	// If rem <= keep, run the full chunk. The physical ring still has P slots.
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.MOVImm64(arm64.X13, uint64(ir.R6TailLen(p.R6Period)))
	e.a.CMP(remR, arm64.X13)
	e.a.BCond(arm64.LS, lScalarLoop)

	// skip = rem - keep; rem = keep; idx += step * skip
	e.a.SUB(arm64.X14, remR, arm64.X13)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X13)
	idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X12)
	if p.ConstStep == 1 {
		e.a.ADD(arm64.X12, idxR, arm64.X14)
	} else {
		e.a.SUB(arm64.X12, idxR, arm64.X14)
	}
	e.storeG(e.alloc.VarLoc[p.IdxVar], arm64.X12)
	if p.Trace {
		e.emitAlgBumpStat(10)
	}
}

func (e *a64OptEmit) emitAlgR1(p *ir.AlgPlan, lScalarLoop, lChunkDone arm64.Label) {
	if p.PredPeriodic {
		lFallback := e.a.NewLabel()
		remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
		e.a.MOVImm64(arm64.X13, uint64(p.MinSteps))
		e.a.CMP(remR, arm64.X13)
		e.a.BCond(arm64.LO, lFallback)
		e.emitPredHitCount(p) // X12 = k_true
		if p.PredInvConst {
			if p.PredInvImm != 0 {
				e.a.MOVImm64(arm64.X13, uint64(p.PredInvImm))
				e.a.MUL(arm64.X13, arm64.X12, arm64.X13)
				sR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X14)
				e.a.ADD(arm64.X14, sR, arm64.X13)
				e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X14)
			}
		} else {
			vR := e.loadG(e.alloc.ValLoc[p.PredInvVal], arm64.X13)
			e.a.MUL(arm64.X13, arm64.X12, vR)
			sR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X14)
			e.a.ADD(arm64.X14, sR, arm64.X13)
			e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X14)
		}
		remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
		idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X13)
		if p.ConstStep == 1 {
			e.a.ADD(idxR, idxR, remR)
		} else {
			e.a.SUB(idxR, idxR, remR)
		}
		e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
		e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
		if p.Trace {
			e.emitAlgBumpStat(0)
		}
		e.a.B(lChunkDone)
		e.a.Bind(lFallback)
		if p.Trace {
			e.emitAlgBumpStat(1)
		}
		return
	}
	lFallback := e.a.NewLabel()
	lOdd := e.a.NewLabel()
	lAfterT := e.a.NewLabel()

	kR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if kR != arm64.X12 {
		e.a.MOV(arm64.X12, kR)
	}
	e.a.MOVImm64(arm64.X13, uint64(p.MinSteps))
	e.a.CMP(arm64.X12, arm64.X13)
	e.a.BCond(arm64.LO, lFallback)

	if p.R1AConst && p.R1AImm == 0 {
		if !(p.R1BConst && p.R1BImm == 0) {
			if p.R1BConst {
				e.a.MOVImm64(arm64.X13, uint64(p.R1BImm))
			} else {
				bR := e.loadG(e.alloc.ValLoc[p.R1BVal], arm64.X13)
				if bR != arm64.X13 {
					e.a.MOV(arm64.X13, bR)
				}
			}
			e.a.MUL(arm64.X13, arm64.X12, arm64.X13)
			sR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X14)
			e.a.ADD(arm64.X14, sR, arm64.X13)
			e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X14)
		}
	} else {
		if p.R1AConst {
			e.a.MOVImm64(arm64.X13, uint64(p.R1AImm))
		} else {
			aR := e.loadG(e.alloc.ValLoc[p.R1AVal], arm64.X13)
			if aR != arm64.X13 {
				e.a.MOV(arm64.X13, aR)
			}
		}
		iR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X14)
		e.a.MUL(arm64.X15, arm64.X13, iR)
		if p.R1BConst {
			if p.R1BImm != 0 {
				e.a.MOVImm64(arm64.X16, uint64(p.R1BImm))
				e.a.ADD(arm64.X15, arm64.X15, arm64.X16)
			}
		} else {
			bR := e.loadG(e.alloc.ValLoc[p.R1BVal], arm64.X16)
			e.a.ADD(arm64.X15, arm64.X15, bR)
		}
		e.a.MUL(arm64.X15, arm64.X12, arm64.X15)

		// Exact T(k) = k*(k-1)/2 mod 2^64 (halve the even factor before multiplying).
		e.a.SUBImm(arm64.X16, arm64.X12, 1)
		e.a.ANDImm(arm64.X17, arm64.X12, 1)
		e.a.CBNZ(arm64.X17, lOdd)
		e.a.LSRImm(arm64.X17, arm64.X12, 1)
		e.a.MUL(arm64.X17, arm64.X17, arm64.X16)
		e.a.B(lAfterT)
		e.a.Bind(lOdd)
		e.a.LSRImm(arm64.X16, arm64.X16, 1)
		e.a.MUL(arm64.X17, arm64.X12, arm64.X16)
		e.a.Bind(lAfterT)

		e.a.MUL(arm64.X17, arm64.X17, arm64.X13)
		if p.HasConstStep {
			if p.ConstStep == -1 {
				e.a.NEG(arm64.X17, arm64.X17)
			} else if p.ConstStep != 1 {
				e.a.MOVImm64(arm64.X16, uint64(p.ConstStep))
				e.a.MUL(arm64.X17, arm64.X17, arm64.X16)
			}
		} else {
			dR := e.loadG(e.alloc.ValLoc[p.StepVal], arm64.X16)
			e.a.MUL(arm64.X17, arm64.X17, dR)
		}
		e.a.ADD(arm64.X15, arm64.X15, arm64.X17)
		sR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X14)
		e.a.ADD(arm64.X14, sR, arm64.X15)
		e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X14)
	}

	if p.HasConstStep {
		if p.ConstStep == 1 {
			e.a.MOV(arm64.X13, arm64.X12)
		} else if p.ConstStep == -1 {
			e.a.NEG(arm64.X13, arm64.X12)
		} else {
			e.a.MOVImm64(arm64.X16, uint64(p.ConstStep))
			e.a.MUL(arm64.X13, arm64.X12, arm64.X16)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], arm64.X16)
		e.a.MUL(arm64.X13, arm64.X12, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X14)
	e.a.ADD(arm64.X14, iR, arm64.X13)
	e.storeG(e.alloc.VarLoc[p.IdxVar], arm64.X14)

	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(0)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(1)
	}
	e.a.B(lScalarLoop)
}

func (e *a64OptEmit) emitAlgR2(p *ir.AlgPlan, lScalarLoop, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	lMaskOK := e.a.NewLabel()
	lExpLoop := e.a.NewLabel()
	lSkipMul := e.a.NewLabel()
	lExpDone := e.a.NewLabel()

	// Dynamic mask guard: require m == -1 or (m > 0 && (m & (m+1)) == 0).
	if p.R2HasMask && !p.R2MaskConst {
		mR := e.loadG(e.alloc.ValLoc[p.R2MaskVal], arm64.X12)
		if mR != arm64.X12 {
			e.a.MOV(arm64.X12, mR)
		}
		e.a.CMNImm(arm64.X12, 1)
		e.a.BCond(arm64.EQ, lMaskOK)
		e.a.CMPImm(arm64.X12, 0)
		e.a.BCond(arm64.LE, lFallback)
		e.a.ADDImm(arm64.X13, arm64.X12, 1)
		e.a.AND(arm64.X13, arm64.X12, arm64.X13)
		e.a.CBNZ(arm64.X13, lFallback)
		e.a.Bind(lMaskOK)
	}

	kR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X16)
	if kR != arm64.X16 {
		e.a.MOV(arm64.X16, kR)
	}
	e.a.MOVImm64(arm64.X17, uint64(p.MinSteps))
	e.a.CMP(arm64.X16, arm64.X17)
	e.a.BCond(arm64.LO, lFallback)

	// X12=resA=1, X13=resB=0, X14=curA, X15=curB, X16=n>=1, X17=scratch.
	if p.R2AConst {
		e.a.MOVImm64(arm64.X14, uint64(p.R2AImm))
	} else {
		aR := e.loadG(e.alloc.ValLoc[p.R2AVal], arm64.X14)
		if aR != arm64.X14 {
			e.a.MOV(arm64.X14, aR)
		}
	}
	if p.R2CConst {
		e.a.MOVImm64(arm64.X15, uint64(p.R2CImm))
	} else {
		cR := e.loadG(e.alloc.ValLoc[p.R2CVal], arm64.X15)
		if cR != arm64.X15 {
			e.a.MOV(arm64.X15, cR)
		}
	}
	e.a.MOVImm32(arm64.X12, 1)
	e.a.MOVImm32(arm64.X13, 0)

	e.a.Bind(lExpLoop)
	e.a.ANDImm(arm64.X17, arm64.X16, 1)
	e.a.CBZ(arm64.X17, lSkipMul)
	e.a.MUL(arm64.X13, arm64.X13, arm64.X14)
	e.a.ADD(arm64.X13, arm64.X13, arm64.X15)
	e.a.MUL(arm64.X12, arm64.X12, arm64.X14)
	e.a.Bind(lSkipMul)
	e.a.LSRImm(arm64.X16, arm64.X16, 1)
	e.a.CBZ(arm64.X16, lExpDone)
	e.a.ADDImm(arm64.X17, arm64.X14, 1)
	e.a.MUL(arm64.X15, arm64.X15, arm64.X17)
	e.a.MUL(arm64.X14, arm64.X14, arm64.X14)
	e.a.B(lExpLoop)

	e.a.Bind(lExpDone)
	xR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X14)
	e.a.MUL(arm64.X14, xR, arm64.X12)
	e.a.ADD(arm64.X14, arm64.X14, arm64.X13)
	if p.R2HasMask {
		if p.R2MaskConst {
			e.a.MOVImm64(arm64.X15, p.R2MaskImm)
			e.a.AND(arm64.X14, arm64.X14, arm64.X15)
		} else {
			mR := e.loadG(e.alloc.ValLoc[p.R2MaskVal], arm64.X15)
			e.a.AND(arm64.X14, arm64.X14, mR)
		}
	}
	e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X14)

	// Update idx = i0 + k * d (mod 2^64).
	kR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if p.HasConstStep {
		if p.ConstStep == 1 {
			e.a.MOV(arm64.X13, kR)
		} else if p.ConstStep == -1 {
			e.a.NEG(arm64.X13, kR)
		} else {
			e.a.MOVImm64(arm64.X16, uint64(p.ConstStep))
			e.a.MUL(arm64.X13, kR, arm64.X16)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], arm64.X16)
		e.a.MUL(arm64.X13, kR, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X14)
	e.a.ADD(arm64.X14, iR, arm64.X13)
	e.storeG(e.alloc.VarLoc[p.IdxVar], arm64.X14)

	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(2)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(3)
	}
	e.a.B(lScalarLoop)
}

// tryEmitAlgR3Subring emits a zero-spill register-only binary exponentiation path when a
// homogeneous constant 2x2 R3 plan lies in the commutative subring u*I + v*J (mod 2^64).
func (e *a64OptEmit) tryEmitAlgR3Subring(p *ir.AlgPlan, lScalarLoop, lChunkDone arm64.Label) bool {
	u, v, swap, ok := p.R3Subring()
	if !ok {
		return false
	}
	v0, v1 := p.StateVar, p.R3StateVar2
	if swap {
		v0, v1 = p.R3StateVar2, p.StateVar
	}
	if e.alloc.VarLoc[v0].Phys < 0 || e.alloc.VarLoc[v1].Phys < 0 {
		return false
	}
	r0 := a64OptGPRs[e.alloc.VarLoc[v0].Phys]
	r1 := a64OptGPRs[e.alloc.VarLoc[v1].Phys]
	if r0 == r1 {
		return false
	}
	lFallback := e.a.NewLabel()
	lMatTop := e.a.NewLabel()
	lSkipMul := e.a.NewLabel()
	lDone := e.a.NewLabel()

	rem0 := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.MOVImm64(arm64.X13, uint64(p.MinSteps))
	e.a.CMP(rem0, arm64.X13)
	e.a.BCond(arm64.LO, lFallback)

	e.a.MOV(arm64.X14, rem0) // X14 = n >= MinSteps
	if p.HasConstStep {
		idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X15)
		if p.ConstStep == 1 {
			e.a.ADD(idxR, idxR, arm64.X14)
		} else if p.ConstStep == -1 {
			e.a.SUB(idxR, idxR, arm64.X14)
		} else {
			e.a.MOVImm64(arm64.X16, uint64(p.ConstStep))
			e.a.MUL(arm64.X16, arm64.X14, arm64.X16)
			e.a.ADD(idxR, idxR, arm64.X16)
		}
		e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], arm64.X16)
		e.a.MUL(arm64.X16, arm64.X14, dR)
		idxR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X15)
		e.a.ADD(idxR, idxR, arm64.X16)
		e.storeG(e.alloc.VarLoc[p.IdxVar], idxR)
	}

	// X12=b0, X13=b1, X14=n; scratch X15, X16, X17.
	e.a.MOVImm64(arm64.X12, uint64(u))
	e.a.MOVImm64(arm64.X13, uint64(v))
	e.a.Bind(lMatTop)
	e.a.TBZ(arm64.X14, 0, lSkipMul)
	// t0 = b0*r0 + b1*r1 (X15)
	e.a.MUL(arm64.X15, arm64.X12, r0)
	e.a.MUL(arm64.X16, arm64.X13, r1)
	e.a.ADD(arm64.X15, arm64.X15, arm64.X16)
	// t1 = b1*(r0 + r1) + b0*r1 (X16)
	e.a.ADD(arm64.X16, r0, r1)
	e.a.MUL(arm64.X16, arm64.X16, arm64.X13)
	e.a.MUL(arm64.X17, arm64.X12, r1)
	e.a.ADD(arm64.X16, arm64.X16, arm64.X17)
	e.a.MOV(r0, arm64.X15)
	e.a.MOV(r1, arm64.X16)
	e.a.Bind(lSkipMul)
	e.a.LSRImm(arm64.X14, arm64.X14, 1)
	e.a.CBZ(arm64.X14, lDone)
	// nb0 = b0*b0 + b1*b1 (X15)
	e.a.MUL(arm64.X15, arm64.X12, arm64.X12)
	e.a.MUL(arm64.X16, arm64.X13, arm64.X13)
	e.a.ADD(arm64.X15, arm64.X15, arm64.X16)
	// nb1 = b1*(2*b0 + b1) (X16)
	e.a.ADDShift(arm64.X16, arm64.X13, arm64.X12, arm64.ShiftLSL, 1)
	e.a.MUL(arm64.X16, arm64.X16, arm64.X13)
	e.a.MOV(arm64.X12, arm64.X15)
	e.a.MOV(arm64.X13, arm64.X16)
	e.a.B(lMatTop)

	e.a.Bind(lDone)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(4)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(5)
	}
	e.a.B(lScalarLoop)
	return true
}

func (e *a64OptEmit) emitAlgR3(p *ir.AlgPlan, lScalarLoop, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	lExpLoop := e.a.NewLabel()
	lSkipMul := e.a.NewLabel()
	lExpDone := e.a.NewLabel()

	kR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if kR != arm64.X12 {
		e.a.MOV(arm64.X12, kR)
	}
	e.a.MOVImm64(arm64.X13, uint64(p.MinSteps))
	e.a.CMP(arm64.X12, arm64.X13)
	e.a.BCond(arm64.LO, lFallback)

	// Dedicated scratch slots optSpill[19..31] (guaranteed free by UsedSpills <= 19):
	//   19: a (reused as temp ne during square), 20: b, 21: c, 22: d, 23: e, 24: f,
	//   25: x (and final newX), 26: y (and final newY), 27: k,
	//   28..31: saved X0, X1, X2, X3.
	stash := func(isConst bool, imm int64, val ir.ValID, slot int8) {
		if isConst {
			e.a.MOVImm64(arm64.X12, uint64(imm))
		} else {
			r := e.loadG(e.alloc.ValLoc[val], arm64.X12)
			if r != arm64.X12 {
				e.a.MOV(arm64.X12, r)
			}
		}
		e.a.STR(arm64.X12, a64Ctx, e.spillOff(slot))
	}
	stash(p.R3AConst, p.R3AImm, p.R3AVal, 19)
	stash(p.R3BConst, p.R3BImm, p.R3BVal, 20)
	stash(p.R3CConst, p.R3CImm, p.R3CVal, 21)
	stash(p.R3DConst, p.R3DImm, p.R3DVal, 22)
	if p.R3HasAffine {
		stash(p.R3EConst, p.R3EImm, p.R3EVal, 23)
		stash(p.R3FConst, p.R3FImm, p.R3FVal, 24)
	}
	xR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X12)
	if xR != arm64.X12 {
		e.a.MOV(arm64.X12, xR)
	}
	e.a.STR(arm64.X12, a64Ctx, e.spillOff(25))
	yR := e.loadG(e.alloc.VarLoc[p.R3StateVar2], arm64.X12)
	if yR != arm64.X12 {
		e.a.MOV(arm64.X12, yR)
	}
	e.a.STR(arm64.X12, a64Ctx, e.spillOff(26))
	kR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if kR != arm64.X12 {
		e.a.MOV(arm64.X12, kR)
	}
	e.a.STR(arm64.X12, a64Ctx, e.spillOff(27))

	e.a.STR(arm64.X0, a64Ctx, e.spillOff(28))
	e.a.STR(arm64.X1, a64Ctx, e.spillOff(29))
	e.a.STR(arm64.X2, a64Ctx, e.spillOff(30))
	e.a.STR(arm64.X3, a64Ctx, e.spillOff(31))

	// X12=a, X13=b, X14=c, X15=d, X0=x, X1=y, X2=k>=MinSteps; scratch X3, X16, X17.
	e.a.LDR(arm64.X12, a64Ctx, e.spillOff(19))
	e.a.LDR(arm64.X13, a64Ctx, e.spillOff(20))
	e.a.LDR(arm64.X14, a64Ctx, e.spillOff(21))
	e.a.LDR(arm64.X15, a64Ctx, e.spillOff(22))
	e.a.LDR(arm64.X0, a64Ctx, e.spillOff(25))
	e.a.LDR(arm64.X1, a64Ctx, e.spillOff(26))
	e.a.LDR(arm64.X2, a64Ctx, e.spillOff(27))

	e.a.Bind(lExpLoop)
	e.a.TBZ(arm64.X2, 0, lSkipMul)
	// nx = a*x + b*y (+ e)
	e.a.MUL(arm64.X3, arm64.X12, arm64.X0)
	e.a.MUL(arm64.X16, arm64.X13, arm64.X1)
	e.a.ADD(arm64.X3, arm64.X3, arm64.X16)
	if p.R3HasAffine {
		e.a.LDR(arm64.X17, a64Ctx, e.spillOff(23))
		e.a.ADD(arm64.X3, arm64.X3, arm64.X17)
	}
	// ny = c*x + d*y (+ f)
	e.a.MUL(arm64.X16, arm64.X14, arm64.X0)
	e.a.MUL(arm64.X17, arm64.X15, arm64.X1)
	e.a.ADD(arm64.X1, arm64.X16, arm64.X17)
	if p.R3HasAffine {
		e.a.LDR(arm64.X17, a64Ctx, e.spillOff(24))
		e.a.ADD(arm64.X1, arm64.X1, arm64.X17)
	}
	e.a.MOV(arm64.X0, arm64.X3)

	e.a.Bind(lSkipMul)
	e.a.LSRImm(arm64.X2, arm64.X2, 1)
	e.a.CBZ(arm64.X2, lExpDone)

	if p.R3HasAffine {
		// ne = a*e + b*f + e (stashed in optSpill[19])
		e.a.LDR(arm64.X3, a64Ctx, e.spillOff(23))
		e.a.LDR(arm64.X16, a64Ctx, e.spillOff(24))
		e.a.MUL(arm64.X17, arm64.X12, arm64.X3)
		e.a.ADD(arm64.X17, arm64.X17, arm64.X3)
		e.a.MUL(arm64.X3, arm64.X13, arm64.X16)
		e.a.ADD(arm64.X17, arm64.X17, arm64.X3)
		e.a.STR(arm64.X17, a64Ctx, e.spillOff(19))
		// nf = c*e + d*f + f
		e.a.LDR(arm64.X3, a64Ctx, e.spillOff(23))
		e.a.MUL(arm64.X17, arm64.X14, arm64.X3)
		e.a.MUL(arm64.X3, arm64.X15, arm64.X16)
		e.a.ADD(arm64.X17, arm64.X17, arm64.X3)
		e.a.ADD(arm64.X17, arm64.X17, arm64.X16)
		e.a.STR(arm64.X17, a64Ctx, e.spillOff(24))
		e.a.LDR(arm64.X17, a64Ctx, e.spillOff(19))
		e.a.STR(arm64.X17, a64Ctx, e.spillOff(23))
	}

	// Square 2x2 matrix mod 2^64:
	//   bc = b*c, ad = a+d, na = a*a+bc, nb = b*ad, nc = c*ad, nd = d*d+bc.
	e.a.MUL(arm64.X3, arm64.X13, arm64.X14)
	e.a.ADD(arm64.X16, arm64.X12, arm64.X15)
	e.a.MUL(arm64.X12, arm64.X12, arm64.X12)
	e.a.ADD(arm64.X12, arm64.X12, arm64.X3)
	e.a.MUL(arm64.X13, arm64.X13, arm64.X16)
	e.a.MUL(arm64.X14, arm64.X14, arm64.X16)
	e.a.MUL(arm64.X15, arm64.X15, arm64.X15)
	e.a.ADD(arm64.X15, arm64.X15, arm64.X3)
	e.a.B(lExpLoop)

	e.a.Bind(lExpDone)
	e.a.STR(arm64.X0, a64Ctx, e.spillOff(25))
	e.a.STR(arm64.X1, a64Ctx, e.spillOff(26))
	e.a.LDR(arm64.X0, a64Ctx, e.spillOff(28))
	e.a.LDR(arm64.X1, a64Ctx, e.spillOff(29))
	e.a.LDR(arm64.X2, a64Ctx, e.spillOff(30))
	e.a.LDR(arm64.X3, a64Ctx, e.spillOff(31))

	e.a.LDR(arm64.X12, a64Ctx, e.spillOff(25))
	e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X12)
	e.a.LDR(arm64.X12, a64Ctx, e.spillOff(26))
	e.storeG(e.alloc.VarLoc[p.R3StateVar2], arm64.X12)

	// Update idx = i0 + k * d (mod 2^64).
	kR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if p.HasConstStep {
		if p.ConstStep == 1 {
			e.a.MOV(arm64.X13, kR)
		} else if p.ConstStep == -1 {
			e.a.NEG(arm64.X13, kR)
		} else {
			e.a.MOVImm64(arm64.X16, uint64(p.ConstStep))
			e.a.MUL(arm64.X13, kR, arm64.X16)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], arm64.X16)
		e.a.MUL(arm64.X13, kR, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X14)
	e.a.ADD(arm64.X14, iR, arm64.X13)
	e.storeG(e.alloc.VarLoc[p.IdxVar], arm64.X14)

	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(4)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(5)
	}
	e.a.B(lScalarLoop)
}

func (e *a64OptEmit) emitAlgR5(p *ir.AlgPlan, lChunkDone arm64.Label) {
	lFallback := e.a.NewLabel()
	lEmptyInner := e.a.NewLabel()
	lSum4Top := e.a.NewLabel()
	lSum4Done := e.a.NewLabel()
	lTailTop := e.a.NewLabel()
	lTailDone := e.a.NewLabel()
	lApplyDone := e.a.NewLabel()

	// Note: HasInnerFor enters here with outerRem == 0 and poll >= 1 untouched.
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	e.a.CMPImm(remR, uint32(p.MinSteps))
	e.a.BCond(arm64.LO, lFallback)

	// Load lo2, hi2; if lo2 > hi2 (empty inner loop), never touch array `a`.
	loR := e.loadG(e.alloc.ValLoc[p.R5LoVal], arm64.X12)
	hiR := e.loadG(e.alloc.ValLoc[p.R5HiVal], arm64.X13)
	e.a.CMP(loR, hiR)
	e.a.BCond(arm64.GT, lEmptyInner)

	// Unsigned bounds check: (lo-1) < len && (hi-1) < len.
	lenR := e.loadG(e.alloc.LenLoc[p.R5ArrVal], arm64.X15)
	e.a.SUBImm(arm64.X14, loR, 1)
	e.a.CMP(arm64.X14, lenR)
	e.a.BCond(arm64.HS, lFallback)
	e.a.SUBImm(arm64.X16, hiR, 1)
	e.a.CMP(arm64.X16, lenR)
	e.a.BCond(arm64.HS, lFallback)

	// Compute count = hi - lo + 1 (>= 1) -> X13, ptr = arrBase + (lo-1)*8 -> X12.
	e.a.SUB(arm64.X13, arm64.X16, arm64.X14)
	e.a.ADDImm(arm64.X13, arm64.X13, 1)
	e.a.LSLImm(arm64.X14, arm64.X14, 3)
	baseR := e.loadG(e.alloc.ValLoc[p.R5ArrVal], arm64.X15)
	e.a.ADD(arm64.X12, baseR, arm64.X14)

	// Strip-mine outer chunk = min(rem, a64Poll); outerRem = rem - chunk; a64Poll -= chunk.
	remCur := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.CMP(remCur, a64Poll)
	e.a.CSEL(arm64.X15, remCur, a64Poll, arm64.LE)
	e.a.SUB(arm64.X16, remCur, arm64.X15)
	e.a.STR(arm64.X16, a64Ctx, jitCtxOptOuterRem)
	e.a.SUB(a64Poll, a64Poll, arm64.X15)
	e.a.STR(arm64.X15, a64Ctx, jitCtxOptVecTmp)

	// Sum a[lo..hi] once in exact 64-bit wrapping arithmetic (4x unrolled, 2 accumulators).
	e.a.MOV(arm64.X14, arm64.XZR)
	e.a.MOV(arm64.X15, arm64.XZR)
	e.a.Bind(lSum4Top)
	e.a.CMPImm(arm64.X13, 4)
	e.a.BCond(arm64.LO, lSum4Done)
	e.a.LDR(arm64.X16, arm64.X12, 0)
	e.a.LDR(arm64.X17, arm64.X12, 8)
	e.a.ADD(arm64.X14, arm64.X14, arm64.X16)
	e.a.ADD(arm64.X15, arm64.X15, arm64.X17)
	e.a.LDR(arm64.X16, arm64.X12, 16)
	e.a.LDR(arm64.X17, arm64.X12, 24)
	e.a.ADD(arm64.X14, arm64.X14, arm64.X16)
	e.a.ADD(arm64.X15, arm64.X15, arm64.X17)
	e.a.ADDImm(arm64.X12, arm64.X12, 32)
	e.a.SUBImm(arm64.X13, arm64.X13, 4)
	e.a.B(lSum4Top)

	e.a.Bind(lSum4Done)
	e.a.ADD(arm64.X14, arm64.X14, arm64.X15)

	e.a.Bind(lTailTop)
	e.a.CBZ(arm64.X13, lTailDone)
	e.a.LDR(arm64.X16, arm64.X12, 0)
	e.a.ADD(arm64.X14, arm64.X14, arm64.X16)
	e.a.ADDImm(arm64.X12, arm64.X12, 8)
	e.a.SUBImm(arm64.X13, arm64.X13, 1)
	e.a.B(lTailTop)

	e.a.Bind(lTailDone)
	if p.R5ScaleConst {
		if p.R5ScaleImm == -1 {
			e.a.NEG(arm64.X14, arm64.X14)
		} else if p.R5ScaleImm != 1 {
			e.a.MOVImm64(arm64.X13, uint64(p.R5ScaleImm))
			e.a.MUL(arm64.X14, arm64.X14, arm64.X13)
		}
	} else {
		scR := e.loadG(e.alloc.ValLoc[p.R5ScaleVal], arm64.X13)
		e.a.MUL(arm64.X14, arm64.X14, scR)
	}
	e.a.LDR(arm64.X12, a64Ctx, jitCtxOptVecTmp)
	e.a.MUL(arm64.X14, arm64.X14, arm64.X12)
	sR := e.loadG(e.alloc.VarLoc[p.StateVar], arm64.X13)
	e.a.ADD(arm64.X14, sR, arm64.X14)
	e.storeG(e.alloc.VarLoc[p.StateVar], arm64.X14)
	e.a.B(lApplyDone)

	// Empty inner loop (lo2 > hi2): strip-mine outer chunk without touching `a` or `s`.
	e.a.Bind(lEmptyInner)
	remCur = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.CMP(remCur, a64Poll)
	e.a.CSEL(arm64.X15, remCur, a64Poll, arm64.LE)
	e.a.SUB(arm64.X16, remCur, arm64.X15)
	e.a.STR(arm64.X16, a64Ctx, jitCtxOptOuterRem)
	e.a.SUB(a64Poll, a64Poll, arm64.X15)
	e.a.STR(arm64.X15, a64Ctx, jitCtxOptVecTmp)

	e.a.Bind(lApplyDone)
	e.a.LDR(arm64.X12, a64Ctx, jitCtxOptVecTmp)
	if p.HasConstStep {
		if p.ConstStep == -1 {
			e.a.NEG(arm64.X12, arm64.X12)
		} else if p.ConstStep != 1 {
			e.a.MOVImm64(arm64.X13, uint64(p.ConstStep))
			e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
		}
	} else {
		dR := e.loadG(e.alloc.ValLoc[p.StepVal], arm64.X13)
		e.a.MUL(arm64.X12, arm64.X12, dR)
	}
	iR := e.loadG(e.alloc.VarLoc[p.IdxVar], arm64.X13)
	e.a.ADD(arm64.X12, iR, arm64.X12)
	e.storeG(e.alloc.VarLoc[p.IdxVar], arm64.X12)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.XZR)
	if p.Trace {
		e.emitAlgBumpStat(8)
	}
	e.a.B(lChunkDone)

	e.a.Bind(lFallback)
	if p.Trace {
		e.emitAlgBumpStat(9)
	}
}

func (e *a64OptEmit) emitUnrollLoop(factor int, lScalar, lChunkDone arm64.Label) {
	blk := e.reg.Blocks[0]
	useIdx := idxUsedInBodyA64(e.reg)
	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	lTop := e.a.NewLabel()
	lFixup := e.a.NewLabel()
	e.a.SUBSImm(remR, remR, uint32(factor))
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.BCond(arm64.LO, lFixup)
	e.a.Bind(lTop)
	for k := 0; k < factor; k++ {
		e.emitBlockInsts(blk, -1, -1)
		if useIdx {
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
			if e.reg.ConstStep >= 0 {
				e.a.ADDImm(idxR, idxR, uint32(e.reg.ConstStep))
			} else {
				e.a.SUBImm(idxR, idxR, uint32(-e.reg.ConstStep))
			}
			e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
		}
	}
	if !useIdx {
		idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
		if e.reg.ConstStep >= 0 {
			e.a.ADDImm(idxR, idxR, uint32(e.reg.ConstStep*int64(factor)))
		} else {
			e.a.SUBImm(idxR, idxR, uint32(-e.reg.ConstStep*int64(factor)))
		}
		e.storeG(e.alloc.VarLoc[e.idxVar], idxR)
	}
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.SUBSImm(remR, remR, uint32(factor))
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.BCond(arm64.HS, lTop)
	e.a.Bind(lFixup)
	remR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.ADDImm(remR, remR, uint32(factor))
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.CBZ(remR, lChunkDone)
}

func (e *a64OptEmit) emitBackedge(lLoopTop, lChunkDone arm64.Label, isFor bool) {
	if !isFor {
		e.a.B(lLoopTop)
		return
	}
	// Advance idx += step, decrement rem -= 1; loop while rem > 0.
	idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X12)
	if e.reg.HasConstStep {
		st := e.reg.ConstStep
		if st >= 0 && st < 4096 {
			e.a.ADDImm(idxR, idxR, uint32(st))
		} else if st < 0 && st > -4096 {
			e.a.SUBImm(idxR, idxR, uint32(-st))
		} else {
			e.a.MOVImm64(arm64.X13, uint64(st))
			e.a.ADD(idxR, idxR, arm64.X13)
		}
	} else {
		stepR := e.loadG(e.alloc.ValLoc[e.stepVal], arm64.X13)
		e.a.ADD(idxR, idxR, stepR)
	}
	e.storeG(e.alloc.VarLoc[e.idxVar], idxR)

	remR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X14)
	e.a.SUBSImm(remR, remR, 1)
	e.storeG(e.alloc.ValLoc[e.cntVal], remR)
	e.a.BCond(arm64.EQ, lChunkDone)
	if e.reg.HasInnerFor {
		e.a.SUBSImm(a64Poll, a64Poll, 1)
		e.a.BCond(arm64.LE, e.pollLbl)
	}
	e.a.B(lLoopTop)
}

func isA64InnerStepTrampoline(blk *ir.Block, headBlk int) bool {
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

// findArrIntKey0Slot returns the invariant local table slot for in.Args[0]
// when it is sound to handle idx == 0 via the table's hash part instead of deopting.
// Soundness requires that no other BCE=true access on the same array relies on
// `in`'s bounds check (i.e. every BCE=true access on arrID is independently proven
// in-bounds by a preheader OpGuardRange).
func (e *a64OptEmit) findArrIntKey0Slot(in *ir.Inst) (int, bool) {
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

func (e *a64OptEmit) preciseDeoptLbl(in *ir.Inst) arm64.Label {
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
			idxD := e.loadG(e.alloc.ValLoc[inCopy.Args[1]], arm64.X12)
			e.c.storeReg(int(w.C()), idxD, arm64.XZR)
		}
		e.a.B(e.c.pcLabels[inCopy.DeoptPC])
	})
	return l
}

func (e *a64OptEmit) emitBlockTerm(blk *ir.Block, blockLabels []arm64.Label, lLoopTop, lChunkDone arm64.Label, isFor bool, cmpIdx int, invert bool) {
	emitInnerPollExit := func() {
		if isFor {
			a := int(e.reg.ForBase)
			remD := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
			e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
			e.a.ADD(arm64.X12, remD, arm64.X13)
			e.a.SUBImm(arm64.X12, arm64.X12, 1)
			e.c.storeReg(a, arm64.X12, arm64.XZR)
			e.emitStoreForStepAndIdx(a)
		}
		e.emitMaterializeVars(false)
		e.a.B(e.c.poll(e.reg.InnerWhileHeadPC))
	}
	emitBatchPoll := func() {
		if blk.Term.BatchPollPC <= 0 {
			return
		}
		batchPC := blk.Term.BatchPollPC
		lBatchPoll := e.a.NewLabel()
		if blk.Term.BatchPollTwoPtr {
			hiR := e.loadG(e.alloc.ValLoc[blk.Term.BatchPollCnt], arm64.X12)
			loR := e.loadG(e.alloc.ValLoc[blk.Term.BatchPollLo], arm64.X13)
			e.a.SUB(arm64.X12, hiR, loR)
			e.a.SUBImm(arm64.X12, arm64.X12, 1)
			e.a.LSRImm(arm64.X12, arm64.X12, 1)
			e.a.CMP(arm64.X12, a64Poll)
			e.a.BCond(arm64.GE, lBatchPoll)
			e.a.SUB(a64Poll, a64Poll, arm64.X12)
			e.a.SUBImm(a64Poll, a64Poll, 1)
		} else {
			cntR := e.loadG(e.alloc.ValLoc[blk.Term.BatchPollCnt], arm64.X12)
			e.a.CMP(cntR, a64Poll)
			e.a.BCond(arm64.GE, lBatchPoll)
			e.a.SUB(a64Poll, a64Poll, cntR)
			e.a.SUBImm(a64Poll, a64Poll, 1)
		}
		e.c.deferred = append(e.c.deferred, func() {
			e.a.Bind(lBatchPoll)
			if isFor {
				a := int(e.reg.ForBase)
				remD := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
				e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
				e.a.ADD(arm64.X12, remD, arm64.X13)
				e.a.SUBImm(arm64.X12, arm64.X12, 1)
				e.c.storeReg(a, arm64.X12, arm64.XZR)
				e.emitStoreForStepAndIdx(a)
			}
			e.emitMaterializeVars(false)
			e.a.B(e.c.poll(batchPC))
		})
	}
	emitFallthrough := func(targetBlk int) {
		if isA64EmptyBackedgeBlock(e.reg.Blocks[targetBlk]) {
			e.emitBackedge(lLoopTop, lChunkDone, isFor)
			return
		}
		if blk.Term.BatchPollPC > 0 && targetBlk == blk.Term.Succ[0] {
			emitBatchPoll()
		}
		if e.reg.HasInnerWhile && targetBlk == e.reg.InnerWhileHeadBlk && blk.ID < e.reg.InnerWhileHeadBlk && e.reg.InnerWhileConstIters > 0 {
			lInnerPoll := e.a.NewLabel()
			e.a.SUBSImm(a64Poll, a64Poll, uint32(e.reg.InnerWhileConstIters))
			e.a.BCond(arm64.LE, lInnerPoll)
			if targetBlk != blk.ID+1 {
				e.a.B(blockLabels[targetBlk])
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
					e.a.B(blockLabels[targetBlk])
				}
				return
			}
			lInnerPoll := e.a.NewLabel()
			e.a.SUBSImm(a64Poll, a64Poll, 1)
			e.a.BCond(arm64.GT, blockLabels[targetBlk])
			e.a.B(lInnerPoll)
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lInnerPoll)
				emitInnerPollExit()
			})
			return
		}
		if blk.Term.PollPC > 0 && !blk.Term.PollElided {
			pollPC := blk.Term.PollPC
			lInnerPoll := e.a.NewLabel()
			e.a.SUBSImm(a64Poll, a64Poll, 1)
			e.a.BCond(arm64.GT, blockLabels[targetBlk])
			e.a.B(lInnerPoll)
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lInnerPoll)
				if isFor {
					a := int(e.reg.ForBase)
					remD := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
					e.a.LDR(arm64.X13, a64Ctx, jitCtxOptOuterRem)
					e.a.ADD(arm64.X12, remD, arm64.X13)
					e.a.SUBImm(arm64.X12, arm64.X12, 1)
					e.c.storeReg(a, arm64.X12, arm64.XZR)
					e.emitStoreForStepAndIdx(a)
				}
				e.emitMaterializeVars(false)
				e.a.B(e.c.poll(pollPC))
			})
			return
		}
		if targetBlk != blk.ID+1 {
			e.a.B(blockLabels[targetBlk])
		}
	}
	resolveTargetLbl := func(targetBlk int) arm64.Label {
		if e.reg.HasInnerWhile && targetBlk == e.reg.InnerWhileHeadBlk && blk.ID < e.reg.InnerWhileHeadBlk && e.reg.InnerWhileConstIters > 0 {
			lWrap := e.a.NewLabel()
			lInnerPoll := e.a.NewLabel()
			e.c.deferred = append(e.c.deferred, func() {
				e.a.Bind(lWrap)
				e.a.SUBSImm(a64Poll, a64Poll, uint32(e.reg.InnerWhileConstIters))
				e.a.BCond(arm64.LE, lInnerPoll)
				e.a.B(blockLabels[targetBlk])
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
				e.a.SUBSImm(a64Poll, a64Poll, 1)
				e.a.BCond(arm64.GT, blockLabels[targetBlk])
				e.a.Bind(lInnerPoll)
				emitInnerPollExit()
			})
			return lWrap
		}
		return blockLabels[targetBlk]
	}
	emitInlineInnerBackedge := func() {
		if e.reg.InnerWhileConstIters > 0 {
			e.a.B(blockLabels[blk.ID])
			return
		}
		lInnerPoll := e.a.NewLabel()
		e.a.SUBSImm(a64Poll, a64Poll, 1)
		e.a.BCond(arm64.GT, blockLabels[blk.ID])
		e.a.B(lInnerPoll)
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
				tblR := e.loadG(e.alloc.ValLoc[in.Args[0]], arm64.X12)
				shapeR := e.loadG(e.alloc.ValLoc[in.Args[1]], arm64.X14)
				falseLbl := resolveTargetLbl(falseBlk)
				e.a.LDRW(arm64.X13, tblR, jitTblShapeRef)
				e.a.CMPW(arm64.X13, shapeR)
				e.a.BCond(arm64.NE, falseLbl)
				if !in.BCE {
					e.a.LDRB(arm64.X13, tblR, jitTblFlags)
					e.c.branchBitSet(arm64.X13, jitTblFlagIsProtoBit, falseLbl)
				}
				emitFallthrough(trueBlk)
				return
			}
			if inlineSelf && trueBlk == blk.ID && falseBlk != blk.ID {
				exitLbl := blockLabels[falseBlk]
				if in.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.BCond(mapA64NegIntCond(in.AuxCond), exitLbl)
					emitInlineInnerBackedge()
					return
				}
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
				e.a.FCMP(l, r)
				e.a.BCond(mapA64NegFPCond(in.AuxCond), exitLbl)
				emitInlineInnerBackedge()
				return
			}
			if inlineSelf && falseBlk == blk.ID && trueBlk != blk.ID {
				exitLbl := blockLabels[trueBlk]
				if in.Op == ir.OpCmpI {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.BCond(mapA64IntCond(in.AuxCond), exitLbl)
					emitInlineInnerBackedge()
					return
				}
				l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
				r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
				e.a.FCMP(l, r)
				e.a.BCond(mapA64FPCond(in.AuxCond), exitLbl)
				emitInlineInnerBackedge()
				return
			}
			if in.Op == ir.OpCmpI {
				if e.reg.HasInnerWhile && blk.ID > e.reg.InnerWhileHeadBlk && isA64InnerStepTrampoline(e.reg.Blocks[trueBlk], e.reg.InnerWhileHeadBlk) {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.BCond(mapA64NegIntCond(in.AuxCond), blockLabels[falseBlk])
					e.emitBlockInsts(e.reg.Blocks[trueBlk], -1, -1)
					if e.reg.InnerWhileConstIters > 0 || e.reg.Blocks[trueBlk].Term.PollElided {
						e.a.B(blockLabels[e.reg.InnerWhileHeadBlk])
					} else {
						lInnerPoll := e.a.NewLabel()
						e.a.SUBSImm(a64Poll, a64Poll, 1)
						e.a.BCond(arm64.GT, blockLabels[e.reg.InnerWhileHeadBlk])
						e.a.B(lInnerPoll)
						e.c.deferred = append(e.c.deferred, func() {
							e.a.Bind(lInnerPoll)
							emitInnerPollExit()
						})
					}
					return
				}
				if e.reg.PreciseDeopt && !invert && blk.Term.Succ[0] != blk.ID && e.reg.Blocks[trueBlk].Term.PollPC > 0 && isA64InnerStepTrampoline(e.reg.Blocks[trueBlk], e.reg.Blocks[trueBlk].Term.Succ[0]) {
					sb := e.reg.Blocks[trueBlk]
					hdrBlk := sb.Term.Succ[0]
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.BCond(mapA64NegIntCond(in.AuxCond), blockLabels[falseBlk])
					e.emitBlockInsts(sb, -1, -1)
					if sb.Term.PollElided {
						e.a.B(blockLabels[hdrBlk])
					} else {
						pollPC := sb.Term.PollPC
						lInnerPoll := e.a.NewLabel()
						e.a.SUBSImm(a64Poll, a64Poll, 1)
						e.a.BCond(arm64.GT, blockLabels[hdrBlk])
						e.a.B(lInnerPoll)
						e.c.deferred = append(e.c.deferred, func() {
							e.a.Bind(lInnerPoll)
							e.emitMaterializeVars(false)
							e.a.B(e.c.poll(pollPC))
						})
					}
					return
				}
				if e.reg.PreciseDeopt && !invert && blk.Term.Succ[0] != blk.ID && e.reg.Blocks[trueBlk].Term.PollPC > 0 && e.reg.Blocks[trueBlk].Term.PollElided && isA64EmptyBackedgeOrPollTramp(e.reg.Blocks[trueBlk]) {
					hdrBlk := e.reg.Blocks[trueBlk].Term.Succ[0]
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.BCond(mapA64IntCond(in.AuxCond), blockLabels[hdrBlk])
					emitFallthrough(falseBlk)
					return
				}
				if trueBlk == blk.ID+1 && falseBlk != blk.ID+1 {
					e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
					e.a.BCond(mapA64NegIntCond(in.AuxCond), resolveTargetLbl(falseBlk))
					emitFallthrough(trueBlk)
					return
				}
				e.emitCmpIImmOrReg(in.Args[0], in.Args[1], blk)
				e.a.BCond(mapA64IntCond(in.AuxCond), resolveTargetLbl(trueBlk))
				emitFallthrough(falseBlk)
				return
			}
			l := e.loadF(e.alloc.ValLoc[in.Args[0]], arm64.D24)
			r := e.loadF(e.alloc.ValLoc[in.Args[1]], arm64.D25)
			if trueBlk == blk.ID+1 && falseBlk != blk.ID+1 {
				e.a.FCMP(l, r)
				e.a.BCond(mapA64NegFPCond(in.AuxCond), resolveTargetLbl(falseBlk))
				emitFallthrough(trueBlk)
				return
			}
			e.a.FCMP(l, r)
			e.a.BCond(mapA64FPCond(in.AuxCond), resolveTargetLbl(trueBlk))
			emitFallthrough(falseBlk)
			return
		}
		cr := e.loadG(e.alloc.ValLoc[blk.Term.CondVal], arm64.X12)
		if inlineSelf && blk.Term.Succ[0] == blk.ID && blk.Term.Succ[1] != blk.ID {
			e.a.CBZ(cr, blockLabels[blk.Term.Succ[1]])
			emitInlineInnerBackedge()
			return
		}
		if inlineSelf && blk.Term.Succ[1] == blk.ID && blk.Term.Succ[0] != blk.ID {
			e.a.CBNZ(cr, blockLabels[blk.Term.Succ[0]])
			emitInlineInnerBackedge()
			return
		}
		if blk.Term.Succ[0] == blk.ID+1 && blk.Term.Succ[1] != blk.ID+1 {
			e.a.CBZ(cr, resolveTargetLbl(blk.Term.Succ[1]))
			emitFallthrough(blk.Term.Succ[0])
			return
		}
		e.a.CBNZ(cr, resolveTargetLbl(blk.Term.Succ[0]))
		emitFallthrough(blk.Term.Succ[1])
	case ir.TermExit:
		if isFor && blk.Term.NeedForIdx && e.idxVar >= 0 {
			idxR := e.loadG(e.alloc.VarLoc[e.idxVar], arm64.X14)
			e.c.storeReg(int(e.reg.ForBase+2), idxR, arm64.XZR)
		}
		e.emitMaterializeVars(true)
		e.a.B(e.c.pcLabels[blk.Term.ExitTargetPC])
	case ir.TermBackedge:
		e.emitBackedge(lLoopTop, lChunkDone, isFor)
	}
}

func (e *a64OptEmit) constIntPre(id ir.ValID) (int64, bool) {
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

func (e *a64OptEmit) constFloatBitsPre(id ir.ValID) (uint64, bool) {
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

func (e *a64OptEmit) emitCmpIImmOrReg(lID, rID ir.ValID, blk *ir.Block) {
	lLoc := e.alloc.ValLoc[lID]
	if fl, ok := e.fusedLoc[lID]; ok {
		lLoc = fl
	}
	l := e.loadG(lLoc, arm64.X12)
	if c, ok := e.constIntPre(rID); ok && c >= 0 && c <= 4095 {
		e.a.CMPImm(l, uint32(c))
		return
	}
	if blk != nil {
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.ID == rID && in.Op == ir.OpConstInt && in.ImmI >= 0 && in.ImmI <= 4095 {
				e.a.CMPImm(l, uint32(in.ImmI))
				return
			}
		}
	}
	rLoc := e.alloc.ValLoc[rID]
	if fl, ok := e.fusedLoc[rID]; ok {
		rLoc = fl
	}
	r := e.loadG(rLoc, arm64.X13)
	e.a.CMP(l, r)
}

func mapA64NegIntCond(c ir.CmpCond) arm64.Cond {
	switch c {
	case ir.CmpEQ:
		return arm64.NE
	case ir.CmpNE:
		return arm64.EQ
	case ir.CmpLT:
		return arm64.GE
	case ir.CmpLE:
		return arm64.GT
	case ir.CmpGT:
		return arm64.LE
	default:
		return arm64.LT
	}
}

func mapA64NegFPCond(c ir.CmpCond) arm64.Cond {
	// Exact IEEE-754 NaN-safe inverses of mapA64FPCond after ARM64 FCMP (NaN -> NZCV=0011).
	switch c {
	case ir.CmpEQ:
		return arm64.NE
	case ir.CmpNE:
		return arm64.EQ
	case ir.CmpLT:
		return arm64.PL
	case ir.CmpLE:
		return arm64.HI
	case ir.CmpGT:
		return arm64.LE
	default:
		return arm64.LT
	}
}

func mapA64IntCond(c ir.CmpCond) arm64.Cond {
	switch c {
	case ir.CmpEQ:
		return arm64.EQ
	case ir.CmpNE:
		return arm64.NE
	case ir.CmpLT:
		return arm64.LT
	case ir.CmpLE:
		return arm64.LE
	case ir.CmpGT:
		return arm64.GT
	default:
		return arm64.GE
	}
}

func mapA64FPCond(c ir.CmpCond) arm64.Cond {
	// All six ARM64 FCMP conditions below are exact IEEE-754 NaN-safe!
	switch c {
	case ir.CmpEQ:
		return arm64.EQ
	case ir.CmpNE:
		return arm64.NE
	case ir.CmpLT:
		return arm64.MI
	case ir.CmpLE:
		return arm64.LS
	case ir.CmpGT:
		return arm64.GT
	default:
		return arm64.GE
	}
}

func (e *a64OptEmit) emitPeriodicStrByte(ps *ir.PeriodicStrBytePlan, lScalarLoop, lChunkDone arm64.Label) {
	lSkip := e.a.NewLabel()
	if e.reg.HasConstStep {
		if e.reg.ConstStep != 1 {
			return
		}
	} else if e.stepVal != ir.NoVal {
		stR := e.loadG(e.alloc.ValLoc[e.stepVal], arm64.X12)
		e.a.CMPImm(stR, 1)
		e.a.BCond(arm64.NE, lSkip)
	} else {
		return
	}

	strR := e.loadG(e.alloc.ValLoc[ps.StrVal], arm64.X17)
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if cntR != arm64.X12 {
		e.a.MOV(arm64.X12, cntR)
	}
	e.a.CMPImm(arm64.X12, 0)
	e.a.BCond(arm64.LE, lChunkDone)
	e.a.MOVImm64(arm64.X13, uint64(ps.Period))
	e.a.UDIV(arm64.X14, arm64.X12, arm64.X13)             // X14 = nFull
	e.a.MSUB(arm64.X15, arm64.X14, arm64.X13, arm64.X12) // X15 = rem
	e.a.CBZ(arm64.X14, lSkip)
	if ps.IsFloat {
		e.a.MOVImm64(arm64.X16, uint64(1)<<36)
		e.a.CMP(arm64.X14, arm64.X16)
		e.a.BCond(arm64.HI, lSkip)
	}
	if ps.OffDelta != 0 && (ps.Period&(ps.Period-1)) != 0 {
		// Non-power-of-two period requires idx + OffDelta .. idx + nFull*Period - 1 + OffDelta
		// not to wrap across signed int64 overflow (2^64 % Period != 0).
		idxR := e.loadG(e.alloc.VarLoc[ps.IdxVar], arm64.X12)
		e.a.MOVImm64(arm64.X16, uint64(ps.OffDelta))
		e.a.ADDS(arm64.X12, idxR, arm64.X16) // X12 = x0 = idx + OffDelta
		e.a.BCond(arm64.VS, lSkip)
		e.a.MUL(arm64.X16, arm64.X14, arm64.X13) // X16 = nFull * Period
		e.a.SUBImm(arm64.X16, arm64.X16, 1)      // X16 = span >= 0
		e.a.ADDS(arm64.X12, arm64.X12, arm64.X16) // X12 = x0 + span
		e.a.BCond(arm64.VS, lSkip)
	}

	// Sum bytes [0 .. Period-1] into X16.
	e.a.ADDImm(arm64.X12, strR, uint32(jitStrHeaderSize))
	e.a.MOV(arm64.X16, arm64.XZR)
	e.a.MOV(arm64.X13, arm64.XZR)
	lSum := e.a.NewLabel()
	e.a.Bind(lSum)
	e.a.LDRBReg(arm64.X17, arm64.X12, arm64.X13)
	e.a.ADD(arm64.X16, arm64.X16, arm64.X17)
	e.a.ADDImm(arm64.X13, arm64.X13, 1)
	e.a.CMPImm(arm64.X13, uint32(ps.Period))
	e.a.BCond(arm64.LT, lSum)

	// total = nFull * periodSum -> X16.
	e.a.MUL(arm64.X16, arm64.X16, arm64.X14)

	accLoc := e.alloc.VarLoc[ps.AccVar]
	if ps.IsFloat {
		accF := e.loadF(accLoc, arm64.D24)
		if accF != arm64.D24 {
			e.a.FMOV(arm64.D24, accF)
		}
		// Reject NaN, ±Inf, -0.0, and any fractional float by bit-comparing acc with float64(int64(acc)).
		e.a.FCVTZS(arm64.X12, arm64.D24)
		e.a.SCVTF(arm64.D25, arm64.X12)
		e.a.FMOVToG(arm64.X13, arm64.D24)
		e.a.FMOVToG(arm64.X17, arm64.D25) // keep X14=nFull and X15=rem intact
		e.a.CMP(arm64.X13, arm64.X17)
		e.a.BCond(arm64.NE, lSkip)
		// Guard |acc| + float64(total) <= 2^53 (0x4340000000000000).
		e.a.FABS(arm64.D25, arm64.D24)
		e.a.SCVTF(arm64.D26, arm64.X16)
		e.a.FADD(arm64.D25, arm64.D25, arm64.D26)
		e.a.MOVImm64(arm64.X12, 0x4340000000000000) // 2^53
		e.a.FMOVToF(arm64.D27, arm64.X12)
		e.a.FCMP(arm64.D25, arm64.D27)
		e.a.BCond(arm64.VS, lSkip)
		e.a.BCond(arm64.HI, lSkip)
		e.a.FADD(arm64.D24, arm64.D24, arm64.D26)
		e.storeF(accLoc, arm64.D24)
	} else {
		accR := e.loadG(accLoc, arm64.X12)
		e.a.ADD(arm64.X12, accR, arm64.X16)
		e.storeG(accLoc, arm64.X12)
	}

	// idx += nFull * Period; cnt = rem.
	e.a.MOVImm64(arm64.X13, uint64(ps.Period))
	e.a.MUL(arm64.X14, arm64.X14, arm64.X13)
	idxLoc := e.alloc.VarLoc[ps.IdxVar]
	idxR := e.loadG(idxLoc, arm64.X12)
	e.a.ADD(arm64.X12, idxR, arm64.X14)
	e.storeG(idxLoc, arm64.X12)

	if ps.Trace {
		execSlot := uint32(0)
		if ps.IsFloat {
			execSlot = 6
		}
		e.emitAlgBumpStat(execSlot)
	}
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X15)
	e.a.CBZ(arm64.X15, lChunkDone)
	e.a.B(lScalarLoop)

	e.a.Bind(lSkip)
	if ps.Trace {
		fbSlot := uint32(1)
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
func (e *a64OptEmit) emitPeriodicSeq(ps *ir.PeriodicSeqPlan, lScalarLoop, lChunkDone arm64.Label) {
	if ps.HasSeq2 {
		e.emitPeriodicSeq2(ps, lScalarLoop, lChunkDone)
		return
	}
	lSkip := e.a.NewLabel()

	// 1. Load cnt; exit early if <= 0.
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if cntR != arm64.X12 {
		e.a.MOV(arm64.X12, cntR)
	}
	e.a.CMPImm(arm64.X12, 0)
	e.a.BCond(arm64.LE, lChunkDone)

	// 2. Load & validate period P -> X13; compute nFull (X14), rem (X15).
	if ps.HasConstP {
		e.a.MOVImm64(arm64.X13, uint64(ps.Period))
	} else {
		pR := e.loadG(e.alloc.ValLoc[ps.PeriodVal], arm64.X13)
		if pR != arm64.X13 {
			e.a.MOV(arm64.X13, pR)
		}
		// Require 1 <= P <= 4096.
		e.a.SUBImm(arm64.X14, arm64.X13, 1)
		e.a.MOVImm64(arm64.X15, 4096)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.CS, lSkip)
		// Require cnt >= 2*P for runtime P.
		e.a.LSLImm(arm64.X14, arm64.X13, 1)
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.LT, lSkip)
	}
	e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8)
	e.a.UDIV(arm64.X14, arm64.X12, arm64.X13)             // X14 = nFull
	e.a.MSUB(arm64.X15, arm64.X14, arm64.X13, arm64.X12) // X15 = rem
	e.a.CBZ(arm64.X14, lSkip)
	e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+27*8)
	e.a.STR(arm64.X15, a64Ctx, jitCtxOptSpill+28*8)

	// 3. Guard source length >= base + P - 1; save srcBase -> [29].
	e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8)
	if ps.Base-1 != 0 {
		e.a.MOVImm64(arm64.X12, uint64(ps.Base-1))
		e.a.ADD(arm64.X13, arm64.X13, arm64.X12)
	}
	if ps.SrcKind == ir.PeriodicSrcStrByte {
		srcR := e.loadG(e.alloc.ValLoc[ps.SrcVal], arm64.X17)
		e.a.LDR(arm64.X12, srcR, jitStrLen)
		e.a.CMP(arm64.X12, arm64.X13)
		e.a.BCond(arm64.LO, lSkip)
		e.a.MOVImm64(arm64.X12, uint64(jitStrHeaderSize)+uint64(ps.Base-1))
		e.a.ADD(arm64.X12, arm64.X12, srcR)
		e.a.STR(arm64.X12, a64Ctx, jitCtxOptSpill+29*8)
	} else {
		lenR := e.loadG(e.alloc.LenLoc[ps.SrcVal], arm64.X12)
		e.a.CMP(lenR, arm64.X13)
		e.a.BCond(arm64.LO, lSkip)
		baseR := e.loadG(e.alloc.ValLoc[ps.SrcVal], arm64.X17)
		e.a.MOVImm64(arm64.X12, uint64(ps.Base-1)*8)
		e.a.ADD(arm64.X12, arm64.X12, baseR)
		e.a.STR(arm64.X12, a64Ctx, jitCtxOptSpill+29*8)
	}

	// 4. For FloatSum, reject non-exact / -0.0 / NaN / ±Inf acc before running period loop.
	//    For float-element FloatSum, select exact dyadic scale K in {2^16, 1.0} in D26 (and
	//    1/K in D27) so both dyadic fractions and large integers up to 2^53 reduce exactly.
	//    For FloatMin/FloatMax, reject NaN or -0.0 acc (strict total order without tie ambiguity).
	isFltElem := ps.SrcKind == ir.PeriodicSrcArrFloat || (ps.HasLut && ps.LutIsFlt)
	accLoc := e.alloc.VarLoc[ps.AccVar]
	if ps.OpKind == ir.PeriodicOpFloatSum {
		accF := e.loadF(accLoc, arm64.D24)
		if accF != arm64.D24 {
			e.a.FMOV(arm64.D24, accF)
		}
		if isFltElem {
			e.a.FMOVToG(arm64.X12, arm64.D24)
			e.a.MOVImm64(arm64.X13, 0x7fffffffffffffff)
			e.a.AND(arm64.X12, arm64.X12, arm64.X13)
			e.a.MOVImm64(arm64.X14, 0x40f0000000000000) // 2^16
			e.a.MOVImm64(arm64.X15, 0x4230000000000000) // 2^36
			e.a.MOVImm64(arm64.X16, 0x3ff0000000000000) // 1.0
			e.a.CMP(arm64.X12, arm64.X15)
			e.a.CSEL(arm64.X14, arm64.X16, arm64.X14, arm64.HS)
			if !ps.HasLut {
				e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+29*8)
				e.a.LDR(arm64.X12, arm64.X12, 0)
				e.a.AND(arm64.X12, arm64.X12, arm64.X13)
				e.a.MOVImm64(arm64.X15, 0x41e0000000000000) // 2^31
				e.a.CMP(arm64.X12, arm64.X15)
				e.a.CSEL(arm64.X14, arm64.X16, arm64.X14, arm64.HS)
			}
			e.a.FMOVToF(arm64.D26, arm64.X14) // D26 = scale K
			e.a.MOVImm64(arm64.X15, 0x7fe0000000000000)
			e.a.SUB(arm64.X15, arm64.X15, arm64.X14)
			e.a.FMOVToF(arm64.D27, arm64.X15) // D27 = 1/K (exact for K = 2^S)
			e.a.FMUL(arm64.D25, arm64.D24, arm64.D26)
			e.a.FCVTZS(arm64.X12, arm64.D25)
			e.a.SCVTF(arm64.D25, arm64.X12)
			e.a.FMUL(arm64.D25, arm64.D25, arm64.D27)
		} else {
			e.a.FCVTZS(arm64.X12, arm64.D24)
			e.a.SCVTF(arm64.D25, arm64.X12)
		}
		e.a.FMOVToG(arm64.X13, arm64.D24)
		e.a.FMOVToG(arm64.X17, arm64.D25)
		e.a.CMP(arm64.X13, arm64.X17)
		e.a.BCond(arm64.NE, lSkip)
	} else if ps.OpKind == ir.PeriodicOpFloatMin || ps.OpKind == ir.PeriodicOpFloatMax {
		accF := e.loadF(accLoc, arm64.D24)
		e.a.FCMP(accF, accF)
		e.a.BCond(arm64.VS, lSkip)
		e.a.FMOVToG(arm64.X13, accF)
		e.a.MOVImm64(arm64.X17, 0x8000000000000000)
		e.a.CMP(arm64.X13, arm64.X17)
		e.a.BCond(arm64.EQ, lSkip)
	}

	// 5. Load idx0; compute x0 = idx0 + OffDelta (overflow-checked if !IsPow2).
	idxLoc := e.alloc.VarLoc[ps.IdxVar]
	idxR := e.loadG(idxLoc, arm64.X12)
	if idxR != arm64.X12 {
		e.a.MOV(arm64.X12, idxR)
	}
	if ps.OffDelta != 0 {
		e.a.MOVImm64(arm64.X13, uint64(ps.OffDelta))
		if !ps.IsPow2 {
			e.a.ADDS(arm64.X12, arm64.X12, arm64.X13)
			e.a.BCond(arm64.VS, lSkip)
		} else {
			e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
		}
	}
	if !ps.IsPow2 {
		e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+27*8) // nFull
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8) // P
		e.a.MUL(arm64.X14, arm64.X14, arm64.X13)        // nExec
		e.a.SUBImm(arm64.X14, arm64.X14, 1)             // nExec - 1 >= 0
		e.a.MOVImm64(arm64.X15, uint64(ps.Step))
		e.a.MUL(arm64.X16, arm64.X14, arm64.X15)
		e.a.SMULH(arm64.X17, arm64.X14, arm64.X15)
		e.a.ASRImm(arm64.X14, arm64.X16, 63)
		e.a.CMP(arm64.X17, arm64.X14)
		e.a.BCond(arm64.NE, lSkip)
		e.a.ADDS(arm64.X14, arm64.X12, arm64.X16) // xEnd = x0 + span
		e.a.BCond(arm64.VS, lSkip)
	}

	// 6. Compute r0 = floorMod(x0, P) -> X17, stepMod = floorMod(Step, P) -> [25].
	if ps.IsPow2 {
		mask := uint64(ps.Period - 1)
		e.a.MOVImm64(arm64.X13, mask)
		e.a.AND(arm64.X17, arm64.X12, arm64.X13)
		e.a.MOVImm64(arm64.X13, uint64(ps.Step)&mask)
		e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+25*8)
	} else {
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8) // P
		e.a.SDIV(arm64.X14, arm64.X12, arm64.X13)
		e.a.MSUB(arm64.X14, arm64.X14, arm64.X13, arm64.X12)
		e.a.ADD(arm64.X15, arm64.X14, arm64.X13)
		e.a.CMPImm(arm64.X14, 0)
		e.a.CSEL(arm64.X17, arm64.X15, arm64.X14, arm64.LT) // X17 = r0

		e.a.MOVImm64(arm64.X12, uint64(ps.Step))
		e.a.SDIV(arm64.X14, arm64.X12, arm64.X13)
		e.a.MSUB(arm64.X14, arm64.X14, arm64.X13, arm64.X12)
		e.a.ADD(arm64.X15, arm64.X14, arm64.X13)
		e.a.CMPImm(arm64.X14, 0)
		e.a.CSEL(arm64.X14, arm64.X15, arm64.X14, arm64.LT)
		e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+25*8)
	}

	// 7. Period loop (P iterations): X17 = r, X14 = remaining count, [30]=pAcc, [31]=pAbs.
	e.a.STR(arm64.XZR, a64Ctx, jitCtxOptSpill+30*8)
	e.a.STR(arm64.XZR, a64Ctx, jitCtxOptSpill+31*8)
	e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+26*8) // k = P
	mayBeNeg := ps.SrcKind == ir.PeriodicSrcArrInt || (ps.HasLut && !ps.LutIsFlt)
	loadElem := func(dst arm64.Reg) {
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+29*8)
		if ps.SrcKind == ir.PeriodicSrcStrByte {
			e.a.LDRBReg(dst, arm64.X12, arm64.X17)
		} else {
			e.a.LDRReg(dst, arm64.X12, arm64.X17, true)
		}
		if ps.HasLut {
			e.a.SUBImm(arm64.X12, dst, 1)
			lutLenR := e.loadG(e.alloc.LenLoc[ps.LutVal], arm64.X13)
			e.a.CMP(arm64.X12, lutLenR)
			e.a.BCond(arm64.HS, lSkip)
			lutBaseR := e.loadG(e.alloc.ValLoc[ps.LutVal], arm64.X13)
			e.a.LDRReg(dst, lutBaseR, arm64.X12, true)
		}
	}
	advanceR := func() {
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+25*8) // stepMod
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8) // P
		e.a.ADD(arm64.X17, arm64.X17, arm64.X12)
		e.a.SUB(arm64.X15, arm64.X17, arm64.X13)
		e.a.CMP(arm64.X17, arm64.X13)
		e.a.CSEL(arm64.X17, arm64.X15, arm64.X17, arm64.CS)
	}

	lLoopDone := e.a.NewLabel()
	if ps.OpKind == ir.PeriodicOpIntMin || ps.OpKind == ir.PeriodicOpIntMax {
		loadElem(arm64.X15)
		e.a.STR(arm64.X15, a64Ctx, jitCtxOptSpill+30*8)
		advanceR()
		e.a.SUBSImm(arm64.X14, arm64.X14, 1)
		e.a.BCond(arm64.EQ, lLoopDone)
	} else if ps.OpKind == ir.PeriodicOpFloatMin || ps.OpKind == ir.PeriodicOpFloatMax {
		loadElem(arm64.X15)
		e.a.FMOVToF(arm64.D24, arm64.X15)
		e.a.FCMP(arm64.D24, arm64.D24)
		e.a.BCond(arm64.VS, lSkip)
		e.a.MOVImm64(arm64.X16, 0x8000000000000000)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.BCond(arm64.EQ, lSkip)
		e.a.STR(arm64.X15, a64Ctx, jitCtxOptSpill+30*8)
		advanceR()
		e.a.SUBSImm(arm64.X14, arm64.X14, 1)
		e.a.BCond(arm64.EQ, lLoopDone)
	}
	lLoop := e.a.NewLabel()
	e.a.Bind(lLoop)
	loadElem(arm64.X15)
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.ADD(arm64.X16, arm64.X16, arm64.X15)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpIntXor:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.EOR(arm64.X16, arm64.X16, arm64.X15)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpIntMin:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.CSEL(arm64.X16, arm64.X15, arm64.X16, arm64.LT)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpIntMax:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.CSEL(arm64.X16, arm64.X15, arm64.X16, arm64.GT)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpFloatMin, ir.PeriodicOpFloatMax:
		e.a.FMOVToF(arm64.D24, arm64.X15)
		e.a.FCMP(arm64.D24, arm64.D24)
		e.a.BCond(arm64.VS, lSkip)
		e.a.MOVImm64(arm64.X16, 0x8000000000000000)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.BCond(arm64.EQ, lSkip)
		e.a.LDRD(arm64.D25, a64Ctx, jitCtxOptSpill+30*8)
		e.a.FCMP(arm64.D24, arm64.D25)
		lKeep := e.a.NewLabel()
		if ps.OpKind == ir.PeriodicOpFloatMin {
			e.a.BCond(arm64.GE, lKeep)
		} else {
			e.a.BCond(arm64.LE, lKeep)
		}
		e.a.STR(arm64.X15, a64Ctx, jitCtxOptSpill+30*8)
		e.a.Bind(lKeep)
	case ir.PeriodicOpFloatSum:
		if isFltElem {
			e.a.FMOVToF(arm64.D24, arm64.X15)
			e.a.FMUL(arm64.D25, arm64.D24, arm64.D26)
			e.a.FCVTZS(arm64.X12, arm64.D25)
			e.a.SCVTF(arm64.D25, arm64.X12)
			e.a.FMUL(arm64.D25, arm64.D25, arm64.D27)
			e.a.FMOVToG(arm64.X13, arm64.D25)
			e.a.CMP(arm64.X15, arm64.X13)
			e.a.BCond(arm64.NE, lSkip)
			e.a.SUB(arm64.X13, arm64.XZR, arm64.X12)
			e.a.CMPImm(arm64.X12, 0)
			e.a.CSEL(arm64.X15, arm64.X13, arm64.X12, arm64.LT) // |v|
			e.a.MOVImm64(arm64.X13, uint64(1)<<53)
			e.a.CMP(arm64.X15, arm64.X13)
			e.a.BCond(arm64.HI, lSkip)
			e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
			e.a.ADD(arm64.X16, arm64.X16, arm64.X12)
			e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
			e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+31*8)
			e.a.ADDS(arm64.X16, arm64.X16, arm64.X15)
			e.a.BCond(arm64.CS, lSkip)
			e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+31*8)
		} else {
			e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
			e.a.ADD(arm64.X16, arm64.X16, arm64.X15)
			e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
			if mayBeNeg {
				e.a.SUB(arm64.X12, arm64.XZR, arm64.X15)
				e.a.CMPImm(arm64.X15, 0)
				e.a.CSEL(arm64.X15, arm64.X12, arm64.X15, arm64.LT)
			}
			e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+31*8)
			e.a.ADDS(arm64.X16, arm64.X16, arm64.X15)
			e.a.BCond(arm64.CS, lSkip)
			e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+31*8)
		}
	}
	advanceR()
	e.a.SUBSImm(arm64.X14, arm64.X14, 1)
	e.a.BCond(arm64.NE, lLoop)
	e.a.Bind(lLoopDone)

	// 8. Combine nFull full periods into acc.
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+30*8)
		e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
		accR := e.loadG(accLoc, arm64.X13)
		e.a.ADD(arm64.X13, accR, arm64.X12)
		e.storeG(accLoc, arm64.X13)
	case ir.PeriodicOpIntXor:
		lEven := e.a.NewLabel()
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.TBZ(arm64.X12, 0, lEven)
		accR := e.loadG(accLoc, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.a.EOR(arm64.X13, accR, arm64.X12)
		e.storeG(accLoc, arm64.X13)
		e.a.Bind(lEven)
	case ir.PeriodicOpIntMin:
		accR := e.loadG(accLoc, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X12, accR)
		e.a.CSEL(arm64.X13, arm64.X12, accR, arm64.LT)
		e.storeG(accLoc, arm64.X13)
	case ir.PeriodicOpIntMax:
		accR := e.loadG(accLoc, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X12, accR)
		e.a.CSEL(arm64.X13, arm64.X12, accR, arm64.GT)
		e.storeG(accLoc, arm64.X13)
	case ir.PeriodicOpFloatMin, ir.PeriodicOpFloatMax:
		accF := e.loadF(accLoc, arm64.D25)
		e.a.LDRD(arm64.D24, a64Ctx, jitCtxOptSpill+30*8)
		e.a.FCMP(arm64.D24, accF)
		lNoUpd := e.a.NewLabel()
		if ps.OpKind == ir.PeriodicOpFloatMin {
			e.a.BCond(arm64.GE, lNoUpd)
		} else {
			e.a.BCond(arm64.LE, lNoUpd)
		}
		e.storeF(accLoc, arm64.D24)
		e.a.Bind(lNoUpd)
	case ir.PeriodicOpFloatSum:
		// Exact integer proof: pAbs <= 2^53, nFull*pAbs <= 2^53, |acc| + nFull*pAbs <= 2^53.
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8) // pAbs
		e.a.MOVImm64(arm64.X15, uint64(1)<<53)
		e.a.CMP(arm64.X13, arm64.X15)
		e.a.BCond(arm64.HI, lSkip)
		lAbsZero := e.a.NewLabel()
		lMulOK := e.a.NewLabel()
		e.a.CBZ(arm64.X13, lAbsZero)
		e.a.UDIV(arm64.X14, arm64.X15, arm64.X13)        // maxN = 2^53 / pAbs
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)  // nFull
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.HI, lSkip)
		e.a.MUL(arm64.X14, arm64.X12, arm64.X13)         // exact mul = nFull * pAbs <= 2^53
		e.a.B(lMulOK)
		e.a.Bind(lAbsZero)
		e.a.MOV(arm64.X14, arm64.XZR)
		e.a.Bind(lMulOK)
		accF := e.loadF(accLoc, arm64.D24)
		if accF != arm64.D24 {
			e.a.FMOV(arm64.D24, accF)
		}
		if isFltElem {
			e.a.FMUL(arm64.D25, arm64.D24, arm64.D26)
			e.a.FCVTZS(arm64.X12, arm64.D25)
		} else {
			e.a.FCVTZS(arm64.X12, arm64.D24)
		}
		e.a.SUB(arm64.X13, arm64.XZR, arm64.X12)
		e.a.CMPImm(arm64.X12, 0)
		e.a.CSEL(arm64.X12, arm64.X13, arm64.X12, arm64.LT) // |int64(acc * K)|
		e.a.ADDS(arm64.X14, arm64.X14, arm64.X12)
		e.a.BCond(arm64.CS, lSkip)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.HI, lSkip)
		// Exact int64 scaled delta = nFull * pSum (|delta| <= 2^53).
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+30*8)
		e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
		e.a.SCVTF(arm64.D25, arm64.X12)
		if isFltElem {
			e.a.FMUL(arm64.D25, arm64.D25, arm64.D27)
		}
		e.a.FADD(arm64.D24, arm64.D24, arm64.D25)
		e.storeF(accLoc, arm64.D24)
	}

	// 9. Advance idx += (nFull * P) * Step, update cnt = rem, bump trace counter.
	e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
	e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8)
	e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
	if ps.Step != 1 {
		e.a.MOVImm64(arm64.X13, uint64(ps.Step))
		e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
	}
	idxR = e.loadG(idxLoc, arm64.X13)
	e.a.ADD(arm64.X13, idxR, arm64.X12)
	e.storeG(idxLoc, arm64.X13)

	if ps.Trace {
		e.emitAlgBumpStat(12)
	}
	e.a.LDR(arm64.X15, a64Ctx, jitCtxOptSpill+28*8)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X15)
	e.a.CBZ(arm64.X15, lChunkDone)
	e.a.B(lScalarLoop)

	e.a.Bind(lSkip)
	if ps.Trace {
		e.emitAlgBumpStat(13)
	}
}

// emitPeriodicSeq2 reduces full periods of f(seq1(i), seq2(i)) with combined period P = lcm(P1, P2).
// Uses optSpill[19..31] (requires UsedSpills <= 19):
//   [19]=P_lcm, [20]=P2, [21]=r2, [22]=step2Mod, [23]=src2Base, [24]=k,
//   [25]=step1Mod, [26]=P1, [27]=nFull, [28]=rem, [29]=src1Base, [30]=pAcc, [31]=pAbs.
func (e *a64OptEmit) emitPeriodicSeq2(ps *ir.PeriodicSeqPlan, lScalarLoop, lChunkDone arm64.Label) {
	lSkip := e.a.NewLabel()

	// 1. Load cnt; exit early if <= 0.
	cntR := e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if cntR != arm64.X12 {
		e.a.MOV(arm64.X12, cntR)
	}
	e.a.CMPImm(arm64.X12, 0)
	e.a.BCond(arm64.LE, lChunkDone)

	// 2. Load & validate P1 -> [26], P2 -> [20].
	if ps.HasConstP {
		e.a.MOVImm64(arm64.X13, uint64(ps.Period))
	} else {
		pR := e.loadG(e.alloc.ValLoc[ps.PeriodVal], arm64.X13)
		if pR != arm64.X13 {
			e.a.MOV(arm64.X13, pR)
		}
		e.a.SUBImm(arm64.X14, arm64.X13, 1)
		e.a.MOVImm64(arm64.X15, 4096)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.CS, lSkip)
	}
	e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8)
	if ps.HasConstP2 {
		e.a.MOVImm64(arm64.X13, uint64(ps.Period2))
	} else {
		pR := e.loadG(e.alloc.ValLoc[ps.Period2Val], arm64.X13)
		if pR != arm64.X13 {
			e.a.MOV(arm64.X13, pR)
		}
		e.a.SUBImm(arm64.X14, arm64.X13, 1)
		e.a.MOVImm64(arm64.X15, 4096)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.CS, lSkip)
	}
	e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+20*8)

	// 3. Compute P_lcm = lcm(P1, P2) -> [19].
	if ps.HasConstP && ps.HasConstP2 {
		g := ps.Period
		b := ps.Period2
		for b != 0 {
			g, b = b, g%b
		}
		pLCM := (ps.Period / g) * ps.Period2
		e.a.MOVImm64(arm64.X13, uint64(pLCM))
	} else {
		e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+26*8)
		e.a.LDR(arm64.X15, a64Ctx, jitCtxOptSpill+20*8)
		lGcd := e.a.NewLabel()
		lGcdDone := e.a.NewLabel()
		e.a.Bind(lGcd)
		e.a.CBZ(arm64.X15, lGcdDone)
		e.a.UDIV(arm64.X16, arm64.X14, arm64.X15)
		e.a.MSUB(arm64.X16, arm64.X16, arm64.X15, arm64.X14)
		e.a.MOV(arm64.X14, arm64.X15)
		e.a.MOV(arm64.X15, arm64.X16)
		e.a.B(lGcd)
		e.a.Bind(lGcdDone)
		e.a.LDR(arm64.X15, a64Ctx, jitCtxOptSpill+26*8)
		e.a.UDIV(arm64.X15, arm64.X15, arm64.X14)
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+20*8)
		e.a.MUL(arm64.X13, arm64.X15, arm64.X16)
		e.a.MOVImm64(arm64.X15, 4096)
		e.a.CMP(arm64.X13, arm64.X15)
		e.a.BCond(arm64.HI, lSkip)
	}
	e.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+19*8)

	cntR = e.loadG(e.alloc.ValLoc[e.cntVal], arm64.X12)
	if cntR != arm64.X12 {
		e.a.MOV(arm64.X12, cntR)
	}
	if !ps.HasConstP || !ps.HasConstP2 {
		e.a.LSLImm(arm64.X14, arm64.X13, 1)
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.LT, lSkip)
	}
	e.a.UDIV(arm64.X14, arm64.X12, arm64.X13)
	e.a.MSUB(arm64.X15, arm64.X14, arm64.X13, arm64.X12)
	e.a.CBZ(arm64.X14, lSkip)
	e.a.STR(arm64.X14, a64Ctx, jitCtxOptSpill+27*8)
	e.a.STR(arm64.X15, a64Ctx, jitCtxOptSpill+28*8)

	// 4. Guard both source lengths >= base + P - 1.
	guardSrc := func(kind ir.PeriodicSrcKind, val ir.ValID, base int64, pSlot, baseSlot int32) {
		e.a.LDR(arm64.X13, a64Ctx, pSlot)
		if base-1 != 0 {
			e.a.MOVImm64(arm64.X12, uint64(base-1))
			e.a.ADD(arm64.X13, arm64.X13, arm64.X12)
		}
		if kind == ir.PeriodicSrcStrByte {
			srcR := e.loadG(e.alloc.ValLoc[val], arm64.X17)
			e.a.LDR(arm64.X12, srcR, jitStrLen)
			e.a.CMP(arm64.X12, arm64.X13)
			e.a.BCond(arm64.LO, lSkip)
			e.a.MOVImm64(arm64.X12, uint64(jitStrHeaderSize)+uint64(base-1))
			e.a.ADD(arm64.X12, arm64.X12, srcR)
			e.a.STR(arm64.X12, a64Ctx, baseSlot)
		} else {
			lenR := e.loadG(e.alloc.LenLoc[val], arm64.X12)
			e.a.CMP(lenR, arm64.X13)
			e.a.BCond(arm64.LO, lSkip)
			baseR := e.loadG(e.alloc.ValLoc[val], arm64.X17)
			e.a.MOVImm64(arm64.X12, uint64(base-1)*8)
			e.a.ADD(arm64.X12, arm64.X12, baseR)
			e.a.STR(arm64.X12, a64Ctx, baseSlot)
		}
	}
	guardSrc(ps.SrcKind, ps.SrcVal, ps.Base, jitCtxOptSpill+26*8, jitCtxOptSpill+29*8)
	guardSrc(ps.Src2Kind, ps.Src2Val, ps.Base2, jitCtxOptSpill+20*8, jitCtxOptSpill+23*8)

	// 5. For FloatSum, reject non-integer / -0.0 / NaN / ±Inf acc.
	accLoc := e.alloc.VarLoc[ps.AccVar]
	if ps.OpKind == ir.PeriodicOpFloatSum {
		accF := e.loadF(accLoc, arm64.D24)
		if accF != arm64.D24 {
			e.a.FMOV(arm64.D24, accF)
		}
		e.a.FCVTZS(arm64.X12, arm64.D24)
		e.a.SCVTF(arm64.D25, arm64.X12)
		e.a.FMOVToG(arm64.X13, arm64.D24)
		e.a.FMOVToG(arm64.X17, arm64.D25)
		e.a.CMP(arm64.X13, arm64.X17)
		e.a.BCond(arm64.NE, lSkip)
	}

	// 6. Compute initial phase & stepMod for BOTH sequences with exact wrap-free guards.
	idxLoc := e.alloc.VarLoc[ps.IdxVar]
	if !ps.IsPow2 || !ps.IsPow2_2 {
		e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+27*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+19*8)
		e.a.MUL(arm64.X14, arm64.X14, arm64.X13)
		e.a.SUBImm(arm64.X14, arm64.X14, 1)
		e.a.MOVImm64(arm64.X15, uint64(ps.Step))
		e.a.MUL(arm64.X16, arm64.X14, arm64.X15)
		e.a.SMULH(arm64.X17, arm64.X14, arm64.X15)
		e.a.ASRImm(arm64.X14, arm64.X16, 63)
		e.a.CMP(arm64.X17, arm64.X14)
		e.a.BCond(arm64.NE, lSkip)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+24*8)
	}
	initPhase := func(offDelta int64, isPow2 bool, period int64, pSlot, stepSlot, rOutSlot int32) {
		idxR := e.loadG(idxLoc, arm64.X12)
		if idxR != arm64.X12 {
			e.a.MOV(arm64.X12, idxR)
		}
		if offDelta != 0 {
			e.a.MOVImm64(arm64.X13, uint64(offDelta))
			if !isPow2 {
				e.a.ADDS(arm64.X12, arm64.X12, arm64.X13)
				e.a.BCond(arm64.VS, lSkip)
			} else {
				e.a.ADD(arm64.X12, arm64.X12, arm64.X13)
			}
		}
		if !isPow2 {
			e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+24*8)
			e.a.ADDS(arm64.X14, arm64.X12, arm64.X16)
			e.a.BCond(arm64.VS, lSkip)
		}
		if isPow2 {
			mask := uint64(period - 1)
			e.a.MOVImm64(arm64.X13, mask)
			e.a.AND(arm64.X14, arm64.X12, arm64.X13)
			if rOutSlot >= 0 {
				e.a.STR(arm64.X14, a64Ctx, rOutSlot)
			} else {
				e.a.MOV(arm64.X17, arm64.X14)
			}
			e.a.MOVImm64(arm64.X13, uint64(ps.Step)&mask)
			e.a.STR(arm64.X13, a64Ctx, stepSlot)
		} else {
			e.a.LDR(arm64.X13, a64Ctx, pSlot)
			e.a.SDIV(arm64.X14, arm64.X12, arm64.X13)
			e.a.MSUB(arm64.X14, arm64.X14, arm64.X13, arm64.X12)
			e.a.ADD(arm64.X15, arm64.X14, arm64.X13)
			e.a.CMPImm(arm64.X14, 0)
			e.a.CSEL(arm64.X14, arm64.X15, arm64.X14, arm64.LT)
			if rOutSlot >= 0 {
				e.a.STR(arm64.X14, a64Ctx, rOutSlot)
			} else {
				e.a.MOV(arm64.X17, arm64.X14)
			}
			e.a.MOVImm64(arm64.X12, uint64(ps.Step))
			e.a.SDIV(arm64.X14, arm64.X12, arm64.X13)
			e.a.MSUB(arm64.X14, arm64.X14, arm64.X13, arm64.X12)
			e.a.ADD(arm64.X15, arm64.X14, arm64.X13)
			e.a.CMPImm(arm64.X14, 0)
			e.a.CSEL(arm64.X14, arm64.X15, arm64.X14, arm64.LT)
			e.a.STR(arm64.X14, a64Ctx, stepSlot)
		}
	}
	initPhase(ps.OffDelta, ps.IsPow2, ps.Period, jitCtxOptSpill+26*8, jitCtxOptSpill+25*8, -1)
	initPhase(ps.Off2Delta, ps.IsPow2_2, ps.Period2, jitCtxOptSpill+20*8, jitCtxOptSpill+22*8, jitCtxOptSpill+21*8)

	// 7. Combined period loop (P_lcm iterations): X17 = r1, [21] = r2, X14 = k, [30] = pAcc, [31] = pAbs.
	e.a.STR(arm64.XZR, a64Ctx, jitCtxOptSpill+30*8)
	e.a.STR(arm64.XZR, a64Ctx, jitCtxOptSpill+31*8)
	e.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+19*8)

	loadComb := func() {
		// v1 -> X15
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+29*8)
		if ps.SrcKind == ir.PeriodicSrcStrByte {
			e.a.LDRBReg(arm64.X15, arm64.X12, arm64.X17)
		} else {
			e.a.LDRReg(arm64.X15, arm64.X12, arm64.X17, true)
		}
		// v2 -> X16
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+23*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+21*8)
		if ps.Src2Kind == ir.PeriodicSrcStrByte {
			e.a.LDRBReg(arm64.X16, arm64.X12, arm64.X13)
		} else {
			e.a.LDRReg(arm64.X16, arm64.X12, arm64.X13, true)
		}
		switch ps.CombKind {
		case ir.PeriodicCombAdd:
			if ps.OpKind == ir.PeriodicOpFloatSum {
				e.a.ADDS(arm64.X15, arm64.X15, arm64.X16)
				e.a.BCond(arm64.VS, lSkip)
			} else {
				e.a.ADD(arm64.X15, arm64.X15, arm64.X16)
			}
		case ir.PeriodicCombSub:
			if ps.OpKind == ir.PeriodicOpFloatSum {
				e.a.SUBS(arm64.X15, arm64.X15, arm64.X16)
				e.a.BCond(arm64.VS, lSkip)
			} else {
				e.a.SUB(arm64.X15, arm64.X15, arm64.X16)
			}
		case ir.PeriodicCombMul:
			if ps.OpKind == ir.PeriodicOpFloatSum {
				e.a.MUL(arm64.X12, arm64.X15, arm64.X16)
				e.a.SMULH(arm64.X13, arm64.X15, arm64.X16)
				e.a.ASRImm(arm64.X16, arm64.X12, 63)
				e.a.CMP(arm64.X13, arm64.X16)
				e.a.BCond(arm64.NE, lSkip)
				e.a.MOV(arm64.X15, arm64.X12)
			} else {
				e.a.MUL(arm64.X15, arm64.X15, arm64.X16)
			}
		case ir.PeriodicCombXor:
			e.a.EOR(arm64.X15, arm64.X15, arm64.X16)
		case ir.PeriodicCombAnd:
			e.a.AND(arm64.X15, arm64.X15, arm64.X16)
		case ir.PeriodicCombOr:
			e.a.ORR(arm64.X15, arm64.X15, arm64.X16)
		}
	}
	advanceBoth := func() {
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+25*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+26*8)
		e.a.ADD(arm64.X17, arm64.X17, arm64.X12)
		e.a.SUB(arm64.X15, arm64.X17, arm64.X13)
		e.a.CMP(arm64.X17, arm64.X13)
		e.a.CSEL(arm64.X17, arm64.X15, arm64.X17, arm64.CS)

		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+21*8)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+22*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+20*8)
		e.a.ADD(arm64.X16, arm64.X16, arm64.X12)
		e.a.SUB(arm64.X15, arm64.X16, arm64.X13)
		e.a.CMP(arm64.X16, arm64.X13)
		e.a.CSEL(arm64.X16, arm64.X15, arm64.X16, arm64.CS)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+21*8)
	}

	lLoopDone := e.a.NewLabel()
	if ps.OpKind == ir.PeriodicOpIntMin || ps.OpKind == ir.PeriodicOpIntMax {
		loadComb()
		e.a.STR(arm64.X15, a64Ctx, jitCtxOptSpill+30*8)
		advanceBoth()
		e.a.SUBSImm(arm64.X14, arm64.X14, 1)
		e.a.BCond(arm64.EQ, lLoopDone)
	}
	lLoop := e.a.NewLabel()
	e.a.Bind(lLoop)
	loadComb()
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.ADD(arm64.X16, arm64.X16, arm64.X15)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpIntXor:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.EOR(arm64.X16, arm64.X16, arm64.X15)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpIntMin:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.CSEL(arm64.X16, arm64.X15, arm64.X16, arm64.LT)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpIntMax:
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X15, arm64.X16)
		e.a.CSEL(arm64.X16, arm64.X15, arm64.X16, arm64.GT)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
	case ir.PeriodicOpFloatSum:
		e.a.SUB(arm64.X12, arm64.XZR, arm64.X15)
		e.a.CMPImm(arm64.X15, 0)
		e.a.CSEL(arm64.X12, arm64.X12, arm64.X15, arm64.LT)
		e.a.MOVImm64(arm64.X13, uint64(1)<<53)
		e.a.CMP(arm64.X12, arm64.X13)
		e.a.BCond(arm64.HI, lSkip)
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.ADD(arm64.X16, arm64.X16, arm64.X15)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+30*8)
		e.a.LDR(arm64.X16, a64Ctx, jitCtxOptSpill+31*8)
		e.a.ADDS(arm64.X16, arm64.X16, arm64.X12)
		e.a.BCond(arm64.CS, lSkip)
		e.a.STR(arm64.X16, a64Ctx, jitCtxOptSpill+31*8)
	}
	advanceBoth()
	e.a.SUBSImm(arm64.X14, arm64.X14, 1)
	e.a.BCond(arm64.NE, lLoop)
	e.a.Bind(lLoopDone)

	// 8. Combine nFull full periods into acc.
	switch ps.OpKind {
	case ir.PeriodicOpIntSum:
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+30*8)
		e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
		accR := e.loadG(accLoc, arm64.X13)
		e.a.ADD(arm64.X13, accR, arm64.X12)
		e.storeG(accLoc, arm64.X13)
	case ir.PeriodicOpIntXor:
		lEven := e.a.NewLabel()
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.TBZ(arm64.X12, 0, lEven)
		accR := e.loadG(accLoc, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.a.EOR(arm64.X13, accR, arm64.X12)
		e.storeG(accLoc, arm64.X13)
		e.a.Bind(lEven)
	case ir.PeriodicOpIntMin:
		accR := e.loadG(accLoc, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X12, accR)
		e.a.CSEL(arm64.X13, arm64.X12, accR, arm64.LT)
		e.storeG(accLoc, arm64.X13)
	case ir.PeriodicOpIntMax:
		accR := e.loadG(accLoc, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+30*8)
		e.a.CMP(arm64.X12, accR)
		e.a.CSEL(arm64.X13, arm64.X12, accR, arm64.GT)
		e.storeG(accLoc, arm64.X13)
	case ir.PeriodicOpFloatSum:
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+31*8)
		e.a.MOVImm64(arm64.X15, uint64(1)<<53)
		e.a.CMP(arm64.X13, arm64.X15)
		e.a.BCond(arm64.HI, lSkip)
		lAbsZero := e.a.NewLabel()
		lMulOK := e.a.NewLabel()
		e.a.CBZ(arm64.X13, lAbsZero)
		e.a.UDIV(arm64.X14, arm64.X15, arm64.X13)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.CMP(arm64.X12, arm64.X14)
		e.a.BCond(arm64.HI, lSkip)
		e.a.MUL(arm64.X14, arm64.X12, arm64.X13)
		e.a.B(lMulOK)
		e.a.Bind(lAbsZero)
		e.a.MOV(arm64.X14, arm64.XZR)
		e.a.Bind(lMulOK)
		accF := e.loadF(accLoc, arm64.D24)
		if accF != arm64.D24 {
			e.a.FMOV(arm64.D24, accF)
		}
		e.a.FCVTZS(arm64.X12, arm64.D24)
		e.a.SUB(arm64.X13, arm64.XZR, arm64.X12)
		e.a.CMPImm(arm64.X12, 0)
		e.a.CSEL(arm64.X12, arm64.X13, arm64.X12, arm64.LT)
		e.a.ADDS(arm64.X14, arm64.X14, arm64.X12)
		e.a.BCond(arm64.CS, lSkip)
		e.a.CMP(arm64.X14, arm64.X15)
		e.a.BCond(arm64.HI, lSkip)
		e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
		e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+30*8)
		e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
		e.a.SCVTF(arm64.D25, arm64.X12)
		e.a.FADD(arm64.D24, arm64.D24, arm64.D25)
		e.storeF(accLoc, arm64.D24)
	}

	// 9. Advance idx += (nFull * P_lcm) * Step, update cnt = rem, bump trace counter.
	e.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+27*8)
	e.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+19*8)
	e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
	if ps.Step != 1 {
		e.a.MOVImm64(arm64.X13, uint64(ps.Step))
		e.a.MUL(arm64.X12, arm64.X12, arm64.X13)
	}
	idxR := e.loadG(idxLoc, arm64.X13)
	e.a.ADD(arm64.X13, idxR, arm64.X12)
	e.storeG(idxLoc, arm64.X13)

	if ps.Trace {
		e.emitAlgBumpStat(12)
	}
	e.a.LDR(arm64.X15, a64Ctx, jitCtxOptSpill+28*8)
	e.storeG(e.alloc.ValLoc[e.cntVal], arm64.X15)
	e.a.CBZ(arm64.X15, lChunkDone)
	e.a.B(lScalarLoop)

	e.a.Bind(lSkip)
	if ps.Trace {
		e.emitAlgBumpStat(13)
	}
}
