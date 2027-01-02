//go:build arm64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"fmt"
	"math"
	"sync"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/arm64"
	"github.com/yuchanns/moelua/internal/jit/execmem"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// Pinned ARM64 registers across the baseline JIT:
//
//	X19: *jitExecCtx
//	X20: regs (&stack[base], frame R[0])
//	X21: consts (&bp.consts[0])
//	X22: pagePtrs (&s.arena.pagePtrs[0])
//	X23: stack (&th.stack[0])
//	X24: poll countdown
//	X25: shared trampoline epilogue address
//	X26: ic (&bp.ic[0])
//	X27: clUpvals (&cl.upvals[0], 0 if none)
//	X0..X17, D0..D31: free scratch registers
//	X18 (platform), X28 (Go g), X29 (FP), X30 (LR), SP: untouched
const (
	a64Ctx      = arm64.X19
	a64Regs     = arm64.X20
	a64Consts   = arm64.X21
	a64PagePtrs = arm64.X22
	a64Stack    = arm64.X23
	a64Poll     = arm64.X24
	a64Epilogue = arm64.X25
	a64IC       = arm64.X26
	a64ClUpvals = arm64.X27
)

var (
	a64TrampOnce     sync.Once
	a64TrampRegion   *execmem.Region
	a64TrampEntry    uintptr
	a64TrampEpilogue uintptr
	a64TrampHelpers  jitTrampHelpers
	a64TrampOK       bool

	a64ExtraHelpersOnce   sync.Once
	a64ExtraHelpersRegion *execmem.Region
	a64ExtraHelpers       jitTrampHelpers
	a64ExtraHelpersOK     bool

	a64ClosureHelpersOnce   sync.Once
	a64ClosureHelpersRegion *execmem.Region
	a64ClosureHelpers       jitTrampHelpers
	a64ClosureHelpersOK     bool
)

func getJITHelpers() jitTrampHelpers {
	getJITTrampoline()
	return a64TrampHelpers
}

func getJITTrampoline() (entry, epilogue uintptr, ok bool) {
	a64TrampOnce.Do(func() {
		a := arm64.New(512)
		fl := arm64.ComputeFrameLayout(0, []arm64.Reg{
			a64Ctx, a64Regs, a64Consts, a64PagePtrs, a64Stack,
			a64Poll, a64Epilogue, a64IC, a64ClUpvals,
		})
		a.EmitPrologue(fl)
		a.MOV(a64Ctx, arm64.X0)
		a.LDR(a64Regs, a64Ctx, jitCtxRegs)
		a.LDR(a64Consts, a64Ctx, jitCtxConsts)
		a.LDR(a64PagePtrs, a64Ctx, jitCtxPagePtrs)
		a.LDR(a64Stack, a64Ctx, jitCtxStack)
		a.LDR(a64Poll, a64Ctx, jitCtxPoll)
		a.LDR(a64Epilogue, a64Ctx, jitCtxEpilogue)
		a.LDR(a64IC, a64Ctx, jitCtxIC)
		a.LDR(a64ClUpvals, a64Ctx, jitCtxClUpvals)
		a.LDR(arm64.X16, a64Ctx, jitCtxEntryPC)
		a.BR(arm64.X16)

		epOff := a.Len()
		epLbl := a.NewLabel()
		a.Bind(epLbl)
		// Materialize any pending shadow self-recursion frames before returning to Go.
		lEpSync := a.NewLabel()
		a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
		a.CBZ(arm64.X9, lEpSync)
		matFastRecLbl := a.NewLabel()
		a.BL(matFastRecLbl)
		a.Bind(lEpSync)
		// Sync pinned registers back into ctx before returning X0 (exitCode) to Go.
		a.STR(a64Regs, a64Ctx, jitCtxRegs)
		a.STR(a64Consts, a64Ctx, jitCtxConsts)
		a.STR(a64IC, a64Ctx, jitCtxIC)
		a.STR(a64ClUpvals, a64Ctx, jitCtxClUpvals)
		a.STR(a64Poll, a64Ctx, jitCtxPoll)
		a.EmitEpilogue(fl)

		trampReload := a.NewLabel()
		a.Bind(trampReload)
		a.MOVImm64(arm64.X0, jitExitReload)
		a.B(epLbl)

		tc := &a64Baseline{
			a:           a,
			isTramp:     true,
			trampReload: trampReload,
			retRestore:  a.NewLabel(),
		}

		retRestOff := a.Len()
		tc.emitReturnRestoreCallerBody()

		matFastRecOff := a.Len()
		_ = matFastRecOff
		a.Bind(matFastRecLbl)
		tc.emitMaterializeFastRecBody()

		code, err := a.Finish()
		if err != nil {
			return
		}
		reg, err := execmem.Publish(code)
		if err != nil {
			return
		}
		base := reg.Addr()
		a64TrampRegion = reg
		a64TrampEntry = base
		a64TrampEpilogue = base + uintptr(epOff)
		a64TrampHelpers = jitTrampHelpers{
			retRestore: base + uintptr(retRestOff),
			matFastRec: base + uintptr(matFastRecOff),
		}
		a64TrampOK = true
	})
	return a64TrampEntry, a64TrampEpilogue, a64TrampOK
}

// getJITExtraHelpers lazily compiles the 7 shared table/metatable/dict helpers on first
// compilation of a function that references any of them.
func getJITExtraHelpers() (jitTrampHelpers, bool) {
	a64ExtraHelpersOnce.Do(func() {
		a := arm64.New(18432)
		trampReload := a.NewLabel()
		a.Bind(trampReload)
		a.MOVImm64(arm64.X0, jitExitReload)
		a.BR(a64Epilogue)

		tc := &a64Baseline{
			a:           a,
			isTramp:     true,
			trampReload: trampReload,
			retRestore:  a.NewLabel(),
			tblSetOOB:   a.NewLabel(),
			metaIdxLbl:  a.NewLabel(),
			metaNewLbl:  a.NewLabel(),
		}

		extraTblSetOOBOff := a.Len()
		tc.emitTblSetOOBHelper()

		extraMetaIdxOff := a.Len()
		tc.emitMetaFieldHelper(false)

		extraMetaNewOff := a.Len()
		tc.emitMetaFieldHelper(true)

		extraNewTblSmallOff := a.Len()
		tc.emitNewTblSmallHelper(2)

		extraNewTblFourOff := a.Len()
		tc.emitNewTblSmallHelper(maxInlineRecord)

		extraNewTblBufOff := a.Len()
		tc.emitNewTblBufHelper()

		extraCallSetMetaOff := a.Len()
		tc.emitCallSetMetaHelper()

		extraGetFieldDictOff := a.Len()
		tc.emitGetFieldDictHelper()

		code, err := a.Finish()
		if err != nil {
			return
		}
		reg, err := execmem.Publish(code)
		if err != nil {
			return
		}
		base := reg.Addr()
		a64ExtraHelpersRegion = reg
		a64ExtraHelpers = jitTrampHelpers{
			tblSetOOB:    base + uintptr(extraTblSetOOBOff),
			metaIdx:      base + uintptr(extraMetaIdxOff),
			metaNew:      base + uintptr(extraMetaNewOff),
			newTblSmall:  base + uintptr(extraNewTblSmallOff),
			newTblFour:   base + uintptr(extraNewTblFourOff),
			newTblBuf:    base + uintptr(extraNewTblBufOff),
			callSetMeta:  base + uintptr(extraCallSetMetaOff),
			getFieldDict: base + uintptr(extraGetFieldDictOff),
		}
		a64ExtraHelpersOK = true
	})
	return a64ExtraHelpers, a64ExtraHelpersOK
}

// getJITClosureHelpers lazily compiles only the compact open-upvalue and closure slab
// allocation helpers (~1 KiB) so pure closure/call scripts avoid compiling the 18 KiB
// table/metatable/dict helper bundle.
func getJITClosureHelpers() (jitTrampHelpers, bool) {
	a64ClosureHelpersOnce.Do(func() {
		a := arm64.New(1024)
		tc := &a64Baseline{
			a:       a,
			isTramp: true,
		}
		findUpvalOff := a.Len()
		tc.emitFindOpenUpvalHelper()

		allocClosureOff := a.Len()
		tc.emitAllocClosureHelper()

		code, err := a.Finish()
		if err != nil {
			return
		}
		reg, err := execmem.Publish(code)
		if err != nil {
			return
		}
		base := reg.Addr()
		a64ClosureHelpersRegion = reg
		a64ClosureHelpers = jitTrampHelpers{
			findUpval:    base + uintptr(findUpvalOff),
			allocClosure: base + uintptr(allocClosureOff),
		}
		a64ClosureHelpersOK = true
	})
	return a64ClosureHelpers, a64ClosureHelpersOK
}

type a64Stub struct {
	label arm64.Label
	pc    int
	code  uint64
}

type a64TblSetSite struct {
	oobLbl      arm64.Label
	inBoundsLbl arm64.Label
	doneLbl     arm64.Label
	coldLbl     arm64.Label
}

type a64Baseline struct {
	assertCalls      map[int]bool
	baseCallSelf     map[int]*ir.SelfCall
	hofCalls          map[int]*ir.HOFCall
	fusedSelfLeaf     map[int]*fusedSelfLeafPlan
	callHints         staticCallHints
	usesExtraHelpers  bool
	usesClosureHelper bool
	hasSelfCall       bool
	isTramp      bool
	trampReload arm64.Label
	a           *arm64.Assembler
	bp          *boundProto
	code        []bytecode.Instruction
	pcLabels    []arm64.Label
	pcOffsets   []int
	coldMap     map[int]arm64.Label
	pollMap     map[int]arm64.Label
	stubs       []a64Stub
	retRestore    arm64.Label
	needRetRest   bool
	tblSetOOB      arm64.Label
	needTblSetOOB  bool
	tblSetOOBSites []a64TblSetSite
	deferred       []func()
	metaIdxLbl     arm64.Label
	needMetaIdx    bool
	metaNewLbl     arm64.Label
	needMetaNew    bool
	exitDone       arm64.Label
	needDone    bool
	exitReload  arm64.Label
	needReload  bool
	optLoops    []*a64OptLoopRef
	optByEntry  map[int]*a64OptLoopRef
	optByEnd    map[int]*a64OptLoopRef
	jumpTargets    []bool
	inReuseValid   bool
	inReuseNoProto bool
	inReuseLbl     arm64.Label
	hasOutReuse    bool
	outReuseLbl    arm64.Label
	inSelfCall     bool
	inSelfCallLbl  arm64.Label
	hasOutSelfCall bool
	outSelfCallLbl arm64.Label
	algFlags       ir.AlgFlags
	algSink        *ir.AlgReport
}

func compileBaselineNative(bp *boundProto, fb *ir.Feedback) (*jitFunc, error) {
	return compileBaselineNativeWithBudget(bp, fb, nil)
}

func compileBaselineNativeWithBudget(bp *boundProto, fb *ir.Feedback, canPublish func(regionBytes int64) bool) (*jitFunc, error) {
	code := bp.proto.Code
	n := len(code)
	if n == 0 {
		return nil, fmt.Errorf("jit/arm64: empty proto")
	}
	a := arm64.Acquire(max(1024, n*64))
	defer arm64.Release(a)
	c := &a64Baseline{
		a:           a,
		bp:          bp,
		code:        code,
		jumpTargets: buildJumpTargets(code),
		callHints:   scanStaticCallHints(bp.proto, fb),
		pcLabels:  make([]arm64.Label, n+1),
		pcOffsets: make([]int, n),
		coldMap:   make(map[int]arm64.Label, 16),
		pollMap:   make(map[int]arm64.Label, 8),
	}
	c.algFlags = ir.AlgDefault
	if fb != nil {
		c.assertCalls = fb.AssertCalls
		c.baseCallSelf = fb.BaseCallSelf
		c.hofCalls = fb.HOFCalls
		c.algFlags = fb.AlgFlags
		c.algSink = fb.AlgSink
	}
	for i := range n + 1 {
		c.pcLabels[i] = c.a.NewLabel()
	}

	var optRegs map[int]*ir.LoopRegion
	if fb != nil && fb.HasPreOpt {
		optRegs = fb.PreOptRegs
	} else {
		optRegs = ir.OptimizeProto(bp.proto, fb, a64OptNumGPR, a64OptNumFP, a64OptMaxSpills)
	}
	if len(optRegs) > 0 {
		c.optByEntry = make(map[int]*a64OptLoopRef, len(optRegs))
		c.optByEnd = make(map[int]*a64OptLoopRef, len(optRegs))
		for ipc := 0; ipc < n; ipc++ {
			if r, ok := optRegs[ipc]; ok {
				ref := &a64OptLoopRef{
					reg:       r,
					entryLbl:  c.a.NewLabel(),
					resumeLbl: c.a.NewLabel(),
					baseLbl:   c.a.NewLabel(),
				}
				c.optLoops = append(c.optLoops, ref)
				c.optByEntry[r.EntryPC] = ref
				if r.Kind == ir.LoopForInt {
					c.optByEnd[r.EndPC] = ref
				}
			}
		}
	}
	entryBinRec := analyzePureBinRec(bp)
	var entryBinRec2 *pureBinRec2Plan
	var entryTreeRec *treeBinRecPlan
	var entryTailAff *tailAffine
	if entryBinRec == nil {
		entryBinRec2 = analyzePureBinRec2(bp)
		if entryBinRec2 == nil {
			entryTreeRec = analyzeTreeBinRec(bp)
			if entryTreeRec == nil {
				entryTailAff = analyzeTailAffine(bp.proto, c.algFlags)
			}
		}
	}
	if entryBinRec == nil && entryBinRec2 == nil && entryTreeRec == nil && entryTailAff == nil {
		c.hasSelfCall = canUseFastSelfRec(bp, c.baseCallSelf)
	}
	if len(c.baseCallSelf) > 0 {
		c.fusedSelfLeaf = buildFusedSelfLeafPlans(code, c.baseCallSelf, c.jumpTargets, func(pc int) bool {
			return c.optByEntry[pc] != nil
		})
	}
	for ipc := 0; ipc < n; ipc++ {
		c.pcOffsets[ipc] = c.a.Len()
		c.a.Bind(c.pcLabels[ipc])
		if ipc == 0 {
			if c.hasSelfCall {
				lRootEntry := c.a.NewLabel()
				c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
				c.a.CBZ(arm64.X9, lRootEntry)
				c.a.SUBImm(arm64.X9, arm64.X9, 1)
				c.a.LDR(arm64.X10, a64Ctx, jitCtxFastRecPtr)
				c.a.ADDShift(arm64.X10, arm64.X10, arm64.X9, arm64.ShiftLSL, 4)
				c.a.STR(arm64.X30, arm64.X10, 8)
				c.a.Bind(lRootEntry)
			}
			if entryBinRec != nil {
				c.emitPureBinRecEntry(entryBinRec)
			} else if entryBinRec2 != nil {
				c.emitPureBinRec2Entry(entryBinRec2)
			} else if entryTreeRec != nil {
				c.emitTreeBinRecEntry(entryTreeRec)
			} else if entryTailAff != nil {
				c.emitTailAffine(entryTailAff)
			}
		}
		if ref, ok := c.optByEntry[ipc]; ok {
			c.emitSyncFastRec()
			c.a.B(ref.entryLbl)
			c.a.Bind(ref.baseLbl)
		}
		if fp := c.fusedSelfLeaf[ipc]; fp != nil {
			c.emitFusedSelfLeaf(fp)
			c.inReuseValid = false
			c.inReuseNoProto = false
			c.hasOutReuse = false
			c.inSelfCall = false
			c.hasOutSelfCall = false
			continue
		}
		c.hasOutReuse = false
		outNoProto := false
		if c.canReuseTblNext(ipc) {
			c.hasOutReuse = true
			c.outReuseLbl = c.a.NewLabel()
			outNoProto = code[ipc].Op() == bytecode.OP_SETFIELD && code[ipc+1].Op() == bytecode.OP_SETFIELD
		}
		c.hasOutSelfCall = false
		if c.canFuseSelfCallNext(ipc) {
			c.hasOutSelfCall = true
			c.outSelfCallLbl = c.a.NewLabel()
		}
		c.emitOp(ipc, code[ipc])
		c.inReuseValid = c.hasOutReuse
		c.inReuseNoProto = outNoProto
		c.inReuseLbl = c.outReuseLbl
		c.hasOutReuse = false
		c.inSelfCall = c.hasOutSelfCall
		c.inSelfCallLbl = c.outSelfCallLbl
		c.hasOutSelfCall = false
	}
	c.a.Bind(c.pcLabels[n])

	c.emitAllOptLoops()
	if c.needRetRest {
		c.emitReturnRestoreCaller()
	}
	for i := 0; i < len(c.deferred); i++ {
		c.deferred[i]()
	}
	if c.needMetaIdx {
		c.a.Bind(c.metaIdxLbl)
		c.loadExtraHelper(arm64.X16, jitCtxHelperMetaIdx)
		c.a.BR(arm64.X16)
	}
	if c.needMetaNew {
		c.a.Bind(c.metaNewLbl)
		c.loadExtraHelper(arm64.X16, jitCtxHelperMetaNew)
		c.a.BR(arm64.X16)
	}
	for _, st := range c.tblSetOOBSites {
		c.a.Bind(st.oobLbl)
		c.loadExtraHelper(arm64.X16, jitCtxHelperTblSetOOB)
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X4, st.doneLbl)
		c.a.CMPImm(arm64.X4, 1)
		c.a.BCond(arm64.EQ, st.inBoundsLbl)
		c.a.B(st.coldLbl)
	}
	if c.needDone {
		c.a.Bind(c.exitDone)
		c.a.MOVImm64(arm64.X0, jitExitDone)
		c.a.BR(a64Epilogue)
	}
	if c.needReload {
		c.a.Bind(c.exitReload)
		c.a.MOVImm64(arm64.X0, jitExitReload)
		c.a.BR(a64Epilogue)
	}
	for _, st := range c.stubs {
		c.a.Bind(st.label)
		c.a.MOVImm64(arm64.X1, uint64(st.pc))
		c.a.STR(arm64.X1, a64Ctx, jitCtxPC)
		c.a.MOVImm64(arm64.X0, st.code)
		c.a.BR(a64Epilogue)
	}

	bytes, err := c.a.FinishBytes()
	if err != nil {
		return nil, err
	}
	if canPublish != nil && !canPublish(int64(execmem.RoundUpPage(len(bytes)))) {
		return nil, fmt.Errorf("jit/arm64: tier-2 memory budget exceeded")
	}
	reg, err := execmem.Publish(bytes)
	if err != nil {
		return nil, err
	}
	base := reg.Addr()
	entries := make([]uintptr, n)
	for i, off := range c.pcOffsets {
		entries[i] = base + uintptr(off)
	}
	jc := newJITCode(reg, entries)
	jc.usesExtraHelpers = c.usesExtraHelpers
	jc.usesClosureHelper = c.usesClosureHelper
	return &jitFunc{
		proto:     bp.proto,
		code:      jc,
		pcEntries: entries,
	}, nil
}

func (c *a64Baseline) cold(ipc int) arm64.Label {
	if l, ok := c.coldMap[ipc]; ok {
		return l
	}
	l := c.a.NewLabel()
	c.coldMap[ipc] = l
	c.stubs = append(c.stubs, a64Stub{label: l, pc: ipc, code: jitExitCold})
	return l
}

func (c *a64Baseline) loadExtraHelper(dst arm64.Reg, off int32) {
	c.usesExtraHelpers = true
	c.a.LDR(dst, a64Ctx, off)
}

func (c *a64Baseline) loadClosureHelper(dst arm64.Reg, off int32) {
	c.usesClosureHelper = true
	c.a.LDR(dst, a64Ctx, off)
}

func (c *a64Baseline) poll(targetPC int) arm64.Label {
	if l, ok := c.pollMap[targetPC]; ok {
		return l
	}
	l := c.a.NewLabel()
	c.pollMap[targetPC] = l
	c.stubs = append(c.stubs, a64Stub{label: l, pc: targetPC, code: jitExitPoll})
	return l
}

func (c *a64Baseline) doneLabel() arm64.Label {
	if !c.needDone {
		c.needDone = true
		c.exitDone = c.a.NewLabel()
	}
	return c.exitDone
}

func (c *a64Baseline) reloadLabel() arm64.Label {
	if c.isTramp {
		return c.trampReload
	}
	if !c.needReload {
		c.needReload = true
		c.exitReload = c.a.NewLabel()
	}
	return c.exitReload
}

func (c *a64Baseline) retRestoreLabel() arm64.Label {
	if !c.needRetRest {
		c.needRetRest = true
		c.retRestore = c.a.NewLabel()
	}
	return c.retRestore
}

func (c *a64Baseline) tblSetOOBLabel() arm64.Label {
	if !c.needTblSetOOB {
		c.needTblSetOOB = true
		c.tblSetOOB = c.a.NewLabel()
	}
	return c.tblSetOOB
}

// --- Register & Arena Helpers ---

func (c *a64Baseline) storePair(rt1, rt2, rn arm64.Reg, off int32) {
	if off >= -512 && off <= 504 && off&7 == 0 {
		c.a.STP(rt1, rt2, rn, off)
		return
	}
	c.a.STR(rt1, rn, off)
	c.a.STR(rt2, rn, off+8)
}

func (c *a64Baseline) loadReg(slot int, bitsReg, tagReg arm64.Reg) {
	off := int32(slot * 16)
	if off <= 504 {
		c.a.LDP(bitsReg, tagReg, a64Regs, off)
		return
	}
	c.a.LDR(bitsReg, a64Regs, off)
	c.a.LDR(tagReg, a64Regs, off+8)
}

func (c *a64Baseline) storeReg(slot int, bitsReg, tagReg arm64.Reg) {
	off := int32(slot * 16)
	if off <= 504 {
		c.a.STP(bitsReg, tagReg, a64Regs, off)
		return
	}
	c.a.STR(bitsReg, a64Regs, off)
	c.a.STR(tagReg, a64Regs, off+8)
}

func (c *a64Baseline) loadConst(idx int, bitsReg, tagReg arm64.Reg) {
	off := int32(idx * 16)
	if off <= 504 {
		c.a.LDP(bitsReg, tagReg, a64Consts, off)
		return
	}
	if off+8 < (1<<12)*8 {
		c.a.LDR(bitsReg, a64Consts, off)
		c.a.LDR(tagReg, a64Consts, off+8)
		return
	}
	c.a.MOVImm32(bitsReg, uint32(off))
	c.a.ADD(bitsReg, a64Consts, bitsReg)
	c.a.LDP(bitsReg, tagReg, bitsReg, 0)
}

func (c *a64Baseline) loadRegOrConst(isK bool, idx int, bitsReg, tagReg arm64.Reg) {
	if isK {
		c.loadConst(idx, bitsReg, tagReg)
	} else {
		c.loadReg(idx, bitsReg, tagReg)
	}
}

// emitResolveSmall resolves a non-null, non-large Arena ObjRef in ref into dst using tmp.
// ref and dst may alias; tmp must be distinct from ref and dst.
func (c *a64Baseline) emitResolveSmall(ref, dst, tmp arm64.Reg) {
	c.a.LSRImm(tmp, ref, jitArenaWordBits)
	c.a.LDRReg(tmp, a64PagePtrs, tmp, true) // page base
	c.a.ANDImm(dst, ref, jitArenaWordMask)
	c.a.ADDShift(dst, tmp, dst, arm64.ShiftLSL, jitArenaAlignShift)
}

// emitResolveFast resolves either a small-slab or large-span Arena ObjRef in ref into dst.
func (c *a64Baseline) emitResolveFast(ref, dst, tmp arm64.Reg) {
	lLarge := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.TBNZ(ref, jitArenaLargeBit, lLarge)
	c.emitResolveSmall(ref, dst, tmp)
	c.a.B(lDone)
	c.a.Bind(lLarge)
	c.a.ANDImm(tmp, ref, 0x7FFFFFFF)
	c.a.ADDShift(tmp, tmp, tmp, arm64.ShiftLSL, 1) // idx * 3 (24B span descriptor = 3*8B)
	c.a.LDR(dst, a64Ctx, jitCtxLargeSpans)
	c.a.LDRReg(dst, dst, tmp, true)
	c.a.Bind(lDone)
}

// branchBitSet branches to target if bit is set in reg, using TSTImm + B.NE (±1 MiB range)
// rather than TBNZ (±32 KiB) so large functions can reach out-of-line cold stubs.
func (c *a64Baseline) branchBitSet(reg arm64.Reg, bit uint8, target arm64.Label) {
	c.a.TSTImm(reg, uint64(1)<<bit)
	c.a.BCond(arm64.NE, target)
}

func (c *a64Baseline) emitJumpToPC(target int, isBack bool) {
	if isBack {
		c.a.SUBSImm(a64Poll, a64Poll, 1)
		c.a.BCond(arm64.LE, c.poll(target))
	}
	c.a.B(c.pcLabels[target])
}

// emitBranchIfCondTrue emits a fused comparison jump using the OP_JMP at ipc+1.
// If cond is true, branches to jumpTarget (when w.K()==true) or skipTarget (when w.K()==false);
// if cond is false, branches to the opposite target.
func (c *a64Baseline) emitFusedCond(ipc int, w bytecode.Instruction, trueCond arm64.Cond) {
	if ipc+1 >= len(c.code) || c.code[ipc+1].Op() != bytecode.OP_JMP {
		c.a.B(c.cold(ipc))
		return
	}
	sj := c.code[ipc+1].SJ()
	jumpTarget := ipc + 2 + sj
	skipTarget := ipc + 2
	if jumpTarget < 0 || jumpTarget > len(c.code) {
		c.a.B(c.cold(ipc))
		return
	}
	takeCond := trueCond
	if !w.K() {
		takeCond = trueCond.Invert()
	}
	if sj < 0 {
		lSkip := c.pcLabels[skipTarget]
		c.a.BCond(takeCond.Invert(), lSkip)
		c.a.SUBSImm(a64Poll, a64Poll, 1)
		c.a.BCond(arm64.LE, c.poll(jumpTarget))
		c.a.B(c.pcLabels[jumpTarget])
		return
	}
	c.a.BCond(takeCond, c.pcLabels[jumpTarget])
	c.a.B(c.pcLabels[skipTarget])
}

func (c *a64Baseline) emitOp(ipc int, w bytecode.Instruction) {
	a := w.A()
	switch w.Op() {
	case bytecode.OP_MOVE:
		c.loadReg(w.B(), arm64.X0, arm64.X1)
		c.storeReg(a, arm64.X0, arm64.X1)

	case bytecode.OP_LOADI:
		c.a.MOVImm64(arm64.X0, uint64(int64(w.SBx())))
		c.storeReg(a, arm64.X0, arm64.XZR) // tagInt == 0

	case bytecode.OP_LOADF:
		c.a.MOVImm64(arm64.X0, math.Float64bits(float64(w.SBx())))
		c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
		c.storeReg(a, arm64.X0, arm64.X1)

	case bytecode.OP_LOADK:
		bx := w.Bx()
		kc := c.bp.proto.Consts[bx]
		switch kc.Kind {
		case bytecode.ConstInt:
			c.a.MOVImm64(arm64.X0, uint64(kc.Int))
			c.storeReg(a, arm64.X0, arm64.XZR)
		case bytecode.ConstFloat:
			c.a.MOVImm64(arm64.X0, math.Float64bits(kc.Float))
			c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
			c.storeReg(a, arm64.X0, arm64.X1)
		case bytecode.ConstNil:
			c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
			c.storeReg(a, arm64.XZR, arm64.X1)
		case bytecode.ConstFalse:
			c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X1)
		case bytecode.ConstTrue:
			c.a.MOVZ(arm64.X1, uint16(tagTrue), 0)
			c.storeReg(a, arm64.XZR, arm64.X1)
		default:
			c.loadConst(bx, arm64.X0, arm64.X1)
			c.storeReg(a, arm64.X0, arm64.X1)
		}

	case bytecode.OP_LOADFALSE:
		c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
		c.storeReg(a, arm64.XZR, arm64.X1)

	case bytecode.OP_LFALSESKIP:
		c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
		c.storeReg(a, arm64.XZR, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])

	case bytecode.OP_LOADTRUE:
		c.a.MOVZ(arm64.X1, uint16(tagTrue), 0)
		c.storeReg(a, arm64.XZR, arm64.X1)

	case bytecode.OP_LOADNIL:
		b := w.B()
		c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
		for i := 0; i <= b; i++ {
			c.storeReg(a+i, arm64.XZR, arm64.X1)
		}

	case bytecode.OP_GETUPVAL:
		c.emitGetUpval(ipc, a, w.B())

	case bytecode.OP_SETUPVAL:
		c.emitSetUpval(ipc, a, w.B())

	case bytecode.OP_GETTABUP:
		c.emitGetTabUp(ipc, w)

	case bytecode.OP_SETTABUP:
		c.emitSetTabUp(ipc, w)

	case bytecode.OP_GETFIELD:
		c.emitGetField(ipc, w, false)

	case bytecode.OP_SELF:
		if hof := c.hofCalls[ipc]; hof != nil {
			c.emitHOFCall(ipc, w, hof)
		}
		c.emitGetField(ipc, w, true)

	case bytecode.OP_SETFIELD:
		c.emitSetField(ipc, w)

	case bytecode.OP_GETI:
		c.emitGetI(ipc, w)

	case bytecode.OP_GETTABLE:
		c.emitGetTable(ipc, w)

	case bytecode.OP_SETI:
		c.emitSetI(ipc, w)

	case bytecode.OP_SETTABLE:
		c.emitSetTable(ipc, w)

	case bytecode.OP_SETLIST:
		c.emitSetList(ipc, w)

	case bytecode.OP_NEWTABLE:
		c.emitNewTable(ipc, w)

	case bytecode.OP_CLOSURE:
		c.emitClosure(ipc, w)

	case bytecode.OP_ADDI:
		c.emitAddI(ipc, w)

	case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK:
		c.emitArithK(ipc, w)

	case bytecode.OP_POWK:
		c.emitPowK(ipc, w)

	case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV, bytecode.OP_MOD:
		c.emitArith(ipc, w)

	case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
		c.emitBitwiseK(ipc, w)

	case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR:
		c.emitBitwise(ipc, w)

	case bytecode.OP_SHLI, bytecode.OP_SHRI:
		c.emitShiftImm(ipc, w)

	case bytecode.OP_SHL, bytecode.OP_SHR:
		c.emitShiftReg(ipc, w)

	case bytecode.OP_UNM:
		c.emitUnm(ipc, w)

	case bytecode.OP_BNOT:
		c.emitBitOperand(ipc, w.B(), arm64.X0)
		c.a.MVN(arm64.X0, arm64.X0)
		c.storeReg(a, arm64.X0, arm64.XZR)

	case bytecode.OP_NOT:
		c.loadReg(w.B(), arm64.X0, arm64.X1)
		c.a.SUBImm(arm64.X1, arm64.X1, uint32(tagNil))
		c.a.CMPImm(arm64.X1, 1) // falsy iff (tag - tagNil) <= 1 unsigned
		c.a.MOVZ(arm64.X2, uint16(tagTrue), 0)
		c.a.MOVZ(arm64.X3, uint16(tagFalse), 0)
		c.a.CSEL(arm64.X1, arm64.X2, arm64.X3, arm64.LS)
		c.storeReg(a, arm64.XZR, arm64.X1)

	case bytecode.OP_LEN:
		c.emitLen(ipc, w)

	case bytecode.OP_JMP:
		sj := w.SJ()
		target := ipc + 1 + sj
		if target < 0 || target > len(c.code) {
			c.a.B(c.cold(ipc))
			return
		}
		c.emitJumpToPC(target, sj < 0)

	case bytecode.OP_EQ:
		c.emitEQ(ipc, w)
	case bytecode.OP_LT:
		c.emitOrd(ipc, w, arm64.LT, arm64.MI)
	case bytecode.OP_LE:
		c.emitOrd(ipc, w, arm64.LE, arm64.LS)
	case bytecode.OP_EQK:
		c.emitEQK(ipc, w)
	case bytecode.OP_EQI:
		c.emitEQI(ipc, w)
	case bytecode.OP_LTI:
		c.emitOrdI(ipc, w, arm64.LT, arm64.MI)
	case bytecode.OP_LEI:
		c.emitOrdI(ipc, w, arm64.LE, arm64.LS)
	case bytecode.OP_GTI:
		c.emitOrdI(ipc, w, arm64.GT, arm64.GT)
	case bytecode.OP_GEI:
		c.emitOrdI(ipc, w, arm64.GE, arm64.GE)
	case bytecode.OP_TEST:
		c.emitTest(ipc, w)
	case bytecode.OP_TESTSET:
		c.emitTestSet(ipc, w)

	case bytecode.OP_FORPREP:
		c.emitForPrep(ipc, w)
	case bytecode.OP_FORLOOP:
		c.emitForLoop(ipc, w)
	case bytecode.OP_TFORLOOP:
		target := ipc + 1 - w.Bx()
		if target < 0 || target >= len(c.code) {
			c.a.B(c.cold(ipc))
			return
		}
		c.loadReg(a+3, arm64.X0, arm64.X1)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.EQ, c.pcLabels[ipc+1])
		c.emitJumpToPC(target, true)

	case bytecode.OP_CALL:
		c.emitCall(ipc, w)
	case bytecode.OP_CLOSE:
		c.emitCloseUpvals(ipc, a)
	case bytecode.OP_TAILCALL:
		c.emitTailCall(ipc, w)
	case bytecode.OP_RETURN0:
		c.emitReturn0()
	case bytecode.OP_RETURN1:
		c.emitReturn1(a)
	case bytecode.OP_RETURN:
		c.emitReturn(ipc, w)

	case bytecode.OP_VARARGPREP:
		c.emitVarargPrep(ipc, w)
	case bytecode.OP_VARARG:
		c.emitVararg(ipc, w)

	default:
		c.a.B(c.cold(ipc))
	}
}

// --- Upvalues ---

// Close the white prefix of the descending open-upvalue list. As in
// closeUpvalObj, only nonwhite cells need recoloring and a barrier.
// Repair both links before inspecting another cell: a cold exit can
// safely finish the suffix. Leave all __close handling to the VM.
func (c *a64Baseline) emitCloseUpvals(ipc, offset int) {
	c.emitSyncFastRec()
	done, loop := c.a.NewLabel(), c.a.NewLabel()
	c.a.LDR(arm64.X0, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxBase)
	if c.code[ipc].Op() == bytecode.OP_CLOSE {
		c.a.ADDImm(arm64.X2, arm64.X1, uint32(c.bp.proto.MaxStackSize))
		c.a.STR(arm64.X2, arm64.X0, jitThTop)
	}
	if offset != 0 {
		c.a.ADDImm(arm64.X1, arm64.X1, uint32(offset))
	}
	c.a.LDRSW(arm64.X2, arm64.X0, jitThTBCList)
	c.a.CMP(arm64.X2, arm64.X1)
	c.a.BCond(arm64.GE, c.cold(ipc))
	c.a.LDRW(arm64.X3, arm64.X0, jitThOpenUpval)
	c.a.CBZ(arm64.X3, done)
	c.emitResolveSmall(arm64.X3, arm64.X3, arm64.X2)

	c.a.Bind(loop)
	c.a.LDRW(arm64.X4, arm64.X3, jitUvStackIdx)
	c.a.CMP(arm64.X4, arm64.X1)
	c.a.BCond(arm64.LO, done)
	c.a.LDR(arm64.X2, arm64.X0, jitThStackLen)
	c.a.CMP(arm64.X4, arm64.X2)
	c.a.BCond(arm64.HS, c.cold(ipc))
	c.a.LDRB(arm64.X2, arm64.X3, jitUvMark)
	c.a.TSTImm(arm64.X2, uint64(jitMarkWhiteBits))
	c.a.BCond(arm64.EQ, c.cold(ipc))

	c.a.LDRW(arm64.X5, arm64.X3, jitUvClosed+jitValBits)
	c.a.ADDShift(arm64.X4, a64Stack, arm64.X4, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X6, arm64.X7, arm64.X4, 0)
	c.a.STP(arm64.X6, arm64.X7, arm64.X3, jitUvClosed)
	c.a.STRW(arm64.XZR, arm64.X3, jitUvOwnerRef)
	c.a.STRW(arm64.X5, arm64.X0, jitThOpenUpval)
	c.a.CBZ(arm64.X5, done)
	c.emitResolveSmall(arm64.X5, arm64.X3, arm64.X2)
	c.a.STR(arm64.XZR, arm64.X3, jitUvClosed+jitValTag)
	c.a.B(loop)
	c.a.Bind(done)
}

// emitLoadUpval resolves closure upvalue b into (bitsReg, tagReg); exits cold on cross-thread open upval.
func (c *a64Baseline) emitLoadUpval(ipc, b int, bitsReg, tagReg, tmp1, tmp2 arm64.Reg) {
	c.a.CBZ(a64ClUpvals, c.cold(ipc))
	c.a.LDRW(tmp1, a64ClUpvals, int32(b*4))
	c.emitResolveSmall(tmp1, tmp1, tmp2) // tmp1 = *Upvalue
	c.a.LDRW(tmp2, tmp1, jitUvOwnerRef)
	lOpen := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CBNZ(tmp2, lOpen)
	c.a.LDP(bitsReg, tagReg, tmp1, jitUvClosed)
	c.a.B(lDone)
	c.a.Bind(lOpen)
	c.a.LDRW(bitsReg, a64Ctx, jitCtxThSelf)
	c.a.CMPW(tmp2, bitsReg)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRSW(tmp2, tmp1, jitUvStackIdx)
	c.a.ADDShift(tmp2, a64Stack, tmp2, arm64.ShiftLSL, 4)
	c.a.LDP(bitsReg, tagReg, tmp2, 0)
	c.a.Bind(lDone)
}

func (c *a64Baseline) emitGetUpval(ipc, a, b int) {
	c.emitLoadUpval(ipc, b, arm64.X0, arm64.X1, arm64.X2, arm64.X3)
	c.storeReg(a, arm64.X0, arm64.X1)
}

func (c *a64Baseline) emitSetUpval(ipc, a, b int) {
	c.a.CBZ(a64ClUpvals, c.cold(ipc))
	c.a.LDRW(arm64.X2, a64ClUpvals, int32(b*4))
	c.emitResolveSmall(arm64.X2, arm64.X2, arm64.X3) // X2 = *Upvalue
	c.loadReg(a, arm64.X0, arm64.X1)
	c.a.LDRW(arm64.X3, arm64.X2, jitUvOwnerRef)
	lOpen := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CBNZ(arm64.X3, lOpen)
	// Closed upvalue: check GC barrier if val is GC object and upval is black.
	lStoreClosed := c.a.NewLabel()
	c.a.SUBImm(arm64.X4, arm64.X1, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X4, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lStoreClosed)
	c.a.LDRB(arm64.X4, arm64.X2, jitUvMark)
	c.branchBitSet(arm64.X4, jitMarkBlackBit, c.cold(ipc))
	c.a.Bind(lStoreClosed)
	c.a.STP(arm64.X0, arm64.X1, arm64.X2, jitUvClosed)
	c.a.B(lDone)
	c.a.Bind(lOpen)
	c.a.LDRW(arm64.X4, a64Ctx, jitCtxThSelf)
	c.a.CMPW(arm64.X3, arm64.X4)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRSW(arm64.X3, arm64.X2, jitUvStackIdx)
	c.a.ADDShift(arm64.X3, a64Stack, arm64.X3, arm64.ShiftLSL, 4)
	c.a.STP(arm64.X0, arm64.X1, arm64.X3, 0)
	c.a.Bind(lDone)
}

// --- Arithmetic & Bitwise ---

func (c *a64Baseline) emitAddI(ipc int, w bytecode.Instruction) {
	a := w.A()
	sc := int64(w.SC())
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	lFloat := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lFloat)
	if sc >= 0 {
		c.a.ADDImm(arm64.X0, arm64.X0, uint32(sc))
	} else {
		c.a.SUBImm(arm64.X0, arm64.X0, uint32(-sc))
	}
	c.storeReg(a, arm64.X0, arm64.XZR)
	c.a.B(c.pcLabels[ipc+2])

	c.a.Bind(lFloat)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.MOVImm64(arm64.X2, math.Float64bits(float64(sc)))
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.a.FADD(arm64.D0, arm64.D0, arm64.D1)
	c.a.FMOVToG(arm64.X0, arm64.D0)
	c.storeReg(a, arm64.X0, arm64.X1)
	c.a.B(c.pcLabels[ipc+2])
}

// emitIntFloorDivTo writes Lua 5.5 floor(lhs / rhs) into dst (distinct from lhs, rhs, tmp).
func (c *a64Baseline) emitIntFloorDivTo(ipc int, dst, lhs, rhs, tmp arm64.Reg) {
	c.a.CBZ(rhs, c.cold(ipc))
	lNotNeg1 := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMNImm(rhs, 1)
	c.a.BCond(arm64.NE, lNotNeg1)
	c.a.NEG(dst, lhs)
	c.a.B(lDone)
	c.a.Bind(lNotNeg1)
	c.a.SDIV(dst, lhs, rhs)      // dst = q
	c.a.MSUB(tmp, dst, rhs, lhs) // tmp = r
	c.a.CBZ(tmp, lDone)
	c.a.EOR(tmp, lhs, rhs)
	c.a.TBZ(tmp, 63, lDone) // same sign -> done
	c.a.SUBImm(dst, dst, 1)
	c.a.Bind(lDone)
}

// emitIntFloorModTo writes Lua 5.5 floor(lhs % rhs) into dst (distinct from lhs, rhs, tmp).
func (c *a64Baseline) emitIntFloorModTo(ipc int, dst, lhs, rhs, tmp arm64.Reg) {
	c.a.CBZ(rhs, c.cold(ipc))
	lNotNeg1 := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMNImm(rhs, 1)
	c.a.BCond(arm64.NE, lNotNeg1)
	c.a.MOVZ(dst, 0, 0)
	c.a.B(lDone)
	c.a.Bind(lNotNeg1)
	c.a.SDIV(tmp, lhs, rhs)
	c.a.MSUB(dst, tmp, rhs, lhs) // dst = r
	c.a.CBZ(dst, lDone)
	c.a.EOR(tmp, dst, rhs)
	c.a.TBZ(tmp, 63, lDone)
	c.a.ADD(dst, dst, rhs)
	c.a.Bind(lDone)
}

func (c *a64Baseline) emitPowK(ipc int, w bytecode.Instruction) {
	a, b, ci := int(w.A()), int(w.B()), int(w.C())
	if ci >= len(c.bp.proto.Consts) {
		c.a.B(c.cold(ipc))
		return
	}
	kc := c.bp.proto.Consts[ci]
	var kf float64
	switch kc.Kind {
	case bytecode.ConstInt:
		kf = float64(kc.Int)
	case bytecode.ConstFloat:
		kf = kc.Float
	default:
		c.a.B(c.cold(ipc))
		return
	}
	if kf != 0.0 && kf != 1.0 && kf != 2.0 && kf != 3.0 && kf != -1.0 && kf != 0.5 {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(b, arm64.X0, arm64.X1)
	if kf == 3.0 {
		c.a.CBNZ(arm64.X1, c.cold(ipc))
		c.a.MOVImm64(arm64.X2, 1<<17)
		c.a.ADD(arm64.X3, arm64.X0, arm64.X2)
		c.a.MOVImm64(arm64.X2, 2<<17)
		c.a.CMP(arm64.X3, arm64.X2)
		c.a.BCond(arm64.HI, c.cold(ipc))
		c.a.MUL(arm64.X3, arm64.X0, arm64.X0)
		c.a.MUL(arm64.X3, arm64.X3, arm64.X0)
		c.a.SCVTF(arm64.D0, arm64.X3)
		c.a.FMOVToG(arm64.X0, arm64.D0)
		c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		return
	}
	lInt := c.a.NewLabel()
	lReady := c.a.NewLabel()
	c.a.CBZ(arm64.X1, lInt)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	if kf == 1.0 {
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		c.a.Bind(lInt)
		c.a.SCVTF(arm64.D0, arm64.X0)
		c.a.FMOVToG(arm64.X0, arm64.D0)
		c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		return
	}
	if kf == 0.0 {
		c.a.MOVImm64(arm64.X0, 0x3ff0000000000000)
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		c.a.Bind(lInt)
		c.a.MOVImm64(arm64.X0, 0x3ff0000000000000)
		c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		return
	}
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.B(lReady)
	c.a.Bind(lInt)
	c.a.SCVTF(arm64.D0, arm64.X0)
	c.a.Bind(lReady)
	switch kf {
	case 2.0:
		c.a.FMUL(arm64.D0, arm64.D0, arm64.D0)
	case -1.0:
		c.a.MOVImm64(arm64.X2, 0x3ff0000000000000)
		c.a.FMOVToF(arm64.D1, arm64.X2)
		c.a.FDIV(arm64.D0, arm64.D1, arm64.D0)
	case 0.5:
		// Guard x > 0 strictly: B.GT skips NaN, < 0, -Inf, and ±0.0.
		lPos := c.a.NewLabel()
		c.a.FMOVToF(arm64.D1, arm64.XZR)
		c.a.FCMP(arm64.D0, arm64.D1)
		c.a.BCond(arm64.GT, lPos)
		c.a.B(c.cold(ipc))
		c.a.Bind(lPos)
		c.a.FSQRT(arm64.D0, arm64.D0)
	}
	c.a.FMOVToG(arm64.X0, arm64.D0)
	c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
	c.storeReg(a, arm64.X0, arm64.X1)
	c.a.B(c.pcLabels[ipc+2])
}

// emitIntFloorModPosConstTo writes Lua 5.5 floor(lhs % k) into dst for compile-time k > 0.
// dst must be distinct from lhs; kReg and tmp are scratch distinct from lhs and dst.
func (c *a64Baseline) emitIntFloorModPosConstTo(dst, lhs, kReg, tmp arm64.Reg, k int64) {
	if k == 1 {
		c.a.MOVZ(dst, 0, 0)
		return
	}
	if (k & (k - 1)) == 0 {
		c.a.MOVImm64(kReg, uint64(k-1))
		c.a.AND(dst, lhs, kReg)
		return
	}
	c.a.MOVImm64(kReg, uint64(k))
	c.a.SDIV(tmp, lhs, kReg)
	c.a.MSUB(dst, tmp, kReg, lhs) // dst = truncated rem in [-(k-1), k-1]
	c.a.ADD(tmp, dst, kReg)        // tmp = rem + k
	c.a.CMPImm(dst, 0)
	c.a.CSEL(dst, tmp, dst, arm64.LT)
}

func (c *a64Baseline) emitArithK(ipc int, w bytecode.Instruction) {
	op := w.Op()
	a := w.A()
	kc := c.bp.proto.Consts[w.C()]
	if kc.Kind != bytecode.ConstInt && kc.Kind != bytecode.ConstFloat {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	if kc.Kind == bytecode.ConstInt && op != bytecode.OP_DIVK {
		lFloat := c.a.NewLabel()
		c.a.CBNZ(arm64.X1, lFloat)
		if op == bytecode.OP_MODK && kc.Int > 0 {
			c.emitIntFloorModPosConstTo(arm64.X3, arm64.X0, arm64.X2, arm64.X4, kc.Int)
		} else {
			c.a.MOVImm64(arm64.X2, uint64(kc.Int))
			switch op {
			case bytecode.OP_ADDK:
				c.a.ADD(arm64.X3, arm64.X0, arm64.X2)
			case bytecode.OP_SUBK:
				c.a.SUB(arm64.X3, arm64.X0, arm64.X2)
			case bytecode.OP_MULK:
				c.a.MUL(arm64.X3, arm64.X0, arm64.X2)
			case bytecode.OP_IDIVK:
				c.emitIntFloorDivTo(ipc, arm64.X3, arm64.X0, arm64.X2, arm64.X4)
			case bytecode.OP_MODK:
				c.emitIntFloorModTo(ipc, arm64.X3, arm64.X0, arm64.X2, arm64.X4)
			}
		}
		c.storeReg(a, arm64.X3, arm64.XZR)
		c.a.B(c.pcLabels[ipc+2])

		c.a.Bind(lFloat)
		if op == bytecode.OP_MODK {
			if kc.Int > 0 && kc.Int < (1<<52) {
				c.a.CMPImm(arm64.X1, uint32(tagFloat))
				c.a.BCond(arm64.NE, c.cold(ipc))
				c.a.FMOVToF(arm64.D0, arm64.X0)
				c.emitFloatFloorModPosConst(ipc, float64(kc.Int))
				c.a.FMOVToG(arm64.X0, arm64.D0)
				c.storeReg(a, arm64.X0, arm64.X1)
				c.a.B(c.pcLabels[ipc+2])
				return
			}
			c.a.B(c.cold(ipc))
			return
		}
		c.a.CMPImm(arm64.X1, uint32(tagFloat))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.FMOVToF(arm64.D0, arm64.X0)
		c.a.MOVImm64(arm64.X2, math.Float64bits(float64(kc.Int)))
		c.a.FMOVToF(arm64.D1, arm64.X2)
		c.emitFPBin(op, arm64.D0, arm64.D0, arm64.D1)
		c.a.FMOVToG(arm64.X0, arm64.D0)
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		return
	}

	// Float constant or OP_DIVK: result is always float.
	if op == bytecode.OP_MODK {
		kf := kc.Float
		if kc.Kind != bytecode.ConstFloat || !(kf > 0 && kf < float64(int64(1)<<52) && float64(int64(kf)) == kf) {
			c.a.B(c.cold(ipc))
			return
		}
		lModInt := c.a.NewLabel()
		lModReady := c.a.NewLabel()
		c.a.CBZ(arm64.X1, lModInt)
		c.a.CMPImm(arm64.X1, uint32(tagFloat))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.FMOVToF(arm64.D0, arm64.X0)
		c.a.B(lModReady)
		c.a.Bind(lModInt)
		c.a.SCVTF(arm64.D0, arm64.X0)
		c.a.Bind(lModReady)
		c.emitFloatFloorModPosConst(ipc, kf)
		c.a.FMOVToG(arm64.X0, arm64.D0)
		c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(c.pcLabels[ipc+2])
		return
	}
	var kf float64
	if kc.Kind == bytecode.ConstFloat {
		kf = kc.Float
	} else {
		kf = float64(kc.Int)
	}
	lInt := c.a.NewLabel()
	lReady := c.a.NewLabel()
	c.a.CBZ(arm64.X1, lInt)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.B(lReady)
	c.a.Bind(lInt)
	c.a.SCVTF(arm64.D0, arm64.X0)
	c.a.Bind(lReady)
	c.a.MOVImm64(arm64.X2, math.Float64bits(kf))
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.emitFPBin(op, arm64.D0, arm64.D0, arm64.D1)
	c.a.FMOVToG(arm64.X0, arm64.D0)
	c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
	c.storeReg(a, arm64.X0, arm64.X1)
	c.a.B(c.pcLabels[ipc+2])
}

func (c *a64Baseline) emitFloatFloorModPosConst(ipc int, kf float64) {
	// Exact Lua 5.5.1 float modulo a % kf for exact positive integer kf < 2^52.
	// Input: D0 = a (float64). Output: D0 = r. Clobbers X2, X3, X4, D1, D2.
	// Guard |a| < 2^52 (also rejects NaN/Inf) before dividing so both trunc(a/kf) and
	// trunc(a/kf)*kf stay strictly within the exact 53-bit IEEE-754 integer range (< 2^53).
	c.a.FMOVToG(arm64.X4, arm64.D0) // preserve original float signbit
	c.a.MOVImm64(arm64.X3, 0x7fffffffffffffff)
	c.a.AND(arm64.X2, arm64.X4, arm64.X3)
	c.a.MOVImm64(arm64.X3, 0x4330000000000000) // bit pattern of 2^52
	c.a.CMP(arm64.X2, arm64.X3)
	c.a.BCond(arm64.HS, c.cold(ipc))
	c.a.MOVImm64(arm64.X2, math.Float64bits(kf))
	c.a.FMOVToF(arm64.D1, arm64.X2) // D1 = kf
	c.a.FMOVToF(arm64.D2, arm64.X4) // D2 = a (save)
	c.a.FDIV(arm64.D0, arm64.D0, arm64.D1)
	c.a.FCVTZS(arm64.X2, arm64.D0)
	c.a.SCVTF(arm64.D0, arm64.X2)
	c.a.FMUL(arm64.D0, arm64.D0, arm64.D1)
	c.a.FSUB(arm64.D2, arm64.D2, arm64.D0)
	c.a.FCMPZero(arm64.D2)
	lDone := c.a.NewLabel()
	lNeg := c.a.NewLabel()
	lZero := c.a.NewLabel()
	c.a.BCond(arm64.MI, lNeg)
	c.a.BCond(arm64.EQ, lZero)
	c.a.FMOVToG(arm64.X2, arm64.D2)
	c.a.FMOVToF(arm64.D0, arm64.X2)
	c.a.B(lDone)
	c.a.Bind(lNeg)
	c.a.FADD(arm64.D0, arm64.D2, arm64.D1)
	c.a.B(lDone)
	c.a.Bind(lZero)
	c.a.MOVImm64(arm64.X2, 0)
	c.a.CMP(arm64.X4, arm64.X2)
	lPosZ := c.a.NewLabel()
	c.a.BCond(arm64.GE, lPosZ)
	c.a.MOVImm64(arm64.X2, 0x8000000000000000)
	c.a.Bind(lPosZ)
	c.a.FMOVToF(arm64.D0, arm64.X2)
	c.a.Bind(lDone)
}

func (c *a64Baseline) emitFPBin(op bytecode.OpCode, fd, fn, fm arm64.FReg) {
	switch op {
	case bytecode.OP_ADD, bytecode.OP_ADDK:
		c.a.FADD(fd, fn, fm)
	case bytecode.OP_SUB, bytecode.OP_SUBK:
		c.a.FSUB(fd, fn, fm)
	case bytecode.OP_MUL, bytecode.OP_MULK:
		c.a.FMUL(fd, fn, fm)
	case bytecode.OP_DIV, bytecode.OP_DIVK:
		c.a.FDIV(fd, fn, fm)
	case bytecode.OP_IDIV, bytecode.OP_IDIVK:
		c.a.FDIV(fd, fn, fm)
		c.a.FRINTM(fd, fd)
	}
}

func (c *a64Baseline) emitArith(ipc int, w bytecode.Instruction) {
	op := w.Op()
	a := w.A()
	c.loadReg(w.B(), arm64.X0, arm64.X1) // lhs = (X0, X1)
	c.loadReg(w.C(), arm64.X2, arm64.X3) // rhs = (X2, X3)

	if op != bytecode.OP_DIV {
		// Fast both-int path: (X1 | X3) == 0
		lNotBothInt := c.a.NewLabel()
		c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
		c.a.CBNZ(arm64.X4, lNotBothInt)
		switch op {
		case bytecode.OP_ADD:
			c.a.ADD(arm64.X5, arm64.X0, arm64.X2)
		case bytecode.OP_SUB:
			c.a.SUB(arm64.X5, arm64.X0, arm64.X2)
		case bytecode.OP_MUL:
			c.a.MUL(arm64.X5, arm64.X0, arm64.X2)
		case bytecode.OP_IDIV:
			c.emitIntFloorDivTo(ipc, arm64.X5, arm64.X0, arm64.X2, arm64.X4)
		case bytecode.OP_MOD:
			c.emitIntFloorModTo(ipc, arm64.X5, arm64.X0, arm64.X2, arm64.X4)
		}
		c.storeReg(a, arm64.X5, arm64.XZR)
		c.a.B(c.pcLabels[ipc+2])
		c.a.Bind(lNotBothInt)
		if op == bytecode.OP_MOD {
			c.a.B(c.cold(ipc))
			return
		}
	}

	// Both operands must be numeric (tag <= tagFloat == 1).
	c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
	c.a.CMPImm(arm64.X4, uint32(tagFloat))
	c.a.BCond(arm64.HI, c.cold(ipc))

	// Convert lhs -> D0
	lLhsFloat := c.a.NewLabel()
	lLhsDone := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lLhsFloat)
	c.a.SCVTF(arm64.D0, arm64.X0)
	c.a.B(lLhsDone)
	c.a.Bind(lLhsFloat)
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.Bind(lLhsDone)

	// Convert rhs -> D1
	lRhsFloat := c.a.NewLabel()
	lRhsDone := c.a.NewLabel()
	c.a.CBNZ(arm64.X3, lRhsFloat)
	c.a.SCVTF(arm64.D1, arm64.X2)
	c.a.B(lRhsDone)
	c.a.Bind(lRhsFloat)
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.a.Bind(lRhsDone)

	c.emitFPBin(op, arm64.D0, arm64.D0, arm64.D1)
	c.a.FMOVToG(arm64.X0, arm64.D0)
	c.a.MOVZ(arm64.X1, uint16(tagFloat), 0)
	c.storeReg(a, arm64.X0, arm64.X1)
	c.a.B(c.pcLabels[ipc+2])
}

// FCVTZS saturates positive overflow to MaxInt64. Its conversion
// back to double rounds up to 2^63, so reject the saturated result
// separately. FCMP NE also catches unordered comparisons.
func (c *a64Baseline) emitBitOperand(ipc, slot int, dst arm64.Reg) {
	ready := c.a.NewLabel()
	c.loadReg(slot, dst, arm64.X1)
	c.a.CBZ(arm64.X1, ready)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, dst)
	c.a.FCVTZS(dst, arm64.D0)
	c.a.MOVImm64(arm64.X1, math.MaxInt64)
	c.a.CMP(dst, arm64.X1)
	c.a.BCond(arm64.EQ, c.cold(ipc))
	c.a.SCVTF(arm64.D1, dst)
	c.a.FCMP(arm64.D0, arm64.D1)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.Bind(ready)
}

func (c *a64Baseline) emitBitwiseK(ipc int, w bytecode.Instruction) {
	kc := c.bp.proto.Consts[w.C()]
	if kc.Kind != bytecode.ConstInt {
		c.a.B(c.cold(ipc))
		return
	}
	c.emitBitOperand(ipc, w.B(), arm64.X0)
	c.a.MOVImm64(arm64.X2, uint64(kc.Int))
	switch w.Op() {
	case bytecode.OP_BANDK:
		c.a.AND(arm64.X0, arm64.X0, arm64.X2)
	case bytecode.OP_BORK:
		c.a.ORR(arm64.X0, arm64.X0, arm64.X2)
	case bytecode.OP_BXORK:
		c.a.EOR(arm64.X0, arm64.X0, arm64.X2)
	}
	c.storeReg(w.A(), arm64.X0, arm64.XZR)
	c.a.B(c.pcLabels[ipc+2])
}

func (c *a64Baseline) emitBitwise(ipc int, w bytecode.Instruction) {
	c.emitBitOperand(ipc, w.B(), arm64.X0)
	c.emitBitOperand(ipc, w.C(), arm64.X2)
	switch w.Op() {
	case bytecode.OP_BAND:
		c.a.AND(arm64.X0, arm64.X0, arm64.X2)
	case bytecode.OP_BOR:
		c.a.ORR(arm64.X0, arm64.X0, arm64.X2)
	case bytecode.OP_BXOR:
		c.a.EOR(arm64.X0, arm64.X0, arm64.X2)
	}
	c.storeReg(w.A(), arm64.X0, arm64.XZR)
	c.a.B(c.pcLabels[ipc+2])
}

func (c *a64Baseline) emitShiftImm(ipc int, w bytecode.Instruction) {
	// Lua 5.5: OP_SHRI: R[A] = R[B] >> sC; OP_SHLI: R[A] = sC << R[B] (signed shift!).
	c.emitBitOperand(ipc, w.B(), arm64.X0)
	sc := w.SC()
	if w.Op() == bytecode.OP_SHRI {
		if sc >= 64 || sc <= -64 {
			c.a.MOVZ(arm64.X0, 0, 0)
		} else if sc > 0 {
			c.a.LSRImm(arm64.X0, arm64.X0, uint8(sc))
		} else if sc < 0 {
			c.a.LSLImm(arm64.X0, arm64.X0, uint8(-sc))
		}
		c.storeReg(w.A(), arm64.X0, arm64.XZR)
		c.a.B(c.pcLabels[ipc+2])
		return
	}
	// OP_SHLI: R[A] = int64(sC) << R[B] (Lua shifts handle negative amounts and |y|>=64 -> 0)
	c.a.MOVImm64(arm64.X2, uint64(int64(sc)))
	c.emitLuaShift(arm64.X3, arm64.X2, arm64.X0, true)
	c.storeReg(w.A(), arm64.X3, arm64.XZR)
	c.a.B(c.pcLabels[ipc+2])
}

func (c *a64Baseline) emitShiftReg(ipc int, w bytecode.Instruction) {
	c.emitBitOperand(ipc, w.B(), arm64.X0)
	c.emitBitOperand(ipc, w.C(), arm64.X2)
	c.emitLuaShift(arm64.X5, arm64.X0, arm64.X2, w.Op() == bytecode.OP_SHL)
	c.storeReg(w.A(), arm64.X5, arm64.XZR)
	c.a.B(c.pcLabels[ipc+2])
}

// emitLuaShift computes Lua 5.5 shift (val << amt if left else val >> amt) into dst.
// dst must be distinct from val and amt. Clobbers X4.
func (c *a64Baseline) emitLuaShift(dst, val, amt arm64.Reg, left bool) {
	lNeg := c.a.NewLabel()
	lZero := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMPImm(amt, 0)
	c.a.BCond(arm64.LT, lNeg)
	c.a.CMPImm(amt, 64)
	c.a.BCond(arm64.HS, lZero)
	if left {
		c.a.LSL(dst, val, amt)
	} else {
		c.a.LSR(dst, val, amt)
	}
	c.a.B(lDone)
	c.a.Bind(lNeg)
	c.a.NEG(arm64.X4, amt)
	c.a.CMPImm(arm64.X4, 64)
	c.a.BCond(arm64.HS, lZero)
	if left {
		c.a.LSR(dst, val, arm64.X4)
	} else {
		c.a.LSL(dst, val, arm64.X4)
	}
	c.a.B(lDone)
	c.a.Bind(lZero)
	c.a.MOVZ(dst, 0, 0)
	c.a.Bind(lDone)
}

func (c *a64Baseline) emitUnm(ipc int, w bytecode.Instruction) {
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	lFloat := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lFloat)
	c.a.NEG(arm64.X0, arm64.X0)
	c.storeReg(w.A(), arm64.X0, arm64.XZR)
	c.a.B(lDone)
	c.a.Bind(lFloat)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.FNEG(arm64.D0, arm64.D0)
	c.a.FMOVToG(arm64.X0, arm64.D0)
	c.storeReg(w.A(), arm64.X0, arm64.X1)
	c.a.Bind(lDone)
}

func (c *a64Baseline) emitLen(ipc int, w bytecode.Instruction) {
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	lStr := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lStr)
	// Fast path for non-metatable table without hash part.
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
	c.a.LDRW(arm64.X3, arm64.X2, jitTblMetaRef)
	c.a.CBNZ(arm64.X3, c.cold(ipc))
	c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
	c.branchBitSet(arm64.X3, jitTblFlagHashBit, c.cold(ipc))
	c.a.LDRW(arm64.X0, arm64.X2, jitTblArrLen)
	c.a.LDRB(arm64.X3, arm64.X2, jitTblArrKind)
	lStoreLen := c.a.NewLabel()
	c.a.CMPImm(arm64.X3, uint32(arrGeneric))
	c.a.BCond(arm64.NE, lStoreLen)
	// For arrGeneric without a hash: #t == arrLen iff arrLen == 0 || !arr[arrLen-1].IsNil().
	c.a.CBZ(arm64.X0, lStoreLen)
	c.a.LDRW(arm64.X3, arm64.X2, jitTblArrRef)
	c.a.CBZ(arm64.X3, c.cold(ipc))
	c.emitResolveFast(arm64.X3, arm64.X4, arm64.X5)
	c.a.SUBImm(arm64.X5, arm64.X0, 1)
	c.a.ADDShift(arm64.X4, arm64.X4, arm64.X5, arm64.ShiftLSL, 4)
	c.a.LDR(arm64.X5, arm64.X4, jitValTag)
	c.a.CMPImm(arm64.X5, uint32(tagNil))
	c.a.BCond(arm64.EQ, c.cold(ipc))
	c.a.Bind(lStoreLen)
	c.storeReg(w.A(), arm64.X0, arm64.XZR)
	c.a.B(lDone)

	c.a.Bind(lStr)
	c.a.CMPImm(arm64.X1, uint32(tagString))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveFast(arm64.X0, arm64.X2, arm64.X3)
	c.a.LDR(arm64.X0, arm64.X2, jitStrLen)
	c.storeReg(w.A(), arm64.X0, arm64.XZR)
	c.a.Bind(lDone)
}

// --- Comparisons & Tests ---

func (c *a64Baseline) emitEQ(ipc int, w bytecode.Instruction) {
	c.loadReg(w.A(), arm64.X0, arm64.X1)
	c.loadReg(w.B(), arm64.X2, arm64.X3)
	lFloat := c.a.NewLabel()
	lNotBothInt := c.a.NewLabel()
	c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
	c.a.CBNZ(arm64.X4, lNotBothInt)
	c.a.CMP(arm64.X0, arm64.X2)
	c.emitFusedCond(ipc, w, arm64.EQ)

	c.a.Bind(lNotBothInt)
	lMixedIF := c.a.NewLabel()
	lMixedFI := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lFloat)
	c.a.CMPImm(arm64.X3, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lMixedIF)
	// Non-float: if tags differ -> definitely not equal (except string/frozenStr which both have tag 8/9 -> cold).
	lSameTag := c.a.NewLabel()
	c.a.CMP(arm64.X1, arm64.X3)
	c.a.BCond(arm64.EQ, lSameTag)
	// Different tags: if either is string/frozenStr/table/udata, defer to cold? Only frozenStr(8) vs string(9) can equal!
	c.a.SUBImm(arm64.X4, arm64.X1, uint32(tagFrozenString))
	c.a.CMPImm(arm64.X4, 1)
	c.a.BCond(arm64.LS, c.cold(ipc))
	// Definitely false:
	c.a.CMPImm(arm64.XZR, 1) // EQ is false
	c.emitFusedCond(ipc, w, arm64.EQ)

	c.a.Bind(lSameTag)
	// Same non-float tag: strings/tables/userdata with unequal bits may have __eq or long-string equality.
	lNotEqBits := c.a.NewLabel()
	c.a.CMP(arm64.X0, arm64.X2)
	c.a.BCond(arm64.NE, lNotEqBits)
	// Same tag & same bits & non-float => true!
	c.a.CMP(arm64.XZR, arm64.XZR) // EQ is true
	c.emitFusedCond(ipc, w, arm64.EQ)

	c.a.Bind(lNotEqBits)
	lCheckStr := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagString))
	c.a.BCond(arm64.EQ, lCheckStr)
	c.a.CMPImm(arm64.X1, uint32(tagFrozenString))
	c.a.BCond(arm64.EQ, c.cold(ipc))
	c.a.CMPImm(arm64.X1, uint32(tagUserdata))
	c.a.BCond(arm64.EQ, c.cold(ipc))
	noEQ := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, noEQ)
	// luaV_equalobj tries both metatables for distinct tables.
	for _, ref := range [...]arm64.Reg{arm64.X0, arm64.X2} {
		next := c.a.NewLabel()
		c.emitResolveSmall(ref, arm64.X4, arm64.X5)
		c.a.LDRW(arm64.X5, arm64.X4, jitTblMetaRef)
		c.a.CBZ(arm64.X5, next)
		c.a.LDRB(arm64.X4, arm64.X4, jitTblExtraFlags)
		c.a.TBNZ(arm64.X4, jitTblExtraVirtualProxyBit, next)
		c.a.MOV(arm64.X4, arm64.X5)
		c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
		c.a.LDRB(arm64.X4, arm64.X4, jitTblTMFlags)
		c.a.TSTImm(arm64.X4, 1<<TMEq)
		c.a.BCond(arm64.EQ, c.cold(ipc))
		c.a.Bind(next)
	}
	c.a.Bind(noEQ)
	c.a.CMPImm(arm64.XZR, 1) // EQ is false
	c.emitFusedCond(ipc, w, arm64.EQ)

	// Interned short strings in the same mutable arena: distinct ObjRefs => definitely unequal.
	c.a.Bind(lCheckStr)
	c.branchBitSet(arm64.X0, jitArenaLargeBit, c.cold(ipc))
	c.branchBitSet(arm64.X2, jitArenaLargeBit, c.cold(ipc))
	c.emitResolveSmall(arm64.X0, arm64.X4, arm64.X5)
	c.a.LDRB(arm64.X4, arm64.X4, jitStrKind)
	c.a.CMPImm(arm64.X4, uint32(gcKindShortStr))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X2, arm64.X4, arm64.X5)
	c.a.LDRB(arm64.X4, arm64.X4, jitStrKind)
	c.a.CMPImm(arm64.X4, uint32(gcKindShortStr))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.B(noEQ)

	c.a.Bind(lFloat)
	c.a.CBZ(arm64.X3, lMixedFI)
	c.a.CMPImm(arm64.X3, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.FMOVToF(arm64.D1, arm64.X2)
	lDoFPEq := c.a.NewLabel()
	c.a.Bind(lDoFPEq)
	c.a.FCMP(arm64.D0, arm64.D1)
	c.emitFusedCond(ipc, w, arm64.EQ)

	// Mixed int (X0) vs float (X2): exact iff -2^53 <= i < 2^53.
	c.a.Bind(lMixedIF)
	c.a.CBNZ(arm64.X1, c.cold(ipc))
	c.a.ASRImm(arm64.X4, arm64.X0, 53)
	c.a.ADDImm(arm64.X4, arm64.X4, 1)
	c.a.CMPImm(arm64.X4, 1)
	c.a.BCond(arm64.HI, c.cold(ipc))
	c.a.SCVTF(arm64.D0, arm64.X0)
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.a.B(lDoFPEq)

	// Mixed float (X0) vs int (X2): exact iff -2^53 <= i < 2^53.
	c.a.Bind(lMixedFI)
	c.a.ASRImm(arm64.X4, arm64.X2, 53)
	c.a.ADDImm(arm64.X4, arm64.X4, 1)
	c.a.CMPImm(arm64.X4, 1)
	c.a.BCond(arm64.HI, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.SCVTF(arm64.D1, arm64.X2)
	c.a.B(lDoFPEq)
}

func (c *a64Baseline) emitOrd(ipc int, w bytecode.Instruction, intCond, fpCond arm64.Cond) {
	c.loadReg(w.A(), arm64.X0, arm64.X1)
	c.loadReg(w.B(), arm64.X2, arm64.X3)
	lNotBothInt := c.a.NewLabel()
	c.a.ORR(arm64.X4, arm64.X1, arm64.X3)
	c.a.CBNZ(arm64.X4, lNotBothInt)
	c.a.CMP(arm64.X0, arm64.X2)
	c.emitFusedCond(ipc, w, intCond)

	c.a.Bind(lNotBothInt)
	c.a.CMPImm(arm64.X4, uint32(tagFloat))
	c.a.BCond(arm64.HI, c.cold(ipc))
	lLhsF := c.a.NewLabel()
	lLhsReady := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lLhsF)
	c.a.ASRImm(arm64.X4, arm64.X0, 53)
	c.a.ADDImm(arm64.X4, arm64.X4, 1)
	c.a.CMPImm(arm64.X4, 1)
	c.a.BCond(arm64.HI, c.cold(ipc))
	c.a.SCVTF(arm64.D0, arm64.X0)
	c.a.B(lLhsReady)
	c.a.Bind(lLhsF)
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.Bind(lLhsReady)

	lRhsF := c.a.NewLabel()
	lRhsReady := c.a.NewLabel()
	c.a.CBNZ(arm64.X3, lRhsF)
	c.a.ASRImm(arm64.X4, arm64.X2, 53)
	c.a.ADDImm(arm64.X4, arm64.X4, 1)
	c.a.CMPImm(arm64.X4, 1)
	c.a.BCond(arm64.HI, c.cold(ipc))
	c.a.SCVTF(arm64.D1, arm64.X2)
	c.a.B(lRhsReady)
	c.a.Bind(lRhsF)
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.a.Bind(lRhsReady)

	c.a.FCMP(arm64.D0, arm64.D1)
	c.emitFusedCond(ipc, w, fpCond)
}

func (c *a64Baseline) emitEQK(ipc int, w bytecode.Instruction) {
	kc := c.bp.proto.Consts[w.B()]
	c.loadReg(w.A(), arm64.X0, arm64.X1)
	switch kc.Kind {
	case bytecode.ConstNil:
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.emitFusedCond(ipc, w, arm64.EQ)
	case bytecode.ConstFalse:
		c.a.CMPImm(arm64.X1, uint32(tagFalse))
		c.emitFusedCond(ipc, w, arm64.EQ)
	case bytecode.ConstTrue:
		c.a.CMPImm(arm64.X1, uint32(tagTrue))
		c.emitFusedCond(ipc, w, arm64.EQ)
	case bytecode.ConstInt:
		lFloat := c.a.NewLabel()
		c.a.CBNZ(arm64.X1, lFloat)
		c.a.MOVImm64(arm64.X2, uint64(kc.Int))
		c.a.CMP(arm64.X0, arm64.X2)
		c.emitFusedCond(ipc, w, arm64.EQ)
		c.a.Bind(lFloat)
		c.a.CMPImm(arm64.X1, uint32(tagFloat))
		c.a.BCond(arm64.EQ, c.cold(ipc)) // exact int-vs-float equality via Go
		c.a.CMPImm(arm64.XZR, 1)         // false
		c.emitFusedCond(ipc, w, arm64.EQ)
	case bytecode.ConstFloat:
		lNotFloat := c.a.NewLabel()
		c.a.CMPImm(arm64.X1, uint32(tagFloat))
		c.a.BCond(arm64.NE, lNotFloat)
		c.a.FMOVToF(arm64.D0, arm64.X0)
		c.a.MOVImm64(arm64.X2, math.Float64bits(kc.Float))
		c.a.FMOVToF(arm64.D1, arm64.X2)
		c.a.FCMP(arm64.D0, arm64.D1)
		c.emitFusedCond(ipc, w, arm64.EQ)
		c.a.Bind(lNotFloat)
		c.a.CBZ(arm64.X1, c.cold(ipc)) // int-vs-float via Go
		c.a.CMPImm(arm64.XZR, 1)       // false
		c.emitFusedCond(ipc, w, arm64.EQ)
	default:
		// String constant: fast pointer-identity hit for interned short strings.
		c.loadConst(w.B(), arm64.X2, arm64.X3)
		lSameTag := c.a.NewLabel()
		c.a.CMP(arm64.X1, arm64.X3)
		c.a.BCond(arm64.EQ, lSameTag)
		c.a.SUBImm(arm64.X4, arm64.X1, uint32(tagFrozenString))
		c.a.CMPImm(arm64.X4, 1)
		c.a.BCond(arm64.LS, c.cold(ipc))
		c.a.CMPImm(arm64.XZR, 1)
		c.emitFusedCond(ipc, w, arm64.EQ)
		c.a.Bind(lSameTag)
		lDiffBits := c.a.NewLabel()
		c.a.CMP(arm64.X0, arm64.X2)
		c.a.BCond(arm64.NE, lDiffBits)
		c.a.CMP(arm64.XZR, arm64.XZR)
		c.emitFusedCond(ipc, w, arm64.EQ)
		c.a.Bind(lDiffBits)
		// If both are interned short strings (kind == gcKindShortStr), different ObjRef means unequal!
		// Large-span strings (>32 KiB) are never short strings and must exit before small-slab deref.
		c.a.CMPImm(arm64.X1, uint32(tagString))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.branchBitSet(arm64.X0, jitArenaLargeBit, c.cold(ipc))
		c.branchBitSet(arm64.X2, jitArenaLargeBit, c.cold(ipc))
		c.emitResolveSmall(arm64.X0, arm64.X4, arm64.X5)
		c.a.LDRB(arm64.X4, arm64.X4, jitStrKind)
		c.a.CMPImm(arm64.X4, uint32(gcKindShortStr))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.emitResolveSmall(arm64.X2, arm64.X4, arm64.X5)
		c.a.LDRB(arm64.X4, arm64.X4, jitStrKind)
		c.a.CMPImm(arm64.X4, uint32(gcKindShortStr))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.CMPImm(arm64.XZR, 1)
		c.emitFusedCond(ipc, w, arm64.EQ)
	}
}

func (c *a64Baseline) emitEQI(ipc int, w bytecode.Instruction) {
	im := int64(w.SB())
	c.loadReg(w.A(), arm64.X0, arm64.X1)
	lFloat := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lFloat)
	if im >= 0 {
		c.a.CMPImm(arm64.X0, uint32(im))
	} else {
		c.a.CMNImm(arm64.X0, uint32(-im))
	}
	c.emitFusedCond(ipc, w, arm64.EQ)

	c.a.Bind(lFloat)
	lNonNum := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, lNonNum)
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.MOVImm64(arm64.X2, math.Float64bits(float64(im)))
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.a.FCMP(arm64.D0, arm64.D1)
	c.emitFusedCond(ipc, w, arm64.EQ)

	c.a.Bind(lNonNum)
	c.a.CMPImm(arm64.XZR, 1) // false
	c.emitFusedCond(ipc, w, arm64.EQ)
}

func (c *a64Baseline) emitOrdI(ipc int, w bytecode.Instruction, intCond, fpCond arm64.Cond) {
	im := int64(w.SB())
	c.loadReg(w.A(), arm64.X0, arm64.X1)
	lFloat := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lFloat)
	if im >= 0 {
		c.a.CMPImm(arm64.X0, uint32(im))
	} else {
		c.a.CMNImm(arm64.X0, uint32(-im))
	}
	c.emitFusedCond(ipc, w, intCond)

	c.a.Bind(lFloat)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.FMOVToF(arm64.D0, arm64.X0)
	c.a.MOVImm64(arm64.X2, math.Float64bits(float64(im)))
	c.a.FMOVToF(arm64.D1, arm64.X2)
	c.a.FCMP(arm64.D0, arm64.D1)
	c.emitFusedCond(ipc, w, fpCond)
}

func (c *a64Baseline) emitTest(ipc int, w bytecode.Instruction) {
	// OP_TEST: truthy = !IsFalsy(R[A]); if truthy == w.K(), jump (i.e. if IsFalsy == w.K(), skip!).
	c.loadReg(w.A(), arm64.X0, arm64.X1)
	c.a.SUBImm(arm64.X1, arm64.X1, uint32(tagNil))
	c.a.CMPImm(arm64.X1, 1) // HI means truthy!
	c.emitFusedCond(ipc, w, arm64.HI)
}

func (c *a64Baseline) emitTestSet(ipc int, w bytecode.Instruction) {
	if ipc+1 >= len(c.code) || c.code[ipc+1].Op() != bytecode.OP_JMP {
		c.a.B(c.cold(ipc))
		return
	}
	sj := c.code[ipc+1].SJ()
	jumpTarget := ipc + 2 + sj
	skipTarget := ipc + 2
	if jumpTarget < 0 || jumpTarget > len(c.code) {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	c.a.SUBImm(arm64.X2, arm64.X1, uint32(tagNil))
	c.a.CMPImm(arm64.X2, 1) // LS => falsy, HI => truthy
	// Skip when IsFalsy == w.K() (i.e., if K==true skip on LS; if K==false skip on HI).
	if w.K() {
		c.a.BCond(arm64.LS, c.pcLabels[skipTarget])
	} else {
		c.a.BCond(arm64.HI, c.pcLabels[skipTarget])
	}
	c.storeReg(w.A(), arm64.X0, arm64.X1)
	c.emitJumpToPC(jumpTarget, sj < 0)
}

// --- Numeric FOR Loops (Lua 5.5: R[A]=count/lim, R[A+1]=step, R[A+2]=ctrl) ---

func (c *a64Baseline) emitForPrep(ipc int, w bytecode.Instruction) {
	a := w.A()
	skipTarget := ipc + 1 + w.Bx() + 1
	if skipTarget < 0 || skipTarget > len(c.code) {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(a, arm64.X0, arm64.X1)   // init
	c.loadReg(a+1, arm64.X2, arm64.X3) // lim
	c.loadReg(a+2, arm64.X4, arm64.X5) // step
	// Fast path: all three are tagInt (0).
	c.a.ORR(arm64.X6, arm64.X1, arm64.X3)
	c.a.ORR(arm64.X6, arm64.X6, arm64.X5)
	c.a.CBNZ(arm64.X6, c.cold(ipc))
	c.a.CBZ(arm64.X4, c.cold(ipc)) // step == 0 raises error

	lNegStep := c.a.NewLabel()
	lStepNot1 := c.a.NewLabel()
	lStore := c.a.NewLabel()
	c.a.CMPImm(arm64.X4, 0)
	c.a.BCond(arm64.LT, lNegStep)
	// step > 0
	c.a.CMP(arm64.X0, arm64.X2)
	c.a.BCond(arm64.GT, c.pcLabels[skipTarget])
	c.a.SUB(arm64.X6, arm64.X2, arm64.X0) // cnt = uint64(lim) - uint64(init)
	c.a.CMPImm(arm64.X4, 1)
	c.a.BCond(arm64.NE, lStepNot1)
	c.a.B(lStore)
	c.a.Bind(lStepNot1)
	c.a.UDIV(arm64.X6, arm64.X6, arm64.X4)
	c.a.B(lStore)

	c.a.Bind(lNegStep)
	// step < 0
	c.a.CMP(arm64.X0, arm64.X2)
	c.a.BCond(arm64.LT, c.pcLabels[skipTarget])
	c.a.SUB(arm64.X6, arm64.X0, arm64.X2) // cnt = uint64(init) - uint64(lim)
	c.a.ADDImm(arm64.X7, arm64.X4, 1)     // step + 1
	c.a.NEG(arm64.X7, arm64.X7)           // -(step + 1)
	c.a.ADDImm(arm64.X7, arm64.X7, 1)     // uint64(-(step+1)) + 1 (MinInt64-safe!)
	c.a.UDIV(arm64.X6, arm64.X6, arm64.X7)

	c.a.Bind(lStore)
	c.storeReg(a, arm64.X6, arm64.XZR)   // R[A] = cnt
	c.storeReg(a+1, arm64.X4, arm64.XZR) // R[A+1] = step
	c.storeReg(a+2, arm64.X0, arm64.XZR) // R[A+2] = init
}

func (c *a64Baseline) emitForLoop(ipc int, w bytecode.Instruction) {
	a := w.A()
	bodyTarget := ipc + 1 - w.Bx()
	if bodyTarget < 0 || bodyTarget >= len(c.code) {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(a+1, arm64.X2, arm64.X3) // step
	lFloat := c.a.NewLabel()
	lDone := c.pcLabels[ipc+1]
	c.a.CBNZ(arm64.X3, lFloat)

	// Integer FORLOOP
	c.loadReg(a, arm64.X0, arm64.X1)   // cnt
	c.loadReg(a+2, arm64.X4, arm64.X5) // idx
	c.a.ORR(arm64.X6, arm64.X1, arm64.X5)
	c.a.CBNZ(arm64.X6, lDone)
	c.a.CBZ(arm64.X0, lDone)
	c.a.SUBImm(arm64.X0, arm64.X0, 1)
	c.a.ADD(arm64.X4, arm64.X4, arm64.X2)
	c.storeReg(a, arm64.X0, arm64.XZR)
	c.storeReg(a+2, arm64.X4, arm64.XZR)
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, c.poll(bodyTarget))
	if ref, ok := c.optByEnd[ipc]; ok {
		c.a.B(ref.resumeLbl)
	} else {
		c.a.B(c.pcLabels[bodyTarget])
	}

	// Float FORLOOP
	c.a.Bind(lFloat)
	c.a.CMPImm(arm64.X3, uint32(tagFloat))
	c.a.BCond(arm64.NE, lDone)
	c.loadReg(a, arm64.X0, arm64.X1)
	c.loadReg(a+2, arm64.X4, arm64.X5)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, lDone)
	c.a.CMPImm(arm64.X5, uint32(tagFloat))
	c.a.BCond(arm64.NE, lDone)
	c.a.FMOVToF(arm64.D0, arm64.X0) // lim
	c.a.FMOVToF(arm64.D1, arm64.X2) // step
	c.a.FMOVToF(arm64.D2, arm64.X4) // idx
	c.a.FADD(arm64.D2, arm64.D2, arm64.D1)
	lNeg := c.a.NewLabel()
	lCont := c.a.NewLabel()
	c.a.FCMPZero(arm64.D1)
	c.a.BCond(arm64.LE, lNeg)
	// step > 0: continue if idx <= lim
	c.a.FCMP(arm64.D2, arm64.D0)
	c.a.BCond(arm64.LS, lCont)
	c.a.B(lDone)
	c.a.Bind(lNeg)
	// step <= 0: continue if idx >= lim
	c.a.FCMP(arm64.D2, arm64.D0)
	c.a.BCond(arm64.GE, lCont)
	c.a.B(lDone)
	c.a.Bind(lCont)
	c.a.FMOVToG(arm64.X4, arm64.D2)
	c.storeReg(a+2, arm64.X4, arm64.X5)
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, c.poll(bodyTarget))
	c.a.B(c.pcLabels[bodyTarget])
}

// --- Table Array Indexing (GETI, GETTABLE, SETI, SETTABLE) ---

// emitTableGetIdx fetches t[idx] (0-based uint64 in idxReg) from Table* in tblReg into R[a].
func (c *a64Baseline) emitTableGetIdx(ipc, a int, tblReg, idxReg arm64.Reg) {
	lOOB := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.LDRW(arm64.X4, tblReg, jitTblArrLen)
	c.a.CMP(idxReg, arm64.X4)
	c.a.BCond(arm64.HS, lOOB)
	c.a.LDRW(arm64.X4, tblReg, jitTblArrRef)
	c.emitResolveFast(arm64.X4, arm64.X5, arm64.X6) // X5 = arr base ptr
	c.a.LDRB(arm64.X6, tblReg, jitTblArrKind)

	lBool := c.a.NewLabel()
	lGen := c.a.NewLabel()

	// Dense numeric arrays share an eight-byte payload. Subtracting
	// arrInt maps their consecutive kinds to tagInt and tagFloat.
	c.a.SUBImm(arm64.X7, arm64.X6, uint32(arrInt))
	c.a.CMPImm(arm64.X7, uint32(tagFloat))
	c.a.BCond(arm64.HI, lBool)
	c.a.LDRReg(arm64.X0, arm64.X5, idxReg, true)
	c.storeReg(a, arm64.X0, arm64.X7)
	c.a.B(lDone)

	c.a.Bind(lBool)
	c.a.CMPImm(arm64.X6, uint32(arrBool))
	c.a.BCond(arm64.NE, lGen)
	c.a.LDRBReg(arm64.X1, arm64.X5, idxReg)
	c.a.ADDImm(arm64.X1, arm64.X1, uint32(tagFalse)) // 0->tagFalse(3), 1->tagTrue(4)
	c.storeReg(a, arm64.XZR, arm64.X1)
	c.a.B(lDone)

	c.a.Bind(lGen)
	c.a.CMPImm(arm64.X6, uint32(arrGeneric))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.ADDShift(arm64.X5, arm64.X5, idxReg, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X5, 0)
	lStoreGen := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lStoreGen)
	c.a.LDRW(arm64.X7, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X7, c.cold(ipc))
	c.a.Bind(lStoreGen)
	c.storeReg(a, arm64.X0, arm64.X1)
	c.a.B(lDone)

	c.a.Bind(lOOB)
	lOOBNil := c.a.NewLabel()
	lOOBHash := c.a.NewLabel()
	c.a.LDRB(arm64.X4, tblReg, jitTblFlags)
	c.branchBitSet(arm64.X4, jitTblFlagHashBit, lOOBHash)
	c.a.Bind(lOOBNil)
	c.a.LDRW(arm64.X4, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X4, c.cold(ipc))
	c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
	c.storeReg(a, arm64.XZR, arm64.X1)
	c.a.Bind(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lOOBHash)
		c.a.LDRW(arm64.X4, tblReg, jitTblArrCap)
		c.a.CMP(idxReg, arm64.X4)
		c.a.BCond(arm64.LO, lOOBNil)
		c.a.ADDImm(arm64.X0, idxReg, 1)
		c.a.MOVImm32(arm64.X3, jitDictOpGetTblHashInt)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X9, c.cold(ipc))
		c.storeReg(a, arm64.X0, arm64.X1)
		c.a.B(lDone)
	})
}

func (c *a64Baseline) emitGetI(ipc int, w bytecode.Instruction) {
	key := w.C()
	if key == 0 {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3)
	c.a.MOVZ(arm64.X3, uint16(key-1), 0)
	c.emitTableGetIdx(ipc, w.A(), arm64.X2, arm64.X3)
}

func (c *a64Baseline) emitGetTable(ipc int, w bytecode.Instruction) {
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	lKeyOK := c.a.NewLabel()
	lFloatKey := c.a.NewLabel()
	c.loadReg(w.C(), arm64.X3, arm64.X4)
	c.a.CBNZ(arm64.X4, lFloatKey)
	c.a.Bind(lKeyOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lFloatKey)
		c.a.CMPImm(arm64.X4, uint32(tagFloat))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.FMOVToF(arm64.D0, arm64.X3)
		c.a.FCVTZS(arm64.X3, arm64.D0)
		c.a.MOVImm64(arm64.X4, math.MaxInt64)
		c.a.CMP(arm64.X3, arm64.X4)
		c.a.BCond(arm64.EQ, c.cold(ipc))
		c.a.SCVTF(arm64.D1, arm64.X3)
		c.a.FCMP(arm64.D0, arm64.D1)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.B(lKeyOK)
	})
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
	c.a.SUBImm(arm64.X3, arm64.X3, 1) // idx = uint64(key - 1)
	c.emitTableGetIdx(ipc, w.A(), arm64.X2, arm64.X3)
}

// emitTableSetIdx stores (valBits=X0, valTag=X1) into t[idx] (tblReg=X2, idxReg=X3).
// emitTableSetIdx stores (valBits=X0, valTag=X1) into t[idx] (tblReg=X2, idxReg=X3).
// Hot path (idx < arrLen) falls straight through; OOB/append/sparse/arrEmpty uses one shared
// per-function helper (emitTblSetOOBHelper) to avoid bloating every OP_SETTABLE site.
func (c *a64Baseline) emitTableSetIdx(ipc int, allowAppend bool) {
	const (
		valBits = arm64.X0
		valTag  = arm64.X1
		tblReg  = arm64.X2
		idxReg  = arm64.X3
	)
	c.a.LDRB(arm64.X4, tblReg, jitTblFlags)
	c.branchBitSet(arm64.X4, jitTblFlagIsProtoBit, c.cold(ipc))

	c.a.LDRW(arm64.X4, tblReg, jitTblArrLen) // n = arrLen
	c.a.CMP(idxReg, arm64.X4)
	if !allowAppend {
		c.a.BCond(arm64.HS, c.cold(ipc))
		c.emitTableSetInBounds(ipc)
		return
	}
	lInBounds := c.a.NewLabel()
	lOOB := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.tblSetOOBSites = append(c.tblSetOOBSites, a64TblSetSite{
		oobLbl:      lOOB,
		inBoundsLbl: lInBounds,
		doneLbl:     lDone,
		coldLbl:     c.cold(ipc),
	})
	c.a.BCond(arm64.HS, lOOB)
	c.a.Bind(lInBounds)
	c.emitTableSetInBounds(ipc)
	c.a.Bind(lDone)
}

func (c *a64Baseline) emitTableSetInBounds(ipc int) {
	const (
		valBits = arm64.X0
		valTag  = arm64.X1
		tblReg  = arm64.X2
		idxReg  = arm64.X3
	)
	c.a.LDRW(arm64.X4, tblReg, jitTblArrRef)
	c.emitResolveFast(arm64.X4, arm64.X5, arm64.X6) // X5 = arr base ptr
	c.a.LDRB(arm64.X6, tblReg, jitTblArrKind)

	lBool := c.a.NewLabel()
	lGen := c.a.NewLabel()
	lDone := c.a.NewLabel()

	// Dense numeric arrays share an eight-byte payload. Subtracting
	// arrInt maps their consecutive kinds to tagInt and tagFloat.
	c.a.SUBImm(arm64.X7, arm64.X6, uint32(arrInt))
	c.a.CMPImm(arm64.X7, uint32(tagFloat))
	c.a.BCond(arm64.HI, lBool)
	c.a.CMP(valTag, arm64.X7)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.STRReg(valBits, arm64.X5, idxReg, true)
	c.a.B(lDone)

	c.a.Bind(lBool)
	c.a.CMPImm(arm64.X6, uint32(arrBool))
	c.a.BCond(arm64.NE, lGen)
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFalse))
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.HI, c.cold(ipc))
	c.a.STRBReg(arm64.X7, arm64.X5, idxReg)
	c.a.B(lDone)

	c.a.Bind(lGen)
	c.a.CMPImm(arm64.X6, uint32(arrGeneric))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.ADDShift(arm64.X5, arm64.X5, idxReg, arm64.ShiftLSL, 4)
	c.a.LDR(arm64.X7, arm64.X5, jitValTag)
	lMetaOK := c.a.NewLabel()
	c.a.CMPImm(arm64.X7, uint32(tagNil))
	c.a.BCond(arm64.NE, lMetaOK)
	c.a.LDRW(arm64.X7, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X7, c.cold(ipc))
	c.a.Bind(lMetaOK)
	lGenNil := c.a.NewLabel()
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lGenNil)
	lBarrierOK := c.a.NewLabel()
	lDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X7, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lBarrierOK)
	c.a.LDRB(arm64.X7, tblReg, jitTblMark)
	c.branchBitSet(arm64.X7, jitMarkBlackBit, lDoBar)
	c.a.Bind(lBarrierOK)
	c.a.STP(valBits, valTag, arm64.X5, 0)
	c.a.Bind(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lGenNil)
		c.a.LDRB(arm64.X7, tblReg, jitTblFlags)
		c.a.ORRImm(arm64.X7, arm64.X7, 1<<jitTblFlagMayHaveNilBit)
		c.a.STRB(arm64.X7, tblReg, jitTblFlags)
		c.a.STP(arm64.XZR, valTag, arm64.X5, 0)
		c.a.B(lDone)
		c.a.Bind(lDoBar)
		c.a.STR(arm64.X5, a64Ctx, jitCtxOptSpill+56)
		c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.LDR(arm64.X5, a64Ctx, jitCtxOptSpill+56)
		c.a.B(lBarrierOK)
	})
}

// emitTblSetOOBHelper handles sparse in-cap arrGeneric fill, exact-append, and arrEmpty
// idx==0 raw allocation (arrInt, arrFloat, arrBool, arrGeneric) once per function.
// Inputs:  X0=valBits, X1=valTag, X2=*Table, X3=idx, X4=arrLen.
// Outputs: X4=0 (done), X4=1 (proceed to in-bounds store, X0..X3 intact), X4=2 (cold).
func (c *a64Baseline) emitTblSetOOBHelper() {
	const (
		valBits = arm64.X0
		valTag  = arm64.X1
		tblReg  = arm64.X2
		idxReg  = arm64.X3
	)
	lCold := c.a.NewLabel()
	lRetInBounds := c.a.NewLabel()
	lRetDone := c.a.NewLabel()
	lSparse := c.a.NewLabel()
	lExactAppend := c.a.NewLabel()

	c.a.Bind(c.tblSetOOB)
	c.a.CMP(idxReg, arm64.X4)
	c.a.BCond(arm64.NE, lSparse)
	c.a.B(lExactAppend)

	c.a.Bind(lSparse)
	lHashSetInt := c.a.NewLabel()
	lSparseInCap := c.a.NewLabel()
	c.a.LDRW(arm64.X5, tblReg, jitTblArrCap)
	c.a.CMP(idxReg, arm64.X5)
	c.a.BCond(arm64.LO, lSparseInCap)
	c.a.LDRB(arm64.X5, tblReg, jitTblFlags)
	c.branchBitSet(arm64.X5, jitTblFlagHashBit, lHashSetInt)
	c.a.B(lCold)
	c.a.Bind(lSparseInCap)
	c.a.LDRW(arm64.X5, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X5, lCold)
	c.a.LDRB(arm64.X6, tblReg, jitTblArrKind)
	c.a.CMPImm(arm64.X6, uint32(arrGeneric))
	c.a.BCond(arm64.NE, lCold)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lCold)
	lSpBarrierOK := c.a.NewLabel()
	lSpDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X7, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lSpBarrierOK)
	c.a.LDRB(arm64.X7, tblReg, jitTblMark)
	c.branchBitSet(arm64.X7, jitMarkBlackBit, lSpDoBar)
	c.a.Bind(lSpBarrierOK)
	c.a.LDRW(arm64.X5, tblReg, jitTblArrRef)
	c.emitResolveFast(arm64.X5, arm64.X5, arm64.X6)
	c.a.ADDShift(arm64.X5, arm64.X5, arm64.X4, arm64.ShiftLSL, 4)
	c.a.SUB(arm64.X6, idxReg, arm64.X4)
	c.a.MOVZ(arm64.X7, uint16(tagNil), 0)
	lSpFill := c.a.NewLabel()
	c.a.Bind(lSpFill)
	c.a.STP(arm64.XZR, arm64.X7, arm64.X5, 0)
	c.a.ADDImm(arm64.X5, arm64.X5, 16)
	c.a.SUBSImm(arm64.X6, arm64.X6, 1)
	c.a.BCond(arm64.NE, lSpFill)
	c.a.ADDWImm(arm64.X4, idxReg, 1)
	c.a.STRW(arm64.X4, tblReg, jitTblArrLen)
	c.a.LDRB(arm64.X6, tblReg, jitTblFlags)
	c.a.ORRImm(arm64.X6, arm64.X6, 1<<jitTblFlagMayHaveNilBit)
	c.a.STRB(arm64.X6, tblReg, jitTblFlags)
	// A sparse generic write ends the table.create auto-specialization window.
	c.a.LDRB(arm64.X6, tblReg, jitTblExtraFlags)
	c.a.ANDImm(arm64.X6, arm64.X6, ^uint64(1<<jitTblExtraAutoSpecBit))
	c.a.STRB(arm64.X6, tblReg, jitTblExtraFlags)
	c.a.B(lRetInBounds)

	c.a.Bind(lExactAppend)
	c.a.LDRW(arm64.X5, tblReg, jitTblArrCap)
	c.a.CMP(arm64.X4, arm64.X5)
	lCheckEmpty := c.a.NewLabel()
	lExactHaveCap := c.a.NewLabel()
	c.a.BCond(arm64.LO, lExactHaveCap)
	c.a.B(lCheckEmpty)

	c.a.Bind(lCheckEmpty)
	c.a.LDRB(arm64.X5, tblReg, jitTblFlags)
	c.branchBitSet(arm64.X5, jitTblFlagHashBit, lHashSetInt)
	lGrowArr := c.a.NewLabel()
	c.a.CBNZ(arm64.X4, lGrowArr)
	c.a.LDRW(arm64.X5, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X5, lCold)
	c.a.LDRB(arm64.X5, tblReg, jitTblArrKind)
	c.a.CMPImm(arm64.X5, uint32(arrEmpty))
	c.a.BCond(arm64.NE, lCold)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lCold)
	lEmpBarOK := c.a.NewLabel()
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X7, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lEmpBarOK)
	c.a.LDRB(arm64.X7, tblReg, jitTblMark)
	c.branchBitSet(arm64.X7, jitMarkBlackBit, lCold)
	c.a.Bind(lEmpBarOK)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X5, lCold)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X8, arm64.X6, arena.JITOffCollectorDebtThresh)
	c.a.SUBImm(arm64.X8, arm64.X8, 64)
	c.a.LDR(arm64.X9, arm64.X6, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LE, lCold)
	c.a.STR(valBits, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(valTag, a64Ctx, jitCtxOptSpill+8)
	c.a.STR(tblReg, a64Ctx, jitCtxOptSpill+16)
	c.a.LDRB(arm64.X4, tblReg, jitTblSlotsLen)
	c.a.MOV(arm64.X2, arm64.X5) // X2 = arenaPtr
	c.a.MOV(arm64.X3, arm64.X6) // X3 = collectorPtr
	lEmpCap4 := c.a.NewLabel()
	lEmpCap1Num := c.a.NewLabel()
	lEmpCap1Gen := c.a.NewLabel()
	lEmpCap4Bool := c.a.NewLabel()
	lEmpCap4Num := c.a.NewLabel()
	lEmpCap4Gen := c.a.NewLabel()
	lEmpStore := c.a.NewLabel()
	c.a.CBNZ(arm64.X4, lEmpCap4)
	c.a.CBZ(valTag, lEmpCap1Num)
	c.a.CMPImm(valTag, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lEmpCap1Num)
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFalse))
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.LS, lEmpCap1Num)
	c.a.B(lEmpCap1Gen)
	c.a.Bind(lEmpCap4)
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFalse))
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.LS, lEmpCap4Bool)
	c.a.CBZ(valTag, lEmpCap4Num)
	c.a.CMPImm(valTag, uint32(tagFloat))
	c.a.BCond(arm64.EQ, lEmpCap4Num)
	c.a.B(lEmpCap4Gen)

	cls8, need8, w8, wi8 := arena.ClassInfo(8)
	cls16, need16, w16, wi16 := arena.ClassInfo(16)
	cls32, need32, w32, wi32 := arena.ClassInfo(32)
	cls64, need64, w64, wi64 := arena.ClassInfo(64)

	c.a.Bind(lEmpCap1Num)
	c.emitRawAllocInline(lCold, cls8, need8, w8, wi8)
	c.a.MOVZ(arm64.X4, 1, 0)
	c.a.B(lEmpStore)
	c.a.Bind(lEmpCap4Bool)
	c.emitRawAllocInline(lCold, cls8, need8, w8, wi8)
	c.a.MOVZ(arm64.X4, 4, 0)
	c.a.B(lEmpStore)
	c.a.Bind(lEmpCap1Gen)
	c.emitRawAllocInline(lCold, cls16, need16, w16, wi16)
	c.a.MOVZ(arm64.X4, 1, 0)
	c.a.B(lEmpStore)
	c.a.Bind(lEmpCap4Num)
	c.emitRawAllocInline(lCold, cls32, need32, w32, wi32)
	c.a.MOVZ(arm64.X4, 4, 0)
	c.a.B(lEmpStore)
	c.a.Bind(lEmpCap4Gen)
	c.emitRawAllocInline(lCold, cls64, need64, w64, wi64)
	c.a.MOVZ(arm64.X4, 4, 0)

	c.a.Bind(lEmpStore)
	c.a.LDR(tblReg, a64Ctx, jitCtxOptSpill+16)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxOptSpill+0) // valBits
	c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+8) // valTag
	c.a.STRW(arm64.X0, tblReg, jitTblArrRef)
	c.a.MOVZ(arm64.X6, 1, 0)
	c.a.STRW(arm64.X6, tblReg, jitTblArrLen)
	c.a.STRW(arm64.X4, tblReg, jitTblArrCap)
	lEmpStoreF := c.a.NewLabel()
	lEmpStoreB := c.a.NewLabel()
	lEmpStoreG := c.a.NewLabel()
	c.a.CBNZ(arm64.X1, lEmpStoreF)
	c.a.MOVZ(arm64.X6, uint16(arrInt), 0)
	c.a.STRB(arm64.X6, tblReg, jitTblArrKind)
	c.a.STR(arm64.X5, arm64.X7, 0)
	c.a.B(lRetDone)
	c.a.Bind(lEmpStoreF)
	c.a.CMPImm(arm64.X1, uint32(tagFloat))
	c.a.BCond(arm64.NE, lEmpStoreB)
	c.a.MOVZ(arm64.X6, uint16(arrFloat), 0)
	c.a.STRB(arm64.X6, tblReg, jitTblArrKind)
	c.a.STR(arm64.X5, arm64.X7, 0)
	c.a.B(lRetDone)
	c.a.Bind(lEmpStoreB)
	c.a.SUBImm(arm64.X8, arm64.X1, uint32(tagFalse))
	c.a.CMPImm(arm64.X8, 1)
	c.a.BCond(arm64.HI, lEmpStoreG)
	c.a.MOVZ(arm64.X6, uint16(arrBool), 0)
	c.a.STRB(arm64.X6, tblReg, jitTblArrKind)
	c.a.STRB(arm64.X8, arm64.X7, 0)
	c.a.B(lRetDone)
	c.a.Bind(lEmpStoreG)
	c.a.MOVZ(arm64.X6, uint16(arrGeneric), 0)
	c.a.STRB(arm64.X6, tblReg, jitTblArrKind)
	c.a.STP(arm64.X5, arm64.X1, arm64.X7, 0)
	c.a.CMPImm(arm64.X4, 4)
	c.a.BCond(arm64.NE, lRetDone)
	c.a.MOVZ(arm64.X6, uint16(tagNil), 0)
	for off := int32(16); off < 64; off += 16 {
		c.a.STP(arm64.XZR, arm64.X6, arm64.X7, off)
	}
	c.a.B(lRetDone)

	c.a.Bind(lExactHaveCap)
	c.a.LDRW(arm64.X5, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X5, lCold)
	c.a.LDRB(arm64.X6, tblReg, jitTblArrKind)
	lAppFloat := c.a.NewLabel()
	lAppBool := c.a.NewLabel()
	lAppGen := c.a.NewLabel()
	lAppOK := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, uint32(arrInt))
	c.a.BCond(arm64.NE, lAppFloat)
	c.a.CBNZ(valTag, lCold)
	c.a.B(lAppOK)
	c.a.Bind(lAppFloat)
	c.a.CMPImm(arm64.X6, uint32(arrFloat))
	c.a.BCond(arm64.NE, lAppBool)
	c.a.CMPImm(valTag, uint32(tagFloat))
	c.a.BCond(arm64.NE, lCold)
	c.a.B(lAppOK)
	c.a.Bind(lAppBool)
	c.a.CMPImm(arm64.X6, uint32(arrBool))
	c.a.BCond(arm64.NE, lAppGen)
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFalse))
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.HI, lCold)
	c.a.B(lAppOK)
	c.a.Bind(lAppGen)
	c.a.CMPImm(arm64.X6, uint32(arrGeneric))
	c.a.BCond(arm64.NE, lCold)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lCold)
	// table.create auto-spec pending: let the cold path specialize the empty array.
	c.a.LDRB(arm64.X7, tblReg, jitTblExtraFlags)
	c.branchBitSet(arm64.X7, jitTblExtraAutoSpecBit, lCold)
	lAppGenBarrierOK := c.a.NewLabel()
	lAppGenDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X7, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lAppGenBarrierOK)
	c.a.LDRB(arm64.X7, tblReg, jitTblMark)
	c.branchBitSet(arm64.X7, jitMarkBlackBit, lAppGenDoBar)
	c.a.Bind(lAppGenBarrierOK)
	c.a.Bind(lAppOK)
	c.a.ADDWImm(arm64.X4, arm64.X4, 1)
	c.a.STRW(arm64.X4, tblReg, jitTblArrLen)

	c.a.Bind(lRetInBounds)
	c.a.MOVZ(arm64.X4, 1, 0)
	c.a.RET()
	c.a.Bind(lRetDone)
	c.a.MOVZ(arm64.X4, 0, 0)
	c.a.RET()
	c.a.Bind(lCold)
	c.a.MOVZ(arm64.X4, 2, 0)
	c.a.RET()

	// lHashSetInt: exact int-key hash update & Brent insert when hasHash() && idx >= arrCap && !isProto.
	// optSpill slots: 0=valBits, 8=valTag, 16=tblPtr, 24=key, 32=thashPtr, 40=mp, 48=freeIdx.
	c.a.Bind(lHashSetInt)
	c.a.STR(valBits, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(valTag, a64Ctx, jitCtxOptSpill+8)
	c.a.STR(tblReg, a64Ctx, jitCtxOptSpill+16)
	c.a.ADDImm(arm64.X4, idxReg, 1)
	c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+24)

	c.a.LDRW(arm64.X5, tblReg, jitTblStorageRef)
	c.a.CBZ(arm64.X5, lCold)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lCold)
	c.emitResolveSmall(arm64.X5, arm64.X6, arm64.X7) // X6 = *tableHash
	c.a.STR(arm64.X6, a64Ctx, jitCtxOptSpill+32)
	c.a.LDRW(arm64.X5, arm64.X6, jitThashNodesRef)
	c.a.CBZ(arm64.X5, lCold)
	c.a.LDRB(arm64.X7, arm64.X6, jitThashLsize)
	c.a.MOVZ(arm64.X8, 1, 0)
	c.a.LSL(arm64.X6, arm64.X8, arm64.X7)
	c.a.SUBImm(arm64.X6, arm64.X6, 1)               // X6 = mask
	c.emitResolveFast(arm64.X5, arm64.X5, arm64.X7) // X5 = &nodes[0]

	// mp = uint64(key) % uint64(mask | 1)
	c.a.ORRImm(arm64.X8, arm64.X6, 1) // X8 = mod (odd >= 1)
	c.a.UDIV(arm64.X9, arm64.X4, arm64.X8)
	c.a.MSUB(arm64.X9, arm64.X9, arm64.X8, arm64.X4) // X9 = mp
	c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+40)
	c.a.MOV(arm64.X10, arm64.X9) // X10 = idx

	lHSWalk := c.a.NewLabel()
	lHSNext := c.a.NewLabel()
	lHSFound := c.a.NewLabel()
	lHSAbsent := c.a.NewLabel()
	c.a.Bind(lHSWalk)
	c.a.CMP(arm64.X10, arm64.X6)
	c.a.BCond(arm64.HI, lCold)
	c.a.ADDShift(arm64.X11, arm64.X10, arm64.X10, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X11, arm64.X5, arm64.X11, arm64.ShiftLSL, 3) // X11 = &nodes[idx]
	c.a.LDP(arm64.X12, arm64.X13, arm64.X11, jitHNodeKey)
	c.a.CMPImm(arm64.X13, uint32(tagInt))
	c.a.BCond(arm64.NE, lHSNext)
	c.a.CMP(arm64.X12, arm64.X4)
	c.a.BCond(arm64.EQ, lHSFound)
	c.a.Bind(lHSNext)
	c.a.LDRSW(arm64.X12, arm64.X11, jitHNodeNext)
	c.a.CBZ(arm64.X12, lHSAbsent)
	c.a.ADD(arm64.X10, arm64.X10, arm64.X12)
	c.a.B(lHSWalk)

	c.a.Bind(lHSFound)
	lHSFoundNonNil := c.a.NewLabel()
	lHSTombstone := c.a.NewLabel()
	// A matching key with a nil value is absent for __newindex, even on revival.
	c.a.LDR(arm64.X12, arm64.X11, jitHNodeVal+jitValTag)
	c.a.CMPImm(arm64.X12, uint32(tagNil))
	c.a.BCond(arm64.EQ, lHSTombstone)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.NE, lHSFoundNonNil)
	c.a.MOVZ(arm64.X12, uint16(tagNil), 0)
	c.a.STP(arm64.XZR, arm64.X12, arm64.X11, jitHNodeVal)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+32)
	c.a.LDR(arm64.X14, a64Ctx, jitCtxNextDictGenPtr)
	c.a.LDR(arm64.X13, arm64.X14, 0)
	c.a.ADDImm(arm64.X13, arm64.X13, 1)
	c.a.STR(arm64.X13, arm64.X14, 0)
	c.a.STR(arm64.X13, arm64.X12, jitThashDictGen)
	c.a.B(lRetDone)
	c.a.Bind(lHSTombstone)
	c.a.LDRW(arm64.X12, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X12, lCold)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lRetDone)
	c.a.Bind(lHSFoundNonNil)
	lHSBarOK := c.a.NewLabel()
	lHSDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X12, valTag, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X12, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lHSBarOK)
	c.a.LDRB(arm64.X12, tblReg, jitTblMark)
	c.branchBitSet(arm64.X12, jitMarkBlackBit, lHSDoBar)
	c.a.Bind(lHSBarOK)
	c.a.STP(valBits, valTag, arm64.X11, jitHNodeVal)
	c.a.B(lRetDone)

	c.a.Bind(lHSAbsent)
	c.a.LDRW(arm64.X12, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X12, lCold)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lRetDone)
	lHSInsBarOK := c.a.NewLabel()
	lHSInsDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X12, valTag, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X12, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lHSInsBarOK)
	c.a.LDRB(arm64.X12, tblReg, jitTblMark)
	c.branchBitSet(arm64.X12, jitMarkBlackBit, lHSInsDoBar)
	c.a.Bind(lHSInsBarOK)

	// X9 = mp, X5 = &nodes[0], X6 = mask, X8 = mod, X4 = key
	c.a.ADDShift(arm64.X11, arm64.X9, arm64.X9, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X11, arm64.X5, arm64.X11, arm64.ShiftLSL, 3) // X11 = &nodes[mp]
	lHSCollide := c.a.NewLabel()
	c.a.LDR(arm64.X12, arm64.X11, jitHNodeVal+jitValTag)
	c.a.CMPImm(arm64.X12, uint32(tagNil))
	c.a.BCond(arm64.NE, lHSCollide)
	lHSNoBump := c.a.NewLabel()
	c.a.LDR(arm64.X12, arm64.X11, jitHNodeKey+jitValTag)
	c.a.CMPImm(arm64.X12, uint32(tagNil))
	c.a.BCond(arm64.EQ, lHSNoBump)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+32)
	c.a.LDR(arm64.X14, a64Ctx, jitCtxNextDictGenPtr)
	c.a.LDR(arm64.X13, arm64.X14, 0)
	c.a.ADDImm(arm64.X13, arm64.X13, 1)
	c.a.STR(arm64.X13, arm64.X14, 0)
	c.a.STR(arm64.X13, arm64.X12, jitThashDictGen)
	c.a.Bind(lHSNoBump)
	c.a.STP(arm64.X4, arm64.XZR, arm64.X11, jitHNodeKey)
	c.a.STP(valBits, valTag, arm64.X11, jitHNodeVal)
	c.a.B(lRetDone)

	// Brent collision (int colliding key only; non-int goes cold).
	c.a.Bind(lHSCollide)
	c.a.LDP(arm64.X12, arm64.X13, arm64.X11, jitHNodeKey)
	c.a.CMPImm(arm64.X13, uint32(tagInt))
	c.a.BCond(arm64.NE, lCold)
	c.a.LDR(arm64.X14, a64Ctx, jitCtxOptSpill+32) // X14 = *tableHash
	c.a.LDRW(arm64.X10, arm64.X14, jitThashLastfree)
	lHSFreeLoop := c.a.NewLabel()
	lHSNoFree := c.a.NewLabel()
	c.a.Bind(lHSFreeLoop)
	c.a.CBZ(arm64.X10, lHSNoFree)
	c.a.SUBWImm(arm64.X10, arm64.X10, 1)
	c.a.ADDShift(arm64.X15, arm64.X10, arm64.X10, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X15, arm64.X5, arm64.X15, arm64.ShiftLSL, 3) // X15 = &nodes[f]
	c.a.LDR(arm64.X13, arm64.X15, jitHNodeKey+jitValTag)
	c.a.CMPImm(arm64.X13, uint32(tagNil))
	c.a.BCond(arm64.NE, lHSFreeLoop)
	c.a.STRW(arm64.X10, arm64.X14, jitThashLastfree) // X10 = f

	// othern = uint64(nodes[mp].key.bits) % uint64(mod)
	c.a.UDIV(arm64.X13, arm64.X12, arm64.X8)
	c.a.MSUB(arm64.X13, arm64.X13, arm64.X8, arm64.X12) // X13 = othern
	lHSReloc := c.a.NewLabel()
	c.a.CMP(arm64.X13, arm64.X9)
	c.a.BCond(arm64.NE, lHSReloc)

	// othern == mp: chain free slot f right after mp.
	c.a.LDRSW(arm64.X12, arm64.X11, jitHNodeNext)
	lHSNoNext := c.a.NewLabel()
	c.a.CBZ(arm64.X12, lHSNoNext)
	c.a.ADD(arm64.X12, arm64.X12, arm64.X9)
	c.a.SUB(arm64.X12, arm64.X12, arm64.X10)
	c.a.STRW(arm64.X12, arm64.X15, jitHNodeNext)
	c.a.Bind(lHSNoNext)
	c.a.SUB(arm64.X12, arm64.X10, arm64.X9)
	c.a.STRW(arm64.X12, arm64.X11, jitHNodeNext)
	c.a.STP(arm64.X4, arm64.XZR, arm64.X15, jitHNodeKey)
	c.a.STP(valBits, valTag, arm64.X15, jitHNodeVal)
	c.a.B(lRetDone)

	// othern != mp: relocate nodes[mp] -> nodes[f] and place new key at mp.
	c.a.Bind(lHSReloc)
	lHSRelocWalk := c.a.NewLabel()
	lHSRelocFound := c.a.NewLabel()
	c.a.Bind(lHSRelocWalk)
	c.a.ADDShift(arm64.X8, arm64.X13, arm64.X13, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X8, arm64.X5, arm64.X8, arm64.ShiftLSL, 3) // X8 = &nodes[othern]
	c.a.LDRSW(arm64.X12, arm64.X8, jitHNodeNext)
	c.a.CBZ(arm64.X12, lCold)
	c.a.ADD(arm64.X12, arm64.X12, arm64.X13)
	c.a.CMP(arm64.X12, arm64.X9)
	c.a.BCond(arm64.EQ, lHSRelocFound)
	c.a.MOV(arm64.X13, arm64.X12)
	c.a.B(lHSRelocWalk)
	c.a.Bind(lHSRelocFound)
	c.a.SUB(arm64.X12, arm64.X10, arm64.X13)
	c.a.STRW(arm64.X12, arm64.X8, jitHNodeNext)
	for off := int32(0); off < jitHNodeSize; off += 8 {
		c.a.LDR(arm64.X12, arm64.X11, off)
		c.a.STR(arm64.X12, arm64.X15, off)
	}
	lHSRelocNoNext := c.a.NewLabel()
	c.a.LDRSW(arm64.X12, arm64.X11, jitHNodeNext)
	c.a.CBZ(arm64.X12, lHSRelocNoNext)
	c.a.ADD(arm64.X12, arm64.X12, arm64.X9)
	c.a.SUB(arm64.X12, arm64.X12, arm64.X10)
	c.a.STRW(arm64.X12, arm64.X15, jitHNodeNext)
	c.a.STRW(arm64.XZR, arm64.X11, jitHNodeNext)
	c.a.Bind(lHSRelocNoNext)
	c.a.STP(arm64.X4, arm64.XZR, arm64.X11, jitHNodeKey)
	c.a.STP(valBits, valTag, arm64.X11, jitHNodeVal)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxNextDictGenPtr)
	c.a.LDR(arm64.X13, arm64.X12, 0)
	c.a.ADDImm(arm64.X13, arm64.X13, 1)
	c.a.STR(arm64.X13, arm64.X12, 0)
	c.a.STR(arm64.X13, arm64.X14, jitThashDictGen)
	c.a.B(lRetDone)

	c.a.Bind(lHSNoFree)
	c.a.STRW(arm64.XZR, arm64.X14, jitThashLastfree)
	c.a.B(lCold)

	c.a.Bind(lSpDoBar)
	c.a.STR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.STR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
	c.a.BLR(arm64.X16)
	c.a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.LDR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.LDR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.B(lSpBarrierOK)

	c.a.Bind(lAppGenDoBar)
	c.a.STR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.STR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
	c.a.BLR(arm64.X16)
	c.a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.LDR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.LDR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.B(lAppGenBarrierOK)

	c.a.Bind(lHSDoBar)
	c.a.STR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.STR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
	c.a.BLR(arm64.X16)
	c.a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.LDR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.LDR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.B(lHSBarOK)

	c.a.Bind(lHSInsDoBar)
	c.a.STR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.STR(arm64.X5, a64Ctx, jitCtxOptSpill+72)
	c.a.STR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.STR(arm64.X8, a64Ctx, jitCtxOptSpill+88)
	c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
	c.a.BLR(arm64.X16)
	c.a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	c.a.LDR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxOptSpill+72)
	c.a.LDR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxOptSpill+88)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+40)
	c.a.B(lHSInsBarOK)

	// lGrowArr: inline exact-append 2x slab growth for arrInt/arrFloat/arrBool/arrGeneric
	// when oldBytes in {16,32,64,128,256,512,1024} (newBytes <= 2048).
	// Entry: X0=valBits, X1=valTag, X2=*Table, X3=idx (==arrLen==arrCap>0).
	c.a.Bind(lGrowArr)
	c.a.LDRW(arm64.X5, tblReg, jitTblMetaRef)
	c.a.CBNZ(arm64.X5, lCold)
	c.a.LDRB(arm64.X6, tblReg, jitTblArrKind)
	lGAFloat := c.a.NewLabel()
	lGABool := c.a.NewLabel()
	lGAGen := c.a.NewLabel()
	lGATypeOK := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, uint32(arrInt))
	c.a.BCond(arm64.NE, lGAFloat)
	c.a.CBNZ(valTag, lCold)
	c.a.LSLImm(arm64.X12, idxReg, 3)
	c.a.B(lGATypeOK)
	c.a.Bind(lGAFloat)
	c.a.CMPImm(arm64.X6, uint32(arrFloat))
	c.a.BCond(arm64.NE, lGABool)
	c.a.CMPImm(valTag, uint32(tagFloat))
	c.a.BCond(arm64.NE, lCold)
	c.a.LSLImm(arm64.X12, idxReg, 3)
	c.a.B(lGATypeOK)
	c.a.Bind(lGABool)
	c.a.CMPImm(arm64.X6, uint32(arrBool))
	c.a.BCond(arm64.NE, lGAGen)
	c.a.SUBImm(arm64.X7, valTag, uint32(tagFalse))
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.HI, lCold)
	c.a.MOV(arm64.X12, idxReg)
	c.a.B(lGATypeOK)
	c.a.Bind(lGAGen)
	c.a.CMPImm(arm64.X6, uint32(arrGeneric))
	c.a.BCond(arm64.NE, lCold)
	c.a.CMPImm(valTag, uint32(tagNil))
	c.a.BCond(arm64.EQ, lCold)
	c.a.LSLImm(arm64.X12, idxReg, 4)

	c.a.Bind(lGATypeOK)
	// Inline arrays must spill via Go's growTableArr rather than freeing t.self+6.
	c.a.LDRB(arm64.X13, tblReg, jitTblExtraFlags)
	c.a.TBNZ(arm64.X13, jitTblExtraInlineArrBit, lCold)
	// X12 = oldBytes; check oldRef non-null and small.
	c.a.LDRW(arm64.X13, tblReg, jitTblArrRef)
	c.a.CBZ(arm64.X13, lCold)
	c.a.TBNZ(arm64.X13, jitArenaLargeBit, lCold)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X5, lCold)

	c.a.STR(valBits, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(valTag, a64Ctx, jitCtxOptSpill+8)
	c.a.STR(tblReg, a64Ctx, jitCtxOptSpill+16)
	c.a.STR(idxReg, a64Ctx, jitCtxOptSpill+24)
	c.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+32) // oldRef
	c.a.STR(arm64.X12, a64Ctx, jitCtxOptSpill+40) // oldBytes
	c.a.STR(arm64.X6, a64Ctx, jitCtxOptSpill+56)  // arrKind

	// Compute oldMeta in X10; verify inAvail != 0 && liveCount > 1.
	c.a.LSRImm(arm64.X14, arm64.X13, uint8(jitArenaWordBits))
	c.a.MOVZ(arm64.X8, uint16(arena.JITPageMetaSize), 0)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxPageMeta)
	c.a.MUL(arm64.X9, arm64.X14, arm64.X8)
	c.a.ADD(arm64.X10, arm64.X10, arm64.X9)
	c.a.LDRB(arm64.X9, arm64.X10, arena.JITOffMetaInAvail)
	c.a.CBZ(arm64.X9, lCold)
	c.a.LDRH(arm64.X9, arm64.X10, arena.JITOffMetaLiveCount)
	c.a.CMPImm(arm64.X9, 1)
	c.a.BCond(arm64.LS, lCold)

	// Check GC debt budget for newBytes = oldBytes * 2 before allocating.
	c.a.LDR(arm64.X3, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X8, arm64.X3, arena.JITOffCollectorDebtThresh)
	c.a.SUB(arm64.X8, arm64.X8, arm64.X12)
	c.a.SUB(arm64.X8, arm64.X8, arm64.X12)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LE, lCold)

	c.a.MOV(arm64.X2, arm64.X5) // X2 = arenaPtr, X3 = collectorPtr
	c.a.LDRB(arm64.X15, arm64.X10, arena.JITOffMetaClass)
	lGAAfterAlloc := c.a.NewLabel()
	growSizes := []int{16, 32, 64, 128, 256, 512, 1024}
	for _, sz := range growSizes {
		oldCls, oldNeed, _, oldWordsInv := arena.ClassInfo(sz)
		newCls, newNeed, newWords, newWordsInv := arena.ClassInfo(sz * 2)
		if oldNeed != sz || newNeed != sz*2 {
			continue
		}
		lNextSz := c.a.NewLabel()
		c.a.CMPImm(arm64.X12, uint32(sz))
		c.a.BCond(arm64.NE, lNextSz)
		c.a.CMPImm(arm64.X15, uint32(oldCls))
		c.a.BCond(arm64.NE, lCold)
		c.a.MOVImm32(arm64.X9, oldWordsInv)
		c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+48)
		c.emitRawAllocInline(lCold, newCls, newNeed, newWords, newWordsInv) // X0=newRef, X7=newPtr
		c.a.B(lGAAfterAlloc)
		c.a.Bind(lNextSz)
	}
	c.a.B(lCold)

	c.a.Bind(lGAAfterAlloc)
	c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+64) // newRef
	c.a.STR(arm64.X7, a64Ctx, jitCtxOptSpill+72) // newPtr

	// Copy oldBytes (multiple of 8) from oldPtr to newPtr.
	c.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+32) // oldRef
	c.emitResolveSmall(arm64.X13, arm64.X2, arm64.X4)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+40) // oldBytes
	c.a.LSRImm(arm64.X5, arm64.X12, 3)
	c.a.MOV(arm64.X6, arm64.X2) // src cursor
	c.a.MOV(arm64.X8, arm64.X7) // dst cursor
	lGACopy := c.a.NewLabel()
	c.a.Bind(lGACopy)
	c.a.LDR(arm64.X9, arm64.X6, 0)
	c.a.STR(arm64.X9, arm64.X8, 0)
	c.a.ADDImm(arm64.X6, arm64.X6, 8)
	c.a.ADDImm(arm64.X8, arm64.X8, 8)
	c.a.SUBSImm(arm64.X5, arm64.X5, 1)
	c.a.BCond(arm64.NE, lGACopy)

	// Free oldRef back into oldMeta.freeHead (guaranteed inAvail!=0 && liveCount>1).
	c.a.LSRImm(arm64.X14, arm64.X13, uint8(jitArenaWordBits))
	c.a.MOVZ(arm64.X8, uint16(arena.JITPageMetaSize), 0)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxPageMeta)
	c.a.MUL(arm64.X9, arm64.X14, arm64.X8)
	c.a.ADD(arm64.X10, arm64.X10, arm64.X9)
	c.a.ANDImm(arm64.X8, arm64.X13, uint64(jitArenaWordMask))
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+48) // oldWordsInv
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X11, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X14, 1, 0)
	c.a.LSL(arm64.X14, arm64.X14, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X10, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X11, true)
	c.a.BIC(arm64.X9, arm64.X9, arm64.X14)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X11, true)
	c.a.LDRH(arm64.X9, arm64.X10, arena.JITOffMetaLiveCount)
	c.a.SUBImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X10, arena.JITOffMetaLiveCount)
	c.a.LDRW(arm64.X9, arm64.X10, arena.JITOffMetaFreeHead)
	c.a.STRW(arm64.X9, arm64.X2, 0)
	c.a.STRW(arm64.X13, arm64.X10, arena.JITOffMetaFreeHead)

	// Update Arena, Ledger, Collector accounting for freed oldBytes.
	c.a.LDR(arm64.X5, a64Ctx, jitCtxArenaPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffArenaAllocBytes)
	c.a.SUB(arm64.X9, arm64.X9, arm64.X12)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffArenaAllocBytes)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffArenaLiveObjects)
	c.a.SUBImm(arm64.X9, arm64.X9, 1)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffArenaLiveObjects)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxLedgerPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.SUBS(arm64.X9, arm64.X9, arm64.X12)
	c.a.CSEL(arm64.X9, arm64.X9, arm64.XZR, arm64.HS)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffCollectorDebt)
	c.a.SUB(arm64.X9, arm64.X9, arm64.X12)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffCollectorDebt)

	// Write new element at idx, update Table header, and run BarrierBack if needed.
	c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+16) // tblPtr
	c.a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill+24) // idx
	c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+0)  // valBits
	c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+8)  // valTag
	c.a.LDR(arm64.X7, a64Ctx, jitCtxOptSpill+72) // newPtr
	c.a.LDR(arm64.X6, a64Ctx, jitCtxOptSpill+56) // arrKind
	c.a.LDR(arm64.X8, a64Ctx, jitCtxOptSpill+64) // newRef
	c.a.STRW(arm64.X8, arm64.X2, jitTblArrRef)
	c.a.ADDWImm(arm64.X9, arm64.X3, 1)
	c.a.STRW(arm64.X9, arm64.X2, jitTblArrLen)
	c.a.LSLImm(arm64.X9, arm64.X3, 1)
	c.a.STRW(arm64.X9, arm64.X2, jitTblArrCap)
	lGAStBool := c.a.NewLabel()
	lGAStGen := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, uint32(arrBool))
	c.a.BCond(arm64.EQ, lGAStBool)
	c.a.CMPImm(arm64.X6, uint32(arrGeneric))
	c.a.BCond(arm64.EQ, lGAStGen)
	c.a.STRReg(arm64.X0, arm64.X7, arm64.X3, true)
	c.a.B(lRetDone)
	c.a.Bind(lGAStBool)
	c.a.SUBImm(arm64.X1, arm64.X1, uint32(tagFalse))
	c.a.STRBReg(arm64.X1, arm64.X7, arm64.X3)
	c.a.B(lRetDone)
	c.a.Bind(lGAStGen)
	c.a.ADDShift(arm64.X7, arm64.X7, arm64.X3, arm64.ShiftLSL, 4)
	c.a.STP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.SUBImm(arm64.X9, arm64.X1, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X9, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lRetDone)
	c.a.LDRB(arm64.X9, arm64.X2, jitTblMark)
	c.a.TBZ(arm64.X9, jitMarkBlackBit, lRetDone)
	c.a.STR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
	c.a.BLR(arm64.X16)
	c.a.LDR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	c.a.B(lRetDone)
}

func (c *a64Baseline) emitSetI(ipc int, w bytecode.Instruction) {
	key := w.B()
	if key == 0 {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(w.A(), arm64.X8, arm64.X9)
	c.a.CMPImm(arm64.X9, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X8, arm64.X2, arm64.X4) // X2 = *Table
	c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
	c.a.MOVZ(arm64.X3, uint16(key-1), 0)
	c.emitTableSetIdx(ipc, false)
}

func (c *a64Baseline) emitSetTable(ipc int, w bytecode.Instruction) {
	c.loadReg(w.A(), arm64.X8, arm64.X9)
	c.a.CMPImm(arm64.X9, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	lKeyOK := c.a.NewLabel()
	lFloatKey := c.a.NewLabel()
	c.loadReg(w.B(), arm64.X3, arm64.X4)
	c.a.CBNZ(arm64.X4, lFloatKey)
	c.a.Bind(lKeyOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lFloatKey)
		c.a.CMPImm(arm64.X4, uint32(tagFloat))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.FMOVToF(arm64.D0, arm64.X3)
		c.a.FCVTZS(arm64.X3, arm64.D0)
		c.a.MOVImm64(arm64.X4, math.MaxInt64)
		c.a.CMP(arm64.X3, arm64.X4)
		c.a.BCond(arm64.EQ, c.cold(ipc))
		c.a.SCVTF(arm64.D1, arm64.X3)
		c.a.FCMP(arm64.D0, arm64.D1)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.B(lKeyOK)
	})
	c.emitResolveSmall(arm64.X8, arm64.X2, arm64.X4)
	c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
	c.a.SUBImm(arm64.X3, arm64.X3, 1)
	c.emitTableSetIdx(ipc, true)
}

func (c *a64Baseline) emitSetList(ipc int, w bytecode.Instruction) {
	n := w.VB()
	if n <= 0 || w.K() {
		c.a.B(c.cold(ipc))
		return
	}
	a := w.A()
	last := w.VC()
	if a+n >= int(c.bp.maxStack) {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(a, arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3) // X2 = *Table
	c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
	c.branchBitSet(arm64.X3, jitTblFlagIsProtoBit, c.cold(ipc))
	c.branchBitSet(arm64.X3, jitTblFlagHashBit, c.cold(ipc))
	c.a.LDRB(arm64.X3, arm64.X2, jitTblArrKind)
	c.a.CMPImm(arm64.X3, uint32(arrGeneric))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X3, arm64.X2, jitTblArrRef)
	c.a.CBZ(arm64.X3, c.cold(ipc))
	c.a.LDRW(arm64.X4, arm64.X2, jitTblArrCap)
	c.a.MOVImm64(arm64.X5, uint64(last+n))
	c.a.CMP(arm64.X4, arm64.X5)
	c.a.BCond(arm64.LO, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X2, jitTblArrLen)
	if last > 0 {
		c.a.MOVImm64(arm64.X5, uint64(last))
		c.a.CMP(arm64.X6, arm64.X5)
		c.a.BCond(arm64.LO, c.cold(ipc))
	}
	c.a.LDRB(arm64.X4, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X4, jitMarkBlackBit, c.cold(ipc))

	c.emitResolveFast(arm64.X3, arm64.X4, arm64.X5) // X4 = arr base
	if last > 0 {
		c.a.MOVImm64(arm64.X5, uint64(last*16))
		c.a.ADD(arm64.X4, arm64.X4, arm64.X5)
	}
	// A complete first batch can use the existing buffer as a float array.
	// Validate every tag before changing either the payload or the layout.
	end := c.a.NewLabel()
	if last == 0 {
		generic := c.a.NewLabel()
		c.a.CBNZ(arm64.X6, generic)
		c.a.LDRW(arm64.X5, arm64.X2, jitTblArrCap)
		c.a.CMPImm(arm64.X5, uint32(n))
		c.a.BCond(arm64.NE, generic)
		c.a.LDRW(arm64.X5, arm64.X2, jitTblMetaRef)
		c.a.CBNZ(arm64.X5, generic)
		c.a.LDRB(arm64.X5, arm64.X2, jitTblExtraFlags)
		c.a.ANDImm(arm64.X5, arm64.X5, ^uint64(1<<jitTblExtraInlineArrBit))
		c.a.CBNZ(arm64.X5, generic)
		c.a.LDR(arm64.X5, a64Ctx, jitCtxArenaPtr)
		c.a.CBZ(arm64.X5, generic)
		for i := range n {
			c.a.LDR(arm64.X1, a64Regs, int32((a+1+i)*16+8))
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, generic)
		}
		for i := range n {
			c.a.LDR(arm64.X0, a64Regs, int32((a+1+i)*16))
			c.a.STR(arm64.X0, arm64.X4, int32(i*8))
		}
		c.a.MOVImm64(arm64.X5, uint64(arrFloat))
		c.a.STRB(arm64.X5, arm64.X2, jitTblArrKind)
		c.a.LDRB(arm64.X5, arm64.X2, jitTblFlags)
		c.a.ANDImm(arm64.X5, arm64.X5, ^uint64(1<<jitTblFlagMayHaveNilBit))
		c.a.STRB(arm64.X5, arm64.X2, jitTblFlags)
		c.a.MOVImm64(arm64.X6, uint64(n))
		c.a.B(end)
		c.a.Bind(generic)
	}
	var baseOff int32
	for i := 0; i < n; i++ {
		c.loadReg(a+1+i, arm64.X0, arm64.X1)
		off := int32(i*16) - baseOff
		if off > 504 {
			c.a.ADDImm(arm64.X4, arm64.X4, uint32(off))
			baseOff += off
			off = 0
		}
		c.a.STP(arm64.X0, arm64.X1, arm64.X4, off)
		lSkip := c.a.NewLabel()
		lNonNil := c.a.NewLabel()
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, lNonNil)
		c.a.LDRB(arm64.X5, arm64.X2, jitTblFlags)
		c.a.ORRImm(arm64.X5, arm64.X5, 1<<jitTblFlagMayHaveNilBit)
		c.a.STRB(arm64.X5, arm64.X2, jitTblFlags)
		c.a.B(lSkip)
		c.a.Bind(lNonNil)
		c.a.MOVImm64(arm64.X5, uint64(last+i+1))
		c.a.CMP(arm64.X5, arm64.X6)
		c.a.CSEL(arm64.X6, arm64.X5, arm64.X6, arm64.HI)
		c.a.Bind(lSkip)
	}
	c.a.Bind(end)
	c.a.STRW(arm64.X6, arm64.X2, jitTblArrLen)
	var lSkipTop arm64.Label
	if c.hasSelfCall {
		lSkipTop = c.a.NewLabel()
		c.a.LDR(arm64.X0, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X0, lSkipTop)
	}
	c.a.LDR(arm64.X0, a64Ctx, jitCtxBase)
	c.a.ADDImm(arm64.X0, arm64.X0, uint32(c.bp.maxStack))
	c.a.LDR(arm64.X1, a64Ctx, jitCtxTh)
	c.a.STR(arm64.X0, arm64.X1, jitThTop)
	if c.hasSelfCall {
		c.a.Bind(lSkipTop)
	}
}

// emitSlabAllocInline allocates one GC slab slot from an active page matching
// (cls, need, words, wordsInv), links it onto c.allgc with currentWhite, and
// updates arena/ledger/collector accounting. Never unlinks a page.
// Entry: X2 = *arena.Arena, X3 = *arena.Collector (caller checked arenaPtr != 0 and debt).
// Exit:  X0 = ref, X7 = objPtr. Preserves X2, X3. Clobbers X5, X8, X9, X10, X11, X14.
// emitRawAllocInline allocates a raw noscan slab slot (no GC header or allGC link).
// Inputs: X2 = arenaPtr, X3 = collectorPtr. Outputs: X0 = ref, X7 = ptr.
func (c *a64Baseline) emitRawAllocInline(failLbl arm64.Label, cls uint8, need int, words uint16, wordsInv uint32) {
	c.a.LDRW(arm64.X14, arm64.X2, arena.JITOffArenaClassAvail+int32(cls)*4)
	c.a.CBZ(arm64.X14, failLbl)
	c.a.MOVZ(arm64.X8, uint16(arena.JITPageMetaSize), 0)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxPageMeta)
	c.a.MUL(arm64.X9, arm64.X14, arm64.X8)
	c.a.ADD(arm64.X5, arm64.X5, arm64.X9) // X5 = meta

	lBump := c.a.NewLabel()
	lGotSlot := c.a.NewLabel()
	c.a.LDRW(arm64.X0, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X0, lBump)

	c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X8)
	c.a.LDRW(arm64.X9, arm64.X7, 0)
	lFreeOK := c.a.NewLabel()
	c.a.CBNZ(arm64.X9, lFreeOK)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.ADDImm(arm64.X8, arm64.X8, uint32(words))
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.CMPW(arm64.X8, arm64.X10)
	c.a.BCond(arm64.HI, failLbl)
	c.a.Bind(lFreeOK)
	c.a.STRW(arm64.X9, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.ANDImm(arm64.X8, arm64.X0, uint64(jitArenaWordMask))
	c.a.B(lGotSlot)

	c.a.Bind(lBump)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(words*2))
	c.a.CMPW(arm64.X9, arm64.X10)
	c.a.BCond(arm64.HI, failLbl)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(words))
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LSLImm(arm64.X0, arm64.X14, uint8(jitArenaWordBits))
	c.a.ORR(arm64.X0, arm64.X0, arm64.X8)
	c.a.LDRReg(arm64.X7, a64PagePtrs, arm64.X14, true)
	c.a.ADDShift(arm64.X7, arm64.X7, arm64.X8, arm64.ShiftLSL, 3)

	c.a.Bind(lGotSlot)
	c.a.MOVImm32(arm64.X9, wordsInv)
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X10, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X11, 1, 0)
	c.a.LSL(arm64.X11, arm64.X11, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X5, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.ORR(arm64.X9, arm64.X9, arm64.X11)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)

	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(need))
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxLedgerPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(need))
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(need))
	c.a.STR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
}

// emitUnlinkHeadAvailImm unlinks an exhausted head page (meta) of arena.gcClassAvail[cls]
// assuming nextReg = meta.nextAvail (may be 0) and meta.prevAvail == 0.
// Preserves meta, arenaReg, nextReg; clobbers tmp1, tmp2.
func (c *a64Baseline) emitUnlinkHeadAvailImm(cls uint8, meta, arenaReg, nextReg, tmp1, tmp2 arm64.Reg) {
	c.a.STRW(nextReg, arenaReg, arena.JITOffArenaGCClassAvail+int32(cls)*4)
	lNoNext := c.a.NewLabel()
	c.a.CBZ(nextReg, lNoNext)
	c.a.MOVZ(tmp1, uint16(arena.JITPageMetaSize), 0)
	c.a.MUL(tmp1, nextReg, tmp1)
	c.a.LDR(tmp2, a64Ctx, jitCtxPageMeta)
	c.a.ADD(tmp1, tmp1, tmp2)
	c.a.STRW(arm64.XZR, tmp1, arena.JITOffMetaPrevAvail)
	c.a.Bind(lNoNext)
	c.a.STRW(arm64.XZR, meta, arena.JITOffMetaNextAvail)
	c.a.STRB(arm64.XZR, meta, arena.JITOffMetaInAvail)
}

func (c *a64Baseline) emitSlabAllocHelperBody(lFail arm64.Label, cls uint8, need int, words uint16, wordsInv uint32, kind uint8, hasWorkLink bool) {
	c.a.LDRW(arm64.X14, arm64.X2, arena.JITOffArenaGCClassAvail+int32(cls)*4)
	c.a.CBZ(arm64.X14, lFail)
	c.a.MOVZ(arm64.X8, uint16(arena.JITPageMetaSize), 0)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxPageMeta)
	c.a.MUL(arm64.X9, arm64.X14, arm64.X8)
	c.a.ADD(arm64.X5, arm64.X5, arm64.X9) // X5 = meta

	lBump := c.a.NewLabel()
	lGotSlot := c.a.NewLabel()
	c.a.LDRW(arm64.X0, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X0, lBump)

	c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X8)
	c.a.LDRW(arm64.X9, arm64.X7, 0)
	lFreeOK := c.a.NewLabel()
	c.a.CBNZ(arm64.X9, lFreeOK)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.ADDImm(arm64.X8, arm64.X8, uint32(words))
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.CMPW(arm64.X8, arm64.X10)
	c.a.BCond(arm64.LS, lFreeOK)
	// Exhausted head page: unlink inline (handles nextAvail == 0).
	c.a.LDRW(arm64.X10, arm64.X5, arena.JITOffMetaNextAvail)
	c.emitUnlinkHeadAvailImm(cls, arm64.X5, arm64.X2, arm64.X10, arm64.X11, arm64.X15)
	c.a.Bind(lFreeOK)
	c.a.STRW(arm64.X9, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.ANDImm(arm64.X8, arm64.X0, uint64(jitArenaWordMask))
	c.a.B(lGotSlot)

	c.a.Bind(lBump)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(words*2))
	lBumpOK := c.a.NewLabel()
	c.a.CMPW(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lBumpOK)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(words))
	c.a.CMPW(arm64.X9, arm64.X10)
	c.a.BCond(arm64.HI, lFail)
	c.a.LDRW(arm64.X10, arm64.X5, arena.JITOffMetaNextAvail)
	c.emitUnlinkHeadAvailImm(cls, arm64.X5, arm64.X2, arm64.X10, arm64.X11, arm64.X15)
	c.a.Bind(lBumpOK)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(words))
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LSLImm(arm64.X0, arm64.X14, uint8(jitArenaWordBits))
	c.a.ORR(arm64.X0, arm64.X0, arm64.X8)
	c.a.LDRReg(arm64.X7, a64PagePtrs, arm64.X14, true)
	c.a.ADDShift(arm64.X7, arm64.X7, arm64.X8, arm64.ShiftLSL, 3)

	c.a.Bind(lGotSlot)
	c.a.MOVImm32(arm64.X9, wordsInv)
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X10, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X11, 1, 0)
	c.a.LSL(arm64.X11, arm64.X11, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X5, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.ORR(arm64.X9, arm64.X9, arm64.X11)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)

	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(need))
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxLedgerPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(need))
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(need))
	c.a.STR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)

	c.a.LDRB(arm64.X8, arm64.X3, arena.JITOffCollectorCurrentWhite)
	c.a.ANDImm(arm64.X8, arm64.X8, uint64(jitMarkWhiteBits))
	c.a.STRW(arm64.XZR, arm64.X7, arena.JITOffGCHdrNext)
	c.a.MOVZ(arm64.X9, uint16(kind), 0)
	c.a.STRB(arm64.X9, arm64.X7, arena.JITOffGCHdrKind)
	c.a.STRB(arm64.X8, arm64.X7, arena.JITOffGCHdrMark)
	c.a.MOVZ(arm64.X9, uint16(cls), 0)
	c.a.STRB(arm64.X9, arm64.X7, arena.JITOffGCHdrClass)
	c.a.STRB(arm64.XZR, arm64.X7, arena.JITOffGCHdrFlags)
	if hasWorkLink {
		c.a.STRW(arm64.XZR, arm64.X7, arena.JITOffWorkLink)
	}
}

// emitFindOpenUpvalHelper finds or allocates an open Upvalue for targetStackIdx.
// Entry: X2=*arena.Arena, X3=*arena.Collector, X12=targetStackIdx.
// Exit: X0=uvRef (0 on slab-full/cold); preserves X2 and X3.
func (c *a64Baseline) emitFindOpenUpvalHelper() {
	uvCls, uvNeed, uvWords, uvWordsInv := arena.ClassInfo(int(jitUvSize))
	lWalk := c.a.NewLabel()
	lCreate := c.a.NewLabel()
	lGotUv := c.a.NewLabel()
	lFail := c.a.NewLabel()

	c.a.LDR(arm64.X13, a64Ctx, jitCtxTh)
	c.a.MOVZ(arm64.X15, 0, 0) // prevRef = 0
	c.a.LDRW(arm64.X16, arm64.X13, jitThOpenUpval)
	c.a.Bind(lWalk)
	c.a.CBZ(arm64.X16, lCreate)
	c.emitResolveSmall(arm64.X16, arm64.X7, arm64.X8)
	c.a.LDRW(arm64.X8, arm64.X7, jitUvStackIdx)
	c.a.CMPW(arm64.X8, arm64.X12)
	c.a.BCond(arm64.LT, lCreate)
	c.a.MOV(arm64.X0, arm64.X16)
	c.a.BCond(arm64.EQ, lGotUv)
	c.a.MOV(arm64.X15, arm64.X16)
	c.a.LDRW(arm64.X16, arm64.X7, jitUvClosed)
	c.a.B(lWalk)

	c.a.Bind(lCreate)
	lTwupsOK := c.a.NewLabel()
	c.a.LDRW(arm64.X8, arm64.X13, jitThTwups)
	c.a.LDRW(arm64.X9, a64Ctx, jitCtxThSelf)
	c.a.CMPW(arm64.X8, arm64.X9)
	c.a.BCond(arm64.NE, lTwupsOK)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTwupsPtr)
	c.a.CBZ(arm64.X8, lFail)
	c.a.LDRW(arm64.X10, arm64.X8, 0)
	c.a.STRW(arm64.X10, arm64.X13, jitThTwups)
	c.a.STRW(arm64.X9, arm64.X8, 0)
	c.a.Bind(lTwupsOK)
	c.a.STRW(arm64.X15, a64Ctx, jitCtxOptSpill+8*8)
	c.a.STRW(arm64.X16, a64Ctx, jitCtxOptSpill+9*8)
	c.a.STRW(arm64.X12, a64Ctx, jitCtxOptSpill+10*8)
	c.emitSlabAllocHelperBody(lFail, uvCls, uvNeed, uvWords, uvWordsInv, gcKindUpvalue, false)
	// X0 = uvRef, X7 = uvPtr.
	c.a.STRW(arm64.X0, arm64.X7, jitUvSelf)
	c.a.LDRW(arm64.X8, a64Ctx, jitCtxThSelf)
	c.a.STRW(arm64.X8, arm64.X7, jitUvOwnerRef)
	c.a.STR(arm64.XZR, arm64.X7, jitUvID)
	c.a.LDRW(arm64.X8, a64Ctx, jitCtxOptSpill+10*8)
	c.a.STRW(arm64.X8, arm64.X7, jitUvStackIdx)
	c.a.LDRW(arm64.X16, a64Ctx, jitCtxOptSpill+9*8)
	c.a.LDRW(arm64.X15, a64Ctx, jitCtxOptSpill+8*8)
	c.a.STP(arm64.X16, arm64.X15, arm64.X7, jitUvClosed)
	lNoNext := c.a.NewLabel()
	c.a.CBZ(arm64.X16, lNoNext)
	c.emitResolveSmall(arm64.X16, arm64.X7, arm64.X8)
	c.a.STR(arm64.X0, arm64.X7, jitUvClosed+8)
	c.a.Bind(lNoNext)
	lHasPrev := c.a.NewLabel()
	c.a.CBNZ(arm64.X15, lHasPrev)
	c.a.LDR(arm64.X13, a64Ctx, jitCtxTh)
	c.a.STRW(arm64.X0, arm64.X13, jitThOpenUpval)
	c.a.RET()
	c.a.Bind(lHasPrev)
	c.emitResolveSmall(arm64.X15, arm64.X7, arm64.X8)
	c.a.STR(arm64.X0, arm64.X7, jitUvClosed)
	c.a.Bind(lGotUv)
	c.a.RET()

	c.a.Bind(lFail)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.RET()
}

// emitAllocClosureHelper allocates a white Closure slab slot for any inline closure class.
// Entry: X2=*arena.Arena, X3=*arena.Collector, X1=clCls.
// Exit: X0=clRef (0 on slab-full/cold), X7=clPtr; preserves X2 and X3.
func (c *a64Baseline) emitAllocClosureHelper() {
	type clClassDesc struct {
		cls      uint8
		need     int
		words    uint16
		wordsInv uint32
		lbl      arm64.Label
	}
	var classes []clClassDesc
	seen := make(map[uint8]bool, 4)
	for n := 0; n <= jitClosureInlineRefs; n++ {
		sz, _ := closureStorage(n)
		cls, need, words, wordsInv := arena.ClassInfo(sz)
		if !seen[cls] {
			seen[cls] = true
			classes = append(classes, clClassDesc{cls: cls, need: need, words: words, wordsInv: wordsInv, lbl: c.a.NewLabel()})
		}
	}
	lFail := c.a.NewLabel()
	for _, cd := range classes {
		c.a.CMPImm(arm64.X1, uint32(cd.cls))
		c.a.BCond(arm64.EQ, cd.lbl)
	}
	c.a.B(lFail)
	for _, cd := range classes {
		c.a.Bind(cd.lbl)
		c.emitSlabAllocHelperBody(lFail, cd.cls, cd.need, cd.words, cd.wordsInv, gcKindClosure, true)
		c.a.RET()
	}
	c.a.Bind(lFail)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.RET()
}

func (c *a64Baseline) emitClosure(ipc int, w bytecode.Instruction) {
	bx := w.Bx()
	if bx >= len(c.bp.proto.Protos) || bx >= len(c.bp.sub) {
		c.a.B(c.cold(ipc))
		return
	}
	sub := c.bp.proto.Protos[bx]
	nUpvals := len(sub.Upvalues)
	if nUpvals > jitClosureInlineRefs {
		c.a.B(c.cold(ipc))
		return
	}
	clSize, _ := closureStorage(nUpvals)
	clCls, _, _, _ := arena.ClassInfo(clSize)

	c.a.LDR(arm64.X2, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X2, c.cold(ipc))
	c.a.LDR(arm64.X3, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X8, arm64.X3, arena.JITOffCollectorDebtThresh)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X9, arm64.X8)
	c.a.BCond(arm64.GE, c.cold(ipc))

	hasInStack := false
	for _, ud := range sub.Upvalues {
		if ud.InStack != 0 {
			hasInStack = true
			break
		}
	}
	if hasInStack {
		c.emitSyncFastRec()
	}
	for i, ud := range sub.Upvalues {
		if ud.InStack == 0 {
			if nUpvals == 1 {
				// Read after the non-collecting slab allocation, avoiding a spill.
				continue
			}
			c.a.LDRW(arm64.X0, a64ClUpvals, int32(ud.Idx)*4)
			c.a.STRW(arm64.X0, a64Ctx, jitCtxOptSpill+int32(i*8))
			continue
		}
		c.a.LDR(arm64.X12, a64Ctx, jitCtxBase)
		if ud.Idx > 0 {
			c.a.ADDImm(arm64.X12, arm64.X12, uint32(ud.Idx))
		}
		c.loadClosureHelper(arm64.X16, jitCtxHelperFindUpval)
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X0, c.cold(ipc))
		c.a.STRW(arm64.X0, a64Ctx, jitCtxOptSpill+int32(i*8))
	}

	c.a.MOVZ(arm64.X1, uint16(clCls), 0)
	c.loadClosureHelper(arm64.X16, jitCtxHelperAllocClosure)
	c.a.BLR(arm64.X16)
	c.a.CBZ(arm64.X0, c.cold(ipc))
	c.a.STRW(arm64.X0, arm64.X7, jitClSelf)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxCurBP)
	c.a.LDR(arm64.X8, arm64.X8, jitBPSub)
	c.a.LDRW(arm64.X9, arm64.X8, int32(bx*4))
	c.a.STRW(arm64.X9, arm64.X7, jitClProtoRef)
	c.emitResolveSmall(arm64.X9, arm64.X10, arm64.X8)
	c.a.LDRW(arm64.X9, arm64.X10, jitAPProtoIdx)
	c.a.STRW(arm64.X9, arm64.X7, jitClProtoIdx)
	if nUpvals == 0 {
		c.a.STRW(arm64.XZR, arm64.X7, jitClUpvalsRef)
		c.a.STRW(arm64.XZR, arm64.X7, jitClNUpvals)
	} else if nUpvals == 1 {
		// A single reference borrows Upvalue.self, including after a join.
		if ud := sub.Upvalues[0]; ud.InStack == 0 {
			c.a.LDRW(arm64.X9, a64ClUpvals, int32(ud.Idx)*4)
		} else {
			c.a.LDRW(arm64.X9, a64Ctx, jitCtxOptSpill)
		}
		c.a.ADDImm(arm64.X9, arm64.X9, uint32(borrowedUpvalWords))
		c.a.STRW(arm64.X9, arm64.X7, jitClUpvalsRef)
		c.a.MOVZ(arm64.X9, 1, 0)
		c.a.STRW(arm64.X9, arm64.X7, jitClNUpvals)
	} else {
		c.a.ADDImm(arm64.X9, arm64.X0, jitClInlineUpvalsWordDelta)
		c.a.STRW(arm64.X9, arm64.X7, jitClUpvalsRef)
		c.a.MOVZ(arm64.X9, uint16(nUpvals), 0)
		c.a.STRW(arm64.X9, arm64.X7, jitClNUpvals)
		for i := range nUpvals {
			c.a.LDRW(arm64.X9, a64Ctx, jitCtxOptSpill+int32(i*8))
			c.a.STRW(arm64.X9, arm64.X7, jitClInlineUpvalsOff+int32(i*4))
		}
	}
	c.a.MOVZ(arm64.X1, uint16(tagClosure), 0)
	c.storeReg(w.A(), arm64.X0, arm64.X1)
}

func (c *a64Baseline) emitNewTable(ipc int, w bytecode.Instruction) {
	if w.K() || ipc+2 >= len(c.code) {
		c.a.B(c.cold(ipc))
		return
	}
	vb := w.VB()
	vc := w.VC()
	bufElems := 0
	isArr := 0
	if vc == 0 && vb <= 2 {
		// Small inline-slot record only.
	} else if vc == 0 {
		bufElems = 1 << (vb - 1)
		if bufElems > maxShapeProps {
			c.a.B(c.cold(ipc))
			return
		}
	} else if vb <= 2 {
		bufElems = vc
		isArr = 1
	} else {
		c.a.B(c.cold(ipc))
		return
	}

	if bufElems == 0 {
		if vmMatch, ok := matchVirtualProxySetMeta(c.bp, c.jumpTargets, ipc); ok {
			lNormal := c.a.NewLabel()
			c.emitVirtualProxySetMeta(ipc, vmMatch, lNormal)
			c.a.Bind(lNormal)
		}
	}

	if bufElems == 0 || (isArr == 0 && bufElems == maxInlineRecord) {
		if nFields, icSlots, ops, ok := matchPreShapedNewTable(c.bp, c.jumpTargets, ipc, bufElems); ok {
			lNormal := c.a.NewLabel()
			c.emitPreShapedNewTable(ipc, w.A(), bufElems, nFields, icSlots, ops, lNormal)
			c.a.Bind(lNormal)
		}
		if bufElems == maxInlineRecord {
			c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblFour)
		} else {
			c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblSmall)
		}
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X0, c.cold(ipc))
		c.a.MOVZ(arm64.X1, uint16(tagTable), 0)
		c.storeReg(w.A(), arm64.X0, arm64.X1)
		if bufElems == maxInlineRecord {
			var lSkipTop arm64.Label
			if c.hasSelfCall {
				lSkipTop = c.a.NewLabel()
				c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
				c.a.CBNZ(arm64.X9, lSkipTop)
			}
			c.a.LDR(arm64.X9, a64Ctx, jitCtxTh)
			c.a.LDR(arm64.X10, a64Ctx, jitCtxBase)
			c.a.ADDImm(arm64.X10, arm64.X10, uint32(w.A()+1))
			c.a.STR(arm64.X10, arm64.X9, jitThTop)
			if c.hasSelfCall {
				c.a.Bind(lSkipTop)
			}
		}
		c.a.B(c.pcLabels[ipc+2])
		return
	}

	if isArr == 1 && vb == 0 && bufElems >= 1 && bufElems <= maxInlineRecord {
		if bufElems <= 2 {
			c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblSmall)
		} else {
			c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblFour)
		}
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X0, c.cold(ipc))
		c.a.ADDImm(arm64.X9, arm64.X0, uint32(jitTblInlineSlotsWords))
		c.a.STRW(arm64.X9, arm64.X7, jitTblArrRef)
		c.a.MOVZ(arm64.X9, uint16(bufElems), 0)
		c.a.STRW(arm64.X9, arm64.X7, jitTblArrCap)
		c.a.MOVZ(arm64.X9, 1<<jitTblExtraInlineArrBit, 0)
		c.a.STRB(arm64.X9, arm64.X7, jitTblExtraFlags)
		c.a.STRB(arm64.XZR, arm64.X7, jitTblSlotsCap)
		c.a.MOVZ(arm64.X9, uint16(arrGeneric), 0)
		c.a.STRB(arm64.X9, arm64.X7, jitTblArrKind)
		c.a.MOVZ(arm64.X1, uint16(tagTable), 0)
		c.storeReg(w.A(), arm64.X0, arm64.X1)
		var lSkipTop arm64.Label
		if c.hasSelfCall {
			lSkipTop = c.a.NewLabel()
			c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
			c.a.CBNZ(arm64.X9, lSkipTop)
		}
		c.a.LDR(arm64.X9, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X10, a64Ctx, jitCtxBase)
		c.a.ADDImm(arm64.X10, arm64.X10, uint32(w.A()+1))
		c.a.STR(arm64.X10, arm64.X9, jitThTop)
		if c.hasSelfCall {
			c.a.Bind(lSkipTop)
		}
		c.a.B(c.pcLabels[ipc+2])
		return
	}

	bufSize := bufElems * int(jitValSize)
	if bufSize > arena.MaxSmallSize {
		c.a.B(c.cold(ipc))
		return
	}
	if isArr == 0 {
		if nFields, icSlots, ops, ok := matchPreShapedNewTable(c.bp, c.jumpTargets, ipc, bufElems); ok {
			lNormal := c.a.NewLabel()
			c.emitPreShapedNewTable(ipc, w.A(), bufElems, nFields, icSlots, ops, lNormal)
			c.a.Bind(lNormal)
		}
	}
	bufCls, bufNeed, bufWords, bufWordsInv := arena.ClassInfo(bufSize)
	packed := uint64(bufCls) | (uint64(isArr) << 8) | (uint64(bufWords) << 16) | (uint64(bufElems) << 32)
	c.a.MOVImm64(arm64.X0, packed)
	c.a.MOVImm32(arm64.X1, uint32(bufNeed))
	c.a.MOVImm32(arm64.X2, bufWordsInv)
	c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblBuf)
	c.a.BLR(arm64.X16)
	c.a.CBZ(arm64.X0, c.cold(ipc))
	c.a.MOVZ(arm64.X1, uint16(tagTable), 0)
	c.storeReg(w.A(), arm64.X0, arm64.X1)
	var lSkipTop arm64.Label
	if c.hasSelfCall {
		lSkipTop = c.a.NewLabel()
		c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X9, lSkipTop)
	}
	c.a.LDR(arm64.X9, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxBase)
	c.a.ADDImm(arm64.X10, arm64.X10, uint32(w.A()+1))
	c.a.STR(arm64.X10, arm64.X9, jitThTop)
	if c.hasSelfCall {
		c.a.Bind(lSkipTop)
	}
	c.a.B(c.pcLabels[ipc+2])
}

// emitPreShapedNewTable guards the consecutive icAddSlot chain starting from rootShapeRef
// and verifies non-constant values are non-nil. On hit it allocates the Table directly,
// stamps finalShapeRef + slotsLen, writes all field slots inline (no write barrier needed
// because the fresh Table is white), and skips straight to ipc+2+nFields.
func (c *a64Baseline) emitPreShapedNewTable(ipc, dstReg, bufElems, nFields int, icSlots [8]int32, ops [8]bytecode.Instruction, lNormal arm64.Label) {
	// Native calls update a64IC immediately. jitCtxIC is synchronized only
	// on a trampoline exit and may still describe a different function.
	c.a.CBZ(a64IC, lNormal)
	c.a.LDRW(arm64.X9, a64Ctx, jitCtxRootShapeRef)
	for j := 0; j < nFields; j++ {
		off := icSlots[j] * jitICSize
		c.a.MOVImm32(arm64.X11, uint32(off))
		c.a.ADD(arm64.X11, a64IC, arm64.X11)
		c.a.LDRB(arm64.X10, arm64.X11, jitICKind)
		c.a.CMPImm(arm64.X10, uint32(icAddSlot))
		c.a.BCond(arm64.NE, lNormal)
		c.a.LDRW(arm64.X10, arm64.X11, jitICShapeRef)
		c.a.CMPW(arm64.X9, arm64.X10)
		c.a.BCond(arm64.NE, lNormal)
		c.a.LDRW(arm64.X10, arm64.X11, jitICSlot)
		c.a.CMPImm(arm64.X10, uint32(j))
		c.a.BCond(arm64.NE, lNormal)
		c.a.LDRW(arm64.X9, arm64.X11, jitICTargetShape)
		c.a.CBZ(arm64.X9, lNormal)
	}
	for j := 0; j < nFields; j++ {
		wp := ops[j]
		if !wp.K() {
			c.loadReg(wp.C(), arm64.X10, arm64.X11)
			c.a.CMPImm(arm64.X11, uint32(tagNil))
			c.a.BCond(arm64.EQ, lNormal)
		}
	}
	c.a.STRW(arm64.X9, a64Ctx, jitCtxOptSpill+40)
	if bufElems == 0 || bufElems == maxInlineRecord {
		if bufElems == maxInlineRecord {
			c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblFour)
		} else {
			c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblSmall)
		}
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X0, c.cold(ipc))
	} else {
		bufCls, bufNeed, bufWords, bufWordsInv := arena.ClassInfo(bufElems * int(jitValSize))
		packed := uint64(bufCls) | (uint64(bufWords) << 16) | (uint64(bufElems) << 32)
		c.a.MOVImm64(arm64.X0, packed)
		c.a.MOVImm32(arm64.X1, uint32(bufNeed))
		c.a.MOVImm32(arm64.X2, bufWordsInv)
		c.loadExtraHelper(arm64.X16, jitCtxHelperNewTblBuf)
		c.a.BLR(arm64.X16)
		c.a.CBZ(arm64.X0, c.cold(ipc))
	}
	c.a.MOV(arm64.X15, arm64.X7) // *Table
	c.a.LDRW(arm64.X9, a64Ctx, jitCtxOptSpill+40)
	c.a.STRW(arm64.X9, arm64.X15, jitTblShapeRef)
	c.a.MOVZ(arm64.X9, uint16(nFields), 0)
	c.a.STRB(arm64.X9, arm64.X15, jitTblSlotsLen)
	c.a.MOVZ(arm64.X1, uint16(tagTable), 0)
	c.storeReg(dstReg, arm64.X0, arm64.X1)
	if bufElems > 0 {
		var lSkipTop arm64.Label
		if c.hasSelfCall {
			lSkipTop = c.a.NewLabel()
			c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
			c.a.CBNZ(arm64.X9, lSkipTop)
		}
		c.a.LDR(arm64.X9, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X10, a64Ctx, jitCtxBase)
		c.a.ADDImm(arm64.X10, arm64.X10, uint32(dstReg+1))
		c.a.STR(arm64.X10, arm64.X9, jitThTop)
		if c.hasSelfCall {
			c.a.Bind(lSkipTop)
		}
	}
	if bufElems > maxInlineRecord {
		c.a.LDRW(arm64.X9, arm64.X15, jitTblStorageRef)
		c.emitResolveSmall(arm64.X9, arm64.X15, arm64.X10) // X15 = *slots[0]
	}
	baseOff := int32(jitTblInlineSlots)
	if bufElems > maxInlineRecord {
		baseOff = 0
	}
	for j := 0; j < nFields; j++ {
		wp := ops[j]
		c.loadRegOrConst(wp.K(), wp.C(), arm64.X9, arm64.X10)
		c.a.STP(arm64.X9, arm64.X10, arm64.X15, baseOff+int32(j)*16)
	}
	c.a.B(c.pcLabels[ipc+2+nFields])
}

// emitNewTblSmallHelper allocates a two- or four-slot inline record.
// Returns X0 = tblRef (0 on failure). Pure leaf helper (ends with RET).
func (c *a64Baseline) emitNewTblSmallHelper(slots int) {
	tblCls, tblNeed, tblWords, tblWordsInv := arena.ClassInfo(inlineRecordBytes(slots))
	lFail := c.a.NewLabel()
	lBump := c.a.NewLabel()
	lGotSlot := c.a.NewLabel()

	c.a.LDR(arm64.X2, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X2, lFail)
	c.a.LDR(arm64.X3, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X0, arm64.X3, arena.JITOffCollectorDebtThresh)
	c.a.LDR(arm64.X1, arm64.X3, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X1, arm64.X0)
	c.a.BCond(arm64.GE, lFail)

	c.a.LDRW(arm64.X4, arm64.X2, arena.JITOffArenaGCClassAvail+int32(tblCls)*4)
	c.a.CBZ(arm64.X4, lFail)
	c.a.MOVImm32(arm64.X5, uint32(arena.JITPageMetaSize))
	c.a.MUL(arm64.X5, arm64.X4, arm64.X5)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxPageMeta)
	c.a.ADD(arm64.X5, arm64.X5, arm64.X6)

	c.a.LDRW(arm64.X0, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X0, lBump)
	c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X1)
	c.a.LDRW(arm64.X8, arm64.X7, 0)
	lFreeOK := c.a.NewLabel()
	c.a.CBNZ(arm64.X8, lFreeOK)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(tblWords))
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lFreeOK)
	// Exhausted head page: unlink inline (handles nextAvail == 0).
	c.a.LDRW(arm64.X10, arm64.X5, arena.JITOffMetaNextAvail)
	c.emitUnlinkHeadAvailImm(tblCls, arm64.X5, arm64.X2, arm64.X10, arm64.X11, arm64.X12)
	c.a.Bind(lFreeOK)
	c.a.STRW(arm64.X8, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.ANDImm(arm64.X8, arm64.X0, uint64(jitArenaWordMask))
	c.a.B(lGotSlot)

	c.a.Bind(lBump)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(tblWords*2))
	lBumpOK := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lBumpOK)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(tblWords))
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.HI, lFail)
	c.a.LDRW(arm64.X10, arm64.X5, arena.JITOffMetaNextAvail)
	c.emitUnlinkHeadAvailImm(tblCls, arm64.X5, arm64.X2, arm64.X10, arm64.X11, arm64.X12)
	c.a.Bind(lBumpOK)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(tblWords))
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LSLImm(arm64.X0, arm64.X4, jitArenaWordBits)
	c.a.ORR(arm64.X0, arm64.X0, arm64.X8)
	c.a.LDRReg(arm64.X7, a64PagePtrs, arm64.X4, true)
	c.a.ADDShift(arm64.X7, arm64.X7, arm64.X8, arm64.ShiftLSL, 3)

	c.a.Bind(lGotSlot)
	c.a.MOVImm32(arm64.X9, tblWordsInv)
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X10, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X11, 1, 0)
	c.a.LSL(arm64.X11, arm64.X11, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X5, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.ORR(arm64.X9, arm64.X9, arm64.X11)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)

	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(tblNeed))
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxLedgerPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(tblNeed))
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(tblNeed))
	c.a.STR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)

	c.a.LDRB(arm64.X8, arm64.X3, arena.JITOffCollectorCurrentWhite)
	c.a.ANDImm(arm64.X8, arm64.X8, uint64(jitMarkWhiteBits))
	c.a.STRW(arm64.XZR, arm64.X7, arena.JITOffGCHdrNext)
	c.a.MOVZ(arm64.X9, uint16(gcKindTable), 0)
	c.a.STRB(arm64.X9, arm64.X7, arena.JITOffGCHdrKind)
	c.a.STRB(arm64.X8, arm64.X7, arena.JITOffGCHdrMark)
	c.a.MOVZ(arm64.X9, uint16(tblCls), 0)
	c.a.STRB(arm64.X9, arm64.X7, arena.JITOffGCHdrClass)
	c.a.STRB(arm64.XZR, arm64.X7, arena.JITOffGCHdrFlags)
	c.a.STRW(arm64.XZR, arm64.X7, arena.JITOffWorkLink)
	c.a.STRW(arm64.X0, arm64.X7, jitTblSelf)
	c.a.LDRW(arm64.X9, a64Ctx, jitCtxRootShapeRef)
	c.a.STRW(arm64.X9, arm64.X7, jitTblShapeRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblMetaRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblStorageRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrLen)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrCap)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrCap+4)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblSlotsLen)
	c.a.MOVZ(arm64.X9, uint16(slots), 0)
	c.a.STRB(arm64.X9, arm64.X7, jitTblSlotsCap)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblArrKind)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblTMFlags)
	c.a.MOVZ(arm64.X9, uint16(tagNil), 0)
	for i := 0; i < slots; i++ {
		c.a.STP(arm64.XZR, arm64.X9, arm64.X7, jitTblInlineSlots+int32(i)*16)
	}
	c.a.RET()

	c.a.Bind(lFail)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.RET()
}

// emitNewTblBufHelper allocates a buffered Table (external slots or arrGeneric).
// Inputs: X0 = bufCls | (isArr<<8) | (bufWords<<16) | (bufElems<<32), X1 = bufNeed, X2 = bufWordsInv.
// Returns X0 = tblRef (0 on failure). Pure leaf helper (ends with RET).
func (c *a64Baseline) emitNewTblBufHelper() {
	tblCls, tblNeed, tblWords, tblWordsInv := arena.ClassInfo(int(jitTblSize))
	lFail := c.a.NewLabel()
	lPreOK := c.a.NewLabel()

	c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
	c.a.STR(arm64.X2, a64Ctx, jitCtxOptSpill+16)

	c.a.LDR(arm64.X2, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X2, lFail)
	c.a.LDR(arm64.X3, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X0, arm64.X3, arena.JITOffCollectorDebtThresh)
	c.a.LDR(arm64.X1, arm64.X3, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X1, arm64.X0)
	c.a.BCond(arm64.GE, lFail)

	c.a.LDRW(arm64.X4, arm64.X2, arena.JITOffArenaGCClassAvail+int32(tblCls)*4)
	c.a.CBZ(arm64.X4, lFail)
	c.a.MOVImm32(arm64.X5, uint32(arena.JITPageMetaSize))
	c.a.MUL(arm64.X5, arm64.X4, arm64.X5)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxPageMeta)
	c.a.ADD(arm64.X5, arm64.X5, arm64.X6)

	// Table uses gcClassAvail while Buffer uses classAvail, so pages are always distinct.
	lChk1Bump := c.a.NewLabel()
	lChk1OK := c.a.NewLabel()
	c.a.LDRW(arm64.X0, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X0, lChk1Bump)
	c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X1)
	c.a.LDRW(arm64.X8, arm64.X7, 0)
	c.a.CBNZ(arm64.X8, lChk1OK)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(tblWords))
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.B(lChk1OK)
	c.a.Bind(lChk1Bump)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(tblWords*2))
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lChk1OK)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(tblWords))
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.HI, lFail)
	c.a.Bind(lChk1OK)

	// Pre-check page 2 (bufCls, meta2 in X7).
	c.a.LDRB(arm64.X9, a64Ctx, jitCtxOptSpill+0)
	c.a.ADDImm(arm64.X7, arm64.X2, uint32(arena.JITOffArenaClassAvail))
	c.a.ADDShift(arm64.X7, arm64.X7, arm64.X9, arm64.ShiftLSL, 2)
	c.a.LDRW(arm64.X7, arm64.X7, 0)
	c.a.CBZ(arm64.X7, lFail)
	c.a.MOVImm32(arm64.X9, uint32(arena.JITPageMetaSize))
	c.a.MUL(arm64.X7, arm64.X7, arm64.X9)
	c.a.ADD(arm64.X7, arm64.X7, arm64.X6)
	lChk2Bump := c.a.NewLabel()
	c.a.LDRW(arm64.X0, arm64.X7, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X0, lChk2Bump)
	c.emitResolveSmall(arm64.X0, arm64.X8, arm64.X1)
	c.a.LDRW(arm64.X9, arm64.X8, 0)
	c.a.CBNZ(arm64.X9, lPreOK)
	c.a.LDRH(arm64.X9, arm64.X7, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X11, a64Ctx, jitCtxOptSpill+2) // bufWords
	c.a.ADD(arm64.X9, arm64.X9, arm64.X11)
	c.a.LDRH(arm64.X10, arm64.X7, arena.JITOffMetaCapWords)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.B(lPreOK)
	c.a.Bind(lChk2Bump)
	c.a.LDRH(arm64.X8, arm64.X7, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X11, a64Ctx, jitCtxOptSpill+2) // bufWords
	c.a.LDRH(arm64.X10, arm64.X7, arena.JITOffMetaCapWords)
	c.a.ADD(arm64.X9, arm64.X8, arm64.X11)
	c.a.ADD(arm64.X9, arm64.X9, arm64.X11)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lPreOK)
	c.a.ADD(arm64.X9, arm64.X8, arm64.X11)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.HI, lFail)

	c.a.Bind(lPreOK)
	// Commit Table allocation (X0 = tblRef, X8 = wordOff1).
	lT1Bump := c.a.NewLabel()
	lT1Got := c.a.NewLabel()
	c.a.LDRW(arm64.X0, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X0, lT1Bump)
	c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X1)
	c.a.LDRW(arm64.X8, arm64.X7, 0)
	c.a.STRW(arm64.X8, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.ANDImm(arm64.X8, arm64.X0, uint64(jitArenaWordMask))
	c.a.B(lT1Got)
	c.a.Bind(lT1Bump)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.ADDImm(arm64.X9, arm64.X8, uint32(tblWords))
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LSLImm(arm64.X0, arm64.X4, jitArenaWordBits)
	c.a.ORR(arm64.X0, arm64.X0, arm64.X8)
	c.a.Bind(lT1Got)
	// Unlink meta1 if exhausted (pre-check guaranteed nextAvail != 0).
	lT1NoUnlink := c.a.NewLabel()
	c.a.LDRW(arm64.X9, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBNZ(arm64.X9, lT1NoUnlink)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(tblWords))
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lT1NoUnlink)
	c.a.LDRW(arm64.X10, arm64.X5, arena.JITOffMetaNextAvail)
	c.emitUnlinkHeadAvailImm(tblCls, arm64.X5, arm64.X2, arm64.X10, arm64.X11, arm64.X12)
	c.a.Bind(lT1NoUnlink)
	c.a.MOVImm32(arm64.X9, tblWordsInv)
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X10, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X11, 1, 0)
	c.a.LSL(arm64.X11, arm64.X11, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X5, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.ORR(arm64.X9, arm64.X9, arm64.X11)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)

	// Commit Buffer allocation (X1 = bufRef, X8 = wordOff2).
	c.a.LDRB(arm64.X9, a64Ctx, jitCtxOptSpill+0)
	c.a.ADDImm(arm64.X4, arm64.X2, uint32(arena.JITOffArenaClassAvail))
	c.a.ADDShift(arm64.X4, arm64.X4, arm64.X9, arm64.ShiftLSL, 2)
	c.a.LDRW(arm64.X4, arm64.X4, 0)
	c.a.MOVImm32(arm64.X5, uint32(arena.JITPageMetaSize))
	c.a.MUL(arm64.X5, arm64.X4, arm64.X5)
	c.a.ADD(arm64.X5, arm64.X5, arm64.X6)
	lB2Bump := c.a.NewLabel()
	lB2Got := c.a.NewLabel()
	c.a.LDRW(arm64.X1, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBZ(arm64.X1, lB2Bump)
	c.emitResolveSmall(arm64.X1, arm64.X7, arm64.X9)
	c.a.LDRW(arm64.X8, arm64.X7, 0)
	c.a.STRW(arm64.X8, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.ANDImm(arm64.X8, arm64.X1, uint64(jitArenaWordMask))
	c.a.B(lB2Got)
	c.a.Bind(lB2Bump)
	c.a.LDRH(arm64.X8, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X11, a64Ctx, jitCtxOptSpill+2) // bufWords
	c.a.ADD(arm64.X9, arm64.X8, arm64.X11)
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LSLImm(arm64.X1, arm64.X4, jitArenaWordBits)
	c.a.ORR(arm64.X1, arm64.X1, arm64.X8)
	c.a.Bind(lB2Got)
	// Unlink meta2 if exhausted (pre-check guaranteed nextAvail != 0).
	lB2NoUnlink := c.a.NewLabel()
	c.a.LDRW(arm64.X9, arm64.X5, arena.JITOffMetaFreeHead)
	c.a.CBNZ(arm64.X9, lB2NoUnlink)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaBumpOff)
	c.a.LDRH(arm64.X11, a64Ctx, jitCtxOptSpill+2) // bufWords
	c.a.ADD(arm64.X9, arm64.X9, arm64.X11)
	c.a.LDRH(arm64.X10, arm64.X5, arena.JITOffMetaCapWords)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LS, lB2NoUnlink)
	c.a.LDRW(arm64.X10, arm64.X5, arena.JITOffMetaNextAvail)
	c.a.LDRB(arm64.X11, a64Ctx, jitCtxOptSpill+0)
	c.a.ADDImm(arm64.X12, arm64.X2, uint32(arena.JITOffArenaClassAvail))
	c.a.ADDShift(arm64.X12, arm64.X12, arm64.X11, arm64.ShiftLSL, 2)
	c.a.STRW(arm64.X10, arm64.X12, 0)
	lB2NoNext := c.a.NewLabel()
	c.a.CBZ(arm64.X10, lB2NoNext)
	c.a.MOVZ(arm64.X11, uint16(arena.JITPageMetaSize), 0)
	c.a.MUL(arm64.X11, arm64.X10, arm64.X11)
	c.a.ADD(arm64.X11, arm64.X11, arm64.X6)
	c.a.STRW(arm64.XZR, arm64.X11, arena.JITOffMetaPrevAvail)
	c.a.Bind(lB2NoNext)
	c.a.STRW(arm64.XZR, arm64.X5, arena.JITOffMetaNextAvail)
	c.a.STRB(arm64.XZR, arm64.X5, arena.JITOffMetaInAvail)
	c.a.Bind(lB2NoUnlink)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+16) // bufWordsInv
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X10, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X11, 1, 0)
	c.a.LSL(arm64.X11, arm64.X11, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X5, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.ORR(arm64.X9, arm64.X9, arm64.X11)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X10, true)
	c.a.LDRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X5, arena.JITOffMetaLiveCount)

	// If external record slots (isArr == 0), nil-fill buf[0..bufElems-1].
	lSkipNil := c.a.NewLabel()
	c.a.LDRB(arm64.X9, a64Ctx, jitCtxOptSpill+1)
	c.a.CBNZ(arm64.X9, lSkipNil)
	c.emitResolveSmall(arm64.X1, arm64.X7, arm64.X9)
	c.a.LDRH(arm64.X10, a64Ctx, jitCtxOptSpill+4) // bufElems
	c.a.MOVZ(arm64.X9, uint16(tagNil), 0)
	lNilLoop := c.a.NewLabel()
	c.a.Bind(lNilLoop)
	c.a.STP(arm64.XZR, arm64.X9, arm64.X7, 0)
	c.a.ADDImm(arm64.X7, arm64.X7, 16)
	c.a.SUBSImm(arm64.X10, arm64.X10, 1)
	c.a.BCond(arm64.NE, lNilLoop)
	c.a.Bind(lSkipNil)

	c.a.LDR(arm64.X10, a64Ctx, jitCtxOptSpill+8)
	c.a.ADDImm(arm64.X10, arm64.X10, uint32(tblNeed))
	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.ADD(arm64.X9, arm64.X9, arm64.X10)
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaAllocBytes)
	c.a.LDR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.ADDImm(arm64.X9, arm64.X9, 2)
	c.a.STR(arm64.X9, arm64.X2, arena.JITOffArenaLiveObjects)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxLedgerPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.ADD(arm64.X9, arm64.X9, arm64.X10)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.ADD(arm64.X9, arm64.X9, arm64.X10)
	c.a.STR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)

	c.emitResolveSmall(arm64.X0, arm64.X7, arm64.X9)
	c.a.LDRB(arm64.X8, arm64.X3, arena.JITOffCollectorCurrentWhite)
	c.a.ANDImm(arm64.X8, arm64.X8, uint64(jitMarkWhiteBits))
	c.a.STRW(arm64.XZR, arm64.X7, arena.JITOffGCHdrNext)
	c.a.MOVZ(arm64.X9, uint16(gcKindTable), 0)
	c.a.STRB(arm64.X9, arm64.X7, arena.JITOffGCHdrKind)
	c.a.STRB(arm64.X8, arm64.X7, arena.JITOffGCHdrMark)
	c.a.MOVZ(arm64.X9, uint16(tblCls), 0)
	c.a.STRB(arm64.X9, arm64.X7, arena.JITOffGCHdrClass)
	c.a.STRB(arm64.XZR, arm64.X7, arena.JITOffGCHdrFlags)
	c.a.STRW(arm64.XZR, arm64.X7, arena.JITOffWorkLink)
	c.a.STRW(arm64.X0, arm64.X7, jitTblSelf)
	c.a.LDRW(arm64.X9, a64Ctx, jitCtxRootShapeRef)
	c.a.STRW(arm64.X9, arm64.X7, jitTblShapeRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblMetaRef)
	c.a.LDRB(arm64.X8, a64Ctx, jitCtxOptSpill+1) // isArr
	c.a.LDRH(arm64.X10, a64Ctx, jitCtxOptSpill+4) // bufElems
	lInitRec := c.a.NewLabel()
	lInitDone := c.a.NewLabel()
	c.a.CBZ(arm64.X8, lInitRec)
	c.a.STRW(arm64.X1, arm64.X7, jitTblArrRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblStorageRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrLen)
	c.a.STRW(arm64.X10, arm64.X7, jitTblArrCap)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrCap+4)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblSlotsLen)
	c.a.MOVZ(arm64.X9, 2, 0)
	c.a.STRB(arm64.X9, arm64.X7, jitTblSlotsCap)
	c.a.MOVZ(arm64.X9, uint16(arrGeneric), 0)
	c.a.STRB(arm64.X9, arm64.X7, jitTblArrKind)
	c.a.B(lInitDone)
	c.a.Bind(lInitRec)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrRef)
	c.a.STRW(arm64.X1, arm64.X7, jitTblStorageRef)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrLen)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrCap)
	c.a.STRW(arm64.XZR, arm64.X7, jitTblArrCap+4)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblSlotsLen)
	c.a.STRB(arm64.X10, arm64.X7, jitTblSlotsCap)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblArrKind)
	c.a.Bind(lInitDone)
	c.a.STRB(arm64.XZR, arm64.X7, jitTblTMFlags)
	c.a.MOVZ(arm64.X9, uint16(tagNil), 0)
	c.a.STP(arm64.XZR, arm64.X9, arm64.X7, jitTblInlineSlots)
	c.a.STP(arm64.XZR, arm64.X9, arm64.X7, jitTblInlineSlots+16)
	c.a.RET()

	c.a.Bind(lFail)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.RET()
}

// --- Inline Cache Field & Global Access ---

// emitTableSlotAddr computes &t.slot(slotReg) into dstReg (clobbering tmpReg).
// Matches Table.slotPtr: inlineSlots when slotsRef == 0, else PtrSmall(slotsRef) + slot*16.
func (c *a64Baseline) emitTableSlotAddr(tblReg, slotReg, dstReg, tmpReg arm64.Reg) {
	lBase := c.a.NewLabel()
	c.a.LDRW(tmpReg, tblReg, jitTblStorageRef)
	c.a.ADDImm(dstReg, tblReg, uint32(jitTblInlineSlots))
	c.a.CBZ(tmpReg, lBase)
	// Resolve the external slot base in dstReg, keeping the word offset in tmpReg.
	c.a.LSRImm(dstReg, tmpReg, jitArenaWordBits)
	c.a.LDRReg(dstReg, a64PagePtrs, dstReg, true)
	c.a.ANDImm(tmpReg, tmpReg, jitArenaWordMask)
	c.a.ADDShift(dstReg, dstReg, tmpReg, arm64.ShiftLSL, jitArenaAlignShift)
	c.a.Bind(lBase)
	c.a.ADDShift(dstReg, dstReg, slotReg, arm64.ShiftLSL, 4)
}

// emitFixedTableSlot folds the slot number from a shape-guarded leaf.
// A field beyond the inline capacity always has an external backing store.
// Small offsets can still refer to preallocated external storage.
func (c *a64Baseline) emitFixedTableSlot(tbl arm64.Reg, slot int, dst, tmp arm64.Reg) {
	off := int32(slot) * 16
	resolve := func() {
		c.emitResolveSmall(dst, dst, tmp)
		if off != 0 {
			c.a.ADDImm(dst, dst, uint32(off))
		}
	}
	c.a.LDRW(dst, tbl, jitTblStorageRef)
	if slot >= maxInlineRecord {
		resolve()
		return
	}
	ext, done := c.a.NewLabel(), c.a.NewLabel()
	c.a.CBNZ(dst, ext)
	c.a.ADDImm(dst, tbl, uint32(jitTblInlineSlots+off))
	c.a.B(done)
	c.a.Bind(ext)
	resolve()
	c.a.Bind(done)
}

func (c *a64Baseline) loadICPtr(ipc int, dst arm64.Reg) bool {
	if ipc >= len(c.bp.icSlots) || c.bp.icSlots[ipc] < 0 {
		return false
	}
	off := uint32(c.bp.icSlots[ipc]) * uint32(jitICSize)
	if off < (1 << 12) {
		c.a.ADDImm(dst, a64IC, off)
	} else {
		c.a.MOVImm32(dst, off)
		c.a.ADD(dst, a64IC, dst)
	}
	return true
}

func (c *a64Baseline) canReuseTblNext(ipc int) bool {
	if ipc+1 >= len(c.code) || ipc+1 >= len(c.bp.icSlots) || ipc >= len(c.bp.icSlots) {
		return false
	}
	if c.bp.icSlots[ipc] < 0 || c.bp.icSlots[ipc+1] < 0 {
		return false
	}
	if c.optByEntry[ipc+1] != nil {
		return false
	}
	w := c.code[ipc]
	wn := c.code[ipc+1]
	var objReg int
	switch w.Op() {
	case bytecode.OP_GETFIELD:
		objReg = w.B()
		if w.A() == objReg {
			return false
		}
	case bytecode.OP_SETFIELD:
		objReg = w.A()
	default:
		return false
	}
	switch wn.Op() {
	case bytecode.OP_GETFIELD:
		return wn.B() == objReg
	case bytecode.OP_SETFIELD:
		return wn.A() == objReg
	default:
		return false
	}
}

func (c *a64Baseline) canFuseSelfCallNext(ipc int) bool {
	if ipc+1 >= len(c.code) || ipc >= len(c.bp.icSlots) || c.bp.icSlots[ipc] < 0 {
		return false
	}
	if c.optByEntry[ipc+1] != nil {
		return false
	}
	w := c.code[ipc]
	if w.Op() != bytecode.OP_SELF {
		return false
	}
	wn := c.code[ipc+1]
	switch wn.Op() {
	case bytecode.OP_CALL:
		return wn.A() == w.A() && wn.B() == 2
	case bytecode.OP_TAILCALL:
		return wn.A() == w.A() && wn.B() == 2 && !wn.K()
	default:
		return false
	}
}

func (c *a64Baseline) emitGetField(ipc int, w bytecode.Instruction, isSelf bool) {
	a := w.A()
	reuseIn := c.inReuseValid && !isSelf
	reuseOut := c.hasOutReuse && !isSelf
	if !reuseIn && !c.loadICPtr(ipc, arm64.X4) {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), arm64.X0, arm64.X1)
	if isSelf {
		c.storeReg(a+1, arm64.X0, arm64.X1)
		if !c.loadICPtr(ipc, arm64.X4) {
			c.a.B(c.cold(ipc))
			return
		}
	}
	lProtoHit := c.a.NewLabel()
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	if isSelf {
		lTable := c.a.NewLabel()
		c.a.BCond(arm64.EQ, lTable)
		c.a.CMPImm(arm64.X1, uint32(tagString))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
		c.a.CMPImm(arm64.X5, uint32(icStringMethod))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDR(arm64.X6, arm64.X4, jitICEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.EQ, lProtoHit)
		c.a.B(c.cold(ipc))
		c.a.Bind(lTable)
	} else {
		c.a.BCond(arm64.NE, c.cold(ipc))
	}
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3) // X2 = *Table
	if reuseIn {
		c.a.Bind(c.inReuseLbl)
		c.loadICPtr(ipc, arm64.X4)
	}
	c.a.LDRW(arm64.X3, arm64.X2, jitTblShapeRef)     // X3 = t.shapeRef
	c.a.LDRW(arm64.X5, arm64.X4, jitICShapeRef)      // X5 = ic.shapeRef

	lPoly := c.a.NewLabel()
	lProto := c.a.NewLabel()
	lDictEnv := c.a.NewLabel()
	lStore := c.a.NewLabel()
	lStoreNoReuse := lStore
	if reuseOut {
		lStoreNoReuse = c.a.NewLabel()
	}

	c.a.CMPW(arm64.X3, arm64.X5)
	c.a.BCond(arm64.NE, lPoly)
	c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
	if isSelf {
		// Method lookups hit icProtoVal far more often than icOwnSlot.
		lOwn := c.a.NewLabel()
		c.a.CMPImm(arm64.X5, uint32(icProtoVal))
		c.a.BCond(arm64.NE, lOwn)
		c.a.LDRB(arm64.X6, arm64.X4, jitICNoMeta)
		c.a.CBNZ(arm64.X6, lProtoHit)
		c.a.LDR(arm64.X6, arm64.X4, jitICEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.Bind(lProtoHit)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X4, jitICVal)
		c.a.B(lStore)

		c.a.Bind(lOwn)
		c.a.CMPImm(arm64.X5, uint32(icOwnSlot))
		c.a.BCond(arm64.NE, lPoly)
		c.a.LDRW(arm64.X6, arm64.X4, jitICSlot)
		c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, lStore)
		c.a.LDRB(arm64.X6, arm64.X4, jitICNoMeta)
		c.a.CBNZ(arm64.X6, lStore)
		c.a.LDRB(arm64.X6, arm64.X4, jitICProtoAbsent)
		c.a.CBZ(arm64.X6, c.cold(ipc))
		c.a.LDR(arm64.X6, arm64.X4, jitICEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.EQ, lStore)
		c.a.B(c.cold(ipc))
	} else {
		c.a.CMPImm(arm64.X5, uint32(icOwnSlot))
		c.a.BCond(arm64.NE, lProto)

		// Monomorphic icOwnSlot
		c.a.LDRW(arm64.X6, arm64.X4, jitICSlot)
		c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, lStore)
		c.a.LDRB(arm64.X6, arm64.X4, jitICNoMeta)
		c.a.CBNZ(arm64.X6, lStore)
		c.a.LDRB(arm64.X6, arm64.X4, jitICProtoAbsent)
		c.a.CBZ(arm64.X6, c.cold(ipc))
		c.a.LDR(arm64.X6, arm64.X4, jitICEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.EQ, lStore)
		c.a.B(c.cold(ipc))

		// Monomorphic icProtoVal
		c.a.Bind(lProto)
		c.a.CMPImm(arm64.X5, uint32(icProtoVal))
		lNotProto := c.a.NewLabel()
		c.a.BCond(arm64.NE, lNotProto)

		c.a.LDRB(arm64.X6, arm64.X4, jitICNoMeta)
		c.a.CBNZ(arm64.X6, lProtoHit)
		c.a.LDR(arm64.X6, arm64.X4, jitICEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.Bind(lProtoHit)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X4, jitICVal)
		c.a.B(lStore)

		c.deferred = append(c.deferred, func() {
			c.a.Bind(lNotProto)
			c.a.CMPImm(arm64.X5, uint32(icEnvSlot))
			c.a.BCond(arm64.EQ, lDictEnv)
			c.a.CMPImm(arm64.X5, uint32(icMetaIndex))
			c.a.BCond(arm64.NE, lPoly)
			if !c.needMetaIdx {
				c.needMetaIdx = true
				c.metaIdxLbl = c.a.NewLabel()
			}
			packed := (uint64(ipc) << 24) | (uint64(a) << 16) | (uint64(w.C()) << 8) | uint64(w.B())
			c.a.MOVImm64(arm64.X9, packed)
			c.a.B(c.metaIdxLbl)
		})
	}

	// Polymorphic IC loop (up to 4 entries)
	c.a.Bind(lPoly)
	lDict := c.a.NewLabel()
	c.a.CBZ(arm64.X3, lDict)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lDict)
		lDictSlow := c.a.NewLabel()
		c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
		c.a.CMPImm(arm64.X5, uint32(icEnvSlot))
		c.a.BCond(arm64.NE, lDictSlow)
		c.a.Bind(lDictEnv)
		c.a.LDRW(arm64.X5, arm64.X4, jitICHolderRef)
		c.a.LDRW(arm64.X6, arm64.X2, jitTblSelf)
		c.a.CMPW(arm64.X5, arm64.X6)
		c.a.BCond(arm64.NE, lDictSlow)
		c.a.LDRB(arm64.X5, arm64.X2, jitTblFlags)
		c.a.TSTImm(arm64.X5, uint64(1)<<jitTblFlagHashBit)
		c.a.BCond(arm64.EQ, lDictSlow)
		c.a.LDRW(arm64.X5, arm64.X2, jitTblStorageRef)
		c.emitResolveSmall(arm64.X5, arm64.X5, arm64.X6) // *tableHash
		c.a.LDR(arm64.X6, arm64.X5, jitThashDictGen)
		c.a.LDR(arm64.X7, arm64.X4, jitICEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.NE, lDictSlow)
		c.a.LDRW(arm64.X5, arm64.X5, jitThashNodesRef)
		c.a.CBZ(arm64.X5, lDictSlow)
		c.emitResolveFast(arm64.X5, arm64.X5, arm64.X6) // *hashNode[0]
		c.a.LDRW(arm64.X6, arm64.X4, jitICSlot)
		c.a.ADDShift(arm64.X6, arm64.X6, arm64.X6, arm64.ShiftLSL, 2) // slot * 5
		c.a.ADDShift(arm64.X5, arm64.X5, arm64.X6, arm64.ShiftLSL, 3) // + slot * 40
		c.a.LDP(arm64.X0, arm64.X1, arm64.X5, jitHNodeVal)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, lStoreNoReuse)
		c.a.LDRW(arm64.X6, arm64.X2, jitTblMetaRef)
		c.a.CBZ(arm64.X6, lStoreNoReuse)
		c.a.Bind(lDictSlow)
		c.a.MOVImm32(arm64.X3, uint32(w.C()))
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.CBNZ(arm64.X9, lStoreNoReuse)
		c.a.B(c.cold(ipc))
	})
	c.a.LDRW(arm64.X5, arm64.X4, jitICPolyRef)
	c.a.CBZ(arm64.X5, c.cold(ipc))
	c.a.LDRB(arm64.X9, arm64.X4, jitICPolyCount)
	c.a.CBZ(arm64.X9, c.cold(ipc))
	c.emitResolveSmall(arm64.X5, arm64.X5, arm64.X6) // X5 = &poly[0]

	lPolyHit := c.a.NewLabel()
	lPolyLoop := c.a.NewLabel()
	lPolyMiss := c.a.NewLabel()
	// Unroll poly[0] and poly[1] inline (zero loop overhead on 2..3-shape sites).
	c.a.LDRW(arm64.X6, arm64.X5, jitPolyShapeRef)
	c.a.CMPW(arm64.X3, arm64.X6)
	c.a.BCond(arm64.EQ, lPolyHit)
	c.a.CMPImm(arm64.X9, 1)
	c.a.BCond(arm64.LS, lPolyMiss)
	c.a.ADDImm(arm64.X5, arm64.X5, uint32(jitPolySize))
	c.a.LDRW(arm64.X6, arm64.X5, jitPolyShapeRef)
	c.a.CMPW(arm64.X3, arm64.X6)
	c.a.BCond(arm64.EQ, lPolyHit)
	c.a.SUBSImm(arm64.X9, arm64.X9, 2)
	c.a.BCond(arm64.EQ, lPolyMiss)
	c.a.ADDImm(arm64.X5, arm64.X5, uint32(jitPolySize))

	c.a.Bind(lPolyLoop)
	c.a.LDRW(arm64.X6, arm64.X5, jitPolyShapeRef)
	c.a.CMPW(arm64.X3, arm64.X6)
	c.a.BCond(arm64.EQ, lPolyHit)
	c.a.ADDImm(arm64.X5, arm64.X5, uint32(jitPolySize))
	c.a.SUBSImm(arm64.X9, arm64.X9, 1)
	c.a.BCond(arm64.NE, lPolyLoop)

	c.a.Bind(lPolyMiss)
	lGetWalk := c.a.NewLabel()
	c.loadICPtr(ipc, arm64.X4)
	c.a.LDRB(arm64.X9, arm64.X4, jitICPolyCount)
	c.a.CMPImm(arm64.X9, 4)
	c.a.BCond(arm64.HS, lGetWalk)
	c.a.B(c.cold(ipc))
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lGetWalk)
		c.a.MOVImm32(arm64.X3, uint32(w.C()))
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.CBNZ(arm64.X9, lStoreNoReuse)
		c.a.B(c.cold(ipc))
	})

	c.a.Bind(lPolyHit)
	c.a.LDRB(arm64.X6, arm64.X5, jitPolyKind)
	if isSelf {
		// Method lookups hit icProtoVal far more often than icOwnSlot.
		lPolyOwn := c.a.NewLabel()
		lPolyProtoHit := c.a.NewLabel()
		c.a.CMPImm(arm64.X6, uint32(icProtoVal))
		c.a.BCond(arm64.NE, lPolyOwn)
		c.a.LDRB(arm64.X6, arm64.X5, jitPolyNoMeta)
		c.a.CBNZ(arm64.X6, lPolyProtoHit)
		c.a.LDR(arm64.X6, arm64.X5, jitPolyEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.Bind(lPolyProtoHit)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X5, jitPolyVal)
		c.a.B(lStore)

		c.a.Bind(lPolyOwn)
		c.a.CMPImm(arm64.X6, uint32(icOwnSlot))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDRW(arm64.X6, arm64.X5, jitPolySlot)
		c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, lStore)
		c.a.LDRB(arm64.X6, arm64.X5, jitPolyNoMeta)
		c.a.CBNZ(arm64.X6, lStore)
		c.a.LDRB(arm64.X6, arm64.X5, jitPolyProtoAbsent)
		c.a.CBZ(arm64.X6, c.cold(ipc))
		c.a.LDR(arm64.X6, arm64.X5, jitPolyEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.EQ, lStore)
		c.a.B(c.cold(ipc))
	} else {
		lPolyProto := c.a.NewLabel()
		c.a.CMPImm(arm64.X6, uint32(icOwnSlot))
		c.a.BCond(arm64.NE, lPolyProto)
		c.a.LDRW(arm64.X6, arm64.X5, jitPolySlot)
		c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, lStore)
		c.a.LDRB(arm64.X6, arm64.X5, jitPolyNoMeta)
		c.a.CBNZ(arm64.X6, lStore)
		c.a.LDRB(arm64.X6, arm64.X5, jitPolyProtoAbsent)
		c.a.CBZ(arm64.X6, c.cold(ipc))
		c.a.LDR(arm64.X6, arm64.X5, jitPolyEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.EQ, lStore)
		c.a.B(c.cold(ipc))

		c.a.Bind(lPolyProto)
		c.a.CMPImm(arm64.X6, uint32(icProtoVal))
		c.a.BCond(arm64.NE, c.cold(ipc))
		lPolyProtoHit := c.a.NewLabel()
		c.a.LDRB(arm64.X6, arm64.X5, jitPolyNoMeta)
		c.a.CBNZ(arm64.X6, lPolyProtoHit)
		c.a.LDR(arm64.X6, arm64.X5, jitPolyEpoch)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X6, arm64.X7)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.Bind(lPolyProtoHit)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X5, jitPolyVal)
	}

	c.a.Bind(lStore)
	c.storeReg(a, arm64.X0, arm64.X1)
	if isSelf && c.hasOutSelfCall {
		c.a.CMPImm(arm64.X1, uint32(tagClosure))
		c.a.MOV(arm64.X5, arm64.X0)
		c.a.BCond(arm64.EQ, c.outSelfCallLbl)
	}
	if reuseOut {
		outLbl := c.outReuseLbl
		c.a.B(outLbl)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lStoreNoReuse)
			c.storeReg(a, arm64.X0, arm64.X1)
			c.a.B(c.pcLabels[ipc+1])
		})
	}
}

func (c *a64Baseline) emitSetField(ipc int, w bytecode.Instruction) {
	reuseIn := c.inReuseValid
	reuseNoProto := c.inReuseNoProto
	reuseOut := c.hasOutReuse
	if !reuseIn && !c.loadICPtr(ipc, arm64.X4) {
		c.a.B(c.cold(ipc))
		return
	}
	c.loadReg(w.A(), arm64.X8, arm64.X9)
	c.a.CMPImm(arm64.X9, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X8, arm64.X2, arm64.X3) // X2 = *Table
	if reuseIn && !reuseNoProto {
		c.a.Bind(c.inReuseLbl)
		c.loadICPtr(ipc, arm64.X4)
	}
	c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
	c.branchBitSet(arm64.X3, jitTblFlagIsProtoBit, c.cold(ipc)) // reject isProto
	if reuseIn && reuseNoProto {
		c.a.Bind(c.inReuseLbl)
		c.loadICPtr(ipc, arm64.X4)
	}

	c.a.LDRW(arm64.X3, arm64.X2, jitTblShapeRef)
	c.a.LDRW(arm64.X5, arm64.X4, jitICShapeRef)
	c.a.CMPW(arm64.X3, arm64.X5)
	// Keep X4 at the matching entry and X10 at its slot field.
	lMatched := c.a.NewLabel()
	c.a.ADDImm(arm64.X10, arm64.X4, uint32(jitICSlot))
	c.a.BCond(arm64.EQ, lMatched)
	lSetWalk := c.a.NewLabel()
	lSetWalkNil := c.a.NewLabel()
	c.a.LDRW(arm64.X5, arm64.X4, jitICPolyRef)
	c.a.CBZ(arm64.X5, lSetWalkNil)
	c.a.LDRB(arm64.X7, arm64.X4, jitICPolyCount)
	c.a.CBZ(arm64.X7, lSetWalkNil)
	c.a.MOV(arm64.X9, arm64.X7) // save polyCount
	c.emitResolveSmall(arm64.X5, arm64.X4, arm64.X8)
	lScan := c.a.NewLabel()
	c.a.Bind(lScan)
	c.a.LDRW(arm64.X5, arm64.X4, jitPolyShapeRef)
	c.a.CMPW(arm64.X3, arm64.X5)
	c.a.ADDImm(arm64.X10, arm64.X4, uint32(jitPolySlot))
	c.a.BCond(arm64.EQ, lMatched)
	c.a.ADDImm(arm64.X4, arm64.X4, uint32(jitPolySize))
	c.a.SUBImm(arm64.X7, arm64.X7, 1)
	c.a.CBNZ(arm64.X7, lScan)
	c.a.CMPImm(arm64.X9, 4)
	c.a.BCond(arm64.HS, lSetWalk)
	c.a.B(lSetWalkNil)
	c.a.Bind(lMatched)

	c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
	c.a.LDRB(arm64.X5, arm64.X10, jitICKind-jitICSlot)
	lAddSlot := c.a.NewLabel()
	lDone := c.a.NewLabel()

	c.a.CMPImm(arm64.X5, uint32(icOwnSlot))
	c.a.BCond(arm64.NE, lAddSlot)
	c.a.LDRW(arm64.X6, arm64.X10, 0)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.LDR(arm64.X8, arm64.X7, jitValTag) // existing tag
	lWriteOwn := c.a.NewLabel()
	c.a.CMPImm(arm64.X8, uint32(tagNil))
	c.a.BCond(arm64.NE, lWriteOwn)
	c.a.LDRB(arm64.X8, arm64.X10, jitICNoMeta-jitICSlot)
	c.a.CBNZ(arm64.X8, lWriteOwn)
	c.a.LDRB(arm64.X8, arm64.X10, jitICProtoAbsent-jitICSlot)
	c.a.CBZ(arm64.X8, c.cold(ipc))
	c.a.LDR(arm64.X8, arm64.X4, jitICEpoch)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxProtoEpoch)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.Bind(lWriteOwn)
	// GC write barrier check
	lOwnBarrierOK := c.a.NewLabel()
	lOwnDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X8, arm64.X1, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X8, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lOwnBarrierOK)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X8, jitMarkBlackBit, lOwnDoBar)
	c.a.Bind(lOwnBarrierOK)
	c.a.STP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.B(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lOwnDoBar)
		c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.B(lOwnBarrierOK)
	})

	// icAddSlot fast transition
	c.a.Bind(lAddSlot)
	lCheckMetaNew := c.a.NewLabel()
	c.a.CMPImm(arm64.X5, uint32(icAddSlot))
	c.a.BCond(arm64.NE, lCheckMetaNew)
	lAddMetaOK := c.a.NewLabel()
	c.a.LDRB(arm64.X8, arm64.X10, jitICNoMeta-jitICSlot)
	c.a.CBNZ(arm64.X8, lAddMetaOK)
	c.a.LDR(arm64.X8, arm64.X4, jitICEpoch)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxProtoEpoch)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.Bind(lAddMetaOK)
	// A guarded absent key stays absent when assigned nil.
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.EQ, lDone)
	c.a.LDRW(arm64.X9, arm64.X4, jitICTargetShape)
	c.a.CBZ(arm64.X9, c.cold(ipc))
	lGrowSlots := c.a.NewLabel()
	lAddBarOK := c.a.NewLabel()
	lAddDoBar := c.a.NewLabel()
	c.a.LDRW(arm64.X6, arm64.X10, 0)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblSlotsCap)
	c.a.CMP(arm64.X6, arm64.X8)
	c.a.BCond(arm64.HS, lGrowSlots)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X8, jitMarkBlackBit, lAddDoBar)
	c.a.Bind(lAddBarOK)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.ADDWImm(arm64.X8, arm64.X6, 1)
	c.a.STRB(arm64.X8, arm64.X2, jitTblSlotsLen)
	c.a.STP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.STRW(arm64.X9, arm64.X2, jitTblShapeRef)
	c.a.Bind(lDone)
	doneNoReuse := lDone
	if reuseOut {
		c.a.B(c.outReuseLbl)
		doneNoReuse = c.pcLabels[ipc+1]
	}
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lAddDoBar)
		c.a.STR(arm64.X6, a64Ctx, jitCtxOptSpill+56)
		c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+64)
		c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.LDR(arm64.X6, a64Ctx, jitCtxOptSpill+56)
		c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+64)
		c.a.B(lAddBarOK)

		c.a.Bind(lSetWalkNil)
		lSWNHaveShape := c.a.NewLabel()
		c.a.CBNZ(arm64.X3, lSWNHaveShape)
		c.a.LDRB(arm64.X5, arm64.X2, jitTblFlags)
		c.branchBitSet(arm64.X5, jitTblFlagHashBit, c.cold(ipc))
		c.a.LDRW(arm64.X5, arm64.X2, jitTblMetaRef)
		c.a.CBNZ(arm64.X5, c.cold(ipc))
		c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.EQ, doneNoReuse)
		c.a.B(c.cold(ipc))
		c.a.Bind(lSWNHaveShape)
		// Only bypass Go cold on nil-absent when IC is already populated (matches interp_cold.go:1369).
		if c.bp.icSlots[ipc] >= 0 {
			c.loadICPtr(ipc, arm64.X4)
			c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
			c.a.CMPImm(arm64.X5, uint32(icEmpty))
			c.a.BCond(arm64.EQ, c.cold(ipc))
		}
		c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.MOVImm32(arm64.X3, uint32(w.B())|jitDictOpSetFieldWalk)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.CBNZ(arm64.X9, doneNoReuse)
		c.a.B(c.cold(ipc))

		c.a.Bind(lSetWalk)
		c.a.CBZ(arm64.X3, c.cold(ipc))
		c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
		c.a.MOVImm32(arm64.X3, uint32(w.B())|jitDictOpSetFieldWalk)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.CBNZ(arm64.X9, doneNoReuse)
		c.a.B(c.cold(ipc))

		c.a.Bind(lGrowSlots)
		c.a.MOVImm32(arm64.X3, jitDictOpGrowSlots2To4)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.CBNZ(arm64.X9, doneNoReuse)
		c.a.B(c.cold(ipc))

		c.a.Bind(lCheckMetaNew)
		c.a.CMPImm(arm64.X5, uint32(icMetaNewIndex))
		c.a.BCond(arm64.NE, c.cold(ipc))
		// emitMetaFieldHelper expects X4 to be the primary *ICEntry (not a *polyEntry).
		c.loadICPtr(ipc, arm64.X6)
		c.a.CMP(arm64.X4, arm64.X6)
		c.a.BCond(arm64.NE, c.cold(ipc))
		if !c.needMetaNew {
			c.needMetaNew = true
			c.metaNewLbl = c.a.NewLabel()
		}
		c.a.STP(arm64.X0, arm64.X1, a64Ctx, jitCtxOptSpill)
		packed := (uint64(ipc) << 24) | (uint64(w.B()) << 8) | uint64(w.A())
		c.a.MOVImm64(arm64.X9, packed)
		c.a.B(c.metaNewLbl)
	})
}

// emitMetaFieldHelper emits one shared per-function dispatcher for cached monomorphic
// Lua __index (GETFIELD) or __newindex (SETFIELD) metamethods.
// Entry: X2=*Table, X4=*ICEntry (primary, shapeRef already matched),
// X9=packed(ipc<<24 | finishReg<<16 | keyConst<<8 | objSlot),
// and for isNewIndex: optSpill[0..1] = (valBits, valTag).
func (c *a64Baseline) emitMetaFieldHelper(isNewIndex bool) {
	if isNewIndex {
		c.a.Bind(c.metaNewLbl)
	} else {
		c.a.Bind(c.metaIdxLbl)
	}
	c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+16)
	lCold := c.a.NewLabel()
	lPoll := c.a.NewLabel()

	c.a.LDR(arm64.X6, a64Ctx, jitCtxFastRecDepth)
	c.a.CBNZ(arm64.X6, lCold)

	c.a.LDR(arm64.X6, arm64.X4, jitICEpoch)
	c.a.LDR(arm64.X7, a64Ctx, jitCtxProtoEpoch)
	c.a.CMP(arm64.X6, arm64.X7)
	c.a.BCond(arm64.NE, lCold)

	// If key is in shape (ic.slot >= 0), verify own slot is still nil.
	lSlotOK := c.a.NewLabel()
	c.a.LDRSW(arm64.X6, arm64.X4, jitICSlot)
	c.a.TBNZ(arm64.X6, 63, lSlotOK)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.LDR(arm64.X8, arm64.X7, jitValTag)
	c.a.CMPImm(arm64.X8, uint32(tagNil))
	c.a.BCond(arm64.NE, lCold)
	c.a.Bind(lSlotOK)

	// Verify cached metamethod is a compiled non-vararg Lua closure.
	c.a.LDP(arm64.X6, arm64.X8, arm64.X4, jitICVal)
	c.a.CMPImm(arm64.X8, uint32(tagClosure))
	c.a.BCond(arm64.NE, lCold)
	c.emitResolveSmall(arm64.X6, arm64.X7, arm64.X8) // X7 = callee *Closure
	c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITProtoCap)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.HS, lCold)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITEntries)
	c.a.LDRReg(arm64.X16, arm64.X9, arm64.X8, true) // X16 = callee entryPC
	c.a.CMPImm(arm64.X16, 4096)
	c.a.BCond(arm64.LO, lCold)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxProtos)
	c.a.LDRReg(arm64.X10, arm64.X9, arm64.X8, true) // X10 = callee *boundProto
	c.a.LDRB(arm64.X9, arm64.X10, jitBPIsVararg)
	c.a.CBNZ(arm64.X9, lCold)

	// Thread, frame, callDepth, and stack headroom guards.
	c.a.LDR(arm64.X12, a64Ctx, jitCtxTh)
	c.a.LDRW(arm64.X9, arm64.X12, jitThCallDepthGen)
	c.a.CBZ(arm64.X9, lCold)
	c.a.LDR(arm64.X13, arm64.X12, jitThNFrame)
	c.a.LDR(arm64.X9, arm64.X12, jitThFramesCap)
	c.a.CMP(arm64.X13, arm64.X9)
	c.a.BCond(arm64.GE, lCold)
	c.a.LDR(arm64.X11, a64Ctx, jitCtxCurCF)
	c.a.LDRB(arm64.X9, arm64.X11, jitCFCallDepthSlots)
	c.a.CBNZ(arm64.X9, lCold)
	c.a.LDRB(arm64.X9, arm64.X11, jitCFFinish)
	c.a.CBNZ(arm64.X9, lCold)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxStateNCCalls)
	c.a.LDR(arm64.X9, arm64.X9, 0)
	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.CMPImm(arm64.X9, uint32(jitMaxCCalls))
	c.a.BCond(arm64.GE, lCold)

	nargs := 2
	nresults := uint64(1)
	finishCode := jitFinishSetReg
	if isNewIndex {
		nargs = 3
		nresults = 0
		finishCode = jitFinishSetDrop
	}
	// X14 = funcIdx = callerBase + caller.maxStack; X15 = newBase = funcIdx + 1
	c.a.LDR(arm64.X14, a64Ctx, jitCtxBase)
	if c.isTramp {
		c.a.LDR(arm64.X9, a64Ctx, jitCtxCurBP)
		c.a.LDRB(arm64.X9, arm64.X9, jitBPMaxStack)
		c.a.ADD(arm64.X14, arm64.X14, arm64.X9)
	} else {
		c.a.ADDImm(arm64.X14, arm64.X14, uint32(c.bp.maxStack))
	}
	c.a.ADDImm(arm64.X15, arm64.X14, 1)
	c.a.LDRB(arm64.X9, arm64.X10, jitBPMaxStack)
	c.a.ADD(arm64.X9, arm64.X15, arm64.X9)
	c.a.ADDImm(arm64.X9, arm64.X9, uint32(nargs+stackSlack))
	c.a.LDR(arm64.X2, arm64.X12, jitThStackLen)
	c.a.CMP(arm64.X9, arm64.X2)
	c.a.BCond(arm64.GT, lCold)

	// Poll check before mutating frame or call-depth state.
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, lPoll)

	// Commit call depth on callerCF.
	c.a.LDR(arm64.X9, a64Ctx, jitCtxStateNCCalls)
	c.a.LDR(arm64.X2, arm64.X9, 0)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	c.a.STR(arm64.X2, arm64.X9, 0)
	c.a.LDRH(arm64.X2, arm64.X12, jitThCallDepthHeldCount)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	c.a.STRH(arm64.X2, arm64.X12, jitThCallDepthHeldCount)

	c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+16)
	c.a.LSRImm(arm64.X2, arm64.X2, 24)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	c.a.STR(arm64.X2, arm64.X11, jitCFPC)
	c.a.MOVZ(arm64.X2, 1, 0)
	c.a.STRB(arm64.X2, arm64.X11, jitCFDirty)
	c.a.STR(arm64.X14, arm64.X11, jitCFOldTop)
	c.a.MOVZ(arm64.X2, uint16(finishCode), 0)
	c.a.STRB(arm64.X2, arm64.X11, jitCFFinish)
	if isNewIndex {
		c.a.STRB(arm64.XZR, arm64.X11, jitCFFinishReg)
	} else {
		c.a.LDRB(arm64.X2, a64Ctx, jitCtxOptSpill+18)
		c.a.STRB(arm64.X2, arm64.X11, jitCFFinishReg)
	}
	c.a.STRB(arm64.XZR, arm64.X11, jitCFFinishFlag)
	c.a.LDRW(arm64.X2, arm64.X12, jitThCallDepthGen)
	c.a.STRW(arm64.X2, arm64.X11, jitCFCallDepthGen)
	c.a.MOVZ(arm64.X2, 1, 0)
	c.a.STRB(arm64.X2, arm64.X11, jitCFCallDepthSlots)
	c.a.STRB(arm64.X2, arm64.X11, jitCFFinishDepthSlots)

	// Populate callee frameLua at nf = curCF + jitCFSize.
	c.a.ADDImm(arm64.X11, arm64.X11, uint32(jitCFSize))
	lClean := c.a.NewLabel()
	c.a.LDRB(arm64.X2, arm64.X11, jitCFDirty)
	c.a.CBZ(arm64.X2, lClean)
	for off := int32(0); off < jitCFSize; off += 8 {
		c.a.STR(arm64.XZR, arm64.X11, off)
	}
	c.a.Bind(lClean)
	c.a.LDRW(arm64.X6, arm64.X7, jitClSelf)
	c.a.STRW(arm64.X6, arm64.X11, jitCFClRef)
	c.a.STR(arm64.X15, arm64.X11, jitCFBase)
	c.a.STR(arm64.X14, arm64.X11, jitCFFuncIdx)
	c.a.STR(arm64.XZR, arm64.X11, jitCFPC)
	if nresults == 0 {
		c.a.STR(arm64.XZR, arm64.X11, jitCFNResults)
	} else {
		c.a.MOVZ(arm64.X2, uint16(nresults), 0)
		c.a.STR(arm64.X2, arm64.X11, jitCFNResults)
	}
	c.a.MOVImm64(arm64.X2, ^uint64(0))
	c.a.STR(arm64.X2, arm64.X11, jitCFOldPC)
	c.a.STR(arm64.X11, a64Ctx, jitCtxCurCF)
	c.a.STRW(arm64.X6, a64Ctx, jitCtxCurClRef)

	// Copy [cl, obj, key(, val)] into stack[funcIdx..funcIdx+nargs].
	c.a.ADDShift(arm64.X4, a64Stack, arm64.X14, arm64.ShiftLSL, 4) // X4 = &stack[funcIdx]
	c.a.MOVZ(arm64.X2, uint16(tagClosure), 0)
	c.a.STP(arm64.X6, arm64.X2, arm64.X4, 0)
	// obj
	c.a.LDRB(arm64.X2, a64Ctx, jitCtxOptSpill+16)
	c.a.ADDShift(arm64.X2, a64Regs, arm64.X2, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X2, 0)
	c.a.STP(arm64.X0, arm64.X1, arm64.X4, 16)
	// key (from caller's ctx.consts, dynamic offset avoids LDP 512 range limit)
	c.a.LDRB(arm64.X2, a64Ctx, jitCtxOptSpill+17)
	c.a.ADDShift(arm64.X2, a64Consts, arm64.X2, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X2, 0)
	c.a.STP(arm64.X0, arm64.X1, arm64.X4, 32)
	if isNewIndex {
		c.a.LDP(arm64.X0, arm64.X1, a64Ctx, jitCtxOptSpill)
		c.a.STP(arm64.X0, arm64.X1, arm64.X4, 48)
	}

	// Nil-fill [newBase + nargs .. newBase + calleeMaxStack).
	c.a.LDRB(arm64.X9, arm64.X10, jitBPMaxStack)
	c.a.SUBSImm(arm64.X2, arm64.X9, uint32(nargs))
	lNilDone := c.a.NewLabel()
	c.a.BCond(arm64.LE, lNilDone)
	c.a.ADDImm(arm64.X4, arm64.X4, uint32((1+nargs)*16))
	c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
	lNilLoop := c.a.NewLabel()
	c.a.Bind(lNilLoop)
	c.a.STP(arm64.XZR, arm64.X1, arm64.X4, 0)
	c.a.ADDImm(arm64.X4, arm64.X4, 16)
	c.a.SUBSImm(arm64.X2, arm64.X2, 1)
	c.a.BCond(arm64.NE, lNilLoop)
	c.a.Bind(lNilDone)

	// Update th.nframe, th.highFrames, th.top, th.highStack.
	c.a.ADDImm(arm64.X2, arm64.X13, 1)
	c.a.STR(arm64.X2, arm64.X12, jitThNFrame)
	c.a.LDR(arm64.X3, arm64.X12, jitThHighFrames)
	lHFOK := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X3)
	c.a.BCond(arm64.LE, lHFOK)
	c.a.STR(arm64.X2, arm64.X12, jitThHighFrames)
	c.a.Bind(lHFOK)
	c.a.ADD(arm64.X9, arm64.X15, arm64.X9) // frameEnd = newBase + maxStack
	c.a.STR(arm64.X9, arm64.X12, jitThTop)
	c.a.LDR(arm64.X3, arm64.X12, jitThHighStack)
	lHSOK := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X3)
	c.a.BCond(arm64.LE, lHSOK)
	c.a.STR(arm64.X9, arm64.X12, jitThHighStack)
	c.a.Bind(lHSOK)

	// Switch ctx & pinned regs to callee and tail-jump to X16.
	c.a.STR(arm64.X13, a64Ctx, jitCtxCI)
	c.a.STR(arm64.X15, a64Ctx, jitCtxBase)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X15, arm64.ShiftLSL, 4)

	// Use X12 (not X2) so overlay.py's jitClUpvalsRef anchor count remains 2.
	c.a.LDRW(arm64.X12, arm64.X7, jitClUpvalsRef)
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.CBZ(arm64.X12, lNoUv)
	c.emitResolveSmall(arm64.X12, a64ClUpvals, arm64.X8)
	c.a.B(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVZ(a64ClUpvals, 0, 0)

	c.a.Bind(lCheckBP)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxCurBP)
	lSameBP := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X10)
	c.a.BCond(arm64.EQ, lSameBP)
	c.a.STR(arm64.X10, a64Ctx, jitCtxCurBP)
	c.a.LDR(a64Consts, arm64.X10, jitBPConsts)
	c.a.LDR(a64IC, arm64.X10, jitBPIC)
	c.a.LDRW(arm64.X3, arm64.X7, jitClProtoIdx)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxJITPCTables)
	c.a.LDRReg(arm64.X3, arm64.X2, arm64.X3, true)
	c.a.STR(arm64.X3, a64Ctx, jitCtxCurPCTable)
	c.a.Bind(lSameBP)
	c.a.BR(arm64.X16)

	c.a.Bind(lCold)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+16)
	c.a.LSRImm(arm64.X1, arm64.X1, 24)
	c.a.STR(arm64.X1, a64Ctx, jitCtxPC)
	c.a.MOVImm64(arm64.X0, jitExitCold)
	c.a.BR(a64Epilogue)

	c.a.Bind(lPoll)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+16)
	c.a.LSRImm(arm64.X1, arm64.X1, 24)
	c.a.STR(arm64.X1, a64Ctx, jitCtxPC)
	c.a.MOVImm64(arm64.X0, jitExitPoll)
	c.a.BR(a64Epilogue)
}

func (c *a64Baseline) emitVarargPrep(ipc int, _ bytecode.Instruction) {
	if c.bp.proto.Flag&bytecode.PFVarargTable != 0 {
		c.a.B(c.cold(ipc))
		return
	}
	nparams := int64(c.bp.numParams)
	maxStack := int64(c.bp.maxStack)

	// X8=th, X9=cf, X0=oldBase, X1=nactual, X2=nactual2, X3=newBase, X4=stackLen-slack.
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxCurCF)
	c.a.LDR(arm64.X0, arm64.X9, jitCFBase)
	c.a.LDR(arm64.X1, arm64.X8, jitThTop)
	c.a.SUB(arm64.X1, arm64.X1, arm64.X0)
	c.a.CMPImm(arm64.X1, 0)
	c.a.CSEL(arm64.X1, arm64.X1, arm64.XZR, arm64.GE)

	c.a.LDR(arm64.X4, arm64.X8, jitThStackLen)
	c.a.ADD(arm64.X5, arm64.X0, arm64.X1)
	c.a.CMP(arm64.X5, arm64.X4)
	c.a.BCond(arm64.GT, c.cold(ipc))

	c.a.MOV(arm64.X2, arm64.X1)
	if nparams > 0 {
		c.a.MOVImm64(arm64.X5, uint64(nparams))
		c.a.CMP(arm64.X2, arm64.X5)
		c.a.CSEL(arm64.X2, arm64.X2, arm64.X5, arm64.GE)
	}
	c.a.ADD(arm64.X3, arm64.X0, arm64.X2)
	c.a.ADDImm(arm64.X3, arm64.X3, 1) // newBase
	c.a.ADDImm(arm64.X5, arm64.X3, uint32(maxStack))
	c.a.SUBImm(arm64.X4, arm64.X4, uint32(stackSlack))
	c.a.CMP(arm64.X5, arm64.X4)
	c.a.BCond(arm64.GT, c.cold(ipc))

	// Copy func slot to newFunc (= newBase - 1).
	c.a.LDR(arm64.X4, arm64.X9, jitCFFuncIdx)
	c.a.ADDShift(arm64.X4, a64Stack, arm64.X4, arm64.ShiftLSL, 4)
	c.a.SUBImm(arm64.X5, arm64.X3, 1)
	c.a.ADDShift(arm64.X5, a64Stack, arm64.X5, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X6, arm64.X7, arm64.X4, 0)
	c.a.STP(arm64.X6, arm64.X7, arm64.X5, 0)

	// Move fixed params [0..nparams) from oldBase to newBase and nil-fill old slots.
	c.a.MOVZ(arm64.X10, uint16(tagNil), 0)
	if nparams > 0 {
		c.a.ADDShift(arm64.X4, a64Stack, arm64.X0, arm64.ShiftLSL, 4)
		c.a.ADDShift(arm64.X5, a64Stack, arm64.X3, arm64.ShiftLSL, 4)
		if nparams <= 8 {
			for i := int64(0); i < nparams; i++ {
				lNil := c.a.NewLabel()
				lNext := c.a.NewLabel()
				c.a.CMPImm(arm64.X1, uint32(i))
				c.a.BCond(arm64.LE, lNil)
				c.a.LDP(arm64.X6, arm64.X7, arm64.X4, int32(i*16))
				c.a.STP(arm64.X6, arm64.X7, arm64.X5, int32(i*16))
				c.a.B(lNext)
				c.a.Bind(lNil)
				c.a.STP(arm64.XZR, arm64.X10, arm64.X5, int32(i*16))
				c.a.Bind(lNext)
				c.a.STP(arm64.XZR, arm64.X10, arm64.X4, int32(i*16))
			}
		} else {
			c.a.MOVImm64(arm64.X0, uint64(nparams))
			lParamLoop := c.a.NewLabel()
			lParamNil := c.a.NewLabel()
			lParamNext := c.a.NewLabel()
			c.a.Bind(lParamLoop)
			c.a.CMPImm(arm64.X1, 0)
			c.a.BCond(arm64.LE, lParamNil)
			c.a.LDP(arm64.X6, arm64.X7, arm64.X4, 0)
			c.a.STP(arm64.X6, arm64.X7, arm64.X5, 0)
			c.a.SUBImm(arm64.X1, arm64.X1, 1)
			c.a.B(lParamNext)
			c.a.Bind(lParamNil)
			c.a.STP(arm64.XZR, arm64.X10, arm64.X5, 0)
			c.a.Bind(lParamNext)
			c.a.STP(arm64.XZR, arm64.X10, arm64.X4, 0)
			c.a.ADDImm(arm64.X4, arm64.X4, 16)
			c.a.ADDImm(arm64.X5, arm64.X5, 16)
			c.a.SUBSImm(arm64.X0, arm64.X0, 1)
			c.a.BCond(arm64.NE, lParamLoop)
		}
	}

	if maxStack > nparams {
		c.a.ADDImm(arm64.X5, arm64.X3, uint32(nparams))
		c.a.ADDShift(arm64.X5, a64Stack, arm64.X5, arm64.ShiftLSL, 4)
		c.a.MOVImm64(arm64.X1, uint64(maxStack-nparams))
		lFill := c.a.NewLabel()
		c.a.Bind(lFill)
		c.a.STP(arm64.XZR, arm64.X10, arm64.X5, 0)
		c.a.ADDImm(arm64.X5, arm64.X5, 16)
		c.a.SUBSImm(arm64.X1, arm64.X1, 1)
		c.a.BCond(arm64.NE, lFill)
	}

	c.a.STR(arm64.X3, arm64.X9, jitCFBase)
	if nparams > 0 {
		c.a.SUBImm(arm64.X2, arm64.X2, uint32(nparams))
	}
	c.a.STR(arm64.X2, arm64.X9, jitCFNExtraArgs)
	c.a.ADDImm(arm64.X5, arm64.X3, uint32(maxStack))
	c.a.STR(arm64.X5, arm64.X8, jitThTop)
	lNoHigh := c.a.NewLabel()
	c.a.LDR(arm64.X6, arm64.X8, jitThHighStack)
	c.a.CMP(arm64.X5, arm64.X6)
	c.a.BCond(arm64.LE, lNoHigh)
	c.a.STR(arm64.X5, arm64.X8, jitThHighStack)
	c.a.Bind(lNoHigh)
	c.a.STR(arm64.X3, a64Ctx, jitCtxBase)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X3, arm64.ShiftLSL, 4)
	c.a.STR(a64Regs, a64Ctx, jitCtxRegs)
}

func (c *a64Baseline) emitVararg(ipc int, w bytecode.Instruction) {
	if w.K() || c.bp.proto.Flag&bytecode.PFVarargTable != 0 {
		c.a.B(c.cold(ipc))
		return
	}
	a := w.A()
	want := w.C() - 1
	maxStack := uint32(c.bp.maxStack)

	// X8=th, X9=cf, X0=nextra, X1=base, X2=base-1.
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxCurCF)
	c.a.LDRW(arm64.X4, arm64.X9, jitCFVarargTabRef)
	c.a.CBNZ(arm64.X4, c.cold(ipc))
	c.a.LDR(arm64.X0, arm64.X9, jitCFNExtraArgs)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxBase)
	c.a.CMPImm(arm64.X0, 0)
	c.a.BCond(arm64.LT, c.cold(ipc))
	c.a.SUBImm(arm64.X2, arm64.X1, 1)
	c.a.CMP(arm64.X2, arm64.X0)
	c.a.BCond(arm64.LT, c.cold(ipc))

	if want == 1 {
		c.a.ADDImm(arm64.X5, arm64.X1, maxStack)
		c.a.STR(arm64.X5, arm64.X8, jitThTop)
		lZero := c.a.NewLabel()
		lDone := c.a.NewLabel()
		c.a.CBZ(arm64.X0, lZero)
		c.a.SUB(arm64.X2, arm64.X2, arm64.X0)
		c.a.ADDShift(arm64.X2, a64Stack, arm64.X2, arm64.ShiftLSL, 4)
		c.a.LDP(arm64.X4, arm64.X5, arm64.X2, 0)
		c.storeReg(a, arm64.X4, arm64.X5)
		c.a.B(lDone)
		c.a.Bind(lZero)
		c.a.MOVZ(arm64.X5, uint16(tagNil), 0)
		c.storeReg(a, arm64.XZR, arm64.X5)
		c.a.Bind(lDone)
		return
	}

	open := want < 0
	if open {
		c.a.MOV(arm64.X3, arm64.X0) // dstCount = nextra
	} else {
		c.a.MOVImm64(arm64.X3, uint64(want))
	}
	c.a.ADD(arm64.X4, arm64.X1, arm64.X3)
	c.a.ADDImm(arm64.X4, arm64.X4, uint32(a+4))
	c.a.LDR(arm64.X5, arm64.X8, jitThStackLen)
	c.a.SUBImm(arm64.X5, arm64.X5, uint32(stackSlack))
	c.a.CMP(arm64.X4, arm64.X5)
	c.a.BCond(arm64.GT, c.cold(ipc))

	if open {
		c.a.ADD(arm64.X4, arm64.X1, arm64.X0)
		c.a.ADDImm(arm64.X4, arm64.X4, uint32(a))
	} else {
		c.a.ADDImm(arm64.X4, arm64.X1, maxStack)
	}
	c.a.STR(arm64.X4, arm64.X8, jitThTop)

	c.a.SUB(arm64.X2, arm64.X2, arm64.X0)
	c.a.ADDShift(arm64.X2, a64Stack, arm64.X2, arm64.ShiftLSL, 4) // extraStart
	c.a.ADDImm(arm64.X4, a64Regs, uint32(a*16))                  // dst

	c.a.CMP(arm64.X0, arm64.X3)
	c.a.CSEL(arm64.X5, arm64.X0, arm64.X3, arm64.LE) // ncopy
	c.a.SUB(arm64.X3, arm64.X3, arm64.X5)            // remaining nils
	lCopyDone := c.a.NewLabel()
	lCopy := c.a.NewLabel()
	c.a.CBZ(arm64.X5, lCopyDone)
	c.a.Bind(lCopy)
	c.a.LDP(arm64.X6, arm64.X7, arm64.X2, 0)
	c.a.STP(arm64.X6, arm64.X7, arm64.X4, 0)
	c.a.ADDImm(arm64.X2, arm64.X2, 16)
	c.a.ADDImm(arm64.X4, arm64.X4, 16)
	c.a.SUBSImm(arm64.X5, arm64.X5, 1)
	c.a.BCond(arm64.NE, lCopy)
	c.a.Bind(lCopyDone)

	if !open {
		lNilDone := c.a.NewLabel()
		lNil := c.a.NewLabel()
		c.a.CBZ(arm64.X3, lNilDone)
		c.a.MOVZ(arm64.X7, uint16(tagNil), 0)
		c.a.Bind(lNil)
		c.a.STP(arm64.XZR, arm64.X7, arm64.X4, 0)
		c.a.ADDImm(arm64.X4, arm64.X4, 16)
		c.a.SUBSImm(arm64.X3, arm64.X3, 1)
		c.a.BCond(arm64.NE, lNil)
		c.a.Bind(lNilDone)
	}
}

func (c *a64Baseline) emitGetTabUp(ipc int, w bytecode.Instruction) {
	if !c.loadICPtr(ipc, arm64.X4) {
		c.a.B(c.cold(ipc))
		return
	}
	c.emitLoadUpval(ipc, w.B(), arm64.X0, arm64.X1, arm64.X2, arm64.X3)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X3) // X2 = *Table

	lOwn := c.a.NewLabel()
	lStore := c.a.NewLabel()
	c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
	c.a.CMPImm(arm64.X5, uint32(icEnvSlot))
	c.a.BCond(arm64.NE, lOwn)

	// icEnvSlot: check holderRef == t.self, t.hasHash(), dictGen == ic.epoch
	c.a.LDRW(arm64.X6, arm64.X4, jitICHolderRef)
	c.a.LDRW(arm64.X7, arm64.X2, jitTblSelf)
	c.a.CMPW(arm64.X6, arm64.X7)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRB(arm64.X6, arm64.X2, jitTblFlags)
	c.a.TSTImm(arm64.X6, 1<<jitTblFlagHashBit)
	c.a.BCond(arm64.EQ, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X2, jitTblStorageRef)
	c.emitResolveSmall(arm64.X6, arm64.X6, arm64.X7) // *tableHash
	c.a.LDR(arm64.X7, arm64.X6, jitThashDictGen)
	c.a.LDR(arm64.X8, arm64.X4, jitICEpoch)
	c.a.CMP(arm64.X7, arm64.X8)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X6, jitThashNodesRef)
	c.a.CBZ(arm64.X6, c.cold(ipc))
	c.emitResolveFast(arm64.X6, arm64.X6, arm64.X7) // *hashNode[0]
	c.a.LDRW(arm64.X7, arm64.X4, jitICSlot)
	c.a.ADDShift(arm64.X8, arm64.X7, arm64.X7, arm64.ShiftLSL, 2) // slot * 5
	c.a.ADDShift(arm64.X6, arm64.X6, arm64.X8, arm64.ShiftLSL, 3) // + slot * 40
	c.a.LDP(arm64.X0, arm64.X1, arm64.X6, jitHNodeVal)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lStore)
	c.a.LDRB(arm64.X7, arm64.X4, jitICNoMeta)
	c.a.CBNZ(arm64.X7, lStore)
	c.a.B(c.cold(ipc))

	// icOwnSlot fallback
	c.a.Bind(lOwn)
	c.a.CMPImm(arm64.X5, uint32(icOwnSlot))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X2, jitTblShapeRef)
	c.a.LDRW(arm64.X7, arm64.X4, jitICShapeRef)
	c.a.CMPW(arm64.X6, arm64.X7)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X4, jitICSlot)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lStore)
	c.a.LDRB(arm64.X7, arm64.X4, jitICNoMeta)
	c.a.CBZ(arm64.X7, c.cold(ipc))

	c.a.Bind(lStore)
	c.storeReg(w.A(), arm64.X0, arm64.X1)
}

func (c *a64Baseline) emitSetTabUp(ipc int, w bytecode.Instruction) {
	if !c.loadICPtr(ipc, arm64.X4) {
		c.a.B(c.cold(ipc))
		return
	}
	c.emitLoadUpval(ipc, w.A(), arm64.X8, arm64.X9, arm64.X2, arm64.X3)
	c.a.CMPImm(arm64.X9, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X8, arm64.X2, arm64.X3) // X2 = *Table
	c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
	c.branchBitSet(arm64.X3, jitTblFlagIsProtoBit, c.cold(ipc))

	c.loadRegOrConst(w.K(), w.C(), arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.EQ, c.cold(ipc))

	lOwn := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.LDRB(arm64.X5, arm64.X4, jitICKind)
	c.a.CMPImm(arm64.X5, uint32(icEnvSlot))
	c.a.BCond(arm64.NE, lOwn)
	c.a.LDRW(arm64.X6, arm64.X4, jitICHolderRef)
	c.a.LDRW(arm64.X7, arm64.X2, jitTblSelf)
	c.a.CMPW(arm64.X6, arm64.X7)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRB(arm64.X6, arm64.X2, jitTblFlags)
	c.a.TSTImm(arm64.X6, 1<<jitTblFlagHashBit)
	c.a.BCond(arm64.EQ, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X2, jitTblStorageRef)
	c.emitResolveSmall(arm64.X6, arm64.X6, arm64.X7)
	c.a.LDR(arm64.X7, arm64.X6, jitThashDictGen)
	c.a.LDR(arm64.X8, arm64.X4, jitICEpoch)
	c.a.CMP(arm64.X7, arm64.X8)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X6, jitThashNodesRef)
	c.a.CBZ(arm64.X6, c.cold(ipc))
	c.emitResolveFast(arm64.X6, arm64.X6, arm64.X7)
	c.a.LDRW(arm64.X7, arm64.X4, jitICSlot)
	c.a.ADDShift(arm64.X8, arm64.X7, arm64.X7, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X6, arm64.X6, arm64.X8, arm64.ShiftLSL, 3)
	c.a.LDR(arm64.X8, arm64.X6, jitHNodeVal+jitValTag)
	c.a.CMPImm(arm64.X8, uint32(tagNil))
	c.a.BCond(arm64.EQ, c.cold(ipc))
	// GC write barrier check
	lBarrierOK := c.a.NewLabel()
	c.a.SUBImm(arm64.X8, arm64.X1, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X8, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lBarrierOK)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X8, jitMarkBlackBit, c.cold(ipc))
	c.a.Bind(lBarrierOK)
	c.a.STP(arm64.X0, arm64.X1, arm64.X6, jitHNodeVal)
	c.a.STRB(arm64.XZR, arm64.X2, jitTblTMFlags)
	c.a.B(lDone)

	// icOwnSlot fast path for shape-mode table upvalues (e.g. `u.x = u.x + x`).
	c.a.Bind(lOwn)
	c.a.CMPImm(arm64.X5, uint32(icOwnSlot))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X2, jitTblShapeRef)
	c.a.LDRW(arm64.X7, arm64.X4, jitICShapeRef)
	c.a.CMPW(arm64.X6, arm64.X7)
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.LDRW(arm64.X6, arm64.X4, jitICSlot)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.LDR(arm64.X8, arm64.X7, jitValTag)
	c.a.CMPImm(arm64.X8, uint32(tagNil))
	c.a.BCond(arm64.EQ, c.cold(ipc))
	lOwnBarrierOK := c.a.NewLabel()
	c.a.SUBImm(arm64.X8, arm64.X1, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X8, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lOwnBarrierOK)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X8, jitMarkBlackBit, c.cold(ipc))
	c.a.Bind(lOwnBarrierOK)
	c.a.STP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.Bind(lDone)
}

// --- Calls, TailCalls & Returns (Flat Tail-Jump Native-to-Native Dispatch!) ---

func (c *a64Baseline) emitFastPCall(ipc, a, b, cArg int, lNotPCall, lDone arm64.Label) {
	c.a.LDRW(arm64.X8, a64Ctx, jitCtxPCallIdx)
	c.a.CBZ(arm64.X8, lNotPCall)
	c.a.CMPW(arm64.X5, arm64.X8)
	c.a.BCond(arm64.NE, lNotPCall)

	// Fast native pcall(error, ...) path (0 Go exits, 0 allocs for cArg 1/2 and nil/non-string cArg 3).
	if (b == 2 || b == 3) && cArg >= 1 && cArg <= 3 {
		lNotErr := c.a.NewLabel()
		c.a.LDRW(arm64.X8, a64Ctx, jitCtxErrorIdx)
		c.a.CBZ(arm64.X8, lNotErr)
		c.loadReg(a+1, arm64.X5, arm64.X6)
		c.a.CMPImm(arm64.X6, uint32(tagStaticNative))
		c.a.BCond(arm64.NE, lNotErr)
		c.a.CMPW(arm64.X5, arm64.X8)
		c.a.BCond(arm64.NE, lNotErr)
		c.a.LDR(arm64.X7, a64Ctx, jitCtxStateNCCalls)
		c.a.LDR(arm64.X8, arm64.X7, 0)
		c.a.CMPImm(arm64.X8, jitMaxCCalls-1)
		c.a.BCond(arm64.GE, c.cold(ipc))
		if cArg == 1 {
			c.a.B(lDone)
		} else if cArg == 2 {
			c.a.MOVZ(arm64.X6, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X6)
			c.a.B(lDone)
		} else if b == 2 {
			c.a.LDP(arm64.X5, arm64.X6, a64Ctx, jitCtxNoErrStrVal)
			c.a.CBZ(arm64.X5, c.cold(ipc))
			c.a.MOVZ(arm64.X7, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X7)
			c.storeReg(a+1, arm64.X5, arm64.X6)
			c.a.B(lDone)
		} else {
			c.loadReg(a+2, arm64.X5, arm64.X6)
			c.a.SUBImm(arm64.X7, arm64.X6, uint32(tagFrozenString))
			c.a.CMPImm(arm64.X7, 1)
			c.a.BCond(arm64.LS, c.cold(ipc)) // string arg: exact errorWhere(1) + memErr check in tryFastPCallError
			lNotNil := c.a.NewLabel()
			c.a.CMPImm(arm64.X6, uint32(tagNil))
			c.a.BCond(arm64.NE, lNotNil)
			c.a.LDP(arm64.X5, arm64.X6, a64Ctx, jitCtxNoErrStrVal)
			c.a.CBZ(arm64.X5, c.cold(ipc))
			c.a.Bind(lNotNil)
			c.a.MOVZ(arm64.X7, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X7)
			c.storeReg(a+1, arm64.X5, arm64.X6)
			c.a.B(lDone)
		}
		c.a.Bind(lNotErr)
	}

	// Guard callee is a compiled non-vararg Lua closure.
	c.loadReg(a+1, arm64.X5, arm64.X6)
	c.a.CMPImm(arm64.X6, uint32(tagClosure))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
	c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITProtoCap)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.HS, c.cold(ipc))
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITEntries)
	c.a.LDRReg(arm64.X16, arm64.X9, arm64.X8, true)
	c.a.CMPImm(arm64.X16, 4096)
	c.a.BCond(arm64.LO, c.cold(ipc))
	c.a.LDR(arm64.X9, a64Ctx, jitCtxProtos)
	c.a.LDRReg(arm64.X10, arm64.X9, arm64.X8, true)
	c.a.LDRB(arm64.X11, arm64.X10, jitBPIsVararg)
	c.a.CBNZ(arm64.X11, c.cold(ipc))

	// Check frame, call-depth, and stack headroom.
	c.a.LDR(arm64.X12, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X13, arm64.X12, jitThNFrame)
	c.a.ADDImm(arm64.X14, arm64.X13, 2)
	c.a.LDR(arm64.X15, arm64.X12, jitThFramesCap)
	c.a.CMP(arm64.X14, arm64.X15)
	c.a.BCond(arm64.GT, c.cold(ipc))
	c.a.LDR(arm64.X14, a64Ctx, jitCtxStateNCCalls)
	c.a.LDR(arm64.X15, arm64.X14, 0)
	c.a.CMPImm(arm64.X15, jitMaxCCalls-1)
	c.a.BCond(arm64.GE, c.cold(ipc))
	c.a.LDRH(arm64.X14, arm64.X12, jitThCallDepthHeldCount)
	c.a.MOVImm32(arm64.X15, 65535)
	c.a.CMP(arm64.X14, arm64.X15)
	c.a.BCond(arm64.HS, c.cold(ipc))

	calleeArgs := b - 2
	c.a.LDR(arm64.X14, a64Ctx, jitCtxBase)
	c.a.ADDImm(arm64.X15, arm64.X14, uint32(a+3)) // calleeBase
	c.a.LDRB(arm64.X8, arm64.X10, jitBPMaxStack)
	c.a.ADD(arm64.X9, arm64.X15, arm64.X8) // frameEnd
	c.a.ADDImm(arm64.X11, arm64.X9, uint32(calleeArgs+stackSlack))
	c.a.LDR(arm64.X2, arm64.X12, jitThStackLen)
	c.a.CMP(arm64.X11, arm64.X2)
	c.a.BCond(arm64.GT, c.cold(ipc))

	// Poll check before mutating stack or frames.
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, c.poll(ipc))

	// Shift [f, args...] right by 1 slot and write TrueValue() at regs[a+1].
	for k := b - 1; k >= 1; k-- {
		c.loadReg(a+k, arm64.X2, arm64.X3)
		c.storeReg(a+1+k, arm64.X2, arm64.X3)
	}
	c.a.MOVZ(arm64.X3, uint16(tagTrue), 0)
	c.storeReg(a+1, arm64.XZR, arm64.X3)

	// Save caller PC and populate framePCall at pcallCF = curCF + jitCFSize.
	c.a.LDR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.MOVImm64(arm64.X2, uint64(ipc+1))
	c.a.STR(arm64.X2, arm64.X4, jitCFPC)
	c.a.ADDImm(arm64.X4, arm64.X4, uint32(jitCFSize))
	c.a.LDRB(arm64.X2, arm64.X4, jitCFDirty)
	lPDirty := c.a.NewLabel()
	c.a.CBZ(arm64.X2, lPDirty)
	for off := int32(0); off+16 <= jitCFSize; off += 16 {
		c.a.STP(arm64.XZR, arm64.XZR, arm64.X4, off)
	}
	if jitCFSize%16 != 0 {
		c.a.STR(arm64.XZR, arm64.X4, jitCFSize-8)
	}
	c.a.Bind(lPDirty)
	c.a.MOVZ(arm64.X2, uint16(jitFramePCall), 0)
	c.a.STRB(arm64.X2, arm64.X4, jitCFKind)
	c.a.MOVZ(arm64.X2, 1, 0)
	c.a.STRB(arm64.X2, arm64.X4, jitCFCallDepthSlots)
	c.a.LDRW(arm64.X2, arm64.X12, jitThCallDepthGen)
	c.a.STRW(arm64.X2, arm64.X4, jitCFCallDepthGen)
	c.a.STRW(arm64.XZR, arm64.X4, jitCFClRef)
	c.a.ADDImm(arm64.X2, arm64.X14, uint32(a))
	c.a.STR(arm64.X2, arm64.X4, jitCFFuncIdx)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	c.a.STR(arm64.X2, arm64.X4, jitCFBase)
	c.a.MOVImm64(arm64.X2, uint64(int64(cArg-1)))
	c.a.STR(arm64.X2, arm64.X4, jitCFNResults)
	c.a.LDRW(arm64.X2, a64Ctx, jitCtxPCallIdx)
	c.a.MOVZ(arm64.X3, uint16(tagStaticNative), 0)
	c.a.STP(arm64.X2, arm64.X3, arm64.X4, jitCFNativeFn)
	c.a.LDRW(arm64.X2, arm64.X12, jitThErrFuncSlot)
	c.a.STRW(arm64.X2, arm64.X4, jitCFPrevErrFunc)
	c.a.MOVZ(arm64.X2, 1, 0)
	c.a.STRB(arm64.X2, arm64.X4, jitCFDirty)
	c.a.STRW(arm64.XZR, arm64.X12, jitThErrFuncSlot)

	// Increment s.nCcalls and th.callDepthHeldCount.
	c.a.LDR(arm64.X2, a64Ctx, jitCtxStateNCCalls)
	c.a.LDR(arm64.X3, arm64.X2, 0)
	c.a.ADDImm(arm64.X3, arm64.X3, 1)
	c.a.STR(arm64.X3, arm64.X2, 0)
	c.a.LDRH(arm64.X2, arm64.X12, jitThCallDepthHeldCount)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	c.a.STRH(arm64.X2, arm64.X12, jitThCallDepthHeldCount)

	// Populate callee frameLua at nf = pcallCF + jitCFSize.
	c.a.ADDImm(arm64.X4, arm64.X4, uint32(jitCFSize))
	c.a.LDRB(arm64.X2, arm64.X4, jitCFDirty)
	lNDirty := c.a.NewLabel()
	c.a.CBZ(arm64.X2, lNDirty)
	for off := int32(0); off+16 <= jitCFSize; off += 16 {
		c.a.STP(arm64.XZR, arm64.XZR, arm64.X4, off)
	}
	if jitCFSize%16 != 0 {
		c.a.STR(arm64.XZR, arm64.X4, jitCFSize-8)
	}
	c.a.Bind(lNDirty)
	c.a.ADDImm(arm64.X14, arm64.X14, uint32(a+2)) // calleeFuncIdx
	c.a.STRW(arm64.X5, arm64.X4, jitCFClRef)
	c.a.STR(arm64.X14, arm64.X4, jitCFFuncIdx)
	c.a.STR(arm64.X15, arm64.X4, jitCFBase)
	c.a.STR(arm64.XZR, arm64.X4, jitCFPC)
	c.a.MOVImm64(arm64.X2, ^uint64(0))
	c.a.STR(arm64.X2, arm64.X4, jitCFNResults)
	c.a.STR(arm64.X2, arm64.X4, jitCFOldPC)
	c.a.STR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.STRW(arm64.X5, a64Ctx, jitCtxCurClRef)

	// Nil-fill [calleeBase + calleeArgs .. calleeBase + maxStack).
	c.a.MOVZ(arm64.X3, uint16(calleeArgs), 0)
	lPCNilDone := c.a.NewLabel()
	c.a.CMP(arm64.X3, arm64.X8)
	c.a.BCond(arm64.GE, lPCNilDone)
	c.a.ADD(arm64.X2, arm64.X15, arm64.X3)
	c.a.ADDShift(arm64.X2, a64Stack, arm64.X2, arm64.ShiftLSL, 4)
	c.a.SUB(arm64.X3, arm64.X8, arm64.X3)
	c.a.MOVZ(arm64.X11, uint16(tagNil), 0)
	lPCNil := c.a.NewLabel()
	c.a.Bind(lPCNil)
	c.a.STP(arm64.XZR, arm64.X11, arm64.X2, 0)
	c.a.ADDImm(arm64.X2, arm64.X2, 16)
	c.a.SUBSImm(arm64.X3, arm64.X3, 1)
	c.a.BCond(arm64.NE, lPCNil)
	c.a.Bind(lPCNilDone)

	// Update Thread nframe, highFrames, top, highStack.
	c.a.ADDImm(arm64.X2, arm64.X13, 2)
	c.a.STR(arm64.X2, arm64.X12, jitThNFrame)
	c.a.LDR(arm64.X3, arm64.X12, jitThHighFrames)
	lPCHFOK := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X3)
	c.a.BCond(arm64.LE, lPCHFOK)
	c.a.STR(arm64.X2, arm64.X12, jitThHighFrames)
	c.a.Bind(lPCHFOK)
	c.a.STR(arm64.X9, arm64.X12, jitThTop)
	c.a.LDR(arm64.X3, arm64.X12, jitThHighStack)
	lPCHSOK := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X3)
	c.a.BCond(arm64.LE, lPCHSOK)
	c.a.STR(arm64.X9, arm64.X12, jitThHighStack)
	c.a.Bind(lPCHSOK)

	// Switch ctx & regs to callee and tail-jump to X16.
	c.a.ADDImm(arm64.X13, arm64.X13, 1)
	c.a.STR(arm64.X13, a64Ctx, jitCtxCI)
	c.a.STR(arm64.X15, a64Ctx, jitCtxBase)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X15, arm64.ShiftLSL, 4)
	// Use X12 (not X2) so overlay.py's jitClUpvalsRef anchor count remains 2.
	c.a.LDRW(arm64.X12, arm64.X7, jitClUpvalsRef)
	lPCNoUv := c.a.NewLabel()
	lPCCheckBP := c.a.NewLabel()
	c.a.CBZ(arm64.X12, lPCNoUv)
	c.emitResolveSmall(arm64.X12, a64ClUpvals, arm64.X8)
	c.a.B(lPCCheckBP)
	c.a.Bind(lPCNoUv)
	c.a.MOVZ(a64ClUpvals, 0, 0)
	c.a.Bind(lPCCheckBP)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxCurBP)
	lPCSameBP := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X10)
	c.a.BCond(arm64.EQ, lPCSameBP)
	c.a.STR(arm64.X10, a64Ctx, jitCtxCurBP)
	c.a.LDR(a64Consts, arm64.X10, jitBPConsts)
	c.a.LDR(a64IC, arm64.X10, jitBPIC)
	c.a.LDRW(arm64.X3, arm64.X7, jitClProtoIdx)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxJITPCTables)
	c.a.LDRReg(arm64.X3, arm64.X2, arm64.X3, true)
	c.a.STR(arm64.X3, a64Ctx, jitCtxCurPCTable)
	c.a.Bind(lPCSameBP)
	c.a.BR(arm64.X16)
}

func (c *a64Baseline) emitCall(ipc int, w bytecode.Instruction) {
	a := w.A()
	b := w.B()
	cArg := w.C()
	nargs := b - 1
	c.loadReg(a, arm64.X5, arm64.X6) // fn = (X5, X6)

	hasStatic := b != 0 || cArg == 2
	lCheckStatic := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, uint32(tagClosure))
	if hasStatic {
		c.a.BCond(arm64.NE, lCheckStatic)
	} else {
		c.a.BCond(arm64.NE, c.cold(ipc))
	}

	// Fast self-closure recursive call path (non-vararg, fixed nargs), placed out-of-line so non-recursive calls fall straight through.
	if c.inSelfCall {
		c.a.Bind(c.inSelfCallLbl)
	}
	if c.hasSelfCall && b == int(c.bp.numParams)+1 && (cArg == 1 || cArg == 2) && c.baseCallSelf[ipc] == nil {
		lSelf := c.a.NewLabel()
		c.a.LDRW(arm64.X8, a64Ctx, jitCtxCurClRef)
		c.a.CMPW(arm64.X5, arm64.X8)
		c.a.BCond(arm64.EQ, lSelf)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lSelf)
			c.a.LDR(arm64.X8, a64Ctx, jitCtxFastRecDepth)
			lSelfGo := c.a.NewLabel()
			lSelfFlush := c.a.NewLabel()
			c.a.CMPImm(arm64.X8, jitFastRecMax)
			c.a.BCond(arm64.HS, lSelfFlush)
			c.a.Bind(lSelfGo)
			c.a.LDR(arm64.X12, a64Ctx, jitCtxTh)
			c.a.LDR(arm64.X13, arm64.X12, jitThNFrame)
			c.a.ADD(arm64.X13, arm64.X13, arm64.X8)
			c.a.LDR(arm64.X14, arm64.X12, jitThFramesCap)
			c.a.CMP(arm64.X13, arm64.X14)
			c.a.BCond(arm64.GE, c.cold(ipc))
			needBytes := int64(a+1+int(c.bp.maxStack)+nargs+stackSlack) * 16
			c.emitAddRegImm64(arm64.X9, a64Regs, needBytes, arm64.X11)
			c.a.LDR(arm64.X2, a64Ctx, jitCtxStackEnd)
			c.a.CMP(arm64.X9, arm64.X2)
			c.a.BCond(arm64.HI, c.cold(ipc))
			highBytes := int64(a+1+int(c.bp.maxStack)) * 16
			c.emitAddRegImm64(arm64.X10, a64Regs, highBytes, arm64.X11)
			c.a.LDR(arm64.X2, a64Ctx, jitCtxFastRecHighPtr)
			lSelfHighOK := c.a.NewLabel()
			lSelfBumpHigh := c.a.NewLabel()
			c.a.CMP(arm64.X10, arm64.X2)
			c.a.BCond(arm64.HI, lSelfBumpHigh)
			c.a.Bind(lSelfHighOK)
			c.a.SUBSImm(a64Poll, a64Poll, 1)
			c.a.BCond(arm64.LE, c.poll(ipc))
			c.a.ADDImm(arm64.X11, arm64.X8, 1)
			c.a.STR(arm64.X11, a64Ctx, jitCtxFastRecDepth)
			c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecPtr)
			c.a.ADDShift(arm64.X9, arm64.X9, arm64.X8, arm64.ShiftLSL, 4)
			packed := uint64((a+1)*16) | (uint64(ipc+1) << 16) | (uint64(cArg-1) << 48)
			c.a.MOVImm64(arm64.X11, packed)
			c.a.STR(arm64.X11, arm64.X9, 0)
			if nargs < int(c.bp.numParams) {
				c.a.MOVZ(arm64.X11, uint16(tagNil), 0)
				for p := nargs; p < int(c.bp.numParams); p++ {
					c.storeReg(a+1+p, arm64.XZR, arm64.X11)
				}
			}
			deltaBytes := int64(a+1) * 16
			c.emitAddRegImm64(a64Regs, a64Regs, deltaBytes, arm64.X11)
			c.a.BL(c.pcLabels[0])
			c.emitAddRegImm64(a64Regs, a64Regs, -deltaBytes, arm64.X11)
			if cArg == 2 {
				c.storeReg(a, arm64.X14, arm64.X15)
			}
			c.a.B(c.pcLabels[ipc+1])
			c.deferred = append(c.deferred, func() {
				c.a.Bind(lSelfFlush)
				c.a.LDR(arm64.X16, a64Ctx, jitCtxHelperMatFastRec)
				c.a.BLR(arm64.X16)
				c.a.MOVZ(arm64.X8, 0, 0)
				c.a.B(lSelfGo)
				c.a.Bind(lSelfBumpHigh)
				c.a.STR(arm64.X10, a64Ctx, jitCtxFastRecHighPtr)
				c.a.B(lSelfHighOK)
			})
		})
	} else if !c.bp.isVararg && b != 0 && c.baseCallSelf[ipc] == nil {
		lSelf := c.a.NewLabel()
		c.a.LDRW(arm64.X8, a64Ctx, jitCtxCurClRef)
		c.a.CMPW(arm64.X5, arm64.X8)
		c.a.BCond(arm64.EQ, lSelf)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lSelf)
			c.emitSyncFastRec()
			c.a.LDR(arm64.X12, a64Ctx, jitCtxTh)
			c.a.LDR(arm64.X13, arm64.X12, jitThNFrame)
			c.a.LDR(arm64.X14, arm64.X12, jitThFramesCap)
			c.a.CMP(arm64.X13, arm64.X14)
			c.a.BCond(arm64.GE, c.cold(ipc))
			c.a.LDR(arm64.X14, a64Ctx, jitCtxBase)
			if a > 0 {
				c.a.ADDImm(arm64.X14, arm64.X14, uint32(a))
			}
			c.a.ADDImm(arm64.X15, arm64.X14, 1)
			maxStk := uint32(c.bp.maxStack)
			c.a.ADDImm(arm64.X9, arm64.X15, maxStk)
			c.a.ADDImm(arm64.X11, arm64.X9, uint32(nargs+stackSlack))
			c.a.LDR(arm64.X2, arm64.X12, jitThStackLen)
			c.a.CMP(arm64.X11, arm64.X2)
			c.a.BCond(arm64.GT, c.cold(ipc))
			c.a.SUBSImm(a64Poll, a64Poll, 1)
			c.a.BCond(arm64.LE, c.poll(ipc))
			c.a.LDR(arm64.X4, a64Ctx, jitCtxCurCF)
			c.a.ADDImm(arm64.X4, arm64.X4, uint32(jitCFSize))
			c.a.LDRB(arm64.X11, arm64.X4, jitCFDirty)
			lSelfClean := c.a.NewLabel()
			c.a.CBZ(arm64.X11, lSelfClean)
			for off := int32(0); off+16 <= jitCFSize; off += 16 {
				c.a.STP(arm64.XZR, arm64.XZR, arm64.X4, off)
			}
			if jitCFSize%16 != 0 {
				c.a.STR(arm64.XZR, arm64.X4, jitCFSize-8)
			}
			c.a.Bind(lSelfClean)
			if nargs < int(c.bp.numParams) {
				c.a.MOVZ(arm64.X11, uint16(tagNil), 0)
				for p := nargs; p < int(c.bp.numParams); p++ {
					c.storeReg(a+1+p, arm64.XZR, arm64.X11)
				}
			}
			c.a.SUBImm(arm64.X3, arm64.X4, uint32(jitCFSize))
			c.a.MOVImm64(arm64.X2, uint64(ipc+1))
			c.a.STR(arm64.X2, arm64.X3, jitCFPC)
			c.a.STRW(arm64.X5, arm64.X4, jitCFClRef)
			c.a.STR(arm64.X15, arm64.X4, jitCFBase)
			c.a.STR(arm64.X14, arm64.X4, jitCFFuncIdx)
			c.a.STR(arm64.XZR, arm64.X4, jitCFPC)
			c.a.MOVImm64(arm64.X2, uint64(int64(cArg-1)))
			c.a.STR(arm64.X2, arm64.X4, jitCFNResults)
			c.a.MOVImm64(arm64.X2, ^uint64(0))
			c.a.STR(arm64.X2, arm64.X4, jitCFOldPC)
			c.a.STR(arm64.X4, a64Ctx, jitCtxCurCF)
			c.a.ADDImm(arm64.X2, arm64.X13, 1)
			c.a.STR(arm64.X2, arm64.X12, jitThNFrame)
			c.a.LDR(arm64.X3, arm64.X12, jitThHighFrames)
			lSelfHFOK := c.a.NewLabel()
			c.a.CMP(arm64.X2, arm64.X3)
			c.a.BCond(arm64.LE, lSelfHFOK)
			c.a.STR(arm64.X2, arm64.X12, jitThHighFrames)
			c.a.Bind(lSelfHFOK)
			c.a.STR(arm64.X9, arm64.X12, jitThTop)
			c.a.LDR(arm64.X3, arm64.X12, jitThHighStack)
			lSelfHSOK := c.a.NewLabel()
			c.a.CMP(arm64.X9, arm64.X3)
			c.a.BCond(arm64.LE, lSelfHSOK)
			c.a.STR(arm64.X9, arm64.X12, jitThHighStack)
			c.a.Bind(lSelfHSOK)
			c.a.STR(arm64.X13, a64Ctx, jitCtxCI)
			c.a.STR(arm64.X15, a64Ctx, jitCtxBase)
			c.a.ADDShift(a64Regs, a64Stack, arm64.X15, arm64.ShiftLSL, 4)
			c.a.B(c.pcLabels[0])
		})
	}

	// Fast native-to-native Lua call
	c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8) // X7 = *Closure
	c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)      // X8 = calleeProtoIdx
	if sc := c.baseCallSelf[ipc]; sc != nil {
		c.tryEmitInlineLeafCall(ipc, a, b, cArg, false, sc)
	}
	if c.hasSelfCall {
		lFastSynced := c.a.NewLabel()
		lDoSync := c.a.NewLabel()
		c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X9, lDoSync)
		c.a.Bind(lFastSynced)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lDoSync)
			c.a.LDR(arm64.X16, a64Ctx, jitCtxHelperMatFastRec)
			c.a.BLR(arm64.X16)
			c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
			c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
			c.a.B(lFastSynced)
		})
	}
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITProtoCap)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.HS, c.cold(ipc))
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITEntries)
	c.a.LDRReg(arm64.X16, arm64.X9, arm64.X8, true) // X16 = callee native entryPC
	c.a.CMPImm(arm64.X16, 4096)
	c.a.BCond(arm64.LO, c.cold(ipc))

	c.a.LDR(arm64.X9, a64Ctx, jitCtxProtos)
	c.a.LDRReg(arm64.X10, arm64.X9, arm64.X8, true) // X10 = callee *boundProto
	c.a.LDRB(arm64.X11, arm64.X10, jitBPIsVararg)
	c.a.CBNZ(arm64.X11, c.cold(ipc))

	c.a.LDR(arm64.X12, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X13, arm64.X12, jitThNFrame)
	c.a.LDR(arm64.X14, arm64.X12, jitThFramesCap)
	c.a.CMP(arm64.X13, arm64.X14)
	c.a.BCond(arm64.GE, c.cold(ipc))

	c.a.LDR(arm64.X14, a64Ctx, jitCtxBase)
	if a > 0 {
		c.a.ADDImm(arm64.X14, arm64.X14, uint32(a)) // funcIdx = base + a
	}
	c.a.ADDImm(arm64.X15, arm64.X14, 1) // newBase = funcIdx + 1
	c.a.LDRB(arm64.X8, arm64.X10, jitBPMaxStack)
	c.a.ADD(arm64.X9, arm64.X15, arm64.X8) // frameEnd = newBase + maxStack
	if b == 0 {
		// Open-arg call: X3 = actualNargs = th.top - newBase (>= 0), kept live into lFillNil.
		c.a.LDR(arm64.X3, arm64.X12, jitThTop)
		c.a.SUBS(arm64.X3, arm64.X3, arm64.X15)
		c.a.BCond(arm64.LT, c.cold(ipc))
		c.a.ADD(arm64.X11, arm64.X9, arm64.X3)
		c.a.ADDImm(arm64.X11, arm64.X11, uint32(stackSlack)) // need = newBase + maxStack + actualNargs + stackSlack
	} else {
		c.a.ADDImm(arm64.X11, arm64.X9, uint32(nargs+stackSlack)) // need = newBase + nargs + maxStack + stackSlack (ldo.c:734)
	}
	c.a.LDR(arm64.X2, arm64.X12, jitThStackLen)
	c.a.CMP(arm64.X11, arm64.X2)
	c.a.BCond(arm64.GT, c.cold(ipc))

	// Poll check before mutating frame state so re-entry cleanly retries OP_CALL.
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, c.poll(ipc))

	// Compute nf = curCF + jitCFSize (no MUL!)
	c.a.LDR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.ADDImm(arm64.X4, arm64.X4, uint32(jitCFSize)) // X4 = nf
	c.a.LDRB(arm64.X11, arm64.X4, jitCFDirty)
	lClean := c.a.NewLabel()
	lZeroCF := c.a.NewLabel()
	c.a.CBNZ(arm64.X11, lZeroCF)
	c.a.Bind(lClean)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lZeroCF)
		for off := int32(0); off+16 <= jitCFSize; off += 16 {
			c.a.STP(arm64.XZR, arm64.XZR, arm64.X4, off)
		}
		if jitCFSize%16 != 0 {
			c.a.STR(arm64.XZR, arm64.X4, jitCFSize-8)
		}
		c.a.B(lClean)
	})

	// Fill missing params with nil if nargs < numParams
	c.a.LDRB(arm64.X11, arm64.X10, jitBPNumParams)
	lParamsDone := c.a.NewLabel()
	lFillNil := c.a.NewLabel()
	if b == 0 {
		c.a.CMP(arm64.X3, arm64.X11)
		c.a.BCond(arm64.LT, lFillNil)
	} else {
		c.a.CMPImm(arm64.X11, uint32(nargs))
		c.a.BCond(arm64.HI, lFillNil)
	}
	c.a.Bind(lParamsDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lFillNil)
		if b != 0 {
			c.a.MOVZ(arm64.X3, uint16(nargs), 0)
		}
		c.a.ADD(arm64.X2, arm64.X15, arm64.X3)
		c.a.ADDShift(arm64.X2, a64Stack, arm64.X2, arm64.ShiftLSL, 4)
		c.a.SUB(arm64.X3, arm64.X11, arm64.X3)
		c.a.MOVZ(arm64.X11, uint16(tagNil), 0)
		lNilLoop := c.a.NewLabel()
		c.a.Bind(lNilLoop)
		c.a.STP(arm64.XZR, arm64.X11, arm64.X2, 0)
		c.a.ADDImm(arm64.X2, arm64.X2, 16)
		c.a.SUBSImm(arm64.X3, arm64.X3, 1)
		c.a.BCond(arm64.NE, lNilLoop)
		c.a.B(lParamsDone)
	})

	// The running Lua caller is the frame immediately before nf.
	c.a.SUBImm(arm64.X3, arm64.X4, uint32(jitCFSize))
	c.a.MOVImm64(arm64.X2, uint64(ipc+1))
	c.a.STR(arm64.X2, arm64.X3, jitCFPC)

	// Populate nf
	c.a.STRW(arm64.X5, arm64.X4, jitCFClRef)
	c.a.STR(arm64.X15, arm64.X4, jitCFBase)
	c.a.STR(arm64.X14, arm64.X4, jitCFFuncIdx)
	c.a.STR(arm64.XZR, arm64.X4, jitCFPC)
	c.a.MOVImm64(arm64.X2, uint64(int64(cArg-1)))
	c.a.STR(arm64.X2, arm64.X4, jitCFNResults)
	c.a.MOVImm64(arm64.X2, ^uint64(0))
	c.a.STR(arm64.X2, arm64.X4, jitCFOldPC)
	c.a.STR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.STRW(arm64.X5, a64Ctx, jitCtxCurClRef)

	// Update Thread nframe & high watermarks
	c.a.ADDImm(arm64.X2, arm64.X13, 1)
	c.a.STR(arm64.X2, arm64.X12, jitThNFrame)
	c.a.LDR(arm64.X3, arm64.X12, jitThHighFrames)
	lHFOK := c.a.NewLabel()
	lSetHF := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X3)
	c.a.BCond(arm64.GT, lSetHF)
	c.a.Bind(lHFOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lSetHF)
		c.a.STR(arm64.X2, arm64.X12, jitThHighFrames)
		c.a.B(lHFOK)
	})
	c.a.STR(arm64.X9, arm64.X12, jitThTop)
	c.a.LDR(arm64.X3, arm64.X12, jitThHighStack)
	lHSOK := c.a.NewLabel()
	lSetHS := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X3)
	c.a.BCond(arm64.GT, lSetHS)
	c.a.Bind(lHSOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lSetHS)
		c.a.STR(arm64.X9, arm64.X12, jitThHighStack)
		c.a.B(lHSOK)
	})

	// Switch ctx & pinned regs to callee and tail-jump to X16!
	c.a.STR(arm64.X13, a64Ctx, jitCtxCI)
	c.a.STR(arm64.X15, a64Ctx, jitCtxBase)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X15, arm64.ShiftLSL, 4)

	c.a.LDRW(arm64.X2, arm64.X7, jitClUpvalsRef)
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.CBZ(arm64.X2, lNoUv)
	c.emitResolveSmall(arm64.X2, a64ClUpvals, arm64.X8)
	c.a.B(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVZ(a64ClUpvals, 0, 0)

	c.a.Bind(lCheckBP)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxCurBP)
	lSameBP := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X10)
	c.a.BCond(arm64.EQ, lSameBP)
	c.a.STR(arm64.X10, a64Ctx, jitCtxCurBP)
	c.a.LDR(a64Consts, arm64.X10, jitBPConsts)
	c.a.LDR(a64IC, arm64.X10, jitBPIC)
	c.a.LDRW(arm64.X3, arm64.X7, jitClProtoIdx)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxJITPCTables)
	c.a.LDRReg(arm64.X3, arm64.X2, arm64.X3, true)
	c.a.STR(arm64.X3, a64Ctx, jitCtxCurPCTable)
	c.a.Bind(lSameBP)
	c.a.BR(arm64.X16)

	if !hasStatic {
		return
	}
	// Static builtin calls.
	c.a.Bind(lCheckStatic)
	c.emitSyncFastRec()
	if (cArg == 0 && b != 4 && b != 3) || (cArg != 0 && ((b < 2 && !(b == 0 && cArg == 2)) || cArg < 1 || cArg > 3)) {
		c.a.B(c.cold(ipc))
		return
	}
	c.a.CMPImm(arm64.X6, uint32(tagStaticNative))
	c.a.BCond(arm64.NE, c.cold(ipc))
	lDone := c.pcLabels[ipc+1]
	// Fast inline math.max(a, b) for b==3 && (cArg==2 || cArg==0), matched strictly by intrMathMax.
	if b == 3 && (cArg == 2 || cArg == 0) {
		if c.callHints&hintMax != 0 {
			lNotMax := c.a.NewLabel()
			lMaxFloat := c.a.NewLabel()
			lMaxStore := c.a.NewLabel()
			lMaxKeepA := c.a.NewLabel()
			lMaxKeepAF := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxMaxIdx)
			c.a.CBZ(arm64.X8, lNotMax)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotMax)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			c.loadReg(a+2, arm64.X11, arm64.X12)
			c.a.CMP(arm64.X10, arm64.X12)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.CMPImm(arm64.X10, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lMaxFloat)
			c.a.CBNZ(arm64.X10, c.cold(ipc))
			// int, int: exact Lua 5.5.1 `if a < b then return b end; return a`.
			c.a.CMP(arm64.X9, arm64.X11)
			c.a.BCond(arm64.GE, lMaxKeepA)
			c.a.MOV(arm64.X9, arm64.X11)
			c.a.Bind(lMaxKeepA)
			c.a.B(lMaxStore)
			// float, float: NaN -> cold; else `if a < b then return b end; return a` (preserves -0.0 vs +0.0).
			c.a.Bind(lMaxFloat)
			c.a.FMOVToF(arm64.D0, arm64.X9)
			c.a.FMOVToF(arm64.D1, arm64.X11)
			c.a.FCMP(arm64.D0, arm64.D1)
			c.a.BCond(arm64.VS, c.cold(ipc))
			c.a.BCond(arm64.GE, lMaxKeepAF)
			c.a.MOV(arm64.X9, arm64.X11)
			c.a.Bind(lMaxKeepAF)
			c.a.Bind(lMaxStore)
			c.storeReg(a, arm64.X9, arm64.X10)
			if cArg == 0 {
				c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
				c.a.LDR(arm64.X12, a64Ctx, jitCtxBase)
				c.a.ADDImm(arm64.X12, arm64.X12, uint32(a+1))
				c.a.STR(arm64.X12, arm64.X8, jitThTop)
			}
			c.a.B(lDone)
			c.a.Bind(lNotMax)
		}
		if cArg == 0 {
			c.a.B(c.cold(ipc))
			return
		}
	}
	// Fast inline 1-byte string.sub(s, i, i) for b==4 && (cArg==2 || cArg==0).
	if b == 4 && (cArg == 2 || cArg == 0) {
		if c.callHints&hintSub != 0 {
			lNotSub := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxStrSubIdx)
			c.a.CBZ(arm64.X8, lNotSub)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotSub)
			c.a.LDR(arm64.X13, a64Ctx, jitCtxByteStrsPtr)
			c.a.CBZ(arm64.X13, c.cold(ipc))
			c.loadReg(a+1, arm64.X9, arm64.X10)
			c.a.CMPImm(arm64.X10, uint32(tagString))
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.loadReg(a+2, arm64.X11, arm64.X12)
			c.a.CBNZ(arm64.X12, c.cold(ipc))
			c.loadReg(a+3, arm64.X14, arm64.X12)
			c.a.CBNZ(arm64.X12, c.cold(ipc))
			c.a.CMP(arm64.X11, arm64.X14)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.emitResolveFast(arm64.X9, arm64.X9, arm64.X12) // X9 = *LuaString
			c.a.LDRB(arm64.X12, arm64.X9, jitStrFlags)
			c.branchBitSet(arm64.X12, 1, c.cold(ipc))
			c.a.LDR(arm64.X10, arm64.X9, jitStrLen)
			lSubPos := c.a.NewLabel()
			c.a.CMPImm(arm64.X11, 0)
			c.a.BCond(arm64.GT, lSubPos)
			c.a.ADD(arm64.X11, arm64.X11, arm64.X10)
			c.a.ADDImm(arm64.X11, arm64.X11, 1)
			c.a.Bind(lSubPos)
			c.a.SUBImm(arm64.X11, arm64.X11, 1)
			c.a.CMP(arm64.X11, arm64.X10)
			c.a.BCond(arm64.HS, c.cold(ipc))
			c.a.ADDImm(arm64.X9, arm64.X9, uint32(jitStrHeaderSize))
			c.a.LDRBReg(arm64.X9, arm64.X9, arm64.X11)
			c.a.ADDShift(arm64.X13, arm64.X13, arm64.X9, arm64.ShiftLSL, 2)
			c.a.LDRW(arm64.X9, arm64.X13, 0)
			c.a.CBZ(arm64.X9, c.cold(ipc))
			c.a.MOVZ(arm64.X10, uint16(tagString), 0)
			c.storeReg(a, arm64.X9, arm64.X10)
			if cArg == 0 {
				c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
				c.a.LDR(arm64.X12, a64Ctx, jitCtxBase)
				c.a.ADDImm(arm64.X12, arm64.X12, uint32(a+1))
				c.a.STR(arm64.X12, arm64.X8, jitThTop)
			}
			c.a.B(lDone)
			c.a.Bind(lNotSub)
		}
		if cArg == 0 {
			c.a.B(c.cold(ipc))
			return
		}
	}
	// Fast inline open-arg string.byte(s[, i]) and select("#"|i, ...) for b==0 && cArg==2.
	if b == 0 && cArg == 2 {
		if c.callHints&(hintByte|hintSelect) == 0 {
			c.a.B(c.cold(ipc))
			return
		}
		if c.callHints&hintByte != 0 {
			lNotByte := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxStrByteIdx)
			c.a.CBZ(arm64.X8, lNotByte)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotByte)
			c.a.LDR(arm64.X13, a64Ctx, jitCtxTh)
			c.a.LDR(arm64.X14, a64Ctx, jitCtxBase)
			c.a.LDR(arm64.X12, arm64.X13, jitThTop)
			c.a.SUB(arm64.X12, arm64.X12, arm64.X14)
			c.a.SUBImm(arm64.X12, arm64.X12, uint32(a+1)) // X12 = nargs
			lArg1 := c.a.NewLabel()
			lArg2 := c.a.NewLabel()
			lHavePos := c.a.NewLabel()
			c.a.CMPImm(arm64.X12, 1)
			c.a.BCond(arm64.EQ, lArg1)
			c.a.CMPImm(arm64.X12, 2)
			c.a.BCond(arm64.EQ, lArg2)
			c.a.B(c.cold(ipc))
			c.a.Bind(lArg1)
			c.a.MOVZ(arm64.X11, 1, 0)
			c.a.B(lHavePos)
			c.a.Bind(lArg2)
			c.loadReg(a+2, arm64.X11, arm64.X12)
			c.a.CBNZ(arm64.X12, c.cold(ipc))
			c.a.Bind(lHavePos)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			c.a.CMPImm(arm64.X10, uint32(tagString))
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.emitResolveFast(arm64.X9, arm64.X9, arm64.X12)
			c.a.LDRB(arm64.X12, arm64.X9, jitStrFlags)
			c.branchBitSet(arm64.X12, 1, c.cold(ipc))
			c.a.LDR(arm64.X10, arm64.X9, jitStrLen)
			lPosNonNeg := c.a.NewLabel()
			c.a.CMPImm(arm64.X11, 0)
			c.a.BCond(arm64.GE, lPosNonNeg)
			c.a.ADD(arm64.X11, arm64.X11, arm64.X10)
			c.a.ADDImm(arm64.X11, arm64.X11, 1)
			c.a.Bind(lPosNonNeg)
			c.a.SUBImm(arm64.X11, arm64.X11, 1)
			c.a.CMP(arm64.X11, arm64.X10)
			c.a.BCond(arm64.HS, c.cold(ipc))
			c.a.ADDImm(arm64.X9, arm64.X9, uint32(jitStrHeaderSize))
			c.a.LDRBReg(arm64.X9, arm64.X9, arm64.X11)
			c.a.ADDImm(arm64.X14, arm64.X14, uint32(c.bp.maxStack))
			c.a.STR(arm64.X14, arm64.X13, jitThTop)
			c.storeReg(a, arm64.X9, arm64.XZR)
			c.a.B(lDone)
			c.a.Bind(lNotByte)
		}
		if c.callHints&hintSelect != 0 {
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxSelectIdx)
			c.a.CBZ(arm64.X8, c.cold(ipc))
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.LDR(arm64.X13, a64Ctx, jitCtxTh)
			c.a.LDR(arm64.X14, a64Ctx, jitCtxBase)
			c.a.LDR(arm64.X12, arm64.X13, jitThTop)
			c.a.SUB(arm64.X12, arm64.X12, arm64.X14)
			c.a.SUBImm(arm64.X12, arm64.X12, uint32(a+1)) // X12 = nargs
			c.a.CMPImm(arm64.X12, 1)
			c.a.BCond(arm64.LT, c.cold(ipc))
			c.a.SUBImm(arm64.X12, arm64.X12, 1) // X12 = extra count
			c.loadReg(a+1, arm64.X9, arm64.X10)
			lSelHash := c.a.NewLabel()
			c.a.CMPImm(arm64.X10, uint32(tagString))
			c.a.BCond(arm64.EQ, lSelHash)
			c.a.CBNZ(arm64.X10, c.cold(ipc))
			c.a.CMPImm(arm64.X9, 1)
			c.a.BCond(arm64.LT, c.cold(ipc))
			c.a.CMP(arm64.X9, arm64.X12)
			c.a.BCond(arm64.GT, c.cold(ipc))
			c.a.ADDShift(arm64.X9, a64Regs, arm64.X9, arm64.ShiftLSL, 4)
			c.a.ADDImm(arm64.X9, arm64.X9, uint32((a+1)*16))
			c.a.LDP(arm64.X10, arm64.X11, arm64.X9, 0)
			c.a.ADDImm(arm64.X14, arm64.X14, uint32(c.bp.maxStack))
			c.a.STR(arm64.X14, arm64.X13, jitThTop)
			c.storeReg(a, arm64.X10, arm64.X11)
			c.a.B(lDone)
			c.a.Bind(lSelHash)
			c.emitResolveFast(arm64.X9, arm64.X9, arm64.X11)
			c.a.LDRB(arm64.X11, arm64.X9, jitStrFlags)
			c.branchBitSet(arm64.X11, 1, c.cold(ipc))
			c.a.LDR(arm64.X11, arm64.X9, jitStrLen)
			c.a.CMPImm(arm64.X11, 1)
			c.a.BCond(arm64.LT, c.cold(ipc))
			c.a.LDRB(arm64.X11, arm64.X9, jitStrHeaderSize)
			c.a.CMPImm(arm64.X11, '#')
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.ADDImm(arm64.X14, arm64.X14, uint32(c.bp.maxStack))
			c.a.STR(arm64.X14, arm64.X13, jitThTop)
			c.storeReg(a, arm64.X12, arm64.XZR)
			c.a.B(lDone)
			return
		}
		c.a.B(c.cold(ipc))
		return
	}
	// luaB_assert returns its inputs on success. A statement discards
	// them all. For a single result, specialize only sites identified
	// by Tier-2 feedback. Failed guards leave all arguments untouched.
	if c.callHints&hintAssert != 0 && (cArg == 1 || (cArg == 2 && c.assertCalls[ipc])) {
		lAfterAssert := c.a.NewLabel()
		c.a.LDRW(arm64.X8, a64Ctx, jitCtxAssertIdx)
		c.a.CBZ(arm64.X8, lAfterAssert)
		c.a.CMP(arm64.X5, arm64.X8)
		c.a.BCond(arm64.NE, lAfterAssert)
		c.loadReg(a+1, arm64.X9, arm64.X10)
		c.a.SUBImm(arm64.X10, arm64.X10, uint32(tagNil))
		c.a.CMPImm(arm64.X10, 1)
		c.a.BCond(arm64.LS, c.cold(ipc))
		if cArg == 2 {
			c.loadReg(a+1, arm64.X9, arm64.X10)
			c.storeReg(a, arm64.X9, arm64.X10)
		}
		c.a.B(lDone)
		c.a.Bind(lAfterAssert)
	}
	if cArg == 2 {
		if c.callHints&hintSqrt != 0 {
			lCheckAbs := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxSqrtIdx)
			c.a.CBZ(arm64.X8, lCheckAbs)
			c.a.CMP(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lCheckAbs)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			lSqrtF := c.a.NewLabel()
			c.a.CMPImm(arm64.X10, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lSqrtF)
			c.a.CBNZ(arm64.X10, c.cold(ipc))
			c.a.SCVTF(arm64.D0, arm64.X9)
			c.a.FSQRT(arm64.D0, arm64.D0)
			c.a.FMOVToG(arm64.X9, arm64.D0)
			c.a.MOVZ(arm64.X10, uint16(tagFloat), 0)
			c.storeReg(a, arm64.X9, arm64.X10)
			c.a.B(lDone)
			c.a.Bind(lSqrtF)
			c.a.FMOVToF(arm64.D0, arm64.X9)
			c.a.FSQRT(arm64.D0, arm64.D0)
			c.a.FMOVToG(arm64.X9, arm64.D0)
			c.storeReg(a, arm64.X9, arm64.X10)
			c.a.B(lDone)
			c.a.Bind(lCheckAbs)
		}
		if c.callHints&hintAbs != 0 {
			lCheckNext := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxAbsIdx)
			c.a.CBZ(arm64.X8, lCheckNext)
			c.a.CMP(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lCheckNext)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			lAbsF := c.a.NewLabel()
			c.a.CMPImm(arm64.X10, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lAbsF)
			c.a.CBNZ(arm64.X10, c.cold(ipc))
			c.a.CMPImm(arm64.X9, 0)
			c.a.CNEG(arm64.X9, arm64.X9, arm64.LT)
			c.storeReg(a, arm64.X9, arm64.XZR)
			c.a.B(lDone)
			c.a.Bind(lAbsF)
			c.a.FMOVToF(arm64.D0, arm64.X9)
			c.a.FABS(arm64.D0, arm64.D0)
			c.a.FMOVToG(arm64.X9, arm64.D0)
			c.storeReg(a, arm64.X9, arm64.X10)
			c.a.B(lDone)
			c.a.Bind(lCheckNext)
		}
		if c.callHints&hintFloor != 0 && b == 2 {
			lNotFloor := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxFloorIdx)
			c.a.CBZ(arm64.X8, lNotFloor)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotFloor)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			lFloorF := c.a.NewLabel()
			lFloorRetF := c.a.NewLabel()
			c.a.CMPImm(arm64.X10, uint32(tagFloat))
			c.a.BCond(arm64.EQ, lFloorF)
			c.a.CBNZ(arm64.X10, c.cold(ipc))
			c.storeReg(a, arm64.X9, arm64.XZR)
			c.a.B(lDone)
			c.a.Bind(lFloorF)
			c.a.FMOVToF(arm64.D0, arm64.X9)
			c.a.FRINTM(arm64.D0, arm64.D0)
			c.a.FCMP(arm64.D0, arm64.D0)
			c.a.BCond(arm64.VS, lFloorRetF)
			c.a.MOVImm64(arm64.X11, 0xC3E0000000000000)
			c.a.FMOVToF(arm64.D1, arm64.X11)
			c.a.FCMP(arm64.D0, arm64.D1)
			c.a.BCond(arm64.LT, lFloorRetF)
			c.a.MOVImm64(arm64.X11, 0x43E0000000000000)
			c.a.FMOVToF(arm64.D1, arm64.X11)
			c.a.FCMP(arm64.D0, arm64.D1)
			c.a.BCond(arm64.GE, lFloorRetF)
			c.a.FCVTZS(arm64.X9, arm64.D0)
			c.storeReg(a, arm64.X9, arm64.XZR)
			c.a.B(lDone)
			c.a.Bind(lFloorRetF)
			c.a.FMOVToG(arm64.X9, arm64.D0)
			c.storeReg(a, arm64.X9, arm64.X10)
			c.a.B(lDone)
			c.a.Bind(lNotFloor)
		}
		if c.callHints&hintChar != 0 && b == 2 && cArg == 2 {
			lNotChar := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxStrCharIdx)
			c.a.CBZ(arm64.X8, lNotChar)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotChar)
			c.a.LDR(arm64.X13, a64Ctx, jitCtxByteStrsPtr)
			c.a.CBZ(arm64.X13, c.cold(ipc))
			c.loadReg(a+1, arm64.X9, arm64.X10)
			c.a.CBNZ(arm64.X10, c.cold(ipc))
			c.a.CMPImm(arm64.X9, 255)
			c.a.BCond(arm64.HI, c.cold(ipc))
			c.a.ADDShift(arm64.X13, arm64.X13, arm64.X9, arm64.ShiftLSL, 2)
			c.a.LDRW(arm64.X9, arm64.X13, 0)
			c.a.CBZ(arm64.X9, c.cold(ipc))
			c.a.MOVZ(arm64.X10, uint16(tagString), 0)
			c.storeReg(a, arm64.X9, arm64.X10)
			c.a.B(lDone)
			c.a.Bind(lNotChar)
		}
		if c.callHints&hintByte != 0 && (b == 2 || b == 3) {
			lNotByte := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxStrByteIdx)
			c.a.CBZ(arm64.X8, lNotByte)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotByte)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			c.a.CMPImm(arm64.X10, uint32(tagString))
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.emitResolveFast(arm64.X9, arm64.X9, arm64.X11) // X9 = *LuaString
			c.a.LDRB(arm64.X11, arm64.X9, jitStrFlags)
			c.branchBitSet(arm64.X11, 1, c.cold(ipc)) // strFlagExternal = 1 << 1
			c.a.LDR(arm64.X10, arm64.X9, jitStrLen)
			if b == 2 {
				c.a.CBZ(arm64.X10, c.cold(ipc))
				c.a.LDRB(arm64.X9, arm64.X9, jitStrHeaderSize)
			} else {
				c.loadReg(a+2, arm64.X11, arm64.X12)
				c.a.CBNZ(arm64.X12, c.cold(ipc))
				lPosNonNeg := c.a.NewLabel()
				c.a.CMPImm(arm64.X11, 0)
				c.a.BCond(arm64.GE, lPosNonNeg)
				c.a.ADD(arm64.X11, arm64.X11, arm64.X10)
				c.a.ADDImm(arm64.X11, arm64.X11, 1)
				c.a.Bind(lPosNonNeg)
				c.a.SUBImm(arm64.X11, arm64.X11, 1)
				c.a.CMP(arm64.X11, arm64.X10)
				c.a.BCond(arm64.HS, c.cold(ipc))
				c.a.ADDImm(arm64.X9, arm64.X9, uint32(jitStrHeaderSize))
				c.a.LDRBReg(arm64.X9, arm64.X9, arm64.X11)
			}
			c.storeReg(a, arm64.X9, arm64.XZR)
			c.a.B(lDone)
			c.a.Bind(lNotByte)
		}
		if c.callHints&hintToString != 0 && b == 2 {
			lNotTS := c.a.NewLabel()
			c.a.LDRW(arm64.X8, a64Ctx, jitCtxToStringIdx)
			c.a.CBZ(arm64.X8, lNotTS)
			c.a.CMPW(arm64.X5, arm64.X8)
			c.a.BCond(arm64.NE, lNotTS)
			c.loadReg(a+1, arm64.X9, arm64.X10)
			lTSStr := c.a.NewLabel()
			c.a.CMPImm(arm64.X10, uint32(tagString))
			c.a.BCond(arm64.EQ, lTSStr)
			c.a.CMPImm(arm64.X10, uint32(tagFrozenString))
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.Bind(lTSStr)
			c.a.LDR(arm64.X11, a64Ctx, jitCtxStrMetaRefPtr)
			c.a.LDRW(arm64.X11, arm64.X11, 0)
			c.a.LDRW(arm64.X12, a64Ctx, jitCtxStrMetaRef)
			c.a.CMPW(arm64.X11, arm64.X12)
			c.a.BCond(arm64.NE, c.cold(ipc))
			lTSDone := c.a.NewLabel()
			c.a.CBZ(arm64.X11, lTSDone)
			c.emitResolveSmall(arm64.X11, arm64.X12, arm64.X13)
			c.a.LDRW(arm64.X13, arm64.X12, jitTblShapeRef)
			c.a.LDRW(arm64.X14, a64Ctx, jitCtxStrMetaShape)
			c.a.CMPW(arm64.X13, arm64.X14)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.LDRB(arm64.X13, arm64.X12, jitTblFlags)
			c.a.LDR(arm64.X14, a64Ctx, jitCtxStrMetaDictGen)
			lTSNoHash := c.a.NewLabel()
			c.a.TBZ(arm64.X13, jitTblFlagHashBit, lTSNoHash)
			c.a.LDRW(arm64.X12, arm64.X12, jitTblStorageRef)
			c.a.CBZ(arm64.X12, c.cold(ipc))
			c.branchBitSet(arm64.X12, jitArenaLargeBit, c.cold(ipc))
			c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X13)
			c.a.LDR(arm64.X13, arm64.X12, jitThashDictGen)
			c.a.CMP(arm64.X13, arm64.X14)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.B(lTSDone)
			c.a.Bind(lTSNoHash)
			c.a.MOVImm64(arm64.X13, ^uint64(0))
			c.a.CMP(arm64.X14, arm64.X13)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.Bind(lTSDone)
			c.storeReg(a, arm64.X9, arm64.X10)
			c.a.B(lDone)
			c.a.Bind(lNotTS)
		}
	}
	if b == 3 && (cArg == 1 || cArg == 2) && !w.K() {
		c.emitCallSetMeta(ipc, a, cArg, lDone)
	}
	if c.callHints&hintPCall != 0 {
		c.emitFastPCall(ipc, a, b, cArg, c.cold(ipc), lDone)
	} else {
		c.a.B(c.cold(ipc))
	}
}

// emitVirtualProxySetMeta fuses an anonymous {__index = proto} literal passed
// directly to setmetatable(obj, {__index = proto}) into a zero-allocation
// virtual proxy update via jitCtxHelperCallSetMeta.
func (c *a64Baseline) emitVirtualProxySetMeta(ipc int, m virtualProxySetMetaMatch, lNormal arm64.Label) {
	if c.hasSelfCall {
		c.a.LDR(arm64.X4, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X4, lNormal)
	}
	c.a.LDR(arm64.X4, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X4, lNormal)
	c.loadReg(m.fnReg, arm64.X5, arm64.X6)
	c.a.CMPImm(arm64.X6, uint32(tagStaticNative))
	c.a.BCond(arm64.NE, lNormal)
	c.a.LDRW(arm64.X7, a64Ctx, jitCtxSetMetaIdx)
	c.a.CBZ(arm64.X7, lNormal)
	c.a.CMPW(arm64.X5, arm64.X7)
	c.a.BCond(arm64.NE, lNormal)

	// Native calls update a64IC and a64ClUpvals immediately; jitCtxIC/jitCtxClUpvals
	// are synchronized only on JIT exit.
	c.a.CBZ(a64IC, lNormal)
	if off := m.icSlot * jitICSize; off != 0 {
		if off < 4096 {
			c.a.ADDImm(arm64.X4, a64IC, uint32(off))
		} else {
			c.a.MOVImm32(arm64.X11, uint32(off))
			c.a.ADD(arm64.X4, a64IC, arm64.X11)
		}
	} else {
		c.a.MOV(arm64.X4, a64IC)
	}
	c.a.LDRB(arm64.X11, arm64.X4, jitICKind)
	c.a.CMPImm(arm64.X11, uint32(icTailSetMeta))
	c.a.BCond(arm64.NE, lNormal)

	// Load proto (X7 = protoRef) from closed upvalue or local register.
	if m.protoIsUpval {
		c.a.CBZ(a64ClUpvals, lNormal)
		c.a.LDRW(arm64.X7, a64ClUpvals, int32(m.protoSrc)*4)
		c.a.CBZ(arm64.X7, lNormal)
		c.emitResolveSmall(arm64.X7, arm64.X9, arm64.X11)
		c.a.LDRW(arm64.X11, arm64.X9, jitUvOwnerRef)
		c.a.CBNZ(arm64.X11, lNormal)
		c.a.LDP(arm64.X7, arm64.X11, arm64.X9, jitUvClosed)
		c.a.CMPImm(arm64.X11, uint32(tagTable))
		c.a.BCond(arm64.NE, lNormal)
	} else {
		c.loadReg(m.protoSrc, arm64.X7, arm64.X11)
		c.a.CMPImm(arm64.X11, uint32(tagTable))
		c.a.BCond(arm64.NE, lNormal)
	}

	c.loadReg(m.objReg, arm64.X5, arm64.X11)
	c.a.CMPImm(arm64.X11, uint32(tagTable))
	c.a.BCond(arm64.NE, lNormal)
	c.a.CMPW(arm64.X5, arm64.X7)
	c.a.BCond(arm64.EQ, lNormal)

	if m.isTail {
		c.a.LDR(arm64.X13, a64Ctx, jitCtxCurCF)
		c.a.LDR(arm64.X11, arm64.X13, jitCFNResults)
		lNResOK := c.a.NewLabel()
		c.a.CMPImm(arm64.X11, 1)
		c.a.BCond(arm64.EQ, lNResOK)
		c.a.CMNImm(arm64.X11, 1)
		c.a.BCond(arm64.NE, lNormal)
		c.a.Bind(lNResOK)
		c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X14, arm64.X13, jitCFFuncIdx)
		c.a.ADDImm(arm64.X11, arm64.X14, 5+stackSlack)
		c.a.LDR(arm64.X12, arm64.X8, jitThStackLen)
		c.a.CMP(arm64.X11, arm64.X12)
		c.a.BCond(arm64.GT, lNormal)
	}

	flags := uint32(1<<31) | (uint32(c.bp.maxStack) << 16) | uint32(m.fnReg+3)
	if m.isTail {
		flags |= 1 << 30
	}
	c.a.MOVImm32(arm64.X13, flags)
	c.loadExtraHelper(arm64.X16, jitCtxHelperCallSetMeta)
	c.a.BLR(arm64.X16)
	lHit := c.a.NewLabel()
	c.a.CBZ(arm64.X11, lHit)
	c.a.CMPImm(arm64.X11, 2)
	c.a.BCond(arm64.EQ, c.poll(ipc))
	c.a.B(lNormal)

	c.a.Bind(lHit)
	if m.isTail {
		c.a.LDR(arm64.X13, a64Ctx, jitCtxCurCF)
		c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X14, arm64.X13, jitCFFuncIdx)
		c.a.ADDShift(arm64.X11, a64Stack, arm64.X14, arm64.ShiftLSL, 4)
		c.a.MOVZ(arm64.X12, uint16(tagTable), 0)
		c.a.STP(arm64.X5, arm64.X12, arm64.X11, 0)
		c.a.ADDImm(arm64.X14, arm64.X14, 1)
		c.a.STR(arm64.X14, arm64.X8, jitThTop)
		c.a.MOV(arm64.X4, arm64.X13)
		c.a.LDR(arm64.X9, a64Ctx, jitCtxCI)
		c.a.STR(arm64.X9, arm64.X8, jitThNFrame)
		c.a.LDR(arm64.X10, a64Ctx, jitCtxEntryDepth)
		c.a.CMP(arm64.X9, arm64.X10)
		c.a.BCond(arm64.LE, c.doneLabel())
		c.a.B(c.retRestoreLabel())
	} else {
		if m.callC == 2 {
			c.a.MOVZ(arm64.X6, uint16(tagTable), 0)
			c.storeReg(m.fnReg, arm64.X5, arm64.X6)
		}
		c.a.B(c.pcLabels[m.callIPC+1])
	}
}

// emitCallSetMeta calls the shared trampoline helper for OP_CALL setmetatable(obj, {__index = Proto})
// backed by an icTailSetMeta cache entry. Entry: X5 = fn.bits (tagStaticNative already checked).
func (c *a64Baseline) emitCallSetMeta(ipc, a, cArg int, lDone arm64.Label) {
	if !c.loadICPtr(ipc, arm64.X4) {
		return
	}
	lNotSetMeta := c.a.NewLabel()
	lHit := c.a.NewLabel()
	c.a.LDRW(arm64.X8, a64Ctx, jitCtxSetMetaIdx)
	c.a.CBZ(arm64.X8, lNotSetMeta)
	c.a.CMPW(arm64.X5, arm64.X8)
	c.a.BCond(arm64.NE, lNotSetMeta)

	c.a.LDRB(arm64.X8, arm64.X4, jitICKind)
	c.a.CMPImm(arm64.X8, uint32(icTailSetMeta))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.loadReg(a+1, arm64.X5, arm64.X6) // t
	c.a.CMPImm(arm64.X6, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.loadReg(a+2, arm64.X7, arm64.X6) // mt
	c.a.CMPImm(arm64.X6, uint32(tagTable))
	c.a.BCond(arm64.NE, c.cold(ipc))
	c.a.CMPW(arm64.X5, arm64.X7)
	c.a.BCond(arm64.EQ, c.cold(ipc))

	c.a.MOVImm32(arm64.X13, (uint32(c.bp.maxStack)<<16)|uint32(a+3))
	c.loadExtraHelper(arm64.X16, jitCtxHelperCallSetMeta)
	c.a.BLR(arm64.X16)
	c.a.CBZ(arm64.X11, lHit)
	c.a.CMPImm(arm64.X11, 2)
	c.a.BCond(arm64.EQ, c.poll(ipc))
	c.a.B(c.cold(ipc))

	c.a.Bind(lHit)
	if cArg == 2 {
		c.a.MOVZ(arm64.X12, uint16(tagTable), 0)
		c.storeReg(a, arm64.X5, arm64.X12)
	}
	c.a.B(lDone)
	c.a.Bind(lNotSetMeta)
}

// emitCallSetMetaHelper validates & commits OP_CALL setmetatable(obj, {__index = Proto}).
// Entry: X4 = *ICEntry (icTailSetMeta), X5 = t.ref, X7 = mt.ref, X13 = (maxStack<<16)|(a+3).
// Exit:  X11 = 0 (hit, X5 preserved), 1 (cold miss), 2 (poll needed before mutation).
func (c *a64Baseline) emitCallSetMetaHelper() {
	lMiss := c.a.NewLabel()
	lPoll := c.a.NewLabel()
	lShapeHit := c.a.NewLabel()
	lPoly := c.a.NewLabel()
	lPolyLoop := c.a.NewLabel()
	lPolyNext := c.a.NewLabel()
	lHSOK := c.a.NewLabel()
	lHFOK := c.a.NewLabel()

	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X9, arm64.X8, jitThTopScopeID)
	c.a.CBNZ(arm64.X9, lMiss)
	c.a.LDRSW(arm64.X9, arm64.X8, jitThTBCList)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxBase)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.GE, lMiss)
	c.a.LDR(arm64.X9, arm64.X8, jitThNFrame)
	c.a.LDR(arm64.X11, arm64.X8, jitThFramesCap)
	c.a.CMP(arm64.X9, arm64.X11)
	c.a.BCond(arm64.GE, lMiss)

	// Validate t (X5 -> X2).
	c.emitResolveSmall(arm64.X5, arm64.X2, arm64.X11)
	lMetaOK := c.a.NewLabel()
	c.a.LDRW(arm64.X11, arm64.X2, jitTblMetaRef)
	c.a.CBZ(arm64.X11, lMetaOK)
	// Virtual proxy mode (bit 31 of X13) may replace an existing virtual proxy.
	c.a.TBZ(arm64.X13, 31, lMiss)
	c.a.LDRB(arm64.X11, arm64.X2, jitTblExtraFlags)
	c.a.TBZ(arm64.X11, jitTblExtraVirtualProxyBit, lMiss)
	c.a.Bind(lMetaOK)
	c.a.LDRB(arm64.X11, arm64.X2, jitTblFlags)
	c.branchBitSet(arm64.X11, jitTblFlagIsProtoBit, lMiss)
	c.branchBitSet(arm64.X11, jitTblFlagIndexProxyBit, lMiss)
	c.a.LDRW(arm64.X11, arm64.X2, jitTblShapeRef)
	c.a.LDRW(arm64.X12, arm64.X4, jitICShapeRef)
	c.a.CMPW(arm64.X11, arm64.X12)
	c.a.BCond(arm64.NE, lPoly)
	c.a.LDRW(arm64.X12, arm64.X4, jitICTargetShape)
	c.a.STRW(arm64.X12, a64Ctx, jitCtxOptVecTmp)
	c.a.B(lShapeHit)

	c.a.Bind(lPoly)
	c.a.LDRW(arm64.X12, arm64.X4, jitICPolyRef)
	c.a.CBZ(arm64.X12, lMiss)
	c.a.LDRB(arm64.X15, arm64.X4, jitICPolyCount)
	c.a.CBZ(arm64.X15, lMiss)
	c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X3)
	c.a.Bind(lPolyLoop)
	c.a.LDRB(arm64.X3, arm64.X12, jitPolyKind)
	c.a.CMPImm(arm64.X3, uint32(icTailSetMeta))
	c.a.BCond(arm64.NE, lPolyNext)
	c.a.LDRW(arm64.X3, arm64.X12, jitPolyShapeRef)
	c.a.CMPW(arm64.X11, arm64.X3)
	c.a.BCond(arm64.NE, lPolyNext)
	c.a.LDRW(arm64.X12, arm64.X12, jitPolyTargetShape)
	c.a.STRW(arm64.X12, a64Ctx, jitCtxOptVecTmp)
	c.a.B(lShapeHit)
	c.a.Bind(lPolyNext)
	c.a.ADDImm(arm64.X12, arm64.X12, uint32(jitPolySize))
	c.a.SUBSImm(arm64.X15, arm64.X15, 1)
	c.a.BCond(arm64.NE, lPolyLoop)
	c.a.B(lMiss)
	c.a.Bind(lShapeHit)

	// Validate mt (X7 -> X3), or validate proto directly in virtual proxy mode (bit 31 of X13).
	lVirtProxy := c.a.NewLabel()
	lCommitCommon := c.a.NewLabel()
	c.a.TBNZ(arm64.X13, 31, lVirtProxy)

	c.emitResolveSmall(arm64.X7, arm64.X3, arm64.X11)
	c.a.LDRW(arm64.X11, arm64.X3, jitTblMetaRef)
	c.a.CBNZ(arm64.X11, lMiss)
	c.a.LDRW(arm64.X11, arm64.X3, jitTblArrLen)
	c.a.CBNZ(arm64.X11, lMiss)
	c.a.LDRB(arm64.X11, arm64.X3, jitTblFlags)
	c.branchBitSet(arm64.X11, jitTblFlagHashBit, lMiss)
	c.a.LDRB(arm64.X11, arm64.X3, jitTblSlotsLen)
	c.a.CMPImm(arm64.X11, 1)
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X11, arm64.X3, jitTblStorageRef)
	c.a.CBNZ(arm64.X11, lMiss)
	c.a.LDRW(arm64.X11, arm64.X3, jitTblShapeRef)
	c.a.LDRW(arm64.X12, arm64.X4, jitICSlot)
	c.a.CMPW(arm64.X11, arm64.X12)
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDP(arm64.X11, arm64.X12, arm64.X3, jitTblInlineSlots)
	c.a.CMPImm(arm64.X12, uint32(tagTable))
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X12, arm64.X4, jitICHolderRef)
	c.a.CMPW(arm64.X11, arm64.X12)
	c.a.BCond(arm64.NE, lMiss)

	// Validate proxy prototype table.
	c.emitResolveSmall(arm64.X11, arm64.X15, arm64.X12)
	c.a.LDRB(arm64.X11, arm64.X15, jitTblFlags)
	c.branchBitSet(arm64.X11, jitTblFlagProxyPoisonedBit, lMiss)
	c.a.TSTImm(arm64.X11, uint64(1)<<jitTblFlagIsProtoBit)
	c.a.BCond(arm64.EQ, lMiss)

	// Poll before mutating.
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, lPoll)

	// Commit 5 stores matching State.commitMetatable.
	c.a.LDRB(arm64.X11, arm64.X3, jitTblFlags)
	c.a.MOVZ(arm64.X12, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit), 0)
	c.a.ORR(arm64.X11, arm64.X11, arm64.X12)
	c.a.STRB(arm64.X11, arm64.X3, jitTblFlags)
	c.a.LDRB(arm64.X11, arm64.X3, jitTblTMFlags)
	c.a.MOVZ(arm64.X12, 1<<jitTMEqBit, 0)
	c.a.ORR(arm64.X11, arm64.X11, arm64.X12)
	c.a.STRB(arm64.X11, arm64.X3, jitTblTMFlags)
	c.a.STRW(arm64.X7, arm64.X2, jitTblMetaRef)
	c.a.B(lCommitCommon)

	c.a.Bind(lVirtProxy)
	c.a.LDRW(arm64.X12, arm64.X4, jitICHolderRef)
	c.a.CMPW(arm64.X7, arm64.X12)
	c.a.BCond(arm64.NE, lMiss)
	c.emitResolveSmall(arm64.X7, arm64.X15, arm64.X12)
	c.a.LDRB(arm64.X11, arm64.X15, jitTblFlags)
	c.branchBitSet(arm64.X11, jitTblFlagProxyPoisonedBit, lMiss)
	c.a.TSTImm(arm64.X11, uint64(1)<<jitTblFlagIsProtoBit)
	c.a.BCond(arm64.EQ, lMiss)
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, lPoll)
	c.a.STRW(arm64.X7, arm64.X2, jitTblMetaRef)
	c.a.LDRB(arm64.X11, arm64.X2, jitTblExtraFlags)
	c.a.ORRImm(arm64.X11, arm64.X11, 1<<jitTblExtraVirtualProxyBit)
	c.a.STRB(arm64.X11, arm64.X2, jitTblExtraFlags)

	c.a.Bind(lCommitCommon)
	c.a.STRB(arm64.XZR, arm64.X2, jitTblTMFlags)
	c.a.LDRW(arm64.X11, a64Ctx, jitCtxOptVecTmp)
	c.a.STRW(arm64.X11, arm64.X2, jitTblShapeRef)
	// Match State.commitMetatable: BarrierBack when mutating a black table.
	lCallSkipBB := c.a.NewLabel()
	c.a.LDRB(arm64.X11, arm64.X2, jitTblMark)
	c.a.TBZ(arm64.X11, jitMarkBlackBit, lCallSkipBB)
	c.a.MOV(arm64.X12, arm64.X5)
	c.a.MOV(arm64.X15, arm64.X30)
	c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
	c.a.BLR(arm64.X16)
	c.a.MOV(arm64.X5, arm64.X12)
	c.a.MOV(arm64.X30, arm64.X15)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X9, arm64.X8, jitThNFrame)
	c.a.Bind(lCallSkipBB)

	// Update high-water marks (base + a + 3, nframe + 1) and th.top = base + maxStack (unless bit 30 set).
	c.a.ANDImm(arm64.X11, arm64.X13, 0xFFFF)
	c.a.ADD(arm64.X11, arm64.X10, arm64.X11)
	c.a.LDR(arm64.X12, arm64.X8, jitThHighStack)
	c.a.CMP(arm64.X11, arm64.X12)
	c.a.BCond(arm64.LE, lHSOK)
	c.a.STR(arm64.X11, arm64.X8, jitThHighStack)
	c.a.Bind(lHSOK)
	lSkipTop := c.a.NewLabel()
	c.a.TBNZ(arm64.X13, 30, lSkipTop)
	c.a.LSRImm(arm64.X11, arm64.X13, 16)
	c.a.ANDImm(arm64.X11, arm64.X11, 0x3FFF)
	c.a.ADD(arm64.X11, arm64.X10, arm64.X11)
	c.a.STR(arm64.X11, arm64.X8, jitThTop)
	c.a.Bind(lSkipTop)
	c.a.ADDImm(arm64.X11, arm64.X9, 1)
	c.a.LDR(arm64.X12, arm64.X8, jitThHighFrames)
	c.a.CMP(arm64.X11, arm64.X12)
	c.a.BCond(arm64.LE, lHFOK)
	c.a.STR(arm64.X11, arm64.X8, jitThHighFrames)
	c.a.Bind(lHFOK)

	c.a.MOVZ(arm64.X11, 0, 0)
	c.a.RET()

	c.a.Bind(lMiss)
	c.a.MOVZ(arm64.X11, 1, 0)
	c.a.RET()

	c.a.Bind(lPoll)
	c.a.MOVZ(arm64.X11, 2, 0)
	c.a.RET()
}

// emitGetFieldDictHelper performs an exact short-string hash lookup on a shape-less
// dict/hash table (t.shapeRef == 0 && t.hasHash()), matching Table.hashFindStrSlot.
// Entry: X2 = *Table, X3 = constIdx.
// Exit:  X9 = 1 (hit: X0 = val.bits, X1 = val.tag) or X9 = 0 (miss -> cold).
func (c *a64Baseline) emitGetFieldDictHelper() {
	lMiss := c.a.NewLabel()
	lLoop := c.a.NewLabel()
	lNext := c.a.NewLabel()
	lHit := c.a.NewLabel()
	lSetFieldWalk := c.a.NewLabel()
	lGrowSlots2To4 := c.a.NewLabel()
	lGetTblHashInt := c.a.NewLabel()
	lGetFieldShapeWalk := c.a.NewLabel()
	lBarrierBack := c.a.NewLabel()

	c.a.TBNZ(arm64.X3, 19, lBarrierBack)
	c.a.TBNZ(arm64.X3, 16, lSetFieldWalk)
	c.a.TBNZ(arm64.X3, 17, lGrowSlots2To4)
	c.a.TBNZ(arm64.X3, 18, lGetTblHashInt)
	c.a.LDRW(arm64.X9, arm64.X2, jitTblShapeRef)
	c.a.CBNZ(arm64.X9, lGetFieldShapeWalk)

	c.a.LDRB(arm64.X9, arm64.X2, jitTblFlags)
	c.a.TSTImm(arm64.X9, uint64(1)<<jitTblFlagHashBit)
	c.a.BCond(arm64.EQ, lMiss)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblStorageRef)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)

	c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X9) // X7 = *tableHash
	c.a.LDRW(arm64.X5, arm64.X7, jitThashNodesRef)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.LDRB(arm64.X6, arm64.X7, jitThashLsize)
	c.a.MOVZ(arm64.X8, 1, 0)
	c.a.LSL(arm64.X6, arm64.X8, arm64.X6)
	c.a.SUBImm(arm64.X6, arm64.X6, 1) // X6 = mask
	c.emitResolveFast(arm64.X5, arm64.X5, arm64.X9) // X5 = &nodes[0]

	// Resolve constant short string key from consts[X3].
	c.a.ADDShift(arm64.X10, a64Consts, arm64.X3, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X7, arm64.X11, arm64.X10, 0)
	c.a.CMPImm(arm64.X11, uint32(tagString))
	c.a.BCond(arm64.NE, lMiss)
	c.a.CBZ(arm64.X7, lMiss)
	c.a.TBNZ(arm64.X7, jitArenaLargeBit, lMiss)
	c.emitResolveSmall(arm64.X7, arm64.X10, arm64.X9) // X10 = *LuaString
	c.a.LDRB(arm64.X9, arm64.X10, jitStrKind)
	c.a.CMPImm(arm64.X9, uint32(jitKindShortStr))
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRB(arm64.X9, arm64.X10, jitStrFlags)
	c.branchBitSet(arm64.X9, jitStrFlagUnhashedBit, lMiss)
	c.a.LDRW(arm64.X9, arm64.X10, jitStrSelf)
	c.a.CBZ(arm64.X9, lMiss)
	c.a.CMPW(arm64.X9, arm64.X7)
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X8, arm64.X10, jitStrHash)
	c.a.AND(arm64.X8, arm64.X8, arm64.X6) // X8 = idx

	c.a.Bind(lLoop)
	c.a.CMP(arm64.X8, arm64.X6)
	c.a.BCond(arm64.HI, lMiss)
	c.a.ADDShift(arm64.X10, arm64.X8, arm64.X8, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X10, arm64.X5, arm64.X10, arm64.ShiftLSL, 3) // &nodes[idx] (40B stride)
	c.a.LDP(arm64.X11, arm64.X12, arm64.X10, jitHNodeKey)
	c.a.CMPImm(arm64.X12, uint32(tagString))
	c.a.BCond(arm64.NE, lNext)
	c.a.CMPW(arm64.X11, arm64.X7)
	c.a.BCond(arm64.NE, lNext)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X10, jitHNodeVal)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lHit)
	c.a.CBNZ(arm64.X4, lMiss)
	c.a.Bind(lHit)
	c.a.MOVZ(arm64.X9, 1, 0)
	c.a.RET()

	c.a.Bind(lNext)
	c.a.LDRSW(arm64.X11, arm64.X10, jitHNodeNext)
	c.a.CBZ(arm64.X11, lMiss)
	c.a.ADD(arm64.X8, arm64.X8, arm64.X11)
	c.a.B(lLoop)

	c.a.Bind(lMiss)
	c.a.MOVZ(arm64.X9, 0, 0)
	c.a.RET()

	// lGetFieldShapeWalk: parent-chain lookup for >5-shape polymorphic GETFIELD/SELF.
	// Entry: X2=*Table (shapeRef!=0), X3=constIdx.
	c.a.Bind(lGetFieldShapeWalk)
	c.a.ADDShift(arm64.X10, a64Consts, arm64.X3, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X7, arm64.X11, arm64.X10, 0)
	c.a.CMPImm(arm64.X11, uint32(tagString))
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblShapeRef)
	c.a.MOVZ(arm64.X6, 16, 0)
	lGWLoop := c.a.NewLabel()
	lGWFound := c.a.NewLabel()
	lGWAbsent := c.a.NewLabel()
	lGWNext := c.a.NewLabel()
	lGWCheckProxy := c.a.NewLabel()
	c.a.Bind(lGWLoop)
	c.a.CBZ(arm64.X5, lGWAbsent)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.emitResolveSmall(arm64.X5, arm64.X10, arm64.X9) // X10 = *Shape
	c.a.LDP(arm64.X11, arm64.X12, arm64.X10, jitShapeKeyVal)
	c.a.CMPImm(arm64.X12, uint32(tagString))
	c.a.BCond(arm64.NE, lGWNext)
	c.a.CMP(arm64.X11, arm64.X7)
	c.a.BCond(arm64.EQ, lGWFound)
	c.a.Bind(lGWNext)
	c.a.LDRW(arm64.X5, arm64.X10, jitShapeParentRef)
	c.a.SUBSImm(arm64.X6, arm64.X6, 1)
	c.a.BCond(arm64.NE, lGWLoop)
	c.a.B(lMiss)
	c.a.Bind(lGWFound)
	c.a.LDRSB(arm64.X6, arm64.X10, jitShapeSlot)
	c.a.TBNZ(arm64.X6, 63, lMiss)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lHit)
	c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
	c.a.CBZ(arm64.X4, lHit)
	c.a.B(lGWCheckProxy)
	c.a.Bind(lGWAbsent)
	c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
	c.a.CBNZ(arm64.X4, lGWCheckProxy)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
	c.a.B(lHit)

	// lGWCheckProxy: resolve inherited/absent fields via pure {__index = proto} proxy metatable.
	c.a.Bind(lGWCheckProxy)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblMetaRef)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	lGWHaveProto := c.a.NewLabel()
	c.a.LDRB(arm64.X8, arm64.X2, jitTblExtraFlags)
	c.a.TBNZ(arm64.X8, jitTblExtraVirtualProxyBit, lGWHaveProto)
	c.emitResolveSmall(arm64.X5, arm64.X10, arm64.X9) // X10 = *meta Table
	c.a.LDRB(arm64.X8, arm64.X10, jitTblFlags)
	c.a.TBZ(arm64.X8, jitTblFlagIndexProxyBit, lMiss)
	c.a.LDRW(arm64.X8, arm64.X10, jitTblMetaRef)
	c.a.CBNZ(arm64.X8, lMiss)
	c.a.LDRW(arm64.X8, arm64.X10, jitTblStorageRef)
	c.a.CBNZ(arm64.X8, lMiss)
	c.a.LDRB(arm64.X8, arm64.X10, jitTblSlotsLen)
	c.a.CMPImm(arm64.X8, 1)
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDP(arm64.X5, arm64.X8, arm64.X10, jitTblInlineSlots)
	c.a.CMPImm(arm64.X8, uint32(tagTable))
	c.a.BCond(arm64.NE, lMiss)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.a.Bind(lGWHaveProto)
	c.emitResolveSmall(arm64.X5, arm64.X2, arm64.X9) // X2 = *proto Table
	c.a.LDRW(arm64.X8, arm64.X2, jitTblMetaRef)
	c.a.CBNZ(arm64.X8, lMiss)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblShapeRef)
	c.a.MOVZ(arm64.X6, 16, 0)
	lGWPLoop := c.a.NewLabel()
	lGWPFound := c.a.NewLabel()
	lGWPAbsent := c.a.NewLabel()
	lGWPNext := c.a.NewLabel()
	c.a.Bind(lGWPLoop)
	c.a.CBZ(arm64.X5, lGWPAbsent)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.emitResolveSmall(arm64.X5, arm64.X10, arm64.X9) // X10 = *Shape
	c.a.LDP(arm64.X11, arm64.X12, arm64.X10, jitShapeKeyVal)
	c.a.CMPImm(arm64.X12, uint32(tagString))
	c.a.BCond(arm64.NE, lGWPNext)
	c.a.CMP(arm64.X11, arm64.X7)
	c.a.BCond(arm64.EQ, lGWPFound)
	c.a.Bind(lGWPNext)
	c.a.LDRW(arm64.X5, arm64.X10, jitShapeParentRef)
	c.a.SUBSImm(arm64.X6, arm64.X6, 1)
	c.a.BCond(arm64.NE, lGWPLoop)
	c.a.B(lMiss)
	c.a.Bind(lGWPFound)
	c.a.LDRSB(arm64.X6, arm64.X10, jitShapeSlot)
	c.a.TBNZ(arm64.X6, 63, lMiss)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.B(lHit)
	c.a.Bind(lGWPAbsent)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
	c.a.B(lHit)

	// lSetFieldWalk: parent-chain lookup for >5-shape SETFIELD (overwrite own slot or nil-absent no-op).
	// Entry: X2=*Table (shapeRef!=0, !isProto), X3=constIdx|jitDictOpSetFieldWalk, X0=valBits, X1=valTag.
	c.a.Bind(lSetFieldWalk)
	c.a.ANDImm(arm64.X3, arm64.X3, 0xffff)
	c.a.ADDShift(arm64.X10, a64Consts, arm64.X3, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X7, arm64.X11, arm64.X10, 0)
	c.a.CMPImm(arm64.X11, uint32(tagString))
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblShapeRef)
	c.a.MOVZ(arm64.X6, 16, 0)
	lSWLoop := c.a.NewLabel()
	lSWFound := c.a.NewLabel()
	lSWAbsent := c.a.NewLabel()
	lSWNext := c.a.NewLabel()
	lSWNoNewIdxOK := c.a.NewLabel()
	c.a.Bind(lSWLoop)
	c.a.CBZ(arm64.X5, lSWAbsent)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.emitResolveSmall(arm64.X5, arm64.X10, arm64.X9)
	c.a.LDP(arm64.X11, arm64.X12, arm64.X10, jitShapeKeyVal)
	c.a.CMPImm(arm64.X12, uint32(tagString))
	c.a.BCond(arm64.NE, lSWNext)
	c.a.CMP(arm64.X11, arm64.X7)
	c.a.BCond(arm64.EQ, lSWFound)
	c.a.Bind(lSWNext)
	c.a.LDRW(arm64.X5, arm64.X10, jitShapeParentRef)
	c.a.SUBSImm(arm64.X6, arm64.X6, 1)
	c.a.BCond(arm64.NE, lSWLoop)
	c.a.B(lMiss)
	c.a.Bind(lSWFound)
	c.a.LDRSB(arm64.X6, arm64.X10, jitShapeSlot)
	c.a.TBNZ(arm64.X6, 63, lMiss)
	c.emitTableSlotAddr(arm64.X2, arm64.X6, arm64.X7, arm64.X8)
	lSWWrite := c.a.NewLabel()
	c.a.LDR(arm64.X8, arm64.X7, jitValTag)
	c.a.CMPImm(arm64.X8, uint32(tagNil))
	c.a.BCond(arm64.NE, lSWWrite)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblMetaRef)
	c.a.CBZ(arm64.X5, lSWWrite)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblExtraFlags)
	c.a.TBNZ(arm64.X8, jitTblExtraVirtualProxyBit, lSWWrite)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.emitResolveSmall(arm64.X5, arm64.X5, arm64.X8)
	c.a.LDRB(arm64.X8, arm64.X5, jitTblTMFlags)
	c.branchBitSet(arm64.X8, jitTMNewIndexBit, lSWWrite)
	c.a.LDRB(arm64.X8, arm64.X5, jitTblFlags)
	c.a.TBZ(arm64.X8, jitTblFlagIndexProxyBit, lMiss)
	c.a.Bind(lSWWrite)
	lSWBarOK := c.a.NewLabel()
	lSWDoBar := c.a.NewLabel()
	c.a.SUBImm(arm64.X8, arm64.X1, uint32(tagFirstGC))
	c.a.CMPImm(arm64.X8, uint32(tagLastGC-tagFirstGC))
	c.a.BCond(arm64.HI, lSWBarOK)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X8, jitMarkBlackBit, lSWDoBar)
	c.a.Bind(lSWBarOK)
	c.a.STP(arm64.X0, arm64.X1, arm64.X7, 0)
	c.a.B(lHit)
	c.a.Bind(lSWDoBar)
	lSWBBSkipLink := c.a.NewLabel()
	lSWBBSkipAge := c.a.NewLabel()
	c.a.LDRB(arm64.X4, arm64.X2, jitTblMark)
	c.a.UBFX(arm64.X5, arm64.X4, jitAgeShift, 3)
	c.a.ANDImm(arm64.X4, arm64.X4, ^uint64(jitMarkColorMask))
	c.a.CMPImm(arm64.X5, uint32(jitAgeTouched2))
	c.a.BCond(arm64.EQ, lSWBBSkipLink)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxCollectorPtr)
	c.a.LDRW(arm64.X8, arm64.X6, arena.JITOffCollectorGrayAgain)
	c.a.STRW(arm64.X8, arm64.X2, arena.JITOffWorkLink)
	c.a.LDRW(arm64.X8, arm64.X2, jitTblSelf)
	c.a.STRW(arm64.X8, arm64.X6, arena.JITOffCollectorGrayAgain)
	c.a.Bind(lSWBBSkipLink)
	c.a.CMPImm(arm64.X5, uint32(jitAgeSurvival))
	c.a.BCond(arm64.LS, lSWBBSkipAge)
	c.a.ANDImm(arm64.X4, arm64.X4, ^uint64(jitAgeMask))
	c.a.MOVZ(arm64.X6, uint16(jitAgeTouched1<<jitAgeShift), 0)
	c.a.ORR(arm64.X4, arm64.X4, arm64.X6)
	c.a.Bind(lSWBBSkipAge)
	c.a.STRB(arm64.X4, arm64.X2, jitTblMark)
	c.a.B(lSWBarOK)
	c.a.Bind(lSWAbsent)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblMetaRef)
	c.a.CBZ(arm64.X5, lSWNoNewIdxOK)
	c.a.LDRB(arm64.X8, arm64.X2, jitTblExtraFlags)
	c.a.TBNZ(arm64.X8, jitTblExtraVirtualProxyBit, lSWNoNewIdxOK)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.emitResolveSmall(arm64.X5, arm64.X5, arm64.X8)
	c.a.LDRB(arm64.X8, arm64.X5, jitTblTMFlags)
	c.branchBitSet(arm64.X8, jitTMNewIndexBit, lSWNoNewIdxOK)
	c.a.LDRB(arm64.X8, arm64.X5, jitTblFlags)
	c.a.TBZ(arm64.X8, jitTblFlagIndexProxyBit, lMiss)
	c.a.Bind(lSWNoNewIdxOK)
	c.a.B(lHit)

	// lGrowSlots2To4: grow inlineSlots[2] -> external [4]Value OR external [cap] -> [2*cap] (cap in {4,8,16,32})
	// on icAddSlot when slotsLen == slotsCap.
	// Entry: X2=*Table, X0=valBits, X1=valTag, X9=targetShapeRef.
	c.a.Bind(lGrowSlots2To4)
	c.a.LDRB(arm64.X5, arm64.X2, jitTblFlags)
	c.a.TBNZ(arm64.X5, jitTblFlagHashBit, lMiss)
	c.a.LDRB(arm64.X5, arm64.X2, jitTblMark)
	c.branchBitSet(arm64.X5, jitMarkBlackBit, lMiss)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxArenaPtr)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.LDRW(arm64.X13, arm64.X2, jitTblStorageRef)
	c.a.LDRB(arm64.X11, arm64.X2, jitTblSlotsCap)
	lGSExt := c.a.NewLabel()
	c.a.CBNZ(arm64.X13, lGSExt)

	// Inline [2] -> external [4] (64B).
	c.a.CMPImm(arm64.X11, 2)
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDRB(arm64.X6, arm64.X2, jitTblSlotsLen)
	c.a.CMPImm(arm64.X6, 2)
	c.a.BCond(arm64.NE, lMiss)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X7, arm64.X6, arena.JITOffCollectorDebtThresh)
	c.a.SUBImm(arm64.X7, arm64.X7, 64)
	c.a.LDR(arm64.X8, arm64.X6, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X7, arm64.X8)
	c.a.BCond(arm64.LE, lMiss)
	c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
	c.a.STR(arm64.X2, a64Ctx, jitCtxOptSpill+16)
	c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+24)
	c.a.MOV(arm64.X2, arm64.X5) // X2 = arenaPtr
	c.a.MOV(arm64.X3, arm64.X6) // X3 = collectorPtr
	cls64, need64, w64, wi64 := arena.ClassInfo(64)
	c.emitRawAllocInline(lMiss, cls64, need64, w64, wi64) // X0=ref, X7=ptr
	c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+16)
	for off := int32(0); off < 32; off += 8 {
		c.a.LDR(arm64.X8, arm64.X2, jitTblInlineSlots+off)
		c.a.STR(arm64.X8, arm64.X7, off)
	}
	c.a.MOVZ(arm64.X8, uint16(tagNil), 0)
	c.a.STP(arm64.XZR, arm64.X8, arm64.X2, jitTblInlineSlots+0)
	c.a.STP(arm64.XZR, arm64.X8, arm64.X2, jitTblInlineSlots+16)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxOptSpill+0)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxOptSpill+8)
	c.a.STP(arm64.X5, arm64.X6, arm64.X7, 32)
	c.a.STP(arm64.XZR, arm64.X8, arm64.X7, 48)
	c.a.STRW(arm64.X0, arm64.X2, jitTblStorageRef)
	c.a.MOVZ(arm64.X8, 3, 0)
	c.a.STRB(arm64.X8, arm64.X2, jitTblSlotsLen)
	c.a.MOVZ(arm64.X8, 4, 0)
	c.a.STRB(arm64.X8, arm64.X2, jitTblSlotsCap)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+24)
	c.a.STRW(arm64.X9, arm64.X2, jitTblShapeRef)
	c.a.STRB(arm64.XZR, arm64.X2, jitTblTMFlags)
	c.a.B(lHit)

	// External [oldCap] -> [2*oldCap] for oldCap in {4, 8, 16, 32} (newBytes <= 1024).
	// Entry: X2=*Table, X13=oldRef(!=0), X11=oldCap, X0=valBits, X1=valTag, X9=targetShapeRef, X5=arenaPtr.
	c.a.Bind(lGSExt)
	c.a.TBNZ(arm64.X13, jitArenaLargeBit, lMiss)
	c.a.LDRB(arm64.X6, arm64.X2, jitTblSlotsLen)
	c.a.CMP(arm64.X6, arm64.X11)
	c.a.BCond(arm64.NE, lMiss)
	c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
	c.a.STR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
	c.a.STR(arm64.X2, a64Ctx, jitCtxOptSpill+16)
	c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+24)
	c.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill+32) // oldRef
	c.a.STR(arm64.X11, a64Ctx, jitCtxOptSpill+56) // oldCap
	c.a.LSLImm(arm64.X12, arm64.X11, 4)           // X12 = oldBytes
	c.a.STR(arm64.X12, a64Ctx, jitCtxOptSpill+40) // oldBytes

	// Check oldMeta: inAvail != 0 && liveCount > 1 (preserves single-slot hysteresis invariant).
	c.a.LSRImm(arm64.X14, arm64.X13, uint8(jitArenaWordBits))
	c.a.MOVZ(arm64.X8, uint16(arena.JITPageMetaSize), 0)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxPageMeta)
	c.a.MUL(arm64.X9, arm64.X14, arm64.X8)
	c.a.ADD(arm64.X10, arm64.X10, arm64.X9)
	c.a.LDRB(arm64.X9, arm64.X10, arena.JITOffMetaInAvail)
	c.a.CBZ(arm64.X9, lMiss)
	c.a.LDRH(arm64.X9, arm64.X10, arena.JITOffMetaLiveCount)
	c.a.CMPImm(arm64.X9, 1)
	c.a.BCond(arm64.LS, lMiss)

	// Check GC debt budget for newBytes = oldBytes * 2 before allocating.
	c.a.LDR(arm64.X3, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X8, arm64.X3, arena.JITOffCollectorDebtThresh)
	c.a.SUB(arm64.X8, arm64.X8, arm64.X12)
	c.a.SUB(arm64.X8, arm64.X8, arm64.X12)
	c.a.LDR(arm64.X9, arm64.X3, arena.JITOffCollectorDebt)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.LE, lMiss)

	c.a.MOV(arm64.X2, arm64.X5) // X2 = arenaPtr, X3 = collectorPtr
	c.a.LDRB(arm64.X15, arm64.X10, arena.JITOffMetaClass)
	lGSAfterAlloc := c.a.NewLabel()
	for _, oldCap := range []int{4, 8, 16, 32} {
		sz := oldCap * 16
		oldCls, oldNeed, _, oldWordsInv := arena.ClassInfo(sz)
		newCls, newNeed, newWords, newWordsInv := arena.ClassInfo(sz * 2)
		if oldNeed != sz || newNeed != sz*2 {
			continue
		}
		lNextGS := c.a.NewLabel()
		c.a.CMPImm(arm64.X12, uint32(sz))
		c.a.BCond(arm64.NE, lNextGS)
		c.a.CMPImm(arm64.X15, uint32(oldCls))
		c.a.BCond(arm64.NE, lMiss)
		c.a.MOVImm32(arm64.X9, oldWordsInv)
		c.a.STR(arm64.X9, a64Ctx, jitCtxOptSpill+48)
		c.emitRawAllocInline(lMiss, newCls, newNeed, newWords, newWordsInv) // X0=newRef, X7=newPtr
		c.a.B(lGSAfterAlloc)
		c.a.Bind(lNextGS)
	}
	c.a.B(lMiss)

	c.a.Bind(lGSAfterAlloc)
	c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+64) // newRef
	c.a.STR(arm64.X7, a64Ctx, jitCtxOptSpill+72) // newPtr

	// Copy oldBytes (multiple of 8) from oldPtr to newPtr.
	c.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill+32) // oldRef
	c.emitResolveSmall(arm64.X13, arm64.X2, arm64.X4)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxOptSpill+40) // oldBytes
	c.a.LSRImm(arm64.X5, arm64.X12, 3)
	c.a.MOV(arm64.X6, arm64.X2)
	c.a.MOV(arm64.X8, arm64.X7)
	lGSCopy := c.a.NewLabel()
	c.a.Bind(lGSCopy)
	c.a.LDR(arm64.X9, arm64.X6, 0)
	c.a.STR(arm64.X9, arm64.X8, 0)
	c.a.ADDImm(arm64.X6, arm64.X6, 8)
	c.a.ADDImm(arm64.X8, arm64.X8, 8)
	c.a.SUBSImm(arm64.X5, arm64.X5, 1)
	c.a.BCond(arm64.NE, lGSCopy)

	// Free oldRef back into oldMeta.freeHead (inAvail!=0 && liveCount>1).
	c.a.LSRImm(arm64.X14, arm64.X13, uint8(jitArenaWordBits))
	c.a.MOVZ(arm64.X8, uint16(arena.JITPageMetaSize), 0)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxPageMeta)
	c.a.MUL(arm64.X9, arm64.X14, arm64.X8)
	c.a.ADD(arm64.X10, arm64.X10, arm64.X9)
	c.a.ANDImm(arm64.X8, arm64.X13, uint64(jitArenaWordMask))
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+48) // oldWordsInv
	c.a.MUL(arm64.X9, arm64.X8, arm64.X9)
	c.a.LSRImm(arm64.X9, arm64.X9, 32)
	c.a.LSRImm(arm64.X11, arm64.X9, 6)
	c.a.ANDImm(arm64.X9, arm64.X9, 63)
	c.a.MOVZ(arm64.X14, 1, 0)
	c.a.LSL(arm64.X14, arm64.X14, arm64.X9)
	c.a.LDR(arm64.X8, arm64.X10, arena.JITOffMetaLiveBitsData)
	c.a.LDRReg(arm64.X9, arm64.X8, arm64.X11, true)
	c.a.BIC(arm64.X9, arm64.X9, arm64.X14)
	c.a.STRReg(arm64.X9, arm64.X8, arm64.X11, true)
	c.a.LDRH(arm64.X9, arm64.X10, arena.JITOffMetaLiveCount)
	c.a.SUBImm(arm64.X9, arm64.X9, 1)
	c.a.STRH(arm64.X9, arm64.X10, arena.JITOffMetaLiveCount)
	c.a.LDRW(arm64.X9, arm64.X10, arena.JITOffMetaFreeHead)
	c.a.STRW(arm64.X9, arm64.X2, 0)
	c.a.STRW(arm64.X13, arm64.X10, arena.JITOffMetaFreeHead)

	// Update Arena, Ledger, Collector accounting for freed oldBytes.
	c.a.LDR(arm64.X5, a64Ctx, jitCtxArenaPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffArenaAllocBytes)
	c.a.SUB(arm64.X9, arm64.X9, arm64.X12)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffArenaAllocBytes)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffArenaLiveObjects)
	c.a.SUBImm(arm64.X9, arm64.X9, 1)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffArenaLiveObjects)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxLedgerPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.SUBS(arm64.X9, arm64.X9, arm64.X12)
	c.a.CSEL(arm64.X9, arm64.X9, arm64.XZR, arm64.HS)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffLedgerLive)
	c.a.LDR(arm64.X5, a64Ctx, jitCtxCollectorPtr)
	c.a.LDR(arm64.X9, arm64.X5, arena.JITOffCollectorDebt)
	c.a.SUB(arm64.X9, arm64.X9, arm64.X12)
	c.a.STR(arm64.X9, arm64.X5, arena.JITOffCollectorDebt)

	// Write new slot value at oldBytes, nil-fill [oldBytes+16 .. newBytes), commit Table header.
	c.a.LDR(arm64.X7, a64Ctx, jitCtxOptSpill+72) // newPtr
	c.a.ADD(arm64.X6, arm64.X7, arm64.X12)       // X6 = &dst[oldCap]
	c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
	c.a.STP(arm64.X0, arm64.X1, arm64.X6, 0)
	c.a.ADDImm(arm64.X6, arm64.X6, 16)
	c.a.LDR(arm64.X11, a64Ctx, jitCtxOptSpill+56) // oldCap (>= 4)
	c.a.SUBImm(arm64.X5, arm64.X11, 1)            // count = oldCap - 1
	c.a.MOVZ(arm64.X8, uint16(tagNil), 0)
	lGSNil := c.a.NewLabel()
	c.a.Bind(lGSNil)
	c.a.STP(arm64.XZR, arm64.X8, arm64.X6, 0)
	c.a.ADDImm(arm64.X6, arm64.X6, 16)
	c.a.SUBSImm(arm64.X5, arm64.X5, 1)
	c.a.BCond(arm64.NE, lGSNil)

	c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+16) // tblPtr
	c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+64) // newRef
	c.a.STRW(arm64.X0, arm64.X2, jitTblStorageRef)
	c.a.ADDImm(arm64.X8, arm64.X11, 1)
	c.a.STRB(arm64.X8, arm64.X2, jitTblSlotsLen)
	c.a.LSLImm(arm64.X8, arm64.X11, 1)
	c.a.STRB(arm64.X8, arm64.X2, jitTblSlotsCap)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+24)
	c.a.STRW(arm64.X9, arm64.X2, jitTblShapeRef)
	c.a.STRB(arm64.XZR, arm64.X2, jitTblTMFlags)
	c.a.B(lHit)

	// lGetTblHashInt: exact int-key hash lookup for OP_GETTABLE/OP_GETI when hasHash() && idx >= arrCap.
	// Entry: X2=*Table, X3=jitDictOpGetTblHashInt, X0=int64 key.
	c.a.Bind(lGetTblHashInt)
	c.a.LDRW(arm64.X5, arm64.X2, jitTblStorageRef)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.TBNZ(arm64.X5, jitArenaLargeBit, lMiss)
	c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
	c.a.MOV(arm64.X7, arm64.X0) // X7 = key
	c.emitResolveSmall(arm64.X5, arm64.X8, arm64.X9)
	c.a.LDRW(arm64.X5, arm64.X8, jitThashNodesRef)
	c.a.CBZ(arm64.X5, lMiss)
	c.a.LDRB(arm64.X6, arm64.X8, jitThashLsize)
	c.a.MOVZ(arm64.X9, 1, 0)
	c.a.LSL(arm64.X6, arm64.X9, arm64.X6)
	c.a.SUBImm(arm64.X6, arm64.X6, 1)               // X6 = mask
	c.emitResolveFast(arm64.X5, arm64.X5, arm64.X9) // X5 = &nodes[0]
	c.a.ORRImm(arm64.X9, arm64.X6, 1)               // X9 = mod
	c.a.UDIV(arm64.X8, arm64.X7, arm64.X9)
	c.a.MSUB(arm64.X8, arm64.X8, arm64.X9, arm64.X7) // X8 = idx
	lGHLoop := c.a.NewLabel()
	lGHNext := c.a.NewLabel()
	lGHAbsent := c.a.NewLabel()
	c.a.Bind(lGHLoop)
	c.a.CMP(arm64.X8, arm64.X6)
	c.a.BCond(arm64.HI, lMiss)
	c.a.ADDShift(arm64.X10, arm64.X8, arm64.X8, arm64.ShiftLSL, 2)
	c.a.ADDShift(arm64.X10, arm64.X5, arm64.X10, arm64.ShiftLSL, 3)
	c.a.LDP(arm64.X11, arm64.X12, arm64.X10, jitHNodeKey)
	c.a.CMPImm(arm64.X12, uint32(tagInt))
	c.a.BCond(arm64.NE, lGHNext)
	c.a.CMP(arm64.X11, arm64.X7)
	c.a.BCond(arm64.NE, lGHNext)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X10, jitHNodeVal)
	c.a.CMPImm(arm64.X1, uint32(tagNil))
	c.a.BCond(arm64.NE, lHit)
	c.a.CBZ(arm64.X4, lHit)
	c.a.B(lMiss)
	c.a.Bind(lGHNext)
	c.a.LDRSW(arm64.X11, arm64.X10, jitHNodeNext)
	c.a.CBZ(arm64.X11, lGHAbsent)
	c.a.ADD(arm64.X8, arm64.X8, arm64.X11)
	c.a.B(lGHLoop)
	c.a.Bind(lGHAbsent)
	c.a.CBNZ(arm64.X4, lMiss)
	c.a.MOVZ(arm64.X0, 0, 0)
	c.a.MOVZ(arm64.X1, uint16(tagNil), 0)
	c.a.B(lHit)

	// lBarrierBack: exact inline Collector.BarrierBack(tbl.self).
	// Entry: X2=*Table, X3=jitDictOpBarrierBack.
	// Preserves X0..X2, X7, X10..X15; clobbers X4, X5, X6, X8, X9.
	c.a.Bind(lBarrierBack)
	lBBRet := c.a.NewLabel()
	lBBSkipLink := c.a.NewLabel()
	lBBSkipAge := c.a.NewLabel()
	c.a.LDRB(arm64.X4, arm64.X2, jitTblMark)
	c.a.TBZ(arm64.X4, jitMarkBlackBit, lBBRet)
	c.a.UBFX(arm64.X5, arm64.X4, jitAgeShift, 3)
	c.a.ANDImm(arm64.X4, arm64.X4, ^uint64(jitMarkColorMask))
	c.a.CMPImm(arm64.X5, uint32(jitAgeTouched2))
	c.a.BCond(arm64.EQ, lBBSkipLink)
	c.a.LDR(arm64.X6, a64Ctx, jitCtxCollectorPtr)
	c.a.LDRW(arm64.X8, arm64.X6, arena.JITOffCollectorGrayAgain)
	c.a.STRW(arm64.X8, arm64.X2, arena.JITOffWorkLink)
	c.a.LDRW(arm64.X8, arm64.X2, jitTblSelf)
	c.a.STRW(arm64.X8, arm64.X6, arena.JITOffCollectorGrayAgain)
	c.a.Bind(lBBSkipLink)
	c.a.CMPImm(arm64.X5, uint32(jitAgeSurvival))
	c.a.BCond(arm64.LS, lBBSkipAge)
	c.a.ANDImm(arm64.X4, arm64.X4, ^uint64(jitAgeMask))
	c.a.MOVZ(arm64.X6, uint16(jitAgeTouched1<<jitAgeShift), 0)
	c.a.ORR(arm64.X4, arm64.X4, arm64.X6)
	c.a.Bind(lBBSkipAge)
	c.a.STRB(arm64.X4, arm64.X2, jitTblMark)
	c.a.Bind(lBBRet)
	c.a.RET()
}

func (c *a64Baseline) emitTableSlotsBase(tbl, dst, tmp arm64.Reg, alwaysExternal bool) {
	c.a.LDRW(dst, tbl, jitTblStorageRef)
	if alwaysExternal {
		c.emitResolveSmall(dst, dst, tmp)
		return
	}
	ext, done := c.a.NewLabel(), c.a.NewLabel()
	c.a.CBNZ(dst, ext)
	c.a.ADDImm(dst, tbl, uint32(jitTblInlineSlots))
	c.a.B(done)
	c.a.Bind(ext)
	c.emitResolveSmall(dst, dst, tmp)
	c.a.Bind(done)
}

func (c *a64Baseline) loadSlotFromBase(slotsReg arm64.Reg, slot int, bitsDst, tagDst, tmp arm64.Reg) {
	off := int32(slot) * 16
	if off <= 504 {
		c.a.LDP(bitsDst, tagDst, slotsReg, off)
		return
	}
	if off+8 <= 32760 {
		c.a.LDR(bitsDst, slotsReg, off)
		c.a.LDR(tagDst, slotsReg, off+8)
		return
	}
	c.a.MOVImm64(tmp, uint64(off))
	c.a.ADD(tmp, slotsReg, tmp)
	c.a.LDP(bitsDst, tagDst, tmp, 0)
}

func (c *a64Baseline) storeSlotFromBase(slotsReg arm64.Reg, slot int, bitsSrc, tagSrc, tmp arm64.Reg) {
	off := int32(slot) * 16
	if off <= 504 {
		c.a.STP(bitsSrc, tagSrc, slotsReg, off)
		return
	}
	if off+8 <= 32760 {
		c.a.STR(bitsSrc, slotsReg, off)
		c.a.STR(tagSrc, slotsReg, off+8)
		return
	}
	c.a.MOVImm64(tmp, uint64(off))
	c.a.ADD(tmp, slotsReg, tmp)
	c.a.STP(bitsSrc, tagSrc, tmp, 0)
}

func (c *a64Baseline) emitAddRegImm64(dst, src arm64.Reg, delta int64, tmp arm64.Reg) {
	if delta == 0 {
		if dst != src {
			c.a.MOV(dst, src)
		}
		return
	}
	if delta > 0 && delta < 4096 {
		c.a.ADDImm(dst, src, uint32(delta))
		return
	}
	if delta < 0 && -delta < 4096 {
		c.a.SUBImm(dst, src, uint32(-delta))
		return
	}
	c.a.MOVImm64(tmp, uint64(delta))
	c.a.ADD(dst, src, tmp)
}

func (c *a64Baseline) evalLeafIdxArgs(args []fusedLeafArg, ex leafIndexExpr, dst arm64.Reg) {
	a1 := args[ex.p1]
	delta := int64(ex.imm) - 1
	if a1.kind == fusedArgInt {
		v := a1.constVal + delta
		switch ex.kind {
		case leafExprParam:
			c.a.MOVImm64(dst, uint64(v))
			return
		case leafExprAdd:
			a2 := args[ex.p2]
			if a2.kind == fusedArgInt {
				c.a.MOVImm64(dst, uint64(v+a2.constVal))
				return
			}
			c.loadReg(a2.srcReg, dst, arm64.X6)
			c.emitAddRegImm64(dst, dst, v, arm64.X4)
			return
		case leafExprSub:
			a2 := args[ex.p2]
			if a2.kind == fusedArgInt {
				c.a.MOVImm64(dst, uint64(v-a2.constVal))
				return
			}
			c.a.MOVImm64(dst, uint64(v))
			c.loadReg(a2.srcReg, arm64.X4, arm64.X6)
			c.a.SUB(dst, dst, arm64.X4)
			return
		}
	}
	c.loadReg(a1.srcReg, dst, arm64.X6)
	switch ex.kind {
	case leafExprAdd:
		a2 := args[ex.p2]
		if a2.kind == fusedArgInt {
			delta += a2.constVal
		} else {
			c.loadReg(a2.srcReg, arm64.X4, arm64.X6)
			c.a.ADD(dst, dst, arm64.X4)
		}
	case leafExprSub:
		a2 := args[ex.p2]
		if a2.kind == fusedArgInt {
			delta -= a2.constVal
		} else {
			c.loadReg(a2.srcReg, arm64.X4, arm64.X6)
			c.a.SUB(dst, dst, arm64.X4)
		}
	}
	c.emitAddRegImm64(dst, dst, delta, arm64.X4)
}

func (c *a64Baseline) emitFusedSelfLeaf(fp *fusedSelfLeafPlan) {
	sc := fp.sc
	plan := fp.plan
	lBail := c.a.NewLabel()
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lBail)
		c.inReuseValid = false
		c.inReuseNoProto = false
		c.hasOutReuse = false
		c.hasOutSelfCall = false
		c.emitGetField(fp.selfPC, c.code[fp.selfPC], true)
		c.a.B(c.pcLabels[fp.selfPC+1])
	})

	// Guard receiver is a table with expected canonical shape.
	c.loadReg(fp.selfReg, arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lBail)
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4) // X2 = *Table
	c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
	c.a.MOVImm32(arm64.X5, sc.ShapeRef)
	c.a.CMPW(arm64.X4, arm64.X5)
	c.a.BCond(arm64.NE, lBail)

	slotsResolved := false
	if sc.IsProtoVal {
		c.a.MOVImm64(arm64.X4, sc.ProtoEpoch)
		c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
		c.a.CMP(arm64.X4, arm64.X5)
		c.a.BCond(arm64.NE, lBail)
	} else {
		maxSlot := int(sc.Slot)
		for _, cl := range plan.clauses {
			if int(cl.fieldSlot) > maxSlot {
				maxSlot = int(cl.fieldSlot)
			}
		}
		for _, f := range plan.fields {
			if int(f.slot) > maxSlot {
				maxSlot = int(f.slot)
			}
		}
		c.emitTableSlotsBase(arm64.X2, arm64.X12, arm64.X4, maxSlot >= maxInlineRecord)
		slotsResolved = true
		c.loadSlotFromBase(arm64.X12, int(sc.Slot), arm64.X4, arm64.X5, arm64.X6)
		c.a.CMPImm(arm64.X5, uint32(tagClosure))
		c.a.BCond(arm64.NE, lBail)
		c.emitResolveSmall(arm64.X4, arm64.X4, arm64.X5)
		c.a.LDRW(arm64.X4, arm64.X4, jitClProtoIdx)
		c.a.MOVImm32(arm64.X5, sc.MethodProtoIdx)
		c.a.CMPW(arm64.X4, arm64.X5)
		c.a.BCond(arm64.NE, lBail)
	}

	c.emitSelfLeafBody(fp.callPC, fp.callA, fp.callC, false, sc, plan, fp.args[:plan.numParams], lBail, slotsResolved)
}

func (c *a64Baseline) emitPolyLeafSlot(tblReg arm64.Reg, plan *baselineLeafPlan, primarySlot uint16, altSlots [3]uint16, dstReg, tmpReg arm64.Reg) {
	allSame := true
	for i := range int(plan.altShapeCount) {
		if altSlots[i] != primarySlot {
			allSame = false
			break
		}
	}
	if plan.altShapeCount == 0 || allSame {
		c.emitFixedTableSlot(tblReg, int(primarySlot), dstReg, tmpReg)
		return
	}
	c.a.LDR(arm64.X9, a64Ctx, jitCtxOptSpill+30*8)
	c.a.MOVZ(arm64.X11, primarySlot, 0)
	for i := range int(plan.altShapeCount) {
		c.a.MOVImm32(tmpReg, plan.altShapes[i])
		c.a.CMPW(arm64.X9, tmpReg)
		c.a.MOVZ(tmpReg, altSlots[i], 0)
		c.a.CSEL(arm64.X11, tmpReg, arm64.X11, arm64.EQ)
	}
	c.emitTableSlotAddr(tblReg, arm64.X11, dstReg, tmpReg)
}

func (c *a64Baseline) tryEmitInlineLeafCall(ipc, a, b, cArg int, isTail bool, sc *ir.SelfCall) bool {
	plan := analyzeBaselineLeafMethod(sc)
	if !baselineLeafPlanFitsCall(plan, b, cArg, isTail) {
		return false
	}

	lNormal := c.a.NewLabel()
	lRestore := c.a.NewLabel()
	c.a.MOVImm32(arm64.X9, sc.MethodProtoIdx)
	c.a.CMPW(arm64.X8, arm64.X9)
	c.a.BCond(arm64.NE, lNormal)

	finish1 := func(bitsReg, tagReg arm64.Reg) {
		if isTail {
			if bitsReg != arm64.X14 {
				c.a.MOV(arm64.X14, bitsReg)
			}
			if tagReg != arm64.X15 {
				c.a.MOV(arm64.X15, tagReg)
			}
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeReg(a, bitsReg, tagReg)
			}
			c.a.B(c.pcLabels[ipc+1])
		}
	}
	finish1TagImm := func(bitsReg arm64.Reg, tag uint16) {
		if isTail {
			if bitsReg != arm64.X14 {
				c.a.MOV(arm64.X14, bitsReg)
			}
			c.a.MOVZ(arm64.X15, tag, 0)
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				if tag == 0 {
					c.storeReg(a, bitsReg, arm64.XZR)
				} else {
					c.a.MOVZ(arm64.X15, tag, 0)
					c.storeReg(a, bitsReg, arm64.X15)
				}
			}
			c.a.B(c.pcLabels[ipc+1])
		}
	}

	if plan.kind == leafPlanGeneralDAG {
		c.emitInlineDAG(ipc, a, cArg, isTail, plan.dag, lRestore)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRestore)
			c.loadReg(a, arm64.X5, arm64.X6)
			c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
			c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
			c.a.B(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	if plan.kind == leafPlanCallCmp3 {
		c.loadReg(a+1, arm64.X0, arm64.X1)
		c.loadReg(a+2, arm64.X2, arm64.X3)
		lCmpFloat := c.a.NewLabel()
		lCmpStore := c.a.NewLabel()
		lCmpZero := c.a.NewLabel()
		lCmpNeg := c.a.NewLabel()
		lCmpPos := c.a.NewLabel()
		lCmpUnord := c.a.NewLabel()
		c.a.CBNZ(arm64.X1, lCmpFloat)
		c.a.CBNZ(arm64.X3, lRestore)
		c.a.CMP(arm64.X0, arm64.X2)
		c.a.MOVZ(arm64.X4, 0, 0)
		c.a.MOVImm64(arm64.X5, ^uint64(0))
		c.a.MOVZ(arm64.X6, 1, 0)
		c.a.CSEL(arm64.X4, arm64.X4, arm64.X5, arm64.EQ)
		c.a.CSEL(arm64.X4, arm64.X6, arm64.X4, arm64.GT)
		c.a.B(lCmpStore)

		c.a.Bind(lCmpFloat)
		c.a.CMPImm(arm64.X1, uint32(tagFloat))
		c.a.BCond(arm64.NE, lRestore)
		c.a.CMPImm(arm64.X3, uint32(tagFloat))
		c.a.BCond(arm64.NE, lRestore)
		c.a.FMOVToF(arm64.D0, arm64.X0)
		c.a.FMOVToF(arm64.D1, arm64.X2)
		c.a.FCMP(arm64.D0, arm64.D1)
		c.a.BCond(arm64.VS, lCmpUnord)
		c.a.BCond(arm64.EQ, lCmpZero)
		c.a.BCond(arm64.MI, lCmpNeg)
		c.a.Bind(lCmpPos)
		c.a.MOVZ(arm64.X4, 1, 0)
		c.a.B(lCmpStore)
		c.a.Bind(lCmpZero)
		c.a.MOVZ(arm64.X4, 0, 0)
		c.a.B(lCmpStore)
		c.a.Bind(lCmpNeg)
		c.a.MOVImm64(arm64.X4, ^uint64(0))
		c.a.Bind(lCmpStore)
		finish1TagImm(arm64.X4, uint16(tagInt))
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lCmpUnord)
			c.a.FCMP(arm64.D0, arm64.D0)
			c.a.BCond(arm64.VS, lCmpNeg)
			c.a.B(lCmpPos)
			c.a.Bind(lRestore)
			c.loadReg(a, arm64.X5, arm64.X6)
			c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
			c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
			c.a.B(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	if plan.kind == leafPlanCallArith2 {
		lhs, rhs := a+1, a+2
		if plan.arithSwap {
			lhs, rhs = a+2, a+1
		}
		c.loadReg(lhs, arm64.X0, arm64.X1)
		c.loadReg(rhs, arm64.X2, arm64.X3)
		isBit := plan.arithOp == bytecode.OP_BAND || plan.arithOp == bytecode.OP_BOR ||
			plan.arithOp == bytecode.OP_BXOR || plan.arithOp == bytecode.OP_SHL || plan.arithOp == bytecode.OP_SHR
		if isBit {
			c.a.CBNZ(arm64.X1, lRestore)
			c.a.CBNZ(arm64.X3, lRestore)
			switch plan.arithOp {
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
			finish1TagImm(arm64.X0, uint16(tagInt))
			c.deferred = append(c.deferred, func() {
				c.a.Bind(lRestore)
				c.loadReg(a, arm64.X5, arm64.X6)
				c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
				c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
				c.a.B(lNormal)
			})
			c.a.Bind(lNormal)
			return true
		}
		lArithFloat := c.a.NewLabel()
		c.a.CBNZ(arm64.X1, lArithFloat)
		c.a.CBNZ(arm64.X3, lRestore)
		switch plan.arithOp {
		case bytecode.OP_ADD:
			c.a.ADD(arm64.X0, arm64.X0, arm64.X2)
		case bytecode.OP_SUB:
			c.a.SUB(arm64.X0, arm64.X0, arm64.X2)
		case bytecode.OP_MUL:
			c.a.MUL(arm64.X0, arm64.X0, arm64.X2)
		}
		finish1TagImm(arm64.X0, uint16(tagInt))

		c.a.Bind(lArithFloat)
		c.a.CMPImm(arm64.X1, uint32(tagFloat))
		c.a.BCond(arm64.NE, lRestore)
		c.a.CMPImm(arm64.X3, uint32(tagFloat))
		c.a.BCond(arm64.NE, lRestore)
		c.a.FMOVToF(arm64.D0, arm64.X0)
		c.a.FMOVToF(arm64.D1, arm64.X2)
		switch plan.arithOp {
		case bytecode.OP_ADD:
			c.a.FADD(arm64.D0, arm64.D0, arm64.D1)
		case bytecode.OP_SUB:
			c.a.FSUB(arm64.D0, arm64.D0, arm64.D1)
		case bytecode.OP_MUL:
			c.a.FMUL(arm64.D0, arm64.D0, arm64.D1)
		}
		c.a.FMOVToG(arm64.X0, arm64.D0)
		finish1TagImm(arm64.X0, uint16(tagFloat))
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRestore)
			c.loadReg(a, arm64.X5, arm64.X6)
			c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
			c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
			c.a.B(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	// Guard self is table with expected canonical shape (or up to 4 polymorphic shapes).
	c.loadReg(a+1, arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lRestore)
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4) // X2 = *Table
	if plan.altShapeCount == 0 {
		c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
		c.a.MOVImm32(arm64.X5, plan.shapeRef)
		c.a.CMPW(arm64.X4, arm64.X5)
		c.a.BCond(arm64.NE, lRestore)
	} else {
		lShapeOK := c.a.NewLabel()
		c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
		c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+30*8)
		c.a.MOVImm32(arm64.X5, plan.shapeRef)
		c.a.CMPW(arm64.X4, arm64.X5)
		c.a.BCond(arm64.EQ, lShapeOK)
		for i := range int(plan.altShapeCount) {
			c.a.MOVImm32(arm64.X5, plan.altShapes[i])
			c.a.CMPW(arm64.X4, arm64.X5)
			c.a.BCond(arm64.EQ, lShapeOK)
		}
		c.a.B(lRestore)
		c.a.Bind(lShapeOK)
	}

	if plan.kind == leafPlanCallFieldGet {
		c.emitPolyLeafSlot(arm64.X2, plan, plan.getFieldSlot, plan.getFieldAltSlots, arm64.X4, arm64.X5)
		c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
		if !plan.getFieldNoMeta {
			lGFStore := c.a.NewLabel()
			c.a.CMPImm(arm64.X1, uint32(tagNil))
			c.a.BCond(arm64.NE, lGFStore)
			if !plan.getFieldAbsent {
				c.a.B(lRestore)
			} else {
				c.a.MOVImm64(arm64.X4, plan.getFieldEpoch)
				c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
				c.a.CMP(arm64.X4, arm64.X5)
				c.a.BCond(arm64.NE, lRestore)
			}
			c.a.Bind(lGFStore)
		}
		finish1(arm64.X0, arm64.X1)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRestore)
			c.loadReg(a, arm64.X5, arm64.X6)
			c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
			c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
			c.a.B(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	var argsBuf [8]fusedLeafArg
	for p := 1; p < int(plan.numParams); p++ {
		argsBuf[p] = fusedLeafArg{kind: fusedArgReg, srcReg: a + 1 + p}
	}
	c.emitSelfLeafBody(ipc, a, cArg, isTail, sc, plan, argsBuf[:plan.numParams], lRestore, false)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lRestore)
		c.loadReg(a, arm64.X5, arm64.X6)
		c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
		c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
		c.a.B(lNormal)
	})
	c.a.Bind(lNormal)
	return true
}

// emitSelfLeafBody emits the transactional inline body for a self-method baselineLeafPlan.
// Entry: X2 = *Table (self, shape verified), X0/X1 = self Value; if slotsResolved is true,
// X12 already holds self's slot array base pointer.
func (c *a64Baseline) emitSelfLeafBody(ipc, a, cArg int, isTail bool, sc *ir.SelfCall, plan *baselineLeafPlan, args []fusedLeafArg, lBail arm64.Label, slotsResolved bool) {
	finish1 := func(bitsReg, tagReg arm64.Reg) {
		if isTail {
			c.a.MOV(arm64.X14, bitsReg)
			c.a.MOV(arm64.X15, tagReg)
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeReg(a, bitsReg, tagReg)
			}
			c.a.B(c.pcLabels[ipc+1])
		}
	}
	if plan.kind == leafPlanSelfFieldCmp {
		if plan.altShapeCount > 0 {
			c.emitPolyLeafSlot(arm64.X2, plan, plan.cmpF1.Slot, plan.cmpF1.AltSlots, arm64.X4, arm64.X5)
			c.a.LDP(arm64.X6, arm64.X7, arm64.X4, 0)
			c.a.CBNZ(arm64.X7, lBail)

			c.emitPolyLeafSlot(arm64.X2, plan, plan.cmpF2.Slot, plan.cmpF2.AltSlots, arm64.X4, arm64.X5)
			c.a.LDP(arm64.X8, arm64.X7, arm64.X4, 0)
			c.a.CBNZ(arm64.X7, lBail)
		} else {
			if !slotsResolved {
				maxSlot := max(int(plan.cmpF1.Slot), int(plan.cmpF2.Slot))
				c.emitTableSlotsBase(arm64.X2, arm64.X12, arm64.X4, maxSlot >= maxInlineRecord)
			}
			c.loadSlotFromBase(arm64.X12, int(plan.cmpF1.Slot), arm64.X6, arm64.X7, arm64.X4)
			c.a.CBNZ(arm64.X7, lBail)
			c.loadSlotFromBase(arm64.X12, int(plan.cmpF2.Slot), arm64.X8, arm64.X7, arm64.X4)
			c.a.CBNZ(arm64.X7, lBail)
		}

		c.a.CMP(arm64.X6, arm64.X8)
		var cond arm64.Cond
		switch plan.cmpOp {
		case bytecode.OP_EQ:
			cond = arm64.EQ
		case bytecode.OP_LT:
			cond = arm64.LT
		case bytecode.OP_LE:
			cond = arm64.LE
		}
		if plan.cmpInvert {
			switch cond {
			case arm64.EQ:
				cond = arm64.NE
			case arm64.LT:
				cond = arm64.GE
			case arm64.LE:
				cond = arm64.GT
			}
		}
		c.a.MOVZ(arm64.X4, uint16(tagFalse), 0)
		c.a.MOVZ(arm64.X5, uint16(tagTrue), 0)
		c.a.CSEL(arm64.X4, arm64.X5, arm64.X4, cond)
		finish1(arm64.XZR, arm64.X4)
		return
	}

	if plan.kind == leafPlanSelfFieldSet {
		c.a.LDRB(arm64.X3, arm64.X2, jitTblFlags)
		c.branchBitSet(arm64.X3, jitTblFlagIsProtoBit, lBail)
		if !slotsResolved && plan.altShapeCount == 0 {
			maxSlot := 0
			for _, sop := range plan.setOps {
				if int(sop.slot) > maxSlot {
					maxSlot = int(sop.slot)
				}
			}
			c.emitTableSlotsBase(arm64.X2, arm64.X12, arm64.X4, maxSlot >= maxInlineRecord)
		}
		for _, sop := range plan.setOps {
			if !sop.noMeta {
				lSlotOK := c.a.NewLabel()
				if plan.altShapeCount > 0 {
					c.emitPolyLeafSlot(arm64.X2, plan, sop.slot, sop.altSlots, arm64.X4, arm64.X5)
					c.a.LDR(arm64.X6, arm64.X4, jitValTag)
				} else {
					c.loadSlotFromBase(arm64.X12, int(sop.slot), arm64.X4, arm64.X6, arm64.X5)
				}
				c.a.CMPImm(arm64.X6, uint32(tagNil))
				c.a.BCond(arm64.NE, lSlotOK)
				if !sop.ownNilSafe {
					c.a.B(lBail)
				} else {
					c.a.MOVImm64(arm64.X4, sop.protoEpoch)
					c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
					c.a.CMP(arm64.X4, arm64.X5)
					c.a.BCond(arm64.NE, lBail)
				}
				c.a.Bind(lSlotOK)
			}
			if sop.isParam {
				arg := args[sop.paramIdx]
				if arg.kind == fusedArgReg {
					lBarOK := c.a.NewLabel()
					c.loadReg(arg.srcReg, arm64.X6, arm64.X7)
					c.a.SUBImm(arm64.X8, arm64.X7, uint32(tagFirstGC))
					c.a.CMPImm(arm64.X8, uint32(tagLastGC-tagFirstGC))
					c.a.BCond(arm64.HI, lBarOK)
					c.a.LDRB(arm64.X8, arm64.X2, jitTblMark)
					c.branchBitSet(arm64.X8, jitMarkBlackBit, lBail)
					c.a.Bind(lBarOK)
				}
			}
		}
		for _, sop := range plan.setOps {
			if sop.isParam {
				arg := args[sop.paramIdx]
				switch arg.kind {
				case fusedArgReg:
					c.loadReg(arg.srcReg, arm64.X6, arm64.X7)
				case fusedArgBool:
					c.a.MOVZ(arm64.X6, 0, 0)
					if arg.constVal != 0 {
						c.a.MOVZ(arm64.X7, uint16(tagTrue), 0)
					} else {
						c.a.MOVZ(arm64.X7, uint16(tagFalse), 0)
					}
				case fusedArgInt:
					c.a.MOVImm64(arm64.X6, uint64(arg.constVal))
					c.a.MOVZ(arm64.X7, 0, 0)
				}
				if plan.altShapeCount > 0 {
					c.emitPolyLeafSlot(arm64.X2, plan, sop.slot, sop.altSlots, arm64.X4, arm64.X5)
					c.a.STP(arm64.X6, arm64.X7, arm64.X4, 0)
				} else {
					c.storeSlotFromBase(arm64.X12, int(sop.slot), arm64.X6, arm64.X7, arm64.X4)
				}
			} else {
				c.a.MOVImm64(arm64.X6, sop.constBits)
				c.a.MOVZ(arm64.X7, uint16(sop.constTag), 0)
				if plan.altShapeCount > 0 {
					c.emitPolyLeafSlot(arm64.X2, plan, sop.slot, sop.altSlots, arm64.X4, arm64.X5)
					c.a.STP(arm64.X6, arm64.X7, arm64.X4, 0)
				} else {
					c.storeSlotFromBase(arm64.X12, int(sop.slot), arm64.X6, arm64.X7, arm64.X4)
				}
			}
		}
		if isTail {
			if plan.setReturnSelf {
				finish1(arm64.X0, arm64.X1)
			} else {
				c.emitReturn0()
			}
		} else {
			if cArg == 2 {
				if plan.setReturnSelf {
					c.storeReg(a, arm64.X0, arm64.X1)
				} else {
					c.a.MOVZ(arm64.X4, uint16(tagNil), 0)
					c.storeReg(a, arm64.XZR, arm64.X4)
				}
			}
			c.a.B(c.pcLabels[ipc+1])
		}
		return
	}

	if plan.kind == leafPlanSelfFieldBool {
		mcode := sc.MethodProto.Code
		lbls := make([]arm64.Label, len(mcode))
		for i := range lbls {
			lbls[i] = c.a.NewLabel()
		}
		c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+0)
		c.a.STR(arm64.X1, a64Ctx, jitCtxOptSpill+8)
		spillBits := func(r int) int32 { return jitCtxOptSpill + int32(r*16) }
		spillTag := func(r int) int32 { return jitCtxOptSpill + int32(r*16+8) }
		if !slotsResolved && plan.altShapeCount == 0 {
			maxSlot := 0
			for _, ff := range plan.boolFields {
				if int(ff.Slot) > maxSlot {
					maxSlot = int(ff.Slot)
				}
			}
			c.emitTableSlotsBase(arm64.X2, arm64.X12, arm64.X4, maxSlot >= maxInlineRecord)
		}
		for mpc, mw := range mcode {
			c.a.Bind(lbls[mpc])
			switch mw.Op() {
			case bytecode.OP_GETFIELD:
				ff := plan.boolFields[mpc]
				if plan.altShapeCount > 0 {
					c.emitPolyLeafSlot(arm64.X2, plan, ff.Slot, ff.AltSlots, arm64.X4, arm64.X5)
					c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
				} else {
					c.loadSlotFromBase(arm64.X12, int(ff.Slot), arm64.X0, arm64.X1, arm64.X4)
				}
				if !ff.NoMeta {
					lOK := c.a.NewLabel()
					c.a.CMPImm(arm64.X1, uint32(tagNil))
					c.a.BCond(arm64.NE, lOK)
					if !ff.OwnNilSafe {
						c.a.B(lBail)
					} else {
						c.a.MOVImm64(arm64.X4, ff.ProtoEpoch)
						c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
						c.a.CMP(arm64.X4, arm64.X5)
						c.a.BCond(arm64.NE, lBail)
					}
					c.a.Bind(lOK)
				}
				c.a.STR(arm64.X0, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X1, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_NOT:
				c.a.LDR(arm64.X0, a64Ctx, spillTag(mw.B()))
				c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
				c.a.CMPImm(arm64.X0, 1)
				c.a.MOVZ(arm64.X4, uint16(tagFalse), 0)
				c.a.MOVZ(arm64.X5, uint16(tagTrue), 0)
				c.a.CSEL(arm64.X4, arm64.X5, arm64.X4, arm64.LS)
				c.a.STR(arm64.XZR, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X4, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_MOVE:
				c.a.LDR(arm64.X0, a64Ctx, spillBits(mw.B()))
				c.a.LDR(arm64.X1, a64Ctx, spillTag(mw.B()))
				c.a.STR(arm64.X0, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X1, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_LOADTRUE:
				c.a.MOVZ(arm64.X4, uint16(tagTrue), 0)
				c.a.STR(arm64.XZR, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X4, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_LOADFALSE:
				c.a.MOVZ(arm64.X4, uint16(tagFalse), 0)
				c.a.STR(arm64.XZR, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X4, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_LOADNIL:
				c.a.MOVZ(arm64.X4, uint16(tagNil), 0)
				c.a.STR(arm64.XZR, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X4, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_LFALSESKIP:
				c.a.MOVZ(arm64.X4, uint16(tagFalse), 0)
				c.a.STR(arm64.XZR, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X4, a64Ctx, spillTag(mw.A()))
				c.a.B(lbls[mpc+2])
			case bytecode.OP_TEST:
				c.a.LDR(arm64.X0, a64Ctx, spillTag(mw.A()))
				c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
				c.a.CMPImm(arm64.X0, 1)
				if mw.K() {
					c.a.BCond(arm64.LS, lbls[mpc+2])
				} else {
					c.a.BCond(arm64.HI, lbls[mpc+2])
				}
			case bytecode.OP_TESTSET:
				c.a.LDR(arm64.X0, a64Ctx, spillTag(mw.B()))
				c.a.SUBImm(arm64.X0, arm64.X0, uint32(tagNil))
				c.a.CMPImm(arm64.X0, 1)
				if mw.K() {
					c.a.BCond(arm64.LS, lbls[mpc+2])
				} else {
					c.a.BCond(arm64.HI, lbls[mpc+2])
				}
				c.a.LDR(arm64.X0, a64Ctx, spillBits(mw.B()))
				c.a.LDR(arm64.X1, a64Ctx, spillTag(mw.B()))
				c.a.STR(arm64.X0, a64Ctx, spillBits(mw.A()))
				c.a.STR(arm64.X1, a64Ctx, spillTag(mw.A()))
			case bytecode.OP_JMP:
				c.a.B(lbls[mpc+1+mw.SJ()])
			case bytecode.OP_RETURN1:
				c.a.LDR(arm64.X0, a64Ctx, spillBits(mw.A()))
				c.a.LDR(arm64.X1, a64Ctx, spillTag(mw.A()))
				finish1(arm64.X0, arm64.X1)
			}
		}
		return
	}

	// Guard all used integer params are tagInt (0).
	for p := 1; p < int(plan.numParams); p++ {
		if (plan.intParams>>p)&1 != 0 {
			arg := args[p]
			switch arg.kind {
			case fusedArgReg:
				c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
				c.a.CBNZ(arm64.X1, lBail)
			case fusedArgBool:
				c.a.B(lBail)
			}
		}
	}

	if plan.kind == leafPlanBoolAndGetter {
		lRetFalse := c.a.NewLabel()
		if !slotsResolved {
			maxSlot := 0
			for _, cl := range plan.clauses {
				if int(cl.fieldSlot) > maxSlot {
					maxSlot = int(cl.fieldSlot)
				}
			}
			c.emitTableSlotsBase(arm64.X2, arm64.X12, arm64.X4, maxSlot >= maxInlineRecord)
		}
		for _, cl := range plan.clauses {
			c.loadSlotFromBase(arm64.X12, int(cl.fieldSlot), arm64.X0, arm64.X1, arm64.X4)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lBail)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4) // X2 = field *Table
			c.a.LDRB(arm64.X4, arm64.X2, jitTblArrKind)
			c.a.CMPImm(arm64.X4, uint32(cl.arrKind))
			c.a.BCond(arm64.NE, lBail)
			c.evalLeafIdxArgs(args, cl.idxExpr, arm64.X3)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
			c.a.CMP(arm64.X3, arm64.X4)
			c.a.BCond(arm64.HS, lBail)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X4, arm64.X5)
			if cl.arrKind == uint8(arrGeneric) {
				c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 4)
				c.a.LDR(arm64.X1, arm64.X4, jitValTag)
				c.a.CMPImm(arm64.X1, uint32(tagFalse))
				c.a.BCond(arm64.EQ, lRetFalse)
				c.a.CMPImm(arm64.X1, uint32(tagTrue))
				c.a.BCond(arm64.NE, lBail)
			} else {
				c.a.LDRBReg(arm64.X0, arm64.X4, arm64.X3)
				c.a.CBZ(arm64.X0, lRetFalse)
			}
		}
		c.a.MOVZ(arm64.X1, uint16(tagTrue), 0)
		c.storeReg(a, arm64.XZR, arm64.X1)
		c.a.B(c.pcLabels[ipc+1])
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRetFalse)
			c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X1)
			c.a.B(c.pcLabels[ipc+1])
		})
		return
	}

	if plan.kind == leafPlanLinkedWalk {
		if !plan.walkNoMeta {
			c.a.MOVImm64(arm64.X4, plan.walkProtoEpoch)
			c.a.LDR(arm64.X5, a64Ctx, jitCtxProtoEpoch)
			c.a.CMP(arm64.X4, arm64.X5)
			c.a.BCond(arm64.NE, lBail)
		}
		loadWalkArg := func(arg fusedLeafArg, bitsReg, tagReg arm64.Reg) {
			switch arg.kind {
			case fusedArgReg:
				c.loadReg(arg.srcReg, bitsReg, tagReg)
			case fusedArgBool:
				c.a.MOVZ(bitsReg, 0, 0)
				if arg.constVal != 0 {
					c.a.MOVZ(tagReg, uint16(tagTrue), 0)
				} else {
					c.a.MOVZ(tagReg, uint16(tagFalse), 0)
				}
			case fusedArgInt:
				c.a.MOVImm64(bitsReg, uint64(arg.constVal))
				c.a.MOVZ(tagReg, 0, 0)
			}
		}
		loadWalkArg(args[plan.walkParamX], arm64.X10, arm64.X11)
		loadWalkArg(args[plan.walkParamY], arm64.X12, arm64.X13)
		lWalk := c.a.NewLabel()
		lRetFalse := c.a.NewLabel()
		lRetTrue := c.a.NewLabel()
		c.a.Bind(lWalk)
		c.a.CMPImm(arm64.X13, uint32(tagNil))
		c.a.BCond(arm64.EQ, lRetFalse)
		c.a.CMPImm(arm64.X13, uint32(tagFalse))
		c.a.BCond(arm64.EQ, lRetFalse)
		c.a.CMPImm(arm64.X11, uint32(tagNil))
		c.a.BCond(arm64.EQ, lRetTrue)
		c.a.CMPImm(arm64.X11, uint32(tagFalse))
		c.a.BCond(arm64.EQ, lRetTrue)
		c.a.CMPImm(arm64.X11, uint32(tagTable))
		c.a.BCond(arm64.NE, lBail)
		c.a.CMPImm(arm64.X13, uint32(tagTable))
		c.a.BCond(arm64.NE, lBail)
		c.a.CMPImm(a64Poll, 1)
		c.a.BCond(arm64.LE, lBail)
		c.a.SUBImm(a64Poll, a64Poll, 1)
		stepNode := func(bitsReg, tagReg arm64.Reg) {
			lCheckNil := c.a.NewLabel()
			lNext := c.a.NewLabel()
			c.emitResolveSmall(bitsReg, arm64.X2, arm64.X4)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblShapeRef)
			c.a.MOVImm32(arm64.X5, plan.walkNodeShape)
			c.a.CMPW(arm64.X4, arm64.X5)
			c.a.BCond(arm64.NE, lCheckNil)
			c.emitFixedTableSlot(arm64.X2, int(plan.walkNodeSlot), arm64.X6, arm64.X5)
			c.a.LDP(bitsReg, tagReg, arm64.X6, 0)
			if !plan.walkOwnNilSafe {
				c.a.CMPImm(tagReg, uint32(tagNil))
				c.a.BCond(arm64.EQ, lBail)
			}
			c.a.B(lNext)
			c.a.Bind(lCheckNil)
			if plan.walkNilShape != 0 {
				c.a.MOVImm32(arm64.X5, plan.walkNilShape)
				c.a.CMPW(arm64.X4, arm64.X5)
				c.a.BCond(arm64.NE, lBail)
				c.a.MOVZ(bitsReg, 0, 0)
				c.a.MOVZ(tagReg, uint16(tagNil), 0)
			} else {
				c.a.B(lBail)
			}
			c.a.Bind(lNext)
		}
		stepNode(arm64.X10, arm64.X11)
		stepNode(arm64.X12, arm64.X13)
		c.a.B(lWalk)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRetFalse)
			c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
			c.storeReg(a, arm64.XZR, arm64.X1)
			c.a.B(c.pcLabels[ipc+1])
			c.a.Bind(lRetTrue)
			c.a.MOVZ(arm64.X1, uint16(tagTrue), 0)
			c.storeReg(a, arm64.XZR, arm64.X1)
			c.a.B(c.pcLabels[ipc+1])
		})
		return
	}

	// leafPlanArrMultiStore: Phase 1 ALL guards before ANY write.
	var checkedRHS uint64
	for _, st := range plan.stores {
		if st.rhsRead {
			continue
		}
		keyBit := uint64(1) << (uint(st.rhsIdx)*4 + uint(st.arrKind&3))
		if checkedRHS&keyBit != 0 {
			continue
		}
		checkedRHS |= keyBit
		arg := args[st.rhsIdx]
		switch st.arrKind {
		case uint8(arrBool):
			if arg.kind == fusedArgBool {
				continue
			}
			if arg.kind == fusedArgInt {
				c.a.B(lBail)
				return
			}
			c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
			c.a.SUBImm(arm64.X1, arm64.X1, uint32(tagFalse))
			c.a.CMPImm(arm64.X1, 1)
			c.a.BCond(arm64.HI, lBail)
		case uint8(arrInt):
			if arg.kind == fusedArgInt {
				continue
			}
			if arg.kind == fusedArgBool {
				c.a.B(lBail)
				return
			}
			c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
			c.a.CBNZ(arm64.X1, lBail)
		case uint8(arrFloat):
			if arg.kind != fusedArgReg {
				c.a.B(lBail)
				return
			}
			c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagFloat))
			c.a.BCond(arm64.NE, lBail)
		case uint8(arrGeneric):
			if arg.kind != fusedArgReg {
				continue
			}
			c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
			c.a.CMPImm(arm64.X1, uint32(tagTrue))
			c.a.BCond(arm64.HI, lBail)
			c.a.CMPImm(arm64.X1, uint32(tagNil))
			c.a.BCond(arm64.EQ, lBail)
		}
	}

	if !slotsResolved {
		maxSlot := 0
		for _, f := range plan.fields {
			if int(f.slot) > maxSlot {
				maxSlot = int(f.slot)
			}
		}
		c.emitTableSlotsBase(arm64.X2, arm64.X12, arm64.X4, maxSlot >= maxInlineRecord)
	}

	// Fast Path A: single typed array field (e.g. swap(i, j)) with <= 2 unique indices -> fully in registers.
	if len(plan.fields) == 1 && plan.fields[0].arrKind != uint8(arrGeneric) && len(plan.reads) <= 2 && len(plan.stores) <= 2 {
		var uniq [2]leafIndexExpr
		nUniq := 0
		findOrAdd := func(ex leafIndexExpr) int {
			for i := range nUniq {
				if uniq[i] == ex {
					return i
				}
			}
			if nUniq >= len(uniq) {
				return -1
			}
			uniq[nUniq] = ex
			nUniq++
			return nUniq - 1
		}
		var readIdx [2]int
		var storeIdx [2]int
		fitRegs := true
		for i, rd := range plan.reads {
			idx := findOrAdd(rd.idxExpr)
			if idx < 0 {
				fitRegs = false
				break
			}
			readIdx[i] = idx
		}
		if fitRegs {
			for i, st := range plan.stores {
				idx := findOrAdd(st.idxExpr)
				if idx < 0 {
					fitRegs = false
					break
				}
				storeIdx[i] = idx
			}
		}
		if fitRegs {
			f := plan.fields[0]
			c.loadSlotFromBase(arm64.X12, int(f.slot), arm64.X0, arm64.X1, arm64.X4)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lBail)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
			c.a.LDRB(arm64.X4, arm64.X2, jitTblArrKind)
			c.a.CMPImm(arm64.X4, uint32(f.arrKind))
			c.a.BCond(arm64.NE, lBail)
			c.a.LDRW(arm64.X7, arm64.X2, jitTblArrLen)
			idxRegs := [2]arm64.Reg{arm64.X8, arm64.X9}
			for i := range nUniq {
				c.evalLeafIdxArgs(args, uniq[i], idxRegs[i])
				c.a.CMP(idxRegs[i], arm64.X7)
				c.a.BCond(arm64.HS, lBail)
			}
			c.a.LDRW(arm64.X10, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X10, arm64.X10, arm64.X4)
			readRegs := [2]arm64.Reg{arm64.X0, arm64.X1}
			for ri := range plan.reads {
				ir := idxRegs[readIdx[ri]]
				if f.arrKind == uint8(arrBool) {
					c.a.LDRBReg(readRegs[ri], arm64.X10, ir)
				} else {
					c.a.LDRReg(readRegs[ri], arm64.X10, ir, true)
				}
			}
			for si, st := range plan.stores {
				ir := idxRegs[storeIdx[si]]
				var valReg arm64.Reg
				if st.rhsRead {
					valReg = readRegs[st.rhsIdx]
				} else {
					valReg = arm64.X4
					arg := args[st.rhsIdx]
					switch arg.kind {
					case fusedArgBool:
						c.a.MOVZ(valReg, uint16(arg.constVal), 0)
					case fusedArgInt:
						c.a.MOVImm64(valReg, uint64(arg.constVal))
					case fusedArgReg:
						c.loadReg(arg.srcReg, arm64.X4, arm64.X5)
						if f.arrKind == uint8(arrBool) {
							c.a.SUBImm(valReg, arm64.X5, uint32(tagFalse))
						}
					}
				}
				if f.arrKind == uint8(arrBool) {
					c.a.STRBReg(valReg, arm64.X10, ir)
				} else {
					c.a.STRReg(valReg, arm64.X10, ir, true)
				}
			}
			c.a.B(c.pcLabels[ipc+1])
			return
		}
	}

	// Fast Path B: pure multi-store (0 reads, <= 8 stores, e.g. set_row_column).
	if len(plan.reads) == 0 && len(plan.stores) <= 8 {
		for si, st := range plan.stores {
			f := plan.fields[st.fieldIdx]
			c.loadSlotFromBase(arm64.X12, int(f.slot), arm64.X0, arm64.X1, arm64.X4)
			c.a.CMPImm(arm64.X1, uint32(tagTable))
			c.a.BCond(arm64.NE, lBail)
			c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
			c.a.LDRB(arm64.X4, arm64.X2, jitTblArrKind)
			c.a.CMPImm(arm64.X4, uint32(f.arrKind))
			c.a.BCond(arm64.NE, lBail)
			c.evalLeafIdxArgs(args, st.idxExpr, arm64.X3)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
			c.a.CMP(arm64.X3, arm64.X4)
			c.a.BCond(arm64.HS, lBail)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X4, arm64.X5)
			switch st.arrKind {
			case uint8(arrBool):
				c.a.ADD(arm64.X4, arm64.X4, arm64.X3)
			case uint8(arrGeneric):
				c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 4)
				c.a.LDR(arm64.X1, arm64.X4, jitValTag)
				c.a.CMPImm(arm64.X1, uint32(tagNil))
				c.a.BCond(arm64.EQ, lBail)
			default:
				c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 3)
			}
			c.a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+int32(si*8))
		}
		for si, st := range plan.stores {
			c.a.LDR(arm64.X4, a64Ctx, jitCtxOptSpill+int32(si*8))
			arg := args[st.rhsIdx]
			if st.arrKind == uint8(arrGeneric) {
				switch arg.kind {
				case fusedArgBool:
					c.a.MOVZ(arm64.X0, 0, 0)
					if arg.constVal != 0 {
						c.a.MOVZ(arm64.X1, uint16(tagTrue), 0)
					} else {
						c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
					}
				case fusedArgInt:
					c.a.MOVImm64(arm64.X0, uint64(arg.constVal))
					c.a.MOVZ(arm64.X1, 0, 0)
				case fusedArgReg:
					c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
				}
				c.a.STP(arm64.X0, arm64.X1, arm64.X4, 0)
			} else if st.arrKind == uint8(arrBool) {
				if arg.kind == fusedArgBool {
					c.a.MOVZ(arm64.X0, uint16(arg.constVal), 0)
				} else {
					c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
					c.a.SUBImm(arm64.X0, arm64.X1, uint32(tagFalse))
				}
				c.a.STRB(arm64.X0, arm64.X4, 0)
			} else {
				if arg.kind == fusedArgInt {
					c.a.MOVImm64(arm64.X0, uint64(arg.constVal))
				} else {
					c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
				}
				c.a.STR(arm64.X0, arm64.X4, 0)
			}
		}
		c.a.B(c.pcLabels[ipc+1])
		return
	}

	// General multi-field read+store path.
	for fi, f := range plan.fields {
		c.loadSlotFromBase(arm64.X12, int(f.slot), arm64.X0, arm64.X1, arm64.X4)
		c.a.CMPImm(arm64.X1, uint32(tagTable))
		c.a.BCond(arm64.NE, lBail)
		c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4)
		c.a.LDRB(arm64.X4, arm64.X2, jitTblArrKind)
		c.a.CMPImm(arm64.X4, uint32(f.arrKind))
		c.a.BCond(arm64.NE, lBail)
		c.a.STR(arm64.X2, a64Ctx, jitCtxOptSpill+int32(fi*8))
	}
	for _, rd := range plan.reads {
		c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+int32(rd.fieldIdx)*8)
		c.evalLeafIdxArgs(args, rd.idxExpr, arm64.X3)
		c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
		c.a.CMP(arm64.X3, arm64.X4)
		c.a.BCond(arm64.HS, lBail)
		if rd.arrKind == uint8(arrGeneric) {
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X4, arm64.X5)
			c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 4)
			c.a.LDR(arm64.X1, arm64.X4, jitValTag)
			c.a.CMPImm(arm64.X1, uint32(tagTrue))
			c.a.BCond(arm64.HI, lBail)
			c.a.CMPImm(arm64.X1, uint32(tagNil))
			c.a.BCond(arm64.EQ, lBail)
		}
	}
	for _, st := range plan.stores {
		c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+int32(st.fieldIdx)*8)
		c.evalLeafIdxArgs(args, st.idxExpr, arm64.X3)
		c.a.LDRW(arm64.X4, arm64.X2, jitTblArrLen)
		c.a.CMP(arm64.X3, arm64.X4)
		c.a.BCond(arm64.HS, lBail)
		if st.arrKind == uint8(arrGeneric) {
			c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
			c.emitResolveFast(arm64.X4, arm64.X4, arm64.X5)
			c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 4)
			c.a.LDR(arm64.X1, arm64.X4, jitValTag)
			c.a.CMPImm(arm64.X1, uint32(tagNil))
			c.a.BCond(arm64.EQ, lBail)
		}
	}
	for ri, rd := range plan.reads {
		c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+int32(rd.fieldIdx)*8)
		c.evalLeafIdxArgs(args, rd.idxExpr, arm64.X3)
		c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
		c.emitResolveFast(arm64.X4, arm64.X4, arm64.X5)
		if rd.arrKind == uint8(arrBool) {
			c.a.LDRBReg(arm64.X0, arm64.X4, arm64.X3)
			c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+32+int32(ri*8))
		} else if rd.arrKind == uint8(arrGeneric) {
			c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 4)
			c.a.LDP(arm64.X0, arm64.X1, arm64.X4, 0)
			c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+32+int32(ri*8))
			c.a.STR(arm64.X1, a64Ctx, jitCtxOptSpill+72+int32(ri*8))
		} else {
			c.a.LDRReg(arm64.X0, arm64.X4, arm64.X3, true)
			c.a.STR(arm64.X0, a64Ctx, jitCtxOptSpill+32+int32(ri*8))
		}
	}
	for _, st := range plan.stores {
		c.a.LDR(arm64.X2, a64Ctx, jitCtxOptSpill+int32(st.fieldIdx)*8)
		c.evalLeafIdxArgs(args, st.idxExpr, arm64.X3)
		c.a.LDRW(arm64.X4, arm64.X2, jitTblArrRef)
		c.emitResolveFast(arm64.X4, arm64.X4, arm64.X5)
		if st.arrKind == uint8(arrGeneric) {
			if st.rhsRead {
				c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+32+int32(st.rhsIdx)*8)
				c.a.LDR(arm64.X1, a64Ctx, jitCtxOptSpill+72+int32(st.rhsIdx)*8)
			} else {
				arg := args[st.rhsIdx]
				switch arg.kind {
				case fusedArgBool:
					c.a.MOVZ(arm64.X0, 0, 0)
					if arg.constVal != 0 {
						c.a.MOVZ(arm64.X1, uint16(tagTrue), 0)
					} else {
						c.a.MOVZ(arm64.X1, uint16(tagFalse), 0)
					}
				case fusedArgInt:
					c.a.MOVImm64(arm64.X0, uint64(arg.constVal))
					c.a.MOVZ(arm64.X1, 0, 0)
				case fusedArgReg:
					c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
				}
			}
			c.a.ADDShift(arm64.X4, arm64.X4, arm64.X3, arm64.ShiftLSL, 4)
			c.a.STP(arm64.X0, arm64.X1, arm64.X4, 0)
		} else {
			if st.rhsRead {
				c.a.LDR(arm64.X0, a64Ctx, jitCtxOptSpill+32+int32(st.rhsIdx)*8)
			} else {
				arg := args[st.rhsIdx]
				if st.arrKind == uint8(arrBool) {
					if arg.kind == fusedArgBool {
						c.a.MOVZ(arm64.X0, uint16(arg.constVal), 0)
					} else {
						c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
						c.a.SUBImm(arm64.X0, arm64.X1, uint32(tagFalse))
					}
				} else {
					if arg.kind == fusedArgInt {
						c.a.MOVImm64(arm64.X0, uint64(arg.constVal))
					} else {
						c.loadReg(arg.srcReg, arm64.X0, arm64.X1)
					}
				}
			}
			if st.arrKind == uint8(arrBool) {
				c.a.STRBReg(arm64.X0, arm64.X4, arm64.X3)
			} else {
				c.a.STRReg(arm64.X0, arm64.X4, arm64.X3, true)
			}
		}
	}
	c.a.B(c.pcLabels[ipc+1])
}

func (c *a64Baseline) emitTailCall(ipc int, w bytecode.Instruction) {
	c.emitSyncFastRec()
	// A poll must precede any change to the open list. Once the
	// prefix is closed, a failed callee guard may resume in OP_TAILCALL.
	if w.K() {
		c.a.SUBSImm(a64Poll, a64Poll, 1)
		c.a.BCond(arm64.LE, c.poll(ipc))
		c.emitCloseUpvals(ipc, 0)
	}
	a := w.A()
	nargs := w.B() - 1
	c.loadReg(a, arm64.X5, arm64.X6)
	hasTailSetMeta := w.B() == 3 && !w.K() && ipc < len(c.bp.icSlots) && c.bp.icSlots[ipc] >= 0
	if hasTailSetMeta {
		lSetMeta := c.a.NewLabel()
		lLuaTail := c.a.NewLabel()
		c.a.CMPImm(arm64.X6, uint32(tagClosure))
		c.a.BCond(arm64.NE, lSetMeta)
		c.a.B(lLuaTail)

		// Cached inline `return setmetatable(obj, {__index = Proto})`.
		c.a.Bind(lSetMeta)
		c.a.CMPImm(arm64.X6, uint32(tagStaticNative))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDRW(arm64.X8, a64Ctx, jitCtxSetMetaIdx)
		c.a.CBZ(arm64.X8, c.cold(ipc))
		c.a.CMPW(arm64.X5, arm64.X8)
		c.a.BCond(arm64.NE, c.cold(ipc))

		c.loadICPtr(ipc, arm64.X4)
		c.a.LDRB(arm64.X8, arm64.X4, jitICKind)
		c.a.CMPImm(arm64.X8, uint32(icTailSetMeta))
		c.a.BCond(arm64.NE, c.cold(ipc))

		c.loadReg(a+1, arm64.X5, arm64.X6) // t
		c.a.CMPImm(arm64.X6, uint32(tagTable))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.loadReg(a+2, arm64.X7, arm64.X6) // mt
		c.a.CMPImm(arm64.X6, uint32(tagTable))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.CMPW(arm64.X5, arm64.X7)
		c.a.BCond(arm64.EQ, c.cold(ipc))

		c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X9, arm64.X8, jitThTopScopeID)
		c.a.CBNZ(arm64.X9, c.cold(ipc))
		c.a.LDRSW(arm64.X9, arm64.X8, jitThTBCList)
		c.a.LDR(arm64.X10, a64Ctx, jitCtxBase)
		c.a.CMP(arm64.X9, arm64.X10)
		c.a.BCond(arm64.GE, c.cold(ipc))
		c.a.LDR(arm64.X9, arm64.X8, jitThNFrame)
		c.a.LDR(arm64.X11, arm64.X8, jitThFramesCap)
		c.a.CMP(arm64.X9, arm64.X11)
		c.a.BCond(arm64.GE, c.cold(ipc))

		c.a.LDR(arm64.X13, a64Ctx, jitCtxCurCF)
		c.a.LDR(arm64.X11, arm64.X13, jitCFNResults)
		lTMNResOK := c.a.NewLabel()
		c.a.CMPImm(arm64.X11, 1)
		c.a.BCond(arm64.EQ, lTMNResOK)
		c.a.CMNImm(arm64.X11, 1)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.Bind(lTMNResOK)
		c.a.LDR(arm64.X14, arm64.X13, jitCFFuncIdx)
		c.a.ADDImm(arm64.X11, arm64.X14, 5+stackSlack)
		c.a.LDR(arm64.X12, arm64.X8, jitThStackLen)
		c.a.CMP(arm64.X11, arm64.X12)
		c.a.BCond(arm64.GT, c.cold(ipc))

		// Validate t (X5 -> X2). Allow replacing a pure single-key {__index=Parent}
		// metatable (subclass constructors like IdentitySet.new).
		c.emitResolveSmall(arm64.X5, arm64.X2, arm64.X11)
		c.a.LDRW(arm64.X11, arm64.X2, jitTblMetaRef)
		lTMOldMTOK := c.a.NewLabel()
		lTMCheckOldMT := c.a.NewLabel()
		c.a.CBNZ(arm64.X11, lTMCheckOldMT)
		c.a.Bind(lTMOldMTOK)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lTMCheckOldMT)
			c.a.LDRB(arm64.X15, arm64.X2, jitTblExtraFlags)
			c.a.TBNZ(arm64.X15, jitTblExtraVirtualProxyBit, lTMOldMTOK)
			c.emitResolveSmall(arm64.X11, arm64.X12, arm64.X15)
			c.a.LDRW(arm64.X11, arm64.X12, jitTblMetaRef)
			c.a.CBNZ(arm64.X11, c.cold(ipc))
			c.a.LDRW(arm64.X11, arm64.X12, jitTblArrLen)
			c.a.CBNZ(arm64.X11, c.cold(ipc))
			c.a.LDRB(arm64.X11, arm64.X12, jitTblFlags)
			c.branchBitSet(arm64.X11, jitTblFlagHashBit, c.cold(ipc))
			c.a.MOVZ(arm64.X15, uint16((1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit)), 0)
			c.a.AND(arm64.X11, arm64.X11, arm64.X15)
			c.a.CMP(arm64.X11, arm64.X15)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.LDRB(arm64.X11, arm64.X12, jitTblSlotsLen)
			c.a.CMPImm(arm64.X11, 1)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.LDRW(arm64.X11, arm64.X12, jitTblStorageRef)
			c.a.CBNZ(arm64.X11, c.cold(ipc))
			c.a.LDRW(arm64.X11, arm64.X12, jitTblShapeRef)
			c.a.LDRW(arm64.X15, arm64.X4, jitICSlot)
			c.a.CMPW(arm64.X11, arm64.X15)
			c.a.BCond(arm64.NE, c.cold(ipc))
			c.a.B(lTMOldMTOK)
		})
		c.a.LDRB(arm64.X11, arm64.X2, jitTblFlags)
		c.branchBitSet(arm64.X11, jitTblFlagIsProtoBit, c.cold(ipc))
		c.branchBitSet(arm64.X11, jitTblFlagIndexProxyBit, c.cold(ipc))
		c.a.LDRW(arm64.X11, arm64.X2, jitTblShapeRef)
		c.a.LDRW(arm64.X12, arm64.X4, jitICShapeRef)
		lTMShapeHit := c.a.NewLabel()
		lTMPoly := c.a.NewLabel()
		c.a.CMPW(arm64.X11, arm64.X12)
		c.a.BCond(arm64.NE, lTMPoly)
		c.a.LDRW(arm64.X12, arm64.X4, jitICTargetShape)
		c.a.STRW(arm64.X12, a64Ctx, jitCtxOptVecTmp)
		c.a.B(lTMShapeHit)

		c.a.Bind(lTMPoly)
		c.a.LDRW(arm64.X12, arm64.X4, jitICPolyRef)
		c.a.CBZ(arm64.X12, c.cold(ipc))
		c.a.LDRB(arm64.X15, arm64.X4, jitICPolyCount)
		c.a.CBZ(arm64.X15, c.cold(ipc))
		c.emitResolveSmall(arm64.X12, arm64.X12, arm64.X3) // X12 = &poly[0]
		lTMPolyLoop := c.a.NewLabel()
		lTMPolyNext := c.a.NewLabel()
		c.a.Bind(lTMPolyLoop)
		c.a.LDRB(arm64.X3, arm64.X12, jitPolyKind)
		c.a.CMPImm(arm64.X3, uint32(icTailSetMeta))
		c.a.BCond(arm64.NE, lTMPolyNext)
		c.a.LDRW(arm64.X3, arm64.X12, jitPolyShapeRef)
		c.a.CMPW(arm64.X11, arm64.X3)
		c.a.BCond(arm64.NE, lTMPolyNext)
		c.a.LDRW(arm64.X12, arm64.X12, jitPolyTargetShape)
		c.a.STRW(arm64.X12, a64Ctx, jitCtxOptVecTmp)
		c.a.B(lTMShapeHit)
		c.a.Bind(lTMPolyNext)
		c.a.ADDImm(arm64.X12, arm64.X12, uint32(jitPolySize))
		c.a.SUBSImm(arm64.X15, arm64.X15, 1)
		c.a.BCond(arm64.NE, lTMPolyLoop)
		c.a.B(c.cold(ipc))
		c.a.Bind(lTMShapeHit)

		// Validate mt (X7 -> X3).
		c.emitResolveSmall(arm64.X7, arm64.X3, arm64.X11)
		c.a.LDRW(arm64.X11, arm64.X3, jitTblMetaRef)
		c.a.CBNZ(arm64.X11, c.cold(ipc))
		c.a.LDRW(arm64.X11, arm64.X3, jitTblArrLen)
		c.a.CBNZ(arm64.X11, c.cold(ipc))
		c.a.LDRB(arm64.X11, arm64.X3, jitTblFlags)
		c.branchBitSet(arm64.X11, jitTblFlagHashBit, c.cold(ipc))
		c.a.LDRB(arm64.X11, arm64.X3, jitTblSlotsLen)
		c.a.CMPImm(arm64.X11, 1)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDRW(arm64.X11, arm64.X3, jitTblStorageRef)
		c.a.CBNZ(arm64.X11, c.cold(ipc))
		c.a.LDRW(arm64.X11, arm64.X3, jitTblShapeRef)
		c.a.LDRW(arm64.X12, arm64.X4, jitICSlot)
		c.a.CMPW(arm64.X11, arm64.X12)
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDP(arm64.X11, arm64.X12, arm64.X3, jitTblInlineSlots)
		c.a.CMPImm(arm64.X12, uint32(tagTable))
		c.a.BCond(arm64.NE, c.cold(ipc))
		c.a.LDRW(arm64.X12, arm64.X4, jitICHolderRef)
		c.a.CMPW(arm64.X11, arm64.X12)
		c.a.BCond(arm64.NE, c.cold(ipc))

		// Validate proxy prototype table.
		c.emitResolveSmall(arm64.X11, arm64.X15, arm64.X12)
		c.a.LDRB(arm64.X11, arm64.X15, jitTblFlags)
		c.branchBitSet(arm64.X11, jitTblFlagProxyPoisonedBit, c.cold(ipc))
		c.a.TSTImm(arm64.X11, uint64(1)<<jitTblFlagIsProtoBit)
		c.a.BCond(arm64.EQ, c.cold(ipc))

		// Poll before mutating.
		c.a.SUBSImm(a64Poll, a64Poll, 1)
		c.a.BCond(arm64.LE, c.poll(ipc))

		// Commit 5 stores.
		c.a.LDRB(arm64.X11, arm64.X3, jitTblFlags)
		c.a.MOVZ(arm64.X12, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit), 0)
		c.a.ORR(arm64.X11, arm64.X11, arm64.X12)
		c.a.STRB(arm64.X11, arm64.X3, jitTblFlags)
		c.a.LDRB(arm64.X11, arm64.X3, jitTblTMFlags)
		c.a.MOVZ(arm64.X12, 1<<jitTMEqBit, 0)
		c.a.ORR(arm64.X11, arm64.X11, arm64.X12)
		c.a.STRB(arm64.X11, arm64.X3, jitTblTMFlags)
		c.a.STRW(arm64.X7, arm64.X2, jitTblMetaRef)
		c.a.LDRB(arm64.X11, arm64.X2, jitTblExtraFlags)
		c.a.ANDImm(arm64.X11, arm64.X11, ^uint64(1<<jitTblExtraVirtualProxyBit))
		c.a.STRB(arm64.X11, arm64.X2, jitTblExtraFlags)
		c.a.STRB(arm64.XZR, arm64.X2, jitTblTMFlags)
		c.a.LDRW(arm64.X11, a64Ctx, jitCtxOptVecTmp)
		c.a.STRW(arm64.X11, arm64.X2, jitTblShapeRef)
		// Match State.commitMetatable: BarrierBack when mutating a black table.
		lTMSkipBB := c.a.NewLabel()
		c.a.LDRB(arm64.X11, arm64.X2, jitTblMark)
		c.a.TBZ(arm64.X11, jitMarkBlackBit, lTMSkipBB)
		c.a.MOV(arm64.X12, arm64.X5)
		c.a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
		c.loadExtraHelper(arm64.X16, jitCtxHelperGetFieldDict)
		c.a.BLR(arm64.X16)
		c.a.MOV(arm64.X5, arm64.X12)
		c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X9, arm64.X8, jitThNFrame)
		c.a.Bind(lTMSkipBB)

		// Update high-water marks.
		c.a.ADDImm(arm64.X11, arm64.X10, uint32(a+3))
		c.a.LDR(arm64.X12, arm64.X8, jitThHighStack)
		lTMHSOK := c.a.NewLabel()
		c.a.CMP(arm64.X11, arm64.X12)
		c.a.BCond(arm64.LE, lTMHSOK)
		c.a.STR(arm64.X11, arm64.X8, jitThHighStack)
		c.a.Bind(lTMHSOK)
		c.a.ADDImm(arm64.X11, arm64.X9, 1)
		c.a.LDR(arm64.X12, arm64.X8, jitThHighFrames)
		lTMHFOK := c.a.NewLabel()
		c.a.CMP(arm64.X11, arm64.X12)
		c.a.BCond(arm64.LE, lTMHFOK)
		c.a.STR(arm64.X11, arm64.X8, jitThHighFrames)
		c.a.Bind(lTMHFOK)

		// Store returned table t at stack[cf.funcIdx], pop frame, restore caller.
		c.a.ADDShift(arm64.X11, a64Stack, arm64.X14, arm64.ShiftLSL, 4)
		c.a.MOVZ(arm64.X12, uint16(tagTable), 0)
		c.a.STP(arm64.X5, arm64.X12, arm64.X11, 0)
		c.a.ADDImm(arm64.X14, arm64.X14, 1)
		c.a.STR(arm64.X14, arm64.X8, jitThTop)
		c.a.MOV(arm64.X4, arm64.X13)
		c.a.LDR(arm64.X9, a64Ctx, jitCtxCI)
		c.a.STR(arm64.X9, arm64.X8, jitThNFrame)
		c.a.LDR(arm64.X10, a64Ctx, jitCtxEntryDepth)
		c.a.CMP(arm64.X9, arm64.X10)
		c.a.BCond(arm64.LE, c.doneLabel())
		c.a.B(c.retRestoreLabel())

		c.a.Bind(lLuaTail)
	} else {
		c.a.CMPImm(arm64.X6, uint32(tagClosure))
		c.a.BCond(arm64.NE, c.cold(ipc))
		if c.inSelfCall {
			c.a.Bind(c.inSelfCallLbl)
		}
	}

	c.emitResolveSmall(arm64.X5, arm64.X7, arm64.X8)
	c.a.LDRW(arm64.X8, arm64.X7, jitClProtoIdx)
	if !w.K() && w.B() >= 1 {
		if sc := c.baseCallSelf[ipc]; sc != nil {
			c.tryEmitInlineLeafCall(ipc, a, w.B(), 0, true, sc)
		}
	}
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITProtoCap)
	c.a.CMP(arm64.X8, arm64.X9)
	c.a.BCond(arm64.HS, c.cold(ipc))
	c.a.LDR(arm64.X9, a64Ctx, jitCtxJITEntries)
	c.a.LDRReg(arm64.X16, arm64.X9, arm64.X8, true)
	c.a.CMPImm(arm64.X16, 4096)
	c.a.BCond(arm64.LO, c.cold(ipc))

	c.a.LDR(arm64.X9, a64Ctx, jitCtxProtos)
	c.a.LDRReg(arm64.X10, arm64.X9, arm64.X8, true)
	c.a.LDRB(arm64.X11, arm64.X10, jitBPIsVararg)
	c.a.CBNZ(arm64.X11, c.cold(ipc))

	c.a.LDR(arm64.X13, a64Ctx, jitCtxCurCF) // X13 = cf (no MUL!)
	c.a.LDR(arm64.X14, arm64.X13, jitCFFuncIdx)
	c.a.ADDImm(arm64.X15, arm64.X14, 1) // newBase = funcIdx + 1
	c.a.LDRB(arm64.X8, arm64.X10, jitBPMaxStack)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxTh)
	c.a.ADD(arm64.X9, arm64.X15, arm64.X8)
	if w.B() == 0 {
		// Check space for all results, but copy only the function and
		// min(actual, numParams). The nil fill supplies missing formals.
		c.a.LDRB(arm64.X11, arm64.X13, jitCFExtraArgs)
		c.a.CBNZ(arm64.X11, c.cold(ipc))
		c.a.LDR(arm64.X11, a64Ctx, jitCtxBase)
		c.a.LDR(arm64.X2, arm64.X12, jitThTop)
		c.a.SUB(arm64.X2, arm64.X2, arm64.X11)
		c.a.SUBSImm(arm64.X2, arm64.X2, uint32(1+a))
		c.a.BCond(arm64.LT, c.cold(ipc))
		c.a.ADD(arm64.X11, arm64.X9, arm64.X2)
		c.a.ADDImm(arm64.X11, arm64.X11, uint32(1+a+stackSlack))
		c.a.LDRB(arm64.X3, arm64.X10, jitBPNumParams)
		c.a.CMP(arm64.X2, arm64.X3)
		c.a.CSEL(arm64.X3, arm64.X2, arm64.X3, arm64.LO)
	} else {
		c.a.MOVZ(arm64.X3, uint16(nargs), 0)
		c.a.ADDImm(arm64.X11, arm64.X9, uint32(1+a+nargs+stackSlack))
	}
	c.a.LDR(arm64.X2, arm64.X12, jitThStackLen)
	c.a.CMP(arm64.X11, arm64.X2)
	c.a.BCond(arm64.GT, c.cold(ipc))

	if !w.K() {
		c.a.SUBSImm(a64Poll, a64Poll, 1)
		c.a.BCond(arm64.LE, c.poll(ipc))
	}

	// Copy [regs+a*16 .. +(1+nargs)*16) -> [stack+funcIdx*16 ..)
	c.a.ADDImm(arm64.X4, a64Regs, uint32(a*16))
	c.a.ADDShift(arm64.X2, a64Stack, arm64.X14, arm64.ShiftLSL, 4)
	if w.B() != 0 && nargs <= 4 {
		// Unroll fixed-arg tail-call copies (dst < src always, ascending is overlap-safe).
		for i := range nargs + 1 {
			off := int32(i * 16)
			c.a.LDP(arm64.X6, arm64.X9, arm64.X4, off)
			c.a.STP(arm64.X6, arm64.X9, arm64.X2, off)
		}
		c.a.ADDImm(arm64.X2, arm64.X2, uint32((nargs+1)*16))
	} else {
		if w.B() == 0 {
			c.a.ADDImm(arm64.X11, arm64.X3, 1)
		} else {
			c.a.MOVZ(arm64.X11, uint16(nargs+1), 0)
		}
		lCopy := c.a.NewLabel()
		c.a.Bind(lCopy)
		c.a.LDP(arm64.X6, arm64.X9, arm64.X4, 0)
		c.a.STP(arm64.X6, arm64.X9, arm64.X2, 0)
		c.a.ADDImm(arm64.X4, arm64.X4, 16)
		c.a.ADDImm(arm64.X2, arm64.X2, 16)
		c.a.SUBSImm(arm64.X11, arm64.X11, 1)
		c.a.BCond(arm64.NE, lCopy)
	}

	// Fill [newBase+nargs .. newBase+maxStack) with nil
	lNilDone := c.a.NewLabel()
	c.a.CMP(arm64.X3, arm64.X8)
	c.a.BCond(arm64.GE, lNilDone)
	c.a.SUB(arm64.X11, arm64.X8, arm64.X3)
	c.a.MOVZ(arm64.X6, uint16(tagNil), 0)
	lNil := c.a.NewLabel()
	c.a.Bind(lNil)
	c.a.STP(arm64.XZR, arm64.X6, arm64.X2, 0)
	c.a.ADDImm(arm64.X2, arm64.X2, 16)
	c.a.SUBSImm(arm64.X11, arm64.X11, 1)
	c.a.BCond(arm64.NE, lNil)
	c.a.Bind(lNilDone)

	// Update top & highStack
	c.a.ADD(arm64.X9, arm64.X15, arm64.X8)
	c.a.STR(arm64.X9, arm64.X12, jitThTop)
	c.a.LDR(arm64.X2, arm64.X12, jitThHighStack)
	lHSOK := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X2)
	c.a.BCond(arm64.LE, lHSOK)
	c.a.STR(arm64.X9, arm64.X12, jitThHighStack)
	c.a.Bind(lHSOK)

	// Update cf in place
	c.a.STRW(arm64.X5, arm64.X13, jitCFClRef)
	c.a.STRW(arm64.XZR, arm64.X13, jitCFVarargTabRef)
	c.a.STR(arm64.X15, arm64.X13, jitCFBase)
	c.a.STR(arm64.XZR, arm64.X13, jitCFPC)
	c.a.STR(arm64.XZR, arm64.X13, jitCFNExtraArgs)
	c.a.MOVZ(arm64.X2, 1, 0)
	c.a.STRB(arm64.X2, arm64.X13, jitCFDirty)
	c.a.STRB(arm64.X2, arm64.X13, jitCFIsTailCall)
	c.a.STRB(arm64.XZR, arm64.X13, jitCFExtraArgs)
	c.a.MOVImm64(arm64.X2, ^uint64(0))
	c.a.STR(arm64.X2, arm64.X13, jitCFOldPC)

	// Update ctx & pinned regs and tail-jump
	c.a.STR(arm64.X15, a64Ctx, jitCtxBase)
	c.a.STRW(arm64.X5, a64Ctx, jitCtxCurClRef)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X15, arm64.ShiftLSL, 4)
	c.a.LDRW(arm64.X2, arm64.X7, jitClUpvalsRef)
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.CBZ(arm64.X2, lNoUv)
	c.emitResolveSmall(arm64.X2, a64ClUpvals, arm64.X8)
	c.a.B(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVZ(a64ClUpvals, 0, 0)
	c.a.Bind(lCheckBP)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxCurBP)
	lSameBP := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X10)
	c.a.BCond(arm64.EQ, lSameBP)
	c.a.STR(arm64.X10, a64Ctx, jitCtxCurBP)
	c.a.LDR(a64Consts, arm64.X10, jitBPConsts)
	c.a.LDR(a64IC, arm64.X10, jitBPIC)
	c.a.LDRW(arm64.X3, arm64.X7, jitClProtoIdx)
	c.a.LDR(arm64.X2, a64Ctx, jitCtxJITPCTables)
	c.a.LDRReg(arm64.X3, arm64.X2, arm64.X3, true)
	c.a.STR(arm64.X3, a64Ctx, jitCtxCurPCTable)
	c.a.Bind(lSameBP)
	c.a.BR(arm64.X16)
}

// The top frame has index nframe-1. Keep its address in X4 for
// the adjacent caller and its index in X9 as the new frame count.
func (c *a64Baseline) emitPopLuaFrame() {
	c.a.LDR(arm64.X9, a64Ctx, jitCtxCI)
	c.a.LDR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.LDR(arm64.X6, arm64.X4, jitCFNResults)
	c.a.LDR(arm64.X7, arm64.X4, jitCFFuncIdx)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.STR(arm64.X9, arm64.X8, jitThNFrame)
}

func (c *a64Baseline) emitReturn0() {
	if c.hasSelfCall {
		lFastRet := c.a.NewLabel()
		c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X9, lFastRet)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lFastRet)
			c.a.SUBImm(arm64.X9, arm64.X9, 1)
			c.a.STR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
			c.a.LDR(arm64.X10, a64Ctx, jitCtxFastRecPtr)
			c.a.ADDShift(arm64.X10, arm64.X10, arm64.X9, arm64.ShiftLSL, 4)
			c.a.LDR(arm64.X30, arm64.X10, 8)
			c.a.MOVZ(arm64.X14, 0, 0)
			c.a.MOVZ(arm64.X15, uint16(tagNil), 0)
			c.a.RET()
		})
	}
	c.emitPopLuaFrame()
	lNoFill := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, 0)
	c.a.BCond(arm64.LE, lNoFill)
	c.a.ADDShift(arm64.X10, a64Stack, arm64.X7, arm64.ShiftLSL, 4)
	c.a.MOV(arm64.X11, arm64.X6)
	c.a.MOVZ(arm64.X12, uint16(tagNil), 0)
	lLoop := c.a.NewLabel()
	c.a.Bind(lLoop)
	c.a.STP(arm64.XZR, arm64.X12, arm64.X10, 0)
	c.a.ADDImm(arm64.X10, arm64.X10, 16)
	c.a.SUBSImm(arm64.X11, arm64.X11, 1)
	c.a.BCond(arm64.NE, lLoop)
	c.a.ADD(arm64.X7, arm64.X7, arm64.X6)
	c.a.Bind(lNoFill)
	c.a.STR(arm64.X7, arm64.X8, jitThTop)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxEntryDepth)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LE, c.doneLabel())
	c.a.LDR(arm64.X16, a64Ctx, jitCtxHelperRetRestore)
	c.a.BR(arm64.X16)
}

func (c *a64Baseline) guardSelfClosure(selfUpIdx int, lFallback arm64.Label) {
	// The upvalue[selfUpIdx] must be (tagClosure, curClRef).
	c.a.CBZ(a64ClUpvals, lFallback)
	c.a.LDRW(arm64.X2, a64ClUpvals, int32(selfUpIdx*4))
	c.emitResolveSmall(arm64.X2, arm64.X2, arm64.X3)
	c.a.LDRW(arm64.X3, arm64.X2, jitUvOwnerRef)
	lUvOpen := c.a.NewLabel()
	lUvCheck := c.a.NewLabel()
	c.a.CBNZ(arm64.X3, lUvOpen)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X2, jitUvClosed)
	c.a.B(lUvCheck)
	c.a.Bind(lUvOpen)
	c.a.LDRW(arm64.X0, a64Ctx, jitCtxThSelf)
	c.a.CMPW(arm64.X3, arm64.X0)
	c.a.BCond(arm64.NE, lFallback)
	c.a.LDRSW(arm64.X3, arm64.X2, jitUvStackIdx)
	c.a.LDR(arm64.X0, a64Ctx, jitCtxBase)
	c.a.CMP(arm64.X3, arm64.X0)
	c.a.BCond(arm64.GE, lFallback)
	c.a.ADDShift(arm64.X3, a64Stack, arm64.X3, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X0, arm64.X1, arm64.X3, 0)
	c.a.Bind(lUvCheck)
	c.a.CMPImm(arm64.X1, uint32(tagClosure))
	c.a.BCond(arm64.NE, lFallback)
	c.a.LDRW(arm64.X1, a64Ctx, jitCtxCurClRef)
	c.a.CMPW(arm64.X0, arm64.X1)
	c.a.BCond(arm64.NE, lFallback)

}

func (c *a64Baseline) emitTailAffine(p *tailAffine) {
	done := c.a.NewLabel()
	c.loadReg(0, arm64.X0, arm64.X1)
	c.a.CMPImm(arm64.X0, 4)
	c.a.BCond(arm64.LT, done)
	c.a.CBNZ(arm64.X1, done)
	c.a.LDR(arm64.X2, a64Regs, 24)
	c.a.CBNZ(arm64.X2, done)
	c.a.LDR(arm64.X0, a64Ctx, jitCtxCurCF)
	c.a.LDRB(arm64.X1, arm64.X0, jitCFIsTailCall)
	c.a.CBZ(arm64.X1, done)
	c.a.LDR(arm64.X1, a64Ctx, jitCtxBase)
	c.a.ADDImm(arm64.X1, arm64.X1, uint32(p.stackNeed))
	c.a.LDR(arm64.X2, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X2, arm64.X2, jitThStackLen)
	c.a.CMP(arm64.X1, arm64.X2)
	c.a.BCond(arm64.GT, done)
	c.guardSelfClosure(0, done)
	c.a.LDR(arm64.X0, a64Regs, 0)
	c.a.LDR(arm64.X1, a64Regs, 16)
	for _, k := range tailBatches() {
		x := p.batch(k)
		loop, next := c.a.NewLabel(), c.a.NewLabel()
		c.a.Bind(loop)
		c.a.CMPImm(arm64.X0, uint32(k))
		c.a.BCond(arm64.LT, next)
		c.a.CMPImm(a64Poll, uint32(k))
		c.a.BCond(arm64.LE, next)
		if x.a != 1 {
			c.a.MOVImm64(arm64.X2, x.a)
			c.a.MUL(arm64.X1, arm64.X1, arm64.X2)
		}
		if x.b != 0 {
			c.a.MOVImm64(arm64.X2, x.b)
			c.a.MADD(arm64.X1, arm64.X0, arm64.X2, arm64.X1)
		}
		if x.c != 0 {
			c.a.MOVImm64(arm64.X2, x.c)
			c.a.ADD(arm64.X1, arm64.X1, arm64.X2)
		}
		if x.mask != ^uint64(0) {
			c.a.MOVImm64(arm64.X2, x.mask)
			c.a.AND(arm64.X1, arm64.X1, arm64.X2)
		}
		c.a.SUBImm(arm64.X0, arm64.X0, uint32(k))
		c.a.SUBImm(a64Poll, a64Poll, uint32(k))
		c.a.B(loop)
		c.a.Bind(next)
	}
	c.a.STR(arm64.X0, a64Regs, 0)
	c.a.STR(arm64.X1, a64Regs, 16)
	c.a.Bind(done)
}

// emitPureBinRecEntry emits a fast explicit-stack native loop for verified
// 1-parameter pure-integer binary self-recursive functions (plan != nil).
// On guard miss (non-int arg or rebound self upvalue) it falls through cleanly
// to baseline pc=0. Uses th.stack for explicit frames (never Go hardware BL).
func (c *a64Baseline) emitPureBinRecEntry(plan *pureBinRecPlan) {
	stride := int32(c.bp.maxStack)
	strideBytes := uint32(stride * 16)
	call1Off := int32(plan.call1Reg * 16)
	lFallback := c.a.NewLabel()

	// Guard 1: R[0] must be tagInt (0).
	c.a.LDR(arm64.X1, a64Regs, 8)
	c.a.CBNZ(arm64.X1, lFallback)

	c.guardSelfClosure(plan.selfUpIdx, lFallback)

	// Setup explicit software stack machine inside th.stack.
	// X0 = n / ret, X1 = depth, X2 = sp, X3 = spLimit, X4 = maxFrames, X5 = baseImm.
	lHead := c.a.NewLabel()
	lPush0 := c.a.NewLabel()
	lPop := c.a.NewLabel()
	lDone0 := c.a.NewLabel()
	lMatPoll := c.a.NewLabel()
	lMatCold := c.a.NewLabel()
	lMat := c.a.NewLabel()

	c.a.LDR(arm64.X6, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X4, arm64.X6, jitThFramesCap)
	c.a.LDR(arm64.X7, arm64.X6, jitThNFrame)
	c.a.SUB(arm64.X4, arm64.X4, arm64.X7)
	c.a.LDR(arm64.X3, arm64.X6, jitThStackLen)
	c.a.SUBImm(arm64.X3, arm64.X3, uint32(stride+stackSlack))
	c.a.ADDShift(arm64.X3, a64Stack, arm64.X3, arm64.ShiftLSL, 4)
	c.a.MOVImm64(arm64.X5, uint64(plan.baseImm))
	c.a.MOV(arm64.X2, a64Regs)
	c.a.MOVZ(arm64.X1, 0, 0)
	c.a.LDR(arm64.X0, a64Regs, 0)

	emitNotBase := func(val arm64.Reg, target arm64.Label) {
		c.a.CMP(val, arm64.X5)
		switch plan.baseCmp {
		case selfRecLT:
			c.a.BCond(arm64.GE, target)
		case selfRecLE:
			c.a.BCond(arm64.GT, target)
		case selfRecGT:
			c.a.BCond(arm64.LE, target)
		case selfRecGE:
			c.a.BCond(arm64.LT, target)
		}
	}
	emitAddDelta := func(dst, src arm64.Reg, d int64) {
		if d >= 0 {
			c.a.ADDImm(dst, src, uint32(d))
		} else {
			c.a.SUBImm(dst, src, uint32(-d))
		}
	}
	emitCombine := func(dst, lhs, rhs arm64.Reg) {
		switch plan.combine {
		case selfRecAdd:
			c.a.ADD(dst, lhs, rhs)
		case selfRecSub:
			c.a.SUB(dst, lhs, rhs)
		case selfRecMul:
			c.a.MUL(dst, lhs, rhs)
		}
	}

	c.a.Bind(lHead)
	lNotBase := c.a.NewLabel()
	emitNotBase(arm64.X0, lNotBase)
	if plan.baseIsConst {
		c.a.MOVImm64(arm64.X0, uint64(plan.baseConstVal))
	}
	c.a.B(lPop)

	c.a.Bind(lNotBase)
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, lMatPoll)
	c.a.CMP(arm64.X1, arm64.X4)
	c.a.BCond(arm64.GE, lMatCold)
	c.a.CMP(arm64.X2, arm64.X3)
	c.a.BCond(arm64.GE, lMatCold)

	// Leaf-pair short-circuit.
	emitAddDelta(arm64.X6, arm64.X0, plan.d1)
	emitNotBase(arm64.X6, lPush0)
	emitAddDelta(arm64.X7, arm64.X0, plan.d2)
	emitNotBase(arm64.X7, lPush0)
	if plan.baseIsConst {
		c.a.MOVImm64(arm64.X0, uint64(plan.combineVal(plan.baseConstVal, plan.baseConstVal)))
	} else {
		emitCombine(arm64.X0, arm64.X6, arm64.X7)
		if plan.addConst != 0 {
			emitAddDelta(arm64.X0, arm64.X0, plan.addConst)
		}
	}
	c.a.B(lPop)

	c.a.Bind(lPush0)
	c.a.STP(arm64.X0, arm64.XZR, arm64.X2, 0) // savedN = n, site = 0
	c.a.ADDImm(arm64.X2, arm64.X2, strideBytes)
	c.a.ADDImm(arm64.X1, arm64.X1, 1)
	emitAddDelta(arm64.X0, arm64.X0, plan.d1)
	c.a.B(lHead)

	c.a.Bind(lPop)
	c.a.CBZ(arm64.X1, lDone0)
	c.a.SUBImm(arm64.X2, arm64.X2, strideBytes)
	c.a.SUBImm(arm64.X1, arm64.X1, 1)
	c.a.LDR(arm64.X6, arm64.X2, 8)
	lPopSite1 := c.a.NewLabel()
	c.a.CBNZ(arm64.X6, lPopSite1)
	c.a.STR(arm64.X0, arm64.X2, call1Off)
	c.a.MOVZ(arm64.X6, 1, 0)
	c.a.STR(arm64.X6, arm64.X2, 8)
	c.a.LDR(arm64.X0, arm64.X2, 0)
	emitAddDelta(arm64.X0, arm64.X0, plan.d2)
	c.a.ADDImm(arm64.X2, arm64.X2, strideBytes)
	c.a.ADDImm(arm64.X1, arm64.X1, 1)
	c.a.B(lHead)

	c.a.Bind(lPopSite1)
	c.a.LDR(arm64.X6, arm64.X2, call1Off)
	emitCombine(arm64.X0, arm64.X6, arm64.X0)
	if plan.addConst != 0 {
		emitAddDelta(arm64.X0, arm64.X0, plan.addConst)
	}
	c.a.B(lPop)

	c.a.Bind(lFallback)

	c.deferred = append(c.deferred, func() {
		c.a.Bind(lDone0)
		c.storeReg(0, arm64.X0, arm64.XZR)
		c.emitReturn1(0)

		c.a.Bind(lMatPoll)
		c.a.MOVZ(arm64.X3, 0, 0) // isCold = 0
		c.a.B(lMat)
		c.a.Bind(lMatCold)
		c.a.MOVZ(arm64.X3, 1, 0) // isCold = 1

		c.a.Bind(lMat)
		c.a.STP(arm64.X0, arm64.XZR, arm64.X2, 0)
		lMatHaveDepth := c.a.NewLabel()
		c.a.CBNZ(arm64.X1, lMatHaveDepth)
		c.a.CBZ(arm64.X3, c.poll(0))
		c.a.LDRW(arm64.X6, a64Ctx, jitCtxCurClRef)
		c.a.MOVZ(arm64.X7, uint16(tagClosure), 0)
		c.storePair(arm64.X6, arm64.X7, arm64.X2, call1Off)
		emitAddDelta(arm64.X0, arm64.X0, plan.d1)
		c.storePair(arm64.X0, arm64.XZR, arm64.X2, call1Off+16)
		c.a.B(c.cold(plan.call1PC))

		c.a.Bind(lMatHaveDepth)
		c.a.STR(arm64.X3, a64Ctx, jitCtxOptSpill)
		c.a.LDR(arm64.X6, a64Ctx, jitCtxBase)   // curBase
		c.a.LDR(arm64.X8, a64Ctx, jitCtxCurCF)  // curCF
		c.a.MOV(arm64.X9, a64Regs)              // frameSP
		c.a.LDRW(arm64.X10, a64Ctx, jitCtxCurClRef)

		// Frame i = 0 (preserve origCF's funcIdx/nresults/oldPC/kind; update pc only).
		c.a.LDR(arm64.X11, arm64.X9, 8)
		c.a.STR(arm64.XZR, arm64.X9, 8)
		lF0Site1 := c.a.NewLabel()
		lF0Done := c.a.NewLabel()
		c.a.CBNZ(arm64.X11, lF0Site1)
		c.a.MOVImm64(arm64.X11, uint64(plan.call1PC+1))
		c.a.STR(arm64.X11, arm64.X8, jitCFPC)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call1Reg))
		c.a.B(lF0Done)
		c.a.Bind(lF0Site1)
		c.a.MOVImm64(arm64.X11, uint64(plan.call2PC+1))
		c.a.STR(arm64.X11, arm64.X8, jitCFPC)
		c.a.STR(arm64.XZR, arm64.X9, call1Off+8)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call2Reg))
		c.a.Bind(lF0Done)

		c.a.ADDImm(arm64.X6, arm64.X6, uint32(stride))
		c.a.ADDImm(arm64.X8, arm64.X8, uint32(jitCFSize))
		c.a.ADDImm(arm64.X9, arm64.X9, strideBytes)
		c.a.MOVZ(arm64.X12, 1, 0) // i = 1

		c.a.MOVImm64(arm64.X13, ^uint64(0))
		c.a.MOVZ(arm64.X14, 1, 0)
		c.a.MOVImm64(arm64.X15, uint64(plan.call1PC+1))
		c.a.MOVImm64(arm64.X4, uint64(plan.call2PC+1))

		lMatLoop := c.a.NewLabel()
		lMatTop := c.a.NewLabel()
		c.a.Bind(lMatLoop)
		c.a.CMP(arm64.X12, arm64.X1)
		c.a.BCond(arm64.GE, lMatTop)

		lCF0Clean := c.a.NewLabel()
		c.a.LDRB(arm64.X11, arm64.X8, jitCFDirty)
		c.a.CBZ(arm64.X11, lCF0Clean)
		for off := int32(0); off+16 <= jitCFSize; off += 16 {
			c.a.STP(arm64.XZR, arm64.XZR, arm64.X8, off)
		}
		if jitCFSize%16 != 0 {
			c.a.STR(arm64.XZR, arm64.X8, jitCFSize-8)
		}
		c.a.Bind(lCF0Clean)
		c.a.STRW(arm64.X10, arm64.X8, jitCFClRef)
		c.a.STR(arm64.X6, arm64.X8, jitCFBase)
		c.a.STR(arm64.X7, arm64.X8, jitCFFuncIdx)
		c.a.STR(arm64.X14, arm64.X8, jitCFNResults)
		c.a.STR(arm64.X13, arm64.X8, jitCFOldPC)

		c.a.LDR(arm64.X11, arm64.X9, 8)
		c.a.STR(arm64.XZR, arm64.X9, 8)
		lFiSite1 := c.a.NewLabel()
		lFiDone := c.a.NewLabel()
		c.a.CBNZ(arm64.X11, lFiSite1)
		c.a.STR(arm64.X15, arm64.X8, jitCFPC)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call1Reg))
		c.a.B(lFiDone)
		c.a.Bind(lFiSite1)
		c.a.STR(arm64.X4, arm64.X8, jitCFPC)
		c.a.STR(arm64.XZR, arm64.X9, call1Off+8)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call2Reg))
		c.a.Bind(lFiDone)

		c.a.ADDImm(arm64.X6, arm64.X6, uint32(stride))
		c.a.ADDImm(arm64.X8, arm64.X8, uint32(jitCFSize))
		c.a.ADDImm(arm64.X9, arm64.X9, strideBytes)
		c.a.ADDImm(arm64.X12, arm64.X12, 1)
		c.a.B(lMatLoop)

		// Top frame i == depth (already has [X9+0] = n, [X9+8] = 0).
		c.a.Bind(lMatTop)
		lCFTopClean := c.a.NewLabel()
		c.a.LDRB(arm64.X11, arm64.X8, jitCFDirty)
		c.a.CBZ(arm64.X11, lCFTopClean)
		for off := int32(0); off+16 <= jitCFSize; off += 16 {
			c.a.STP(arm64.XZR, arm64.XZR, arm64.X8, off)
		}
		if jitCFSize%16 != 0 {
			c.a.STR(arm64.XZR, arm64.X8, jitCFSize-8)
		}
		c.a.Bind(lCFTopClean)
		c.a.STRW(arm64.X10, arm64.X8, jitCFClRef)
		c.a.STR(arm64.X6, arm64.X8, jitCFBase)
		c.a.STR(arm64.X7, arm64.X8, jitCFFuncIdx)
		c.a.STR(arm64.XZR, arm64.X8, jitCFPC)
		c.a.STR(arm64.X14, arm64.X8, jitCFNResults)
		c.a.STR(arm64.X13, arm64.X8, jitCFOldPC)

		// Update Thread watermarks & jitExecCtx.
		c.a.LDR(arm64.X0, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X11, a64Ctx, jitCtxCI)
		c.a.ADD(arm64.X11, arm64.X11, arm64.X1) // newCI = origCI + depth
		c.a.ADDImm(arm64.X12, arm64.X11, 1)
		c.a.STR(arm64.X12, arm64.X0, jitThNFrame)
		c.a.LDR(arm64.X13, arm64.X0, jitThHighFrames)
		lMatHFOK := c.a.NewLabel()
		c.a.CMP(arm64.X12, arm64.X13)
		c.a.BCond(arm64.LE, lMatHFOK)
		c.a.STR(arm64.X12, arm64.X0, jitThHighFrames)
		c.a.Bind(lMatHFOK)
		c.a.ADDImm(arm64.X12, arm64.X6, uint32(stride))
		c.a.STR(arm64.X12, arm64.X0, jitThTop)
		c.a.LDR(arm64.X13, arm64.X0, jitThHighStack)
		lMatHSOK := c.a.NewLabel()
		c.a.CMP(arm64.X12, arm64.X13)
		c.a.BCond(arm64.LE, lMatHSOK)
		c.a.STR(arm64.X12, arm64.X0, jitThHighStack)
		c.a.Bind(lMatHSOK)
		c.a.STR(arm64.X8, a64Ctx, jitCtxCurCF)
		c.a.STR(arm64.X11, a64Ctx, jitCtxCI)
		c.a.STR(arm64.X6, a64Ctx, jitCtxBase)
		c.a.MOV(a64Regs, arm64.X9)
		c.a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill)
		c.a.CBZ(arm64.X3, c.poll(0))
		c.a.MOVZ(arm64.X7, uint16(tagClosure), 0)
		c.storePair(arm64.X10, arm64.X7, arm64.X9, call1Off)
		c.a.LDR(arm64.X0, arm64.X9, 0)
		emitAddDelta(arm64.X0, arm64.X0, plan.d1)
		c.storePair(arm64.X0, arm64.XZR, arm64.X9, call1Off+16)
		c.a.MOVImm64(arm64.X11, uint64(plan.call1PC))
		c.a.STR(arm64.X11, arm64.X8, jitCFPC)
		c.a.B(c.cold(plan.call1PC))
	})
}

// emitPureBinRec2Entry emits a fast explicit-stack native loop for verified
// 2-parameter pure-integer binary self-recursive functions (plan != nil).
// On guard miss (non-int args or rebound self upvalue) it falls through cleanly
// to baseline pc=0. Uses th.stack for explicit frames (never Go hardware BL).
func (c *a64Baseline) emitPureBinRec2Entry(plan *pureBinRec2Plan) {
	stride := int32(c.bp.maxStack)
	strideBytes := uint32(stride * 16)
	call1Off := int32(plan.call1Reg * 16)
	lFallback := c.a.NewLabel()

	// Guard 1: R[0] and R[1] must both be tagInt (0).
	c.a.LDR(arm64.X1, a64Regs, 8)
	c.a.LDR(arm64.X2, a64Regs, 24)
	c.a.ORR(arm64.X1, arm64.X1, arm64.X2)
	c.a.CBNZ(arm64.X1, lFallback)

	c.guardSelfClosure(plan.selfUpIdx, lFallback)

	// Explicit software stack machine inside th.stack:
	// X0 = a / ret, X1 = b, X2 = depth, X3 = sp, X4 = spLimit, X5 = maxFrames.
	lHead := c.a.NewLabel()
	lPush0 := c.a.NewLabel()
	lPop := c.a.NewLabel()
	lDone0 := c.a.NewLabel()
	lMatPoll := c.a.NewLabel()
	lMatCold := c.a.NewLabel()
	lMat := c.a.NewLabel()

	c.a.LDR(arm64.X6, a64Ctx, jitCtxTh)
	c.a.LDR(arm64.X5, arm64.X6, jitThFramesCap)
	c.a.LDR(arm64.X7, arm64.X6, jitThNFrame)
	c.a.SUB(arm64.X5, arm64.X5, arm64.X7)
	c.a.LDR(arm64.X4, arm64.X6, jitThStackLen)
	c.a.SUBImm(arm64.X4, arm64.X4, uint32(stride+stackSlack))
	c.a.ADDShift(arm64.X4, a64Stack, arm64.X4, arm64.ShiftLSL, 4)
	c.a.MOV(arm64.X3, a64Regs)
	c.a.MOVZ(arm64.X2, 0, 0)
	c.a.LDR(arm64.X0, a64Regs, 0)
	c.a.LDR(arm64.X1, a64Regs, 16)

	emitCmpClause := func(aReg, bReg arm64.Reg, cl selfRec2Clause) {
		lhs := aReg
		if cl.lhsReg == 1 {
			lhs = bReg
		}
		if cl.isReg {
			rhs := aReg
			if cl.rhsReg == 1 {
				rhs = bReg
			}
			c.a.CMP(lhs, rhs)
		} else if cl.imm >= 0 && cl.imm <= 4095 {
			c.a.CMPImm(lhs, uint32(cl.imm))
		} else {
			c.a.MOVImm64(arm64.X15, uint64(cl.imm))
			c.a.CMP(lhs, arm64.X15)
		}
	}
	emitClauseTrue := func(cl selfRec2Clause, target arm64.Label) {
		switch cl.cmp {
		case selfRec2EQ:
			c.a.BCond(arm64.EQ, target)
		case selfRec2LT:
			c.a.BCond(arm64.LT, target)
		case selfRec2LE:
			c.a.BCond(arm64.LE, target)
		case selfRec2GT:
			c.a.BCond(arm64.GT, target)
		case selfRec2GE:
			c.a.BCond(arm64.GE, target)
		}
	}
	emitClauseFalse := func(cl selfRec2Clause, target arm64.Label) {
		switch cl.cmp {
		case selfRec2EQ:
			c.a.BCond(arm64.NE, target)
		case selfRec2LT:
			c.a.BCond(arm64.GE, target)
		case selfRec2LE:
			c.a.BCond(arm64.GT, target)
		case selfRec2GT:
			c.a.BCond(arm64.LE, target)
		case selfRec2GE:
			c.a.BCond(arm64.LT, target)
		}
	}
	emitNotBase := func(aReg, bReg arm64.Reg, notBaseTarget arm64.Label) {
		if plan.numClauses == 1 {
			emitCmpClause(aReg, bReg, plan.clauses[0])
			emitClauseFalse(plan.clauses[0], notBaseTarget)
			return
		}
		lIsBase := c.a.NewLabel()
		for i := 0; i < plan.numClauses-1; i++ {
			emitCmpClause(aReg, bReg, plan.clauses[i])
			emitClauseTrue(plan.clauses[i], lIsBase)
		}
		last := plan.clauses[plan.numClauses-1]
		emitCmpClause(aReg, bReg, last)
		emitClauseFalse(last, notBaseTarget)
		c.a.Bind(lIsBase)
	}
	emitAddDelta := func(dst, src arm64.Reg, d int64) {
		if d == 0 {
			if dst != src {
				c.a.MOV(dst, src)
			}
		} else if d > 0 {
			c.a.ADDImm(dst, src, uint32(d))
		} else {
			c.a.SUBImm(dst, src, uint32(-d))
		}
	}
	emitCombine := func(dst, lhs, rhs arm64.Reg) {
		switch plan.combine {
		case selfRecAdd:
			c.a.ADD(dst, lhs, rhs)
		case selfRecSub:
			c.a.SUB(dst, lhs, rhs)
		case selfRecMul:
			c.a.MUL(dst, lhs, rhs)
		}
	}

	c.a.Bind(lHead)
	lNotBase := c.a.NewLabel()
	emitNotBase(arm64.X0, arm64.X1, lNotBase)
	switch plan.baseRet {
	case selfRec2BaseConst:
		c.a.MOVImm64(arm64.X0, uint64(plan.baseConstVal))
	case selfRec2BaseArg1:
		c.a.MOV(arm64.X0, arm64.X1)
	}
	c.a.B(lPop)

	c.a.Bind(lNotBase)
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, lMatPoll)
	c.a.CMP(arm64.X2, arm64.X5)
	c.a.BCond(arm64.GE, lMatCold)
	c.a.CMP(arm64.X3, arm64.X4)
	c.a.BCond(arm64.GE, lMatCold)

	// Leaf-pair short-circuit.
	emitAddDelta(arm64.X6, arm64.X0, plan.da1)
	emitAddDelta(arm64.X7, arm64.X1, plan.db1)
	emitNotBase(arm64.X6, arm64.X7, lPush0)
	if plan.baseRet == selfRec2BaseArg0 {
		c.a.MOV(arm64.X8, arm64.X6)
	} else if plan.baseRet == selfRec2BaseArg1 {
		c.a.MOV(arm64.X8, arm64.X7)
	}
	emitAddDelta(arm64.X6, arm64.X0, plan.da2)
	emitAddDelta(arm64.X7, arm64.X1, plan.db2)
	emitNotBase(arm64.X6, arm64.X7, lPush0)
	if plan.baseRet == selfRec2BaseConst {
		c.a.MOVImm64(arm64.X0, uint64(plan.combineVal(plan.baseConstVal, plan.baseConstVal)))
	} else {
		rhs := arm64.X6
		if plan.baseRet == selfRec2BaseArg1 {
			rhs = arm64.X7
		}
		emitCombine(arm64.X0, arm64.X8, rhs)
		if plan.addConst != 0 {
			emitAddDelta(arm64.X0, arm64.X0, plan.addConst)
		}
	}
	c.a.B(lPop)

	c.a.Bind(lPush0)
	c.a.STP(arm64.X0, arm64.XZR, arm64.X3, 0) // savedA = a, site = 0
	c.a.STR(arm64.X1, arm64.X3, 16)            // savedB = b
	c.a.ADDImm(arm64.X3, arm64.X3, strideBytes)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	emitAddDelta(arm64.X0, arm64.X0, plan.da1)
	emitAddDelta(arm64.X1, arm64.X1, plan.db1)
	c.a.B(lHead)

	c.a.Bind(lPop)
	c.a.CBZ(arm64.X2, lDone0)
	c.a.SUBImm(arm64.X3, arm64.X3, strideBytes)
	c.a.SUBImm(arm64.X2, arm64.X2, 1)
	c.a.LDR(arm64.X6, arm64.X3, 8)
	lPopSite1 := c.a.NewLabel()
	c.a.CBNZ(arm64.X6, lPopSite1)
	c.a.STR(arm64.X0, arm64.X3, call1Off)
	c.a.MOVZ(arm64.X6, 1, 0)
	c.a.STR(arm64.X6, arm64.X3, 8)
	c.a.LDR(arm64.X0, arm64.X3, 0)
	c.a.LDR(arm64.X1, arm64.X3, 16)
	emitAddDelta(arm64.X0, arm64.X0, plan.da2)
	emitAddDelta(arm64.X1, arm64.X1, plan.db2)
	c.a.ADDImm(arm64.X3, arm64.X3, strideBytes)
	c.a.ADDImm(arm64.X2, arm64.X2, 1)
	c.a.B(lHead)

	c.a.Bind(lPopSite1)
	c.a.LDR(arm64.X6, arm64.X3, call1Off)
	emitCombine(arm64.X0, arm64.X6, arm64.X0)
	if plan.addConst != 0 {
		emitAddDelta(arm64.X0, arm64.X0, plan.addConst)
	}
	c.a.B(lPop)

	c.a.Bind(lFallback)

	c.deferred = append(c.deferred, func() {
		c.a.Bind(lDone0)
		c.storeReg(0, arm64.X0, arm64.XZR)
		c.emitReturn1(0)

		c.a.Bind(lMatPoll)
		c.a.MOVZ(arm64.X13, 0, 0) // isCold = 0
		c.a.B(lMat)
		c.a.Bind(lMatCold)
		c.a.MOVZ(arm64.X13, 1, 0) // isCold = 1

		c.a.Bind(lMat)
		c.a.STP(arm64.X0, arm64.XZR, arm64.X3, 0)
		c.a.STP(arm64.X1, arm64.XZR, arm64.X3, 16)
		lMatHaveDepth := c.a.NewLabel()
		c.a.CBNZ(arm64.X2, lMatHaveDepth)
		c.a.CBZ(arm64.X13, c.poll(0))
		c.a.LDRW(arm64.X6, a64Ctx, jitCtxCurClRef)
		c.a.MOVZ(arm64.X7, uint16(tagClosure), 0)
		c.storePair(arm64.X6, arm64.X7, arm64.X3, call1Off)
		emitAddDelta(arm64.X0, arm64.X0, plan.da1)
		emitAddDelta(arm64.X1, arm64.X1, plan.db1)
		c.storePair(arm64.X0, arm64.XZR, arm64.X3, call1Off+16)
		c.storePair(arm64.X1, arm64.XZR, arm64.X3, call1Off+32)
		c.a.B(c.cold(plan.call1PC))

		c.a.Bind(lMatHaveDepth)
		c.a.STR(arm64.X13, a64Ctx, jitCtxOptSpill)
		c.a.LDR(arm64.X6, a64Ctx, jitCtxBase)   // curBase
		c.a.LDR(arm64.X8, a64Ctx, jitCtxCurCF)  // curCF
		c.a.MOV(arm64.X9, a64Regs)              // frameSP
		c.a.LDRW(arm64.X10, a64Ctx, jitCtxCurClRef)

		// Frame i = 0 (preserve origCF's funcIdx/nresults/oldPC/kind; update pc only).
		c.a.LDR(arm64.X11, arm64.X9, 8)
		c.a.STR(arm64.XZR, arm64.X9, 8)
		c.a.STR(arm64.XZR, arm64.X9, 24)
		lF0Site1 := c.a.NewLabel()
		lF0Done := c.a.NewLabel()
		c.a.CBNZ(arm64.X11, lF0Site1)
		c.a.MOVImm64(arm64.X11, uint64(plan.call1PC+1))
		c.a.STR(arm64.X11, arm64.X8, jitCFPC)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call1Reg))
		c.a.B(lF0Done)
		c.a.Bind(lF0Site1)
		c.a.MOVImm64(arm64.X11, uint64(plan.call2PC+1))
		c.a.STR(arm64.X11, arm64.X8, jitCFPC)
		c.a.STR(arm64.XZR, arm64.X9, call1Off+8)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call2Reg))
		c.a.Bind(lF0Done)

		c.a.ADDImm(arm64.X6, arm64.X6, uint32(stride))
		c.a.ADDImm(arm64.X8, arm64.X8, uint32(jitCFSize))
		c.a.ADDImm(arm64.X9, arm64.X9, strideBytes)
		c.a.MOVZ(arm64.X12, 1, 0) // i = 1

		c.a.MOVImm64(arm64.X13, ^uint64(0))
		c.a.MOVZ(arm64.X14, 1, 0)
		c.a.MOVImm64(arm64.X15, uint64(plan.call1PC+1))
		c.a.MOVImm64(arm64.X4, uint64(plan.call2PC+1))

		lMatLoop := c.a.NewLabel()
		lMatTop := c.a.NewLabel()
		c.a.Bind(lMatLoop)
		c.a.CMP(arm64.X12, arm64.X2)
		c.a.BCond(arm64.GE, lMatTop)

		lCF0Clean := c.a.NewLabel()
		c.a.LDRB(arm64.X11, arm64.X8, jitCFDirty)
		c.a.CBZ(arm64.X11, lCF0Clean)
		for off := int32(0); off+16 <= jitCFSize; off += 16 {
			c.a.STP(arm64.XZR, arm64.XZR, arm64.X8, off)
		}
		if jitCFSize%16 != 0 {
			c.a.STR(arm64.XZR, arm64.X8, jitCFSize-8)
		}
		c.a.Bind(lCF0Clean)
		c.a.STRW(arm64.X10, arm64.X8, jitCFClRef)
		c.a.STR(arm64.X6, arm64.X8, jitCFBase)
		c.a.STR(arm64.X7, arm64.X8, jitCFFuncIdx)
		c.a.STR(arm64.X14, arm64.X8, jitCFNResults)
		c.a.STR(arm64.X13, arm64.X8, jitCFOldPC)

		c.a.LDR(arm64.X11, arm64.X9, 8)
		c.a.STR(arm64.XZR, arm64.X9, 8)
		c.a.STR(arm64.XZR, arm64.X9, 24)
		lFiSite1 := c.a.NewLabel()
		lFiDone := c.a.NewLabel()
		c.a.CBNZ(arm64.X11, lFiSite1)
		c.a.STR(arm64.X15, arm64.X8, jitCFPC)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call1Reg))
		c.a.B(lFiDone)
		c.a.Bind(lFiSite1)
		c.a.STR(arm64.X4, arm64.X8, jitCFPC)
		c.a.STR(arm64.XZR, arm64.X9, call1Off+8)
		c.a.ADDImm(arm64.X7, arm64.X6, uint32(plan.call2Reg))
		c.a.Bind(lFiDone)

		c.a.ADDImm(arm64.X6, arm64.X6, uint32(stride))
		c.a.ADDImm(arm64.X8, arm64.X8, uint32(jitCFSize))
		c.a.ADDImm(arm64.X9, arm64.X9, strideBytes)
		c.a.ADDImm(arm64.X12, arm64.X12, 1)
		c.a.B(lMatLoop)

		// Top frame i == depth (already has R[0]=(a,0), R[1]=(b,0)).
		c.a.Bind(lMatTop)
		lCFTopClean := c.a.NewLabel()
		c.a.LDRB(arm64.X11, arm64.X8, jitCFDirty)
		c.a.CBZ(arm64.X11, lCFTopClean)
		for off := int32(0); off+16 <= jitCFSize; off += 16 {
			c.a.STP(arm64.XZR, arm64.XZR, arm64.X8, off)
		}
		if jitCFSize%16 != 0 {
			c.a.STR(arm64.XZR, arm64.X8, jitCFSize-8)
		}
		c.a.Bind(lCFTopClean)
		c.a.STRW(arm64.X10, arm64.X8, jitCFClRef)
		c.a.STR(arm64.X6, arm64.X8, jitCFBase)
		c.a.STR(arm64.X7, arm64.X8, jitCFFuncIdx)
		c.a.STR(arm64.XZR, arm64.X8, jitCFPC)
		c.a.STR(arm64.X14, arm64.X8, jitCFNResults)
		c.a.STR(arm64.X13, arm64.X8, jitCFOldPC)

		// Update Thread watermarks & jitExecCtx.
		c.a.LDR(arm64.X0, a64Ctx, jitCtxTh)
		c.a.LDR(arm64.X11, a64Ctx, jitCtxCI)
		c.a.ADD(arm64.X11, arm64.X11, arm64.X2) // newCI = origCI + depth
		c.a.ADDImm(arm64.X12, arm64.X11, 1)
		c.a.STR(arm64.X12, arm64.X0, jitThNFrame)
		c.a.LDR(arm64.X13, arm64.X0, jitThHighFrames)
		lMatHFOK := c.a.NewLabel()
		c.a.CMP(arm64.X12, arm64.X13)
		c.a.BCond(arm64.LE, lMatHFOK)
		c.a.STR(arm64.X12, arm64.X0, jitThHighFrames)
		c.a.Bind(lMatHFOK)
		c.a.ADDImm(arm64.X12, arm64.X6, uint32(stride))
		c.a.STR(arm64.X12, arm64.X0, jitThTop)
		c.a.LDR(arm64.X13, arm64.X0, jitThHighStack)
		lMatHSOK := c.a.NewLabel()
		c.a.CMP(arm64.X12, arm64.X13)
		c.a.BCond(arm64.LE, lMatHSOK)
		c.a.STR(arm64.X12, arm64.X0, jitThHighStack)
		c.a.Bind(lMatHSOK)
		c.a.STR(arm64.X8, a64Ctx, jitCtxCurCF)
		c.a.STR(arm64.X11, a64Ctx, jitCtxCI)
		c.a.STR(arm64.X6, a64Ctx, jitCtxBase)
		c.a.MOV(a64Regs, arm64.X9)
		c.a.LDR(arm64.X13, a64Ctx, jitCtxOptSpill)
		c.a.CBZ(arm64.X13, c.poll(0))
		c.a.MOVZ(arm64.X7, uint16(tagClosure), 0)
		c.storePair(arm64.X10, arm64.X7, arm64.X9, call1Off)
		c.a.LDR(arm64.X0, arm64.X9, 0)
		c.a.LDR(arm64.X1, arm64.X9, 16)
		emitAddDelta(arm64.X0, arm64.X0, plan.da1)
		emitAddDelta(arm64.X1, arm64.X1, plan.db1)
		c.storePair(arm64.X0, arm64.XZR, arm64.X9, call1Off+16)
		c.storePair(arm64.X1, arm64.XZR, arm64.X9, call1Off+32)
		c.a.MOVImm64(arm64.X11, uint64(plan.call1PC))
		c.a.STR(arm64.X11, arm64.X8, jitCFPC)
		c.a.B(c.cold(plan.call1PC))
	})
}

func (c *a64Baseline) emitReturn1(a int) {
	c.loadReg(a, arm64.X14, arm64.X15)
	c.emitReturn1Loaded()
}

// emitReturn1Loaded returns the Value already loaded in (X14=bits, X15=tag).
func (c *a64Baseline) emitReturn1Loaded() {
	if c.hasSelfCall {
		lFastRet := c.a.NewLabel()
		c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
		c.a.CBNZ(arm64.X9, lFastRet)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lFastRet)
			c.a.SUBImm(arm64.X9, arm64.X9, 1)
			c.a.STR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
			c.a.LDR(arm64.X10, a64Ctx, jitCtxFastRecPtr)
			c.a.ADDShift(arm64.X10, arm64.X10, arm64.X9, arm64.ShiftLSL, 4)
			c.a.LDR(arm64.X30, arm64.X10, 8)
			c.a.RET()
		})
	}
	c.emitPopLuaFrame()

	lSetTop := c.a.NewLabel()
	lNotOne := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, 1)
	c.a.BCond(arm64.NE, lNotOne)
	c.a.ADDShift(arm64.X10, a64Stack, arm64.X7, arm64.ShiftLSL, 4)
	c.a.STP(arm64.X14, arm64.X15, arm64.X10, 0)
	c.a.ADDImm(arm64.X7, arm64.X7, 1)
	c.a.Bind(lSetTop)
	c.a.STR(arm64.X7, arm64.X8, jitThTop)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxEntryDepth)
	c.a.CMP(arm64.X9, arm64.X10)
	c.a.BCond(arm64.LE, c.doneLabel())
	c.a.LDR(arm64.X16, a64Ctx, jitCtxHelperRetRestore)
	c.a.BR(arm64.X16)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lNotOne)
		c.a.CBZ(arm64.X6, lSetTop) // nres == 0 -> top = funcIdx
		c.a.ADDShift(arm64.X10, a64Stack, arm64.X7, arm64.ShiftLSL, 4)
		c.a.STP(arm64.X14, arm64.X15, arm64.X10, 0)
		c.a.CMPImm(arm64.X6, 0)
		lMultRet := c.a.NewLabel()
		c.a.BCond(arm64.LT, lMultRet)
		c.a.ADDImm(arm64.X10, arm64.X10, 16)
		c.a.SUBImm(arm64.X11, arm64.X6, 1)
		c.a.MOVZ(arm64.X12, uint16(tagNil), 0)
		lLoop := c.a.NewLabel()
		c.a.Bind(lLoop)
		c.a.STP(arm64.XZR, arm64.X12, arm64.X10, 0)
		c.a.ADDImm(arm64.X10, arm64.X10, 16)
		c.a.SUBSImm(arm64.X11, arm64.X11, 1)
		c.a.BCond(arm64.NE, lLoop)
		c.a.ADD(arm64.X7, arm64.X7, arm64.X6)
		c.a.B(lSetTop)
		c.a.Bind(lMultRet)
		c.a.ADDImm(arm64.X7, arm64.X7, 1)
		c.a.B(lSetTop)
	})
}

func (c *a64Baseline) emitReturn(ipc int, w bytecode.Instruction) {
	b := w.B()
	if w.K() && (b == 1 || b == 2) {
		c.emitCloseUpvals(ipc, 0)
	}
	if b == 1 {
		c.emitReturn0()
		return
	}
	if b == 2 {
		c.emitReturn1(w.A())
		return
	}
	c.a.B(c.cold(ipc))
}

// emitReturnRestoreCaller restores caller frame (inputs: X4=popped frame, X9=newNFrame > entryDepth)
// and tail-jumps directly to caller's compiled native pcEntries[callerPC], or exits jitExitReload.
func (c *a64Baseline) emitReturnRestoreCaller() {
	c.a.Bind(c.retRestore)
	c.a.LDR(arm64.X16, a64Ctx, jitCtxHelperRetRestore)
	c.a.BR(arm64.X16)
}

func (c *a64Baseline) emitReturnRestoreCallerBody() {
	c.a.Bind(c.retRestore)
	c.a.SUBImm(arm64.X2, arm64.X9, 1)                 // callerCI
	c.a.SUBImm(arm64.X4, arm64.X4, uint32(jitCFSize)) // X4 = callerCF
	c.a.LDRB(arm64.X6, arm64.X4, jitCFKind)
	lCheckPCallRet := c.a.NewLabel()
	c.a.CBNZ(arm64.X6, lCheckPCallRet)
	c.a.LDRB(arm64.X6, arm64.X4, jitCFFinish)
	lCheckFinish := c.a.NewLabel()
	c.a.CBNZ(arm64.X6, lCheckFinish)
	lRestoreLua := c.a.NewLabel()
	c.a.Bind(lRestoreLua)

	c.a.LDRW(arm64.X8, arm64.X4, jitCFClRef)
	// Fast same-closure return path: skip resolve, protos, upvals, BP reload.
	lDiffCl := c.a.NewLabel()
	c.a.LDRW(arm64.X10, a64Ctx, jitCtxCurClRef)
	c.a.CMPW(arm64.X8, arm64.X10)
	c.a.BCond(arm64.NE, lDiffCl)
	c.a.STR(arm64.X2, a64Ctx, jitCtxCI)
	c.a.STR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.LDR(arm64.X16, a64Ctx, jitCtxCurPCTable)
	c.a.LDR(arm64.X14, arm64.X4, jitCFPC)
	c.a.LDR(arm64.X7, arm64.X4, jitCFBase)
	c.a.LDRReg(arm64.X16, arm64.X16, arm64.X14, true)
	c.a.STR(arm64.X7, a64Ctx, jitCtxBase)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X7, arm64.ShiftLSL, 4)
	c.a.BR(arm64.X16)

	c.a.Bind(lDiffCl)
	c.emitResolveSmall(arm64.X8, arm64.X9, arm64.X10) // X9 = caller *Closure
	c.a.LDRW(arm64.X11, arm64.X9, jitClProtoIdx)      // X11 = callerProtoIdx
	c.a.LDR(arm64.X12, a64Ctx, jitCtxJITProtoCap)
	c.a.CMP(arm64.X11, arm64.X12)
	c.a.BCond(arm64.HS, c.reloadLabel())
	c.a.LDR(arm64.X12, a64Ctx, jitCtxJITPCTables)
	c.a.LDRReg(arm64.X16, arm64.X12, arm64.X11, true) // X16 = caller pcEntries slice base
	c.a.CBZ(arm64.X16, c.reloadLabel())

	// Hoist return target load ahead of ctx/upval/bp updates to hide load-to-use latency.
	c.a.LDR(arm64.X14, arm64.X4, jitCFPC)
	c.a.LDRReg(arm64.X15, arm64.X16, arm64.X14, true)

	// Caller is compiled: update ctx & pinned regs and jump directly to pcEntries[callerPC]!
	c.a.STR(arm64.X2, a64Ctx, jitCtxCI)
	c.a.STR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.STRW(arm64.X8, a64Ctx, jitCtxCurClRef)
	c.a.STR(arm64.X16, a64Ctx, jitCtxCurPCTable)
	c.a.LDR(arm64.X7, arm64.X4, jitCFBase)
	c.a.STR(arm64.X7, a64Ctx, jitCtxBase)
	c.a.ADDShift(a64Regs, a64Stack, arm64.X7, arm64.ShiftLSL, 4)

	c.a.LDRW(arm64.X12, arm64.X9, jitClUpvalsRef)
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.CBZ(arm64.X12, lNoUv)
	c.emitResolveSmall(arm64.X12, a64ClUpvals, arm64.X10)
	c.a.B(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVZ(a64ClUpvals, 0, 0)

	c.a.Bind(lCheckBP)
	c.a.LDR(arm64.X12, a64Ctx, jitCtxProtos)
	c.a.LDRReg(arm64.X13, arm64.X12, arm64.X11, true) // caller *boundProto
	c.a.LDR(arm64.X14, a64Ctx, jitCtxCurBP)
	lSameBP := c.a.NewLabel()
	c.a.CMP(arm64.X14, arm64.X13)
	c.a.BCond(arm64.EQ, lSameBP)
	c.a.STR(arm64.X13, a64Ctx, jitCtxCurBP)
	c.a.LDR(a64Consts, arm64.X13, jitBPConsts)
	c.a.LDR(a64IC, arm64.X13, jitBPIC)
	c.a.Bind(lSameBP)

	c.a.BR(arm64.X15)

	// Fast return through unhooked framePCall (nresults 0..2) into Lua grandparent.
	c.a.Bind(lCheckPCallRet)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.CMPImm(arm64.X6, uint32(jitFramePCall))
	c.a.BCond(arm64.NE, c.reloadLabel())
	c.a.LDRB(arm64.X6, arm64.X4, jitCFFinish)
	c.a.CBNZ(arm64.X6, c.reloadLabel())
	c.a.LDRB(arm64.X6, arm64.X4, jitCFTopProtected)
	c.a.CBNZ(arm64.X6, c.reloadLabel())
	c.a.LDRB(arm64.X6, arm64.X4, jitCFCallDepthSlots)
	c.a.CMPImm(arm64.X6, 1)
	c.a.BCond(arm64.NE, c.reloadLabel())
	c.a.LDRW(arm64.X6, arm64.X4, jitCFCallDepthGen)
	c.a.LDRW(arm64.X7, arm64.X8, jitThCallDepthGen)
	c.a.CMPW(arm64.X6, arm64.X7)
	c.a.BCond(arm64.NE, c.reloadLabel())
	c.a.LDR(arm64.X6, a64Ctx, jitCtxEntryDepth)
	c.a.CMP(arm64.X2, arm64.X6)
	c.a.BCond(arm64.LE, c.reloadLabel())
	c.a.LDR(arm64.X9, arm64.X4, jitCFNResults)
	c.a.CMPImm(arm64.X9, 0)
	c.a.BCond(arm64.LT, c.reloadLabel())
	c.a.CMPImm(arm64.X9, 2)
	c.a.BCond(arm64.GT, c.reloadLabel())
	// Check grandparent is plain frameLua with finish == finishNone.
	c.a.SUBImm(arm64.X10, arm64.X4, uint32(jitCFSize))
	c.a.LDRB(arm64.X6, arm64.X10, jitCFKind)
	c.a.CBNZ(arm64.X6, c.reloadLabel())
	c.a.LDRB(arm64.X6, arm64.X10, jitCFFinish)
	c.a.CBNZ(arm64.X6, c.reloadLabel())

	// Release pcall call-depth slot, restore errFuncSlot, pop framePCall.
	c.a.LDR(arm64.X6, a64Ctx, jitCtxStateNCCalls)
	c.a.LDR(arm64.X7, arm64.X6, 0)
	c.a.SUBImm(arm64.X7, arm64.X7, 1)
	c.a.STR(arm64.X7, arm64.X6, 0)
	c.a.LDRH(arm64.X6, arm64.X8, jitThCallDepthHeldCount)
	c.a.SUBImm(arm64.X6, arm64.X6, 1)
	c.a.STRH(arm64.X6, arm64.X8, jitThCallDepthHeldCount)
	c.a.STRB(arm64.XZR, arm64.X4, jitCFCallDepthSlots)
	c.a.STRW(arm64.XZR, arm64.X4, jitCFCallDepthGen)
	c.a.LDRW(arm64.X6, arm64.X4, jitCFPrevErrFunc)
	c.a.STRW(arm64.X6, arm64.X8, jitThErrFuncSlot)
	c.a.STR(arm64.X2, arm64.X8, jitThNFrame)

	// Move results [true, res0?] from boolSlot=cf.base to funcIdx=cf.funcIdx.
	c.a.LDR(arm64.X7, arm64.X4, jitCFFuncIdx)
	c.a.LDR(arm64.X11, arm64.X4, jitCFBase)
	lPCResDone := c.a.NewLabel()
	lPCRes2 := c.a.NewLabel()
	c.a.CBZ(arm64.X9, lPCResDone)
	c.a.ADDShift(arm64.X12, a64Stack, arm64.X7, arm64.ShiftLSL, 4)
	c.a.ADDShift(arm64.X13, a64Stack, arm64.X11, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X14, arm64.X15, arm64.X13, 0)
	c.a.STP(arm64.X14, arm64.X15, arm64.X12, 0)
	c.a.CMPImm(arm64.X9, 2)
	c.a.BCond(arm64.EQ, lPCRes2)
	c.a.ADDImm(arm64.X7, arm64.X7, 1)
	c.a.B(lPCResDone)
	c.a.Bind(lPCRes2)
	c.a.ADDImm(arm64.X11, arm64.X11, 1)
	c.a.LDR(arm64.X14, arm64.X8, jitThTop)
	lPCNoRes0 := c.a.NewLabel()
	lPCRes2Done := c.a.NewLabel()
	c.a.CMP(arm64.X11, arm64.X14)
	c.a.BCond(arm64.GE, lPCNoRes0)
	c.a.LDP(arm64.X14, arm64.X15, arm64.X13, 16)
	c.a.STP(arm64.X14, arm64.X15, arm64.X12, 16)
	c.a.B(lPCRes2Done)
	c.a.Bind(lPCNoRes0)
	c.a.MOVZ(arm64.X15, uint16(tagNil), 0)
	c.a.STP(arm64.XZR, arm64.X15, arm64.X12, 16)
	c.a.Bind(lPCRes2Done)
	c.a.ADDImm(arm64.X7, arm64.X7, 2)
	c.a.Bind(lPCResDone)
	c.a.STR(arm64.X7, arm64.X8, jitThTop)

	c.a.SUBImm(arm64.X2, arm64.X2, 1)
	c.a.MOV(arm64.X4, arm64.X10)
	c.a.B(lRestoreLua)

	// Fast completion for native __index (finishSetReg) and __newindex (finishSetDrop).
	// Inputs: X2=callerCI, X4=callerCF, X6=callerCF.finish.
	c.a.Bind(lCheckFinish)
	c.a.CMPImm(arm64.X6, uint32(jitFinishSetReg))
	lFinOK := c.a.NewLabel()
	c.a.BCond(arm64.EQ, lFinOK)
	c.a.CMPImm(arm64.X6, uint32(jitFinishSetDrop))
	c.a.BCond(arm64.NE, c.reloadLabel())
	c.a.Bind(lFinOK)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.LDRB(arm64.X7, arm64.X4, jitCFCallDepthSlots)
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.NE, c.reloadLabel())
	c.a.LDRB(arm64.X7, arm64.X4, jitCFFinishDepthSlots)
	c.a.CMPImm(arm64.X7, 1)
	c.a.BCond(arm64.NE, c.reloadLabel())
	c.a.LDRW(arm64.X7, arm64.X4, jitCFCallDepthGen)
	c.a.LDRW(arm64.X9, arm64.X8, jitThCallDepthGen)
	c.a.CMPW(arm64.X7, arm64.X9)
	c.a.BCond(arm64.NE, c.reloadLabel())

	// Release call depth slot on callerCF.
	c.a.LDR(arm64.X7, a64Ctx, jitCtxStateNCCalls)
	c.a.LDR(arm64.X9, arm64.X7, 0)
	c.a.SUBImm(arm64.X9, arm64.X9, 1)
	c.a.STR(arm64.X9, arm64.X7, 0)
	c.a.LDRH(arm64.X7, arm64.X8, jitThCallDepthHeldCount)
	c.a.SUBImm(arm64.X7, arm64.X7, 1)
	c.a.STRH(arm64.X7, arm64.X8, jitThCallDepthHeldCount)
	c.a.STRB(arm64.XZR, arm64.X4, jitCFCallDepthSlots)
	c.a.STRB(arm64.XZR, arm64.X4, jitCFFinishDepthSlots)
	c.a.STRW(arm64.XZR, arm64.X4, jitCFCallDepthGen)
	c.a.STRB(arm64.XZR, arm64.X4, jitCFFinish)

	lFinDone := c.a.NewLabel()
	c.a.CMPImm(arm64.X6, uint32(jitFinishSetReg))
	c.a.BCond(arm64.NE, lFinDone)
	c.a.LDR(arm64.X9, arm64.X4, jitCFOldTop)
	c.a.LDRB(arm64.X10, arm64.X4, jitCFFinishReg)
	c.a.STRB(arm64.XZR, arm64.X4, jitCFFinishReg)
	c.a.LDR(arm64.X11, arm64.X4, jitCFBase)
	c.a.ADD(arm64.X10, arm64.X10, arm64.X11)
	c.a.ADDShift(arm64.X10, a64Stack, arm64.X10, arm64.ShiftLSL, 4)
	c.a.LDR(arm64.X11, arm64.X8, jitThTop)
	lFinNil := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X11)
	c.a.BCond(arm64.GE, lFinNil)
	c.a.ADDShift(arm64.X12, a64Stack, arm64.X9, arm64.ShiftLSL, 4)
	c.a.LDP(arm64.X14, arm64.X15, arm64.X12, 0)
	c.a.STP(arm64.X14, arm64.X15, arm64.X10, 0)
	c.a.B(lFinDone)
	c.a.Bind(lFinNil)
	c.a.MOVZ(arm64.X15, uint16(tagNil), 0)
	c.a.STP(arm64.XZR, arm64.X15, arm64.X10, 0)
	c.a.Bind(lFinDone)
	c.a.B(lRestoreLua)
}

// emitSyncFastRec flushes any pending shadow self-recursion frames into th.frames
// before executing a non-self call, tailcall, upvalue capture/close, or opt-loop.
// Preserves X0, X5, X6, and all pinned registers (X19..X27).
func (c *a64Baseline) emitSyncFastRec() {
	if !c.hasSelfCall {
		return
	}
	lDone := c.a.NewLabel()
	lMat := c.a.NewLabel()
	c.a.LDR(arm64.X9, a64Ctx, jitCtxFastRecDepth)
	c.a.CBNZ(arm64.X9, lMat)
	c.a.Bind(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lMat)
		c.a.LDR(arm64.X16, a64Ctx, jitCtxHelperMatFastRec)
		c.a.BLR(arm64.X16)
		c.a.B(lDone)
	})
}

// emitMaterializeFastRecBody is a pure leaf helper (0 BL/BLR) that flushes
// ctx.fastRecDepth (1..jitFastRecMax) shadow self-recursion entries from fastRecBuf
// into th.frames and updates ctx & Thread state.
// Preserves X0, X5, X6, X30, and all pinned registers (X19..X27).
func (c *a64Baseline) emitMaterializeFastRecBody() {
	c.a.LDR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.LDR(arm64.X9, a64Ctx, jitCtxCI)
	c.a.LDR(arm64.X7, a64Ctx, jitCtxBase)
	c.a.LDR(arm64.X10, a64Ctx, jitCtxFastRecDepth)
	c.a.LDR(arm64.X8, a64Ctx, jitCtxFastRecPtr)

	lLoop := c.a.NewLabel()
	c.a.Bind(lLoop)
	c.a.LDR(arm64.X1, arm64.X8, 0) // packed
	c.a.UBFX(arm64.X2, arm64.X1, 16, 32) // retPC
	c.a.STR(arm64.X2, arm64.X4, jitCFPC)

	c.a.ADDImm(arm64.X4, arm64.X4, uint32(jitCFSize))
	c.a.LDRB(arm64.X2, arm64.X4, jitCFDirty)
	lClean := c.a.NewLabel()
	c.a.CBZ(arm64.X2, lClean)
	for off := int32(0); off+16 <= jitCFSize; off += 16 {
		c.a.STP(arm64.XZR, arm64.XZR, arm64.X4, off)
	}
	if jitCFSize%16 != 0 {
		c.a.STR(arm64.XZR, arm64.X4, jitCFSize-8)
	}
	c.a.Bind(lClean)

	c.a.LDRW(arm64.X2, a64Ctx, jitCtxCurClRef)
	c.a.STRW(arm64.X2, arm64.X4, jitCFClRef)
	c.a.UBFX(arm64.X2, arm64.X1, 4, 12) // a + 1
	c.a.SUBImm(arm64.X2, arm64.X2, 1)   // a
	c.a.ADD(arm64.X2, arm64.X7, arm64.X2) // funcIdx = base + a
	c.a.STR(arm64.X2, arm64.X4, jitCFFuncIdx)
	c.a.ADDImm(arm64.X7, arm64.X2, 1) // newBase = funcIdx + 1
	c.a.STR(arm64.X7, arm64.X4, jitCFBase)
	c.a.STR(arm64.XZR, arm64.X4, jitCFPC)
	c.a.LSRImm(arm64.X2, arm64.X1, 48) // nresults
	c.a.STR(arm64.X2, arm64.X4, jitCFNResults)
	c.a.MOVImm64(arm64.X2, ^uint64(0))
	c.a.STR(arm64.X2, arm64.X4, jitCFOldPC)

	c.a.ADDImm(arm64.X9, arm64.X9, 1)
	c.a.ADDImm(arm64.X8, arm64.X8, 16)
	c.a.SUBSImm(arm64.X10, arm64.X10, 1)
	c.a.BCond(arm64.NE, lLoop)

	c.a.STR(arm64.X4, a64Ctx, jitCtxCurCF)
	c.a.STR(arm64.X9, a64Ctx, jitCtxCI)
	c.a.STR(arm64.X7, a64Ctx, jitCtxBase)
	c.a.STR(arm64.XZR, a64Ctx, jitCtxFastRecDepth)

	c.a.LDR(arm64.X8, a64Ctx, jitCtxTh)
	c.a.ADDImm(arm64.X9, arm64.X9, 1) // newNFrame
	c.a.STR(arm64.X9, arm64.X8, jitThNFrame)
	c.a.LDR(arm64.X3, arm64.X8, jitThHighFrames)
	lHFOK := c.a.NewLabel()
	c.a.CMP(arm64.X9, arm64.X3)
	c.a.BCond(arm64.LE, lHFOK)
	c.a.STR(arm64.X9, arm64.X8, jitThHighFrames)
	c.a.Bind(lHFOK)

	c.a.LDR(arm64.X1, a64Ctx, jitCtxCurBP)
	c.a.LDRB(arm64.X2, arm64.X1, jitBPMaxStack)
	c.a.ADD(arm64.X2, arm64.X7, arm64.X2) // newTop = base + maxStack
	c.a.STR(arm64.X2, arm64.X8, jitThTop)
	c.a.LDR(arm64.X3, arm64.X8, jitThHighStack)
	lHSOK := c.a.NewLabel()
	c.a.CMP(arm64.X2, arm64.X3)
	c.a.BCond(arm64.LE, lHSOK)
	c.a.STR(arm64.X2, arm64.X8, jitThHighStack)
	c.a.Bind(lHSOK)
	c.a.RET()
}

func (c *a64Baseline) emitTreeBinRecEntry(plan *treeBinRecPlan) {
	lFallback := c.a.NewLabel()
	c.guardSelfClosure(plan.selfUpIdx, lFallback)

	c.loadReg(0, arm64.X0, arm64.X1)
	lLoop := c.a.NewLabel()
	lDone := c.a.NewLabel()
	lLeaf := c.a.NewLabel()
	lCheckMetaLeaf := c.a.NewLabel()

	if plan.baseOnNil {
		lBaseRet := c.a.NewLabel()
		c.a.CMPImm(arm64.X1, uint32(tagNil))
		c.a.BCond(arm64.EQ, lBaseRet)
		if !plan.nilOnly {
			c.a.CMPImm(arm64.X1, uint32(tagFalse))
			c.a.BCond(arm64.EQ, lBaseRet)
		}
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lBaseRet)
			c.a.MOVImm64(arm64.X14, uint64(plan.baseConst))
			c.a.B(lDone)
		})
	}
	c.a.CMPImm(arm64.X1, uint32(tagTable))
	c.a.BCond(arm64.NE, lFallback)

	// X14 = accumulator (int64), X15 = workstack depth (uint32 ObjRefs in X11 = &ctx.optSpill[0]).
	c.a.MOVZ(arm64.X14, 0, 0)
	c.a.MOVZ(arm64.X15, 1, 0)
	c.emitAddRegImm64(arm64.X11, a64Ctx, int64(jitCtxOptSpill), arm64.X4)
	c.a.STRW(arm64.X0, arm64.X11, 0)

	k1Off := int32(plan.k1-1) * 16
	k2Off := int32(plan.k2-1) * 16

	c.a.Bind(lLoop)
	c.a.CBZ(arm64.X15, lDone)
	c.a.SUBImm(arm64.X15, arm64.X15, 1)
	c.a.LDRWReg(arm64.X0, arm64.X11, arm64.X15, true)
	if plan.baseOnNil {
		c.a.CBZ(arm64.X0, lLeaf)
	}
	c.emitResolveSmall(arm64.X0, arm64.X2, arm64.X4) // X2 = *Table
	c.a.LDRB(arm64.X4, arm64.X2, jitTblArrKind)
	if !plan.baseOnNil {
		c.a.CBZ(arm64.X4, lCheckMetaLeaf)
		c.a.CMPImm(arm64.X4, uint32(arrGeneric))
		c.a.BCond(arm64.NE, lFallback)
		c.a.LDRW(arm64.X5, arm64.X2, jitTblArrLen)
		c.a.CMPImm(arm64.X5, uint32(plan.k1))
		c.a.BCond(arm64.LO, lCheckMetaLeaf)
		c.a.LDRW(arm64.X6, arm64.X2, jitTblArrRef)
		c.emitResolveFast(arm64.X6, arm64.X6, arm64.X4)

		c.a.LDR(arm64.X3, arm64.X6, k1Off+jitValTag)
		lChild1NonTbl := c.a.NewLabel()
		c.a.CMPImm(arm64.X3, uint32(tagTable))
		c.a.BCond(arm64.NE, lChild1NonTbl)
		c.a.LDRW(arm64.X0, arm64.X6, k1Off+jitValBits)

		c.a.CMPImm(arm64.X5, uint32(plan.k2))
		c.a.BCond(arm64.LO, lFallback)
		c.a.LDR(arm64.X3, arm64.X6, k2Off+jitValTag)
		c.a.CMPImm(arm64.X3, uint32(tagTable))
		c.a.BCond(arm64.NE, lFallback)
		c.a.LDRW(arm64.X3, arm64.X6, k2Off+jitValBits)

		c.deferred = append(c.deferred, func() {
			c.a.Bind(lChild1NonTbl)
			c.a.CMPImm(arm64.X3, uint32(tagNil))
			c.a.BCond(arm64.EQ, lCheckMetaLeaf)
			c.a.CMPImm(arm64.X3, uint32(tagFalse))
			c.a.BCond(arm64.EQ, lLeaf)
			c.a.B(lFallback)
		})
	} else {
		lEmptyNode := c.a.NewLabel()
		c.a.CBZ(arm64.X4, lEmptyNode)
		c.a.CMPImm(arm64.X4, uint32(arrGeneric))
		c.a.BCond(arm64.NE, lFallback)
		c.a.LDRW(arm64.X5, arm64.X2, jitTblArrLen)
		c.a.LDRW(arm64.X6, arm64.X2, jitTblArrRef)
		c.emitResolveFast(arm64.X6, arm64.X6, arm64.X4)

		extractChild := func(k uint8, off int32, dst arm64.Reg) {
			lOOB := c.a.NewLabel()
			lNonTbl := c.a.NewLabel()
			lOK := c.a.NewLabel()
			c.a.CMPImm(arm64.X5, uint32(k))
			c.a.BCond(arm64.LO, lOOB)
			c.a.LDR(arm64.X4, arm64.X6, off+jitValTag)
			c.a.CMPImm(arm64.X4, uint32(tagTable))
			c.a.BCond(arm64.NE, lNonTbl)
			c.a.LDRW(dst, arm64.X6, off+jitValBits)
			c.a.B(lOK)
			c.deferred = append(c.deferred, func() {
				c.a.Bind(lNonTbl)
				if !plan.nilOnly {
					lFalse := c.a.NewLabel()
					c.a.CMPImm(arm64.X4, uint32(tagFalse))
					c.a.BCond(arm64.EQ, lFalse)
					c.a.CMPImm(arm64.X4, uint32(tagNil))
					c.a.BCond(arm64.NE, lFallback)
					c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
					c.a.CBNZ(arm64.X4, lFallback)
					c.a.Bind(lFalse)
					c.a.MOVZ(dst, 0, 0)
					c.a.B(lOK)
				} else {
					c.a.CMPImm(arm64.X4, uint32(tagNil))
					c.a.BCond(arm64.NE, lFallback)
				}
				c.a.Bind(lOOB)
				c.a.LDRB(arm64.X4, arm64.X2, jitTblFlags)
				c.a.TBNZ(arm64.X4, jitTblFlagHashBit, lFallback)
				c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
				c.a.CBNZ(arm64.X4, lFallback)
				c.a.MOVZ(dst, 0, 0)
				c.a.B(lOK)
			})
			c.a.Bind(lOK)
		}
		extractChild(plan.k1, k1Off, arm64.X0)
		extractChild(plan.k2, k2Off, arm64.X3)

		c.deferred = append(c.deferred, func() {
			c.a.Bind(lEmptyNode)
			c.a.LDRB(arm64.X4, arm64.X2, jitTblFlags)
			c.a.TBNZ(arm64.X4, jitTblFlagHashBit, lFallback)
			c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
			c.a.CBNZ(arm64.X4, lFallback)
			c.a.SUBSImm(a64Poll, a64Poll, 1)
			c.a.BCond(arm64.LE, lFallback)
			c.emitAddRegImm64(arm64.X14, arm64.X14, plan.internalConst+2*plan.baseConst, arm64.X4)
			c.a.B(lLoop)
		})
	}

	c.a.CMPImm(arm64.X15, 62)
	c.a.BCond(arm64.HI, lFallback)
	c.a.SUBSImm(a64Poll, a64Poll, 1)
	c.a.BCond(arm64.LE, lFallback)
	c.emitAddRegImm64(arm64.X14, arm64.X14, plan.internalConst, arm64.X4)
	c.a.STRWReg(arm64.X3, arm64.X11, arm64.X15, true)
	c.a.ADDImm(arm64.X4, arm64.X15, 1)
	c.a.STRWReg(arm64.X0, arm64.X11, arm64.X4, true)
	c.a.ADDImm(arm64.X15, arm64.X15, 2)
	c.a.B(lLoop)

	c.a.Bind(lCheckMetaLeaf)
	c.a.LDRB(arm64.X4, arm64.X2, jitTblFlags)
	c.a.TBNZ(arm64.X4, jitTblFlagHashBit, lFallback)
	c.a.LDRW(arm64.X4, arm64.X2, jitTblMetaRef)
	c.a.CBNZ(arm64.X4, lFallback)
	c.a.Bind(lLeaf)
	c.emitAddRegImm64(arm64.X14, arm64.X14, plan.baseConst, arm64.X4)
	c.a.B(lLoop)

	c.a.Bind(lDone)
	c.storeReg(0, arm64.X14, arm64.XZR)
	c.emitReturn1(0)

	c.a.Bind(lFallback)
}
