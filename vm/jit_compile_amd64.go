//go:build amd64 && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"fmt"
	"math"
	"sync"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/amd64"
	"github.com/yuchanns/moelua/internal/jit/execmem"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// Pinned AMD64 registers across the baseline JIT:
//
//	RBX: *jitExecCtx
//	R12: regs (&stack[base], frame R[0])
//	R13: pagePtrs (&s.arena.pagePtrs[0])
//	R15: poll countdown
//	R14: Go runtime g (untouched)
//	RBP, RSP: stack frame (untouched by compiled functions)
//	XMM15: Go ABIInternal zero register (untouched)
//	RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11, XMM0..XMM14: free scratch registers
const (
	x64Ctx      = amd64.RBX
	x64Regs     = amd64.R12
	x64PagePtrs = amd64.R13
	x64Poll     = amd64.R15
)

var (
	x64TrampOnce     sync.Once
	x64TrampRegion   *execmem.Region
	x64TrampEntry    uintptr
	x64TrampEpilogue uintptr
	x64TrampHelpers  jitTrampHelpers
	x64TrampOK       bool

	x64ExtraHelpersOnce   sync.Once
	x64ExtraHelpersRegion *execmem.Region
	x64ExtraHelpers       jitTrampHelpers
	x64ExtraHelpersOK     bool

	x64ClosureHelpersOnce   sync.Once
	x64ClosureHelpersRegion *execmem.Region
	x64ClosureHelpers       jitTrampHelpers
	x64ClosureHelpersOK     bool
)

func getJITHelpers() jitTrampHelpers {
	getJITTrampoline()
	return x64TrampHelpers
}

func getJITTrampoline() (entry, epilogue uintptr, ok bool) {
	x64TrampOnce.Do(func() {
		a := amd64.New(512)
		fl := amd64.ComputeFrameLayout(0, []amd64.Reg{x64Ctx, x64Regs, x64PagePtrs, x64Poll})
		a.EmitPrologue(fl)
		a.MOVQ(x64Ctx, amd64.RDI)
		a.MOVQLoad(x64Regs, amd64.BaseDisp(x64Ctx, jitCtxRegs))
		a.MOVQLoad(x64PagePtrs, amd64.BaseDisp(x64Ctx, jitCtxPagePtrs))
		a.MOVQLoad(x64Poll, amd64.BaseDisp(x64Ctx, jitCtxPoll))
		a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxEntryPC))
		a.JMPReg(amd64.RAX)

		epOff := a.Len()
		epLbl := a.NewLabel()
		a.Bind(epLbl)
		// Materialize any pending shadow self-recursion frames before returning to Go.
		lEpSync := a.NewLabel()
		lEpMat := a.NewLabel()
		a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		a.JCC(amd64.NE, lEpMat)
		a.Bind(lEpSync)
		// Sync pinned registers back into ctx before returning RAX (exitCode) to Go.
		a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxRegs), x64Regs)
		a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxPoll), x64Poll)
		a.EmitEpilogue(fl)

		trampReload := a.NewLabel()
		a.Bind(trampReload)
		a.MOVImm64(amd64.RAX, jitExitReload)
		a.JMP(epLbl)

		tc := &x64Baseline{
			a:           a,
			isTramp:     true,
			trampReload: trampReload,
			retRestore:  a.NewLabel(),
		}

		retRestOff := a.Len()
		tc.emitReturnRestoreCallerBody()

		matFastRecOff := a.Len()
		_ = matFastRecOff
		matFastRecLbl := a.NewLabel()
		a.Bind(matFastRecLbl)
		tc.emitMaterializeFastRecBody()

		a.Bind(lEpMat)
		a.CALLRel(matFastRecLbl)
		a.JMP(lEpSync)

		code, err := a.Finish()
		if err != nil {
			return
		}
		reg, err := execmem.Publish(code)
		if err != nil {
			return
		}
		base := reg.Addr()
		x64TrampRegion = reg
		x64TrampEntry = base
		x64TrampEpilogue = base + uintptr(epOff)
		x64TrampHelpers = jitTrampHelpers{
			retRestore: base + uintptr(retRestOff),
			matFastRec: base + uintptr(matFastRecOff),
		}
		x64TrampOK = true
	})
	return x64TrampEntry, x64TrampEpilogue, x64TrampOK
}

// getJITExtraHelpers lazily compiles the 7 shared table/metatable/dict helpers on first
// compilation of a function that references any of them, avoiding ~16 KB of unused helper
// assembly and RX page allocation for pure numeric/control-flow scripts.
func getJITExtraHelpers() (jitTrampHelpers, bool) {
	x64ExtraHelpersOnce.Do(func() {
		a := amd64.New(18432)
		trampReload := a.NewLabel()
		a.Bind(trampReload)
		a.MOVImm64(amd64.RAX, jitExitReload)
		a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxEpilogue))
		a.JMPReg(amd64.RCX)

		tc := &x64Baseline{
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
		x64ExtraHelpersRegion = reg
		x64ExtraHelpers = jitTrampHelpers{
			tblSetOOB:    base + uintptr(extraTblSetOOBOff),
			metaIdx:      base + uintptr(extraMetaIdxOff),
			metaNew:      base + uintptr(extraMetaNewOff),
			newTblSmall:  base + uintptr(extraNewTblSmallOff),
			newTblFour:   base + uintptr(extraNewTblFourOff),
			newTblBuf:    base + uintptr(extraNewTblBufOff),
			callSetMeta:  base + uintptr(extraCallSetMetaOff),
			getFieldDict: base + uintptr(extraGetFieldDictOff),
		}
		x64ExtraHelpersOK = true
	})
	return x64ExtraHelpers, x64ExtraHelpersOK
}

// getJITClosureHelpers lazily compiles only the compact open-upvalue and closure slab
// allocation helpers (~1 KiB) so pure closure/call scripts avoid compiling the 18 KiB
// table/metatable/dict helper bundle.
func getJITClosureHelpers() (jitTrampHelpers, bool) {
	x64ClosureHelpersOnce.Do(func() {
		a := amd64.New(2048)
		tc := &x64Baseline{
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
		x64ClosureHelpersRegion = reg
		x64ClosureHelpers = jitTrampHelpers{
			findUpval:    base + uintptr(findUpvalOff),
			allocClosure: base + uintptr(allocClosureOff),
		}
		x64ClosureHelpersOK = true
	})
	return x64ClosureHelpers, x64ClosureHelpersOK
}

type x64Stub struct {
	label amd64.Label
	pc    int
	code  uint64
}

type x64TblSetSite struct {
	oobLbl      amd64.Label
	inBoundsLbl amd64.Label
	doneLbl     amd64.Label
	coldLbl     amd64.Label
}

type x64Baseline struct {
	assertCalls      map[int]bool
	baseCallSelf     map[int]*ir.SelfCall
	hofCalls          map[int]*ir.HOFCall
	fusedSelfLeaf     map[int]*fusedSelfLeafPlan
	callHints         staticCallHints
	usesExtraHelpers  bool
	usesClosureHelper bool
	hasSelfCall       bool
	isTramp      bool
	trampReload amd64.Label
	a           *amd64.Assembler
	bp          *boundProto
	code        []bytecode.Instruction
	pcLabels    []amd64.Label
	pcOffsets   []int
	coldMap     map[int]amd64.Label
	pollMap     map[int]amd64.Label
	stubs       []x64Stub
	retRestore    amd64.Label
	needRetRest   bool
	tblSetOOB      amd64.Label
	needTblSetOOB  bool
	tblSetOOBSites []x64TblSetSite
	deferred       []func()
	metaIdxLbl     amd64.Label
	needMetaIdx    bool
	metaNewLbl     amd64.Label
	needMetaNew    bool
	exitDone       amd64.Label
	needDone    bool
	exitReload  amd64.Label
	needReload  bool
	optLoops    []*x64OptLoopRef
	optByEntry  map[int]*x64OptLoopRef
	optByEnd    map[int]*x64OptLoopRef
	jumpTargets    []bool
	inReuseValid   bool
	inReuseNoProto bool
	inReuseLbl     amd64.Label
	hasOutReuse    bool
	outReuseLbl    amd64.Label
	inSelfCall     bool
	inSelfCallLbl  amd64.Label
	hasOutSelfCall bool
	outSelfCallLbl amd64.Label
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
		return nil, fmt.Errorf("jit/amd64: empty proto")
	}
	a := amd64.Acquire(max(4096, n*256))
	defer amd64.Release(a)
	c := &x64Baseline{
		a:           a,
		bp:          bp,
		code:        code,
		jumpTargets: buildJumpTargets(code),
		callHints: scanStaticCallHints(bp.proto, fb),
		pcLabels:  make([]amd64.Label, n+1),
		pcOffsets: make([]int, n),
		coldMap:   make(map[int]amd64.Label, 16),
		pollMap:   make(map[int]amd64.Label, 8),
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
		optRegs = ir.OptimizeProto(bp.proto, fb, x64OptNumGPR, x64OptNumFP, x64OptMaxSpills)
	}
	if len(optRegs) > 0 {
		c.optByEntry = make(map[int]*x64OptLoopRef, len(optRegs))
		c.optByEnd = make(map[int]*x64OptLoopRef, len(optRegs))
		for ipc := 0; ipc < n; ipc++ {
			if r, ok := optRegs[ipc]; ok {
				ref := &x64OptLoopRef{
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
			c.a.JMP(ref.entryLbl)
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
		c.loadExtraHelper(amd64.RCX, jitCtxHelperMetaIdx)
		c.a.JMPReg(amd64.RCX)
	}
	if c.needMetaNew {
		c.a.Bind(c.metaNewLbl)
		c.loadExtraHelper(amd64.RCX, jitCtxHelperMetaNew)
		c.a.JMPReg(amd64.RCX)
	}
	for _, st := range c.tblSetOOBSites {
		c.a.Bind(st.oobLbl)
		c.loadExtraHelper(amd64.R11, jitCtxHelperTblSetOOB)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, st.doneLbl)
		c.a.CMPLImm(amd64.RCX, 1)
		c.a.JCC(amd64.E, st.inBoundsLbl)
		c.a.JMP(st.coldLbl)
	}
	if c.needDone {
		c.a.Bind(c.exitDone)
		c.a.MOVImm64(amd64.RAX, jitExitDone)
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxEpilogue))
		c.a.JMPReg(amd64.RCX)
	}
	if c.needReload {
		c.a.Bind(c.exitReload)
		c.a.MOVImm64(amd64.RAX, jitExitReload)
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxEpilogue))
		c.a.JMPReg(amd64.RCX)
	}
	for _, st := range c.stubs {
		c.a.Bind(st.label)
		c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxPC), int32(st.pc))
		c.a.MOVImm64(amd64.RAX, st.code)
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxEpilogue))
		c.a.JMPReg(amd64.RCX)
	}

	bytes, err := c.a.FinishBytes()
	if err != nil {
		return nil, err
	}
	if canPublish != nil && !canPublish(int64(execmem.RoundUpPage(len(bytes)))) {
		return nil, fmt.Errorf("jit/amd64: tier-2 memory budget exceeded")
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

func (c *x64Baseline) cold(ipc int) amd64.Label {
	if l, ok := c.coldMap[ipc]; ok {
		return l
	}
	l := c.a.NewLabel()
	c.coldMap[ipc] = l
	c.stubs = append(c.stubs, x64Stub{label: l, pc: ipc, code: jitExitCold})
	return l
}

func (c *x64Baseline) loadExtraHelper(dst amd64.Reg, off int32) {
	c.usesExtraHelpers = true
	c.a.MOVQLoad(dst, amd64.BaseDisp(x64Ctx, off))
}

func (c *x64Baseline) loadClosureHelper(dst amd64.Reg, off int32) {
	c.usesClosureHelper = true
	c.a.MOVQLoad(dst, amd64.BaseDisp(x64Ctx, off))
}

func (c *x64Baseline) poll(targetPC int) amd64.Label {
	if l, ok := c.pollMap[targetPC]; ok {
		return l
	}
	l := c.a.NewLabel()
	c.pollMap[targetPC] = l
	c.stubs = append(c.stubs, x64Stub{label: l, pc: targetPC, code: jitExitPoll})
	return l
}

func (c *x64Baseline) doneLabel() amd64.Label {
	if !c.needDone {
		c.needDone = true
		c.exitDone = c.a.NewLabel()
	}
	return c.exitDone
}

func (c *x64Baseline) reloadLabel() amd64.Label {
	if c.isTramp {
		return c.trampReload
	}
	if !c.needReload {
		c.needReload = true
		c.exitReload = c.a.NewLabel()
	}
	return c.exitReload
}

func (c *x64Baseline) retRestoreLabel() amd64.Label {
	if !c.needRetRest {
		c.needRetRest = true
		c.retRestore = c.a.NewLabel()
	}
	return c.retRestore
}

func (c *x64Baseline) tblSetOOBLabel() amd64.Label {
	if !c.needTblSetOOB {
		c.needTblSetOOB = true
		c.tblSetOOB = c.a.NewLabel()
	}
	return c.tblSetOOB
}

// --- Register & Arena Helpers ---

func (c *x64Baseline) regBits(slot int) amd64.Mem { return amd64.BaseDisp(x64Regs, int32(slot*16)) }
func (c *x64Baseline) regTag(slot int) amd64.Mem  { return amd64.BaseDisp(x64Regs, int32(slot*16+8)) }

func (c *x64Baseline) loadReg(slot int, bitsReg, tagReg amd64.Reg) {
	c.a.MOVQLoad(bitsReg, c.regBits(slot))
	c.a.MOVQLoad(tagReg, c.regTag(slot))
}

func (c *x64Baseline) storeReg(slot int, bitsReg, tagReg amd64.Reg) {
	c.a.MOVQStore(c.regBits(slot), bitsReg)
	c.a.MOVQStore(c.regTag(slot), tagReg)
}

func (c *x64Baseline) storeRegTagImm(slot int, bitsReg amd64.Reg, tag int32) {
	c.a.MOVQStore(c.regBits(slot), bitsReg)
	c.a.MOVQStoreImm32(c.regTag(slot), tag)
}

func (c *x64Baseline) loadConst(idx int, bitsReg, tagReg, tmpBase amd64.Reg) {
	c.a.MOVQLoad(tmpBase, amd64.BaseDisp(x64Ctx, jitCtxConsts))
	c.a.MOVQLoad(bitsReg, amd64.BaseDisp(tmpBase, int32(idx*16)))
	c.a.MOVQLoad(tagReg, amd64.BaseDisp(tmpBase, int32(idx*16+8)))
}

func (c *x64Baseline) loadRegOrConst(isK bool, idx int, bitsReg, tagReg, tmpBase amd64.Reg) {
	if isK {
		c.loadConst(idx, bitsReg, tagReg, tmpBase)
	} else {
		c.loadReg(idx, bitsReg, tagReg)
	}
}

// emitResolveSmall resolves a non-null, non-large Arena ObjRef in ref into dst using tmp.
// ref and dst may alias; tmp must be distinct from ref and dst.
func (c *x64Baseline) emitResolveSmall(ref, dst, tmp amd64.Reg) {
	c.a.MOVL(tmp, ref)
	c.a.SHRLImm(tmp, jitArenaWordBits)
	c.a.MOVQLoad(tmp, amd64.Indexed(x64PagePtrs, tmp, 8, 0))
	if dst != ref {
		c.a.MOVL(dst, ref)
	}
	c.a.ANDLImm(dst, jitArenaWordMask)
	c.a.LEAQ(dst, amd64.Indexed(tmp, dst, 8, 0))
}

// emitResolveFast resolves either a small-slab or large-span Arena ObjRef in ref into dst.
func (c *x64Baseline) emitResolveFast(ref, dst, tmp amd64.Reg) {
	lLarge := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.TESTQImm(ref, -1<<31) // test bit 31
	c.a.JCC(amd64.NE, lLarge)
	c.emitResolveSmall(ref, dst, tmp)
	c.a.JMP(lDone)
	c.a.Bind(lLarge)
	c.a.MOVL(tmp, ref)
	c.a.ANDLImm(tmp, 0x7FFFFFFF)
	c.a.LEAQ(tmp, amd64.Indexed(tmp, tmp, 2, 0)) // idx * 3 (24B span descriptor = 3*8B)
	c.a.MOVQLoad(dst, amd64.BaseDisp(x64Ctx, jitCtxLargeSpans))
	c.a.MOVQLoad(dst, amd64.Indexed(dst, tmp, 8, 0))
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitJumpToPC(target int, isBack bool) {
	if isBack {
		c.a.SUBQImm(x64Poll, 1)
		c.a.JCC(amd64.LE, c.poll(target))
	}
	c.a.JMP(c.pcLabels[target])
}

func (c *x64Baseline) emitFusedCond(ipc int, w bytecode.Instruction, trueCond amd64.Cond) {
	if ipc+1 >= len(c.code) || c.code[ipc+1].Op() != bytecode.OP_JMP {
		c.a.JMP(c.cold(ipc))
		return
	}
	sj := c.code[ipc+1].SJ()
	jumpTarget := ipc + 2 + sj
	skipTarget := ipc + 2
	if jumpTarget < 0 || jumpTarget > len(c.code) {
		c.a.JMP(c.cold(ipc))
		return
	}
	takeCond := trueCond
	if !w.K() {
		takeCond = trueCond.Invert()
	}
	if sj < 0 {
		c.a.JCC(takeCond.Invert(), c.pcLabels[skipTarget])
		c.a.SUBQImm(x64Poll, 1)
		c.a.JCC(amd64.LE, c.poll(jumpTarget))
		c.a.JMP(c.pcLabels[jumpTarget])
		return
	}
	c.a.JCC(takeCond, c.pcLabels[jumpTarget])
	c.a.JMP(c.pcLabels[skipTarget])
}

// emitFusedBool branches based on a compile-time-known boolean result (res == w.K() jumps).
func (c *x64Baseline) emitFusedBool(ipc int, w bytecode.Instruction, res bool) {
	if ipc+1 >= len(c.code) || c.code[ipc+1].Op() != bytecode.OP_JMP {
		c.a.JMP(c.cold(ipc))
		return
	}
	sj := c.code[ipc+1].SJ()
	jumpTarget := ipc + 2 + sj
	skipTarget := ipc + 2
	if jumpTarget < 0 || jumpTarget > len(c.code) {
		c.a.JMP(c.cold(ipc))
		return
	}
	if res == w.K() {
		c.emitJumpToPC(jumpTarget, sj < 0)
	} else {
		c.a.JMP(c.pcLabels[skipTarget])
	}
}

func (c *x64Baseline) emitOp(ipc int, w bytecode.Instruction) {
	a := w.A()
	switch w.Op() {
	case bytecode.OP_MOVE:
		c.loadReg(w.B(), amd64.RAX, amd64.RDX)
		c.storeReg(a, amd64.RAX, amd64.RDX)

	case bytecode.OP_LOADI:
		c.a.MOVQStoreImm32(c.regBits(a), int32(w.SBx()))
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagInt))

	case bytecode.OP_LOADF:
		c.a.MOVImm64(amd64.RAX, math.Float64bits(float64(w.SBx())))
		c.storeRegTagImm(a, amd64.RAX, int32(tagFloat))

	case bytecode.OP_LOADK:
		bx := w.Bx()
		kc := c.bp.proto.Consts[bx]
		switch kc.Kind {
		case bytecode.ConstInt:
			c.a.MOVImm64(amd64.RAX, uint64(kc.Int))
			c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
		case bytecode.ConstFloat:
			c.a.MOVImm64(amd64.RAX, math.Float64bits(kc.Float))
			c.storeRegTagImm(a, amd64.RAX, int32(tagFloat))
		case bytecode.ConstNil:
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagNil))
		case bytecode.ConstFalse:
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
		case bytecode.ConstTrue:
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagTrue))
		default:
			c.loadConst(bx, amd64.RAX, amd64.RDX, amd64.RCX)
			c.storeReg(a, amd64.RAX, amd64.RDX)
		}

	case bytecode.OP_LOADFALSE:
		c.a.MOVQStoreImm32(c.regBits(a), 0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))

	case bytecode.OP_LFALSESKIP:
		c.a.MOVQStoreImm32(c.regBits(a), 0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
		c.a.JMP(c.pcLabels[ipc+2])

	case bytecode.OP_LOADTRUE:
		c.a.MOVQStoreImm32(c.regBits(a), 0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagTrue))

	case bytecode.OP_LOADNIL:
		b := w.B()
		for i := 0; i <= b; i++ {
			c.a.MOVQStoreImm32(c.regBits(a+i), 0)
			c.a.MOVQStoreImm32(c.regTag(a+i), int32(tagNil))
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
		c.emitBitOperand(ipc, w.B(), amd64.RAX)
		c.a.NOTQ(amd64.RAX)
		c.storeRegTagImm(a, amd64.RAX, int32(tagInt))

	case bytecode.OP_NOT:
		c.a.MOVQLoad(amd64.RAX, c.regTag(w.B()))
		c.a.SUBQImm(amd64.RAX, int32(tagNil))
		c.a.CMPQImm(amd64.RAX, 1) // BE => falsy => result true
		c.a.MOVImm32(amd64.RCX, uint32(tagFalse))
		c.a.MOVImm32(amd64.RDX, uint32(tagTrue))
		c.a.CMOVQ(amd64.BE, amd64.RCX, amd64.RDX)
		c.a.MOVQStoreImm32(c.regBits(a), 0)
		c.a.MOVQStore(c.regTag(a), amd64.RCX)

	case bytecode.OP_LEN:
		c.emitLen(ipc, w)

	case bytecode.OP_JMP:
		sj := w.SJ()
		target := ipc + 1 + sj
		if target < 0 || target > len(c.code) {
			c.a.JMP(c.cold(ipc))
			return
		}
		c.emitJumpToPC(target, sj < 0)

	case bytecode.OP_EQ:
		c.emitEQ(ipc, w)
	case bytecode.OP_LT:
		c.emitOrd(ipc, w, amd64.L, true)
	case bytecode.OP_LE:
		c.emitOrd(ipc, w, amd64.LE, false)
	case bytecode.OP_EQK:
		c.emitEQK(ipc, w)
	case bytecode.OP_EQI:
		c.emitEQI(ipc, w)
	case bytecode.OP_LTI:
		c.emitOrdI(ipc, w, amd64.L, true, false)
	case bytecode.OP_LEI:
		c.emitOrdI(ipc, w, amd64.LE, false, false)
	case bytecode.OP_GTI:
		c.emitOrdI(ipc, w, amd64.G, true, true)
	case bytecode.OP_GEI:
		c.emitOrdI(ipc, w, amd64.GE, false, true)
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
			c.a.JMP(c.cold(ipc))
			return
		}
		c.a.CMPQMemImm(c.regTag(a+3), int32(tagNil))
		c.a.JCC(amd64.E, c.pcLabels[ipc+1])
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
		c.a.JMP(c.cold(ipc))
	}
}

// --- Upvalues ---

// Close the white prefix of the descending open-upvalue list. As in
// closeUpvalObj, only nonwhite cells need recoloring and a barrier.
// Repair both links before inspecting another cell: a cold exit can
// safely finish the suffix. Leave all __close handling to the VM.
func (c *x64Baseline) emitCloseUpvals(ipc, offset int) {
	c.emitSyncFastRec()
	done, loop := c.a.NewLabel(), c.a.NewLabel()
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxBase))
	if c.code[ipc].Op() == bytecode.OP_CLOSE {
		c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RDI, int32(c.bp.proto.MaxStackSize)))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, jitThTop), amd64.RAX)
	}
	if offset != 0 {
		c.a.ADDQImm(amd64.RDI, int32(offset))
	}
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDX, jitThTBCList))
	c.a.CMPL(amd64.RAX, amd64.RDI) // signed: tbcEmpty is -1
	c.a.JCC(amd64.GE, c.cold(ipc))
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RDX, jitThOpenUpval))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, done)
	c.emitResolveSmall(amd64.R8, amd64.R8, amd64.RAX)

	c.a.Bind(loop)
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitUvStackIdx))
	c.a.CMPQ(amd64.R10, amd64.RDI)
	c.a.JCC(amd64.B, done)
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.RDX, jitThStackLen))
	c.a.JCC(amd64.AE, c.cold(ipc))
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitUvMark))
	c.a.TESTQImm(amd64.RAX, jitMarkWhiteBits)
	c.a.JCC(amd64.E, c.cold(ipc))

	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitUvClosed+jitValBits))
	c.a.SHLQImm(amd64.R10, 4)
	c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, jitValBits))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, jitValTag))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitUvClosed+jitValBits), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitUvClosed+jitValTag), amd64.RCX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R8, jitUvOwnerRef), 0)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDX, jitThOpenUpval), amd64.R9)
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, done)
	c.emitResolveSmall(amd64.R9, amd64.R8, amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, jitUvClosed+jitValTag), 0)
	c.a.JMP(loop)
	c.a.Bind(done)
}

func (c *x64Baseline) emitLoadUpval(ipc, b int, bitsReg, tagReg, tmp1, tmp2 amd64.Reg) {
	c.a.MOVQLoad(tmp1, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
	c.a.TESTQ(tmp1, tmp1)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVLLoad(tmp1, amd64.BaseDisp(tmp1, int32(b*4)))
	c.emitResolveSmall(tmp1, tmp1, tmp2) // tmp1 = *Upvalue
	c.a.MOVLLoad(tmp2, amd64.BaseDisp(tmp1, jitUvOwnerRef))
	lOpen := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.TESTL(tmp2, tmp2)
	c.a.JCC(amd64.NE, lOpen)
	c.a.MOVQLoad(bitsReg, amd64.BaseDisp(tmp1, jitUvClosed))
	c.a.MOVQLoad(tagReg, amd64.BaseDisp(tmp1, jitUvClosed+8))
	c.a.JMP(lDone)
	c.a.Bind(lOpen)
	c.a.MOVLLoad(bitsReg, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	c.a.CMPL(tmp2, bitsReg)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVSLQ(tmp2, amd64.BaseDisp(tmp1, jitUvStackIdx))
	c.a.SHLQImm(tmp2, 4)
	c.a.ADDQMem(tmp2, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQLoad(bitsReg, amd64.BaseDisp(tmp2, 0))
	c.a.MOVQLoad(tagReg, amd64.BaseDisp(tmp2, 8))
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitGetUpval(ipc, a, b int) {
	c.emitLoadUpval(ipc, b, amd64.RAX, amd64.RDX, amd64.RCX, amd64.RSI)
	c.storeReg(a, amd64.RAX, amd64.RDX)
}

func (c *x64Baseline) emitSetUpval(ipc, a, b int) {
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(b*4)))
	c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RSI) // RCX = *Upvalue
	c.loadReg(a, amd64.RAX, amd64.RDX)
	c.a.MOVLLoad(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
	lOpen := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.TESTL(amd64.RSI, amd64.RSI)
	c.a.JCC(amd64.NE, lOpen)
	// Closed upvalue GC barrier check
	lStoreClosed := c.a.NewLabel()
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.RDI, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lStoreClosed)
	c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.RCX, jitUvMark))
	c.a.TESTQImm(amd64.RDI, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lStoreClosed)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitUvClosed), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitUvClosed+8), amd64.RDX)
	c.a.JMP(lDone)
	c.a.Bind(lOpen)
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	c.a.CMPL(amd64.RSI, amd64.RDI)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVSLQ(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
	c.a.SHLQImm(amd64.RSI, 4)
	c.a.ADDQMem(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 8), amd64.RDX)
	c.a.Bind(lDone)
}

// --- Arithmetic & Bitwise ---

func (c *x64Baseline) emitAddI(ipc int, w bytecode.Instruction) {
	a := w.A()
	sc := int32(w.SC())
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	lFloat := c.a.NewLabel()
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lFloat)
	c.a.ADDQImm(amd64.RAX, sc)
	c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
	c.a.JMP(c.pcLabels[ipc+2])

	c.a.Bind(lFloat)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.MOVImm64(amd64.RCX, math.Float64bits(float64(sc)))
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	c.a.ADDSD(amd64.XMM0, amd64.XMM1)
	c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
	c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
	c.a.JMP(c.pcLabels[ipc+2])
}

// emitIntFloorDivRAX computes Lua 5.5 floor(RAX / rhs) into RAX. rhs must not be RAX/RDX/RSI.
func (c *x64Baseline) emitIntFloorDivRAX(ipc int, rhs amd64.Reg) {
	c.a.TESTQ(rhs, rhs)
	c.a.JCC(amd64.E, c.cold(ipc))
	lNotNeg1 := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMPQImm(rhs, -1)
	c.a.JCC(amd64.NE, lNotNeg1)
	c.a.NEGQ(amd64.RAX)
	c.a.JMP(lDone)
	c.a.Bind(lNotNeg1)
	c.a.MOVQ(amd64.RSI, amd64.RAX) // save lhs for sign check
	c.a.CQO()
	c.a.IDIVQ(rhs) // RAX = q, RDX = r
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lDone)
	c.a.XORQ(amd64.RSI, rhs)
	c.a.JCC(amd64.NS, lDone) // same sign -> done
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.Bind(lDone)
}

// emitIntFloorModRAX computes Lua 5.5 floor(RAX % rhs) into RAX. rhs must not be RAX/RDX/RSI.
func (c *x64Baseline) emitIntFloorModRAX(ipc int, rhs amd64.Reg) {
	c.a.TESTQ(rhs, rhs)
	c.a.JCC(amd64.E, c.cold(ipc))
	lNotNeg1 := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMPQImm(rhs, -1)
	c.a.JCC(amd64.NE, lNotNeg1)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.JMP(lDone)
	c.a.Bind(lNotNeg1)
	c.a.CQO()
	c.a.IDIVQ(rhs) // RDX = r
	c.a.MOVQ(amd64.RAX, amd64.RDX)
	c.a.TESTQ(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lDone)
	c.a.MOVQ(amd64.RSI, amd64.RAX)
	c.a.XORQ(amd64.RSI, rhs)
	c.a.JCC(amd64.NS, lDone)
	c.a.ADDQ(amd64.RAX, rhs)
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitFPBin(op bytecode.OpCode, dst, src amd64.XReg) {
	switch op {
	case bytecode.OP_ADD, bytecode.OP_ADDK:
		c.a.ADDSD(dst, src)
	case bytecode.OP_SUB, bytecode.OP_SUBK:
		c.a.SUBSD(dst, src)
	case bytecode.OP_MUL, bytecode.OP_MULK:
		c.a.MULSD(dst, src)
	case bytecode.OP_DIV, bytecode.OP_DIVK:
		c.a.DIVSD(dst, src)
	}
}

func (c *x64Baseline) emitPowK(ipc int, w bytecode.Instruction) {
	a, b, ci := int(w.A()), int(w.B()), int(w.C())
	if ci >= len(c.bp.proto.Consts) {
		c.a.JMP(c.cold(ipc))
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
		c.a.JMP(c.cold(ipc))
		return
	}
	if kf != 0.0 && kf != 1.0 && kf != 2.0 && kf != 3.0 && kf != -1.0 && kf != 0.5 {
		c.a.JMP(c.cold(ipc))
		return
	}
	// Load base operand B into XMM0 (accepting tagInt or tagFloat; anything else exits to cold).
	c.a.MOVQLoad(amd64.RAX, c.regBits(b))
	c.a.MOVQLoad(amd64.RDX, c.regTag(b))
	if kf == 3.0 {
		// Exact int^3 for |b| <= 1<<17 (<= 2^51 < 2^53); float/large falls back to cold math.Pow
		// so bit-for-bit parity with interp_cold.go math.Pow is strictly preserved.
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVQ(amd64.RCX, amd64.RAX)
		c.a.ADDQImm(amd64.RCX, 1<<17)
		c.a.CMPQImm(amd64.RCX, 2<<17)
		c.a.JCC(amd64.A, c.cold(ipc))
		c.a.MOVQ(amd64.RCX, amd64.RAX)
		c.a.IMULQ(amd64.RCX, amd64.RAX)
		c.a.IMULQ(amd64.RCX, amd64.RAX)
		c.a.CVTSI2SDQ(amd64.XMM0, amd64.RCX)
		c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}
	lInt := c.a.NewLabel()
	lReady := c.a.NewLabel()
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lInt)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	if kf == 1.0 {
		c.storeRegTagImm(a, amd64.RAX, int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
		// Emit lInt/lReady below for tagInt inputs.
		c.a.Bind(lInt)
		c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
		c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}
	if kf == 0.0 {
		c.a.MOVImm64(amd64.RCX, 0x3ff0000000000000) // 1.0 for all numbers incl. NaN, ±Inf, ±0.0
		c.storeRegTagImm(a, amd64.RCX, int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
		c.a.Bind(lInt)
		c.a.MOVImm64(amd64.RCX, 0x3ff0000000000000)
		c.storeRegTagImm(a, amd64.RCX, int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.JMP(lReady)
	c.a.Bind(lInt)
	c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
	c.a.Bind(lReady)
	switch kf {
	case 2.0:
		c.a.MULSD(amd64.XMM0, amd64.XMM0)
	case -1.0:
		c.a.MOVImm64(amd64.RCX, 0x3ff0000000000000)
		c.a.MOVQToX(amd64.XMM1, amd64.RCX)
		c.a.DIVSD(amd64.XMM1, amd64.XMM0)
		c.a.MOVAPD(amd64.XMM0, amd64.XMM1)
	case 0.5:
		// Guard x > 0 strictly (XMM15 == 0.0): BE catches NaN, < 0, -Inf, and ±0.0
		// (so math.Pow(-0.0, 0.5) == +0.0 and math.Pow(-Inf, 0.5) == +Inf stay exact).
		c.a.UCOMISD(amd64.XMM0, amd64.XMM15)
		c.a.JCC(amd64.BE, c.cold(ipc))
		c.a.SQRTSD(amd64.XMM0, amd64.XMM0)
	}
	c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
	c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
	c.a.JMP(c.pcLabels[ipc+2])
}

// emitIntFloorModPosConstRAX computes Lua 5.5 floor(RAX % k) into RAX for compile-time k > 0.
// Clobbers RCX, RDX. INT64_MIN % k never traps because k != -1 and k != 0.
func (c *x64Baseline) emitIntFloorModPosConstRAX(k int64) {
	if k == 1 {
		c.a.XORL(amd64.RAX, amd64.RAX)
		return
	}
	if (k & (k - 1)) == 0 {
		c.a.MOVImm64(amd64.RCX, uint64(k-1))
		c.a.ANDQ(amd64.RAX, amd64.RCX)
		return
	}
	c.a.MOVImm64(amd64.RCX, uint64(k))
	c.a.CQO()
	c.a.IDIVQ(amd64.RCX) // RDX = truncated rem in [-(k-1), k-1]
	c.a.MOVQ(amd64.RAX, amd64.RDX)
	c.a.ADDQ(amd64.RAX, amd64.RCX) // RAX = rem + k
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.CMOVQ(amd64.L, amd64.RDX, amd64.RAX)
	c.a.MOVQ(amd64.RAX, amd64.RDX)
}

func (c *x64Baseline) emitArithK(ipc int, w bytecode.Instruction) {
	op := w.Op()
	a := w.A()
	kc := c.bp.proto.Consts[w.C()]
	if kc.Kind != bytecode.ConstInt && kc.Kind != bytecode.ConstFloat {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	if kc.Kind == bytecode.ConstInt && op != bytecode.OP_DIVK {
		lFloat := c.a.NewLabel()
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.NE, lFloat)
		if op == bytecode.OP_MODK && kc.Int > 0 {
			c.emitIntFloorModPosConstRAX(kc.Int)
		} else {
			c.a.MOVImm64(amd64.RCX, uint64(kc.Int))
			switch op {
			case bytecode.OP_ADDK:
				c.a.ADDQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_SUBK:
				c.a.SUBQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_MULK:
				c.a.IMULQ(amd64.RAX, amd64.RCX)
			case bytecode.OP_IDIVK:
				c.emitIntFloorDivRAX(ipc, amd64.RCX)
			case bytecode.OP_MODK:
				c.emitIntFloorModRAX(ipc, amd64.RCX)
			}
		}
		c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
		c.a.JMP(c.pcLabels[ipc+2])

		c.a.Bind(lFloat)
		// Defer float IDIVK to cold so we never require SSE4.1 ROUNDSD on baseline x86-64.
		if op == bytecode.OP_IDIVK {
			c.a.JMP(c.cold(ipc))
			return
		}
		if op == bytecode.OP_MODK {
			if kc.Int > 0 && kc.Int < (1<<52) {
				c.a.CMPQImm(amd64.RDX, int32(tagFloat))
				c.a.JCC(amd64.NE, c.cold(ipc))
				c.a.MOVQToX(amd64.XMM0, amd64.RAX)
				c.emitFloatFloorModPosConst(ipc, float64(kc.Int))
				c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
				c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
				c.a.JMP(c.pcLabels[ipc+2])
				return
			}
			c.a.JMP(c.cold(ipc))
			return
		}
		c.a.CMPQImm(amd64.RDX, int32(tagFloat))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVQToX(amd64.XMM0, amd64.RAX)
		c.a.MOVImm64(amd64.RCX, math.Float64bits(float64(kc.Int)))
		c.a.MOVQToX(amd64.XMM1, amd64.RCX)
		c.emitFPBin(op, amd64.XMM0, amd64.XMM1)
		c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}

	if op == bytecode.OP_IDIVK {
		c.a.JMP(c.cold(ipc))
		return
	}
	if op == bytecode.OP_MODK {
		kf := kc.Float
		if kc.Kind != bytecode.ConstFloat || !(kf > 0 && kf < float64(int64(1)<<52) && float64(int64(kf)) == kf) {
			c.a.JMP(c.cold(ipc))
			return
		}
		lModInt := c.a.NewLabel()
		lModReady := c.a.NewLabel()
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.E, lModInt)
		c.a.CMPQImm(amd64.RDX, int32(tagFloat))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVQToX(amd64.XMM0, amd64.RAX)
		c.a.JMP(lModReady)
		c.a.Bind(lModInt)
		c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
		c.a.Bind(lModReady)
		c.emitFloatFloorModPosConst(ipc, kf)
		c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
		c.a.JMP(c.pcLabels[ipc+2])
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
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lInt)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.JMP(lReady)
	c.a.Bind(lInt)
	c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
	c.a.Bind(lReady)
	c.a.MOVImm64(amd64.RCX, math.Float64bits(kf))
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	c.emitFPBin(op, amd64.XMM0, amd64.XMM1)
	c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
	c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
	c.a.JMP(c.pcLabels[ipc+2])
}

func (c *x64Baseline) emitFloatFloorModPosConst(ipc int, kf float64) {
	// Baseline x86-64 (no SSE4.1 ROUNDSD) exact Lua 5.5.1 float modulo a % kf
	// for exact positive integer kf < 2^52. Input: XMM0 = a (float64). Output: XMM0 = r.
	// Guard |a| < 2^52 (also rejects NaN/Inf) before dividing so both trunc(a/kf) and
	// trunc(a/kf)*kf stay strictly within the exact 53-bit IEEE-754 integer range (< 2^53).
	c.a.MOVQFromX(amd64.R8, amd64.XMM0) // preserve original float signbit
	c.a.MOVQ(amd64.RAX, amd64.R8)
	c.a.MOVImm64(amd64.RDX, 0x7fffffffffffffff)
	c.a.ANDQ(amd64.RAX, amd64.RDX)
	c.a.MOVImm64(amd64.RDX, 0x4330000000000000) // bit pattern of 2^52
	c.a.CMPQ(amd64.RAX, amd64.RDX)
	c.a.JCC(amd64.AE, c.cold(ipc))
	c.a.MOVImm64(amd64.RCX, math.Float64bits(kf))
	c.a.MOVQToX(amd64.XMM1, amd64.RCX) // XMM1 = kf
	c.a.MOVQ(amd64.RAX, amd64.R8)
	c.a.MOVQToX(amd64.XMM2, amd64.RAX) // XMM2 = a (save)
	c.a.DIVSD(amd64.XMM0, amd64.XMM1)  // XMM0 = q = a / kf
	// Truncate q toward zero and compute r = a - trunc(q)*kf (strictly exact for |a|<2^52, 1<=kf<2^52).
	c.a.CVTTSD2SIQ(amd64.RAX, amd64.XMM0)
	c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
	c.a.MULSD(amd64.XMM0, amd64.XMM1) // XMM0 = trunc(q) * kf
	c.a.SUBSD(amd64.XMM2, amd64.XMM0) // XMM2 = r = a - trunc(q)*kf
	c.a.XORPS(amd64.XMM0, amd64.XMM0) // XMM0 = +0.0
	lDone := c.a.NewLabel()
	lNeg := c.a.NewLabel()
	lZero := c.a.NewLabel()
	c.a.UCOMISD(amd64.XMM2, amd64.XMM0)
	c.a.JCC(amd64.B, lNeg)
	c.a.JCC(amd64.E, lZero)
	c.a.MOVAPD(amd64.XMM0, amd64.XMM2)
	c.a.JMP(lDone)
	c.a.Bind(lNeg)
	c.a.ADDSD(amd64.XMM2, amd64.XMM1) // r += kf
	c.a.MOVAPD(amd64.XMM0, amd64.XMM2)
	c.a.JMP(lDone)
	c.a.Bind(lZero)
	// Match PUC Lua 5.5.1 fmod sign: (-0.0)%k == -0.0 and (-n*k)%k == -0.0.
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.GE, lDone)
	c.a.MOVImm64(amd64.RAX, 0x8000000000000000)
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitArith(ipc int, w bytecode.Instruction) {
	op := w.Op()
	a := w.A()
	c.loadReg(w.B(), amd64.RAX, amd64.R8) // lhs
	c.loadReg(w.C(), amd64.RCX, amd64.R9) // rhs

	if op != bytecode.OP_DIV {
		lNotBothInt := c.a.NewLabel()
		c.a.MOVQ(amd64.R10, amd64.R8)
		c.a.ORQ(amd64.R10, amd64.R9)
		c.a.JCC(amd64.NE, lNotBothInt)
		switch op {
		case bytecode.OP_ADD:
			c.a.ADDQ(amd64.RAX, amd64.RCX)
		case bytecode.OP_SUB:
			c.a.SUBQ(amd64.RAX, amd64.RCX)
		case bytecode.OP_MUL:
			c.a.IMULQ(amd64.RAX, amd64.RCX)
		case bytecode.OP_IDIV:
			c.emitIntFloorDivRAX(ipc, amd64.RCX)
		case bytecode.OP_MOD:
			c.emitIntFloorModRAX(ipc, amd64.RCX)
		}
		c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
		c.a.JMP(c.pcLabels[ipc+2])
		c.a.Bind(lNotBothInt)
		if op == bytecode.OP_IDIV || op == bytecode.OP_MOD {
			c.a.JMP(c.cold(ipc))
			return
		}
	}

	c.a.MOVQ(amd64.R10, amd64.R8)
	c.a.ORQ(amd64.R10, amd64.R9)
	c.a.CMPQImm(amd64.R10, int32(tagFloat))
	c.a.JCC(amd64.A, c.cold(ipc))

	lLhsF := c.a.NewLabel()
	lLhsDone := c.a.NewLabel()
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.NE, lLhsF)
	c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
	c.a.JMP(lLhsDone)
	c.a.Bind(lLhsF)
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.Bind(lLhsDone)

	lRhsF := c.a.NewLabel()
	lRhsDone := c.a.NewLabel()
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.NE, lRhsF)
	c.a.CVTSI2SDQ(amd64.XMM1, amd64.RCX)
	c.a.JMP(lRhsDone)
	c.a.Bind(lRhsF)
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	c.a.Bind(lRhsDone)

	c.emitFPBin(op, amd64.XMM0, amd64.XMM1)
	c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
	c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
	c.a.JMP(c.pcLabels[ipc+2])
}

// emitBitOperand implements tointegerns for bit operations. CVTTSD2SIQ
// returns MinInt64 on overflow. Only the exact -2^63 input round-trips
// through that sentinel. Reject unordered comparisons explicitly.
func (c *x64Baseline) emitBitOperand(ipc, slot int, dst amd64.Reg) {
	ready := c.a.NewLabel()
	c.loadReg(slot, dst, amd64.RDX)
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, ready)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQToX(amd64.XMM0, dst)
	c.a.CVTTSD2SIQ(dst, amd64.XMM0)
	c.a.CVTSI2SDQ(amd64.XMM1, dst)
	c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
	c.a.JCC(amd64.P, c.cold(ipc))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(ready)
}

func (c *x64Baseline) emitBitwiseK(ipc int, w bytecode.Instruction) {
	kc := c.bp.proto.Consts[w.C()]
	if kc.Kind != bytecode.ConstInt {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.emitBitOperand(ipc, w.B(), amd64.RAX)
	c.a.MOVImm64(amd64.RCX, uint64(kc.Int))
	switch w.Op() {
	case bytecode.OP_BANDK:
		c.a.ANDQ(amd64.RAX, amd64.RCX)
	case bytecode.OP_BORK:
		c.a.ORQ(amd64.RAX, amd64.RCX)
	case bytecode.OP_BXORK:
		c.a.XORQ(amd64.RAX, amd64.RCX)
	}
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.JMP(c.pcLabels[ipc+2])
}

func (c *x64Baseline) emitBitwise(ipc int, w bytecode.Instruction) {
	c.emitBitOperand(ipc, w.B(), amd64.RAX)
	c.emitBitOperand(ipc, w.C(), amd64.RCX)
	switch w.Op() {
	case bytecode.OP_BAND:
		c.a.ANDQ(amd64.RAX, amd64.RCX)
	case bytecode.OP_BOR:
		c.a.ORQ(amd64.RAX, amd64.RCX)
	case bytecode.OP_BXOR:
		c.a.XORQ(amd64.RAX, amd64.RCX)
	}
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.JMP(c.pcLabels[ipc+2])
}

func (c *x64Baseline) emitLuaShiftRAXByRCX(left bool) {
	lNeg := c.a.NewLabel()
	lZero := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.L, lNeg)
	c.a.CMPQImm(amd64.RCX, 64)
	c.a.JCC(amd64.AE, lZero)
	if left {
		c.a.SHLQCL(amd64.RAX)
	} else {
		c.a.SHRQCL(amd64.RAX)
	}
	c.a.JMP(lDone)
	c.a.Bind(lNeg)
	c.a.NEGQ(amd64.RCX)
	c.a.CMPQImm(amd64.RCX, 64)
	c.a.JCC(amd64.AE, lZero)
	if left {
		c.a.SHRQCL(amd64.RAX)
	} else {
		c.a.SHLQCL(amd64.RAX)
	}
	c.a.JMP(lDone)
	c.a.Bind(lZero)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitShiftImm(ipc int, w bytecode.Instruction) {
	c.emitBitOperand(ipc, w.B(), amd64.RAX)
	sc := w.SC()
	if w.Op() == bytecode.OP_SHRI {
		if sc >= 64 || sc <= -64 {
			c.a.XORL(amd64.RAX, amd64.RAX)
		} else if sc > 0 {
			c.a.SHRQImm(amd64.RAX, uint8(sc))
		} else if sc < 0 {
			c.a.SHLQImm(amd64.RAX, uint8(-sc))
		}
		c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}
	// OP_SHLI: R[A] = int64(sc) << R[B]
	c.a.MOVQ(amd64.RCX, amd64.RAX)
	c.a.MOVImm64(amd64.RAX, uint64(int64(sc)))
	c.emitLuaShiftRAXByRCX(true)
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.JMP(c.pcLabels[ipc+2])
}

func (c *x64Baseline) emitShiftReg(ipc int, w bytecode.Instruction) {
	c.emitBitOperand(ipc, w.B(), amd64.RAX)
	c.emitBitOperand(ipc, w.C(), amd64.RCX)
	c.emitLuaShiftRAXByRCX(w.Op() == bytecode.OP_SHL)
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.JMP(c.pcLabels[ipc+2])
}

func (c *x64Baseline) emitUnm(ipc int, w bytecode.Instruction) {
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	lFloat := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lFloat)
	c.a.NEGQ(amd64.RAX)
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.JMP(lDone)
	c.a.Bind(lFloat)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVImm64(amd64.RCX, 1<<63)
	c.a.XORQ(amd64.RAX, amd64.RCX)
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagFloat))
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitLen(ipc int, w bytecode.Instruction) {
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	lStr := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lStr)
	c.emitResolveSmall(amd64.RAX, amd64.RCX, amd64.RSI)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RCX, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitTblFlags))
	c.a.TESTQImm(amd64.RAX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitTblArrLen))
	lStoreLen := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitTblArrKind), uint8(arrGeneric))
	c.a.JCC(amd64.NE, lStoreLen)
	// For arrGeneric without a hash: #t == arrLen iff arrLen == 0 || !arr[arrLen-1].IsNil().
	c.a.TESTQ(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lStoreLen)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitTblArrRef))
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.emitResolveFast(amd64.RDX, amd64.RCX, amd64.RSI)
	c.a.LEAQ(amd64.RSI, amd64.BaseDisp(amd64.RAX, -1))
	c.a.SHLQImm(amd64.RSI, 4)
	c.a.CMPQMemImm(amd64.Indexed(amd64.RCX, amd64.RSI, 1, jitValTag), int32(tagNil))
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.Bind(lStoreLen)
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.JMP(lDone)

	c.a.Bind(lStr)
	c.a.CMPQImm(amd64.RDX, int32(tagString))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveFast(amd64.RAX, amd64.RCX, amd64.RSI)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitStrLen))
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagInt))
	c.a.Bind(lDone)
}

// --- Comparisons & Tests ---

func (c *x64Baseline) emitFusedFPEq(ipc int, w bytecode.Instruction) {
	// XMM0 == XMM1 (NaN-safe: UCOMISD sets PF=1 on NaN; ordered equal iff PF==0 && ZF==1).
	if ipc+1 >= len(c.code) || c.code[ipc+1].Op() != bytecode.OP_JMP {
		c.a.JMP(c.cold(ipc))
		return
	}
	sj := c.code[ipc+1].SJ()
	jumpTarget := ipc + 2 + sj
	skipTarget := ipc + 2
	if jumpTarget < 0 || jumpTarget > len(c.code) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
	if w.K() {
		// Jump when equal (PF==0 && ZF==1); skip on PF==1 or ZF==0.
		c.a.JCC(amd64.P, c.pcLabels[skipTarget])
		c.a.JCC(amd64.NE, c.pcLabels[skipTarget])
		c.emitJumpToPC(jumpTarget, sj < 0)
	} else {
		// Jump when NOT equal (PF==1 || ZF==0); skip on PF==0 && ZF==1.
		lJump := c.a.NewLabel()
		c.a.JCC(amd64.P, lJump)
		c.a.JCC(amd64.NE, lJump)
		c.a.JMP(c.pcLabels[skipTarget])
		c.a.Bind(lJump)
		c.emitJumpToPC(jumpTarget, sj < 0)
	}
}

func (c *x64Baseline) emitEQ(ipc int, w bytecode.Instruction) {
	c.loadReg(w.A(), amd64.RAX, amd64.R8)
	c.loadReg(w.B(), amd64.RCX, amd64.R9)
	lNotBothInt := c.a.NewLabel()
	lFloat := c.a.NewLabel()
	c.a.MOVQ(amd64.R10, amd64.R8)
	c.a.ORQ(amd64.R10, amd64.R9)
	c.a.JCC(amd64.NE, lNotBothInt)
	c.a.CMPQ(amd64.RAX, amd64.RCX)
	c.emitFusedCond(ipc, w, amd64.E)

	c.a.Bind(lNotBothInt)
	lMixedIF := c.a.NewLabel()
	lMixedFI := c.a.NewLabel()
	c.a.CMPQImm(amd64.R8, int32(tagFloat))
	c.a.JCC(amd64.E, lFloat)
	c.a.CMPQImm(amd64.R9, int32(tagFloat))
	c.a.JCC(amd64.E, lMixedIF)
	lSameTag := c.a.NewLabel()
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.E, lSameTag)
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.R8, -int32(tagFrozenString)))
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.BE, c.cold(ipc))
	c.emitFusedBool(ipc, w, false)

	c.a.Bind(lSameTag)
	lNotEqBits := c.a.NewLabel()
	c.a.CMPQ(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.NE, lNotEqBits)
	c.emitFusedBool(ipc, w, true)

	c.a.Bind(lNotEqBits)
	lCheckStr := c.a.NewLabel()
	c.a.CMPQImm(amd64.R8, int32(tagString))
	c.a.JCC(amd64.E, lCheckStr)
	c.a.CMPQImm(amd64.R8, int32(tagFrozenString))
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.CMPQImm(amd64.R8, int32(tagUserdata))
	c.a.JCC(amd64.E, c.cold(ipc))
	noEQ := c.a.NewLabel()
	c.a.CMPQImm(amd64.R8, int32(tagTable))
	c.a.JCC(amd64.NE, noEQ)
	// luaV_equalobj tries both metatables for distinct tables.
	for _, ref := range [...]amd64.Reg{amd64.RAX, amd64.RCX} {
		next := c.a.NewLabel()
		c.emitResolveSmall(ref, amd64.R10, amd64.R11)
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R10, jitTblMetaRef))
		c.a.TESTL(amd64.R11, amd64.R11)
		c.a.JCC(amd64.E, next)
		c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.R10, jitTblExtraFlags))
		c.a.TESTQImm(amd64.R10, 1<<jitTblExtraVirtualProxyBit)
		c.a.JCC(amd64.NE, next)
		c.a.MOVL(amd64.R10, amd64.R11)
		c.emitResolveSmall(amd64.R10, amd64.R10, amd64.R11)
		c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.R10, jitTblTMFlags))
		c.a.TESTQImm(amd64.R10, 1<<TMEq)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.Bind(next)
	}
	c.a.Bind(noEQ)
	c.emitFusedBool(ipc, w, false)

	// Interned short strings in the same mutable arena: distinct ObjRefs => definitely unequal.
	c.a.Bind(lCheckStr)
	c.a.TESTQImm(amd64.RAX, -1<<31)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.TESTQImm(amd64.RCX, -1<<31)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RDI)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrKind), uint8(gcKindShortStr))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RCX, amd64.RSI, amd64.RDI)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrKind), uint8(gcKindShortStr))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.JMP(noEQ)

	c.a.Bind(lFloat)
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lMixedFI)
	c.a.CMPQImm(amd64.R9, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	lDoFPEq := c.a.NewLabel()
	c.a.Bind(lDoFPEq)
	c.emitFusedFPEq(ipc, w)

	// Mixed int (RAX) vs float (RCX): exact iff -2^53 <= i < 2^53.
	c.a.Bind(lMixedIF)
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQ(amd64.R10, amd64.RAX)
	c.a.SARQImm(amd64.R10, 53)
	c.a.ADDQImm(amd64.R10, 1)
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, c.cold(ipc))
	c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	c.a.JMP(lDoFPEq)

	// Mixed float (RAX) vs int (RCX): exact iff -2^53 <= i < 2^53.
	c.a.Bind(lMixedFI)
	c.a.MOVQ(amd64.R10, amd64.RCX)
	c.a.SARQImm(amd64.R10, 53)
	c.a.ADDQImm(amd64.R10, 1)
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, c.cold(ipc))
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.CVTSI2SDQ(amd64.XMM1, amd64.RCX)
	c.a.JMP(lDoFPEq)
}

func (c *x64Baseline) emitOrd(ipc int, w bytecode.Instruction, intCond amd64.Cond, strict bool) {
	c.loadReg(w.A(), amd64.RAX, amd64.R8)
	c.loadReg(w.B(), amd64.RCX, amd64.R9)
	lNotBothInt := c.a.NewLabel()
	c.a.MOVQ(amd64.R10, amd64.R8)
	c.a.ORQ(amd64.R10, amd64.R9)
	c.a.JCC(amd64.NE, lNotBothInt)
	c.a.CMPQ(amd64.RAX, amd64.RCX)
	c.emitFusedCond(ipc, w, intCond)

	c.a.Bind(lNotBothInt)
	// Fast path for mixed int/float within exact float64 integer range [-2^53, 2^53-1].
	c.a.CMPQImm(amd64.R10, int32(tagFloat))
	c.a.JCC(amd64.A, c.cold(ipc))
	lLhsF := c.a.NewLabel()
	lLhsReady := c.a.NewLabel()
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.NE, lLhsF)
	c.a.MOVQ(amd64.R10, amd64.RAX)
	c.a.SARQImm(amd64.R10, 53)
	c.a.ADDQImm(amd64.R10, 1)
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, c.cold(ipc))
	c.a.CVTSI2SDQ(amd64.XMM0, amd64.RAX)
	c.a.JMP(lLhsReady)
	c.a.Bind(lLhsF)
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.Bind(lLhsReady)

	lRhsF := c.a.NewLabel()
	lRhsReady := c.a.NewLabel()
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.NE, lRhsF)
	c.a.MOVQ(amd64.R10, amd64.RCX)
	c.a.SARQImm(amd64.R10, 53)
	c.a.ADDQImm(amd64.R10, 1)
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, c.cold(ipc))
	c.a.CVTSI2SDQ(amd64.XMM1, amd64.RCX)
	c.a.JMP(lRhsReady)
	c.a.Bind(lRhsF)
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	c.a.Bind(lRhsReady)
	// NaN-safe lhs < rhs <=> rhs > lhs (UCOMISD rhs, lhs -> A); lhs <= rhs <=> rhs >= lhs (AE)!
	c.a.UCOMISD(amd64.XMM1, amd64.XMM0)
	if strict {
		c.emitFusedCond(ipc, w, amd64.A)
	} else {
		c.emitFusedCond(ipc, w, amd64.AE)
	}
}

func (c *x64Baseline) emitEQK(ipc int, w bytecode.Instruction) {
	kc := c.bp.proto.Consts[w.B()]
	c.loadReg(w.A(), amd64.RAX, amd64.R8)
	switch kc.Kind {
	case bytecode.ConstNil:
		c.a.CMPQImm(amd64.R8, int32(tagNil))
		c.emitFusedCond(ipc, w, amd64.E)
	case bytecode.ConstFalse:
		c.a.CMPQImm(amd64.R8, int32(tagFalse))
		c.emitFusedCond(ipc, w, amd64.E)
	case bytecode.ConstTrue:
		c.a.CMPQImm(amd64.R8, int32(tagTrue))
		c.emitFusedCond(ipc, w, amd64.E)
	case bytecode.ConstInt:
		lFloat := c.a.NewLabel()
		c.a.TESTQ(amd64.R8, amd64.R8)
		c.a.JCC(amd64.NE, lFloat)
		c.a.MOVImm64(amd64.RCX, uint64(kc.Int))
		c.a.CMPQ(amd64.RAX, amd64.RCX)
		c.emitFusedCond(ipc, w, amd64.E)
		c.a.Bind(lFloat)
		c.a.CMPQImm(amd64.R8, int32(tagFloat))
		c.a.JCC(amd64.E, c.cold(ipc))
		c.emitFusedBool(ipc, w, false)
	case bytecode.ConstFloat:
		lNotFloat := c.a.NewLabel()
		c.a.CMPQImm(amd64.R8, int32(tagFloat))
		c.a.JCC(amd64.NE, lNotFloat)
		c.a.MOVQToX(amd64.XMM0, amd64.RAX)
		c.a.MOVImm64(amd64.RCX, math.Float64bits(kc.Float))
		c.a.MOVQToX(amd64.XMM1, amd64.RCX)
		c.emitFusedFPEq(ipc, w)
		c.a.Bind(lNotFloat)
		c.a.TESTQ(amd64.R8, amd64.R8)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.emitFusedBool(ipc, w, false)
	default:
		c.loadConst(w.B(), amd64.RCX, amd64.R9, amd64.RSI)
		lSameTag := c.a.NewLabel()
		c.a.CMPQ(amd64.R8, amd64.R9)
		c.a.JCC(amd64.E, lSameTag)
		c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.R8, -int32(tagFrozenString)))
		c.a.CMPQImm(amd64.R10, 1)
		c.a.JCC(amd64.BE, c.cold(ipc))
		c.emitFusedBool(ipc, w, false)
		c.a.Bind(lSameTag)
		lDiffBits := c.a.NewLabel()
		c.a.CMPQ(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.NE, lDiffBits)
		c.emitFusedBool(ipc, w, true)
		c.a.Bind(lDiffBits)
		c.a.CMPQImm(amd64.R8, int32(tagString))
		c.a.JCC(amd64.NE, c.cold(ipc))
		// Large-span strings (>32 KiB) are never short strings and must exit before small-slab deref.
		c.a.TESTQImm(amd64.RAX, -1<<31)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.TESTQImm(amd64.RCX, -1<<31)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RDI)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrKind), uint8(gcKindShortStr))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.emitResolveSmall(amd64.RCX, amd64.RSI, amd64.RDI)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrKind), uint8(gcKindShortStr))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.emitFusedBool(ipc, w, false)
	}
}

func (c *x64Baseline) emitEQI(ipc int, w bytecode.Instruction) {
	im := int32(w.SB())
	c.loadReg(w.A(), amd64.RAX, amd64.R8)
	lFloat := c.a.NewLabel()
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.NE, lFloat)
	c.a.CMPQImm(amd64.RAX, im)
	c.emitFusedCond(ipc, w, amd64.E)

	c.a.Bind(lFloat)
	lNonNum := c.a.NewLabel()
	c.a.CMPQImm(amd64.R8, int32(tagFloat))
	c.a.JCC(amd64.NE, lNonNum)
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.MOVImm64(amd64.RCX, math.Float64bits(float64(im)))
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	c.emitFusedFPEq(ipc, w)

	c.a.Bind(lNonNum)
	c.emitFusedBool(ipc, w, false)
}

func (c *x64Baseline) emitOrdI(ipc int, w bytecode.Instruction, intCond amd64.Cond, strict, greater bool) {
	im := int32(w.SB())
	c.loadReg(w.A(), amd64.RAX, amd64.R8)
	lFloat := c.a.NewLabel()
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.NE, lFloat)
	c.a.CMPQImm(amd64.RAX, im)
	c.emitFusedCond(ipc, w, intCond)

	c.a.Bind(lFloat)
	c.a.CMPQImm(amd64.R8, int32(tagFloat))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQToX(amd64.XMM0, amd64.RAX)
	c.a.MOVImm64(amd64.RCX, math.Float64bits(float64(im)))
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)
	if greater {
		c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
	} else {
		c.a.UCOMISD(amd64.XMM1, amd64.XMM0)
	}
	if strict {
		c.emitFusedCond(ipc, w, amd64.A)
	} else {
		c.emitFusedCond(ipc, w, amd64.AE)
	}
}

func (c *x64Baseline) emitTest(ipc int, w bytecode.Instruction) {
	c.a.MOVQLoad(amd64.RAX, c.regTag(w.A()))
	c.a.SUBQImm(amd64.RAX, int32(tagNil))
	c.a.CMPQImm(amd64.RAX, 1) // A => truthy
	c.emitFusedCond(ipc, w, amd64.A)
}

func (c *x64Baseline) emitTestSet(ipc int, w bytecode.Instruction) {
	if ipc+1 >= len(c.code) || c.code[ipc+1].Op() != bytecode.OP_JMP {
		c.a.JMP(c.cold(ipc))
		return
	}
	sj := c.code[ipc+1].SJ()
	jumpTarget := ipc + 2 + sj
	skipTarget := ipc + 2
	if jumpTarget < 0 || jumpTarget > len(c.code) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, -int32(tagNil)))
	c.a.CMPQImm(amd64.RCX, 1) // BE => falsy, A => truthy
	if w.K() {
		c.a.JCC(amd64.BE, c.pcLabels[skipTarget])
	} else {
		c.a.JCC(amd64.A, c.pcLabels[skipTarget])
	}
	c.storeReg(w.A(), amd64.RAX, amd64.RDX)
	c.emitJumpToPC(jumpTarget, sj < 0)
}

// --- Numeric FOR Loops ---

func (c *x64Baseline) emitForPrep(ipc int, w bytecode.Instruction) {
	a := w.A()
	skipTarget := ipc + 1 + w.Bx() + 1
	if skipTarget < 0 || skipTarget > len(c.code) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(a, amd64.R8, amd64.RAX)    // init
	c.loadReg(a+1, amd64.R9, amd64.RCX)  // lim
	c.loadReg(a+2, amd64.R10, amd64.RDX) // step
	c.a.ORQ(amd64.RAX, amd64.RCX)
	c.a.ORQ(amd64.RAX, amd64.RDX)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.TESTQ(amd64.R10, amd64.R10)
	c.a.JCC(amd64.E, c.cold(ipc))

	lNegStep := c.a.NewLabel()
	lStepNot1 := c.a.NewLabel()
	lStore := c.a.NewLabel()
	c.a.JCC(amd64.L, lNegStep)
	// step > 0
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.G, c.pcLabels[skipTarget])
	c.a.MOVQ(amd64.RAX, amd64.R9)
	c.a.SUBQ(amd64.RAX, amd64.R8)
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.NE, lStepNot1)
	c.a.JMP(lStore)
	c.a.Bind(lStepNot1)
	c.a.XORL(amd64.RDX, amd64.RDX)
	c.a.DIVQ(amd64.R10)
	c.a.JMP(lStore)

	c.a.Bind(lNegStep)
	// step < 0
	c.a.CMPQ(amd64.R8, amd64.R9)
	c.a.JCC(amd64.L, c.pcLabels[skipTarget])
	c.a.MOVQ(amd64.RAX, amd64.R8)
	c.a.SUBQ(amd64.RAX, amd64.R9)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R10, 1))
	c.a.NEGQ(amd64.RCX)
	c.a.ADDQImm(amd64.RCX, 1) // uint64(-(step+1)) + 1 (MinInt64-safe)
	c.a.XORL(amd64.RDX, amd64.RDX)
	c.a.DIVQ(amd64.RCX)

	c.a.Bind(lStore)
	c.storeRegTagImm(a, amd64.RAX, int32(tagInt))
	c.storeRegTagImm(a+1, amd64.R10, int32(tagInt))
	c.storeRegTagImm(a+2, amd64.R8, int32(tagInt))
}

func (c *x64Baseline) emitForLoop(ipc int, w bytecode.Instruction) {
	a := w.A()
	bodyTarget := ipc + 1 - w.Bx()
	if bodyTarget < 0 || bodyTarget >= len(c.code) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(a+1, amd64.RCX, amd64.R9) // step
	lFloat := c.a.NewLabel()
	lDone := c.pcLabels[ipc+1]
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.NE, lFloat)

	// Integer FORLOOP
	c.loadReg(a, amd64.RAX, amd64.R8)    // cnt
	c.loadReg(a+2, amd64.RDX, amd64.R10) // idx
	c.a.ORQ(amd64.R8, amd64.R10)
	c.a.JCC(amd64.NE, lDone)
	c.a.TESTQ(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lDone)
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.ADDQ(amd64.RDX, amd64.RCX)
	c.a.MOVQStore(c.regBits(a), amd64.RAX)
	c.a.MOVQStore(c.regBits(a+2), amd64.RDX)
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, c.poll(bodyTarget))
	if ref, ok := c.optByEnd[ipc]; ok {
		c.a.JMP(ref.resumeLbl)
	} else {
		c.a.JMP(c.pcLabels[bodyTarget])
	}

	// Float FORLOOP
	c.a.Bind(lFloat)
	c.a.CMPQImm(amd64.R9, int32(tagFloat))
	c.a.JCC(amd64.NE, lDone)
	c.a.CMPQMemImm(c.regTag(a), int32(tagFloat))
	c.a.JCC(amd64.NE, lDone)
	c.a.CMPQMemImm(c.regTag(a+2), int32(tagFloat))
	c.a.JCC(amd64.NE, lDone)
	c.a.MOVSDLoad(amd64.XMM0, c.regBits(a))   // lim
	c.a.MOVQToX(amd64.XMM1, amd64.RCX)        // step
	c.a.MOVSDLoad(amd64.XMM2, c.regBits(a+2)) // idx
	c.a.ADDSD(amd64.XMM2, amd64.XMM1)
	c.a.XORPD(amd64.XMM3, amd64.XMM3) // 0.0
	lNeg := c.a.NewLabel()
	lCont := c.a.NewLabel()
	c.a.UCOMISD(amd64.XMM1, amd64.XMM3) // step > 0 => A
	c.a.JCC(amd64.BE, lNeg)
	// step > 0: continue if idx <= lim <=> lim >= idx (AE)
	c.a.UCOMISD(amd64.XMM0, amd64.XMM2)
	c.a.JCC(amd64.AE, lCont)
	c.a.JMP(lDone)
	c.a.Bind(lNeg)
	// step <= 0: continue if idx >= lim (AE)
	c.a.UCOMISD(amd64.XMM2, amd64.XMM0)
	c.a.JCC(amd64.AE, lCont)
	c.a.JMP(lDone)
	c.a.Bind(lCont)
	c.a.MOVSDStore(c.regBits(a+2), amd64.XMM2)
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, c.poll(bodyTarget))
	c.a.JMP(c.pcLabels[bodyTarget])
}

// --- Table Array Indexing ---

// emitTableGetIdx fetches t[idx] (tblReg=RSI, idxReg=RDI) into R[a].
func (c *x64Baseline) emitTableGetIdx(ipc, a int) {
	const (
		tblReg = amd64.RSI
		idxReg = amd64.RDI
	)
	lOOB := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblReg, jitTblArrLen))
	c.a.CMPQ(idxReg, amd64.RCX)
	c.a.JCC(amd64.AE, lOOB)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblReg, jitTblArrRef))
	c.emitResolveFast(amd64.RCX, amd64.R8, amd64.R9) // R8 = arr base
	c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(tblReg, jitTblArrKind))

	lBool := c.a.NewLabel()
	lGen := c.a.NewLabel()

	// Dense numeric arrays share an eight-byte payload. Subtracting
	// arrInt maps their consecutive kinds to tagInt and tagFloat.
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R9, -int32(arrInt)))
	c.a.CMPQImm(amd64.RCX, int32(tagFloat))
	c.a.JCC(amd64.A, lBool)
	c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.R8, idxReg, 8, 0))
	c.storeReg(a, amd64.RAX, amd64.RCX)
	c.a.JMP(lDone)

	c.a.Bind(lBool)
	c.a.CMPLImm(amd64.R9, int32(arrBool))
	c.a.JCC(amd64.NE, lGen)
	c.a.MOVZXBL(amd64.RDX, amd64.Indexed(amd64.R8, idxReg, 1, 0))
	c.a.ADDQImm(amd64.RDX, int32(tagFalse))
	c.a.MOVQStoreImm32(c.regBits(a), 0)
	c.a.MOVQStore(c.regTag(a), amd64.RDX)
	c.a.JMP(lDone)

	c.a.Bind(lGen)
	c.a.CMPLImm(amd64.R9, int32(arrGeneric))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.SHLQImm(idxReg, 4)
	c.a.ADDQ(amd64.R8, idxReg)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, 0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, 8))
	lStoreGen := c.a.NewLabel()
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.NE, lStoreGen)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lStoreGen)
	c.storeReg(a, amd64.RAX, amd64.RDX)
	c.a.JMP(lDone)

	c.a.Bind(lOOB)
	lOOBNil := c.a.NewLabel()
	lOOBHash := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblReg, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, lOOBHash)
	c.a.Bind(lOOBNil)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQStoreImm32(c.regBits(a), 0)
	c.a.MOVQStoreImm32(c.regTag(a), int32(tagNil))
	c.a.Bind(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lOOBHash)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblReg, jitTblArrCap))
		c.a.CMPQ(idxReg, amd64.RCX)
		c.a.JCC(amd64.B, lOOBNil)
		c.a.LEAQ(amd64.RAX, amd64.BaseDisp(idxReg, 1))
		c.a.MOVImm32(amd64.RDI, jitDictOpGetTblHashInt)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.storeReg(a, amd64.RAX, amd64.RDX)
		c.a.JMP(lDone)
	})
}

func (c *x64Baseline) emitGetI(ipc int, w bytecode.Instruction) {
	key := w.C()
	if key == 0 {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
	c.a.MOVImm32(amd64.RDI, uint32(key-1))
	c.emitTableGetIdx(ipc, w.A())
}

func (c *x64Baseline) emitGetTable(ipc int, w bytecode.Instruction) {
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	lKeyOK := c.a.NewLabel()
	lFloatKey := c.a.NewLabel()
	c.loadReg(w.C(), amd64.RDI, amd64.RCX)
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.NE, lFloatKey)
	c.a.Bind(lKeyOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lFloatKey)
		c.a.CMPQImm(amd64.RCX, int32(tagFloat))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVQToX(amd64.XMM0, amd64.RDI)
		c.a.CVTTSD2SIQ(amd64.RDI, amd64.XMM0)
		c.a.CVTSI2SDQ(amd64.XMM1, amd64.RDI)
		c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
		c.a.JCC(amd64.P, c.cold(ipc))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.JMP(lKeyOK)
	})
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
	c.a.SUBQImm(amd64.RDI, 1)
	c.emitTableGetIdx(ipc, w.A())
}

// emitTableSetIdx stores (valBits=RAX, valTag=RDX) into t[idx] (tblReg=RSI, idxReg=RDI).
// emitTableSetIdx stores (valBits=RAX, valTag=RDX) into t[idx] (tblReg=RSI, idxReg=RDI).
// Hot path (idx < arrLen) falls straight through; OOB/append/sparse/arrEmpty uses one shared
// per-function helper (emitTblSetOOBHelper) to avoid bloating every OP_SETTABLE site.
func (c *x64Baseline) emitTableSetIdx(ipc int, allowAppend bool) {
	const (
		valBits = amd64.RAX
		valTag  = amd64.RDX
		tblReg  = amd64.RSI
		idxReg  = amd64.RDI
	)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblReg, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	c.a.JCC(amd64.NE, c.cold(ipc))

	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblReg, jitTblArrLen))
	c.a.CMPQ(idxReg, amd64.RCX)
	if !allowAppend {
		c.a.JCC(amd64.AE, c.cold(ipc))
		c.emitTableSetInBounds(ipc)
		return
	}
	lInBounds := c.a.NewLabel()
	lOOB := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.tblSetOOBSites = append(c.tblSetOOBSites, x64TblSetSite{
		oobLbl:      lOOB,
		inBoundsLbl: lInBounds,
		doneLbl:     lDone,
		coldLbl:     c.cold(ipc),
	})
	c.a.JCC(amd64.AE, lOOB)
	c.a.Bind(lInBounds)
	c.emitTableSetInBounds(ipc)
	c.a.Bind(lDone)
}

func (c *x64Baseline) emitTableSetInBounds(ipc int) {
	const (
		valBits = amd64.RAX
		valTag  = amd64.RDX
		tblReg  = amd64.RSI
		idxReg  = amd64.RDI
	)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(tblReg, jitTblArrRef))
	c.emitResolveFast(amd64.RCX, amd64.R8, amd64.R9) // R8 = arr base
	c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(tblReg, jitTblArrKind))

	lBool := c.a.NewLabel()
	lGen := c.a.NewLabel()
	lDone := c.a.NewLabel()

	// Dense numeric arrays share an eight-byte payload. Subtracting
	// arrInt maps their consecutive kinds to tagInt and tagFloat.
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R9, -int32(arrInt)))
	c.a.CMPQImm(amd64.RCX, int32(tagFloat))
	c.a.JCC(amd64.A, lBool)
	c.a.CMPQ(valTag, amd64.RCX)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQStore(amd64.Indexed(amd64.R8, idxReg, 8, 0), valBits)
	c.a.JMP(lDone)

	c.a.Bind(lBool)
	c.a.CMPLImm(amd64.R9, int32(arrBool))
	c.a.JCC(amd64.NE, lGen)
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFalse)))
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, c.cold(ipc))
	c.a.MOVBStore(amd64.Indexed(amd64.R8, idxReg, 1, 0), amd64.R10)
	c.a.JMP(lDone)

	c.a.Bind(lGen)
	c.a.CMPLImm(amd64.R9, int32(arrGeneric))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.SHLQImm(idxReg, 4)
	c.a.ADDQ(amd64.R8, idxReg)
	lMetaOK := c.a.NewLabel()
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, jitValTag), int32(tagNil))
	c.a.JCC(amd64.NE, lMetaOK)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lMetaOK)
	lGenNil := c.a.NewLabel()
	c.a.CMPQImm(valTag, int32(tagNil))
	c.a.JCC(amd64.E, lGenNil)
	lBarrierOK := c.a.NewLabel()
	lDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R10, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lBarrierOK)
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblMark))
	c.a.TESTQImm(amd64.R10, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lDoBar)
	c.a.Bind(lBarrierOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, 0), valBits)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, 8), valTag)
	c.a.Bind(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lGenNil)
		c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblFlags))
		c.a.ORQImm(amd64.R10, 1<<jitTblFlagMayHaveNilBit)
		c.a.MOVBStore(amd64.BaseDisp(tblReg, jitTblFlags), amd64.R10)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, 0), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, 8), int32(tagNil))
		c.a.JMP(lDone)
		c.a.Bind(lDoBar)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.R8)
		c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56))
		c.a.JMP(lBarrierOK)
	})
}

// emitTblSetOOBHelper handles sparse in-cap arrGeneric fill, exact-append, and arrEmpty
// idx==0 raw allocation (arrInt, arrFloat, arrBool, arrGeneric) once per function.
// Inputs:  RAX=valBits, RDX=valTag, RSI=*Table, RDI=idx, RCX=arrLen.
// Outputs: RCX=0 (done), RCX=1 (proceed to in-bounds store, RAX/RDX/RSI/RDI intact), RCX=2 (cold).
func (c *x64Baseline) emitTblSetOOBHelper() {
	const (
		valBits = amd64.RAX
		valTag  = amd64.RDX
		tblReg  = amd64.RSI
		idxReg  = amd64.RDI
	)
	lCold := c.a.NewLabel()
	lRetInBounds := c.a.NewLabel()
	lRetDone := c.a.NewLabel()
	lSparse := c.a.NewLabel()
	lExactAppend := c.a.NewLabel()

	c.a.Bind(c.tblSetOOB)
	c.a.CMPQ(idxReg, amd64.RCX)
	c.a.JCC(amd64.NE, lSparse)
	c.a.JMP(lExactAppend)

	c.a.Bind(lSparse)
	lHashSetInt := c.a.NewLabel()
	lSparseInCap := c.a.NewLabel()
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(tblReg, jitTblArrCap))
	c.a.CMPQ(idxReg, amd64.R8)
	c.a.JCC(amd64.B, lSparseInCap)
	c.a.MOVZXBL(amd64.R8, amd64.BaseDisp(tblReg, jitTblFlags))
	c.a.TESTQImm(amd64.R8, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, lHashSetInt)
	c.a.JMP(lCold)
	c.a.Bind(lSparseInCap)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPBMemImm(amd64.BaseDisp(tblReg, jitTblArrKind), uint8(arrGeneric))
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPQImm(valTag, int32(tagNil))
	c.a.JCC(amd64.E, lCold)
	lSpBarrierOK := c.a.NewLabel()
	lSpDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R10, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lSpBarrierOK)
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblMark))
	c.a.TESTQImm(amd64.R10, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lSpDoBar)
	c.a.Bind(lSpBarrierOK)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(tblReg, jitTblArrRef))
	c.emitResolveFast(amd64.R8, amd64.R8, amd64.R9)
	c.a.MOVQ(amd64.R9, amd64.RCX)
	c.a.SHLQImm(amd64.R9, 4)
	c.a.ADDQ(amd64.R8, amd64.R9)
	c.a.MOVQ(amd64.R10, idxReg)
	c.a.SUBQ(amd64.R10, amd64.RCX)
	lSpFill := c.a.NewLabel()
	c.a.Bind(lSpFill)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, 8), int32(tagNil))
	c.a.ADDQImm(amd64.R8, 16)
	c.a.SUBQImm(amd64.R10, 1)
	c.a.JCC(amd64.NE, lSpFill)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxReg, 1))
	c.a.MOVLStore(amd64.BaseDisp(tblReg, jitTblArrLen), amd64.RCX)
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblFlags))
	c.a.ORQImm(amd64.R10, 1<<jitTblFlagMayHaveNilBit)
	c.a.MOVBStore(amd64.BaseDisp(tblReg, jitTblFlags), amd64.R10)
	// A sparse generic write ends the table.create auto-specialization window.
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblExtraFlags))
	c.a.ANDLImm(amd64.R10, ^int32(1<<jitTblExtraAutoSpecBit))
	c.a.MOVBStore(amd64.BaseDisp(tblReg, jitTblExtraFlags), amd64.R10)
	c.a.JMP(lRetInBounds)

	c.a.Bind(lExactAppend)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(tblReg, jitTblArrCap))
	c.a.CMPQ(amd64.RCX, amd64.R8)
	lCheckEmpty := c.a.NewLabel()
	lExactHaveCap := c.a.NewLabel()
	c.a.JCC(amd64.B, lExactHaveCap)
	c.a.JMP(lCheckEmpty)

	c.a.Bind(lCheckEmpty)
	c.a.MOVZXBL(amd64.R8, amd64.BaseDisp(tblReg, jitTblFlags))
	c.a.TESTQImm(amd64.R8, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, lHashSetInt)
	lGrowArr := c.a.NewLabel()
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.NE, lGrowArr)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPBMemImm(amd64.BaseDisp(tblReg, jitTblArrKind), uint8(arrEmpty))
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPQImm(valTag, int32(tagNil))
	c.a.JCC(amd64.E, lCold)
	lEmpBarOK := c.a.NewLabel()
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R10, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lEmpBarOK)
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblMark))
	c.a.TESTQImm(amd64.R10, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lCold)
	c.a.Bind(lEmpBarOK)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lCold)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.SUBQImm(amd64.R10, 64)
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, lCold)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), valBits)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), valTag)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), tblReg)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblReg, jitTblSlotsLen))
	c.a.MOVQ(tblReg, amd64.R9) // RSI = arenaPtr, R8 = collectorPtr
	lEmpCap4 := c.a.NewLabel()
	lEmpCap1Num := c.a.NewLabel()
	lEmpCap1Gen := c.a.NewLabel()
	lEmpCap4Bool := c.a.NewLabel()
	lEmpCap4Num := c.a.NewLabel()
	lEmpCap4Gen := c.a.NewLabel()
	lEmpStore := c.a.NewLabel()
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.NE, lEmpCap4)
	c.a.TESTQ(valTag, valTag)
	c.a.JCC(amd64.E, lEmpCap1Num)
	c.a.CMPQImm(valTag, int32(tagFloat))
	c.a.JCC(amd64.E, lEmpCap1Num)
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFalse)))
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.BE, lEmpCap1Num)
	c.a.JMP(lEmpCap1Gen)
	c.a.Bind(lEmpCap4)
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFalse)))
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.BE, lEmpCap4Bool)
	c.a.TESTQ(valTag, valTag)
	c.a.JCC(amd64.E, lEmpCap4Num)
	c.a.CMPQImm(valTag, int32(tagFloat))
	c.a.JCC(amd64.E, lEmpCap4Num)
	c.a.JMP(lEmpCap4Gen)

	cls8, need8, w8, wi8 := arena.ClassInfo(8)
	cls16, need16, w16, wi16 := arena.ClassInfo(16)
	cls32, need32, w32, wi32 := arena.ClassInfo(32)
	cls64, need64, w64, wi64 := arena.ClassInfo(64)

	c.a.Bind(lEmpCap1Num)
	c.emitRawAllocInline(lCold, cls8, need8, w8, wi8)
	c.a.MOVImm32(amd64.RCX, 1)
	c.a.JMP(lEmpStore)
	c.a.Bind(lEmpCap4Bool)
	c.emitRawAllocInline(lCold, cls8, need8, w8, wi8)
	c.a.MOVImm32(amd64.RCX, 4)
	c.a.JMP(lEmpStore)
	c.a.Bind(lEmpCap1Gen)
	c.emitRawAllocInline(lCold, cls16, need16, w16, wi16)
	c.a.MOVImm32(amd64.RCX, 1)
	c.a.JMP(lEmpStore)
	c.a.Bind(lEmpCap4Num)
	c.emitRawAllocInline(lCold, cls32, need32, w32, wi32)
	c.a.MOVImm32(amd64.RCX, 4)
	c.a.JMP(lEmpStore)
	c.a.Bind(lEmpCap4Gen)
	c.emitRawAllocInline(lCold, cls64, need64, w64, wi64)
	c.a.MOVImm32(amd64.RCX, 4)

	c.a.Bind(lEmpStore)
	c.a.MOVQLoad(tblReg, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0)) // valBits
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8)) // valTag
	c.a.MOVLStore(amd64.BaseDisp(tblReg, jitTblArrRef), amd64.RAX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(tblReg, jitTblArrLen), 1)
	c.a.MOVLStore(amd64.BaseDisp(tblReg, jitTblArrCap), amd64.RCX)
	lEmpStoreF := c.a.NewLabel()
	lEmpStoreB := c.a.NewLabel()
	lEmpStoreG := c.a.NewLabel()
	c.a.TESTQ(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lEmpStoreF)
	c.a.MOVBStoreImm8(amd64.BaseDisp(tblReg, jitTblArrKind), uint8(arrInt))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.R8)
	c.a.JMP(lRetDone)
	c.a.Bind(lEmpStoreF)
	c.a.CMPQImm(amd64.RDX, int32(tagFloat))
	c.a.JCC(amd64.NE, lEmpStoreB)
	c.a.MOVBStoreImm8(amd64.BaseDisp(tblReg, jitTblArrKind), uint8(arrFloat))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.R8)
	c.a.JMP(lRetDone)
	c.a.Bind(lEmpStoreB)
	c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.RDX, -int32(tagFalse)))
	c.a.CMPQImm(amd64.R9, 1)
	c.a.JCC(amd64.A, lEmpStoreG)
	c.a.MOVBStoreImm8(amd64.BaseDisp(tblReg, jitTblArrKind), uint8(arrBool))
	c.a.MOVBStore(amd64.BaseDisp(amd64.R10, 0), amd64.R9)
	c.a.JMP(lRetDone)
	c.a.Bind(lEmpStoreG)
	c.a.MOVBStoreImm8(amd64.BaseDisp(tblReg, jitTblArrKind), uint8(arrGeneric))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.R8)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.CMPLImm(amd64.RCX, 4)
	c.a.JCC(amd64.NE, lRetDone)
	for off := int32(16); off < 64; off += 16 {
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off+8), int32(tagNil))
	}
	c.a.JMP(lRetDone)

	c.a.Bind(lExactHaveCap)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(tblReg, jitTblArrKind))
	lAppFloat := c.a.NewLabel()
	lAppBool := c.a.NewLabel()
	lAppGen := c.a.NewLabel()
	lAppOK := c.a.NewLabel()
	c.a.CMPLImm(amd64.R9, int32(arrInt))
	c.a.JCC(amd64.NE, lAppFloat)
	c.a.TESTQ(valTag, valTag)
	c.a.JCC(amd64.NE, lCold)
	c.a.JMP(lAppOK)
	c.a.Bind(lAppFloat)
	c.a.CMPLImm(amd64.R9, int32(arrFloat))
	c.a.JCC(amd64.NE, lAppBool)
	c.a.CMPQImm(valTag, int32(tagFloat))
	c.a.JCC(amd64.NE, lCold)
	c.a.JMP(lAppOK)
	c.a.Bind(lAppBool)
	c.a.CMPLImm(amd64.R9, int32(arrBool))
	c.a.JCC(amd64.NE, lAppGen)
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFalse)))
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, lCold)
	c.a.JMP(lAppOK)
	c.a.Bind(lAppGen)
	c.a.CMPLImm(amd64.R9, int32(arrGeneric))
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPQImm(valTag, int32(tagNil))
	c.a.JCC(amd64.E, lCold)
	// table.create auto-spec pending: let the cold path specialize the empty array.
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblExtraFlags))
	c.a.TESTQImm(amd64.R10, 1<<jitTblExtraAutoSpecBit)
	c.a.JCC(amd64.NE, lCold)
	lAppGenBarrierOK := c.a.NewLabel()
	lAppGenDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R10, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lAppGenBarrierOK)
	c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(tblReg, jitTblMark))
	c.a.TESTQImm(amd64.R10, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lAppGenDoBar)
	c.a.Bind(lAppGenBarrierOK)
	c.a.Bind(lAppOK)
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVLStore(amd64.BaseDisp(tblReg, jitTblArrLen), amd64.RCX)

	c.a.Bind(lRetInBounds)
	c.a.MOVImm32(amd64.RCX, 1)
	c.a.RET()
	c.a.Bind(lRetDone)
	c.a.XORL(amd64.RCX, amd64.RCX)
	c.a.RET()
	c.a.Bind(lCold)
	c.a.MOVImm32(amd64.RCX, 2)
	c.a.RET()

	// lHashSetInt: exact int-key hash update & Brent insert when hasHash() && idx >= arrCap && !isProto.
	// optSpill slots: 0=valBits, 8=valTag, 16=tblPtr, 24=key, 32=thashPtr, 40=mp, 48=freeIdx.
	c.a.Bind(lHashSetInt)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), valBits)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), valTag)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), tblReg)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(idxReg, 1))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24), amd64.RCX)

	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(tblReg, jitTblStorageRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lCold)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lCold)
	c.emitResolveSmall(amd64.R8, amd64.R9, amd64.RCX) // R9 = *tableHash
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32), amd64.R9)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R9, jitThashNodesRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lCold)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThashLsize))
	c.a.MOVImm32(amd64.R9, 1)
	c.a.SHLQCL(amd64.R9)
	c.a.SUBQImm(amd64.R9, 1)                        // R9 = mask
	c.emitResolveFast(amd64.R8, amd64.R8, amd64.RCX) // R8 = &nodes[0]

	// mp = uint64(key) % uint64(mask | 1)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.a.XORL(amd64.RDX, amd64.RDX)
	c.a.MOVQ(amd64.R11, amd64.R9)
	c.a.ORQImm(amd64.R11, 1)
	c.a.DIVQ(amd64.R11) // RDX = mp
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40), amd64.RDX)
	c.a.MOVQ(amd64.RDI, amd64.RDX)
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24)) // RSI = key

	lHSWalk := c.a.NewLabel()
	lHSNext := c.a.NewLabel()
	lHSFound := c.a.NewLabel()
	lHSAbsent := c.a.NewLabel()
	c.a.Bind(lHSWalk)
	c.a.CMPQ(amd64.RDI, amd64.R9)
	c.a.JCC(amd64.A, lCold)
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.RDI, amd64.RDI, 4, 0))
	c.a.SHLQImm(amd64.R10, 3)
	c.a.ADDQ(amd64.R10, amd64.R8)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagInt))
	c.a.JCC(amd64.NE, lHSNext)
	c.a.CMPQMem(amd64.RSI, amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValBits))
	c.a.JCC(amd64.E, lHSFound)
	c.a.Bind(lHSNext)
	c.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.R10, jitHNodeNext))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lHSAbsent)
	c.a.ADDQ(amd64.RDI, amd64.RCX)
	c.a.JMP(lHSWalk)

	c.a.Bind(lHSFound)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8)) // valTag
	lHSFoundNonNil := c.a.NewLabel()
	lHSTombstone := c.a.NewLabel()
	// A matching key with a nil value is absent for __newindex, even on revival.
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag), int32(tagNil))
	c.a.JCC(amd64.E, lHSTombstone)
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.NE, lHSFoundNonNil)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValBits), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag), int32(tagNil))
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxNextDictGenPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, 0))
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, 0), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThashDictGen), amd64.RCX)
	c.a.JMP(lRetDone)
	c.a.Bind(lHSTombstone)
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.E, lRetDone)
	c.a.Bind(lHSFoundNonNil)
	lHSBarOK := c.a.NewLabel()
	lHSDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.RCX, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lHSBarOK)
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RCX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lHSDoBar)
	c.a.Bind(lHSBarOK)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValBits), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag), amd64.RDX)
	c.a.JMP(lRetDone)

	c.a.Bind(lHSAbsent)
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.E, lRetDone)
	lHSInsBarOK := c.a.NewLabel()
	lHSInsDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.RCX, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lHSInsBarOK)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RCX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lHSInsDoBar)
	c.a.Bind(lHSInsBarOK)

	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40)) // mp
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.RDI, amd64.RDI, 4, 0))
	c.a.SHLQImm(amd64.R10, 3)
	c.a.ADDQ(amd64.R10, amd64.R8) // R10 = &nodes[mp]
	lHSCollide := c.a.NewLabel()
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag), int32(tagNil))
	c.a.JCC(amd64.NE, lHSCollide)
	// Empty or tombstone at mp.
	lHSNoBump := c.a.NewLabel()
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagNil))
	c.a.JCC(amd64.E, lHSNoBump)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxNextDictGenPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, 0))
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, 0), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R11, jitThashDictGen), amd64.RCX)
	c.a.Bind(lHSNoBump)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValBits), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagInt))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValBits), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag), amd64.RDX)
	c.a.JMP(lRetDone)

	// Brent collision: only handle int colliding key inline (non-int goes cold).
	c.a.Bind(lHSCollide)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagInt))
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32)) // RSI = *tableHash
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitThashLastfree))
	lHSFreeLoop := c.a.NewLabel()
	lHSNoFree := c.a.NewLabel()
	c.a.Bind(lHSFreeLoop)
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lHSNoFree)
	c.a.SUBLImm(amd64.RCX, 1)
	c.a.LEAQ(amd64.R11, amd64.Indexed(amd64.RCX, amd64.RCX, 4, 0))
	c.a.SHLQImm(amd64.R11, 3)
	c.a.ADDQ(amd64.R11, amd64.R8)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R11, jitHNodeKey+jitValTag), int32(tagNil))
	c.a.JCC(amd64.NE, lHSFreeLoop)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitThashLastfree), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48), amd64.RCX) // f

	// othern = uint64(nodes[mp].key.bits) % uint64(mask | 1)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValBits))
	c.a.XORL(amd64.RDX, amd64.RDX)
	c.a.MOVQ(amd64.RDI, amd64.R9)
	c.a.ORQImm(amd64.RDI, 1)
	c.a.DIVQ(amd64.RDI) // RDX = othern
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40)) // mp
	lHSReloc := c.a.NewLabel()
	c.a.CMPQ(amd64.RDX, amd64.RDI)
	c.a.JCC(amd64.NE, lHSReloc)

	// othern == mp: chain free slot f right after mp.
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48)) // f
	c.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.R10, jitHNodeNext))
	lHSNoNext := c.a.NewLabel()
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lHSNoNext)
	c.a.ADDQ(amd64.RCX, amd64.RDI)
	c.a.SUBQ(amd64.RCX, amd64.R9)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R11, jitHNodeNext), amd64.RCX)
	c.a.Bind(lHSNoNext)
	c.a.MOVQ(amd64.RCX, amd64.R9)
	c.a.SUBQ(amd64.RCX, amd64.RDI)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitHNodeNext), amd64.RCX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R11, jitHNodeKey+jitValBits), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, jitHNodeKey+jitValTag), int32(tagInt))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R11, jitHNodeVal+jitValBits), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R11, jitHNodeVal+jitValTag), amd64.RDX)
	c.a.JMP(lRetDone)

	// othern != mp: relocate nodes[mp] -> nodes[f] and place new key at mp.
	c.a.Bind(lHSReloc)
	lHSRelocWalk := c.a.NewLabel()
	lHSRelocFound := c.a.NewLabel()
	c.a.Bind(lHSRelocWalk)
	c.a.LEAQ(amd64.RAX, amd64.Indexed(amd64.RDX, amd64.RDX, 4, 0))
	c.a.SHLQImm(amd64.RAX, 3)
	c.a.ADDQ(amd64.RAX, amd64.R8)
	c.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitHNodeNext))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lCold)
	c.a.ADDQ(amd64.RCX, amd64.RDX)
	c.a.CMPQ(amd64.RCX, amd64.RDI)
	c.a.JCC(amd64.E, lHSRelocFound)
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.JMP(lHSRelocWalk)
	c.a.Bind(lHSRelocFound)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48)) // f
	c.a.MOVQ(amd64.RCX, amd64.R9)
	c.a.SUBQ(amd64.RCX, amd64.RDX)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RAX, jitHNodeNext), amd64.RCX)
	for off := int32(0); off < jitHNodeSize; off += 8 {
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, off))
		c.a.MOVQStore(amd64.BaseDisp(amd64.R11, off), amd64.RCX)
	}
	lHSRelocNoNext := c.a.NewLabel()
	c.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.R10, jitHNodeNext))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lHSRelocNoNext)
	c.a.ADDQ(amd64.RCX, amd64.RDI)
	c.a.SUBQ(amd64.RCX, amd64.R9)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R11, jitHNodeNext), amd64.RCX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitHNodeNext), 0)
	c.a.Bind(lHSRelocNoNext)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValBits), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagInt))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValBits), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag), amd64.RDX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxNextDictGenPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RAX, 0))
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, 0), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, jitThashDictGen), amd64.RCX)
	c.a.JMP(lRetDone)

	c.a.Bind(lHSNoFree)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.RSI, jitThashLastfree), 0)
	c.a.JMP(lCold)

	c.a.Bind(lSpDoBar)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64), amd64.RDI)
	c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
	c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
	c.a.CALLReg(amd64.R11)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64))
	c.a.JMP(lSpBarrierOK)

	c.a.Bind(lAppGenDoBar)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64), amd64.RDI)
	c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
	c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
	c.a.CALLReg(amd64.R11)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64))
	c.a.JMP(lAppGenBarrierOK)

	c.a.Bind(lHSDoBar)
	c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
	c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
	c.a.CALLReg(amd64.R11)
	c.a.JMP(lHSBarOK)

	c.a.Bind(lHSInsDoBar)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.R8)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64), amd64.R9)
	c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
	c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
	c.a.CALLReg(amd64.R11)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56))
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.JMP(lHSInsBarOK)

	// lGrowArr: inline exact-append 2x slab growth for arrInt/arrFloat/arrBool/arrGeneric
	// when oldBytes in {16,32,64,128,256,512,1024} (newBytes <= 2048).
	// Entry: RAX=valBits, RDX=valTag, RSI=*Table, RDI=idx (==arrLen==arrCap>0).
	c.a.Bind(lGrowArr)
	c.a.CMPLMemImm(amd64.BaseDisp(tblReg, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(tblReg, jitTblArrKind))
	lGAFloat := c.a.NewLabel()
	lGABool := c.a.NewLabel()
	lGAGen := c.a.NewLabel()
	lGATypeOK := c.a.NewLabel()
	c.a.CMPLImm(amd64.R9, int32(arrInt))
	c.a.JCC(amd64.NE, lGAFloat)
	c.a.TESTQ(valTag, valTag)
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVQ(amd64.R11, idxReg)
	c.a.SHLQImm(amd64.R11, 3)
	c.a.JMP(lGATypeOK)
	c.a.Bind(lGAFloat)
	c.a.CMPLImm(amd64.R9, int32(arrFloat))
	c.a.JCC(amd64.NE, lGABool)
	c.a.CMPQImm(valTag, int32(tagFloat))
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVQ(amd64.R11, idxReg)
	c.a.SHLQImm(amd64.R11, 3)
	c.a.JMP(lGATypeOK)
	c.a.Bind(lGABool)
	c.a.CMPLImm(amd64.R9, int32(arrBool))
	c.a.JCC(amd64.NE, lGAGen)
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(valTag, -int32(tagFalse)))
	c.a.CMPQImm(amd64.R10, 1)
	c.a.JCC(amd64.A, lCold)
	c.a.MOVQ(amd64.R11, idxReg)
	c.a.JMP(lGATypeOK)
	c.a.Bind(lGAGen)
	c.a.CMPLImm(amd64.R9, int32(arrGeneric))
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPQImm(valTag, int32(tagNil))
	c.a.JCC(amd64.E, lCold)
	c.a.MOVQ(amd64.R11, idxReg)
	c.a.SHLQImm(amd64.R11, 4)

	c.a.Bind(lGATypeOK)
	// Inline arrays must spill via Go's growTableArr rather than freeing t.self+6.
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(tblReg, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblExtraInlineArrBit)
	c.a.JCC(amd64.NE, lCold)
	// R11 = oldBytes; check oldRef non-null and small.
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(tblReg, jitTblArrRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lCold)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lCold)

	// Persist inputs across alloc/free.
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), valBits)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), valTag)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), tblReg)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24), idxReg)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32), amd64.R8)  // oldRef
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40), amd64.R11) // oldBytes
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.R9)  // arrKind

	// Compute oldMeta pointer in R10 and verify inAvail != 0 && liveCount > 1.
	c.a.MOVL(amd64.RCX, amd64.R8)
	c.a.SHRLImm(amd64.RCX, jitArenaWordBits)
	c.a.IMULQImm(amd64.R10, amd64.RCX, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, arena.JITOffMetaInAvail), 0)
	c.a.JCC(amd64.E, lCold)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaLiveCount))
	c.a.CMPLImm(amd64.RCX, 1)
	c.a.JCC(amd64.BE, lCold)

	// Check GC debt budget for newBytes = oldBytes * 2 before allocating.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.SUBQ(amd64.RCX, amd64.R11)
	c.a.SUBQ(amd64.RCX, amd64.R11)
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, lCold)

	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr)) // RSI = arenaPtr, R8 = collectorPtr
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaClass))
	lGAAfterAlloc := c.a.NewLabel()
	growSizes := []int{16, 32, 64, 128, 256, 512, 1024}
	for _, sz := range growSizes {
		oldCls, oldNeed, _, oldWordsInv := arena.ClassInfo(sz)
		newCls, newNeed, newWords, newWordsInv := arena.ClassInfo(sz * 2)
		if oldNeed != sz || newNeed != sz*2 {
			continue
		}
		lNextSz := c.a.NewLabel()
		c.a.CMPLImm(amd64.R11, int32(sz))
		c.a.JCC(amd64.NE, lNextSz)
		c.a.CMPLImm(amd64.RDX, int32(oldCls))
		c.a.JCC(amd64.NE, lCold)
		c.a.MOVImm32(amd64.RCX, oldWordsInv)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48), amd64.RCX)
		c.emitRawAllocInline(lCold, newCls, newNeed, newWords, newWordsInv) // RAX=newRef, R10=newPtr
		c.a.JMP(lGAAfterAlloc)
		c.a.Bind(lNextSz)
	}
	c.a.JMP(lCold)

	c.a.Bind(lGAAfterAlloc)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64), amd64.RAX) // newRef
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+72), amd64.R10) // newPtr

	// Copy oldBytes (always >= 16 and multiple of 8) from oldPtr to newPtr.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32)) // oldRef
	c.emitResolveSmall(amd64.R8, amd64.RSI, amd64.RCX)                  // RSI = oldPtr
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40))  // oldBytes
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 3)
	c.a.MOVQ(amd64.RDI, amd64.R10) // RDI = dst cursor
	c.a.MOVQ(amd64.R9, amd64.RSI)  // R9 = src cursor
	lGACopy := c.a.NewLabel()
	c.a.Bind(lGACopy)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R9, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.R11)
	c.a.ADDQImm(amd64.R9, 8)
	c.a.ADDQImm(amd64.RDI, 8)
	c.a.SUBQImm(amd64.RDX, 1)
	c.a.JCC(amd64.NE, lGACopy)

	// Free oldRef back into oldMeta.freeHead (guaranteed inAvail!=0 && liveCount>1).
	c.a.MOVL(amd64.RAX, amd64.R8)
	c.a.SHRLImm(amd64.RAX, jitArenaWordBits)
	c.a.IMULQImm(amd64.RDI, amd64.RAX, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	c.a.MOVL(amd64.RDX, amd64.R8)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48)) // oldWordsInv
	c.a.IMULQ(amd64.RDX, amd64.R11)
	c.a.SHRQImm(amd64.RDX, 32)
	c.a.MOVQ(amd64.R9, amd64.RDX)
	c.a.SHRQImm(amd64.R9, 6)
	c.a.ANDLImm(amd64.RDX, 63)
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.NOTQ(amd64.R11)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RDX, amd64.Indexed(amd64.RAX, amd64.R9, 8, 0))
	c.a.ANDQ(amd64.RDX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.RAX, amd64.R9, 8, 0), amd64.RDX)
	c.a.MOVZXWL(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.SUBLImm(amd64.RAX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RAX)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.R8)

	// Update Arena, Ledger, Collector accounting for freed oldBytes.
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40)) // oldBytes
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffArenaAllocBytes))
	c.a.SUBQ(amd64.RAX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffArenaAllocBytes), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffArenaLiveObjects))
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffArenaLiveObjects), amd64.RAX)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxLedgerPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive))
	c.a.SUBQ(amd64.RAX, amd64.RCX)
	lGALiveOK := c.a.NewLabel()
	c.a.JCC(amd64.AE, lGALiveOK)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.Bind(lGALiveOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive), amd64.RAX)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffCollectorDebt))
	c.a.SUBQ(amd64.RAX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffCollectorDebt), amd64.RAX)

	// Write new element at idx, update Table header, and run BarrierBack if needed.
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16)) // tblPtr
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24)) // idx
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))  // valBits
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))  // valTag
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+72)) // newPtr
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56))  // arrKind
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64))  // newRef
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblArrRef), amd64.R8)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDI, 1))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblArrLen), amd64.RCX)
	c.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RDI, amd64.RDI, 1, 0)) // newCap = idx * 2
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblArrCap), amd64.RCX)
	lGAStBool := c.a.NewLabel()
	lGAStGen := c.a.NewLabel()
	c.a.CMPLImm(amd64.R9, int32(arrBool))
	c.a.JCC(amd64.E, lGAStBool)
	c.a.CMPLImm(amd64.R9, int32(arrGeneric))
	c.a.JCC(amd64.E, lGAStGen)
	c.a.MOVQStore(amd64.Indexed(amd64.R10, amd64.RDI, 8, 0), amd64.RAX)
	c.a.JMP(lRetDone)
	c.a.Bind(lGAStBool)
	c.a.SUBQImm(amd64.RDX, int32(tagFalse))
	c.a.MOVBStore(amd64.Indexed(amd64.R10, amd64.RDI, 1, 0), amd64.RDX)
	c.a.JMP(lRetDone)
	c.a.Bind(lGAStGen)
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQ(amd64.R10, amd64.RDI)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.RCX, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lRetDone)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RCX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.E, lRetDone)
	c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
	c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
	c.a.CALLReg(amd64.R11)
	c.a.JMP(lRetDone)
}

func (c *x64Baseline) emitSetI(ipc int, w bytecode.Instruction) {
	key := w.B()
	if key == 0 {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(w.A(), amd64.R8, amd64.R9)
	c.a.CMPQImm(amd64.R9, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.R8, amd64.RSI, amd64.RCX)
	c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
	c.a.MOVImm32(amd64.RDI, uint32(key-1))
	c.emitTableSetIdx(ipc, false)
}

func (c *x64Baseline) emitSetTable(ipc int, w bytecode.Instruction) {
	c.loadReg(w.A(), amd64.R8, amd64.R9)
	c.a.CMPQImm(amd64.R9, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	lKeyOK := c.a.NewLabel()
	lFloatKey := c.a.NewLabel()
	c.loadReg(w.B(), amd64.RDI, amd64.RCX)
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.NE, lFloatKey)
	c.a.Bind(lKeyOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lFloatKey)
		c.a.CMPQImm(amd64.RCX, int32(tagFloat))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVQToX(amd64.XMM0, amd64.RDI)
		c.a.CVTTSD2SIQ(amd64.RDI, amd64.XMM0)
		c.a.CVTSI2SDQ(amd64.XMM1, amd64.RDI)
		c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
		c.a.JCC(amd64.P, c.cold(ipc))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.JMP(lKeyOK)
	})
	c.emitResolveSmall(amd64.R8, amd64.RSI, amd64.RCX)
	c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
	c.a.SUBQImm(amd64.RDI, 1)
	c.emitTableSetIdx(ipc, true)
}

func (c *x64Baseline) emitSetList(ipc int, w bytecode.Instruction) {
	n := w.VB()
	if n <= 0 || w.K() {
		c.a.JMP(c.cold(ipc))
		return
	}
	a := w.A()
	last := w.VC()
	if a+n >= int(c.bp.maxStack) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(a, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagHashBit))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrKind), uint8(arrGeneric))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblArrCap))
	c.a.CMPLImm(amd64.RDX, int32(last+n))
	c.a.JCC(amd64.B, c.cold(ipc))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
	if last > 0 {
		c.a.CMPLImm(amd64.R9, int32(last))
		c.a.JCC(amd64.B, c.cold(ipc))
	}
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RDX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, c.cold(ipc))

	// Resolve arrRef -> R8, advance to &arr[last].
	c.emitResolveFast(amd64.RCX, amd64.R8, amd64.RDX)
	if last > 0 {
		c.a.ADDQImm(amd64.R8, int32(last*16))
	}
	// A dense, complete first batch of floats can be written unboxed in
	// the existing generic backing store, as in specializeEmptyGeneric.
	// Leave the generic path untouched unless all tags have been checked.
	end := c.a.NewLabel()
	if last == 0 {
		lGeneric := c.a.NewLabel()
		c.a.TESTL(amd64.R9, amd64.R9)
		c.a.JCC(amd64.NE, lGeneric)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrCap), int32(n))
		c.a.JCC(amd64.NE, lGeneric)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
		c.a.JCC(amd64.NE, lGeneric)
		c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
		c.a.TESTQImm(amd64.RAX, ^int32(1<<jitTblExtraInlineArrBit))
		c.a.JCC(amd64.NE, lGeneric)
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxArenaPtr), 0)
		c.a.JCC(amd64.E, lGeneric)
		for i := 0; i < n; i++ {
			c.a.CMPQMemImm(c.regTag(a+1+i), int32(tagFloat))
			c.a.JCC(amd64.NE, lGeneric)
		}
		for i := 0; i < n; i++ {
			c.a.MOVQLoad(amd64.RAX, c.regBits(a+1+i))
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, int32(i*8)), amd64.RAX)
		}
		c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblArrKind), uint8(arrFloat))
		c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
		c.a.ANDLImm(amd64.RAX, ^int32(1<<jitTblFlagMayHaveNilBit))
		c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblFlags), amd64.RAX)
		c.a.MOVImm32(amd64.R9, uint32(n))
		c.a.JMP(end)
		c.a.Bind(lGeneric)
	}
	// Copy R[a+1..a+n] -> arr[last..last+n-1], tracking max non-nil index in R9 (starting from arrLen).
	for i := 0; i < n; i++ {
		c.loadReg(a+1+i, amd64.RAX, amd64.RDX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R8, int32(i*16)), amd64.RAX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R8, int32(i*16+8)), amd64.RDX)
		lSkip := c.a.NewLabel()
		lNonNil := c.a.NewLabel()
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.NE, lNonNil)
		c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
		c.a.ORQImm(amd64.RCX, 1<<jitTblFlagMayHaveNilBit)
		c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblFlags), amd64.RCX)
		c.a.JMP(lSkip)
		c.a.Bind(lNonNil)
		c.a.MOVImm32(amd64.RCX, uint32(last+i+1))
		c.a.CMPL(amd64.RCX, amd64.R9)
		c.a.CMOVQ(amd64.A, amd64.R9, amd64.RCX)
		c.a.Bind(lSkip)
	}
	c.a.Bind(end)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblArrLen), amd64.R9)
	// Match interp_cold.go:4259: th.top = ev.base + int(ev.bp.maxStack).
	var lSkipTop amd64.Label
	if c.hasSelfCall {
		lSkipTop = c.a.NewLabel()
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lSkipTop)
	}
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.ADDQImm(amd64.RAX, int32(c.bp.maxStack))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RAX)
	if c.hasSelfCall {
		c.a.Bind(lSkipTop)
	}
}

// emitNewTable allocates a small record (vb<=2, vc==0) or a buffered table (vb>2 || vc>0)
// directly from active Arena slab pages when fast JIT allocation is enabled and neither
// page would be emptied or reach the next GC debt threshold.
// emitSlabAllocInline allocates one GC slab slot from an active page matching
// (cls, need, words, wordsInv), links it onto c.allgc with currentWhite, and
// updates arena/ledger/collector accounting. Never unlinks a page.
// Entry: RSI = *arena.Arena, R8 = *arena.Collector (caller checked arenaPtr != 0 and debt).
// Exit:  RAX = ref, R10 = objPtr. Preserves RSI, R8. Clobbers RCX, RDX, RDI, R9, R11.
// emitRawAllocInline allocates a raw noscan slab slot (no GC header or allGC link).
// Inputs: RSI = arenaPtr, R8 = collectorPtr. Outputs: RAX = ref, R10 = ptr.
func (c *x64Baseline) emitRawAllocInline(failLbl amd64.Label, cls uint8, need int, words uint16, wordsInv uint32) {
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaClassAvail+int32(cls)*4))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, failLbl)
	c.a.IMULQImm(amd64.RDI, amd64.R9, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))

	lBump := c.a.NewLabel()
	lGotSlot := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lBump)

	c.emitResolveSmall(amd64.RAX, amd64.R10, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 0))
	lFreeOK := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lFreeOK)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.ADDLImm(amd64.RCX, int32(words))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.A, failLbl)
	c.a.Bind(lFreeOK)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.RDX)
	c.a.MOVL(amd64.RDX, amd64.RAX)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.JMP(lGotSlot)

	c.a.Bind(lBump)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(words*2)))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.A, failLbl)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(words)))
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff), amd64.RCX)
	c.a.MOVL(amd64.RAX, amd64.R9)
	c.a.SHLLImm(amd64.RAX, jitArenaWordBits)
	c.a.ORL(amd64.RAX, amd64.RDX)
	c.a.MOVQLoad(amd64.R10, amd64.Indexed(x64PagePtrs, amd64.R9, 8, 0))
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.R10, amd64.RDX, 8, 0))

	c.a.Bind(lGotSlot)
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVImm32(amd64.R11, wordsInv)
	c.a.IMULQ(amd64.RCX, amd64.R11)
	c.a.SHRQImm(amd64.RCX, 32)
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 6)
	c.a.ANDLImm(amd64.RCX, 63)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.R9, amd64.RDX, 8, 0))
	c.a.ORQ(amd64.RCX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.R9, amd64.RDX, 8, 0), amd64.RCX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RCX)

	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes))
	c.a.ADDQImm(amd64.RCX, int32(need))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects))
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects), amd64.RCX)

	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxLedgerPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive))
	c.a.ADDQImm(amd64.RCX, int32(need))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.ADDQImm(amd64.RCX, int32(need))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt), amd64.RCX)
}

// emitUnlinkHeadAvailImm unlinks an exhausted head page (meta) of arena.gcClassAvail[cls]
// assuming nextReg = meta.nextAvail (may be 0) and meta.prevAvail == 0.
// Preserves meta, arenaReg, nextReg; clobbers tmpReg.
func (c *x64Baseline) emitUnlinkHeadAvailImm(cls uint8, meta, arenaReg, nextReg, tmpReg amd64.Reg) {
	c.a.MOVLStore(amd64.BaseDisp(arenaReg, arena.JITOffArenaGCClassAvail+int32(cls)*4), nextReg)
	lNoNext := c.a.NewLabel()
	c.a.TESTL(nextReg, nextReg)
	c.a.JCC(amd64.E, lNoNext)
	c.a.IMULQImm(tmpReg, nextReg, arena.JITPageMetaSize)
	c.a.ADDQMem(tmpReg, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	c.a.MOVLStoreImm32(amd64.BaseDisp(tmpReg, arena.JITOffMetaPrevAvail), 0)
	c.a.Bind(lNoNext)
	c.a.MOVLStoreImm32(amd64.BaseDisp(meta, arena.JITOffMetaNextAvail), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(meta, arena.JITOffMetaInAvail), 0)
}

func (c *x64Baseline) emitSlabAllocHelperBody(lFail amd64.Label, cls uint8, need int, words uint16, wordsInv uint32, kind uint8, hasWorkLink bool) {
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaGCClassAvail+int32(cls)*4))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lFail)
	c.a.IMULQImm(amd64.RDI, amd64.R9, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))

	lBump := c.a.NewLabel()
	lGotSlot := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lBump)

	c.emitResolveSmall(amd64.RAX, amd64.R10, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 0))
	lFreeOK := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lFreeOK)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.ADDLImm(amd64.RCX, int32(words))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lFreeOK)
	// Exhausted head page: unlink inline (handles nextAvail == 0).
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail))
	c.emitUnlinkHeadAvailImm(cls, amd64.RDI, amd64.RSI, amd64.R9, amd64.RCX)
	c.a.Bind(lFreeOK)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.RDX)
	c.a.MOVL(amd64.RDX, amd64.RAX)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.JMP(lGotSlot)

	c.a.Bind(lBump)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(words*2)))
	lBumpOK := c.a.NewLabel()
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lBumpOK)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(words)))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.A, lFail)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail))
	c.emitUnlinkHeadAvailImm(cls, amd64.RDI, amd64.RSI, amd64.R11, amd64.RCX)
	c.a.Bind(lBumpOK)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(words)))
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff), amd64.RCX)
	c.a.MOVL(amd64.RAX, amd64.R9)
	c.a.SHLLImm(amd64.RAX, jitArenaWordBits)
	c.a.ORL(amd64.RAX, amd64.RDX)
	c.a.MOVQLoad(amd64.R10, amd64.Indexed(x64PagePtrs, amd64.R9, 8, 0))
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.R10, amd64.RDX, 8, 0))

	c.a.Bind(lGotSlot)
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVImm32(amd64.R11, wordsInv)
	c.a.IMULQ(amd64.RCX, amd64.R11)
	c.a.SHRQImm(amd64.RCX, 32)
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 6)
	c.a.ANDLImm(amd64.RCX, 63)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.R9, amd64.RDX, 8, 0))
	c.a.ORQ(amd64.RCX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.R9, amd64.RDX, 8, 0), amd64.RCX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RCX)

	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes))
	c.a.ADDQImm(amd64.RCX, int32(need))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects))
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects), amd64.RCX)

	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxLedgerPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive))
	c.a.ADDQImm(amd64.RCX, int32(need))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.ADDQImm(amd64.RCX, int32(need))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt), amd64.RCX)

	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorCurrentWhite))
	c.a.ANDLImm(amd64.RDX, jitMarkWhiteBits)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrNext), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrKind), kind)
	c.a.MOVBStore(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrMark), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrClass), cls)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrFlags), 0)
	if hasWorkLink {
		c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, arena.JITOffWorkLink), 0)
	}
}

// emitFindOpenUpvalHelper finds or allocates an open Upvalue for targetStackIdx.
// Entry: RSI=*arena.Arena, R8=*arena.Collector, R11=targetStackIdx.
// Exit: RAX=uvRef (0 on slab-full/cold); preserves RSI and R8.
func (c *x64Baseline) emitFindOpenUpvalHelper() {
	uvCls, uvNeed, uvWords, uvWordsInv := arena.ClassInfo(int(jitUvSize))
	lWalk := c.a.NewLabel()
	lCreate := c.a.NewLabel()
	lGotUv := c.a.NewLabel()
	lFail := c.a.NewLabel()

	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.XORL(amd64.R9, amd64.R9) // prevRef = 0
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitThOpenUpval))
	c.a.Bind(lWalk)
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lCreate)
	c.emitResolveSmall(amd64.RDX, amd64.R10, amd64.RCX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, jitUvStackIdx))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.L, lCreate)
	c.a.MOVL(amd64.RAX, amd64.RDX)
	c.a.JCC(amd64.E, lGotUv)
	c.a.MOVL(amd64.R9, amd64.RDX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitUvClosed))
	c.a.JMP(lWalk)

	c.a.Bind(lCreate)
	lTwupsOK := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RDI, jitThTwups))
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	c.a.CMPL(amd64.RCX, amd64.R10)
	c.a.JCC(amd64.NE, lTwupsOK)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTwupsPtr))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lFail)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, jitThTwups), amd64.RAX)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, 0), amd64.R10)
	c.a.Bind(lTwupsOK)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8*8), amd64.R9)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+9*8), amd64.RDX)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+10*8), amd64.R11)
	c.emitSlabAllocHelperBody(lFail, uvCls, uvNeed, uvWords, uvWordsInv, gcKindUpvalue, false)
	// RAX = uvRef, R10 = uvPtr.
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitUvSelf), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitUvOwnerRef), amd64.RCX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitUvID), 0)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+10*8))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitUvStackIdx), amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+9*8))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8*8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitUvClosed), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitUvClosed+8), amd64.R9)
	lNoNext := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lNoNext)
	c.emitResolveSmall(amd64.RDX, amd64.R10, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitUvClosed+8), amd64.RAX)
	c.a.Bind(lNoNext)
	lHasPrev := c.a.NewLabel()
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.NE, lHasPrev)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, jitThOpenUpval), amd64.RAX)
	c.a.RET()
	c.a.Bind(lHasPrev)
	c.emitResolveSmall(amd64.R9, amd64.R10, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitUvClosed), amd64.RAX)
	c.a.Bind(lGotUv)
	c.a.RET()

	c.a.Bind(lFail)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.RET()
}

// emitAllocClosureHelper allocates a white Closure slab slot for any inline closure class.
// Entry: RSI=*arena.Arena, R8=*arena.Collector, RDX=clCls.
// Exit: RAX=clRef (0 on slab-full/cold), R10=clPtr; preserves RSI and R8.
func (c *x64Baseline) emitAllocClosureHelper() {
	type clClassDesc struct {
		cls      uint8
		need     int
		words    uint16
		wordsInv uint32
		lbl      amd64.Label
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
		c.a.CMPLImm(amd64.RDX, int32(cd.cls))
		c.a.JCC(amd64.E, cd.lbl)
	}
	c.a.JMP(lFail)
	for _, cd := range classes {
		c.a.Bind(cd.lbl)
		c.emitSlabAllocHelperBody(lFail, cd.cls, cd.need, cd.words, cd.wordsInv, gcKindClosure, true)
		c.a.RET()
	}
	c.a.Bind(lFail)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.RET()
}

func (c *x64Baseline) emitClosure(ipc int, w bytecode.Instruction) {
	bx := w.Bx()
	if bx >= len(c.bp.proto.Protos) || bx >= len(c.bp.sub) {
		c.a.JMP(c.cold(ipc))
		return
	}
	sub := c.bp.proto.Protos[bx]
	nUpvals := len(sub.Upvalues)
	if nUpvals > jitClosureInlineRefs {
		c.a.JMP(c.cold(ipc))
		return
	}
	clSize, _ := closureStorage(nUpvals)
	clCls, _, _, _ := arena.ClassInfo(clSize)

	// Guard fast JIT alloc enabled and GC debt headroom.
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.TESTQ(amd64.RSI, amd64.RSI)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, c.cold(ipc))

	// Resolve/allocate upvalues BEFORE allocating Closure so Closure is brand-new white (no barrier!).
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
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
			c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, int32(ud.Idx)*4))
			c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(i*8)), amd64.RAX)
			continue
		}
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxBase))
		if ud.Idx > 0 {
			c.a.ADDLImm(amd64.R11, int32(ud.Idx))
		}
		c.loadClosureHelper(amd64.RAX, jitCtxHelperFindUpval)
		c.a.CALLReg(amd64.RAX)
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(i*8)), amd64.RAX)
	}

	// Allocate Closure slot via shared helper and initialize fields.
	c.a.MOVImm32(amd64.RDX, uint32(clCls))
	c.loadClosureHelper(amd64.RAX, jitCtxHelperAllocClosure)
	c.a.CALLReg(amd64.RAX)
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitClSelf), amd64.RAX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, jitBPSub))
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, int32(bx*4))) // apRef
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitClProtoRef), amd64.RDX)
	c.emitResolveSmall(amd64.RDX, amd64.RDI, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitAPProtoIdx))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitClProtoIdx), amd64.RDX)
	if nUpvals == 0 {
		c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitClUpvalsRef), 0)
		c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitClNUpvals), 0)
	} else if nUpvals == 1 {
		// A single reference borrows Upvalue.self, including after a join.
		if ud := sub.Upvalues[0]; ud.InStack == 0 {
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
			c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, int32(ud.Idx)*4))
		} else {
			c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
		}
		c.a.ADDLImm(amd64.RDX, int32(borrowedUpvalWords))
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitClUpvalsRef), amd64.RDX)
		c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitClNUpvals), 1)
	} else {
		c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RAX, int32(jitClInlineUpvalsWordDelta)))
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitClUpvalsRef), amd64.RDX)
		c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitClNUpvals), uint32(nUpvals))
		for i := range nUpvals {
			c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(i*8)))
			c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitClInlineUpvalsOff+int32(i*4)), amd64.RDX)
		}
	}
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagClosure))
}

func (c *x64Baseline) emitNewTable(ipc int, w bytecode.Instruction) {
	if w.K() || ipc+2 >= len(c.code) {
		c.a.JMP(c.cold(ipc))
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
			c.a.JMP(c.cold(ipc))
			return
		}
	} else if vb <= 2 {
		bufElems = vc
		isArr = 1
	} else {
		c.a.JMP(c.cold(ipc))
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
			c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblFour)
		} else {
			c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblSmall)
		}
		c.a.CALLReg(amd64.RCX)
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.storeRegTagImm(w.A(), amd64.RAX, int32(tagTable))
		if bufElems == maxInlineRecord {
			var lSkipTop amd64.Label
			if c.hasSelfCall {
				lSkipTop = c.a.NewLabel()
				c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
				c.a.JCC(amd64.NE, lSkipTop)
			}
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
			c.a.ADDQImm(amd64.RDX, int32(w.A()+1))
			c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RDX)
			if c.hasSelfCall {
				c.a.Bind(lSkipTop)
			}
		}
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}

	if isArr == 1 && vb == 0 && bufElems >= 1 && bufElems <= maxInlineRecord {
		if bufElems <= 2 {
			c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblSmall)
		} else {
			c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblFour)
		}
		c.a.CALLReg(amd64.RCX)
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RAX, jitTblInlineSlotsWords))
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitTblArrRef), amd64.RCX)
		c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitTblArrCap), uint32(bufElems))
		c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblExtraFlags), 1<<jitTblExtraInlineArrBit)
		c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblSlotsCap), 0)
		c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblArrKind), uint8(arrGeneric))
		c.storeRegTagImm(w.A(), amd64.RAX, int32(tagTable))
		var lSkipTop amd64.Label
		if c.hasSelfCall {
			lSkipTop = c.a.NewLabel()
			c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
			c.a.JCC(amd64.NE, lSkipTop)
		}
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.ADDQImm(amd64.RDX, int32(w.A()+1))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RDX)
		if c.hasSelfCall {
			c.a.Bind(lSkipTop)
		}
		c.a.JMP(c.pcLabels[ipc+2])
		return
	}

	bufSize := bufElems * int(jitValSize)
	if bufSize > arena.MaxSmallSize {
		c.a.JMP(c.cold(ipc))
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
	c.a.MOVImm64(amd64.RCX, packed)
	c.a.MOVImm32(amd64.RDX, uint32(bufNeed))
	c.a.MOVImm32(amd64.R8, bufWordsInv)
	c.loadExtraHelper(amd64.R11, jitCtxHelperNewTblBuf)
	c.a.CALLReg(amd64.R11)
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.storeRegTagImm(w.A(), amd64.RAX, int32(tagTable))
	// Match ordinary NEWTABLE stack/high-water updates.
	var lSkipTop amd64.Label
	if c.hasSelfCall {
		lSkipTop = c.a.NewLabel()
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lSkipTop)
	}
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.ADDQImm(amd64.RDX, int32(w.A()+1))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RDX)
	if c.hasSelfCall {
		c.a.Bind(lSkipTop)
	}
	c.a.JMP(c.pcLabels[ipc+2])
}

// emitPreShapedNewTable guards the consecutive icAddSlot chain starting from rootShapeRef
// and verifies non-constant values are non-nil. On hit it allocates the Table directly,
// stamps finalShapeRef + slotsLen, writes all field slots inline (no write barrier needed
// because the fresh Table is white), and skips straight to ipc+2+nFields.
func (c *x64Baseline) emitPreShapedNewTable(ipc, dstReg, bufElems, nFields int, icSlots [8]int32, ops [8]bytecode.Instruction, lNormal amd64.Label) {
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxIC))
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lNormal)
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxRootShapeRef))
	for j := 0; j < nFields; j++ {
		off := icSlots[j] * jitICSize
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, off+jitICKind), uint8(icAddSlot))
		c.a.JCC(amd64.NE, lNormal)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, off+jitICShapeRef))
		c.a.CMPL(amd64.R9, amd64.RCX)
		c.a.JCC(amd64.NE, lNormal)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.R8, off+jitICSlot), int32(j))
		c.a.JCC(amd64.NE, lNormal)
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, off+jitICTargetShape))
		c.a.TESTL(amd64.R9, amd64.R9)
		c.a.JCC(amd64.E, lNormal)
	}
	for j := 0; j < nFields; j++ {
		wp := ops[j]
		if !wp.K() {
			c.a.CMPQMemImm(c.regTag(wp.C()), int32(tagNil))
			c.a.JCC(amd64.E, lNormal)
		}
	}
	// Save finalShapeRef across the allocator helper call (helper uses optSpill+0..16).
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40), amd64.R9)
	if bufElems == 0 || bufElems == maxInlineRecord {
		if bufElems == maxInlineRecord {
			c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblFour)
		} else {
			c.loadExtraHelper(amd64.RCX, jitCtxHelperNewTblSmall)
		}
		c.a.CALLReg(amd64.RCX)
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.MOVQ(amd64.RSI, amd64.R10) // *Table
	} else {
		bufCls, bufNeed, bufWords, bufWordsInv := arena.ClassInfo(bufElems * int(jitValSize))
		packed := uint64(bufCls) | (uint64(bufWords) << 16) | (uint64(bufElems) << 32)
		c.a.MOVImm64(amd64.RCX, packed)
		c.a.MOVImm32(amd64.RDX, uint32(bufNeed))
		c.a.MOVImm32(amd64.R8, bufWordsInv)
		c.loadExtraHelper(amd64.R11, jitCtxHelperNewTblBuf)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.MOVQ(amd64.RSI, amd64.R9) // *Table
	}
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), amd64.R9)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblSlotsLen), uint8(nFields))
	c.storeRegTagImm(dstReg, amd64.RAX, int32(tagTable))
	if bufElems > 0 {
		var lSkipTop amd64.Label
		if c.hasSelfCall {
			lSkipTop = c.a.NewLabel()
			c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
			c.a.JCC(amd64.NE, lSkipTop)
		}
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.ADDQImm(amd64.RDX, int32(dstReg+1))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RDX)
		if c.hasSelfCall {
			c.a.Bind(lSkipTop)
		}
	}
	if bufElems > maxInlineRecord {
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
		c.emitResolveSmall(amd64.R9, amd64.RSI, amd64.RCX) // RSI = *slots[0]
	}
	baseOff := int32(jitTblInlineSlots)
	if bufElems > maxInlineRecord {
		baseOff = 0
	}
	for j := 0; j < nFields; j++ {
		wp := ops[j]
		c.loadRegOrConst(wp.K(), wp.C(), amd64.RAX, amd64.RDX, amd64.RCX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, baseOff+int32(j)*16), amd64.RAX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, baseOff+int32(j)*16+8), amd64.RDX)
	}
	c.a.JMP(c.pcLabels[ipc+2+nFields])
}

// emitNewTblSmallHelper allocates a two- or four-slot inline record.
// Returns RAX = tblRef (0 on failure). Pure leaf helper (ends with RET).
func (c *x64Baseline) emitNewTblSmallHelper(slots int) {
	tblCls, tblNeed, tblWords, tblWordsInv := arena.ClassInfo(inlineRecordBytes(slots))
	lFail := c.a.NewLabel()
	lBump := c.a.NewLabel()
	lGotSlot := c.a.NewLabel()

	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.TESTQ(amd64.RSI, amd64.RSI)
	c.a.JCC(amd64.E, lFail)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, lFail)

	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaGCClassAvail+int32(tblCls)*4))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lFail)
	c.a.IMULQImm(amd64.RDI, amd64.R9, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))

	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lBump)
	c.emitResolveSmall(amd64.RAX, amd64.R10, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 0))
	lFreeOK := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lFreeOK)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.ADDLImm(amd64.RCX, int32(tblWords))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lFreeOK)
	// Exhausted head page: unlink inline (handles nextAvail == 0).
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail))
	c.emitUnlinkHeadAvailImm(tblCls, amd64.RDI, amd64.RSI, amd64.R9, amd64.RCX)
	c.a.Bind(lFreeOK)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.RDX)
	c.a.MOVL(amd64.RDX, amd64.RAX)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.JMP(lGotSlot)

	c.a.Bind(lBump)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(tblWords*2)))
	lBumpOK := c.a.NewLabel()
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lBumpOK)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(tblWords)))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.A, lFail)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail))
	c.emitUnlinkHeadAvailImm(tblCls, amd64.RDI, amd64.RSI, amd64.R11, amd64.RCX)
	c.a.Bind(lBumpOK)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(tblWords)))
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff), amd64.RCX)
	c.a.MOVL(amd64.RAX, amd64.R9)
	c.a.SHLLImm(amd64.RAX, jitArenaWordBits)
	c.a.ORL(amd64.RAX, amd64.RDX)
	c.a.MOVQLoad(amd64.R10, amd64.Indexed(x64PagePtrs, amd64.R9, 8, 0))
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.R10, amd64.RDX, 8, 0))

	c.a.Bind(lGotSlot)
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVImm32(amd64.R11, tblWordsInv)
	c.a.IMULQ(amd64.RCX, amd64.R11)
	c.a.SHRQImm(amd64.RCX, 32)
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 6)
	c.a.ANDLImm(amd64.RCX, 63)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.R9, amd64.RDX, 8, 0))
	c.a.ORQ(amd64.RCX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.R9, amd64.RDX, 8, 0), amd64.RCX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RCX)

	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes))
	c.a.ADDQImm(amd64.RCX, int32(tblNeed))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects))
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects), amd64.RCX)

	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxLedgerPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive))
	c.a.ADDQImm(amd64.RCX, int32(tblNeed))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.ADDQImm(amd64.RCX, int32(tblNeed))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt), amd64.RCX)

	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorCurrentWhite))
	c.a.ANDLImm(amd64.RDX, jitMarkWhiteBits)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrNext), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrKind), gcKindTable)
	c.a.MOVBStore(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrMark), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrClass), tblCls)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, arena.JITOffGCHdrFlags), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, arena.JITOffWorkLink), 0)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitTblSelf), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxRootShapeRef))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitTblShapeRef), amd64.RCX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitTblMetaRef), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitTblArrRef), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R10, jitTblStorageRef), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitTblArrLen), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitTblArrCap+4), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblSlotsLen), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblSlotsCap), uint8(slots))
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblArrKind), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R10, jitTblTMFlags), 0)
	for i := 0; i < slots; i++ {
		off := jitTblInlineSlots + int32(i)*16
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off+8), int32(tagNil))
	}
	c.a.RET()

	c.a.Bind(lFail)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.RET()
}

// emitNewTblBufHelper allocates a buffered Table (external slots or arrGeneric).
// Inputs: RCX = bufCls | (isArr<<8) | (bufWords<<16) | (bufElems<<32), RDX = bufNeed, R8 = bufWordsInv.
// Returns RAX = tblRef (0 on failure). Pure leaf helper (ends with RET).
func (c *x64Baseline) emitNewTblBufHelper() {
	tblCls, tblNeed, tblWords, tblWordsInv := arena.ClassInfo(int(jitTblSize))
	lFail := c.a.NewLabel()
	lPreOK := c.a.NewLabel()

	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), amd64.R8)

	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.TESTQ(amd64.RSI, amd64.RSI)
	c.a.JCC(amd64.E, lFail)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, lFail)

	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaGCClassAvail+int32(tblCls)*4))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lFail)
	c.a.IMULQImm(amd64.RDI, amd64.R9, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))

	// Table uses gcClassAvail while Buffer uses classAvail, so pages are always distinct.
	// Pre-check page 1 (tblCls, meta1 in RDI).
	lChk1Bump := c.a.NewLabel()
	lChk1OK := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lChk1Bump)
	c.emitResolveSmall(amd64.RAX, amd64.R10, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 0))
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lChk1OK)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.ADDLImm(amd64.RCX, int32(tblWords))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JMP(lChk1OK)
	c.a.Bind(lChk1Bump)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(tblWords*2)))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lChk1OK)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(tblWords)))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.A, lFail)
	c.a.Bind(lChk1OK)

	// Pre-check page 2 (bufCls, meta2 in R10).
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVLLoad(amd64.R10, amd64.Indexed(amd64.RSI, amd64.RCX, 4, arena.JITOffArenaClassAvail))
	c.a.TESTL(amd64.R10, amd64.R10)
	c.a.JCC(amd64.E, lFail)
	c.a.IMULQImm(amd64.R10, amd64.R10, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	lChk2Bump := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lChk2Bump)
	c.emitResolveSmall(amd64.RAX, amd64.RDX, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDX, 0))
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.NE, lPreOK)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+2)) // bufWords
	c.a.ADDL(amd64.RCX, amd64.RAX)
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.R10, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JMP(lPreOK)
	c.a.Bind(lChk2Bump)
	c.a.MOVZXWL(amd64.RAX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaCapWords))
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+2)) // bufWords
	c.a.LEAQ(amd64.R11, amd64.Indexed(amd64.RAX, amd64.RDX, 2, 0))
	c.a.CMPL(amd64.R11, amd64.RCX)
	c.a.JCC(amd64.BE, lPreOK)
	c.a.ADDL(amd64.RAX, amd64.RDX)
	c.a.CMPL(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.A, lFail)

	c.a.Bind(lPreOK)
	// Commit Table allocation on meta1 (RDI, pid1 in R9) -> RAX = tblRef, RDX = wordOff1.
	lT1Bump := c.a.NewLabel()
	lT1Got := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lT1Bump)
	c.emitResolveSmall(amd64.RAX, amd64.R10, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 0))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.RDX)
	c.a.MOVL(amd64.RDX, amd64.RAX)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.JMP(lT1Got)
	c.a.Bind(lT1Bump)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, int32(tblWords)))
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff), amd64.RCX)
	c.a.MOVL(amd64.RAX, amd64.R9)
	c.a.SHLLImm(amd64.RAX, jitArenaWordBits)
	c.a.ORL(amd64.RAX, amd64.RDX)
	c.a.Bind(lT1Got)
	// Unlink meta1 if exhausted (pre-check guaranteed nextAvail != 0).
	lT1NoUnlink := c.a.NewLabel()
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), 0)
	c.a.JCC(amd64.NE, lT1NoUnlink)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.ADDLImm(amd64.RCX, int32(tblWords))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lT1NoUnlink)
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail))
	c.emitUnlinkHeadAvailImm(tblCls, amd64.RDI, amd64.RSI, amd64.R9, amd64.RCX)
	c.a.Bind(lT1NoUnlink)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24), amd64.RAX)
	// liveBits1
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVImm32(amd64.R11, tblWordsInv)
	c.a.IMULQ(amd64.RCX, amd64.R11)
	c.a.SHRQImm(amd64.RCX, 32)
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 6)
	c.a.ANDLImm(amd64.RCX, 63)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.R9, amd64.RDX, 8, 0))
	c.a.ORQ(amd64.RCX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.R9, amd64.RDX, 8, 0), amd64.RCX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RCX)

	// Commit Buffer allocation on bufCls -> R10 = bufRef, RDX = wordOff2.
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVLLoad(amd64.R9, amd64.Indexed(amd64.RSI, amd64.RCX, 4, arena.JITOffArenaClassAvail))
	c.a.IMULQImm(amd64.RDI, amd64.R9, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	lB2Bump := c.a.NewLabel()
	lB2Got := c.a.NewLabel()
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.TESTL(amd64.R10, amd64.R10)
	c.a.JCC(amd64.E, lB2Bump)
	c.emitResolveSmall(amd64.R10, amd64.RAX, amd64.RCX)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, 0))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.RDX)
	c.a.MOVL(amd64.RDX, amd64.R10)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.JMP(lB2Got)
	c.a.Bind(lB2Bump)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+2)) // bufWords
	c.a.ADDL(amd64.RCX, amd64.RDX)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff), amd64.RCX)
	c.a.MOVL(amd64.R10, amd64.R9)
	c.a.SHLLImm(amd64.R10, jitArenaWordBits)
	c.a.ORL(amd64.R10, amd64.RDX)
	c.a.Bind(lB2Got)
	// Unlink meta2 if exhausted (pre-check guaranteed nextAvail != 0).
	lB2NoUnlink := c.a.NewLabel()
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), 0)
	c.a.JCC(amd64.NE, lB2NoUnlink)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaBumpOff))
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+2)) // bufWords
	c.a.ADDL(amd64.RCX, amd64.R11)
	c.a.MOVZXWL(amd64.R11, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaCapWords))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.BE, lB2NoUnlink)
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail))
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVLStore(amd64.Indexed(amd64.RSI, amd64.RCX, 4, arena.JITOffArenaClassAvail), amd64.R9)
	lB2NoNext := c.a.NewLabel()
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lB2NoNext)
	c.a.IMULQImm(amd64.RCX, amd64.R9, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.RCX, arena.JITOffMetaPrevAvail), 0)
	c.a.Bind(lB2NoNext)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaNextAvail), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaInAvail), 0)
	c.a.Bind(lB2NoUnlink)
	// liveBits2
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16)) // bufWordsInv
	c.a.IMULQ(amd64.RCX, amd64.R11)
	c.a.SHRQImm(amd64.RCX, 32)
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 6)
	c.a.ANDLImm(amd64.RCX, 63)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RCX, amd64.Indexed(amd64.R9, amd64.RDX, 8, 0))
	c.a.ORQ(amd64.RCX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.R9, amd64.RDX, 8, 0), amd64.RCX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RCX)

	// If external record slots (isArr == 0), nil-fill buf[0..bufElems-1].
	lSkipNil := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+1), 0)
	c.a.JCC(amd64.NE, lSkipNil)
	c.emitResolveSmall(amd64.R10, amd64.R9, amd64.RCX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+4)) // bufElems
	lNilLoop := c.a.NewLabel()
	c.a.Bind(lNilLoop)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, 8), int32(tagNil))
	c.a.ADDQImm(amd64.R9, 16)
	c.a.SUBQImm(amd64.RCX, 1)
	c.a.JCC(amd64.NE, lNilLoop)
	c.a.Bind(lSkipNil)

	// Update accounting: totalNeed = tblNeed + optSpill[8].
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.ADDQImm(amd64.RDX, int32(tblNeed))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes))
	c.a.ADDQ(amd64.RCX, amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaAllocBytes), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects))
	c.a.ADDQImm(amd64.RCX, 2)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, arena.JITOffArenaLiveObjects), amd64.RCX)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxLedgerPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive))
	c.a.ADDQ(amd64.RCX, amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive), amd64.RCX)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.ADDQ(amd64.RCX, amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt), amd64.RCX)

	// Reload tblRef -> RAX, resolve *Table -> R9, init GC header & fields.
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.emitResolveSmall(amd64.RAX, amd64.R9, amd64.RCX)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorCurrentWhite))
	c.a.ANDLImm(amd64.RDX, jitMarkWhiteBits)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, arena.JITOffGCHdrNext), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, arena.JITOffGCHdrKind), gcKindTable)
	c.a.MOVBStore(amd64.BaseDisp(amd64.R9, arena.JITOffGCHdrMark), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, arena.JITOffGCHdrClass), tblCls)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, arena.JITOffGCHdrFlags), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, arena.JITOffWorkLink), 0)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, jitTblSelf), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxRootShapeRef))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, jitTblShapeRef), amd64.RCX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitTblMetaRef), 0)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+4)) // bufElems
	lInitRec := c.a.NewLabel()
	lInitDone := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+1), 0)
	c.a.JCC(amd64.E, lInitRec)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, jitTblArrRef), amd64.R10)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitTblStorageRef), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitTblArrLen), 0)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, jitTblArrCap), amd64.RDX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitTblArrCap+4), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitTblSlotsLen), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitTblSlotsCap), 2)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitTblArrKind), uint8(arrGeneric))
	c.a.JMP(lInitDone)
	c.a.Bind(lInitRec)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitTblArrRef), 0)
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, jitTblStorageRef), amd64.R10)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitTblArrLen), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitTblArrCap+4), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitTblSlotsLen), 0)
	c.a.MOVBStore(amd64.BaseDisp(amd64.R9, jitTblSlotsCap), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitTblArrKind), 0)
	c.a.Bind(lInitDone)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitTblTMFlags), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitTblInlineSlots), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitTblInlineSlots+8), int32(tagNil))
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitTblInlineSlots+16), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitTblInlineSlots+24), int32(tagNil))
	c.a.RET()

	c.a.Bind(lFail)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.RET()
}

// --- Inline Cache Field & Global Access ---

// emitTableSlotAddr computes &t.slot(slotReg) into dstReg (clobbering tmpReg).
// Matches Table.slotPtr: inlineSlots when slotsRef == 0, else PtrSmall(slotsRef) + slot*16.
func (c *x64Baseline) emitTableSlotAddr(tblReg, slotReg, dstReg, tmpReg amd64.Reg) {
	lBase := c.a.NewLabel()
	c.a.MOVLLoad(dstReg, amd64.BaseDisp(tblReg, jitTblStorageRef))
	c.a.TESTL(dstReg, dstReg)
	c.a.LEAQ(tmpReg, amd64.BaseDisp(tblReg, jitTblInlineSlots))
	c.a.JCC(amd64.E, lBase)
	c.emitResolveSmall(dstReg, dstReg, tmpReg)
	c.a.MOVQ(tmpReg, dstReg)
	c.a.Bind(lBase)
	c.a.MOVQ(dstReg, slotReg)
	c.a.SHLQImm(dstReg, 4)
	c.a.ADDQ(dstReg, tmpReg)
}

// emitFixedTableSlot folds the slot number from a shape-guarded leaf.
// A field beyond the inline capacity always has an external backing store.
// Small offsets can still refer to preallocated external storage.
func (c *x64Baseline) emitFixedTableSlot(tbl amd64.Reg, slot int, dst, tmp amd64.Reg) {
	off := int32(slot) * 16
	resolve := func() {
		c.emitResolveSmall(dst, dst, tmp)
		if off != 0 {
			c.a.ADDQImm(dst, off)
		}
	}
	c.a.MOVLLoad(dst, amd64.BaseDisp(tbl, jitTblStorageRef))
	if slot >= maxInlineRecord {
		resolve()
		return
	}
	ext, done := c.a.NewLabel(), c.a.NewLabel()
	c.a.TESTL(dst, dst)
	c.a.JCC(amd64.NE, ext)
	c.a.LEAQ(dst, amd64.BaseDisp(tbl, jitTblInlineSlots+off))
	c.a.JMP(done)
	c.a.Bind(ext)
	resolve()
	c.a.Bind(done)
}

func (c *x64Baseline) loadICPtr(ipc int, dst amd64.Reg) bool {
	if ipc >= len(c.bp.icSlots) || c.bp.icSlots[ipc] < 0 {
		return false
	}
	c.a.MOVQLoad(dst, amd64.BaseDisp(x64Ctx, jitCtxIC))
	if off := c.bp.icSlots[ipc] * jitICSize; off != 0 {
		c.a.ADDQImm(dst, off)
	}
	return true
}

func (c *x64Baseline) canReuseTblNext(ipc int) bool {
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

func (c *x64Baseline) canFuseSelfCallNext(ipc int) bool {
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

func (c *x64Baseline) emitGetField(ipc int, w bytecode.Instruction, isSelf bool) {
	a := w.A()
	reuseIn := c.inReuseValid && !isSelf
	reuseOut := c.hasOutReuse && !isSelf
	if !reuseIn && !isSelf && !c.loadICPtr(ipc, amd64.R8) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(w.B(), amd64.RAX, amd64.RDX)
	if isSelf {
		c.storeReg(a+1, amd64.RAX, amd64.RDX)
		if !c.loadICPtr(ipc, amd64.R8) {
			c.a.JMP(c.cold(ipc))
			return
		}
	}
	lProtoHit := c.a.NewLabel()
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	if isSelf {
		lString := c.a.NewLabel()
		c.a.JCC(amd64.NE, lString)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lString)
			c.a.CMPQImm(amd64.RDX, int32(tagString))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICKind), uint8(icStringMethod))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICEpoch))
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			c.a.JCC(amd64.E, lProtoHit)
			c.a.JMP(c.cold(ipc))
		})
	} else {
		c.a.JCC(amd64.NE, c.cold(ipc))
	}
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table
	if reuseIn {
		c.a.Bind(c.inReuseLbl)
		c.loadICPtr(ipc, amd64.R8)
	}
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICShapeRef))

	lPoly := c.a.NewLabel()
	lProto := c.a.NewLabel()
	lDictEnv := c.a.NewLabel()
	lStore := c.a.NewLabel()
	lStoreNoReuse := lStore
	if reuseOut {
		lStoreNoReuse = c.a.NewLabel()
	}

	c.a.CMPL(amd64.R9, amd64.RCX)
	c.a.JCC(amd64.NE, lPoly)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICKind))
	// Keep a monomorphic method or non-nil field hit contiguous with the
	// next instruction. Misses retain the original IC and epoch checks.
	if isSelf {
		lOwn := c.a.NewLabel()
		c.a.CMPLImm(amd64.RCX, int32(icProtoVal))
		c.a.JCC(amd64.NE, lOwn)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICNoMeta), 0)
		c.a.JCC(amd64.NE, lProtoHit)
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICEpoch))
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.Bind(lProtoHit)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitICVal))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, jitICVal+8))
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lOwn)
			c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
			c.a.JCC(amd64.NE, lPoly)
			c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICSlot))
			c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.NE, lStore)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICNoMeta), 0)
			c.a.JCC(amd64.NE, lStore)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICProtoAbsent), 0)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICEpoch))
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			c.a.JCC(amd64.E, lStore)
			c.a.JMP(c.cold(ipc))
		})
	} else {
		lNil := c.a.NewLabel()
		c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
		c.a.JCC(amd64.NE, lProto)
		c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICSlot))
		c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.E, lNil)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lNil)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICNoMeta), 0)
			c.a.JCC(amd64.NE, lStore)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICProtoAbsent), 0)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICEpoch))
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			c.a.JCC(amd64.E, lStore)
			c.a.JMP(c.cold(ipc))
			c.a.Bind(lProto)
			c.a.CMPLImm(amd64.RCX, int32(icProtoVal))
			lNotProto := c.a.NewLabel()
			c.a.JCC(amd64.NE, lNotProto)

			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICNoMeta), 0)
			c.a.JCC(amd64.NE, lProtoHit)
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICEpoch))
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.Bind(lProtoHit)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitICVal))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, jitICVal+8))
			c.a.JMP(lStore)

			c.deferred = append(c.deferred, func() {
				c.a.Bind(lNotProto)
				c.a.CMPLImm(amd64.RCX, int32(icEnvSlot))
				c.a.JCC(amd64.E, lDictEnv)
				c.a.CMPLImm(amd64.RCX, int32(icMetaIndex))
				c.a.JCC(amd64.NE, lPoly)
				if !c.needMetaIdx {
					c.needMetaIdx = true
					c.metaIdxLbl = c.a.NewLabel()
				}
				packed := (uint64(ipc) << 24) | (uint64(a) << 16) | (uint64(w.C()) << 8) | uint64(w.B())
				c.a.MOVImm64(amd64.R10, packed)
				c.a.JMP(c.metaIdxLbl)
			})
		})
	}
	c.deferred = append(c.deferred, func() {
		c.emitGetFieldMiss(ipc, w, isSelf, lPoly, lDictEnv, lStore, lStoreNoReuse)
	})
	c.a.Bind(lStore)
	c.storeReg(a, amd64.RAX, amd64.RDX)
	if isSelf && c.hasOutSelfCall {
		c.a.CMPQImm(amd64.RDX, int32(tagClosure))
		c.a.JCC(amd64.E, c.outSelfCallLbl)
	}
	if reuseOut {
		outLbl := c.outReuseLbl
		c.a.JMP(outLbl)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lStoreNoReuse)
			c.storeReg(a, amd64.RAX, amd64.RDX)
			c.a.JMP(c.pcLabels[ipc+1])
		})
	}
}

func (c *x64Baseline) emitGetFieldMiss(ipc int, w bytecode.Instruction, isSelf bool, lPoly, lDictEnv, lStore, lStoreNoReuse amd64.Label) {
	// Polymorphic IC loop
	c.a.Bind(lPoly)
	lDict := c.a.NewLabel()
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lDict)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lDict)
		lDictSlow := c.a.NewLabel()
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICKind), uint8(icEnvSlot))
		c.a.JCC(amd64.NE, lDictSlow)
		c.a.Bind(lDictEnv)
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitICHolderRef))
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblSelf))
		c.a.CMPL(amd64.R9, amd64.R10)
		c.a.JCC(amd64.NE, lDictSlow)
		c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblFlags))
		c.a.TESTQImm(amd64.R9, 1<<jitTblFlagHashBit)
		c.a.JCC(amd64.E, lDictSlow)
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
		c.emitResolveSmall(amd64.R9, amd64.R9, amd64.R10) // *tableHash
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThashDictGen))
		c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R8, jitICEpoch))
		c.a.JCC(amd64.NE, lDictSlow)
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R9, jitThashNodesRef))
		c.a.TESTL(amd64.R9, amd64.R9)
		c.a.JCC(amd64.E, lDictSlow)
		c.emitResolveFast(amd64.R9, amd64.R9, amd64.R10) // *hashNode[0]
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitICSlot))
		c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.R10, amd64.R10, 4, 0)) // slot * 5
		c.a.LEAQ(amd64.R9, amd64.Indexed(amd64.R9, amd64.R10, 8, 0))   // + slot * 40
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R9, jitHNodeVal))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitHNodeVal+8))
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.NE, lStoreNoReuse)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
		c.a.JCC(amd64.E, lStoreNoReuse)
		c.a.Bind(lDictSlow)
		c.a.MOVImm32(amd64.RDI, uint32(w.C()))
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, lStoreNoReuse)
		c.a.JMP(c.cold(ipc))
	})
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICPolyRef))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.R8, jitICPolyCount))
	c.a.TESTL(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.emitResolveSmall(amd64.RCX, amd64.R8, amd64.RDI) // R8 = &poly[0]

	lPolyHit := c.a.NewLabel()
	lPolyLoop := c.a.NewLabel()
	lPolyMiss := c.a.NewLabel()
	// Unroll poly[0] and poly[1] inline (zero loop overhead on 2..3-shape sites).
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyShapeRef))
	c.a.CMPL(amd64.R9, amd64.RCX)
	c.a.JCC(amd64.E, lPolyHit)
	c.a.CMPLImm(amd64.R11, 1)
	c.a.JCC(amd64.BE, lPolyMiss)
	c.a.ADDQImm(amd64.R8, jitPolySize)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyShapeRef))
	c.a.CMPL(amd64.R9, amd64.RCX)
	c.a.JCC(amd64.E, lPolyHit)
	c.a.SUBLImm(amd64.R11, 2)
	c.a.JCC(amd64.BE, lPolyMiss)
	c.a.ADDQImm(amd64.R8, jitPolySize)

	c.a.Bind(lPolyLoop)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyShapeRef))
	c.a.CMPL(amd64.R9, amd64.RCX)
	c.a.JCC(amd64.E, lPolyHit)
	c.a.ADDQImm(amd64.R8, jitPolySize)
	c.a.SUBLImm(amd64.R11, 1)
	c.a.JCC(amd64.NE, lPolyLoop)

	c.a.Bind(lPolyMiss)
	lGetWalk := c.a.NewLabel()
	c.loadICPtr(ipc, amd64.R8)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICPolyCount), 4)
	c.a.JCC(amd64.AE, lGetWalk)
	c.a.JMP(c.cold(ipc))
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lGetWalk)
		c.a.MOVImm32(amd64.RDI, uint32(w.C()))
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, lStoreNoReuse)
		c.a.JMP(c.cold(ipc))
	})

	c.a.Bind(lPolyHit)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyKind))
	if isSelf {
		// Method lookups hit icProtoVal far more often than icOwnSlot.
		lPolyOwn := c.a.NewLabel()
		lPolyProtoHit := c.a.NewLabel()
		c.a.CMPLImm(amd64.RCX, int32(icProtoVal))
		c.a.JCC(amd64.NE, lPolyOwn)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitPolyNoMeta), 0)
		c.a.JCC(amd64.NE, lPolyProtoHit)
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyEpoch))
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.Bind(lPolyProtoHit)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitPolyVal))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, jitPolyVal+8))
		c.a.JMP(lStore)

		c.a.Bind(lPolyOwn)
		c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitPolySlot))
		c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.RCX)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.NE, lStore)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitPolyNoMeta), 0)
		c.a.JCC(amd64.NE, lStore)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitPolyProtoAbsent), 0)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyEpoch))
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		c.a.JCC(amd64.E, lStore)
		c.a.JMP(c.cold(ipc))
	} else {
		lPolyProto := c.a.NewLabel()
		c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
		c.a.JCC(amd64.NE, lPolyProto)
		c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitPolySlot))
		c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.RCX)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.NE, lStore)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitPolyNoMeta), 0)
		c.a.JCC(amd64.NE, lStore)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitPolyProtoAbsent), 0)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyEpoch))
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		c.a.JCC(amd64.E, lStore)
		c.a.JMP(c.cold(ipc))

		c.a.Bind(lPolyProto)
		c.a.CMPLImm(amd64.RCX, int32(icProtoVal))
		c.a.JCC(amd64.NE, c.cold(ipc))
		lPolyProtoHit := c.a.NewLabel()
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitPolyNoMeta), 0)
		c.a.JCC(amd64.NE, lPolyProtoHit)
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitPolyEpoch))
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.Bind(lPolyProtoHit)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitPolyVal))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, jitPolyVal+8))
	}
	c.a.JMP(lStore)
}

func (c *x64Baseline) emitSetField(ipc int, w bytecode.Instruction) {
	reuseIn := c.inReuseValid
	reuseNoProto := c.inReuseNoProto
	reuseOut := c.hasOutReuse
	if !reuseIn && !c.loadICPtr(ipc, amd64.R8) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.loadReg(w.A(), amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table
	if reuseIn && !reuseNoProto {
		c.a.Bind(c.inReuseLbl)
		c.loadICPtr(ipc, amd64.R8)
	}
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	c.a.JCC(amd64.NE, c.cold(ipc))
	if reuseIn && reuseNoProto {
		c.a.Bind(c.inReuseLbl)
		c.loadICPtr(ipc, amd64.R8)
	}

	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitICShapeRef))
	c.a.CMPL(amd64.RCX, amd64.R9)
	// Keep R8 at the matching entry and R9 at its slot field.
	lMatched := c.a.NewLabel()
	c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, jitICSlot))
	c.a.JCC(amd64.E, lMatched)
	lSetWalk := c.a.NewLabel()
	lSetWalkNil := c.a.NewLabel()
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitICPolyRef))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lSetWalkNil)
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.R8, jitICPolyCount))
	c.a.TESTL(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, lSetWalkNil)
	c.a.MOVQ(amd64.R10, amd64.R11) // save polyCount (R8/R9/R11 clobbered in scan)
	c.emitResolveSmall(amd64.R9, amd64.R8, amd64.RDI)
	lScan := c.a.NewLabel()
	c.a.Bind(lScan)
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitPolyShapeRef))
	c.a.CMPL(amd64.RCX, amd64.R9)
	c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, jitPolySlot))
	c.a.JCC(amd64.E, lMatched)
	c.a.ADDQImm(amd64.R8, jitPolySize)
	c.a.SUBLImm(amd64.R11, 1)
	c.a.JCC(amd64.NE, lScan)
	c.a.CMPLImm(amd64.R10, 4)
	c.a.JCC(amd64.AE, lSetWalk)
	c.a.JMP(lSetWalkNil)
	c.a.Bind(lMatched)

	c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R9, jitICKind-jitICSlot))
	lAddSlot := c.a.NewLabel()
	lDone := c.a.NewLabel()

	c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
	c.a.JCC(amd64.NE, lAddSlot)
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R9, 0))
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	lWriteOwn := c.a.NewLabel()
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
	c.a.JCC(amd64.NE, lWriteOwn)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R9, jitICNoMeta-jitICSlot), 0)
	c.a.JCC(amd64.NE, lWriteOwn)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R9, jitICProtoAbsent-jitICSlot), 0)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICEpoch))
	c.a.CMPQMem(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lWriteOwn)
	lBarrierOK := c.a.NewLabel()
	lOwnDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R11, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lBarrierOK)
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lOwnDoBar)
	c.a.Bind(lBarrierOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.JMP(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lOwnDoBar)
		c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.JMP(lBarrierOK)
	})

	// icAddSlot
	c.a.Bind(lAddSlot)
	lCheckMetaNew := c.a.NewLabel()
	c.a.CMPLImm(amd64.RCX, int32(icAddSlot))
	c.a.JCC(amd64.NE, lCheckMetaNew)
	lAddMetaOK := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R9, jitICNoMeta-jitICSlot), 0)
	c.a.JCC(amd64.NE, lAddMetaOK)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICEpoch))
	c.a.CMPQMem(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lAddMetaOK)
	// A guarded absent key stays absent when assigned nil.
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.E, lDone)
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R9, 0))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitICTargetShape))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, c.cold(ipc))

	lGrowSlots := c.a.NewLabel()
	lAddBarOK := c.a.NewLabel()
	lAddDoBar := c.a.NewLabel()
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblSlotsCap))
	c.a.CMPL(amd64.RDI, amd64.R11)
	c.a.JCC(amd64.AE, lGrowSlots)
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lAddDoBar)
	c.a.Bind(lAddBarOK)
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDI, 1))
	c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblSlotsLen), amd64.R11)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), amd64.R9)
	c.a.Bind(lDone)
	doneNoReuse := lDone
	if reuseOut {
		c.a.JMP(c.outReuseLbl)
		doneNoReuse = c.pcLabels[ipc+1]
	}
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lAddDoBar)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.RDI)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64), amd64.R9)
		c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56))
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64))
		c.a.JMP(lAddBarOK)

		c.a.Bind(lSetWalkNil)
		lSWNHaveShape := c.a.NewLabel()
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, lSWNHaveShape)
		c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
		c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.E, doneNoReuse)
		c.a.JMP(c.cold(ipc))
		c.a.Bind(lSWNHaveShape)
		// Only bypass Go cold on nil-absent when IC is already populated (matches interp_cold.go:1369).
		c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxIC))
		if c.bp.icSlots[ipc] >= 0 {
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, int32(c.bp.icSlots[ipc])*jitICSize+jitICKind), uint8(icEmpty))
			c.a.JCC(amd64.E, c.cold(ipc))
		}
		c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVImm32(amd64.RDI, uint32(w.B())|jitDictOpSetFieldWalk)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, doneNoReuse)
		c.a.JMP(c.cold(ipc))

		c.a.Bind(lSetWalk)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
		c.a.MOVImm32(amd64.RDI, uint32(w.B())|jitDictOpSetFieldWalk)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, doneNoReuse)
		c.a.JMP(c.cold(ipc))

		c.a.Bind(lGrowSlots)
		c.a.MOVImm32(amd64.RDI, jitDictOpGrowSlots2To4)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, doneNoReuse)
		c.a.JMP(c.cold(ipc))

		c.a.Bind(lCheckMetaNew)
		c.a.CMPLImm(amd64.RCX, int32(icMetaNewIndex))
		c.a.JCC(amd64.NE, c.cold(ipc))
		// emitMetaFieldHelper expects R8 to be the primary *ICEntry (not a *polyEntry).
		c.loadICPtr(ipc, amd64.RCX)
		c.a.CMPQ(amd64.R8, amd64.RCX)
		c.a.JCC(amd64.NE, c.cold(ipc))
		if !c.needMetaNew {
			c.needMetaNew = true
			c.metaNewLbl = c.a.NewLabel()
		}
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), amd64.RAX)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDX)
		packed := (uint64(ipc) << 24) | (uint64(w.B()) << 8) | uint64(w.A())
		c.a.MOVImm64(amd64.R10, packed)
		c.a.JMP(c.metaNewLbl)
	})
}

// emitMetaFieldHelper emits one shared per-function dispatcher for cached monomorphic
// Lua __index (GETFIELD) or __newindex (SETFIELD) metamethods.
// Entry: RSI=*Table, R8=*ICEntry (primary, shapeRef already matched),
// R10=packed(ipc<<24 | finishReg<<16 | keyConst<<8 | objSlot),
// and for isNewIndex: optSpill[0..1] = (valBits, valTag).
func (c *x64Baseline) emitMetaFieldHelper(isNewIndex bool) {
	if isNewIndex {
		c.a.Bind(c.metaNewLbl)
	} else {
		c.a.Bind(c.metaIdxLbl)
	}
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), amd64.R10)
	lCold := c.a.NewLabel()
	lPoll := c.a.NewLabel()

	c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
	c.a.JCC(amd64.NE, lCold)

	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICEpoch))
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
	c.a.JCC(amd64.NE, lCold)

	// If key is in shape (ic.slot >= 0), verify own slot is still nil.
	lSlotOK := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICSlot))
	c.a.TESTL(amd64.RDI, amd64.RDI)
	c.a.JCC(amd64.S, lSlotOK)
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
	c.a.JCC(amd64.NE, lCold)
	c.a.Bind(lSlotOK)

	// Verify cached metamethod is a compiled non-vararg Lua closure.
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, jitICVal+8), int32(tagClosure))
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitICVal))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = callee *Closure
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxJITProtoCap))
	c.a.JCC(amd64.AE, lCold)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxJITEntries))
	c.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0)) // R11 = callee entryPC
	c.a.CMPQImm(amd64.R11, 4096)
	c.a.JCC(amd64.B, lCold)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxProtos))
	c.a.MOVQLoad(amd64.R8, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0)) // R8 = callee *boundProto
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitBPIsVararg), 0)
	c.a.JCC(amd64.NE, lCold)

	// Thread, frame, callDepth, and stack headroom guards (zero mutations before poll).
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.R9, jitThCallDepthGen), 0)
	c.a.JCC(amd64.E, lCold)
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThNFrame))
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R9, jitThFramesCap))
	c.a.JCC(amd64.GE, lCold)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFFinish), 0)
	c.a.JCC(amd64.NE, lCold)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RDX, 0))
	c.a.ADDQImm(amd64.RDX, 1)
	c.a.CMPQImm(amd64.RDX, jitMaxCCalls)
	c.a.JCC(amd64.GE, lCold)

	nargs := 2
	nresults := int32(1)
	finishCode := jitFinishSetReg
	if isNewIndex {
		nargs = 3
		nresults = 0
		finishCode = jitFinishSetDrop
	}
	// funcIdx = callerBase + caller.maxStack; newBase = funcIdx + 1
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	if c.isTramp {
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
		c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.RAX, jitBPMaxStack))
		c.a.ADDQ(amd64.RDX, amd64.RAX)
	} else {
		c.a.ADDQImm(amd64.RDX, int32(c.bp.maxStack))
	}
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, 1))
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.LEAQ(amd64.RCX, amd64.Indexed(amd64.RDI, amd64.RCX, 1, int32(nargs+stackSlack)))
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThStackLen))
	c.a.JCC(amd64.G, lCold)

	// Poll check before mutating frame or call-depth state.
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, lPoll)

	// Commit call depth on callerCF (exact match to pushMetamethodFrame).
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, 0))
	c.a.ADDQImm(amd64.RAX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 0), amd64.RAX)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThCallDepthHeldCount))
	c.a.ADDLImm(amd64.RCX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.R9, jitThCallDepthHeldCount), amd64.RCX)

	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.SHRQImm(amd64.RAX, 24)
	c.a.ADDQImm(amd64.RAX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFPC), amd64.RAX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFDirty), 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFOldTop), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinish), finishCode)
	if isNewIndex {
		c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinishReg), 0)
	} else {
		c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+18))
		c.a.MOVBStore(amd64.BaseDisp(amd64.RCX, jitCFFinishReg), amd64.RAX)
	}
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinishFlag), 0)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThCallDepthGen))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFCallDepthGen), amd64.RAX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 1)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinishDepthSlots), 1)

	// Populate callee frameLua at nf = curCF + jitCFSize.
	c.a.ADDQImm(amd64.RCX, jitCFSize)
	lClean := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFDirty), 0)
	c.a.JCC(amd64.E, lClean)
	for off := int32(0); off < jitCFSize; off += 8 {
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off), 0)
	}
	c.a.Bind(lClean)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClSelf))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFClRef), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFBase), amd64.RDI)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFFuncIdx), amd64.RDX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFNResults), nresults)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFOldPC), -1)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RCX)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxCurClRef), amd64.RAX)

	// Copy [cl, obj, key(, val)] into stack[funcIdx..funcIdx+nargs] before updating regs/consts.
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.SHLQImm(amd64.RCX, 4)
	c.a.ADDQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStack)) // RCX = &stack[funcIdx]
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 0), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, 8), int32(tagClosure))
	// obj
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.SHLQImm(amd64.RAX, 4)
	c.a.MOVQLoad(amd64.RDX, amd64.Indexed(x64Regs, amd64.RAX, 1, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 16), amd64.RDX)
	c.a.MOVQLoad(amd64.RDX, amd64.Indexed(x64Regs, amd64.RAX, 1, 8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 24), amd64.RDX)
	// key (from caller's ctx.consts)
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+17))
	c.a.SHLQImm(amd64.RAX, 4)
	c.a.ADDQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 32), amd64.RDX)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RAX, 8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 40), amd64.RDX)
	if isNewIndex {
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 48), amd64.RAX)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, 56), amd64.RAX)
	}
	// Nil-fill [newBase + nargs .. newBase + calleeMaxStack).
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.MOVImm32(amd64.RDX, uint32(nargs))
	lNilDone := c.a.NewLabel()
	c.a.CMPQ(amd64.RDX, amd64.RAX)
	c.a.JCC(amd64.GE, lNilDone)
	c.a.SUBQ(amd64.RAX, amd64.RDX)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32((1+nargs)*16)))
	lNilLoop := c.a.NewLabel()
	c.a.Bind(lNilLoop)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, 8), int32(tagNil))
	c.a.ADDQImm(amd64.RCX, 16)
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.JCC(amd64.NE, lNilLoop)
	c.a.Bind(lNilDone)

	// Update th.nframe, th.highFrames, th.top, th.highStack.
	c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R10, 1))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThNFrame), amd64.RAX)
	lHFOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighFrames))
	c.a.JCC(amd64.LE, lHFOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighFrames), amd64.RAX)
	c.a.Bind(lHFOK)
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.ADDQ(amd64.RAX, amd64.RDI) // frameEnd = newBase + maxStack
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThTop), amd64.RAX)
	lHSOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighStack))
	c.a.JCC(amd64.LE, lHSOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighStack), amd64.RAX)
	c.a.Bind(lHSOK)

	// Switch ctx & pinned regs to callee and tail-jump to R11.
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R10)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.MOVQ(x64Regs, amd64.RDI)
	c.a.SHLQImm(x64Regs, 4)
	c.a.ADDQMem(x64Regs, amd64.BaseDisp(x64Ctx, jitCtxStack))

	// Use RDX (not RAX) so overlay.py's jitClUpvalsRef anchor count remains 2.
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lNoUv)
	c.emitResolveSmall(amd64.RDX, amd64.RDX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), amd64.RDX)
	c.a.JMP(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), 0)

	c.a.Bind(lCheckBP)
	lSameBP := c.a.NewLabel()
	c.a.CMPQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.JCC(amd64.E, lSameBP)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurBP), amd64.R8)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPConsts))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxConsts), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPIC))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxIC), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxJITPCTables))
	c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RCX, 8, 0))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurPCTable), amd64.RAX)
	c.a.Bind(lSameBP)
	c.a.JMPReg(amd64.R11)

	c.a.Bind(lCold)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.SHRQImm(amd64.RAX, 24)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxPC), amd64.RAX)
	c.a.MOVImm64(amd64.RAX, jitExitCold)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxEpilogue))
	c.a.JMPReg(amd64.RCX)

	c.a.Bind(lPoll)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	c.a.SHRQImm(amd64.RAX, 24)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxPC), amd64.RAX)
	c.a.MOVImm64(amd64.RAX, jitExitPoll)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxEpilogue))
	c.a.JMPReg(amd64.RCX)
}

func (c *x64Baseline) emitVarargPrep(ipc int, _ bytecode.Instruction) {
	if c.bp.proto.Flag&bytecode.PFVarargTable != 0 {
		c.a.JMP(c.cold(ipc))
		return
	}
	nparams := int32(c.bp.numParams)
	maxStack := int32(c.bp.maxStack)

	// R8=th, R9=cf, RAX=oldBase, RCX=nactual, RDX=nactual2, RSI=stackBase.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R9, jitCFBase))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, jitThTop))
	c.a.SUBQ(amd64.RCX, amd64.RAX)
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	lNonNeg := c.a.NewLabel()
	c.a.JCC(amd64.GE, lNonNeg)
	c.a.XORL(amd64.RCX, amd64.RCX)
	c.a.Bind(lNonNeg)

	// Guard oldBase+nactual <= stackLen.
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitThStackLen))
	c.a.LEAQ(amd64.R11, amd64.Indexed(amd64.RAX, amd64.RCX, 1, 0))
	c.a.CMPQ(amd64.R11, amd64.R10)
	c.a.JCC(amd64.G, c.cold(ipc))

	// nactual2 = max(nactual, nparams); newBase = oldBase + nactual2 + 1; newTop = newBase + maxStack.
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	if nparams > 0 {
		c.a.MOVImm64(amd64.R11, uint64(nparams))
		c.a.CMPQ(amd64.RDX, amd64.R11)
		c.a.CMOVQ(amd64.L, amd64.RDX, amd64.R11)
	}
	c.a.LEAQ(amd64.RDI, amd64.Indexed(amd64.RAX, amd64.RDX, 1, 1)) // RDI = newBase
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDI, maxStack))       // R11 = newTop
	c.a.SUBQImm(amd64.R10, int32(stackSlack))
	c.a.CMPQ(amd64.R11, amd64.R10)
	c.a.JCC(amd64.G, c.cold(ipc))

	// All checks passed! Copy func slot to newFunc (= newBase - 1).
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
	c.a.SHLQImm(amd64.R10, 4)
	c.a.ADDQ(amd64.R10, amd64.RSI)
	c.a.MOVQ(amd64.R11, amd64.RDI)
	c.a.SUBQImm(amd64.R11, 1)
	c.a.SHLQImm(amd64.R11, 4)
	c.a.ADDQ(amd64.R11, amd64.RSI)
	c.a.MOVDQULoad(amd64.XMM0, amd64.BaseDisp(amd64.R10, 0))
	c.a.MOVDQUStore(amd64.BaseDisp(amd64.R11, 0), amd64.XMM0)

	// Move fixed params [0..nparams) from oldBase to newBase and nil-fill old slots.
	if nparams > 0 {
		c.a.MOVQ(amd64.R10, amd64.RAX)
		c.a.SHLQImm(amd64.R10, 4)
		c.a.ADDQ(amd64.R10, amd64.RSI) // R10 = &stack[oldBase]
		c.a.MOVQ(amd64.R11, amd64.RDI)
		c.a.SHLQImm(amd64.R11, 4)
		c.a.ADDQ(amd64.R11, amd64.RSI) // R11 = &stack[newBase]
		if nparams <= 8 {
			for i := int32(0); i < nparams; i++ {
				lNil := c.a.NewLabel()
				lNext := c.a.NewLabel()
				c.a.CMPQImm(amd64.RCX, i)
				c.a.JCC(amd64.LE, lNil)
				c.a.MOVDQULoad(amd64.XMM0, amd64.BaseDisp(amd64.R10, i*16))
				c.a.MOVDQUStore(amd64.BaseDisp(amd64.R11, i*16), amd64.XMM0)
				c.a.JMP(lNext)
				c.a.Bind(lNil)
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, i*16), 0)
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, i*16+8), int32(tagNil))
				c.a.Bind(lNext)
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, i*16), 0)
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, i*16+8), int32(tagNil))
			}
		} else {
			c.a.MOVQ(amd64.RAX, amd64.RCX) // RAX = remaining actual args
			c.a.MOVImm64(amd64.RCX, uint64(nparams))
			lParamLoop := c.a.NewLabel()
			lParamNil := c.a.NewLabel()
			lParamNext := c.a.NewLabel()
			c.a.Bind(lParamLoop)
			c.a.TESTQ(amd64.RAX, amd64.RAX)
			c.a.JCC(amd64.LE, lParamNil)
			c.a.MOVDQULoad(amd64.XMM0, amd64.BaseDisp(amd64.R10, 0))
			c.a.MOVDQUStore(amd64.BaseDisp(amd64.R11, 0), amd64.XMM0)
			c.a.SUBQImm(amd64.RAX, 1)
			c.a.JMP(lParamNext)
			c.a.Bind(lParamNil)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, 0), 0)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, 8), int32(tagNil))
			c.a.Bind(lParamNext)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 0), 0)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 8), int32(tagNil))
			c.a.ADDQImm(amd64.R10, 16)
			c.a.ADDQImm(amd64.R11, 16)
			c.a.SUBQImm(amd64.RCX, 1)
			c.a.JCC(amd64.NE, lParamLoop)
		}
	}

	// Nil-fill [newBase+nparams .. newTop).
	if maxStack > nparams {
		c.a.MOVQ(amd64.R11, amd64.RDI)
		c.a.ADDQImm(amd64.R11, nparams)
		c.a.SHLQImm(amd64.R11, 4)
		c.a.ADDQ(amd64.R11, amd64.RSI)
		c.a.MOVImm64(amd64.RCX, uint64(maxStack-nparams))
		lFill := c.a.NewLabel()
		c.a.Bind(lFill)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, 0), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, 8), int32(tagNil))
		c.a.ADDQImm(amd64.R11, 16)
		c.a.SUBQImm(amd64.RCX, 1)
		c.a.JCC(amd64.NE, lFill)
	}

	// Commit frame base, nextraargs, th.top, th.highStack, ctx.base, ctx.regs, x64Regs.
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitCFBase), amd64.RDI)
	if nparams > 0 {
		c.a.SUBQImm(amd64.RDX, nparams)
	}
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitCFNExtraArgs), amd64.RDX)
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDI, maxStack))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R11)
	lNoHigh := c.a.NewLabel()
	c.a.CMPQMem(amd64.R11, amd64.BaseDisp(amd64.R8, jitThHighStack))
	c.a.JCC(amd64.LE, lNoHigh)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThHighStack), amd64.R11)
	c.a.Bind(lNoHigh)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.MOVQ(x64Regs, amd64.RDI)
	c.a.SHLQImm(x64Regs, 4)
	c.a.ADDQ(x64Regs, amd64.RSI)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxRegs), x64Regs)
}

func (c *x64Baseline) emitVararg(ipc int, w bytecode.Instruction) {
	if w.K() || c.bp.proto.Flag&bytecode.PFVarargTable != 0 {
		c.a.JMP(c.cold(ipc))
		return
	}
	a := w.A()
	want := w.C() - 1
	maxStack := int32(c.bp.maxStack)

	// R8=th, R9=cf, RAX=nextra, RCX=base, RSI=stackBase.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitCFVarargTabRef))
	c.a.TESTL(amd64.R10, amd64.R10)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R9, jitCFNExtraArgs))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.TESTQ(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.L, c.cold(ipc))
	c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.RCX, -1))
	c.a.CMPQ(amd64.R10, amd64.RAX)
	c.a.JCC(amd64.L, c.cold(ipc))

	if want == 1 {
		c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RCX, maxStack))
		c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R11)
		lZero := c.a.NewLabel()
		lDone := c.a.NewLabel()
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, lZero)
		c.a.SUBQ(amd64.R10, amd64.RAX) // base - 1 - nextra
		c.a.SHLQImm(amd64.R10, 4)
		c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxStack))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 0))
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R10, 8))
		c.storeReg(a, amd64.RDX, amd64.R11)
		c.a.JMP(lDone)
		c.a.Bind(lZero)
		c.a.MOVQStoreImm32(c.regBits(a), 0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagNil))
		c.a.Bind(lDone)
		return
	}

	open := want < 0
	// RDX = dstCount (nextra if open, else want).
	if open {
		c.a.MOVQ(amd64.RDX, amd64.RAX)
	} else {
		c.a.MOVImm64(amd64.RDX, uint64(want))
	}
	// Guard base + a + dstCount + 4 <= stackLen - stackSlack.
	c.a.LEAQ(amd64.R11, amd64.Indexed(amd64.RCX, amd64.RDX, 1, int32(a+4)))
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(amd64.R8, jitThStackLen))
	c.a.SUBQImm(amd64.RSI, int32(stackSlack))
	c.a.CMPQ(amd64.R11, amd64.RSI)
	c.a.JCC(amd64.G, c.cold(ipc))

	if open {
		c.a.LEAQ(amd64.R11, amd64.Indexed(amd64.RCX, amd64.RAX, 1, int32(a)))
	} else {
		c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RCX, maxStack))
	}
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R11)

	// R10 = &stack[base - 1 - nextra], R11 = &regs[a].
	c.a.SUBQ(amd64.R10, amd64.RAX)
	c.a.SHLQImm(amd64.R10, 4)
	c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(x64Regs, int32(a*16)))

	// Copy min(dstCount, nextra) values.
	c.a.MOVQ(amd64.RSI, amd64.RDX)
	c.a.CMPQ(amd64.RAX, amd64.RSI)
	c.a.CMOVQ(amd64.L, amd64.RSI, amd64.RAX) // RSI = ncopy
	c.a.SUBQ(amd64.RDX, amd64.RSI)           // RDX = remaining nils
	lCopyDone := c.a.NewLabel()
	lCopy := c.a.NewLabel()
	c.a.TESTQ(amd64.RSI, amd64.RSI)
	c.a.JCC(amd64.LE, lCopyDone)
	c.a.Bind(lCopy)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R11, 0), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R11, 8), amd64.RAX)
	c.a.ADDQImm(amd64.R10, 16)
	c.a.ADDQImm(amd64.R11, 16)
	c.a.SUBQImm(amd64.RSI, 1)
	c.a.JCC(amd64.NE, lCopy)
	c.a.Bind(lCopyDone)

	if !open {
		lNilDone := c.a.NewLabel()
		lNil := c.a.NewLabel()
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.LE, lNilDone)
		c.a.Bind(lNil)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, 0), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R11, 8), int32(tagNil))
		c.a.ADDQImm(amd64.R11, 16)
		c.a.SUBQImm(amd64.RDX, 1)
		c.a.JCC(amd64.NE, lNil)
		c.a.Bind(lNilDone)
	}
}

func (c *x64Baseline) emitGetTabUp(ipc int, w bytecode.Instruction) {
	if !c.loadICPtr(ipc, amd64.R8) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.emitLoadUpval(ipc, w.B(), amd64.RAX, amd64.RDX, amd64.RCX, amd64.RSI)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table

	lOwn := c.a.NewLabel()
	lStore := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICKind))
	c.a.CMPLImm(amd64.RCX, int32(icEnvSlot))
	c.a.JCC(amd64.NE, lOwn)

	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitICHolderRef))
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblSelf))
	c.a.CMPL(amd64.R9, amd64.R10)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.R9, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
	c.emitResolveSmall(amd64.R9, amd64.R9, amd64.R10) // *tableHash
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThashDictGen))
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R8, jitICEpoch))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R9, jitThashNodesRef))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.emitResolveFast(amd64.R9, amd64.R9, amd64.R10) // *hashNode[0]
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitICSlot))
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.R10, amd64.R10, 4, 0)) // slot * 5
	c.a.LEAQ(amd64.R9, amd64.Indexed(amd64.R9, amd64.R10, 8, 0))   // + slot * 40
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R9, jitHNodeVal))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitHNodeVal+8))
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	lNil := c.a.NewLabel()
	c.a.JCC(amd64.E, lNil)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lNil)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICNoMeta), 0)
		c.a.JCC(amd64.NE, lStore)
		c.a.JMP(c.cold(ipc))

		c.a.Bind(lOwn)
		c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitICShapeRef))
		c.a.CMPL(amd64.R9, amd64.R10)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICSlot))
		c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.NE, lStore)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICNoMeta), 0)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.JMP(lStore)
	})
	c.a.Bind(lStore)
	c.storeReg(w.A(), amd64.RAX, amd64.RDX)
}

func (c *x64Baseline) emitSetTabUp(ipc int, w bytecode.Instruction) {
	if !c.loadICPtr(ipc, amd64.R8) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.emitLoadUpval(ipc, w.A(), amd64.R9, amd64.R10, amd64.RCX, amd64.RSI)
	c.a.CMPQImm(amd64.R10, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.R9, amd64.RSI, amd64.RCX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
	c.a.JCC(amd64.NE, c.cold(ipc))

	c.loadRegOrConst(w.K(), w.C(), amd64.RAX, amd64.RDX, amd64.RCX)
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.E, c.cold(ipc))

	lOwn := c.a.NewLabel()
	lDone := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitICKind))
	c.a.CMPLImm(amd64.RCX, int32(icEnvSlot))
	c.a.JCC(amd64.NE, lOwn)
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R8, jitICHolderRef))
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblSelf))
	c.a.CMPL(amd64.R9, amd64.R10)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVZXBL(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.R9, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
	c.emitResolveSmall(amd64.R9, amd64.R9, amd64.R10)
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThashDictGen))
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R8, jitICEpoch))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R9, jitThashNodesRef))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, c.cold(ipc))
	c.emitResolveFast(amd64.R9, amd64.R9, amd64.R10)
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitICSlot))
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.R10, amd64.R10, 4, 0))
	c.a.LEAQ(amd64.R9, amd64.Indexed(amd64.R9, amd64.R10, 8, 0))
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R9, jitHNodeVal+jitValTag), int32(tagNil))
	c.a.JCC(amd64.E, c.cold(ipc))
	lBarrierOK := c.a.NewLabel()
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R11, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lBarrierOK)
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lBarrierOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitHNodeVal), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitHNodeVal+8), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblTMFlags), 0)
	c.a.JMP(lDone)

	// icOwnSlot fast path for shape-mode table upvalues (e.g. `u.x = u.x + x`).
	c.a.Bind(lOwn)
	c.a.CMPLImm(amd64.RCX, int32(icOwnSlot))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R8, jitICShapeRef))
	c.a.CMPL(amd64.R9, amd64.R10)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICSlot))
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
	c.a.JCC(amd64.E, c.cold(ipc))
	lOwnBarrierOK := c.a.NewLabel()
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R11, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lOwnBarrierOK)
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.Bind(lOwnBarrierOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.Bind(lDone)
}

// --- Calls, TailCalls & Returns ---

func (c *x64Baseline) emitFastPCall(ipc, a, b, cArg int, lNotPCall, lDone amd64.Label) {
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxPCallIdx))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lNotPCall)
	c.a.CMPL(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.NE, lNotPCall)

	// Fast native pcall(error, ...) path (0 Go exits, 0 allocs for cArg 1/2 and nil/non-string cArg 3).
	if (b == 2 || b == 3) && cArg >= 1 && cArg <= 3 {
		lNotErr := c.a.NewLabel()
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxErrorIdx))
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lNotErr)
		c.loadReg(a+1, amd64.RAX, amd64.RDX)
		c.a.CMPQImm(amd64.RDX, int32(tagStaticNative))
		c.a.JCC(amd64.NE, lNotErr)
		c.a.CMPL(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.NE, lNotErr)
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDX, 0), jitMaxCCalls-1)
		c.a.JCC(amd64.GE, c.cold(ipc))
		if cArg == 1 {
			c.a.JMP(lDone)
		} else if cArg == 2 {
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
			c.a.JMP(lDone)
		} else if b == 2 {
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxNoErrStrVal))
			c.a.TESTQ(amd64.RAX, amd64.RAX)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxNoErrStrVal+8))
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
			c.a.MOVQStore(c.regBits(a+1), amd64.RAX)
			c.a.MOVQStore(c.regTag(a+1), amd64.RDX)
			c.a.JMP(lDone)
		} else {
			c.loadReg(a+2, amd64.RAX, amd64.RDX)
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, -int32(tagFrozenString)))
			c.a.CMPQImm(amd64.RCX, 1)
			c.a.JCC(amd64.BE, c.cold(ipc)) // string arg: exact errorWhere(1) + memErr check in tryFastPCallError
			lNotNil := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.NE, lNotNil)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxNoErrStrVal))
			c.a.TESTQ(amd64.RAX, amd64.RAX)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxNoErrStrVal+8))
			c.a.Bind(lNotNil)
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
			c.a.MOVQStore(c.regBits(a+1), amd64.RAX)
			c.a.MOVQStore(c.regTag(a+1), amd64.RDX)
			c.a.JMP(lDone)
		}
		c.a.Bind(lNotErr)
	}

	// Guard callee is a compiled non-vararg Lua closure.
	c.loadReg(a+1, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagClosure))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxJITProtoCap))
	c.a.JCC(amd64.AE, c.cold(ipc))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxJITEntries))
	c.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0))
	c.a.CMPQImm(amd64.R11, 4096)
	c.a.JCC(amd64.B, c.cold(ipc))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxProtos))
	c.a.MOVQLoad(amd64.R8, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitBPIsVararg), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))

	// Check frame headroom, call-depth headroom, and stack headroom.
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThNFrame))
	c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.R10, 2))
	c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R9, jitThFramesCap))
	c.a.JCC(amd64.G, c.cold(ipc))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDX, 0), jitMaxCCalls-1)
	c.a.JCC(amd64.GE, c.cold(ipc))
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThCallDepthHeldCount))
	c.a.CMPLImm(amd64.RCX, 65535)
	c.a.JCC(amd64.AE, c.cold(ipc))

	calleeArgs := b - 2
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, int32(a+3))) // calleeBase
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.ADDQ(amd64.RCX, amd64.RDI) // frameEnd = calleeBase + maxStack
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(calleeArgs+stackSlack)))
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThStackLen))
	c.a.JCC(amd64.G, c.cold(ipc))

	// Poll check before mutating stack or frames.
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, c.poll(ipc))

	// Shift [f, args...] right by 1 slot and write TrueValue() at regs[a+1].
	for k := b - 1; k >= 1; k-- {
		c.a.MOVQLoad(amd64.RCX, c.regBits(a+k))
		c.a.MOVQStore(c.regBits(a+1+k), amd64.RCX)
		c.a.MOVQLoad(amd64.RCX, c.regTag(a+k))
		c.a.MOVQStore(c.regTag(a+1+k), amd64.RCX)
	}
	c.a.MOVQStoreImm32(c.regBits(a+1), 0)
	c.a.MOVQStoreImm32(c.regTag(a+1), int32(tagTrue))

	// Save caller PC and populate framePCall at pcallCF = curCF + jitCFSize.
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC), int32(ipc+1))
	c.a.ADDQImm(amd64.RCX, jitCFSize)
	lPDirty := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFDirty), 0)
	c.a.JCC(amd64.E, lPDirty)
	for off := int32(0); off < jitCFSize; off += 8 {
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off), 0)
	}
	c.a.Bind(lPDirty)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFKind), jitFramePCall)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 1)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitThCallDepthGen))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFCallDepthGen), amd64.RDX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFClRef), 0)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	if a > 0 {
		c.a.ADDQImm(amd64.RDX, int32(a))
	}
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFFuncIdx), amd64.RDX)
	c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RDX, 1))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFBase), amd64.RDX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFNResults), int32(cArg-1))
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxPCallIdx))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFNativeFn), amd64.RDX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFNativeFn+8), int32(tagStaticNative))
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitThErrFuncSlot))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFPrevErrFunc), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFDirty), 1)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitThErrFuncSlot), 0)

	// Increment s.nCcalls and th.callDepthHeldCount.
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.RDX, 0))
	c.a.ADDQImm(amd64.RDI, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, 0), amd64.RDI)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.R9, jitThCallDepthHeldCount))
	c.a.ADDLImm(amd64.RDX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.R9, jitThCallDepthHeldCount), amd64.RDX)

	// Populate callee frameLua at nf = pcallCF + jitCFSize.
	c.a.ADDQImm(amd64.RCX, jitCFSize)
	lNDirty := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFDirty), 0)
	c.a.JCC(amd64.E, lNDirty)
	for off := int32(0); off < jitCFSize; off += 8 {
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off), 0)
	}
	c.a.Bind(lNDirty)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RDX, int32(a+2))) // calleeFuncIdx
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, 1))           // calleeBase
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFClRef), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFFuncIdx), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFBase), amd64.RDI)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFNResults), -1)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFOldPC), -1)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RCX)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxCurClRef), amd64.RAX)

	// Nil-fill [calleeBase + calleeArgs .. calleeBase + maxStack).
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.MOVImm32(amd64.RDX, uint32(calleeArgs))
	lPCNilDone := c.a.NewLabel()
	c.a.CMPQ(amd64.RDX, amd64.RAX)
	c.a.JCC(amd64.GE, lPCNilDone)
	c.a.SUBQ(amd64.RAX, amd64.RDX)
	c.a.ADDQ(amd64.RDX, amd64.RDI)
	c.a.SHLQImm(amd64.RDX, 4)
	c.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStack))
	lPCNil := c.a.NewLabel()
	c.a.Bind(lPCNil)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, 8), int32(tagNil))
	c.a.ADDQImm(amd64.RDX, 16)
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.JCC(amd64.NE, lPCNil)
	c.a.Bind(lPCNilDone)

	// Update Thread nframe, highFrames, top, highStack.
	c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R10, 2))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThNFrame), amd64.RAX)
	lPCHFOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighFrames))
	c.a.JCC(amd64.LE, lPCHFOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighFrames), amd64.RAX)
	c.a.Bind(lPCHFOK)
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.ADDQ(amd64.RAX, amd64.RDI)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThTop), amd64.RAX)
	lPCHSOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighStack))
	c.a.JCC(amd64.LE, lPCHSOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighStack), amd64.RAX)
	c.a.Bind(lPCHSOK)

	// Switch ctx & regs to callee and tail-jump to R11.
	c.a.ADDQImm(amd64.R10, 1)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R10)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.ADDQImm(x64Regs, int32((a+3)*16))
	// Use RDX (not RAX) so overlay.py's jitClUpvalsRef anchor count remains 2.
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
	lPCNoUv := c.a.NewLabel()
	lPCCheckBP := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lPCNoUv)
	c.emitResolveSmall(amd64.RDX, amd64.RDX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), amd64.RDX)
	c.a.JMP(lPCCheckBP)
	c.a.Bind(lPCNoUv)
	c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), 0)
	c.a.Bind(lPCCheckBP)
	lPCSameBP := c.a.NewLabel()
	c.a.CMPQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.JCC(amd64.E, lPCSameBP)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurBP), amd64.R8)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPConsts))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxConsts), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPIC))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxIC), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxJITPCTables))
	c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RCX, 8, 0))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurPCTable), amd64.RAX)
	c.a.Bind(lPCSameBP)
	c.a.JMPReg(amd64.R11)
}

func (c *x64Baseline) emitCall(ipc int, w bytecode.Instruction) {
	a := w.A()
	b := w.B()
	cArg := w.C()
	nargs := b - 1
	c.loadReg(a, amd64.RAX, amd64.RDX) // fn = (RAX, RDX)

	hasStatic := b != 0 || cArg == 2
	lCheckStatic := c.a.NewLabel()
	c.a.CMPQImm(amd64.RDX, int32(tagClosure))
	if hasStatic {
		c.a.JCC(amd64.NE, lCheckStatic)
	} else {
		c.a.JCC(amd64.NE, c.cold(ipc))
	}

	// Fast self-closure recursive call path (non-vararg, fixed nargs, cArg in {1,2}), placed out-of-line so non-recursive calls fall straight through.
	if c.inSelfCall {
		c.a.Bind(c.inSelfCallLbl)
	}
	if c.hasSelfCall && b == int(c.bp.numParams)+1 && (cArg == 1 || cArg == 2) && c.baseCallSelf[ipc] == nil {
		lSelf := c.a.NewLabel()
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
		c.a.CMPL(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.E, lSelf)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lSelf)
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth))
			lSelfGo := c.a.NewLabel()
			lSelfFlush := c.a.NewLabel()
			c.a.CMPQImm(amd64.R8, jitFastRecMax)
			c.a.JCC(amd64.AE, lSelfFlush)
			c.a.Bind(lSelfGo)
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxTh))
			c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThNFrame))
			c.a.ADDQ(amd64.R10, amd64.R8)
			c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R9, jitThFramesCap))
			c.a.JCC(amd64.GE, c.cold(ipc))
			maxStk := int32(c.bp.maxStack)
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(x64Regs, int32(a+1+nargs+stackSlack)*16+maxStk*16))
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStackEnd))
			c.a.JCC(amd64.A, c.cold(ipc))
			c.a.LEAQ(amd64.RDX, amd64.BaseDisp(x64Regs, int32(a+1)*16+maxStk*16))
			lSelfHighOK := c.a.NewLabel()
			lSelfBumpHigh := c.a.NewLabel()
			c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxFastRecHighPtr))
			c.a.JCC(amd64.A, lSelfBumpHigh)
			c.a.Bind(lSelfHighOK)
			c.a.SUBQImm(x64Poll, 1)
			c.a.JCC(amd64.LE, c.poll(ipc))
			c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.R8, 1))
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), amd64.R10)
			c.a.SHLQImm(amd64.R8, 4)
			c.a.ADDQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxFastRecPtr))
			packed := uint64((a+1)*16) | (uint64(ipc+1) << 16) | (uint64(cArg-1) << 48)
			c.a.MOVImm64(amd64.R10, packed)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, 0), amd64.R10)
			if nargs < int(c.bp.numParams) {
				for p := nargs; p < int(c.bp.numParams); p++ {
					c.a.MOVQStoreImm32(amd64.BaseDisp(x64Regs, int32((a+1+p)*16)), 0)
					c.a.MOVQStoreImm32(amd64.BaseDisp(x64Regs, int32((a+1+p)*16+8)), int32(tagNil))
				}
			}
			c.a.ADDQImm(x64Regs, int32((a+1)*16))
			c.a.CALLRel(c.pcLabels[0])
			c.a.SUBQImm(x64Regs, int32((a+1)*16))
			if cArg == 2 {
				c.storeReg(a, amd64.R10, amd64.R11)
			}
			c.a.JMP(c.pcLabels[ipc+1])
			c.deferred = append(c.deferred, func() {
				c.a.Bind(lSelfFlush)
				c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxHelperMatFastRec))
				c.a.CALLReg(amd64.R11)
				c.a.XORL(amd64.R8, amd64.R8)
				c.a.JMP(lSelfGo)
				c.a.Bind(lSelfBumpHigh)
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxFastRecHighPtr), amd64.RDX)
				c.a.JMP(lSelfHighOK)
			})
		})
	} else if !c.bp.isVararg && b != 0 && c.baseCallSelf[ipc] == nil {
		lSelf := c.a.NewLabel()
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
		c.a.CMPL(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.E, lSelf)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lSelf)
			c.emitSyncFastRec()
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxTh))
			c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThNFrame))
			c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R9, jitThFramesCap))
			c.a.JCC(amd64.GE, c.cold(ipc))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
			if a > 0 {
				c.a.ADDQImm(amd64.RDX, int32(a))
			}
			c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, 1))
			maxStk := int32(c.bp.maxStack)
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDI, maxStk+int32(nargs+stackSlack)))
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThStackLen))
			c.a.JCC(amd64.G, c.cold(ipc))
			c.a.SUBQImm(x64Poll, 1)
			c.a.JCC(amd64.LE, c.poll(ipc))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
			c.a.ADDQImm(amd64.RCX, jitCFSize)
			lSelfClean := c.a.NewLabel()
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFDirty), 0)
			c.a.JCC(amd64.E, lSelfClean)
			for off := int32(0); off < jitCFSize; off += 8 {
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off), 0)
			}
			c.a.Bind(lSelfClean)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC-jitCFSize), int32(ipc+1))
			c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFClRef), amd64.RAX)
			c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFBase), amd64.RDI)
			c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFFuncIdx), amd64.RDX)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC), 0)
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFNResults), int32(cArg-1))
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFOldPC), -1)
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RCX)
			if nargs < int(c.bp.numParams) {
				for p := nargs; p < int(c.bp.numParams); p++ {
					c.a.MOVQStoreImm32(amd64.BaseDisp(x64Regs, int32((a+1+p)*16)), 0)
					c.a.MOVQStoreImm32(amd64.BaseDisp(x64Regs, int32((a+1+p)*16+8)), int32(tagNil))
				}
			}
			c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R10, 1))
			c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThNFrame), amd64.RAX)
			lSelfHFOK := c.a.NewLabel()
			c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighFrames))
			c.a.JCC(amd64.LE, lSelfHFOK)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighFrames), amd64.RAX)
			c.a.Bind(lSelfHFOK)
			c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.RDI, maxStk))
			c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThTop), amd64.RAX)
			lSelfHSOK := c.a.NewLabel()
			c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighStack))
			c.a.JCC(amd64.LE, lSelfHSOK)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighStack), amd64.RAX)
			c.a.Bind(lSelfHSOK)
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R10)
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
			c.a.ADDQImm(x64Regs, int32((a+1)*16))
			c.a.JMP(c.pcLabels[0])
		})
	}

	// RAX = cl.self; resolve *Closure -> RSI
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx)) // RCX = calleeProtoIdx
	if sc := c.baseCallSelf[ipc]; sc != nil {
		c.tryEmitInlineLeafCall(ipc, a, b, cArg, false, sc)
	}
	if c.hasSelfCall {
		lFastSynced := c.a.NewLabel()
		lDoSync := c.a.NewLabel()
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lDoSync)
		c.a.Bind(lFastSynced)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lDoSync)
			c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxHelperMatFastRec))
			c.a.CALLReg(amd64.R11)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
			c.a.JMP(lFastSynced)
		})
	}
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxJITProtoCap))
	c.a.JCC(amd64.AE, c.cold(ipc))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxJITEntries))
	c.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0)) // R11 = callee native entryPC
	c.a.CMPQImm(amd64.R11, 4096)
	c.a.JCC(amd64.B, c.cold(ipc))

	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxProtos))
	c.a.MOVQLoad(amd64.R8, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0)) // R8 = callee *boundProto
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitBPIsVararg), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))

	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxTh))       // R9 = *Thread
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitThNFrame)) // R10 = newCI
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R9, jitThFramesCap))
	c.a.JCC(amd64.GE, c.cold(ipc))

	// funcIdx -> RDX, newBase -> RDI
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	if a > 0 {
		c.a.ADDQImm(amd64.RDX, int32(a))
	}
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, 1))
	if b == 0 {
		// Open-arg call: actualNargs = th.top - newBase (>= 0).
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThTop))
		c.a.SUBQ(amd64.RCX, amd64.RDI)
		c.a.JCC(amd64.L, c.cold(ipc))
		c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
		c.a.ADDQ(amd64.RAX, amd64.RDI) // frameEnd = newBase + maxStack
		c.a.ADDQ(amd64.RCX, amd64.RAX) // actualNargs + frameEnd
		c.a.ADDQImm(amd64.RCX, stackSlack)
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThStackLen))
		c.a.JCC(amd64.G, c.cold(ipc))
	} else {
		c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
		c.a.ADDQ(amd64.RCX, amd64.RDI) // frameEnd = newBase + maxStack
		c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(nargs+stackSlack)))
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThStackLen))
		c.a.JCC(amd64.G, c.cold(ipc))
	}

	// Poll check before mutating frame state
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, c.poll(ipc))
	if b == 0 {
		c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClSelf))
	}

	// Compute nf = curCF + jitCFSize -> RCX (no IMULQ!)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.ADDQImm(amd64.RCX, jitCFSize)
	lClean := c.a.NewLabel()
	lZeroCF := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFDirty), 0)
	c.a.JCC(amd64.NE, lZeroCF)
	c.a.Bind(lClean)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lZeroCF)
		for off := int32(0); off < jitCFSize; off += 8 {
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, off), 0)
		}
		c.a.JMP(lClean)
	})

	// The running Lua caller is the frame immediately before nf.
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC-jitCFSize), int32(ipc+1))

	// Populate nf (save clRef=RAX, base=RDI, funcIdx=RDX, pc=0, nresults=cArg-1, oldPC=-1)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RCX, jitCFClRef), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFBase), amd64.RDI)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitCFFuncIdx), amd64.RDX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFPC), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFNResults), int32(cArg-1))
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFOldPC), -1)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RCX)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxCurClRef), amd64.RAX)

	// Fill missing params with nil if nargs < numParams (clobbers RAX, RDX, RCX)
	lParamsDone := c.a.NewLabel()
	lFillNil := c.a.NewLabel()
	if b == 0 {
		c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPNumParams))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitThTop))
		c.a.SUBQ(amd64.RDX, amd64.RDI)
		c.a.CMPQ(amd64.RDX, amd64.RAX)
		c.a.JCC(amd64.L, lFillNil)
	} else {
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitBPNumParams), uint8(nargs))
		c.a.JCC(amd64.A, lFillNil)
	}
	c.a.Bind(lParamsDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lFillNil)
		if b != 0 {
			c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPNumParams))
			c.a.MOVImm32(amd64.RDX, uint32(nargs))
		}
		c.a.SUBQ(amd64.RAX, amd64.RDX) // count = nparams - nargs (> 0)
		c.a.ADDQ(amd64.RDX, amd64.RDI) // newBase + nargs
		c.a.SHLQImm(amd64.RDX, 4)
		c.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStack))
		lNilLoop := c.a.NewLabel()
		c.a.Bind(lNilLoop)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, 0), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, 8), int32(tagNil))
		c.a.ADDQImm(amd64.RDX, 16)
		c.a.SUBQImm(amd64.RAX, 1)
		c.a.JCC(amd64.NE, lNilLoop)
		c.a.JMP(lParamsDone)
	})

	// Update Thread nframe & high watermarks (R9=*Thread, R10=newCI, RDI=newBase, R8=*boundProto)
	c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R10, 1))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThNFrame), amd64.RAX)
	lHFOK := c.a.NewLabel()
	lSetHF := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighFrames))
	c.a.JCC(amd64.G, lSetHF)
	c.a.Bind(lHFOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lSetHF)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighFrames), amd64.RAX)
		c.a.JMP(lHFOK)
	})
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.ADDQ(amd64.RAX, amd64.RDI) // frameEnd
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThTop), amd64.RAX)
	lHSOK := c.a.NewLabel()
	lSetHS := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R9, jitThHighStack))
	c.a.JCC(amd64.G, lSetHS)
	c.a.Bind(lHSOK)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lSetHS)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitThHighStack), amd64.RAX)
		c.a.JMP(lHSOK)
	})

	// Switch ctx & pinned regs to callee and tail-jump to R11!
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R10)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.ADDQImm(x64Regs, int32((a+1)*16))

	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lNoUv)
	c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), amd64.RAX)
	c.a.JMP(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), 0)

	c.a.Bind(lCheckBP)
	lSameBP := c.a.NewLabel()
	c.a.CMPQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.JCC(amd64.E, lSameBP)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurBP), amd64.R8)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPConsts))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxConsts), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPIC))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxIC), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxJITPCTables))
	c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RCX, 8, 0))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurPCTable), amd64.RAX)
	c.a.Bind(lSameBP)
	c.a.JMPReg(amd64.R11)

	if !hasStatic {
		return
	}
	// Static builtin calls.
	c.a.Bind(lCheckStatic)
	c.emitSyncFastRec()
	if (cArg == 0 && b != 4 && b != 3) || (cArg != 0 && ((b < 2 && !(b == 0 && cArg == 2)) || cArg < 1 || cArg > 3)) {
		c.a.JMP(c.cold(ipc))
		return
	}
	c.a.CMPQImm(amd64.RDX, int32(tagStaticNative))
	c.a.JCC(amd64.NE, c.cold(ipc))
	lDone := c.pcLabels[ipc+1]
	// Fast inline math.max(a, b) for b==3 && (cArg==2 || cArg==0), matched strictly by intrMathMax.
	if b == 3 && (cArg == 2 || cArg == 0) {
		if c.callHints&hintMax != 0 {
			lNotMax := c.a.NewLabel()
			lMaxFloat := c.a.NewLabel()
			lMaxStore := c.a.NewLabel()
			lMaxKeepA := c.a.NewLabel()
			lMaxKeepAF := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxMaxIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotMax)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotMax)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			c.loadReg(a+2, amd64.R9, amd64.R10)
			c.a.CMPQ(amd64.RDI, amd64.R10)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPQImm(amd64.RDI, int32(tagFloat))
			c.a.JCC(amd64.E, lMaxFloat)
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.NE, c.cold(ipc))
			// int, int: exact Lua 5.5.1 `if a < b then return b end; return a`.
			c.a.CMPQ(amd64.RSI, amd64.R9)
			c.a.JCC(amd64.GE, lMaxKeepA)
			c.a.MOVQ(amd64.RSI, amd64.R9)
			c.a.Bind(lMaxKeepA)
			c.a.JMP(lMaxStore)
			// float, float: NaN -> cold; else `if a < b then return b end; return a` (preserves -0.0 vs +0.0).
			c.a.Bind(lMaxFloat)
			c.a.MOVQToX(amd64.XMM0, amd64.RSI)
			c.a.MOVQToX(amd64.XMM1, amd64.R9)
			c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
			c.a.JCC(amd64.P, c.cold(ipc))
			c.a.JCC(amd64.AE, lMaxKeepAF)
			c.a.MOVQ(amd64.RSI, amd64.R9)
			c.a.Bind(lMaxKeepAF)
			c.a.Bind(lMaxStore)
			c.storeReg(a, amd64.RSI, amd64.RDI)
			if cArg == 0 {
				c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
				c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
				c.a.ADDQImm(amd64.RDX, int32(a+1))
				c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RDX)
			}
			c.a.JMP(lDone)
			c.a.Bind(lNotMax)
		}
		if cArg == 0 {
			c.a.JMP(c.cold(ipc))
			return
		}
	}
	// Fast inline 1-byte string.sub(s, i, i) for b==4 && (cArg==2 || cArg==0).
	if b == 4 && (cArg == 2 || cArg == 0) {
		if c.callHints&hintSub != 0 {
			lNotSub := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStrSubIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotSub)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotSub)
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxByteStrsPtr))
			c.a.TESTQ(amd64.R8, amd64.R8)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			c.a.CMPQImm(amd64.RDI, int32(tagString))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.loadReg(a+2, amd64.RDI, amd64.RCX)
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.loadReg(a+3, amd64.R9, amd64.RCX)
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPQ(amd64.RDI, amd64.R9)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.emitResolveFast(amd64.RSI, amd64.RSI, amd64.RCX) // RSI = *LuaString
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitStrFlags))
			c.a.TESTQImm(amd64.RCX, int32(jitStrFlagExternal))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitStrLen))
			lSubPos := c.a.NewLabel()
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.G, lSubPos)
			c.a.ADDQ(amd64.RDI, amd64.R10)
			c.a.ADDQImm(amd64.RDI, 1)
			c.a.Bind(lSubPos)
			c.a.SUBQImm(amd64.RDI, 1)
			c.a.CMPQ(amd64.RDI, amd64.R10)
			c.a.JCC(amd64.AE, c.cold(ipc))
			c.a.MOVZXBL(amd64.RDI, amd64.Indexed(amd64.RSI, amd64.RDI, 1, jitStrHeaderSize))
			c.a.MOVLLoad(amd64.RDI, amd64.Indexed(amd64.R8, amd64.RDI, 4, 0))
			c.a.TESTL(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.storeRegTagImm(a, amd64.RDI, int32(tagString))
			if cArg == 0 {
				c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxTh))
				c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
				c.a.ADDQImm(amd64.RDX, int32(a+1))
				c.a.MOVQStore(amd64.BaseDisp(amd64.RCX, jitThTop), amd64.RDX)
			}
			c.a.JMP(lDone)
			c.a.Bind(lNotSub)
		}
		if cArg == 0 {
			c.a.JMP(c.cold(ipc))
			return
		}
	}
	// Fast inline open-arg string.byte(s[, i]) and select("#"|i, ...) for b==0 && cArg==2.
	if b == 0 && cArg == 2 {
		if c.callHints&(hintByte|hintSelect) == 0 {
			c.a.JMP(c.cold(ipc))
			return
		}
		if c.callHints&hintByte != 0 {
			lNotByte := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStrByteIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotByte)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotByte)
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxBase))
			c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitThTop))
			c.a.SUBQ(amd64.R11, amd64.R9)
			c.a.SUBQImm(amd64.R11, int32(a+1)) // R11 = nargs
			lArg1 := c.a.NewLabel()
			lArg2 := c.a.NewLabel()
			lHavePos := c.a.NewLabel()
			c.a.CMPQImm(amd64.R11, 1)
			c.a.JCC(amd64.E, lArg1)
			c.a.CMPQImm(amd64.R11, 2)
			c.a.JCC(amd64.E, lArg2)
			c.a.JMP(c.cold(ipc))
			c.a.Bind(lArg1)
			c.a.MOVImm64(amd64.RDI, 1)
			c.a.JMP(lHavePos)
			c.a.Bind(lArg2)
			c.loadReg(a+2, amd64.RDI, amd64.RCX)
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.Bind(lHavePos)
			c.loadReg(a+1, amd64.RSI, amd64.RCX)
			c.a.CMPQImm(amd64.RCX, int32(tagString))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.emitResolveFast(amd64.RSI, amd64.RSI, amd64.RCX)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitStrFlags))
			c.a.TESTQImm(amd64.RCX, int32(jitStrFlagExternal))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitStrLen))
			lPosNonNeg := c.a.NewLabel()
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.GE, lPosNonNeg)
			c.a.ADDQ(amd64.RDI, amd64.R10)
			c.a.ADDQImm(amd64.RDI, 1)
			c.a.Bind(lPosNonNeg)
			c.a.SUBQImm(amd64.RDI, 1)
			c.a.CMPQ(amd64.RDI, amd64.R10)
			c.a.JCC(amd64.AE, c.cold(ipc))
			c.a.MOVZXBL(amd64.RDI, amd64.Indexed(amd64.RSI, amd64.RDI, 1, jitStrHeaderSize))
			// Restore th.top = base + maxStack after consuming open arguments.
			c.a.ADDQImm(amd64.R9, int32(c.bp.maxStack))
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R9)
			c.storeRegTagImm(a, amd64.RDI, int32(tagInt))
			c.a.JMP(lDone)
			c.a.Bind(lNotByte)
		}
		if c.callHints&hintSelect != 0 {
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxSelectIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxBase))
			c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitThTop))
			c.a.SUBQ(amd64.R11, amd64.R9)
			c.a.SUBQImm(amd64.R11, int32(a+1)) // R11 = nargs
			c.a.CMPQImm(amd64.R11, 1)
			c.a.JCC(amd64.L, c.cold(ipc))
			c.a.SUBQImm(amd64.R11, 1) // R11 = extra count (nargs - 1)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			lSelHash := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDI, int32(tagString))
			c.a.JCC(amd64.E, lSelHash)
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.NE, c.cold(ipc))
			// select(i, ...): require 1 <= i <= nargs-1.
			c.a.CMPQImm(amd64.RSI, 1)
			c.a.JCC(amd64.L, c.cold(ipc))
			c.a.CMPQ(amd64.RSI, amd64.R11)
			c.a.JCC(amd64.G, c.cold(ipc))
			c.a.SHLQImm(amd64.RSI, 4)
			c.a.ADDQ(amd64.RSI, x64Regs)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, int32((a+1)*16)))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, int32((a+1)*16+8)))
			c.a.ADDQImm(amd64.R9, int32(c.bp.maxStack))
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R9)
			c.a.MOVQStore(c.regBits(a), amd64.RAX)
			c.a.MOVQStore(c.regTag(a), amd64.RDX)
			c.a.JMP(lDone)
			c.a.Bind(lSelHash)
			c.emitResolveFast(amd64.RSI, amd64.RSI, amd64.RCX)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitStrFlags))
			c.a.TESTQImm(amd64.RCX, int32(jitStrFlagExternal))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPQMemImm(amd64.BaseDisp(amd64.RSI, jitStrLen), 1)
			c.a.JCC(amd64.L, c.cold(ipc))
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitStrHeaderSize), '#')
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.ADDQImm(amd64.R9, int32(c.bp.maxStack))
			c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R9)
			c.storeRegTagImm(a, amd64.R11, int32(tagInt))
			c.a.JMP(lDone)
			return
		}
		c.a.JMP(c.cold(ipc))
		return
	}
	// luaB_assert returns its inputs on success. A statement discards
	// them all. For a single result, specialize only sites identified
	// by Tier-2 feedback. Failed guards leave all arguments untouched.
	if c.callHints&hintAssert != 0 && (cArg == 1 || (cArg == 2 && c.assertCalls[ipc])) {
		lAfterAssert := c.a.NewLabel()
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxAssertIdx))
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lAfterAssert)
		c.a.CMPQ(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.NE, lAfterAssert)
		c.a.MOVQLoad(amd64.RAX, c.regTag(a+1))
		c.a.SUBQImm(amd64.RAX, int32(tagNil))
		c.a.CMPQImm(amd64.RAX, 1)
		c.a.JCC(amd64.BE, c.cold(ipc))
		if cArg == 2 {
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			c.storeReg(a, amd64.RSI, amd64.RDI)
		}
		c.a.JMP(lDone)
		c.a.Bind(lAfterAssert)
	}
	if cArg == 2 {
		if c.callHints&hintSqrt != 0 {
			lCheckAbs := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxSqrtIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lCheckAbs)
			c.a.CMPQ(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lCheckAbs)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			lSqrtF := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDI, int32(tagFloat))
			c.a.JCC(amd64.E, lSqrtF)
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CVTSI2SDQ(amd64.XMM0, amd64.RSI)
			c.a.SQRTSD(amd64.XMM0, amd64.XMM0)
			c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
			c.a.JMP(lDone)
			c.a.Bind(lSqrtF)
			c.a.MOVQToX(amd64.XMM0, amd64.RSI)
			c.a.SQRTSD(amd64.XMM0, amd64.XMM0)
			c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
			c.a.JMP(lDone)
			c.a.Bind(lCheckAbs)
		}
		if c.callHints&hintAbs != 0 {
			lCheckNext := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxAbsIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lCheckNext)
			c.a.CMPQ(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lCheckNext)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			lAbsF := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDI, int32(tagFloat))
			c.a.JCC(amd64.E, lAbsF)
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVQ(amd64.R8, amd64.RSI)
			c.a.NEGQ(amd64.R8)
			c.a.TESTQ(amd64.RSI, amd64.RSI)
			c.a.CMOVQ(amd64.L, amd64.RSI, amd64.R8)
			c.storeRegTagImm(a, amd64.RSI, int32(tagInt))
			c.a.JMP(lDone)
			c.a.Bind(lAbsF)
			c.a.MOVImm64(amd64.R8, ^(uint64(1) << 63))
			c.a.ANDQ(amd64.RSI, amd64.R8)
			c.storeRegTagImm(a, amd64.RSI, int32(tagFloat))
			c.a.JMP(lDone)
			c.a.Bind(lCheckNext)
		}
		if c.callHints&hintFloor != 0 && b == 2 {
			lNotFloor := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxFloorIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotFloor)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotFloor)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			lFloorF := c.a.NewLabel()
			lFloorRetF := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDI, int32(tagFloat))
			c.a.JCC(amd64.E, lFloorF)
			c.a.TESTQ(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.storeRegTagImm(a, amd64.RSI, int32(tagInt))
			c.a.JMP(lDone)
			c.a.Bind(lFloorF)
			c.a.MOVQToX(amd64.XMM0, amd64.RSI)
			c.a.ROUNDSD(amd64.XMM0, amd64.XMM0, 0x09)
			c.a.MOVImm64(amd64.R8, 0xC3E0000000000000)
			c.a.MOVQToX(amd64.XMM1, amd64.R8)
			c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
			c.a.JCC(amd64.P, lFloorRetF)
			c.a.JCC(amd64.B, lFloorRetF)
			c.a.MOVImm64(amd64.R8, 0x43E0000000000000)
			c.a.MOVQToX(amd64.XMM1, amd64.R8)
			c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
			c.a.JCC(amd64.AE, lFloorRetF)
			c.a.CVTTSD2SIQ(amd64.RSI, amd64.XMM0)
			c.storeRegTagImm(a, amd64.RSI, int32(tagInt))
			c.a.JMP(lDone)
			c.a.Bind(lFloorRetF)
			c.a.MOVSDStore(c.regBits(a), amd64.XMM0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFloat))
			c.a.JMP(lDone)
			c.a.Bind(lNotFloor)
		}
		if c.callHints&hintChar != 0 && b == 2 && cArg == 2 {
			lNotChar := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStrCharIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotChar)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotChar)
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxByteStrsPtr))
			c.a.TESTQ(amd64.R8, amd64.R8)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.loadReg(a+1, amd64.RDI, amd64.RCX)
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPQImm(amd64.RDI, 255)
			c.a.JCC(amd64.A, c.cold(ipc))
			c.a.MOVLLoad(amd64.RDI, amd64.Indexed(amd64.R8, amd64.RDI, 4, 0))
			c.a.TESTL(amd64.RDI, amd64.RDI)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.storeRegTagImm(a, amd64.RDI, int32(tagString))
			c.a.JMP(lDone)
			c.a.Bind(lNotChar)
		}
		if c.callHints&hintByte != 0 && (b == 2 || b == 3) {
			lNotByte := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStrByteIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotByte)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotByte)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			c.a.CMPQImm(amd64.RDI, int32(tagString))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.emitResolveFast(amd64.RSI, amd64.RSI, amd64.RCX) // RSI = *LuaString
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitStrFlags))
			c.a.TESTQImm(amd64.RCX, int32(jitStrFlagExternal))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitStrLen))
			if b == 2 {
				c.a.TESTQ(amd64.R10, amd64.R10)
				c.a.JCC(amd64.E, c.cold(ipc))
				c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.RSI, jitStrHeaderSize))
			} else {
				c.loadReg(a+2, amd64.RDI, amd64.RCX)
				c.a.TESTQ(amd64.RCX, amd64.RCX)
				c.a.JCC(amd64.NE, c.cold(ipc))
				lPosNonNeg := c.a.NewLabel()
				c.a.TESTQ(amd64.RDI, amd64.RDI)
				c.a.JCC(amd64.GE, lPosNonNeg)
				c.a.ADDQ(amd64.RDI, amd64.R10)
				c.a.ADDQImm(amd64.RDI, 1)
				c.a.Bind(lPosNonNeg)
				c.a.SUBQImm(amd64.RDI, 1)
				c.a.CMPQ(amd64.RDI, amd64.R10)
				c.a.JCC(amd64.AE, c.cold(ipc))
				c.a.MOVZXBL(amd64.RDI, amd64.Indexed(amd64.RSI, amd64.RDI, 1, jitStrHeaderSize))
			}
			c.storeRegTagImm(a, amd64.RDI, int32(tagInt))
			c.a.JMP(lDone)
			c.a.Bind(lNotByte)
		}
		if c.callHints&hintToString != 0 && b == 2 {
			lNotTS := c.a.NewLabel()
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxToStringIdx))
			c.a.TESTL(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.E, lNotTS)
			c.a.CMPL(amd64.RAX, amd64.RCX)
			c.a.JCC(amd64.NE, lNotTS)
			c.loadReg(a+1, amd64.RSI, amd64.RDI)
			lTSStr := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDI, int32(tagString))
			c.a.JCC(amd64.E, lTSStr)
			c.a.CMPQImm(amd64.RDI, int32(tagFrozenString))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.Bind(lTSStr)
			// Guard stringMetaRef, shapeRef, and hash dictGen match entry snapshot (no __tostring).
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxStrMetaRefPtr))
			c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R8, 0))
			c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxStrMetaRef))
			c.a.CMPL(amd64.R8, amd64.R9)
			c.a.JCC(amd64.NE, c.cold(ipc))
			lTSDone := c.a.NewLabel()
			c.a.TESTL(amd64.R8, amd64.R8)
			c.a.JCC(amd64.E, lTSDone)
			c.emitResolveSmall(amd64.R8, amd64.R9, amd64.RCX)
			c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.R9, jitTblShapeRef))
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxStrMetaShape))
			c.a.CMPL(amd64.R10, amd64.RCX)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.R9, jitTblFlags))
			c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxStrMetaDictGen))
			lTSNoHash := c.a.NewLabel()
			c.a.TESTQImm(amd64.R10, 1<<jitTblFlagHashBit)
			c.a.JCC(amd64.E, lTSNoHash)
			c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.R9, jitTblStorageRef))
			c.a.TESTL(amd64.R9, amd64.R9)
			c.a.JCC(amd64.E, c.cold(ipc))
			c.a.TESTQImm(amd64.R9, -1<<31)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.emitResolveSmall(amd64.R9, amd64.R9, amd64.RCX)
			c.a.CMPQMem(amd64.R11, amd64.BaseDisp(amd64.R9, jitThashDictGen))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.JMP(lTSDone)
			c.a.Bind(lTSNoHash)
			c.a.CMPQImm(amd64.R11, -1)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.Bind(lTSDone)
			c.storeReg(a, amd64.RSI, amd64.RDI)
			c.a.JMP(lDone)
			c.a.Bind(lNotTS)
		}
	}
	if b == 3 && (cArg == 1 || cArg == 2) && !w.K() {
		c.emitCallSetMeta(ipc, a, cArg, lDone)
	}
	if c.callHints&hintPCall != 0 {
		c.emitFastPCall(ipc, a, b, cArg, c.cold(ipc), lDone)
	} else {
		c.a.JMP(c.cold(ipc))
	}
}

// emitVirtualProxySetMeta fuses an anonymous {__index = proto} literal passed
// directly to setmetatable(obj, {__index = proto}) into a zero-allocation
// virtual proxy update via jitCtxHelperCallSetMeta.
func (c *x64Baseline) emitVirtualProxySetMeta(ipc int, m virtualProxySetMetaMatch, lNormal amd64.Label) {
	if c.hasSelfCall {
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lNormal)
	}
	c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxArenaPtr), 0)
	c.a.JCC(amd64.E, lNormal)
	c.loadReg(m.fnReg, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagStaticNative))
	c.a.JCC(amd64.NE, lNormal)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxSetMetaIdx))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lNormal)
	c.a.CMPL(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.NE, lNormal)

	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxIC))
	c.a.TESTQ(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lNormal)
	if off := m.icSlot * jitICSize; off != 0 {
		c.a.ADDQImm(amd64.R8, off)
	}
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICKind), uint8(icTailSetMeta))
	c.a.JCC(amd64.NE, lNormal)

	// Load proto (RCX = protoRef) from closed upvalue or local register.
	if m.protoIsUpval {
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
		c.a.TESTQ(amd64.R9, amd64.R9)
		c.a.JCC(amd64.E, lNormal)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R9, int32(m.protoSrc)*4))
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lNormal)
		c.emitResolveSmall(amd64.RCX, amd64.R9, amd64.RDX)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.R9, jitUvOwnerRef), 0)
		c.a.JCC(amd64.NE, lNormal)
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R9, jitUvClosed+jitValTag), int32(tagTable))
		c.a.JCC(amd64.NE, lNormal)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R9, jitUvClosed+jitValBits))
	} else {
		c.loadReg(m.protoSrc, amd64.RCX, amd64.RDX)
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, lNormal)
	}

	c.loadReg(m.objReg, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lNormal)
	c.a.CMPL(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.E, lNormal)

	if m.isTail {
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFNResults))
		lNResOK := c.a.NewLabel()
		c.a.CMPQImm(amd64.RDX, 1)
		c.a.JCC(amd64.E, lNResOK)
		c.a.CMPQImm(amd64.RDX, -1)
		c.a.JCC(amd64.NE, lNormal)
		c.a.Bind(lNResOK)
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
		c.a.ADDQImm(amd64.RDX, 5+stackSlack)
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThStackLen))
		c.a.JCC(amd64.G, lNormal)
	}

	flags := uint32(1<<31) | (uint32(c.bp.maxStack) << 16) | uint32(m.fnReg+3)
	if m.isTail {
		flags |= 1 << 30
	}
	c.a.MOVImm32(amd64.R10, flags)
	c.loadExtraHelper(amd64.R11, jitCtxHelperCallSetMeta)
	c.a.CALLReg(amd64.R11)
	lHit := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lHit)
	c.a.CMPLImm(amd64.RDX, 2)
	c.a.JCC(amd64.E, c.poll(ipc))
	c.a.JMP(lNormal)

	c.a.Bind(lHit)
	if m.isTail {
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
		c.a.MOVQ(amd64.RDI, amd64.RDX)
		c.a.SHLQImm(amd64.RDI, 4)
		c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 8), int32(tagTable))
		c.a.ADDQImm(amd64.RDX, 1)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThTop), amd64.RDX)
		c.a.MOVQ(amd64.RSI, amd64.R9)
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCI))
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThNFrame), amd64.R9)
		c.a.CMPQMem(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxEntryDepth))
		c.a.JCC(amd64.LE, c.doneLabel())
		c.a.JMP(c.retRestoreLabel())
	} else {
		if m.callC == 2 {
			c.storeRegTagImm(m.fnReg, amd64.RAX, int32(tagTable))
		}
		c.a.JMP(c.pcLabels[m.callIPC+1])
	}
}

// emitCallSetMeta calls the shared trampoline helper for OP_CALL setmetatable(obj, {__index = Proto})
// backed by an icTailSetMeta cache entry. Entry: RAX = fn.bits (tagStaticNative already checked).
func (c *x64Baseline) emitCallSetMeta(ipc, a, cArg int, lDone amd64.Label) {
	if !c.loadICPtr(ipc, amd64.R8) {
		return
	}
	lNotSetMeta := c.a.NewLabel()
	lHit := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxSetMetaIdx))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lNotSetMeta)
	c.a.CMPL(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.NE, lNotSetMeta)

	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICKind), uint8(icTailSetMeta))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.loadReg(a+1, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.loadReg(a+2, amd64.RCX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, c.cold(ipc))
	c.a.CMPL(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.E, c.cold(ipc))

	c.a.MOVImm32(amd64.R10, (uint32(c.bp.maxStack)<<16)|uint32(a+3))
	c.loadExtraHelper(amd64.R11, jitCtxHelperCallSetMeta)
	c.a.CALLReg(amd64.R11)
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lHit)
	c.a.CMPLImm(amd64.RDX, 2)
	c.a.JCC(amd64.E, c.poll(ipc))
	c.a.JMP(c.cold(ipc))

	c.a.Bind(lHit)
	if cArg == 2 {
		c.storeRegTagImm(a, amd64.RAX, int32(tagTable))
	}
	c.a.JMP(lDone)
	c.a.Bind(lNotSetMeta)
}

// emitCallSetMetaHelper validates & commits OP_CALL setmetatable(obj, {__index = Proto}).
// Entry: R8 = *ICEntry (icTailSetMeta), RAX = t.ref, RCX = mt.ref, R10 = (maxStack<<16)|(a+3).
// Exit:  RDX = 0 (hit, RAX preserved), 1 (cold miss), 2 (poll needed before mutation).
func (c *x64Baseline) emitCallSetMetaHelper() {
	lMiss := c.a.NewLabel()
	lPoll := c.a.NewLabel()
	lShapeHit := c.a.NewLabel()
	lPoly := c.a.NewLabel()
	lPolyLoop := c.a.NewLabel()
	lPolyNext := c.a.NewLabel()
	lHSOK := c.a.NewLabel()
	lHFOK := c.a.NewLabel()

	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), amd64.R10)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RCX)

	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitThTopScopeID), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVSLQ(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThTBCList))
	c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.JCC(amd64.GE, lMiss)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThNFrame))
	c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThFramesCap))
	c.a.JCC(amd64.GE, lMiss)

	// Validate t (RAX -> RSI).
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RDX)
	lMetaOK := c.a.NewLabel()
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.E, lMetaOK)
	// Virtual proxy mode (bit 31 of optSpill[0]) may replace an existing virtual proxy.
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
	c.a.TESTQImm(amd64.RDX, -1<<31)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RDX, 1<<jitTblExtraVirtualProxyBit)
	c.a.JCC(amd64.E, lMiss)
	c.a.Bind(lMetaOK)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RDX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICShapeRef))
	c.a.CMPL(amd64.RDX, amd64.R11)
	c.a.JCC(amd64.NE, lPoly)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICTargetShape))
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.R11)
	c.a.JMP(lShapeHit)

	c.a.Bind(lPoly)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICPolyRef))
	c.a.TESTL(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICPolyCount))
	c.a.TESTL(amd64.RDI, amd64.RDI)
	c.a.JCC(amd64.E, lMiss)
	c.emitResolveSmall(amd64.R11, amd64.R11, amd64.RCX)
	c.a.Bind(lPolyLoop)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R11, jitPolyKind), uint8(icTailSetMeta))
	c.a.JCC(amd64.NE, lPolyNext)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R11, jitPolyShapeRef))
	c.a.CMPL(amd64.RDX, amd64.RCX)
	c.a.JCC(amd64.NE, lPolyNext)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R11, jitPolyTargetShape))
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.R11)
	c.a.JMP(lShapeHit)
	c.a.Bind(lPolyNext)
	c.a.ADDQImm(amd64.R11, jitPolySize)
	c.a.SUBLImm(amd64.RDI, 1)
	c.a.JCC(amd64.NE, lPolyLoop)
	c.a.JMP(lMiss)
	c.a.Bind(lShapeHit)

	// Validate mt (RCX -> RDI), or validate proto directly in virtual proxy mode (bit 31).
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	lVirtProxy := c.a.NewLabel()
	lCommitCommon := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
	c.a.TESTQImm(amd64.RDX, -1<<31)
	c.a.JCC(amd64.NE, lVirtProxy)

	c.emitResolveSmall(amd64.RCX, amd64.RDI, amd64.RDX)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblArrLen), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblFlags))
	c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RDI, jitTblSlotsLen), 1)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblStorageRef), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblShapeRef))
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICSlot))
	c.a.CMPL(amd64.RDX, amd64.R11)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDI, jitTblInlineSlots+jitValTag), int32(tagTable))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblInlineSlots+jitValBits))
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICHolderRef))
	c.a.CMPL(amd64.RDX, amd64.R11)
	c.a.JCC(amd64.NE, lMiss)

	// Validate proxy prototype table is not poisoned and already marked proto.
	c.emitResolveSmall(amd64.RDX, amd64.R11, amd64.R10)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R11, jitTblFlags))
	c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagProxyPoisonedBit)
	c.a.JCC(amd64.NE, lMiss)
	c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagIsProtoBit)
	c.a.JCC(amd64.E, lMiss)

	// Poll before committing mutations.
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, lPoll)

	// Commit 5 stores matching State.commitMetatable.
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblFlags))
	c.a.ORQImm(amd64.RDX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit))
	c.a.MOVBStore(amd64.BaseDisp(amd64.RDI, jitTblFlags), amd64.RDX)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblTMFlags))
	c.a.ORQImm(amd64.RDX, 1<<jitTMEqBit)
	c.a.MOVBStore(amd64.BaseDisp(amd64.RDI, jitTblTMFlags), amd64.RDX)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), amd64.RCX)
	c.a.JMP(lCommitCommon)

	c.a.Bind(lVirtProxy)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICHolderRef))
	c.a.CMPL(amd64.RCX, amd64.R11)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.RCX, amd64.R11, amd64.R10)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R11, jitTblFlags))
	c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagProxyPoisonedBit)
	c.a.JCC(amd64.NE, lMiss)
	c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagIsProtoBit)
	c.a.JCC(amd64.E, lMiss)
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, lPoll)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), amd64.RCX)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
	c.a.ORQImm(amd64.RDX, 1<<jitTblExtraVirtualProxyBit)
	c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblExtraFlags), amd64.RDX)

	c.a.Bind(lCommitCommon)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblTMFlags), 0)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), amd64.RDX)
	// Match State.commitMetatable: BarrierBack when mutating a black table.
	lCallSkipBB := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RDX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.E, lCallSkipBB)
	c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
	c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
	c.a.CALLReg(amd64.R11)
	c.a.Bind(lCallSkipBB)

	// Update high-water marks (base + a + 3, nframe + 1) and th.top = base + maxStack (unless bit 30 set).
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
	c.a.MOVQ(amd64.R11, amd64.RDI)
	c.a.ANDQImm(amd64.R11, 0xFFFF)
	c.a.ADDQ(amd64.R11, amd64.RDX)
	c.a.CMPQMem(amd64.R11, amd64.BaseDisp(amd64.R10, jitThHighStack))
	c.a.JCC(amd64.LE, lHSOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThHighStack), amd64.R11)
	c.a.Bind(lHSOK)
	lSkipTop := c.a.NewLabel()
	c.a.TESTQImm(amd64.RDI, 1<<30)
	c.a.JCC(amd64.NE, lSkipTop)
	c.a.SHRQImm(amd64.RDI, 16)
	c.a.ANDQImm(amd64.RDI, 0x3FFF)
	c.a.ADDQ(amd64.RDI, amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThTop), amd64.RDI)
	c.a.Bind(lSkipTop)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThNFrame))
	c.a.ADDQImm(amd64.RDX, 1)
	c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThHighFrames))
	c.a.JCC(amd64.LE, lHFOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThHighFrames), amd64.RDX)
	c.a.Bind(lHFOK)

	c.a.XORL(amd64.RDX, amd64.RDX)
	c.a.RET()

	c.a.Bind(lMiss)
	c.a.MOVImm32(amd64.RDX, 1)
	c.a.RET()

	c.a.Bind(lPoll)
	c.a.MOVImm32(amd64.RDX, 2)
	c.a.RET()
}

// emitGetFieldDictHelper performs an exact short-string hash lookup on a shape-less
// dict/hash table (t.shapeRef == 0 && t.hasHash()), matching Table.hashFindStrSlot.
// Entry: RSI = *Table, RDI = constIdx.
// Exit:  RCX = 1 (hit: RAX = val.bits, RDX = val.tag) or RCX = 0 (miss -> cold).
func (c *x64Baseline) emitGetFieldDictHelper() {
	lMiss := c.a.NewLabel()
	lLoop := c.a.NewLabel()
	lNext := c.a.NewLabel()
	lHit := c.a.NewLabel()
	lSetFieldWalk := c.a.NewLabel()
	lGrowSlots2To4 := c.a.NewLabel()
	lGetTblHashInt := c.a.NewLabel()
	lGetFieldShapeWalk := c.a.NewLabel()
	lBarrierBack := c.a.NewLabel()

	c.a.TESTQImm(amd64.RDI, jitDictOpBarrierBack)
	c.a.JCC(amd64.NE, lBarrierBack)
	c.a.TESTQImm(amd64.RDI, jitDictOpSetFieldWalk)
	c.a.JCC(amd64.NE, lSetFieldWalk)
	c.a.TESTQImm(amd64.RDI, jitDictOpGrowSlots2To4)
	c.a.JCC(amd64.NE, lGrowSlots2To4)
	c.a.TESTQImm(amd64.RDI, jitDictOpGetTblHashInt)
	c.a.JCC(amd64.NE, lGetTblHashInt)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), 0)
	c.a.JCC(amd64.NE, lGetFieldShapeWalk)

	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lMiss)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMetaRef))
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), amd64.RCX)

	c.emitResolveSmall(amd64.R8, amd64.R9, amd64.RCX) // R9 = *tableHash
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R9, jitThashNodesRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThashLsize))
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.SUBQImm(amd64.R11, 1) // R11 = mask
	c.emitResolveFast(amd64.R8, amd64.R8, amd64.RCX) // R8 = &nodes[0]

	// Resolve constant short string key from consts[RDI].
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQ(amd64.RDI, amd64.RAX)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDI, jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, jitValBits))
	c.a.TESTL(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lMiss)
	c.a.TESTQImm(amd64.R9, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.R9, amd64.R10, amd64.RCX) // R10 = *LuaString
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, jitStrKind), uint8(jitKindShortStr))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R10, jitStrFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitStrFlagUnhashedBit)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, jitStrSelf))
	c.a.TESTL(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lMiss)
	c.a.CMPL(amd64.RCX, amd64.R9)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitStrHash))
	c.a.ANDQ(amd64.RDX, amd64.R11) // RDX = idx

	c.a.Bind(lLoop)
	c.a.CMPQ(amd64.RDX, amd64.R11)
	c.a.JCC(amd64.A, lMiss)
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.RDX, amd64.RDX, 4, 0))
	c.a.SHLQImm(amd64.R10, 3) // idx * 40 (jitHNodeSize)
	c.a.ADDQ(amd64.R10, amd64.R8)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lNext)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValBits))
	c.a.CMPL(amd64.RCX, amd64.R9)
	c.a.JCC(amd64.NE, lNext)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValBits))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag))
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.NE, lHit)
	c.a.CMPLMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.Bind(lHit)
	c.a.MOVImm32(amd64.RCX, 1)
	c.a.RET()

	c.a.Bind(lNext)
	c.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.R10, jitHNodeNext))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lMiss)
	c.a.ADDQ(amd64.RDX, amd64.RCX)
	c.a.JMP(lLoop)

	c.a.Bind(lMiss)
	c.a.XORL(amd64.RCX, amd64.RCX)
	c.a.RET()

	// lGetFieldShapeWalk: parent-chain lookup for >5-shape polymorphic GETFIELD/SELF.
	// Entry: RSI=*Table (shapeRef!=0), RDI=constIdx.
	c.a.Bind(lGetFieldShapeWalk)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQ(amd64.RDI, amd64.RAX)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDI, jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, jitValBits)) // key.bits
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVImm32(amd64.RDX, 16)
	lGWLoop := c.a.NewLabel()
	lGWFound := c.a.NewLabel()
	lGWAbsent := c.a.NewLabel()
	lGWNext := c.a.NewLabel()
	lGWCheckProxy := c.a.NewLabel()
	c.a.Bind(lGWLoop)
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lGWAbsent)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.R8, amd64.R10, amd64.RCX) // R10 = *Shape
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitShapeKeyVal+jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lGWNext)
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(amd64.R10, jitShapeKeyVal+jitValBits))
	c.a.JCC(amd64.E, lGWFound)
	c.a.Bind(lGWNext)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R10, jitShapeParentRef))
	c.a.SUBLImm(amd64.RDX, 1)
	c.a.JCC(amd64.NE, lGWLoop)
	c.a.JMP(lMiss)
	c.a.Bind(lGWFound)
	c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.R10, jitShapeSlot))
	c.a.TESTQImm(amd64.RDI, 0x80)
	c.a.JCC(amd64.NE, lMiss)
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.NE, lHit)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.E, lHit)
	c.a.JMP(lGWCheckProxy)
	c.a.Bind(lGWAbsent)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lGWCheckProxy)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.MOVImm32(amd64.RDX, uint32(tagNil))
	c.a.JMP(lHit)

	// lGWCheckProxy: when own slot is nil/absent and meta is a pure {__index = proto} proxy,
	// walk proto's shape (when proto.metaRef == 0) to resolve inherited fields or confirm nil.
	c.a.Bind(lGWCheckProxy)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblMetaRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lMiss)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	lGWHaveProto := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblExtraVirtualProxyBit)
	c.a.JCC(amd64.NE, lGWHaveProto)
	c.emitResolveSmall(amd64.R8, amd64.R10, amd64.RCX) // R10 = *meta Table
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R10, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIndexProxyBit)
	c.a.JCC(amd64.E, lMiss)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.R10, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.R10, jitTblStorageRef), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, jitTblSlotsLen), 1)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitTblInlineSlots+jitValTag), int32(tagTable))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R10, jitTblInlineSlots+jitValBits))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lMiss)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.a.Bind(lGWHaveProto)
	c.emitResolveSmall(amd64.R8, amd64.RSI, amd64.RCX) // RSI = *proto Table
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVImm32(amd64.RDX, 16)
	lGWPLoop := c.a.NewLabel()
	lGWPFound := c.a.NewLabel()
	lGWPAbsent := c.a.NewLabel()
	lGWPNext := c.a.NewLabel()
	c.a.Bind(lGWPLoop)
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lGWPAbsent)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.R8, amd64.R10, amd64.RCX) // R10 = *Shape
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitShapeKeyVal+jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lGWPNext)
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(amd64.R10, jitShapeKeyVal+jitValBits))
	c.a.JCC(amd64.E, lGWPFound)
	c.a.Bind(lGWPNext)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R10, jitShapeParentRef))
	c.a.SUBLImm(amd64.RDX, 1)
	c.a.JCC(amd64.NE, lGWPLoop)
	c.a.JMP(lMiss)
	c.a.Bind(lGWPFound)
	c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.R10, jitShapeSlot))
	c.a.TESTQImm(amd64.RDI, 0x80)
	c.a.JCC(amd64.NE, lMiss)
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
	c.a.JMP(lHit)
	c.a.Bind(lGWPAbsent)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.MOVImm32(amd64.RDX, uint32(tagNil))
	c.a.JMP(lHit)

	// lSetFieldWalk: parent-chain lookup for >5-shape SETFIELD (overwrite own slot or nil-absent no-op).
	// Entry: RSI=*Table (shapeRef!=0, !isProto), RDI=constIdx|jitDictOpSetFieldWalk, RAX=valBits, RDX=valTag.
	c.a.Bind(lSetFieldWalk)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDX)
	c.a.ANDLImm(amd64.RDI, 0xffff)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxConsts))
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQ(amd64.RDI, amd64.RAX)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDI, jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RDI, jitValBits))
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
	c.a.MOVImm32(amd64.RDX, 16)
	lSWLoop := c.a.NewLabel()
	lSWFound := c.a.NewLabel()
	lSWAbsent := c.a.NewLabel()
	lSWNext := c.a.NewLabel()
	lSWNoNewIdxOK := c.a.NewLabel()
	c.a.Bind(lSWLoop)
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lSWAbsent)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.R8, amd64.R10, amd64.RCX)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitShapeKeyVal+jitValTag), int32(tagString))
	c.a.JCC(amd64.NE, lSWNext)
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(amd64.R10, jitShapeKeyVal+jitValBits))
	c.a.JCC(amd64.E, lSWFound)
	c.a.Bind(lSWNext)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R10, jitShapeParentRef))
	c.a.SUBLImm(amd64.RDX, 1)
	c.a.JCC(amd64.NE, lSWLoop)
	c.a.JMP(lMiss)
	c.a.Bind(lSWFound)
	c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.R10, jitShapeSlot))
	c.a.TESTQImm(amd64.RDI, 0x80)
	c.a.JCC(amd64.NE, lMiss)
	c.emitTableSlotAddr(amd64.RSI, amd64.RDI, amd64.R10, amd64.R11)
	lSWWrite := c.a.NewLabel()
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
	c.a.JCC(amd64.NE, lSWWrite)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblMetaRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lSWWrite)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblExtraVirtualProxyBit)
	c.a.JCC(amd64.NE, lSWWrite)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.R8, amd64.R8, amd64.RCX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitTblTMFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTMNewIndexBit)
	c.a.JCC(amd64.NE, lSWWrite)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIndexProxyBit)
	c.a.JCC(amd64.E, lMiss)
	c.a.Bind(lSWWrite)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	lSWBarOK := c.a.NewLabel()
	lSWDoBar := c.a.NewLabel()
	c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.RDX, -int32(tagFirstGC)))
	c.a.CMPQImm(amd64.R11, int32(tagLastGC-tagFirstGC))
	c.a.JCC(amd64.A, lSWBarOK)
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lSWDoBar)
	c.a.Bind(lSWBarOK)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.JMP(lHit)
	c.a.Bind(lSWDoBar)
	lSWBBSkipLink := c.a.NewLabel()
	lSWBBSkipAge := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.MOVQ(amd64.R8, amd64.RCX)
	c.a.SHRQImm(amd64.R8, jitAgeShift)
	c.a.ANDLImm(amd64.R8, 7)
	c.a.ANDQImm(amd64.RCX, ^int32(jitMarkColorMask))
	c.a.CMPLImm(amd64.R8, int32(jitAgeTouched2))
	c.a.JCC(amd64.E, lSWBBSkipLink)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R9, arena.JITOffCollectorGrayAgain))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, arena.JITOffWorkLink), amd64.R11)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblSelf))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, arena.JITOffCollectorGrayAgain), amd64.R11)
	c.a.Bind(lSWBBSkipLink)
	c.a.CMPLImm(amd64.R8, int32(jitAgeSurvival))
	c.a.JCC(amd64.BE, lSWBBSkipAge)
	c.a.ANDQImm(amd64.RCX, ^int32(jitAgeMask))
	c.a.ORQImm(amd64.RCX, int32(jitAgeTouched1<<jitAgeShift))
	c.a.Bind(lSWBBSkipAge)
	c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblMark), amd64.RCX)
	c.a.JMP(lSWBarOK)
	c.a.Bind(lSWAbsent)
	c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), int32(tagNil))
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblMetaRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lSWNoNewIdxOK)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblExtraVirtualProxyBit)
	c.a.JCC(amd64.NE, lSWNoNewIdxOK)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.emitResolveSmall(amd64.R8, amd64.R8, amd64.RCX)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitTblTMFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTMNewIndexBit)
	c.a.JCC(amd64.NE, lSWNoNewIdxOK)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIndexProxyBit)
	c.a.JCC(amd64.E, lMiss)
	c.a.Bind(lSWNoNewIdxOK)
	c.a.JMP(lHit)

	// lGrowSlots2To4: grow inlineSlots[2] -> external [4]Value OR external [cap] -> [2*cap] (cap in {4,8,16,32})
	// on icAddSlot when slotsLen == slotsCap.
	// Entry: RSI=*Table, RAX=valBits, RDX=valTag, R9=targetShapeRef.
	c.a.Bind(lGrowSlots2To4)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RCX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.TESTQ(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblSlotsCap))
	lGSExt := c.a.NewLabel()
	c.a.TESTL(amd64.R10, amd64.R10)
	c.a.JCC(amd64.NE, lGSExt)

	// Inline [2] -> external [4] (64B).
	c.a.CMPLImm(amd64.RCX, 2)
	c.a.JCC(amd64.NE, lMiss)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblSlotsLen), 2)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.SUBQImm(amd64.R10, 64)
	c.a.CMPQMem(amd64.R10, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, lMiss)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), amd64.RSI)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24), amd64.R9)
	c.a.MOVQ(amd64.RSI, amd64.R11) // RSI = arenaPtr, R8 = collectorPtr
	cls64, need64, w64, wi64 := arena.ClassInfo(64)
	c.emitRawAllocInline(lMiss, cls64, need64, w64, wi64) // RAX=ref, R10=ptr
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16))
	for off := int32(0); off < 32; off += 8 {
		c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblInlineSlots+off))
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, off), amd64.RCX)
	}
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, jitTblInlineSlots+0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, jitTblInlineSlots+8), int32(tagNil))
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, jitTblInlineSlots+16), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, jitTblInlineSlots+24), int32(tagNil))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 32), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 40), amd64.RDX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 48), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 56), int32(tagNil))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblStorageRef), amd64.RAX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblSlotsLen), 3)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblSlotsCap), 4)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), amd64.R9)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblTMFlags), 0)
	c.a.JMP(lHit)

	// External [oldCap] -> [2*oldCap] for oldCap in {4, 8, 16, 32} (newBytes <= 1024).
	// Entry: RSI=*Table, R10=oldRef(!=0), RCX=oldCap, RAX=valBits, RDX=valTag, R9=targetShapeRef, R11=arenaPtr.
	c.a.Bind(lGSExt)
	c.a.TESTQImm(amd64.R10, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVZXBL(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblSlotsLen))
	c.a.CMPL(amd64.R8, amd64.RCX)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16), amd64.RSI)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24), amd64.R9)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32), amd64.R10) // oldRef
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56), amd64.RCX) // oldCap
	c.a.MOVQ(amd64.R11, amd64.RCX)
	c.a.SHLQImm(amd64.R11, 4)                                           // R11 = oldBytes
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40), amd64.R11) // oldBytes

	// Check oldMeta: inAvail != 0 && liveCount > 1 (preserves single-slot hysteresis invariant).
	c.a.MOVL(amd64.RCX, amd64.R10)
	c.a.SHRLImm(amd64.RCX, jitArenaWordBits)
	c.a.IMULQImm(amd64.R10, amd64.RCX, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, arena.JITOffMetaInAvail), 0)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVZXWL(amd64.RCX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaLiveCount))
	c.a.CMPLImm(amd64.RCX, 1)
	c.a.JCC(amd64.BE, lMiss)

	// Check GC debt budget for newBytes = oldBytes * 2 before allocating.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebtThresh))
	c.a.SUBQ(amd64.RCX, amd64.R11)
	c.a.SUBQ(amd64.RCX, amd64.R11)
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R8, arena.JITOffCollectorDebt))
	c.a.JCC(amd64.LE, lMiss)

	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr)) // RSI = arenaPtr, R8 = collectorPtr
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R10, arena.JITOffMetaClass))
	lGSAfterAlloc := c.a.NewLabel()
	for _, oldCap := range []int{4, 8, 16, 32} {
		sz := oldCap * 16
		oldCls, oldNeed, _, oldWordsInv := arena.ClassInfo(sz)
		newCls, newNeed, newWords, newWordsInv := arena.ClassInfo(sz * 2)
		if oldNeed != sz || newNeed != sz*2 {
			continue
		}
		lNextGS := c.a.NewLabel()
		c.a.CMPLImm(amd64.R11, int32(sz))
		c.a.JCC(amd64.NE, lNextGS)
		c.a.CMPLImm(amd64.RDX, int32(oldCls))
		c.a.JCC(amd64.NE, lMiss)
		c.a.MOVImm32(amd64.RCX, oldWordsInv)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48), amd64.RCX)
		c.emitRawAllocInline(lMiss, newCls, newNeed, newWords, newWordsInv) // RAX=newRef, R10=newPtr
		c.a.JMP(lGSAfterAlloc)
		c.a.Bind(lNextGS)
	}
	c.a.JMP(lMiss)

	c.a.Bind(lGSAfterAlloc)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64), amd64.RAX) // newRef
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+72), amd64.R10) // newPtr

	// Copy oldBytes from oldPtr to newPtr.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32)) // oldRef
	c.emitResolveSmall(amd64.R8, amd64.RSI, amd64.RCX)                  // RSI = oldPtr
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40))  // oldBytes
	c.a.MOVQ(amd64.RDX, amd64.RCX)
	c.a.SHRQImm(amd64.RDX, 3)
	c.a.MOVQ(amd64.RDI, amd64.R10)
	c.a.MOVQ(amd64.R9, amd64.RSI)
	lGSCopy := c.a.NewLabel()
	c.a.Bind(lGSCopy)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R9, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.R11)
	c.a.ADDQImm(amd64.R9, 8)
	c.a.ADDQImm(amd64.RDI, 8)
	c.a.SUBQImm(amd64.RDX, 1)
	c.a.JCC(amd64.NE, lGSCopy)

	// Free oldRef back into oldMeta.freeHead (inAvail!=0 && liveCount>1).
	c.a.MOVL(amd64.RAX, amd64.R8)
	c.a.SHRLImm(amd64.RAX, jitArenaWordBits)
	c.a.IMULQImm(amd64.RDI, amd64.RAX, arena.JITPageMetaSize)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxPageMeta))
	c.a.MOVL(amd64.RDX, amd64.R8)
	c.a.ANDLImm(amd64.RDX, jitArenaWordMask)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+48)) // oldWordsInv
	c.a.IMULQ(amd64.RDX, amd64.R11)
	c.a.SHRQImm(amd64.RDX, 32)
	c.a.MOVQ(amd64.R9, amd64.RDX)
	c.a.SHRQImm(amd64.R9, 6)
	c.a.ANDLImm(amd64.RDX, 63)
	c.a.MOVQ(amd64.RCX, amd64.RDX)
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.NOTQ(amd64.R11)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveBitsData))
	c.a.MOVQLoad(amd64.RDX, amd64.Indexed(amd64.RAX, amd64.R9, 8, 0))
	c.a.ANDQ(amd64.RDX, amd64.R11)
	c.a.MOVQStore(amd64.Indexed(amd64.RAX, amd64.R9, 8, 0), amd64.RDX)
	c.a.MOVZXWL(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount))
	c.a.SUBLImm(amd64.RAX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaLiveCount), amd64.RAX)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
	c.a.MOVLStore(amd64.BaseDisp(amd64.RDI, arena.JITOffMetaFreeHead), amd64.R8)

	// Update Arena, Ledger, Collector accounting for freed oldBytes.
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxArenaPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffArenaAllocBytes))
	c.a.SUBQ(amd64.RAX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffArenaAllocBytes), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffArenaLiveObjects))
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffArenaLiveObjects), amd64.RAX)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxLedgerPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive))
	c.a.SUBQ(amd64.RAX, amd64.RCX)
	lGSLiveOK := c.a.NewLabel()
	c.a.JCC(amd64.AE, lGSLiveOK)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.Bind(lGSLiveOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffLedgerLive), amd64.RAX)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RDI, arena.JITOffCollectorDebt))
	c.a.SUBQ(amd64.RAX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, arena.JITOffCollectorDebt), amd64.RAX)

	// Write new slot value at oldBytes, nil-fill [oldBytes+16 .. newBytes), commit Table header.
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+72)) // newPtr
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+40)) // oldBytes
	c.a.ADDQ(amd64.R10, amd64.RCX)                                     // R10 = &dst[oldCap]
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 8), amd64.RDX)
	c.a.ADDQImm(amd64.R10, 16)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+56)) // oldCap (>= 4)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, -1))                 // count = oldCap - 1
	lGSNil := c.a.NewLabel()
	c.a.Bind(lGSNil)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, 8), int32(tagNil))
	c.a.ADDQImm(amd64.R10, 16)
	c.a.SUBQImm(amd64.RCX, 1)
	c.a.JCC(amd64.NE, lGSNil)

	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+16)) // tblPtr
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+64)) // newRef
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblStorageRef), amd64.RAX)
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RDX, 1))
	c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblSlotsLen), amd64.RCX)
	c.a.SHLLImm(amd64.RDX, 1)
	c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblSlotsCap), amd64.RDX)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+24))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), amd64.R9)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblTMFlags), 0)
	c.a.JMP(lHit)

	// lGetTblHashInt: exact int-key hash lookup for OP_GETTABLE/OP_GETI when hasHash() && idx >= arrCap.
	// Entry: RSI=*Table, RDI=jitDictOpGetTblHashInt, RAX=int64 key.
	c.a.Bind(lGetTblHashInt)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitTblStorageRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lMiss)
	c.a.TESTQImm(amd64.R8, -1<<31)
	c.a.JCC(amd64.NE, lMiss)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMetaRef))
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RAX) // key
	c.emitResolveSmall(amd64.R8, amd64.R9, amd64.RCX)
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.R9, jitThashNodesRef))
	c.a.TESTL(amd64.R8, amd64.R8)
	c.a.JCC(amd64.E, lMiss)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R9, jitThashLsize))
	c.a.MOVImm32(amd64.R11, 1)
	c.a.SHLQCL(amd64.R11)
	c.a.SUBQImm(amd64.R11, 1) // R11 = mask
	c.emitResolveFast(amd64.R8, amd64.R8, amd64.RCX)
	c.a.MOVQ(amd64.RDI, amd64.R11)
	c.a.ORQImm(amd64.RDI, 1) // RDI = mod
	c.a.XORL(amd64.RDX, amd64.RDX)
	c.a.DIVQ(amd64.RDI) // RDX = idx
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8)) // key
	lGHLoop := c.a.NewLabel()
	lGHNext := c.a.NewLabel()
	lGHAbsent := c.a.NewLabel()
	c.a.Bind(lGHLoop)
	c.a.CMPQ(amd64.RDX, amd64.R11)
	c.a.JCC(amd64.A, lMiss)
	c.a.LEAQ(amd64.R10, amd64.Indexed(amd64.RDX, amd64.RDX, 4, 0))
	c.a.SHLQImm(amd64.R10, 3)
	c.a.ADDQ(amd64.R10, amd64.R8)
	c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValTag), int32(tagInt))
	c.a.JCC(amd64.NE, lGHNext)
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(amd64.R10, jitHNodeKey+jitValBits))
	c.a.JCC(amd64.NE, lGHNext)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValBits))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitHNodeVal+jitValTag))
	c.a.CMPQImm(amd64.RDX, int32(tagNil))
	c.a.JCC(amd64.NE, lHit)
	c.a.CMPLMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), 0)
	c.a.JCC(amd64.E, lHit)
	c.a.JMP(lMiss)
	c.a.Bind(lGHNext)
	c.a.MOVSLQ(amd64.RCX, amd64.BaseDisp(amd64.R10, jitHNodeNext))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lGHAbsent)
	c.a.ADDQ(amd64.RDX, amd64.RCX)
	c.a.JMP(lGHLoop)
	c.a.Bind(lGHAbsent)
	c.a.CMPLMemImm(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), 0)
	c.a.JCC(amd64.NE, lMiss)
	c.a.XORL(amd64.RAX, amd64.RAX)
	c.a.MOVImm32(amd64.RDX, uint32(tagNil))
	c.a.JMP(lHit)

	// lBarrierBack: exact inline Collector.BarrierBack(tbl.self).
	// Entry: RSI=*Table, RDI=jitDictOpBarrierBack.
	// Preserves RAX, RDX, RSI, R10; clobbers RCX, R8, R9, R11.
	c.a.Bind(lBarrierBack)
	lBBRet := c.a.NewLabel()
	lBBSkipLink := c.a.NewLabel()
	lBBSkipAge := c.a.NewLabel()
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblMark))
	c.a.TESTQImm(amd64.RCX, 1<<jitMarkBlackBit)
	c.a.JCC(amd64.E, lBBRet)
	c.a.MOVQ(amd64.R8, amd64.RCX)
	c.a.SHRQImm(amd64.R8, jitAgeShift)
	c.a.ANDLImm(amd64.R8, 7)
	c.a.ANDQImm(amd64.RCX, ^int32(jitMarkColorMask))
	c.a.CMPLImm(amd64.R8, int32(jitAgeTouched2))
	c.a.JCC(amd64.E, lBBSkipLink)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCollectorPtr))
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R9, arena.JITOffCollectorGrayAgain))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, arena.JITOffWorkLink), amd64.R11)
	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblSelf))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, arena.JITOffCollectorGrayAgain), amd64.R11)
	c.a.Bind(lBBSkipLink)
	c.a.CMPLImm(amd64.R8, int32(jitAgeSurvival))
	c.a.JCC(amd64.BE, lBBSkipAge)
	c.a.ANDQImm(amd64.RCX, ^int32(jitAgeMask))
	c.a.ORQImm(amd64.RCX, int32(jitAgeTouched1<<jitAgeShift))
	c.a.Bind(lBBSkipAge)
	c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblMark), amd64.RCX)
	c.a.Bind(lBBRet)
	c.a.RET()
}

func (c *x64Baseline) emitTableSlotsBase(tbl, dst, tmp amd64.Reg, alwaysExternal bool) {
	c.a.MOVLLoad(dst, amd64.BaseDisp(tbl, jitTblStorageRef))
	if alwaysExternal {
		c.emitResolveSmall(dst, dst, tmp)
		return
	}
	ext, done := c.a.NewLabel(), c.a.NewLabel()
	c.a.TESTL(dst, dst)
	c.a.JCC(amd64.NE, ext)
	c.a.LEAQ(dst, amd64.BaseDisp(tbl, jitTblInlineSlots))
	c.a.JMP(done)
	c.a.Bind(ext)
	c.emitResolveSmall(dst, dst, tmp)
	c.a.Bind(done)
}

func (c *x64Baseline) evalLeafIdxArgs(args []fusedLeafArg, ex leafIndexExpr, dst amd64.Reg) {
	a1 := args[ex.p1]
	delta := int64(ex.imm - 1)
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
			c.a.MOVQLoad(dst, c.regBits(a2.srcReg))
			if v != 0 {
				if v >= -1<<31 && v < 1<<31 {
					c.a.ADDQImm(dst, int32(v))
				} else {
					c.a.MOVImm64(amd64.RCX, uint64(v))
					c.a.ADDQ(dst, amd64.RCX)
				}
			}
			return
		case leafExprSub:
			a2 := args[ex.p2]
			if a2.kind == fusedArgInt {
				c.a.MOVImm64(dst, uint64(v-a2.constVal))
				return
			}
			c.a.MOVImm64(dst, uint64(v))
			c.a.SUBQMem(dst, c.regBits(a2.srcReg))
			return
		}
	}
	c.a.MOVQLoad(dst, c.regBits(a1.srcReg))
	switch ex.kind {
	case leafExprAdd:
		a2 := args[ex.p2]
		if a2.kind == fusedArgInt {
			delta += a2.constVal
		} else {
			c.a.ADDQMem(dst, c.regBits(a2.srcReg))
		}
	case leafExprSub:
		a2 := args[ex.p2]
		if a2.kind == fusedArgInt {
			delta -= a2.constVal
		} else {
			c.a.SUBQMem(dst, c.regBits(a2.srcReg))
		}
	}
	if delta != 0 {
		if delta >= -1<<31 && delta < 1<<31 {
			c.a.ADDQImm(dst, int32(delta))
		} else {
			c.a.MOVImm64(amd64.RCX, uint64(delta))
			c.a.ADDQ(dst, amd64.RCX)
		}
	}
}

func (c *x64Baseline) emitPolyLeafSlot(tblReg amd64.Reg, plan *baselineLeafPlan, primarySlot uint16, altSlots [3]uint16, dstReg, tmpReg amd64.Reg) {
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
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8))
	c.a.MOVImm32(amd64.RDI, uint32(primarySlot))
	for i := range int(plan.altShapeCount) {
		c.a.MOVImm32(tmpReg, uint32(altSlots[i]))
		c.a.CMPLImm(amd64.RCX, int32(plan.altShapes[i]))
		c.a.CMOVQ(amd64.E, amd64.RDI, tmpReg)
	}
	c.emitTableSlotAddr(tblReg, amd64.RDI, dstReg, tmpReg)
}

func (c *x64Baseline) emitFusedSelfLeaf(fp *fusedSelfLeafPlan) {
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
		c.a.JMP(c.pcLabels[fp.selfPC+1])
	})

	// Guard receiver is a table with expected canonical shape.
	c.loadReg(fp.selfReg, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lBail)
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), int32(sc.ShapeRef))
	c.a.JCC(amd64.NE, lBail)

	slotsResolved := false
	if sc.IsProtoVal {
		c.a.MOVImm64(amd64.RCX, sc.ProtoEpoch)
		c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
		c.a.JCC(amd64.NE, lBail)
	} else {
		// Own-slot method on self: resolve slots base once into R8 and verify closure protoIdx.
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
		c.emitTableSlotsBase(amd64.RSI, amd64.R8, amd64.RCX, maxSlot >= maxInlineRecord)
		slotsResolved = true
		slotOff := int32(sc.Slot) * 16
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, slotOff+jitValTag), int32(tagClosure))
		c.a.JCC(amd64.NE, lBail)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, slotOff))
		c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.R10)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RCX, jitClProtoIdx), int32(sc.MethodProtoIdx))
		c.a.JCC(amd64.NE, lBail)
	}

	c.emitSelfLeafBody(fp.callPC, fp.callA, fp.callC, fp.selfReg, false, sc, plan, fp.args[:plan.numParams], lBail, slotsResolved)
}

func (c *x64Baseline) tryEmitInlineLeafCall(ipc, a, b, cArg int, isTail bool, sc *ir.SelfCall) bool {
	plan := analyzeBaselineLeafMethod(sc)
	if !baselineLeafPlanFitsCall(plan, b, cArg, isTail) {
		return false
	}

	lNormal := c.a.NewLabel()
	lRestore := c.a.NewLabel()
	c.a.CMPLImm(amd64.RCX, int32(sc.MethodProtoIdx))
	c.a.JCC(amd64.NE, lNormal)

	finish1 := func(bitsReg, tagReg amd64.Reg) {
		if isTail {
			if bitsReg != amd64.R10 {
				c.a.MOVQ(amd64.R10, bitsReg)
			}
			if tagReg != amd64.R11 {
				c.a.MOVQ(amd64.R11, tagReg)
			}
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeReg(a, bitsReg, tagReg)
			}
			c.a.JMP(c.pcLabels[ipc+1])
		}
	}
	finish1TagImm := func(bitsReg amd64.Reg, tag int32) {
		if isTail {
			if bitsReg != amd64.R10 {
				c.a.MOVQ(amd64.R10, bitsReg)
			}
			c.a.MOVImm32(amd64.R11, uint32(tag))
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeRegTagImm(a, bitsReg, tag)
			}
			c.a.JMP(c.pcLabels[ipc+1])
		}
	}

	if plan.kind == leafPlanGeneralDAG {
		c.emitInlineDAG(ipc, a, cArg, isTail, plan.dag, lRestore)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRestore)
			c.loadReg(a, amd64.RAX, amd64.RDX)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
			c.a.JMP(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	if plan.kind == leafPlanCallCmp3 {
		c.loadReg(a+1, amd64.RAX, amd64.RDX)
		c.loadReg(a+2, amd64.R8, amd64.R9)
		lCmpFloat := c.a.NewLabel()
		lCmpStore := c.a.NewLabel()
		lCmpZero := c.a.NewLabel()
		lCmpNeg := c.a.NewLabel()
		lCmpPos := c.a.NewLabel()
		lCmpUnord := c.a.NewLabel()
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.NE, lCmpFloat)
		c.a.TESTQ(amd64.R9, amd64.R9)
		c.a.JCC(amd64.NE, lRestore)
		c.a.XORL(amd64.RCX, amd64.RCX)
		c.a.CMPQ(amd64.RAX, amd64.R8)
		c.a.JCC(amd64.E, lCmpStore)
		c.a.JCC(amd64.L, lCmpNeg)
		c.a.JMP(lCmpPos)

		c.a.Bind(lCmpFloat)
		c.a.CMPQImm(amd64.RDX, int32(tagFloat))
		c.a.JCC(amd64.NE, lRestore)
		c.a.CMPQImm(amd64.R9, int32(tagFloat))
		c.a.JCC(amd64.NE, lRestore)
		c.a.MOVQToX(amd64.XMM0, amd64.RAX)
		c.a.MOVQToX(amd64.XMM1, amd64.R8)
		c.a.UCOMISD(amd64.XMM0, amd64.XMM1)
		c.a.JCC(amd64.P, lCmpUnord)
		c.a.JCC(amd64.E, lCmpZero)
		c.a.JCC(amd64.B, lCmpNeg)
		c.a.Bind(lCmpPos)
		c.a.MOVImm32(amd64.RCX, 1)
		c.a.JMP(lCmpStore)
		c.a.Bind(lCmpZero)
		c.a.XORL(amd64.RCX, amd64.RCX)
		c.a.JMP(lCmpStore)
		c.a.Bind(lCmpNeg)
		c.a.MOVImm64(amd64.RCX, ^uint64(0))
		c.a.Bind(lCmpStore)
		finish1TagImm(amd64.RCX, int32(tagInt))
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lCmpUnord)
			c.a.UCOMISD(amd64.XMM0, amd64.XMM0)
			c.a.JCC(amd64.P, lCmpNeg)
			c.a.JMP(lCmpPos)
			c.a.Bind(lRestore)
			c.loadReg(a, amd64.RAX, amd64.RDX)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
			c.a.JMP(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	if plan.kind == leafPlanCallArith2 {
		lhs, rhs := a+1, a+2
		if plan.arithSwap {
			lhs, rhs = a+2, a+1
		}
		c.loadReg(lhs, amd64.RAX, amd64.RDX)
		c.loadReg(rhs, amd64.R8, amd64.R9)
		isBit := plan.arithOp == bytecode.OP_BAND || plan.arithOp == bytecode.OP_BOR ||
			plan.arithOp == bytecode.OP_BXOR || plan.arithOp == bytecode.OP_SHL || plan.arithOp == bytecode.OP_SHR
		if isBit {
			c.a.TESTQ(amd64.RDX, amd64.RDX)
			c.a.JCC(amd64.NE, lRestore)
			c.a.TESTQ(amd64.R9, amd64.R9)
			c.a.JCC(amd64.NE, lRestore)
			switch plan.arithOp {
			case bytecode.OP_BAND:
				c.a.ANDQ(amd64.RAX, amd64.R8)
			case bytecode.OP_BOR:
				c.a.ORQ(amd64.RAX, amd64.R8)
			case bytecode.OP_BXOR:
				c.a.XORQ(amd64.RAX, amd64.R8)
			case bytecode.OP_SHL:
				c.a.MOVQ(amd64.RCX, amd64.R8)
				c.emitLuaShiftRAXByRCX(true)
			case bytecode.OP_SHR:
				c.a.MOVQ(amd64.RCX, amd64.R8)
				c.emitLuaShiftRAXByRCX(false)
			}
			finish1TagImm(amd64.RAX, int32(tagInt))
			c.deferred = append(c.deferred, func() {
				c.a.Bind(lRestore)
				c.loadReg(a, amd64.RAX, amd64.RDX)
				c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
				c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
				c.a.JMP(lNormal)
			})
			c.a.Bind(lNormal)
			return true
		}
		lArithFloat := c.a.NewLabel()
		c.a.TESTQ(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.NE, lArithFloat)
		c.a.TESTQ(amd64.R9, amd64.R9)
		c.a.JCC(amd64.NE, lRestore)
		switch plan.arithOp {
		case bytecode.OP_ADD:
			c.a.ADDQ(amd64.RAX, amd64.R8)
		case bytecode.OP_SUB:
			c.a.SUBQ(amd64.RAX, amd64.R8)
		case bytecode.OP_MUL:
			c.a.IMULQ(amd64.RAX, amd64.R8)
		}
		finish1TagImm(amd64.RAX, int32(tagInt))

		c.a.Bind(lArithFloat)
		c.a.CMPQImm(amd64.RDX, int32(tagFloat))
		c.a.JCC(amd64.NE, lRestore)
		c.a.CMPQImm(amd64.R9, int32(tagFloat))
		c.a.JCC(amd64.NE, lRestore)
		c.a.MOVQToX(amd64.XMM0, amd64.RAX)
		c.a.MOVQToX(amd64.XMM1, amd64.R8)
		switch plan.arithOp {
		case bytecode.OP_ADD:
			c.a.ADDSD(amd64.XMM0, amd64.XMM1)
		case bytecode.OP_SUB:
			c.a.SUBSD(amd64.XMM0, amd64.XMM1)
		case bytecode.OP_MUL:
			c.a.MULSD(amd64.XMM0, amd64.XMM1)
		}
		c.a.MOVQFromX(amd64.RAX, amd64.XMM0)
		finish1TagImm(amd64.RAX, int32(tagFloat))
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRestore)
			c.loadReg(a, amd64.RAX, amd64.RDX)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
			c.a.JMP(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	// Guard self is table with expected canonical shape (or up to 4 polymorphic shapes).
	c.loadReg(a+1, amd64.RAX, amd64.RDX)
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lRestore)
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table
	if plan.altShapeCount == 0 {
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), int32(plan.shapeRef))
		c.a.JCC(amd64.NE, lRestore)
	} else {
		lShapeOK := c.a.NewLabel()
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
		c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+30*8), amd64.RCX)
		c.a.CMPLImm(amd64.RCX, int32(plan.shapeRef))
		c.a.JCC(amd64.E, lShapeOK)
		for i := range int(plan.altShapeCount) {
			c.a.CMPLImm(amd64.RCX, int32(plan.altShapes[i]))
			c.a.JCC(amd64.E, lShapeOK)
		}
		c.a.JMP(lRestore)
		c.a.Bind(lShapeOK)
	}

	if plan.kind == leafPlanCallFieldGet {
		c.emitPolyLeafSlot(amd64.RSI, plan, plan.getFieldSlot, plan.getFieldAltSlots, amd64.R10, amd64.R11)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
		if !plan.getFieldNoMeta {
			lGFStore := c.a.NewLabel()
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.NE, lGFStore)
			if !plan.getFieldAbsent {
				c.a.JMP(lRestore)
			} else {
				c.a.MOVImm64(amd64.RCX, plan.getFieldEpoch)
				c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
				c.a.JCC(amd64.NE, lRestore)
			}
			c.a.Bind(lGFStore)
		}
		finish1(amd64.RAX, amd64.RDX)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRestore)
			c.loadReg(a, amd64.RAX, amd64.RDX)
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
			c.a.JMP(lNormal)
		})
		c.a.Bind(lNormal)
		return true
	}

	var argsBuf [8]fusedLeafArg
	for p := 1; p < int(plan.numParams); p++ {
		argsBuf[p] = fusedLeafArg{kind: fusedArgReg, srcReg: a + 1 + p}
	}
	c.emitSelfLeafBody(ipc, a, cArg, a+1, isTail, sc, plan, argsBuf[:plan.numParams], lRestore, false)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lRestore)
		c.loadReg(a, amd64.RAX, amd64.RDX)
		c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
		c.a.JMP(lNormal)
	})
	c.a.Bind(lNormal)
	return true
}

// emitSelfLeafBody emits the transactional inline body for a self-method baselineLeafPlan.
// Entry: RSI = *Table (self, shape verified), RAX/RDX = self Value; if slotsResolved is true,
// R8 already holds self's slot array base pointer.
func (c *x64Baseline) emitSelfLeafBody(ipc, a, cArg, selfReg int, isTail bool, sc *ir.SelfCall, plan *baselineLeafPlan, args []fusedLeafArg, lBail amd64.Label, slotsResolved bool) {
	finish1 := func(bitsReg, tagReg amd64.Reg) {
		if isTail {
			if bitsReg != amd64.R10 {
				c.a.MOVQ(amd64.R10, bitsReg)
			}
			if tagReg != amd64.R11 {
				c.a.MOVQ(amd64.R11, tagReg)
			}
			c.emitReturn1Loaded()
		} else {
			if cArg == 2 {
				c.storeReg(a, bitsReg, tagReg)
			}
			c.a.JMP(c.pcLabels[ipc+1])
		}
	}
	if plan.kind == leafPlanSelfFieldCmp {
		if plan.altShapeCount > 0 {
			c.emitPolyLeafSlot(amd64.RSI, plan, plan.cmpF1.Slot, plan.cmpF1.AltSlots, amd64.R10, amd64.R11)
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.R10, 0))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, 8))
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, lBail)

			c.emitPolyLeafSlot(amd64.RSI, plan, plan.cmpF2.Slot, plan.cmpF2.AltSlots, amd64.R10, amd64.R11)
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.R10, 0))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, 8))
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, lBail)
		} else {
			if !slotsResolved {
				maxSlot := max(int(plan.cmpF1.Slot), int(plan.cmpF2.Slot))
				c.emitTableSlotsBase(amd64.RSI, amd64.R10, amd64.R11, maxSlot >= maxInlineRecord)
			} else {
				c.a.MOVQ(amd64.R10, amd64.R8)
			}
			off1 := int32(plan.cmpF1.Slot) * 16
			c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.R10, off1))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, off1+8))
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, lBail)

			off2 := int32(plan.cmpF2.Slot) * 16
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.R10, off2))
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, off2+8))
			c.a.TESTQ(amd64.RCX, amd64.RCX)
			c.a.JCC(amd64.NE, lBail)
		}

		c.a.CMPQ(amd64.R8, amd64.R9)
		var cond amd64.Cond
		switch plan.cmpOp {
		case bytecode.OP_EQ:
			cond = amd64.E
		case bytecode.OP_LT:
			cond = amd64.L
		case bytecode.OP_LE:
			cond = amd64.LE
		}
		if plan.cmpInvert {
			switch cond {
			case amd64.E:
				cond = amd64.NE
			case amd64.L:
				cond = amd64.GE
			case amd64.LE:
				cond = amd64.G
			}
		}
		c.a.MOVImm32(amd64.RCX, uint32(tagFalse))
		c.a.MOVImm32(amd64.RDX, uint32(tagTrue))
		c.a.CMOVQ(cond, amd64.RCX, amd64.RDX)
		c.a.XORL(amd64.RAX, amd64.RAX)
		finish1(amd64.RAX, amd64.RCX)
		return
	}

	if plan.kind == leafPlanSelfFieldSet {
		c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
		c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagIsProtoBit)
		c.a.JCC(amd64.NE, lBail)
		if !slotsResolved && plan.altShapeCount == 0 {
			maxSlot := 0
			for _, sop := range plan.setOps {
				if int(sop.slot) > maxSlot {
					maxSlot = int(sop.slot)
				}
			}
			c.emitTableSlotsBase(amd64.RSI, amd64.R8, amd64.R11, maxSlot >= maxInlineRecord)
		}
		for _, sop := range plan.setOps {
			if !sop.noMeta {
				lSlotOK := c.a.NewLabel()
				if plan.altShapeCount > 0 {
					c.emitPolyLeafSlot(amd64.RSI, plan, sop.slot, sop.altSlots, amd64.R10, amd64.R11)
					c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
				} else {
					c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, int32(sop.slot)*16+jitValTag), int32(tagNil))
				}
				c.a.JCC(amd64.NE, lSlotOK)
				if !sop.ownNilSafe {
					c.a.JMP(lBail)
				} else {
					c.a.MOVImm64(amd64.RCX, sop.protoEpoch)
					c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
					c.a.JCC(amd64.NE, lBail)
				}
				c.a.Bind(lSlotOK)
			}
			if sop.isParam {
				arg := args[sop.paramIdx]
				if arg.kind == fusedArgReg {
					lBarOK := c.a.NewLabel()
					c.a.MOVQLoad(amd64.R9, c.regTag(arg.srcReg))
					c.a.LEAQ(amd64.R11, amd64.BaseDisp(amd64.R9, -int32(tagFirstGC)))
					c.a.CMPQImm(amd64.R11, int32(tagLastGC-tagFirstGC))
					c.a.JCC(amd64.A, lBarOK)
					c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblMark))
					c.a.TESTQImm(amd64.R11, 1<<jitMarkBlackBit)
					c.a.JCC(amd64.NE, lBail)
					c.a.Bind(lBarOK)
				}
			}
		}
		for _, sop := range plan.setOps {
			var off int32
			if plan.altShapeCount > 0 {
				c.emitPolyLeafSlot(amd64.RSI, plan, sop.slot, sop.altSlots, amd64.R8, amd64.R11)
			} else {
				off = int32(sop.slot) * 16
			}
			if sop.isParam {
				arg := args[sop.paramIdx]
				switch arg.kind {
				case fusedArgReg:
					c.loadReg(arg.srcReg, amd64.R10, amd64.R9)
					c.a.MOVQStore(amd64.BaseDisp(amd64.R8, off), amd64.R10)
					c.a.MOVQStore(amd64.BaseDisp(amd64.R8, off+8), amd64.R9)
				case fusedArgBool:
					c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off), 0)
					if arg.constVal != 0 {
						c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off+8), int32(tagTrue))
					} else {
						c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off+8), int32(tagFalse))
					}
				case fusedArgInt:
					if arg.constVal >= -1<<31 && arg.constVal < 1<<31 {
						c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off), int32(arg.constVal))
					} else {
						c.a.MOVImm64(amd64.R10, uint64(arg.constVal))
						c.a.MOVQStore(amd64.BaseDisp(amd64.R8, off), amd64.R10)
					}
					c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off+8), int32(tagInt))
				}
			} else {
				if sop.constBits == 0 {
					c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off), 0)
				} else {
					c.a.MOVImm64(amd64.R10, sop.constBits)
					c.a.MOVQStore(amd64.BaseDisp(amd64.R8, off), amd64.R10)
				}
				c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R8, off+8), int32(sop.constTag))
			}
		}
		if isTail {
			if plan.setReturnSelf {
				finish1(amd64.RAX, amd64.RDX)
			} else {
				c.emitReturn0()
			}
		} else {
			if cArg == 2 {
				if plan.setReturnSelf {
					c.storeReg(a, amd64.RAX, amd64.RDX)
				} else {
					c.a.MOVQStoreImm32(c.regBits(a), 0)
					c.a.MOVQStoreImm32(c.regTag(a), int32(tagNil))
				}
			}
			c.a.JMP(c.pcLabels[ipc+1])
		}
		return
	}

	if plan.kind == leafPlanSelfFieldBool {
		mcode := sc.MethodProto.Code
		lbls := make([]amd64.Label, len(mcode))
		for i := range lbls {
			lbls[i] = c.a.NewLabel()
		}
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+0), amd64.RAX)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RDX)
		spillBits := func(r int) int32 { return jitCtxOptSpill + int32(r*16) }
		spillTag := func(r int) int32 { return jitCtxOptSpill + int32(r*16+8) }
		if !slotsResolved && plan.altShapeCount == 0 {
			maxSlot := 0
			for _, ff := range plan.boolFields {
				if int(ff.Slot) > maxSlot {
					maxSlot = int(ff.Slot)
				}
			}
			c.emitTableSlotsBase(amd64.RSI, amd64.R8, amd64.R11, maxSlot >= maxInlineRecord)
		}
		for mpc, mw := range mcode {
			c.a.Bind(lbls[mpc])
			switch mw.Op() {
			case bytecode.OP_GETFIELD:
				ff := plan.boolFields[mpc]
				if plan.altShapeCount > 0 {
					c.emitPolyLeafSlot(amd64.RSI, plan, ff.Slot, ff.AltSlots, amd64.R10, amd64.R11)
					c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, 0))
					c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, 8))
				} else {
					off := int32(ff.Slot) * 16
					c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, off))
					c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, off+8))
				}
				if !ff.NoMeta {
					lOK := c.a.NewLabel()
					c.a.CMPQImm(amd64.RDX, int32(tagNil))
					c.a.JCC(amd64.NE, lOK)
					if !ff.OwnNilSafe {
						c.a.JMP(lBail)
					} else {
						c.a.MOVImm64(amd64.RCX, ff.ProtoEpoch)
						c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
						c.a.JCC(amd64.NE, lBail)
					}
					c.a.Bind(lOK)
				}
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), amd64.RAX)
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), amd64.RDX)
			case bytecode.OP_NOT:
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, spillTag(mw.B())))
				c.a.SUBQImm(amd64.RAX, int32(tagNil))
				c.a.CMPQImm(amd64.RAX, 1)
				c.a.MOVImm32(amd64.RCX, uint32(tagFalse))
				c.a.MOVImm32(amd64.RDX, uint32(tagTrue))
				c.a.CMOVQ(amd64.BE, amd64.RCX, amd64.RDX)
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), 0)
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), amd64.RCX)
			case bytecode.OP_MOVE:
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, spillBits(mw.B())))
				c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, spillTag(mw.B())))
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), amd64.RAX)
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), amd64.RDX)
			case bytecode.OP_LOADTRUE:
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), 0)
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), int32(tagTrue))
			case bytecode.OP_LOADFALSE:
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), 0)
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), int32(tagFalse))
			case bytecode.OP_LOADNIL:
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), 0)
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), int32(tagNil))
			case bytecode.OP_LFALSESKIP:
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), 0)
				c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), int32(tagFalse))
				c.a.JMP(lbls[mpc+2])
			case bytecode.OP_TEST:
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, spillTag(mw.A())))
				c.a.SUBQImm(amd64.RAX, int32(tagNil))
				c.a.CMPQImm(amd64.RAX, 1)
				if mw.K() {
					c.a.JCC(amd64.BE, lbls[mpc+2])
				} else {
					c.a.JCC(amd64.A, lbls[mpc+2])
				}
			case bytecode.OP_TESTSET:
				lAssign := c.a.NewLabel()
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, spillTag(mw.B())))
				c.a.SUBQImm(amd64.RAX, int32(tagNil))
				c.a.CMPQImm(amd64.RAX, 1)
				if mw.K() {
					c.a.JCC(amd64.BE, lbls[mpc+2])
				} else {
					c.a.JCC(amd64.A, lbls[mpc+2])
				}
				c.a.Bind(lAssign)
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, spillBits(mw.B())))
				c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, spillTag(mw.B())))
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillBits(mw.A())), amd64.RAX)
				c.a.MOVQStore(amd64.BaseDisp(x64Ctx, spillTag(mw.A())), amd64.RDX)
			case bytecode.OP_JMP:
				c.a.JMP(lbls[mpc+1+mw.SJ()])
			case bytecode.OP_RETURN1:
				c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, spillBits(mw.A())))
				c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, spillTag(mw.A())))
				finish1(amd64.R10, amd64.R11)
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
				c.a.CMPQMemImm(c.regTag(arg.srcReg), 0)
				c.a.JCC(amd64.NE, lBail)
			case fusedArgBool:
				c.a.JMP(lBail)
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
			c.emitTableSlotsBase(amd64.RSI, amd64.R8, amd64.RCX, maxSlot >= maxInlineRecord)
		}
		for _, cl := range plan.clauses {
			off := int32(cl.fieldSlot) * 16
			c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, off+jitValTag), int32(tagTable))
			c.a.JCC(amd64.NE, lBail)
			c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, off))
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = field *Table
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrKind), cl.arrKind)
			c.a.JCC(amd64.NE, lBail)
			c.evalLeafIdxArgs(args, cl.idxExpr, amd64.RDI)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
			c.a.CMPQ(amd64.RDI, amd64.RCX)
			c.a.JCC(amd64.AE, lBail)
			c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
			if cl.arrKind == uint8(arrGeneric) {
				c.a.SHLQImm(amd64.RDI, 4)
				c.a.ADDQ(amd64.R10, amd64.RDI)
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, jitValTag))
				c.a.CMPQImm(amd64.RAX, int32(tagFalse))
				c.a.JCC(amd64.E, lRetFalse)
				c.a.CMPQImm(amd64.RAX, int32(tagTrue))
				c.a.JCC(amd64.NE, lBail)
			} else {
				c.a.MOVZXBL(amd64.RAX, amd64.Indexed(amd64.R10, amd64.RDI, 1, 0))
				c.a.TESTL(amd64.RAX, amd64.RAX)
				c.a.JCC(amd64.E, lRetFalse)
			}
		}
		c.a.MOVQStoreImm32(c.regBits(a), 0)
		c.a.MOVQStoreImm32(c.regTag(a), int32(tagTrue))
		c.a.JMP(c.pcLabels[ipc+1])
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRetFalse)
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
			c.a.JMP(c.pcLabels[ipc+1])
		})
		return
	}

	if plan.kind == leafPlanLinkedWalk {
		if !plan.walkNoMeta {
			c.a.MOVImm64(amd64.RCX, plan.walkProtoEpoch)
			c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxProtoEpoch))
			c.a.JCC(amd64.NE, lBail)
		}
		loadWalkArg := func(arg fusedLeafArg, bitsReg, tagReg amd64.Reg) {
			switch arg.kind {
			case fusedArgReg:
				c.loadReg(arg.srcReg, bitsReg, tagReg)
			case fusedArgBool:
				c.a.XORL(bitsReg, bitsReg)
				if arg.constVal != 0 {
					c.a.MOVImm32(tagReg, uint32(tagTrue))
				} else {
					c.a.MOVImm32(tagReg, uint32(tagFalse))
				}
			case fusedArgInt:
				c.a.MOVImm64(bitsReg, uint64(arg.constVal))
				c.a.XORL(tagReg, tagReg)
			}
		}
		loadWalkArg(args[plan.walkParamX], amd64.R8, amd64.R9)
		loadWalkArg(args[plan.walkParamY], amd64.R10, amd64.R11)
		lWalk := c.a.NewLabel()
		lRetFalse := c.a.NewLabel()
		lRetTrue := c.a.NewLabel()
		c.a.Bind(lWalk)
		c.a.CMPQImm(amd64.R11, int32(tagNil))
		c.a.JCC(amd64.E, lRetFalse)
		c.a.CMPQImm(amd64.R11, int32(tagFalse))
		c.a.JCC(amd64.E, lRetFalse)
		c.a.CMPQImm(amd64.R9, int32(tagNil))
		c.a.JCC(amd64.E, lRetTrue)
		c.a.CMPQImm(amd64.R9, int32(tagFalse))
		c.a.JCC(amd64.E, lRetTrue)
		c.a.CMPQImm(amd64.R9, int32(tagTable))
		c.a.JCC(amd64.NE, lBail)
		c.a.CMPQImm(amd64.R11, int32(tagTable))
		c.a.JCC(amd64.NE, lBail)
		c.a.CMPQImm(x64Poll, 1)
		c.a.JCC(amd64.LE, lBail)
		c.a.SUBQImm(x64Poll, 1)
		stepNode := func(bitsReg, tagReg amd64.Reg) {
			lCheckNil := c.a.NewLabel()
			lNext := c.a.NewLabel()
			c.emitResolveSmall(bitsReg, amd64.RSI, amd64.RCX)
			c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
			c.a.CMPLImm(amd64.RDX, int32(plan.walkNodeShape))
			c.a.JCC(amd64.NE, lCheckNil)
			c.emitFixedTableSlot(amd64.RSI, int(plan.walkNodeSlot), amd64.RAX, amd64.RCX)
			c.a.MOVQLoad(bitsReg, amd64.BaseDisp(amd64.RAX, jitValBits))
			c.a.MOVQLoad(tagReg, amd64.BaseDisp(amd64.RAX, jitValTag))
			if !plan.walkOwnNilSafe {
				c.a.CMPQImm(tagReg, int32(tagNil))
				c.a.JCC(amd64.E, lBail)
			}
			c.a.JMP(lNext)
			c.a.Bind(lCheckNil)
			if plan.walkNilShape != 0 {
				c.a.CMPLImm(amd64.RDX, int32(plan.walkNilShape))
				c.a.JCC(amd64.NE, lBail)
				c.a.XORL(bitsReg, bitsReg)
				c.a.MOVImm64(tagReg, uint64(tagNil))
			} else {
				c.a.JMP(lBail)
			}
			c.a.Bind(lNext)
		}
		stepNode(amd64.R8, amd64.R9)
		stepNode(amd64.R10, amd64.R11)
		c.a.JMP(lWalk)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lRetFalse)
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagFalse))
			c.a.JMP(c.pcLabels[ipc+1])
			c.a.Bind(lRetTrue)
			c.a.MOVQStoreImm32(c.regBits(a), 0)
			c.a.MOVQStoreImm32(c.regTag(a), int32(tagTrue))
			c.a.JMP(c.pcLabels[ipc+1])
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
				c.a.JMP(lBail)
				return
			}
			c.a.MOVQLoad(amd64.RDX, c.regTag(arg.srcReg))
			c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.RDX, -int32(tagFalse)))
			c.a.CMPQImm(amd64.RDX, 1)
			c.a.JCC(amd64.A, lBail)
		case uint8(arrInt):
			if arg.kind == fusedArgInt {
				continue
			}
			if arg.kind == fusedArgBool {
				c.a.JMP(lBail)
				return
			}
			c.a.CMPQMemImm(c.regTag(arg.srcReg), 0)
			c.a.JCC(amd64.NE, lBail)
		case uint8(arrFloat):
			if arg.kind != fusedArgReg {
				c.a.JMP(lBail)
				return
			}
			c.a.CMPQMemImm(c.regTag(arg.srcReg), int32(tagFloat))
			c.a.JCC(amd64.NE, lBail)
		case uint8(arrGeneric):
			if arg.kind != fusedArgReg {
				continue
			}
			c.a.MOVQLoad(amd64.RDX, c.regTag(arg.srcReg))
			c.a.CMPQImm(amd64.RDX, int32(tagTrue))
			c.a.JCC(amd64.A, lBail)
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.E, lBail)
		}
	}

	if !slotsResolved {
		maxSlot := 0
		for _, f := range plan.fields {
			if int(f.slot) > maxSlot {
				maxSlot = int(f.slot)
			}
		}
		c.emitTableSlotsBase(amd64.RSI, amd64.R8, amd64.RCX, maxSlot >= maxInlineRecord)
	}

	// Fast Path A: single typed array field (e.g. swap(i, j)) with <= 2 unique indices -> fully in registers!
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
			off := int32(f.slot) * 16
			c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, off+jitValTag), int32(tagTable))
			c.a.JCC(amd64.NE, lBail)
			c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, off))
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrKind), f.arrKind)
			c.a.JCC(amd64.NE, lBail)
			c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
			idxRegs := [2]amd64.Reg{amd64.R8, amd64.R9}
			for i := range nUniq {
				c.evalLeafIdxArgs(args, uniq[i], idxRegs[i])
				c.a.CMPQ(idxRegs[i], amd64.R11)
				c.a.JCC(amd64.AE, lBail)
			}
			c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
			readRegs := [2]amd64.Reg{amd64.RAX, amd64.RDX}
			for ri := range plan.reads {
				ir := idxRegs[readIdx[ri]]
				if f.arrKind == uint8(arrBool) {
					c.a.MOVZXBL(readRegs[ri], amd64.Indexed(amd64.R10, ir, 1, 0))
				} else {
					c.a.MOVQLoad(readRegs[ri], amd64.Indexed(amd64.R10, ir, 8, 0))
				}
			}
			for si, st := range plan.stores {
				ir := idxRegs[storeIdx[si]]
				var valReg amd64.Reg
				if st.rhsRead {
					valReg = readRegs[st.rhsIdx]
				} else {
					valReg = amd64.RCX
					arg := args[st.rhsIdx]
					switch arg.kind {
					case fusedArgBool:
						c.a.MOVImm32(valReg, uint32(arg.constVal))
					case fusedArgInt:
						c.a.MOVImm64(valReg, uint64(arg.constVal))
					case fusedArgReg:
						if f.arrKind == uint8(arrBool) {
							c.a.MOVQLoad(valReg, c.regTag(arg.srcReg))
							c.a.SUBQImm(valReg, int32(tagFalse))
						} else {
							c.a.MOVQLoad(valReg, c.regBits(arg.srcReg))
						}
					}
				}
				if f.arrKind == uint8(arrBool) {
					c.a.MOVBStore(amd64.Indexed(amd64.R10, ir, 1, 0), valReg)
				} else {
					c.a.MOVQStore(amd64.Indexed(amd64.R10, ir, 8, 0), valReg)
				}
			}
			c.a.JMP(c.pcLabels[ipc+1])
			return
		}
	}

	// Fast Path B: pure multi-store (0 reads, <= 8 stores, e.g. set_row_column):
	// Resolve each field's final element address once in Phase 1, then commit directly in Phase 2.
	if len(plan.reads) == 0 && len(plan.stores) <= 8 {
		for si, st := range plan.stores {
			f := plan.fields[st.fieldIdx]
			off := int32(f.slot) * 16
			c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, off+jitValTag), int32(tagTable))
			c.a.JCC(amd64.NE, lBail)
			c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, off))
			c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrKind), f.arrKind)
			c.a.JCC(amd64.NE, lBail)
			c.evalLeafIdxArgs(args, st.idxExpr, amd64.RDI)
			c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
			c.a.CMPQ(amd64.RDI, amd64.RCX)
			c.a.JCC(amd64.AE, lBail)
			c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
			switch st.arrKind {
			case uint8(arrBool):
				c.a.ADDQ(amd64.R10, amd64.RDI)
			case uint8(arrGeneric):
				c.a.SHLQImm(amd64.RDI, 4)
				c.a.ADDQ(amd64.R10, amd64.RDI)
				c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
				c.a.JCC(amd64.E, lBail)
			default:
				c.a.SHLQImm(amd64.RDI, 3)
				c.a.ADDQ(amd64.R10, amd64.RDI)
			}
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(si*8)), amd64.R10)
		}
		for si, st := range plan.stores {
			c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(si*8)))
			arg := args[st.rhsIdx]
			if st.arrKind == uint8(arrGeneric) {
				switch arg.kind {
				case fusedArgBool:
					c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitValBits), 0)
					if arg.constVal != 0 {
						c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagTrue))
					} else {
						c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagFalse))
					}
				case fusedArgInt:
					c.a.MOVImm64(amd64.RAX, uint64(arg.constVal))
					c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitValBits), amd64.RAX)
					c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagInt))
				case fusedArgReg:
					c.loadReg(arg.srcReg, amd64.RAX, amd64.RDX)
					c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitValBits), amd64.RAX)
					c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitValTag), amd64.RDX)
				}
			} else if st.arrKind == uint8(arrBool) {
				if arg.kind == fusedArgBool {
					c.a.MOVImm32(amd64.RAX, uint32(arg.constVal))
				} else {
					c.a.MOVQLoad(amd64.RAX, c.regTag(arg.srcReg))
					c.a.SUBQImm(amd64.RAX, int32(tagFalse))
				}
				c.a.MOVBStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
			} else {
				if arg.kind == fusedArgInt {
					c.a.MOVImm64(amd64.RAX, uint64(arg.constVal))
				} else {
					c.a.MOVQLoad(amd64.RAX, c.regBits(arg.srcReg))
				}
				c.a.MOVQStore(amd64.BaseDisp(amd64.R10, 0), amd64.RAX)
			}
		}
		c.a.JMP(c.pcLabels[ipc+1])
		return
	}

	// General multi-field read+store path.
	for fi, f := range plan.fields {
		off := int32(f.slot) * 16
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R8, off+jitValTag), int32(tagTable))
		c.a.JCC(amd64.NE, lBail)
		c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, off))
		c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitTblArrKind), f.arrKind)
		c.a.JCC(amd64.NE, lBail)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(fi*8)), amd64.RSI)
	}
	for _, rd := range plan.reads {
		c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(rd.fieldIdx)*8))
		c.evalLeafIdxArgs(args, rd.idxExpr, amd64.RDI)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
		c.a.CMPQ(amd64.RDI, amd64.RCX)
		c.a.JCC(amd64.AE, lBail)
		if rd.arrKind == uint8(arrGeneric) {
			c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R10, amd64.RDI)
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitValTag))
			c.a.CMPQImm(amd64.RDX, int32(tagTrue))
			c.a.JCC(amd64.A, lBail)
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.E, lBail)
		}
	}
	for _, st := range plan.stores {
		c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(st.fieldIdx)*8))
		c.evalLeafIdxArgs(args, st.idxExpr, amd64.RDI)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
		c.a.CMPQ(amd64.RDI, amd64.RCX)
		c.a.JCC(amd64.AE, lBail)
		if st.arrKind == uint8(arrGeneric) {
			c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
			c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R10, amd64.RDI)
			c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitValTag), int32(tagNil))
			c.a.JCC(amd64.E, lBail)
		}
	}
	// Phase 2a: capture all reads before any write (handles swaps atomically).
	for ri, rd := range plan.reads {
		c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(rd.fieldIdx)*8))
		c.evalLeafIdxArgs(args, rd.idxExpr, amd64.RDI)
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
		c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
		if rd.arrKind == uint8(arrBool) {
			c.a.MOVZXBL(amd64.RAX, amd64.Indexed(amd64.R10, amd64.RDI, 1, 0))
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32+int32(ri*8)), amd64.RAX)
		} else if rd.arrKind == uint8(arrGeneric) {
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R10, amd64.RDI)
			c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, jitValBits))
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitValTag))
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32+int32(ri*8)), amd64.RAX)
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+72+int32(ri*8)), amd64.RDX)
		} else {
			c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.R10, amd64.RDI, 8, 0))
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32+int32(ri*8)), amd64.RAX)
		}
	}
	// Phase 2b: commit all writes.
	for _, st := range plan.stores {
		c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+int32(st.fieldIdx)*8))
		c.evalLeafIdxArgs(args, st.idxExpr, amd64.RDI)
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
		c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)
		if st.arrKind == uint8(arrGeneric) {
			if st.rhsRead {
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32+int32(st.rhsIdx)*8))
				c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+72+int32(st.rhsIdx)*8))
			} else {
				arg := args[st.rhsIdx]
				switch arg.kind {
				case fusedArgBool:
					c.a.XORL(amd64.RAX, amd64.RAX)
					if arg.constVal != 0 {
						c.a.MOVImm32(amd64.RDX, uint32(tagTrue))
					} else {
						c.a.MOVImm32(amd64.RDX, uint32(tagFalse))
					}
				case fusedArgInt:
					c.a.MOVImm64(amd64.RAX, uint64(arg.constVal))
					c.a.XORL(amd64.RDX, amd64.RDX)
				case fusedArgReg:
					c.loadReg(arg.srcReg, amd64.RAX, amd64.RDX)
				}
			}
			c.a.SHLQImm(amd64.RDI, 4)
			c.a.ADDQ(amd64.R10, amd64.RDI)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitValBits), amd64.RAX)
			c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitValTag), amd64.RDX)
		} else {
			if st.rhsRead {
				c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill+32+int32(st.rhsIdx)*8))
			} else {
				arg := args[st.rhsIdx]
				if st.arrKind == uint8(arrBool) {
					if arg.kind == fusedArgBool {
						c.a.MOVImm32(amd64.RAX, uint32(arg.constVal))
					} else {
						c.a.MOVQLoad(amd64.RAX, c.regTag(arg.srcReg))
						c.a.SUBQImm(amd64.RAX, int32(tagFalse))
					}
				} else {
					if arg.kind == fusedArgInt {
						c.a.MOVImm64(amd64.RAX, uint64(arg.constVal))
					} else {
						c.a.MOVQLoad(amd64.RAX, c.regBits(arg.srcReg))
					}
				}
			}
			if st.arrKind == uint8(arrBool) {
				c.a.MOVBStore(amd64.Indexed(amd64.R10, amd64.RDI, 1, 0), amd64.RAX)
			} else {
				c.a.MOVQStore(amd64.Indexed(amd64.R10, amd64.RDI, 8, 0), amd64.RAX)
			}
		}
	}
	c.a.JMP(c.pcLabels[ipc+1])
}

func (c *x64Baseline) emitTailCall(ipc int, w bytecode.Instruction) {
	c.emitSyncFastRec()
	// A poll must precede any change to the open list. Once the
	// prefix is closed, a failed callee guard may resume in OP_TAILCALL.
	if w.K() {
		c.a.SUBQImm(x64Poll, 1)
		c.a.JCC(amd64.LE, c.poll(ipc))
		c.emitCloseUpvals(ipc, 0)
	}
	a := w.A()
	nargs := w.B() - 1
	c.loadReg(a, amd64.RAX, amd64.RDX)
	hasTailSetMeta := w.B() == 3 && !w.K() && ipc < len(c.bp.icSlots) && c.bp.icSlots[ipc] >= 0
	if hasTailSetMeta {
		lSetMeta := c.a.NewLabel()
		c.a.CMPQImm(amd64.RDX, int32(tagClosure))
		c.a.JCC(amd64.NE, lSetMeta)
		lLuaTail := c.a.NewLabel()
		c.a.JMP(lLuaTail)

		// Cached inline `return setmetatable(obj, {__index = Proto})`.
		c.a.Bind(lSetMeta)
		c.a.CMPQImm(amd64.RDX, int32(tagStaticNative))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxSetMetaIdx))
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.CMPQ(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.NE, c.cold(ipc))

		c.loadICPtr(ipc, amd64.R8)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitICKind), uint8(icTailSetMeta))
		c.a.JCC(amd64.NE, c.cold(ipc))

		c.loadReg(a+1, amd64.RAX, amd64.RDX)
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.loadReg(a+2, amd64.RCX, amd64.RDX)
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.CMPL(amd64.RAX, amd64.RCX)
		c.a.JCC(amd64.E, c.cold(ipc))

		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, jitThTopScopeID), 0)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVSLQ(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThTBCList))
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.JCC(amd64.GE, c.cold(ipc))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThNFrame))
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThFramesCap))
		c.a.JCC(amd64.GE, c.cold(ipc))

		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFNResults))
		lTMNResOK := c.a.NewLabel()
		c.a.CMPQImm(amd64.RDX, 1)
		c.a.JCC(amd64.E, lTMNResOK)
		c.a.CMPQImm(amd64.RDX, -1)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.Bind(lTMNResOK)
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
		c.a.ADDQImm(amd64.RDX, 5+stackSlack)
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThStackLen))
		c.a.JCC(amd64.G, c.cold(ipc))

		// Validate t (RAX -> RSI). Allow replacing a pure single-key {__index=Parent}
		// metatable (subclass constructors like IdentitySet.new).
		c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RDX)
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblMetaRef))
		lTMOldMTOK := c.a.NewLabel()
		lTMCheckOldMT := c.a.NewLabel()
		c.a.TESTL(amd64.RDX, amd64.RDX)
		c.a.JCC(amd64.NE, lTMCheckOldMT)
		c.a.Bind(lTMOldMTOK)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lTMCheckOldMT)
			c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
			c.a.TESTQImm(amd64.R11, 1<<jitTblExtraVirtualProxyBit)
			c.a.JCC(amd64.NE, lTMOldMTOK)
			c.emitResolveSmall(amd64.RDX, amd64.RDI, amd64.R11)
			c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblMetaRef), 0)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblArrLen), 0)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblFlags))
			c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagHashBit)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.ANDQImm(amd64.RDX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit))
			c.a.CMPQImm(amd64.RDX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit))
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPBMemImm(amd64.BaseDisp(amd64.RDI, jitTblSlotsLen), 1)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblStorageRef), 0)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblShapeRef))
			c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICSlot))
			c.a.CMPL(amd64.RDX, amd64.R11)
			c.a.JCC(amd64.NE, c.cold(ipc))
			c.a.JMP(lTMOldMTOK)
		})
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
		c.a.TESTQImm(amd64.RDX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblShapeRef))
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICShapeRef))
		lTMShapeHit := c.a.NewLabel()
		lTMPoly := c.a.NewLabel()
		c.a.CMPL(amd64.RDX, amd64.R11)
		c.a.JCC(amd64.NE, lTMPoly)
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICTargetShape))
		c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.R11)
		c.a.JMP(lTMShapeHit)

		c.a.Bind(lTMPoly)
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICPolyRef))
		c.a.TESTL(amd64.R11, amd64.R11)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.R8, jitICPolyCount))
		c.a.TESTL(amd64.RDI, amd64.RDI)
		c.a.JCC(amd64.E, c.cold(ipc))
		c.emitResolveSmall(amd64.R11, amd64.R11, amd64.RCX) // R11 = &poly[0]
		lTMPolyLoop := c.a.NewLabel()
		lTMPolyNext := c.a.NewLabel()
		c.a.Bind(lTMPolyLoop)
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R11, jitPolyKind), uint8(icTailSetMeta))
		c.a.JCC(amd64.NE, lTMPolyNext)
		c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.R11, jitPolyShapeRef))
		c.a.CMPL(amd64.RDX, amd64.RCX)
		c.a.JCC(amd64.NE, lTMPolyNext)
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R11, jitPolyTargetShape))
		c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.R11)
		c.a.JMP(lTMShapeHit)
		c.a.Bind(lTMPolyNext)
		c.a.ADDQImm(amd64.R11, jitPolySize)
		c.a.SUBLImm(amd64.RDI, 1)
		c.a.JCC(amd64.NE, lTMPolyLoop)
		c.a.JMP(c.cold(ipc))
		c.a.Bind(lTMShapeHit)
		c.loadReg(a+2, amd64.RCX, amd64.RDX)

		// Validate mt (RCX -> RDI).
		c.emitResolveSmall(amd64.RCX, amd64.RDI, amd64.RDX)
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblMetaRef), 0)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblArrLen), 0)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblFlags))
		c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagHashBit)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.RDI, jitTblSlotsLen), 1)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.CMPLMemImm(amd64.BaseDisp(amd64.RDI, jitTblStorageRef), 0)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblShapeRef))
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICSlot))
		c.a.CMPL(amd64.RDX, amd64.R11)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.RDI, jitTblInlineSlots+jitValTag), int32(tagTable))
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblInlineSlots+jitValBits))
		c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(amd64.R8, jitICHolderRef))
		c.a.CMPL(amd64.RDX, amd64.R11)
		c.a.JCC(amd64.NE, c.cold(ipc))

		// Validate proxy prototype table is not poisoned and already marked proto.
		c.emitResolveSmall(amd64.RDX, amd64.R11, amd64.R10)
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.R11, jitTblFlags))
		c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagProxyPoisonedBit)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.TESTQImm(amd64.RDX, 1<<jitTblFlagIsProtoBit)
		c.a.JCC(amd64.E, c.cold(ipc))

		// Poll before committing mutations.
		c.a.SUBQImm(x64Poll, 1)
		c.a.JCC(amd64.LE, c.poll(ipc))

		// Commit 5 stores matching State.commitMetatable.
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblFlags))
		c.a.ORQImm(amd64.RDX, (1<<jitTblFlagIsProtoBit)|(1<<jitTblFlagIndexProxyBit))
		c.a.MOVBStore(amd64.BaseDisp(amd64.RDI, jitTblFlags), amd64.RDX)
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RDI, jitTblTMFlags))
		c.a.ORQImm(amd64.RDX, 1<<jitTMEqBit)
		c.a.MOVBStore(amd64.BaseDisp(amd64.RDI, jitTblTMFlags), amd64.RDX)
		c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), amd64.RCX)
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblExtraFlags))
		c.a.ANDLImm(amd64.RDX, ^int32(1<<jitTblExtraVirtualProxyBit))
		c.a.MOVBStore(amd64.BaseDisp(amd64.RSI, jitTblExtraFlags), amd64.RDX)
		c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RSI, jitTblTMFlags), 0)
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
		c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitTblShapeRef), amd64.RDX)
		// Match State.commitMetatable: BarrierBack when mutating a black table.
		lTMSkipBB := c.a.NewLabel()
		c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitTblMark))
		c.a.TESTQImm(amd64.RDX, 1<<jitMarkBlackBit)
		c.a.JCC(amd64.E, lTMSkipBB)
		c.a.MOVImm32(amd64.RDI, jitDictOpBarrierBack)
		c.loadExtraHelper(amd64.R11, jitCtxHelperGetFieldDict)
		c.a.CALLReg(amd64.R11)
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
		c.a.Bind(lTMSkipBB)

		// Update high-water marks (base + a + 3, nframe + 1).
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.ADDQImm(amd64.RDX, int32(a+3))
		lTMHSOK := c.a.NewLabel()
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThHighStack))
		c.a.JCC(amd64.LE, lTMHSOK)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThHighStack), amd64.RDX)
		c.a.Bind(lTMHSOK)
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThNFrame))
		c.a.ADDQImm(amd64.RDX, 1)
		lTMHFOK := c.a.NewLabel()
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThHighFrames))
		c.a.JCC(amd64.LE, lTMHFOK)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThHighFrames), amd64.RDX)
		c.a.Bind(lTMHFOK)

		// Store returned table t at stack[cf.funcIdx], pop frame, restore caller.
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
		c.a.MOVQ(amd64.RDI, amd64.RDX)
		c.a.SHLQImm(amd64.RDI, 4)
		c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 8), int32(tagTable))
		c.a.ADDQImm(amd64.RDX, 1)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThTop), amd64.RDX)
		c.a.MOVQ(amd64.RSI, amd64.R9)
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCI))
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThNFrame), amd64.R9)
		c.a.CMPQMem(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxEntryDepth))
		c.a.JCC(amd64.LE, c.doneLabel())
		c.a.JMP(c.retRestoreLabel())

		c.a.Bind(lLuaTail)
	} else {
		c.a.CMPQImm(amd64.RDX, int32(tagClosure))
		c.a.JCC(amd64.NE, c.cold(ipc))
		if c.inSelfCall {
			c.a.Bind(c.inSelfCallLbl)
		}
	}

	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Closure
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	if !w.K() && w.B() >= 1 {
		if sc := c.baseCallSelf[ipc]; sc != nil {
			c.tryEmitInlineLeafCall(ipc, a, w.B(), 0, true, sc)
		}
	}
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxJITProtoCap))
	c.a.JCC(amd64.AE, c.cold(ipc))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxJITEntries))
	c.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0)) // R11 = callee entryPC
	c.a.CMPQImm(amd64.R11, 4096)
	c.a.JCC(amd64.B, c.cold(ipc))

	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxProtos))
	c.a.MOVQLoad(amd64.R8, amd64.Indexed(amd64.R8, amd64.RCX, 8, 0)) // R8 = *boundProto
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.R8, jitBPIsVararg), 0)
	c.a.JCC(amd64.NE, c.cold(ipc))

	// Load cf -> R9, funcIdx -> RDX, newBase -> RDI (no IMULQ!)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.RDX, 1))
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitBPMaxStack)) // maxStack
	c.a.ADDQ(amd64.RCX, amd64.RDI)
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
	if w.B() == 0 {
		// Check space using the entire result range, even when the
		// non-vararg callee discards surplus arguments.
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R9, jitCFExtraArgs), 0)
		c.a.JCC(amd64.NE, c.cold(ipc))
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, jitThTop))
		c.a.SUBQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.SUBQImm(amd64.RDX, int32(1+a))
		c.a.JCC(amd64.L, c.cold(ipc))
		c.a.ADDQ(amd64.RCX, amd64.RDX)
		c.a.ADDQImm(amd64.RCX, int32(1+a+stackSlack))
	} else {
		c.a.ADDQImm(amd64.RCX, int32(1+a+nargs+stackSlack))
	}
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.R10, jitThStackLen))
	c.a.JCC(amd64.G, c.cold(ipc))

	if !w.K() {
		c.a.SUBQImm(x64Poll, 1)
		c.a.JCC(amd64.LE, c.poll(ipc))
	}

	// Update cf in place first while RAX still holds cl.self
	c.a.MOVLStore(amd64.BaseDisp(amd64.R9, jitCFClRef), amd64.RAX)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.R9, jitCFVarargTabRef), 0)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R9, jitCFBase), amd64.RDI)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitCFPC), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitCFNExtraArgs), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitCFDirty), 1)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitCFIsTailCall), 1)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.R9, jitCFExtraArgs), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R9, jitCFOldPC), -1)

	// The nil fill below supplies any missing formal parameters.
	if w.B() == 0 {
		c.a.MOVZXBL(amd64.R10, amd64.BaseDisp(amd64.R8, jitBPNumParams))
		c.a.CMPQ(amd64.RDX, amd64.R10)
		c.a.CMOVQ(amd64.B, amd64.R10, amd64.RDX) // min(actual, numParams)
		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitCFFuncIdx))
	}

	// Copy the function and retained arguments into the reused frame.
	c.a.LEAQ(amd64.RAX, amd64.BaseDisp(x64Regs, int32(a*16))) // src
	c.a.SHLQImm(amd64.RDX, 4)
	c.a.ADDQMem(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStack)) // dst
	if w.B() != 0 && nargs <= 4 {
		// Unroll fixed-arg tail-call copies (dst < src always, ascending is overlap-safe).
		for i := range nargs + 1 {
			off := int32(i * 16)
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RAX, off))
			c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, off), amd64.R9)
			c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RAX, off+8))
			c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, off+8), amd64.R9)
		}
		c.a.ADDQImm(amd64.RDX, int32((nargs+1)*16))
	} else {
		if w.B() == 0 {
			c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.R10, 1))
		} else {
			c.a.MOVImm32(amd64.RCX, uint32(nargs+1))
		}
		lCopy := c.a.NewLabel()
		c.a.Bind(lCopy)
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RAX, 0))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, 0), amd64.R9)
		c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RAX, 8))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, 8), amd64.R9)
		c.a.ADDQImm(amd64.RAX, 16)
		c.a.ADDQImm(amd64.RDX, 16)
		c.a.SUBQImm(amd64.RCX, 1)
		c.a.JCC(amd64.NE, lCopy)
	}

	// Fill [newBase+nargs .. newBase+maxStack) with nil
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	if w.B() == 0 {
		c.a.MOVQ(amd64.RAX, amd64.R10)
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxTh))
	} else {
		c.a.MOVImm32(amd64.RAX, uint32(nargs))
	}
	lNilDone := c.a.NewLabel()
	c.a.CMPQ(amd64.RAX, amd64.RCX)
	c.a.JCC(amd64.GE, lNilDone)
	c.a.SUBQ(amd64.RCX, amd64.RAX)
	lNil := c.a.NewLabel()
	c.a.Bind(lNil)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDX, 8), int32(tagNil))
	c.a.ADDQImm(amd64.RDX, 16)
	c.a.SUBQImm(amd64.RCX, 1)
	c.a.JCC(amd64.NE, lNil)
	c.a.Bind(lNilDone)

	// Update top & highStack (R10=*Thread, RDI=newBase, R8=*boundProto)
	c.a.MOVZXBL(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPMaxStack))
	c.a.ADDQ(amd64.RAX, amd64.RDI)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThTop), amd64.RAX)
	lHSOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(amd64.R10, jitThHighStack))
	c.a.JCC(amd64.LE, lHSOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitThHighStack), amd64.RAX)
	c.a.Bind(lHSOK)

	// Update ctx & pinned regs and tail-jump to R11
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClSelf))
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxCurClRef), amd64.RAX)
	c.a.MOVQ(x64Regs, amd64.RDI)
	c.a.SHLQImm(x64Regs, 4)
	c.a.ADDQMem(x64Regs, amd64.BaseDisp(x64Ctx, jitCtxStack))

	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.TESTL(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.E, lNoUv)
	c.emitResolveSmall(amd64.RAX, amd64.RAX, amd64.RCX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), amd64.RAX)
	c.a.JMP(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), 0)

	c.a.Bind(lCheckBP)
	lSameBP := c.a.NewLabel()
	c.a.CMPQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.JCC(amd64.E, lSameBP)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurBP), amd64.R8)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPConsts))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxConsts), amd64.RAX)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.R8, jitBPIC))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxIC), amd64.RAX)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxJITPCTables))
	c.a.MOVQLoad(amd64.RAX, amd64.Indexed(amd64.RAX, amd64.RCX, 8, 0))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurPCTable), amd64.RAX)
	c.a.Bind(lSameBP)
	c.a.JMPReg(amd64.R11)
}

// The top frame has index nframe-1. Keep its address in RSI for
// the adjacent caller and its index in R9 as the new frame count.
func (c *x64Baseline) emitPopLuaFrame() {
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCI))
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitCFNResults))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitCFFuncIdx))
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThNFrame), amd64.R9)
}

func (c *x64Baseline) emitReturn0() {
	if c.hasSelfCall {
		lFastRet := c.a.NewLabel()
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lFastRet)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lFastRet)
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth))
			c.a.SUBQImm(amd64.RDX, 1)
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), amd64.RDX)
			c.a.XORL(amd64.R10, amd64.R10)
			c.a.MOVImm32(amd64.R11, uint32(tagNil))
			c.a.RET()
		})
	}
	c.emitPopLuaFrame()

	lNoFill := c.a.NewLabel()
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.LE, lNoFill)
	c.a.MOVQ(amd64.RDI, amd64.RDX)
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQ(amd64.R10, amd64.RCX)
	lLoop := c.a.NewLabel()
	c.a.Bind(lLoop)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 8), int32(tagNil))
	c.a.ADDQImm(amd64.RDI, 16)
	c.a.SUBQImm(amd64.R10, 1)
	c.a.JCC(amd64.NE, lLoop)
	c.a.ADDQ(amd64.RDX, amd64.RCX)
	c.a.Bind(lNoFill)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.RDX)
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxEntryDepth))
	c.a.JCC(amd64.LE, c.doneLabel())
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxHelperRetRestore))
	c.a.JMPReg(amd64.RCX)
}

func (c *x64Baseline) guardSelfClosure(selfUpIdx int, lFallback amd64.Label, tail bool) {
	// The upvalue[selfUpIdx] must be (tagClosure, curClRef).
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxClUpvals))
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lFallback)
	c.a.MOVLLoad(amd64.RCX, amd64.BaseDisp(amd64.RCX, int32(selfUpIdx*4)))
	c.emitResolveSmall(amd64.RCX, amd64.RCX, amd64.RSI)
	c.a.MOVLLoad(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitUvOwnerRef))
	lUvOpen := c.a.NewLabel()
	lUvCheck := c.a.NewLabel()
	c.a.TESTL(amd64.RSI, amd64.RSI)
	c.a.JCC(amd64.NE, lUvOpen)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitUvClosed))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitUvClosed+8))
	c.a.JMP(lUvCheck)
	c.a.Bind(lUvOpen)
	c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxThSelf))
	c.a.CMPL(amd64.RSI, amd64.RAX)
	c.a.JCC(amd64.NE, lFallback)
	c.a.MOVSLQ(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitUvStackIdx))
	// Tail batches write into the live frame. The binary recurrence uses
	// its own explicit work stack and keeps its original entry sequence.
	if tail {
		c.a.CMPQMem(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxBase))
		c.a.JCC(amd64.GE, lFallback)
	}
	c.a.SHLQImm(amd64.RSI, 4)
	c.a.ADDQMem(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, 8))
	c.a.Bind(lUvCheck)
	c.a.CMPQImm(amd64.RDX, int32(tagClosure))
	c.a.JCC(amd64.NE, lFallback)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
	c.a.CMPL(amd64.RAX, amd64.RDX)
	c.a.JCC(amd64.NE, lFallback)

}

func (c *x64Baseline) emitTailAffine(p *tailAffine) {
	done := c.a.NewLabel()
	if c.hasSelfCall {
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, done)
	}
	c.a.CMPQMemImm(c.regBits(0), 4)
	c.a.JCC(amd64.L, done)
	c.a.MOVQLoad(amd64.RAX, c.regTag(0))
	c.a.MOVQLoad(amd64.RDX, c.regTag(1))
	c.a.ORQ(amd64.RAX, amd64.RDX)
	c.a.JCC(amd64.NE, done)
	// A real tail transition must have already reset frame state and slots.
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RAX, jitCFIsTailCall), 0)
	c.a.JCC(amd64.E, done)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.ADDQImm(amd64.RCX, int32(p.stackNeed))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.CMPQMem(amd64.RCX, amd64.BaseDisp(amd64.RDX, jitThStackLen))
	c.a.JCC(amd64.G, done)
	c.guardSelfClosure(0, done, true)
	c.a.MOVQLoad(amd64.RAX, c.regBits(0))
	c.a.MOVQLoad(amd64.RDX, c.regBits(1))
	for _, k := range tailBatches() {
		x := p.batch(k)
		loop, next := c.a.NewLabel(), c.a.NewLabel()
		c.a.Bind(loop)
		c.a.CMPQImm(amd64.RAX, int32(k))
		c.a.JCC(amd64.L, next)
		c.a.CMPQImm(x64Poll, int32(k))
		c.a.JCC(amd64.LE, next)
		if x.a != 1 {
			c.a.MOVImm64(amd64.RCX, x.a)
			c.a.IMULQ(amd64.RDX, amd64.RCX)
		}
		if x.b != 0 {
			c.a.MOVImm64(amd64.RCX, x.b)
			c.a.IMULQ(amd64.RCX, amd64.RAX)
			c.a.ADDQ(amd64.RDX, amd64.RCX)
		}
		if x.c != 0 {
			c.a.MOVImm64(amd64.RCX, x.c)
			c.a.ADDQ(amd64.RDX, amd64.RCX)
		}
		if x.mask != ^uint64(0) {
			c.a.MOVImm64(amd64.RCX, x.mask)
			c.a.ANDQ(amd64.RDX, amd64.RCX)
		}
		c.a.SUBQImm(amd64.RAX, int32(k))
		c.a.SUBQImm(x64Poll, int32(k))
		c.a.JMP(loop)
		c.a.Bind(next)
	}
	c.a.MOVQStore(c.regBits(0), amd64.RAX)
	c.a.MOVQStore(c.regBits(1), amd64.RDX)
	c.a.Bind(done)
}

// emitPureBinRecEntry emits a fast explicit-stack native loop for verified
// 1-parameter pure-integer binary self-recursive functions (plan != nil).
// On guard miss (non-int arg or rebound self upvalue) it falls through cleanly
// to baseline pc=0. Uses th.stack for explicit frames (never Go hardware CALL).
func (c *x64Baseline) emitPureBinRecEntry(plan *pureBinRecPlan) {
	stride := int32(c.bp.maxStack)
	strideBytes := stride * 16
	call1Off := int32(plan.call1Reg * 16)
	lFallback := c.a.NewLabel()
	if c.hasSelfCall {
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lFallback)
	}

	// Guard 1: R[0] must be tagInt (0).
	c.a.MOVQLoad(amd64.RAX, c.regTag(0))
	c.a.TESTQ(amd64.RAX, amd64.RAX)
	c.a.JCC(amd64.NE, lFallback)

	c.guardSelfClosure(plan.selfUpIdx, lFallback, false)

	// Setup explicit software stack machine inside th.stack.
	// RAX = n / ret, RCX = depth (0-based), RDX = maxFrames, RSI = sp, RDI = spLimit.
	lHead := c.a.NewLabel()
	lPush0 := c.a.NewLabel()
	lPop := c.a.NewLabel()
	lDone0 := c.a.NewLabel()
	lMatPoll := c.a.NewLabel()
	lMatCold := c.a.NewLabel()
	lMat := c.a.NewLabel()

	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, jitThFramesCap))
	c.a.SUBQMem(amd64.RDX, amd64.BaseDisp(amd64.R8, jitThNFrame)) // maxFrames = framesCap - nframe
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitThStackLen))
	c.a.SUBQImm(amd64.RDI, stride+stackSlack)
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack)) // spLimit = stack + (stackLen-stride-slack)*16
	c.a.MOVQ(amd64.RSI, x64Regs)
	c.a.XORQ(amd64.RCX, amd64.RCX)
	c.a.MOVQLoad(amd64.RAX, c.regBits(0))

	emitBaseJCC := func(val amd64.Reg, target amd64.Label) {
		c.a.CMPQImm(val, int32(plan.baseImm))
		switch plan.baseCmp {
		case selfRecLT:
			c.a.JCC(amd64.L, target)
		case selfRecLE:
			c.a.JCC(amd64.LE, target)
		case selfRecGT:
			c.a.JCC(amd64.G, target)
		case selfRecGE:
			c.a.JCC(amd64.GE, target)
		}
	}
	emitNotBaseJCC := func(val amd64.Reg, target amd64.Label) {
		c.a.CMPQImm(val, int32(plan.baseImm))
		switch plan.baseCmp {
		case selfRecLT:
			c.a.JCC(amd64.GE, target)
		case selfRecLE:
			c.a.JCC(amd64.G, target)
		case selfRecGT:
			c.a.JCC(amd64.LE, target)
		case selfRecGE:
			c.a.JCC(amd64.L, target)
		}
	}
	emitCombine := func(dst, rhs amd64.Reg) {
		switch plan.combine {
		case selfRecAdd:
			c.a.ADDQ(dst, rhs)
		case selfRecSub:
			c.a.SUBQ(dst, rhs)
		case selfRecMul:
			c.a.IMULQ(dst, rhs)
		}
	}

	c.a.Bind(lHead)
	lNotBase := c.a.NewLabel()
	emitNotBaseJCC(amd64.RAX, lNotBase)
	if plan.baseIsConst {
		c.a.MOVImm64(amd64.RAX, uint64(plan.baseConstVal))
	}
	c.a.JMP(lPop)

	c.a.Bind(lNotBase)
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, lMatPoll)
	c.a.CMPQ(amd64.RCX, amd64.RDX)
	c.a.JCC(amd64.GE, lMatCold)
	c.a.CMPQ(amd64.RSI, amd64.RDI)
	c.a.JCC(amd64.GE, lMatCold)

	// Leaf-pair short-circuit: when both (n+d1) and (n+d2) hit base, compute inline.
	c.a.LEAQ(amd64.R8, amd64.BaseDisp(amd64.RAX, int32(plan.d1)))
	emitNotBaseJCC(amd64.R8, lPush0)
	c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.RAX, int32(plan.d2)))
	emitNotBaseJCC(amd64.R9, lPush0)
	if plan.baseIsConst {
		c.a.MOVImm64(amd64.RAX, uint64(plan.combineVal(plan.baseConstVal, plan.baseConstVal)))
	} else {
		c.a.MOVQ(amd64.RAX, amd64.R8)
		emitCombine(amd64.RAX, amd64.R9)
		if plan.addConst != 0 {
			c.a.ADDQImm(amd64.RAX, int32(plan.addConst))
		}
	}
	c.a.JMP(lPop)

	c.a.Bind(lPush0)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0) // site = 0
	c.a.ADDQImm(amd64.RSI, strideBytes)
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.ADDQImm(amd64.RAX, int32(plan.d1))
	c.a.JMP(lHead)

	c.a.Bind(lPop)
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lDone0)
	c.a.SUBQImm(amd64.RSI, strideBytes)
	c.a.SUBQImm(amd64.RCX, 1)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, 8))
	c.a.TESTQ(amd64.R8, amd64.R8)
	lPopSite1 := c.a.NewLabel()
	c.a.JCC(amd64.NE, lPopSite1)
	// Returned from site 0: save R1, mark site 1, recurse on n+d2.
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 1)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	c.a.ADDQImm(amd64.RAX, int32(plan.d2))
	c.a.ADDQImm(amd64.RSI, strideBytes)
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.JMP(lHead)

	c.a.Bind(lPopSite1)
	// Returned from site 1: combine savedR1 (lhs) with ret (rhs), apply optional addConst, keep popping.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, call1Off))
	emitCombine(amd64.R8, amd64.RAX)
	if plan.addConst != 0 {
		c.a.ADDQImm(amd64.R8, int32(plan.addConst))
	}
	c.a.MOVQ(amd64.RAX, amd64.R8)
	c.a.JMP(lPop)

	c.a.Bind(lFallback)
	_ = emitBaseJCC

	c.deferred = append(c.deferred, func() {
		c.a.Bind(lDone0)
		c.storeRegTagImm(0, amd64.RAX, int32(tagInt))
		c.emitReturn1(0)

		c.a.Bind(lMatPoll)
		c.a.XORQ(amd64.RDI, amd64.RDI) // isCold = 0
		c.a.JMP(lMat)
		c.a.Bind(lMatCold)
		c.a.MOVImm64(amd64.RDI, 1) // isCold = 1

		c.a.Bind(lMat)
		// Save current n/tag in top frame slot (sp is strictly in-bounds).
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0)
		lMatHaveDepth := c.a.NewLabel()
		c.a.TESTQ(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, lMatHaveDepth)
		c.a.TESTQ(amd64.RDI, amd64.RDI)
		c.a.JCC(amd64.E, c.poll(0))
		// lMatCold at depth==0: populate call1 args so Go grows stack or raises stack overflow.
		c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off), amd64.R8)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), int32(tagClosure))
		c.a.ADDQImm(amd64.RAX, int32(plan.d1))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off+16), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+24), 0)
		c.a.JMP(c.cold(plan.call1PC))

		c.a.Bind(lMatHaveDepth)
		// Persist isCold (RDI) in optSpill[0] and depth (RCX) in optSpill[1].
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), amd64.RDI)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RCX)

		c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxBase))  // curBase
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxCurCF)) // curCF
		c.a.MOVQ(amd64.RSI, x64Regs)                                 // frameSP
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))

		// Frame i = 0 (preserve origCF's funcIdx/nresults/oldPC/kind; update pc only).
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 8))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0)
		lF0Site1 := c.a.NewLabel()
		lF0Done := c.a.NewLabel()
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.NE, lF0Site1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call1PC+1))
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call1Reg))) // prevFuncIdx
		c.a.JMP(lF0Done)
		c.a.Bind(lF0Site1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call2PC+1))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), 0)
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call2Reg))) // prevFuncIdx
		c.a.Bind(lF0Done)

		c.a.ADDQImm(amd64.R8, stride)
		c.a.ADDQImm(amd64.R10, jitCFSize)
		c.a.ADDQImm(amd64.RSI, strideBytes)
		c.a.MOVImm64(amd64.RDI, 1) // i = 1

		lMatLoop := c.a.NewLabel()
		lMatTop := c.a.NewLabel()
		c.a.Bind(lMatLoop)
		c.a.CMPQ(amd64.RDI, amd64.RCX)
		c.a.JCC(amd64.GE, lMatTop)

		lCF0Clean := c.a.NewLabel()
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, jitCFDirty), 0)
		c.a.JCC(amd64.E, lCF0Clean)
		for off := int32(0); off < jitCFSize; off += 8 {
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off), 0)
		}
		c.a.Bind(lCF0Clean)
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitCFClRef), amd64.RDX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFBase), amd64.R8)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFFuncIdx), amd64.R9)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFNResults), 1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFOldPC), -1)

		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 8))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0)
		lFiSite1 := c.a.NewLabel()
		lFiDone := c.a.NewLabel()
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.NE, lFiSite1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call1PC+1))
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call1Reg)))
		c.a.JMP(lFiDone)
		c.a.Bind(lFiSite1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call2PC+1))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), 0)
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call2Reg)))
		c.a.Bind(lFiDone)

		c.a.ADDQImm(amd64.R8, stride)
		c.a.ADDQImm(amd64.R10, jitCFSize)
		c.a.ADDQImm(amd64.RSI, strideBytes)
		c.a.ADDQImm(amd64.RDI, 1)
		c.a.JMP(lMatLoop)

		// Top frame i == depth (already has [RSI+0] = n, [RSI+8] = 0).
		c.a.Bind(lMatTop)
		lCFTopClean := c.a.NewLabel()
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, jitCFDirty), 0)
		c.a.JCC(amd64.E, lCFTopClean)
		for off := int32(0); off < jitCFSize; off += 8 {
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off), 0)
		}
		c.a.Bind(lCFTopClean)
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitCFClRef), amd64.RDX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFBase), amd64.R8)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFFuncIdx), amd64.R9)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFNResults), 1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFOldPC), -1)

		// Update Thread watermarks & jitExecCtx.
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxCI))
		c.a.ADDQ(amd64.R11, amd64.RCX) // newCI = origCI + depth
		c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.R11, 1))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThNFrame), amd64.RDX)
		lMatHFOK := c.a.NewLabel()
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitThHighFrames))
		c.a.JCC(amd64.LE, lMatHFOK)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThHighFrames), amd64.RDX)
		c.a.Bind(lMatHFOK)
		c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.R8, stride))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThTop), amd64.RDX)
		lMatHSOK := c.a.NewLabel()
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitThHighStack))
		c.a.JCC(amd64.LE, lMatHSOK)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThHighStack), amd64.RDX)
		c.a.Bind(lMatHSOK)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.R10)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R11)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.R8)
		c.a.MOVQ(x64Regs, amd64.RSI)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.poll(0))
		// lMatCold at depth>0: populate call1 args so Go grows stack or raises stack overflow.
		c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off), amd64.R8)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), int32(tagClosure))
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
		c.a.ADDQImm(amd64.RAX, int32(plan.d1))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off+16), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+24), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call1PC))
		c.a.JMP(c.cold(plan.call1PC))
	})
}

// emitPureBinRec2Entry emits a fast explicit-stack native loop for verified
// 2-parameter pure-integer binary self-recursive functions (plan != nil).
// On guard miss (non-int args or rebound self upvalue) it falls through cleanly
// to baseline pc=0. Uses th.stack for explicit frames (never Go hardware CALL).
func (c *x64Baseline) emitPureBinRec2Entry(plan *pureBinRec2Plan) {
	stride := int32(c.bp.maxStack)
	strideBytes := stride * 16
	call1Off := int32(plan.call1Reg * 16)
	lFallback := c.a.NewLabel()
	if c.hasSelfCall {
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lFallback)
	}

	// Guard 1: R[0] and R[1] must both be tagInt (0).
	c.a.MOVQLoad(amd64.RAX, c.regTag(0))
	c.a.MOVQLoad(amd64.RDX, c.regTag(1))
	c.a.ORQ(amd64.RAX, amd64.RDX)
	c.a.JCC(amd64.NE, lFallback)

	c.guardSelfClosure(plan.selfUpIdx, lFallback, false)

	// Explicit software stack machine inside th.stack:
	// RAX = a / ret, R11 = b, RCX = depth (0-based), RDX = maxFrames, RSI = sp, RDI = spLimit.
	lHead := c.a.NewLabel()
	lPush0 := c.a.NewLabel()
	lPop := c.a.NewLabel()
	lDone0 := c.a.NewLabel()
	lMatPoll := c.a.NewLabel()
	lMatCold := c.a.NewLabel()
	lMat := c.a.NewLabel()

	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R8, jitThFramesCap))
	c.a.SUBQMem(amd64.RDX, amd64.BaseDisp(amd64.R8, jitThNFrame))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitThStackLen))
	c.a.SUBQImm(amd64.RDI, stride+stackSlack)
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQ(amd64.RSI, x64Regs)
	c.a.XORQ(amd64.RCX, amd64.RCX)
	c.a.MOVQLoad(amd64.RAX, c.regBits(0))
	c.a.MOVQLoad(amd64.R11, c.regBits(1))

	emitCmpClause := func(aReg, bReg amd64.Reg, cl selfRec2Clause) {
		lhs := aReg
		if cl.lhsReg == 1 {
			lhs = bReg
		}
		if cl.isReg {
			rhs := aReg
			if cl.rhsReg == 1 {
				rhs = bReg
			}
			c.a.CMPQ(lhs, rhs)
		} else {
			c.a.CMPQImm(lhs, int32(cl.imm))
		}
	}
	emitClauseTrueJCC := func(cl selfRec2Clause, target amd64.Label) {
		switch cl.cmp {
		case selfRec2EQ:
			c.a.JCC(amd64.E, target)
		case selfRec2LT:
			c.a.JCC(amd64.L, target)
		case selfRec2LE:
			c.a.JCC(amd64.LE, target)
		case selfRec2GT:
			c.a.JCC(amd64.G, target)
		case selfRec2GE:
			c.a.JCC(amd64.GE, target)
		}
	}
	emitClauseFalseJCC := func(cl selfRec2Clause, target amd64.Label) {
		switch cl.cmp {
		case selfRec2EQ:
			c.a.JCC(amd64.NE, target)
		case selfRec2LT:
			c.a.JCC(amd64.GE, target)
		case selfRec2LE:
			c.a.JCC(amd64.G, target)
		case selfRec2GT:
			c.a.JCC(amd64.LE, target)
		case selfRec2GE:
			c.a.JCC(amd64.L, target)
		}
	}
	emitNotBaseJCC := func(aReg, bReg amd64.Reg, notBaseTarget amd64.Label) {
		if plan.numClauses == 1 {
			emitCmpClause(aReg, bReg, plan.clauses[0])
			emitClauseFalseJCC(plan.clauses[0], notBaseTarget)
			return
		}
		lIsBase := c.a.NewLabel()
		for i := 0; i < plan.numClauses-1; i++ {
			emitCmpClause(aReg, bReg, plan.clauses[i])
			emitClauseTrueJCC(plan.clauses[i], lIsBase)
		}
		last := plan.clauses[plan.numClauses-1]
		emitCmpClause(aReg, bReg, last)
		emitClauseFalseJCC(last, notBaseTarget)
		c.a.Bind(lIsBase)
	}
	emitAddDelta := func(dst, src amd64.Reg, d int64) {
		if d == 0 {
			if dst != src {
				c.a.MOVQ(dst, src)
			}
		} else {
			c.a.LEAQ(dst, amd64.BaseDisp(src, int32(d)))
		}
	}
	emitCombine := func(dst, rhs amd64.Reg) {
		switch plan.combine {
		case selfRecAdd:
			c.a.ADDQ(dst, rhs)
		case selfRecSub:
			c.a.SUBQ(dst, rhs)
		case selfRecMul:
			c.a.IMULQ(dst, rhs)
		}
	}

	c.a.Bind(lHead)
	lNotBase := c.a.NewLabel()
	emitNotBaseJCC(amd64.RAX, amd64.R11, lNotBase)
	switch plan.baseRet {
	case selfRec2BaseConst:
		c.a.MOVImm64(amd64.RAX, uint64(plan.baseConstVal))
	case selfRec2BaseArg1:
		c.a.MOVQ(amd64.RAX, amd64.R11)
	}
	c.a.JMP(lPop)

	c.a.Bind(lNotBase)
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, lMatPoll)
	c.a.CMPQ(amd64.RCX, amd64.RDX)
	c.a.JCC(amd64.GE, lMatCold)
	c.a.CMPQ(amd64.RSI, amd64.RDI)
	c.a.JCC(amd64.GE, lMatCold)

	// Leaf-pair short-circuit: when both children hit base, compute inline.
	emitAddDelta(amd64.R8, amd64.RAX, plan.da1)
	emitAddDelta(amd64.R9, amd64.R11, plan.db1)
	emitNotBaseJCC(amd64.R8, amd64.R9, lPush0)
	if plan.baseRet == selfRec2BaseArg0 {
		c.a.MOVQ(amd64.R10, amd64.R8)
	} else if plan.baseRet == selfRec2BaseArg1 {
		c.a.MOVQ(amd64.R10, amd64.R9)
	}
	emitAddDelta(amd64.R8, amd64.RAX, plan.da2)
	emitAddDelta(amd64.R9, amd64.R11, plan.db2)
	emitNotBaseJCC(amd64.R8, amd64.R9, lPush0)
	if plan.baseRet == selfRec2BaseConst {
		c.a.MOVImm64(amd64.RAX, uint64(plan.combineVal(plan.baseConstVal, plan.baseConstVal)))
	} else {
		c.a.MOVQ(amd64.RAX, amd64.R10)
		rhs := amd64.R8
		if plan.baseRet == selfRec2BaseArg1 {
			rhs = amd64.R9
		}
		emitCombine(amd64.RAX, rhs)
		if plan.addConst != 0 {
			c.a.ADDQImm(amd64.RAX, int32(plan.addConst))
		}
	}
	c.a.JMP(lPop)

	c.a.Bind(lPush0)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0) // site = 0
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 16), amd64.R11)
	c.a.ADDQImm(amd64.RSI, strideBytes)
	c.a.ADDQImm(amd64.RCX, 1)
	if plan.da1 != 0 {
		c.a.ADDQImm(amd64.RAX, int32(plan.da1))
	}
	if plan.db1 != 0 {
		c.a.ADDQImm(amd64.R11, int32(plan.db1))
	}
	c.a.JMP(lHead)

	c.a.Bind(lPop)
	c.a.TESTQ(amd64.RCX, amd64.RCX)
	c.a.JCC(amd64.E, lDone0)
	c.a.SUBQImm(amd64.RSI, strideBytes)
	c.a.SUBQImm(amd64.RCX, 1)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, 8))
	c.a.TESTQ(amd64.R8, amd64.R8)
	lPopSite1 := c.a.NewLabel()
	c.a.JCC(amd64.NE, lPopSite1)
	// Returned from site 0: save R1, mark site 1, recurse on (a+da2, b+db2).
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off), amd64.RAX)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 1)
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, 16))
	if plan.da2 != 0 {
		c.a.ADDQImm(amd64.RAX, int32(plan.da2))
	}
	if plan.db2 != 0 {
		c.a.ADDQImm(amd64.R11, int32(plan.db2))
	}
	c.a.ADDQImm(amd64.RSI, strideBytes)
	c.a.ADDQImm(amd64.RCX, 1)
	c.a.JMP(lHead)

	c.a.Bind(lPopSite1)
	// Returned from site 1: combine savedR1 (lhs) with ret (rhs), apply optional addConst, keep popping.
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, call1Off))
	emitCombine(amd64.R8, amd64.RAX)
	if plan.addConst != 0 {
		c.a.ADDQImm(amd64.R8, int32(plan.addConst))
	}
	c.a.MOVQ(amd64.RAX, amd64.R8)
	c.a.JMP(lPop)

	c.a.Bind(lFallback)

	c.deferred = append(c.deferred, func() {
		c.a.Bind(lDone0)
		c.storeRegTagImm(0, amd64.RAX, int32(tagInt))
		c.emitReturn1(0)

		c.a.Bind(lMatPoll)
		c.a.XORQ(amd64.RDI, amd64.RDI) // isCold = 0
		c.a.JMP(lMat)
		c.a.Bind(lMatCold)
		c.a.MOVImm64(amd64.RDI, 1) // isCold = 1

		c.a.Bind(lMat)
		// Save current (a, b) with tagInt in top frame slots (sp is strictly in-bounds).
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 16), amd64.R11)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 24), 0)
		lMatHaveDepth := c.a.NewLabel()
		c.a.TESTQ(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.NE, lMatHaveDepth)
		c.a.TESTQ(amd64.RDI, amd64.RDI)
		c.a.JCC(amd64.E, c.poll(0))
		// lMatCold at depth==0: populate call1 args so Go grows stack or raises stack overflow.
		c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off), amd64.R8)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), int32(tagClosure))
		if plan.da1 != 0 {
			c.a.ADDQImm(amd64.RAX, int32(plan.da1))
		}
		if plan.db1 != 0 {
			c.a.ADDQImm(amd64.R11, int32(plan.db1))
		}
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off+16), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+24), 0)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off+32), amd64.R11)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+40), 0)
		c.a.JMP(c.cold(plan.call1PC))

		c.a.Bind(lMatHaveDepth)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), amd64.RDI)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill+8), amd64.RCX)

		c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxBase))  // curBase
		c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxCurCF)) // curCF
		c.a.MOVQ(amd64.RSI, x64Regs)                                 // frameSP
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))

		// Frame i = 0 (preserve origCF's funcIdx/nresults/oldPC/kind; update pc only).
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 8))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 24), 0)
		lF0Site1 := c.a.NewLabel()
		lF0Done := c.a.NewLabel()
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.NE, lF0Site1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call1PC+1))
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call1Reg)))
		c.a.JMP(lF0Done)
		c.a.Bind(lF0Site1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call2PC+1))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), 0)
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call2Reg)))
		c.a.Bind(lF0Done)

		c.a.ADDQImm(amd64.R8, stride)
		c.a.ADDQImm(amd64.R10, jitCFSize)
		c.a.ADDQImm(amd64.RSI, strideBytes)
		c.a.MOVImm64(amd64.RDI, 1) // i = 1

		lMatLoop := c.a.NewLabel()
		lMatTop := c.a.NewLabel()
		c.a.Bind(lMatLoop)
		c.a.CMPQ(amd64.RDI, amd64.RCX)
		c.a.JCC(amd64.GE, lMatTop)

		lCF0Clean := c.a.NewLabel()
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, jitCFDirty), 0)
		c.a.JCC(amd64.E, lCF0Clean)
		for off := int32(0); off < jitCFSize; off += 8 {
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off), 0)
		}
		c.a.Bind(lCF0Clean)
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitCFClRef), amd64.RDX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFBase), amd64.R8)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFFuncIdx), amd64.R9)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFNResults), 1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFOldPC), -1)

		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 8))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 8), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, 24), 0)
		lFiSite1 := c.a.NewLabel()
		lFiDone := c.a.NewLabel()
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.NE, lFiSite1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call1PC+1))
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call1Reg)))
		c.a.JMP(lFiDone)
		c.a.Bind(lFiSite1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call2PC+1))
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), 0)
		c.a.LEAQ(amd64.R9, amd64.BaseDisp(amd64.R8, int32(plan.call2Reg)))
		c.a.Bind(lFiDone)

		c.a.ADDQImm(amd64.R8, stride)
		c.a.ADDQImm(amd64.R10, jitCFSize)
		c.a.ADDQImm(amd64.RSI, strideBytes)
		c.a.ADDQImm(amd64.RDI, 1)
		c.a.JMP(lMatLoop)

		// Top frame i == depth (already has R[0]=(a,0), R[1]=(b,0)).
		c.a.Bind(lMatTop)
		lCFTopClean := c.a.NewLabel()
		c.a.CMPBMemImm(amd64.BaseDisp(amd64.R10, jitCFDirty), 0)
		c.a.JCC(amd64.E, lCFTopClean)
		for off := int32(0); off < jitCFSize; off += 8 {
			c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, off), 0)
		}
		c.a.Bind(lCFTopClean)
		c.a.MOVLStore(amd64.BaseDisp(amd64.R10, jitCFClRef), amd64.RDX)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFBase), amd64.R8)
		c.a.MOVQStore(amd64.BaseDisp(amd64.R10, jitCFFuncIdx), amd64.R9)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFNResults), 1)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFOldPC), -1)

		// Update Thread watermarks & jitExecCtx.
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxTh))
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxCI))
		c.a.ADDQ(amd64.R11, amd64.RCX) // newCI = origCI + depth
		c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.R11, 1))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThNFrame), amd64.RDX)
		lMatHFOK := c.a.NewLabel()
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitThHighFrames))
		c.a.JCC(amd64.LE, lMatHFOK)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThHighFrames), amd64.RDX)
		c.a.Bind(lMatHFOK)
		c.a.LEAQ(amd64.RDX, amd64.BaseDisp(amd64.R8, stride))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThTop), amd64.RDX)
		lMatHSOK := c.a.NewLabel()
		c.a.CMPQMem(amd64.RDX, amd64.BaseDisp(amd64.RAX, jitThHighStack))
		c.a.JCC(amd64.LE, lMatHSOK)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RAX, jitThHighStack), amd64.RDX)
		c.a.Bind(lMatHSOK)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.R10)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R11)
		c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.R8)
		c.a.MOVQ(x64Regs, amd64.RSI)
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxOptSpill))
		c.a.TESTQ(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, c.poll(0))
		// lMatCold at depth>0: populate call1 args so Go grows stack or raises stack overflow.
		c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off), amd64.R8)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+8), int32(tagClosure))
		c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RSI, 0))
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, 16))
		if plan.da1 != 0 {
			c.a.ADDQImm(amd64.RAX, int32(plan.da1))
		}
		if plan.db1 != 0 {
			c.a.ADDQImm(amd64.R11, int32(plan.db1))
		}
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off+16), amd64.RAX)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+24), 0)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, call1Off+32), amd64.R11)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, call1Off+40), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.R10, jitCFPC), int32(plan.call1PC))
		c.a.JMP(c.cold(plan.call1PC))
	})
}

func (c *x64Baseline) emitReturn1(a int) {
	c.loadReg(a, amd64.R10, amd64.R11) // retVal = (R10, R11)
	c.emitReturn1Loaded()
}

func (c *x64Baseline) emitReturn1Loaded() {
	if c.hasSelfCall {
		lFastRet := c.a.NewLabel()
		c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
		c.a.JCC(amd64.NE, lFastRet)
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lFastRet)
			c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth))
			c.a.SUBQImm(amd64.RDX, 1)
			c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), amd64.RDX)
			c.a.RET()
		})
	}
	c.emitPopLuaFrame()

	lSetTop := c.a.NewLabel()
	lNotOne := c.a.NewLabel()
	c.a.CMPQImm(amd64.RCX, 1)
	c.a.JCC(amd64.NE, lNotOne)
	c.a.MOVQ(amd64.RDI, amd64.RDX)
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.R10)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 8), amd64.R11)
	c.a.ADDQImm(amd64.RDX, 1)
	c.a.Bind(lSetTop)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.RDX)
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxEntryDepth))
	c.a.JCC(amd64.LE, c.doneLabel())
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxHelperRetRestore))
	c.a.JMPReg(amd64.RCX)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lNotOne)
		c.a.TESTQ(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lSetTop)
		c.a.MOVQ(amd64.RDI, amd64.RDX)
		c.a.SHLQImm(amd64.RDI, 4)
		c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack))
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.R10)
		c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 8), amd64.R11)
		c.a.CMPQImm(amd64.RCX, 0)
		lMultRet := c.a.NewLabel()
		c.a.JCC(amd64.L, lMultRet)
		c.a.ADDQImm(amd64.RDI, 16)
		c.a.LEAQ(amd64.R10, amd64.BaseDisp(amd64.RCX, -1))
		lLoop := c.a.NewLabel()
		c.a.Bind(lLoop)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 0), 0)
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 8), int32(tagNil))
		c.a.ADDQImm(amd64.RDI, 16)
		c.a.SUBQImm(amd64.R10, 1)
		c.a.JCC(amd64.NE, lLoop)
		c.a.ADDQ(amd64.RDX, amd64.RCX)
		c.a.JMP(lSetTop)
		c.a.Bind(lMultRet)
		c.a.ADDQImm(amd64.RDX, 1)
		c.a.JMP(lSetTop)
	})
}

func (c *x64Baseline) emitReturn(ipc int, w bytecode.Instruction) {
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
	c.a.JMP(c.cold(ipc))
}

// emitReturnRestoreCaller restores caller frame (inputs: RSI=popped frame, R9=newNFrame > entryDepth)
// and tail-jumps directly to caller's native pcEntries[callerPC], or exits jitExitReload.
func (c *x64Baseline) emitReturnRestoreCaller() {
	c.a.Bind(c.retRestore)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxHelperRetRestore))
	c.a.JMPReg(amd64.RCX)
}

func (c *x64Baseline) emitReturnRestoreCallerBody() {
	c.a.Bind(c.retRestore)
	c.a.LEAQ(amd64.RAX, amd64.BaseDisp(amd64.R9, -1))          // callerCI
	c.a.LEAQ(amd64.RCX, amd64.BaseDisp(amd64.RSI, -jitCFSize)) // callerCF
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFKind), 0)
	lCheckPCallRet := c.a.NewLabel()
	c.a.JCC(amd64.NE, lCheckPCallRet)
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFFinish), 0)
	lCheckFinish := c.a.NewLabel()
	c.a.JCC(amd64.NE, lCheckFinish)
	lRestoreLua := c.a.NewLabel()
	c.a.Bind(lRestoreLua)

	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitCFClRef))
	// Fast same-closure return path: skip resolve, protos, upvals, BP reload.
	lDiffCl := c.a.NewLabel()
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
	c.a.CMPL(amd64.RDX, amd64.RDI)
	c.a.JCC(amd64.NE, lDiffCl)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RCX)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxCurPCTable))
	c.a.MOVQLoad(amd64.RAX, amd64.BaseDisp(amd64.RCX, jitCFPC))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.RCX, jitCFBase))
	c.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.R11, amd64.RAX, 8, 0))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.MOVQ(x64Regs, amd64.RDI)
	c.a.SHLQImm(x64Regs, 4)
	c.a.ADDQMem(x64Regs, amd64.BaseDisp(x64Ctx, jitCtxStack))
	c.a.JMPReg(amd64.R11)

	c.a.Bind(lDiffCl)
	c.emitResolveSmall(amd64.RDX, amd64.RSI, amd64.RDI) // RSI = caller *Closure
	c.a.MOVLLoad(amd64.R8, amd64.BaseDisp(amd64.RSI, jitClProtoIdx))
	c.a.CMPQMem(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxJITProtoCap))
	c.a.JCC(amd64.AE, c.reloadLabel())
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxJITPCTables))
	c.a.MOVQLoad(amd64.R11, amd64.Indexed(amd64.R9, amd64.R8, 8, 0)) // R11 = caller pcEntries base
	c.a.TESTQ(amd64.R11, amd64.R11)
	c.a.JCC(amd64.E, c.reloadLabel())

	// Hoist return target load ahead of ctx/upval/bp updates to hide load-to-use latency.
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.RCX, jitCFPC))
	c.a.MOVQLoad(amd64.R10, amd64.Indexed(amd64.R11, amd64.RDI, 8, 0))

	// Caller is compiled: update ctx & pinned regs and tail-jump!
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.RAX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RCX)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxCurClRef), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurPCTable), amd64.R11)
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.RCX, jitCFBase))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.MOVQ(x64Regs, amd64.RDI)
	c.a.SHLQImm(x64Regs, 4)
	c.a.ADDQMem(x64Regs, amd64.BaseDisp(x64Ctx, jitCtxStack))

	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RSI, jitClUpvalsRef))
	lNoUv := c.a.NewLabel()
	lCheckBP := c.a.NewLabel()
	c.a.TESTL(amd64.RDX, amd64.RDX)
	c.a.JCC(amd64.E, lNoUv)
	c.emitResolveSmall(amd64.RDX, amd64.RDX, amd64.RDI)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), amd64.RDX)
	c.a.JMP(lCheckBP)
	c.a.Bind(lNoUv)
	c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxClUpvals), 0)

	c.a.Bind(lCheckBP)
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxProtos))
	c.a.MOVQLoad(amd64.R9, amd64.Indexed(amd64.R9, amd64.R8, 8, 0)) // R9 = caller *boundProto
	lSameBP := c.a.NewLabel()
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.JCC(amd64.E, lSameBP)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurBP), amd64.R9)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitBPConsts))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxConsts), amd64.RDX)
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R9, jitBPIC))
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxIC), amd64.RDX)
	c.a.Bind(lSameBP)

	c.a.JMPReg(amd64.R10)

	// Fast return through unhooked framePCall (nresults 0..2) into Lua grandparent.
	c.a.Bind(lCheckPCallRet)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFKind), jitFramePCall)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFFinish), 0)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFTopProtected), 0)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 1)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitCFCallDepthGen))
	c.a.MOVLLoad(amd64.RSI, amd64.BaseDisp(amd64.R8, jitThCallDepthGen))
	c.a.CMPL(amd64.RDX, amd64.RSI)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.CMPQMem(amd64.RAX, amd64.BaseDisp(x64Ctx, jitCtxEntryDepth))
	c.a.JCC(amd64.LE, c.reloadLabel())
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(amd64.RCX, jitCFNResults))
	c.a.CMPQImm(amd64.R9, 0)
	c.a.JCC(amd64.L, c.reloadLabel())
	c.a.CMPQImm(amd64.R9, 2)
	c.a.JCC(amd64.G, c.reloadLabel())
	// Check grandparent is plain frameLua with finish == finishNone.
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFKind-jitCFSize), 0)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFFinish-jitCFSize), 0)
	c.a.JCC(amd64.NE, c.reloadLabel())

	// Release pcall call-depth slot, restore errFuncSlot, pop framePCall.
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(amd64.RDX, 0))
	c.a.SUBQImm(amd64.RSI, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDX, 0), amd64.RSI)
	c.a.MOVZXWL(amd64.RDX, amd64.BaseDisp(amd64.R8, jitThCallDepthHeldCount))
	c.a.SUBLImm(amd64.RDX, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.R8, jitThCallDepthHeldCount), amd64.RDX)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFCallDepthGen), 0)
	c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitCFPrevErrFunc))
	c.a.MOVLStore(amd64.BaseDisp(amd64.R8, jitThErrFuncSlot), amd64.RDX)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThNFrame), amd64.RAX)

	// Move results [true, res0?] from boolSlot=cf.base to funcIdx=cf.funcIdx.
	c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitCFFuncIdx))
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitCFBase))
	lPCResDone := c.a.NewLabel()
	lPCRes2 := c.a.NewLabel()
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lPCResDone)
	c.a.MOVQ(amd64.RDI, amd64.RDX)
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack)) // RDI = &stack[funcIdx]
	c.a.MOVQ(amd64.R10, amd64.RSI)
	c.a.SHLQImm(amd64.R10, 4)
	c.a.ADDQMem(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxStack)) // R10 = &stack[boolSlot]
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R10, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.R11)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R10, 8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 8), amd64.R11)
	c.a.CMPQImm(amd64.R9, 2)
	c.a.JCC(amd64.E, lPCRes2)
	c.a.ADDQImm(amd64.RDX, 1)
	c.a.JMP(lPCResDone)
	c.a.Bind(lPCRes2)
	c.a.LEAQ(amd64.RSI, amd64.BaseDisp(amd64.RSI, 1)) // boolSlot + 1
	lPCNoRes0 := c.a.NewLabel()
	lPCRes2Done := c.a.NewLabel()
	c.a.CMPQMem(amd64.RSI, amd64.BaseDisp(amd64.R8, jitThTop))
	c.a.JCC(amd64.GE, lPCNoRes0)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R10, 16))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 16), amd64.R11)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.R10, 24))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 24), amd64.R11)
	c.a.JMP(lPCRes2Done)
	c.a.Bind(lPCNoRes0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 16), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 24), int32(tagNil))
	c.a.Bind(lPCRes2Done)
	c.a.ADDQImm(amd64.RDX, 2)
	c.a.Bind(lPCResDone)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.RDX)

	// Advance to grandparent frame and reuse lRestoreLua.
	c.a.SUBQImm(amd64.RAX, 1)
	c.a.SUBQImm(amd64.RCX, jitCFSize)
	c.a.JMP(lRestoreLua)

	// Fast completion for native __index (finishSetReg) and __newindex (finishSetDrop).
	// Inputs: RAX=callerCI, RCX=callerCF.
	c.a.Bind(lCheckFinish)
	c.a.MOVZXBL(amd64.RDX, amd64.BaseDisp(amd64.RCX, jitCFFinish))
	c.a.CMPLImm(amd64.RDX, int32(jitFinishSetReg))
	lFinOK := c.a.NewLabel()
	c.a.JCC(amd64.E, lFinOK)
	c.a.CMPLImm(amd64.RDX, int32(jitFinishSetDrop))
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.Bind(lFinOK)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 1)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RCX, jitCFFinishDepthSlots), 1)
	c.a.JCC(amd64.NE, c.reloadLabel())
	c.a.MOVLLoad(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitCFCallDepthGen))
	c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.R8, jitThCallDepthGen))
	c.a.CMPL(amd64.RSI, amd64.RDI)
	c.a.JCC(amd64.NE, c.reloadLabel())

	// Release call depth slot on callerCF.
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxStateNCCalls))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(amd64.RSI, 0))
	c.a.SUBQImm(amd64.RDI, 1)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, 0), amd64.RDI)
	c.a.MOVZXWL(amd64.RSI, amd64.BaseDisp(amd64.R8, jitThCallDepthHeldCount))
	c.a.SUBLImm(amd64.RSI, 1)
	c.a.MOVWStore(amd64.BaseDisp(amd64.R8, jitThCallDepthHeldCount), amd64.RSI)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFCallDepthSlots), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinishDepthSlots), 0)
	c.a.MOVLStoreImm32(amd64.BaseDisp(amd64.RCX, jitCFCallDepthGen), 0)
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinish), 0)

	lFinDone := c.a.NewLabel()
	c.a.CMPLImm(amd64.RDX, int32(jitFinishSetReg))
	c.a.JCC(amd64.NE, lFinDone)
	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(amd64.RCX, jitCFOldTop))
	c.a.MOVZXBL(amd64.RDI, amd64.BaseDisp(amd64.RCX, jitCFFinishReg))
	c.a.MOVBStoreImm8(amd64.BaseDisp(amd64.RCX, jitCFFinishReg), 0)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(amd64.RCX, jitCFBase))
	c.a.SHLQImm(amd64.RDI, 4)
	c.a.ADDQMem(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxStack)) // RDI = &stack[callerBase+finishReg]
	lFinNil := c.a.NewLabel()
	c.a.CMPQMem(amd64.RSI, amd64.BaseDisp(amd64.R8, jitThTop))
	c.a.JCC(amd64.GE, lFinNil)
	c.a.SHLQImm(amd64.RSI, 4)
	c.a.ADDQMem(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxStack)) // RSI = &stack[oldTop]
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, 0))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 0), amd64.R11)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(amd64.RSI, 8))
	c.a.MOVQStore(amd64.BaseDisp(amd64.RDI, 8), amd64.R11)
	c.a.JMP(lFinDone)
	c.a.Bind(lFinNil)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 0), 0)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RDI, 8), int32(tagNil))
	c.a.Bind(lFinDone)
	c.a.JMP(lRestoreLua)
}

// emitSyncFastRec flushes any pending shadow self-recursion frames into th.frames
// before executing a non-self call, tailcall, upvalue capture/close, or opt-loop.
// Preserves RAX, RDX, and all pinned registers (x64Ctx, x64Regs, x64PagePtrs, x64Poll).
func (c *x64Baseline) emitSyncFastRec() {
	if !c.hasSelfCall {
		return
	}
	lDone := c.a.NewLabel()
	lMat := c.a.NewLabel()
	c.a.CMPQMemImm(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)
	c.a.JCC(amd64.NE, lMat)
	c.a.Bind(lDone)
	c.deferred = append(c.deferred, func() {
		c.a.Bind(lMat)
		c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxHelperMatFastRec))
		c.a.CALLReg(amd64.R11)
		c.a.JMP(lDone)
	})
}

// emitMaterializeFastRecBody flushes ctx.fastRecDepth (1..jitFastRecMax) shadow
// self-recursion entries from fastRecBuf into th.frames, unwinds the matching hardware
// CALL return addresses from RSP, and updates ctx & Thread state.
// Preserves RAX, RDX, and all pinned registers; clobbers RCX, RSI, RDI, R8, R9, R10, R11.
func (c *x64Baseline) emitMaterializeFastRecBody() {
	c.a.POPQ(amd64.R11)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp), amd64.R11)

	c.a.MOVQLoad(amd64.RSI, amd64.BaseDisp(x64Ctx, jitCtxCurCF))
	c.a.MOVQLoad(amd64.R9, amd64.BaseDisp(x64Ctx, jitCtxCI))
	c.a.MOVQLoad(amd64.RDI, amd64.BaseDisp(x64Ctx, jitCtxBase))
	c.a.MOVQLoad(amd64.R10, amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth))
	c.a.MOVQ(amd64.R11, amd64.R10)
	c.a.SHLQImm(amd64.R11, 3)
	c.a.ADDQ(amd64.RSP, amd64.R11)
	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxFastRecPtr))

	lLoop := c.a.NewLabel()
	c.a.Bind(lLoop)
	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R8, 0)) // packed
	c.a.MOVQ(amd64.R11, amd64.RCX)
	c.a.SHLQImm(amd64.R11, 16)
	c.a.SHRQImm(amd64.R11, 32) // retPC (32-bit zero-extended)
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, jitCFPC), amd64.R11)

	c.a.ADDQImm(amd64.RSI, jitCFSize)
	lClean := c.a.NewLabel()
	c.a.CMPBMemImm(amd64.BaseDisp(amd64.RSI, jitCFDirty), 0)
	c.a.JCC(amd64.E, lClean)
	for off := int32(0); off < jitCFSize; off += 8 {
		c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, off), 0)
	}
	c.a.Bind(lClean)

	c.a.MOVLLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxCurClRef))
	c.a.MOVLStore(amd64.BaseDisp(amd64.RSI, jitCFClRef), amd64.R11)
	c.a.MOVQ(amd64.R11, amd64.RCX)
	c.a.ANDQImm(amd64.R11, 0xFFFF)
	c.a.SHRQImm(amd64.R11, 4)
	c.a.SUBQImm(amd64.R11, 1) // a
	c.a.ADDQ(amd64.R11, amd64.RDI) // funcIdx = base + a
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, jitCFFuncIdx), amd64.R11)
	c.a.LEAQ(amd64.RDI, amd64.BaseDisp(amd64.R11, 1)) // newBase = funcIdx + 1
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, jitCFBase), amd64.RDI)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, jitCFPC), 0)
	c.a.MOVQ(amd64.R11, amd64.RCX)
	c.a.SHRQImm(amd64.R11, 48) // nresults
	c.a.MOVQStore(amd64.BaseDisp(amd64.RSI, jitCFNResults), amd64.R11)
	c.a.MOVQStoreImm32(amd64.BaseDisp(amd64.RSI, jitCFOldPC), -1)

	c.a.ADDQImm(amd64.R9, 1)
	c.a.ADDQImm(amd64.R8, 16)
	c.a.SUBQImm(amd64.R10, 1)
	c.a.JCC(amd64.NE, lLoop)

	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCurCF), amd64.RSI)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxCI), amd64.R9)
	c.a.MOVQStore(amd64.BaseDisp(x64Ctx, jitCtxBase), amd64.RDI)
	c.a.MOVQStoreImm32(amd64.BaseDisp(x64Ctx, jitCtxFastRecDepth), 0)

	c.a.MOVQLoad(amd64.R8, amd64.BaseDisp(x64Ctx, jitCtxTh))
	c.a.ADDQImm(amd64.R9, 1) // newNFrame
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThNFrame), amd64.R9)
	lHFOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.R9, amd64.BaseDisp(amd64.R8, jitThHighFrames))
	c.a.JCC(amd64.LE, lHFOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThHighFrames), amd64.R9)
	c.a.Bind(lHFOK)

	c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(x64Ctx, jitCtxCurBP))
	c.a.MOVZXBL(amd64.R11, amd64.BaseDisp(amd64.RCX, jitBPMaxStack))
	c.a.ADDQ(amd64.R11, amd64.RDI) // newTop = base + maxStack
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThTop), amd64.R11)
	lHSOK := c.a.NewLabel()
	c.a.CMPQMem(amd64.R11, amd64.BaseDisp(amd64.R8, jitThHighStack))
	c.a.JCC(amd64.LE, lHSOK)
	c.a.MOVQStore(amd64.BaseDisp(amd64.R8, jitThHighStack), amd64.R11)
	c.a.Bind(lHSOK)
	c.a.MOVQLoad(amd64.R11, amd64.BaseDisp(x64Ctx, jitCtxOptVecTmp))
	c.a.JMPReg(amd64.R11)
}

func (c *x64Baseline) emitAddImm64(dst, tmp amd64.Reg, v int64) {
	if v == 0 {
		return
	}
	if v >= -1<<31 && v < 1<<31 {
		c.a.ADDQImm(dst, int32(v))
		return
	}
	c.a.MOVImm64(tmp, uint64(v))
	c.a.ADDQ(dst, tmp)
}

func (c *x64Baseline) emitTreeBinRecEntry(plan *treeBinRecPlan) {
	lFallback := c.a.NewLabel()
	c.guardSelfClosure(plan.selfUpIdx, lFallback, false)

	c.loadReg(0, amd64.RAX, amd64.RDX)
	lLoop := c.a.NewLabel()
	lDone := c.a.NewLabel()
	lLeaf := c.a.NewLabel()
	lCheckMetaLeaf := c.a.NewLabel()

	if plan.baseOnNil {
		lBaseRet := c.a.NewLabel()
		c.a.CMPQImm(amd64.RDX, int32(tagNil))
		c.a.JCC(amd64.E, lBaseRet)
		if !plan.nilOnly {
			c.a.CMPQImm(amd64.RDX, int32(tagFalse))
			c.a.JCC(amd64.E, lBaseRet)
		}
		c.deferred = append(c.deferred, func() {
			c.a.Bind(lBaseRet)
			c.a.MOVImm64(amd64.R8, uint64(plan.baseConst))
			c.a.JMP(lDone)
		})
	}
	c.a.CMPQImm(amd64.RDX, int32(tagTable))
	c.a.JCC(amd64.NE, lFallback)

	// R8 = accumulator (int64), R9 = workstack depth (uint32 ObjRefs in ctx.optSpill[0..63]).
	c.a.XORL(amd64.R8, amd64.R8)
	c.a.MOVImm32(amd64.R9, 1)
	c.a.MOVLStore(amd64.BaseDisp(x64Ctx, jitCtxOptSpill), amd64.RAX)

	k1Off := int32(plan.k1-1) * 16
	k2Off := int32(plan.k2-1) * 16

	c.a.Bind(lLoop)
	c.a.TESTQ(amd64.R9, amd64.R9)
	c.a.JCC(amd64.E, lDone)
	c.a.SUBQImm(amd64.R9, 1)
	c.a.MOVLLoad(amd64.RAX, amd64.Indexed(x64Ctx, amd64.R9, 4, jitCtxOptSpill))
	if plan.baseOnNil {
		c.a.TESTL(amd64.RAX, amd64.RAX)
		c.a.JCC(amd64.E, lLeaf)
	}
	c.emitResolveSmall(amd64.RAX, amd64.RSI, amd64.RCX) // RSI = *Table
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblArrKind))
	if !plan.baseOnNil {
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lCheckMetaLeaf)
		c.a.CMPLImm(amd64.RCX, int32(arrGeneric))
		c.a.JCC(amd64.NE, lFallback)
		c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
		c.a.CMPLImm(amd64.RDI, int32(plan.k1))
		c.a.JCC(amd64.B, lCheckMetaLeaf)
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
		c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)

		c.a.MOVQLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, k1Off+jitValTag))
		lChild1NonTbl := c.a.NewLabel()
		c.a.CMPQImm(amd64.RDX, int32(tagTable))
		c.a.JCC(amd64.NE, lChild1NonTbl)
		c.a.MOVLLoad(amd64.RAX, amd64.BaseDisp(amd64.R10, k1Off+jitValBits))

		c.a.CMPLImm(amd64.RDI, int32(plan.k2))
		c.a.JCC(amd64.B, lFallback)
		c.a.CMPQMemImm(amd64.BaseDisp(amd64.R10, k2Off+jitValTag), int32(tagTable))
		c.a.JCC(amd64.NE, lFallback)
		c.a.MOVLLoad(amd64.RDX, amd64.BaseDisp(amd64.R10, k2Off+jitValBits))

		c.deferred = append(c.deferred, func() {
			c.a.Bind(lChild1NonTbl)
			c.a.CMPQImm(amd64.RDX, int32(tagNil))
			c.a.JCC(amd64.E, lCheckMetaLeaf)
			c.a.CMPQImm(amd64.RDX, int32(tagFalse))
			c.a.JCC(amd64.E, lLeaf)
			c.a.JMP(lFallback)
		})
	} else {
		lEmptyNode := c.a.NewLabel()
		c.a.TESTL(amd64.RCX, amd64.RCX)
		c.a.JCC(amd64.E, lEmptyNode)
		c.a.CMPLImm(amd64.RCX, int32(arrGeneric))
		c.a.JCC(amd64.NE, lFallback)
		c.a.MOVLLoad(amd64.RDI, amd64.BaseDisp(amd64.RSI, jitTblArrLen))
		c.a.MOVLLoad(amd64.R10, amd64.BaseDisp(amd64.RSI, jitTblArrRef))
		c.emitResolveFast(amd64.R10, amd64.R10, amd64.RCX)

		extractChild := func(k uint8, off int32, dst amd64.Reg) {
			lOOB := c.a.NewLabel()
			lNonTbl := c.a.NewLabel()
			lOK := c.a.NewLabel()
			c.a.CMPLImm(amd64.RDI, int32(k))
			c.a.JCC(amd64.B, lOOB)
			c.a.MOVQLoad(amd64.RCX, amd64.BaseDisp(amd64.R10, off+jitValTag))
			c.a.CMPQImm(amd64.RCX, int32(tagTable))
			c.a.JCC(amd64.NE, lNonTbl)
			c.a.MOVLLoad(dst, amd64.BaseDisp(amd64.R10, off+jitValBits))
			c.a.Bind(lOK)
			c.deferred = append(c.deferred, func() {
				c.a.Bind(lNonTbl)
				if !plan.nilOnly {
					lFalse := c.a.NewLabel()
					c.a.CMPQImm(amd64.RCX, int32(tagFalse))
					c.a.JCC(amd64.E, lFalse)
					c.a.CMPQImm(amd64.RCX, int32(tagNil))
					c.a.JCC(amd64.NE, lFallback)
					c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
					c.a.JCC(amd64.NE, lFallback)
					c.a.Bind(lFalse)
					c.a.XORL(dst, dst)
					c.a.JMP(lOK)
				} else {
					c.a.CMPQImm(amd64.RCX, int32(tagNil))
					c.a.JCC(amd64.NE, lFallback)
				}
				c.a.Bind(lOOB)
				c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
				c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
				c.a.JCC(amd64.NE, lFallback)
				c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
				c.a.JCC(amd64.NE, lFallback)
				c.a.XORL(dst, dst)
				c.a.JMP(lOK)
			})
		}
		extractChild(plan.k1, k1Off, amd64.RAX)
		extractChild(plan.k2, k2Off, amd64.RDX)

		c.deferred = append(c.deferred, func() {
			c.a.Bind(lEmptyNode)
			c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
			c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
			c.a.JCC(amd64.NE, lFallback)
			c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
			c.a.JCC(amd64.NE, lFallback)
			c.a.SUBQImm(x64Poll, 1)
			c.a.JCC(amd64.LE, lFallback)
			c.emitAddImm64(amd64.R8, amd64.RCX, plan.internalConst+2*plan.baseConst)
			c.a.JMP(lLoop)
		})
	}

	c.a.CMPQImm(amd64.R9, 62)
	c.a.JCC(amd64.A, lFallback)
	c.a.SUBQImm(x64Poll, 1)
	c.a.JCC(amd64.LE, lFallback)
	c.emitAddImm64(amd64.R8, amd64.RCX, plan.internalConst)
	c.a.MOVLStore(amd64.Indexed(x64Ctx, amd64.R9, 4, jitCtxOptSpill), amd64.RDX)
	c.a.MOVLStore(amd64.Indexed(x64Ctx, amd64.R9, 4, jitCtxOptSpill+4), amd64.RAX)
	c.a.ADDQImm(amd64.R9, 2)
	c.a.JMP(lLoop)

	c.a.Bind(lCheckMetaLeaf)
	c.a.MOVZXBL(amd64.RCX, amd64.BaseDisp(amd64.RSI, jitTblFlags))
	c.a.TESTQImm(amd64.RCX, 1<<jitTblFlagHashBit)
	c.a.JCC(amd64.NE, lFallback)
	c.a.CMPLMemImm(amd64.BaseDisp(amd64.RSI, jitTblMetaRef), 0)
	c.a.JCC(amd64.NE, lFallback)
	c.a.Bind(lLeaf)
	c.emitAddImm64(amd64.R8, amd64.RCX, plan.baseConst)
	c.a.JMP(lLoop)

	c.a.Bind(lDone)
	c.storeRegTagImm(0, amd64.R8, int32(tagInt))
	c.emitReturn1(0)

	c.a.Bind(lFallback)
}
