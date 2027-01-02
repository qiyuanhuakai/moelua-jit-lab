//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/call"
	"github.com/yuchanns/moelua/internal/jit/execmem"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// protoHasLoop reports whether p contains any numeric/generic loop or backward branch.
// Protos with loops compile on first entry so top-level compute scripts immediately
// execute natively; loop-free functions wait until jitCompileThreshold calls.
func protoHasLoop(p *bytecode.Proto) bool {
	for _, w := range p.Code {
		switch w.Op() {
		case bytecode.OP_FORLOOP, bytecode.OP_TFORLOOP:
			return true
		case bytecode.OP_JMP:
			if w.SJ() < 0 {
				return true
			}
		}
	}
	return false
}

// getOrCompileJIT returns the compiled jitFunc for bp if already compiled or once
// its entry call threshold is reached. Only fresh function entries (pc == 0) increment
// the entry call counter so returning from a callee into a one-shot module initializer
// never falsely triggers compilation; looping protos OSR-compile via compileJITNow once
// their interpreted backward edges reach jitLoopOSRThreshold.
func (j *jitState) getOrCompileJIT(s *State, cl *Closure, bp *boundProto, regs *[256]Value, pc int) *jitFunc {
	idx := bp.protoIdx
	if !j.ensureIdx(s, idx) {
		return nil
	}
	if f := j.funcs[idx]; f != nil {
		if f.proto == bp.proto {
			return f
		}
		j.invalidateProto(s, idx)
	}
	if j.entries[idx] == jitEntrySkip {
		return nil
	}
	if pc != 0 {
		return nil
	}
	h := j.hotness[idx]
	calls := h & 0x0F
	if calls < 15 {
		calls++
		h = (h &^ 0x0F) | calls
		j.hotness[idx] = h
	}
	if calls < jitCompileThreshold {
		// In diagnostic trace/dry-run mode, compile looping protos on first entry
		// so telemetry captures small unit-test loops.
		if (j.effectiveAlgFlags()&(ir.AlgDryRun|ir.AlgTrace) == 0) || !protoHasLoop(bp.proto) {
			return nil
		}
	}
	jf := j.compileJITNow(s, cl, bp, regs)
	if jf == nil && j.entries[idx] == jitEntryCold {
		j.hotness[idx] = h &^ 0x0F
	}
	return jf
}

// hasEmptyTableReg reports whether any live register in regs holds a freshly-allocated
// completely empty table ({} with no array, slots, or hash entries yet). Deferring
// mid-loop OSR briefly when an output table has not yet received its first write lets
// the outer loop initialize its arrKind before Direct Tier-2 compilation.
func (s *State) hasEmptyTableReg(bp *boundProto, regs *[256]Value) bool {
	if s == nil || bp == nil || regs == nil {
		return false
	}
	n := min(int(bp.maxStack), len(regs))
	for r := range n {
		if regs[r].IsTable() {
			if t := s.asTable(regs[r]); t != nil && t.arrKind == arrEmpty && t.slotsLen == 0 && !t.hasHash() && t.metaRef == arena.NullRef {
				return true
			}
		}
	}
	return false
}

// compileJITNow compiles bp immediately (called on entry hotness or mid-loop OSR).
// When live interpreter feedback is already warmed and yields Tier-2 optimizations,
// it compiles directly to Tier-2 on the first compile, avoiding Tier-1 -> Tier-2 double
// compilation and redundant IR optimization.
func (j *jitState) compileJITNow(s *State, cl *Closure, bp *boundProto, regs *[256]Value) *jitFunc {
	idx := bp.protoIdx
	if !j.ensureIdx(s, idx) {
		return nil
	}
	if f := j.funcs[idx]; f != nil {
		if f.proto == bp.proto {
			return f
		}
		j.invalidateProto(s, idx)
	}
	if j.entries[idx] == jitEntrySkip {
		return nil
	}
	if s != nil && s.memLimit > 0 && !s.mem.CanFit(jitFuncStructBytes) {
		return nil
	}

	algFlags := j.effectiveAlgFlags()
	algSink := j.algSink()
	var noEffectSig uint64
	hasNoEffectSig := false
	hasLoopFlag := uint8(0)
	if s != nil && bp.proto != nil && len(bp.proto.Code) > 0 && cl != nil && regs != nil &&
		algSink == nil && algFlags&(ir.AlgDryRun|ir.AlgTrace) == 0 && protoNeedsFeedback(bp.proto) &&
		!hasUnwarmedEligibleLoopIC(bp) {
		if protoHasLoop(bp.proto) {
			hasLoopFlag = 2
		} else {
			hasLoopFlag = 1
		}
		pcTableBytes := int64(len(bp.proto.Code)) * int64(unsafe.Sizeof(uintptr(0)))
		minDirect := jitFuncStructBytes + jitCodeStructBytes + pcTableBytes + int64(execmem.RoundUpPage(1))
		if s.memLimit == 0 || s.mem.CanFit(minDirect) {
			fb := collectJITFeedback(s, cl, bp, regs, !j.disableSIMD)
			hasEffect, hasOptLoops, _ := tier2HasEffectWithLoop(bp, fb, algFlags, hasLoopFlag != 1)
			if hasEffect {
				if f2 := s.compileAndInstallTier2(bp, fb, hasOptLoops, nil); f2 != nil {
					f2.hasLoopFlag = hasLoopFlag
					j.hotness[idx] = 0
					return f2
				}
			} else {
				noEffectSig = feedbackQuickSig(s, cl, bp, regs, algFlags)
				hasNoEffectSig = true
			}
		}
	}

	f, err := getOrCompileSharedTier1(bp, !j.disableSIMD, algFlags, algSink)
	if err != nil || f == nil || len(f.pcEntries) == 0 {
		j.entries[idx] = jitEntrySkip
		return nil
	}
	f.tier = 1
	f.hasLoopFlag = hasLoopFlag
	if hasNoEffectSig {
		f.lastNoEffectSig = noEffectSig
		f.hasNoEffectSig = true
	}
	owned := f.ownedBytes()
	if s != nil && s.memLimit > 0 && !s.mem.CanFit(owned) {
		f.free()
		return nil
	}
	if f.code != nil && f.code.usesExtraHelpers {
		if _, ok := getJITExtraHelpers(); !ok {
			f.free()
			j.entries[idx] = jitEntrySkip
			return nil
		}
		j.hasExtraHelpers = true
	}
	if f.code != nil && f.code.usesClosureHelper {
		if _, ok := getJITClosureHelpers(); !ok {
			f.free()
			j.entries[idx] = jitEntrySkip
			return nil
		}
		j.hasClosureHelpers = true
	}
	j.funcs[idx] = f
	j.entries[idx] = f.pcEntries[0]
	j.pcTables[idx] = uintptr(unsafe.Pointer(&f.pcEntries[0]))
	j.hotness[idx] = 0
	j.adjustMeta(s, owned)
	return f
}

// maybeUpgradeTier2 recompiles a Tier-1 proto once with live Shape ICs, table array kinds,
// and inlinable leaf callee feedback. Safely frees the replaced code region because all
// native return targets resolve dynamically through pcTables and no native frame is active.
func (s *State) maybeUpgradeTier2(cl *Closure, bp *boundProto, regs *[256]Value) *jitFunc {
	j := s.jit
	idx := bp.protoIdx
	old := j.funcs[idx]
	if old == nil {
		return nil
	}
	isRecompile := old.tier >= 2
	if !isRecompile {
		if !old.hasFeedbackQ {
			return old
		}
		// Defer initial Tier-2 upgrade briefly when an OP_SELF IC inside a loop is still empty
		// (e.g. poll fired during a setup loop before the method-call loop ran once).
		// Do not block a loop-free proto that already hit jitNativeHintThreshold for a hot
		// runtime-resolved static builtin (e.g. an untaken branch holding an empty OP_SELF IC).
		if old.hasLoopFlag == 0 && bp.proto != nil {
			if protoHasLoop(bp.proto) {
				old.hasLoopFlag = 2
			} else {
				old.hasLoopFlag = 1
			}
		}
		hasHotLoopFreeNative := old.hasLoopFlag == 1 &&
			bp.nativeCallHits >= jitNativeHintThreshold && bp.observedNatives != 0
		if old.tier2Recompiles < 16 && bp.proto != nil && !hasHotLoopFreeNative {
			for pc, slot := range bp.icSlots {
				if slot >= 0 && int(slot) < len(bp.ic) && pc < len(bp.proto.Code) &&
					bp.proto.Code[pc].Op() == bytecode.OP_SELF && bp.ic[slot].kind == icEmpty {
					old.tier2Recompiles++
					return old
				}
			}
		}
	} else if old.tier != 2 || old.tier2Recompiles >= 2 ||
		((old.depArrCount == 0 || !old.arrKindDrifted(s, cl, bp, regs)) &&
			((bp.observedNatives&^old.observedNatives) == 0 || bp.nativeCallHits < jitNativeHintThreshold) &&
			(old.hasMetaIndexPoly || !s.bpHasMetaIndexLeaf(bp)) &&
			(old.hasMetaNewIndexPoly || !s.bpHasMetaNewIndexLeaf(bp))) {
		return old
	}
	pcTableBytes := int64(len(bp.proto.Code)) * int64(unsafe.Sizeof(uintptr(0)))
	baseOwn := jitFuncStructBytes + jitCodeStructBytes + pcTableBytes
	oldOwn := old.ownedBytes()
	if s.memLimit > 0 {
		// Pre-check minimum Tier-2 cost (exclusive 1-page executable region + jitCode + pcEntries)
		// before collecting feedback or compiling native machine code.
		minDelta := baseOwn + int64(execmem.RoundUpPage(1)) - oldOwn
		if minDelta > 0 && !s.mem.CanFit(minDelta) {
			if isRecompile {
				old.tier2Recompiles = 2
			} else {
				old.hasFeedbackQ = false
			}
			return old
		}
	}
	algFlags := j.effectiveAlgFlags()
	var sig uint64
	if !isRecompile {
		sig = feedbackQuickSig(s, cl, bp, regs, algFlags)
		if old.hasNoEffectSig && sig == old.lastNoEffectSig {
			if old.tier2Recompiles < 16 {
				old.tier2Recompiles++
			} else {
				old.hasFeedbackQ = false
			}
			return old
		}
	}
	fb := collectJITFeedback(s, cl, bp, regs, !j.disableSIMD)
	hasEffect, hasOptLoops, hasR6 := tier2HasEffectWithLoop(bp, fb, algFlags, old.hasLoopFlag != 1)
	if !hasEffect {
		if isRecompile {
			old.tier2Recompiles = 2
		} else {
			old.lastNoEffectSig = sig
			old.hasNoEffectSig = true
			if (len(fb.EmptyArrSlots) > 0 || hasUnwarmedEligibleLoopIC(bp)) && old.tier2Recompiles < 16 {
				old.tier2Recompiles++
			} else {
				old.hasFeedbackQ = false
			}
		}
		return old
	}
	old.hasNoEffectSig = false
	// Defer initial Tier-2 finalization while another non-allocating loop in this proto still
	// has an unwarmed GETFIELD/SETFIELD/SELF IC, so an early-optimizable loop does not lock
	// subsequent loops out of Tier-2 shape feedback (bounded by tier2Recompiles < 16).
	// Bypass deferral only for proven R6 periodic dead-store loops (which otherwise burn
	// entire polls allocating dead records before a small trailing summary loop warms its IC).
	if !isRecompile && !hasR6 && hasUnwarmedEligibleLoopIC(bp) && old.tier2Recompiles < 16 {
		old.tier2Recompiles++
		return old
	}
	if f2 := s.compileAndInstallTier2(bp, fb, hasOptLoops, old); f2 != nil {
		return f2
	}
	if isRecompile {
		old.tier2Recompiles = 2
	} else {
		old.hasFeedbackQ = false // avoid retrying while preserving Tier-1 ownership accounting
	}
	return old
}

// compileAndInstallTier2 compiles bp with Tier-2 feedback fb, accounts its exclusive
// memory and GC dependencies, and installs it into s.jit (replacing old if non-nil).
func (s *State) compileAndInstallTier2(bp *boundProto, fb *ir.Feedback, hasOptLoops bool, old *jitFunc) *jitFunc {
	j := s.jit
	idx := bp.protoIdx
	isRecompile := old != nil && old.tier >= 2
	pcTableBytes := int64(len(bp.proto.Code)) * int64(unsafe.Sizeof(uintptr(0)))
	baseOwn := jitFuncStructBytes + jitCodeStructBytes + pcTableBytes
	oldOwn := old.ownedBytes()

	var depArrs [4]arrKindDep
	var depArrCount uint8
	if hasOptLoops && (len(fb.ArrKinds) > 0 || len(fb.UpvalArrs) > 0 || len(fb.EmptyArrSlots) > 0) {
		arrList := make([]arrKindDep, 0, len(fb.ArrKinds)+len(fb.UpvalArrs)+len(fb.EmptyArrSlots))
		for slot, ak := range fb.ArrKinds {
			arrList = append(arrList, arrKindDep{idx: slot, kind: arrKind(ak)})
		}
		for uv, ak := range fb.UpvalArrs {
			if uv >= 0 && uv < 256 {
				arrList = append(arrList, arrKindDep{idx: uint8(uv), isUpval: true, kind: arrKind(ak)})
			}
		}
		slices.SortFunc(arrList, func(a, b arrKindDep) int {
			if a.isUpval != b.isUpval {
				if !a.isUpval {
					return -1
				}
				return 1
			}
			if a.idx < b.idx {
				return -1
			}
			if a.idx > b.idx {
				return 1
			}
			return 0
		})
		if len(fb.EmptyArrSlots) > 0 {
			emptySlots := make([]uint8, 0, len(fb.EmptyArrSlots))
			for slot := range fb.EmptyArrSlots {
				if _, exists := fb.ArrKinds[slot]; !exists {
					emptySlots = append(emptySlots, slot)
				}
			}
			slices.Sort(emptySlots)
			for _, slot := range emptySlots {
				arrList = append(arrList, arrKindDep{idx: slot, kind: arrEmpty})
			}
		}
		for i := range min(len(arrList), len(depArrs)) {
			depArrs[i] = arrList[i]
			depArrCount++
		}
	}
	var depShapes []arena.ObjRef
	if len(fb.FieldICs) > 0 || len(fb.SelfCalls) > 0 || len(fb.BaseCallSelf) > 0 || len(fb.HOFCalls) > 0 {
		var cands []ir.LoopCandidate
		if len(fb.FieldICs) > 0 && bp.proto != nil {
			cands = ir.DiscoverLoops(bp.proto)
		}
		inAnyLoop := func(pc int) bool {
			for i := range cands {
				if pc >= cands[i].BodyPC && pc < cands[i].EndPC {
					return true
				}
			}
			return false
		}
		deps := make([]arena.ObjRef, 0, len(fb.FieldICs)+len(fb.SelfCalls)*2+len(fb.BaseCallSelf)*2)
		for pc, ff := range fb.FieldICs {
			if ff.IsProtoVal || !inAnyLoop(pc) {
				continue
			}
			shRef := arena.ObjRef(ff.ShapeRef)
			if shRef != arena.NullRef && !slices.Contains(deps, shRef) {
				deps = append(deps, shRef)
			}
			if ownRef := arena.ObjRef(ff.MetaOwnShapeRef); ownRef != arena.NullRef && !slices.Contains(deps, ownRef) {
				deps = append(deps, ownRef)
			}
		}
		for _, sc := range fb.SelfCalls {
			if sc == nil || ir.UsesDynamicSelfShape(sc) {
				continue
			}
			if shRef := arena.ObjRef(sc.ShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
				deps = append(deps, shRef)
			}
			for _, ff := range sc.CalleeFieldICs {
				if shRef := arena.ObjRef(ff.ShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
					deps = append(deps, shRef)
				}
			}
		}
		var addBaseCallShapes func(sc *ir.SelfCall)
		addBaseCallShapes = func(sc *ir.SelfCall) {
			if sc == nil {
				return
			}
			if shRef := arena.ObjRef(sc.ShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
				deps = append(deps, shRef)
			}
			for i := range int(sc.AltShapeCount) {
				if shRef := arena.ObjRef(sc.AltShapes[i]); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
					deps = append(deps, shRef)
				}
			}
			for _, ff := range sc.CalleeFieldICs {
				if shRef := arena.ObjRef(ff.ShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
					deps = append(deps, shRef)
				}
				if shRef := arena.ObjRef(ff.NilShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
					deps = append(deps, shRef)
				}
			}
			for _, sub := range sc.SubCalls {
				addBaseCallShapes(sub)
			}
		}
		for _, sc := range fb.BaseCallSelf {
			addBaseCallShapes(sc)
		}
		for _, hof := range fb.HOFCalls {
			if hof == nil {
				continue
			}
			for i := range int(hof.OuterCount) {
				if shRef := arena.ObjRef(hof.OuterShapes[i].ShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
					deps = append(deps, shRef)
				}
			}
			for i := range int(hof.SliceCount) {
				if shRef := arena.ObjRef(hof.SliceShapes[i].ShapeRef); shRef != arena.NullRef && !slices.Contains(deps, shRef) {
					deps = append(deps, shRef)
				}
			}
		}
		depShapes = slices.Clip(deps)
	}
	var depCallees []uint32
	if len(fb.InlineCalls) > 0 || len(fb.SelfCalls) > 0 || len(fb.BaseCallSelf) > 0 || len(fb.HOFCalls) > 0 {
		deps := make([]uint32, 0, len(fb.InlineCalls)+len(fb.SelfCalls)+len(fb.BaseCallSelf))
		for _, it := range fb.InlineCalls {
			if it != nil && it.ProtoIdx != 0 && !slices.Contains(deps, it.ProtoIdx) {
				deps = append(deps, it.ProtoIdx)
			}
		}
		for _, sc := range fb.SelfCalls {
			if sc != nil && sc.MethodProtoIdx != 0 && !slices.Contains(deps, sc.MethodProtoIdx) {
				deps = append(deps, sc.MethodProtoIdx)
			}
			if sc != nil && sc.Alt != nil && sc.Alt.MethodProtoIdx != 0 && !slices.Contains(deps, sc.Alt.MethodProtoIdx) {
				deps = append(deps, sc.Alt.MethodProtoIdx)
			}
		}
		var addBaseCallCallees func(sc *ir.SelfCall)
		addBaseCallCallees = func(sc *ir.SelfCall) {
			if sc == nil {
				return
			}
			if sc.MethodProtoIdx != 0 && !slices.Contains(deps, sc.MethodProtoIdx) {
				deps = append(deps, sc.MethodProtoIdx)
			}
			for _, sub := range sc.SubCalls {
				addBaseCallCallees(sub)
			}
		}
		for _, sc := range fb.BaseCallSelf {
			addBaseCallCallees(sc)
		}
		for _, hof := range fb.HOFCalls {
			if hof == nil {
				continue
			}
			if hof.OuterMethodProtoIdx != 0 && !slices.Contains(deps, hof.OuterMethodProtoIdx) {
				deps = append(deps, hof.OuterMethodProtoIdx)
			}
			if hof.InnerMethodProtoIdx != 0 && !slices.Contains(deps, hof.InnerMethodProtoIdx) {
				deps = append(deps, hof.InnerMethodProtoIdx)
			}
		}
		depCallees = slices.Clip(deps)
	}
	depBytes := int64(cap(depShapes))*int64(unsafe.Sizeof(arena.ObjRef(0))) +
		int64(cap(depCallees))*int64(unsafe.Sizeof(uint32(0)))
	var canPublish func(regionBytes int64) bool
	if s.memLimit > 0 {
		minDelta := baseOwn + int64(execmem.RoundUpPage(1)) + depBytes - oldOwn
		if minDelta > 0 && !s.mem.CanFit(minDelta) {
			return nil
		}
		canPublish = func(regionBytes int64) bool {
			delta := baseOwn + regionBytes + depBytes - oldOwn
			return delta <= 0 || s.mem.CanFit(delta)
		}
	}
	f2, err := compileBaselineNativeWithBudget(bp, fb, canPublish)
	if err != nil || f2 == nil || len(f2.pcEntries) == 0 {
		return nil
	}
	f2.tier = 2
	f2.depShapes = depShapes
	f2.depCallees = depCallees
	for _, ff := range fb.FieldICs {
		if ff.IsMetaIndex || ff.MetaPoly {
			f2.hasMetaIndexPoly = true
		}
		if ff.IsMetaNewIndex {
			f2.hasMetaNewIndexPoly = true
		}
	}
	f2.depArrKinds = depArrs
	f2.depArrCount = depArrCount
	f2.observedNatives = fb.ObservedNatives
	if !f2.hasDeps() {
		bp.nativeCallHits = 0
	}
	if isRecompile {
		f2.tier2Recompiles = old.tier2Recompiles + 1
	}
	netDelta := f2.ownedBytes() - oldOwn
	if s.memLimit > 0 && netDelta > 0 && !s.mem.CanFit(netDelta) {
		f2.free()
		return nil
	}
	if f2.code != nil && f2.code.usesExtraHelpers {
		if _, ok := getJITExtraHelpers(); !ok {
			f2.free()
			return nil
		}
		j.hasExtraHelpers = true
	}
	if f2.code != nil && f2.code.usesClosureHelper {
		if _, ok := getJITClosureHelpers(); !ok {
			f2.free()
			return nil
		}
		j.hasClosureHelpers = true
	}
	if old != nil && old.hasDeps() && j.tier2DepCount > 0 {
		j.tier2DepCount--
	}
	if f2.hasDeps() {
		j.tier2DepCount++
	}
	j.funcs[idx] = f2
	j.entries[idx] = f2.pcEntries[0]
	j.pcTables[idx] = uintptr(unsafe.Pointer(&f2.pcEntries[0]))
	j.adjustMeta(s, netDelta)
	if old != nil {
		old.free()
	}
	return f2
}

func (j *jitState) syncExtraHelpers(ctx *jitExecCtx) {
	if j == nil {
		return
	}
	if j.hasExtraHelpers && ctx.helperTblSetOOB == 0 {
		if eh, ok := getJITExtraHelpers(); ok {
			ctx.helperTblSetOOB = eh.tblSetOOB
			ctx.helperMetaIdx = eh.metaIdx
			ctx.helperMetaNew = eh.metaNew
			ctx.helperNewTblSmall = eh.newTblSmall
			ctx.helperNewTblFour = eh.newTblFour
			ctx.helperNewTblBuf = eh.newTblBuf
			ctx.helperCallSetMeta = eh.callSetMeta
			ctx.helperGetFieldDict = eh.getFieldDict
		}
	}
	if j.hasClosureHelpers && ctx.helperAllocClosure == 0 {
		if ch, ok := getJITClosureHelpers(); ok {
			ctx.helperFindUpval = ch.findUpval
			ctx.helperAllocClosure = ch.allocClosure
		}
	}
}

// runJIT executes Lua frames using the native baseline JIT for hot/looping functions,
// falling back to single-instruction stepAsmCold for cold opcodes, IC misses, metamethods,
// allocations, GC barriers, hooks, and cold functions.
func (s *State) runJIT(th *Thread, entryDepth int) error {
	trampEntry, trampEpilogue, ok := getJITTrampoline()
	if !ok {
		if s.intrFlag != nil {
			return s.runHooked(th, entryDepth)
		}
		return s.runFallbackNoJIT(th, entryDepth)
	}
	thp := getJITHelpers()

	var ev frameEnv
	ev.entryDepth = entryDepth
	var ctx jitExecCtx
	ctx.entryDepth = int64(entryDepth)
	ctx.th = uintptr(unsafe.Pointer(th))
	ctx.thSelf = uint32(th.self)
	ctx.epilogue = trampEpilogue
	ctx.helperRetRestore = thp.retRestore
	ctx.helperMatFastRec = thp.matFastRec
	ctx.fastRecPtr = uintptr(unsafe.Pointer(&s.jit.fastRecBuf[0]))
	s.jit.syncExtraHelpers(&ctx)
	ctx.sqrtIdx = uint32(s.natives.sqrtIdx)
	ctx.absIdx = uint32(s.natives.absIdx)
	ctx.floorIdx = uint32(s.natives.floorIdx)
	ctx.maxIdx = uint32(s.natives.maxIdx)
	ctx.assertIdx = uint32(s.natives.assertIdx)
	ctx.setMetaIdx = uint32(s.natives.setMetaIdx)
	ctx.pcallIdx = uint32(s.natives.pcallIdx)
	ctx.errorIdx = uint32(s.natives.errorIdx)
	if noErr := s.intern.fixedErrorString("<no error object>"); noErr != nil {
		nv := StringValue(noErr)
		ctx.noErrStrBits = nv.bits
		ctx.noErrStrTag = nv.tag
	}
	ctx.strByteIdx = uint32(s.natives.strByteIdx)
	ctx.strSubIdx = uint32(s.natives.strSubIdx)
	ctx.strCharIdx = uint32(s.natives.strCharIdx)
	ctx.selectIdx = s.nativeSelectIdx()
	s.populateJITToStringGuard(&ctx)
	ctx.stateNCCalls = uintptr(unsafe.Pointer(&s.nCcalls))
	ctx.nextDictGenPtr = uintptr(unsafe.Pointer(&s.nextDictGen))
	ctx.twupsPtr = uintptr(unsafe.Pointer(&s.twups))
	if s.jit.effectiveAlgFlags()&ir.AlgTrace != 0 {
		ctx.algStatsPtr = uintptr(unsafe.Pointer(&s.jit.algRuntime[0]))
	}

	var regs *[256]Value
	var pc int
	var jf *jitFunc

reloadFrame:
	if th.nframe <= entryDepth {
		return nil
	}
	ev.frames = th.framesSlice(s.arena)
	cf := &ev.frames[th.nframe-1]
	if cf.kind != frameLua || cf.finish != finishNone {
		done, err := s.prepareLuaFrame(th, entryDepth)
		if err != nil {
			return err
		}
		if done {
			return nil
		}
		if s.needsHookedRun(th) {
			return s.runHooked(th, entryDepth)
		}
		ev.frames = th.framesSlice(s.arena)
		cf = &ev.frames[th.nframe-1]
	}
	ev.ci = th.nframe - 1
	ev.cl = s.frameClosure(cf)
	if bp := s.boundProtoOf(ev.cl); bp != ev.bp {
		ev.bp = bp
		ev.consts = bp.consts
		ev.insns = bp.insns
	}
	ev.base = cf.base
	pc = cf.pc
	ev.stack = th.stackSlice(s.arena)
	regs = windowIn(ev.stack, ev.base)
	if s.closeSelfPending || s.intrFlag != nil {
		reload, err := s.checkAsyncInterrupt(th, &ev, pc, entryDepth)
		if err != nil {
			return err
		}
		if reload {
			goto reloadFrame
		}
	}
	jf = s.jit.getOrCompileJIT(s, ev.cl, ev.bp, regs, pc)
	if jf != nil && jf.tier == 1 && jf.hasFeedbackQ {
		idx := ev.bp.protoIdx
		s.jit.hotness[idx]++
		if s.jit.hotness[idx] >= 3 {
			s.jit.hotness[idx] = 0
			jf = s.maybeUpgradeTier2(ev.cl, ev.bp, regs)
		}
	}

	// A join may detach the current closure without changing its identity.
	var cachedUpvalRef arena.ObjRef
	var cachedUpvalPages uintptr
	for {
		if jf == nil {
			// Cold loop-free function (or compilation skipped): step until return or hot callee.
			ipc := pc
			w := ev.insns.at(ipc)
			nextPC, reload, done, err := s.stepJITUncompiled(th, &ev, ipc, w, regs, entryDepth)
			if err != nil {
				return err
			}
			if done {
				return nil
			}
			if s.needsHookedRun(th) {
				if !reload {
					th.framesSlice(s.arena)[ev.ci].pc = nextPC
				}
				return s.runHooked(th, entryDepth)
			}
			if reload {
				goto reloadFrame
			}
			if s.closeSelfPending || s.intrFlag != nil {
				ireload, ierr := s.checkAsyncInterrupt(th, &ev, nextPC, entryDepth)
				if ierr != nil {
					return ierr
				}
				if ireload {
					goto reloadFrame
				}
			}
			pc = nextPC
			ev.frames = th.framesSlice(s.arena)
			ev.stack = th.stackSlice(s.arena)
			regs = windowIn(ev.stack, ev.base)
			if nextPC <= ipc {
				idx := ev.bp.protoIdx
				if int(idx) < len(s.jit.hotness) && s.jit.entries[idx] == jitEntryCold {
					h := s.jit.hotness[idx]
					trips := (h >> 4) + 1
					if trips >= jitLoopOSRThreshold {
						if trips < 256 && s.hasEmptyTableReg(ev.bp, regs) {
							s.jit.hotness[idx] = (h & 0x0F) | (trips << 4)
						} else {
							jf = s.jit.compileJITNow(s, ev.cl, ev.bp, regs)
							if jf == nil && s.jit.entries[idx] == jitEntryCold {
								s.jit.hotness[idx] = h & 0x0F
							}
						}
					} else {
						s.jit.hotness[idx] = (h & 0x0F) | (trips << 4)
					}
				}
			}
			continue
		}

		// Refresh pointer-free JIT execution context from live rooted slices.
		pagesPtr := uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.PagePtrs())))
		ctx.regs = uintptr(unsafe.Pointer(regs))
		ctx.consts = uintptr(unsafe.Pointer(unsafe.SliceData(ev.consts)))
		ctx.pagePtrs = pagesPtr
		ctx.largeSpans = uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.LargeSpans())))
		ctx.stack = uintptr(unsafe.Pointer(unsafe.SliceData(ev.stack)))
		ctx.stackEnd = ctx.stack + uintptr(len(ev.stack))*16
		ctx.fastRecHighPtr = 0
		ctx.fastRecDepth = 0
		ctx.frames = uintptr(unsafe.Pointer(unsafe.SliceData(ev.frames)))
		ctx.collectorPtr = uintptr(unsafe.Pointer(s.collector))
		if !s.allocCanFail() && s.memLimit == 0 && s.intrFlag == nil && !s.closeSelfPending &&
			!s.needsHookedRun(th) && s.collector.CanFastJITAlloc() {
			ctx.arenaPtr = uintptr(unsafe.Pointer(s.arena))
			ctx.ledgerPtr = uintptr(unsafe.Pointer(&s.mem))
			ctx.pageMeta = s.arena.PageMetaPtr()
			ctx.rootShapeRef = uint32(s.shapes.rootRef)
			if s.jit.singleByteRefs != nil {
				ctx.byteStrsPtr = uintptr(unsafe.Pointer(&s.jit.singleByteRefs[0]))
			} else {
				ctx.byteStrsPtr = 0
			}
		} else {
			ctx.arenaPtr = 0
			ctx.byteStrsPtr = 0
		}
		ctx.protos = uintptr(unsafe.Pointer(unsafe.SliceData(s.protos)))
		ctx.ic = uintptr(unsafe.Pointer(unsafe.SliceData(ev.bp.ic)))
		if ev.cl.upvalsRef != cachedUpvalRef || pagesPtr != cachedUpvalPages {
			cachedUpvalRef = ev.cl.upvalsRef
			cachedUpvalPages = pagesPtr
			if ev.cl.upvalsRef != arena.NullRef {
				ctx.clUpvals = uintptr(s.arena.PtrSmall(ev.cl.upvalsRef))
			} else {
				ctx.clUpvals = 0
			}
		}
		ctx.curBP = uintptr(unsafe.Pointer(ev.bp))
		ctx.curCF = uintptr(unsafe.Pointer(&ev.frames[ev.ci]))
		ctx.curClRef = uint32(ev.cl.self)
		ctx.curPCTable = uintptr(unsafe.Pointer(unsafe.SliceData(jf.pcEntries)))
		s.jit.syncExtraHelpers(&ctx)
		ctx.jitEntries = uintptr(unsafe.Pointer(unsafe.SliceData(s.jit.entries)))
		ctx.jitPCTables = uintptr(unsafe.Pointer(unsafe.SliceData(s.jit.pcTables)))
		ctx.jitProtoCap = int64(len(s.jit.entries))
		ctx.protoEpoch = s.protoEpoch
		ctx.pc = int64(pc)
		if ctx.poll <= 0 {
			ctx.poll = jitPollInterval
		}
		ctx.ci = int64(ev.ci)
		ctx.base = int64(ev.base)
		ctx.entryPC = jf.pcEntries[pc]

	reenter:
		exitCode := call.Call(trampEntry, unsafe.Pointer(&ctx))
		if ctx.fastRecHighPtr != 0 {
			if ctx.fastRecHighPtr > ctx.stack {
				if hs := int((ctx.fastRecHighPtr - ctx.stack) >> 4); hs > th.highStack {
					th.highStack = hs
				}
			}
			ctx.fastRecHighPtr = 0
		}
		if exitCode == jitExitDone {
			runtime.KeepAlive(s)
			return nil
		}
		if exitCode == jitExitPoll {
			// Sync active frame if native Lua-to-Lua call/return changed it before polling.
			if ci := int(ctx.ci); ci != ev.ci || int(ctx.base) != ev.base || ctx.curBP != uintptr(unsafe.Pointer(ev.bp)) {
				ev.ci = ci
				ev.base = int(ctx.base)
				cf = &ev.frames[ev.ci]
				ev.cl = s.frameClosure(cf)
				if bp := s.boundProtoOf(ev.cl); bp != ev.bp {
					ev.bp = bp
					ev.consts = bp.consts
					ev.insns = bp.insns
					jf = s.jit.funcs[bp.protoIdx]
				}
				regs = windowIn(ev.stack, ev.base)
			} else if cf := &ev.frames[ev.ci]; cf.clRef != ev.cl.self {
				ev.cl = s.frameClosure(cf)
			}
			pc = int(ctx.pc)
			if s.closeSelfPending || s.intrFlag != nil {
				reload, err := s.checkAsyncInterrupt(th, &ev, pc, entryDepth)
				if err != nil {
					runtime.KeepAlive(s)
					return err
				}
				if reload {
					goto reloadFrame
				}
			}
			if jf == nil || pc < 0 || pc >= len(jf.pcEntries) {
				goto reloadFrame
			}
			if jf.tier == 1 && jf.hasFeedbackQ {
				jf = s.maybeUpgradeTier2(ev.cl, ev.bp, regs)
			} else if jf.tier == 2 && jf.tier2Recompiles < 2 &&
				((jf.depArrCount > 0 && jf.arrKindDrifted(s, ev.cl, ev.bp, regs)) ||
					(!jf.hasMetaIndexPoly && s.bpHasMetaIndexLeaf(ev.bp)) ||
					(!jf.hasMetaNewIndexPoly && s.bpHasMetaNewIndexLeaf(ev.bp))) {
				jf = s.maybeUpgradeTier2(ev.cl, ev.bp, regs)
			}
			// Fast resume for hot Tier-2 self-contained loops: skip scanning active frames when
			// not at a CALL/TAILCALL and still in entryDepth.
			notAtCall := pc >= 0 && pc < len(ev.bp.proto.Code)
			if notAtCall {
				op := ev.bp.proto.Code[pc].Op()
				notAtCall = op != bytecode.OP_CALL && op != bytecode.OP_TAILCALL
			}
			skipScan := jf.tier == 2 && ev.ci == entryDepth && notAtCall
			if !skipScan {
				// Also upgrade a hot Tier-1 callee right before OP_CALL (handles loops calling a
				// helper like NBody's advance() via native JIT-to-JIT tail-jump that never returns to Go).
				if pc >= 0 && pc < len(ev.bp.proto.Code) {
					if cw := ev.bp.proto.Code[pc]; cw.Op() == bytecode.OP_CALL || cw.Op() == bytecode.OP_TAILCALL {
						if fn := regs[cw.A()]; fn.IsClosure() {
							if ccl := s.asClosure(fn); ccl != nil {
								cbp := s.boundProtoOf(ccl)
								if cbp != nil && cbp != ev.bp && int(cbp.protoIdx) < len(s.jit.funcs) {
									if cjf := s.jit.funcs[cbp.protoIdx]; cjf != nil && cjf.tier == 1 && cjf.hasFeedbackQ {
										s.maybeUpgradeTier2(ccl, cbp, nil)
									}
								}
							}
						}
					}
				}
				// Also upgrade any active Tier-1 frame on the call stack (e.g. when poll fired in a callee).
				for fi := ev.ci - 1; fi >= entryDepth; fi-- {
					fcf := &ev.frames[fi]
					if fcf.kind != frameLua {
						continue
					}
					if fcl := s.frameClosure(fcf); fcl != nil {
						fbp := s.boundProtoOf(fcl)
						if fbp != nil && int(fbp.protoIdx) < len(s.jit.funcs) {
							if fjf := s.jit.funcs[fbp.protoIdx]; fjf != nil && fjf.tier == 1 && fjf.hasFeedbackQ {
								s.maybeUpgradeTier2(fcl, fbp, windowIn(ev.stack, fcf.base))
							}
						}
					}
				}
			}
			if (jf.tier >= 2 || !jf.hasFeedbackQ) && notAtCall &&
				s.memLimit == 0 && s.intrFlag == nil && !s.closeSelfPending && !s.needsHookedRun(th) {
				if jf.tier2Polls < 2 {
					jf.tier2Polls++
					ctx.poll = jitPollInterval
				} else {
					ctx.poll = jitTier2PollInterval
				}
			} else {
				ctx.poll = jitPollInterval
			}
			ctx.curCF = uintptr(unsafe.Pointer(&ev.frames[ev.ci]))
			ctx.curClRef = uint32(ev.cl.self)
			ctx.curPCTable = uintptr(unsafe.Pointer(unsafe.SliceData(jf.pcEntries)))
			ctx.fastRecDepth = 0
			s.jit.syncExtraHelpers(&ctx)
			ctx.entryPC = jf.pcEntries[pc]
			goto reenter
		}
		if exitCode == jitExitReload {
			goto reloadFrame
		}

		// jitExitCold: sync frameEnv if native OP_CALL/OP_TAILCALL/OP_RETURN changed active frame.
		if ci := int(ctx.ci); ci != ev.ci || int(ctx.base) != ev.base || ctx.curBP != uintptr(unsafe.Pointer(ev.bp)) {
			ev.ci = ci
			ev.base = int(ctx.base)
			cf = &ev.frames[ev.ci]
			ev.cl = s.frameClosure(cf)
			if bp := s.boundProtoOf(ev.cl); bp != ev.bp {
				ev.bp = bp
				ev.consts = bp.consts
				ev.insns = bp.insns
				jf = s.jit.funcs[bp.protoIdx]
			}
			regs = windowIn(ev.stack, ev.base)
		} else if cf := &ev.frames[ev.ci]; cf.clRef != ev.cl.self {
			ev.cl = s.frameClosure(cf)
		}
		ipc := int(ctx.pc)
		w := ev.insns.at(ipc)
		if w.Op() == bytecode.OP_CALL && int(w.A()) < len(regs) && jf != nil &&
			s.memLimit == 0 && !s.allocCanFail() && !s.needsHookedRun(th) &&
			s.intrFlag == nil && !s.closeSelfPending {
			fn := regs[w.A()]
			if bit := s.staticNativeHintBit(fn); bit != 0 {
				ev.bp.observedNatives |= bit
				if (bit &^ jf.observedNatives) != 0 {
					shouldUpgrade := false
					if ev.bp.nativeCallHits < jitNativeHintThreshold {
						ev.bp.nativeCallHits++
						if ev.bp.nativeCallHits == jitNativeHintThreshold && (jf.tier == 1 || (jf.tier == 2 && jf.tier2Recompiles < 2)) {
							if jf.tier == 1 {
								jf.hasFeedbackQ = true
							}
							shouldUpgrade = true
						}
					}
					if shouldUpgrade {
						if f2 := s.maybeUpgradeTier2(ev.cl, ev.bp, regs); f2 != jf && f2 != nil && ipc < len(f2.pcEntries) {
							jf = f2
							ctx.curPCTable = uintptr(unsafe.Pointer(unsafe.SliceData(jf.pcEntries)))
							s.jit.syncExtraHelpers(&ctx)
							ctx.entryPC = jf.pcEntries[ipc]
							goto reenter
						}
					}
				}
			}
			// Fast-reenter truthy statement assert(cond, ...) without ctx rebuild or stepAsmCold.
			if w.C() == 1 && w.B() >= 2 && !w.K() &&
				ipc+1 < len(jf.pcEntries) && w.A()+1 < len(regs) &&
				th.hookMask == 0 && !th.inHook && !th.suppressHook &&
				s.natives.assertIdx != 0 && fn == staticNativeValue(uint32(s.natives.assertIdx)) {
				if arg := regs[w.A()+1]; arg.tag != tagNil && arg.tag != tagFalse {
					ctx.pc = int64(ipc + 1)
					ctx.entryPC = jf.pcEntries[ipc+1]
					goto reenter
				}
			}
			// Fast-reenter cached OP_CALL setmetatable(t, mt) without ctx rebuild or stepAsmCold.
			if w.B() == 3 && w.C() <= 2 && !w.K() &&
				ipc+1 < len(jf.pcEntries) && w.A() < len(regs)-2 &&
				regs[w.A()+1].IsTable() && regs[w.A()+2].IsTable() &&
				s.tryFastCallSetMetatable(th, &ev, ipc, w, regs) {
				ctx.pc = int64(ipc + 1)
				ctx.entryPC = jf.pcEntries[ipc+1]
				goto reenter
			}
			// Fast-reenter string.sub(s, i, j) for general slices (i != j), negative indices,
			// and cold singleByteRefs misses without rebuilding ctx or entering stepAsmCold.
			if w.B() == 4 && (w.C() == 2 || w.C() == 0) && !w.K() &&
				ipc+1 < len(jf.pcEntries) && w.A() < len(regs)-3 &&
				th.hookMask == 0 && !th.inHook && !th.suppressHook &&
				s.memLimit == 0 && !s.allocCanFail() && !s.gcNeedsStep() &&
				s.natives.strSubIdx != 0 && fn == staticNativeValue(uint32(s.natives.strSubIdx)) &&
				s.tryFastStringSub(th, &ev, w, regs) {
				pagesPtr := uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.PagePtrs())))
				ctx.pagePtrs = pagesPtr
				ctx.pageMeta = s.arena.PageMetaPtr()
				if pagesPtr != cachedUpvalPages {
					cachedUpvalPages = pagesPtr
					cachedUpvalRef = ev.cl.upvalsRef
					if ev.cl.upvalsRef != arena.NullRef {
						ctx.clUpvals = uintptr(s.arena.PtrSmall(ev.cl.upvalsRef))
					} else {
						ctx.clUpvals = 0
					}
				}
				if s.collector.CanFastJITAlloc() {
					ctx.arenaPtr = uintptr(unsafe.Pointer(s.arena))
					if s.jit.singleByteRefs != nil {
						ctx.byteStrsPtr = uintptr(unsafe.Pointer(&s.jit.singleByteRefs[0]))
					}
				} else {
					ctx.arenaPtr = 0
					ctx.byteStrsPtr = 0
				}
				ctx.pc = int64(ipc + 1)
				ctx.entryPC = jf.pcEntries[ipc+1]
				goto reenter
			}
			// Fast-reenter string.char(table.unpack(buf, i, j)) without allocating []Value or pushing onto stack.
			if w.C() == 0 && w.B() >= 2 && w.B() <= 4 && !w.K() &&
				w.A() >= 1 && ipc+2 < len(jf.pcEntries) &&
				th.hookMask == 0 && !th.inHook && !th.suppressHook &&
				s.memLimit == 0 && !s.allocCanFail() && !s.gcNeedsStep() &&
				s.natives.strCharIdx != 0 && fn.IsNative() &&
				s.asNative(fn).Intrinsic == intrTableUnpack {
				wNext := ev.insns.at(ipc + 1)
				if wNext.Op() == bytecode.OP_CALL && !wNext.K() &&
					wNext.B() == 0 && wNext.C() == 2 && wNext.A() == w.A()-1 &&
					regs[wNext.A()] == staticNativeValue(uint32(s.natives.strCharIdx)) &&
					s.tryFastStringCharUnpack(th, &ev, w, regs) {
					pagesPtr := uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.PagePtrs())))
					ctx.pagePtrs = pagesPtr
					ctx.pageMeta = s.arena.PageMetaPtr()
					if pagesPtr != cachedUpvalPages {
						cachedUpvalPages = pagesPtr
						cachedUpvalRef = ev.cl.upvalsRef
						if ev.cl.upvalsRef != arena.NullRef {
							ctx.clUpvals = uintptr(s.arena.PtrSmall(ev.cl.upvalsRef))
						} else {
							ctx.clUpvals = 0
						}
					}
					if s.collector.CanFastJITAlloc() {
						ctx.arenaPtr = uintptr(unsafe.Pointer(s.arena))
						if s.jit.singleByteRefs != nil {
							ctx.byteStrsPtr = uintptr(unsafe.Pointer(&s.jit.singleByteRefs[0]))
						}
					} else {
						ctx.arenaPtr = 0
						ctx.byteStrsPtr = 0
					}
					ctx.pc = int64(ipc + 2)
					ctx.entryPC = jf.pcEntries[ipc+2]
					goto reenter
				}
				if s.tryFastTableUnpack(th, &ev, w, regs) {
					ctx.pc = int64(ipc + 1)
					ctx.entryPC = jf.pcEntries[ipc+1]
					goto reenter
				}
			}
			// Fast-reenter open-arg string.char(...) (B == 0, C == 2) without luaBufBox or ctx rebuild.
			if w.B() == 0 && w.C() == 2 && !w.K() &&
				ipc+1 < len(jf.pcEntries) && w.A() < len(regs) &&
				th.hookMask == 0 && !th.inHook && !th.suppressHook &&
				s.memLimit == 0 && !s.allocCanFail() && !s.gcNeedsStep() &&
				s.natives.strCharIdx != 0 && fn == staticNativeValue(uint32(s.natives.strCharIdx)) &&
				s.tryFastStringCharOpen(th, &ev, w, regs) {
				pagesPtr := uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.PagePtrs())))
				ctx.pagePtrs = pagesPtr
				ctx.pageMeta = s.arena.PageMetaPtr()
				if pagesPtr != cachedUpvalPages {
					cachedUpvalPages = pagesPtr
					cachedUpvalRef = ev.cl.upvalsRef
					if ev.cl.upvalsRef != arena.NullRef {
						ctx.clUpvals = uintptr(s.arena.PtrSmall(ev.cl.upvalsRef))
					} else {
						ctx.clUpvals = 0
					}
				}
				if s.collector.CanFastJITAlloc() {
					ctx.arenaPtr = uintptr(unsafe.Pointer(s.arena))
					if s.jit.singleByteRefs != nil {
						ctx.byteStrsPtr = uintptr(unsafe.Pointer(&s.jit.singleByteRefs[0]))
					}
				} else {
					ctx.arenaPtr = 0
					ctx.byteStrsPtr = 0
				}
				ctx.pc = int64(ipc + 1)
				ctx.entryPC = jf.pcEntries[ipc+1]
				goto reenter
			}
			// Fast-reenter string.char(b) for single-byte values (populates singleByteRefs on cold miss).
			if w.B() == 2 && w.C() == 2 && !w.K() &&
				ipc+1 < len(jf.pcEntries) && w.A() < len(regs)-1 &&
				th.hookMask == 0 && !th.inHook && !th.suppressHook &&
				s.memLimit == 0 && !s.allocCanFail() && !s.gcNeedsStep() &&
				s.natives.strCharIdx != 0 && fn == staticNativeValue(uint32(s.natives.strCharIdx)) &&
				s.tryFastStringChar(w, regs) {
				pagesPtr := uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.PagePtrs())))
				ctx.pagePtrs = pagesPtr
				ctx.pageMeta = s.arena.PageMetaPtr()
				if pagesPtr != cachedUpvalPages {
					cachedUpvalPages = pagesPtr
					cachedUpvalRef = ev.cl.upvalsRef
					if ev.cl.upvalsRef != arena.NullRef {
						ctx.clUpvals = uintptr(s.arena.PtrSmall(ev.cl.upvalsRef))
					} else {
						ctx.clUpvals = 0
					}
				}
				if s.collector.CanFastJITAlloc() {
					ctx.arenaPtr = uintptr(unsafe.Pointer(s.arena))
					if s.jit.singleByteRefs != nil {
						ctx.byteStrsPtr = uintptr(unsafe.Pointer(&s.jit.singleByteRefs[0]))
					}
				} else {
					ctx.arenaPtr = 0
					ctx.byteStrsPtr = 0
				}
				ctx.pc = int64(ipc + 1)
				ctx.entryPC = jf.pcEntries[ipc+1]
				goto reenter
			}
			// Pure 1-arg/1-result intrinsic calls avoid rebuilding ctx and stepping through stepAsmCold.
			if w.B() == 2 && w.C() == 2 && !w.K() &&
				ipc+1 < len(jf.pcEntries) && w.A() < len(regs)-1 &&
				th.hookMask == 0 && !th.inHook && !th.suppressHook && fn.IsNative() {
				if nf := s.asNative(fn); nf.Intrinsic != intrNone && execIntrinsic1(s, nf.Intrinsic, regs, uint8(w.A()), 1) {
					ctx.pc = int64(ipc + 1)
					ctx.entryPC = jf.pcEntries[ipc+1]
					goto reenter
				}
			}
		}
		// Fast-reenter own-slot OP_SETFIELD on black tables (avoids ctx rebuild & stepAsmCold).
		if w.Op() == bytecode.OP_SETFIELD && jf != nil && ipc+1 < len(jf.pcEntries) &&
			th.hookMask == 0 && !th.inHook && !th.suppressHook &&
			s.intrFlag == nil && !s.closeSelfPending && !s.needsHookedRun(th) &&
			s.tryFastSetFieldBlack(ev.bp, ipc, w, regs) {
			ctx.pc = int64(ipc + 1)
			ctx.entryPC = jf.pcEntries[ipc+1]
			goto reenter
		}
		// Resume at the instruction following EXTRAARG only for an active
		// slab hit. All paths that can change roots or run GC use stepAsmCold.
		if w.Op() == bytecode.OP_NEWTABLE && !w.K() && w.VC() == 0 && w.VB() <= 2 &&
			jf != nil && ipc+2 < len(jf.pcEntries) && !s.gcNeedsStep() && !s.allocCanFail() &&
			s.intrFlag == nil && !s.closeSelfPending && !s.needsHookedRun(th) {
			if ref := s.collector.TryAllocActive(int(unsafe.Sizeof(Table{})), gcKindTable); ref != arena.NullRef {
				regs[w.A()] = TableValue(s.initSmallRecord(ref))
				cachedUpvalRef = ev.cl.upvalsRef
				ctx.pc = int64(ipc + 2)
				ctx.entryPC = jf.pcEntries[ipc+2]
				goto reenter
			}
		}
		if w.Op() == bytecode.OP_TAILCALL && w.B() == 3 && !w.K() && w.A() < len(regs)-2 &&
			regs[w.A()+1].IsTable() && regs[w.A()+2].IsTable() &&
			s.tryCachedSetMetatable(th, &ev, ipc, w, regs) {
			goto reloadFrame
		}
		if w.Op() == bytecode.OP_TAILCALL && w.B() == 3 && !w.K() && w.A() < len(regs)-2 &&
			regs[w.A()+1].IsTable() && regs[w.A()+2].IsTable() &&
			s.tryFastReplaceProxySetMetatable(th, &ev, ipc, w, regs) {
			goto reloadFrame
		}
		if w.Op() == bytecode.OP_CALL && (w.B() == 2 || w.B() == 3) && w.C() >= 1 && w.C() <= 3 &&
			jf != nil && ipc+1 < len(jf.pcEntries) &&
			s.natives.pcallIdx != 0 && s.natives.errorIdx != 0 &&
			regs[w.A()] == staticNativeValue(uint32(s.natives.pcallIdx)) &&
			regs[w.A()+1] == staticNativeValue(uint32(s.natives.errorIdx)) &&
			s.memLimit == 0 && !s.allocCanFail() && !s.gcNeedsStep() &&
			th.hookMask == 0 && !th.inHook && !th.suppressHook && th.errFuncSlot == 0 &&
			s.intrFlag == nil && !s.closeSelfPending && !s.needsHookedRun(th) &&
			s.tryFastPCallError(th, &ev, ipc, w, regs) {
			ev.frames = th.framesSlice(s.arena)
			ev.stack = th.stackSlice(s.arena)
			regs = windowIn(ev.stack, ev.base)
			ctx.stack = uintptr(unsafe.Pointer(unsafe.SliceData(ev.stack)))
			ctx.regs = uintptr(unsafe.Pointer(regs))
			ctx.pc = int64(ipc + 1)
			ctx.entryPC = jf.pcEntries[ipc+1]
			goto reenter
		}
		if w.Op() == bytecode.OP_NEWTABLE && !w.K() && (w.VB() > 2 || w.VC() != 0) &&
			jf != nil && ipc+2 < len(jf.pcEntries) && !s.allocCanFail() && s.intrFlag == nil &&
			!s.closeSelfPending && !s.needsHookedRun(th) {
			if t := s.tryNewBufferedTable(w); t != nil {
				// Match the ordinary NEWTABLE stack and high-water updates.
				// A pair hit cannot incur a GC step or move any Arena pages.
				ev.frames[ev.ci].pc = ipc + 1
				th.highStack = th.stackSize()
				th.highFrames = th.framesLen()
				th.top = ev.base + w.A() + 1
				regs[w.A()] = TableValue(t)
				s.gcCheckArmed = false
				cachedUpvalRef = ev.cl.upvalsRef
				ctx.pc = int64(ipc + 2)
				ctx.entryPC = jf.pcEntries[ipc+2]
				goto reenter
			}
		}
		nextPC, reload, done, err := s.stepAsmCold(th, &ev, ipc, w, regs, entryDepth)
		if err != nil {
			runtime.KeepAlive(s)
			return err
		}
		if done {
			runtime.KeepAlive(s)
			return nil
		}
		if s.needsHookedRun(th) {
			if !reload {
				th.framesSlice(s.arena)[ev.ci].pc = nextPC
			}
			runtime.KeepAlive(s)
			return s.runHooked(th, entryDepth)
		}
		if reload {
			goto reloadFrame
		}
		if s.closeSelfPending || s.intrFlag != nil {
			ireload, ierr := s.checkAsyncInterrupt(th, &ev, nextPC, entryDepth)
			if ierr != nil {
				runtime.KeepAlive(s)
				return ierr
			}
			if ireload {
				goto reloadFrame
			}
		}
		pc = nextPC
		ev.frames = th.framesSlice(s.arena)
		ev.stack = th.stackSlice(s.arena)
		regs = windowIn(ev.stack, ev.base)
		if jf == nil || jf.proto != ev.bp.proto {
			jf = s.jit.getOrCompileJIT(s, ev.cl, ev.bp, regs, pc)
		}
	}
}

// tryFastSetFieldBlack executes an own-slot OP_SETFIELD on a black non-proto table
// (primary or polymorphic IC) without going through stepAsmCold or rebuilding ctx.
func (s *State) tryFastStringSub(th *Thread, ev *frameEnv, w bytecode.Instruction, regs *[256]Value) bool {
	a := int(w.A())
	sv, iv, jv := regs[a+1], regs[a+2], regs[a+3]
	if !sv.IsString() || !iv.IsInt() || !jv.IsInt() {
		return false
	}
	origShort := s.asString(sv).IsShort()
	str := s.strVal(sv)
	n := int64(len(str))
	i := iv.Int()
	if i < 0 {
		i = n + i + 1
	}
	j := jv.Int()
	if j < 0 {
		j = n + j + 1
	}
	if i < 1 {
		i = 1
	}
	if j > n {
		j = n
	}
	var out Value
	if i > j {
		ls, err := s.Intern("")
		if err != nil {
			return false
		}
		out = StringValue(ls)
	} else {
		sub := str[i-1 : j]
		if len(sub) == len(str) && origShort {
			s.armGCCheck()
			if len(sub) == 1 && s.jit != nil && s.jit.enabled && !s.allocCanFail() && s.memLimit == 0 {
				if s.jit.singleByteRefs == nil {
					s.jit.singleByteRefs = new([256]arena.ObjRef)
				}
				s.jit.singleByteRefs[sub[0]] = arena.ObjRef(sv.bits)
			}
			out = sv
		} else {
			ls, err := s.Intern(sub)
			if err != nil {
				return false
			}
			if len(sub) == 1 && s.jit != nil && s.jit.enabled && !s.allocCanFail() && s.memLimit == 0 {
				if s.jit.singleByteRefs == nil {
					s.jit.singleByteRefs = new([256]arena.ObjRef)
				}
				s.jit.singleByteRefs[sub[0]] = ls.self
			}
			out = StringValue(ls)
		}
	}
	regs[a] = out
	if w.C() == 0 {
		th.top = ev.base + a + 1
	} else {
		th.top = ev.base + int(ev.bp.maxStack)
	}
	return true
}

func (s *State) tryFastStringChar(w bytecode.Instruction, regs *[256]Value) bool {
	a := w.A()
	bv := regs[a+1]
	if !bv.IsInt() || uint64(bv.bits) > 255 {
		return false
	}
	b := byte(bv.bits)
	ls, err := s.Intern(string([]byte{b}))
	if err != nil {
		return false
	}
	if s.jit != nil && s.jit.enabled && !s.allocCanFail() && s.memLimit == 0 {
		if s.jit.singleByteRefs == nil {
			s.jit.singleByteRefs = new([256]arena.ObjRef)
		}
		s.jit.singleByteRefs[b] = ls.self
	}
	regs[a] = StringValue(ls)
	return true
}

func (s *State) tryFastStringCharOpen(th *Thread, ev *frameEnv, w bytecode.Instruction, regs *[256]Value) bool {
	a := w.A()
	start := ev.base + a + 1
	end := th.top
	if end < start || end > len(ev.stack) {
		return false
	}
	args := ev.stack[start:end]
	n := len(args)
	var stackBuf [256]byte
	var buf []byte
	if n <= len(stackBuf) {
		buf = stackBuf[:n]
	} else {
		buf = make([]byte, n)
	}
	for i, v := range args {
		if !v.IsInt() || uint64(v.bits) > 255 {
			return false
		}
		buf[i] = byte(v.bits)
	}
	ls, err := s.Intern(string(buf))
	if err != nil {
		return false
	}
	if n == 1 && s.jit != nil && s.jit.enabled && !s.allocCanFail() && s.memLimit == 0 {
		if s.jit.singleByteRefs == nil {
			s.jit.singleByteRefs = new([256]arena.ObjRef)
		}
		s.jit.singleByteRefs[buf[0]] = ls.self
	}
	regs[a] = StringValue(ls)
	th.top = ev.base + int(ev.bp.maxStack)
	return true
}

func (s *State) tryFastStringCharUnpack(th *Thread, ev *frameEnv, w bytecode.Instruction, regs *[256]Value) bool {
	a := w.A()
	b := w.B()
	if a+b-1 >= len(regs) {
		return false
	}
	tv := regs[a+1]
	if !tv.IsTable() {
		return false
	}
	t := s.asTable(tv)
	if t.hasMeta() {
		return false
	}
	i := int64(1)
	if b >= 3 && !regs[a+2].IsNil() {
		if !regs[a+2].IsInt() {
			return false
		}
		i = regs[a+2].Int()
	}
	var j int64
	if b == 4 && !regs[a+3].IsNil() {
		if !regs[a+3].IsInt() {
			return false
		}
		j = regs[a+3].Int()
	} else {
		j = t.Len(s)
	}
	if i > j {
		ls, err := s.Intern("")
		if err != nil {
			return false
		}
		regs[a-1] = StringValue(ls)
		th.top = ev.base + int(ev.bp.maxStack)
		return true
	}
	un := uint64(j) - uint64(i)
	if un >= math.MaxInt32 || i < 1 || uint64(i-1)+un >= uint64(t.arrLen) || !th.checkStack(int(un+1)) {
		return false
	}
	n := int(un) + 1
	start := int(i - 1)
	var stackBuf [256]byte
	var buf []byte
	if n <= len(stackBuf) {
		buf = stackBuf[:n]
	} else {
		buf = make([]byte, n)
	}
	switch t.arrKind {
	case arrInt:
		ints := t.arrIntSlice(s.arena)[start : start+n]
		for k, v := range ints {
			if uint64(v) > 255 {
				return false
			}
			buf[k] = byte(v)
		}
	case arrGeneric:
		vals := arena.SliceFast[Value](s.arena, t.arrRef, 0, int(t.arrLen))[start : start+n]
		for k, v := range vals {
			if !v.IsInt() || uint64(v.bits) > 255 {
				return false
			}
			buf[k] = byte(v.bits)
		}
	default:
		return false
	}
	ls, err := s.Intern(string(buf))
	if err != nil {
		return false
	}
	if n == 1 && s.jit != nil && s.jit.enabled && !s.allocCanFail() && s.memLimit == 0 {
		if s.jit.singleByteRefs == nil {
			s.jit.singleByteRefs = new([256]arena.ObjRef)
		}
		s.jit.singleByteRefs[buf[0]] = ls.self
	}
	regs[a-1] = StringValue(ls)
	th.top = ev.base + int(ev.bp.maxStack)
	return true
}

func (s *State) tryFastTableUnpack(th *Thread, ev *frameEnv, w bytecode.Instruction, regs *[256]Value) bool {
	a := w.A()
	b := w.B()
	if a+b-1 >= len(regs) {
		return false
	}
	tv := regs[a+1]
	if !tv.IsTable() {
		return false
	}
	t := s.asTable(tv)
	if t.hasMeta() {
		return false
	}
	i := int64(1)
	if b >= 3 && !regs[a+2].IsNil() {
		if !regs[a+2].IsInt() {
			return false
		}
		i = regs[a+2].Int()
	}
	var j int64
	if b == 4 && !regs[a+3].IsNil() {
		if !regs[a+3].IsInt() {
			return false
		}
		j = regs[a+3].Int()
	} else {
		j = t.Len(s)
	}
	if i > j {
		th.top = ev.base + a
		return true
	}
	un := uint64(j) - uint64(i)
	if un >= math.MaxInt32 || !th.checkStack(int(un+1)) {
		return false
	}
	n := int(un) + 1
	dstStart := ev.base + a
	if dstStart+n > len(ev.stack) || i < 1 || i+int64(n)-1 > int64(t.arrLen) {
		return false
	}
	start := int(i - 1)
	dst := ev.stack[dstStart : dstStart+n]
	switch t.arrKind {
	case arrInt:
		ints := t.arrIntSlice(s.arena)[start : start+n]
		for k, v := range ints {
			dst[k] = IntValue(v)
		}
	case arrFloat:
		flts := t.arrFloatSlice(s.arena)[start : start+n]
		for k, v := range flts {
			dst[k] = FloatValue(v)
		}
	case arrGeneric:
		copy(dst, arena.SliceFast[Value](s.arena, t.arrRef, 0, int(t.arrLen))[start:start+n])
	default:
		return false
	}
	th.top = dstStart + n
	th.noteStack(dstStart + n)
	return true
}

func (s *State) tryFastSetFieldBlack(bp *boundProto, ipc int, w bytecode.Instruction, regs *[256]Value) bool {
	if ipc >= len(bp.icSlots) {
		return false
	}
	ic := icAt(bp.ic, bp.icSlots[ipc])
	if ic == nil {
		return false
	}
	ra := regs[w.A()]
	if !ra.IsTable() {
		return false
	}
	t := s.asTable(ra)
	if t.shapeRef == arena.NullRef || t.hdr.Flags&tblFlagIsProto != 0 || t.tmFlags != 0 || !t.hdr.IsBlack() {
		return false
	}
	var slot int32 = -1
	var noMeta, protoAbsent bool
	var epoch uint64
	if ic.kind == icOwnSlot && ic.shapeRef == t.shapeRef {
		slot, noMeta, protoAbsent, epoch = ic.slot, ic.noMeta, ic.protoAbsent, ic.epoch
	} else if ic.polyRef != arena.NullRef && ic.polyCount > 0 {
		poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
		for pi := range int(ic.polyCount) {
			pe := &poly[pi]
			if pe.kind == icOwnSlot && pe.shapeRef == t.shapeRef {
				slot, noMeta, protoAbsent, epoch = pe.slot, pe.noMeta, pe.protoAbsent, pe.epoch
				break
			}
		}
	}
	if slot < 0 || int(slot) >= int(t.slotsLen) {
		return false
	}
	sp := t.slotPtr(s.arena, int(slot))
	if sp.IsNil() && !noMeta && !(protoAbsent && epoch == s.protoEpoch) {
		return false
	}
	var val Value
	if w.K() {
		val = bp.consts[w.C()]
	} else {
		val = regs[w.C()]
	}
	*sp = val
	s.barrierTableVal(t, val)
	return true
}

// tryNewBufferedTable handles a record with external slots or a table
// with an array and inline record fields. Preserve separate buffer identity
// so normal table growth, demotion and collection need no special cases.
func (s *State) tryFastPCallError(th *Thread, ev *frameEnv, ipc int, w bytecode.Instruction, regs *[256]Value) bool {
	a := w.A()
	b := w.B()
	cArg := w.C()
	errVal := NilValue()
	if b == 3 {
		msg := regs[a+2]
		if msg.IsString() && s.isMemErrString(msg) {
			return false
		}
		// Inside pcall(error, msg), stack level 1 is the native pcall frame
		// (never a Lua frame), so PUC Lua 5.5.1 luaL_where(L, 1) is always "".
		errVal = msg
	}
	ev.frames[ev.ci].pc = ipc + 1
	regs = windowIn(th.stackSlice(s.arena), ev.base)
	nret := cArg - 1
	if nret >= 1 {
		regs[a] = BoolValue(false)
	}
	if nret >= 2 {
		regs[a+1] = s.normalizeErrVal(errVal)
	}
	return true
}

func (s *State) tryNewBufferedTable(w bytecode.Instruction) *Table {
	n := w.VC()
	if n == 0 {
		n = 1 << (w.VB() - 1)
		if n <= maxInlineRecord || n > maxShapeProps {
			return nil
		}
	} else if w.VB() > 2 {
		return nil
	}
	ref, buf := s.collector.TryAllocActivePair(int(unsafe.Sizeof(Table{})), gcKindTable, n*int(unsafe.Sizeof(Value{})))
	if ref == arena.NullRef {
		return nil
	}
	t := s.initSmallRecord(ref)
	if w.VC() == 0 {
		fillNil(arena.SliceFast[Value](s.arena, buf, 0, n))
		t.storageRef = buf
		t.slotsCap = uint8(n)
	} else {
		t.arrRef = buf
		t.arrCap = uint32(n)
		t.arrKind = arrGeneric
	}
	return t
}

func (s *State) runFallbackNoJIT(th *Thread, entryDepth int) error {
	return s.run(th, entryDepth)
}

// sortJITCache caches a compiled table.sort comparator's jitExecCtx and rooted slice
// pointers across repeated sortComp calls inside a single table.sort invocation.
type sortJITCache struct {
	active       bool
	dirty        bool
	clRef        arena.ObjRef
	cl           *Closure
	bp           *boundProto
	jf           *jitFunc
	trampEntry   uintptr
	trampEpi     uintptr
	lastPages    uintptr
	lastStackGen uint32
	lastFrameGen uint32
	ctx          jitExecCtx
}

func (s *State) callSortCompJIT(th *Thread, c *sortJITCache, fn, a, b Value) (bool, bool, error) {
	if s.jit == nil || !s.jit.enabled || !fn.IsClosure() || s.closeSelfPending ||
		s.intrFlag != nil || s.nCcalls >= maxCCalls-1 || th.hookMask != 0 ||
		th.inHook || th.suppressHook || s.needsHookedRun(th) {
		return false, false, nil
	}
	cl := s.asClosure(fn)
	if cl == nil {
		return false, false, nil
	}
	if !c.active || c.clRef != cl.self || c.cl != cl || c.jf == nil ||
		int(c.bp.protoIdx) >= len(s.jit.funcs) || s.jit.funcs[c.bp.protoIdx] != c.jf {
		bp := s.boundProtoOf(cl)
		if bp == nil || bp.isVararg {
			return false, false, nil
		}
		jf := s.jit.getOrCompileJIT(s, cl, bp, nil, 0)
		if jf == nil || len(jf.pcEntries) == 0 {
			return false, false, nil
		}
		trampEntry, trampEpi, ok := getJITTrampoline()
		if !ok {
			return false, false, nil
		}
		c.clRef = cl.self
		c.cl = cl
		c.bp = bp
		c.jf = jf
		c.trampEntry = trampEntry
		c.trampEpi = trampEpi
		c.lastPages = 0
		c.lastStackGen = ^uint32(0)
		c.lastFrameGen = ^uint32(0)
		c.dirty = true
		c.ctx.th = uintptr(unsafe.Pointer(th))
		c.ctx.thSelf = uint32(th.self)
		c.ctx.epilogue = trampEpi
		thp := getJITHelpers()
		c.ctx.helperRetRestore = thp.retRestore
		c.ctx.helperMatFastRec = thp.matFastRec
		c.ctx.fastRecPtr = uintptr(unsafe.Pointer(&s.jit.fastRecBuf[0]))
		s.jit.syncExtraHelpers(&c.ctx)
		c.ctx.sqrtIdx = uint32(s.natives.sqrtIdx)
		c.ctx.absIdx = uint32(s.natives.absIdx)
		c.ctx.maxIdx = uint32(s.natives.maxIdx)
		c.ctx.assertIdx = uint32(s.natives.assertIdx)
		c.ctx.setMetaIdx = uint32(s.natives.setMetaIdx)
		c.ctx.pcallIdx = uint32(s.natives.pcallIdx)
		c.ctx.errorIdx = uint32(s.natives.errorIdx)
		if noErr := s.intern.fixedErrorString("<no error object>"); noErr != nil {
			nv := StringValue(noErr)
			c.ctx.noErrStrBits = nv.bits
			c.ctx.noErrStrTag = nv.tag
		}
		c.ctx.strByteIdx = uint32(s.natives.strByteIdx)
		c.ctx.strSubIdx = uint32(s.natives.strSubIdx)
		c.ctx.strCharIdx = uint32(s.natives.strCharIdx)
		c.ctx.selectIdx = s.nativeSelectIdx()
		s.populateJITToStringGuard(&c.ctx)
		c.ctx.stateNCCalls = uintptr(unsafe.Pointer(&s.nCcalls))
		c.ctx.nextDictGenPtr = uintptr(unsafe.Pointer(&s.nextDictGen))
		c.ctx.twupsPtr = uintptr(unsafe.Pointer(&s.twups))
		c.ctx.consts = uintptr(unsafe.Pointer(unsafe.SliceData(bp.consts)))
		c.ctx.ic = uintptr(unsafe.Pointer(unsafe.SliceData(bp.ic)))
		c.ctx.curBP = uintptr(unsafe.Pointer(bp))
		c.ctx.curClRef = uint32(cl.self)
		c.ctx.curPCTable = uintptr(unsafe.Pointer(unsafe.SliceData(jf.pcEntries)))
		c.active = true
	}

	bp := c.bp
	maxStack := int(bp.maxStack)
	frames := th.framesSlice(s.arena)
	funcIdx := s.luaFrameTopIn(th, frames)
	argBase := funcIdx + 1
	need := argBase + 2 + maxStack
	if need > maxStackSlots || need+stackSlack > th.stackLen || th.nframe >= th.framesCap {
		return false, false, nil
	}

	savedNCcalls := s.nCcalls
	s.nCcalls++
	th.nny++

	stack := th.stackSlice(s.arena)
	stack[funcIdx] = fn
	nparams := int(bp.numParams)
	if nparams >= 2 {
		stack[argBase] = a
		stack[argBase+1] = b
		if maxStack > 2 {
			fillNil(stack[argBase+2 : argBase+maxStack])
		}
	} else {
		if nparams == 1 {
			stack[argBase] = a
		}
		if maxStack > nparams {
			fillNil(stack[argBase+nparams : argBase+maxStack])
		}
	}
	frameEnd := argBase + maxStack
	th.top = frameEnd
	th.noteStack(max(frameEnd, argBase+2))

	entryDepth := th.nframe
	nf := &frames[entryDepth]
	if nf.dirty {
		*nf = callFrame{}
	}
	nf.clRef = cl.self
	nf.base = argBase
	nf.funcIdx = funcIdx
	nf.pc = 0
	nf.nresults = 1
	nf.oldPC = -1
	th.nframe = entryDepth + 1
	th.noteFrame(th.nframe)

	pagesPtr := uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.PagePtrs())))
	pagesChanged := pagesPtr != c.lastPages
	// A comparator may call debug.upvaluejoin between invocations.
	// Refresh the detached vector and epoch even if page roots did not move.
	if pagesChanged || c.ctx.protoEpoch != s.protoEpoch {
		c.dirty = true
		c.lastPages = pagesPtr
		c.ctx.pagePtrs = pagesPtr
		c.ctx.largeSpans = uintptr(unsafe.Pointer(unsafe.SliceData(s.arena.LargeSpans())))
		c.ctx.pageMeta = s.arena.PageMetaPtr()
		if cl.upvalsRef != arena.NullRef {
			c.ctx.clUpvals = uintptr(s.arena.PtrSmall(cl.upvalsRef))
		} else {
			c.ctx.clUpvals = 0
		}
	}
	if th.stackGen != c.lastStackGen {
		c.lastStackGen = th.stackGen
		c.ctx.stack = uintptr(unsafe.Pointer(unsafe.SliceData(stack)))
		c.ctx.stackEnd = c.ctx.stack + uintptr(len(stack))*16
	}
	if th.framesGen != c.lastFrameGen {
		c.lastFrameGen = th.framesGen
		c.ctx.frames = uintptr(unsafe.Pointer(unsafe.SliceData(frames)))
	}
	if c.dirty || pagesChanged || c.ctx.arenaPtr == 0 {
		c.ctx.collectorPtr = uintptr(unsafe.Pointer(s.collector))
		if !s.allocCanFail() && s.memLimit == 0 && s.intrFlag == nil && !s.closeSelfPending &&
			!s.needsHookedRun(th) && s.collector.CanFastJITAlloc() {
			c.ctx.arenaPtr = uintptr(unsafe.Pointer(s.arena))
			c.ctx.ledgerPtr = uintptr(unsafe.Pointer(&s.mem))
			c.ctx.rootShapeRef = uint32(s.shapes.rootRef)
			if s.jit.singleByteRefs != nil {
				c.ctx.byteStrsPtr = uintptr(unsafe.Pointer(&s.jit.singleByteRefs[0]))
			} else {
				c.ctx.byteStrsPtr = 0
			}
		} else {
			c.ctx.arenaPtr = 0
			c.ctx.byteStrsPtr = 0
		}
		c.ctx.protos = uintptr(unsafe.Pointer(unsafe.SliceData(s.protos)))
		c.ctx.jitEntries = uintptr(unsafe.Pointer(unsafe.SliceData(s.jit.entries)))
		c.ctx.jitPCTables = uintptr(unsafe.Pointer(unsafe.SliceData(s.jit.pcTables)))
		c.ctx.jitProtoCap = int64(len(s.jit.entries))
		c.ctx.protoEpoch = s.protoEpoch
		c.dirty = false
	}
	c.ctx.regs = uintptr(unsafe.Pointer(windowIn(stack, argBase)))
	c.ctx.curCF = uintptr(unsafe.Pointer(nf))
	c.ctx.curClRef = uint32(cl.self)
	c.ctx.curPCTable = uintptr(unsafe.Pointer(unsafe.SliceData(c.jf.pcEntries)))
	s.jit.syncExtraHelpers(&c.ctx)
	c.ctx.entryDepth = int64(entryDepth)
	c.ctx.ci = int64(entryDepth)
	c.ctx.base = int64(argBase)
	c.ctx.pc = 0
	c.ctx.poll = jitPollInterval
	c.ctx.fastRecDepth = 0
	c.ctx.fastRecHighPtr = 0
	c.ctx.entryPC = c.jf.pcEntries[0]

	exitCode := call.Call(c.trampEntry, unsafe.Pointer(&c.ctx))
	if c.ctx.fastRecHighPtr != 0 {
		if c.ctx.fastRecHighPtr > c.ctx.stack {
			if hs := int((c.ctx.fastRecHighPtr - c.ctx.stack) >> 4); hs > th.highStack {
				th.highStack = hs
			}
		}
		c.ctx.fastRecHighPtr = 0
	}
	var err error
	if exitCode != jitExitDone {
		c.dirty = true
		if exitCode == jitExitPoll || exitCode == jitExitCold {
			if ci := int(c.ctx.ci); ci >= entryDepth && ci < th.nframe {
				th.framesSlice(s.arena)[ci].pc = int(c.ctx.pc)
			}
		}
		err = s.runJIT(th, entryDepth)
	}
	if s.collector == nil {
		s.nCcalls = savedNCcalls
		if savedNCcalls == 0 {
			s.closeSelfPending = false
		}
		return true, false, ErrStateClosed
	}
	if uerr := th.takeUncaughtErr(s); uerr != nil {
		err = uerr
	}
	if err == nil && s.closeSelfPending {
		err = errCoroCloseSelf
	}

	var ret Value
	var retErr error
	if err != nil {
		retErr = s.finishCallError(th, funcIdx, entryDepth, savedNCcalls, err, false)
	} else if exitCode == jitExitDone && entryDepth > 0 && th.top == funcIdx+1 {
		ret = stack[funcIdx]
		stack[funcIdx] = NilValue()
		th.top = funcIdx
	} else {
		if th.top > funcIdx {
			ret = th.stackSlice(s.arena)[funcIdx]
		} else {
			ret = NilValue()
		}
		th.clearCallTop(s, funcIdx, entryDepth)
	}
	th.nny--
	s.nCcalls = savedNCcalls
	if s.nCcalls == 0 {
		s.closeSelfPending = false
	}
	runtime.KeepAlive(s)
	return true, !ret.IsFalsy(), retErr
}

// stepJITUncompiled executes a single bytecode instruction for a cold loop-free function
// (before it reaches jitCompileThreshold) or an uncompilable function, delegating all
// complex opcodes to stepAsmCold/coldOp.
//
//go:noinline
func (s *State) stepJITUncompiled(th *Thread, ev *frameEnv, ipc int, w bytecode.Instruction, regs *[256]Value, entryDepth int) (nextPC int, reload bool, done bool, err error) {
	pc := ipc + 1
	a := uint8(w >> bytecode.PosA)

	switch bytecode.OpCode(w & 0x7f) {
	case bytecode.OP_MOVE:
		regs[a] = regs[uint8(w>>bytecode.PosB)]
		return pc, false, false, nil
	case bytecode.OP_LOADI:
		regs[a].setInt(int64(w.SBx()))
		return pc, false, false, nil
	case bytecode.OP_LOADF:
		regs[a].setFloat(float64(w.SBx()))
		return pc, false, false, nil
	case bytecode.OP_LOADK:
		regs[a] = ev.consts[w.Bx()]
		return pc, false, false, nil
	case bytecode.OP_LOADFALSE:
		regs[a].setBool(false)
		return pc, false, false, nil
	case bytecode.OP_LFALSESKIP:
		regs[a].setBool(false)
		return pc + 1, false, false, nil
	case bytecode.OP_LOADTRUE:
		regs[a].setBool(true)
		return pc, false, false, nil
	case bytecode.OP_LOADNIL:
		b := int(uint8(w >> bytecode.PosB))
		for i := 0; i <= b; i++ {
			regs[uint8(int(a)+i)].setNil()
		}
		return pc, false, false, nil
	case bytecode.OP_ADDI:
		rb := regs[uint8(w>>bytecode.PosB)]
		sc := int64(w.SC())
		if rb.IsInt() {
			regs[a].setInt(rb.Int() + sc)
			return pc + 1, false, false, nil
		}
		if rb.IsFloat() {
			regs[a].setFloat(rb.Float() + float64(sc))
			return pc + 1, false, false, nil
		}
		return pc, false, false, nil
	case bytecode.OP_ADDK:
		rb, kc := regs[uint8(w>>bytecode.PosB)], ev.consts[uint8(w>>bytecode.PosC)]
		if bothInt(rb, kc) {
			regs[a].setInt(rb.Int() + kc.Int())
			return pc + 1, false, false, nil
		}
		if bothFloat(rb, kc) {
			regs[a].setFloat(rb.Float() + kc.Float())
			return pc + 1, false, false, nil
		}
	case bytecode.OP_SUBK:
		rb, kc := regs[uint8(w>>bytecode.PosB)], ev.consts[uint8(w>>bytecode.PosC)]
		if bothInt(rb, kc) {
			regs[a].setInt(rb.Int() - kc.Int())
			return pc + 1, false, false, nil
		}
		if bothFloat(rb, kc) {
			regs[a].setFloat(rb.Float() - kc.Float())
			return pc + 1, false, false, nil
		}
	case bytecode.OP_MULK:
		rb, kc := regs[uint8(w>>bytecode.PosB)], ev.consts[uint8(w>>bytecode.PosC)]
		if bothInt(rb, kc) {
			regs[a].setInt(rb.Int() * kc.Int())
			return pc + 1, false, false, nil
		}
		if bothFloat(rb, kc) {
			regs[a].setFloat(rb.Float() * kc.Float())
			return pc + 1, false, false, nil
		}
	case bytecode.OP_ADD:
		rb, rc := regs[uint8(w>>bytecode.PosB)], regs[uint8(w>>bytecode.PosC)]
		if bothInt(rb, rc) {
			regs[a].setInt(rb.Int() + rc.Int())
			return pc + 1, false, false, nil
		}
		if bothFloat(rb, rc) {
			regs[a].setFloat(rb.Float() + rc.Float())
			return pc + 1, false, false, nil
		}
	case bytecode.OP_SUB:
		rb, rc := regs[uint8(w>>bytecode.PosB)], regs[uint8(w>>bytecode.PosC)]
		if bothInt(rb, rc) {
			regs[a].setInt(rb.Int() - rc.Int())
			return pc + 1, false, false, nil
		}
		if bothFloat(rb, rc) {
			regs[a].setFloat(rb.Float() - rc.Float())
			return pc + 1, false, false, nil
		}
	case bytecode.OP_MUL:
		rb, rc := regs[uint8(w>>bytecode.PosB)], regs[uint8(w>>bytecode.PosC)]
		if bothInt(rb, rc) {
			regs[a].setInt(rb.Int() * rc.Int())
			return pc + 1, false, false, nil
		}
		if bothFloat(rb, rc) {
			regs[a].setFloat(rb.Float() * rc.Float())
			return pc + 1, false, false, nil
		}
	case bytecode.OP_UNM:
		rb := regs[uint8(w>>bytecode.PosB)]
		if rb.IsInt() {
			regs[a].setInt(-rb.Int())
			return pc, false, false, nil
		}
		if rb.IsFloat() {
			regs[a].setFloat(-rb.Float())
			return pc, false, false, nil
		}
	case bytecode.OP_NOT:
		regs[a].setBool(regs[uint8(w>>bytecode.PosB)].IsFalsy())
		return pc, false, false, nil
	case bytecode.OP_JMP:
		return pc + w.SJ(), false, false, nil
	case bytecode.OP_LT:
		ra, rb := regs[a], regs[uint8(w>>bytecode.PosB)]
		if bothInt(ra, rb) {
			if (ra.Int() < rb.Int()) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
		if bothFloat(ra, rb) {
			if (ra.Float() < rb.Float()) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
	case bytecode.OP_LE:
		ra, rb := regs[a], regs[uint8(w>>bytecode.PosB)]
		if bothInt(ra, rb) {
			if (ra.Int() <= rb.Int()) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
		if bothFloat(ra, rb) {
			if (ra.Float() <= rb.Float()) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
	case bytecode.OP_EQI:
		ra := regs[a]
		im := int64(w.SB())
		var cond bool
		if ra.IsInt() {
			cond = ra.Int() == im
		} else if ra.IsFloat() {
			cond = ra.Float() == float64(im)
		}
		if cond != w.K() {
			return pc + 1, false, false, nil
		}
		return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
	case bytecode.OP_LTI:
		ra, im := regs[a], int64(w.SB())
		if ra.IsInt() {
			if (ra.Int() < im) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
		if ra.IsFloat() {
			if (ra.Float() < float64(im)) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
	case bytecode.OP_LEI:
		ra, im := regs[a], int64(w.SB())
		if ra.IsInt() {
			if (ra.Int() <= im) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
		if ra.IsFloat() {
			if (ra.Float() <= float64(im)) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
	case bytecode.OP_GTI:
		ra, im := regs[a], int64(w.SB())
		if ra.IsInt() {
			if (ra.Int() > im) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
		if ra.IsFloat() {
			if (ra.Float() > float64(im)) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
	case bytecode.OP_GEI:
		ra, im := regs[a], int64(w.SB())
		if ra.IsInt() {
			if (ra.Int() >= im) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
		if ra.IsFloat() {
			if (ra.Float() >= float64(im)) != w.K() {
				return pc + 1, false, false, nil
			}
			return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
		}
	case bytecode.OP_TEST:
		if regs[a].IsFalsy() == w.K() {
			return pc + 1, false, false, nil
		}
		return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
	case bytecode.OP_TESTSET:
		rb := regs[uint8(w>>bytecode.PosB)]
		if rb.IsFalsy() == w.K() {
			return pc + 1, false, false, nil
		}
		regs[a] = rb
		return pc + 1 + ev.insns.at(pc).SJ(), false, false, nil
	case bytecode.OP_FORLOOP:
		if regs[a+1].IsInt() {
			if regs[a].IsInt() && regs[a+2].IsInt() {
				cnt := uint64(regs[a].Int())
				if cnt > 0 {
					regs[a].setInt(int64(cnt - 1))
					regs[a+2].setInt(regs[a+2].Int() + regs[a+1].Int())
					pc -= w.Bx()
				}
			}
			return pc, false, false, nil
		}
		if regs[a+1].IsFloat() && regs[a].IsFloat() && regs[a+2].IsFloat() {
			step := regs[a+1].Float()
			idx := regs[a+2].Float() + step
			lim := regs[a].Float()
			if (step > 0 && idx <= lim) || (step <= 0 && idx >= lim) {
				regs[a+2].setFloat(idx)
				pc -= w.Bx()
			}
		}
		return pc, false, false, nil
	case bytecode.OP_TFORLOOP:
		if !regs[a+3].IsNil() {
			pc -= w.Bx()
		}
		return pc, false, false, nil
	}
	return s.stepAsmCold(th, ev, ipc, w, regs, entryDepth)
}

// tryFastReplaceProxySetMetatable handles subclass constructors of the form
// `return setmetatable(obj, {__index = Child})` where obj already carries a pure
// single-key `{__index = Parent}` metatable (no __metatable, __gc, or extra keys).
// Records icTailSetMeta so subsequent calls execute entirely in native emitTailCall.
func (s *State) tryFastReplaceProxySetMetatable(th *Thread, ev *frameEnv, ipc int, w bytecode.Instruction, regs *[256]Value) bool {
	a := w.A()
	fn := regs[a]
	if fn.tag != tagStaticNative || s.asNative(fn) != stdBaseSetMetatable {
		return false
	}
	v, m := regs[a+1], regs[a+2]
	if v == m || s.allocCanFail() || s.memExceeded ||
		s.gcCheckArmed || s.closeSelfPending || s.closeDeferred || s.intrFlag != nil ||
		th.hookMask != 0 || th.topScopeID != 0 || int(th.tbclist) >= ev.base ||
		th.nframe >= th.framesCap || s.needsHookedRun(th) {
		return false
	}
	cf := &ev.frames[ev.ci]
	if (cf.nresults != 1 && cf.nresults != -1) || cf.funcIdx+5 > th.stackLen-stackSlack {
		return false
	}
	t, mt := s.asTable(v), s.asTable(m)
	if t.metaRef == arena.NullRef || t.shapeRef == arena.NullRef ||
		t.hdr.Flags&(tblFlagIsProto|tblFlagIndexProxy) != 0 || t.hdr.IsBlack() {
		return false
	}
	if !t.hasVirtualProxy() {
		oldMT := arena.AsSmall[Table](s.arena, t.metaRef)
		if oldMT.metaRef != arena.NullRef || oldMT.arrLen != 0 || oldMT.storageRef != arena.NullRef ||
			oldMT.slotsLen != 1 || oldMT.hdr.Flags&tblFlagHasHash != 0 ||
			oldMT.hdr.Flags&(tblFlagIsProto|tblFlagIndexProxy) != (tblFlagIsProto|tblFlagIndexProxy) {
			return false
		}
		if s.pureIndexProxyProto(oldMT) == nil {
			return false
		}
		proxy := s.pureIndexProxyProto(mt)
		if proxy == nil || mt.storageRef != arena.NullRef || mt.slotsLen != 1 || oldMT.shapeRef != mt.shapeRef {
			return false
		}
		shape, _, _, _ := s.shapes.cachedMetaShape(s.arena, t.shapeRef, proxy.self, true)
		if shape == arena.NullRef {
			return false
		}
		origShape := t.shapeRef
		s.commitMetatable(t, mt, proxy, mt.self, shape)
		if ipc < len(ev.bp.icSlots) {
			if ic := icAt(ev.bp.ic, ev.bp.icSlots[ipc]); ic != nil {
				if ic.kind == icTailSetMeta && ic.holderRef == proxy.self && ic.slot == int32(mt.shapeRef) {
					if ic.shapeRef != origShape {
						ic.polySavePrimary(s)
					}
				} else {
					ic.polyRef = arena.NullRef
					ic.polyCount = 0
				}
				ic.kind = icTailSetMeta
				ic.shapeRef = origShape
				ic.targetShapeRef = shape
				ic.holderRef = proxy.self
				ic.slot = int32(mt.shapeRef)
				ic.noMeta = true
				ic.protoAbsent = false
				ic.epoch = 0
			}
		}
	} else {
		proxy := s.pureIndexProxyProto(mt)
		if proxy == nil || mt.storageRef != arena.NullRef || mt.slotsLen != 1 {
			return false
		}
		shape, _, _, _ := s.shapes.cachedMetaShape(s.arena, t.shapeRef, proxy.self, true)
		if shape == arena.NullRef {
			return false
		}
		origShape := t.shapeRef
		s.commitMetatable(t, mt, proxy, mt.self, shape)
		if ipc < len(ev.bp.icSlots) {
			if ic := icAt(ev.bp.ic, ev.bp.icSlots[ipc]); ic != nil {
				if ic.kind == icTailSetMeta && ic.holderRef == proxy.self && ic.slot == int32(mt.shapeRef) {
					if ic.shapeRef != origShape {
						ic.polySavePrimary(s)
					}
				} else {
					ic.polyRef = arena.NullRef
					ic.polyCount = 0
				}
				ic.kind = icTailSetMeta
				ic.shapeRef = origShape
				ic.targetShapeRef = shape
				ic.holderRef = proxy.self
				ic.slot = int32(mt.shapeRef)
				ic.noMeta = true
				ic.protoAbsent = false
				ic.epoch = 0
			}
		}
	}
	cf.pc = ipc + 1
	th.noteStack(ev.base + a + 3)
	th.noteFrame(th.nframe + 1)
	ev.stack[cf.funcIdx] = v
	th.top = cf.funcIdx + 1
	th.nframe--
	return true
}

func (s *State) refreshJITExtraNativeIdxs() {
	if s.jit == nil || s.jit.natCacheLen == len(s.natives.entries) {
		return
	}
	s.jit.natCacheLen = len(s.natives.entries)
	var sel, ts uint32
	for i := 1; i < len(s.natives.entries); i++ {
		nf := s.natives.entries[i]
		if nf == nil {
			continue
		}
		if sel == 0 && nf.Intrinsic == intrSelect {
			sel = uint32(i)
		} else if ts == 0 && nf.Intrinsic == intrToString {
			ts = uint32(i)
		}
		if sel != 0 && ts != 0 {
			break
		}
	}
	s.jit.selectIdx = sel
	s.jit.toStringIdx = ts
}

func (s *State) nativeSelectIdx() uint32 {
	if s.jit == nil {
		return 0
	}
	s.refreshJITExtraNativeIdxs()
	return s.jit.selectIdx
}

func (s *State) nativeToStringIdx() uint32 {
	if s.jit == nil {
		return 0
	}
	s.refreshJITExtraNativeIdxs()
	return s.jit.toStringIdx
}

func (s *State) populateJITToStringGuard(ctx *jitExecCtx) {
	ctx.toStringIdx = 0
	ts := s.nativeToStringIdx()
	if ts == 0 || !s.hasNoStringToString() {
		return
	}
	ctx.toStringIdx = ts
	ctx.strMetaRefPtr = uintptr(unsafe.Pointer(&s.stringMetaRef))
	ctx.strMetaRef = uint32(s.stringMetaRef)
	if s.stringMetaRef == arena.NullRef {
		ctx.strMetaShape = 0
		ctx.strMetaDictGen = ^uint64(0)
		return
	}
	mt := arena.AsSmall[Table](s.arena, s.stringMetaRef)
	ctx.strMetaShape = uint32(mt.shapeRef)
	if mt.hasHash() && mt.storageRef != arena.NullRef && !mt.storageRef.IsLarge() {
		ctx.strMetaDictGen = arena.AsSmall[tableHash](s.arena, mt.storageRef).dictGen
	} else {
		ctx.strMetaDictGen = ^uint64(0)
	}
}
