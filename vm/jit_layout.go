//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"unsafe"

	"github.com/yuchanns/moelua/internal/arena"
)

const jitLayoutSupported = true

// jitTrampHelpers holds process-global entrypoints for shared runtime helpers
// emitted once into the trampoline executable region (eliminating per-proto duplication).
type jitTrampHelpers struct {
	retRestore   uintptr
	tblSetOOB    uintptr
	metaIdx      uintptr
	metaNew      uintptr
	newTblSmall  uintptr
	newTblFour   uintptr
	newTblBuf    uintptr
	callSetMeta  uintptr
	getFieldDict uintptr
	findUpval    uintptr
	allocClosure uintptr
	matFastRec   uintptr
}

const jitFastRecMax = 24

// jitFastRecFrame holds packed metadata (and ARM64 saved LR) for one hardware-CALL
// shadow self-recursion frame:
// packed bits 0..15: (a+1)*16; bits 16..47: retPC; bits 48..63: nresults (0 or 1).
type jitFastRecFrame struct {
	packed uint64
	lr     uintptr
}

// jitExitCode values returned by native JIT code through internal/jit/call.Call.
const (
	jitExitDone   uint64 = 0 // Returned below entryDepth; execution complete
	jitExitPoll   uint64 = 1 // Return to Go for preemption and SIGINT
	jitExitReload uint64 = 2 // Active frame/closure changed; reload JIT or interpreter
	jitExitCold   uint64 = 3 // Fallback to Go interpreter for current PC
)

// jitPollInterval bounds backward edges and native Lua-to-Lua calls executed inside
// JIT machine code before yielding briefly to Go for GC/preemption safepoints.
const jitPollInterval = 8192

// jitTier2PollInterval is a larger safepoint budget for unhooked Tier-2 loops so
// tight numeric kernels avoid excessive Go<->JIT poll round-trips while Tier-1
// keeps the 8192-iteration upgrade responsiveness.
const jitTier2PollInterval = 65536

// jitExecCtx is the pointer-free execution context passed by unsafe.Pointer to JIT-compiled
// ARM64/AMD64 machine code. Every backing buffer referenced by uintptr is strongly
// rooted by State, Thread, jitState, and boundProto for the duration of the native call
// and never moves while native code runs (all allocations exit via jitExitCold).
type jitExecCtx struct {
	regs        uintptr    // &stack[base] (frame R[0])
	consts      uintptr    // &bp.consts[0]
	pagePtrs    uintptr    // &s.arena.pagePtrs[0]
	largeSpans  uintptr    // &s.arena.largeSpans[0] (24B span descriptors)
	stack       uintptr    // &th.stack[0]
	frames      uintptr    // &th.frames[0]
	protos      uintptr    // &s.protos[0]
	ic          uintptr    // &bp.ic[0]
	clUpvals    uintptr    // &cl.upvals[0] (0 if nUpvals == 0)
	curBP       uintptr    // uintptr(unsafe.Pointer(bp))
	curCF       uintptr    // &th.frames[ci]
	curPCTable  uintptr    // &jf.pcEntries[0] (0 if uncompiled)
	th          uintptr    // uintptr(unsafe.Pointer(th))
	entryPC     uintptr    // target native PC jumped to by the shared JIT trampoline
	epilogue    uintptr    // shared trampoline epilogue address jumped to on exit
	helperRetRestore uintptr
	helperTblSetOOB  uintptr
	helperMetaIdx    uintptr
	helperMetaNew    uintptr
	helperNewTblSmall uintptr
	helperNewTblBuf   uintptr
	helperCallSetMeta uintptr
	helperGetFieldDict uintptr
	jitEntries  uintptr    // &s.jit.entries[0] (0 if empty)
	jitPCTables uintptr    // &s.jit.pcTables[0] (0 if empty)
	jitProtoCap int64      // len(s.jit.entries)
	protoEpoch  uint64     // s.protoEpoch
	pc          int64      // current / resume instruction index
	poll        int64      // countdown budget before jitExitPoll
	ci          int64      // active frame index (th.nframe - 1)
	base        int64      // active frame register base
	entryDepth  int64      // return jitExitDone when th.nframe <= entryDepth
	thSelf      uint32     // th.self (arena.ObjRef)
	curClRef    uint32     // active frame cl.self (arena.ObjRef)
	sqrtIdx     uint32     // staticNative idx for math.sqrt (0 if unregistered)
	absIdx      uint32     // staticNative idx for math.abs (0 if unregistered)
	floorIdx    uint32     // staticNative idx for math.floor (0 if unregistered)
	maxIdx      uint32     // staticNative idx for math.max (0 if unregistered)
	assertIdx   uint32     // State-local descriptor for the original base assert
	setMetaIdx  uint32     // State-local descriptor for the original base setmetatable
	pcallIdx    uint32     // State-local descriptor for the original base pcall
	errorIdx     uint32     // State-local descriptor for the original base error
	noErrStrBits uint64     // fixed "<no error object>" StringValue.bits
	noErrStrTag  uint64     // fixed "<no error object>" StringValue.tag
	strByteIdx  uint32     // State-local descriptor for the original string.byte
	strSubIdx   uint32     // State-local descriptor for the original string.sub
	strCharIdx  uint32     // State-local descriptor for the original string.char
	selectIdx   uint32     // State-local descriptor for the original base select
	toStringIdx uint32     // State-local descriptor for the original base tostring (0 if stringMT has __tostring)
	strMetaRefPtr uintptr  // &s.stringMetaRef (guard against debug.setmetatable("", ...))
	strMetaRef  uint32     // saved s.stringMetaRef
	strMetaShape uint32    // saved stringMT.shapeRef
	strMetaDictGen uint64  // saved stringMT hash dictGen (when hasHash)
	byteStrsPtr uintptr    // &s.singleByteRefs[0] (0 disables inline JIT 1-byte string.sub)
	stateNCCalls   uintptr // &s.nCcalls (for inline JIT pcall)
	nextDictGenPtr uintptr // &s.nextDictGen (monotonic dictGen bump for lHashSetInt)
	twupsPtr       uintptr // &s.twups (for inline JIT th.linkTwups in emitClosure)
	algStatsPtr  uintptr   // &s.jit.algRuntime[0] when AlgTrace is enabled, else 0
	arenaPtr     uintptr   // *arena.Arena (0 disables inline JIT NEWTABLE fast path)
	collectorPtr uintptr   // *arena.Collector
	ledgerPtr   uintptr    // *arena.Ledger
	pageMeta    uintptr    // &s.arena.pageMeta[0]
	rootShapeRef uint32    // s.shapes.rootRef
	optOuterRem int64      // strip-mined outer remaining trip count for Tier-2 counted loops
	optInitRem  int64      // initial remaining trip count when HasNumFloatInit skips materialize on iter-1 deopt
	optVecTmp          uint64 // dedicated 8-byte scratch slot for SIMD vector loops (e.g. AMD64 pair counter save)
	fastRecDepth       uint64  // active shadow self-recursion depth (0..jitFastRecMax)
	fastRecPtr         uintptr // &s.jit.fastRecBuf[0]
	stackEnd           uintptr // &th.stack[len(th.stack)]
	fastRecHighPtr     uintptr // max &th.stack[frameEnd] reached during fastRec (0 when unused)
	helperMatFastRec   uintptr
	optSpill    [32]uint64 // pointer-free scratch spill slots for Tier-2 optimizing loop IR
	optUVCache0 [32]int64  // preheader-cached closed/open int64 upval[0] for small read-only closure arrays
	optUVCache1 [32]int64  // preheader-cached closed/open int64 upval[1] for small read-only closure arrays
	// Advisory only. A body guard miss on an invariant receiver can persist
	// for every subsequent iteration. Avoid repeating the same OSR attempt
	// until FORPREP. A different frame may overwrite this hint or share the
	// same bytecode offset: only the choice of baseline vs guarded code changes.
	blockedFor         int64 // EndPC + 1, zero when no failed loop is remembered
	helperNewTblFour   uintptr
	helperFindUpval    uintptr
	helperAllocClosure uintptr
}

// Compile-time struct field offset constants consumed directly by the ARM64 and AMD64
// JIT code generators so emitted machine code cannot drift from Go struct layouts.
const (
	// jitExecCtx offsets
	jitCtxSize        = int32(unsafe.Sizeof(jitExecCtx{}))
	jitCtxRegs        = int32(unsafe.Offsetof(jitExecCtx{}.regs))
	jitCtxConsts      = int32(unsafe.Offsetof(jitExecCtx{}.consts))
	jitCtxPagePtrs    = int32(unsafe.Offsetof(jitExecCtx{}.pagePtrs))
	jitCtxLargeSpans  = int32(unsafe.Offsetof(jitExecCtx{}.largeSpans))
	jitCtxStack       = int32(unsafe.Offsetof(jitExecCtx{}.stack))
	jitCtxFrames      = int32(unsafe.Offsetof(jitExecCtx{}.frames))
	jitCtxProtos      = int32(unsafe.Offsetof(jitExecCtx{}.protos))
	jitCtxIC          = int32(unsafe.Offsetof(jitExecCtx{}.ic))
	jitCtxClUpvals    = int32(unsafe.Offsetof(jitExecCtx{}.clUpvals))
	jitCtxCurBP       = int32(unsafe.Offsetof(jitExecCtx{}.curBP))
	jitCtxCurCF       = int32(unsafe.Offsetof(jitExecCtx{}.curCF))
	jitCtxCurPCTable  = int32(unsafe.Offsetof(jitExecCtx{}.curPCTable))
	jitCtxTh          = int32(unsafe.Offsetof(jitExecCtx{}.th))
	jitCtxEntryPC     = int32(unsafe.Offsetof(jitExecCtx{}.entryPC))
	jitCtxEpilogue    = int32(unsafe.Offsetof(jitExecCtx{}.epilogue))
	jitCtxHelperRetRestore  = int32(unsafe.Offsetof(jitExecCtx{}.helperRetRestore))
	jitCtxHelperTblSetOOB   = int32(unsafe.Offsetof(jitExecCtx{}.helperTblSetOOB))
	jitCtxHelperMetaIdx     = int32(unsafe.Offsetof(jitExecCtx{}.helperMetaIdx))
	jitCtxHelperMetaNew     = int32(unsafe.Offsetof(jitExecCtx{}.helperMetaNew))
	jitCtxHelperNewTblFour  = int32(unsafe.Offsetof(jitExecCtx{}.helperNewTblFour))
	jitCtxHelperNewTblSmall = int32(unsafe.Offsetof(jitExecCtx{}.helperNewTblSmall))
	jitCtxHelperNewTblBuf   = int32(unsafe.Offsetof(jitExecCtx{}.helperNewTblBuf))
	jitCtxHelperCallSetMeta = int32(unsafe.Offsetof(jitExecCtx{}.helperCallSetMeta))
	jitCtxHelperGetFieldDict = int32(unsafe.Offsetof(jitExecCtx{}.helperGetFieldDict))
	jitCtxHelperFindUpval    = int32(unsafe.Offsetof(jitExecCtx{}.helperFindUpval))
	jitCtxHelperAllocClosure = int32(unsafe.Offsetof(jitExecCtx{}.helperAllocClosure))
	jitCtxHelperMatFastRec   = int32(unsafe.Offsetof(jitExecCtx{}.helperMatFastRec))
	jitCtxStackEnd           = int32(unsafe.Offsetof(jitExecCtx{}.stackEnd))
	jitCtxFastRecPtr         = int32(unsafe.Offsetof(jitExecCtx{}.fastRecPtr))
	jitCtxFastRecDepth       = int32(unsafe.Offsetof(jitExecCtx{}.fastRecDepth))
	jitCtxFastRecHighPtr     = int32(unsafe.Offsetof(jitExecCtx{}.fastRecHighPtr))
	jitCtxJITEntries  = int32(unsafe.Offsetof(jitExecCtx{}.jitEntries))
	jitCtxJITPCTables = int32(unsafe.Offsetof(jitExecCtx{}.jitPCTables))
	jitCtxJITProtoCap = int32(unsafe.Offsetof(jitExecCtx{}.jitProtoCap))
	jitCtxProtoEpoch  = int32(unsafe.Offsetof(jitExecCtx{}.protoEpoch))
	jitCtxPC          = int32(unsafe.Offsetof(jitExecCtx{}.pc))
	jitCtxPoll        = int32(unsafe.Offsetof(jitExecCtx{}.poll))
	jitCtxCI          = int32(unsafe.Offsetof(jitExecCtx{}.ci))
	jitCtxBase        = int32(unsafe.Offsetof(jitExecCtx{}.base))
	jitCtxEntryDepth  = int32(unsafe.Offsetof(jitExecCtx{}.entryDepth))
	jitCtxThSelf      = int32(unsafe.Offsetof(jitExecCtx{}.thSelf))
	jitCtxCurClRef    = int32(unsafe.Offsetof(jitExecCtx{}.curClRef))
	jitCtxSqrtIdx     = int32(unsafe.Offsetof(jitExecCtx{}.sqrtIdx))
	jitCtxAssertIdx   = int32(unsafe.Offsetof(jitExecCtx{}.assertIdx))
	jitCtxSetMetaIdx  = int32(unsafe.Offsetof(jitExecCtx{}.setMetaIdx))
	jitCtxPCallIdx    = int32(unsafe.Offsetof(jitExecCtx{}.pcallIdx))
	jitCtxErrorIdx    = int32(unsafe.Offsetof(jitExecCtx{}.errorIdx))
	jitCtxNoErrStrVal = int32(unsafe.Offsetof(jitExecCtx{}.noErrStrBits))
	jitCtxStrByteIdx     = int32(unsafe.Offsetof(jitExecCtx{}.strByteIdx))
	jitCtxStrSubIdx      = int32(unsafe.Offsetof(jitExecCtx{}.strSubIdx))
	jitCtxStrCharIdx     = int32(unsafe.Offsetof(jitExecCtx{}.strCharIdx))
	jitCtxSelectIdx      = int32(unsafe.Offsetof(jitExecCtx{}.selectIdx))
	jitCtxToStringIdx    = int32(unsafe.Offsetof(jitExecCtx{}.toStringIdx))
	jitCtxStrMetaRefPtr  = int32(unsafe.Offsetof(jitExecCtx{}.strMetaRefPtr))
	jitCtxStrMetaRef     = int32(unsafe.Offsetof(jitExecCtx{}.strMetaRef))
	jitCtxStrMetaShape   = int32(unsafe.Offsetof(jitExecCtx{}.strMetaShape))
	jitCtxStrMetaDictGen = int32(unsafe.Offsetof(jitExecCtx{}.strMetaDictGen))
	jitCtxByteStrsPtr    = int32(unsafe.Offsetof(jitExecCtx{}.byteStrsPtr))
	jitCtxStateNCCalls   = int32(unsafe.Offsetof(jitExecCtx{}.stateNCCalls))
	jitCtxNextDictGenPtr = int32(unsafe.Offsetof(jitExecCtx{}.nextDictGenPtr))
	jitCtxTwupsPtr       = int32(unsafe.Offsetof(jitExecCtx{}.twupsPtr))
	jitCtxAlgStatsPtr  = int32(unsafe.Offsetof(jitExecCtx{}.algStatsPtr))
	jitCtxAbsIdx      = int32(unsafe.Offsetof(jitExecCtx{}.absIdx))
	jitCtxFloorIdx    = int32(unsafe.Offsetof(jitExecCtx{}.floorIdx))
	jitCtxMaxIdx      = int32(unsafe.Offsetof(jitExecCtx{}.maxIdx))
	jitCtxArenaPtr    = int32(unsafe.Offsetof(jitExecCtx{}.arenaPtr))
	jitCtxCollectorPtr = int32(unsafe.Offsetof(jitExecCtx{}.collectorPtr))
	jitCtxLedgerPtr   = int32(unsafe.Offsetof(jitExecCtx{}.ledgerPtr))
	jitCtxPageMeta    = int32(unsafe.Offsetof(jitExecCtx{}.pageMeta))
	jitCtxRootShapeRef = int32(unsafe.Offsetof(jitExecCtx{}.rootShapeRef))
	jitCtxBlockedFor  = int32(unsafe.Offsetof(jitExecCtx{}.blockedFor))
	jitCtxOptOuterRem = int32(unsafe.Offsetof(jitExecCtx{}.optOuterRem))
	jitCtxOptInitRem  = int32(unsafe.Offsetof(jitExecCtx{}.optInitRem))
	jitCtxOptVecTmp   = int32(unsafe.Offsetof(jitExecCtx{}.optVecTmp))
	jitCtxOptSpill    = int32(unsafe.Offsetof(jitExecCtx{}.optSpill))
	jitCtxOptUVCache0 = int32(unsafe.Offsetof(jitExecCtx{}.optUVCache0))
	jitCtxOptUVCache1 = int32(unsafe.Offsetof(jitExecCtx{}.optUVCache1))

	// Value layout
	jitValSize = int32(unsafe.Sizeof(Value{}))
	jitValBits = int32(unsafe.Offsetof(Value{}.bits))
	jitValTag  = int32(unsafe.Offsetof(Value{}.tag))

	// Table layout
	jitTblSize        = int32(unsafe.Sizeof(Table{}))
	jitTblMark        = int32(unsafe.Offsetof(Table{}.hdr) + unsafe.Offsetof(arena.GCHeader{}.Mark))
	jitTblFlags       = int32(unsafe.Offsetof(Table{}.hdr) + unsafe.Offsetof(arena.GCHeader{}.Flags))
	jitTblSelf        = int32(unsafe.Offsetof(Table{}.self))
	jitTblShapeRef    = int32(unsafe.Offsetof(Table{}.shapeRef))
	jitTblMetaRef     = int32(unsafe.Offsetof(Table{}.metaRef))
	jitTblArrRef      = int32(unsafe.Offsetof(Table{}.arrRef))
	jitTblStorageRef  = int32(unsafe.Offsetof(Table{}.storageRef))
	jitTblArrLen      = int32(unsafe.Offsetof(Table{}.arrLen))
	jitTblArrCap      = int32(unsafe.Offsetof(Table{}.arrCap))
	jitTblSlotsLen    = int32(unsafe.Offsetof(Table{}.slotsLen))
	jitTblSlotsCap    = int32(unsafe.Offsetof(Table{}.slotsCap))
	jitTblArrKind     = int32(unsafe.Offsetof(Table{}.arrKind))
	jitTblTMFlags     = int32(unsafe.Offsetof(Table{}.tmFlags))
	jitTblInlineSlots = int32(unsafe.Offsetof(Table{}.inlineSlots))

	// tableHash & hashNode layout
	jitThashNodesRef = int32(unsafe.Offsetof(tableHash{}.nodesRef))
	jitThashLastfree = int32(unsafe.Offsetof(tableHash{}.lastfree))
	jitThashDictGen  = int32(unsafe.Offsetof(tableHash{}.dictGen))
	jitThashLsize    = int32(unsafe.Offsetof(tableHash{}.lsize))
	jitHNodeSize     = int32(unsafe.Sizeof(hashNode{}))
	jitHNodeKey      = int32(unsafe.Offsetof(hashNode{}.key))
	jitHNodeVal      = int32(unsafe.Offsetof(hashNode{}.val))
	jitHNodeNext     = int32(unsafe.Offsetof(hashNode{}.next))

	// Shape layout for polymorphic GETFIELD/SETFIELD chain walks
	jitShapeFlags     = int32(unsafe.Offsetof(Shape{}.hdr) + unsafe.Offsetof(arena.GCHeader{}.Flags))
	jitShapeKeyVal    = int32(unsafe.Offsetof(Shape{}.keyVal))
	jitShapeParentRef = int32(unsafe.Offsetof(Shape{}.parentRef))
	jitShapeMetaRef   = int32(unsafe.Offsetof(Shape{}.metaRef))
	jitShapeIndexRef  = int32(unsafe.Offsetof(Shape{}.indexRef))
	jitShapeSlot      = int32(unsafe.Offsetof(Shape{}.slot))
	jitShapeLength    = int32(unsafe.Offsetof(Shape{}.length))

	// Mode tags packed into helperGetFieldDict's RDI/X3 argument (constIdx < 65536).
	jitDictOpSetFieldWalk  = 1 << 16
	jitDictOpGrowSlots2To4 = 1 << 17
	jitDictOpGetTblHashInt = 1 << 18
	jitDictOpBarrierBack   = 1 << 19

	// LuaString layout for dict/hash GETFIELD
	jitStrHash            = int32(unsafe.Offsetof(LuaString{}.Hash))
	jitStrSelf            = int32(unsafe.Offsetof(LuaString{}.self))
	jitStrFlagUnhashedBit = 7
	jitKindShortStr       = gcKindShortStr

	// Closure layout
	jitClSize                  = int32(unsafe.Sizeof(Closure{}))
	jitClSelf                  = int32(unsafe.Offsetof(Closure{}.self))
	jitClProtoRef              = int32(unsafe.Offsetof(Closure{}.protoRef))
	jitClUpvalsRef             = int32(unsafe.Offsetof(Closure{}.upvalsRef))
	jitClProtoIdx              = int32(unsafe.Offsetof(Closure{}.protoIdx))
	jitClNUpvals               = int32(unsafe.Offsetof(Closure{}.nUpvals))
	jitClInlineUpvalsOff       = int32(closureHeaderSize)
	jitClInlineUpvalsWordDelta = uint32(closureHeaderSize / arena.Align)
	jitClosureInlineRefs       = closureInlineRefs

	// Upvalue layout
	jitUvSize     = int32(unsafe.Sizeof(Upvalue{}))
	jitUvMark     = int32(unsafe.Offsetof(Upvalue{}.hdr) + unsafe.Offsetof(arena.GCHeader{}.Mark))
	jitUvSelf     = int32(unsafe.Offsetof(Upvalue{}.self))
	jitUvOwnerRef = int32(unsafe.Offsetof(Upvalue{}.ownerRef))
	jitUvClosed   = int32(unsafe.Offsetof(Upvalue{}.closed))
	jitUvID       = int32(unsafe.Offsetof(Upvalue{}.id))
	jitUvStackIdx = int32(unsafe.Offsetof(Upvalue{}.stackIdx))

	// ArenaProto layout
	jitAPProtoIdx = int32(unsafe.Offsetof(ArenaProto{}.protoIdx))

	// ICEntry & polyEntry layout
	jitICSize        = int32(unsafe.Sizeof(ICEntry{}))
	jitICVal         = int32(unsafe.Offsetof(ICEntry{}.val))
	jitICEpoch       = int32(unsafe.Offsetof(ICEntry{}.epoch))
	jitICShapeRef    = int32(unsafe.Offsetof(ICEntry{}.shapeRef))
	jitICTargetShape = int32(unsafe.Offsetof(ICEntry{}.targetShapeRef))
	jitICHolderRef   = int32(unsafe.Offsetof(ICEntry{}.holderRef))
	jitICPolyRef     = int32(unsafe.Offsetof(ICEntry{}.polyRef))
	jitICSlot        = int32(unsafe.Offsetof(ICEntry{}.slot))
	jitICKind        = int32(unsafe.Offsetof(ICEntry{}.kind))
	jitICNoMeta      = int32(unsafe.Offsetof(ICEntry{}.noMeta))
	jitICProtoAbsent = int32(unsafe.Offsetof(ICEntry{}.protoAbsent))
	jitICPolyCount   = int32(unsafe.Offsetof(ICEntry{}.polyCount))

	jitPolySize        = int32(unsafe.Sizeof(polyEntry{}))
	jitPolyVal         = int32(unsafe.Offsetof(polyEntry{}.val))
	jitPolyEpoch       = int32(unsafe.Offsetof(polyEntry{}.epoch))
	jitPolyShapeRef    = int32(unsafe.Offsetof(polyEntry{}.shapeRef))
	jitPolyTargetShape = int32(unsafe.Offsetof(polyEntry{}.targetShapeRef))
	jitPolySlot        = int32(unsafe.Offsetof(polyEntry{}.slot))
	jitPolyKind        = int32(unsafe.Offsetof(polyEntry{}.kind))
	jitPolyNoMeta      = int32(unsafe.Offsetof(polyEntry{}.noMeta))
	jitPolyProtoAbsent = int32(unsafe.Offsetof(polyEntry{}.protoAbsent))

	// boundProto layout
	jitBPConsts    = int32(unsafe.Offsetof(boundProto{}.consts))
	jitBPIC        = int32(unsafe.Offsetof(boundProto{}.ic))
	jitBPSub       = int32(unsafe.Offsetof(boundProto{}.sub))
	jitBPNumParams = int32(unsafe.Offsetof(boundProto{}.numParams))
	jitBPMaxStack  = int32(unsafe.Offsetof(boundProto{}.maxStack))
	jitBPIsVararg  = int32(unsafe.Offsetof(boundProto{}.isVararg))

	// callFrame layout
	jitCFSize           = int32(unsafe.Sizeof(callFrame{}))
	jitCFKind           = int32(unsafe.Offsetof(callFrame{}.kind))
	jitCFCallDepthSlots = int32(unsafe.Offsetof(callFrame{}.callDepthSlots))
	jitCFCallDepthGen   = int32(unsafe.Offsetof(callFrame{}.callDepthGen))
	jitCFClRef          = int32(unsafe.Offsetof(callFrame{}.clRef))
	jitCFVarargTabRef   = int32(unsafe.Offsetof(callFrame{}.varargTabRef))
	jitCFBase           = int32(unsafe.Offsetof(callFrame{}.base))
	jitCFFuncIdx        = int32(unsafe.Offsetof(callFrame{}.funcIdx))
	jitCFPC             = int32(unsafe.Offsetof(callFrame{}.pc))
	jitCFNResults       = int32(unsafe.Offsetof(callFrame{}.nresults))
	jitCFNExtraArgs     = int32(unsafe.Offsetof(callFrame{}.nextraargs))
	jitCFNativeFn       = int32(unsafe.Offsetof(callFrame{}.nativeFn))
	jitCFFinish         = int32(unsafe.Offsetof(callFrame{}.finish))
	jitCFFinishReg      = int32(unsafe.Offsetof(callFrame{}.finishReg))
	jitCFFinishFlag     = int32(unsafe.Offsetof(callFrame{}.finishFlag))
	jitCFFinishDepthSlots = int32(unsafe.Offsetof(callFrame{}.finishCallDepthSlots))
	jitCFOldTop         = int32(unsafe.Offsetof(callFrame{}.oldTop))
	jitFinishSetReg     = uint8(finishSetReg)
	jitFinishSetDrop    = uint8(finishSetDrop)
	jitCFTopProtected   = int32(unsafe.Offsetof(callFrame{}.topProtected))
	jitCFPrevErrFunc    = int32(unsafe.Offsetof(callFrame{}.prevErrFuncSlot))
	jitCFDirty          = int32(unsafe.Offsetof(callFrame{}.dirty))
	jitCFIsTailCall     = int32(unsafe.Offsetof(callFrame{}.isTailCall))
	jitCFExtraArgs      = int32(unsafe.Offsetof(callFrame{}.extraArgs))
	jitCFOldPC          = int32(unsafe.Offsetof(callFrame{}.oldPC))

	// Thread layout
	jitThOpenUpval          = int32(unsafe.Offsetof(Thread{}.openUpval))
	jitThTwups              = int32(unsafe.Offsetof(Thread{}.twups))
	jitThTBCList            = int32(unsafe.Offsetof(Thread{}.tbclist))
	jitThTopScopeID         = int32(unsafe.Offsetof(Thread{}.topScopeID))
	jitThErrFuncSlot        = int32(unsafe.Offsetof(Thread{}.errFuncSlot))
	jitThCallDepthGen       = int32(unsafe.Offsetof(Thread{}.callDepthGen))
	jitThCallDepthHeldCount = int32(unsafe.Offsetof(Thread{}.callDepthHeldCount))
	jitThSelf               = int32(unsafe.Offsetof(Thread{}.self))
	jitThStackLen   = int32(unsafe.Offsetof(Thread{}.stackLen))
	jitThTop        = int32(unsafe.Offsetof(Thread{}.top))
	jitThHighStack  = int32(unsafe.Offsetof(Thread{}.highStack))
	jitThFramesCap  = int32(unsafe.Offsetof(Thread{}.framesCap))
	jitThNFrame     = int32(unsafe.Offsetof(Thread{}.nframe))
	jitThHighFrames = int32(unsafe.Offsetof(Thread{}.highFrames))

	// LuaString layout
	jitStrKind         = int32(unsafe.Offsetof(LuaString{}.hdr) + unsafe.Offsetof(arena.GCHeader{}.Kind))
	jitStrFlags        = int32(unsafe.Offsetof(LuaString{}.hdr) + unsafe.Offsetof(arena.GCHeader{}.Flags))
	jitStrLen          = int32(unsafe.Offsetof(LuaString{}.Len))
	jitStrHeaderSize   = int32(luaStringHeaderSize)
	jitStrFlagExternal = strFlagExternal

	// Arena ObjRef, Table flag & slab constants (derived from canonical package constants)
	jitArenaWordBits     = arena.WordBits
	jitArenaWordMask     = arena.WordMask
	jitArenaAlignShift   = arena.AlignShift
	jitArenaLargeBit     = arena.LargeBit
	jitMarkBlackBit      = arena.MarkBlackBit
	jitMarkColorMask     = int32(arena.MarkColorMask)
	jitMarkWhiteBits     = int32(arena.MarkWhiteBits)
	jitAgeShift          = arena.AgeShift
	jitAgeMask           = int32(arena.AgeMask)
	jitAgeSurvival       = arena.AgeSurvival
	jitAgeTouched1       = arena.AgeTouched1
	jitAgeTouched2       = arena.AgeTouched2
	jitTblFlagIsProtoBit       = tblFlagIsProtoBit
	jitTblFlagMayHaveNilBit    = tblFlagMayHaveNilBit
	jitTblFlagHashBit          = tblFlagHasHashBit
	jitTblFlagIndexProxyBit    = 4
	jitTblFlagProxyPoisonedBit = 5
	jitTblExtraFlags           = int32(unsafe.Offsetof(Table{}.extraFlags))
	jitTblExtraAutoSpecBit     = tblExtraAutoSpecBit
	jitTblExtraVirtualProxyBit = tblExtraVirtualProxyBit
	jitTblExtraInlineArrBit    = tblExtraInlineArrBit
	jitTblInlineSlotsWords     = int32(inlineSlotsWordOff)
	jitTMNewIndexBit           = uint8(TMNewIndex)
	jitTMEqBit                 = uint8(TMEq)
	jitFramePCall              = uint8(framePCall)
	jitMaxCCalls               = maxCCalls
	jitSliceHeaderSize         = int32(unsafe.Sizeof([]byte(nil)))
)

// Compile-time invariants required by JIT code generation.
const (
	_ = uint(jitValSize - 16)
	_ = uint(16 - jitValSize)
	_ = uint(jitValBits - 0)
	_ = uint(jitValTag - 8)
	_ = uint(tagInt - 0)
	_ = uint(tagFloat - 1)
	_ = uint(arena.PageSize - (1 << arena.PageShift))
	_ = uint((1 << arena.PageShift) - arena.PageSize)
	_ = uint(arena.Align - (1 << jitArenaAlignShift))
	_ = uint((1 << jitArenaAlignShift) - arena.Align)
	_ = uint(arena.MarkBlack - (1 << jitMarkBlackBit))
	_ = uint((1 << jitMarkBlackBit) - arena.MarkBlack)
	_ = uint(tblFlagIsProto - (1 << jitTblFlagIsProtoBit))
	_ = uint((1 << jitTblFlagIsProtoBit) - tblFlagIsProto)
	_ = uint(tblFlagMayHaveNil - (1 << jitTblFlagMayHaveNilBit))
	_ = uint((1 << jitTblFlagMayHaveNilBit) - tblFlagMayHaveNil)
	_ = uint(tblFlagIndexProxy - (1 << jitTblFlagIndexProxyBit))
	_ = uint((1 << jitTblFlagIndexProxyBit) - tblFlagIndexProxy)
	_ = uint(tblFlagProxyPoisoned - (1 << jitTblFlagProxyPoisonedBit))
	_ = uint((1 << jitTblFlagProxyPoisonedBit) - tblFlagProxyPoisoned)
	_ = uint(jitTblExtraFlags - (jitTblArrCap + 4))
	_ = uint((jitTblArrCap + 4) - jitTblExtraFlags)
	_ = uint(jitSliceHeaderSize - 24)
	_ = uint(24 - jitSliceHeaderSize)
	_ = uint(-(jitCtxSize % 8))
	_ = uint(-(jitCFSize % 8))
)

// SETFIELD shares stores across primary and polymorphic hits. The prefix
// is addressed from the entry and the trailing flags relative to slot.
var (
	_ [jitICEpoch]byte                   = [jitPolyEpoch]byte{}
	_ [jitICTargetShape]byte             = [jitPolyTargetShape]byte{}
	_ [jitICKind - jitICSlot]byte        = [jitPolyKind - jitPolySlot]byte{}
	_ [jitICNoMeta - jitICSlot]byte      = [jitPolyNoMeta - jitPolySlot]byte{}
	_ [jitICProtoAbsent - jitICSlot]byte = [jitPolyProtoAbsent - jitPolySlot]byte{}
)
