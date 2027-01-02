// Package ir implements a lightweight typed SSA loop optimizer, loop-invariant
// code motion (LICM), bounds-check elimination (BCE), 2-wide SIMD auto-vectorizer,
// and linear-scan register allocator for MoeLua's native JIT backend.
package ir

import (
	"fmt"
	"math/bits"

	"github.com/yuchanns/moelua/bytecode"
)

// Type identifies the unboxed / guarded machine type of an SSA value.
type Type uint8

const (
	TUnknown    Type = iota
	TInt             // unboxed 64-bit signed int64 in GPR
	TFloat           // unboxed IEEE-754 float64 in FP/XMM register
	TBool            // unboxed 0/1 boolean in GPR
	TTable           // resolved non-null *Table pointer in GPR
	TArrInt          // hoisted (*Table -> arrBase, arrLen) for arrInt
	TArrFloat        // hoisted (*Table -> arrBase, arrLen) for arrFloat
	TArrBool         // hoisted (*Table -> arrBase, arrLen) for arrBool
	TArrGeneric      // hoisted (*Table -> arrBase, arrLen) for arrGeneric
	TArrGenericFloat // hoisted (*Table -> arrBase, arrLen) for arrGeneric holding all float64
	TShapeObj        // guarded (*Table, slotsBase) matching a known ShapeRef
	TStr             // unboxed non-external *LuaString pointer in GPR
)

func (t Type) IsArray() bool {
	return t == TArrInt || t == TArrFloat || t == TArrBool || t == TArrGeneric || t == TArrGenericFloat
}
func (t Type) IsFPReg() bool { return t == TFloat }

// ArrKind constants matching vm.arrKind (kept decoupled from vm to avoid import cycles).
const (
	ArrKindEmpty   uint8 = 0
	ArrKindInt     uint8 = 1
	ArrKindFloat   uint8 = 2
	ArrKindBool    uint8 = 3
	ArrKindGeneric uint8 = 4
)

func (t Type) ExpectedArrKind() uint8 {
	switch t {
	case TArrInt:
		return ArrKindInt
	case TArrFloat:
		return ArrKindFloat
	case TArrBool:
		return ArrKindBool
	case TArrGeneric, TArrGenericFloat:
		return ArrKindGeneric
	default:
		return ArrKindEmpty
	}
}

func (t Type) ElemType() Type {
	switch t {
	case TArrInt:
		return TInt
	case TArrFloat, TArrGenericFloat:
		return TFloat
	case TArrBool:
		return TBool
	default:
		return TUnknown
	}
}

// ValID uniquely identifies an SSA instruction result within a LoopRegion.
type ValID int32

const NoVal ValID = -1

// Op identifies a typed SSA IR operation.
type Op uint8

const (
	OpNop Op = iota

	// Preheader constants, unboxing, guards, and hoisting (failure branches cleanly to baseline entry).
	OpConstInt       // ImmI = int64
	OpConstFloat     // ImmF = float64 (bits in ImmU)
	OpConstBool      // ImmI = 0 or 1
	OpUnboxInt       // Slot = Lua reg; guard tag == tagInt
	OpUnboxFloat     // Slot = Lua reg; guard tag == tagFloat
	OpUnboxNumFloat  // Slot = Lua reg; guard tagFloat OR tagInt->float64 (exact for widening accumulators)
	OpUnboxTable     // Slot = invariant Lua register; guard tagTable and resolve *Table
	OpUnboxBool      // Slot = Lua reg; guard tagFalse/tagTrue -> 0/1
	OpGuardTableArr  // Slot = Lua reg (or UpvalIdx >= 0 if from upval); Type = TArrInt/Float/Bool/Generic; yields arrBase (AuxLen holds arrLen in separate Val)
	OpLoadArrLen     // Args[0] = OpGuardTableArr ValID; yields arrLen (TInt)
	OpLenTable       // Slot = Lua reg (or Args[0] = TTable); guards tagTable, metaRef==0, !(hasHash|mayHaveNil); yields exact arrLen (TInt)
	OpGuardRange     // Args[0] = arrVal, Args[1] = baseOff (NoVal if 0); ImmI = minDelta, ImmI2 = maxDelta (proven safe for entire counted loop!)
	OpGuardMaskBound // Args[0] = arrVal; ImmI = maxMask; guards arrLen > maxMask in preheader!
	OpGuardUpvalInt  // AuxIdx = upval idx; guard tagInt
	OpGuardUpvalFlt  // AuxIdx = upval idx; guard tagFloat or int->float
	OpGuardUpvalSqrt // AuxIdx = upval idx; guard staticNative == sqrtIdx
	OpGuardUpvalAbs  // AuxIdx = upval idx; guard staticNative == absIdx
	OpGuardRegSqrt   // Slot = Lua reg; guard staticNative == sqrtIdx
	OpGuardRegAbs    // Slot = Lua reg; guard staticNative == absIdx
	OpGuardCalleePro       // Slot or UpvalIdx; guard tagClosure && cl.protoIdx == AuxU32 (for leaf inlining); yields *Closure if needed
	OpGuardCalleeClosedInt // Args[0] = callee *Closure, AuxIdx = uvIdx; guard closed tagInt; yields *Upvalue
	OpGuardCalleeUpvalArr     // Args[0] = callee *Closure, AuxIdx = uvIdx; Type = TArrInt/TArrFloat/TArrGenericFloat; yields arrBase (Len in LenLoc)
	OpGuardArrMinLen          // Args[0] = arrVal, ImmI = minLen; guards arrLen >= ImmI
	OpGuardArrGenericAllFloat // Args[0] = arrVal, ImmI = minLen; guards arrLen >= ImmI and slots 0..ImmI-1 are all tagFloat
	OpGuardArrUniformShape    // Args[0] = arrVal, AuxU32 = shapeRef, ImmU = slotMask, ImmI = modeFlags (bit0=needNoMeta, bit1=allInt), ImmI2 = maxLen (0 = unbounded)
	OpGuardArrUniformClosure  // Args[0] = arrVal, AuxU32 = protoIdx, AuxIdx = numUVs (1..2), ImmU = touchedMask, ImmI2 = maxLen (32); caches closed/open int upvals in ctx.optUVCache{0,1}
	OpGuardIntLELen           // Args[0] = arrVal, Args[1] = hiVal; guards uint64(hiVal) <= uint64(arrLen)
	OpGuardIntRange           // Args[0] = *Upvalue (from OpGuardCalleeClosedInt), ImmI = min, ImmI2 = max; guards min <= closed.int <= max
	OpGuardProtoEpoch         // ImmU = expected s.protoEpoch (for metatable-backed method inlining)
	OpGuardSelfShape          // AuxIdx = selfICSlot, AuxU32 = MethodProtoIdx, ImmI+ImmU = up to 4 packed (constIdx+1, slot) checks; yields live shapeRef (TInt)
	OpGuardICCalleeAbs        // AuxIdx = icSlot, AuxU32 = MethodProtoIdx, ImmI = absUpvalIdx, ImmI2 = shapeRef
	OpGuardInnerPoll          // Args[0] = lo, Args[1] = hi; ImmI = 1 to deopt on lo > hi; charges pollReg by hi-lo+1
	OpGuardDynamicRange       // Args[0] = arrVal, Args[1] = lo, Args[2] = hi; guards 1 <= lo <= arrLen && 1 <= hi <= arrLen
	OpGuardDynamicRangeLen    // Args[0] = arrLen (TInt), Args[1] = lo, Args[2] = hi; guards 1 <= lo <= arrLen && 1 <= hi <= arrLen
	OpGuardNotAlias           // Args[0] = arrBaseA, Args[1] = arrBaseB; deopts if equal (same backing slice)
	OpLoopIdx                 // Initial value of loop induction variable (R[forBase+2])
	OpLoopStep                // Loop step (R[forBase+1])
	OpLoopCnt                 // Initial remaining count (R[forBase])

	// Loop-body virtual register access (for mutable loop-carried slots).
	OpGetVar         // AuxIdx = index into LoopRegion.Vars
	OpSetVar         // AuxIdx = index into LoopRegion.Vars, Args[0] = new value
	OpLoadClosedInt  // Args[0] = *Upvalue (from OpGuardCalleeClosedInt); loads closed int64
	OpStoreClosedInt // Args[0] = *Upvalue (from OpGuardCalleeClosedInt), Args[1] = TInt val; stores closed int64
	OpSelectI        // Args[0] = TBool cond, Args[1] = trueVal (TInt/TBool), Args[2] = falseVal (TInt/TBool)
	OpSelectF        // Args[0] = TBool cond, Args[1] = trueVal (TFloat), Args[2] = falseVal (TFloat)

	// Integer arithmetic & bitwise (unboxed 64-bit, exact Lua 5.5 semantics).
	OpAddI
	OpSubI
	OpMulI
	OpIDivI // Lua floor division (deopts on divisor == 0)
	OpModI  // Lua floor modulo (deopts on divisor == 0)
	OpNegI
	OpBNotI
	OpAndI
	OpOrI
	OpXorI
	OpShlI // Lua shift semantics (negative shifts reverse, |s|>=64 -> 0)
	OpShrI
	OpSarI    // Arithmetic right shift by ImmI (0..63), exact Lua 5.5 floor div by 2^ImmI
	OpAddIImm // Args[0] + ImmI
	OpIntToFloat

	// Float64 arithmetic & intrinsics (strict IEEE-754, non-FMA for bit-exact parity).
	OpAddF
	OpSubF
	OpMulF
	OpDivF
	OpNegF
	OpSqrtF
	OpAbsF
	OpAbsI

	// Comparisons (produce TBool 0/1 or drive TermCondBr).
	OpCmpI // Cond in AuxCond; Args[0], Args[1]
	OpCmpF // Cond in AuxCond; Args[0], Args[1] (NaN-safe!)
	OpNotB // !Args[0]

	// Unboxed array loads & stores.
	// When BCE == true, preheader OpGuardRange already proved 1 <= idx <= arrLen -> ZERO bounds check!
	// When BCE == false, emitter checks uint64(idx-1) < arrLen and deopts on OOB.
	OpLoadArrInt          // Args[0] = arrVal, Args[1] = 1-based idx (TInt)
	OpLoadArrFloat        // Args[0] = arrVal, Args[1] = 1-based idx (TInt)
	OpLoadArrGenericFloat // Args[0] = arrGenericFloatVal, Args[1] = 1-based idx (TInt); 16B stride
	OpLoadArrBool         // Args[0] = arrVal, Args[1] = 1-based idx (TInt)
	OpLoadArrTable        // Args[0] = arrGenericVal, Args[1] = 1-based idx (TInt); guard elem tag == tagTable -> *Table
	OpLoadArrClosure      // Args[0] = arrGenericVal, Args[1] = 1-based idx (TInt); AuxU32 = protoIdx; guard elem tag == tagClosure && cl.protoIdx == AuxU32 -> *Closure (TInt)
	OpLoadUniformClosureUV // Args[0] = arrGenericVal, Args[1] = 1-based idx (TInt); AuxIdx = uvIdx (0 or 1); loads preheader-cached int64 upval from ctx.optUVCache{0,1}[idx-1]
	OpStoreArrInt         // Args[0] = arrVal, Args[1] = 1-based idx, Args[2] = val (TInt)
	OpStoreArrFlt         // Args[0] = arrVal, Args[1] = 1-based idx, Args[2] = val (TFloat)
	OpStoreArrGenericFlt  // Args[0] = arrGenericFloatVal, Args[1] = 1-based idx, Args[2] = val (TFloat); 16B stride
	OpStoreArrBool        // Args[0] = arrVal, Args[1] = 1-based idx, Args[2] = val (TBool)
	OpStoreArrTable       // Args[0] = arrGenericVal, Args[1] = 1-based idx (TInt), Args[2] = TTable; Slot = dest table reg (for BarrierBack)

	// Guarded loop-local small inline-slot record allocation (1..2 scalar fields).
	OpGuardICAddChain // AuxIdx = setFieldPC0; ImmI = setFieldPC1 (-1 if 1 field); guards icAddSlot chain -> finalShapeRef (TInt)
	OpNewTableSmall   // Args[0] = finalShapeRef (TInt), Args[1] = field0, Args[2] = field1 (or NoVal); AuxIdx = nFields|(t0<<4)|(t1<<8); yields TTable

	// Shape-guarded object field access (e.g. NBody bj.x / bj.vx with CSE across all 7 fields!).
	OpGuardShape     // Args[0] = TTable (*Table); AuxU32 = expected shapeRef; yields slotsBase pointer (TShapeObj)
	OpGuardShapeDyn  // Args[0] = TTable (*Table), Args[1] = live shapeRef (TInt from OpGuardSelfShape); ImmI = 1 if needs metaRef==0; yields slotsBase pointer (TShapeObj)
	OpCmpShapeDyn    // Args[0] = TTable (*Table), Args[1] = live shapeRef (TInt); yields TBool (1 iff tbl.shapeRef == shapeRef && !tbl.isProto())
	OpLoadSlotFloat      // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; guard tagFloat
	OpLoadSlotNumFloat   // Args[0] = TShapeObj (slotsBase), opt Args[1] = TTable (poly fallback); AuxIdx = slotIdx; ImmI2 = keyConstIdx+1; widen tagInt->float64
	OpGuardMetaIndexLeaf   // Args[0] = TTable; AuxU32 = shapeRef; AuxIdx = icSlot; ImmI = slot (-1 absent, >=0 tagNil); ImmI2 = protoIdx; ImmU = constBits; yields TFloat/TInt
	OpLoadProtoField       // Args[0] = TTable; AuxIdx = icSlot; ImmI = allowIntWiden (1 for numFloat); ImmI2 = keyConstIdx+1; guards icProtoVal or unpoisoned metaProxy walk -> TFloat/TInt
	OpGuardMetaNewIndexInc // Args[0] = TTable, opt Args[1] = TFloat/TInt (own-slot store when slot>=0 && !=tagNil); AuxU32 = shapeRef; AuxIdx = icSlot; ImmI = slot; ImmI2 = protoIdx; ImmU = uint64(delta)
	OpLoadSlotInt    // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; guard tagInt
	OpLoadSlotTable  // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; guard tagTable -> *Table
	OpGuardValArr    // Args[0] = TTable (*Table); Type = TArrInt/Float/Bool/Generic; yields arrBase (Len in LenLoc)
	OpGuardSlotTag       // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; guard tag == tagFloat (TFloat) or tagInt (TInt)
	OpGuardSlotCalleePro // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; AuxU32 = expected protoIdx (deopt on miss)
	OpStoreSlotFloat     // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; Args[1] = TFloat (0 GC barrier!)
	OpStoreSlotInt   // Args[0] = TShapeObj (slotsBase); AuxIdx = slotIdx; Args[1] = TInt (0 GC barrier!)

	// Guarded static builtins for string.byte/sub and pure pcall inlining.
	OpGuardRegStrByte   // Slot = Lua reg; guard == staticNative(strByteIdx)
	OpGuardUpvalStrByte // UpvalIdx = upval idx; guard == staticNative(strByteIdx)
	OpGuardRegStrSub    // Slot = Lua reg; guard == staticNative(strSubIdx)
	OpGuardUpvalStrSub  // UpvalIdx = upval idx; guard == staticNative(strSubIdx)
	OpGuardRegPCall     // Slot = Lua reg; guard == staticNative(pcallIdx)
	OpGuardUpvalPCall   // UpvalIdx = upval idx; guard == staticNative(pcallIdx)
	OpGuardTabUpPCall        // UpvalIdx = _ENV uv idx; AuxIdx = icSlot; guard icEnvSlot -> staticNative(pcallIdx)
	OpGuardRegError          // Slot = Lua reg; guard == staticNative(errorIdx)
	OpGuardUpvalError        // UpvalIdx = upval idx; guard == staticNative(errorIdx)
	OpGuardCalleeUpvalError  // Args[0] = callee *Closure, AuxIdx = uvIdx, ImmI = openCallerSlot (-1 if closed/outer); guard == staticNative(errorIdx)
	OpGuardCalleeTabUpError  // Args[0] = callee *Closure, UpvalIdx = uvIdx, AuxIdx = envNodeSlot, AuxU32 = keyStrRef, ImmI = openCallerSlot; guard _ENV[key] == staticNative(errorIdx)

	// Unboxed non-external string access (zero-alloc byte loads & fused byte(sub(s,k,k))).
	OpUnboxStr    // Slot = Lua reg (or UpvalIdx >= 0 if from upval); guard tagString && !external -> *LuaString (TStr)
	OpGuardStrLen // Args[0] = TStr; ImmI = minLen; deopt if s.Len < minLen
	OpLoadStrByte // Args[0] = TStr; Args[1] = 1-based TInt idx; yields TInt byte (0..255). BCE skips bounds check; !BCE handles negative idx & deopts OOB.
)

// CmpCond identifies an integer or floating-point comparison predicate.
type CmpCond uint8

const (
	CmpEQ CmpCond = iota
	CmpNE
	CmpLT
	CmpLE
	CmpGT
	CmpGE
)

func (c CmpCond) Invert() CmpCond {
	switch c {
	case CmpEQ:
		return CmpNE
	case CmpNE:
		return CmpEQ
	case CmpLT:
		return CmpGE
	case CmpLE:
		return CmpGT
	case CmpGT:
		return CmpLE
	case CmpGE:
		return CmpLT
	default:
		return c
	}
}

// OpGuardDynamicRange and OpGuardDynamicRangeLen carry these proofs in
// ImmI. Zero retains the general two-endpoint check for shifted spans.
const (
	RangeOrdered  int64 = 1 // lo <= hi on entry
	RangePositive int64 = 2 // 1 <= lo <= hi after a dominating guard
)

// Inst is one SSA instruction in the preheader or a loop body block.
type Inst struct {
	ID       ValID
	Op       Op
	Type     Type
	Args     [3]ValID
	NumArgs  uint8
	Slot     uint8   // Lua register slot (for Unbox/Guard ops)
	UpvalIdx int16   // >= 0 when sourced from closure upvalue instead of Lua reg
	AuxIdx   int32   // Var index, slot index, or upval index
	AuxU32   uint32  // Expected shapeRef or protoIdx
	AuxCond  CmpCond // Comparison condition
	ImmI     int64   // Integer immediate or minDelta
	ImmI2    int64   // Secondary immediate (maxDelta)
	ImmU     uint64  // Float64 bit pattern for OpConstFloat
	BCE      bool    // Bounds-check eliminated by preheader OpGuardRange
	Dead     bool    // Eliminated by DCE
	DeoptPC  int     // Bytecode PC to resume at in baseline on mid-loop guard failure
}

// LoopVar describes a mutable Lua register carried across loop iterations or blocks.
type LoopVar struct {
	Slot          uint8 // Lua register slot
	Type          Type  // TInt, TFloat, or TBool
	InitVal       ValID // Preheader SSA value initializing this var
	LiveOut       bool  // Must be written back to regs[Slot] on loop exit
	Written       bool  // Written inside the loop body
	AcceptIntInit bool  // For TFloat accumulators initialized to int 0 (e.g. local sum = 0)
	ZeroInit      bool  // True when written-before-read and initialized with synthetic 0 instead of unboxing regs[Slot]
	IsForIdx      bool  // True for R[forBase+2] loop induction variable
	Synthetic     bool  // True for internal IR-only carried values (e.g. inner row array base/len); never materialized to Lua regs
	IsClosedUV    bool  // True for a promoted closed/open tagInt upvalue scalar LoopVar
	ClosedUV      ValID // Preheader OpGuardCalleeClosedInt pointer when IsClosedUV is true
}

// TermKind describes how a loop body basic block terminates.
type TermKind uint8

const (
	TermJump     TermKind = iota // Unconditional jump to Succ[0]
	TermCondBr                   // Branch on CondVal (TBool) or CmpOp: true -> Succ[0], false -> Succ[1]
	TermBackedge                 // End of loop iteration -> advance counter & branch to header or exit
	TermExit                     // Early exit (e.g. break) -> materialize LiveOut & jump to ExitTargetPC
)

// Term is a basic block terminator.
type Term struct {
	Kind         TermKind
	CondVal      ValID  // TBool value for TermCondBr (or NoVal if fused Cmp)
	Succ         [2]int // Target block indices inside LoopRegion.Blocks
	ExitTargetPC int    // Baseline bytecode PC for TermExit
	DeoptPC      int    // Associated bytecode PC
	NeedForIdx   bool   // True when TermExit targets OP_RETURN reading LoopForInt's index var
	PollPC          int   // > 0 when this TermJump edge is an inner-loop backedge polling at PollPC
	PollElided      bool  // true when PollPC is covered by a pre-entry batch poll check
	BatchPollPC     int   // > 0 when entering Succ[0] checks poll > BatchPollCnt (+1) and subtracts it
	BatchPollCnt    ValID // loop counter ValID (hi-lo for counted For, or hi for two-pointer repeat)
	BatchPollLo     ValID // for two-pointer repeat: starting lo ValID (iters = ((hi-lo-1)>>1)+1)
	BatchPollTwoPtr bool  // true when BatchPollCnt/BatchPollLo describe a two-pointer +1/-1 repeat loop
}

// InnerCopyPlan describes a pure single-block counted step-1 BCE array copy loop
// `for i = lo, hi do dst[i] = src[i + SrcOff] end` (SrcOff in {0, 1}) whose
// idx/cnt vars are dead on exit, eligible for 2-wide (16-byte) copy emission.
type InnerCopyPlan struct {
	SrcArr   ValID
	DstArr   ValID
	SrcOff   int64 // 0 or 1
	IdxVar   int
	CntVar   int
	AfterBlk int
}

// Block is a basic block inside a LoopRegion body.
type Block struct {
	ID        int
	StartPC   int
	Insts     []Inst
	Term      Term
	InnerCopy *InnerCopyPlan
}

// LoopKind distinguishes counted numeric for loops from general scalar while/repeat loops.
type LoopKind uint8

const (
	LoopForInt LoopKind = iota
	LoopWhile
)

// AffineIdx represents an index expression `BaseOff + LoopIdx + Delta` (stride +1).
type AffineIdx struct {
	Valid   bool
	BaseOff ValID // NoVal if 0, else loop-invariant TInt ValID
	Delta   int64 // Constant integer delta
}

// AliasCheck requires runtime verification in the preheader that two hoisted arrays do not
// overlap in a loop-carried direction before entering the SIMD vector loop.
type AliasCheck struct {
	DstArr ValID
	DstOff ValID // NoVal if 0
	DstDel int64
	SrcArr ValID
	SrcOff ValID // NoVal if 0
	SrcDel int64
}

// VecSplat broadcasts a loop-invariant scalar ValID (or immediate constant) into a 128-bit vector register.
type VecSplat struct {
	ScalarVal ValID
	IsFloat   bool
	IsConst   bool   // true when ScalarVal is a constant; broadcast directly from ConstBits
	ConstBits uint64 // IEEE-754 bits (float64) or two's-complement bits (int64) when IsConst is true
	VReg      int    // Virtual vector register index
}

// VecPtr tracks a contiguous stride-1 array pointer advanced by 16 bytes per SIMD iteration.
type VecPtr struct {
	ArrVal  ValID
	BaseOff ValID // NoVal if 0
	Delta   int64
	IsFloat bool
	IsWrite bool
	PtrIdx  int // Index into VecPlan.Ptrs
}

// VecOp identifies a 2-wide (128-bit) SIMD instruction in VecPlan.Body.
type VecOp uint8

const (
	VLoadF64 VecOp = iota
	VLoadI64
	VStoreF64
	VStoreI64
	VAddF64
	VSubF64
	VMulF64
	VDivF64
	VNegF64
	VSqrtF64
	VAbsF64
	VAddI64
	VSubI64
	VMulI64
	VI64ToF64
	VAndI64
	VOrI64
	VXorI64
	VAccumF64 // Strict left-to-right ordered scalar accumulation: LoopVar += lane0; LoopVar += lane1
	VAccumI64 // Associative 2-wide int64 vector accumulation: VecAcc += vecVal
)

// VecInst is one 2-wide vector instruction operating on virtual vector registers.
type VecInst struct {
	Op     VecOp
	Dst    int // Destination virtual vector reg (or -1 for stores / VAccumF64)
	Src1   int // Source virtual vector reg (or PtrIdx for VLoad/VStore)
	Src2   int // Second source virtual vector reg (or data vreg for VStore)
	VarIdx int // LoopRegion.Vars index for VAccumF64 / VAccumI64
	AccIdx int // Index into VecPlan.IntAccums for VAccumI64
}

// VecIntAccum binds a 2-wide int64 vector accumulator register to its scalar LoopVar.
type VecIntAccum struct {
	VarIdx int
	VReg   int
}

// VecPlan describes the 2-wide SIMD vector main loop (with scalar optimized tail epilogue)
// generated by the auto-vectorizer for a single-block counted stride-1 loop.
type VecPlan struct {
	Width       int // 2 (128-bit: 2x float64 or 2x int64)
	NumVRegs    int
	UsesInd     bool // true when body uses induction variable vector {idx, idx+1}
	IndVReg     int  // virtual vector reg holding {idx, idx+1}
	IndStepVReg int  // virtual vector reg holding {2, 2}
	HasIntMul   bool // true when body contains VMulI64 (limits Ptrs <= 2 for scratch GPRs)
	HasI64ToF64 bool // true when body contains VI64ToF64 (limits Ptrs <= 2 for scratch GPRs)
	AliasChecks []AliasCheck
	Splats      []VecSplat
	Ptrs        []VecPtr
	IntAccums   []VecIntAccum
	Body        []VecInst
}

// RegAlloc holds linear-scan physical register assignments for a LoopRegion.
// Phys >= 0 is a target physical register index (GPR or FP/SIMD depending on Type);
// Spill >= 0 is a slot index into jitExecCtx.optSpill (0..15).
type RegLoc struct {
	IsFP  bool
	Phys  int8 // physical reg index, or -1 if spilled
	Spill int8 // spill slot 0..15, or -1 if in register
}

// AllocResult stores physical register assignments for every ValID and LoopVar.
type AllocResult struct {
	ValLoc     []RegLoc // indexed by ValID
	VarLoc     []RegLoc // indexed by LoopVar index
	LenLoc     []RegLoc // optional arrLen GPR for OpGuardTableArr values that need dynamic bounds
	UsedSpills int
}

// InnerRowVecKind identifies a vectorized inner-row float64 kernel inside a 2-level nested LoopForInt.
type InnerRowVecKind uint8

const (
	InnerRowVecNone InnerRowVecKind = iota
	InnerRowVecCopy                 // dst[k] = src[k] for k=lo..hi
	InnerRowVecDaxpy                // dst[k] = dst[k] (+/-) scale * src[k] for k=lo..hi
)

// InnerRowVecPlan describes a verified BCE'd, non-aliasing float64 row kernel replacing Block 2.
type InnerRowVecPlan struct {
	Kind      InnerRowVecKind
	Sub       bool // true for dst[k] - scale*src[k], false for dst[k] + scale*src[k]
	DstArrVar int  // LoopVar index holding dst arrBase (TArrFloat)
	SrcArrVar int  // LoopVar index holding src arrBase (TArrFloat)
	ScaleVar  int  // LoopVar index holding scale (TFloat), or -1 if Copy
	IdxVar    int  // LoopVar index holding inner lo (TInt)
	HiVar     int  // LoopVar index holding inner hi (TInt)
}

// InnerGatherDotPlan describes a 4-wide gather dot-product kernel (`sum = sum + vx[col[i]] * val[i]`)
// replacing Block 2 of a 2-level nested LoopForInt (e.g. scimark/SPARSE).
type InnerGatherDotPlan struct {
	SumVar    int   // TFloat LoopVar accumulated with strict left-to-right IEEE-754 order
	IdxVar    int   // innerIdx LoopVar (holds lo at Block 2 entry)
	HiVar     int   // innerHi LoopVar
	ColArrVal ValID // preheader TArrInt (BCE'd in Block 1)
	ValArrVal ValID // preheader TArrFloat (BCE'd in Block 1)
	VxArrVal  ValID // preheader TArrFloat (dynamically bounds-checked via LenLoc[VxArrVal])
}

// InnerRowSORPlan describes the 5-point Jacobi/SOR row stencil kernel
// `v[x] = om4 * ((vp[x] + vn[x]) + (v[x-1] + v[x+1])) + om1 * v[x]`
// replacing Block 2 of a 2-level nested LoopForInt (e.g. scimark/SOR).
type InnerRowSORPlan struct {
	VArrVar  int   // LoopVar index holding v arrBase (TArrFloat, read+written)
	VpArrVar int   // LoopVar index holding vp arrBase (TArrFloat, read-only)
	VnArrVar int   // LoopVar index holding vn arrBase (TArrFloat, read-only)
	Om4Val   ValID // preheader TFloat (omega*0.25)
	Om1Val   ValID // preheader TFloat (1.0-omega)
	IdxVar   int   // innerIdx LoopVar (lo)
	HiVar    int   // innerHi LoopVar (hi)
}

// SlotAddFInv describes a single-block step-±1 counted LoopForInt whose entire body
// is `dst.x = src.x + inv` on a monomorphic table shape with float64 slot and invariant inv.
type SlotAddFInv struct {
	Tbl1Val  ValID
	Tbl2Val  ValID
	InvVal   ValID
	ShapeRef uint32
	SlotIdx  int32
}

// IdempSlotStorePlan describes a single-block step-±1 counted LoopForInt whose entire live
// body is an invariant own-slot write `o.x = v` (float or int, zero GC barrier).
// The emitter guards shape, !isProto, and slot tag != tagNil (deopting on iteration 1 if nil
// so __newindex always fires faithfully) and performs 1 store per chunk.
type IdempSlotStorePlan struct {
	TblVal     ValID
	Val        ValID
	ValIsFloat bool
	ShapeRef   uint32
	SlotIdx    int32
	Trace      bool
}

// MetaNewIndexPlan describes a single-block step-±1 counted LoopForInt whose entire live
// body is an OpGuardMetaNewIndexInc guarded pure upvalue-counter __newindex metamethod call
// (plus optional non-nil own-slot store when Slot >= 0 and Val != NoVal).
type MetaNewIndexPlan struct {
	TblVal     ValID
	Val        ValID
	ValIsFloat bool
	ShapeRef    uint32
	OwnShapeRef uint32
	ICSlot      int32
	Slot       int32
	ProtoIdx   uint32
	Delta      int64
	Trace      bool
}

// SeqAppendPlan describes a single-block step-+1 counted LoopForInt with a single
// OpStoreArr{Int,Flt,Bool} writing sequentially to `a[i + Delta]` with zero reads of `a`
// and zero mid-loop deopts. The emitter checks `metaRef == 0 && !hasHash && arrLen >= startIdx-1`,
// runs up to `arrCap - (startIdx - 1)` iterations inside Tier-2 with zero bounds checks,
// and commits `tbl.arrLen` on chunk exit/poll (exiting to Tier-1 for 1 doubling step when full).
type SeqAppendPlan struct {
	ArrVal ValID
	Delta  int64
}

// TailPeelBCEPlan describes a single-block step--1 counted LoopForInt with a
// `!BCE` load `arr[forIdx - subOff]` where peeling at most the single final
// boundary iteration (when `limit - subOff == 0`) proves every Tier-2 iteration
// accesses `1 <= forIdx - subOff <= arrLen` with zero per-iteration bounds checks.
type TailPeelBCEPlan struct {
	ArrVal ValID
	SubOff ValID
}

// LoopRegion is the complete optimized IR for one natural loop inside a *bytecode.Proto.
type LoopRegion struct {
	HasInvariantReceiver bool // guarded local table in the preheader
	HasNumFloatInit      bool // true when an OpUnboxNumFloat initialized a LoopVar; skip materialize if iter-1 deopts
	HasInnerFor          bool // true for 2-level nested LoopForInt (uses direct poll decrement instead of strip-mine)
	NoUniformShape       bool // true when feedback observed a large or non-uniform TArrGeneric array for this region
	VirtElimCount        int  // number of loop-local table allocations scalarized away by escape analysis
	VirtFieldOpsElim     int  // number of field/index reads/writes scalarized on virtual tables
	VirtCtorInlines      int  // number of pure constructor calls inlined into virtual objects
	VirtReaderInlines    int  // number of pure scalar reader calls inlined over virtual objects
	HasInnerWhile        bool  // true for 2-level nested inner loop (repeat...until, while, or step-1 for)
	InnerWhileHeadBlk    int   // block index of inner loop body header
	InnerWhileHeadPC     int   // bytecode PC of inner loop body header
	InnerWhileConstIters int64 // > 0 when nested IsFor has compile-time constant trip count <= 256
	PreciseDeopt         bool
	LiveInPC             map[int]uint64  // true for multi-inner-loop nests: mid-loop deopts resume at exact in.DeoptPC
	InnerRowVec          *InnerRowVecPlan
	InnerGatherDot       *InnerGatherDotPlan
	InnerRowSOR          *InnerRowSORPlan
	SeqAppend            *SeqAppendPlan
	TailPeelBCE          *TailPeelBCEPlan
	IdempStore           *IdempSlotStorePlan
	MetaNewInc           *MetaNewIndexPlan
	MetaIdxFallbacks     map[ValID]MetaIndexFallback
	PeriodicStrByte      *PeriodicStrBytePlan
	PeriodicSeq          *PeriodicSeqPlan
	PeriodicAdd          *PeriodicAddFArr
	ZeroBody             bool
	ZeroBodyTrace        bool
	Kind                 LoopKind
	EntryPC              int
	BodyPC               int
	EndPC                int
	ExitPC               int
	ForBase              uint8
	HasConstStep         bool
	ConstStep            int64
	Preheader            []Inst
	Vars                 []LoopVar
	Blocks               []*Block
	NextVal              ValID
	Vec                  *VecPlan
	Alg                  *AlgPlan
	AlgDiag              *AlgDecision
	Alloc                *AllocResult

	// Internal lookup maps used during building/optimization.
	Affine map[ValID]AffineIdx
}

func (r *LoopRegion) newVal() ValID {
	id := r.NextVal
	r.NextVal++
	return id
}

// FieldValKind records the observed runtime value kind of a monomorphic Shape IC slot.
const (
	FieldUnknown uint8 = iota
	FieldInt
	FieldFloat
	FieldTable
)

// MetaIndexFallback holds a guarded pure constant-return __index metamethod fallback
// attached to a read-only OpLoadSlotNumFloat value (checked only when tbl.metaRef != 0).
type MetaIndexFallback struct {
	ShapeRef  uint32
	ICSlot    int32
	PolyIdx   int32 // -1 = primary ICEntry, 0..3 = poly[PolyIdx]
	Slot      int32 // -1 = absent in shape, >=0 = must be tagNil
	ProtoIdx  uint32
	ConstBits uint64
	IsFloat   bool
}

// FieldFeedback captures a warmed monomorphic Shape IC for one GETFIELD/SETFIELD PC.
type FieldFeedback struct {
	ShapeRef      uint32
	Slot          uint16
	ValKind       uint8
	ArrKind       uint8
	ConstIdxPlus1 uint16 // OP_GETFIELD/SETFIELD key constant index + 1 (0 = unset)
	NilShapeRef   uint32 // optional secondary shape whose icProtoVal caches nil for this field
	ProtoEpoch    uint64
	NoMeta        bool
	OwnNilSafe    bool      // true when icOwnSlot had noMeta || (protoAbsent && epoch == protoEpoch)
	AltSlots      [3]uint16 // for polymorphic SelfCall callees: slot index for SelfCall.AltShapes[0..2]
	IsMetaIndex    bool
	IsProtoVal     bool
	IsMetaNewIndex bool
	MetaPoly       bool
	MetaShapeRef    uint32
	MetaOwnShapeRef uint32
	MetaICSlot      int32
	MetaPolyIdx    int32 // -1 = primary ICEntry, 0..3 = poly[MetaPolyIdx]
	MetaSlot       int32 // -1 = absent in shape, >=0 = must be tagNil
	MetaProtoIdx   uint32
	MetaConstBits  uint64
	MetaIsFloat    bool
	MetaDelta      int64
}

// IntrinsicKind identifies a recognized pure math intrinsic call.
const (
	IntrinsicNone uint8 = iota
	IntrinsicSqrt
	IntrinsicAbs
	IntrinsicStrByte
	IntrinsicStrSub
	IntrinsicPCall
	IntrinsicPCallError
)

// IntrinsicCall records an observed math.sqrt / math.abs call via upvalue or invariant local.
type IntrinsicCall struct {
	Kind        uint8
	FromLocal   bool
	HasTabUp    bool
	SrcIdx      int   // upval index when !FromLocal, Lua register slot when FromLocal
	TabUpICSlot int32 // bp.ic index when HasTabUp
}

// CalleeUpvalKind describes an observed closed upvalue captured by an inlined leaf callee.
type CalleeUpvalKind uint8

const (
	CalleeUpvalNone CalleeUpvalKind = iota
	CalleeUpvalClosedInt
	CalleeUpvalArrInt
	CalleeUpvalArrFloat
	CalleeUpvalArrGenericFloat
)

// CondErrLeafPlan describes a small, non-vararg Lua leaf function of the form:
//
//	[pure scalar prefix]
//	if <pure_cond> then error(const_val, 0) end
//	return <pure_expr>
//
// where error resolves to the canonical builtin error (verified by preheader guard),
// level == 0 (no source-location prefix), and ErrConst is normalized identically to
// PUC Lua 5.5.1 (nil / 0-arg -> "<no error object>").
type CondErrLeafPlan struct {
	CmpPC       int               // PC of compare/test instruction guarding error block
	SkipPC      int               // PC of normal return suffix (target of CmpPC+1 OP_JMP)
	RetPC       int               // PC of OP_RETURN1 (or OP_RETURN B==2)
	ErrFromTabUp bool             // true for OP_GETTABUP, false for OP_GETUPVAL
	ErrUpvalIdx int               // callee upvalue index for _ENV (TabUp) or error (Upval)
	ErrKeyIdx   int               // callee Consts index of lookup key when ErrFromTabUp
	ErrConst    bytecode.Constant // normalized constant error object
}

// InlineTarget captures a small pure or closed-upvalue leaf Lua callee observed at an OP_CALL PC.
type InlineTarget struct {
	ProtoIdx   uint32
	Proto      *bytecode.Proto
	NumParams  int
	FromLocal  bool
	LocalSlot  uint8
	FromUpval    bool
	UpvalIdx     uint8
	FromArrTable        bool // true when callee is loaded from a monomorphic-proto closure array at GetTablePC
	UniformClosureSmall bool // true when observed closure array length <= 32 (eligible for preheader UV snapshot)
	GetTablePC          int
	IsPCall      bool // true when Feedback observed pcall(pureLeaf, ...) at this PC
	IsPCallError bool // true when Feedback observed pcall(error, arg?) with C in {1,2}, B in {2,3}
	UpvalKinds []CalleeUpvalKind

	// Conditional-error leaf pcall metadata (non-nil when IsPCall targets a CondErrLeafPlan).
	CondErr           *CondErrLeafPlan
	ErrEnvNodeSlot    int32  // hashNode index in callee _ENV when CondErr.ErrFromTabUp
	ErrKeyStrRef      uint32 // interned ObjRef of callee const key when CondErr.ErrFromTabUp
	ErrKeyStrTag      uint64 // exact Value.tag (tagFrozenString or tagString) of callee const key
	ErrOpenCallerSlot int    // caller local slot if callee error/_ENV upval is open in caller frame, else -1
}

// SelfCall captures a monomorphic OP_SELF method lookup whose callee is a small pure or stateful leaf proto.
type SelfCall struct {
	ShapeRef       uint32
	Slot           uint16
	ICSlot         int32
	IsProtoVal     bool
	NoMeta         bool
	ProtoEpoch     uint64
	MethodProtoIdx uint32
	MethodProto    *bytecode.Proto
	NumParams      int
	HasAbsUpval    bool
	AbsUpvalIdx    int32
	CalleeFieldICs map[int]FieldFeedback
	SubCalls       map[int]*SelfCall // optional depth-2 monomorphic sub-call targets inside MethodProto
	AssertCallPCs  map[int]bool      // optional observed base assert() call PCs inside MethodProto
	ConstVals      []uint64          // optional packed (bits, tag) pairs for MethodProto.Consts (2*len(Consts))
	Alt            *SelfCall         // optional 2nd method target for 2-way polymorphic OP_SELF dispatch
	AltShapes      [3]uint32         // optional 2nd..4th receiver shapes sharing MethodProtoIdx
	AltShapeCount  uint8
}

// HOFKind classifies a verified higher-order OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL site.
type HOFKind uint8

const (
	HOFNone HOFKind = iota
	HOFHasSomeEq // recv:m(function(x) return x == target end) -> native scan, 0 closure alloc
	HOFEachEmpty // recv:m(function(x) ... end) -> skip OP_CLOSURE+OP_CALL when slice is empty
)

// HOFOuterShape maps a 1-hop delegator receiver shape to its inner slice field slot.
type HOFOuterShape struct {
	ShapeRef  uint32
	InnerSlot uint16
	NoMeta    bool
}

// HOFSliceShape maps a slice table shape to its start/end/array own-slot indices.
type HOFSliceShape struct {
	ShapeRef  uint32
	StartSlot uint16
	EndSlot   uint16
	ArrSlot   uint16
	HasArr    bool // false when backing array field is absent from this shape (empty-only fast path)
	NoMeta    bool
}

// HOFCall captures a verified higher-order OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL site
// targeting a counted-slice loop method (direct or 1-hop field delegator).
type HOFCall struct {
	Kind        HOFKind
	CallPC      int   // PC of OP_CALL or OP_TAILCALL (selfPC+2)
	IsTail      bool  // true when CallPC is OP_TAILCALL
	CloseUpvals bool  // true when OP_TAILCALL has K=1 (close any open upvals before returning)
	CallC       uint8 // w.C() of OP_CALL (1 or 2)
	EndDelta    int8  // 0 or -1 (`for i = self.first, self.last - 1`)

	HasDelegator bool
	OuterCount   uint8
	OuterShapes  [4]HOFOuterShape
	OuterEpoch   uint64

	SliceCount  uint8
	SliceShapes [4]HOFSliceShape
	SliceEpoch  uint64

	// For HOFHasSomeEq: caller capture source for the 1-upvalue equality predicate.
	TargetInStack bool
	TargetIdx     uint8

	OuterMethodProtoIdx uint32
	InnerMethodProtoIdx uint32 // 0 when !HasDelegator
}

// Feedback provides optional runtime type, shape IC, and callee feedback for Tier-2 recompilation.
type Feedback struct {
	AssertCalls     map[int]bool          // hot single-result assert sites, still guarded at run time
	EnableSIMD      bool
	AlgFlags        AlgFlags              // algorithmic optimizer master + per-rule flags
	AlgSink         *AlgReport            // optional compile-time telemetry sink
	ObservedNatives uint16                // bitmask of runtime-resolved static builtins observed at OP_CALL sites
	ArrKinds            map[uint8]uint8       // Lua reg slot -> observed arrKind (optional)
	EmptyArrSlots       map[uint8]bool        // Lua loop-written reg slots observed with arrEmpty or arrLen == 0
	NonUniformArrSlots  map[uint8]bool        // Lua reg slot -> observed large (>256) or non-uniform TArrGeneric
	UpvalArrs           map[int]uint8         // upval index -> observed arrKind (optional)
	NonUniformUpvalArrs map[int]bool          // upval index -> observed large (>256) or non-uniform TArrGeneric
	FieldICs       map[int]FieldFeedback // bytecode PC -> monomorphic shape/slot IC
	InlineCalls    map[int]*InlineTarget // bytecode PC -> small pure leaf callee
	IntrinsicCalls map[int]IntrinsicCall // bytecode PC -> observed math.sqrt / math.abs
	SelfCalls      map[int]*SelfCall     // OP_SELF bytecode PC -> monomorphic method inline target
	BaseCallSelf   map[int]*SelfCall     // OP_CALL bytecode PC -> baseline monomorphic leaf-method inline target
	HOFCalls       map[int]*HOFCall      // OP_SELF bytecode PC -> higher-order callback-loop fusion target
	HasPreOpt      bool                  // true when PreOptRegs holds cached OptimizeProto output
	PreOptRegs     map[int]*LoopRegion   // cached OptimizeProto output when HasPreOpt is true
}

// OptimizeProto discovers, builds, optimizes, optionally vectorizes, and register-allocates
// all eligible inner loops in p. Returns a map keyed by LoopRegion.EntryPC.
func OptimizeProto(p *bytecode.Proto, fb *Feedback, numGPR, numFP, maxSpills int) map[int]*LoopRegion {
	cands := DiscoverLoops(p)
	if len(cands) == 0 {
		return nil
	}
	enableSIMD := true
	algFlags := AlgDefault
	var algSink *AlgReport
	if fb != nil {
		enableSIMD = fb.EnableSIMD
		algFlags = fb.AlgFlags
		algSink = fb.AlgSink
	}
	out := make(map[int]*LoopRegion, len(cands))
	for _, cand := range cands {
		reg := BuildLoopRegion(p, cand, fb)
		if reg == nil {
			continue
		}
		if !OptimizeRegionWithConfig(reg, algFlags, algSink) {
			continue
		}
		if enableSIMD && reg.Alg == nil {
			VectorizeRegion(reg)
		}
		alloc := AllocateRegisters(reg, numGPR, numFP, maxSpills)
		if alloc == nil {
			continue
		}
		reg.Alloc = alloc
		out[reg.EntryPC] = reg
	}
	// Fallback: if a 2-level nested candidate did not compile, try its inner loop standalone.
	for _, cand := range cands {
		if out[cand.EntryPC] != nil {
			continue
		}
		var innerCand LoopCandidate
		if cand.Inner != nil {
			innerCand = LoopCandidate{
				Kind:         LoopForInt,
				EntryPC:      cand.Inner.EntryPC,
				BodyPC:       cand.Inner.BodyPC,
				EndPC:        cand.Inner.EndPC,
				ExitPC:       cand.Inner.EndPC + 1,
				ForBase:      cand.Inner.ForBase,
				HasConstStep: true,
				ConstStep:    1,
			}
		} else if cand.InnerWhile != nil {
			if cand.InnerWhile.IsFor {
				innerCand = LoopCandidate{
					Kind:         LoopForInt,
					EntryPC:      cand.InnerWhile.EntryPC,
					BodyPC:       cand.InnerWhile.BodyPC,
					EndPC:        cand.InnerWhile.EndPC,
					ExitPC:       cand.InnerWhile.EndPC + 1,
					ForBase:      cand.InnerWhile.ForBase,
					HasConstStep: true,
					ConstStep:    cand.InnerWhile.ConstStep,
				}
			} else {
				innerCand = LoopCandidate{
					Kind:         LoopWhile,
					EntryPC:      cand.InnerWhile.BodyPC,
					BodyPC:       cand.InnerWhile.BodyPC,
					EndPC:        cand.InnerWhile.EndPC,
					ExitPC:       cand.InnerWhile.EndPC + 1,
					CondBackedge: cand.InnerWhile.CondBackedge,
				}
			}
		} else {
			continue
		}
		reg := BuildLoopRegion(p, innerCand, fb)
		if reg == nil || !OptimizeRegionWithConfig(reg, algFlags, algSink) {
			continue
		}
		if enableSIMD && reg.Alg == nil {
			VectorizeRegion(reg)
		}
		alloc := AllocateRegisters(reg, numGPR, numFP, maxSpills)
		if alloc != nil {
			reg.Alloc = alloc
			entry := reg.EntryPC
			out[entry] = reg
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// MagicSignedDivPos computes the Granlund-Montgomery signed division magic
// triple (m, addD, shift) for exact truncated int64 division by constant d >= 3
// (non-power-of-two). With hi = smulh(x, m) + (addD ? x : 0),
// trunc(x / d) == (hi >>s shift) + int64(uint64(x) >> 63) for all int64 x.
func MagicSignedDivPos(d int64) (m int64, addD bool, shift uint8) {
	ad := uint64(d)
	const two63 = uint64(1) << 63
	anc := two63 - 1 - (two63 % ad)
	p := 63
	q1 := two63 / anc
	r1 := two63 - q1*anc
	q2 := two63 / ad
	r2 := two63 - q2*ad
	for {
		p++
		q1 <<= 1
		r1 <<= 1
		if r1 >= anc {
			q1++
			r1 -= anc
		}
		q2 <<= 1
		r2 <<= 1
		if r2 >= ad {
			q2++
			r2 -= ad
		}
		delta := ad - r2
		if !(q1 < delta || (q1 == delta && r1 == 0)) {
			break
		}
	}
	mag := q2 + 1
	return int64(mag), int64(mag) < 0, uint8(p - 64)
}

// MagicUnsignedDivNonNeg computes (m, shift) for any non-power-of-two d in [3, 2^62)
// such that for every non-negative int64 x (0 <= x < 2^63),
// floor(x / d) == umulh(uint64(x), m) >> shift with zero overflow/sign fixup.
func MagicUnsignedDivNonNeg(d int64) (m uint64, shift uint8) {
	ad := uint64(d)
	s := uint8(bits.Len64(ad) - 1)
	q, r := bits.Div64(uint64(1)<<s, 0, ad)
	if r != 0 {
		q++
	}
	return q, s
}

func (r *LoopRegion) String() string {
	return fmt.Sprintf("LoopRegion{kind=%d entry=%d body=%d end=%d vars=%d pre=%d blocks=%d vec=%v}",
		r.Kind, r.EntryPC, r.BodyPC, r.EndPC, len(r.Vars), len(r.Preheader), len(r.Blocks), r.Vec != nil)
}
