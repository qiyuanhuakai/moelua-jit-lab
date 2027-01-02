package ir

import (
	"math"

	"github.com/yuchanns/moelua/bytecode"
)

// BuildLoopRegion constructs a typed SSA LoopRegion from a discovered LoopCandidate.
// Returns nil if the loop contains unsupported operations or cannot be cleanly typed.
func BuildLoopRegion(p *bytecode.Proto, cand LoopCandidate, fb *Feedback) *LoopRegion {
	b := &loopBuilder{
		p:          p,
		code:       p.Code,
		cand:       cand,
		fb:         fb,
		upvalType:  make(map[int]Type, 4),
		upvArrKind: make(map[int]Type, 4),
	}
	return b.build()
}

type calleeKey struct {
	fromLocal bool
	idx       int
	protoIdx  uint32
}

type calleeUvKey struct {
	callee ValID
	uvIdx  int
}

type arrKey struct {
	isUpval bool
	idx     int
	typ     Type
}

type strSubPending struct {
	strV ValID
	idxV ValID
	pc   int
}

type loopBuilder struct {
	p    *bytecode.Proto
	code []bytecode.Instruction
	cand LoopCandidate
	fb   *Feedback

	reg *LoopRegion

	// Bytecode register indices are bytes. Index them directly, including
	// during rejected builds. Only the low 64 reads enter loopTouchedSlotMask.
	slotType   [256]Type
	upvalType  map[int]Type
	arrKindMap [256]Type // Lua reg holding table -> TArrInt/Float/Bool/Generic
	upvArrKind map[int]Type   // Upval holding table -> TArrInt/Float/Bool/Generic
	protoFloat bool           // Heuristic hint: proto uses floating-point arithmetic

	written      [256]bool
	readMask     uint64
	liveOut      [256]bool
	exitLiveMask uint64
	liveInEntry  uint64
	liveInPC     []uint64
	hasLiveInfo  bool

	// Preheader hoisted values & LoopVar index
	invarVal    map[uint8]ValID
	upvalVal    map[int]ValID
	calleeVal   map[calleeKey]ValID
	calleeUvVal map[calleeUvKey]ValID
	arrHoist    map[arrKey]ValID
	arrLenVal   map[ValID]ValID
	varIdx      map[uint8]int

	forIdxVal  ValID
	forStepVal ValID
	forCntVal  ValID

	// Pre-loop / nested-for state
	widenedFloat  map[uint8]bool
	intConstFloat map[ValID]bool
	rowLenVar     map[uint8]int
	innerIdxSlot  uint8
	innerHiSlot   uint8
	virt          *virtState     // intra-iteration escape-analysis & SRA plan (nil if no virtual tables)
	escSmall      *escSmallState // guarded loop-local small record alloc plan (nil if none)

	// Per-block current SSA map & shape CSE cache
	curSlot         map[uint8]ValID
	curShapes       map[ValID]shapeCacheEntry
	curShapesDyn    map[dynShapeKey]ValID
	curSelf         map[uint8]*SelfCall
	curSelfShape    map[uint8]ValID
	curSelfAltShape map[uint8]ValID
	selfShapePre    map[selfShapePreKey]ValID
	curStrSub       map[uint8]strSubPending
	strUnboxSlot    map[uint8]ValID
	condErrCur      map[uint8]condErrSlotState
	condErrIn       map[int]map[uint8]condErrSlotState
	condErrSeen     map[int]bool
	closureGetTable map[int]*InlineTarget
	voidCallback    *InlineTarget // traversal callback with a single terminal integer update
	failed          bool
}

type shapeCacheEntry struct {
	shapeRef uint32
	objVal   ValID
}

type dynShapeKey struct {
	tbl   ValID
	shape ValID
}

type selfShapePreKey struct {
	icSlot   int32
	protoIdx uint32
	immI     int64
	immU     uint64
}

func (b *loopBuilder) build() *LoopRegion {
	// 1. Validate all opcodes in [BodyPC, EndPC-1] and gather read/written slots + proto-level float hints.
	if !b.scanAndInferTypes() {
		return nil
	}
	// Allocate SSA-lowering maps only after scanAndInferTypes accepts the loop.
	b.invarVal = make(map[uint8]ValID, 16)
	b.upvalVal = make(map[int]ValID, 4)
	b.calleeVal = make(map[calleeKey]ValID, 4)
	b.calleeUvVal = make(map[calleeUvKey]ValID, 4)
	b.arrHoist = make(map[arrKey]ValID, 8)
	b.arrLenVal = make(map[ValID]ValID, 8)
	b.varIdx = make(map[uint8]int, 16)

	if b.cand.Inner != nil {
		return b.buildNestedFor()
	}

	// 2. Partition [BodyPC, EndPC-1] into basic blocks.
	blockStarts := b.findBlockStarts()
	if len(blockStarts) == 0 || len(blockStarts) > 48 {
		return nil
	}
	pcToBlock := make(map[int]int, len(blockStarts))
	for i, pc := range blockStarts {
		pcToBlock[pc] = i
	}

	// 3. Allocate LoopRegion and preheader loop-control / mutable LoopVars.
	b.reg = &LoopRegion{
		Kind:         b.cand.Kind,
		EntryPC:      b.cand.EntryPC,
		BodyPC:       b.cand.BodyPC,
		EndPC:        b.cand.EndPC,
		ExitPC:       b.cand.ExitPC,
		ForBase:      b.cand.ForBase,
		HasConstStep: b.cand.HasConstStep,
		ConstStep:    b.cand.ConstStep,
		Affine:       make(map[ValID]AffineIdx, 16),
	}

	if b.cand.Kind == LoopForInt {
		b.forCntVal = b.emitPre(Inst{Op: OpLoopCnt, Type: TInt})
		b.forStepVal = b.emitPre(Inst{Op: OpLoopStep, Type: TInt})
		b.forIdxVal = b.emitPre(Inst{Op: OpLoopIdx, Type: TInt})
		idxSlot := b.cand.ForBase + 2
		b.varIdx[idxSlot] = len(b.reg.Vars)
		b.reg.Vars = append(b.reg.Vars, LoopVar{
			Slot:     idxSlot,
			Type:     TInt,
			InitVal:  b.forIdxVal,
			LiveOut:  false,
			Written:  true,
			IsForIdx: true,
		})
	}

	// Create LoopVars for all slots written inside the loop that are either read before write
	// (loop-carried) or live across blocks or live out after the loop.
	crossBlock := b.computeCrossBlockSlots(blockStarts)
	if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor {
		iw := b.cand.InnerWhile
		ib := iw.ForBase
		crossBlock[ib] = true
		crossBlock[ib+1] = true
		crossBlock[ib+2] = true
		// Detect outer-prefix OP_LOADI writes widened to TFloat inside a step-1 inner for loop
		// (e.g. `for i=1,N do local a = 0; for j=1,N do a = a + ... end; y[i] = a end`).
		// Only admit when !liveOut[slot] and every suffix read stores into a float array so
		// even an empty inner loop (lo > hi) cannot expose 0 vs 0.0.
		for pc := b.cand.BodyPC; pc < iw.EntryPC; pc++ {
			w := b.code[pc]
			if w.Op() != bytecode.OP_LOADI {
				continue
			}
			slot := uint8(w.A())
			if b.slotType[slot] != TFloat || b.liveOut[slot] {
				continue
			}
			prefixOK := true
			for p2 := b.cand.BodyPC; p2 < iw.EntryPC; p2++ {
				if p2 == pc {
					continue
				}
				w2 := b.code[p2]
				if isMMBinOp(w2.Op()) {
					continue
				}
				if b.instReadsSlot(w2, slot) || b.instWritesSlot(w2, slot) {
					prefixOK = false
					break
				}
			}
			if !prefixOK {
				continue
			}
			suffixOK := true
			for p2 := iw.EndPC + 1; p2 < b.cand.EndPC; p2++ {
				w2 := b.code[p2]
				if isMMBinOp(w2.Op()) {
					continue
				}
				if !b.instReadsSlot(w2, slot) {
					continue
				}
				op2 := w2.Op()
				if (op2 != bytecode.OP_SETTABLE && op2 != bytecode.OP_SETI) || w2.K() || uint8(w2.C()) != slot || uint8(w2.A()) == slot {
					suffixOK = false
					break
				}
				if op2 == bytecode.OP_SETTABLE && uint8(w2.B()) == slot {
					suffixOK = false
					break
				}
				ak := b.arrKindMap[uint8(w2.A())]
				if ak != TArrFloat {
					suffixOK = false
					break
				}
			}
			if suffixOK {
				if b.widenedFloat == nil {
					b.widenedFloat = make(map[uint8]bool, 4)
				}
				b.widenedFloat[slot] = true
			}
		}
	}
	for slot := uint8(0); slot < uint8(b.p.MaxStackSize); slot++ {
		if !b.written[slot] {
			continue
		}
		if b.virt != nil && b.virt.virtSlots[slot] {
			continue
		}
		if b.escSmall != nil && b.escSmall.tblRec[slot] != nil {
			continue
		}
		if b.cand.Kind == LoopForInt && slot >= b.cand.ForBase && slot <= b.cand.ForBase+2 {
			// Loop control registers must not be overwritten inside body (except internal FORLOOP).
			return nil
		}
		// A slot is only loop-carried / cross-block if it is read before write,
		// live out after the loop, or read in a different basic block before being written there.
		needsInit := b.needsPreheaderInit(slot)
		carried := needsInit || b.liveOut[slot] || crossBlock[slot]
		if !carried {
			continue
		}
		t := b.slotType[slot]
		if t != TInt && t != TFloat && t != TBool && !(t == TTable && (needsInit || !b.liveOut[slot])) {
			if b.liveOut[slot] || crossBlock[slot] {
				return nil
			}
			continue
		}
		var initVal ValID
		acceptIntInit := false
		if needsInit {
			switch t {
			case TInt:
				initVal = b.emitPre(Inst{Op: OpUnboxInt, Type: TInt, Slot: slot})
			case TFloat:
				if b.cand.Kind == LoopForInt && b.isFloatWideningOnly(slot, blockStarts) {
					initVal = b.emitPre(Inst{Op: OpUnboxNumFloat, Type: TFloat, Slot: slot})
					b.reg.HasNumFloatInit = true
					acceptIntInit = true
				} else {
					initVal = b.emitPre(Inst{Op: OpUnboxFloat, Type: TFloat, Slot: slot})
				}
			case TBool:
				initVal = b.emitPre(Inst{Op: OpUnboxBool, Type: TBool, Slot: slot})
			case TTable:
				initVal = b.emitPre(Inst{Op: OpUnboxTable, Type: TTable, Slot: slot})
			}
		} else {
			// Pure temp written before read on every iteration; zero-init so register is defined.
			switch t {
			case TInt, TTable:
				initVal = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 0})
			case TFloat:
				initVal = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: 0})
			case TBool:
				initVal = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0})
			}
		}
		b.varIdx[slot] = len(b.reg.Vars)
		b.reg.Vars = append(b.reg.Vars, LoopVar{
			Slot:          slot,
			Type:          t,
			InitVal:       initVal,
			LiveOut:       b.liveOut[slot],
			Written:       true,
			AcceptIntInit: acceptIntInit,
			ZeroInit:      !needsInit,
		})
	}

	// Allocate synthetic scalar LoopVars for any virtual table fields read across block boundaries.
	if !b.allocVirtCrossBlockVars() {
		return nil
	}

	// 4. Lower each basic block into SSA instructions.
	if b.cand.InnerWhile != nil {
		hb, ok := pcToBlock[b.cand.InnerWhile.BodyPC]
		if !ok {
			return nil
		}
		b.reg.HasInnerWhile = true
		b.reg.InnerWhileHeadBlk = hb
		b.reg.InnerWhileHeadPC = b.cand.InnerWhile.BodyPC
	}
	if len(b.cand.InnerLoops) > 0 {
		b.reg.PreciseDeopt = true
	}
	b.reg.Blocks = make([]*Block, len(blockStarts))
	for bi, startPC := range blockStarts {
		endPC := b.cand.EndPC
		if bi+1 < len(blockStarts) {
			endPC = blockStarts[bi+1]
		}
		blk := &Block{ID: bi, StartPC: startPC}
		b.reg.Blocks[bi] = blk
		if !b.lowerBlock(blk, startPC, endPC, pcToBlock) || b.failed {
			return nil
		}
	}

	b.validateNumFloatInits()
	if b.reg.PreciseDeopt && len(b.reg.Vars) <= 64 && b.liveInPC != nil {
		slotToVar := make(map[uint8]int, len(b.reg.Vars))
		for vi, lv := range b.reg.Vars {
			if !lv.Synthetic && !lv.IsClosedUV {
				slotToVar[lv.Slot] = vi
			}
		}
		mapMask := func(lm uint64) uint64 {
			var vm uint64
			for slot, vi := range slotToVar {
				if slot < 64 && ((lm>>slot)&1) != 0 {
					vm |= 1 << uint(vi)
				}
			}
			return vm
		}
		m := make(map[int]uint64, b.cand.EndPC-b.cand.BodyPC+4)
		for pc := b.cand.BodyPC; pc <= b.cand.EndPC && pc < len(b.liveInPC); pc++ {
			m[pc] = mapMask(b.liveInPC[pc])
		}
		if b.cand.ExitPC >= 0 && b.cand.ExitPC < len(b.liveInPC) {
			m[b.cand.ExitPC] = mapMask(b.liveInPC[b.cand.ExitPC])
		}
		b.reg.LiveInPC = m
	}
	if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor && len(b.widenedFloat) > 0 {
		if b.reg.InnerWhileHeadBlk < 0 || b.reg.InnerWhileHeadBlk >= len(b.reg.Blocks) ||
			!b.validateWidenedNestedFloats(b.reg.Blocks[b.reg.InnerWhileHeadBlk]) {
			return nil
		}
	}
	b.populateClosedUVTouchedMasks()
	return b.reg
}

func (b *loopBuilder) loopTouchedSlotMask() uint64 {
	mask := b.readMask
	mark := func(slot uint8) {
		if slot < 64 {
			mask |= 1 << slot
		}
	}
	for s := 0; s < 64; s++ {
		if b.written[s] {
			mask |= 1 << uint(s)
		}
	}
	if b.cand.Kind == LoopForInt {
		mark(b.cand.ForBase)
		mark(b.cand.ForBase + 1)
		mark(b.cand.ForBase + 2)
	}
	if b.cand.Inner != nil {
		mark(b.cand.Inner.ForBase)
		mark(b.cand.Inner.ForBase + 1)
		mark(b.cand.Inner.ForBase + 2)
	}
	if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor {
		mark(b.cand.InnerWhile.ForBase)
		mark(b.cand.InnerWhile.ForBase + 1)
		mark(b.cand.InnerWhile.ForBase + 2)
	}
	for _, lv := range b.reg.Vars {
		if !lv.Synthetic && !lv.IsClosedUV {
			mark(lv.Slot)
		}
	}
	for i := range b.reg.Preheader {
		in := &b.reg.Preheader[i]
		if in.Dead || in.UpvalIdx >= 0 {
			continue
		}
		switch in.Op {
		case OpUnboxInt, OpUnboxFloat, OpUnboxNumFloat, OpUnboxTable, OpUnboxBool, OpUnboxStr,
			OpGuardTableArr, OpLenTable, OpGuardCalleePro,
			OpGuardRegSqrt, OpGuardRegAbs, OpGuardRegStrByte, OpGuardRegStrSub,
			OpGuardRegPCall, OpGuardRegError:
			mark(in.Slot)
		}
	}
	return mask
}

func (b *loopBuilder) populateClosedUVTouchedMasks() {
	if b.reg == nil {
		return
	}
	hasClosedUV := false
	for i := range b.reg.Preheader {
		if !b.reg.Preheader[i].Dead && b.reg.Preheader[i].Op == OpGuardCalleeClosedInt {
			hasClosedUV = true
			break
		}
	}
	if !hasClosedUV {
		for _, blk := range b.reg.Blocks {
			if blk == nil {
				continue
			}
			for i := range blk.Insts {
				if !blk.Insts[i].Dead && blk.Insts[i].Op == OpGuardCalleeClosedInt {
					hasClosedUV = true
					break
				}
			}
			if hasClosedUV {
				break
			}
		}
	}
	if !hasClosedUV {
		return
	}
	mask := b.loopTouchedSlotMask()
	for i := range b.reg.Preheader {
		if !b.reg.Preheader[i].Dead && b.reg.Preheader[i].Op == OpGuardCalleeClosedInt {
			b.reg.Preheader[i].ImmU = mask
		}
	}
	for _, blk := range b.reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			if !blk.Insts[i].Dead && blk.Insts[i].Op == OpGuardCalleeClosedInt {
				blk.Insts[i].ImmU = mask
			}
		}
	}
}

func (b *loopBuilder) emitPre(in Inst) ValID {
	in.ID = b.reg.newVal()
	in.UpvalIdx = -1
	b.reg.Preheader = append(b.reg.Preheader, in)
	return in.ID
}

func (b *loopBuilder) emitPreRaw(in Inst) ValID {
	in.ID = b.reg.newVal()
	b.reg.Preheader = append(b.reg.Preheader, in)
	return in.ID
}

func (b *loopBuilder) emitBody(blk *Block, in Inst) ValID {
	in.ID = b.reg.newVal()
	in.UpvalIdx = -1
	blk.Insts = append(blk.Insts, in)
	return in.ID
}

// scanAndInferTypes validates every opcode in the loop body, records written/read/live-out
// slots, and runs fixed-point type inference over slots and array kinds.
func (b *loopBuilder) scanAndInferTypes() bool {
	// Quick proto-wide float hint (checks if proto uses any float constants or OP_DIV).
	for _, k := range b.p.Consts {
		if k.Kind == bytecode.ConstFloat {
			b.protoFloat = true
			break
		}
	}
	if !b.protoFloat {
		for _, w := range b.code {
			op := w.Op()
			if op == bytecode.OP_LOADF || op == bytecode.OP_DIV || op == bytecode.OP_DIVK {
				b.protoFloat = true
				break
			}
		}
	}

	// Record initial pre-loop constant/load types from straight-line code immediately preceding EntryPC.
	b.seedPreLoopTypes()

	// Seed for-loop control variable type.
	if b.cand.Kind == LoopForInt {
		b.slotType[b.cand.ForBase+2] = TInt
	}
	if b.cand.Inner != nil {
		b.slotType[b.cand.Inner.ForBase] = TInt
		b.slotType[b.cand.Inner.ForBase+1] = TInt
		b.slotType[b.cand.Inner.ForBase+2] = TInt
	}
	if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor {
		ib := b.cand.InnerWhile.ForBase
		b.slotType[ib] = TInt
		b.slotType[ib+1] = TInt
		b.slotType[ib+2] = TInt
	}
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		if iw.IsFor {
			b.slotType[iw.ForBase] = TInt
			b.slotType[iw.ForBase+1] = TInt
			b.slotType[iw.ForBase+2] = TInt
		}
	}

	// Seed feedback array kinds for upvalues now (register slots are seeded AFTER b.written is known
	// so outer/sibling loop registers cannot pollute a written temp slot like ab in scimark/LU).
	if b.fb != nil {
		for callPC, tgt := range b.fb.InlineCalls {
			if tgt != nil && tgt.FromArrTable && tgt.GetTablePC >= b.cand.BodyPC &&
				tgt.GetTablePC < callPC && callPC < b.cand.EndPC && canInlineLeafProtoTarget(tgt) {
				if b.closureGetTable == nil {
					b.closureGetTable = make(map[int]*InlineTarget, 2)
				}
				b.closureGetTable[tgt.GetTablePC] = tgt
			}
		}
		for uv, ak := range b.fb.UpvalArrs {
			if t := arrKindToType(ak); t != TUnknown {
				b.upvArrKind[uv] = t
				b.upvalType[uv] = t
			}
		}
	}

	// Run intra-iteration escape analysis / SRA before opcode validation so
	// provably non-escaping loop-local NEWTABLEs (and pure constructors/readers)
	// are admitted without FieldICs or EmptyArrSlots rejections.
	// Compute CFG live-out first so escaping live-out virtual tables are caught soundly.
	b.computeLiveOut()
	vs, okVirt := b.analyzeVirtualTables()
	if !okVirt {
		es, okEsc := b.analyzeEscSmallRec()
		if !okEsc {
			return false
		}
		b.escSmall = es
	}
	b.virt = vs

	// Validate opcodes in [BodyPC, EndPC-1] and gather written/read sets.
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		if b.escSmall != nil {
			if b.escSmall.skipPCs[pc] {
				continue
			}
			if rec, ok := b.escSmall.recs[pc]; ok {
				b.written[rec.tblSlot] = true
				for j := 0; j < rec.nFields; j++ {
					if !rec.valIsK[j] {
						b.readMask |= uint64(1) << (uint8(rec.valIdx[j]))
					}
				}
				continue
			}
			if rec, ok := b.escSmall.storeRec[pc]; ok {
				w := b.code[pc]
				b.readMask |= uint64(1) << (rec.arrSlot)
				b.readMask |= uint64(1) << (uint8(w.B()))
				b.readMask |= uint64(1) << (rec.tblSlot)
				continue
			}
		}
		if b.virt != nil && b.virt.pcSkip[pc] {
			w := b.code[pc]
			a := uint8(w.A())
			if _, ok := b.virt.pcReadObj[pc]; ok {
				b.written[a] = true
			} else if _, ok := b.virt.pcReader[pc]; ok {
				b.written[a] = true
			} else if _, ok := b.virt.pcWriteObj[pc]; ok {
				switch w.Op() {
				case bytecode.OP_SETFIELD, bytecode.OP_SETI:
					if !w.K() {
						b.readMask |= uint64(1) << (uint8(w.C()))
					}
				case bytecode.OP_SETLIST:
					for j := 1; j <= w.VB(); j++ {
						b.readMask |= uint64(1) << (a+uint8(j))
					}
				}
			} else if _, ok := b.virt.pcCtor[pc]; ok {
				for k := 0; k < w.B(); k++ {
					b.readMask |= uint64(1) << (a+uint8(k))
				}
			}
			continue
		}
		if b.cand.Inner != nil && (pc == b.cand.Inner.EntryPC || pc == b.cand.Inner.EndPC) {
			if pc == b.cand.Inner.EntryPC {
				ib := b.cand.Inner.ForBase
				b.readMask |= uint64(1) << ib
				b.readMask |= uint64(1) << (ib+1)
				b.readMask |= uint64(1) << (ib+2)
				b.written[ib+2] = true
			}
			continue
		}
		if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor && (pc == b.cand.InnerWhile.EntryPC || pc == b.cand.InnerWhile.EndPC) {
			ib := b.cand.InnerWhile.ForBase
			b.readMask |= uint64(1) << ib
			b.readMask |= uint64(1) << (ib+1)
			b.readMask |= uint64(1) << (ib+2)
			b.written[ib] = true
			b.written[ib+1] = true
			b.written[ib+2] = true
			continue
		}
		if iw := b.innerForAt(pc); iw != nil {
			ib := iw.ForBase
			b.readMask |= uint64(1) << ib
			b.readMask |= uint64(1) << (ib+1)
			b.readMask |= uint64(1) << (ib+2)
			b.written[ib] = true
			b.written[ib+1] = true
			b.written[ib+2] = true
			continue
		}
		if iw := b.innerRepeatTailAt(pc); iw != nil {
			pc += 2
			continue
		}
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		if pc > b.cand.BodyPC && isCompareOrTestOp(b.code[pc-1].Op()) && op == bytecode.OP_JMP {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.written[a] = true
		case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
			bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE, bytecode.OP_LFALSESKIP:
			b.written[a] = true
		case bytecode.OP_SELF:
			if b.fb == nil {
				return false
			}
			sc, ok := b.fb.SelfCalls[pc]
			if !ok || sc == nil || !canInlineLeafProtoWithICs(sc.MethodProto, sc.CalleeFieldICs, sc.HasAbsUpval, int(sc.AbsUpvalIdx)) {
				return false
			}
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.written[a] = true
			b.written[a+1] = true
		case bytecode.OP_GETUPVAL:
			b.written[a] = true
		case bytecode.OP_GETTABUP:
			if !b.isPCallTabUp(pc, a, b.cand.EndPC) {
				return false
			}
			b.written[a] = true
		case bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
			bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK,
			bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK,
			bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT, bytecode.OP_LEN:
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.written[a] = true
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV,
			bytecode.OP_IDIV, bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR,
			bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.readMask |= uint64(1) << (uint8(w.C()))
			b.written[a] = true
		case bytecode.OP_GETI:
			if w.C() == 0 {
				return false
			}
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.written[a] = true
		case bytecode.OP_GETTABLE:
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.readMask |= uint64(1) << (uint8(w.C()))
			b.written[a] = true
		case bytecode.OP_SETI:
			if w.B() == 0 {
				return false
			}
			if b.fb != nil && b.fb.EmptyArrSlots[a] {
				return false
			}
			b.readMask |= uint64(1) << a
			if !w.K() {
				b.readMask |= uint64(1) << (uint8(w.C()))
			}
		case bytecode.OP_SETTABLE:
			if b.fb != nil && b.fb.EmptyArrSlots[a] {
				return false
			}
			b.readMask |= uint64(1) << a
			b.readMask |= uint64(1) << (uint8(w.B()))
			if !w.K() {
				b.readMask |= uint64(1) << (uint8(w.C()))
			}
		case bytecode.OP_GETFIELD:
			if b.fb == nil {
				return false
			}
			if _, ok := b.fb.FieldICs[pc]; !ok {
				return false
			}
			b.readMask |= uint64(1) << (uint8(w.B()))
			b.written[a] = true
		case bytecode.OP_SETFIELD:
			if b.fb == nil {
				return false
			}
			if _, ok := b.fb.FieldICs[pc]; !ok {
				return false
			}
			b.readMask |= uint64(1) << a
			if !w.K() {
				b.readMask |= uint64(1) << (uint8(w.C()))
			}
		case bytecode.OP_CALL:
			// Allow recognized math.sqrt/math.abs, string.byte/fused string.sub,
			// guarded pure pcall(leaf, ...), or explicit leaf inline target.
			bArg, cArg := w.B(), w.C()
			if cArg == 0 {
				if !b.isFusedStrSub(pc, a, bArg) {
					return false
				}
				for k := 0; k < bArg; k++ {
					b.readMask |= uint64(1) << (a+uint8(k))
				}
				b.written[a] = true
				break
			}
			if cArg == 3 {
				if b.fb == nil {
					return false
				}
				tgt, ok := b.fb.InlineCalls[pc]
				if !ok || tgt == nil || !tgt.IsPCall || !CanInlinePCallTarget(tgt, 3) ||
					tgt.NumParams > 3 || bArg < 2+tgt.NumParams || bArg-2 > 3 {
					return false
				}
				if tgt.FromLocal {
					if b.written[tgt.LocalSlot] {
						return false
					}
				} else if !tgt.FromUpval {
					return false
				}
				if ic, ok := b.fb.IntrinsicCalls[pc]; !ok || ic.Kind != IntrinsicPCall || (ic.FromLocal && b.written[uint8(ic.SrcIdx)]) {
					return false
				}
				for k := 0; k < bArg; k++ {
					b.readMask |= uint64(1) << (a+uint8(k))
				}
				b.written[a] = true
				b.written[a+1] = true
				break
			}
			if (cArg != 2 && cArg != 1) || (bArg < 1 && bArg != 0) {
				return false
			}
			if !b.isSupportedCall(pc, a, bArg) {
				return false
			}
			if bArg == 0 {
				if pc == b.cand.BodyPC || !b.isFusedStrSub(pc-1, a+1, b.code[pc-1].B()) {
					return false
				}
				b.readMask |= uint64(1) << a
				b.readMask |= uint64(1) << (a+1)
			} else {
				for k := 0; k < bArg; k++ {
					b.readMask |= uint64(1) << (a+uint8(k))
				}
			}
			if cArg == 2 {
				b.written[a] = true
			}
		case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
			b.readMask |= uint64(1) << a
			b.readMask |= uint64(1) << (uint8(w.B()))
			if (pc+1 >= b.cand.EndPC && !(b.cand.CondBackedge && pc+1 == b.cand.EndPC)) || b.code[pc+1].Op() != bytecode.OP_JMP {
				return false
			}
		case bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI,
			bytecode.OP_GTI, bytecode.OP_GEI, bytecode.OP_TEST:
			b.readMask |= uint64(1) << a
			if (pc+1 >= b.cand.EndPC && !(b.cand.CondBackedge && pc+1 == b.cand.EndPC)) || b.code[pc+1].Op() != bytecode.OP_JMP {
				return false
			}
		case bytecode.OP_JMP:
			// Forward unconditional jump (e.g. else skip or break), or allowed loop backedge.
			target := pc + 1 + w.SJ()
			if b.cand.Kind == LoopWhile && !b.cand.CondBackedge && target == b.cand.BodyPC {
				continue
			}
			if b.cand.InnerWhile != nil && !b.cand.InnerWhile.IsFor &&
				(pc == b.cand.InnerWhile.EndPC || (!b.cand.InnerWhile.CondBackedge && pc >= b.cand.InnerWhile.BodyPC && pc < b.cand.InnerWhile.EndPC)) &&
				target == b.cand.InnerWhile.BodyPC {
				continue
			}
			if iw := b.innerBackedgeAt(pc); iw != nil && target == iw.BodyPC {
				continue
			}
			if target <= pc || target > len(b.code) {
				return false
			}
		case bytecode.OP_CLOSE:
			// Allow OP_CLOSE on an unconditional early-exit path (e.g. `if cond then break end`
			// inside a loop with a captured upvalue): TermExit hands off to baseline at pc.
			if !b.isExitOnlyClose(pc) {
				return false
			}
		case bytecode.OP_RETURN0:
			// Zero return values; TermExit hands off to baseline OP_RETURN0.
		case bytecode.OP_RETURN1:
			b.readMask |= uint64(1) << a
			b.liveOut[a] = true
		case bytecode.OP_RETURN:
			bArg := w.B()
			if bArg == 0 {
				// Open return depends on runtime top; keep safe in baseline.
				return false
			}
			for r := uint8(0); r < uint8(bArg-1); r++ {
				b.readMask |= uint64(1) << (a+r)
				b.liveOut[a+r] = true
			}
		default:
			return false
		}
	}

	// Reject loops that write to any table slot they also use as a hoisted array (can't hoist mutated table variable).
	// Seed feedback array kinds for loop-invariant register slots only (never overwrite written temps).
	// Exception: for 2-level nested for loops, seed row-array locals written in the outer prefix
	// via OP_GETTABLE from an arrGeneric table (without setting slotType, which stays TTable).
	if b.fb != nil {
		for slot, ak := range b.fb.ArrKinds {
			t := arrKindToType(ak)
			if t == TUnknown {
				continue
			}
			if b.written[slot] {
				if b.cand.Inner == nil {
					continue
				}
				fromGenPrefix := false
				badWrite := false
				for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
					if pc == b.cand.Inner.EntryPC || pc == b.cand.Inner.EndPC {
						continue
					}
					w := b.code[pc]
					if isMMBinOp(w.Op()) {
						continue
					}
					if b.instWritesSlot(w, slot) {
						if pc < b.cand.Inner.EntryPC {
							fromGenPrefix = w.Op() == bytecode.OP_GETTABLE &&
								arrKindToType(b.fb.ArrKinds[uint8(w.B())]) == TArrGeneric
						} else {
							badWrite = true
							break
						}
					}
				}
				if fromGenPrefix && !badWrite {
					b.arrKindMap[slot] = t
					// Reset any stale pre-loop scalar type (e.g. from an earlier loop reusing slot).
					b.slotType[slot] = TTable
				}
				continue
			}
			b.arrKindMap[slot] = t
			b.slotType[slot] = t
		}
	}
	if b.cand.Inner != nil {
		b.mergeSlotType(b.cand.Inner.ForBase, TInt)
		b.mergeSlotType(b.cand.Inner.ForBase+1, TInt)
		b.mergeSlotType(b.cand.Inner.ForBase+2, TInt)
	}
	if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor {
		iw := b.cand.InnerWhile
		ib := iw.ForBase
		b.mergeSlotType(ib, TInt)
		b.mergeSlotType(ib+1, TInt)
		b.mergeSlotType(ib+2, TInt)
		lo := max(b.cand.BodyPC, iw.EntryPC-4)
		for pc := lo; pc < iw.EntryPC; pc++ {
			w := b.code[pc]
			if w.Op() == bytecode.OP_MOVE && (uint8(w.A()) == ib || uint8(w.A()) == ib+1) {
				src := uint8(w.B())
				if !b.written[src] && b.slotType[src] == TUnknown {
					b.slotType[src] = TInt
				}
			}
		}
	}
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		if !iw.IsFor {
			continue
		}
		ib := iw.ForBase
		b.mergeSlotType(ib, TInt)
		b.mergeSlotType(ib+1, TInt)
		b.mergeSlotType(ib+2, TInt)
		lo := max(b.cand.BodyPC, iw.EntryPC-4)
		for pc := lo; pc < iw.EntryPC; pc++ {
			w := b.code[pc]
			if w.Op() == bytecode.OP_MOVE && (uint8(w.A()) == ib || uint8(w.A()) == ib+1) {
				src := uint8(w.B())
				if !b.written[src] && b.slotType[src] == TUnknown {
					b.slotType[src] = TInt
				}
			}
		}
	}
	// Compute live-out set conservatively: any written slot < ForBase (for LoopForInt) or read after ExitPC.
	b.computeLiveOut()

	// Run fixed-point type inference over the loop body (max 6 passes).
	// Track block-local definitely-int defs (e.g. reused temp reg holding `x << 1` after an earlier
	// float expr in another block) so a flow-insensitive TFloat on a temp never contaminates live int vars.
	scanBlkStarts := make(map[int]bool, 8)
	if bs := b.findBlockStarts(); len(bs) > 0 {
		for _, s := range bs {
			scanBlkStarts[s] = true
		}
	}
	for pass := 0; pass < 6; pass++ {
		changed := false
		localInt := make(map[uint8]bool, 8)
		localTypeOf := func(slot uint8) Type {
			if localInt[slot] {
				return TInt
			}
			return b.slotType[slot]
		}
		for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
			if scanBlkStarts[pc] {
				clear(localInt)
			}
			w := b.code[pc]
			op := w.Op()
			if isMMBinOp(op) || (pc > b.cand.BodyPC && isCompareOrTestOp(b.code[pc-1].Op()) && op == bytecode.OP_JMP) {
				continue
			}
			a := uint8(w.A())
			prevLocalInt := localInt[a]
			delete(localInt, a)
			_ = prevLocalInt
			switch op {
			case bytecode.OP_GETUPVAL:
				if ak := b.upvArrKind[w.B()]; ak != TUnknown {
					if b.setArrKind(a, ak) {
						changed = true
					}
				}
			case bytecode.OP_MOVE:
				bSlot := uint8(w.B())
				if t := localTypeOf(bSlot); t != TUnknown {
					if t == TInt {
						localInt[a] = true
					}
					if b.mergeSlotType(a, t) {
						changed = true
					}
				} else if at := b.slotType[a]; at == TInt || at == TFloat || at == TBool {
					if (b.cand.Inner != nil && (a == b.cand.Inner.ForBase || a == b.cand.Inner.ForBase+1)) ||
						(b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor && (a == b.cand.InnerWhile.ForBase || a == b.cand.InnerWhile.ForBase+1)) {
						if b.mergeSlotType(bSlot, at) {
							changed = true
						}
					}
				}
			case bytecode.OP_LOADI:
				localInt[a] = true
				if b.mergeSlotType(a, TInt) {
					changed = true
				}
			case bytecode.OP_LOADF:
				if b.mergeSlotType(a, TFloat) {
					changed = true
				}
			case bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE, bytecode.OP_LFALSESKIP:
				if b.mergeSlotType(a, TBool) {
					changed = true
				}
			case bytecode.OP_SELF:
				if b.mergeSlotType(uint8(w.B()), TTable) {
					changed = true
				}
				if b.mergeSlotType(a+1, TTable) {
					changed = true
				}
			case bytecode.OP_LOADK:
				k := b.p.Consts[w.Bx()]
				if k.Kind == bytecode.ConstInt {
					localInt[a] = true
					if b.mergeSlotType(a, TInt) {
						changed = true
					}
				} else if k.Kind == bytecode.ConstFloat && b.mergeSlotType(a, TFloat) {
					changed = true
				}
			case bytecode.OP_DIV, bytecode.OP_DIVK:
				if b.mergeSlotType(a, TFloat) {
					changed = true
				}
			case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR,
				bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI,
				bytecode.OP_BNOT:
				localInt[a] = true
				if b.mergeSlotType(a, TInt) {
					changed = true
				}
				if b.mergeSlotType(uint8(w.B()), TInt) {
					changed = true
				}
				if op == bytecode.OP_BAND || op == bytecode.OP_BOR || op == bytecode.OP_BXOR || op == bytecode.OP_SHL || op == bytecode.OP_SHR {
					if b.mergeSlotType(uint8(w.C()), TInt) {
						changed = true
					}
				}
			case bytecode.OP_NOT:
				if b.mergeSlotType(a, TBool) {
					changed = true
				}
			case bytecode.OP_LEN:
				if b.mergeSlotType(a, TInt) {
					changed = true
				}
			case bytecode.OP_ADDI, bytecode.OP_UNM:
				bt := localTypeOf(uint8(w.B()))
				if bt == TInt {
					localInt[a] = true
				}
				if bt == TFloat || bt == TInt {
					if b.mergeSlotType(a, bt) {
						changed = true
					}
				}
			case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_IDIVK, bytecode.OP_MODK:
				bt := localTypeOf(uint8(w.B()))
				k := b.p.Consts[w.C()]
				kt := TUnknown
				if k.Kind == bytecode.ConstInt {
					kt = TInt
				} else if k.Kind == bytecode.ConstFloat {
					kt = TFloat
				}
				if rt := combineNumType(bt, kt); rt != TUnknown {
					if rt == TInt {
						localInt[a] = true
					}
					if b.mergeSlotType(a, rt) {
						changed = true
					}
				}
				// Backward propagation: in Lua 5.5, ADDK/SUBK/MULK/IDIVK/MODK with a ConstInt
				// operand yields TInt only when the register operand is TInt.
				if k.Kind == bytecode.ConstInt && b.slotType[a] == TInt {
					if b.mergeSlotType(uint8(w.B()), TInt) {
						changed = true
					}
				}
			case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_IDIV, bytecode.OP_MOD:
				bSlot, cSlot := uint8(w.B()), uint8(w.C())
				bt := localTypeOf(bSlot)
				ct := localTypeOf(cSlot)
				if rt := combineNumType(bt, ct); rt != TUnknown {
					if rt == TInt {
						localInt[a] = true
					}
					if b.mergeSlotType(a, rt) {
						changed = true
					}
				}
				// Backward propagation: if result is known TInt (e.g. array index `rowA + j`), both operands must be TInt!
				if b.slotType[a] == TInt {
					if b.mergeSlotType(bSlot, TInt) {
						changed = true
					}
					if b.mergeSlotType(cSlot, TInt) {
						changed = true
					}
				} else if b.slotType[a] == TFloat {
					if bt == TUnknown && ct == TFloat && b.mergeSlotType(bSlot, TFloat) {
						changed = true
					}
					if ct == TUnknown && bt == TFloat && b.mergeSlotType(cSlot, TFloat) {
						changed = true
					}
				}
			case bytecode.OP_GETI, bytecode.OP_GETTABLE:
				if b.virt != nil && b.virt.pcSkip[pc] {
					continue
				}
				tblSlot := uint8(w.B())
				if op == bytecode.OP_GETTABLE {
					if b.mergeSlotType(uint8(w.C()), TInt) {
						changed = true
					}
				}
				if b.closureGetTable[pc] != nil {
					if b.setArrKind(tblSlot, TArrGeneric) {
						changed = true
					}
					continue
				}
				if ak := b.arrKindMap[tblSlot]; ak != TUnknown {
					et := ak.ElemType()
					if ak == TArrGeneric {
						et = TTable
					}
					if et != TUnknown && b.mergeSlotType(a, et) {
						changed = true
					}
				} else if a != tblSlot && !(op == bytecode.OP_GETTABLE && a == uint8(w.C())) {
					if at := b.slotType[a]; at == TInt || at == TFloat || at == TBool || at == TTable {
						if b.setArrKind(tblSlot, elemToArrType(at)) {
							changed = true
						}
					}
				}
			case bytecode.OP_SETI, bytecode.OP_SETTABLE:
				if b.virt != nil && b.virt.pcSkip[pc] {
					continue
				}
				tblSlot := a
				if op == bytecode.OP_SETTABLE {
					if b.mergeSlotType(uint8(w.B()), TInt) {
						changed = true
					}
				}
				vt := b.rhsType(w)
				if vt == TInt || vt == TFloat || vt == TBool {
					if b.setArrKind(tblSlot, elemToArrType(vt)) {
						changed = true
					}
				}
			case bytecode.OP_GETFIELD:
				if b.virt != nil && b.virt.pcSkip[pc] {
					continue
				}
				if b.mergeSlotType(uint8(w.B()), TTable) {
					changed = true
				}
				if b.fb != nil {
					if ic, ok := b.fb.FieldICs[pc]; ok {
						switch ic.ValKind {
						case FieldInt:
							if b.mergeSlotType(a, TInt) {
								changed = true
							}
						case FieldFloat:
							if b.mergeSlotType(a, TFloat) {
								changed = true
							}
						case FieldTable:
							if b.mergeSlotType(a, TTable) {
								changed = true
							}
							if ak := arrKindToType(ic.ArrKind); ak != TUnknown {
								if b.setArrKind(a, ak) {
									changed = true
								}
							}
						default:
							if b.protoFloat && b.mergeSlotType(a, TFloat) {
								changed = true
							}
						}
					}
				} else if b.protoFloat {
					if b.mergeSlotType(a, TFloat) {
						changed = true
					}
				}
			case bytecode.OP_SETFIELD:
				if b.virt != nil && b.virt.pcSkip[pc] {
					continue
				}
				if b.mergeSlotType(a, TTable) {
					changed = true
				}
			case bytecode.OP_TEST:
				if b.slotType[a] == TUnknown {
					if b.mergeSlotType(a, TBool) {
						changed = true
					}
				}
			case bytecode.OP_CALL:
				if b.virt != nil && b.virt.pcSkip[pc] {
					continue
				}
				if w.C() == 1 {
					continue
				}
				if b.fb != nil {
					if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind == IntrinsicStrByte {
						if b.mergeSlotType(a, TInt) {
							changed = true
						}
						continue
					}
					if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind == IntrinsicStrSub {
						continue
					}
					if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil {
						if tgt.IsPCall {
							if b.mergeSlotType(a, TBool) {
								changed = true
							}
							if w.C() == 3 {
								rt := TUnknown
								if tgt.CondErr != nil {
									rt = inferCondErrReturnType(tgt.Proto, tgt.CondErr)
								} else {
									rt = inferLeafReturnTypeWithICs(tgt.Proto, nil)
								}
								if rt != TUnknown && b.mergeSlotType(a+1, rt) {
									changed = true
								}
							}
							continue
						}
						if rt := inferLeafReturnTypeWithICs(tgt.Proto, nil); rt != TUnknown && b.mergeSlotType(a, rt) {
							changed = true
						}
						continue
					}
					if sc := b.findSelfCallForCall(pc, a); sc != nil {
						rt := inferLeafReturnTypeWithICs(sc.MethodProto, sc.CalleeFieldICs)
						if sc.Alt != nil {
							rt2 := inferLeafReturnTypeWithICs(sc.Alt.MethodProto, sc.Alt.CalleeFieldICs)
							if rt == TUnknown {
								rt = rt2
							} else if rt2 != TUnknown && rt2 != rt {
								if (rt == TInt && rt2 == TFloat) || (rt == TFloat && rt2 == TInt) {
									rt = TFloat
								}
							}
						}
						if rt == TUnknown && b.protoFloat {
							rt = TFloat
						}
						if rt != TUnknown && b.mergeSlotType(a, rt) {
							changed = true
						}
						continue
					}
				}
				// math.sqrt always returns float64; math.abs returns float64 on float or int on int.
				if b.mergeSlotType(a, TFloat) {
					changed = true
				}
			}
		}
		if b.virt != nil && b.propagateVirtTypes() {
			changed = true
		}
		if !changed {
			break
		}
	}

	// Default any still-unknown array kinds using proto-wide float hint (arrFloat if proto uses floats, else arrInt).
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		switch w.Op() {
		case bytecode.OP_GETI, bytecode.OP_GETTABLE:
			if b.closureGetTable[pc] != nil {
				continue
			}
			tbl := uint8(w.B())
			if b.arrKindMap[tbl] == TUnknown {
				def := TArrInt
				if b.protoFloat {
					def = TArrFloat
				}
				b.arrKindMap[tbl] = def
				if b.slotType[uint8(w.A())] == TUnknown {
					b.slotType[uint8(w.A())] = def.ElemType()
				}
			}
		case bytecode.OP_SETI, bytecode.OP_SETTABLE:
			tbl := uint8(w.A())
			if b.arrKindMap[tbl] == TUnknown {
				def := TArrInt
				if b.protoFloat {
					def = TArrFloat
				}
				b.arrKindMap[tbl] = def
			}
		}
	}

	// One final propagation pass after defaulting unknown arrays.
	for pass := 0; pass < 3; pass++ {
		localInt := make(map[uint8]bool, 8)
		localTypeOf := func(slot uint8) Type {
			if localInt[slot] {
				return TInt
			}
			return b.slotType[slot]
		}
		for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
			if scanBlkStarts[pc] {
				clear(localInt)
			}
			w := b.code[pc]
			if isMMBinOp(w.Op()) || (pc > b.cand.BodyPC && isCompareOrTestOp(b.code[pc-1].Op()) && w.Op() == bytecode.OP_JMP) {
				continue
			}
			a := uint8(w.A())
			delete(localInt, a)
			switch w.Op() {
			case bytecode.OP_LOADI:
				localInt[a] = true
			case bytecode.OP_LOADK:
				if k := b.p.Consts[w.Bx()]; k.Kind == bytecode.ConstInt {
					localInt[a] = true
				}
			case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR,
				bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI,
				bytecode.OP_BNOT:
				localInt[a] = true
			case bytecode.OP_GETUPVAL:
				if ak := b.upvArrKind[w.B()]; ak != TUnknown {
					b.setArrKind(a, ak)
				}
			case bytecode.OP_MOVE:
				if t := localTypeOf(uint8(w.B())); t != TUnknown {
					if t == TInt {
						localInt[a] = true
					}
					b.mergeSlotType(a, t)
				}
			case bytecode.OP_GETI, bytecode.OP_GETTABLE:
				if b.closureGetTable[pc] != nil {
					continue
				}
				if ak := b.arrKindMap[uint8(w.B())]; ak != TUnknown {
					et := ak.ElemType()
					if ak == TArrGeneric {
						et = TTable
					}
					if et == TInt {
						localInt[a] = true
					}
					if et != TUnknown {
						b.mergeSlotType(a, et)
					}
				}
			case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_IDIV, bytecode.OP_MOD:
				if rt := combineNumType(localTypeOf(uint8(w.B())), localTypeOf(uint8(w.C()))); rt != TUnknown {
					if rt == TInt {
						localInt[a] = true
					}
					b.mergeSlotType(a, rt)
				}
			case bytecode.OP_ADDI, bytecode.OP_UNM:
				if bt := localTypeOf(uint8(w.B())); bt == TInt || bt == TFloat {
					if bt == TInt {
						localInt[a] = true
					}
					b.mergeSlotType(a, bt)
				}
			case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK:
				kt := TUnknown
				if k := b.p.Consts[w.C()]; k.Kind == bytecode.ConstInt {
					kt = TInt
				} else if k.Kind == bytecode.ConstFloat {
					kt = TFloat
				}
				if rt := combineNumType(localTypeOf(uint8(w.B())), kt); rt != TUnknown {
					if rt == TInt {
						localInt[a] = true
					}
					b.mergeSlotType(a, rt)
				}
			}
		}
	}
		if b.escSmall != nil && !b.checkEscSmallFieldTypes(b.escSmall) {
			return false
		}
	return true
}

func (b *loopBuilder) seedPreLoopTypes() {
	// Scan instructions before EntryPC (linear seed for local initializers, outer for-loops & array stores).
	for pc := 0; pc < b.cand.EntryPC; pc++ {
		w := b.code[pc]
		a := uint8(w.A())
		switch w.Op() {
		case bytecode.OP_LOADI:
			b.slotType[a] = TInt
		case bytecode.OP_LOADF:
			b.slotType[a] = TFloat
		case bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			b.slotType[a] = TBool
		case bytecode.OP_LOADK:
			k := b.p.Consts[w.Bx()]
			if k.Kind == bytecode.ConstInt {
				b.slotType[a] = TInt
			} else if k.Kind == bytecode.ConstFloat {
				b.slotType[a] = TFloat
			}
		case bytecode.OP_FORPREP:
			// Outer integer `for` loop index variable R[A+2] is TInt unless initialized from float.
			if b.slotType[a] != TFloat && b.slotType[a+1] != TFloat && b.slotType[a+2] != TFloat {
				b.slotType[a+2] = TInt
			}
		case bytecode.OP_DIV, bytecode.OP_DIVK:
			b.slotType[a] = TFloat
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_IDIV, bytecode.OP_MOD:
			if rt := combineNumType(b.slotType[uint8(w.B())], b.slotType[uint8(w.C())]); rt != TUnknown {
				b.slotType[a] = rt
			}
		case bytecode.OP_ADDI, bytecode.OP_UNM:
			if bt := b.slotType[uint8(w.B())]; bt == TInt || bt == TFloat {
				b.slotType[a] = bt
			}
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK:
			kt := TUnknown
			if k := b.p.Consts[w.C()]; k.Kind == bytecode.ConstInt {
				kt = TInt
			} else if k.Kind == bytecode.ConstFloat {
				kt = TFloat
			}
			if rt := combineNumType(b.slotType[uint8(w.B())], kt); rt != TUnknown {
				b.slotType[a] = rt
			}
		case bytecode.OP_MOVE:
			if t := b.slotType[uint8(w.B())]; t != TUnknown {
				b.slotType[a] = t
			}
		case bytecode.OP_GETI, bytecode.OP_GETTABLE:
			if ak := b.arrKindMap[uint8(w.B())]; ak != TUnknown {
				if et := ak.ElemType(); et != TUnknown {
					b.slotType[a] = et
				}
			}
		case bytecode.OP_SETI, bytecode.OP_SETTABLE:
			vt := b.rhsType(w)
			if vt == TInt || vt == TFloat || vt == TBool {
				b.arrKindMap[a] = elemToArrType(vt)
			}
		}
	}
}

func (b *loopBuilder) findSelfCallForCall(callPC int, a uint8) *SelfCall {
	if b.fb == nil || len(b.fb.SelfCalls) == 0 {
		return nil
	}
	for back := callPC - 1; back >= b.cand.BodyPC; back-- {
		bw := b.code[back]
		if bw.Op() == bytecode.OP_SELF && uint8(bw.A()) == a {
			return b.fb.SelfCalls[back]
		}
		if b.instWritesSlot(bw, a) {
			return nil
		}
	}
	return nil
}

// resolveCallSource traces OP_MOVE chains backwards from callPC-1 inside the loop body
// to find either an OP_GETUPVAL (fromLocal=false) or a loop-invariant local register (fromLocal=true).
func (b *loopBuilder) resolveCallSource(callPC int, a uint8) (fromLocal bool, srcIdx int, ok bool) {
	cur := a
	for back := callPC - 1; back >= b.cand.BodyPC; back-- {
		bw := b.code[back]
		op := bw.Op()
		if op == bytecode.OP_GETUPVAL && uint8(bw.A()) == cur {
			return false, bw.B(), true
		}
		if op == bytecode.OP_MOVE && uint8(bw.A()) == cur {
			cur = uint8(bw.B())
			continue
		}
		if b.instWritesSlot(bw, cur) {
			return false, -1, false
		}
	}
	if !b.written[cur] {
		return true, int(cur), true
	}
	return false, -1, false
}

func (b *loopBuilder) isFusedStrSub(pc int, a uint8, bArg int) bool {
	if b.fb == nil || bArg != 4 || pc+1 >= b.cand.EndPC {
		return false
	}
	w := b.code[pc]
	if w.Op() != bytecode.OP_CALL || (w.C() != 0 && w.C() != 2) {
		return false
	}
	ic, ok := b.fb.IntrinsicCalls[pc]
	if !ok || ic.Kind != IntrinsicStrSub || (ic.FromLocal && b.written[uint8(ic.SrcIdx)]) {
		return false
	}
	nw := b.code[pc+1]
	if nw.Op() != bytecode.OP_CALL || nw.C() != 2 {
		return false
	}
	nic, ok := b.fb.IntrinsicCalls[pc+1]
	if !ok || nic.Kind != IntrinsicStrByte || (nic.FromLocal && b.written[uint8(nic.SrcIdx)]) {
		return false
	}
	if w.C() == 0 {
		return nw.B() == 0 && uint8(nw.A())+1 == a
	}
	return nw.B() == 2 && uint8(nw.A())+1 == a
}

func (b *loopBuilder) isSupportedCall(pc int, a uint8, bArg int) bool {
	if b.code[pc].C() == 1 {
		if b.fb != nil {
			if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil {
				if tgt.IsPCall {
					if tgt.IsPCallError {
						if bArg != 2 && bArg != 3 {
							return false
						}
						if tgt.FromLocal {
							if b.written[tgt.LocalSlot] {
								return false
							}
						} else if !tgt.FromUpval {
							return false
						}
						ic, ok := b.fb.IntrinsicCalls[pc]
						return ok && ic.Kind == IntrinsicPCallError && (!ic.FromLocal || !b.written[uint8(ic.SrcIdx)])
					}
					if !CanInlinePCallTarget(tgt, 1) ||
						tgt.NumParams > 3 || bArg < 2+tgt.NumParams || bArg-2 > 3 {
						return false
					}
					if tgt.FromLocal {
						if b.written[tgt.LocalSlot] {
							return false
						}
					} else if !tgt.FromUpval {
						return false
					}
					ic, ok := b.fb.IntrinsicCalls[pc]
					return ok && ic.Kind == IntrinsicPCall && (!ic.FromLocal || !b.written[uint8(ic.SrcIdx)])
				}
				if b.canFuseVoidCallback(tgt, pc) {
					b.voidCallback = tgt
					return true
				}
				if canInlineEmptyLeafProto(tgt.Proto) || canInlineLeafProtoTarget(tgt) {
					if tgt.FromArrTable {
						if b.closureGetTable[tgt.GetTablePC] != tgt {
							return false
						}
					} else if tgt.FromLocal {
						if b.written[tgt.LocalSlot] {
							return false
						}
					} else if !tgt.FromUpval {
						return false
					}
					return bArg-1 >= tgt.NumParams && (bArg-1 == tgt.NumParams || bArg-1 <= 3)
				}
			}
		}
		return false
	}
	if b.fb != nil {
		if sc := b.findSelfCallForCall(pc, a); sc != nil && canInlineLeafProtoWithICs(sc.MethodProto, sc.CalleeFieldICs, sc.HasAbsUpval, int(sc.AbsUpvalIdx)) {
			if sc.Alt != nil {
				if !sc.IsProtoVal || !sc.Alt.IsProtoVal || sc.HasAbsUpval || sc.Alt.HasAbsUpval ||
					sc.NumParams != sc.Alt.NumParams ||
					!canInlineLeafProtoWithICs(sc.Alt.MethodProto, sc.Alt.CalleeFieldICs, false, -1) {
					return false
				}
				if _, _, ok1 := packSelfFieldChecks(sc); !ok1 {
					return false
				}
				if _, _, ok2 := packSelfFieldChecks(sc.Alt); !ok2 {
					return false
				}
			}
			return bArg-1 == sc.NumParams
		}
		if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil {
			if tgt.IsPCall {
				cArg := b.code[pc].C()
				if tgt.IsPCallError {
					if (cArg != 1 && cArg != 2) || (bArg != 2 && bArg != 3) {
						return false
					}
					if tgt.FromLocal {
						if b.written[tgt.LocalSlot] {
							return false
						}
					} else if !tgt.FromUpval {
						return false
					}
					ic, ok := b.fb.IntrinsicCalls[pc]
					return ok && ic.Kind == IntrinsicPCallError && (!ic.FromLocal || !b.written[uint8(ic.SrcIdx)])
				}
				if !CanInlinePCallTarget(tgt, cArg) ||
					tgt.NumParams > 3 || bArg < 2+tgt.NumParams || bArg-2 > 3 {
					return false
				}
				if tgt.FromLocal {
					if b.written[tgt.LocalSlot] {
						return false
					}
				} else if !tgt.FromUpval {
					return false
				}
				ic, ok := b.fb.IntrinsicCalls[pc]
				return ok && ic.Kind == IntrinsicPCall && (!ic.FromLocal || !b.written[uint8(ic.SrcIdx)])
			}
			if canInlineLeafProtoTarget(tgt) {
				if tgt.FromArrTable {
					if b.closureGetTable[tgt.GetTablePC] != tgt {
						return false
					}
				} else if tgt.FromLocal && b.written[tgt.LocalSlot] {
					return false
				}
				return bArg-1 == tgt.NumParams || (tgt.NumParams <= 3 && bArg-1 >= tgt.NumParams && bArg-1 <= 3)
			}
		}
		if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind != IntrinsicNone {
			if ic.FromLocal && b.written[uint8(ic.SrcIdx)] {
				return false
			}
			switch ic.Kind {
			case IntrinsicSqrt, IntrinsicAbs:
				return bArg == 2
			case IntrinsicStrByte:
				return bArg == 2 || bArg == 3 || (bArg == 0 && pc > b.cand.BodyPC && b.isFusedStrSub(pc-1, a+1, b.code[pc-1].B()))
			case IntrinsicStrSub:
				return b.isFusedStrSub(pc, a, bArg)
			}
		}
	}
	return false
}

func (b *loopBuilder) computeLiveOut() {
	// Exact CFG backward bitvector liveness when MaxStackSize <= 64.
	if b.p.MaxStackSize <= 64 && len(b.code) > 0 {
		n := len(b.code)
		maxS := int(b.p.MaxStackSize)
		var allBits uint64
		if maxS >= 64 {
			allBits = ^uint64(0)
		} else {
			allBits = (uint64(1) << uint(maxS)) - 1
		}
		bit := func(s int) uint64 {
			if s < 0 || s >= 64 {
				return 0
			}
			return uint64(1) << uint(s)
		}
		rangeBits := func(lo, hi int) uint64 {
			var m uint64
			for s := lo; s < hi && s < 64; s++ {
				if s >= 0 {
					m |= uint64(1) << uint(s)
				}
			}
			return m
		}
		useMask := make([]uint64, n)
		defMask := make([]uint64, n)
		succs := make([][2]int, n)
		for pc := 0; pc < n; pc++ {
			succs[pc] = [2]int{-1, -1}
			w := b.code[pc]
			op := w.Op()
			if isMMBinOp(op) || op == bytecode.OP_EXTRAARG || op == bytecode.OP_VARARGPREP {
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				continue
			}
			a := int(w.A())
			switch op {
			case bytecode.OP_RETURN0:
				// no succ
			case bytecode.OP_RETURN1:
				useMask[pc] = bit(a)
			case bytecode.OP_RETURN:
				bArg := w.B()
				if bArg == 0 {
					useMask[pc] = rangeBits(a, maxS)
				} else if bArg > 1 {
					useMask[pc] = rangeBits(a, a+bArg-1)
				}
			case bytecode.OP_TAILCALL:
				bArg := w.B()
				if bArg == 0 {
					useMask[pc] = rangeBits(a, maxS)
				} else {
					useMask[pc] = rangeBits(a, a+bArg)
				}
			case bytecode.OP_CALL:
				bArg, cArg := w.B(), w.C()
				if bArg == 0 {
					useMask[pc] = rangeBits(a, maxS)
				} else {
					useMask[pc] = rangeBits(a, a+bArg)
				}
				if cArg == 0 {
					defMask[pc] = rangeBits(a, maxS)
				} else if cArg >= 2 {
					defMask[pc] = rangeBits(a, a+cArg-1)
				}
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK, bytecode.OP_LOADKX,
				bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE, bytecode.OP_GETUPVAL, bytecode.OP_GETTABUP,
				bytecode.OP_NEWTABLE:
				defMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_LFALSESKIP:
				defMask[pc] = bit(a)
				if pc+2 < n {
					succs[pc][0] = pc + 2
				}
			case bytecode.OP_LOADNIL:
				defMask[pc] = rangeBits(a, a+w.B()+1)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_CLOSURE:
				bx := w.Bx()
				if bx >= 0 && bx < len(b.p.Protos) {
					for _, uv := range b.p.Protos[bx].Upvalues {
						if uv.InStack != 0 {
							useMask[pc] |= bit(int(uv.Idx))
						}
					}
				}
				defMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_MOVE, bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
				bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK, bytecode.OP_BANDK, bytecode.OP_BORK,
				bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_UNM, bytecode.OP_BNOT,
				bytecode.OP_NOT, bytecode.OP_LEN, bytecode.OP_GETI, bytecode.OP_GETFIELD:
				useMask[pc] = bit(int(w.B()))
				defMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV,
				bytecode.OP_MOD, bytecode.OP_POW, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR,
				bytecode.OP_SHL, bytecode.OP_SHR, bytecode.OP_GETTABLE:
				useMask[pc] = bit(int(w.B())) | bit(int(w.C()))
				defMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_SELF:
				useMask[pc] = bit(int(w.B()))
				if !w.K() {
					useMask[pc] |= bit(int(w.C()))
				}
				defMask[pc] = bit(a) | bit(a+1)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_CONCAT:
				useMask[pc] = rangeBits(a, a+w.B())
				defMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_SETTABLE:
				useMask[pc] = bit(a) | bit(int(w.B()))
				if !w.K() {
					useMask[pc] |= bit(int(w.C()))
				}
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_SETI, bytecode.OP_SETFIELD:
				useMask[pc] = bit(a)
				if !w.K() {
					useMask[pc] |= bit(int(w.C()))
				}
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_SETUPVAL:
				useMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_SETTABUP:
				if !w.K() {
					useMask[pc] = bit(int(w.C()))
				}
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_TEST, bytecode.OP_EQK, bytecode.OP_EQI,
				bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
				useMask[pc] = bit(a)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				if pc+2 < n {
					succs[pc][1] = pc + 2
				}
			case bytecode.OP_TESTSET:
				useMask[pc] = bit(int(w.B()))
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				if pc+2 < n {
					succs[pc][1] = pc + 2
				}
			case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
				useMask[pc] = bit(a) | bit(int(w.B()))
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				if pc+2 < n {
					succs[pc][1] = pc + 2
				}
			case bytecode.OP_JMP:
				tgt := pc + 1 + w.SJ()
				if tgt >= 0 && tgt < n {
					succs[pc][0] = tgt
				}
			case bytecode.OP_FORPREP:
				useMask[pc] = bit(a) | bit(a+1) | bit(a+2)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				if tgt := pc + 1 + w.Bx(); tgt >= 0 && tgt < n {
					succs[pc][1] = tgt
				}
			case bytecode.OP_FORLOOP:
				useMask[pc] = bit(a) | bit(a+1) | bit(a+2)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				if tgt := pc + 1 - w.Bx(); tgt >= 0 && tgt < n {
					succs[pc][1] = tgt
				}
			case bytecode.OP_TFORPREP:
				useMask[pc] = rangeBits(a, a+4)
				if tgt := pc + 1 + w.Bx(); tgt >= 0 && tgt < n {
					succs[pc][0] = tgt
				}
			case bytecode.OP_TFORCALL:
				useMask[pc] = rangeBits(a, a+4)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			case bytecode.OP_TFORLOOP:
				useMask[pc] = rangeBits(a, a+4)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
				if tgt := pc + 1 - w.Bx(); tgt >= 0 && tgt < n {
					succs[pc][1] = tgt
				}
			case bytecode.OP_CLOSE, bytecode.OP_TBC:
				useMask[pc] = rangeBits(a, maxS)
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			default:
				useMask[pc] = allBits
				if pc+1 < n {
					succs[pc][0] = pc + 1
				}
			}
		}
		liveIn := make([]uint64, n)
		for {
			changed := false
			for pc := n - 1; pc >= 0; pc-- {
				var out uint64
				if s0 := succs[pc][0]; s0 >= 0 {
					out |= liveIn[s0]
				}
				if s1 := succs[pc][1]; s1 >= 0 {
					out |= liveIn[s1]
				}
				in := useMask[pc] | (out &^ defMask[pc])
				if in != liveIn[pc] {
					liveIn[pc] = in
					changed = true
				}
			}
			if !changed {
				break
			}
		}
		if b.cand.BodyPC >= 0 && b.cand.BodyPC < n {
			b.liveInEntry = liveIn[b.cand.BodyPC]
			b.hasLiveInfo = true
		}
		b.liveInPC = liveIn
		var exitLive uint64
		if b.cand.ExitPC >= 0 && b.cand.ExitPC < n {
			exitLive |= liveIn[b.cand.ExitPC]
		}
		for pc := b.cand.BodyPC; pc <= b.cand.EndPC && pc < n; pc++ {
			w := b.code[pc]
			switch w.Op() {
			case bytecode.OP_JMP:
				tgt := pc + 1 + w.SJ()
				if (tgt < b.cand.EntryPC || tgt >= b.cand.ExitPC) && tgt >= 0 && tgt < n {
					exitLive |= liveIn[tgt]
				}
			case bytecode.OP_RETURN0, bytecode.OP_RETURN1, bytecode.OP_RETURN:
				exitLive |= liveIn[pc]
				if w.K() {
					exitLive |= allBits
				}
			}
		}
		b.exitLiveMask = exitLive
		for slotIdx := range 64 {
			if !b.written[slotIdx] {
				continue
			}
			slot := uint8(slotIdx)
			if b.cand.Kind == LoopForInt {
				if slot < b.cand.ForBase && ((exitLive>>slot)&1) != 0 {
					b.liveOut[slot] = true
				}
			} else if ((exitLive >> slot) & 1) != 0 {
				b.liveOut[slot] = true
			}
		}
		return
	}

	// Fallback when MaxStackSize > 64: conservative forward scan after ExitPC.
	// scan [ExitPC, len(code)) plus outer loop ranges before EntryPC).
	// For LoopForInt, any slot < ForBase that is written is considered live-out; temps >= ForBase+3
	// are live-out only if read after ExitPC.
	readAfter := make(map[uint8]bool, 16)
	killed := make(map[uint8]bool, 16)
	stillLinear := true
	markReadSlot := func(slot uint8) {
		if !killed[slot] {
			readAfter[slot] = true
		}
	}
	markReads := func(w bytecode.Instruction) {
		op := w.Op()
		if isMMBinOp(op) {
			return
		}
		// Conservatively mark all operand registers as potentially read unless already killed on the straight-line entry prefix.
		switch op {
		case bytecode.OP_RETURN1:
			markReadSlot(uint8(w.A()))
			stillLinear = false
		case bytecode.OP_RETURN:
			a := uint8(w.A())
			bArg := w.B()
			if bArg == 0 {
				for s := a; s < uint8(b.p.MaxStackSize); s++ {
					markReadSlot(s)
				}
			} else if bArg > 1 {
				for s := a; s < a+uint8(bArg-1); s++ {
					markReadSlot(s)
				}
			}
			stillLinear = false
		case bytecode.OP_CALL, bytecode.OP_TAILCALL:
			a := uint8(w.A())
			bArg := w.B()
			if bArg == 0 {
				for s := a; s < uint8(b.p.MaxStackSize); s++ {
					markReadSlot(s)
				}
			} else {
				for s := a; s < a+uint8(bArg); s++ {
					markReadSlot(s)
				}
			}
			if op == bytecode.OP_TAILCALL {
				stillLinear = false
			} else if stillLinear && w.C() >= 2 {
				for s := a; s < a+uint8(w.C()-1); s++ {
					killed[s] = true
				}
			}
		case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK, bytecode.OP_LOADKX,
			bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE, bytecode.OP_LFALSESKIP,
			bytecode.OP_LOADNIL, bytecode.OP_GETUPVAL:
			if stillLinear {
				if op == bytecode.OP_LOADNIL {
					for s := uint8(w.A()); s <= uint8(w.A())+uint8(w.B()); s++ {
						killed[s] = true
					}
				} else {
					killed[uint8(w.A())] = true
				}
			}
		case bytecode.OP_JMP:
			stillLinear = false
		case bytecode.OP_RETURN0, bytecode.OP_EXTRAARG, bytecode.OP_VARARGPREP:
			if op == bytecode.OP_RETURN0 {
				stillLinear = false
			}
		case bytecode.OP_NEWTABLE, bytecode.OP_CLOSURE:
			if stillLinear {
				killed[uint8(w.A())] = true
			}
		case bytecode.OP_FORPREP, bytecode.OP_FORLOOP:
			a := uint8(w.A())
			markReadSlot(a)
			markReadSlot(a + 1)
			markReadSlot(a + 2)
			stillLinear = false
		case bytecode.OP_TFORPREP, bytecode.OP_TFORLOOP, bytecode.OP_TFORCALL:
			a := uint8(w.A())
			for s := a; s <= a+3; s++ {
				markReadSlot(s)
			}
			stillLinear = false
		case bytecode.OP_SETUPVAL:
			markReadSlot(uint8(w.A()))
		case bytecode.OP_TEST, bytecode.OP_EQK, bytecode.OP_EQI,
			bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
			markReadSlot(uint8(w.A()))
			stillLinear = false
		case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
			markReadSlot(uint8(w.A()))
			markReadSlot(uint8(w.B()))
			stillLinear = false
		case bytecode.OP_GETTABUP:
			if stillLinear {
				killed[uint8(w.A())] = true
			}
		case bytecode.OP_SETTABUP:
			if !w.K() {
				markReadSlot(uint8(w.C()))
			}
		case bytecode.OP_SETI, bytecode.OP_SETFIELD:
			markReadSlot(uint8(w.A()))
			if !w.K() {
				markReadSlot(uint8(w.C()))
			}
		case bytecode.OP_SETTABLE:
			markReadSlot(uint8(w.A()))
			markReadSlot(uint8(w.B()))
			if !w.K() {
				markReadSlot(uint8(w.C()))
			}
		case bytecode.OP_MOVE, bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
			bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK, bytecode.OP_BANDK, bytecode.OP_BORK,
			bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_UNM, bytecode.OP_BNOT,
			bytecode.OP_NOT, bytecode.OP_GETI, bytecode.OP_GETFIELD:
			markReadSlot(uint8(w.B()))
			if stillLinear {
				killed[uint8(w.A())] = true
			}
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV,
			bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL,
			bytecode.OP_SHR, bytecode.OP_GETTABLE:
			markReadSlot(uint8(w.B()))
			markReadSlot(uint8(w.C()))
			if stillLinear {
				killed[uint8(w.A())] = true
			}
		default:
			markReadSlot(uint8(w.A()))
			markReadSlot(uint8(w.B()))
			markReadSlot(uint8(w.C()))
			stillLinear = false
		}
	}
	for pc := b.cand.ExitPC; pc < len(b.code); pc++ {
		markReads(b.code[pc])
	}
	if b.cand.Kind == LoopWhile {
		// If this while loop is nested inside an enclosing loop, conservatively scan
		// the enclosing loop body before EntryPC for reads of values written here.
		scanFrom := -1
		for pc := b.cand.ExitPC; pc < len(b.code); pc++ {
			w := b.code[pc]
			var tgt int
			switch w.Op() {
			case bytecode.OP_FORLOOP, bytecode.OP_TFORLOOP:
				tgt = pc + 1 - w.Bx()
			case bytecode.OP_JMP:
				if w.SJ() >= 0 {
					continue
				}
				tgt = pc + 1 + w.SJ()
			default:
				continue
			}
			if tgt <= b.cand.EntryPC && (scanFrom < 0 || tgt < scanFrom) {
				scanFrom = tgt
			}
		}
		if scanFrom >= 0 {
			stillLinear = false
			clear(killed)
			for pc := scanFrom; pc < b.cand.EntryPC; pc++ {
				markReads(b.code[pc])
			}
		}
	}
	maxSlot := int(b.p.MaxStackSize)
	if maxSlot == 0 || maxSlot > 256 {
		maxSlot = 256
	}
	for slotIdx := range maxSlot {
		if !b.written[slotIdx] {
			continue
		}
		slot := uint8(slotIdx)
		if b.cand.Kind == LoopForInt {
			// In Lua 5.5, registers >= ForBase are scoped strictly inside the `for` loop body
			// and are never live after OP_FORLOOP exits.
			if slot < b.cand.ForBase {
				b.liveOut[slot] = true
			}
		} else if readAfter[slot] {
			b.liveOut[slot] = true
		}
	}
}

func (b *loopBuilder) needsPreheaderInit(slot uint8) bool {
	if b.hasLiveInfo && slot < 64 {
		return ((b.liveInEntry >> slot) & 1) != 0
	}
	// If the first reference to slot in block 0 is a write (without reading slot on RHS),
	// and it's a single-block loop, it doesn't need preheader unboxing; otherwise unbox in preheader.
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		if b.instReadsSlot(w, slot) {
			return true
		}
		if b.instWritesSlot(w, slot) {
			return false
		}
		if isCompareOrTestOp(op) || op == bytecode.OP_JMP {
			return true
		}
	}
	return true
}

func (b *loopBuilder) instReadsSlot(w bytecode.Instruction, slot uint8) bool {
	op := w.Op()
	switch op {
	case bytecode.OP_MOVE, bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
		bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK, bytecode.OP_BANDK, bytecode.OP_BORK,
		bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_UNM, bytecode.OP_BNOT,
		bytecode.OP_NOT, bytecode.OP_LEN, bytecode.OP_GETI, bytecode.OP_GETFIELD:
		return uint8(w.B()) == slot
	case bytecode.OP_SELF:
		return uint8(w.B()) == slot || (!w.K() && uint8(w.C()) == slot)
	case bytecode.OP_SETUPVAL:
		return uint8(w.A()) == slot
	case bytecode.OP_SETTABUP:
		return !w.K() && uint8(w.C()) == slot
	case bytecode.OP_TESTSET:
		return uint8(w.B()) == slot
	case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV,
		bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL,
		bytecode.OP_SHR, bytecode.OP_GETTABLE:
		return uint8(w.B()) == slot || uint8(w.C()) == slot
	case bytecode.OP_SETI, bytecode.OP_SETFIELD:
		return uint8(w.A()) == slot || (!w.K() && uint8(w.C()) == slot)
	case bytecode.OP_SETTABLE:
		return uint8(w.A()) == slot || uint8(w.B()) == slot || (!w.K() && uint8(w.C()) == slot)
	case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
		return uint8(w.A()) == slot || uint8(w.B()) == slot
	case bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI,
		bytecode.OP_GEI, bytecode.OP_TEST:
		return uint8(w.A()) == slot
	case bytecode.OP_CALL:
		a := uint8(w.A())
		return slot >= a && slot < a+uint8(w.B())
	}
	return false
}

func (b *loopBuilder) instWritesSlot(w bytecode.Instruction, slot uint8) bool {
	switch w.Op() {
	case bytecode.OP_SETI, bytecode.OP_SETTABLE, bytecode.OP_SETFIELD,
		bytecode.OP_SETUPVAL, bytecode.OP_SETTABUP, bytecode.OP_CLOSE, bytecode.OP_TBC,
		bytecode.OP_TESTSET,
		bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE, bytecode.OP_EQK, bytecode.OP_EQI,
		bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI,
		bytecode.OP_TEST, bytecode.OP_JMP:
		return false
	case bytecode.OP_SELF:
		return uint8(w.A()) == slot || uint8(w.A())+1 == slot
	case bytecode.OP_CALL:
		return w.C() >= 2 && slot >= uint8(w.A()) && slot < uint8(w.A())+uint8(w.C()-1)
	case bytecode.OP_LOADNIL:
		return slot >= uint8(w.A()) && slot <= uint8(w.A())+uint8(w.B())
	default:
		return uint8(w.A()) == slot
	}
}

func (b *loopBuilder) mergeSlotType(slot uint8, t Type) bool {
	if t == TUnknown {
		return false
	}
	cur := b.slotType[slot]
	if cur == t {
		return false
	}
	if cur == TUnknown {
		b.slotType[slot] = t
		return true
	}
	// Float widens Int (e.g., `local sum = 0; sum = sum + float`).
	if (cur == TInt && t == TFloat) || (cur == TFloat && t == TInt) {
		if cur != TFloat {
			b.slotType[slot] = TFloat
			return true
		}
		return false
	}
	return false
}

func (b *loopBuilder) setArrKind(slot uint8, ak Type) bool {
	if ak == TUnknown {
		return false
	}
	cur := b.arrKindMap[slot]
	if cur == ak {
		return false
	}
	if cur == TUnknown {
		b.arrKindMap[slot] = ak
		return true
	}
	// Float widens Int during static inference unless feedback explicitly observed ArrKindInt.
	if cur == TArrInt && ak == TArrFloat && (b.fb == nil || b.fb.ArrKinds[slot] == 0) {
		b.arrKindMap[slot] = TArrFloat
		return true
	}
	return false
}

func (b *loopBuilder) rhsType(w bytecode.Instruction) Type {
	if w.K() {
		k := b.p.Consts[w.C()]
		switch k.Kind {
		case bytecode.ConstInt:
			return TInt
		case bytecode.ConstFloat:
			return TFloat
		case bytecode.ConstTrue, bytecode.ConstFalse:
			return TBool
		}
		return TUnknown
	}
	return b.slotType[uint8(w.C())]
}

func combineNumType(a, c Type) Type {
	if a == TFloat || c == TFloat {
		return TFloat
	}
	if a == TInt && c == TInt {
		return TInt
	}
	return TUnknown
}

func arrKindToType(ak uint8) Type {
	switch ak {
	case ArrKindInt:
		return TArrInt
	case ArrKindFloat:
		return TArrFloat
	case ArrKindBool:
		return TArrBool
	case ArrKindGeneric:
		return TArrGeneric
	default:
		return TUnknown
	}
}

func elemToArrType(et Type) Type {
	switch et {
	case TInt:
		return TArrInt
	case TFloat:
		return TArrFloat
	case TBool:
		return TArrBool
	case TTable:
		return TArrGeneric
	default:
		return TUnknown
	}
}

func (b *loopBuilder) findBlockStarts() []int {
	isStart := make(map[int]bool, 8)
	isStart[b.cand.BodyPC] = true
	if b.cand.InnerWhile != nil {
		if b.cand.InnerWhile.IsFor {
			isStart[b.cand.InnerWhile.EntryPC] = true
			isStart[b.cand.InnerWhile.EndPC] = true
			if b.cand.InnerWhile.EndPC+1 < b.cand.EndPC {
				isStart[b.cand.InnerWhile.EndPC+1] = true
			}
		}
		isStart[b.cand.InnerWhile.BodyPC] = true
	}
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		isStart[iw.BodyPC] = true
		if iw.IsFor {
			isStart[iw.EntryPC] = true
			isStart[iw.EndPC] = true
			if iw.EndPC+1 < b.cand.EndPC {
				isStart[iw.EndPC+1] = true
			}
		} else if iw.TailJmpPC > 0 {
			isStart[iw.EndPC] = true
			if iw.TailJmpPC+1 < b.cand.EndPC {
				isStart[iw.TailJmpPC+1] = true
			}
		} else if iw.EndPC+1 < b.cand.EndPC {
			isStart[iw.EndPC+1] = true
		}
	}
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		if b.innerRepeatTailAt(pc) != nil {
			pc += 2
			continue
		}
		if isCompareOrTestOp(op) {
			if (b.cand.InnerWhile != nil && pc+1 == b.cand.InnerWhile.EndPC && b.code[pc+1].Op() == bytecode.OP_JMP) ||
				(b.innerBackedgeAt(pc+1) != nil && b.code[pc+1].Op() == bytecode.OP_JMP) {
				fall := pc + 2
				if fall >= b.cand.BodyPC && fall < b.cand.EndPC {
					isStart[fall] = true
				}
				pc++
				continue
			}
			if (pc+1 >= b.cand.EndPC && !(b.cand.CondBackedge && pc+1 == b.cand.EndPC)) || b.code[pc+1].Op() != bytecode.OP_JMP {
				return nil
			}
			if b.cand.CondBackedge && pc+1 == b.cand.EndPC {
				pc++
				continue
			}
			target := pc + 2 + b.code[pc+1].SJ()
			fall := pc + 2
			if target >= b.cand.BodyPC && target < b.cand.EndPC {
				isStart[target] = true
			}
			if fall >= b.cand.BodyPC && fall < b.cand.EndPC {
				isStart[fall] = true
			}
			pc++ // skip fused JMP
		} else if op == bytecode.OP_JMP {
			target := pc + 1 + w.SJ()
			if target >= b.cand.BodyPC && target < b.cand.EndPC {
				isStart[target] = true
			}
			nextPC := pc + 1
			if nextPC < b.cand.EndPC && b.isDeadClosePlaceholder(nextPC) {
				nextPC++
			}
			if nextPC < b.cand.EndPC {
				isStart[nextPC] = true
			}
		} else if op == bytecode.OP_LFALSESKIP {
			if pc+2 >= b.cand.BodyPC && pc+2 < b.cand.EndPC {
				isStart[pc+2] = true
			}
			pc++ // skip skipped instruction (usually OP_LOADTRUE)
		} else if op == bytecode.OP_RETURN || op == bytecode.OP_RETURN0 || op == bytecode.OP_RETURN1 {
			if pc+1 < b.cand.EndPC {
				isStart[pc+1] = true
			}
		} else if op == bytecode.OP_CLOSE {
			if b.isDeadClosePlaceholder(pc) {
				continue
			}
			if pc+1 < b.cand.EndPC && b.code[pc+1].Op() == bytecode.OP_JMP {
				pc++ // skip exit JMP paired with OP_CLOSE
			}
			if pc+1 < b.cand.EndPC {
				isStart[pc+1] = true
			}
		}
	}
	var starts []int
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		if isStart[pc] {
			starts = append(starts, pc)
		}
	}
	return starts
}

func (b *loopBuilder) innerForAt(pc int) *InnerWhileLoop {
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		if iw.IsFor && (pc == iw.EntryPC || pc == iw.EndPC) {
			return iw
		}
	}
	return nil
}

func (b *loopBuilder) innerRepeatTailAt(pc int) *InnerWhileLoop {
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		if !iw.IsFor && iw.TailJmpPC > 0 && pc == iw.EndPC {
			return iw
		}
	}
	return nil
}

func (b *loopBuilder) innerBackedgeAt(pc int) *InnerWhileLoop {
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		if !iw.IsFor && iw.TailJmpPC == 0 && pc == iw.EndPC {
			return iw
		}
	}
	return nil
}

// isDeadClosePlaceholder reports whether pc is the unreachable OP_CLOSE 0,1,0
// placeholder emitted by Lua 5.5 immediately after an unconditional `break`/`goto` OP_JMP.
func (b *loopBuilder) isDeadClosePlaceholder(pc int) bool {
	if b.code[pc].Op() != bytecode.OP_CLOSE || pc <= b.cand.BodyPC {
		return false
	}
	prev := b.code[pc-1]
	if prev.Op() != bytecode.OP_JMP {
		return false
	}
	if pc-1 > b.cand.BodyPC && isCompareOrTestOp(b.code[pc-2].Op()) {
		return false
	}
	for scan := b.cand.BodyPC; scan < b.cand.EndPC; scan++ {
		w := b.code[scan]
		if w.Op() == bytecode.OP_JMP && scan+1+w.SJ() == pc {
			return false
		}
	}
	return true
}

// isExitOnlyClose returns true iff pc is a dead OP_CLOSE placeholder or an OP_CLOSE
// immediately followed by an OP_JMP that jumps outside the loop (>= ExitPC).
func (b *loopBuilder) isExitOnlyClose(pc int) bool {
	if b.isDeadClosePlaceholder(pc) {
		return true
	}
	if pc+1 >= b.cand.EndPC {
		return false
	}
	next := b.code[pc+1]
	if next.Op() != bytecode.OP_JMP {
		return false
	}
	return pc+2+next.SJ() >= b.cand.ExitPC
}

// computeCrossBlockSlots returns slots written inside the loop that are read in some basic block
// before being written in that same basic block.
func (b *loopBuilder) computeCrossBlockSlots(blockStarts []int) map[uint8]bool {
	cross := make(map[uint8]bool, 8)
	if len(blockStarts) <= 1 {
		return cross
	}
	for i := range b.cand.InnerLoops {
		iw := &b.cand.InnerLoops[i]
		if iw.IsFor {
			cross[iw.ForBase] = true
			cross[iw.ForBase+1] = true
			cross[iw.ForBase+2] = true
		}
	}
	for bi, startPC := range blockStarts {
		endPC := b.cand.EndPC
		if bi+1 < len(blockStarts) {
			endPC = blockStarts[bi+1]
		}
		defHere := make(map[uint8]bool, 8)
		for pc := startPC; pc < endPC; pc++ {
			w := b.code[pc]
			op := w.Op()
			if isMMBinOp(op) || (pc > startPC && isCompareOrTestOp(b.code[pc-1].Op()) && op == bytecode.OP_JMP) {
				continue
			}
			if op == bytecode.OP_CLOSE {
				if b.isDeadClosePlaceholder(pc) {
					continue
				}
				break
			}
			maxSlot := int(b.p.MaxStackSize)
			if maxSlot == 0 || maxSlot > 256 {
				maxSlot = 256
			}
			for slotIdx := range maxSlot {
				if !b.written[slotIdx] {
					continue
				}
				slot := uint8(slotIdx)
				if !defHere[slot] && b.instReadsSlot(w, slot) {
					cross[slot] = true
				}
			}
			for slotIdx := range maxSlot {
				if !b.written[slotIdx] {
					continue
				}
				slot := uint8(slotIdx)
				if b.instWritesSlot(w, slot) {
					defHere[slot] = true
				}
			}
		}
	}
	return cross
}

// isFloatWideningOnly reports whether every path through the loop unconditionally updates slot
// with a float-producing op (or float constant) and reads slot only in float arithmetic, so an
// incoming integer 0 (e.g. `local sum = 0`) widens to float64 without changing integer-overflow
// or conditional math.type semantics. Conservatively limited to single-block loops where the
// slot is written by OP_ADD/OP_SUB/OP_MUL/OP_DIV with a float-typed other operand.
func (b *loopBuilder) isFloatWideningOnly(slot uint8, blockStarts []int) bool {
	if len(blockStarts) != 1 {
		return false
	}
	sawRead := false
	sawUncondFloatWrite := false
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) || (pc > b.cand.BodyPC && isCompareOrTestOp(b.code[pc-1].Op()) && op == bytecode.OP_JMP) {
			continue
		}
		if b.instReadsSlot(w, slot) {
			sawRead = true
			// First read before any write must be paired with a definitely-float operand (not int+int!).
			switch op {
			case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL:
				other := uint8(w.C())
				if other == slot {
					other = uint8(w.B())
				}
				if b.slotType[other] != TFloat || sawUncondFloatWrite {
					return false
				}
				if uint8(w.A()) != slot {
					return false
				}
				sawUncondFloatWrite = true
			case bytecode.OP_DIV:
				if uint8(w.A()) != slot {
					return false
				}
				sawUncondFloatWrite = true
			case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK:
				if b.p.Consts[w.C()].Kind != bytecode.ConstFloat || uint8(w.A()) != slot {
					return false
				}
				sawUncondFloatWrite = true
			default:
				return false
			}
			continue
		}
		if b.instWritesSlot(w, slot) {
			return false
		}
	}
	return sawRead && sawUncondFloatWrite
}

func (b *loopBuilder) markIntConstFloat(id ValID) {
	if b.intConstFloat == nil {
		b.intConstFloat = make(map[ValID]bool, 4)
	}
	b.intConstFloat[id] = true
}

// buildDefFloatAnalysis builds a lookup of SSA definitions across Preheader and the provided
// body blocks, plus a sound inductive set of TFloat LoopVars guaranteed to hold tagFloat on
// every iteration (strictly guarded at entry and only ever written with definitely-float values).
func (b *loopBuilder) buildDefFloatAnalysis(blocks ...*Block) (map[ValID]*Inst, func(ValID) bool) {
	total := len(b.reg.Preheader)
	for _, blk := range blocks {
		if blk != nil {
			total += len(blk.Insts)
		}
	}
	defs := make(map[ValID]*Inst, total)
	for i := range b.reg.Preheader {
		in := &b.reg.Preheader[i]
		defs[in.ID] = in
	}
	for _, blk := range blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			defs[in.ID] = in
		}
	}

	varSafe := make([]bool, len(b.reg.Vars))
	isDefFloatWith := func(id ValID, useVarSafe bool) bool {
		memo := make(map[ValID]bool, 16)
		seen := make(map[ValID]bool, 16)
		var dfs func(ValID) bool
		dfs = func(cur ValID) bool {
			if cur == NoVal {
				return false
			}
			if v, ok := memo[cur]; ok {
				return v
			}
			if seen[cur] {
				return false
			}
			seen[cur] = true
			in := defs[cur]
			res := false
			if in != nil && in.Type == TFloat {
				switch in.Op {
				case OpConstFloat:
					res = !b.intConstFloat[cur]
				case OpUnboxFloat, OpGuardUpvalFlt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadSlotFloat, OpLoadSlotNumFloat, OpGuardMetaIndexLeaf, OpLoadProtoField, OpDivF, OpSqrtF:
					res = true
				case OpNegF, OpAbsF:
					res = dfs(in.Args[0])
				case OpAddF, OpSubF, OpMulF:
					res = dfs(in.Args[0]) || dfs(in.Args[1])
				case OpSelectF:
					res = dfs(in.Args[1]) && dfs(in.Args[2])
				case OpGetVar:
					if useVarSafe {
						vi := int(in.AuxIdx)
						if vi >= 0 && vi < len(varSafe) && varSafe[vi] {
							res = true
						}
					}
				}
			}
			delete(seen, cur)
			memo[cur] = res
			return res
		}
		return dfs(id)
	}

	for vi, lv := range b.reg.Vars {
		if lv.Type == TFloat && !lv.AcceptIntInit && !lv.ZeroInit && isDefFloatWith(lv.InitVal, false) {
			varSafe[vi] = true
		}
	}
	for {
		changed := false
		for _, blk := range blocks {
			if blk == nil {
				continue
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Op != OpSetVar {
					continue
				}
				vi := int(in.AuxIdx)
				if vi >= 0 && vi < len(varSafe) && varSafe[vi] && !isDefFloatWith(in.Args[0], true) {
					varSafe[vi] = false
					changed = true
				}
			}
		}
		if !changed {
			break
		}
	}

	return defs, func(id ValID) bool {
		return isDefFloatWith(id, true)
	}
}

func (b *loopBuilder) checkFirstUseWidensFloat(blk *Block, vi int, isDefFloat func(ValID) bool) bool {
	getID := NoVal
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Op == OpSetVar && int(in.AuxIdx) == vi {
			return false
		}
		if in.Op == OpGetVar && int(in.AuxIdx) == vi {
			getID = in.ID
			break
		}
	}
	if getID == NoVal {
		return false
	}
	sawWidening := false
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.ID == getID {
			continue
		}
		used := false
		for k := uint8(0); k < in.NumArgs; k++ {
			if in.Args[k] == getID {
				used = true
				break
			}
		}
		if !used {
			continue
		}
		switch in.Op {
		case OpAddF, OpSubF, OpMulF:
			other := in.Args[1]
			if other == getID {
				other = in.Args[0]
			}
			if other == getID || !isDefFloat(other) {
				return false
			}
			sawWidening = true
		case OpDivF:
			sawWidening = true
		default:
			return false
		}
	}
	return sawWidening
}

// validateNumFloatInits verifies on the lowered SSA IR that every OpUnboxNumFloat LoopVar
// is genuinely widened to float by its first use (never just because of a dead-branch TFloat
// hint backward-propagated onto an OpIntToFloat integer expression). Any var failing this
// proof is downgraded to strict OpUnboxFloat so incoming integer values stay exact integers.
func (b *loopBuilder) validateNumFloatInits() {
	if b.reg == nil || !b.reg.HasNumFloatInit {
		return
	}
	if len(b.reg.Blocks) != 1 || b.reg.Blocks[0] == nil {
		for vi, lv := range b.reg.Vars {
			if lv.AcceptIntInit {
				for i := range b.reg.Preheader {
					if b.reg.Preheader[i].ID == lv.InitVal {
						b.reg.Preheader[i].Op = OpUnboxFloat
						break
					}
				}
				b.reg.Vars[vi].AcceptIntInit = false
			}
		}
		b.reg.HasNumFloatInit = false
		return
	}
	blk := b.reg.Blocks[0]
	defs, isDefFloat := b.buildDefFloatAnalysis(blk)
	hasNum := false
	for vi, lv := range b.reg.Vars {
		if !lv.AcceptIntInit {
			continue
		}
		if !b.checkFirstUseWidensFloat(blk, vi, isDefFloat) {
			if in := defs[lv.InitVal]; in != nil && in.Op == OpUnboxNumFloat {
				in.Op = OpUnboxFloat
			}
			b.reg.Vars[vi].AcceptIntInit = false
			continue
		}
		hasNum = true
	}
	b.reg.HasNumFloatInit = hasNum
}

// validateWidenedNestedFloats verifies that every outer-prefix OP_LOADI widened to
// OpConstFloat in buildNestedFor is genuinely widened by a definitely-float operand
// on its first use inside the inner loop body.
func (b *loopBuilder) validateWidenedNestedFloats(innerBlk *Block) bool {
	if len(b.widenedFloat) == 0 {
		return true
	}
	_, isDefFloat := b.buildDefFloatAnalysis(b.reg.Blocks[0], innerBlk)
	for slot := range b.widenedFloat {
		vi, ok := b.varIdx[slot]
		if !ok {
			return false
		}
		if !b.checkFirstUseWidensFloat(innerBlk, vi, isDefFloat) {
			return false
		}
	}
	return true
}

// lowerBlock lowers bytecode instructions in [startPC, endPC) into typed SSA instructions on blk.
func (b *loopBuilder) lowerBlock(blk *Block, startPC, endPC int, pcToBlock map[int]int) bool {
	b.curSlot = make(map[uint8]ValID, 16)
	b.curShapes = make(map[ValID]shapeCacheEntry, 4)
	b.curShapesDyn = make(map[dynShapeKey]ValID, 4)
	b.curSelf = make(map[uint8]*SelfCall, 4)
	b.curSelfShape = make(map[uint8]ValID, 4)
	b.curSelfAltShape = make(map[uint8]ValID, 4)
	b.curStrSub = make(map[uint8]strSubPending, 2)
	b.restoreVirtEntry(startPC)
	b.restoreCondErrEntry(blk.ID)

	// Materialize OpGetVar for LoopVars at block entry only lazily on read so unused vars aren't loaded.
	for pc := startPC; pc < endPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		if handled, ok := b.lowerVirtInst(blk, w, pc); handled {
			if !ok {
				return false
			}
			continue
		}
		if b.escSmall != nil {
			if b.escSmall.skipPCs[pc] {
				continue
			}
			if rec, ok := b.escSmall.recs[pc]; ok {
				if !b.lowerEscSmallNew(blk, rec, pc) {
					return false
				}
				continue
			}
			if rec, ok := b.escSmall.storeRec[pc]; ok {
				if !b.lowerEscSmallStore(blk, rec, pc) {
					return false
				}
				continue
			}
		}
		if iw := b.innerRepeatTailAt(pc); iw != nil {
			tb, ok := pcToBlock[iw.BodyPC]
			if !ok {
				return false
			}
			blk.Term = Term{Kind: TermJump, Succ: [2]int{tb, -1}, DeoptPC: iw.TailJmpPC, PollPC: iw.BodyPC}
			return true
		}
		var activeIW *InnerWhileLoop
		if b.cand.InnerWhile != nil && b.cand.InnerWhile.IsFor && (pc == b.cand.InnerWhile.EntryPC || pc == b.cand.InnerWhile.EndPC) {
			activeIW = b.cand.InnerWhile
		} else if iw := b.innerForAt(pc); iw != nil {
			activeIW = iw
		}
		if activeIW != nil {
			iw := activeIW
			ib := iw.ForBase
			ensureTarget := func(tpc int) (int, bool) {
				if tpc >= b.cand.ExitPC {
					nb := &Block{ID: len(b.reg.Blocks), StartPC: tpc, Term: Term{Kind: TermExit, ExitTargetPC: tpc, DeoptPC: pc}}
					b.reg.Blocks = append(b.reg.Blocks, nb)
					return nb.ID, true
				}
				if tpc == b.cand.EndPC {
					nb := &Block{ID: len(b.reg.Blocks), StartPC: tpc, Term: Term{Kind: TermBackedge, DeoptPC: b.cand.EndPC}}
					b.reg.Blocks = append(b.reg.Blocks, nb)
					return nb.ID, true
				}
				tb, ok := pcToBlock[tpc]
				return tb, ok
			}
			bodyBlk, okB := pcToBlock[iw.BodyPC]
			afterBlk, okA := ensureTarget(iw.EndPC + 1)
			if !okB || !okA {
				return false
			}
			if pc == iw.EntryPC {
				loV, ok1 := b.readSlot(blk, ib, TInt, pc)
				hiV, ok2 := b.readSlot(blk, ib+1, TInt, pc)
				if !ok1 || !ok2 {
					return false
				}
				if loC, isLC := b.constIntOf(loV); isLC {
					if hiC, isHC := b.constIntOf(hiV); isHC && loC <= hiC && iw.ConstStep == 1 {
						// Guard against int64 overflow when computing trip count.
						diff := uint64(hiC) - uint64(loC)
						if diff < 256 {
							b.reg.InnerWhileConstIters = int64(diff) + 1
						}
					}
				}
				oneV := b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: iw.ConstStep, DeoptPC: pc})
				cntV := b.emitBody(blk, Inst{Op: OpSubI, Type: TInt, Args: [3]ValID{hiV, loV, NoVal}, NumArgs: 2, DeoptPC: pc})
				b.writeSlot(blk, ib, cntV, pc)
				b.writeSlot(blk, ib+1, oneV, pc)
				b.writeSlot(blk, ib+2, loV, pc)
				cmpV := b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, AuxCond: CmpLE, Args: [3]ValID{loV, hiV, NoVal}, NumArgs: 2, DeoptPC: pc})
				blk.Term = Term{Kind: TermCondBr, CondVal: cmpV, Succ: [2]int{bodyBlk, afterBlk}, DeoptPC: pc}
				return true
			}
			// OP_FORLOOP: if cnt != 0, enter step trampoline (cnt--, idx += step) then back to BodyPC.
			cntV, ok1 := b.readSlot(blk, ib, TInt, pc)
			if !ok1 {
				return false
			}
			zeroV := b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: 0, DeoptPC: pc})
			cmpV := b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, AuxCond: CmpNE, Args: [3]ValID{cntV, zeroV, NoVal}, NumArgs: 2, DeoptPC: pc})
			stepBlk := &Block{ID: len(b.reg.Blocks), StartPC: iw.EndPC}
			b.reg.Blocks = append(b.reg.Blocks, stepBlk)
			cntVar, okCV := b.varIdx[ib]
			idxVar, okIV := b.varIdx[ib+2]
			if !okCV || !okIV {
				return false
			}
			curCnt := b.emitBody(stepBlk, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(cntVar), DeoptPC: pc})
			nextCnt := b.emitBody(stepBlk, Inst{Op: OpAddIImm, Type: TInt, ImmI: -1, Args: [3]ValID{curCnt, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			b.emitBody(stepBlk, Inst{Op: OpSetVar, Type: TInt, AuxIdx: int32(cntVar), Args: [3]ValID{nextCnt, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			curIdx := b.emitBody(stepBlk, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(idxVar), DeoptPC: pc})
			nextIdx := b.emitBody(stepBlk, Inst{Op: OpAddIImm, Type: TInt, ImmI: iw.ConstStep, Args: [3]ValID{curIdx, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			b.emitBody(stepBlk, Inst{Op: OpSetVar, Type: TInt, AuxIdx: int32(idxVar), Args: [3]ValID{nextIdx, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			stepBlk.Term = Term{Kind: TermJump, Succ: [2]int{bodyBlk, -1}, DeoptPC: pc}
			if len(b.cand.InnerLoops) > 0 {
				stepBlk.Term.PollPC = iw.BodyPC
			}
			blk.Term = Term{Kind: TermCondBr, CondVal: cmpV, Succ: [2]int{stepBlk.ID, afterBlk}, DeoptPC: pc}
			return true
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			if b.isCallCalleeMove(pc, a, endPC) || b.isStrOrPCallArgMove(pc, a, endPC) {
				continue
			}
			v, ok := b.readSlot(blk, uint8(w.B()), TUnknown, pc)
			if !ok {
				return false
			}
			b.writeSlot(blk, a, v, pc)

		case bytecode.OP_LOADI:
			if b.widenedFloat != nil && b.widenedFloat[a] {
				v := b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: pc})
				b.markIntConstFloat(v)
				b.writeSlot(blk, a, v, pc)
			} else {
				v := b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SBx()), DeoptPC: pc})
				b.writeSlot(blk, a, v, pc)
			}

		case bytecode.OP_LOADF:
			v := b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: pc})
			b.writeSlot(blk, a, v, pc)

		case bytecode.OP_LOADTRUE:
			v := b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 1, DeoptPC: pc})
			b.writeSlot(blk, a, v, pc)

		case bytecode.OP_LOADFALSE:
			v := b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: pc})
			b.writeSlot(blk, a, v, pc)

		case bytecode.OP_LFALSESKIP:
			v := b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: pc})
			b.writeSlot(blk, a, v, pc)
			target := pc + 2
			if target >= b.cand.ExitPC {
				blk.Term = Term{Kind: TermExit, ExitTargetPC: target, DeoptPC: pc}
				return true
			}
			if target == b.cand.EndPC {
				blk.Term = Term{Kind: TermBackedge, DeoptPC: pc}
				return true
			}
			tb, ok := pcToBlock[target]
			if !ok {
				return false
			}
			blk.Term = Term{Kind: TermJump, Succ: [2]int{tb, -1}, DeoptPC: pc}
			return true

		case bytecode.OP_SELF:
			if !b.lowerSelf(blk, a, uint8(w.B()), pc) {
				return false
			}
			sc := b.curSelf[a]
			if sc != nil && sc.IsProtoVal && sc.HasAbsUpval {
				b.emitPreRaw(Inst{
					Op:       OpGuardICCalleeAbs,
					Type:     TUnknown,
					UpvalIdx: -1,
					AuxIdx:   sc.ICSlot,
					AuxU32:   sc.MethodProtoIdx,
					ImmI:     int64(sc.AbsUpvalIdx),
					ImmI2:    int64(sc.ShapeRef),
					DeoptPC:  pc,
				})
			}

		case bytecode.OP_LOADK:
			k := b.p.Consts[w.Bx()]
			switch k.Kind {
			case bytecode.ConstInt:
				v := b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int, DeoptPC: pc})
				b.writeSlot(blk, a, v, pc)
			case bytecode.ConstFloat:
				v := b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float), DeoptPC: pc})
				b.writeSlot(blk, a, v, pc)
			default:
				if b.isPCallErrorIgnoredArg(pc, a, endPC) {
					continue
				}
				return false
			}

		case bytecode.OP_GETUPVAL:
			// Hoist read-only upvalue into preheader (only for typed primitives, tables, or known callees).
			uv := w.B()
			if !b.lowerGetUpval(blk, a, uv, pc) {
				return false
			}
		case bytecode.OP_GETTABUP:
			if !b.isPCallTabUp(pc, a, endPC) {
				return false
			}

		case bytecode.OP_ADDI:
			sc := int64(w.SC())
			v, ok := b.readSlot(blk, uint8(w.B()), TUnknown, pc)
			if !ok {
				return false
			}
			vt := b.valType(v)
			if vt == TInt {
				res := b.emitBody(blk, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, ImmI: sc, DeoptPC: pc})
				b.trackAffineAddImm(res, v, sc)
				b.writeSlot(blk, a, res, pc)
			} else if vt == TFloat {
				kc := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(sc))})
				b.markIntConstFloat(kc)
				res := b.emitBody(blk, Inst{Op: OpAddF, Type: TFloat, Args: [3]ValID{v, kc, NoVal}, NumArgs: 2, DeoptPC: pc})
				b.writeSlot(blk, a, res, pc)
			} else {
				return false
			}

		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK:
			if !b.lowerArithK(blk, op, a, uint8(w.B()), w.C(), pc) {
				return false
			}

		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV, bytecode.OP_MOD:
			if !b.lowerArithRR(blk, op, a, uint8(w.B()), uint8(w.C()), pc) {
				return false
			}

		case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			if !b.lowerBitRR(blk, op, a, uint8(w.B()), uint8(w.C()), pc) {
				return false
			}

		case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI:
			if !b.lowerBitK(blk, op, a, uint8(w.B()), w, pc) {
				return false
			}

		case bytecode.OP_UNM:
			v, ok := b.readSlot(blk, uint8(w.B()), TUnknown, pc)
			if !ok {
				return false
			}
			vt := b.valType(v)
			if vt == TInt {
				res := b.emitBody(blk, Inst{Op: OpNegI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				b.writeSlot(blk, a, res, pc)
			} else if vt == TFloat {
				res := b.emitBody(blk, Inst{Op: OpNegF, Type: TFloat, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				b.writeSlot(blk, a, res, pc)
			} else {
				return false
			}

		case bytecode.OP_BNOT:
			v, ok := b.readSlot(blk, uint8(w.B()), TInt, pc)
			if !ok {
				return false
			}
			res := b.emitBody(blk, Inst{Op: OpBNotI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			b.writeSlot(blk, a, res, pc)

		case bytecode.OP_NOT:
			v, ok := b.readSlot(blk, uint8(w.B()), TBool, pc)
			if !ok {
				return false
			}
			res := b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			b.writeSlot(blk, a, res, pc)

		case bytecode.OP_LEN:
			bSlot := uint8(w.B())
			if b.slotType[bSlot] == TStr {
				return false
			}
			if v, ok := b.curSlot[bSlot]; ok && b.valType(v) == TTable {
				res := b.emitBody(blk, Inst{Op: OpLenTable, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				b.writeSlot(blk, a, res, pc)
				break
			}
			if b.written[bSlot] {
				return false
			}
			mayMutate := false
			for mpc := b.cand.BodyPC; mpc < b.cand.EndPC; mpc++ {
				mop := b.code[mpc].Op()
				if mop == bytecode.OP_SETTABLE || mop == bytecode.OP_SETI ||
					mop == bytecode.OP_SETUPVAL || mop == bytecode.OP_SETTABUP || mop == bytecode.OP_CALL {
					mayMutate = true
					break
				}
			}
			var res ValID
			if !mayMutate {
				res = b.emitPreRaw(Inst{Op: OpLenTable, Type: TInt, Slot: bSlot, UpvalIdx: -1, DeoptPC: pc})
			} else {
				res = b.emitBody(blk, Inst{Op: OpLenTable, Type: TInt, Slot: bSlot, UpvalIdx: -1, DeoptPC: pc})
			}
			b.writeSlot(blk, a, res, pc)

		case bytecode.OP_GETI:
			idxVal := b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.C()), DeoptPC: pc})
			if !b.lowerArrGet(blk, a, uint8(w.B()), idxVal, pc) {
				return false
			}

		case bytecode.OP_GETTABLE:
			idxVal, ok := b.readSlot(blk, uint8(w.C()), TInt, pc)
			if !ok {
				return false
			}
			if !b.lowerArrGet(blk, a, uint8(w.B()), idxVal, pc) {
				return false
			}

		case bytecode.OP_SETI:
			idxVal := b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.B()), DeoptPC: pc})
			if !b.lowerArrSet(blk, a, idxVal, w, pc) {
				return false
			}

		case bytecode.OP_SETTABLE:
			idxVal, ok := b.readSlot(blk, uint8(w.B()), TInt, pc)
			if !ok {
				return false
			}
			if !b.lowerArrSet(blk, a, idxVal, w, pc) {
				return false
			}

		case bytecode.OP_GETFIELD:
			if !b.lowerGetField(blk, a, uint8(w.B()), pc) {
				return false
			}

		case bytecode.OP_SETFIELD:
			if !b.lowerSetField(blk, a, w, pc) {
				return false
			}

		case bytecode.OP_CALL:
			if sc, okS := b.curSelf[a]; okS && sc != nil && sc.Alt != nil && w.C() != 1 {
				nextBlk, okP := b.lowerPolySelfCall(blk, a, pc, endPC, sc)
				if !okP {
					return false
				}
				blk = nextBlk
				break
			}
			if !b.lowerCall(blk, a, w.B(), pc) {
				return false
			}

		case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE,
			bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI,
			bytecode.OP_GTI, bytecode.OP_GEI, bytecode.OP_TEST:
			jmpPC := pc + 1
			isInnerCond := b.cand.InnerWhile != nil && jmpPC == b.cand.InnerWhile.EndPC
			if (jmpPC != endPC-1 && !(b.cand.CondBackedge && jmpPC == b.cand.EndPC) && !isInnerCond) || b.code[jmpPC].Op() != bytecode.OP_JMP {
				// Comparison must terminate its basic block (with fused OP_JMP at endPC-1 or EndPC for CondBackedge).
				return false
			}
			return b.lowerCondBranch(blk, w, b.code[jmpPC], pc, pcToBlock)

		case bytecode.OP_RETURN0, bytecode.OP_RETURN1, bytecode.OP_RETURN:
			if op == bytecode.OP_RETURN && w.B() == 0 {
				return false
			}
			needForIdx := false
			if b.cand.Kind == LoopForInt {
				idxSlot := b.cand.ForBase + 2
				if op == bytecode.OP_RETURN1 && a == idxSlot {
					needForIdx = true
				} else if op == bytecode.OP_RETURN && w.B() > 1 {
					for r := uint8(0); r < uint8(w.B()-1); r++ {
						if a+r == idxSlot {
							needForIdx = true
							break
						}
					}
				}
			}
			blk.Term = Term{Kind: TermExit, ExitTargetPC: pc, DeoptPC: pc, NeedForIdx: needForIdx}
			return true

		case bytecode.OP_CLOSE:
			if b.isDeadClosePlaceholder(pc) {
				continue
			}
			if !b.isExitOnlyClose(pc) {
				return false
			}
			blk.Term = Term{Kind: TermExit, ExitTargetPC: pc, DeoptPC: pc}
			return true

		case bytecode.OP_JMP:
			if pc != endPC-1 && !(pc+1 == endPC-1 && b.isDeadClosePlaceholder(pc+1)) {
				return false
			}
			target := pc + 1 + w.SJ()
			if target >= b.cand.ExitPC {
				blk.Term = Term{Kind: TermExit, ExitTargetPC: target, DeoptPC: pc}
				return true
			}
			if target == b.cand.EndPC || (b.cand.Kind == LoopWhile && !b.cand.CondBackedge && target == b.cand.BodyPC) {
				blk.Term = Term{Kind: TermBackedge, DeoptPC: pc}
				return true
			}
			tb, ok := pcToBlock[target]
			if !ok {
				return false
			}
			b.snapshotVirtExit(target)
			b.mergeCondErrIn(tb, b.condErrCur)
			pollPC := 0
			if iw := b.innerBackedgeAt(pc); iw != nil && target == iw.BodyPC {
				pollPC = iw.BodyPC
			}
			blk.Term = Term{Kind: TermJump, Succ: [2]int{tb, -1}, DeoptPC: pc, PollPC: pollPC}
			return true

		default:
			return false
		}
	}

	// Block ended without explicit jump: fall through to next block or backedge.
	if b.virt != nil && endPC < b.cand.EndPC {
		b.snapshotVirtExit(endPC)
	}
	if endPC == b.cand.EndPC {
		blk.Term = Term{Kind: TermBackedge, DeoptPC: b.cand.EndPC}
		return true
	}
	nb, ok := pcToBlock[endPC]
	if !ok {
		return false
	}
	b.mergeCondErrIn(nb, b.condErrCur)
	blk.Term = Term{Kind: TermJump, Succ: [2]int{nb, -1}, DeoptPC: endPC}
	return true
}

func (b *loopBuilder) lowerGetUpval(blk *Block, a uint8, uv int, pc int) bool {
	// Check if this slot is used as a table array, math intrinsic, inline callee, or numeric scalar.
	if b.fb != nil {
		// Check if immediately consumed by an inline call.
		for cpc := pc + 1; cpc < b.cand.EndPC; cpc++ {
			cw := b.code[cpc]
			if cw.Op() == bytecode.OP_CALL && uint8(cw.A()) == a {
				if tgt, ok := b.fb.InlineCalls[cpc]; ok && tgt != nil {
					ck := calleeKey{fromLocal: false, idx: uv, protoIdx: tgt.ProtoIdx}
					if cv, exists := b.calleeVal[ck]; exists {
						b.curSlot[a] = cv
						return true
					}
					v := b.emitPreRaw(Inst{
						Op:       OpGuardCalleePro,
						Type:     TInt,
						Slot:     a,
						UpvalIdx: int16(uv),
						AuxU32:   tgt.ProtoIdx,
						DeoptPC:  pc,
					})
					b.calleeVal[ck] = v
					b.curSlot[a] = v
					return true
				}
				break
			}
			if b.instWritesSlot(cw, a) {
				break
			}
		}
	}
	// If consumed by GETI/GETTABLE/SETI/SETTABLE, hoist as OpGuardTableArr.
	if ak := b.upvArrKind[uv]; ak != TUnknown {
		v := b.hoistTableArr(true, uv, ak)
		b.curSlot[a] = v
		return true
	}
	if ak := b.arrKindMap[a]; ak != TUnknown {
		v := b.hoistTableArr(true, uv, ak)
		b.curSlot[a] = v
		return true
	}
	// If consumed as math.sqrt / math.abs callee in a subsequent OP_CALL (checked by name in Upvalues).
	if uv < len(b.p.Upvalues) {
		name := b.p.Upvalues[uv].Name
		if name == "sqrt" {
			v := b.emitPreRaw(Inst{Op: OpGuardUpvalSqrt, Type: TInt, UpvalIdx: int16(uv), AuxIdx: int32(uv)})
			b.curSlot[a] = v
			return true
		}
		if name == "abs" {
			v := b.emitPreRaw(Inst{Op: OpGuardUpvalAbs, Type: TInt, UpvalIdx: int16(uv), AuxIdx: int32(uv)})
			b.curSlot[a] = v
			return true
		}
	}
	// Numeric scalar upvalue (e.g. SOLAR_MASS, pi, etc.)
	t := b.slotType[a]
	if t == TInt {
		v, ok := b.upvalVal[uv]
		if !ok {
			v = b.emitPreRaw(Inst{Op: OpGuardUpvalInt, Type: TInt, UpvalIdx: int16(uv), AuxIdx: int32(uv)})
			b.upvalVal[uv] = v
		}
		b.writeSlot(blk, a, v, pc)
		return true
	}
	if t == TFloat || b.protoFloat {
		v, ok := b.upvalVal[uv]
		if !ok {
			v = b.emitPreRaw(Inst{Op: OpGuardUpvalFlt, Type: TFloat, UpvalIdx: int16(uv), AuxIdx: int32(uv)})
			b.upvalVal[uv] = v
		}
		b.writeSlot(blk, a, v, pc)
		return true
	}
	return false
}

func (b *loopBuilder) hoistTableArr(isUpval bool, idx int, ak Type) ValID {
	key := arrKey{isUpval: isUpval, idx: idx, typ: ak}
	if v, ok := b.arrHoist[key]; ok {
		return v
	}
	in := Inst{Op: OpGuardTableArr, Type: ak, UpvalIdx: -1}
	if isUpval {
		in.UpvalIdx = int16(idx)
		in.AuxIdx = int32(idx)
	} else {
		in.Slot = uint8(idx)
	}
	if ak == TArrGeneric && b.fb != nil {
		if isUpval {
			if b.fb.NonUniformUpvalArrs[idx] {
				b.reg.NoUniformShape = true
			}
		} else if b.fb.NonUniformArrSlots[uint8(idx)] {
			b.reg.NoUniformShape = true
		}
	}
	arrV := b.emitPreRaw(in)
	lenV := b.emitPre(Inst{Op: OpLoadArrLen, Type: TInt, Args: [3]ValID{arrV, NoVal, NoVal}, NumArgs: 1})
	b.arrHoist[key] = arrV
	b.arrLenVal[arrV] = lenV
	return arrV
}

func (b *loopBuilder) readSlot(blk *Block, slot uint8, want Type, pc int) (ValID, bool) {
	if ce, ok := b.condErrCur[slot]; ok && ce.state != condErrKnownOK {
		return NoVal, false
	}
	if v, ok := b.curSlot[slot]; ok {
		return b.coerceVal(blk, v, want, pc)
	}
	if vi, ok := b.varIdx[slot]; ok {
		lv := b.reg.Vars[vi]
		v := b.emitBody(blk, Inst{Op: OpGetVar, Type: lv.Type, AuxIdx: int32(vi), DeoptPC: pc})
		if lv.IsForIdx {
			b.reg.Affine[v] = AffineIdx{Valid: true, BaseOff: NoVal, Delta: 0}
		}
		b.curSlot[slot] = v
		return b.coerceVal(blk, v, want, pc)
	}
	// Loop-invariant Lua register! Hoist unbox to preheader.
	if b.written[slot] {
		return NoVal, false
	}
	if v, ok := b.invarVal[slot]; ok {
		return b.coerceVal(blk, v, want, pc)
	}
	t := b.slotType[slot]
	if t == TUnknown {
		t = want
	}
	// A branch can copy an untyped invariant into a typed join variable.
	// Use that destination as a specialization hint only for direct scalar
	// transfers. The preheader still checks the exact source tag, so an
	// integer is never silently widened on a float path (or vice versa).
	if t == TUnknown {
		w := b.code[pc]
		if vi, ok := b.varIdx[uint8(w.A())]; ok && w.B() == int(slot) {
			dst := b.reg.Vars[vi].Type
			if w.Op() == bytecode.OP_MOVE || w.Op() == bytecode.OP_ADDI && (dst == TInt || dst == TFloat) {
				t = dst
			}
		}
	}
	var v ValID
	switch t {
	case TInt:
		v = b.emitPre(Inst{Op: OpUnboxInt, Type: TInt, Slot: slot})
	case TFloat:
		v = b.emitPre(Inst{Op: OpUnboxFloat, Type: TFloat, Slot: slot})
	case TBool:
		v = b.emitPre(Inst{Op: OpUnboxBool, Type: TBool, Slot: slot})
	default:
		return NoVal, false
	}
	b.invarVal[slot] = v
	return b.coerceVal(blk, v, want, pc)
}

func (b *loopBuilder) coerceVal(blk *Block, v ValID, want Type, pc int) (ValID, bool) {
	vt := b.valType(v)
	if want == TUnknown || vt == want {
		return v, true
	}
	if vt == TInt && want == TFloat {
		fv := b.emitBody(blk, Inst{Op: OpIntToFloat, Type: TFloat, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		return fv, true
	}
	return NoVal, false
}

func (b *loopBuilder) writeSlot(blk *Block, slot uint8, v ValID, pc int) {
	b.clearCondErrOnWrite(slot)
	if vi, ok := b.varIdx[slot]; ok {
		lv := b.reg.Vars[vi]
		if lv.Synthetic && lv.Type.IsArray() {
			if b.valType(v) == TTable {
				arrV := b.emitBody(blk, Inst{Op: OpGuardValArr, Type: lv.Type, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				lenV := b.emitBody(blk, Inst{Op: OpLoadArrLen, Type: TInt, Args: [3]ValID{arrV, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				b.emitBody(blk, Inst{Op: OpSetVar, Type: lv.Type, AuxIdx: int32(vi), Args: [3]ValID{arrV, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				if lenVi, okL := b.rowLenVar[slot]; okL {
					b.emitBody(blk, Inst{Op: OpSetVar, Type: TInt, AuxIdx: int32(lenVi), Args: [3]ValID{lenV, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				}
				b.curSlot[slot] = arrV
				return
			}
			// Intra-block index temp reusing the row-array slot before OP_GETTABLE (e.g. `vp = mat[y-1]`).
			b.curSlot[slot] = v
			return
		}
		if b.valType(v) != lv.Type {
			// Allow a pure intra-block bool temp (e.g. `if flags[i-1] then ... local k = i+i`)
			// to reuse a non-live-out LoopVar register without clobbering the LoopVar.
			if !lv.LiveOut && b.valType(v) == TBool && b.cand.InnerWhile != nil &&
				pc+1 < len(b.code) && b.code[pc+1].Op() == bytecode.OP_TEST && uint8(b.code[pc+1].A()) == slot {
				b.curSlot[slot] = v
				return
			}
			b.failed = true
			return
		}
		b.emitBody(blk, Inst{Op: OpSetVar, Type: lv.Type, AuxIdx: int32(vi), Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
	}
	b.curSlot[slot] = v
}

func (b *loopBuilder) valType(id ValID) Type {
	if id == NoVal {
		return TUnknown
	}
	for i := range b.reg.Preheader {
		if b.reg.Preheader[i].ID == id {
			return b.reg.Preheader[i].Type
		}
	}
	for _, blk := range b.reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			if blk.Insts[i].ID == id {
				return blk.Insts[i].Type
			}
		}
	}
	return TUnknown
}

func (b *loopBuilder) isInvariant(id ValID) bool {
	if id == NoVal {
		return false
	}
	for i := range b.reg.Preheader {
		if b.reg.Preheader[i].ID == id {
			return b.reg.Preheader[i].Op != OpLoopIdx && b.reg.Preheader[i].Op != OpLoopCnt
		}
	}
	return false
}

func (b *loopBuilder) trackAffineAddImm(dst, src ValID, imm int64) {
	if af, ok := b.reg.Affine[src]; ok && af.Valid {
		b.reg.Affine[dst] = AffineIdx{Valid: true, BaseOff: af.BaseOff, Delta: af.Delta + imm}
	}
}

func (b *loopBuilder) trackAffineAdd(dst, lhs, rhs ValID) {
	la, lok := b.reg.Affine[lhs]
	ra, rok := b.reg.Affine[rhs]
	if lok && la.Valid && la.BaseOff == NoVal && b.isInvariant(rhs) {
		b.reg.Affine[dst] = AffineIdx{Valid: true, BaseOff: rhs, Delta: la.Delta}
	} else if rok && ra.Valid && ra.BaseOff == NoVal && b.isInvariant(lhs) {
		b.reg.Affine[dst] = AffineIdx{Valid: true, BaseOff: lhs, Delta: ra.Delta}
	}
}

func (b *loopBuilder) lowerArithK(blk *Block, op bytecode.OpCode, a, bSlot uint8, cIdx, pc int) bool {
	k := b.p.Consts[cIdx]
	if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat {
		return false
	}
	wantL := TUnknown
	if op == bytecode.OP_DIVK || k.Kind == bytecode.ConstFloat {
		wantL = TFloat
	}
	lhs, ok := b.readSlot(blk, bSlot, wantL, pc)
	if !ok {
		return false
	}
	forceFloat := op == bytecode.OP_DIVK || k.Kind == bytecode.ConstFloat || b.valType(lhs) == TFloat
	if forceFloat {
		lhs, ok = b.coerceVal(blk, lhs, TFloat, pc)
		if !ok {
			return false
		}
		kf := k.Float
		if k.Kind == bytecode.ConstInt {
			kf = float64(k.Int)
		}
		rhs := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(kf)})
		if k.Kind == bytecode.ConstInt {
			b.markIntConstFloat(rhs)
		}
		var irOp Op
		switch op {
		case bytecode.OP_ADDK:
			irOp = OpAddF
		case bytecode.OP_SUBK:
			irOp = OpSubF
		case bytecode.OP_MULK:
			irOp = OpMulF
		case bytecode.OP_DIVK:
			irOp = OpDivF
		default:
			return false
		}
		res := b.emitBody(blk, Inst{Op: irOp, Type: TFloat, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	if b.valType(lhs) != TInt {
		return false
	}
	rhs := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
	var irOp Op
	switch op {
	case bytecode.OP_ADDK:
		irOp = OpAddI
	case bytecode.OP_SUBK:
		irOp = OpSubI
	case bytecode.OP_MULK:
		irOp = OpMulI
	case bytecode.OP_IDIVK:
		irOp = OpIDivI
	case bytecode.OP_MODK:
		irOp = OpModI
	default:
		return false
	}
	res := b.emitBody(blk, Inst{Op: irOp, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
	if op == bytecode.OP_ADDK {
		b.trackAffineAddImm(res, lhs, k.Int)
	} else if op == bytecode.OP_SUBK {
		b.trackAffineAddImm(res, lhs, -k.Int)
	}
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) peekSlotType(slot uint8) Type {
	if v, ok := b.curSlot[slot]; ok {
		return b.valType(v)
	}
	if vi, ok := b.varIdx[slot]; ok {
		return b.reg.Vars[vi].Type
	}
	if v, ok := b.invarVal[slot]; ok {
		return b.valType(v)
	}
	return b.slotType[slot]
}

func (b *loopBuilder) lowerArithRR(blk *Block, op bytecode.OpCode, a, bSlot, cSlot uint8, pc int) bool {
	ltHint := b.peekSlotType(bSlot)
	rtHint := b.peekSlotType(cSlot)
	want := TUnknown
	if op == bytecode.OP_DIV || ltHint == TFloat || rtHint == TFloat {
		want = TFloat
	} else if ltHint == TInt || rtHint == TInt {
		want = TInt
	}
	lhs, ok1 := b.readSlot(blk, bSlot, want, pc)
	rhs, ok2 := b.readSlot(blk, cSlot, want, pc)
	if !ok1 || !ok2 {
		return false
	}
	lt, rt := b.valType(lhs), b.valType(rhs)
	wantFloat := op == bytecode.OP_DIV || lt == TFloat || rt == TFloat
	if wantFloat {
		if op == bytecode.OP_IDIV || op == bytecode.OP_MOD {
			return false
		}
		var ok bool
		lhs, ok = b.coerceVal(blk, lhs, TFloat, pc)
		if !ok {
			return false
		}
		rhs, ok = b.coerceVal(blk, rhs, TFloat, pc)
		if !ok {
			return false
		}
		var irOp Op
		switch op {
		case bytecode.OP_ADD:
			irOp = OpAddF
		case bytecode.OP_SUB:
			irOp = OpSubF
		case bytecode.OP_MUL:
			irOp = OpMulF
		case bytecode.OP_DIV:
			irOp = OpDivF
		}
		res := b.emitBody(blk, Inst{Op: irOp, Type: TFloat, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	if lt != TInt || rt != TInt {
		return false
	}
	var irOp Op
	switch op {
	case bytecode.OP_ADD:
		irOp = OpAddI
	case bytecode.OP_SUB:
		irOp = OpSubI
	case bytecode.OP_MUL:
		irOp = OpMulI
	case bytecode.OP_IDIV:
		irOp = OpIDivI
	case bytecode.OP_MOD:
		irOp = OpModI
	}
	res := b.emitBody(blk, Inst{Op: irOp, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
	if op == bytecode.OP_ADD {
		b.trackAffineAdd(res, lhs, rhs)
	}
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) lowerBitRR(blk *Block, op bytecode.OpCode, a, bSlot, cSlot uint8, pc int) bool {
	lhs, ok := b.readSlot(blk, bSlot, TInt, pc)
	if !ok {
		return false
	}
	rhs, ok := b.readSlot(blk, cSlot, TInt, pc)
	if !ok {
		return false
	}
	var irOp Op
	switch op {
	case bytecode.OP_BAND:
		irOp = OpAndI
	case bytecode.OP_BOR:
		irOp = OpOrI
	case bytecode.OP_BXOR:
		irOp = OpXorI
	case bytecode.OP_SHL:
		irOp = OpShlI
	case bytecode.OP_SHR:
		irOp = OpShrI
	}
	res := b.emitBody(blk, Inst{Op: irOp, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) lowerBitK(blk *Block, op bytecode.OpCode, a, bSlot uint8, w bytecode.Instruction, pc int) bool {
	lhs, ok := b.readSlot(blk, bSlot, TInt, pc)
	if !ok {
		return false
	}
	var imm int64
	var irOp Op
	switch op {
	case bytecode.OP_BANDK:
		k := b.p.Consts[w.C()]
		if k.Kind != bytecode.ConstInt {
			return false
		}
		imm = k.Int
		irOp = OpAndI
	case bytecode.OP_BORK:
		k := b.p.Consts[w.C()]
		if k.Kind != bytecode.ConstInt {
			return false
		}
		imm = k.Int
		irOp = OpOrI
	case bytecode.OP_BXORK:
		k := b.p.Consts[w.C()]
		if k.Kind != bytecode.ConstInt {
			return false
		}
		imm = k.Int
		irOp = OpXorI
	case bytecode.OP_SHLI:
		imm = int64(w.SC())
		irOp = OpShlI
	case bytecode.OP_SHRI:
		imm = int64(w.SC())
		irOp = OpShrI
	}
	rhs := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: imm})
	args := [3]ValID{lhs, rhs, NoVal}
	if op == bytecode.OP_SHLI {
		// Lua 5.5 OP_SHLI computes SC << R[B] (constant on the left, register on the right).
		args = [3]ValID{rhs, lhs, NoVal}
	}
	res := b.emitBody(blk, Inst{Op: irOp, Type: TInt, Args: args, NumArgs: 2, DeoptPC: pc})
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) resolveArrVal(blk *Block, tblSlot uint8, pc int) (ValID, Type, bool) {
	if v, ok := b.curSlot[tblSlot]; ok {
		vt := b.valType(v)
		if vt.IsArray() {
			return v, vt, true
		}
		if vt == TTable {
			ak := b.arrKindMap[tblSlot]
			if !ak.IsArray() {
				if b.protoFloat {
					ak = TArrFloat
				} else {
					ak = TArrInt
				}
			}
			arrV := b.emitBody(blk, Inst{Op: OpGuardValArr, Type: ak, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			return arrV, ak, true
		}
	}
	if vi, ok := b.varIdx[tblSlot]; ok && b.reg.Vars[vi].Synthetic && b.reg.Vars[vi].Type.IsArray() {
		v := b.emitBody(blk, Inst{Op: OpGetVar, Type: b.reg.Vars[vi].Type, AuxIdx: int32(vi), DeoptPC: pc})
		b.curSlot[tblSlot] = v
		return v, b.reg.Vars[vi].Type, true
	}
	if b.written[tblSlot] {
		return NoVal, TUnknown, false
	}
	ak := b.arrKindMap[tblSlot]
	if !ak.IsArray() {
		return NoVal, TUnknown, false
	}
	v := b.hoistTableArr(false, int(tblSlot), ak)
	return v, ak, true
}

func (b *loopBuilder) lowerArrGet(blk *Block, a, tblSlot uint8, idxVal ValID, pc int) bool {
	arrV, ak, ok := b.resolveArrVal(blk, tblSlot, pc)
	if !ok {
		return false
	}
	var res ValID
	switch ak {
	case TArrInt:
		res = b.emitBody(blk, Inst{Op: OpLoadArrInt, Type: TInt, Args: [3]ValID{arrV, idxVal, NoVal}, NumArgs: 2, DeoptPC: pc})
	case TArrFloat:
		res = b.emitBody(blk, Inst{Op: OpLoadArrFloat, Type: TFloat, Args: [3]ValID{arrV, idxVal, NoVal}, NumArgs: 2, DeoptPC: pc})
	case TArrBool:
		res = b.emitBody(blk, Inst{Op: OpLoadArrBool, Type: TBool, Args: [3]ValID{arrV, idxVal, NoVal}, NumArgs: 2, DeoptPC: pc})
	case TArrGeneric:
		if tgt := b.closureGetTable[pc]; tgt != nil {
			smallFlag := int64(0)
			if tgt.UniformClosureSmall {
				smallFlag = 1
			}
			res = b.emitBody(blk, Inst{Op: OpLoadArrClosure, Type: TInt, Args: [3]ValID{arrV, idxVal, NoVal}, NumArgs: 2, AuxU32: tgt.ProtoIdx, ImmI: smallFlag, DeoptPC: pc})
			b.curSlot[a] = res
			return true
		}
		res = b.emitBody(blk, Inst{Op: OpLoadArrTable, Type: TTable, Args: [3]ValID{arrV, idxVal, NoVal}, NumArgs: 2, DeoptPC: pc})
	default:
		return false
	}
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) lowerArrSet(blk *Block, tblSlot uint8, idxVal ValID, w bytecode.Instruction, pc int) bool {
	arrV, ak, ok := b.resolveArrVal(blk, tblSlot, pc)
	if !ok {
		return false
	}
	elemT := ak.ElemType()
	if elemT == TUnknown {
		return false
	}
	var valV ValID
	if w.K() {
		k := b.p.Consts[w.C()]
		switch elemT {
		case TInt:
			if k.Kind != bytecode.ConstInt {
				return false
			}
			valV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
		case TFloat:
			// Never coerce integer constants into a float array: Lua preserves integer
			// type by promoting the backing array to generic storage.
			if k.Kind != bytecode.ConstFloat {
				return false
			}
			valV = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
		case TBool:
			if k.Kind == bytecode.ConstTrue {
				valV = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 1})
			} else if k.Kind == bytecode.ConstFalse {
				valV = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0})
			} else {
				return false
			}
		}
	} else {
		var rok bool
		valV, rok = b.readSlot(blk, uint8(w.C()), TUnknown, pc)
		if !rok || b.valType(valV) != elemT {
			return false
		}
	}
	var op Op
	switch ak {
	case TArrInt:
		op = OpStoreArrInt
	case TArrFloat:
		op = OpStoreArrFlt
	case TArrBool:
		op = OpStoreArrBool
	default:
		return false
	}
	b.emitBody(blk, Inst{Op: op, Type: TUnknown, Args: [3]ValID{arrV, idxVal, valV}, NumArgs: 3, DeoptPC: pc})
	return true
}

func (b *loopBuilder) guardShapeObj(blk *Block, tblVal ValID, shapeRef uint32, pc int) ValID {
	if ce, ok := b.curShapes[tblVal]; ok && ce.shapeRef == shapeRef {
		return ce.objVal
	}
	objV := b.emitBody(blk, Inst{
		Op:      OpGuardShape,
		Type:    TShapeObj,
		Args:    [3]ValID{tblVal, NoVal, NoVal},
		NumArgs: 1,
		AuxU32:  shapeRef,
		DeoptPC: pc,
	})
	b.curShapes[tblVal] = shapeCacheEntry{shapeRef: shapeRef, objVal: objV}
	return objV
}

func (b *loopBuilder) guardShapeObjDyn(blk *Block, tblVal, shapeVal ValID, pc int) ValID {
	k := dynShapeKey{tbl: tblVal, shape: shapeVal}
	if objV, ok := b.curShapesDyn[k]; ok {
		return objV
	}
	objV := b.emitBody(blk, Inst{
		Op:      OpGuardShapeDyn,
		Type:    TShapeObj,
		Args:    [3]ValID{tblVal, shapeVal, NoVal},
		NumArgs: 2,
		DeoptPC: pc,
	})
	b.curShapesDyn[k] = objV
	return objV
}

// UsesDynamicSelfShape reports whether sc lowers via dynamic OpGuardSelfShape/OpGuardShapeDyn
// without embedding any static ShapeRef literals in machine code.
func UsesDynamicSelfShape(sc *SelfCall) bool {
	if sc == nil || !sc.IsProtoVal || sc.HasAbsUpval {
		return false
	}
	if _, _, ok := packSelfFieldChecks(sc); !ok {
		return false
	}
	if sc.MethodProto != nil {
		for pc, w := range sc.MethodProto.Code {
			if _, ok := sc.CalleeFieldICs[pc]; !ok {
				continue
			}
			switch w.Op() {
			case bytecode.OP_GETFIELD:
				if w.B() != 0 {
					return false
				}
			case bytecode.OP_SETFIELD:
				if w.A() != 0 {
					return false
				}
			}
		}
	}
	return true
}

func packSelfFieldChecks(sc *SelfCall) (immI int64, immU uint64, ok bool) {
	if sc == nil {
		return 0, 0, false
	}
	type pair struct {
		constIdxPlus1 uint16
		slot          uint8
	}
	var pairs []pair
	seen := make(map[uint32]bool, 4)
	for _, ff := range sc.CalleeFieldICs {
		if ff.ConstIdxPlus1 == 0 || ff.Slot >= 128 {
			return 0, 0, false
		}
		key := uint32(ff.ConstIdxPlus1)<<8 | uint32(ff.Slot)
		if seen[key] {
			continue
		}
		seen[key] = true
		pairs = append(pairs, pair{constIdxPlus1: ff.ConstIdxPlus1, slot: uint8(ff.Slot)})
	}
	if len(pairs) > 4 {
		return 0, 0, false
	}
	for i := 1; i < len(pairs); i++ {
		cur := pairs[i]
		j := i - 1
		for j >= 0 && (pairs[j].slot > cur.slot || (pairs[j].slot == cur.slot && pairs[j].constIdxPlus1 > cur.constIdxPlus1)) {
			pairs[j+1] = pairs[j]
			j--
		}
		pairs[j+1] = cur
	}
	var w0, w1 uint64
	for i, pr := range pairs {
		enc := uint64(pr.constIdxPlus1) | uint64(pr.slot)<<16
		switch i {
		case 0:
			w0 |= enc
		case 1:
			w0 |= enc << 24
		case 2:
			w1 |= enc
		case 3:
			w1 |= enc << 24
		}
	}
	return int64(w0), w1, true
}

func (b *loopBuilder) emitSelfShapeGuard(sc *SelfCall, pc int) (ValID, bool) {
	immI, immU, ok := packSelfFieldChecks(sc)
	if !ok {
		return NoVal, false
	}
	k := selfShapePreKey{icSlot: sc.ICSlot, protoIdx: sc.MethodProtoIdx, immI: immI, immU: immU}
	if b.selfShapePre == nil {
		b.selfShapePre = make(map[selfShapePreKey]ValID, 4)
	}
	if v, exists := b.selfShapePre[k]; exists {
		return v, true
	}
	v := b.emitPreRaw(Inst{
		Op:       OpGuardSelfShape,
		Type:     TInt,
		UpvalIdx: -1,
		AuxIdx:   sc.ICSlot,
		AuxU32:   sc.MethodProtoIdx,
		ImmI:     immI,
		ImmU:     immU,
		DeoptPC:  pc,
	})
	b.selfShapePre[k] = v
	return v, true
}

// fieldReceiver accepts an already materialized table or a register that
// cannot change in the loop. Keep shape and slot guards in the body so
// aliased writes remain visible and deopt safety is checked as usual.
func (b *loopBuilder) fieldReceiver(blk *Block, slot uint8, pc int) (ValID, bool) {
	if v, ok := b.curSlot[slot]; ok {
		return v, b.valType(v) == TTable
	}
	if _, isVar := b.varIdx[slot]; isVar {
		v, ok := b.readSlot(blk, slot, TTable, pc)
		return v, ok && b.valType(v) == TTable
	}
	if b.written[slot] {
		return NoVal, false
	}
	if v, ok := b.invarVal[slot]; ok {
		return v, b.valType(v) == TTable
	}
	b.reg.HasInvariantReceiver = true
	v := b.emitPre(Inst{Op: OpUnboxTable, Type: TTable, Slot: slot})
	b.invarVal[slot] = v
	return v, true
}

// isDefinitelyFloatBeforeLoop reports whether slot is unconditionally assigned a float
// constant in the straight-line basic block immediately preceding the loop entry.
func (b *loopBuilder) isDefinitelyFloatBeforeLoop(slot uint8) bool {
	if b.cand.EntryPC <= 0 || b.cand.EntryPC > len(b.code) {
		return false
	}
	limit := b.cand.EntryPC - 16
	if limit < 0 {
		limit = 0
	}
	for pc := b.cand.EntryPC - 1; pc >= limit; pc-- {
		for j, jw := range b.code {
			if jw.Op() == bytecode.OP_JMP {
				tgt := j + 1 + jw.SJ()
				if tgt > pc && tgt <= b.cand.EntryPC {
					return false
				}
			}
		}
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		switch op {
		case bytecode.OP_JMP, bytecode.OP_FORLOOP, bytecode.OP_TFORLOOP,
			bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE,
			bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI,
			bytecode.OP_GTI, bytecode.OP_GEI, bytecode.OP_TEST, bytecode.OP_TESTSET,
			bytecode.OP_CALL, bytecode.OP_TAILCALL, bytecode.OP_RETURN, bytecode.OP_RETURN0, bytecode.OP_RETURN1:
			return false
		case bytecode.OP_LOADF:
			if uint8(w.A()) == slot {
				return true
			}
		case bytecode.OP_LOADK:
			if uint8(w.A()) == slot {
				bx := w.Bx()
				return bx < len(b.p.Consts) && b.p.Consts[bx].Kind == bytecode.ConstFloat
			}
		case bytecode.OP_LOADI, bytecode.OP_LOADKX, bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE,
			bytecode.OP_LFALSESKIP, bytecode.OP_MOVE, bytecode.OP_GETUPVAL, bytecode.OP_GETTABUP,
			bytecode.OP_GETTABLE, bytecode.OP_GETI, bytecode.OP_GETFIELD, bytecode.OP_ADD,
			bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_ADDK, bytecode.OP_SUBK,
			bytecode.OP_MULK, bytecode.OP_DIVK, bytecode.OP_ADDI, bytecode.OP_NEWTABLE:
			if uint8(w.A()) == slot {
				return false
			}
		case bytecode.OP_LOADNIL:
			a := uint8(w.A())
			if slot >= a && slot <= a+uint8(w.B()) {
				return false
			}
		}
	}
	return false
}

// isFloatConsumedOnly reports whether slot reg written by OP_GETFIELD at getPC is read
// strictly by float64 arithmetic (never copied/returned/stored raw or live-out after exit).
func (b *loopBuilder) isFloatConsumedOnly(getPC int, reg uint8, endPC int) bool {
	if b.cand.Kind != LoopForInt || len(b.reg.Blocks) != 1 || b.reg.HasInnerFor || b.reg.HasInnerWhile {
		return false
	}
	if _, isVar := b.varIdx[reg]; isVar {
		return false
	}
	sawFloatUse := false
	for pc := getPC + 1; pc < endPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) || op == bytecode.OP_FORLOOP {
			continue
		}
		switch op {
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV:
			bReg, cReg := uint8(w.B()), uint8(w.C())
			if bReg == reg || cReg == reg {
				other := bReg
				if other == reg {
					other = cReg
				}
				if op != bytecode.OP_DIV {
					if other == reg || b.slotType[other] != TFloat {
						return false
					}
					if vi, isOtherVar := b.varIdx[other]; isOtherVar && b.reg.Vars[vi].AcceptIntInit && !b.isDefinitelyFloatBeforeLoop(other) {
						return false
					}
				}
				sawFloatUse = true
			}
			if uint8(w.A()) == reg {
				return sawFloatUse
			}
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			if uint8(w.B()) == reg {
				if w.C() < len(b.p.Consts) && b.p.Consts[w.C()].Kind == bytecode.ConstFloat {
					sawFloatUse = true
				} else {
					return false
				}
			}
			if uint8(w.A()) == reg {
				return sawFloatUse
			}
		default:
			return false
		}
	}
	if !sawFloatUse {
		return false
	}
	// Ensure reg is not read before write after loop exit (e.g. a compiler temp).
	for pc := b.cand.ExitPC; pc < len(b.code); pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		switch op {
		case bytecode.OP_RETURN0:
			return true
		case bytecode.OP_RETURN1:
			return uint8(w.A()) != reg
		case bytecode.OP_RETURN:
			a, bCnt := uint8(w.A()), w.B()
			if bCnt == 0 {
				return reg < a
			}
			return reg < a || reg >= a+uint8(bCnt-1)
		case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
			bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE, bytecode.OP_LFALSESKIP, bytecode.OP_LOADNIL:
			if op == bytecode.OP_LOADNIL {
				a, bCnt := uint8(w.A()), uint8(w.B())
				if reg >= a && reg <= a+bCnt {
					return true
				}
			} else if uint8(w.A()) == reg {
				return true
			}
		default:
			return false
		}
	}
	return true
}

func (b *loopBuilder) lowerGetField(blk *Block, a, tblSlot uint8, pc int) bool {
	if b.fb == nil {
		return false
	}
	ic, ok := b.fb.FieldICs[pc]
	if !ok {
		return false
	}
	tblV, ok := b.fieldReceiver(blk, tblSlot, pc)
	if !ok {
		return false
	}
	if ic.IsProtoVal {
		typ := TFloat
		allowWiden := int64(0)
		if ic.ValKind == FieldInt {
			typ = TInt
		} else if ic.ConstIdxPlus1 > 0 && b.isFloatConsumedOnly(pc, a, b.cand.EndPC) {
			allowWiden = 1
		}
		res := b.emitBody(blk, Inst{
			Op:      OpLoadProtoField,
			Type:    typ,
			Args:    [3]ValID{tblV, NoVal, NoVal},
			NumArgs: 1,
			AuxIdx:  ic.MetaICSlot,
			ImmI:    allowWiden,
			ImmI2:   int64(ic.ConstIdxPlus1),
			DeoptPC: pc,
		})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	if ic.IsMetaIndex {
		typ := TInt
		if ic.MetaIsFloat {
			typ = TFloat
		}
		res := b.emitBody(blk, Inst{
			Op:      OpGuardMetaIndexLeaf,
			Type:    typ,
			Args:    [3]ValID{tblV, NoVal, NoVal},
			NumArgs: 1,
			AuxU32:  ic.ShapeRef,
			AuxIdx:  ic.MetaICSlot,
			ImmI:    int64(ic.MetaSlot),
			ImmI2:   int64(ic.MetaProtoIdx),
			ImmU:    ic.MetaConstBits,
			DeoptPC: pc,
		})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	objV := b.guardShapeObj(blk, tblV, ic.ShapeRef, pc)
	t := b.slotType[a]
	ak := b.arrKindMap[a]
	if ic.ValKind == FieldInt {
		res := b.emitBody(blk, Inst{Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(ic.Slot), DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	if ic.ValKind == FieldFloat {
		if ic.ConstIdxPlus1 > 0 && b.isFloatConsumedOnly(pc, a, b.cand.EndPC) {
			res := b.emitBody(blk, Inst{
				Op:      OpLoadSlotNumFloat,
				Type:    TFloat,
				Args:    [3]ValID{objV, tblV, NoVal},
				NumArgs: 2,
				AuxIdx:  int32(ic.Slot),
				ImmI2:   int64(ic.ConstIdxPlus1),
				DeoptPC: pc,
			})
			if ic.MetaPoly {
				if b.reg.MetaIdxFallbacks == nil {
					b.reg.MetaIdxFallbacks = make(map[ValID]MetaIndexFallback, 2)
				}
				b.reg.MetaIdxFallbacks[res] = MetaIndexFallback{
					ShapeRef:  ic.MetaShapeRef,
					ICSlot:    ic.MetaICSlot,
					PolyIdx:   ic.MetaPolyIdx,
					Slot:      ic.MetaSlot,
					ProtoIdx:  ic.MetaProtoIdx,
					ConstBits: ic.MetaConstBits,
					IsFloat:   ic.MetaIsFloat,
				}
			}
			b.writeSlot(blk, a, res, pc)
			return true
		}
		res := b.emitBody(blk, Inst{Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(ic.Slot), DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	if ic.ValKind == FieldTable || (ic.ValKind == FieldUnknown && a != tblSlot && (t == TTable || ak.IsArray())) {
		res := b.emitBody(blk, Inst{Op: OpLoadSlotTable, Type: TTable, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(ic.Slot), DeoptPC: pc})
		if ic.ArrKind != ArrKindEmpty {
			ak = arrKindToType(ic.ArrKind)
		}
		if pc+1 < b.cand.EndPC && b.code[pc+1].Op() == bytecode.OP_LEN &&
			uint8(b.code[pc+1].A()) == a && uint8(b.code[pc+1].B()) == a {
			b.curSlot[a] = res
			return true
		}
		if ak.IsArray() {
			arrV := b.emitBody(blk, Inst{Op: OpGuardValArr, Type: ak, Args: [3]ValID{res, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			b.curSlot[a] = arrV
			return true
		}
		b.writeSlot(blk, a, res, pc)
		return true
	}
	if t == TInt {
		res := b.emitBody(blk, Inst{Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(ic.Slot), DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	res := b.emitBody(blk, Inst{Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(ic.Slot), DeoptPC: pc})
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) lowerSetField(blk *Block, tblSlot uint8, w bytecode.Instruction, pc int) bool {
	if b.fb == nil {
		return false
	}
	ic, ok := b.fb.FieldICs[pc]
	if !ok {
		return false
	}
	tblV, ok := b.fieldReceiver(blk, tblSlot, pc)
	if !ok {
		return false
	}
	if ic.IsMetaNewIndex {
		args := [3]ValID{tblV, NoVal, NoVal}
		numArgs := uint8(1)
		if ic.MetaSlot >= 0 {
			var valV ValID
			if w.K() {
				k := b.p.Consts[w.C()]
				if k.Kind == bytecode.ConstFloat {
					valV = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
				} else if k.Kind == bytecode.ConstInt {
					valV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
				}
			} else {
				want := TUnknown
				if ic.ValKind == FieldFloat {
					want = TFloat
				} else if ic.ValKind == FieldInt {
					want = TInt
				}
				if v, rok := b.readSlot(blk, uint8(w.C()), want, pc); rok {
					valV = v
				}
			}
			if valV != NoVal && (b.valType(valV) == TFloat || b.valType(valV) == TInt) {
				args[1] = valV
				numArgs = 2
			}
		}
		b.emitBody(blk, Inst{
			Op:      OpGuardMetaNewIndexInc,
			Type:    TUnknown,
			Args:    args,
			NumArgs: numArgs,
			AuxU32:  ic.ShapeRef,
			AuxIdx:  ic.MetaICSlot,
			ImmI:    int64(ic.MetaSlot),
			ImmI2:   int64(uint64(ic.MetaProtoIdx) | uint64(ic.MetaOwnShapeRef)<<32),
			ImmU:    uint64(ic.MetaDelta),
			DeoptPC: pc,
		})
		return true
	}
	objV := b.guardShapeObj(blk, tblV, ic.ShapeRef, pc)
	var valV ValID
	if w.K() {
		k := b.p.Consts[w.C()]
		if k.Kind == bytecode.ConstFloat {
			valV = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
		} else if k.Kind == bytecode.ConstInt {
			valV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
		} else {
			return false
		}
	} else {
		want := TUnknown
		if _, isCur := b.curSlot[uint8(w.C())]; !isCur && b.slotType[uint8(w.C())] == TUnknown {
			if ic.ValKind == FieldFloat {
				want = TFloat
			} else if ic.ValKind == FieldInt {
				want = TInt
			}
		}
		var rok bool
		valV, rok = b.readSlot(blk, uint8(w.C()), want, pc)
		if !rok {
			return false
		}
	}
	vt := b.valType(valV)
	if vt == TFloat {
		b.emitBody(blk, Inst{Op: OpStoreSlotFloat, Type: TUnknown, Args: [3]ValID{objV, valV, NoVal}, NumArgs: 2, AuxIdx: int32(ic.Slot), DeoptPC: pc})
		return true
	}
	if vt == TInt {
		b.emitBody(blk, Inst{Op: OpStoreSlotInt, Type: TUnknown, Args: [3]ValID{objV, valV, NoVal}, NumArgs: 2, AuxIdx: int32(ic.Slot), DeoptPC: pc})
		return true
	}
	return false
}

// isCallCalleeMove reports whether an OP_MOVE into slot `a` is used solely as the
// callee slot of a subsequent feedback-supported OP_CALL (inline leaf or math intrinsic)
// before `a` is overwritten or read anywhere else in the block. Skipping it avoids
// trying to unbox a Closure/staticNative register into a typed SSA value.
func (b *loopBuilder) isCallCalleeMove(movePC int, a uint8, endPC int) bool {
	if b.fb == nil {
		return false
	}
	for pc := movePC + 1; pc < endPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		if op == bytecode.OP_CALL && uint8(w.A()) == a {
			if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil && tgt.FromLocal {
				return true
			}
			if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind != IntrinsicNone && ic.FromLocal {
				return true
			}
			return false
		}
		if b.instReadsSlot(w, a) {
			return false
		}
		if b.instWritesSlot(w, a) {
			return false
		}
	}
	return false
}

func (b *loopBuilder) lowerSelf(blk *Block, a, tblSlot uint8, pc int) bool {
	if b.fb == nil {
		return false
	}
	sc, ok := b.fb.SelfCalls[pc]
	if !ok || sc == nil {
		return false
	}
	tblV, ok := b.fieldReceiver(blk, tblSlot, pc)
	if !ok {
		return false
	}
	if sc.Alt != nil {
		if !sc.IsProtoVal || !sc.Alt.IsProtoVal || sc.HasAbsUpval || sc.Alt.HasAbsUpval {
			return false
		}
		s1V, ok1 := b.emitSelfShapeGuard(sc, pc)
		s2V, ok2 := b.emitSelfShapeGuard(sc.Alt, pc)
		if !ok1 || !ok2 {
			return false
		}
		b.curSlot[a+1] = tblV
		b.curSelf[a] = sc
		b.curSelfShape[a] = s1V
		b.curSelfAltShape[a] = s2V
		return true
	}
	if sc.IsProtoVal && !sc.HasAbsUpval {
		if s1V, okD := b.emitSelfShapeGuard(sc, pc); okD {
			b.guardShapeObjDyn(blk, tblV, s1V, pc)
			b.curSlot[a+1] = tblV
			b.curSelf[a] = sc
			b.curSelfShape[a] = s1V
			return true
		}
	}
	if sc.IsProtoVal && !sc.NoMeta {
		b.emitPreRaw(Inst{
			Op:       OpGuardProtoEpoch,
			Type:     TInt,
			UpvalIdx: -1,
			ImmU:     sc.ProtoEpoch,
			DeoptPC:  pc,
		})
	}
	objV := b.guardShapeObj(blk, tblV, sc.ShapeRef, pc)
	if !sc.IsProtoVal {
		b.emitBody(blk, Inst{
			Op:      OpGuardSlotCalleePro,
			Type:    TUnknown,
			Args:    [3]ValID{objV, NoVal, NoVal},
			NumArgs: 1,
			AuxIdx:  int32(sc.Slot),
			AuxU32:  sc.MethodProtoIdx,
			DeoptPC: pc,
		})
	}
	b.curSlot[a+1] = tblV
	b.curSelf[a] = sc
	b.curSelfShape[a] = NoVal
	return true
}

func (b *loopBuilder) allocSynthTempVar(t Type) int {
	var initV ValID
	switch t {
	case TInt, TTable:
		initV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 0})
	case TFloat:
		initV = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: 0})
	case TBool:
		initV = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0})
	default:
		return -1
	}
	vi := len(b.reg.Vars)
	b.reg.Vars = append(b.reg.Vars, LoopVar{
		Type:      t,
		InitVal:   initV,
		LiveOut:   false,
		Written:   true,
		ZeroInit:  true,
		Synthetic: true,
	})
	return vi
}

func (b *loopBuilder) lowerPolySelfCall(blk *Block, a uint8, pc, endPC int, sc *SelfCall) (*Block, bool) {
	s1V := b.curSelfShape[a]
	s2V := b.curSelfAltShape[a]
	delete(b.curSelf, a)
	delete(b.curSelfShape, a)
	delete(b.curSelfAltShape, a)
	if s1V == NoVal || s2V == NoVal || sc.Alt == nil {
		return nil, false
	}
	args := make([]ValID, sc.NumParams)
	for i := 0; i < sc.NumParams; i++ {
		av, rok := b.readSlot(blk, a+1+uint8(i), TUnknown, pc)
		if !rok {
			return nil, false
		}
		args[i] = av
	}
	if len(args) == 0 || b.valType(args[0]) != TTable {
		return nil, false
	}
	for slot, vid := range b.curSlot {
		if slot == a || (slot >= a+1 && slot < a+1+uint8(sc.NumParams)) {
			continue
		}
		if _, isVar := b.varIdx[slot]; isVar || b.instOp(vid) != OpNop {
			continue
		}
		for npc := pc + 1; npc < endPC; npc++ {
			nw := b.code[npc]
			if isMMBinOp(nw.Op()) {
				continue
			}
			if b.instReadsSlot(nw, slot) {
				return nil, false
			}
			if b.instWritesSlot(nw, slot) {
				break
			}
		}
	}
	argVars := make([]int, len(args))
	argTypes := make([]Type, len(args))
	for i, av := range args {
		argVars[i] = -1
		argTypes[i] = b.valType(av)
		if b.instOp(av) == OpNop {
			vi := b.allocSynthTempVar(argTypes[i])
			if vi < 0 {
				return nil, false
			}
			argVars[i] = vi
			b.emitBody(blk, Inst{Op: OpSetVar, Type: argTypes[i], Args: [3]ValID{av, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(vi), DeoptPC: pc})
		}
	}
	resType := b.slotType[a]
	if resType != TInt && resType != TFloat && resType != TBool {
		rt := inferLeafReturnTypeWithICs(sc.MethodProto, sc.CalleeFieldICs)
		if rt == TUnknown {
			rt = inferLeafReturnTypeWithICs(sc.Alt.MethodProto, sc.Alt.CalleeFieldICs)
		}
		if rt != TInt && rt != TFloat && rt != TBool {
			return nil, false
		}
		resType = rt
	}
	resVar := b.allocSynthTempVar(resType)
	if resVar < 0 {
		return nil, false
	}

	blk1 := &Block{ID: len(b.reg.Blocks), StartPC: pc}
	b.reg.Blocks = append(b.reg.Blocks, blk1)
	blk2 := &Block{ID: len(b.reg.Blocks), StartPC: pc}
	b.reg.Blocks = append(b.reg.Blocks, blk2)
	mergeBlk := &Block{ID: len(b.reg.Blocks), StartPC: pc + 1}
	b.reg.Blocks = append(b.reg.Blocks, mergeBlk)

	isM1 := b.emitBody(blk, Inst{Op: OpCmpShapeDyn, Type: TBool, Args: [3]ValID{args[0], s1V, NoVal}, NumArgs: 2, DeoptPC: pc})
	blk.Term = Term{Kind: TermCondBr, CondVal: isM1, Succ: [2]int{blk1.ID, blk2.ID}, DeoptPC: pc}

	emitBranch := func(tb *Block, target *SelfCall, shapeV ValID) bool {
		b.curShapes = make(map[ValID]shapeCacheEntry, 4)
		b.curShapesDyn = make(map[dynShapeKey]ValID, 4)
		bArgs := make([]ValID, len(args))
		for i, av := range args {
			if argVars[i] >= 0 {
				bArgs[i] = b.emitBody(tb, Inst{Op: OpGetVar, Type: argTypes[i], AuxIdx: int32(argVars[i]), DeoptPC: pc})
			} else {
				bArgs[i] = av
			}
		}
		b.guardShapeObjDyn(tb, bArgs[0], shapeV, pc)
		rv, ok := b.inlineLeafProtoWithICs(tb, target.MethodProto, target.CalleeFieldICs, target.HasAbsUpval, int(target.AbsUpvalIdx), shapeV, bArgs, pc)
		if !ok {
			return false
		}
		rv, ok = b.coerceVal(tb, rv, resType, pc)
		if !ok {
			return false
		}
		b.emitBody(tb, Inst{Op: OpSetVar, Type: resType, Args: [3]ValID{rv, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(resVar), DeoptPC: pc})
		tb.Term = Term{Kind: TermJump, Succ: [2]int{mergeBlk.ID, -1}, DeoptPC: pc}
		return true
	}
	if !emitBranch(blk1, sc, s1V) || !emitBranch(blk2, sc.Alt, s2V) {
		return nil, false
	}

	b.curSlot = make(map[uint8]ValID, 16)
	b.curShapes = make(map[ValID]shapeCacheEntry, 4)
	b.curShapesDyn = make(map[dynShapeKey]ValID, 4)
	b.curSelf = make(map[uint8]*SelfCall, 4)
	b.curSelfShape = make(map[uint8]ValID, 4)
	b.curSelfAltShape = make(map[uint8]ValID, 4)
	res := b.emitBody(mergeBlk, Inst{Op: OpGetVar, Type: resType, AuxIdx: int32(resVar), DeoptPC: pc})
	b.writeSlot(mergeBlk, a, res, pc)
	return mergeBlk, true
}

func (b *loopBuilder) lowerPurePCallLeaf(blk *Block, a uint8, cArg, pc int, tgt *InlineTarget) bool {
	ic, ok := b.fb.IntrinsicCalls[pc]
	if !ok {
		return false
	}
	if tgt.IsPCallError {
		if ic.Kind != IntrinsicPCallError || (cArg != 1 && cArg != 2) {
			return false
		}
		if ic.FromLocal {
			if b.written[uint8(ic.SrcIdx)] {
				return false
			}
			b.emitPre(Inst{Op: OpGuardRegPCall, Type: TInt, Slot: uint8(ic.SrcIdx)})
		} else if ic.HasTabUp {
			b.emitPreRaw(Inst{Op: OpGuardTabUpPCall, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: ic.TabUpICSlot, DeoptPC: pc})
		} else {
			b.emitPreRaw(Inst{Op: OpGuardUpvalPCall, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: int32(ic.SrcIdx)})
		}
		if tgt.FromLocal {
			if b.written[tgt.LocalSlot] {
				return false
			}
			b.emitPre(Inst{Op: OpGuardRegError, Type: TInt, Slot: tgt.LocalSlot})
		} else if tgt.FromUpval {
			b.emitPreRaw(Inst{Op: OpGuardUpvalError, Type: TInt, UpvalIdx: int16(tgt.UpvalIdx), AuxIdx: int32(tgt.UpvalIdx)})
		} else {
			return false
		}
		if cArg == 2 {
			okV := b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0})
			b.writeSlot(blk, a, okV, pc)
		}
		return true
	}
	if ic.Kind != IntrinsicPCall {
		return false
	}
	if ic.FromLocal {
		if b.written[uint8(ic.SrcIdx)] {
			return false
		}
		b.emitPre(Inst{Op: OpGuardRegPCall, Type: TInt, Slot: uint8(ic.SrcIdx)})
	} else if ic.HasTabUp {
		b.emitPreRaw(Inst{Op: OpGuardTabUpPCall, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: ic.TabUpICSlot, DeoptPC: pc})
	} else {
		b.emitPreRaw(Inst{Op: OpGuardUpvalPCall, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: int32(ic.SrcIdx)})
	}
	var ck calleeKey
	var guardInst Inst
	if tgt.FromLocal {
		if b.written[tgt.LocalSlot] {
			return false
		}
		ck = calleeKey{fromLocal: true, idx: int(tgt.LocalSlot), protoIdx: tgt.ProtoIdx}
		guardInst = Inst{
			Op:       OpGuardCalleePro,
			Type:     TInt,
			Slot:     tgt.LocalSlot,
			UpvalIdx: -1,
			AuxU32:   tgt.ProtoIdx,
			DeoptPC:  pc,
		}
	} else if tgt.FromUpval {
		ck = calleeKey{fromLocal: false, idx: int(tgt.UpvalIdx), protoIdx: tgt.ProtoIdx}
		guardInst = Inst{
			Op:       OpGuardCalleePro,
			Type:     TInt,
			UpvalIdx: int16(tgt.UpvalIdx),
			AuxU32:   tgt.ProtoIdx,
			DeoptPC:  pc,
		}
	} else {
		return false
	}
	var calleeV ValID
	if cv, exists := b.calleeVal[ck]; exists {
		calleeV = cv
	} else {
		calleeV = b.emitPreRaw(guardInst)
		b.calleeVal[ck] = calleeV
	}
	if tgt.CondErr != nil {
		return b.lowerCondErrPCallLeaf(blk, a, cArg, pc, tgt, calleeV)
	}
	if canInlineEmptyLeafProto(tgt.Proto) {
		if cArg == 1 {
			return true
		}
		if cArg == 2 {
			okV := b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 1})
			b.writeSlot(blk, a, okV, pc)
			return true
		}
		return false
	}
	args := make([]ValID, tgt.NumParams)
	for i := 0; i < tgt.NumParams; i++ {
		av, rok := b.readSlot(blk, a+2+uint8(i), TUnknown, pc)
		if !rok {
			return false
		}
		args[i] = av
	}
	res, rok := b.inlineLeafProtoWithICs(blk, tgt.Proto, nil, false, -1, NoVal, args, pc)
	if !rok {
		return false
	}
	if cArg >= 2 {
		okV := b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 1})
		b.writeSlot(blk, a, okV, pc)
	}
	if cArg == 3 {
		b.writeSlot(blk, a+1, res, pc)
	}
	return true
}

func (b *loopBuilder) lowerCall(blk *Block, a uint8, bArg, pc int) bool {
	cArg := b.code[pc].C()
	if cArg == 1 && b.fb != nil {
		if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil && tgt.IsPCall && CanInlinePCallTarget(tgt, 1) {
			return b.lowerPurePCallLeaf(blk, a, cArg, pc, tgt)
		}
	}
	if cArg == 1 {
		if b.fb == nil {
			return false
		}
		tgt, ok := b.fb.InlineCalls[pc]
		if !ok || tgt == nil || (tgt != b.voidCallback && !canInlineEmptyLeafProto(tgt.Proto) && !canInlineLeafProtoTarget(tgt)) {
			return false
		}
		var calleeV ValID = NoVal
		if tgt.FromArrTable {
			v, ok := b.curSlot[a]
			if !ok || b.instOpInBlock(blk, v) != OpLoadArrClosure {
				return false
			}
			calleeV = v
		} else if tgt.FromLocal {
			if b.written[tgt.LocalSlot] {
				return false
			}
			ck := calleeKey{fromLocal: true, idx: int(tgt.LocalSlot), protoIdx: tgt.ProtoIdx}
			if cv, exists := b.calleeVal[ck]; exists {
				calleeV = cv
			} else {
				calleeV = b.emitPreRaw(Inst{
					Op:       OpGuardCalleePro,
					Type:     TInt,
					Slot:     tgt.LocalSlot,
					UpvalIdx: -1,
					AuxU32:   tgt.ProtoIdx,
					DeoptPC:  pc,
				})
				b.calleeVal[ck] = calleeV
			}
		} else if tgt.FromUpval {
			ck := calleeKey{fromLocal: false, idx: int(tgt.UpvalIdx), protoIdx: tgt.ProtoIdx}
			if cv, exists := b.calleeVal[ck]; exists {
				calleeV = cv
			} else {
				calleeV = b.emitPreRaw(Inst{
					Op:       OpGuardCalleePro,
					Type:     TInt,
					UpvalIdx: int16(tgt.UpvalIdx),
					AuxU32:   tgt.ProtoIdx,
					DeoptPC:  pc,
				})
				b.calleeVal[ck] = calleeV
			}
		} else if v, ok := b.curSlot[a]; ok && b.instOp(v) == OpGuardCalleePro {
			calleeV = v
		} else {
			return false
		}
		if canInlineEmptyLeafProto(tgt.Proto) {
			return true
		}
		args := make([]ValID, tgt.NumParams)
		for i := 0; i < tgt.NumParams; i++ {
			av, ok := b.readSlot(blk, a+1+uint8(i), TUnknown, pc)
			if !ok {
				return false
			}
			args[i] = av
		}
		_, ok = b.inlineLeafProtoTarget(blk, tgt, calleeV, args, pc)
		return ok
	}
	// Case 0: Monomorphic OP_SELF method call inline (e.g. `o:get()` or `ball:bounce()`).
	if sc, ok := b.curSelf[a]; ok && sc != nil {
		dynShape := b.curSelfShape[a]
		delete(b.curSelf, a)
		delete(b.curSelfShape, a)
		delete(b.curSelfAltShape, a)
		args := make([]ValID, sc.NumParams)
		for i := 0; i < sc.NumParams; i++ {
			av, rok := b.readSlot(blk, a+1+uint8(i), TUnknown, pc)
			if !rok {
				return false
			}
			args[i] = av
		}
		res, rok := b.inlineLeafProtoWithICs(blk, sc.MethodProto, sc.CalleeFieldICs, sc.HasAbsUpval, int(sc.AbsUpvalIdx), dynShape, args, pc)
		if !rok {
			return false
		}
		b.writeSlot(blk, a, res, pc)
		return true
	}

	// Case 1: Inline tiny pure/closed-upvalue leaf Lua function OR guarded pure/cond-error pcall(leaf, ...).
	if b.fb != nil {
		if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil && tgt.IsPCall && CanInlinePCallTarget(tgt, cArg) {
			return b.lowerPurePCallLeaf(blk, a, cArg, pc, tgt)
		}
		if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil && canInlineLeafProtoTarget(tgt) {
			var calleeV ValID = NoVal
			if tgt.FromArrTable {
				v, ok := b.curSlot[a]
				if !ok || b.instOpInBlock(blk, v) != OpLoadArrClosure {
					return false
				}
				calleeV = v
			} else if tgt.FromLocal {
				if b.written[tgt.LocalSlot] {
					return false
				}
				ck := calleeKey{fromLocal: true, idx: int(tgt.LocalSlot), protoIdx: tgt.ProtoIdx}
				if cv, exists := b.calleeVal[ck]; exists {
					calleeV = cv
				} else {
					calleeV = b.emitPreRaw(Inst{
						Op:       OpGuardCalleePro,
						Type:     TInt,
						Slot:     tgt.LocalSlot,
						UpvalIdx: -1,
						AuxU32:   tgt.ProtoIdx,
						DeoptPC:  pc,
					})
					b.calleeVal[ck] = calleeV
				}
			} else if tgt.FromUpval {
				ck := calleeKey{fromLocal: false, idx: int(tgt.UpvalIdx), protoIdx: tgt.ProtoIdx}
				if cv, exists := b.calleeVal[ck]; exists {
					calleeV = cv
				} else {
					calleeV = b.emitPreRaw(Inst{
						Op:       OpGuardCalleePro,
						Type:     TInt,
						UpvalIdx: int16(tgt.UpvalIdx),
						AuxU32:   tgt.ProtoIdx,
						DeoptPC:  pc,
					})
					b.calleeVal[ck] = calleeV
				}
			} else if v, ok := b.curSlot[a]; ok && b.instOp(v) == OpGuardCalleePro {
				calleeV = v
			} else {
				if b.written[a] {
					return false
				}
				ck := calleeKey{fromLocal: true, idx: int(a), protoIdx: tgt.ProtoIdx}
				if cv, exists := b.calleeVal[ck]; exists {
					calleeV = cv
				} else {
					calleeV = b.emitPreRaw(Inst{
						Op:       OpGuardCalleePro,
						Type:     TInt,
						Slot:     a,
						UpvalIdx: -1,
						AuxU32:   tgt.ProtoIdx,
						DeoptPC:  pc,
					})
					b.calleeVal[ck] = calleeV
				}
			}
			args := make([]ValID, tgt.NumParams)
			for i := 0; i < tgt.NumParams; i++ {
				av, ok := b.readSlot(blk, a+1+uint8(i), TUnknown, pc)
				if !ok {
					return false
				}
				args[i] = av
			}
			res, ok := b.inlineLeafProtoTarget(blk, tgt, calleeV, args, pc)
			if !ok {
				return false
			}
			b.writeSlot(blk, a, res, pc)
			return true
		}
	}

	// Case 2: String byte/sub fusion (string.byte(s[, i]) and zero-alloc byte(sub(s, k, k))).
	if b.fb != nil {
		if ic, ok := b.fb.IntrinsicCalls[pc]; ok && (ic.Kind == IntrinsicStrSub || ic.Kind == IntrinsicStrByte) {
			return b.lowerStringCall(blk, a, bArg, pc, ic)
		}
	}

	// Case 3: Hardware math.sqrt / math.abs intrinsic (1 arg, 1 return).
	if bArg != 2 {
		return false
	}
	var isSqrt, isAbs bool
	if v, ok := b.curSlot[a]; ok {
		op := b.instOp(v)
		isSqrt = op == OpGuardUpvalSqrt || op == OpGuardRegSqrt
		isAbs = op == OpGuardUpvalAbs || op == OpGuardRegAbs
	}
	if !isSqrt && !isAbs && b.fb != nil {
		if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind != IntrinsicNone {
			if ic.FromLocal {
				slot := uint8(ic.SrcIdx)
				if b.written[slot] {
					return false
				}
				if ic.Kind == IntrinsicSqrt {
					b.emitPre(Inst{Op: OpGuardRegSqrt, Type: TInt, Slot: slot})
					isSqrt = true
				} else if ic.Kind == IntrinsicAbs {
					b.emitPre(Inst{Op: OpGuardRegAbs, Type: TInt, Slot: slot})
					isAbs = true
				}
			} else {
				if ic.Kind == IntrinsicSqrt {
					b.emitPreRaw(Inst{Op: OpGuardUpvalSqrt, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: int32(ic.SrcIdx)})
					isSqrt = true
				} else if ic.Kind == IntrinsicAbs {
					b.emitPreRaw(Inst{Op: OpGuardUpvalAbs, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: int32(ic.SrcIdx)})
					isAbs = true
				}
			}
		}
	}
	if !isSqrt && !isAbs {
		fromLocal, srcIdx, ok := b.resolveCallSource(pc, a)
		if !ok || !fromLocal {
			return false
		}
		srcSlot := uint8(srcIdx)
		if b.written[srcSlot] {
			return false
		}
		name := b.localNameForSlot(srcSlot, pc)
		switch name {
		case "sqrt":
			b.emitPre(Inst{Op: OpGuardRegSqrt, Type: TInt, Slot: srcSlot})
			isSqrt = true
		case "abs":
			b.emitPre(Inst{Op: OpGuardRegAbs, Type: TInt, Slot: srcSlot})
			isAbs = true
		default:
			return false
		}
	}
	if isSqrt {
		argV, ok := b.readSlot(blk, a+1, TFloat, pc)
		if !ok {
			return false
		}
		res := b.emitBody(blk, Inst{Op: OpSqrtF, Type: TFloat, Args: [3]ValID{argV, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	argV, ok := b.readSlot(blk, a+1, TUnknown, pc)
	if !ok {
		return false
	}
	if b.valType(argV) == TInt {
		res := b.emitBody(blk, Inst{Op: OpAbsI, Type: TInt, Args: [3]ValID{argV, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		b.writeSlot(blk, a, res, pc)
		return true
	}
	argF, ok := b.coerceVal(blk, argV, TFloat, pc)
	if !ok {
		return false
	}
	res := b.emitBody(blk, Inst{Op: OpAbsF, Type: TFloat, Args: [3]ValID{argF, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
	b.writeSlot(blk, a, res, pc)
	return true
}

func (b *loopBuilder) localNameForSlot(slot uint8, pc int) string {
	// Scan pre-loop bytecode for `local sqrt = math.sqrt` / `local abs = math.abs`
	// (GETFIELD dst, tbl, K["sqrt"|"abs"] or MOVE dst, src). Preheader OpGuardRegSqrt/Abs
	// still verifies the exact runtime staticNative index on entry.
	cur := slot
	for p := pc - 1; p >= 0; p-- {
		w := b.code[p]
		switch w.Op() {
		case bytecode.OP_MOVE:
			if uint8(w.A()) == cur {
				cur = uint8(w.B())
			}
		case bytecode.OP_GETFIELD:
			if uint8(w.A()) == cur {
				c := w.C()
				if c < len(b.p.Consts) && b.p.Consts[c].Kind == bytecode.ConstString {
					name := b.p.Consts[c].Str
					if name == "sqrt" || name == "abs" {
						return name
					}
				}
				return ""
			}
		case bytecode.OP_GETUPVAL:
			if uint8(w.A()) == cur {
				uv := w.B()
				if uv < len(b.p.Upvalues) {
					name := b.p.Upvalues[uv].Name
					if name == "sqrt" || name == "abs" {
						return name
					}
				}
				return ""
			}
		}
	}
	return ""
}

func (b *loopBuilder) constIntOfInBlock(blk *Block, id ValID) (int64, bool) {
	if blk != nil {
		for depth := 0; depth < 4; depth++ {
			resolved := false
			for i := len(blk.Insts) - 1; i >= 0; i-- {
				in := &blk.Insts[i]
				if in.Dead || in.ID != id {
					continue
				}
				if in.Op == OpConstInt {
					return in.ImmI, true
				}
				if in.Op == OpGetVar {
					vi := in.AuxIdx
					for j := i - 1; j >= 0; j-- {
						sw := &blk.Insts[j]
						if !sw.Dead && sw.Op == OpSetVar && sw.AuxIdx == vi {
							id = sw.Args[0]
							resolved = true
							break
						}
					}
					break
				}
				return 0, false
			}
			if !resolved {
				break
			}
		}
	}
	return b.constIntOf(id)
}

func (b *loopBuilder) constIntOf(id ValID) (int64, bool) {
	for i := range b.reg.Preheader {
		in := &b.reg.Preheader[i]
		if in.ID == id && !in.Dead && in.Op == OpConstInt {
			return in.ImmI, true
		}
	}
	for _, blk := range b.reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.ID == id && !in.Dead && in.Op == OpConstInt {
				return in.ImmI, true
			}
		}
	}
	return 0, false
}

func (b *loopBuilder) instOp(id ValID) Op {
	for i := range b.reg.Preheader {
		if b.reg.Preheader[i].ID == id {
			return b.reg.Preheader[i].Op
		}
	}
	return OpNop
}

func (b *loopBuilder) instOpInBlock(blk *Block, id ValID) Op {
	if blk != nil {
		for i := len(blk.Insts) - 1; i >= 0; i-- {
			if blk.Insts[i].ID == id {
				return blk.Insts[i].Op
			}
		}
	}
	return b.instOp(id)
}

// leafReturnIndex finds the single OP_RETURN1 (or OP_RETURN with B==2) terminating a tiny leaf proto,
// allowing the standard trailing unreachable OP_RETURN0 emitted by the Lua compiler.
func leafReturnIndex(p *bytecode.Proto) int {
	n := len(p.Code)
	if n < 2 {
		return -1
	}
	end := n - 1
	if end >= 1 && p.Code[end].Op() == bytecode.OP_RETURN0 {
		end--
	}
	w := p.Code[end]
	if w.Op() == bytecode.OP_RETURN1 || (w.Op() == bytecode.OP_RETURN && w.B() == 2) {
		return end
	}
	return -1
}

// canInlineEmptyLeafProto reports whether p is a pure no-op leaf (e.g. `function f() end`)
// with no upvalues, no varargs, and only OP_RETURN0 (or OP_RETURN B==1).
func canInlineEmptyLeafProto(p *bytecode.Proto) bool {
	if p == nil || p.IsVararg() || len(p.Upvalues) > 0 || len(p.Code) != 1 {
		return false
	}
	w := p.Code[0]
	return w.Op() == bytecode.OP_RETURN0 || (w.Op() == bytecode.OP_RETURN && w.B() == 1)
}

const maxCapturedLeafCode = 36

// canInlineLeafProtoTarget reports whether tgt is a small pure leaf OR a small leaf with
// 1-2 closed upvalues (tagInt / arrInt / arrFloat) and optional branchless int select diamonds.
func canInlineLeafProtoTarget(tgt *InlineTarget) bool {
	if tgt == nil || tgt.Proto == nil || tgt.Proto.IsVararg() {
		return false
	}
	if len(tgt.Proto.Upvalues) == 0 {
		return canInlineLeafProto(tgt.Proto)
	}
	p := tgt.Proto
	if len(p.Upvalues) > 2 || len(tgt.UpvalKinds) != len(p.Upvalues) || len(p.Code) > maxCapturedLeafCode {
		return false
	}
	for _, uk := range tgt.UpvalKinds {
		if uk == CalleeUpvalNone {
			return false
		}
	}
	retIdx := leafReturnIndex(p)
	if retIdx < 1 {
		return false
	}
	for i := 0; i < retIdx; {
		w := p.Code[i]
		op := w.Op()
		if isMMBinOp(op) {
			i++
			continue
		}
		if isLeafCompareOp(op) {
			nextIdx, ok := validateSelectDiamond(p, tgt.UpvalKinds, i, retIdx)
			if !ok {
				return false
			}
			i = nextIdx
			continue
		}
		if !isLeafSimpleOp(p, tgt.UpvalKinds, w) {
			return false
		}
		i++
	}
	return true
}

func isLeafCompareOp(op bytecode.OpCode) bool {
	switch op {
	case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE,
		bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
		return true
	}
	return false
}

func isLeafSimpleOp(p *bytecode.Proto, uvKinds []CalleeUpvalKind, w bytecode.Instruction) bool {
	op := w.Op()
	switch op {
	case bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
		bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK,
		bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_MOD, bytecode.OP_IDIV, bytecode.OP_UNM:
		return true
	case bytecode.OP_MODK, bytecode.OP_IDIVK:
		k := p.Consts[w.C()]
		return k.Kind == bytecode.ConstInt && k.Int != 0
	case bytecode.OP_GETUPVAL:
		uv := w.B()
		return uv < len(uvKinds) && uvKinds[uv] != CalleeUpvalNone
	case bytecode.OP_SETUPVAL:
		uv := w.B()
		return uv < len(uvKinds) && uvKinds[uv] == CalleeUpvalClosedInt
	case bytecode.OP_GETTABLE:
		return true
	case bytecode.OP_SETTABLE:
		return true
	}
	return false
}

func isLeafPureScalarOp(p *bytecode.Proto, w bytecode.Instruction) bool {
	switch w.Op() {
	case bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_ADDI,
		bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_UNM:
		return true
	case bytecode.OP_LOADK:
		k := p.Consts[w.Bx()]
		return k.Kind == bytecode.ConstInt || k.Kind == bytecode.ConstFloat
	case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
		k := p.Consts[w.C()]
		return k.Kind == bytecode.ConstInt || k.Kind == bytecode.ConstFloat
	}
	return false
}

type selectDiamond struct {
	cmpPC      int
	thenStart  int
	thenEnd    int // exclusive
	hasElse    bool
	elseStart  int
	elseEnd    int // exclusive
	endPC      int
	isUpval    bool
	dstReg     uint8
	dstUpval   int
}

func matchSelectDiamond(p *bytecode.Proto, uvKinds []CalleeUpvalKind, pc, limit int) (selectDiamond, bool) {
	var d selectDiamond
	if pc+2 >= limit || !isLeafCompareOp(p.Code[pc].Op()) || p.Code[pc+1].Op() != bytecode.OP_JMP {
		return d, false
	}
	sj := p.Code[pc+1].SJ()
	if sj <= 0 {
		return d, false
	}
	skipTarget := pc + 2 + sj
	if skipTarget > limit {
		return d, false
	}
	// Check if there is a trailing JMP at the end of the then-branch (if/else diamond).
	thenStart := pc + 2
	hasElse := false
	thenEnd := skipTarget
	elseStart := skipTarget
	elseEnd := skipTarget
	endPC := skipTarget
	if skipTarget-1 > thenStart && p.Code[skipTarget-1].Op() == bytecode.OP_JMP {
		esj := p.Code[skipTarget-1].SJ()
		if esj > 0 && skipTarget+esj <= limit {
			hasElse = true
			thenEnd = skipTarget - 1
			elseStart = skipTarget
			elseEnd = skipTarget + esj
			endPC = elseEnd
		}
	}

	collectPureBranch := func(start, end int) (dstReg uint8, dstUV int, isUV bool, count int, ok bool) {
		dstUV = -1
		for i := start; i < end; i++ {
			bw := p.Code[i]
			if isMMBinOp(bw.Op()) {
				continue
			}
			if bw.Op() == bytecode.OP_SETUPVAL {
				uv := bw.B()
				if uv >= len(uvKinds) || uvKinds[uv] != CalleeUpvalClosedInt || i != end-1 {
					return 0, -1, false, 0, false
				}
				return uint8(bw.A()), uv, true, count + 1, true
			}
			if !isLeafPureScalarOp(p, bw) {
				return 0, -1, false, 0, false
			}
			dstReg = uint8(bw.A())
			count++
			if count > 2 {
				return 0, -1, false, 0, false
			}
		}
		if count == 0 {
			return 0, -1, false, 0, false
		}
		return dstReg, -1, false, count, true
	}

	tr, tuv, tisUV, _, okT := collectPureBranch(thenStart, thenEnd)
	if !okT {
		return d, false
	}
	if !hasElse {
		if tisUV {
			return d, false // require else branch for SETUPVAL
		}
		return selectDiamond{
			cmpPC: pc, thenStart: thenStart, thenEnd: thenEnd,
			hasElse: false, endPC: endPC, isUpval: false, dstReg: tr,
		}, true
	}
	er, euv, eisUV, _, okE := collectPureBranch(elseStart, elseEnd)
	if !okE {
		return d, false
	}
	// Lua 5.5 peephole: `if c then uv = e1 else uv = e2 end` emits SETUPVAL at end of `then`,
	// JMP over `e2` straight to a shared SETUPVAL at `elseEnd`!
	if tisUV && !eisUV && er == tr && elseEnd < limit &&
		p.Code[elseEnd].Op() == bytecode.OP_SETUPVAL &&
		uint8(p.Code[elseEnd].A()) == tr && p.Code[elseEnd].B() == tuv {
		eisUV, euv = true, tuv
		endPC = elseEnd + 1
	}
	if tisUV != eisUV {
		return d, false
	}
	if tisUV {
		if tuv != euv {
			return d, false
		}
	} else if tr != er {
		return d, false
	}
	return selectDiamond{
		cmpPC: pc, thenStart: thenStart, thenEnd: thenEnd,
		hasElse: true, elseStart: elseStart, elseEnd: elseEnd,
		endPC: endPC, isUpval: tisUV, dstReg: tr, dstUpval: tuv,
	}, true
}

func validateSelectDiamond(p *bytecode.Proto, uvKinds []CalleeUpvalKind, pc, limit int) (int, bool) {
	d, ok := matchSelectDiamond(p, uvKinds, pc, limit)
	if !ok {
		return 0, false
	}
	return d.endPC, true
}

func (b *loopBuilder) hoistCalleeUpval(calleeV ValID, uvIdx int, kind CalleeUpvalKind, callPC int) (ValID, bool) {
	if calleeV == NoVal {
		return NoVal, false
	}
	k := calleeUvKey{callee: calleeV, uvIdx: uvIdx}
	if v, ok := b.calleeUvVal[k]; ok {
		return v, true
	}
	var v ValID
	switch kind {
	case CalleeUpvalClosedInt:
		v = b.emitPreRaw(Inst{
			Op:       OpGuardCalleeClosedInt,
			Type:     TInt,
			Args:     [3]ValID{calleeV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			AuxIdx:   int32(uvIdx),
			DeoptPC:  callPC,
		})
	case CalleeUpvalArrInt:
		v = b.emitPreRaw(Inst{
			Op:       OpGuardCalleeUpvalArr,
			Type:     TArrInt,
			Args:     [3]ValID{calleeV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			AuxIdx:   int32(uvIdx),
			DeoptPC:  callPC,
		})
		b.arrLenVal[v] = b.emitPre(Inst{Op: OpLoadArrLen, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1})
	case CalleeUpvalArrFloat:
		v = b.emitPreRaw(Inst{
			Op:       OpGuardCalleeUpvalArr,
			Type:     TArrFloat,
			Args:     [3]ValID{calleeV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			AuxIdx:   int32(uvIdx),
			DeoptPC:  callPC,
		})
		b.arrLenVal[v] = b.emitPre(Inst{Op: OpLoadArrLen, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1})
	case CalleeUpvalArrGenericFloat:
		v = b.emitPreRaw(Inst{
			Op:       OpGuardCalleeUpvalArr,
			Type:     TArrGenericFloat,
			Args:     [3]ValID{calleeV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
			AuxIdx:   int32(uvIdx),
			DeoptPC:  callPC,
		})
		b.arrLenVal[v] = b.emitPre(Inst{Op: OpLoadArrLen, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1})
	default:
		return NoVal, false
	}
	b.calleeUvVal[k] = v
	return v, true
}

func (b *loopBuilder) inlineLeafProtoTarget(blk *Block, tgt *InlineTarget, calleeV ValID, args []ValID, callPC int) (ValID, bool) {
	if len(tgt.Proto.Upvalues) == 0 {
		return b.inlineLeafProtoWithICs(blk, tgt.Proto, nil, false, -1, NoVal, args, callPC)
	}
	lp := tgt.Proto
	retIdx := leafReturnIndex(lp)
	if b.voidCallback == tgt {
		retIdx = len(lp.Code) - 1
	}
	if retIdx < 1 {
		return NoVal, false
	}
	slots := make(map[uint8]ValID, lp.MaxStackSize)
	for i, v := range args {
		slots[uint8(i)] = v
	}
	// Pre-hoist referenced upvalues (or emit body upvalue guards when calleeV is loaded dynamically in body).
	calleeInPre := b.instOp(calleeV) != OpNop
	uvVals := make([]ValID, len(tgt.UpvalKinds))
	for ui := range uvVals {
		uvVals[ui] = NoVal
	}
	getUV := func(uv int) (ValID, CalleeUpvalKind, bool) {
		if uv < 0 || uv >= len(tgt.UpvalKinds) {
			return NoVal, CalleeUpvalNone, false
		}
		if uvVals[uv] == NoVal {
			if calleeInPre {
				v, ok := b.hoistCalleeUpval(calleeV, uv, tgt.UpvalKinds[uv], callPC)
				if !ok {
					return NoVal, CalleeUpvalNone, false
				}
				uvVals[uv] = v
			} else {
				if tgt.UpvalKinds[uv] != CalleeUpvalClosedInt {
					return NoVal, CalleeUpvalNone, false
				}
				uvVals[uv] = b.emitBody(blk, Inst{
					Op:       OpGuardCalleeClosedInt,
					Type:     TInt,
					Args:     [3]ValID{calleeV, NoVal, NoVal},
					NumArgs:  1,
					UpvalIdx: -1,
					AuxIdx:   int32(uv),
					DeoptPC:  callPC,
				})
			}
		}
		return uvVals[uv], tgt.UpvalKinds[uv], true
	}

	emitSimple := func(curSlots map[uint8]ValID, w bytecode.Instruction) bool {
		op := w.Op()
		a := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			v, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			curSlots[a] = v
		case bytecode.OP_LOADI:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SBx()), DeoptPC: callPC})
		case bytecode.OP_LOADF:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: callPC})
		case bytecode.OP_LOADK:
			k := lp.Consts[w.Bx()]
			if k.Kind == bytecode.ConstInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int, DeoptPC: callPC})
			} else if k.Kind == bytecode.ConstFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float), DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_GETUPVAL:
			uv := w.B()
			uvV, uk, ok := getUV(uv)
			if !ok {
				return false
			}
			if uk == CalleeUpvalClosedInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpLoadClosedInt, Type: TInt, Args: [3]ValID{uvV, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else {
				curSlots[a] = uvV
			}
		case bytecode.OP_SETUPVAL:
			uv := w.B()
			uvV, uk, ok := getUV(uv)
			if !ok || uk != CalleeUpvalClosedInt {
				return false
			}
			val, ok := curSlots[a]
			if !ok || b.valType(val) != TInt {
				return false
			}
			b.emitBody(blk, Inst{Op: OpStoreClosedInt, Type: TUnknown, Args: [3]ValID{uvV, val, NoVal}, NumArgs: 2, DeoptPC: callPC})
		case bytecode.OP_GETTABLE:
			arrV, ok1 := curSlots[uint8(w.B())]
			idxV, ok2 := curSlots[uint8(w.C())]
			if !ok1 || !ok2 || b.valType(idxV) != TInt {
				return false
			}
			at := b.valType(arrV)
			if at == TArrInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpLoadArrInt, Type: TInt, Args: [3]ValID{arrV, idxV, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else if at == TArrFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpLoadArrFloat, Type: TFloat, Args: [3]ValID{arrV, idxV, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else if at == TArrGenericFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpLoadArrGenericFloat, Type: TFloat, Args: [3]ValID{arrV, idxV, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_SETTABLE:
			arrV, ok1 := curSlots[a]
			idxV, ok2 := curSlots[uint8(w.B())]
			if !ok1 || !ok2 || b.valType(idxV) != TInt {
				return false
			}
			var valV ValID
			if w.K() {
				k := lp.Consts[w.C()]
				if k.Kind == bytecode.ConstInt {
					valV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
				} else if k.Kind == bytecode.ConstFloat {
					valV = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
				} else {
					return false
				}
			} else {
				var ok3 bool
				valV, ok3 = curSlots[uint8(w.C())]
				if !ok3 {
					return false
				}
			}
			at := b.valType(arrV)
			if at == TArrInt && b.valType(valV) == TInt {
				b.emitBody(blk, Inst{Op: OpStoreArrInt, Type: TUnknown, Args: [3]ValID{arrV, idxV, valV}, NumArgs: 3, DeoptPC: callPC})
			} else if at == TArrFloat {
				fv, ok := b.coerceVal(blk, valV, TFloat, callPC)
				if !ok {
					return false
				}
				b.emitBody(blk, Inst{Op: OpStoreArrFlt, Type: TUnknown, Args: [3]ValID{arrV, idxV, fv}, NumArgs: 3, DeoptPC: callPC})
			} else if at == TArrGenericFloat {
				fv, ok := b.coerceVal(blk, valV, TFloat, callPC)
				if !ok {
					return false
				}
				b.emitBody(blk, Inst{Op: OpStoreArrGenericFlt, Type: TUnknown, Args: [3]ValID{arrV, idxV, fv}, NumArgs: 3, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_ADDI:
			v, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			sc := int64(w.SC())
			vt := b.valType(v)
			if vt == TInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, ImmI: sc, DeoptPC: callPC})
			} else if vt == TFloat {
				kc := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(sc))})
				b.markIntConstFloat(kc)
				curSlots[a] = b.emitBody(blk, Inst{Op: OpAddF, Type: TFloat, Args: [3]ValID{v, kc, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_UNM:
			v, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			vt := b.valType(v)
			if vt == TInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpNegI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else if vt == TFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpNegF, Type: TFloat, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_MODK, bytecode.OP_IDIVK:
			lhs, ok := curSlots[uint8(w.B())]
			if !ok || b.valType(lhs) != TInt {
				return false
			}
			k := lp.Consts[w.C()]
			if k.Kind != bytecode.ConstInt || k.Int == 0 {
				return false
			}
			ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
			iop := OpModI
			if op == bytecode.OP_IDIVK {
				iop = OpIDivI
			}
			curSlots[a] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, BCE: true, DeoptPC: callPC})
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			lhs, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			k := lp.Consts[w.C()]
			if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat {
				return false
			}
			lt := b.valType(lhs)
			if lt != TInt && lt != TFloat {
				return false
			}
			isF := op == bytecode.OP_DIVK || k.Kind == bytecode.ConstFloat || lt == TFloat
			if isF {
				lf, ok := b.coerceVal(blk, lhs, TFloat, callPC)
				if !ok {
					return false
				}
				kf := k.Float
				if k.Kind == bytecode.ConstInt {
					kf = float64(k.Int)
				}
				rf := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(kf)})
				if k.Kind == bytecode.ConstInt {
					b.markIntConstFloat(rf)
				}
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithFOp(op), Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithIOp(op), Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, DeoptPC: callPC})
			}
		case bytecode.OP_MOD, bytecode.OP_IDIV:
			lhs, ok1 := curSlots[uint8(w.B())]
			rhs, ok2 := curSlots[uint8(w.C())]
			if !ok1 || !ok2 || b.valType(lhs) != TInt || b.valType(rhs) != TInt {
				return false
			}
			iop := OpModI
			if op == bytecode.OP_IDIV {
				iop = OpIDivI
			}
			curSlots[a] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: callPC})
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV:
			lhs, ok1 := curSlots[uint8(w.B())]
			rhs, ok2 := curSlots[uint8(w.C())]
			if !ok1 || !ok2 {
				return false
			}
			lt, rt := b.valType(lhs), b.valType(rhs)
			if (lt != TInt && lt != TFloat) || (rt != TInt && rt != TFloat) {
				return false
			}
			isF := op == bytecode.OP_DIV || lt == TFloat || rt == TFloat
			if isF {
				lf, ok1 := b.coerceVal(blk, lhs, TFloat, callPC)
				rf, ok2 := b.coerceVal(blk, rhs, TFloat, callPC)
				if !ok1 || !ok2 {
					return false
				}
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithFOp(op), Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithIOp(op), Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: callPC})
			}
		default:
			return false
		}
		return true
	}

	cloneSlots := func(src map[uint8]ValID) map[uint8]ValID {
		dst := make(map[uint8]ValID, len(src)+2)
		for k, v := range src {
			dst[k] = v
		}
		return dst
	}

	for i := 0; i < retIdx; {
		w := lp.Code[i]
		if isMMBinOp(w.Op()) {
			i++
			continue
		}
		if isLeafCompareOp(w.Op()) {
			d, ok := matchSelectDiamond(lp, tgt.UpvalKinds, i, retIdx)
			if !ok {
				return NoVal, false
			}
			// Build condVal that is TRUE when the then-branch executes.
			// Lua compare op: `if (cmp != k) then skip next JMP`. So JMP is taken when cmp == k,
			// and the then-branch (fallthrough) executes when cmp != k (i.e. inverted k!).
			var cc CmpCond
			var lhs, rhs ValID
			var immVal int64
			hasImm := false
			switch w.Op() {
			case bytecode.OP_EQ:
				cc = CmpEQ
				lhs, ok = slots[uint8(w.A())]
				if !ok {
					return NoVal, false
				}
				rhs, ok = slots[uint8(w.B())]
			case bytecode.OP_LT:
				cc = CmpLT
				lhs, ok = slots[uint8(w.A())]
				if !ok {
					return NoVal, false
				}
				rhs, ok = slots[uint8(w.B())]
			case bytecode.OP_LE:
				cc = CmpLE
				lhs, ok = slots[uint8(w.A())]
				if !ok {
					return NoVal, false
				}
				rhs, ok = slots[uint8(w.B())]
			case bytecode.OP_EQI:
				cc, immVal, hasImm = CmpEQ, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_LTI:
				cc, immVal, hasImm = CmpLT, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_LEI:
				cc, immVal, hasImm = CmpLE, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_GTI:
				cc, immVal, hasImm = CmpGT, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_GEI:
				cc, immVal, hasImm = CmpGE, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			}
			if !ok {
				return NoVal, false
			}
			lt := b.valType(lhs)
			var condV ValID
			if lt == TFloat || (!hasImm && b.valType(rhs) == TFloat) {
				lf, ok1 := b.coerceVal(blk, lhs, TFloat, callPC)
				if !ok1 {
					return NoVal, false
				}
				var rf ValID
				if hasImm {
					if immVal < -(1<<53) || immVal > (1<<53) {
						return NoVal, false
					}
					rf = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(immVal))})
				} else {
					var ok2 bool
					rf, ok2 = b.coerceVal(blk, rhs, TFloat, callPC)
					if !ok2 {
						return NoVal, false
					}
				}
				condV = b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: callPC})
				if w.K() {
					condV = b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{condV, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
				}
			} else {
				if hasImm {
					rhs = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: immVal})
				}
				if b.valType(lhs) != TInt || b.valType(rhs) != TInt {
					return NoVal, false
				}
				if w.K() {
					cc = cc.Invert()
				}
				condV = b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: callPC})
			}

			thenSlots := cloneSlots(slots)
			for j := d.thenStart; j < d.thenEnd; j++ {
				tw := lp.Code[j]
				if isMMBinOp(tw.Op()) || (d.isUpval && tw.Op() == bytecode.OP_SETUPVAL) {
					continue
				}
				if !emitSimple(thenSlots, tw) {
					return NoVal, false
				}
			}
			tVal, okT := thenSlots[d.dstReg]
			if !okT {
				return NoVal, false
			}
			var fVal ValID
			if d.hasElse {
				elseSlots := cloneSlots(slots)
				for j := d.elseStart; j < d.elseEnd; j++ {
					ew := lp.Code[j]
					if isMMBinOp(ew.Op()) || (d.isUpval && ew.Op() == bytecode.OP_SETUPVAL) {
						continue
					}
					if !emitSimple(elseSlots, ew) {
						return NoVal, false
					}
				}
				var okF bool
				fVal, okF = elseSlots[d.dstReg]
				if !okF {
					return NoVal, false
				}
			} else {
				var okF bool
				fVal, okF = slots[d.dstReg]
				if !okF {
					return NoVal, false
				}
			}
			tt, ft := b.valType(tVal), b.valType(fVal)
			var selV ValID
			if tt == TFloat || ft == TFloat {
				if d.isUpval {
					return NoVal, false
				}
				tf, ok1 := b.coerceVal(blk, tVal, TFloat, callPC)
				ff, ok2 := b.coerceVal(blk, fVal, TFloat, callPC)
				if !ok1 || !ok2 {
					return NoVal, false
				}
				selV = b.emitBody(blk, Inst{Op: OpSelectF, Type: TFloat, Args: [3]ValID{condV, tf, ff}, NumArgs: 3, DeoptPC: callPC})
			} else if tt == TInt && ft == TInt {
				selV = b.emitBody(blk, Inst{Op: OpSelectI, Type: TInt, Args: [3]ValID{condV, tVal, fVal}, NumArgs: 3, DeoptPC: callPC})
			} else {
				return NoVal, false
			}
			if d.isUpval {
				uvV, uk, ok := getUV(d.dstUpval)
				if !ok || uk != CalleeUpvalClosedInt {
					return NoVal, false
				}
				b.emitBody(blk, Inst{Op: OpStoreClosedInt, Type: TUnknown, Args: [3]ValID{uvV, selV, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				slots[d.dstReg] = selV
			}
			i = d.endPC
			continue
		}
		if !emitSimple(slots, w) {
			return NoVal, false
		}
		i++
	}
	if b.voidCallback == tgt {
		return NoVal, true
	}
	retW := lp.Code[retIdx]
	res, ok := slots[uint8(retW.A())]
	return res, ok
}

// canInlineLeafProto reports whether p is a tiny straight-line pure numeric leaf function
// (no loops, no branches, no upvals, no varargs, single return value).
func canInlineLeafProto(p *bytecode.Proto) bool {
	return canInlineLeafProtoWithICs(p, nil, false, -1)
}

func isStatefulLeafOp(p *bytecode.Proto, fieldICs map[int]FieldFeedback, hasAbsUpval bool, absUpvalIdx int, pc int, absRegs map[uint8]bool) bool {
	w := p.Code[pc]
	op := w.Op()
	a := uint8(w.A())
	switch op {
	case bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
		bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE,
		bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK,
		bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_MOD, bytecode.OP_IDIV, bytecode.OP_UNM:
		delete(absRegs, a)
		return true
	case bytecode.OP_MODK, bytecode.OP_IDIVK:
		k := p.Consts[w.C()]
		if k.Kind != bytecode.ConstInt || k.Int == 0 {
			return false
		}
		delete(absRegs, a)
		return true
	case bytecode.OP_GETFIELD, bytecode.OP_SETFIELD:
		if fieldICs == nil {
			return false
		}
		if _, ok := fieldICs[pc]; !ok {
			return false
		}
		if op == bytecode.OP_GETFIELD {
			delete(absRegs, a)
		}
		return true
	case bytecode.OP_GETUPVAL:
		if !hasAbsUpval || w.B() != absUpvalIdx {
			return false
		}
		absRegs[a] = true
		return true
	case bytecode.OP_CALL:
		if !hasAbsUpval || w.B() != 2 || w.C() != 2 || !absRegs[a] {
			return false
		}
		delete(absRegs, a)
		return true
	}
	return false
}

func canInlineLeafProtoWithICs(p *bytecode.Proto, fieldICs map[int]FieldFeedback, hasAbsUpval bool, absUpvalIdx int) bool {
	if p == nil || p.IsVararg() {
		return false
	}
	if fieldICs == nil {
		if len(p.Upvalues) > 0 || len(p.Code) > 28 {
			return false
		}
	} else {
		if len(p.Code) > 80 {
			return false
		}
		if len(p.Upvalues) > 0 && !(hasAbsUpval && len(p.Upvalues) == 1) {
			return false
		}
	}
	retIdx := leafReturnIndex(p)
	if retIdx < 1 {
		return false
	}
	absRegs := make(map[uint8]bool, 4)
	for i := 0; i < retIdx; {
		w := p.Code[i]
		op := w.Op()
		if isMMBinOp(op) {
			i++
			continue
		}
		if fieldICs != nil && isLeafCompareOp(op) {
			if i+2 >= retIdx || p.Code[i+1].Op() != bytecode.OP_JMP {
				return false
			}
			sj := p.Code[i+1].SJ()
			if sj <= 0 {
				return false
			}
			endIf := i + 2 + sj
			if endIf > retIdx {
				return false
			}
			// Reject if/else (trailing JMP) and nested branches inside then-block.
			if endIf-1 > i+2 && p.Code[endIf-1].Op() == bytecode.OP_JMP {
				return false
			}
			thenAbs := make(map[uint8]bool, len(absRegs))
			for k, v := range absRegs {
				thenAbs[k] = v
			}
			for j := i + 2; j < endIf; j++ {
				if isMMBinOp(p.Code[j].Op()) {
					continue
				}
				if !isStatefulLeafOp(p, fieldICs, hasAbsUpval, absUpvalIdx, j, thenAbs) {
					return false
				}
			}
			i = endIf
			continue
		}
		if !isStatefulLeafOp(p, fieldICs, hasAbsUpval, absUpvalIdx, i, absRegs) {
			return false
		}
		i++
	}
	return true
}

func inferLeafReturnType(p *bytecode.Proto) Type {
	return inferLeafReturnTypeWithICs(p, nil)
}

func inferLeafReturnTypeWithICs(p *bytecode.Proto, fieldICs map[int]FieldFeedback) Type {
	if retIdx := leafReturnIndex(p); retIdx >= 1 {
		retReg := uint8(p.Code[retIdx].A())
		sawBool := false
		allBool := true
		for i := 0; i < retIdx; i++ {
			w := p.Code[i]
			op := w.Op()
			if isMMBinOp(op) || op == bytecode.OP_JMP || isLeafCompareOp(op) || op == bytecode.OP_SETFIELD {
				continue
			}
			if uint8(w.A()) == retReg {
				if op == bytecode.OP_LOADTRUE || op == bytecode.OP_LOADFALSE {
					sawBool = true
				} else {
					allBool = false
				}
			}
		}
		if sawBool && allBool {
			return TBool
		}
	}
	for _, w := range p.Code {
		if w.Op() == bytecode.OP_DIV || w.Op() == bytecode.OP_DIVK || w.Op() == bytecode.OP_LOADF {
			return TFloat
		}
		if w.Op() == bytecode.OP_GETFIELD && fieldICs != nil {
			return TUnknown
		}
	}
	for _, k := range p.Consts {
		if k.Kind == bytecode.ConstFloat {
			return TFloat
		}
	}
	return TInt
}

func (b *loopBuilder) inlineLeafProtoWithICs(blk *Block, lp *bytecode.Proto, fieldICs map[int]FieldFeedback, hasAbsUpval bool, absUpvalIdx int, dynSelfShape ValID, args []ValID, callPC int) (ValID, bool) {
	retIdx := leafReturnIndex(lp)
	if retIdx < 1 {
		return NoVal, false
	}
	lpHasFloat := false
	for _, w := range lp.Code {
		if w.Op() == bytecode.OP_DIV || w.Op() == bytecode.OP_DIVK || w.Op() == bytecode.OP_LOADF {
			lpHasFloat = true
			break
		}
	}
	if !lpHasFloat {
		for _, k := range lp.Consts {
			if k.Kind == bytecode.ConstFloat {
				lpHasFloat = true
				break
			}
		}
	}
	type fieldKey struct {
		obj  ValID
		slot int32
	}
	slots := make(map[uint8]ValID, lp.MaxStackSize)
	for i, v := range args {
		slots[uint8(i)] = v
	}
	fieldVals := make(map[fieldKey]ValID, 8)
	fieldKind := make(map[fieldKey]Type, 8)
	dirtyFields := make(map[fieldKey]bool, 8)
	absRegs := make(map[uint8]bool, 4)

	cloneMap := func(src map[uint8]ValID) map[uint8]ValID {
		dst := make(map[uint8]ValID, len(src)+2)
		for k, v := range src {
			dst[k] = v
		}
		return dst
	}
	cloneFields := func(src map[fieldKey]ValID) map[fieldKey]ValID {
		dst := make(map[fieldKey]ValID, len(src)+2)
		for k, v := range src {
			dst[k] = v
		}
		return dst
	}
	cloneDirty := func(src map[fieldKey]bool) map[fieldKey]bool {
		dst := make(map[fieldKey]bool, len(src)+2)
		for k, v := range src {
			dst[k] = v
		}
		return dst
	}
	cloneBoolMap := func(src map[uint8]bool) map[uint8]bool {
		dst := make(map[uint8]bool, len(src)+2)
		for k, v := range src {
			dst[k] = v
		}
		return dst
	}

	execOne := func(i int, curSlots map[uint8]ValID, curFields map[fieldKey]ValID, curDirty map[fieldKey]bool, curAbs map[uint8]bool) bool {
		w := lp.Code[i]
		op := w.Op()
		a := uint8(w.A())
		switch op {
		case bytecode.OP_GETUPVAL:
			if !hasAbsUpval || w.B() != absUpvalIdx {
				return false
			}
			curAbs[a] = true
		case bytecode.OP_CALL:
			if !hasAbsUpval || w.B() != 2 || w.C() != 2 || !curAbs[a] {
				return false
			}
			delete(curAbs, a)
			argV, ok := curSlots[a+1]
			if !ok {
				return false
			}
			vt := b.valType(argV)
			if vt == TInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpAbsI, Type: TInt, Args: [3]ValID{argV, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else if vt == TFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpAbsF, Type: TFloat, Args: [3]ValID{argV, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_GETFIELD:
			delete(curAbs, a)
			fic, ok := fieldICs[i]
			if !ok {
				return false
			}
			tblV, ok := curSlots[uint8(w.B())]
			if !ok || b.valType(tblV) != TTable {
				return false
			}
			var objV ValID
			if dynSelfShape != NoVal && w.B() == 0 {
				objV = b.guardShapeObjDyn(blk, tblV, dynSelfShape, callPC)
			} else {
				objV = b.guardShapeObj(blk, tblV, fic.ShapeRef, callPC)
			}
			fk := fieldKey{obj: objV, slot: int32(fic.Slot)}
			if cached, exists := curFields[fk]; exists {
				curSlots[a] = cached
				return true
			}
			var loaded ValID
			var ft Type
			if fic.ValKind == FieldInt || (fic.ValKind == FieldUnknown && !lpHasFloat) {
				ft = TInt
				loaded = b.emitBody(blk, Inst{Op: OpLoadSlotInt, Type: TInt, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(fic.Slot), DeoptPC: callPC})
			} else {
				ft = TFloat
				loaded = b.emitBody(blk, Inst{Op: OpLoadSlotFloat, Type: TFloat, Args: [3]ValID{objV, NoVal, NoVal}, NumArgs: 1, AuxIdx: int32(fic.Slot), DeoptPC: callPC})
			}
			curFields[fk] = loaded
			fieldVals[fk] = loaded
			fieldKind[fk] = ft
			curSlots[a] = loaded
		case bytecode.OP_SETFIELD:
			fic, ok := fieldICs[i]
			if !ok {
				return false
			}
			tblV, ok := curSlots[a]
			if !ok || b.valType(tblV) != TTable {
				return false
			}
			var objV ValID
			if dynSelfShape != NoVal && a == 0 {
				objV = b.guardShapeObjDyn(blk, tblV, dynSelfShape, callPC)
			} else {
				objV = b.guardShapeObj(blk, tblV, fic.ShapeRef, callPC)
			}
			fk := fieldKey{obj: objV, slot: int32(fic.Slot)}
			// Require read-before-write so markWrittenShapes proves ImmI = 0 (safe on metatable objects).
			if _, seen := fieldVals[fk]; !seen {
				return false
			}
			var valV ValID
			if w.K() {
				k := lp.Consts[w.C()]
				if k.Kind == bytecode.ConstInt {
					valV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
				} else if k.Kind == bytecode.ConstFloat {
					valV = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
				} else {
					return false
				}
			} else {
				var ok3 bool
				valV, ok3 = curSlots[uint8(w.C())]
				if !ok3 {
					return false
				}
			}
			if b.valType(valV) != fieldKind[fk] {
				return false
			}
			curFields[fk] = valV
			curDirty[fk] = true
		case bytecode.OP_MOVE:
			delete(curAbs, a)
			v, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			curSlots[a] = v
		case bytecode.OP_LOADI:
			delete(curAbs, a)
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SBx()), DeoptPC: callPC})
		case bytecode.OP_LOADF:
			delete(curAbs, a)
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: callPC})
		case bytecode.OP_LOADTRUE:
			delete(curAbs, a)
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 1, DeoptPC: callPC})
		case bytecode.OP_LOADFALSE:
			delete(curAbs, a)
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: callPC})
		case bytecode.OP_LOADK:
			delete(curAbs, a)
			k := lp.Consts[w.Bx()]
			if k.Kind == bytecode.ConstInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int, DeoptPC: callPC})
			} else if k.Kind == bytecode.ConstFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float), DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_ADDI:
			delete(curAbs, a)
			v, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			sc := int64(w.SC())
			vt := b.valType(v)
			if vt == TInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, ImmI: sc, DeoptPC: callPC})
			} else if vt == TFloat {
				kc := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(sc))})
				b.markIntConstFloat(kc)
				curSlots[a] = b.emitBody(blk, Inst{Op: OpAddF, Type: TFloat, Args: [3]ValID{v, kc, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_UNM:
			delete(curAbs, a)
			v, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			vt := b.valType(v)
			if vt == TInt {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpNegI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else if vt == TFloat {
				curSlots[a] = b.emitBody(blk, Inst{Op: OpNegF, Type: TFloat, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
			} else {
				return false
			}
		case bytecode.OP_MODK, bytecode.OP_IDIVK:
			delete(curAbs, a)
			lhs, ok := curSlots[uint8(w.B())]
			if !ok || b.valType(lhs) != TInt {
				return false
			}
			k := lp.Consts[w.C()]
			if k.Kind != bytecode.ConstInt || k.Int == 0 {
				return false
			}
			ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
			iop := OpModI
			if op == bytecode.OP_IDIVK {
				iop = OpIDivI
			}
			curSlots[a] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, BCE: true, DeoptPC: callPC})
		case bytecode.OP_MOD, bytecode.OP_IDIV:
			delete(curAbs, a)
			lhs, ok1 := curSlots[uint8(w.B())]
			rhs, ok2 := curSlots[uint8(w.C())]
			if !ok1 || !ok2 || b.valType(lhs) != TInt || b.valType(rhs) != TInt {
				return false
			}
			iop := OpModI
			if op == bytecode.OP_IDIV {
				iop = OpIDivI
			}
			curSlots[a] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: callPC})
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			delete(curAbs, a)
			lhs, ok := curSlots[uint8(w.B())]
			if !ok {
				return false
			}
			k := lp.Consts[w.C()]
			if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat {
				return false
			}
			lt := b.valType(lhs)
			if lt != TInt && lt != TFloat {
				return false
			}
			isF := op == bytecode.OP_DIVK || k.Kind == bytecode.ConstFloat || lt == TFloat
			if isF {
				lf, ok := b.coerceVal(blk, lhs, TFloat, callPC)
				if !ok {
					return false
				}
				kf := k.Float
				if k.Kind == bytecode.ConstInt {
					kf = float64(k.Int)
				}
				rf := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(kf)})
				if k.Kind == bytecode.ConstInt {
					b.markIntConstFloat(rf)
				}
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithFOp(op), Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithIOp(op), Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, DeoptPC: callPC})
			}
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV:
			delete(curAbs, a)
			lhs, ok1 := curSlots[uint8(w.B())]
			rhs, ok2 := curSlots[uint8(w.C())]
			if !ok1 || !ok2 {
				return false
			}
			lt, rt := b.valType(lhs), b.valType(rhs)
			if (lt != TInt && lt != TFloat) || (rt != TInt && rt != TFloat) {
				return false
			}
			isF := op == bytecode.OP_DIV || lt == TFloat || rt == TFloat
			if isF {
				lf, ok1 := b.coerceVal(blk, lhs, TFloat, callPC)
				rf, ok2 := b.coerceVal(blk, rhs, TFloat, callPC)
				if !ok1 || !ok2 {
					return false
				}
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithFOp(op), Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: callPC})
			} else {
				curSlots[a] = b.emitBody(blk, Inst{Op: mapArithIOp(op), Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: callPC})
			}
		default:
			return false
		}
		return true
	}

	for i := 0; i < retIdx; {
		w := lp.Code[i]
		if isMMBinOp(w.Op()) {
			i++
			continue
		}
		if fieldICs != nil && isLeafCompareOp(w.Op()) {
			if i+2 >= retIdx || lp.Code[i+1].Op() != bytecode.OP_JMP {
				return NoVal, false
			}
			sj := lp.Code[i+1].SJ()
			endIf := i + 2 + sj
			if sj <= 0 || endIf > retIdx {
				return NoVal, false
			}
			var cc CmpCond
			var lhs, rhs ValID
			var immVal int64
			hasImm, ok := false, false
			switch w.Op() {
			case bytecode.OP_EQ:
				cc = CmpEQ
				lhs, ok = slots[uint8(w.A())]
				if ok {
					rhs, ok = slots[uint8(w.B())]
				}
			case bytecode.OP_LT:
				cc = CmpLT
				lhs, ok = slots[uint8(w.A())]
				if ok {
					rhs, ok = slots[uint8(w.B())]
				}
			case bytecode.OP_LE:
				cc = CmpLE
				lhs, ok = slots[uint8(w.A())]
				if ok {
					rhs, ok = slots[uint8(w.B())]
				}
			case bytecode.OP_EQI:
				cc, immVal, hasImm = CmpEQ, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_LTI:
				cc, immVal, hasImm = CmpLT, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_LEI:
				cc, immVal, hasImm = CmpLE, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_GTI:
				cc, immVal, hasImm = CmpGT, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			case bytecode.OP_GEI:
				cc, immVal, hasImm = CmpGE, int64(w.SB()), true
				lhs, ok = slots[uint8(w.A())]
			}
			if !ok {
				return NoVal, false
			}
			var condV ValID
			if b.valType(lhs) == TFloat || (!hasImm && b.valType(rhs) == TFloat) {
				lf, ok1 := b.coerceVal(blk, lhs, TFloat, callPC)
				if !ok1 {
					return NoVal, false
				}
				var rf ValID
				if hasImm {
					if immVal < -(1<<53) || immVal > (1<<53) {
						return NoVal, false
					}
					rf = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(immVal))})
				} else {
					var ok2 bool
					rf, ok2 = b.coerceVal(blk, rhs, TFloat, callPC)
					if !ok2 {
						return NoVal, false
					}
				}
				condV = b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: callPC})
				if w.K() {
					condV = b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{condV, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC})
				}
			} else {
				if hasImm {
					rhs = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: immVal})
				}
				if b.valType(lhs) != TInt || b.valType(rhs) != TInt {
					return NoVal, false
				}
				if w.K() {
					cc = cc.Invert()
				}
				condV = b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: callPC})
			}

			thenSlots := cloneMap(slots)
			thenFields := cloneFields(fieldVals)
			thenDirty := cloneDirty(dirtyFields)
			thenAbs := cloneBoolMap(absRegs)
			for j := i + 2; j < endIf; j++ {
				if isMMBinOp(lp.Code[j].Op()) {
					continue
				}
				if !execOne(j, thenSlots, thenFields, thenDirty, thenAbs) {
					return NoVal, false
				}
			}
			// Merge dirty fields via OpSelectI / OpSelectF (sorted for determinism).
			var fkeys []fieldKey
			for fk := range thenDirty {
				if thenFields[fk] != fieldVals[fk] {
					fkeys = append(fkeys, fk)
				}
			}
			for a := 1; a < len(fkeys); a++ {
				cur := fkeys[a]
				j := a - 1
				for j >= 0 && (fkeys[j].obj > cur.obj || (fkeys[j].obj == cur.obj && fkeys[j].slot > cur.slot)) {
					fkeys[j+1] = fkeys[j]
					j--
				}
				fkeys[j+1] = cur
			}
			for _, fk := range fkeys {
				oldV, okOld := fieldVals[fk]
				if !okOld {
					return NoVal, false
				}
				newV := thenFields[fk]
				if fieldKind[fk] == TFloat {
					fieldVals[fk] = b.emitBody(blk, Inst{Op: OpSelectF, Type: TFloat, Args: [3]ValID{condV, newV, oldV}, NumArgs: 3, DeoptPC: callPC})
				} else {
					fieldVals[fk] = b.emitBody(blk, Inst{Op: OpSelectI, Type: TInt, Args: [3]ValID{condV, newV, oldV}, NumArgs: 3, DeoptPC: callPC})
				}
				dirtyFields[fk] = true
			}
			// Merge modified pre-existing slots via OpSelectI / OpSelectF (covers `bounced = true`).
			for r := uint8(0); r < uint8(lp.MaxStackSize); r++ {
				oldV, existed := slots[r]
				newV, existsT := thenSlots[r]
				if !existed || !existsT || oldV == newV {
					continue
				}
				ot, nt := b.valType(oldV), b.valType(newV)
				if ot != nt {
					continue
				}
				if ot == TInt || ot == TBool {
					slots[r] = b.emitBody(blk, Inst{Op: OpSelectI, Type: ot, Args: [3]ValID{condV, newV, oldV}, NumArgs: 3, DeoptPC: callPC})
				} else if ot == TFloat {
					slots[r] = b.emitBody(blk, Inst{Op: OpSelectF, Type: TFloat, Args: [3]ValID{condV, newV, oldV}, NumArgs: 3, DeoptPC: callPC})
				}
			}
			i = endIf
			continue
		}
		if !execOne(i, slots, fieldVals, dirtyFields, absRegs) {
			return NoVal, false
		}
		i++
	}

	// Flush all dirty buffered fields at RETURN1 in deterministic sorted order.
	var flushKeys []fieldKey
	for fk := range dirtyFields {
		flushKeys = append(flushKeys, fk)
	}
	for a := 1; a < len(flushKeys); a++ {
		cur := flushKeys[a]
		j := a - 1
		for j >= 0 && (flushKeys[j].obj > cur.obj || (flushKeys[j].obj == cur.obj && flushKeys[j].slot > cur.slot)) {
			flushKeys[j+1] = flushKeys[j]
			j--
		}
		flushKeys[j+1] = cur
	}
	for _, fk := range flushKeys {
		v := fieldVals[fk]
		if fieldKind[fk] == TFloat {
			b.emitBody(blk, Inst{Op: OpStoreSlotFloat, Type: TUnknown, Args: [3]ValID{fk.obj, v, NoVal}, NumArgs: 2, AuxIdx: fk.slot, DeoptPC: callPC})
		} else {
			b.emitBody(blk, Inst{Op: OpStoreSlotInt, Type: TUnknown, Args: [3]ValID{fk.obj, v, NoVal}, NumArgs: 2, AuxIdx: fk.slot, DeoptPC: callPC})
		}
	}

	retW := lp.Code[retIdx]
	res, ok := slots[uint8(retW.A())]
	return res, ok
}

// buildNestedFor lowers a 2-level nested step-1 counted for loop (e.g. scimark/SPARSE)
// into 4 basic blocks inside one outer LoopForInt region:
//   Block 0: outer prefix [BodyPC, inner.EntryPC) + optional skip check if lo > hi
//   Block 1: prepBlk: OpGuardInnerPoll(lo, hi) + OpGuardDynamicRange(...) + init innerIdx/innerHi
//   Block 2: inner body [inner.BodyPC, inner.EndPC) + innerIdx++ + branch (innerIdx <= innerHi ? B2 : B3)
//   Block 3: outer suffix [inner.EndPC+1, EndPC) + TermBackedge
func (b *loopBuilder) buildNestedFor() *LoopRegion {
	inner := b.cand.Inner
	if inner == nil || b.cand.Kind != LoopForInt || b.fb == nil || (len(b.fb.ArrKinds) == 0 && len(b.fb.UpvalArrs) == 0) {
		return nil
	}
	b.innerIdxSlot = inner.ForBase + 2
	b.innerHiSlot = inner.ForBase + 1

	b.reg = &LoopRegion{
		HasInnerFor:  true,
		Kind:         LoopForInt,
		EntryPC:      b.cand.EntryPC,
		BodyPC:       b.cand.BodyPC,
		EndPC:        b.cand.EndPC,
		ExitPC:       b.cand.ExitPC,
		ForBase:      b.cand.ForBase,
		HasConstStep: b.cand.HasConstStep,
		ConstStep:    b.cand.ConstStep,
		Affine:       make(map[ValID]AffineIdx, 16),
	}

	b.forCntVal = b.emitPre(Inst{Op: OpLoopCnt, Type: TInt})
	b.forStepVal = b.emitPre(Inst{Op: OpLoopStep, Type: TInt})
	b.forIdxVal = b.emitPre(Inst{Op: OpLoopIdx, Type: TInt})
	idxSlot := b.cand.ForBase + 2
	b.varIdx[idxSlot] = len(b.reg.Vars)
	b.reg.Vars = append(b.reg.Vars, LoopVar{
		Slot:     idxSlot,
		Type:     TInt,
		InitVal:  b.forIdxVal,
		LiveOut:  false,
		Written:  true,
		IsForIdx: true,
	})

	// Detect prefix OP_LOADI writes widened to TFloat (e.g. `local sum = 0` in sparse_mult).
	b.widenedFloat = make(map[uint8]bool, 4)
	b.rowLenVar = make(map[uint8]int, 4)
	for pc := b.cand.BodyPC; pc < inner.EntryPC; pc++ {
		w := b.code[pc]
		if w.Op() == bytecode.OP_LOADI && b.slotType[uint8(w.A())] == TFloat {
			b.widenedFloat[uint8(w.A())] = true
		}
	}

	// Detect row-array locals written in outer prefix (e.g. `local vi, vj = a[i], a[j]` in lu_factor
	// or `local vd, vs = dst[y], src[y]` in matrix_copy) so they can be carried as synthetic
	// (arrBase, arrLen) LoopVars into Block 1 (dynamic bounds/alias guards) and Block 2.
	writtenInPrefix := make(map[uint8]bool, 4)
	writtenInPrefixFromGen := make(map[uint8]bool, 4)
	writtenInInnerOrSuffix := make(map[uint8]bool, 4)
	for pc := b.cand.BodyPC; pc < inner.EntryPC; pc++ {
		w := b.code[pc]
		if isMMBinOp(w.Op()) {
			continue
		}
		if b.instWritesSlot(w, uint8(w.A())) {
			writtenInPrefix[uint8(w.A())] = true
			writtenInPrefixFromGen[uint8(w.A())] = w.Op() == bytecode.OP_GETTABLE && b.arrKindMap[uint8(w.B())] == TArrGeneric
		}
	}
	for pc := inner.BodyPC; pc < b.cand.EndPC; pc++ {
		if pc == inner.EndPC {
			continue
		}
		w := b.code[pc]
		if isMMBinOp(w.Op()) {
			continue
		}
		if b.instWritesSlot(w, uint8(w.A())) {
			writtenInInnerOrSuffix[uint8(w.A())] = true
		}
	}

	// Ensure inner loop vars (innerIdx, innerHi) and any cross-segment written locals become LoopVars.
	b.written[b.innerIdxSlot] = true
	b.written[b.innerHiSlot] = true
	b.slotType[b.innerIdxSlot] = TInt
	b.slotType[b.innerHiSlot] = TInt

	// Compute which written slots are actually carried across blocks (or live-out / read before write).
	// Pure intra-block temps (e.g. R[17] reused for both col[i]:TInt and vx[col[i]]:TFloat in sparse_mult)
	// stay pure SSA values in b.curSlot and must NOT be promoted to LoopVars!
	crossSeg := make(map[uint8]bool, 8)
	segs := [][2]int{
		{b.cand.BodyPC, inner.EntryPC},
		{inner.BodyPC, inner.EndPC},
		{inner.EndPC + 1, b.cand.EndPC},
	}
	for _, seg := range segs {
		defHere := make(map[uint8]bool, 8)
		for pc := seg[0]; pc < seg[1]; pc++ {
			w := b.code[pc]
			if isMMBinOp(w.Op()) {
				continue
			}
			maxSlot := int(b.p.MaxStackSize)
			if maxSlot == 0 || maxSlot > 256 {
				maxSlot = 256
			}
			for slotIdx := range maxSlot {
				if !b.written[slotIdx] {
					continue
				}
				slot := uint8(slotIdx)
				if !defHere[slot] && b.instReadsSlot(w, slot) {
					crossSeg[slot] = true
				}
			}
			for slotIdx := range maxSlot {
				if !b.written[slotIdx] {
					continue
				}
				slot := uint8(slotIdx)
				if b.instWritesSlot(w, slot) {
					defHere[slot] = true
				}
			}
		}
	}

	for slot := uint8(0); slot < uint8(b.p.MaxStackSize); slot++ {
		if !b.written[slot] {
			continue
		}
		if slot >= b.cand.ForBase && slot <= b.cand.ForBase+2 {
			return nil
		}
		if slot == inner.ForBase {
			continue
		}
		isInnerCtrl := slot == b.innerIdxSlot || slot == b.innerHiSlot
		if !isInnerCtrl && !crossSeg[slot] && !b.liveOut[slot] {
			continue
		}
		needsInit := false
		if !isInnerCtrl {
			for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
				if pc == inner.EntryPC || pc == inner.EndPC {
					continue
				}
				w := b.code[pc]
				if isMMBinOp(w.Op()) {
					continue
				}
				if b.instReadsSlot(w, slot) {
					needsInit = true
					break
				}
				if b.instWritesSlot(w, slot) {
					break
				}
			}
		}
		t := b.slotType[slot]
		if !isInnerCtrl && t == TTable && !b.liveOut[slot] &&
			writtenInPrefix[slot] && writtenInPrefixFromGen[slot] && !writtenInInnerOrSuffix[slot] {
			ak := b.arrKindMap[slot]
			if ak == TArrFloat || ak == TArrInt {
				zeroI := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 0})
				baseVi := len(b.reg.Vars)
				b.reg.Vars = append(b.reg.Vars, LoopVar{
					Slot:      slot,
					Type:      ak,
					InitVal:   zeroI,
					LiveOut:   false,
					Written:   true,
					ZeroInit:  true,
					Synthetic: true,
				})
				lenVi := len(b.reg.Vars)
				b.reg.Vars = append(b.reg.Vars, LoopVar{
					Slot:      slot,
					Type:      TInt,
					InitVal:   zeroI,
					LiveOut:   false,
					Written:   true,
					ZeroInit:  true,
					Synthetic: true,
				})
				b.varIdx[slot] = baseVi
				b.rowLenVar[slot] = lenVi
				continue
			}
		}
		if t != TInt && t != TFloat && t != TBool {
			return nil
		}
		var initVal ValID
		if needsInit {
			switch t {
			case TInt:
				initVal = b.emitPre(Inst{Op: OpUnboxInt, Type: TInt, Slot: slot})
			case TFloat:
				initVal = b.emitPre(Inst{Op: OpUnboxFloat, Type: TFloat, Slot: slot})
			case TBool:
				initVal = b.emitPre(Inst{Op: OpUnboxBool, Type: TBool, Slot: slot})
			}
		} else {
			switch t {
			case TInt:
				initVal = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 0})
			case TFloat:
				initVal = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: 0})
			case TBool:
				initVal = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0})
			case TTable:
				initVal = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 0})
			}
		}
		b.varIdx[slot] = len(b.reg.Vars)
		b.reg.Vars = append(b.reg.Vars, LoopVar{
			Slot:     slot,
			Type:     t,
			InitVal:  initVal,
			LiveOut:  b.liveOut[slot],
			Written:  true,
			ZeroInit: !needsInit,
		})
	}

	b0 := &Block{ID: 0, StartPC: b.cand.BodyPC}
	b1 := &Block{ID: 1, StartPC: inner.EntryPC}
	b2 := &Block{ID: 2, StartPC: inner.BodyPC}
	b3 := &Block{ID: 3, StartPC: inner.EndPC + 1}
	b.reg.Blocks = []*Block{b0, b1, b2, b3}

	// Block 0: outer prefix [BodyPC, inner.EntryPC)
	if !b.lowerBlock(b0, b.cand.BodyPC, inner.EntryPC, map[int]int{inner.EntryPC: 1}) || b.failed {
		return nil
	}
	loV, okLo := b.readSlot(b0, inner.ForBase, TInt, inner.EntryPC)
	hiV, okHi := b.readSlot(b0, inner.ForBase+1, TInt, inner.EntryPC)
	if !okLo || !okHi {
		return nil
	}
	innerIdxVar := b.varIdx[b.innerIdxSlot]
	innerHiVar := b.varIdx[b.innerHiSlot]
	b.emitBody(b0, Inst{Op: OpSetVar, Type: TInt, AuxIdx: int32(innerIdxVar), Args: [3]ValID{loV, NoVal, NoVal}, NumArgs: 1, DeoptPC: inner.EntryPC})
	b.emitBody(b0, Inst{Op: OpSetVar, Type: TInt, AuxIdx: int32(innerHiVar), Args: [3]ValID{hiV, NoVal, NoVal}, NumArgs: 1, DeoptPC: inner.EntryPC})
	if len(b.widenedFloat) > 0 {
		b0.Term = Term{Kind: TermJump, Succ: [2]int{1, -1}, DeoptPC: inner.EntryPC}
	} else {
		condV := b.emitBody(b0, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{loV, hiV, NoVal}, NumArgs: 2, AuxCond: CmpLE, DeoptPC: inner.EntryPC})
		b0.Term = Term{Kind: TermCondBr, CondVal: condV, Succ: [2]int{1, 3}, DeoptPC: inner.EntryPC}
	}

	// Block 2: inner body [inner.BodyPC, inner.EndPC)
	if !b.lowerBlock(b2, inner.BodyPC, inner.EndPC, map[int]int{inner.EndPC: 3}) || b.failed {
		return nil
	}
	iCur := b.emitBody(b2, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(innerIdxVar), DeoptPC: inner.EndPC})
	iNext := b.emitBody(b2, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{iCur, NoVal, NoVal}, NumArgs: 1, ImmI: 1, DeoptPC: inner.EndPC})
	b.emitBody(b2, Inst{Op: OpSetVar, Type: TInt, AuxIdx: int32(innerIdxVar), Args: [3]ValID{iNext, NoVal, NoVal}, NumArgs: 1, DeoptPC: inner.EndPC})
	hiCur := b.emitBody(b2, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(innerHiVar), DeoptPC: inner.EndPC})
	condLoop := b.emitBody(b2, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{iNext, hiCur, NoVal}, NumArgs: 2, AuxCond: CmpLE, DeoptPC: inner.EndPC})
	b2.Term = Term{Kind: TermCondBr, CondVal: condLoop, Succ: [2]int{2, 3}, DeoptPC: inner.EndPC}

	// Block 1: prepBlk — reload lo/hi from LoopVars (per-block regalloc!), poll charge + dynamic range guards.
	lo1 := b.emitBody(b1, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(innerIdxVar), DeoptPC: inner.EntryPC})
	hi1 := b.emitBody(b1, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(innerHiVar), DeoptPC: inner.EntryPC})
	var deoptOnEmpty int64
	if len(b.widenedFloat) > 0 {
		deoptOnEmpty = 1
	}
	b.emitBody(b1, Inst{Op: OpGuardInnerPoll, Type: TUnknown, Args: [3]ValID{lo1, hi1, NoVal}, NumArgs: 2, ImmI: deoptOnEmpty, DeoptPC: inner.EntryPC})
	isInnerIdx := make(map[ValID]bool, 4)
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Op == OpGetVar && int(in.AuxIdx) == innerIdxVar {
			isInnerIdx[in.ID] = true
		}
	}
	inPre := make(map[ValID]bool, len(b.reg.Preheader))
	for i := range b.reg.Preheader {
		inPre[b.reg.Preheader[i].ID] = true
	}
	varToLenVar := make(map[int]int, len(b.rowLenVar))
	for slot, lenVi := range b.rowLenVar {
		if baseVi, ok := b.varIdx[slot]; ok {
			varToLenVar[baseVi] = lenVi
		}
	}
	getVarOfVal := make(map[ValID]int, 8)
	preConstInt := make(map[ValID]int64, 8)
	for i := range b.reg.Preheader {
		if b.reg.Preheader[i].Op == OpConstInt {
			preConstInt[b.reg.Preheader[i].ID] = b.reg.Preheader[i].ImmI
		}
	}
	idxDelta := make(map[ValID]int64, 8)
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Op == OpGetVar {
			getVarOfVal[in.ID] = int(in.AuxIdx)
			if int(in.AuxIdx) == innerIdxVar {
				idxDelta[in.ID] = 0
			}
		} else if in.Op == OpAddIImm && in.ImmI >= -4 && in.ImmI <= 4 {
			if d, ok := idxDelta[in.Args[0]]; ok && d+in.ImmI >= -4 && d+in.ImmI <= 4 {
				idxDelta[in.ID] = d + in.ImmI
			}
		} else if in.Op == OpAddI {
			if d, ok := idxDelta[in.Args[0]]; ok {
				if c, okC := preConstInt[in.Args[1]]; okC && c >= -4 && c <= 4 && d+c >= -4 && d+c <= 4 {
					idxDelta[in.ID] = d + c
				}
			} else if d, ok := idxDelta[in.Args[1]]; ok {
				if c, okC := preConstInt[in.Args[0]]; okC && c >= -4 && c <= 4 && d+c >= -4 && d+c <= 4 {
					idxDelta[in.ID] = d + c
				}
			}
		} else if in.Op == OpSubI {
			if d, ok := idxDelta[in.Args[0]]; ok {
				if c, okC := preConstInt[in.Args[1]]; okC && c >= -4 && c <= 4 && d-c >= -4 && d-c <= 4 {
					idxDelta[in.ID] = d - c
				}
			}
		}
	}
	// For the unshifted span, b0 skips empty ranges or GuardInnerPoll
	// deopts on them. The first range guard proves lo >= 1 for every
	// subsequent row, but each row still needs its own hi <= length test.
	// Do not transfer this proof through potentially wrapping offsets.
	rangeProof := RangeOrdered
	guardedArr := make(map[ValID]bool, 4)
	var guardOrder []ValID
	type deltaSpan struct{ lo, hi int64 }
	varSpans := make(map[int]deltaSpan, 4)
	varOrder := make([]int, 0, 4)
	dstArrVars := make(map[int]bool, 2)
	allArrVars := make(map[int]bool, 4)
	hasInnerStore := false
	for i := range b2.Insts {
		in := &b2.Insts[i]
		isLoad := in.Op == OpLoadArrInt || in.Op == OpLoadArrFloat || in.Op == OpLoadArrBool
		isStore := in.Op == OpStoreArrInt || in.Op == OpStoreArrFlt || in.Op == OpStoreArrBool
		if !isLoad && !isStore {
			continue
		}
		if isStore {
			hasInnerStore = true
		}
		arrV := in.Args[0]
		if isInnerIdx[in.Args[1]] && inPre[arrV] {
			if !guardedArr[arrV] {
				guardedArr[arrV] = true
				guardOrder = append(guardOrder, arrV)
			}
			in.BCE = true
		} else if arrVar, ok := getVarOfVal[arrV]; ok {
			if _, okL := varToLenVar[arrVar]; okL {
				allArrVars[arrVar] = true
				if isStore {
					dstArrVars[arrVar] = true
				}
				if d, okD := idxDelta[in.Args[1]]; okD {
					sp, seen := varSpans[arrVar]
					if !seen {
						varSpans[arrVar] = deltaSpan{lo: d, hi: d}
						varOrder = append(varOrder, arrVar)
					} else {
						if d < sp.lo {
							sp.lo = d
						}
						if d > sp.hi {
							sp.hi = d
						}
						varSpans[arrVar] = sp
					}
					in.BCE = true
				}
			}
		}
	}
	// Invariant arrays with a constant nonempty interval can version the
	// whole outer loop with one length check per array. Leave single-array
	// reductions intact for the algebraic optimizer. Row arrays selected
	// by the outer index still require their own dynamic guards below.
	var minLength int64
	if len(guardOrder) > 1 {
		lo, loOK := b.constIntOfInBlock(b0, loV)
		hi, hiOK := b.constIntOfInBlock(b0, hiV)
		if loOK && hiOK && lo >= 1 && lo <= hi && hi <= math.MaxUint32 {
			minLength = hi
		}
	}
	for _, arrV := range guardOrder {
		if minLength != 0 {
			b.emitPre(Inst{Op: OpGuardArrMinLen, Type: TUnknown, Args: [3]ValID{arrV, NoVal, NoVal}, NumArgs: 1, ImmI: minLength})
			continue
		}
		b.emitBody(b1, Inst{Op: OpGuardDynamicRange, ImmI: rangeProof, Type: TUnknown, Args: [3]ValID{arrV, lo1, hi1}, NumArgs: 3, DeoptPC: inner.EntryPC})
		rangeProof = RangePositive
	}
	for _, arrVar := range varOrder {
		sp := varSpans[arrVar]
		lenVar := varToLenVar[arrVar]
		loChk := lo1
		if sp.lo != 0 {
			loChk = b.emitBody(b1, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{lo1, NoVal, NoVal}, NumArgs: 1, ImmI: sp.lo, DeoptPC: inner.EntryPC})
		}
		hiChk := hi1
		if sp.hi != 0 {
			hiChk = b.emitBody(b1, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{hi1, NoVal, NoVal}, NumArgs: 1, ImmI: sp.hi, DeoptPC: inner.EntryPC})
		}
		len1 := b.emitBody(b1, Inst{Op: OpGetVar, Type: TInt, AuxIdx: int32(lenVar), DeoptPC: inner.EntryPC})
		var proof int64
		if sp.lo == 0 && sp.hi == 0 {
			proof = rangeProof
			rangeProof = RangePositive
		}
		b.emitBody(b1, Inst{Op: OpGuardDynamicRangeLen, ImmI: proof, Type: TUnknown, Args: [3]ValID{len1, loChk, hiChk}, NumArgs: 3, DeoptPC: inner.EntryPC})
	}
	// If inner body stores to any synthetic row array, require non-aliasing vs every other array accessed in Block 2.
	if hasInnerStore {
		emittedAlias := make(map[[2]int]bool, 4)
		for dVar := range dstArrVars {
			for oVar := range allArrVars {
				if oVar == dVar {
					continue
				}
				a, c := dVar, oVar
				if a > c {
					a, c = c, a
				}
				key := [2]int{a, c}
				if emittedAlias[key] {
					continue
				}
				emittedAlias[key] = true
				d1 := b.emitBody(b1, Inst{Op: OpGetVar, Type: b.reg.Vars[dVar].Type, AuxIdx: int32(dVar), DeoptPC: inner.EntryPC})
				o1 := b.emitBody(b1, Inst{Op: OpGetVar, Type: b.reg.Vars[oVar].Type, AuxIdx: int32(oVar), DeoptPC: inner.EntryPC})
				b.emitBody(b1, Inst{Op: OpGuardNotAlias, Type: TUnknown, Args: [3]ValID{d1, o1, NoVal}, NumArgs: 2, DeoptPC: inner.EntryPC})
			}
		}
		for i := range b2.Insts {
			in := &b2.Insts[i]
			if (in.Op == OpLoadArrInt || in.Op == OpLoadArrFloat || in.Op == OpLoadArrBool ||
				in.Op == OpStoreArrInt || in.Op == OpStoreArrFlt || in.Op == OpStoreArrBool) && !in.BCE {
				return nil
			}
		}
	}
	b1.Term = Term{Kind: TermJump, Succ: [2]int{2, -1}, DeoptPC: inner.BodyPC}

	// Block 3: outer suffix [inner.EndPC+1, EndPC)
	if !b.lowerBlock(b3, inner.EndPC+1, b.cand.EndPC, nil) || b.failed {
		return nil
	}
	if hasInnerStore && len(b3.Insts) != 0 {
		return nil
	}
	b3.Term = Term{Kind: TermBackedge, DeoptPC: b.cand.EndPC}
	if !b.validateWidenedNestedFloats(b2) {
		return nil
	}
	b.populateClosedUVTouchedMasks()
	return b.reg
}

func mapArithFOp(op bytecode.OpCode) Op {
	switch op {
	case bytecode.OP_ADD, bytecode.OP_ADDK:
		return OpAddF
	case bytecode.OP_SUB, bytecode.OP_SUBK:
		return OpSubF
	case bytecode.OP_MUL, bytecode.OP_MULK:
		return OpMulF
	default:
		return OpDivF
	}
}

func mapArithIOp(op bytecode.OpCode) Op {
	switch op {
	case bytecode.OP_ADD, bytecode.OP_ADDK:
		return OpAddI
	case bytecode.OP_SUB, bytecode.OP_SUBK:
		return OpSubI
	default:
		return OpMulI
	}
}

func (b *loopBuilder) lowerCondBranch(blk *Block, w, jmp bytecode.Instruction, pc int, pcToBlock map[int]int) bool {
	jumpPC := pc + 2 + jmp.SJ()
	fallPC := pc + 2

	resolveTarget := func(tpc int) (int, int, bool) {
		if tpc >= b.cand.ExitPC {
			return -2, tpc, true // early exit
		}
		if tpc == b.cand.EndPC || (b.cand.CondBackedge && pc+1 == b.cand.EndPC && tpc == b.cand.BodyPC) {
			return -3, b.cand.EndPC, true // backedge
		}
		if bi, ok := pcToBlock[tpc]; ok {
			return bi, 0, true
		}
		return -1, 0, false
	}

	jIdx, jExit, ok1 := resolveTarget(jumpPC)
	fIdx, fExit, ok2 := resolveTarget(fallPC)
	if !ok1 || !ok2 {
		return false
	}
	// If either branch exits or backedges directly, create a tiny trampoline block if needed so
	// TermCondBr always targets valid block indices inside LoopRegion.Blocks.
	ensureBlock := func(idx, exitPC int, isBack bool) int {
		if idx >= 0 {
			return idx
		}
		nb := &Block{ID: len(b.reg.Blocks), StartPC: exitPC}
		if isBack {
			nb.Term = Term{Kind: TermBackedge, DeoptPC: b.cand.EndPC}
		} else {
			nb.Term = Term{Kind: TermExit, ExitTargetPC: exitPC, DeoptPC: pc}
		}
		b.reg.Blocks = append(b.reg.Blocks, nb)
		return nb.ID
	}

	jumpBlk := ensureBlock(jIdx, jExit, jIdx == -3)
	fallBlk := ensureBlock(fIdx, fExit, fIdx == -3)
	if iw := b.innerBackedgeAt(pc + 1); iw != nil && jumpPC == iw.BodyPC && jIdx >= 0 {
		pollBlk := &Block{
			ID:      len(b.reg.Blocks),
			StartPC: jumpPC,
			Term:    Term{Kind: TermJump, Succ: [2]int{jumpBlk, -1}, DeoptPC: pc + 1, PollPC: iw.BodyPC},
		}
		b.reg.Blocks = append(b.reg.Blocks, pollBlk)
		jumpBlk = pollBlk.ID
	}
	if b.virt != nil {
		if jIdx >= 0 {
			b.snapshotVirtExit(jumpPC)
		}
		if fIdx >= 0 {
			b.snapshotVirtExit(fallPC)
		}
	}

	// Build condition value (true => take jumpBlk if w.K()==true, or fallBlk if w.K()==false).
	a := uint8(w.A())
	// Fold constant-error comparisons on a proven-error conditional-pcall result slot
	// (e.g. `elseif v == "bad" then` on the ok==false branch).
	if ce, ok := b.condErrCur[a]; ok && ce.state == condErrKnownErr {
		switch w.Op() {
		case bytecode.OP_TEST:
			truthy := constTruthyLua(ce.errConst)
			taken := jumpBlk
			if truthy != w.K() {
				taken = fallBlk
			}
			b.mergeCondErrIn(taken, b.condErrCur)
			blk.Term = Term{Kind: TermJump, Succ: [2]int{taken, -1}, DeoptPC: pc}
			return true
		case bytecode.OP_EQK:
			eq := constEqualLua(ce.errConst, b.p.Consts[w.B()])
			taken := jumpBlk
			if eq != w.K() {
				taken = fallBlk
			}
			b.mergeCondErrIn(taken, b.condErrCur)
			blk.Term = Term{Kind: TermJump, Succ: [2]int{taken, -1}, DeoptPC: pc}
			return true
		case bytecode.OP_EQI:
			eq := constEqualLua(ce.errConst, bytecode.Constant{Kind: bytecode.ConstInt, Int: int64(w.SB())})
			taken := jumpBlk
			if eq != w.K() {
				taken = fallBlk
			}
			b.mergeCondErrIn(taken, b.condErrCur)
			blk.Term = Term{Kind: TermJump, Succ: [2]int{taken, -1}, DeoptPC: pc}
			return true
		}
		return false
	}

	var condVal ValID
	switch w.Op() {
	case bytecode.OP_TEST:
		v, ok := b.readSlot(blk, a, TBool, pc)
		if !ok {
			return false
		}
		// Lua OP_TEST: if (isTruthy(R[A]) != k) then skip next JMP; i.e. jump when isTruthy == k.
		if w.K() {
			condVal = v
		} else {
			condVal = b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		}
	case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
		condVal = b.emitCmpRR(blk, w.Op(), a, uint8(w.B()), w.K(), pc)
		if condVal == NoVal {
			return false
		}
	case bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
		condVal = b.emitCmpI(blk, w.Op(), a, int64(w.SB()), w.K(), pc)
		if condVal == NoVal {
			return false
		}
	case bytecode.OP_EQK:
		k := b.p.Consts[w.B()]
		if k.Kind == bytecode.ConstInt {
			condVal = b.emitCmpI(blk, bytecode.OP_EQI, a, k.Int, w.K(), pc)
		} else if k.Kind == bytecode.ConstFloat {
			// Only compare against a float constant when lhs is already float64
			// (avoid rounding int64 values > 2^53 into equal float64 values).
			lhs, ok := b.readSlot(blk, a, TUnknown, pc)
			if !ok || b.valType(lhs) != TFloat {
				return false
			}
			rhs := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
			cc := CmpEQ
			if !w.K() {
				cc = CmpNE
			}
			condVal = b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		} else {
			return false
		}
		if condVal == NoVal {
			return false
		}
	default:
		return false
	}

	var jumpMap, fallMap map[uint8]condErrSlotState
	if len(b.condErrCur) > 0 {
		jumpMap = cloneCondErrMap(b.condErrCur)
		fallMap = cloneCondErrMap(b.condErrCur)
		if w.Op() == bytecode.OP_TEST {
			for slot, st := range b.condErrCur {
				if st.okSlot == a && st.state == condErrUnknown {
					if w.K() {
						// jump when truthy (ok==true), fall when falsy (ok==false)
						stOK := st
						stOK.state = condErrKnownOK
						jumpMap[slot] = stOK
						stErr := st
						stErr.state = condErrKnownErr
						fallMap[slot] = stErr
					} else {
						// fall when truthy (ok==true), jump when falsy (ok==false)
						stOK := st
						stOK.state = condErrKnownOK
						fallMap[slot] = stOK
						stErr := st
						stErr.state = condErrKnownErr
						jumpMap[slot] = stErr
					}
				}
			}
		}
	}
	if jIdx >= 0 {
		b.mergeCondErrIn(jumpBlk, jumpMap)
	}
	if fIdx >= 0 {
		b.mergeCondErrIn(fallBlk, fallMap)
	}

	blk.Term = Term{
		Kind:    TermCondBr,
		CondVal: condVal,
		Succ:    [2]int{jumpBlk, fallBlk},
		DeoptPC: pc,
	}
	return true
}

func (b *loopBuilder) emitCmpRR(blk *Block, op bytecode.OpCode, a, bSlot uint8, k bool, pc int) ValID {
	var cc CmpCond
	switch op {
	case bytecode.OP_EQ:
		cc = CmpEQ
	case bytecode.OP_LT:
		cc = CmpLT
	case bytecode.OP_LE:
		cc = CmpLE
	}
	// Note: for floats, !(a < b) is NOT (a >= b) on NaN! Instead we keep the true condition and swap succs via OpNotB if needed.
	// Wait: OpCmpF directly evaluates the IEEE-754 ordered relation for EQ/LT/LE/GT/GE, and for NE evaluates unordered-or-not-equal!
	// For !k with LT/LE on floats, emitting OpCmpF(LT) + OpNotB preserves exact IEEE-754 NaN semantics!
	lhs, ok1 := b.readSlot(blk, a, TUnknown, pc)
	if !ok1 {
		lhs, ok1 = b.readSlot(blk, a, TInt, pc)
	}
	rhs, ok2 := b.readSlot(blk, bSlot, TUnknown, pc)
	if !ok2 {
		rhs, ok2 = b.readSlot(blk, bSlot, TInt, pc)
	}
	if !ok1 || !ok2 {
		return NoVal
	}
	lt, rt := b.valType(lhs), b.valType(rhs)
	isF := lt == TFloat || rt == TFloat
	if isF {
		// Only compare as float64 when both operands are already float64 (avoid int64 > 2^53 precision loss).
		if lt != TFloat || rt != TFloat {
			return NoVal
		}
		v := b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		if !k {
			v = b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		}
		return v
	}
	if lt != TInt {
		lhs, ok1 = b.readSlot(blk, a, TInt, pc)
	}
	if rt != TInt {
		rhs, ok2 = b.readSlot(blk, bSlot, TInt, pc)
	}
	if !ok1 || !ok2 {
		return NoVal
	}
	if !k {
		cc = cc.Invert()
	}
	return b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
}

func (b *loopBuilder) emitCmpI(blk *Block, op bytecode.OpCode, a uint8, imm int64, k bool, pc int) ValID {
	var cc CmpCond
	switch op {
	case bytecode.OP_EQI:
		cc = CmpEQ
	case bytecode.OP_LTI:
		cc = CmpLT
	case bytecode.OP_LEI:
		cc = CmpLE
	case bytecode.OP_GTI:
		cc = CmpGT
	case bytecode.OP_GEI:
		cc = CmpGE
	}
	lhs, ok := b.readSlot(blk, a, TUnknown, pc)
	if !ok {
		return NoVal
	}
	lt := b.valType(lhs)
	if lt == TFloat {
		// Only compare float64 against an integer immediate when the integer is
		// exactly representable in IEEE-754 float64 (|imm| <= 2^53).
		if imm < -(1<<53) || imm > (1<<53) {
			return NoVal
		}
		rhs := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(imm))})
		v := b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		if !k {
			v = b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		}
		return v
	}
	if lt != TInt {
		return NoVal
	}
	rhs := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: imm})
	if !k {
		cc = cc.Invert()
	}
	return b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
}
