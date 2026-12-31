package ir

import "github.com/yuchanns/moelua/bytecode"

// PeriodicStrBytePlan describes a single-block step-1 counted LoopForInt whose
// sole body effect is accumulating unsigned bytes from a preheader-guarded
// non-external string over a constant period M (`1 <= M <= 256`):
//
//	for i = lo, hi do
//	    acc = acc + byte(str, ((i + off) % M) + 1)   -- or & (M-1)
//	end
//
// Because every byte lies in [0, 255], every partial sum of nFull full periods
// is exact in IEEE-754 float64 whenever |acc| + nFull*periodSum <= 2^53 (and
// exact modulo 2^64 for TInt accumulators).
type PeriodicStrBytePlan struct {
	StrVal   ValID // preheader OpUnboxStr (TStr)
	IdxVar   int   // LoopForInt index LoopVar
	AccVar   int   // TFloat or TInt accumulator LoopVar
	IsFloat  bool
	Period   int64 // 1 <= Period <= 256
	OffDelta int64 // signed delta added to idx before % / & (e.g. -1 for (i-1)%M+1)
	Trace    bool
}

// CanInlinePurePCallLeaf reports whether p is a small, zero-upvalue, non-vararg,
// empty or single-return Lua function containing only pure non-throwing scalar ops.
// Guarded caller argument unboxing still deopts safely to baseline pcall on
// non-numeric inputs so error paths remain 100% PUC Lua 5.5.1 exact.
func CanInlinePurePCallLeaf(p *bytecode.Proto) bool {
	if canInlineEmptyLeafProto(p) {
		return true
	}
	if p == nil || p.IsVararg() || len(p.Upvalues) > 0 || len(p.Code) > 28 {
		return false
	}
	retIdx := leafReturnIndex(p)
	if retIdx < 1 {
		return false
	}
	for i := 0; i < retIdx; i++ {
		w := p.Code[i]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		switch op {
		case bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
			bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE,
			bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
			bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_UNM,
			bytecode.OP_BNOT, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR,
			bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK,
			bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_SHL, bytecode.OP_SHR:
		default:
			return false
		}
	}
	return true
}

// CanInlinePurePCallLeafForCall reports whether a pure leaf pcall(p, ...) can be
// inlined for caller result count cArg (1=0 results, 2=ok only, 3=ok+val1).
func CanInlinePurePCallLeafForCall(p *bytecode.Proto, cArg int) bool {
	if cArg < 1 || cArg > 3 {
		return false
	}
	if canInlineEmptyLeafProto(p) {
		return cArg <= 2
	}
	return CanInlinePurePCallLeaf(p)
}

// extractPeriodicStrIdx recognizes `((src + off) % M) + 1` or `((src + off) & (M-1)) + 1`
// where 1 <= M <= 256 and src is an OpGetVar of a loop index (or an expression built from it).
func extractPeriodicStrIdx(idxID ValID, defs map[ValID]*Inst, consts map[ValID]int64) (srcVar int, period, offDelta int64, isMask, ok bool) {
	add1 := defs[idxID]
	if add1 == nil || add1.Dead {
		return -1, 0, 0, false, false
	}
	var modID ValID
	if add1.Op == OpAddIImm && add1.ImmI == 1 {
		modID = add1.Args[0]
	} else if add1.Op == OpAddI {
		if c, cok := consts[add1.Args[1]]; cok && c == 1 {
			modID = add1.Args[0]
		} else if c, cok := consts[add1.Args[0]]; cok && c == 1 {
			modID = add1.Args[1]
		} else {
			return -1, 0, 0, false, false
		}
	} else {
		return -1, 0, 0, false, false
	}

	mod := defs[modID]
	if mod == nil || mod.Dead {
		return -1, 0, 0, false, false
	}
	var xID ValID
	switch mod.Op {
	case OpModI:
		// Lua 5.5 floor modulo x % M (M > 0) always lies in [0, M-1] for ALL int64 x!
		m, cok := consts[mod.Args[1]]
		if !cok || m < 1 || m > 256 {
			return -1, 0, 0, false, false
		}
		xID = mod.Args[0]
		period = m
		isMask = true
	case OpAndI:
		if mask, cok := consts[mod.Args[1]]; cok && mask >= 0 && mask < 256 && ((mask+1)&mask) == 0 {
			xID = mod.Args[0]
			period = mask + 1
			isMask = true
		} else if mask, cok := consts[mod.Args[0]]; cok && mask >= 0 && mask < 256 && ((mask+1)&mask) == 0 {
			xID = mod.Args[1]
			period = mask + 1
			isMask = true
		} else {
			return -1, 0, 0, false, false
		}
	default:
		return -1, 0, 0, false, false
	}

	x := defs[xID]
	if x == nil || x.Dead {
		return -1, 0, 0, false, false
	}
	switch x.Op {
	case OpGetVar:
		return int(x.AuxIdx), period, 0, isMask, true
	case OpAddIImm:
		if g := defs[x.Args[0]]; g != nil && !g.Dead && g.Op == OpGetVar {
			return int(g.AuxIdx), period, x.ImmI, isMask, true
		}
	case OpAddI:
		if c, cok := consts[x.Args[1]]; cok {
			if g := defs[x.Args[0]]; g != nil && !g.Dead && g.Op == OpGetVar {
				return int(g.AuxIdx), period, c, isMask, true
			}
		} else if c, cok := consts[x.Args[0]]; cok {
			if g := defs[x.Args[1]]; g != nil && !g.Dead && g.Op == OpGetVar {
				return int(g.AuxIdx), period, c, isMask, true
			}
		}
	case OpSubI:
		if c, cok := consts[x.Args[1]]; cok && c != -1<<63 {
			if g := defs[x.Args[0]]; g != nil && !g.Dead && g.Op == OpGetVar {
				return int(g.AuxIdx), period, -c, isMask, true
			}
		}
	}
	return -1, 0, 0, false, false
}

// runStrByteBCE hoists OpGuardStrLen(strV, M) into the preheader and marks
// OpLoadStrByte.BCE = true when the index is proven in [1, M] by `& (M-1) + 1`.
// (For non-power-of-two `% M`, BCE is only sound when x >= 0 is guaranteed by
// a preheader check, so `& (M-1)` is always unconditionally safe!)
func runStrByteBCE(reg *LoopRegion) {
	if reg == nil || len(reg.Blocks) == 0 {
		return
	}
	preStr := make(map[ValID]bool, 4)
	consts := make(map[ValID]int64, 16)
	defs := make(map[ValID]*Inst, 32)
	existingLen := make(map[ValID]int64, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		if in.Op == OpUnboxStr {
			preStr[in.ID] = true
		} else if in.Op == OpConstInt {
			consts[in.ID] = in.ImmI
		} else if in.Op == OpGuardStrLen {
			if prev := existingLen[in.Args[0]]; in.ImmI > prev {
				existingLen[in.Args[0]] = in.ImmI
			}
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			defs[in.ID] = in
			if in.Op == OpConstInt {
				consts[in.ID] = in.ImmI
			}
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || in.Op != OpLoadStrByte || in.BCE {
				continue
			}
			strV := in.Args[0]
			if !preStr[strV] {
				continue
			}
			_, period, _, isMask, ok := extractPeriodicStrIdx(in.Args[1], defs, consts)
			if !ok || !isMask || period < 1 || period > 256 {
				continue
			}
			if existingLen[strV] < period {
				reg.Preheader = append(reg.Preheader, Inst{
					ID:       reg.newVal(),
					Op:       OpGuardStrLen,
					Type:     TInt,
					Args:     [3]ValID{strV, NoVal, NoVal},
					NumArgs:  1,
					ImmI:     period,
					UpvalIdx: -1,
					DeoptPC:  in.DeoptPC,
				})
				existingLen[strV] = period
			}
			in.BCE = true
		}
	}
}

// detectPeriodicStrByte matches a single-block step-1 LoopForInt accumulating
// periodic unsigned bytes from a preheader-guarded non-external string.
func detectPeriodicStrByte(reg *LoopRegion) {
	if plan := matchPeriodicStrByte(reg); plan != nil {
		reg.PeriodicStrByte = plan
	}
}

func matchPeriodicStrByte(reg *LoopRegion) *PeriodicStrBytePlan {
	if reg == nil || reg.Kind != LoopForInt || len(reg.Blocks) != 1 || reg.Alg != nil {
		return nil
	}
	if reg.HasInnerFor || reg.HasInnerWhile {
		return nil
	}
	if len(reg.Vars) != 2 {
		return nil
	}
	idxVar, accVar := -1, -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
		} else {
			accVar = i
		}
	}
	if idxVar < 0 || accVar < 0 {
		return nil
	}
	accType := reg.Vars[accVar].Type
	if accType != TFloat && accType != TInt {
		return nil
	}

	preStr := make(map[ValID]bool, 4)
	strLen := make(map[ValID]int64, 4)
	consts := make(map[ValID]int64, 16)
	defs := make(map[ValID]*Inst, 32)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		switch in.Op {
		case OpUnboxStr:
			preStr[in.ID] = true
		case OpGuardStrLen:
			if in.ImmI > strLen[in.Args[0]] {
				strLen[in.Args[0]] = in.ImmI
			}
		case OpConstInt:
			consts[in.ID] = in.ImmI
		}
	}

	blk := reg.Blocks[0]
	var loadByte *Inst
	var setAcc *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		switch in.Op {
		case OpConstInt, OpGetVar, OpAddIImm, OpAddI, OpSubI, OpAndI, OpIntToFloat, OpAddF:
		case OpModI:
			if !in.BCE {
				if in.NumArgs != 2 {
					return nil
				}
				c, ok := consts[in.Args[1]]
				if !ok {
					if cd := defs[in.Args[1]]; cd != nil && !cd.Dead && cd.Op == OpConstInt {
						c, ok = cd.ImmI, true
					}
				}
				if !ok || c == 0 {
					return nil
				}
			}
		case OpLoadStrByte:
			if loadByte != nil || !in.BCE || !preStr[in.Args[0]] {
				return nil
			}
			loadByte = in
		case OpSetVar:
			if setAcc != nil || int(in.AuxIdx) != accVar {
				return nil
			}
			setAcc = in
		default:
			return nil
		}
	}
	if loadByte == nil || setAcc == nil {
		return nil
	}
	srcVar, period, offDelta, isMask, ok := extractPeriodicStrIdx(loadByte.Args[1], defs, consts)
	if !ok || !isMask || srcVar != idxVar || period < 1 || period > 256 || strLen[loadByte.Args[0]] < period {
		return nil
	}
	// Verify acc' = acc + byte (or acc + float(byte)), commutative.
	addInst := defs[setAcc.Args[0]]
	if addInst == nil || addInst.Dead {
		return nil
	}
	matchByteVal := func(id ValID) bool {
		if accType == TInt {
			return id == loadByte.ID
		}
		conv := defs[id]
		return conv != nil && !conv.Dead && conv.Op == OpIntToFloat && conv.Args[0] == loadByte.ID
	}
	matchAccVal := func(id ValID) bool {
		g := defs[id]
		return g != nil && !g.Dead && g.Op == OpGetVar && int(g.AuxIdx) == accVar
	}
	if accType == TFloat && addInst.Op != OpAddF {
		return nil
	}
	if accType == TInt && addInst.Op != OpAddI {
		return nil
	}
	if !((matchAccVal(addInst.Args[0]) && matchByteVal(addInst.Args[1])) ||
		(matchAccVal(addInst.Args[1]) && matchByteVal(addInst.Args[0]))) {
		return nil
	}

	return &PeriodicStrBytePlan{
		StrVal:   loadByte.Args[0],
		IdxVar:   idxVar,
		AccVar:   accVar,
		IsFloat:  accType == TFloat,
		Period:   period,
		OffDelta: offDelta,
	}
}

func (b *loopBuilder) isPCallTabUp(tabUpPC int, dst uint8, endPC int) bool {
	if b.fb == nil {
		return false
	}
	for pc := tabUpPC + 1; pc < endPC; pc++ {
		w := b.code[pc]
		if w.Op() == bytecode.OP_CALL {
			if uint8(w.A()) == dst {
				if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind == IntrinsicPCall && ic.HasTabUp {
					return true
				}
				return false
			}
		}
		if b.instWritesSlot(w, dst) {
			return false
		}
	}
	return false
}

func (b *loopBuilder) isStrOrPCallArgMove(movePC int, dst uint8, endPC int) bool {
	if b.fb == nil {
		return false
	}
	for pc := movePC + 1; pc < endPC; pc++ {
		w := b.code[pc]
		if w.Op() == bytecode.OP_CALL {
			a := uint8(w.A())
			if ic, ok := b.fb.IntrinsicCalls[pc]; ok && dst == a+1 {
				if ic.Kind == IntrinsicStrSub || ic.Kind == IntrinsicStrByte || ic.Kind == IntrinsicPCall || ic.Kind == IntrinsicPCallError {
					return true
				}
			}
			if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind == IntrinsicPCallError && dst == a+2 && w.B() == 3 && (w.C() == 1 || w.C() == 2) {
				return true
			}
		}
		if b.instReadsSlot(w, dst) {
			return false
		}
		if b.instWritesSlot(w, dst) {
			return false
		}
	}
	return false
}

// isPCallErrorIgnoredArg reports whether a non-numeric load into dst is used solely as
// the ignored message argument (slot callA+2) of a guarded pcall(error, arg) call.
func (b *loopBuilder) isPCallErrorIgnoredArg(loadPC int, dst uint8, endPC int) bool {
	if b.fb == nil {
		return false
	}
	for pc := loadPC + 1; pc < endPC; pc++ {
		w := b.code[pc]
		if w.Op() == bytecode.OP_CALL {
			if ic, ok := b.fb.IntrinsicCalls[pc]; ok && ic.Kind == IntrinsicPCallError &&
				w.B() == 3 && (w.C() == 1 || w.C() == 2) && dst == uint8(w.A())+2 {
				return true
			}
		}
		if b.instReadsSlot(w, dst) || b.instWritesSlot(w, dst) {
			return false
		}
	}
	return false
}

func (b *loopBuilder) traceStrArgSource(callPC int, argSlot uint8) (fromLocal bool, srcIdx int, ok bool) {
	cur := argSlot
	for back := callPC - 1; back >= b.cand.BodyPC; back-- {
		w := b.code[back]
		op := w.Op()
		if op == bytecode.OP_MOVE && uint8(w.A()) == cur {
			cur = uint8(w.B())
			continue
		}
		if op == bytecode.OP_GETUPVAL && uint8(w.A()) == cur {
			return false, w.B(), true
		}
		if b.instWritesSlot(w, cur) {
			return false, -1, false
		}
	}
	if b.written[cur] {
		return false, -1, false
	}
	return true, int(cur), true
}

func (b *loopBuilder) unboxStrArg(callPC int, argSlot uint8) (ValID, bool) {
	fromLocal, srcIdx, ok := b.traceStrArgSource(callPC, argSlot)
	if !ok {
		return NoVal, false
	}
	if fromLocal {
		slot := uint8(srcIdx)
		if b.strUnboxSlot == nil {
			b.strUnboxSlot = make(map[uint8]ValID, 2)
		}
		if v, exists := b.strUnboxSlot[slot]; exists {
			return v, true
		}
		v := b.emitPreRaw(Inst{
			Op:       OpUnboxStr,
			Type:     TStr,
			Slot:     slot,
			UpvalIdx: -1,
			DeoptPC:  callPC,
		})
		b.strUnboxSlot[slot] = v
		return v, true
	}
	key := uint8(0x80 | (srcIdx & 0x7f))
	if srcIdx >= 128 {
		return NoVal, false
	}
	if b.strUnboxSlot == nil {
		b.strUnboxSlot = make(map[uint8]ValID, 2)
	}
	if v, exists := b.strUnboxSlot[key]; exists {
		return v, true
	}
	v := b.emitPreRaw(Inst{
		Op:       OpUnboxStr,
		Type:     TStr,
		UpvalIdx: int16(srcIdx),
		AuxIdx:   int32(srcIdx),
		DeoptPC:  callPC,
	})
	b.strUnboxSlot[key] = v
	return v, true
}

func (b *loopBuilder) lowerStringCall(blk *Block, a uint8, bArg, pc int, ic IntrinsicCall) bool {
	if ic.Kind == IntrinsicStrSub {
		if !b.isFusedStrSub(pc, a, bArg) {
			return false
		}
		if ic.FromLocal {
			if b.written[uint8(ic.SrcIdx)] {
				return false
			}
			b.emitPre(Inst{Op: OpGuardRegStrSub, Type: TInt, Slot: uint8(ic.SrcIdx)})
		} else {
			b.emitPreRaw(Inst{Op: OpGuardUpvalStrSub, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: int32(ic.SrcIdx)})
		}
		loV, ok1 := b.readSlot(blk, a+2, TInt, pc)
		hiV, ok2 := b.readSlot(blk, a+3, TInt, pc)
		if !ok1 || !ok2 || loV != hiV {
			return false
		}
		strV, ok := b.unboxStrArg(pc, a+1)
		if !ok {
			return false
		}
		if b.curStrSub == nil {
			b.curStrSub = make(map[uint8]strSubPending, 2)
		}
		b.curStrSub[a] = strSubPending{strV: strV, idxV: loV, pc: pc}
		return true
	}

	// IntrinsicStrByte.
	if ic.FromLocal {
		if b.written[uint8(ic.SrcIdx)] {
			return false
		}
		b.emitPre(Inst{Op: OpGuardRegStrByte, Type: TInt, Slot: uint8(ic.SrcIdx)})
	} else {
		b.emitPreRaw(Inst{Op: OpGuardUpvalStrByte, Type: TInt, UpvalIdx: int16(ic.SrcIdx), AuxIdx: int32(ic.SrcIdx)})
	}

	var strV, idxV ValID
	if bArg == 0 {
		pend, ok := b.curStrSub[a+1]
		if !ok || pend.pc != pc-1 {
			return false
		}
		delete(b.curStrSub, a+1)
		strV, idxV = pend.strV, pend.idxV
	} else if pend, ok := b.curStrSub[a+1]; ok && bArg == 2 && pend.pc == pc-1 {
		delete(b.curStrSub, a+1)
		strV, idxV = pend.strV, pend.idxV
	} else if bArg == 2 {
		var ok bool
		strV, ok = b.unboxStrArg(pc, a+1)
		if !ok {
			return false
		}
		idxV = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 1})
	} else if bArg == 3 {
		var ok bool
		strV, ok = b.unboxStrArg(pc, a+1)
		if !ok {
			return false
		}
		idxV, ok = b.readSlot(blk, a+2, TInt, pc)
		if !ok {
			return false
		}
	} else {
		return false
	}

	res := b.emitBody(blk, Inst{
		Op:      OpLoadStrByte,
		Type:    TInt,
		Args:    [3]ValID{strV, idxV, NoVal},
		NumArgs: 2,
		DeoptPC: pc,
	})
	b.writeSlot(blk, a, res, pc)
	return true
}
