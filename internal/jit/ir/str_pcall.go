package ir

import (
	"math"

	"github.com/yuchanns/moelua/bytecode"
)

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

func isPurePCallScalarOp(p *bytecode.Proto, w bytecode.Instruction) bool {
	op := w.Op()
	if isMMBinOp(op) {
		return true
	}
	switch op {
	case bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADF,
		bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE,
		bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK,
		bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_UNM,
		bytecode.OP_BNOT, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR,
		bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK,
		bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_SHL, bytecode.OP_SHR:
		return true
	case bytecode.OP_LOADK:
		idx := w.Bx()
		if idx < 0 || idx >= len(p.Consts) {
			return false
		}
		k := p.Consts[idx]
		return k.Kind == bytecode.ConstInt || k.Kind == bytecode.ConstFloat ||
			k.Kind == bytecode.ConstFalse || k.Kind == bytecode.ConstTrue
	case bytecode.OP_MODK, bytecode.OP_IDIVK:
		idx := w.C()
		if idx < 0 || idx >= len(p.Consts) {
			return false
		}
		k := p.Consts[idx]
		return k.Kind == bytecode.ConstInt && k.Int != 0
	}
	return false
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
		if !isPurePCallScalarOp(p, p.Code[i]) {
			return false
		}
	}
	return true
}

// AnalyzeCondErrPCallLeaf recognizes a small, non-vararg leaf Lua function whose
// only non-pure block is a single guarded call to error(const_val, 0) (or error())
// followed by a pure non-throwing scalar return expression.
func AnalyzeCondErrPCallLeaf(p *bytecode.Proto) (*CondErrLeafPlan, bool) {
	if p == nil || p.IsVararg() || len(p.Upvalues) > 2 || len(p.Code) < 5 || len(p.Code) > 36 {
		return nil, false
	}
	retIdx := leafReturnIndex(p)
	if retIdx < 4 {
		return nil, false
	}
	cmpPC := -1
	for i := 0; i < retIdx; i++ {
		w := p.Code[i]
		op := w.Op()
		if isPurePCallScalarOp(p, w) {
			continue
		}
		switch op {
		case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE,
			bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI,
			bytecode.OP_TEST:
			cmpPC = i
		case bytecode.OP_EQK:
			idx := w.B()
			if idx < 0 || idx >= len(p.Consts) {
				return nil, false
			}
			k := p.Consts[idx]
			if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat {
				return nil, false
			}
			cmpPC = i
		default:
			return nil, false
		}
		break
	}
	if cmpPC < 0 || cmpPC+2 >= retIdx || p.Code[cmpPC+1].Op() != bytecode.OP_JMP {
		return nil, false
	}
	sj := p.Code[cmpPC+1].SJ()
	if sj <= 0 {
		return nil, false
	}
	skipPC := cmpPC + 2 + sj
	if skipPC > retIdx {
		return nil, false
	}
	// Verify error block [cmpPC+2, skipPC):
	//   - optional trailing OP_JMP at skipPC-1 (if ... then error(...) else return ... end)
	//   - OP_CALL at callPC (B==3 with explicit level==0, or B==1 for error())
	//   - preceding instructions load callA (GETTABUP/GETUPVAL), and for B==3:
	//     callA+1 (const error object) and callA+2 (int 0).
	errEnd := skipPC
	if errEnd > cmpPC+2 && p.Code[errEnd-1].Op() == bytecode.OP_JMP {
		errEnd--
	}
	if errEnd <= cmpPC+2 {
		return nil, false
	}
	callPC := errEnd - 1
	cw := p.Code[callPC]
	if cw.Op() != bytecode.OP_CALL {
		return nil, false
	}
	callA := uint8(cw.A())
	callB := cw.B()
	if callB != 3 && callB != 1 {
		return nil, false
	}

	haveErrFn := false
	errFromTabUp := false
	errUV := -1
	errKeyIdx := -1
	haveMsg := false
	var errConst bytecode.Constant
	haveLevel0 := false

	for i := cmpPC + 2; i < callPC; i++ {
		w := p.Code[i]
		a := uint8(w.A())
		switch w.Op() {
		case bytecode.OP_GETTABUP:
			if a != callA || haveErrFn {
				return nil, false
			}
			uv := w.B()
			kIdx := w.C()
			if uv < 0 || uv >= len(p.Upvalues) || kIdx < 0 || kIdx >= len(p.Consts) || p.Consts[kIdx].Kind != bytecode.ConstString {
				return nil, false
			}
			haveErrFn = true
			errFromTabUp = true
			errUV = uv
			errKeyIdx = kIdx
		case bytecode.OP_GETUPVAL:
			if a != callA || haveErrFn {
				return nil, false
			}
			uv := w.B()
			if uv < 0 || uv >= len(p.Upvalues) {
				return nil, false
			}
			haveErrFn = true
			errFromTabUp = false
			errUV = uv
		case bytecode.OP_LOADK:
			idx := w.Bx()
			if idx < 0 || idx >= len(p.Consts) {
				return nil, false
			}
			k := p.Consts[idx]
			if callB == 3 && a == callA+1 && !haveMsg {
				switch k.Kind {
				case bytecode.ConstString, bytecode.ConstInt, bytecode.ConstFloat,
					bytecode.ConstNil, bytecode.ConstFalse, bytecode.ConstTrue:
					errConst = k
					haveMsg = true
				default:
					return nil, false
				}
			} else if callB == 3 && a == callA+2 && !haveLevel0 {
				if k.Kind == bytecode.ConstInt && k.Int == 0 {
					haveLevel0 = true
				} else {
					return nil, false
				}
			} else {
				return nil, false
			}
		case bytecode.OP_LOADI:
			v := int64(w.SBx())
			if callB == 3 && a == callA+1 && !haveMsg {
				errConst = bytecode.Constant{Kind: bytecode.ConstInt, Int: v}
				haveMsg = true
			} else if callB == 3 && a == callA+2 && !haveLevel0 {
				if v == 0 {
					haveLevel0 = true
				} else {
					return nil, false
				}
			} else {
				return nil, false
			}
		case bytecode.OP_LOADF:
			if callB == 3 && a == callA+1 && !haveMsg {
				errConst = bytecode.Constant{Kind: bytecode.ConstFloat, Float: float64(w.SBx())}
				haveMsg = true
			} else {
				return nil, false
			}
		case bytecode.OP_LOADNIL:
			if callB == 3 && a == callA+1 && w.B() == 0 && !haveMsg {
				errConst = bytecode.Constant{Kind: bytecode.ConstNil}
				haveMsg = true
			} else {
				return nil, false
			}
		case bytecode.OP_LOADFALSE:
			if callB == 3 && a == callA+1 && !haveMsg {
				errConst = bytecode.Constant{Kind: bytecode.ConstFalse}
				haveMsg = true
			} else {
				return nil, false
			}
		case bytecode.OP_LOADTRUE:
			if callB == 3 && a == callA+1 && !haveMsg {
				errConst = bytecode.Constant{Kind: bytecode.ConstTrue}
				haveMsg = true
			} else {
				return nil, false
			}
		default:
			return nil, false
		}
	}
	if !haveErrFn {
		return nil, false
	}
	if callB == 1 {
		errConst = bytecode.Constant{Kind: bytecode.ConstString, Str: "<no error object>"}
	} else {
		if !haveMsg || !haveLevel0 {
			return nil, false
		}
		if errConst.Kind == bytecode.ConstNil {
			errConst = bytecode.Constant{Kind: bytecode.ConstString, Str: "<no error object>"}
		}
	}

	// Verify normal return suffix [skipPC, retIdx) contains only pure non-throwing scalar ops.
	for i := skipPC; i < retIdx; i++ {
		if !isPurePCallScalarOp(p, p.Code[i]) {
			return nil, false
		}
	}
	return &CondErrLeafPlan{
		CmpPC:        cmpPC,
		SkipPC:       skipPC,
		RetPC:        retIdx,
		ErrFromTabUp: errFromTabUp,
		ErrUpvalIdx:  errUV,
		ErrKeyIdx:    errKeyIdx,
		ErrConst:     errConst,
	}, true
}

// CanInlinePCallTarget reports whether a pcall InlineTarget (pure, empty, or
// conditional-error leaf) can be inlined for caller result count cArg.
func CanInlinePCallTarget(tgt *InlineTarget, cArg int) bool {
	if tgt == nil || !tgt.IsPCall || cArg < 1 || cArg > 3 {
		return false
	}
	if tgt.IsPCallError {
		return cArg <= 2
	}
	if tgt.CondErr != nil {
		return true
	}
	return CanInlinePurePCallLeafForCall(tgt.Proto, cArg)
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
	hasStrByte := false
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead && in.Op == OpLoadStrByte && !in.BCE {
				hasStrByte = true
				break
			}
		}
		if hasStrByte {
			break
		}
	}
	if !hasStrByte {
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

const (
	condErrUnknown  uint8 = 0 // mixed / unresolved: any read of v must reject
	condErrKnownOK  uint8 = 1 // proven ok == true: v holds pureRes in LoopVar/curSlot
	condErrKnownErr uint8 = 2 // proven ok == false: v holds constant errConst
)

type condErrSlotState struct {
	okSlot   uint8
	errConst bytecode.Constant
	state    uint8
}

func (a condErrSlotState) equal(b condErrSlotState) bool {
	if a.okSlot != b.okSlot || a.state != b.state || a.errConst.Kind != b.errConst.Kind {
		return false
	}
	switch a.errConst.Kind {
	case bytecode.ConstInt:
		return a.errConst.Int == b.errConst.Int
	case bytecode.ConstFloat:
		return math.Float64bits(a.errConst.Float) == math.Float64bits(b.errConst.Float)
	case bytecode.ConstString:
		return a.errConst.Str == b.errConst.Str
	default:
		return true
	}
}

func cloneCondErrMap(src map[uint8]condErrSlotState) map[uint8]condErrSlotState {
	if len(src) == 0 {
		return nil
	}
	dst := make(map[uint8]condErrSlotState, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func (b *loopBuilder) restoreCondErrEntry(blkID int) {
	if b.condErrIn == nil {
		b.condErrCur = nil
		return
	}
	b.condErrCur = cloneCondErrMap(b.condErrIn[blkID])
}

func (b *loopBuilder) mergeCondErrIn(succBlk int, out map[uint8]condErrSlotState) {
	if succBlk < 0 {
		return
	}
	if b.condErrIn == nil {
		b.condErrIn = make(map[int]map[uint8]condErrSlotState, 8)
		b.condErrSeen = make(map[int]bool, 8)
	}
	if !b.condErrSeen[succBlk] {
		b.condErrSeen[succBlk] = true
		if len(out) > 0 {
			b.condErrIn[succBlk] = cloneCondErrMap(out)
		}
		return
	}
	prev := b.condErrIn[succBlk]
	if len(prev) == 0 && len(out) == 0 {
		return
	}
	merged := make(map[uint8]condErrSlotState, len(prev)+len(out))
	for slot, pv := range prev {
		if ov, ok := out[slot]; ok && pv.equal(ov) {
			merged[slot] = pv
		} else {
			merged[slot] = condErrSlotState{state: condErrUnknown}
		}
	}
	for slot := range out {
		if _, exists := prev[slot]; !exists {
			merged[slot] = condErrSlotState{state: condErrUnknown}
		}
	}
	b.condErrIn[succBlk] = merged
}

func (b *loopBuilder) clearCondErrOnWrite(slot uint8) {
	if len(b.condErrCur) == 0 {
		return
	}
	delete(b.condErrCur, slot)
	for k, st := range b.condErrCur {
		if st.okSlot == slot {
			// ok register was overwritten; any unresolved v becomes unknown
			if st.state == condErrUnknown {
				b.condErrCur[k] = condErrSlotState{state: condErrUnknown}
			}
		}
	}
}

func intEqualsFloatLua(i int64, f float64) bool {
	if math.IsNaN(f) || math.IsInf(f, 0) || f != math.Trunc(f) {
		return false
	}
	if f < -9223372036854775808.0 || f >= 9223372036854775808.0 {
		return false
	}
	return int64(f) == i
}

func constEqualLua(a, b bytecode.Constant) bool {
	if a.Kind == b.Kind {
		switch a.Kind {
		case bytecode.ConstNil, bytecode.ConstFalse, bytecode.ConstTrue:
			return true
		case bytecode.ConstInt:
			return a.Int == b.Int
		case bytecode.ConstFloat:
			return a.Float == b.Float
		case bytecode.ConstString:
			return a.Str == b.Str
		}
		return false
	}
	if a.Kind == bytecode.ConstInt && b.Kind == bytecode.ConstFloat {
		return intEqualsFloatLua(a.Int, b.Float)
	}
	if a.Kind == bytecode.ConstFloat && b.Kind == bytecode.ConstInt {
		return intEqualsFloatLua(b.Int, a.Float)
	}
	return false
}

func constTruthyLua(c bytecode.Constant) bool {
	return c.Kind != bytecode.ConstNil && c.Kind != bytecode.ConstFalse
}

// inferCondErrReturnType infers the scalar return type of the normal return path
// of a CondErrLeafPlan, ignoring constants/ops inside the error block.
func inferCondErrReturnType(p *bytecode.Proto, plan *CondErrLeafPlan) Type {
	if p == nil || plan == nil || plan.RetPC < 0 || plan.RetPC >= len(p.Code) {
		return TUnknown
	}
	retReg := uint8(p.Code[plan.RetPC].A())
	sawBool := false
	allBool := true
	hasFloat := false
	checkRange := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			w := p.Code[i]
			op := w.Op()
			if isMMBinOp(op) {
				continue
			}
			if op == bytecode.OP_DIV || op == bytecode.OP_DIVK || op == bytecode.OP_LOADF {
				hasFloat = true
			} else if op == bytecode.OP_LOADK {
				if k := p.Consts[w.Bx()]; k.Kind == bytecode.ConstFloat {
					hasFloat = true
				}
			} else if op == bytecode.OP_ADDK || op == bytecode.OP_SUBK || op == bytecode.OP_MULK {
				if k := p.Consts[w.C()]; k.Kind == bytecode.ConstFloat {
					hasFloat = true
				}
			}
			if uint8(w.A()) == retReg {
				if op == bytecode.OP_LOADTRUE || op == bytecode.OP_LOADFALSE {
					sawBool = true
				} else if op == bytecode.OP_LOADK {
					k := p.Consts[w.Bx()]
					if k.Kind == bytecode.ConstFalse || k.Kind == bytecode.ConstTrue {
						sawBool = true
					} else {
						allBool = false
					}
				} else {
					allBool = false
				}
			}
		}
	}
	checkRange(0, plan.CmpPC)
	checkRange(plan.SkipPC, plan.RetPC)
	if sawBool && allBool {
		return TBool
	}
	if hasFloat {
		return TFloat
	}
	return TInt
}

func (b *loopBuilder) lowerCondErrPCallLeaf(blk *Block, a uint8, cArg, pc int, tgt *InlineTarget, calleeV ValID) bool {
	plan := tgt.CondErr
	if plan == nil || tgt.Proto == nil {
		return false
	}
	if tgt.ErrOpenCallerSlot >= 0 {
		if tgt.ErrOpenCallerSlot >= int(b.p.MaxStackSize) || b.written[uint8(tgt.ErrOpenCallerSlot)] {
			return false
		}
	}
	// Preheader guard that callee's error binding resolves to canonical builtin error.
	if plan.ErrFromTabUp {
		b.emitPreRaw(Inst{
			Op:       OpGuardCalleeTabUpError,
			Type:     TInt,
			Args:     [3]ValID{calleeV, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: int16(plan.ErrUpvalIdx),
			AuxIdx:   tgt.ErrEnvNodeSlot,
			AuxU32:   tgt.ErrKeyStrRef,
			ImmU:     tgt.ErrKeyStrTag,
			ImmI:     int64(tgt.ErrOpenCallerSlot),
			DeoptPC:  pc,
		})
	} else {
		b.emitPreRaw(Inst{
			Op:      OpGuardCalleeUpvalError,
			Type:    TInt,
			Args:    [3]ValID{calleeV, NoVal, NoVal},
			NumArgs: 1,
			AuxIdx:  int32(plan.ErrUpvalIdx),
			ImmI:    int64(tgt.ErrOpenCallerSlot),
			DeoptPC: pc,
		})
	}

	// Read caller arguments (unboxing guards ensure non-numeric args deopt safely to baseline pcall).
	lp := tgt.Proto
	slots := make(map[uint8]ValID, lp.MaxStackSize+2)
	for i := 0; i < tgt.NumParams; i++ {
		av, ok := b.readSlot(blk, a+2+uint8(i), TUnknown, pc)
		if !ok {
			return false
		}
		slots[uint8(i)] = av
	}

	execScalar := func(w bytecode.Instruction) bool {
		op := w.Op()
		if isMMBinOp(op) {
			return true
		}
		dst := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			v, ok := slots[uint8(w.B())]
			if !ok {
				return false
			}
			slots[dst] = v
		case bytecode.OP_LOADI:
			slots[dst] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SBx()), DeoptPC: pc})
		case bytecode.OP_LOADF:
			slots[dst] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: pc})
		case bytecode.OP_LOADTRUE:
			slots[dst] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 1, DeoptPC: pc})
		case bytecode.OP_LOADFALSE:
			slots[dst] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: pc})
		case bytecode.OP_LOADK:
			k := lp.Consts[w.Bx()]
			switch k.Kind {
			case bytecode.ConstInt:
				slots[dst] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int, DeoptPC: pc})
			case bytecode.ConstFloat:
				slots[dst] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float), DeoptPC: pc})
			case bytecode.ConstTrue:
				slots[dst] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 1, DeoptPC: pc})
			case bytecode.ConstFalse:
				slots[dst] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: pc})
			default:
				return false
			}
		case bytecode.OP_ADDI:
			v, ok := slots[uint8(w.B())]
			if !ok {
				return false
			}
			sc := int64(w.SC())
			vt := b.valType(v)
			if vt == TInt {
				slots[dst] = b.emitBody(blk, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, ImmI: sc, DeoptPC: pc})
			} else if vt == TFloat {
				kc := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(sc))})
				b.markIntConstFloat(kc)
				slots[dst] = b.emitBody(blk, Inst{Op: OpAddF, Type: TFloat, Args: [3]ValID{v, kc, NoVal}, NumArgs: 2, DeoptPC: pc})
			} else {
				return false
			}
		case bytecode.OP_UNM:
			v, ok := slots[uint8(w.B())]
			if !ok {
				return false
			}
			vt := b.valType(v)
			if vt == TInt {
				slots[dst] = b.emitBody(blk, Inst{Op: OpNegI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			} else if vt == TFloat {
				slots[dst] = b.emitBody(blk, Inst{Op: OpNegF, Type: TFloat, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
			} else {
				return false
			}
		case bytecode.OP_BNOT:
			v, ok := slots[uint8(w.B())]
			if !ok || b.valType(v) != TInt {
				return false
			}
			slots[dst] = b.emitBody(blk, Inst{Op: OpBNotI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
		case bytecode.OP_MODK, bytecode.OP_IDIVK:
			lhs, ok := slots[uint8(w.B())]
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
			slots[dst] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, BCE: true, DeoptPC: pc})
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			lhs, ok := slots[uint8(w.B())]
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
				lf, ok := b.coerceVal(blk, lhs, TFloat, pc)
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
				fop := OpAddF
				switch op {
				case bytecode.OP_SUBK:
					fop = OpSubF
				case bytecode.OP_MULK:
					fop = OpMulF
				case bytecode.OP_DIVK:
					fop = OpDivF
				}
				slots[dst] = b.emitBody(blk, Inst{Op: fop, Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: pc})
			} else {
				ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
				iop := OpAddI
				switch op {
				case bytecode.OP_SUBK:
					iop = OpSubI
				case bytecode.OP_MULK:
					iop = OpMulI
				}
				slots[dst] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, DeoptPC: pc})
			}
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV:
			lhs, ok1 := slots[uint8(w.B())]
			rhs, ok2 := slots[uint8(w.C())]
			if !ok1 || !ok2 {
				return false
			}
			lt, rt := b.valType(lhs), b.valType(rhs)
			if (lt != TInt && lt != TFloat) || (rt != TInt && rt != TFloat) {
				return false
			}
			isF := op == bytecode.OP_DIV || lt == TFloat || rt == TFloat
			if isF {
				lf, ok1 := b.coerceVal(blk, lhs, TFloat, pc)
				rf, ok2 := b.coerceVal(blk, rhs, TFloat, pc)
				if !ok1 || !ok2 {
					return false
				}
				fop := OpAddF
				switch op {
				case bytecode.OP_SUB:
					fop = OpSubF
				case bytecode.OP_MUL:
					fop = OpMulF
				case bytecode.OP_DIV:
					fop = OpDivF
				}
				slots[dst] = b.emitBody(blk, Inst{Op: fop, Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: pc})
			} else {
				iop := OpAddI
				switch op {
				case bytecode.OP_SUB:
					iop = OpSubI
				case bytecode.OP_MUL:
					iop = OpMulI
				}
				slots[dst] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
			}
		case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			lhs, ok1 := slots[uint8(w.B())]
			rhs, ok2 := slots[uint8(w.C())]
			if !ok1 || !ok2 || b.valType(lhs) != TInt || b.valType(rhs) != TInt {
				return false
			}
			iop := OpAndI
			switch op {
			case bytecode.OP_BOR:
				iop = OpOrI
			case bytecode.OP_BXOR:
				iop = OpXorI
			case bytecode.OP_SHL:
				iop = OpShlI
			case bytecode.OP_SHR:
				iop = OpShrI
			}
			slots[dst] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, DeoptPC: pc})
		case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
			lhs, ok := slots[uint8(w.B())]
			if !ok || b.valType(lhs) != TInt {
				return false
			}
			k := lp.Consts[w.C()]
			if k.Kind != bytecode.ConstInt {
				return false
			}
			ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
			iop := OpAndI
			switch op {
			case bytecode.OP_BORK:
				iop = OpOrI
			case bytecode.OP_BXORK:
				iop = OpXorI
			}
			slots[dst] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, DeoptPC: pc})
		case bytecode.OP_SHLI, bytecode.OP_SHRI:
			lhs, ok := slots[uint8(w.B())]
			if !ok || b.valType(lhs) != TInt {
				return false
			}
			ri := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SC())})
			iop := OpShlI
			if op == bytecode.OP_SHRI {
				iop = OpShrI
			}
			slots[dst] = b.emitBody(blk, Inst{Op: iop, Type: TInt, Args: [3]ValID{lhs, ri, NoVal}, NumArgs: 2, DeoptPC: pc})
		default:
			return false
		}
		return true
	}

	// 1. Evaluate pure prefix [0, plan.CmpPC).
	for i := 0; i < plan.CmpPC; i++ {
		if !execScalar(lp.Code[i]) {
			return false
		}
	}

	// 2. Always validate and evaluate error condition at plan.CmpPC even for cArg == 1
	//    so non-scalar/metamethod operands (e.g. table with __lt) reject cleanly to baseline.
	//    Lua executes the error block (skips JMP) iff rawCond != cw.K().
	cw := lp.Code[plan.CmpPC]
	ca := uint8(cw.A())
	var rawCond ValID
	switch cw.Op() {
	case bytecode.OP_TEST:
		v, ok := slots[ca]
		if !ok || b.valType(v) != TBool {
			return false
		}
		rawCond = v
	case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
		lhs, ok1 := slots[ca]
		rhs, ok2 := slots[uint8(cw.B())]
		if !ok1 || !ok2 {
			return false
		}
		lt, rt := b.valType(lhs), b.valType(rhs)
		var cc CmpCond
		switch cw.Op() {
		case bytecode.OP_EQ:
			cc = CmpEQ
		case bytecode.OP_LT:
			cc = CmpLT
		case bytecode.OP_LE:
			cc = CmpLE
		}
		if lt == TInt && rt == TInt {
			rawCond = b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		} else if lt == TFloat && rt == TFloat {
			rawCond = b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		} else {
			return false
		}
	case bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
		lhs, ok := slots[ca]
		if !ok {
			return false
		}
		imm := int64(cw.SB())
		var cc CmpCond
		switch cw.Op() {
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
		lt := b.valType(lhs)
		if lt == TInt {
			rhs := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: imm})
			rawCond = b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		} else if lt == TFloat {
			rhs := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(imm))})
			rawCond = b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: cc, DeoptPC: pc})
		} else {
			return false
		}
	case bytecode.OP_EQK:
		lhs, ok := slots[ca]
		if !ok {
			return false
		}
		k := lp.Consts[cw.B()]
		lt := b.valType(lhs)
		if k.Kind == bytecode.ConstInt && lt == TInt {
			rhs := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
			rawCond = b.emitBody(blk, Inst{Op: OpCmpI, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: CmpEQ, DeoptPC: pc})
		} else if k.Kind == bytecode.ConstFloat && lt == TFloat {
			rhs := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
			rawCond = b.emitBody(blk, Inst{Op: OpCmpF, Type: TBool, Args: [3]ValID{lhs, rhs, NoVal}, NumArgs: 2, AuxCond: CmpEQ, DeoptPC: pc})
		} else {
			return false
		}
	default:
		return false
	}

	// okVal is true iff the normal return path executes (i.e. JMP is taken, rawCond == cw.K()).
	var okVal ValID
	if cw.K() {
		okVal = rawCond
	} else {
		okVal = b.emitBody(blk, Inst{Op: OpNotB, Type: TBool, Args: [3]ValID{rawCond, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
	}

	// 3. Always validate and evaluate pure return suffix [plan.SkipPC, plan.RetPC) before
	//    returning for cArg == 1 or cArg == 2 so throwing scalar mismatches (e.g. float & 1)
	//    fall back safely to baseline pcall instead of silently returning ok=true.
	for i := plan.SkipPC; i < plan.RetPC; i++ {
		if !execScalar(lp.Code[i]) {
			return false
		}
	}
	retReg := uint8(lp.Code[plan.RetPC].A())
	pureRes, ok := slots[retReg]
	if !ok {
		return false
	}
	if cArg == 1 {
		return true
	}
	if cArg == 2 {
		b.writeSlot(blk, a, okVal, pc)
		return true
	}
	resType := b.valType(pureRes)

	// Same-type error constant: emit branchless select so v works uniformly everywhere (even live-out!).
	if resType == TInt && plan.ErrConst.Kind == bytecode.ConstInt {
		errV := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: plan.ErrConst.Int})
		selV := b.emitBody(blk, Inst{Op: OpSelectI, Type: TInt, Args: [3]ValID{okVal, pureRes, errV}, NumArgs: 3, DeoptPC: pc})
		b.writeSlot(blk, a, okVal, pc)
		b.writeSlot(blk, a+1, selV, pc)
		return true
	}
	if resType == TFloat && plan.ErrConst.Kind == bytecode.ConstFloat {
		errV := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(plan.ErrConst.Float)})
		selV := b.emitBody(blk, Inst{Op: OpSelectF, Type: TFloat, Args: [3]ValID{okVal, pureRes, errV}, NumArgs: 3, DeoptPC: pc})
		b.writeSlot(blk, a, okVal, pc)
		b.writeSlot(blk, a+1, selV, pc)
		return true
	}

	// Heterogeneous error constant (e.g. string "bad", "<no error object>", bool):
	// Require loop-local v (!liveOut and !loop-carried live-in) and acyclic loop body
	// (no PreciseDeopt/inner loops) so every use of v is statically proven either
	// KnownOK (reads pureRes) or KnownErr (folds ErrConst).
	if b.liveOut[a+1] || b.needsPreheaderInit(a+1) || b.reg.PreciseDeopt || b.reg.HasInnerWhile || b.reg.HasInnerFor {
		return false
	}
	if vi, okV := b.varIdx[a+1]; okV && !b.reg.Vars[vi].ZeroInit {
		return false
	}
	b.writeSlot(blk, a, okVal, pc)
	b.writeSlot(blk, a+1, pureRes, pc)
	if b.condErrCur == nil {
		b.condErrCur = make(map[uint8]condErrSlotState, 2)
	}
	b.condErrCur[a+1] = condErrSlotState{
		okSlot:   a,
		errConst: plan.ErrConst,
		state:    condErrUnknown,
	}
	return true
}
