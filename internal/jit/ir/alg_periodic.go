package ir

import (
	"fmt"
	"time"
)

const (
	r7MaxConstPeriod = 4096
	r7MaxBase        = 1 << 30
)

// PeriodicSrcKind identifies the indexed source of a generalized periodic sequence reduction.
type PeriodicSrcKind uint8

const (
	PeriodicSrcStrByte  PeriodicSrcKind = iota // string.byte(s, idxExpr)
	PeriodicSrcArrInt                          // dense TArrInt a[idxExpr]
	PeriodicSrcArrFloat                        // dense TArrFloat a[idxExpr]
)

// PeriodicOpKind identifies the associative/idempotent reduction operator.
type PeriodicOpKind uint8

const (
	PeriodicOpIntSum   PeriodicOpKind = iota // s = s + v (exact wrapping int64)
	PeriodicOpIntXor                         // s = s ~ v (exact uint64)
	PeriodicOpIntMin                         // s = min(s, v) (signed int64)
	PeriodicOpIntMax                         // s = max(s, v) (signed int64)
	PeriodicOpFloatSum                       // s = s + float64(v) (exact integer proof <= 2^53)
	PeriodicOpFloatMin                       // s = min(s, v) (exact non-NaN, non-(-0.0) total order)
	PeriodicOpFloatMax                       // s = max(s, v) (exact non-NaN, non-(-0.0) total order)
)

// PeriodicCombKind identifies the binary pointwise combine operator for 2-sequence R7 plans.
type PeriodicCombKind uint8

const (
	PeriodicCombAdd PeriodicCombKind = iota // v1 + v2 (exact wrapping int64)
	PeriodicCombSub                         // v1 - v2 (exact wrapping int64)
	PeriodicCombMul                         // v1 * v2 (exact wrapping int64)
	PeriodicCombXor                         // v1 ~ v2 (exact uint64)
	PeriodicCombAnd                         // v1 & v2 (exact uint64)
	PeriodicCombOr                          // v1 | v2 (exact uint64)
)

// PeriodicSeqPlan describes a counted integer loop whose sole body effect is
// reducing a periodic sequence of bytes (string.byte) or dense int64 array
// elements with constant non-zero stride and constant or loop-invariant runtime
// period P (1 <= P <= 4096):
//
//	for i = lo, hi, step do
//	    acc = op(acc, src[base + floorMod(i + off, P)])
//	end
//
// When HasSeq2 is true, the body reduces a pointwise binary combine
// f(seq1(i), seq2(i)) over combined period P = lcm(P1, P2) <= 4096.
// Both AMD64 and ARM64 backends consume this shared plan identically.
type PeriodicSeqPlan struct {
	SrcKind    PeriodicSrcKind
	OpKind     PeriodicOpKind
	SrcVal     ValID // preheader OpUnboxStr (TStr) or OpGuardTableArr (TArrInt)
	IdxVar     int   // LoopForInt index LoopVar
	AccVar     int   // TInt or TFloat accumulator LoopVar
	Step       int64 // non-zero constant step (+1, -1, +d, -d)
	Base       int64 // >= 1 (1-based start offset in source)
	OffDelta   int64 // signed delta added to idx before % P / & (P-1)
	HasConstP  bool
	Period     int64 // 1 <= Period <= 4096 when HasConstP
	PeriodVal  ValID // loop-invariant preheader TInt ValID when !HasConstP
	IsPow2     bool  // true when HasConstP && Period&(Period-1)==0
	IsMask     bool  // true when index expression used & (P-1)
	HasLut     bool  // true when body computes lut[src[base + floorMod(idx + off, P)]]
	LutIsFlt   bool  // true when lut is TArrFloat (false = TArrInt)
	LutVal     ValID // preheader OpGuardTableArr (TArrInt or TArrFloat) for lut
	HasSeq2    bool
	CombKind   PeriodicCombKind
	Src2Kind   PeriodicSrcKind
	Src2Val    ValID
	Base2      int64
	Off2Delta  int64
	HasConstP2 bool
	Period2    int64
	Period2Val ValID
	IsPow2_2   bool
	IsMask2    bool
	Trace      bool
}

func tryAnalyzeR7PeriodicSeq(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	ps := matchPeriodicSeq(reg)
	if ps == nil {
		return false
	}
	if flags&AlgR7PeriodicSeq == 0 {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR7PeriodicSeqRed, Reason: AlgRejectDisabled})
		}
		return false
	}
	pDesc := fmt.Sprintf("%d", ps.Period)
	if !ps.HasConstP {
		pDesc = fmt.Sprintf("v%d", ps.PeriodVal)
	}
	summary := fmt.Sprintf("R7(PeriodicSeq): src=%d op=%d P=%s base=%d off=%d step=%d", ps.SrcKind, ps.OpKind, pDesc, ps.Base, ps.OffDelta, ps.Step)
	if ps.HasSeq2 {
		p2Desc := fmt.Sprintf("%d", ps.Period2)
		if !ps.HasConstP2 {
			p2Desc = fmt.Sprintf("v%d", ps.Period2Val)
		}
		summary = fmt.Sprintf("R7(PeriodicSeq2): src=%d,%d comb=%d op=%d P=%s,%s base=%d,%d off=%d,%d step=%d",
			ps.SrcKind, ps.Src2Kind, ps.CombKind, ps.OpKind, pDesc, p2Desc, ps.Base, ps.Base2, ps.OffDelta, ps.Off2Delta, ps.Step)
	}
	if sink != nil {
		sink.R7.Identified++
	}
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      AlgR7PeriodicSeqRed,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R7.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	ps.Trace = flags&AlgTrace != 0
	reg.PeriodicSeq = ps
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      AlgR7PeriodicSeqRed,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R7.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

func matchPeriodicSeq(reg *LoopRegion) *PeriodicSeqPlan {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.Alg != nil ||
		reg.PeriodicStrByte != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return nil
	}
	if !reg.HasConstStep || reg.ConstStep == 0 {
		return nil
	}
	if len(reg.Vars) < 2 {
		return nil
	}
	idxVar, accVar := -1, -1
	if len(reg.Vars) == 2 {
		for i, lv := range reg.Vars {
			if lv.IsForIdx {
				idxVar = i
			} else {
				accVar = i
			}
		}
	} else if len(reg.Blocks) == 3 {
		// In 3-block diamond min/max, Lua may materialize a non-LiveOut scratch temp
		// (e.g. `local v = a[...]` and intermediate subexpr slots) as extra LoopVars.
		for i, lv := range reg.Vars {
			if lv.IsForIdx {
				idxVar = i
			} else if lv.LiveOut && accVar < 0 {
				accVar = i
			} else if lv.LiveOut || lv.IsClosedUV {
				return nil
			}
		}
	} else {
		return nil
	}
	if idxVar < 0 || accVar < 0 {
		return nil
	}
	accType := reg.Vars[accVar].Type
	if accType != TInt && accType != TFloat {
		return nil
	}

	preDefs := make(map[ValID]*Inst, len(reg.Preheader))
	preStr := make(map[ValID]bool, 4)
	preArrInt := make(map[ValID]bool, 4)
	preArrFloat := make(map[ValID]bool, 4)
	consts := make(map[ValID]int64, 16)
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		if pi.ID != NoVal {
			preDefs[pi.ID] = pi
		}
		switch pi.Op {
		case OpUnboxStr:
			preStr[pi.ID] = true
		case OpGuardTableArr:
			if pi.Type == TArrInt {
				preArrInt[pi.ID] = true
			} else if pi.Type == TArrFloat {
				preArrFloat[pi.ID] = true
			}
		case OpConstInt:
			consts[pi.ID] = pi.ImmI
		}
	}

	if len(reg.Blocks) == 1 && reg.Blocks[0].Term.Kind == TermBackedge {
		return matchPeriodicSeqSingleBlock(reg, idxVar, accVar, accType, preDefs, preStr, preArrInt, preArrFloat, consts)
	}
	if len(reg.Blocks) == 3 && (accType == TInt || accType == TFloat) {
		return matchPeriodicSeqDiamondMinMax(reg, idxVar, accVar, accType, preDefs, preStr, preArrInt, preArrFloat, consts)
	}
	return nil
}

func matchPeriodicSeqSingleBlock(
	reg *LoopRegion,
	idxVar, accVar int,
	accType Type,
	preDefs map[ValID]*Inst,
	preStr, preArrInt, preArrFloat map[ValID]bool,
	consts map[ValID]int64,
) *PeriodicSeqPlan {
	blk := reg.Blocks[0]
	defs := make(map[ValID]*Inst, len(blk.Insts))
	var loads []*Inst
	var unguardedMods []*Inst
	var setAcc *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.ID != NoVal {
			defs[in.ID] = in
		}
		switch in.Op {
		case OpConstInt:
			consts[in.ID] = in.ImmI
		case OpModI:
			if !in.BCE {
				unguardedMods = append(unguardedMods, in)
			}
		case OpGetVar, OpAddIImm, OpAddI, OpSubI, OpMulI, OpAndI, OpOrI, OpXorI, OpIntToFloat, OpAddF, OpCmpI, OpCmpF, OpNotB, OpSelectI, OpSelectF:
		case OpLoadStrByte:
			if !preStr[in.Args[0]] || len(loads) >= 2 {
				return nil
			}
			loads = append(loads, in)
		case OpLoadArrInt:
			if !preArrInt[in.Args[0]] || len(loads) >= 2 {
				return nil
			}
			loads = append(loads, in)
		case OpLoadArrFloat:
			if !preArrFloat[in.Args[0]] || len(loads) >= 2 {
				return nil
			}
			loads = append(loads, in)
		case OpSetVar:
			if setAcc != nil || int(in.AuxIdx) != accVar {
				return nil
			}
			setAcc = in
		default:
			return nil
		}
	}
	if len(loads) == 0 || setAcc == nil {
		return nil
	}
	srcLoad, lutLoad, ok := splitPeriodicLoads(loads)
	if !ok {
		return matchPeriodicSeq2SingleBlock(reg, loads, setAcc, unguardedMods, idxVar, accVar, accType, preDefs, defs, consts)
	}
	valLoad := srcLoad
	if lutLoad != nil {
		valLoad = lutLoad
	}
	isFltLoad := valLoad.Op == OpLoadArrFloat
	opKind, ok := matchPeriodicOp(setAcc.Args[0], valLoad.ID, isFltLoad, accVar, accType, defs)
	if !ok {
		return nil
	}
	srcKind := PeriodicSrcStrByte
	if srcLoad.Op == OpLoadArrInt {
		srcKind = PeriodicSrcArrInt
	} else if srcLoad.Op == OpLoadArrFloat {
		srcKind = PeriodicSrcArrFloat
	}
	ps, usedMod := buildPeriodicSeqPlan(reg, srcKind, opKind, srcLoad.Args[0], srcLoad.Args[1], idxVar, accVar, preDefs, defs, consts)
	if ps == nil || !allUnguardedModsMatched(unguardedMods, usedMod) {
		return nil
	}
	if lutLoad != nil {
		ps.HasLut = true
		ps.LutIsFlt = lutLoad.Op == OpLoadArrFloat
		ps.LutVal = lutLoad.Args[0]
	}
	return ps
}

func splitPeriodicLoads(loads []*Inst) (srcLoad, lutLoad *Inst, ok bool) {
	if len(loads) == 1 {
		return loads[0], nil, true
	}
	if len(loads) != 2 {
		return nil, nil, false
	}
	l0, l1 := loads[0], loads[1]
	if l1.Op != OpLoadStrByte && l1.Args[1] == l0.ID && (l0.Op == OpLoadStrByte || l0.Op == OpLoadArrInt) {
		return l0, l1, true
	}
	if l0.Op != OpLoadStrByte && l0.Args[1] == l1.ID && (l1.Op == OpLoadStrByte || l1.Op == OpLoadArrInt) {
		return l1, l0, true
	}
	return nil, nil, false
}

func matchPeriodicSeqDiamondMinMax(
	reg *LoopRegion,
	idxVar, accVar int,
	accType Type,
	preDefs map[ValID]*Inst,
	preStr, preArrInt, preArrFloat map[ValID]bool,
	consts map[ValID]int64,
) *PeriodicSeqPlan {
	b0, b1, b2 := reg.Blocks[0], reg.Blocks[1], reg.Blocks[2]
	if b0.Term.Kind != TermCondBr {
		return nil
	}
	blkIsEmpty := func(b *Block) bool {
		for i := range b.Insts {
			if !b.Insts[i].Dead {
				return false
			}
		}
		return true
	}
	var thenBlk, skipBlk *Block
	var thenOnTrue bool
	switch {
	case b0.Term.Succ[0] == b1.ID && b0.Term.Succ[1] == b2.ID && b2.Term.Kind == TermBackedge && blkIsEmpty(b2) &&
		(b1.Term.Kind == TermBackedge || (b1.Term.Kind == TermJump && b1.Term.Succ[0] == b2.ID)):
		thenBlk, skipBlk, thenOnTrue = b1, b2, true
	case b0.Term.Succ[0] == b2.ID && b0.Term.Succ[1] == b1.ID && b2.Term.Kind == TermBackedge && blkIsEmpty(b2) &&
		(b1.Term.Kind == TermBackedge || (b1.Term.Kind == TermJump && b1.Term.Succ[0] == b2.ID)):
		thenBlk, skipBlk, thenOnTrue = b1, b2, false
	case b0.Term.Succ[0] == b2.ID && b0.Term.Succ[1] == b1.ID && b1.Term.Kind == TermBackedge && blkIsEmpty(b1) &&
		(b2.Term.Kind == TermBackedge || (b2.Term.Kind == TermJump && b2.Term.Succ[0] == b1.ID)):
		thenBlk, skipBlk, thenOnTrue = b2, b1, true
	case b0.Term.Succ[0] == b1.ID && b0.Term.Succ[1] == b2.ID && b1.Term.Kind == TermBackedge && blkIsEmpty(b1) &&
		(b2.Term.Kind == TermBackedge || (b2.Term.Kind == TermJump && b2.Term.Succ[0] == b1.ID)):
		thenBlk, skipBlk, thenOnTrue = b2, b1, false
	default:
		return nil
	}
	_ = skipBlk

	// thenBlk must only update accVar (optionally reading a scratch temp assigned in b0).
	var setAcc *Inst
	var thenGet *Inst
	for i := range thenBlk.Insts {
		in := &thenBlk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpGetVar:
			if thenGet != nil || int(in.AuxIdx) == accVar || int(in.AuxIdx) == idxVar {
				return nil
			}
			thenGet = in
		case OpSetVar:
			if setAcc != nil || int(in.AuxIdx) != accVar {
				return nil
			}
			setAcc = in
		default:
			return nil
		}
	}
	if setAcc == nil {
		return nil
	}

	defs := make(map[ValID]*Inst, len(b0.Insts))
	lastVarVal := make(map[int]ValID, 4)
	var loads []*Inst
	var unguardedMods []*Inst
	for i := range b0.Insts {
		in := &b0.Insts[i]
		if in.Dead {
			continue
		}
		if in.ID != NoVal {
			defs[in.ID] = in
		}
		switch in.Op {
		case OpConstInt:
			consts[in.ID] = in.ImmI
		case OpModI:
			if !in.BCE {
				unguardedMods = append(unguardedMods, in)
			}
		case OpGetVar, OpAddIImm, OpAddI, OpSubI, OpMulI, OpAndI, OpOrI, OpXorI, OpCmpI, OpCmpF, OpNotB:
		case OpSetVar:
			vi := int(in.AuxIdx)
			if vi == idxVar || vi == accVar {
				return nil
			}
			lastVarVal[vi] = in.Args[0]
		case OpLoadStrByte:
			if !preStr[in.Args[0]] || len(loads) >= 2 {
				return nil
			}
			loads = append(loads, in)
		case OpLoadArrInt:
			if !preArrInt[in.Args[0]] || len(loads) >= 2 {
				return nil
			}
			loads = append(loads, in)
		case OpLoadArrFloat:
			if !preArrFloat[in.Args[0]] || len(loads) >= 2 {
				return nil
			}
			loads = append(loads, in)
		default:
			return nil
		}
	}
	if len(loads) == 0 {
		return nil
	}
	srcLoad, lutLoad, ok := splitPeriodicLoads(loads)
	if !ok {
		return matchPeriodicSeq2DiamondMinMax(reg, loads, b0, setAcc, thenGet, thenOnTrue, lastVarVal, unguardedMods, idxVar, accVar, accType, preDefs, defs, consts)
	}
	valLoad := srcLoad
	if lutLoad != nil {
		valLoad = lutLoad
	}
	// Verify thenBlk writes valLoad.ID directly or via a scratch var holding valLoad.ID.
	if thenGet != nil {
		if setAcc.Args[0] != thenGet.ID || lastVarVal[int(thenGet.AuxIdx)] != valLoad.ID {
			return nil
		}
	} else if setAcc.Args[0] != valLoad.ID {
		return nil
	}
	cmp := defs[b0.Term.CondVal]
	negated := !thenOnTrue
	if cmp != nil && cmp.Op == OpNotB && cmp.NumArgs == 1 {
		negated = !negated
		cmp = defs[cmp.Args[0]]
	}
	var opKind PeriodicOpKind
	if accType == TFloat {
		if valLoad.Op != OpLoadArrFloat {
			return nil
		}
		opKind, ok = matchMinMaxCmpF(cmp, valLoad.ID, accVar, negated, defs)
	} else {
		if valLoad.Op == OpLoadArrFloat {
			return nil
		}
		opKind, ok = matchMinMaxCmp(cmp, valLoad.ID, accVar, negated, defs)
	}
	if !ok {
		return nil
	}
	srcKind := PeriodicSrcStrByte
	if srcLoad.Op == OpLoadArrInt {
		srcKind = PeriodicSrcArrInt
	} else if srcLoad.Op == OpLoadArrFloat {
		srcKind = PeriodicSrcArrFloat
	}
	ps, usedMod := buildPeriodicSeqPlan(reg, srcKind, opKind, srcLoad.Args[0], srcLoad.Args[1], idxVar, accVar, preDefs, defs, consts)
	if ps == nil || !allUnguardedModsMatched(unguardedMods, usedMod) {
		return nil
	}
	if lutLoad != nil {
		ps.HasLut = true
		ps.LutIsFlt = lutLoad.Op == OpLoadArrFloat
		ps.LutVal = lutLoad.Args[0]
	}
	return ps
}

func isAccGetVar(id ValID, accVar int, defs map[ValID]*Inst) bool {
	in := defs[id]
	return in != nil && !in.Dead && in.Op == OpGetVar && int(in.AuxIdx) == accVar
}

func matchPeriodicOp(valID, loadID ValID, isFltLoad bool, accVar int, accType Type, defs map[ValID]*Inst) (PeriodicOpKind, bool) {
	in := defs[valID]
	if in == nil || in.Dead {
		return 0, false
	}
	switch in.Op {
	case OpAddI:
		if isFltLoad || accType != TInt || in.NumArgs != 2 {
			return 0, false
		}
		if (isAccGetVar(in.Args[0], accVar, defs) && in.Args[1] == loadID) ||
			(isAccGetVar(in.Args[1], accVar, defs) && in.Args[0] == loadID) {
			return PeriodicOpIntSum, true
		}
	case OpXorI:
		if isFltLoad || accType != TInt || in.NumArgs != 2 {
			return 0, false
		}
		if (isAccGetVar(in.Args[0], accVar, defs) && in.Args[1] == loadID) ||
			(isAccGetVar(in.Args[1], accVar, defs) && in.Args[0] == loadID) {
			return PeriodicOpIntXor, true
		}
	case OpAddF:
		if accType != TFloat || in.NumArgs != 2 {
			return 0, false
		}
		isFloatLoad := func(id ValID) bool {
			if isFltLoad {
				return id == loadID
			}
			d := defs[id]
			return d != nil && !d.Dead && d.Op == OpIntToFloat && d.NumArgs == 1 && d.Args[0] == loadID
		}
		if (isAccGetVar(in.Args[0], accVar, defs) && isFloatLoad(in.Args[1])) ||
			(isAccGetVar(in.Args[1], accVar, defs) && isFloatLoad(in.Args[0])) {
			return PeriodicOpFloatSum, true
		}
	case OpSelectI:
		if isFltLoad || accType != TInt || in.NumArgs != 3 {
			return 0, false
		}
		cmp := defs[in.Args[0]]
		if in.Args[1] == loadID && isAccGetVar(in.Args[2], accVar, defs) {
			return matchMinMaxCmp(cmp, loadID, accVar, false, defs)
		}
		if in.Args[2] == loadID && isAccGetVar(in.Args[1], accVar, defs) {
			return matchMinMaxCmp(cmp, loadID, accVar, true, defs)
		}
	case OpSelectF:
		if !isFltLoad || accType != TFloat || in.NumArgs != 3 {
			return 0, false
		}
		cmp := defs[in.Args[0]]
		neg := false
		if cmp != nil && cmp.Op == OpNotB && cmp.NumArgs == 1 {
			neg = true
			cmp = defs[cmp.Args[0]]
		}
		if in.Args[1] == loadID && isAccGetVar(in.Args[2], accVar, defs) {
			return matchMinMaxCmpF(cmp, loadID, accVar, neg, defs)
		}
		if in.Args[2] == loadID && isAccGetVar(in.Args[1], accVar, defs) {
			return matchMinMaxCmpF(cmp, loadID, accVar, !neg, defs)
		}
	}
	return 0, false
}

func matchMinMaxCmpF(cmp *Inst, loadID ValID, accVar int, negated bool, defs map[ValID]*Inst) (PeriodicOpKind, bool) {
	if cmp == nil || cmp.Dead || cmp.Op != OpCmpF || cmp.NumArgs != 2 {
		return 0, false
	}
	cc := cmp.AuxCond
	switch {
	case cmp.Args[0] == loadID && isAccGetVar(cmp.Args[1], accVar, defs):
	case cmp.Args[1] == loadID && isAccGetVar(cmp.Args[0], accVar, defs):
		switch cc {
		case CmpLT:
			cc = CmpGT
		case CmpLE:
			cc = CmpGE
		case CmpGT:
			cc = CmpLT
		case CmpGE:
			cc = CmpLE
		default:
			return 0, false
		}
	default:
		return 0, false
	}
	if negated {
		switch cc {
		case CmpLT:
			cc = CmpGE
		case CmpLE:
			cc = CmpGT
		case CmpGT:
			cc = CmpLE
		case CmpGE:
			cc = CmpLT
		default:
			return 0, false
		}
	}
	switch cc {
	case CmpLT, CmpLE:
		return PeriodicOpFloatMin, true
	case CmpGT, CmpGE:
		return PeriodicOpFloatMax, true
	default:
		return 0, false
	}
}

// matchMinMaxCmp reports whether cmp selects loadID over accVar for min or max.
// negated means the "keep loadID" branch is taken when cmp is FALSE.
func matchMinMaxCmp(cmp *Inst, loadID ValID, accVar int, negated bool, defs map[ValID]*Inst) (PeriodicOpKind, bool) {
	if cmp == nil || cmp.Dead || cmp.Op != OpCmpI || cmp.NumArgs != 2 {
		return 0, false
	}
	// Normalize to (loadID <cmp> acc).
	cc := cmp.AuxCond
	switch {
	case cmp.Args[0] == loadID && isAccGetVar(cmp.Args[1], accVar, defs):
	case cmp.Args[1] == loadID && isAccGetVar(cmp.Args[0], accVar, defs):
		switch cc {
		case CmpLT:
			cc = CmpGT
		case CmpLE:
			cc = CmpGE
		case CmpGT:
			cc = CmpLT
		case CmpGE:
			cc = CmpLE
		default:
			return 0, false
		}
	default:
		return 0, false
	}
	if negated {
		switch cc {
		case CmpLT:
			cc = CmpGE
		case CmpLE:
			cc = CmpGT
		case CmpGT:
			cc = CmpLE
		case CmpGE:
			cc = CmpLT
		default:
			return 0, false
		}
	}
	switch cc {
	case CmpLT, CmpLE:
		return PeriodicOpIntMin, true
	case CmpGT, CmpGE:
		return PeriodicOpIntMax, true
	default:
		return 0, false
	}
}

// allUnguardedModsMatched verifies that every non-BCE (potentially div-by-zero)
// OpModI in the loop body is one of the periodic index mod instructions whose
// divisor is guaranteed >= 1 (either compile-time constant >= 1 or runtime-guarded
// by emitPeriodicSeq/emitPeriodicSeq2 before skipping the scalar loop).
func allUnguardedModsMatched(unguarded []*Inst, matched ...*Inst) bool {
	for _, m := range unguarded {
		found := false
		for _, ok := range matched {
			if ok != nil && m == ok {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func buildPeriodicSeqPlan(
	reg *LoopRegion,
	srcKind PeriodicSrcKind,
	opKind PeriodicOpKind,
	srcVal, idxExpr ValID,
	idxVar, accVar int,
	preDefs, defs map[ValID]*Inst,
	consts map[ValID]int64,
) (*PeriodicSeqPlan, *Inst) {
	// Recognize base + ((idx + off) % P) or ((idx + off) % P) + base, or & (P-1).
	add := defs[idxExpr]
	if add == nil || add.Dead {
		return nil, nil
	}
	var base int64
	var modID ValID
	switch add.Op {
	case OpAddIImm:
		base = add.ImmI
		modID = add.Args[0]
	case OpAddI:
		if add.NumArgs != 2 {
			return nil, nil
		}
		if c, ok := consts[add.Args[1]]; ok {
			base, modID = c, add.Args[0]
		} else if c, ok := consts[add.Args[0]]; ok {
			base, modID = c, add.Args[1]
		} else {
			return nil, nil
		}
	default:
		return nil, nil
	}
	if base < 1 || base > r7MaxBase {
		return nil, nil
	}

	mod := defs[modID]
	if mod == nil || mod.Dead || mod.NumArgs != 2 {
		return nil, nil
	}
	var xID ValID
	var usedMod *Inst
	hasConstP := false
	var period int64
	periodVal := NoVal
	isMask := false
	isPow2 := false
	switch mod.Op {
	case OpModI:
		xID = mod.Args[0]
		pID := mod.Args[1]
		if c, ok := consts[pID]; ok {
			if c < 1 || c > r7MaxConstPeriod {
				return nil, nil
			}
			hasConstP = true
			period = c
			isPow2 = (c & (c - 1)) == 0
		} else if pd := preDefs[pID]; pd != nil && !pd.Dead && pd.Type == TInt {
			hasConstP = false
			periodVal = pID
		} else {
			return nil, nil
		}
		usedMod = mod
	case OpAndI:
		var m int64
		var ok bool
		if m, ok = consts[mod.Args[1]]; ok {
			xID = mod.Args[0]
		} else if m, ok = consts[mod.Args[0]]; ok {
			xID = mod.Args[1]
		} else {
			return nil, nil
		}
		if m < 0 || m >= r7MaxConstPeriod || (m&(m+1)) != 0 {
			return nil, nil
		}
		hasConstP = true
		period = m + 1
		isMask = true
		isPow2 = true
	default:
		return nil, nil
	}

	offDelta, ok := r7ExtractIdxOff(xID, idxVar, defs, consts)
	if !ok {
		return nil, nil
	}
	return &PeriodicSeqPlan{
		SrcKind:   srcKind,
		OpKind:    opKind,
		SrcVal:    srcVal,
		IdxVar:    idxVar,
		AccVar:    accVar,
		Step:      reg.ConstStep,
		Base:      base,
		OffDelta:  offDelta,
		HasConstP: hasConstP,
		Period:    period,
		PeriodVal: periodVal,
		IsPow2:    isPow2,
		IsMask:    isMask,
	}, usedMod
}

func periodicLCMUnderLimit(p1, p2 int64) (int64, bool) {
	if p1 < 1 || p2 < 1 {
		return 0, false
	}
	a, b := p1, p2
	for b != 0 {
		a, b = b, a%b
	}
	q := p1 / a
	if q > r7MaxConstPeriod/p2 {
		return 0, false
	}
	return q * p2, true
}

func periodicIntSrcKind(op Op) (PeriodicSrcKind, bool) {
	switch op {
	case OpLoadStrByte:
		return PeriodicSrcStrByte, true
	case OpLoadArrInt:
		return PeriodicSrcArrInt, true
	default:
		return 0, false
	}
}

func periodicCombKind(op Op) (PeriodicCombKind, bool) {
	switch op {
	case OpAddI:
		return PeriodicCombAdd, true
	case OpSubI:
		return PeriodicCombSub, true
	case OpMulI:
		return PeriodicCombMul, true
	case OpXorI:
		return PeriodicCombXor, true
	case OpAndI:
		return PeriodicCombAnd, true
	case OpOrI:
		return PeriodicCombOr, true
	default:
		return 0, false
	}
}

func matchPeriodicComb(candID ValID, loads []*Inst, defs map[ValID]*Inst) (comb *Inst, combKind PeriodicCombKind, src1, src2 *Inst, ok bool) {
	if len(loads) != 2 {
		return nil, 0, nil, nil, false
	}
	l0, l1 := loads[0], loads[1]
	if _, ok0 := periodicIntSrcKind(l0.Op); !ok0 {
		return nil, 0, nil, nil, false
	}
	if _, ok1 := periodicIntSrcKind(l1.Op); !ok1 {
		return nil, 0, nil, nil, false
	}
	in := defs[candID]
	if in == nil || in.Dead || in.NumArgs != 2 {
		return nil, 0, nil, nil, false
	}
	ck, isComb := periodicCombKind(in.Op)
	if !isComb {
		return nil, 0, nil, nil, false
	}
	if in.Args[0] == l0.ID && in.Args[1] == l1.ID {
		return in, ck, l0, l1, true
	}
	if in.Args[0] == l1.ID && in.Args[1] == l0.ID {
		return in, ck, l1, l0, true
	}
	return nil, 0, nil, nil, false
}

func extractPeriodicCombCand(valID ValID, accVar int, accType Type, defs map[ValID]*Inst) (ValID, bool) {
	in := defs[valID]
	if in == nil || in.Dead {
		return NoVal, false
	}
	switch in.Op {
	case OpAddI, OpXorI:
		if accType != TInt || in.NumArgs != 2 {
			return NoVal, false
		}
		if isAccGetVar(in.Args[0], accVar, defs) {
			return in.Args[1], true
		}
		if isAccGetVar(in.Args[1], accVar, defs) {
			return in.Args[0], true
		}
	case OpAddF:
		if accType != TFloat || in.NumArgs != 2 {
			return NoVal, false
		}
		unwrap := func(id ValID) (ValID, bool) {
			d := defs[id]
			if d != nil && !d.Dead && d.Op == OpIntToFloat && d.NumArgs == 1 {
				return d.Args[0], true
			}
			return NoVal, false
		}
		if isAccGetVar(in.Args[0], accVar, defs) {
			return unwrap(in.Args[1])
		}
		if isAccGetVar(in.Args[1], accVar, defs) {
			return unwrap(in.Args[0])
		}
	case OpSelectI:
		if accType != TInt || in.NumArgs != 3 {
			return NoVal, false
		}
		if isAccGetVar(in.Args[2], accVar, defs) {
			return in.Args[1], true
		}
		if isAccGetVar(in.Args[1], accVar, defs) {
			return in.Args[2], true
		}
	}
	return NoVal, false
}

func buildPeriodicSeq2Plan(
	reg *LoopRegion,
	opKind PeriodicOpKind,
	combKind PeriodicCombKind,
	src1, src2 *Inst,
	unguardedMods []*Inst,
	idxVar, accVar int,
	preDefs, defs map[ValID]*Inst,
	consts map[ValID]int64,
) *PeriodicSeqPlan {
	k1, ok1 := periodicIntSrcKind(src1.Op)
	k2, ok2 := periodicIntSrcKind(src2.Op)
	if !ok1 || !ok2 {
		return nil
	}
	ps1, mod1 := buildPeriodicSeqPlan(reg, k1, opKind, src1.Args[0], src1.Args[1], idxVar, accVar, preDefs, defs, consts)
	ps2, mod2 := buildPeriodicSeqPlan(reg, k2, opKind, src2.Args[0], src2.Args[1], idxVar, accVar, preDefs, defs, consts)
	if ps1 == nil || ps2 == nil || !allUnguardedModsMatched(unguardedMods, mod1, mod2) {
		return nil
	}
	if ps1.HasConstP && ps2.HasConstP {
		if _, ok := periodicLCMUnderLimit(ps1.Period, ps2.Period); !ok {
			return nil
		}
	}
	ps1.HasSeq2 = true
	ps1.CombKind = combKind
	ps1.Src2Kind = ps2.SrcKind
	ps1.Src2Val = ps2.SrcVal
	ps1.Base2 = ps2.Base
	ps1.Off2Delta = ps2.OffDelta
	ps1.HasConstP2 = ps2.HasConstP
	ps1.Period2 = ps2.Period
	ps1.Period2Val = ps2.PeriodVal
	ps1.IsPow2_2 = ps2.IsPow2
	ps1.IsMask2 = ps2.IsMask
	return ps1
}

func matchPeriodicSeq2SingleBlock(
	reg *LoopRegion,
	loads []*Inst,
	setAcc *Inst,
	unguardedMods []*Inst,
	idxVar, accVar int,
	accType Type,
	preDefs, defs map[ValID]*Inst,
	consts map[ValID]int64,
) *PeriodicSeqPlan {
	candID, ok := extractPeriodicCombCand(setAcc.Args[0], accVar, accType, defs)
	if !ok {
		return nil
	}
	comb, combKind, src1, src2, ok := matchPeriodicComb(candID, loads, defs)
	if !ok {
		return nil
	}
	opKind, ok := matchPeriodicOp(setAcc.Args[0], comb.ID, false, accVar, accType, defs)
	if !ok {
		return nil
	}
	return buildPeriodicSeq2Plan(reg, opKind, combKind, src1, src2, unguardedMods, idxVar, accVar, preDefs, defs, consts)
}

func matchPeriodicSeq2DiamondMinMax(
	reg *LoopRegion,
	loads []*Inst,
	b0 *Block,
	setAcc, thenGet *Inst,
	thenOnTrue bool,
	lastVarVal map[int]ValID,
	unguardedMods []*Inst,
	idxVar, accVar int,
	accType Type,
	preDefs, defs map[ValID]*Inst,
	consts map[ValID]int64,
) *PeriodicSeqPlan {
	if accType != TInt {
		return nil
	}
	var candID ValID
	if thenGet != nil {
		if setAcc.Args[0] != thenGet.ID {
			return nil
		}
		candID = lastVarVal[int(thenGet.AuxIdx)]
	} else {
		candID = setAcc.Args[0]
	}
	comb, combKind, src1, src2, ok := matchPeriodicComb(candID, loads, defs)
	if !ok {
		return nil
	}
	cmp := defs[b0.Term.CondVal]
	negated := !thenOnTrue
	if cmp != nil && cmp.Op == OpNotB && cmp.NumArgs == 1 {
		negated = !negated
		cmp = defs[cmp.Args[0]]
	}
	opKind, ok := matchMinMaxCmp(cmp, comb.ID, accVar, negated, defs)
	if !ok {
		return nil
	}
	return buildPeriodicSeq2Plan(reg, opKind, combKind, src1, src2, unguardedMods, idxVar, accVar, preDefs, defs, consts)
}

func r7ExtractIdxOff(xID ValID, idxVar int, defs map[ValID]*Inst, consts map[ValID]int64) (int64, bool) {
	isIdx := func(id ValID) bool {
		g := defs[id]
		return g != nil && !g.Dead && g.Op == OpGetVar && int(g.AuxIdx) == idxVar
	}
	if isIdx(xID) {
		return 0, true
	}
	x := defs[xID]
	if x == nil || x.Dead {
		return 0, false
	}
	switch x.Op {
	case OpAddIImm:
		if isIdx(x.Args[0]) {
			return x.ImmI, true
		}
	case OpAddI:
		if x.NumArgs != 2 {
			return 0, false
		}
		if c, ok := consts[x.Args[1]]; ok && isIdx(x.Args[0]) {
			return c, true
		}
		if c, ok := consts[x.Args[0]]; ok && isIdx(x.Args[1]) {
			return c, true
		}
	case OpSubI:
		if x.NumArgs != 2 {
			return 0, false
		}
		if c, ok := consts[x.Args[1]]; ok && c != -1<<63 && isIdx(x.Args[0]) {
			return -c, true
		}
	}
	return 0, false
}
