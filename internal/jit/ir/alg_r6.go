package ir

import (
	"fmt"
	"time"
)

const r6MaxPeriodOrBase = 1 << 30

// R6TailLen returns a suffix guaranteed to overwrite every ring slot.
// With a unit step, idx +/- offset may wrap once within the suffix.
// Powers of two divide 2^64, so wrap preserves the residue sequence.
// Otherwise, among 2*period-1 iterations at least one of the two
// wrap-free runs has length >= period. It visits every slot.
// The matcher bounds period by 1<<30, so this length fits in int32.
func R6TailLen(period int64) int64 {
	if period&(period-1) == 0 {
		return period
	}
	return 2*period - 1
}

// IsR6DeadStore reports without mutating reg whether reg matches the R6 periodic
// dead-overwrite ring-store pattern.
func IsR6DeadStore(reg *LoopRegion) bool {
	_, _, _, _, ok := matchR6DeadStore(reg)
	return ok
}

// tryAnalyzeR6DeadStore detects a single-block counted integer loop (step +1 or -1)
// whose only observable effect is storing into a plain dense array at periodic
// index base + ((idx + inv) mod P) (or power-of-2 bitmask base + ((idx + inv) & (P-1))).
// Only skip iterations preceding a suffix that covers the entire ring.
func tryAnalyzeR6DeadStore(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	idxVar, arrSlot, base, period, ok := matchR6DeadStore(reg)
	if !ok {
		return false
	}

	if flags&AlgR6DeadStore == 0 {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR6PeriodicDeadStore, Reason: AlgRejectDisabled})
		}
		return false
	}

	summary := fmt.Sprintf("R6(DeadRingStore): period=%d base=%d step=%d slot=R%d", period, base, reg.ConstStep, arrSlot)
	if sink != nil {
		sink.R6.Identified++
	}
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      AlgR6PeriodicDeadStore,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R6.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}

	reg.Alg = &AlgPlan{
		Kind:         AlgR6PeriodicDeadStore,
		IdxVar:       idxVar,
		HasConstStep: true,
		ConstStep:    reg.ConstStep,
		R6ArrSlot:    arrSlot,
		R6Period:     period,
		R6Base:       base,
		MinSteps:     R6TailLen(period) + 1,
		Trace:        flags&AlgTrace != 0,
		Summary:      summary,
	}
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      AlgR6PeriodicDeadStore,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R6.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

func matchR6DeadStore(reg *LoopRegion) (idxVar int, arrSlot uint8, base, period int64, ok bool) {
	if reg == nil || reg.Kind != LoopForInt || reg.HasInnerFor || reg.HasInnerWhile ||
		len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge || reg.Vec != nil {
		return -1, 0, 0, 0, false
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) {
		return -1, 0, 0, 0, false
	}
	idxVar = -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
			continue
		}
		// No other loop-carried variable may be written.
		if lv.Written {
			return -1, 0, 0, 0, false
		}
	}
	if idxVar < 0 {
		return -1, 0, 0, 0, false
	}

	preDefs := make(map[ValID]*Inst, len(reg.Preheader))
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if !pi.Dead && pi.ID != NoVal {
			preDefs[pi.ID] = pi
		}
	}

	blk := reg.Blocks[0]
	defs := make(map[ValID]*Inst, len(blk.Insts))
	useCount := make(map[ValID]int, len(blk.Insts))
	var store *Inst
	var newTbl *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.ID != NoVal {
			defs[in.ID] = in
		}
		for a := uint8(0); a < in.NumArgs; a++ {
			useCount[in.Args[a]]++
		}
		switch in.Op {
		case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool, OpStoreArrTable:
			if store != nil {
				return -1, 0, 0, 0, false
			}
			store = in
		case OpNewTableSmall:
			if newTbl != nil {
				return -1, 0, 0, 0, false
			}
			newTbl = in
		case OpConstInt, OpConstFloat, OpConstBool,
			OpAddI, OpAddIImm, OpSubI, OpMulI, OpNegI, OpBNotI,
			OpAndI, OpOrI, OpXorI, OpShlI, OpShrI, OpSarI,
			OpIntToFloat, OpAddF, OpSubF, OpMulF, OpDivF, OpNegF, OpSqrtF, OpAbsF, OpAbsI,
			OpCmpI, OpCmpF, OpNotB, OpSelectI, OpSelectF:
		case OpModI, OpIDivI:
			// Only safe to skip if divisor is a non-zero constant (cannot throw division by zero).
			if in.NumArgs != 2 {
				return -1, 0, 0, 0, false
			}
			if d, cok := r6ConstInt(preDefs, defs, in.Args[1]); !cok || d == 0 {
				return -1, 0, 0, 0, false
			}
		case OpGetVar:
			vi := int(in.AuxIdx)
			if vi < 0 || vi >= len(reg.Vars) || (vi != idxVar && reg.Vars[vi].Written) {
				return -1, 0, 0, 0, false
			}
		default:
			// Reject any load, call, slot/upvalue/var write, guard, or unknown op.
			return -1, 0, 0, 0, false
		}
	}
	if store == nil || store.NumArgs != 3 {
		return -1, 0, 0, 0, false
	}
	// If a table is freshly allocated, it must be stored directly into the ring slot
	// and have zero other uses or escapes.
	if newTbl != nil {
		if store.Op != OpStoreArrTable || store.Args[2] != newTbl.ID || useCount[newTbl.ID] != 1 {
			return -1, 0, 0, 0, false
		}
		// Ensure all initialized fields are pure (never another escaping table).
		nFields := int(newTbl.AuxIdx & 0xf)
		for j := 0; j < nFields; j++ {
			ft := Type((newTbl.AuxIdx >> (4 + 4*j)) & 0xf)
			if ft != TInt && ft != TFloat && ft != TBool {
				return -1, 0, 0, 0, false
			}
		}
	} else if store.Op == OpStoreArrTable {
		// Storing a pre-existing table without fresh allocation is still a pure ring overwrite
		// only if its value comes from a loop-invariant source.
		if _, ok := preDefs[store.Args[2]]; !ok {
			if gd := defs[store.Args[2]]; gd == nil || gd.Op != OpGetVar || reg.Vars[int(gd.AuxIdx)].Written {
				return -1, 0, 0, 0, false
			}
		}
	}

	// Destination array must come from a local-register OpGuardTableArr in the preheader.
	arrDef := preDefs[store.Args[0]]
	if arrDef == nil || arrDef.Op != OpGuardTableArr || arrDef.UpvalIdx >= 0 {
		return -1, 0, 0, 0, false
	}

	base, period, ok = matchRingStoreIndex(preDefs, defs, idxVar, store.Args[1])
	if !ok {
		return -1, 0, 0, 0, false
	}
	return idxVar, arrDef.Slot, base, period, true
}

func r6ConstInt(preDefs, defs map[ValID]*Inst, id ValID) (int64, bool) {
	if in := preDefs[id]; in != nil && in.Op == OpConstInt {
		return in.ImmI, true
	}
	if in := defs[id]; in != nil && in.Op == OpConstInt {
		return in.ImmI, true
	}
	return 0, false
}

func r6IsInvariantInt(preDefs, defs map[ValID]*Inst, id ValID) bool {
	if in := preDefs[id]; in != nil {
		return true
	}
	if in := defs[id]; in != nil {
		if in.Op == OpConstInt {
			return true
		}
		if in.Op == OpGetVar {
			return true // callers already ensured only non-written vars & idxVar are read
		}
	}
	return false
}

// matchRingStoreIndex proves that v computes a constant slot base (>= 1, period 1),
// base + ((idx + inv) mod P), or base + ((idx + inv) & (P-1)) with 1 <= base, P <= 2^30.
func matchRingStoreIndex(preDefs, defs map[ValID]*Inst, idxVar int, v ValID) (base, period int64, ok bool) {
	if c, cok := r6ConstInt(preDefs, defs, v); cok {
		if c >= 1 && c <= r6MaxPeriodOrBase {
			return c, 1, true
		}
		return 0, 0, false
	}
	in := defs[v]
	if in == nil {
		return 0, 0, false
	}
	var remV ValID
	switch in.Op {
	case OpAddIImm:
		base = in.ImmI
		remV = in.Args[0]
	case OpAddI:
		if in.NumArgs != 2 {
			return 0, 0, false
		}
		if c, cok := r6ConstInt(preDefs, defs, in.Args[1]); cok {
			base, remV = c, in.Args[0]
		} else if c, cok := r6ConstInt(preDefs, defs, in.Args[0]); cok {
			base, remV = c, in.Args[1]
		} else {
			return 0, 0, false
		}
	default:
		return 0, 0, false
	}
	if base < 1 || base > r6MaxPeriodOrBase {
		return 0, 0, false
	}
	rem := defs[remV]
	if rem == nil || rem.NumArgs != 2 {
		return 0, 0, false
	}
	var xV ValID
	switch rem.Op {
	case OpModI:
		p, cok := r6ConstInt(preDefs, defs, rem.Args[1])
		if !cok || p < 1 || p > r6MaxPeriodOrBase {
			return 0, 0, false
		}
		period = p
		xV = rem.Args[0]
	case OpAndI:
		var m int64
		var cok bool
		if m, cok = r6ConstInt(preDefs, defs, rem.Args[1]); cok {
			xV = rem.Args[0]
		} else if m, cok = r6ConstInt(preDefs, defs, rem.Args[0]); cok {
			xV = rem.Args[1]
		} else {
			return 0, 0, false
		}
		if m < 0 || (m&(m+1)) != 0 || m+1 > r6MaxPeriodOrBase {
			return 0, 0, false
		}
		period = m + 1
	default:
		return 0, 0, false
	}
	if !r6IsIdxPlusInvariant(preDefs, defs, idxVar, xV) {
		return 0, 0, false
	}
	return base, period, true
}

func r6IsIdxPlusInvariant(preDefs, defs map[ValID]*Inst, idxVar int, v ValID) bool {
	in := defs[v]
	if in == nil {
		return false
	}
	isIdx := func(id ValID) bool {
		d := defs[id]
		return d != nil && d.Op == OpGetVar && int(d.AuxIdx) == idxVar
	}
	if isIdx(v) {
		return true
	}
	switch in.Op {
	case OpAddIImm:
		return isIdx(in.Args[0])
	case OpAddI:
		if in.NumArgs != 2 {
			return false
		}
		return (isIdx(in.Args[0]) && !isIdx(in.Args[1]) && r6IsInvariantInt(preDefs, defs, in.Args[1])) ||
			(isIdx(in.Args[1]) && !isIdx(in.Args[0]) && r6IsInvariantInt(preDefs, defs, in.Args[0]))
	case OpSubI:
		if in.NumArgs != 2 {
			return false
		}
		return isIdx(in.Args[0]) && !isIdx(in.Args[1]) && r6IsInvariantInt(preDefs, defs, in.Args[1])
	default:
		return false
	}
}
