//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math"
	"runtime"
	"slices"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

// protoNeedsFeedback reports whether any innermost loop in p contains dynamic operations
// (field access, calls, or table indexing) that benefit from a one-time Tier-2 recompilation
// with warmed Shape ICs, observed array kinds, and inlinable leaf callee prototypes.
func protoNeedsFeedback(p *bytecode.Proto) bool {
	cands := ir.DiscoverLoops(p)
candidates:
	for _, c := range cands {
		needsFeedback := false
		for pc := c.BodyPC; pc < c.EndPC; pc++ {
			switch p.Code[pc].Op() {
			case bytecode.OP_GETFIELD, bytecode.OP_SETFIELD, bytecode.OP_CALL,
				bytecode.OP_GETTABLE, bytecode.OP_SETTABLE, bytecode.OP_GETI, bytecode.OP_SETI:
				needsFeedback = true
			case bytecode.OP_NEWTABLE, bytecode.OP_CLOSURE, bytecode.OP_CONCAT:
				// These operations unconditionally fail scanAndInferTypes.
				// Feedback cannot rescue this candidate. Other loops in
				// the same proto must still be considered independently.
				continue candidates
			}
		}
		if needsFeedback {
			return true
		}
	}
	// Also request Tier-2 feedback for reasonably sized protos with OP_SELF or OP_GETUPVAL
	// calls/tailcalls so monomorphic small methods/functions can be inlined transactionally.
	// Skip giant top-level module-loader chunks (>128 ops) that run once.
	if len(p.Code) <= 128 {
		for pc := 0; pc < len(p.Code); pc++ {
			w := p.Code[pc]
			op := w.Op()
			if op == bytecode.OP_CALL {
				if (w.C() != 1 && w.C() != 2) || w.B() < 1 {
					continue
				}
			} else if op == bytecode.OP_TAILCALL {
				if w.B() < 1 {
					continue
				}
				if w.K() {
					// Allow OP_SELF + OP_CLOSURE + OP_TAILCALL(K=1) for HOF fusion.
					if pc < 2 || p.Code[pc-1].Op() != bytecode.OP_CLOSURE || p.Code[pc-2].Op() != bytecode.OP_SELF || p.Code[pc-2].A() != w.A() {
						continue
					}
					return true
				}
			} else {
				continue
			}
			a := w.A()
			for back := pc - 1; back >= 0 && back >= pc-8; back-- {
				bw := p.Code[back]
				bop := bw.Op()
				if bop == bytecode.OP_SELF && bw.A() == a {
					return true
				}
				if bop == bytecode.OP_GETUPVAL && bw.A() == a {
					return true
				}
				if bop == bytecode.OP_CALL || bop == bytecode.OP_TAILCALL || bop == bytecode.OP_JMP ||
					bop == bytecode.OP_FORLOOP || bop == bytecode.OP_FORPREP || bop == bytecode.OP_RETURN0 ||
					bop == bytecode.OP_RETURN1 || bop == bytecode.OP_RETURN || bw.A() == a {
					break
				}
			}
		}
	}
	return false
}

// tableIsUniformSmall reports whether a live arrGeneric table holds 1..256 non-proto
// tables sharing one shapeRef. Checking this at Tier-2 compile time prevents
// runUniformShapeBCE from hoisting an O(N) preheader scan over large (>256) or
// heterogeneous arrays (which would suppress standalone inner-loop compilation).
func tableIsUniformSmall(s *State, t *Table) bool {
	if t == nil || t.arrKind != arrGeneric || t.arrLen == 0 || t.arrLen > 256 ||
		t.arrCap < t.arrLen || t.arrRef == arena.NullRef {
		return false
	}
	elems := arena.SliceFast[Value](s.arena, t.arrRef, 0, int(t.arrLen))
	var shapeRef arena.ObjRef
	for i := range elems {
		if !elems[i].IsTable() {
			return false
		}
		et := s.asTable(elems[i])
		if et == nil || et.isProto() || et.shapeRef == arena.NullRef {
			return false
		}
		if i == 0 {
			shapeRef = et.shapeRef
		} else if et.shapeRef != shapeRef {
			return false
		}
	}
	return true
}

// collectJITFeedback harvests live monomorphic Shape ICs, table array kinds, and pure leaf
// Lua callees from the current frame and boundProto for Tier-2 optimizing loop compilation.
func collectJITFeedback(s *State, cl *Closure, bp *boundProto, regs *[256]Value, enableSIMD bool) *ir.Feedback {
	fb := &ir.Feedback{
		EnableSIMD:      enableSIMD,
		AlgFlags:        s.jit.effectiveAlgFlags(),
		AlgSink:         s.jit.algSink(),
		ObservedNatives: bp.observedNatives,
	}
	p := bp.proto
	if p == nil {
		return fb
	}

	// 1. Harvest warmed monomorphic own-slot Shape ICs for GETFIELD/SETFIELD.
	for pc, slot := range bp.icSlots {
		if slot < 0 || int(slot) >= len(bp.ic) || pc >= len(p.Code) {
			continue
		}
		op := p.Code[pc].Op()
		if op != bytecode.OP_GETFIELD && op != bytecode.OP_SETFIELD {
			continue
		}
		ic := &bp.ic[slot]
		if ic.kind == icOwnSlot && ic.shapeRef != arena.NullRef && ic.slot >= 0 {
			if fb.FieldICs == nil {
				fb.FieldICs = make(map[int]ir.FieldFeedback, 8)
			}
			ff := ir.FieldFeedback{
				ShapeRef:      uint32(ic.shapeRef),
				Slot:          uint16(ic.slot),
				ConstIdxPlus1: uint16(p.Code[pc].C() + 1),
			}
			if regs != nil {
				if op == bytecode.OP_GETFIELD {
					bSlot := p.Code[pc].B()
					if bSlot < int(bp.maxStack) && regs[bSlot].IsTable() {
						if t := s.asTable(regs[bSlot]); t != nil && t.shapeRef == ic.shapeRef && int(ic.slot) < int(t.slotsLen) {
							v := *t.slotPtr(s.arena, int(ic.slot))
							switch {
							case v.IsInt():
								ff.ValKind = ir.FieldInt
							case v.IsFloat():
								ff.ValKind = ir.FieldFloat
							case v.IsTable():
								ff.ValKind = ir.FieldTable
								if ft := s.asTable(v); ft != nil && ft.arrKind != arrEmpty {
									ff.ArrKind = uint8(ft.arrKind)
								}
							}
						}
					}
				} else if op == bytecode.OP_SETFIELD && !p.Code[pc].K() {
					cSlot := p.Code[pc].C()
					if cSlot < int(bp.maxStack) {
						if regs[cSlot].IsFloat() {
							ff.ValKind = ir.FieldFloat
						} else if regs[cSlot].IsInt() {
							ff.ValKind = ir.FieldInt
						}
					}
				}
			}
			if op == bytecode.OP_GETFIELD && ic.polyRef != arena.NullRef && ic.polyCount > 0 {
				poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
				for pi := range int(ic.polyCount) {
					pe := &poly[pi]
					if pe.kind == icMetaIndex && pe.shapeRef != arena.NullRef && pe.epoch == s.protoEpoch && pe.val.IsClosure() {
						if bits, isFlt, okM := s.matchPureConstReturnClosure(pe.val); okM {
							ff.MetaPoly = true
							ff.MetaShapeRef = uint32(pe.shapeRef)
							ff.MetaICSlot = int32(slot)
							ff.MetaPolyIdx = int32(pi)
							ff.MetaSlot = pe.slot
							ff.MetaProtoIdx = s.asClosure(pe.val).protoIdx
							ff.MetaConstBits = bits
							ff.MetaIsFloat = isFlt
							break
						}
					}
				}
			}
			fb.FieldICs[pc] = ff
		} else if op == bytecode.OP_GETFIELD && ic.kind == icProtoVal && ic.shapeRef != arena.NullRef &&
			(ic.noMeta || ic.epoch == s.protoEpoch) && (ic.val.IsFloat() || ic.val.IsInt()) {
			if fb.FieldICs == nil {
				fb.FieldICs = make(map[int]ir.FieldFeedback, 8)
			}
			vk := ir.FieldInt
			if ic.val.IsFloat() {
				vk = ir.FieldFloat
			}
			fb.FieldICs[pc] = ir.FieldFeedback{
				ShapeRef:      uint32(ic.shapeRef),
				ValKind:       vk,
				ConstIdxPlus1: uint16(p.Code[pc].C() + 1),
				NoMeta:        ic.noMeta,
				ProtoEpoch:    ic.epoch,
				IsProtoVal:    true,
				MetaICSlot:    int32(slot),
			}
		} else if op == bytecode.OP_GETFIELD && ic.kind == icMetaIndex && ic.shapeRef != arena.NullRef && ic.epoch == s.protoEpoch && ic.val.IsClosure() {
			if bits, isFlt, okM := s.matchPureConstReturnClosure(ic.val); okM {
				if fb.FieldICs == nil {
					fb.FieldICs = make(map[int]ir.FieldFeedback, 8)
				}
				// If poly holds a warmed own-slot shape, keep it as primary so polymorphic
				// own-slot shapes + __index share one OpLoadSlotNumFloat + MetaIdxFallback region.
				var polyOwnShape arena.ObjRef
				var polyOwnSlot int32 = -1
				if ic.polyRef != arena.NullRef && ic.polyCount > 0 {
					poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
					for pi := range int(ic.polyCount) {
						pe := &poly[pi]
						if pe.kind == icOwnSlot && pe.shapeRef != arena.NullRef && pe.slot >= 0 {
							polyOwnShape = pe.shapeRef
							polyOwnSlot = pe.slot
							break
						}
					}
				}
				if polyOwnShape != arena.NullRef {
					fb.FieldICs[pc] = ir.FieldFeedback{
						ShapeRef:      uint32(polyOwnShape),
						Slot:          uint16(polyOwnSlot),
						ValKind:       ir.FieldFloat,
						ConstIdxPlus1: uint16(p.Code[pc].C() + 1),
						MetaPoly:      true,
						MetaShapeRef:  uint32(ic.shapeRef),
						MetaICSlot:    int32(slot),
						MetaPolyIdx:   -1,
						MetaSlot:      ic.slot,
						MetaProtoIdx:  s.asClosure(ic.val).protoIdx,
						MetaConstBits: bits,
						MetaIsFloat:   isFlt,
					}
					continue
				}
				vk := ir.FieldInt
				if isFlt {
					vk = ir.FieldFloat
				}
				fb.FieldICs[pc] = ir.FieldFeedback{
					ShapeRef:      uint32(ic.shapeRef),
					ValKind:       vk,
					ConstIdxPlus1: uint16(p.Code[pc].C() + 1),
					IsMetaIndex:   true,
					MetaShapeRef:  uint32(ic.shapeRef),
					MetaICSlot:    int32(slot),
					MetaPolyIdx:   -1,
					MetaSlot:      ic.slot,
					MetaProtoIdx:  s.asClosure(ic.val).protoIdx,
					MetaConstBits: bits,
					MetaIsFloat:   isFlt,
				}
			}
		} else if op == bytecode.OP_SETFIELD && ic.kind == icMetaNewIndex && ic.shapeRef != arena.NullRef && ic.epoch == s.protoEpoch && ic.val.IsClosure() {
			if delta, okM := s.matchUpvalCounterIncClosure(ic.val); okM {
				if fb.FieldICs == nil {
					fb.FieldICs = make(map[int]ir.FieldFeedback, 8)
				}
				var vk uint8
				if !p.Code[pc].K() && regs != nil {
					cSlot := p.Code[pc].C()
					if cSlot < int(bp.maxStack) {
						if regs[cSlot].IsFloat() {
							vk = ir.FieldFloat
						} else if regs[cSlot].IsInt() {
							vk = ir.FieldInt
						}
					}
				}
				var ownShape arena.ObjRef
				if ic.slot >= 0 && ic.polyRef != arena.NullRef && ic.polyCount > 0 {
					poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
					for pi := range int(ic.polyCount) {
						pe := &poly[pi]
						if pe.kind == icOwnSlot && pe.shapeRef != arena.NullRef && pe.slot == ic.slot {
							ownShape = pe.shapeRef
							break
						}
					}
				}
				fb.FieldICs[pc] = ir.FieldFeedback{
					ShapeRef:        uint32(ic.shapeRef),
					ValKind:         vk,
					ConstIdxPlus1:   uint16(p.Code[pc].C() + 1),
					IsMetaNewIndex:  true,
					MetaShapeRef:    uint32(ic.shapeRef),
					MetaOwnShapeRef: uint32(ownShape),
					MetaICSlot:      int32(slot),
					MetaPolyIdx:     -1,
					MetaSlot:        ic.slot,
					MetaProtoIdx:    s.asClosure(ic.val).protoIdx,
					MetaDelta:       delta,
				}
			}
		}
	}

	// 2. Discover loops first, then harvest live Table.arrKind ONLY for slots used as loop tables.
	cands := ir.DiscoverLoops(p)
	var loopTblSlots [256]bool
	for _, cand := range cands {
		for pc := cand.BodyPC; pc < cand.EndPC; pc++ {
			w := p.Code[pc]
			switch w.Op() {
			case bytecode.OP_GETI, bytecode.OP_GETTABLE:
				loopTblSlots[uint8(w.B())] = true
			case bytecode.OP_SETI, bytecode.OP_SETTABLE:
				loopTblSlots[uint8(w.A())] = true
			}
		}
	}
	if regs != nil {
		limit := int(bp.maxStack)
		if limit > 256 {
			limit = 256
		}
		for r := 0; r < limit; r++ {
			if !loopTblSlots[r] {
				continue
			}
			v := regs[r]
			if v.IsTable() {
				t := s.asTable(v)
				if t == nil {
					continue
				}
				if t.arrKind == arrGeneric {
					s.tryCompactGenericArrToFloat(t)
				}
				if t.arrKind == arrEmpty || t.arrLen == 0 {
					if fb.EmptyArrSlots == nil {
						fb.EmptyArrSlots = make(map[uint8]bool, 4)
					}
					fb.EmptyArrSlots[uint8(r)] = true
				} else {
					if fb.ArrKinds == nil {
						fb.ArrKinds = make(map[uint8]uint8, 8)
					}
					fb.ArrKinds[uint8(r)] = uint8(t.arrKind)
					if t.arrKind == arrGeneric && !tableIsUniformSmall(s, t) {
						if fb.NonUniformArrSlots == nil {
							fb.NonUniformArrSlots = make(map[uint8]bool, 4)
						}
						fb.NonUniformArrSlots[uint8(r)] = true
					}
				}
			}
		}
		// Seed inner row array kinds (e.g. `local vi, vj = a[i], a[j]` in lu_factor / matrix_copy)
		// for 2-level nested for loops when the outer table is arrGeneric holding arrFloat/arrInt rows.
		for _, cand := range cands {
			if cand.Inner == nil {
				continue
			}
			for pc := cand.BodyPC; pc < cand.Inner.EntryPC; pc++ {
				w := p.Code[pc]
				if w.Op() != bytecode.OP_GETTABLE {
					continue
				}
				dst, src := uint8(w.A()), uint8(w.B())
				if int(src) >= limit || fb.ArrKinds[src] != uint8(arrGeneric) || fb.ArrKinds[dst] != 0 {
					continue
				}
				if !regs[src].IsTable() {
					continue
				}
				tbl := s.asTable(regs[src])
				if tbl == nil || tbl.arrKind != arrGeneric || tbl.arrLen == 0 || tbl.arrRef == arena.NullRef {
					continue
				}
				ev := *(*Value)(s.arena.PtrFast(tbl.arrRef))
				if ev.IsTable() {
					if et := s.asTable(ev); et != nil && (et.arrKind == arrFloat || et.arrKind == arrInt) {
						fb.ArrKinds[dst] = uint8(et.arrKind)
					}
				}
			}
		}
	}

	// 3. Harvest live upvalues (Table.arrKind and pure leaf Lua callees for OP_CALL inlining).
	var upvalVals []Value
	if cl != nil && cl.upvalsRef != arena.NullRef && cl.nUpvals > 0 {
		upvalVals = make([]Value, cl.nUpvals)
		for i := range int(cl.nUpvals) {
			uv := s.closureUpval(cl, i)
			if uv == nil {
				continue
			}
			v := uv.get(s)
			upvalVals[i] = v
			if v.IsTable() {
				t := s.asTable(v)
				if t != nil && t.arrKind != arrEmpty {
					if fb.UpvalArrs == nil {
						fb.UpvalArrs = make(map[int]uint8, 4)
					}
					fb.UpvalArrs[i] = uint8(t.arrKind)
					if t.arrKind == arrGeneric && !tableIsUniformSmall(s, t) {
						if fb.NonUniformUpvalArrs == nil {
							fb.NonUniformUpvalArrs = make(map[int]bool, 4)
						}
						fb.NonUniformUpvalArrs[i] = true
					}
				}
			}
		}
	}

	// 4. Apply optional offline PGO compile hints (guarded by bytecode SHA-256 + live priority).
	// Live runtime observations always win over PGO hints; all emitted guards remain intact.
	if s.jit != nil && s.jit.pgo != nil {
		if hint := s.jit.pgo.lookup(p); hint != nil {
			if hint.ObservedNatives != 0 {
				fb.ObservedNatives |= hint.ObservedNatives
				if bp.nativeCallHits < jitNativeHintThreshold {
					bp.nativeCallHits = jitNativeHintThreshold
				}
			}
			for slot, ak := range hint.ArrKinds {
				if int(slot) >= int(bp.maxStack) || !validPGOArrKind(ak) {
					continue
				}
				if fb.ArrKinds != nil && fb.ArrKinds[slot] != 0 {
					continue
				}
				if fb.ArrKinds == nil {
					fb.ArrKinds = make(map[uint8]uint8, len(hint.ArrKinds))
				}
				fb.ArrKinds[slot] = ak
			}
			for uv, ak := range hint.UpvalArrs {
				if cl == nil || uv < 0 || uv >= int(cl.nUpvals) || !validPGOArrKind(ak) {
					continue
				}
				if fb.UpvalArrs != nil && fb.UpvalArrs[uv] != 0 {
					continue
				}
				if fb.UpvalArrs == nil {
					fb.UpvalArrs = make(map[int]uint8, len(hint.UpvalArrs))
				}
				fb.UpvalArrs[uv] = ak
			}
		}
	}

	// 4b. Identify small pure leaf Lua callees, intrinsics (via upval or OP_MOVE local chain),
	// and monomorphic OP_SELF method lookups inside loops.
	for _, cand := range cands {
		for pc := cand.BodyPC; pc < cand.EndPC; pc++ {
			w := p.Code[pc]
			if w.Op() == bytecode.OP_SELF {
				slot, hasIC := int32(-1), false
				if pc < len(bp.icSlots) {
					slot = bp.icSlots[pc]
					hasIC = slot >= 0 && int(slot) < len(bp.ic)
				}
				if !hasIC {
					continue
				}
				ic := &bp.ic[slot]
				if ic.shapeRef == arena.NullRef {
					continue
				}
				buildSelfCall := func(targetShape arena.ObjRef, mval Value, isProto, icNoMeta bool, icSlotVal uint16) *ir.SelfCall {
					if targetShape == arena.NullRef || !mval.IsClosure() {
						return nil
					}
					ccl := s.asClosure(mval)
					if ccl == nil {
						return nil
					}
					cbp := s.boundProtoOf(ccl)
					if cbp == nil || cbp.proto == nil || cbp.isVararg {
						return nil
					}
					var cfICs map[int]ir.FieldFeedback
					for cpc, cslot := range cbp.icSlots {
						if cslot < 0 || int(cslot) >= len(cbp.ic) || cpc >= len(cbp.proto.Code) {
							continue
						}
						cw := cbp.proto.Code[cpc]
						cop := cw.Op()
						var kIdx int
						if cop == bytecode.OP_GETFIELD {
							kIdx = cw.C()
						} else if cop == bytecode.OP_SETFIELD {
							kIdx = cw.B()
						} else {
							continue
						}
						cic := &cbp.ic[cslot]
						matchShape := arena.NullRef
						matchSlot := int32(-1)
						if cic.kind == icOwnSlot && cic.shapeRef == targetShape && cic.slot >= 0 {
							matchShape = cic.shapeRef
							matchSlot = cic.slot
						} else if cic.polyRef != arena.NullRef {
							poly := (*[4]polyEntry)(s.arena.PtrSmall(cic.polyRef))
							for pi := range int(cic.polyCount) {
								pe := &poly[pi]
								if pe.kind == icOwnSlot && pe.shapeRef == targetShape && pe.slot >= 0 {
									matchShape = pe.shapeRef
									matchSlot = pe.slot
									break
								}
							}
						}
						if matchShape == arena.NullRef && cic.kind == icOwnSlot && cic.shapeRef != arena.NullRef && cic.slot >= 0 {
							matchShape = cic.shapeRef
							matchSlot = cic.slot
						}
						if matchShape == arena.NullRef || matchSlot < 0 {
							continue
						}
						if cfICs == nil {
							cfICs = make(map[int]ir.FieldFeedback, 4)
						}
						cff := ir.FieldFeedback{
							ShapeRef:      uint32(matchShape),
							Slot:          uint16(matchSlot),
							ConstIdxPlus1: uint16(kIdx + 1),
						}
						var sampleTbl *Table
						if regs != nil && w.B() < int(bp.maxStack) && regs[w.B()].IsTable() {
							if rt := s.asTable(regs[w.B()]); rt != nil && rt.shapeRef == matchShape {
								sampleTbl = rt
							}
						}
						if sampleTbl == nil && regs != nil {
							lim := int(bp.maxStack)
							if lim > 64 {
								lim = 64
							}
							for r := 0; r < lim && sampleTbl == nil; r++ {
								if !regs[r].IsTable() {
									continue
								}
								arrT := s.asTable(regs[r])
								if arrT == nil || arrT.arrKind != arrGeneric || arrT.arrLen == 0 {
									continue
								}
								nScan := int(arrT.arrLen)
								if nScan > 8 {
									nScan = 8
								}
								for k := 0; k < nScan; k++ {
									ev := *arrT.arrValPtr(s.arena, uint64(k))
									if ev.IsTable() {
										if rt := s.asTable(ev); rt != nil && rt.shapeRef == matchShape {
											sampleTbl = rt
											break
										}
									}
								}
							}
						}
						if sampleTbl != nil && int(matchSlot) < int(sampleTbl.slotsLen) {
							rv := *sampleTbl.slotPtr(s.arena, int(matchSlot))
							if rv.IsInt() {
								cff.ValKind = ir.FieldInt
							} else if rv.IsFloat() {
								cff.ValKind = ir.FieldFloat
							} else if rv.IsTable() {
								cff.ValKind = ir.FieldTable
								if ft := s.asTable(rv); ft != nil && ft.arrKind != arrEmpty {
									cff.ArrKind = uint8(ft.arrKind)
								}
							}
						}
						cfICs[cpc] = cff
					}
					if targetShape != arena.NullRef && cbp.consts != nil {
						tsh := arena.AsSmall[Shape](s.arena, targetShape)
						for cpc, cw := range cbp.proto.Code {
							if _, exists := cfICs[cpc]; exists {
								continue
							}
							cop := cw.Op()
							var kIdx int
							if cop == bytecode.OP_GETFIELD {
								kIdx = cw.C()
							} else if cop == bytecode.OP_SETFIELD {
								kIdx = cw.B()
							} else {
								continue
							}
							if kIdx < 0 || kIdx >= len(cbp.consts) || !cbp.consts[kIdx].IsString() {
								continue
							}
							key := s.asString(cbp.consts[kIdx])
							if key == nil || !key.IsShort() {
								continue
							}
							matchSlot := tsh.lookup(s, key)
							if matchSlot < 0 {
								continue
							}
							if cfICs == nil {
								cfICs = make(map[int]ir.FieldFeedback, 4)
							}
							cff := ir.FieldFeedback{
								ShapeRef:      uint32(targetShape),
								Slot:          uint16(matchSlot),
								ConstIdxPlus1: uint16(kIdx + 1),
							}
							var sampleTbl *Table
							if regs != nil && w.B() < int(bp.maxStack) && regs[w.B()].IsTable() {
								if rt := s.asTable(regs[w.B()]); rt != nil && rt.shapeRef == targetShape {
									sampleTbl = rt
								}
							}
							if sampleTbl == nil && regs != nil {
								lim := int(bp.maxStack)
								if lim > 64 {
									lim = 64
								}
								for r := 0; r < lim && sampleTbl == nil; r++ {
									if !regs[r].IsTable() {
										continue
									}
									arrT := s.asTable(regs[r])
									if arrT == nil || arrT.arrKind != arrGeneric || arrT.arrLen == 0 {
										continue
									}
									nScan := int(arrT.arrLen)
									if nScan > 8 {
										nScan = 8
									}
									for k := 0; k < nScan; k++ {
										ev := *arrT.arrValPtr(s.arena, uint64(k))
										if ev.IsTable() {
											if rt := s.asTable(ev); rt != nil && rt.shapeRef == targetShape {
												sampleTbl = rt
												break
											}
										}
									}
								}
							}
							if sampleTbl != nil && int(matchSlot) < int(sampleTbl.slotsLen) {
								rv := *sampleTbl.slotPtr(s.arena, int(matchSlot))
								if rv.IsInt() {
									cff.ValKind = ir.FieldInt
								} else if rv.IsFloat() {
									cff.ValKind = ir.FieldFloat
								}
							}
							cfICs[cpc] = cff
						}
					}
					hasAbsUV := false
					absUVIdx := int32(-1)
					if ccl.nUpvals == 1 && s.natives.absIdx != 0 && ccl.upvalsRef != arena.NullRef {
						if uv := s.closureUpval(ccl, 0); uv != nil && uv.get(s) == staticNativeValue(uint32(s.natives.absIdx)) {
							hasAbsUV = true
							absUVIdx = 0
						}
					}
					return &ir.SelfCall{
						ShapeRef:       uint32(targetShape),
						Slot:           icSlotVal,
						ICSlot:         slot,
						IsProtoVal:     isProto,
						NoMeta:         icNoMeta,
						ProtoEpoch:     s.protoEpoch,
						MethodProtoIdx: ccl.protoIdx,
						MethodProto:    cbp.proto,
						NumParams:      int(cbp.numParams),
						HasAbsUpval:    hasAbsUV,
						AbsUpvalIdx:    absUVIdx,
						CalleeFieldICs: cfICs,
					}
				}

				// Collect distinct live icProtoVal method targets (1-way monomorphic or 2-way polymorphic).
				type protoCand struct {
					shape    arena.ObjRef
					val      Value
					protoIdx uint32
					noMeta   bool
					slotVal  uint16
					isProxy  bool
				}
				var candsP []protoCand
				megamorphic := false
				addProtoCand := func(kind icKind, shRef arena.ObjRef, val Value, noMeta bool, epoch uint64, sl int32) {
					if kind != icProtoVal || shRef == arena.NullRef || !val.IsClosure() {
						return
					}
					if !noMeta && epoch != s.protoEpoch {
						return
					}
					cl := s.asClosure(val)
					if cl == nil {
						return
					}
					isProxy := arena.AsSmall[Shape](s.arena, shRef).isMetaProxy()
					for i := range candsP {
						if candsP[i].protoIdx == cl.protoIdx {
							if isProxy && !candsP[i].isProxy {
								candsP[i] = protoCand{shape: shRef, val: val, protoIdx: cl.protoIdx, noMeta: noMeta, slotVal: uint16(max(0, sl)), isProxy: true}
							}
							return
						}
					}
					if len(candsP) >= 2 {
						megamorphic = true
						return
					}
					candsP = append(candsP, protoCand{shape: shRef, val: val, protoIdx: cl.protoIdx, noMeta: noMeta, slotVal: uint16(max(0, sl)), isProxy: isProxy})
				}
				addProtoCand(ic.kind, ic.shapeRef, ic.val, ic.noMeta, ic.epoch, ic.slot)
				if ic.polyRef != arena.NullRef {
					poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
					for pi := range int(ic.polyCount) {
						pe := &poly[pi]
						addProtoCand(pe.kind, pe.shapeRef, pe.val, pe.noMeta, pe.epoch, pe.slot)
					}
				}
				if megamorphic {
					continue
				}
				if len(candsP) == 2 {
					sc1 := buildSelfCall(candsP[0].shape, candsP[0].val, true, candsP[0].noMeta, candsP[0].slotVal)
					sc2 := buildSelfCall(candsP[1].shape, candsP[1].val, true, candsP[1].noMeta, candsP[1].slotVal)
					if sc1 != nil && sc2 != nil && sc1.NumParams == sc2.NumParams && !sc1.HasAbsUpval && !sc2.HasAbsUpval {
						sc1.Alt = sc2
						if fb.SelfCalls == nil {
							fb.SelfCalls = make(map[int]*ir.SelfCall, 4)
						}
						fb.SelfCalls[pc] = sc1
					}
					continue
				}
				if len(candsP) == 1 {
					if sc1 := buildSelfCall(candsP[0].shape, candsP[0].val, true, candsP[0].noMeta, candsP[0].slotVal); sc1 != nil {
						if fb.SelfCalls == nil {
							fb.SelfCalls = make(map[int]*ir.SelfCall, 4)
						}
						fb.SelfCalls[pc] = sc1
					}
					continue
				}
				// Fallback: monomorphic icOwnSlot method on table itself (e.g. `function o:get() ... end`).
				if ic.kind == icOwnSlot && ic.slot >= 0 && regs != nil {
					bSlot := w.B()
					if bSlot < int(bp.maxStack) && regs[bSlot].IsTable() {
						if t := s.asTable(regs[bSlot]); t != nil && t.shapeRef == ic.shapeRef && int(ic.slot) < int(t.slotsLen) {
							mval := *t.slotPtr(s.arena, int(ic.slot))
							if sc1 := buildSelfCall(ic.shapeRef, mval, false, ic.noMeta, uint16(max(0, ic.slot))); sc1 != nil {
								if fb.SelfCalls == nil {
									fb.SelfCalls = make(map[int]*ir.SelfCall, 4)
								}
								fb.SelfCalls[pc] = sc1
							}
						}
					}
				}
				continue
			}
			if w.Op() != bytecode.OP_CALL || (w.C() != 3 && w.C() != 2 && w.C() != 1 && w.C() != 0) || (w.B() < 1 && w.B() != 0) {
				continue
			}
			// Only inspect c==0 when it's a fused string.sub(s, k, k) feeding string.byte(...).
			if w.C() == 0 && (w.B() != 4 || pc+1 >= cand.EndPC || p.Code[pc+1].Op() != bytecode.OP_CALL || p.Code[pc+1].B() != 0 || p.Code[pc+1].C() != 2) {
				continue
			}
			// Only inspect b==0 when it's an open-arg string.byte(sub(...)) call.
			if w.B() == 0 && (w.C() != 2 || pc == cand.BodyPC) {
				continue
			}
			if w.C() == 3 && w.B() < 2 {
				continue
			}
			a := uint8(w.A())
			var callee Value
			// Trace backwards across OP_MOVE chains inside the loop body to find either
			// an OP_GETUPVAL or an invariant pre-loop local register.
			foundUV := false
			hasTabUp := false
			tabUpICSlot := int32(-1)
			uvIdx := -1
			cur := a
			aborted := false
			for back := pc - 1; back >= cand.BodyPC; back-- {
				bw := p.Code[back]
				bop := bw.Op()
				if bop == bytecode.OP_GETUPVAL && uint8(bw.A()) == cur {
					uv := bw.B()
					if uv < len(upvalVals) {
						callee = upvalVals[uv]
						foundUV = true
						uvIdx = uv
					}
					break
				}
				if bop == bytecode.OP_GETTABUP && uint8(bw.A()) == cur && (w.C() == 3 || w.C() == 2 || w.C() == 1) && w.B() >= 2 {
					uv := bw.B()
					if uv < len(upvalVals) && back < len(bp.icSlots) {
						if slot := bp.icSlots[back]; slot >= 0 && int(slot) < len(bp.ic) {
							ic := &bp.ic[slot]
							env := upvalVals[uv]
							if ic.kind == icEnvSlot && ic.slot >= 0 && env.IsTable() {
								et := s.asTable(env)
								if et != nil && et.self == ic.holderRef && et.hasHash() &&
									et.storageRef != arena.NullRef && !et.storageRef.IsLarge() {
									th := arena.AsSmall[tableHash](s.arena, et.storageRef)
									if th.dictGen == ic.epoch && th.nodesRef != arena.NullRef {
										nodes := th.nodesSlice(s.arena)
										if int(ic.slot) < len(nodes) {
											hn := &nodes[ic.slot]
											if hn.val == staticNativeValue(uint32(s.natives.pcallIdx)) && s.natives.pcallIdx != 0 {
												callee = hn.val
												foundUV = true
												hasTabUp = true
												tabUpICSlot = slot
												uvIdx = uv
												break
											}
										}
									}
								}
							}
						}
					}
					aborted = true
					break
				}
				if (bop == bytecode.OP_GETTABLE || bop == bytecode.OP_GETI) && uint8(bw.A()) == cur &&
					(w.C() == 2 || w.C() == 1) && w.B() >= 1 && cur == a {
					tCur := uint8(bw.B())
					var arrVal Value
					tFound := false
					for tb := back - 1; tb >= cand.BodyPC; tb-- {
						tbw := p.Code[tb]
						tbop := tbw.Op()
						if tbop == bytecode.OP_GETUPVAL && uint8(tbw.A()) == tCur {
							if tbw.B() < len(upvalVals) {
								arrVal = upvalVals[tbw.B()]
								tFound = true
							}
							break
						}
						if tbop == bytecode.OP_MOVE && uint8(tbw.A()) == tCur {
							tCur = uint8(tbw.B())
							continue
						}
						switch tbop {
						case bytecode.OP_SETI, bytecode.OP_SETTABLE, bytecode.OP_SETFIELD,
							bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE, bytecode.OP_EQK, bytecode.OP_EQI,
							bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI,
							bytecode.OP_TEST, bytecode.OP_JMP:
						default:
							if uint8(tbw.A()) == tCur {
								tFound = true
								tb = cand.BodyPC - 1
							}
						}
					}
					if !tFound && regs != nil && int(tCur) < int(bp.maxStack) {
						arrVal = regs[tCur]
					}
					if arrVal.IsTable() {
						if arrT := s.asTable(arrVal); arrT != nil && arrT.arrKind == arrGeneric &&
							arrT.arrLen > 0 && arrT.arrRef != arena.NullRef {
							nScan := int(arrT.arrLen)
							if nScan > 32 {
								nScan = 32
							}
							var ccl0 *Closure
							allSame := true
							for k := 0; k < nScan; k++ {
								ev := *arrT.arrValPtr(s.arena, uint64(k))
								if !ev.IsClosure() {
									allSame = false
									break
								}
								ec := s.asClosure(ev)
								if ec == nil {
									allSame = false
									break
								}
								if k == 0 {
									ccl0 = ec
								} else if ec.protoIdx != ccl0.protoIdx || ec.nUpvals != ccl0.nUpvals {
									allSame = false
									break
								}
							}
							if allSame && ccl0 != nil && ccl0.nUpvals <= 2 {
								if cbp := s.boundProtoOf(ccl0); cbp != nil && cbp.proto != nil && !cbp.isVararg && int(cbp.numParams) <= 3 {
									var uvKinds []ir.CalleeUpvalKind
									uvOK := true
									if ccl0.nUpvals > 0 {
										uvKinds = make([]ir.CalleeUpvalKind, ccl0.nUpvals)
										for ui := range int(ccl0.nUpvals) {
											uvKinds[ui] = ir.CalleeUpvalClosedInt
										}
										for k := 0; k < nScan && uvOK; k++ {
											ec := s.asClosure(*arrT.arrValPtr(s.arena, uint64(k)))
											if ec == nil || ec.upvalsRef == arena.NullRef {
												uvOK = false
												break
											}
											for ui := range int(ccl0.nUpvals) {
												uv := s.closureUpval(ec, ui)
												if uv == nil || !uv.get(s).IsInt() {
													uvOK = false
													break
												}
											}
										}
									}
									if uvOK {
										if fb.InlineCalls == nil {
											fb.InlineCalls = make(map[int]*ir.InlineTarget, 4)
										}
										fb.InlineCalls[pc] = &ir.InlineTarget{
											ProtoIdx:            ccl0.protoIdx,
											Proto:               cbp.proto,
											NumParams:           int(cbp.numParams),
											FromArrTable:        true,
											UniformClosureSmall: arrT.arrLen <= 32,
											GetTablePC:          back,
											UpvalKinds:          uvKinds,
										}
										aborted = true
										break
									}
								}
							}
						}
					}
					aborted = true
					break
				}
				if bop == bytecode.OP_MOVE && uint8(bw.A()) == cur {
					cur = uint8(bw.B())
					continue
				}
				switch bop {
				case bytecode.OP_SETI, bytecode.OP_SETTABLE, bytecode.OP_SETFIELD,
					bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE, bytecode.OP_EQK, bytecode.OP_EQI,
					bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI,
					bytecode.OP_TEST, bytecode.OP_JMP:
				default:
					if uint8(bw.A()) == cur {
						aborted = true
						back = cand.BodyPC - 1
					}
				}
			}
			if !foundUV && !aborted && regs != nil && int(cur) < int(bp.maxStack) {
				callee = regs[cur]
			}
			if bit := s.staticNativeHintBit(callee); bit != 0 {
				fb.ObservedNatives |= bit
				bp.observedNatives |= bit
			}
			// Recognize observed math.sqrt / math.abs / string.byte / string.sub / pure pcall intrinsics.
			if callee.tag == tagStaticNative {
				nIdx := uint32(callee.bits)
				var ik uint8
				if w.C() == 2 && w.B() == 2 && nIdx != 0 {
					if nIdx == uint32(s.natives.sqrtIdx) {
						ik = ir.IntrinsicSqrt
					} else if nIdx == uint32(s.natives.absIdx) {
						ik = ir.IntrinsicAbs
					}
				}
				if ik == ir.IntrinsicNone && nIdx != 0 {
					if w.C() == 2 && nIdx == uint32(s.natives.strByteIdx) && (w.B() == 2 || w.B() == 3 || w.B() == 0) {
						ik = ir.IntrinsicStrByte
					} else if (w.C() == 2 || w.C() == 0) && nIdx == uint32(s.natives.strSubIdx) && w.B() == 4 {
						ik = ir.IntrinsicStrSub
					}
				}
				if ik != ir.IntrinsicNone {
					if fb.IntrinsicCalls == nil {
						fb.IntrinsicCalls = make(map[int]ir.IntrinsicCall, 4)
					}
					srcIdx := int(cur)
					if foundUV {
						srcIdx = uvIdx
					}
					fb.IntrinsicCalls[pc] = ir.IntrinsicCall{
						Kind:      ik,
						FromLocal: !foundUV,
						SrcIdx:    srcIdx,
					}
					continue
				}
				if (w.C() == 3 || w.C() == 2 || w.C() == 1) && w.B() >= 2 {
					if nIdx != 0 && nIdx == uint32(s.natives.pcallIdx) && int(a+1) < int(bp.maxStack) {
						// Trace a+1 back through OP_MOVE chains to either an invariant upvalue
						// or an invariant pre-loop local slot holding f (since OP_CALL overwrites
						// a+1 with the second return value `v`).
						fCur := a + 1
						fFromUV := false
						fUVIdx := -1
						fAborted := false
						for back := pc - 1; back >= cand.BodyPC; back-- {
							bw := p.Code[back]
							if bw.Op() == bytecode.OP_GETUPVAL && uint8(bw.A()) == fCur {
								uv := bw.B()
								if uv < len(upvalVals) {
									fFromUV = true
									fUVIdx = uv
								} else {
									fAborted = true
								}
								break
							}
							if bw.Op() == bytecode.OP_MOVE && uint8(bw.A()) == fCur {
								fCur = uint8(bw.B())
								continue
							}
							if uint8(bw.A()) == fCur {
								switch bw.Op() {
								case bytecode.OP_SETI, bytecode.OP_SETTABLE, bytecode.OP_SETFIELD,
									bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE, bytecode.OP_EQK, bytecode.OP_EQI,
									bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI,
									bytecode.OP_TEST, bytecode.OP_JMP:
								default:
									fAborted = true
									back = cand.BodyPC - 1
								}
							}
						}
						if !fAborted {
							var target Value
							hasTarget := false
							if fFromUV && fUVIdx >= 0 && fUVIdx < len(upvalVals) {
								target = upvalVals[fUVIdx]
								hasTarget = true
							} else if !fFromUV && regs != nil && int(fCur) < int(bp.maxStack) {
								target = regs[fCur]
								hasTarget = true
							}
							if hasTarget && target.IsClosure() {
								tcl := s.asClosure(target)
								if tcl != nil {
									tbp := s.boundProtoOf(tcl)
									if tbp != nil && tbp.proto != nil && !tbp.isVararg &&
										int(tbp.numParams) <= 3 && w.B()-2 >= int(tbp.numParams) && w.B()-2 <= 3 &&
										ir.CanInlinePurePCallLeafForCall(tbp.proto, w.C()) {
										if fb.IntrinsicCalls == nil {
											fb.IntrinsicCalls = make(map[int]ir.IntrinsicCall, 4)
										}
										srcIdx := int(cur)
										if foundUV {
											srcIdx = uvIdx
										}
										fb.IntrinsicCalls[pc] = ir.IntrinsicCall{
											Kind:        ir.IntrinsicPCall,
											FromLocal:   !foundUV,
											HasTabUp:    hasTabUp,
											SrcIdx:      srcIdx,
											TabUpICSlot: tabUpICSlot,
										}
										if fb.InlineCalls == nil {
											fb.InlineCalls = make(map[int]*ir.InlineTarget, 4)
										}
										it := &ir.InlineTarget{
											ProtoIdx:          tcl.protoIdx,
											Proto:             tbp.proto,
											NumParams:         int(tbp.numParams),
											IsPCall:           true,
											ErrOpenCallerSlot: -1,
										}
										if fFromUV {
											it.FromUpval = true
											it.UpvalIdx = uint8(fUVIdx)
										} else {
											it.FromLocal = true
											it.LocalSlot = fCur
										}
										fb.InlineCalls[pc] = it
										continue
									}
									if tbp != nil && tbp.proto != nil && !tbp.isVararg &&
										int(tbp.numParams) <= 3 && w.B()-2 >= int(tbp.numParams) && w.B()-2 <= 3 &&
										s.natives.errorIdx != 0 {
										if plan, okCE := ir.AnalyzeCondErrPCallLeaf(tbp.proto); okCE {
											uv := s.closureUpval(tcl, plan.ErrUpvalIdx)
											if uv != nil {
												errNative := staticNativeValue(uint32(s.natives.errorIdx))
												errOK := false
												var envNodeSlot int32 = -1
												var keyStrRef uint32
												var keyStrTag uint64
												uvVal := uv.get(s)
												if plan.ErrFromTabUp {
													if uvVal.IsTable() {
														envTbl := s.asTable(uvVal)
														if envTbl != nil && envTbl.hasHash() &&
															envTbl.storageRef != arena.NullRef && !envTbl.storageRef.IsLarge() &&
															plan.ErrKeyIdx >= 0 && plan.ErrKeyIdx < len(tbp.consts) &&
															tbp.consts[plan.ErrKeyIdx].IsString() {
															keyVal := tbp.consts[plan.ErrKeyIdx]
															th := arena.AsSmall[tableHash](s.arena, envTbl.storageRef)
															if th.nodesRef != arena.NullRef {
																nodes := th.nodesSlice(s.arena)
																for ni := range nodes {
																	if nodes[ni].key == keyVal && nodes[ni].val == errNative {
																		envNodeSlot = int32(ni)
																		keyStrRef = uint32(keyVal.bits)
																		keyStrTag = keyVal.tag
																		errOK = true
																		break
																	}
																}
															}
														}
													}
												} else if uvVal == errNative {
													errOK = true
												}
												if errOK {
													openCallerSlot := -1
													if uv.ownerRef != arena.NullRef &&
														plan.ErrUpvalIdx < len(tbp.proto.Upvalues) &&
														tbp.proto.Upvalues[plan.ErrUpvalIdx].InStack != 0 &&
														slices.Contains(bp.proto.Protos, tbp.proto) {
														openCallerSlot = int(tbp.proto.Upvalues[plan.ErrUpvalIdx].Idx)
													}
													if fb.IntrinsicCalls == nil {
														fb.IntrinsicCalls = make(map[int]ir.IntrinsicCall, 4)
													}
													srcIdx := int(cur)
													if foundUV {
														srcIdx = uvIdx
													}
													fb.IntrinsicCalls[pc] = ir.IntrinsicCall{
														Kind:        ir.IntrinsicPCall,
														FromLocal:   !foundUV,
														HasTabUp:    hasTabUp,
														SrcIdx:      srcIdx,
														TabUpICSlot: tabUpICSlot,
													}
													if fb.InlineCalls == nil {
														fb.InlineCalls = make(map[int]*ir.InlineTarget, 4)
													}
													it := &ir.InlineTarget{
														ProtoIdx:          tcl.protoIdx,
														Proto:             tbp.proto,
														NumParams:         int(tbp.numParams),
														IsPCall:           true,
														CondErr:           plan,
														ErrEnvNodeSlot:    envNodeSlot,
														ErrKeyStrRef:      keyStrRef,
														ErrKeyStrTag:      keyStrTag,
														ErrOpenCallerSlot: openCallerSlot,
													}
													if fFromUV {
														it.FromUpval = true
														it.UpvalIdx = uint8(fUVIdx)
													} else {
														it.FromLocal = true
														it.LocalSlot = fCur
													}
													fb.InlineCalls[pc] = it
													continue
												}
											}
										}
									}
								}
							} else if hasTarget && target.tag == tagStaticNative &&
								s.natives.errorIdx != 0 &&
								target == staticNativeValue(uint32(s.natives.errorIdx)) &&
								(w.C() == 1 || w.C() == 2) && (w.B() == 2 || w.B() == 3) {
								if fb.IntrinsicCalls == nil {
									fb.IntrinsicCalls = make(map[int]ir.IntrinsicCall, 4)
								}
								srcIdx := int(cur)
								if foundUV {
									srcIdx = uvIdx
								}
								fb.IntrinsicCalls[pc] = ir.IntrinsicCall{
									Kind:        ir.IntrinsicPCallError,
									FromLocal:   !foundUV,
									HasTabUp:    hasTabUp,
									SrcIdx:      srcIdx,
									TabUpICSlot: tabUpICSlot,
								}
								if fb.InlineCalls == nil {
									fb.InlineCalls = make(map[int]*ir.InlineTarget, 4)
								}
								it := &ir.InlineTarget{
									IsPCall:      true,
									IsPCallError: true,
								}
								if fFromUV {
									it.FromUpval = true
									it.UpvalIdx = uint8(fUVIdx)
								} else {
									it.FromLocal = true
									it.LocalSlot = fCur
								}
								fb.InlineCalls[pc] = it
								continue
							}
						}
					}
				}
			}
			if w.B() == 0 || w.C() == 3 || w.C() == 0 {
				continue
			}
			// Specialize a single-result assert only for an observed
			// upvalue. This is a compilation hint, not a proof of identity.
			// Execution still guards the descriptor and the argument.
			if foundUV && w.C() == 2 && w.B() >= 2 && s.natives.assertIdx != 0 &&
				callee == staticNativeValue(uint32(s.natives.assertIdx)) {
				if fb.AssertCalls == nil {
					fb.AssertCalls = make(map[int]bool)
				}
				fb.AssertCalls[pc] = true
				continue
			}
			if !callee.IsClosure() {
				continue
			}
			ccl := s.asClosure(callee)
			if ccl == nil {
				continue
			}
			cbp := s.boundProtoOf(ccl)
			if cbp == nil || cbp.proto == nil || cbp.isVararg {
				continue
			}
			var uvKinds []ir.CalleeUpvalKind
			if ccl.nUpvals > 0 && ccl.nUpvals <= 2 && ccl.upvalsRef != arena.NullRef {
				uvKinds = make([]ir.CalleeUpvalKind, ccl.nUpvals)
				allOK := true
				for ui := range int(ccl.nUpvals) {
					uv := s.closureUpval(ccl, ui)
					if uv == nil {
						allOK = false
						break
					}
					v := uv.get(s)
					switch {
					case v.IsInt():
						uvKinds[ui] = ir.CalleeUpvalClosedInt
					case uv.ownerRef == arena.NullRef && v.IsTable():
						t := s.asTable(v)
						if t != nil && t.arrKind == arrInt {
							uvKinds[ui] = ir.CalleeUpvalArrInt
						} else if t != nil && t.arrKind == arrFloat {
							uvKinds[ui] = ir.CalleeUpvalArrFloat
						} else if t != nil && t.arrKind == arrGeneric && t.arrLen > 0 {
							chk := int(t.arrLen)
							if chk > 32 {
								chk = 32
							}
							allF := true
							for k := 0; k < chk; k++ {
								if !t.arrValPtr(s.arena, uint64(k)).IsFloat() {
									allF = false
									break
								}
							}
							if allF {
								uvKinds[ui] = ir.CalleeUpvalArrGenericFloat
							} else {
								allOK = false
							}
						} else {
							allOK = false
						}
					default:
						allOK = false
					}
					if !allOK {
						break
					}
				}
				if !allOK {
					uvKinds = nil
				}
			}
			if fb.InlineCalls == nil {
				fb.InlineCalls = make(map[int]*ir.InlineTarget, 4)
			}
			it := &ir.InlineTarget{
				ProtoIdx:   ccl.protoIdx,
				Proto:      cbp.proto,
				NumParams:  int(cbp.numParams),
				FromLocal:  !foundUV,
				LocalSlot:  cur,
				UpvalKinds: uvKinds,
			}
			if foundUV && uvIdx >= 0 {
				it.FromUpval = true
				it.UpvalIdx = uint8(uvIdx)
			}
			fb.InlineCalls[pc] = it
		}
	}

	// 5. Harvest monomorphic small callees (0..2 upvalues, <= 36 ops) at BOTH OP_CALL and
	// OP_TAILCALL sites via OP_SELF IC, OP_GETUPVAL, OP_GETTABUP (icEnvSlot), or live regs[a]
	// for transactional baseline inlining (including depth-2 nested pure sub-calls).
	var isJmpTgt []bool
	for pc := 0; pc < len(p.Code); pc++ {
		w := p.Code[pc]
		if w.Op() == bytecode.OP_JMP {
			tgt := pc + 1 + w.SJ()
			if tgt >= 0 && tgt < len(p.Code) {
				if isJmpTgt == nil {
					isJmpTgt = make([]bool, len(p.Code))
				}
				isJmpTgt[tgt] = true
			}
		}
	}
	for pc := 0; pc < len(p.Code); pc++ {
		if fb.InlineCalls != nil && fb.InlineCalls[pc] != nil {
			continue
		}
		w := p.Code[pc]
		op := w.Op()
		isTail := op == bytecode.OP_TAILCALL
		if op == bytecode.OP_CALL {
			if (w.C() != 1 && w.C() != 2) || w.B() < 1 {
				continue
			}
		} else if isTail {
			if w.K() || w.B() < 1 {
				continue
			}
		} else {
			continue
		}
		a := w.A()
		var (
			mval        Value
			targetShape arena.ObjRef
			icSlot      int32 = -1
			icSlotVal   uint16
			isProto     bool
			icNoMeta    bool
			recvReg     = -1
			altShapes   [3]arena.ObjRef
			altNoMeta   [3]bool
			altCount    int
		)
		for back := pc - 1; back >= 0 && back >= pc-8; back-- {
			if isJmpTgt != nil && isJmpTgt[back+1] {
				break
			}
			bw := p.Code[back]
			bop := bw.Op()
			if bop == bytecode.OP_SELF && bw.A() == a {
				if back < len(bp.icSlots) {
					slot := bp.icSlots[back]
					if slot >= 0 && int(slot) < len(bp.ic) {
						ic := &bp.ic[slot]
						if ic.shapeRef != arena.NullRef {
							targetShape = ic.shapeRef
							icSlot = slot
							icSlotVal = uint16(max(0, ic.slot))
							icNoMeta = ic.noMeta
							recvReg = bw.B()
							if ic.kind == icProtoVal && (ic.noMeta || ic.epoch == s.protoEpoch) {
								mval = ic.val
								isProto = true
								if ic.polyRef != arena.NullRef && ic.polyCount > 0 && mval.IsClosure() {
									p0 := s.asClosure(mval).protoIdx
									poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
									for pi := range int(ic.polyCount) {
										pe := &poly[pi]
										if pe.kind != icProtoVal || pe.shapeRef == arena.NullRef || pe.shapeRef == targetShape {
											continue
										}
										if !pe.noMeta && pe.epoch != s.protoEpoch {
											continue
										}
										if !pe.val.IsClosure() || s.asClosure(pe.val).protoIdx != p0 {
											continue
										}
										dup := false
										for k := range altCount {
											if altShapes[k] == pe.shapeRef {
												dup = true
												break
											}
										}
										if !dup && altCount < len(altShapes) {
											altShapes[altCount] = pe.shapeRef
											altNoMeta[altCount] = pe.noMeta
											altCount++
										}
									}
								}
							} else if ic.kind == icOwnSlot && ic.slot >= 0 && regs != nil && bw.B() < int(bp.maxStack) && regs[bw.B()].IsTable() {
								if t := s.asTable(regs[bw.B()]); t != nil && t.shapeRef == ic.shapeRef && int(ic.slot) < int(t.slotsLen) {
									mval = *t.slotPtr(s.arena, int(ic.slot))
								}
							}
						}
					}
				}
				break
			}
			if bop == bytecode.OP_GETUPVAL && bw.A() == a {
				if bw.B() < len(upvalVals) {
					mval = upvalVals[bw.B()]
				}
				break
			}
			if bop == bytecode.OP_GETTABUP && bw.A() == a {
				if uv := bw.B(); uv < len(upvalVals) && back < len(bp.icSlots) {
					if slot := bp.icSlots[back]; slot >= 0 && int(slot) < len(bp.ic) {
						ic := &bp.ic[slot]
						if v, ok := s.resolveEnvSlotVal(upvalVals[uv], ic); ok {
							mval = v
						}
					}
				}
				break
			}
			if bop == bytecode.OP_CALL || bop == bytecode.OP_TAILCALL || bop == bytecode.OP_JMP ||
				bop == bytecode.OP_FORLOOP || bop == bytecode.OP_FORPREP || bop == bytecode.OP_RETURN0 ||
				bop == bytecode.OP_RETURN1 || bop == bytecode.OP_RETURN || bw.A() == a {
				break
			}
		}
		if !mval.IsClosure() && regs != nil && a < int(bp.maxStack) && regs[a].IsClosure() {
			mval = regs[a]
		}
		if !mval.IsClosure() {
			continue
		}
		ccl := s.asClosure(mval)
		if ccl == nil || ccl.protoIdx == bp.protoIdx {
			continue
		}
		if targetShape == arena.NullRef && regs != nil && w.B() >= 2 && a+1 < int(bp.maxStack) && regs[a+1].IsTable() {
			if rt := s.asTable(regs[a+1]); rt != nil && rt.shapeRef != arena.NullRef {
				targetShape = rt.shapeRef
			}
		}
		sc := s.buildBaselineInlineCallee(ccl, w.B()-1, targetShape, icSlot, icSlotVal, isProto, icNoMeta, regs, recvReg, 0)
		if sc == nil {
			continue
		}
		// Resolve up to 3 polymorphic receiver shapes sharing the same method proto (e.g. TaskControlBlock).
		if altCount > 0 && len(sc.CalleeFieldICs) > 0 && sc.MethodProto != nil {
			cbp := s.boundProtoOf(ccl)
			if cbp != nil && cbp.consts != nil {
				var keptShapes [3]uint32
				var keptCount uint8
				for ai := range altCount {
					ash := arena.AsSmall[Shape](s.arena, altShapes[ai])
					allFound := true
					var foundSlots map[int]uint16
					for fpc, ff := range sc.CalleeFieldICs {
						if fpc >= len(sc.MethodProto.Code) || ff.ShapeRef != sc.ShapeRef {
							continue
						}
						fw := sc.MethodProto.Code[fpc]
						var kIdx int
						if fw.Op() == bytecode.OP_GETFIELD && fw.B() == 0 {
							kIdx = fw.C()
						} else if fw.Op() == bytecode.OP_SETFIELD && fw.A() == 0 {
							kIdx = fw.B()
						} else {
							continue
						}
						if kIdx < 0 || kIdx >= len(cbp.consts) || !cbp.consts[kIdx].IsString() {
							allFound = false
							break
						}
						key := s.asString(cbp.consts[kIdx])
						if key == nil || !key.IsShort() {
							allFound = false
							break
						}
						sl := ash.lookup(s, key)
						if sl < 0 {
							allFound = false
							break
						}
						if foundSlots == nil {
							foundSlots = make(map[int]uint16, 4)
						}
						foundSlots[fpc] = uint16(sl)
					}
					if allFound && len(foundSlots) > 0 {
						idx := keptCount
						keptShapes[idx] = uint32(altShapes[ai])
						for fpc, sl := range foundSlots {
							ff := sc.CalleeFieldICs[fpc]
							ff.AltSlots[idx] = sl
							if !altNoMeta[ai] {
								ff.NoMeta = false
								ff.OwnNilSafe = false
							}
							sc.CalleeFieldICs[fpc] = ff
						}
						keptCount++
					}
				}
				sc.AltShapes = keptShapes
				sc.AltShapeCount = keptCount
			}
		}
		if fb.BaseCallSelf == nil {
			fb.BaseCallSelf = make(map[int]*ir.SelfCall, 4)
		}
		fb.BaseCallSelf[pc] = sc
	}

	// 6. Harvest higher-order OP_SELF + OP_CLOSURE + OP_CALL/TAILCALL callback-loop sites
	// (e.g. `has_some(function(x) return x == y end)` native scan & `each(fn)` pre-closure empty-skip).
	for pc := 0; pc+2 < len(p.Code); pc++ {
		if p.Code[pc].Op() != bytecode.OP_SELF || p.Code[pc+1].Op() != bytecode.OP_CLOSURE {
			continue
		}
		if hof := s.collectHOFCall(bp, pc, isJmpTgt); hof != nil {
			if fb.HOFCalls == nil {
				fb.HOFCalls = make(map[int]*ir.HOFCall, 2)
			}
			fb.HOFCalls[pc] = hof
		}
	}

	if s.jit != nil && s.jit.pgoRecord != nil {
		s.jit.pgoRecord.recordProto(p, fb.ObservedNatives, fb.ArrKinds, fb.UpvalArrs, false, true)
	}
	return fb
}

func (s *State) resolveEnvSlotVal(env Value, ic *ICEntry) (Value, bool) {
	if ic == nil || ic.kind != icEnvSlot || ic.slot < 0 || !env.IsTable() {
		return Value{}, false
	}
	et := s.asTable(env)
	if et == nil || et.self != ic.holderRef || !et.hasHash() ||
		et.storageRef == arena.NullRef || et.storageRef.IsLarge() {
		return Value{}, false
	}
	th := arena.AsSmall[tableHash](s.arena, et.storageRef)
	if th.dictGen != ic.epoch || th.nodesRef == arena.NullRef {
		return Value{}, false
	}
	nodes := th.nodesSlice(s.arena)
	if int(ic.slot) >= len(nodes) {
		return Value{}, false
	}
	return nodes[ic.slot].val, true
}

func (s *State) buildBaselineInlineCallee(
	ccl *Closure,
	nargs int,
	targetShape arena.ObjRef,
	icSlot int32,
	icSlotVal uint16,
	isProto bool,
	icNoMeta bool,
	regs *[256]Value,
	recvReg int,
	depth int,
) *ir.SelfCall {
	if ccl == nil || int(ccl.nUpvals) > dagMaxUpvals {
		return nil
	}
	cbp := s.boundProtoOf(ccl)
	if cbp == nil || cbp.proto == nil || cbp.isVararg ||
		len(cbp.proto.Code) == 0 || len(cbp.proto.Code) > dagMaxCodeLen ||
		int(cbp.numParams) != nargs {
		return nil
	}
	cp := cbp.proto
	var sampleTbl *Table
	if targetShape != arena.NullRef && regs != nil {
		if recvReg >= 0 && recvReg < len(regs) && regs[recvReg].IsTable() {
			if rt := s.asTable(regs[recvReg]); rt != nil && rt.shapeRef == targetShape {
				sampleTbl = rt
			}
		}
		if sampleTbl == nil && regs[0].IsTable() {
			if rt := s.asTable(regs[0]); rt != nil && rt.shapeRef == targetShape {
				sampleTbl = rt
			}
		}
	}
	var tsh *Shape
	if targetShape != arena.NullRef {
		tsh = arena.AsSmall[Shape](s.arena, targetShape)
	}

	// Harvest callee upvalues (needed for depth-2 sub-calls and assert detection).
	var calleeUVs []Value
	if ccl.nUpvals > 0 && ccl.upvalsRef != arena.NullRef {
		calleeUVs = make([]Value, ccl.nUpvals)
		for ui := range int(ccl.nUpvals) {
			if uv := s.closureUpval(ccl, ui); uv != nil {
				calleeUVs[ui] = uv.get(s)
			}
		}
	}

	var cfICs map[int]ir.FieldFeedback
	setCF := func(cpc int, ff ir.FieldFeedback) {
		if cfICs == nil {
			cfICs = make(map[int]ir.FieldFeedback, 4)
		}
		cfICs[cpc] = ff
	}

	for cpc, cw := range cp.Code {
		cop := cw.Op()
		if cop == bytecode.OP_SETFIELD {
			var sh arena.ObjRef
			var matchSlot int32 = -1
			var noMeta, ownNilSafe bool
			if cw.A() == 0 && targetShape != arena.NullRef {
				sh = targetShape
				noMeta = sampleTbl != nil && sampleTbl.metaRef == arena.NullRef
				ownNilSafe = noMeta
			}
			if cpc < len(cbp.icSlots) && cbp.icSlots[cpc] >= 0 && int(cbp.icSlots[cpc]) < len(cbp.ic) {
				cic := &cbp.ic[cbp.icSlots[cpc]]
				if sh != arena.NullRef {
					if cic.kind == icOwnSlot && cic.shapeRef == sh && cic.slot >= 0 {
						matchSlot = cic.slot
						noMeta = cic.noMeta
						ownNilSafe = cic.noMeta || (cic.protoAbsent && cic.epoch == s.protoEpoch)
					} else if cic.polyRef != arena.NullRef {
						poly := (*[4]polyEntry)(s.arena.PtrSmall(cic.polyRef))
						for pi := range int(cic.polyCount) {
							pe := &poly[pi]
							if pe.kind == icOwnSlot && pe.shapeRef == sh && pe.slot >= 0 {
								matchSlot = pe.slot
								noMeta = pe.noMeta
								ownNilSafe = pe.noMeta || (pe.protoAbsent && pe.epoch == s.protoEpoch)
								break
							}
						}
					}
				} else if cic.kind == icOwnSlot && cic.shapeRef != arena.NullRef && cic.slot >= 0 {
					sh = cic.shapeRef
					matchSlot = cic.slot
					noMeta = cic.noMeta
					ownNilSafe = cic.noMeta || (cic.protoAbsent && cic.epoch == s.protoEpoch)
				}
			}
			if matchSlot < 0 && cw.A() == 0 && tsh != nil && cbp.consts != nil {
				kIdx := cw.B()
				if kIdx >= 0 && kIdx < len(cbp.consts) && cbp.consts[kIdx].IsString() {
					if key := s.asString(cbp.consts[kIdx]); key != nil && key.IsShort() {
						matchSlot = tsh.lookup(s, key)
					}
				}
			}
			if sh == arena.NullRef || matchSlot < 0 {
				continue
			}
			setCF(cpc, ir.FieldFeedback{
				ShapeRef:   uint32(sh),
				Slot:       uint16(matchSlot),
				ProtoEpoch: s.protoEpoch,
				NoMeta:     noMeta,
				OwnNilSafe: ownNilSafe,
			})
			continue
		}
		if cop != bytecode.OP_GETFIELD {
			continue
		}
		if cw.B() != 0 {
			if cpc >= len(cbp.icSlots) || cbp.icSlots[cpc] < 0 || int(cbp.icSlots[cpc]) >= len(cbp.ic) {
				continue
			}
			cic := &cbp.ic[cbp.icSlots[cpc]]
			var nodeShape arena.ObjRef
			var nodeSlot int32 = -1
			var nodeNoMeta, nodeProtoAbsent bool
			var nodeEpoch uint64
			var nilShape arena.ObjRef
			var nilNoMeta bool
			inspect := func(kind icKind, sh arena.ObjRef, sl int32, noMeta, protoAbsent bool, epoch uint64, val Value) {
				if sh == arena.NullRef {
					return
				}
				if kind == icOwnSlot && sl >= 0 && nodeShape == arena.NullRef {
					nodeShape = sh
					nodeSlot = sl
					nodeNoMeta = noMeta
					nodeProtoAbsent = protoAbsent
					nodeEpoch = epoch
				} else if kind == icProtoVal && val.IsNil() && nilShape == arena.NullRef && (noMeta || epoch == s.protoEpoch) {
					nilShape = sh
					nilNoMeta = noMeta
				}
			}
			inspect(cic.kind, cic.shapeRef, cic.slot, cic.noMeta, cic.protoAbsent, cic.epoch, cic.val)
			if cic.polyRef != arena.NullRef {
				poly := (*[4]polyEntry)(s.arena.PtrSmall(cic.polyRef))
				for pi := range int(cic.polyCount) {
					pe := &poly[pi]
					inspect(pe.kind, pe.shapeRef, pe.slot, pe.noMeta, pe.protoAbsent, pe.epoch, pe.val)
				}
			}
			if nodeShape == arena.NullRef {
				continue
			}
			ownNilSafe := nodeNoMeta || (nodeProtoAbsent && nodeEpoch == s.protoEpoch)
			noMetaAll := nodeNoMeta
			if nilShape != arena.NullRef {
				noMetaAll = noMetaAll && nilNoMeta
			}
			setCF(cpc, ir.FieldFeedback{
				ShapeRef:    uint32(nodeShape),
				Slot:        uint16(nodeSlot),
				NilShapeRef: uint32(nilShape),
				ProtoEpoch:  s.protoEpoch,
				NoMeta:      noMetaAll,
				OwnNilSafe:  ownNilSafe,
			})
			continue
		}
		// cw.B() == 0: prefer targetShape if provided, else use warmed primary IC shape!
		sh := targetShape
		matchSlot := int32(-1)
		var noMeta, ownNilSafe bool
		if sh != arena.NullRef && sampleTbl != nil && sampleTbl.metaRef == arena.NullRef {
			noMeta = true
			ownNilSafe = true
		}
		if cpc < len(cbp.icSlots) && cbp.icSlots[cpc] >= 0 && int(cbp.icSlots[cpc]) < len(cbp.ic) {
			cic := &cbp.ic[cbp.icSlots[cpc]]
			if sh != arena.NullRef {
				if cic.kind == icOwnSlot && cic.shapeRef == sh && cic.slot >= 0 {
					matchSlot = cic.slot
					noMeta = cic.noMeta
					ownNilSafe = cic.noMeta || (cic.protoAbsent && cic.epoch == s.protoEpoch)
				} else if cic.polyRef != arena.NullRef {
					poly := (*[4]polyEntry)(s.arena.PtrSmall(cic.polyRef))
					for pi := range int(cic.polyCount) {
						pe := &poly[pi]
						if pe.kind == icOwnSlot && pe.shapeRef == sh && pe.slot >= 0 {
							matchSlot = pe.slot
							noMeta = pe.noMeta
							ownNilSafe = pe.noMeta || (pe.protoAbsent && pe.epoch == s.protoEpoch)
							break
						}
					}
				}
			} else if cic.kind == icOwnSlot && cic.shapeRef != arena.NullRef && cic.slot >= 0 {
				sh = cic.shapeRef
				matchSlot = cic.slot
				noMeta = cic.noMeta
				ownNilSafe = cic.noMeta || (cic.protoAbsent && cic.epoch == s.protoEpoch)
			}
		}
		if matchSlot < 0 && sh != arena.NullRef && tsh != nil && cbp.consts != nil {
			kIdx := cw.C()
			if kIdx >= 0 && kIdx < len(cbp.consts) && cbp.consts[kIdx].IsString() {
				if key := s.asString(cbp.consts[kIdx]); key != nil && key.IsShort() {
					matchSlot = tsh.lookup(s, key)
				}
			}
		}
		if sh == arena.NullRef || matchSlot < 0 {
			continue
		}
		cff := ir.FieldFeedback{
			ShapeRef:   uint32(sh),
			Slot:       uint16(matchSlot),
			ProtoEpoch: s.protoEpoch,
			NoMeta:     noMeta,
			OwnNilSafe: ownNilSafe,
		}
		if sampleTbl != nil && sampleTbl.shapeRef == sh && int(matchSlot) < int(sampleTbl.slotsLen) {
			rv := *sampleTbl.slotPtr(s.arena, int(matchSlot))
			switch {
			case rv.IsInt():
				cff.ValKind = ir.FieldInt
			case rv.IsFloat():
				cff.ValKind = ir.FieldFloat
			case rv.IsTable():
				cff.ValKind = ir.FieldTable
				if ft := s.asTable(rv); ft != nil && ft.arrKind != arrEmpty {
					cff.ArrKind = uint8(ft.arrKind)
				}
			}
		}
		setCF(cpc, cff)
	}

	// Pack short-string constants so DAG inliner can emit OP_LOADK / OP_EQK with exact Value bits/tag.
	var constVals []uint64
	if cbp.consts != nil {
		for ci, ck := range cp.Consts {
			if ck.Kind == bytecode.ConstString && ci < len(cbp.consts) && cbp.consts[ci].IsString() {
				if constVals == nil {
					constVals = make([]uint64, len(cp.Consts)*2)
				}
				constVals[ci*2] = cbp.consts[ci].bits
				constVals[ci*2+1] = cbp.consts[ci].tag
			}
		}
	}

	// Harvest depth-2 sub-calls and guarded assert() calls inside cbp (only at depth == 0).
	var subCalls map[int]*ir.SelfCall
	var assertPCs map[int]bool
	if depth == 0 {
		var subJmpTgt []bool
		for cpc, cw := range cp.Code {
			if cw.Op() == bytecode.OP_JMP {
				t := cpc + 1 + cw.SJ()
				if t >= 0 && t < len(cp.Code) {
					if subJmpTgt == nil {
						subJmpTgt = make([]bool, len(cp.Code))
					}
					subJmpTgt[t] = true
				}
			}
		}
		for cpc, cw := range cp.Code {
			cop := cw.Op()
			isTail := cop == bytecode.OP_TAILCALL
			if cop == bytecode.OP_CALL {
				if (cw.C() != 1 && cw.C() != 2) || cw.B() < 1 {
					continue
				}
			} else if isTail {
				if cw.K() || cw.B() < 1 {
					continue
				}
			} else {
				continue
			}
			ca := cw.A()
			var (
				subVal      Value
				subShape    arena.ObjRef
				subICSlot   int32 = -1
				subICSlotV  uint16
				subIsProto  bool
				subNoMeta   bool
				tabUpPC     = -1
				tabUpIC     *ICEntry
			)
			for back := cpc - 1; back >= 0 && back >= cpc-8; back-- {
				if subJmpTgt != nil && subJmpTgt[back+1] {
					break
				}
				bw := cp.Code[back]
				bop := bw.Op()
				if bop == bytecode.OP_SELF && bw.A() == ca {
					if back < len(cbp.icSlots) {
						sl := cbp.icSlots[back]
						if sl >= 0 && int(sl) < len(cbp.ic) {
							sic := &cbp.ic[sl]
							if sic.shapeRef != arena.NullRef && sic.kind == icProtoVal && (sic.noMeta || sic.epoch == s.protoEpoch) {
								subVal = sic.val
								subShape = sic.shapeRef
								subICSlot = sl
								subICSlotV = uint16(max(0, sic.slot))
								subIsProto = true
								subNoMeta = sic.noMeta
							}
						}
					}
					break
				}
				if bop == bytecode.OP_GETUPVAL && bw.A() == ca {
					if bw.B() < len(calleeUVs) {
						subVal = calleeUVs[bw.B()]
					}
					break
				}
				if bop == bytecode.OP_GETTABUP && bw.A() == ca {
					if uv := bw.B(); uv < len(calleeUVs) && back < len(cbp.icSlots) {
						if sl := cbp.icSlots[back]; sl >= 0 && int(sl) < len(cbp.ic) {
							sic := &cbp.ic[sl]
							if v, ok := s.resolveEnvSlotVal(calleeUVs[uv], sic); ok {
								subVal = v
								tabUpPC = back
								tabUpIC = sic
							}
						}
					}
					break
				}
				if bop == bytecode.OP_CALL || bop == bytecode.OP_TAILCALL || bop == bytecode.OP_JMP ||
					bop == bytecode.OP_RETURN0 || bop == bytecode.OP_RETURN1 || bop == bytecode.OP_RETURN || bw.A() == ca {
					break
				}
			}
			if !isTail && cw.C() == 1 && cw.B() >= 2 && s.natives.assertIdx != 0 &&
				subVal == staticNativeValue(uint32(s.natives.assertIdx)) {
				if tabUpPC >= 0 && tabUpIC != nil {
					setCF(tabUpPC, ir.FieldFeedback{
						ShapeRef:   uint32(tabUpIC.holderRef),
						MetaICSlot: tabUpIC.slot,
						ProtoEpoch: tabUpIC.epoch,
					})
				}
				if assertPCs == nil {
					assertPCs = make(map[int]bool, 2)
				}
				assertPCs[cpc] = true
				continue
			}
			if subVal.IsClosure() {
				scl := s.asClosure(subVal)
				if scl != nil && scl.protoIdx != ccl.protoIdx {
					if subSC := s.buildBaselineInlineCallee(scl, cw.B()-1, subShape, subICSlot, subICSlotV, subIsProto, subNoMeta, nil, -1, 1); subSC != nil {
						if subCalls == nil {
							subCalls = make(map[int]*ir.SelfCall, 2)
						}
						subCalls[cpc] = subSC
					}
				}
			}
		}
	}

	return &ir.SelfCall{
		ShapeRef:       uint32(targetShape),
		Slot:           icSlotVal,
		ICSlot:         icSlot,
		IsProtoVal:     isProto,
		NoMeta:         icNoMeta,
		ProtoEpoch:     s.protoEpoch,
		MethodProtoIdx: ccl.protoIdx,
		MethodProto:    cp,
		NumParams:      int(cbp.numParams),
		CalleeFieldICs: cfICs,
		SubCalls:       subCalls,
		AssertCallPCs:  assertPCs,
		ConstVals:      constVals,
	}
}

// matchPureConstReturnClosure reports whether v is a zero-upvalue non-vararg Lua closure
// whose body is a single constant load (`LOADF`/`LOADI`/`LOADK` int/float) + `RETURN1`/`RETURN(2)`.
func (s *State) matchPureConstReturnClosure(v Value) (bits uint64, isFloat bool, ok bool) {
	if !v.IsClosure() {
		return 0, false, false
	}
	cl := s.asClosure(v)
	if cl == nil || int(cl.protoIdx) >= len(s.protos) {
		return 0, false, false
	}
	bp := s.protos[cl.protoIdx]
	if bp == nil || bp.proto == nil {
		return 0, false, false
	}
	p := bp.proto
	if len(p.Upvalues) != 0 || p.IsVararg() || len(p.Code) < 2 {
		return 0, false, false
	}
	w0, w1 := p.Code[0], p.Code[1]
	a := w0.A()
	switch w0.Op() {
	case bytecode.OP_LOADF:
		bits = math.Float64bits(float64(w0.SBx()))
		isFloat = true
	case bytecode.OP_LOADI:
		bits = uint64(w0.SBx())
		isFloat = false
	case bytecode.OP_LOADK:
		bx := w0.Bx()
		if bx >= len(p.Consts) {
			return 0, false, false
		}
		k := p.Consts[bx]
		switch k.Kind {
		case bytecode.ConstFloat:
			bits = math.Float64bits(k.Float)
			isFloat = true
		case bytecode.ConstInt:
			bits = uint64(k.Int)
			isFloat = false
		default:
			return 0, false, false
		}
	default:
		return 0, false, false
	}
	switch w1.Op() {
	case bytecode.OP_RETURN1:
		if w1.A() != a {
			return 0, false, false
		}
	case bytecode.OP_RETURN:
		if w1.A() != a || w1.B() != 2 {
			return 0, false, false
		}
	default:
		return 0, false, false
	}
	return bits, isFloat, true
}

// matchUpvalCounterIncClosure reports whether v is a single-upvalue non-vararg Lua closure
// whose body increments or decrements upvalue[0] by a constant integer (`uv = uv + delta`)
// and returns zero values.
func (s *State) matchUpvalCounterIncClosure(v Value) (delta int64, ok bool) {
	if !v.IsClosure() {
		return 0, false
	}
	cl := s.asClosure(v)
	if cl == nil || int(cl.protoIdx) >= len(s.protos) {
		return 0, false
	}
	bp := s.protos[cl.protoIdx]
	if bp == nil || bp.proto == nil {
		return 0, false
	}
	p := bp.proto
	if len(p.Upvalues) != 1 || p.IsVararg() || len(p.Code) < 4 {
		return 0, false
	}
	w0 := p.Code[0]
	if w0.Op() != bytecode.OP_GETUPVAL || w0.B() != 0 {
		return 0, false
	}
	r := w0.A()
	w1 := p.Code[1]
	if w1.B() != r {
		return 0, false
	}
	rd := w1.A()
	idx := 2
	switch w1.Op() {
	case bytecode.OP_ADDI:
		delta = int64(w1.SC())
		if idx < len(p.Code) && p.Code[idx].Op() == bytecode.OP_MMBINI {
			idx++
		}
	case bytecode.OP_ADDK:
		kc := w1.C()
		if kc >= len(p.Consts) || p.Consts[kc].Kind != bytecode.ConstInt {
			return 0, false
		}
		delta = p.Consts[kc].Int
		if idx < len(p.Code) && p.Code[idx].Op() == bytecode.OP_MMBINK {
			idx++
		}
	default:
		return 0, false
	}
	if idx+1 >= len(p.Code) {
		return 0, false
	}
	wSet := p.Code[idx]
	if wSet.Op() != bytecode.OP_SETUPVAL || wSet.A() != rd || wSet.B() != 0 {
		return 0, false
	}
	wRet := p.Code[idx+1]
	switch wRet.Op() {
	case bytecode.OP_RETURN0:
	case bytecode.OP_RETURN:
		if wRet.B() != 1 {
			return 0, false
		}
	default:
		return 0, false
	}
	return delta, true
}

// bpHasMetaNewIndexLeaf reports whether bp has any warmed icMetaNewIndex entry
// referencing a pure upvalue-counter increment closure eligible for Tier-2 inlining.
func (s *State) bpHasMetaNewIndexLeaf(bp *boundProto) bool {
	if bp == nil || bp.proto == nil || len(bp.icSlots) == 0 || len(bp.ic) == 0 {
		return false
	}
	for pc, slot := range bp.icSlots {
		if slot < 0 || int(slot) >= len(bp.ic) || pc >= len(bp.proto.Code) {
			continue
		}
		if bp.proto.Code[pc].Op() != bytecode.OP_SETFIELD {
			continue
		}
		ic := &bp.ic[slot]
		if ic.kind == icMetaNewIndex && ic.shapeRef != arena.NullRef && ic.epoch == s.protoEpoch && ic.val.IsClosure() {
			if _, ok := s.matchUpvalCounterIncClosure(ic.val); ok {
				return true
			}
		}
	}
	return false
}

// bpHasMetaIndexLeaf reports whether bp has any warmed icMetaIndex entry (primary or poly)
// referencing a pure constant-return closure eligible for Tier-2 inlining.
func (s *State) bpHasMetaIndexLeaf(bp *boundProto) bool {
	if bp == nil || bp.proto == nil || len(bp.icSlots) == 0 || len(bp.ic) == 0 {
		return false
	}
	for pc, slot := range bp.icSlots {
		if slot < 0 || int(slot) >= len(bp.ic) || pc >= len(bp.proto.Code) {
			continue
		}
		if bp.proto.Code[pc].Op() != bytecode.OP_GETFIELD {
			continue
		}
		ic := &bp.ic[slot]
		if ic.kind == icMetaIndex && ic.shapeRef != arena.NullRef && ic.epoch == s.protoEpoch && ic.val.IsClosure() {
			if _, _, ok := s.matchPureConstReturnClosure(ic.val); ok {
				return true
			}
		}
		if ic.polyRef != arena.NullRef && ic.polyCount > 0 {
			poly := (*[4]polyEntry)(s.arena.PtrSmall(ic.polyRef))
			for pi := range int(ic.polyCount) {
				pe := &poly[pi]
				if pe.kind == icMetaIndex && pe.shapeRef != arena.NullRef && pe.epoch == s.protoEpoch && pe.val.IsClosure() {
					if _, _, ok := s.matchPureConstReturnClosure(pe.val); ok {
						return true
					}
				}
			}
		}
	}
	return false
}

// hasUnwarmedEligibleLoopIC reports whether any candidate loop in bp that is
// free of unconditional Tier-2 blockers (NEWTABLE/CLOSURE/CONCAT) still has an
// unwarmed field or SELF inline cache entry.
func hasUnwarmedEligibleLoopIC(bp *boundProto) bool {
	if bp == nil || bp.proto == nil || len(bp.icSlots) == 0 || len(bp.ic) == 0 {
		return false
	}
	code := bp.proto.Code
	for _, c := range ir.DiscoverLoops(bp.proto) {
		blocked := false
		unwarmed := false
		for pc := c.BodyPC; pc < c.EndPC && pc < len(code); pc++ {
			switch code[pc].Op() {
			case bytecode.OP_NEWTABLE, bytecode.OP_CLOSURE, bytecode.OP_CONCAT:
				blocked = true
			case bytecode.OP_GETFIELD, bytecode.OP_SETFIELD, bytecode.OP_SELF:
				if pc < len(bp.icSlots) {
					if slot := bp.icSlots[pc]; slot >= 0 && int(slot) < len(bp.ic) && bp.ic[slot].kind == icEmpty {
						unwarmed = true
					}
				}
			}
			if blocked {
				break
			}
		}
		if !blocked && unwarmed {
			return true
		}
	}
	return false
}

// jitNativeHintThreshold is the number of cold OP_CALL hits on an unbaked
// runtime-resolved static builtin required before paying for a Tier-2 compile
// or recompile (~180 us compile vs ~80 ns fast intrinsic reenter).
const jitNativeHintThreshold = 64

// feedbackQuickSig computes a zero-allocation FNV-1a signature over the live feedback
// inputs consumed by collectJITFeedback and tier2HasEffect. When a prior Tier-2 check
// yielded no effect and the signature is unchanged, maybeUpgradeTier2 skips feedback
// collection and SSA optimization entirely.
func feedbackQuickSig(s *State, cl *Closure, bp *boundProto, regs *[256]Value, algFlags ir.AlgFlags) uint64 {
	const (
		fnvOffset = uint64(14695981039346656037)
		fnvPrime  = uint64(1099511628211)
	)
	h := fnvOffset
	mix := func(v uint64) {
		h ^= v
		h *= fnvPrime
	}
	mix(uint64(algFlags))
	if bp == nil {
		return h
	}
	mix(uint64(bp.observedNatives))
	if bp.nativeCallHits >= jitNativeHintThreshold {
		mix(1)
	} else {
		mix(0)
	}
	mix(uint64(len(bp.ic)))
	for i := range bp.ic {
		ic := &bp.ic[i]
		mix(uint64(ic.kind) | (uint64(ic.polyCount) << 8) | (uint64(uint32(ic.shapeRef)) << 16))
		if ic.kind != icEmpty {
			mix(uint64(uint32(ic.slot)) | (uint64(ic.val.tag) << 32))
			if ic.noMeta {
				mix(1 << 40)
			}
			if ic.protoAbsent {
				mix(1 << 41)
			}
			if ic.epoch == s.protoEpoch {
				mix(1 << 42)
			}
			if ic.polyRef != arena.NullRef {
				mix(1 << 43)
			}
			mix(ic.val.bits)
		}
	}
	if regs != nil {
		n := min(int(bp.maxStack), len(regs))
		for r := range n {
			v := regs[r]
			switch {
			case v.IsTable():
				t := s.asTable(v)
				if t == nil {
					continue
				}
				var flags uint64
				if t.arrLen > 0 {
					flags |= 1
				}
				if t.arrLen <= 256 {
					flags |= 2
				}
				if t.metaRef != arena.NullRef {
					flags |= 4
				}
				mix(uint64(r) | (1 << 16) | (uint64(t.arrKind) << 20) | (flags << 24) | (uint64(t.shapeRef) << 32))
				if t.shapeRef != arena.NullRef && t.slotsLen > 0 {
					sn := min(int(t.slotsLen), 8)
					mix(uint64(t.slotsLen))
					for si := range sn {
						sv := *t.slotPtr(s.arena, si)
						mix(uint64(si) | (sv.tag << 8))
						if sv.IsTable() {
							if ft := s.asTable(sv); ft != nil {
								mix(uint64(ft.arrKind) | (uint64(ft.shapeRef) << 32))
							}
						}
					}
				}
				if t.arrKind == arrGeneric && t.arrLen > 0 && t.arrLen <= 256 && t.arrRef != arena.NullRef {
					elems := arena.SliceFast[Value](s.arena, t.arrRef, 0, int(t.arrLen))
					mix(elems[0].tag)
					if elems[0].IsTable() {
						if et := s.asTable(elems[0]); et != nil {
							mix(uint64(et.shapeRef))
						}
					}
					last := elems[len(elems)-1]
					mix(last.tag)
					if last.IsTable() {
						if et := s.asTable(last); et != nil {
							mix(uint64(et.shapeRef))
						}
					}
				}
			case v.IsClosure():
				if ccl := s.asClosure(v); ccl != nil {
					var nu uint64
					if ccl.nUpvals == 0 {
						nu = 1
					}
					mix(uint64(r) | (2 << 16) | (nu << 20) | (uint64(ccl.protoIdx) << 32))
				}
			}
		}
	}
	if cl != nil {
		mix(uint64(cl.nUpvals))
		for i := range int(cl.nUpvals) {
			uv := s.closureUpval(cl, i)
			if uv == nil {
				continue
			}
			v := uv.get(s)
			if v.IsTable() {
				if t := s.asTable(v); t != nil {
					var flags uint64
					if t.arrLen > 0 {
						flags |= 1
					}
					if t.arrLen <= 256 {
						flags |= 2
					}
					if t.metaRef != arena.NullRef {
						flags |= 4
					}
					mix(uint64(i) | (3 << 16) | (uint64(t.arrKind) << 20) | (flags << 24) | (uint64(t.shapeRef) << 32))
				}
			}
		}
	}
	return h
}

// tier2HasEffect reports whether compiling bp with feedback fb produces any Tier-2
// optimization (optimized loop region, inlined baseline leaf self-call, assert fast path,
// or hot runtime-resolved static-native call hint) and whether any SSA loop region was optimized.
func tier2HasEffect(bp *boundProto, fb *ir.Feedback, algFlags ir.AlgFlags) (hasEffect, hasOptLoops, hasR6 bool) {
	hasLoop := true
	if bp != nil && bp.proto != nil {
		hasLoop = protoHasLoop(bp.proto)
	}
	return tier2HasEffectWithLoop(bp, fb, algFlags, hasLoop)
}

func tier2HasEffectWithLoop(bp *boundProto, fb *ir.Feedback, algFlags ir.AlgFlags, hasLoop bool) (hasEffect, hasOptLoops, hasR6 bool) {
	if fb == nil || bp == nil || bp.proto == nil {
		return false, false, false
	}
	if (fb.ObservedNatives != 0 && bp.nativeCallHits >= jitNativeHintThreshold) || len(fb.AssertCalls) > 0 || len(fb.HOFCalls) > 0 {
		hasEffect = true
	}
	if !hasEffect {
		for pc, sc := range fb.BaseCallSelf {
			if pc < len(bp.proto.Code) {
				w := bp.proto.Code[pc]
				if baselineLeafPlanFitsCall(analyzeBaselineLeafMethod(sc), w.B(), w.C(), w.Op() == bytecode.OP_TAILCALL) {
					hasEffect = true
					break
				}
			}
		}
	}
	if !hasLoop || (hasEffect && len(fb.ArrKinds) == 0 && len(fb.UpvalArrs) == 0) {
		return hasEffect, false, false
	}
	numGPR, numFP := 6, 12
	if runtime.GOARCH == "arm64" {
		numGPR, numFP = 12, 16
	}
	regs := ir.OptimizeProto(bp.proto, fb, numGPR, numFP, 32)
	fb.HasPreOpt = true
	fb.PreOptRegs = regs
	hasOptLoops = len(regs) > 0
	if algFlags&ir.AlgEnabled != 0 && algFlags&ir.AlgR6DeadStore != 0 && algFlags&ir.AlgDryRun == 0 {
		for _, reg := range regs {
			if ir.IsR6DeadStore(reg) {
				hasR6 = true
				break
			}
		}
	}
	return hasEffect || hasOptLoops, hasOptLoops, hasR6
}
