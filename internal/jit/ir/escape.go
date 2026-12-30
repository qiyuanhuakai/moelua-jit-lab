package ir

import (
	"maps"
	"math"

	"github.com/yuchanns/moelua/bytecode"
)

// virtKey identifies a constant string field or constant 1-based integer key on a virtual table.
type virtKey struct {
	isInt bool
	idx   int
	name  string
}

func virtFieldKey(p *bytecode.Proto, kIdx int) (virtKey, bool) {
	if kIdx < 0 || kIdx >= len(p.Consts) {
		return virtKey{}, false
	}
	k := p.Consts[kIdx]
	if k.Kind != bytecode.ConstString {
		return virtKey{}, false
	}
	return virtKey{name: k.Str}, true
}

func virtIntKey(idx int) (virtKey, bool) {
	if idx < 1 {
		return virtKey{}, false
	}
	return virtKey{isInt: true, idx: idx}, true
}

type virtObj struct {
	id         int
	newPC      int
	defBlkPC   int // start PC of the basic block that created this object (for multi-block safety)
	escaped    bool
	mutatedSub bool // true if mutated outside creation block (conservatively rejected)
	fields     map[virtKey]Type
}

type virtCtorTemplate struct {
	proto  *bytecode.Proto
	target *InlineTarget
	keys   []virtKey // definitely written keys on the returned fresh table
}

type virtReaderTemplate struct {
	proto     *bytecode.Proto
	target    *InlineTarget
	argObjIDs []int // -1 for scalar arg, >=0 for virtual object id
	retSlot   uint8
}

// virtState holds the proven intra-iteration escape-analysis & scalar-replacement plan
// for a single LoopRegion. When non-nil, every tracked NEWTABLE / pure-ctor call is
// completely scalarized to SSA values with zero heap/arena allocations.
// virtObjField identifies a specific scalar field on a specific virtual object.
type virtObjField struct {
	oid int
	key virtKey
}

type virtState struct {
	objs           []*virtObj
	pcNewObj       map[int]int                  // NEWTABLE or pure-ctor OP_CALL pc -> objID
	pcReadObj      map[int]int                  // GETFIELD / GETI pc -> objID
	pcWriteObj     map[int]int                  // SETFIELD / SETI / SETLIST pc -> objID
	pcMoveSrcObj   map[int]int                  // MOVE pc -> objID (when moving a virtual ref)
	pcMoveKillVirt map[int]bool                 // MOVE pc overwrites a slot that held a virtual ref with scalar
	pcCtor         map[int]*virtCtorTemplate    // OP_CALL pc -> pure virtual constructor
	pcReader       map[int]*virtReaderTemplate  // OP_CALL pc -> pure scalar reader over virtual arg(s)
	pcSkip         map[int]bool                 // pc fully handled by SRA (e.g. NEWTABLE, SETLIST)
	virtSlots      map[uint8]bool               // slots that exclusively hold virtual object refs
	allRefSlots    map[uint8]bool               // slots that ever hold a virtual object ref
	crossFields    map[virtObjField]bool        // fields read in a different block than creation block
	fieldVarIdx    map[virtObjField]int         // synthetic LoopVar index for cross-block fields
	curBlkStartPC  int
	// Live lowering state during lowerBlock:
	curSlotObj map[uint8]int
	curObjVals map[int]map[virtKey]ValID
	// Snapshot of (curSlotObj, curObjVals) at end of each block (keyed by block end PC -> succ PC)
	exitSlotObj map[int]map[uint8]int
	exitObjVals map[int]map[int]map[virtKey]ValID
}

// isVirtCtorCall reports whether proto is a 0-upvalue straight-line Lua function
// that constructs a single fresh table, populates it solely via constant-key
// scalar writes (SETFIELD/SETI/SETLIST), and returns it via RETURN1.
func matchVirtCtor(tgt *InlineTarget) (*virtCtorTemplate, bool) {
	if tgt == nil || tgt.Proto == nil || len(tgt.Proto.Upvalues) != 0 || tgt.Proto.IsVararg() {
		return nil, false
	}
	lp := tgt.Proto
	if lp.NumParams > 6 || len(lp.Code) < 3 || len(lp.Code) > 32 {
		return nil, false
	}
	// Require single straight-line block ending in RETURN1 returning the table slot.
	code := lp.Code
	retPC := len(code) - 1
	if code[retPC].Op() == bytecode.OP_RETURN0 && retPC > 0 {
		retPC--
	}
	if code[retPC].Op() != bytecode.OP_RETURN1 {
		return nil, false
	}
	newCount := 0
	retSlot := uint8(code[retPC].A())
	slotIsTbl := make(map[uint8]bool, 4)
	keys := make([]virtKey, 0, 4)
	keySeen := make(map[virtKey]bool, 4)
	addKey := func(k virtKey) {
		if !keySeen[k] {
			keySeen[k] = true
			keys = append(keys, k)
		}
	}
	for pc := 0; pc < retPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_NEWTABLE:
			if pc+1 >= retPC || code[pc+1].Op() != bytecode.OP_EXTRAARG {
				return nil, false
			}
			if newCount > 0 {
				return nil, false
			}
			newCount++
			slotIsTbl[a] = true
			pc++ // skip EXTRAARG
		case bytecode.OP_MOVE:
			src := uint8(w.B())
			if slotIsTbl[src] {
				slotIsTbl[a] = true
			} else {
				delete(slotIsTbl, a)
			}
		case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			delete(slotIsTbl, a)
		case bytecode.OP_LOADK:
			k := lp.Consts[w.Bx()]
			if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat && k.Kind != bytecode.ConstTrue && k.Kind != bytecode.ConstFalse {
				return nil, false
			}
			delete(slotIsTbl, a)
		case bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK,
			bytecode.OP_IDIVK, bytecode.OP_MODK, bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT,
			bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI:
			if slotIsTbl[uint8(w.B())] {
				return nil, false
			}
			delete(slotIsTbl, a)
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV,
			bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			if slotIsTbl[uint8(w.B())] || slotIsTbl[uint8(w.C())] {
				return nil, false
			}
			delete(slotIsTbl, a)
		case bytecode.OP_SETFIELD:
			if !slotIsTbl[a] {
				return nil, false
			}
			if !w.K() && slotIsTbl[uint8(w.C())] {
				return nil, false
			}
			fk, ok := virtFieldKey(lp, w.B())
			if !ok {
				return nil, false
			}
			if w.K() {
				ck := lp.Consts[w.C()]
				if ck.Kind != bytecode.ConstInt && ck.Kind != bytecode.ConstFloat && ck.Kind != bytecode.ConstTrue && ck.Kind != bytecode.ConstFalse {
					return nil, false
				}
			}
			addKey(fk)
		case bytecode.OP_SETI:
			if !slotIsTbl[a] {
				return nil, false
			}
			if !w.K() && slotIsTbl[uint8(w.C())] {
				return nil, false
			}
			ik, ok := virtIntKey(w.B())
			if !ok {
				return nil, false
			}
			if w.K() {
				ck := lp.Consts[w.C()]
				if ck.Kind != bytecode.ConstInt && ck.Kind != bytecode.ConstFloat && ck.Kind != bytecode.ConstTrue && ck.Kind != bytecode.ConstFalse {
					return nil, false
				}
			}
			addKey(ik)
		case bytecode.OP_SETLIST:
			if !slotIsTbl[a] || w.K() || w.VB() == 0 {
				return nil, false
			}
			cnt := w.VB()
			for j := 1; j <= cnt; j++ {
				if slotIsTbl[a+uint8(j)] {
					return nil, false
				}
				ik, ok := virtIntKey(j)
				if !ok {
					return nil, false
				}
				addKey(ik)
			}
		default:
			return nil, false
		}
	}
	if newCount != 1 || !slotIsTbl[retSlot] || len(keys) == 0 {
		return nil, false
	}
	return &virtCtorTemplate{proto: lp, target: tgt, keys: keys}, true
}

// matchVirtReader reports whether proto is a 0-upvalue straight-line Lua function
// taking one or more virtual table arguments (indicated by argObjIDs[i] >= 0),
// reading only definitely-written fields/indices of those arguments without escaping
// them, and returning a pure scalar result via RETURN1.
func matchVirtReader(tgt *InlineTarget, argObjIDs []int, defKeys map[int]map[virtKey]bool) (*virtReaderTemplate, bool) {
	if tgt == nil || tgt.Proto == nil || len(tgt.Proto.Upvalues) != 0 || tgt.Proto.IsVararg() {
		return nil, false
	}
	lp := tgt.Proto
	if len(argObjIDs) != int(lp.NumParams) || len(lp.Code) < 2 || len(lp.Code) > 32 {
		return nil, false
	}
	code := lp.Code
	retPC := len(code) - 1
	if code[retPC].Op() == bytecode.OP_RETURN0 && retPC > 0 {
		retPC--
	}
	if code[retPC].Op() != bytecode.OP_RETURN1 {
		return nil, false
	}
	retSlot := uint8(code[retPC].A())
	slotObj := make(map[uint8]int, len(argObjIDs))
	for i, oid := range argObjIDs {
		if oid >= 0 {
			slotObj[uint8(i)] = oid
		}
	}
	if len(slotObj) == 0 {
		return nil, false
	}
	isVirt := func(s uint8) bool { _, ok := slotObj[s]; return ok }
	for pc := 0; pc < retPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			src := uint8(w.B())
			if oid, ok := slotObj[src]; ok {
				slotObj[a] = oid
			} else {
				delete(slotObj, a)
			}
		case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			delete(slotObj, a)
		case bytecode.OP_LOADK:
			k := lp.Consts[w.Bx()]
			if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat && k.Kind != bytecode.ConstTrue && k.Kind != bytecode.ConstFalse {
				return nil, false
			}
			delete(slotObj, a)
		case bytecode.OP_GETFIELD:
			oid, ok := slotObj[uint8(w.B())]
			if !ok {
				return nil, false
			}
			fk, okK := virtFieldKey(lp, w.C())
			if !okK || !defKeys[oid][fk] {
				return nil, false
			}
			delete(slotObj, a)
		case bytecode.OP_GETI:
			oid, ok := slotObj[uint8(w.B())]
			if !ok {
				return nil, false
			}
			ik, okK := virtIntKey(w.C())
			if !okK || !defKeys[oid][ik] {
				return nil, false
			}
			delete(slotObj, a)
		case bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK,
			bytecode.OP_IDIVK, bytecode.OP_MODK, bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT,
			bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI:
			if isVirt(uint8(w.B())) {
				return nil, false
			}
			delete(slotObj, a)
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV,
			bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			if isVirt(uint8(w.B())) || isVirt(uint8(w.C())) {
				return nil, false
			}
			delete(slotObj, a)
		default:
			return nil, false
		}
	}
	if isVirt(retSlot) {
		return nil, false
	}
	cpArgs := make([]int, len(argObjIDs))
	copy(cpArgs, argObjIDs)
	return &virtReaderTemplate{proto: lp, target: tgt, argObjIDs: cpArgs, retSlot: retSlot}, true
}

// analyzeVirtualTables runs intra-iteration escape analysis and builds a scalar-replacement
// plan for loop-local tables (and pure inlined constructors / readers).
// Returns (nil, true) quickly when the loop contains no NEWTABLE or pure constructor call.
// Returns (nil, false) when a table allocation exists but escapes or cannot be proven safe.
func (b *loopBuilder) analyzeVirtualTables() (*virtState, bool) {
	if b.cand.Inner != nil || b.cand.InnerWhile != nil {
		// Keep nested loops conservative unless no NEWTABLE exists.
		for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
			if b.code[pc].Op() == bytecode.OP_NEWTABLE {
				return nil, false
			}
		}
		return nil, true
	}

	hasCandidate := false
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		op := b.code[pc].Op()
		if op == bytecode.OP_NEWTABLE {
			hasCandidate = true
			break
		}
		if op == bytecode.OP_CALL && b.fb != nil {
			if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil {
				if _, okC := matchVirtCtor(tgt); okC {
					hasCandidate = true
					break
				}
			}
		}
	}
	if !hasCandidate {
		return nil, true
	}

	vs := &virtState{
		pcNewObj:       make(map[int]int, 4),
		pcReadObj:      make(map[int]int, 8),
		pcWriteObj:     make(map[int]int, 8),
		pcMoveSrcObj:   make(map[int]int, 4),
		pcMoveKillVirt: make(map[int]bool, 4),
		pcCtor:         make(map[int]*virtCtorTemplate, 4),
		pcReader:       make(map[int]*virtReaderTemplate, 4),
		pcSkip:         make(map[int]bool, 8),
		virtSlots:      make(map[uint8]bool, 8),
		allRefSlots:    make(map[uint8]bool, 8),
		crossFields:    make(map[virtObjField]bool, 4),
		fieldVarIdx:    make(map[virtObjField]int, 4),
		exitSlotObj:    make(map[int]map[uint8]int, 4),
		exitObjVals:    make(map[int]map[int]map[virtKey]ValID, 4),
	}

	blockStarts := b.findBlockStarts()
	blkStartSet := make(map[int]bool, len(blockStarts))
	for _, s := range blockStarts {
		blkStartSet[s] = true
	}

	type pcState struct {
		slotObj map[uint8]int
		defKeys map[int]map[virtKey]bool
	}
	cloneState := func(s *pcState) *pcState {
		ns := &pcState{
			slotObj: make(map[uint8]int, len(s.slotObj)),
			defKeys: make(map[int]map[virtKey]bool, len(s.defKeys)),
		}
		maps.Copy(ns.slotObj, s.slotObj)
		for oid, ks := range s.defKeys {
			nks := make(map[virtKey]bool, len(ks))
			maps.Copy(nks, ks)
			ns.defKeys[oid] = nks
		}
		return ns
	}
	inStates := make(map[int]*pcState, len(blockStarts))
	inStates[b.cand.BodyPC] = &pcState{
		slotObj: make(map[uint8]int),
		defKeys: make(map[int]map[virtKey]bool),
	}

	escapeSlot := func(st *pcState, s uint8) bool {
		if _, ok := st.slotObj[s]; ok {
			return true
		}
		return false
	}
	nonVirtWritten := make(map[uint8]bool, 8)
	isSlotLiveOut := func(s uint8) bool {
		if b.p.MaxStackSize > 64 {
			return true
		}
		if b.liveOut[s] {
			return true
		}
		return b.hasLiveInfo && s < 64 && ((b.exitLiveMask>>s)&1) != 0
	}
	mergeInto := func(targetPC int, out *pcState) bool {
		if targetPC >= b.cand.ExitPC || targetPC == b.cand.EndPC {
			// Check no virtual object escapes via live-out registers at loop exit.
			for s := range out.slotObj {
				if isSlotLiveOut(s) {
					return false
				}
			}
			return true
		}
		prev, seen := inStates[targetPC]
		if !seen {
			inStates[targetPC] = cloneState(out)
			return true
		}
		// Require exact agreement for any virtual slot live across a join.
		for s, oid := range prev.slotObj {
			if outID, ok := out.slotObj[s]; !ok || outID != oid {
				return false
			}
		}
		for s, oid := range out.slotObj {
			if prevID, ok := prev.slotObj[s]; !ok || prevID != oid {
				return false
			}
		}
		// Intersect definitely-defined keys.
		for oid, pks := range prev.defKeys {
			oks := out.defKeys[oid]
			for k := range pks {
				if !oks[k] {
					delete(pks, k)
				}
			}
		}
		return true
	}

	// Process basic blocks in forward PC order (all non-backedge jumps are forward).
	for bi, startPC := range blockStarts {
		endPC := b.cand.EndPC
		if bi+1 < len(blockStarts) {
			endPC = blockStarts[bi+1]
		}
		st, reachable := inStates[startPC]
		if !reachable {
			continue
		}
		st = cloneState(st)
		// Remember which objects were already alive entering this block (to forbid mutating them inside branches).
		entryObjs := make(map[int]bool, len(st.slotObj))
		for _, oid := range st.slotObj {
			entryObjs[oid] = true
		}

		for pc := startPC; pc < endPC; pc++ {
			w := b.code[pc]
			op := w.Op()
			if isMMBinOp(op) {
				continue
			}
			a := uint8(w.A())
			switch op {
			case bytecode.OP_NEWTABLE:
				if pc+1 >= b.cand.EndPC || b.code[pc+1].Op() != bytecode.OP_EXTRAARG {
					return nil, false
				}
				id := len(vs.objs)
				obj := &virtObj{
					id:       id,
					newPC:    pc,
					defBlkPC: startPC,
					fields:   make(map[virtKey]Type, 4),
				}
				vs.objs = append(vs.objs, obj)
				vs.pcNewObj[pc] = id
				vs.pcSkip[pc] = true
				vs.pcSkip[pc+1] = true
				vs.allRefSlots[a] = true
				st.slotObj[a] = id
				st.defKeys[id] = make(map[virtKey]bool, 4)
				pc++ // skip EXTRAARG

			case bytecode.OP_MOVE:
				src := uint8(w.B())
				if oid, ok := st.slotObj[src]; ok {
					vs.pcMoveSrcObj[pc] = oid
					vs.pcSkip[pc] = true
					vs.allRefSlots[a] = true
					st.slotObj[a] = oid
				} else {
					if _, wasVirt := st.slotObj[a]; wasVirt {
						vs.pcMoveKillVirt[pc] = true
						delete(st.slotObj, a)
					}
					nonVirtWritten[a] = true
				}

			case bytecode.OP_SETFIELD:
				if oid, ok := st.slotObj[a]; ok {
					// Reject storing a virtual object into another virtual object.
					if !w.K() && escapeSlot(st, uint8(w.C())) {
						return nil, false
					}
					fk, okK := virtFieldKey(b.p, w.B())
					if !okK {
						return nil, false
					}
					if w.K() {
						ck := b.p.Consts[w.C()]
						if ck.Kind != bytecode.ConstInt && ck.Kind != bytecode.ConstFloat && ck.Kind != bytecode.ConstTrue && ck.Kind != bytecode.ConstFalse {
							return nil, false
						}
					}
					if entryObjs[oid] {
						// Mutating an object across block boundaries requires full phi merging; reject cleanly.
						return nil, false
					}
					st.defKeys[oid][fk] = true
					vs.pcWriteObj[pc] = oid
					vs.pcSkip[pc] = true
				} else {
					// Non-virtual receiver: storing a virtual value into it escapes that virtual object!
					if !w.K() && escapeSlot(st, uint8(w.C())) {
						return nil, false
					}
				}

			case bytecode.OP_SETI:
				if oid, ok := st.slotObj[a]; ok {
					if !w.K() && escapeSlot(st, uint8(w.C())) {
						return nil, false
					}
					ik, okK := virtIntKey(w.B())
					if !okK {
						return nil, false
					}
					if w.K() {
						ck := b.p.Consts[w.C()]
						if ck.Kind != bytecode.ConstInt && ck.Kind != bytecode.ConstFloat && ck.Kind != bytecode.ConstTrue && ck.Kind != bytecode.ConstFalse {
							return nil, false
						}
					}
					if entryObjs[oid] {
						return nil, false
					}
					st.defKeys[oid][ik] = true
					vs.pcWriteObj[pc] = oid
					vs.pcSkip[pc] = true
				} else {
					if !w.K() && escapeSlot(st, uint8(w.C())) {
						return nil, false
					}
				}

			case bytecode.OP_SETLIST:
				oid, ok := st.slotObj[a]
				if !ok || w.K() || w.VB() == 0 {
					return nil, false
				}
				if entryObjs[oid] {
					return nil, false
				}
				cnt := w.VB()
				for j := 1; j <= cnt; j++ {
					if escapeSlot(st, a+uint8(j)) {
						return nil, false
					}
					ik, okK := virtIntKey(j)
					if !okK {
						return nil, false
					}
					st.defKeys[oid][ik] = true
				}
				vs.pcWriteObj[pc] = oid
				vs.pcSkip[pc] = true

			case bytecode.OP_GETFIELD:
				src := uint8(w.B())
				if oid, ok := st.slotObj[src]; ok {
					fk, okK := virtFieldKey(b.p, w.C())
					if !okK || !st.defKeys[oid][fk] {
						return nil, false
					}
					vs.pcReadObj[pc] = oid
					vs.pcSkip[pc] = true
					if vs.objs[oid].defBlkPC != startPC {
						vs.crossFields[virtObjField{oid: oid, key: fk}] = true
					}
					delete(st.slotObj, a)
					nonVirtWritten[a] = true
				} else {
					delete(st.slotObj, a)
					nonVirtWritten[a] = true
				}

			case bytecode.OP_GETI:
				src := uint8(w.B())
				if oid, ok := st.slotObj[src]; ok {
					ik, okK := virtIntKey(w.C())
					if !okK || !st.defKeys[oid][ik] {
						return nil, false
					}
					vs.pcReadObj[pc] = oid
					vs.pcSkip[pc] = true
					if vs.objs[oid].defBlkPC != startPC {
						vs.crossFields[virtObjField{oid: oid, key: ik}] = true
					}
					delete(st.slotObj, a)
					nonVirtWritten[a] = true
				} else {
					delete(st.slotObj, a)
					nonVirtWritten[a] = true
				}

			case bytecode.OP_CALL:
				bArg, cArg := w.B(), w.C()
				if bArg < 1 {
					return nil, false
				}
				nargs := bArg - 1
				// Check if callee slot itself is virtual (impossible to call without metatable).
				if escapeSlot(st, a) {
					return nil, false
				}
				anyVirtArg := false
				argObjIDs := make([]int, nargs)
				for i := 0; i < nargs; i++ {
					if oid, ok := st.slotObj[a+1+uint8(i)]; ok {
						anyVirtArg = true
						argObjIDs[i] = oid
					} else {
						argObjIDs[i] = -1
					}
				}
				if b.fb != nil {
					if tgt, ok := b.fb.InlineCalls[pc]; ok && tgt != nil && nargs == tgt.NumParams {
						if cArg == 2 && !anyVirtArg {
							if ct, okC := matchVirtCtor(tgt); okC {
								if tgt.FromLocal && b.written[tgt.LocalSlot] {
									return nil, false
								}
								id := len(vs.objs)
								obj := &virtObj{
									id:       id,
									newPC:    pc,
									defBlkPC: startPC,
									fields:   make(map[virtKey]Type, len(ct.keys)),
								}
								vs.objs = append(vs.objs, obj)
								vs.pcNewObj[pc] = id
								vs.pcCtor[pc] = ct
								vs.pcSkip[pc] = true
								vs.allRefSlots[a] = true
								st.slotObj[a] = id
								ks := make(map[virtKey]bool, len(ct.keys))
								for _, k := range ct.keys {
									ks[k] = true
								}
								st.defKeys[id] = ks
								continue
							}
						}
						if cArg == 2 && anyVirtArg {
							if rt, okR := matchVirtReader(tgt, argObjIDs, st.defKeys); okR {
								if tgt.FromLocal && b.written[tgt.LocalSlot] {
									return nil, false
								}
								for _, oid := range argObjIDs {
									if oid >= 0 && vs.objs[oid].defBlkPC != startPC {
										return nil, false
									}
								}
								vs.pcReader[pc] = rt
								vs.pcSkip[pc] = true
								delete(st.slotObj, a)
								nonVirtWritten[a] = true
								continue
							}
						}
					}
				}
				if anyVirtArg {
					return nil, false
				}
				if cArg >= 2 {
					for k := 0; k < cArg-1; k++ {
						delete(st.slotObj, a+uint8(k))
						nonVirtWritten[a+uint8(k)] = true
					}
				}

			case bytecode.OP_SETTABLE:
				if escapeSlot(st, a) || escapeSlot(st, uint8(w.B())) || (!w.K() && escapeSlot(st, uint8(w.C()))) {
					return nil, false
				}
			case bytecode.OP_GETTABLE:
				if escapeSlot(st, uint8(w.B())) || escapeSlot(st, uint8(w.C())) {
					return nil, false
				}
				delete(st.slotObj, a)
				nonVirtWritten[a] = true
			case bytecode.OP_SELF:
				if escapeSlot(st, uint8(w.B())) || (!w.K() && escapeSlot(st, uint8(w.C()))) {
					return nil, false
				}
				delete(st.slotObj, a)
				delete(st.slotObj, a+1)
				nonVirtWritten[a] = true
				nonVirtWritten[a+1] = true
			case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
				bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE, bytecode.OP_LFALSESKIP, bytecode.OP_GETUPVAL:
				delete(st.slotObj, a)
				nonVirtWritten[a] = true
				if op == bytecode.OP_LFALSESKIP {
					if !mergeInto(pc+2, st) {
						return nil, false
					}
					pc++
				}
			case bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
				bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK,
				bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK,
				bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT:
				if escapeSlot(st, uint8(w.B())) {
					return nil, false
				}
				delete(st.slotObj, a)
				nonVirtWritten[a] = true
			case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV,
				bytecode.OP_IDIV, bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR,
				bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
				if escapeSlot(st, uint8(w.B())) || escapeSlot(st, uint8(w.C())) {
					return nil, false
				}
				delete(st.slotObj, a)
				nonVirtWritten[a] = true
			case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
				if escapeSlot(st, a) || escapeSlot(st, uint8(w.B())) {
					return nil, false
				}
				jmp := b.code[pc+1]
				if !mergeInto(pc+2, st) || !mergeInto(pc+2+jmp.SJ(), st) {
					return nil, false
				}
				pc++
			case bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI,
				bytecode.OP_GTI, bytecode.OP_GEI, bytecode.OP_TEST:
				if escapeSlot(st, a) {
					return nil, false
				}
				jmp := b.code[pc+1]
				if !mergeInto(pc+2, st) || !mergeInto(pc+2+jmp.SJ(), st) {
					return nil, false
				}
				pc++
			case bytecode.OP_JMP:
				if !mergeInto(pc+1+w.SJ(), st) {
					return nil, false
				}
			case bytecode.OP_CLOSE:
				if !b.isDeadClosePlaceholder(pc) {
					// Check no live-out virtual slot at exit.
					for s := range st.slotObj {
						if isSlotLiveOut(s) {
							return nil, false
						}
					}
					if pc+1 < b.cand.EndPC && b.code[pc+1].Op() == bytecode.OP_JMP {
						pc++
					}
				}
			default:
				return nil, false
			}
		}
		// Fallthrough edge from endPC-1 (if not unconditional terminator).
		if endPC > startPC {
			lastOp := b.code[endPC-1].Op()
			if lastOp != bytecode.OP_JMP && lastOp != bytecode.OP_CLOSE {
				if !mergeInto(endPC, st) {
					return nil, false
				}
			}
		}
	}

	if len(vs.objs) == 0 {
		return nil, true
	}
	for s := range vs.allRefSlots {
		if isSlotLiveOut(s) {
			return nil, false
		}
		if !nonVirtWritten[s] {
			vs.virtSlots[s] = true
		}
	}
	return vs, true
}

// propagateVirtTypes runs one pass over [BodyPC, EndPC) propagating scalar types through
// virtual table writes/reads, pure constructors, and pure virtual-arg readers.
func (b *loopBuilder) propagateVirtTypes() bool {
	if b.virt == nil {
		return false
	}
	vs := b.virt
	changed := false
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		op := w.Op()
		a := uint8(w.A())
		if oid, ok := vs.pcWriteObj[pc]; ok {
			obj := vs.objs[oid]
			switch op {
			case bytecode.OP_SETFIELD:
				fk, okK := virtFieldKey(b.p, w.B())
				if !okK {
					continue
				}
				vt := b.rhsType(w)
				if vt != TUnknown && obj.fields[fk] != vt {
					obj.fields[fk] = mergeScalarType(obj.fields[fk], vt)
					changed = true
				}
			case bytecode.OP_SETI:
				ik, okK := virtIntKey(w.B())
				if !okK {
					continue
				}
				vt := b.rhsType(w)
				if vt != TUnknown && obj.fields[ik] != vt {
					obj.fields[ik] = mergeScalarType(obj.fields[ik], vt)
					changed = true
				}
			case bytecode.OP_SETLIST:
				cnt := w.VB()
				for j := 1; j <= cnt; j++ {
					ik, okK := virtIntKey(j)
					if !okK {
						continue
					}
					vt := b.slotType[a+uint8(j)]
					if vt != TUnknown && obj.fields[ik] != vt {
						obj.fields[ik] = mergeScalarType(obj.fields[ik], vt)
						changed = true
					}
				}
			}
			continue
		}
		if oid, ok := vs.pcReadObj[pc]; ok {
			obj := vs.objs[oid]
			var k virtKey
			var okK bool
			if op == bytecode.OP_GETFIELD {
				k, okK = virtFieldKey(b.p, w.C())
			} else {
				k, okK = virtIntKey(w.C())
			}
			if okK {
				if ft := obj.fields[k]; ft != TUnknown && b.mergeSlotType(a, ft) {
					changed = true
				}
			}
			continue
		}
		if ct, ok := vs.pcCtor[pc]; ok {
			oid := vs.pcNewObj[pc]
			obj := vs.objs[oid]
			argTypes := make([]Type, int(ct.proto.NumParams))
			for i := 0; i < int(ct.proto.NumParams); i++ {
				argTypes[i] = b.slotType[a+1+uint8(i)]
			}
			if inferVirtCtorFields(ct.proto, argTypes, obj.fields) {
				changed = true
			}
			continue
		}
		if rt, ok := vs.pcReader[pc]; ok {
			argTypes := make([]Type, len(rt.argObjIDs))
			argFields := make([]map[virtKey]Type, len(rt.argObjIDs))
			for i, oid := range rt.argObjIDs {
				if oid >= 0 {
					argFields[i] = vs.objs[oid].fields
				} else {
					argTypes[i] = b.slotType[a+1+uint8(i)]
				}
			}
			if retT := inferVirtReaderType(rt.proto, argTypes, argFields, rt.retSlot); retT != TUnknown && b.mergeSlotType(a, retT) {
				changed = true
			}
		}
	}
	return changed
}

func mergeScalarType(cur, next Type) Type {
	if cur == TUnknown {
		return next
	}
	if cur == next {
		return cur
	}
	if (cur == TInt && next == TFloat) || (cur == TFloat && next == TInt) {
		return TFloat
	}
	return cur
}

func inferVirtCtorFields(lp *bytecode.Proto, argTypes []Type, out map[virtKey]Type) bool {
	changed := false
	st := make(map[uint8]Type, lp.MaxStackSize)
	for i, t := range argTypes {
		st[uint8(i)] = t
	}
	code := lp.Code
	retPC := len(code) - 1
	if code[retPC].Op() == bytecode.OP_RETURN0 && retPC > 0 {
		retPC--
	}
	constT := func(kIdx int) Type {
		if kIdx < 0 || kIdx >= len(lp.Consts) {
			return TUnknown
		}
		switch lp.Consts[kIdx].Kind {
		case bytecode.ConstInt:
			return TInt
		case bytecode.ConstFloat:
			return TFloat
		case bytecode.ConstTrue, bytecode.ConstFalse:
			return TBool
		}
		return TUnknown
	}
	for pc := 0; pc < retPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_NEWTABLE:
			pc++
		case bytecode.OP_MOVE:
			st[a] = st[uint8(w.B())]
		case bytecode.OP_LOADI:
			st[a] = TInt
		case bytecode.OP_LOADF:
			st[a] = TFloat
		case bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			st[a] = TBool
		case bytecode.OP_LOADK:
			st[a] = constT(w.Bx())
		case bytecode.OP_DIV, bytecode.OP_DIVK:
			st[a] = TFloat
		case bytecode.OP_ADDI, bytecode.OP_UNM:
			st[a] = st[uint8(w.B())]
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_IDIVK, bytecode.OP_MODK:
			st[a] = combineNumType(st[uint8(w.B())], constT(w.C()))
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_IDIV, bytecode.OP_MOD:
			st[a] = combineNumType(st[uint8(w.B())], st[uint8(w.C())])
		case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR,
			bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_BNOT:
			st[a] = TInt
		case bytecode.OP_NOT:
			st[a] = TBool
		case bytecode.OP_SETFIELD:
			if fk, ok := virtFieldKey(lp, w.B()); ok {
				vt := st[uint8(w.C())]
				if w.K() {
					vt = constT(w.C())
				}
				if vt != TUnknown && out[fk] != vt {
					out[fk] = mergeScalarType(out[fk], vt)
					changed = true
				}
			}
		case bytecode.OP_SETI:
			if ik, ok := virtIntKey(w.B()); ok {
				vt := st[uint8(w.C())]
				if w.K() {
					vt = constT(w.C())
				}
				if vt != TUnknown && out[ik] != vt {
					out[ik] = mergeScalarType(out[ik], vt)
					changed = true
				}
			}
		case bytecode.OP_SETLIST:
			cnt := w.VB()
			for j := 1; j <= cnt; j++ {
				if ik, ok := virtIntKey(j); ok {
					vt := st[a+uint8(j)]
					if vt != TUnknown && out[ik] != vt {
						out[ik] = mergeScalarType(out[ik], vt)
						changed = true
					}
				}
			}
		}
	}
	return changed
}

func inferVirtReaderType(lp *bytecode.Proto, argTypes []Type, argFields []map[virtKey]Type, retSlot uint8) Type {
	st := make(map[uint8]Type, lp.MaxStackSize)
	sf := make(map[uint8]map[virtKey]Type, len(argFields))
	for i := range argTypes {
		if argFields[i] != nil {
			sf[uint8(i)] = argFields[i]
		} else {
			st[uint8(i)] = argTypes[i]
		}
	}
	code := lp.Code
	retPC := len(code) - 1
	if code[retPC].Op() == bytecode.OP_RETURN0 && retPC > 0 {
		retPC--
	}
	constT := func(kIdx int) Type {
		if kIdx < 0 || kIdx >= len(lp.Consts) {
			return TUnknown
		}
		switch lp.Consts[kIdx].Kind {
		case bytecode.ConstInt:
			return TInt
		case bytecode.ConstFloat:
			return TFloat
		case bytecode.ConstTrue, bytecode.ConstFalse:
			return TBool
		}
		return TUnknown
	}
	for pc := 0; pc < retPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			src := uint8(w.B())
			if fm, ok := sf[src]; ok {
				sf[a] = fm
				delete(st, a)
			} else {
				st[a] = st[src]
				delete(sf, a)
			}
		case bytecode.OP_LOADI:
			st[a] = TInt
		case bytecode.OP_LOADF:
			st[a] = TFloat
		case bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			st[a] = TBool
		case bytecode.OP_LOADK:
			st[a] = constT(w.Bx())
		case bytecode.OP_GETFIELD:
			if fm, ok := sf[uint8(w.B())]; ok {
				if fk, okK := virtFieldKey(lp, w.C()); okK {
					st[a] = fm[fk]
				}
			}
		case bytecode.OP_GETI:
			if fm, ok := sf[uint8(w.B())]; ok {
				if ik, okK := virtIntKey(w.C()); okK {
					st[a] = fm[ik]
				}
			}
		case bytecode.OP_DIV, bytecode.OP_DIVK:
			st[a] = TFloat
		case bytecode.OP_ADDI, bytecode.OP_UNM:
			st[a] = st[uint8(w.B())]
		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_IDIVK, bytecode.OP_MODK:
			st[a] = combineNumType(st[uint8(w.B())], constT(w.C()))
		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_IDIV, bytecode.OP_MOD:
			st[a] = combineNumType(st[uint8(w.B())], st[uint8(w.C())])
		case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR,
			bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK, bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_BNOT:
			st[a] = TInt
		case bytecode.OP_NOT:
			st[a] = TBool
		}
	}
	return st[retSlot]
}

// allocVirtCrossBlockVars creates synthetic ZeroInit scalar LoopVars for any virtual
// object field that is read in a basic block other than the block that created the object.
func (b *loopBuilder) allocVirtCrossBlockVars() bool {
	if b.virt == nil || len(b.virt.crossFields) == 0 {
		return true
	}
	for vf := range b.virt.crossFields {
		ft := b.virt.objs[vf.oid].fields[vf.key]
		if ft != TInt && ft != TFloat && ft != TBool {
			return false
		}
		var initVal ValID
		switch ft {
		case TInt:
			initVal = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: 0})
		case TFloat:
			initVal = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: 0})
		case TBool:
			initVal = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0})
		}
		vi := len(b.reg.Vars)
		b.reg.Vars = append(b.reg.Vars, LoopVar{
			Type:      ft,
			InitVal:   initVal,
			LiveOut:   false,
			Written:   true,
			ZeroInit:  true,
			Synthetic: true,
		})
		b.virt.fieldVarIdx[vf] = vi
	}
	return true
}

// lowerVirtInst lowers a virtualized bytecode instruction in lowerBlock.
// Returns (handled, ok).
func (b *loopBuilder) lowerVirtInst(blk *Block, w bytecode.Instruction, pc int) (bool, bool) {
	vs := b.virt
	if vs == nil {
		return false, true
	}
	op := w.Op()
	a := uint8(w.A())

	if op == bytecode.OP_NEWTABLE && vs.pcSkip[pc] {
		oid := vs.pcNewObj[pc]
		vs.curSlotObj[a] = oid
		vs.curObjVals[oid] = make(map[virtKey]ValID, 4)
		b.reg.VirtElimCount++
		return true, true
	}
	if op == bytecode.OP_EXTRAARG && vs.pcSkip[pc] {
		return true, true
	}
	if op == bytecode.OP_MOVE {
		if oid, ok := vs.pcMoveSrcObj[pc]; ok {
			vs.curSlotObj[a] = oid
			return true, true
		}
		if vs.pcMoveKillVirt[pc] {
			delete(vs.curSlotObj, a)
		}
		return false, true
	}
	if oid, ok := vs.pcWriteObj[pc]; ok {
		vals := vs.curObjVals[oid]
		if vals == nil {
			return true, false
		}
		switch op {
		case bytecode.OP_SETFIELD:
			fk, okK := virtFieldKey(b.p, w.B())
			if !okK {
				return true, false
			}
			v, okV := b.readVirtRHS(blk, w, pc)
			if !okV {
				return true, false
			}
			vals[fk] = v
			if vi, okL := vs.fieldVarIdx[virtObjField{oid: oid, key: fk}]; okL {
				lv := b.reg.Vars[vi]
				cv, okC := b.coerceVal(blk, v, lv.Type, pc)
				if !okC {
					return true, false
				}
				b.emitBody(blk, Inst{Op: OpSetVar, Type: lv.Type, AuxIdx: int32(vi), Args: [3]ValID{cv, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				vals[fk] = cv
			}
			b.reg.VirtFieldOpsElim++
			return true, true
		case bytecode.OP_SETI:
			ik, okK := virtIntKey(w.B())
			if !okK {
				return true, false
			}
			v, okV := b.readVirtRHS(blk, w, pc)
			if !okV {
				return true, false
			}
			vals[ik] = v
			if vi, okL := vs.fieldVarIdx[virtObjField{oid: oid, key: ik}]; okL {
				lv := b.reg.Vars[vi]
				cv, okC := b.coerceVal(blk, v, lv.Type, pc)
				if !okC {
					return true, false
				}
				b.emitBody(blk, Inst{Op: OpSetVar, Type: lv.Type, AuxIdx: int32(vi), Args: [3]ValID{cv, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				vals[ik] = cv
			}
			b.reg.VirtFieldOpsElim++
			return true, true
		case bytecode.OP_SETLIST:
			cnt := w.VB()
			for j := 1; j <= cnt; j++ {
				ik, okK := virtIntKey(j)
				if !okK {
					return true, false
				}
				v, okV := b.readSlot(blk, a+uint8(j), TUnknown, pc)
				if !okV {
					return true, false
				}
				vals[ik] = v
				if vi, okL := vs.fieldVarIdx[virtObjField{oid: oid, key: ik}]; okL {
					lv := b.reg.Vars[vi]
					cv, okC := b.coerceVal(blk, v, lv.Type, pc)
					if !okC {
						return true, false
					}
					b.emitBody(blk, Inst{Op: OpSetVar, Type: lv.Type, AuxIdx: int32(vi), Args: [3]ValID{cv, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
					vals[ik] = cv
				}
				b.reg.VirtFieldOpsElim++
			}
			return true, true
		}
		return true, false
	}
	if oid, ok := vs.pcReadObj[pc]; ok {
		var k virtKey
		var okK bool
		if op == bytecode.OP_GETFIELD {
			k, okK = virtFieldKey(b.p, w.C())
		} else {
			k, okK = virtIntKey(w.C())
		}
		if !okK {
			return true, false
		}
		var v ValID
		if vs.objs[oid].defBlkPC != vs.curBlkStartPC {
			vi, okL := vs.fieldVarIdx[virtObjField{oid: oid, key: k}]
			if !okL {
				return true, false
			}
			v = b.emitBody(blk, Inst{Op: OpGetVar, Type: b.reg.Vars[vi].Type, AuxIdx: int32(vi), DeoptPC: pc})
		} else {
			vals := vs.curObjVals[oid]
			if vals == nil {
				return true, false
			}
			var okV bool
			v, okV = vals[k]
			if !okV {
				return true, false
			}
		}
		delete(vs.curSlotObj, a)
		b.writeSlot(blk, a, v, pc)
		b.reg.VirtFieldOpsElim++
		return true, true
	}
	if ct, ok := vs.pcCtor[pc]; ok {
		if !b.emitVirtCalleeGuard(ct.target, a, pc) {
			return true, false
		}
		oid := vs.pcNewObj[pc]
		args := make([]ValID, int(ct.proto.NumParams))
		for i := 0; i < int(ct.proto.NumParams); i++ {
			v, okV := b.readSlot(blk, a+1+uint8(i), TUnknown, pc)
			if !okV {
				return true, false
			}
			args[i] = v
		}
		vals, okI := b.inlineVirtProto(blk, ct.proto, args, nil, pc)
		if !okI {
			return true, false
		}
		for k, v := range vals {
			if vi, okL := vs.fieldVarIdx[virtObjField{oid: oid, key: k}]; okL {
				lv := b.reg.Vars[vi]
				cv, okC := b.coerceVal(blk, v, lv.Type, pc)
				if !okC {
					return true, false
				}
				b.emitBody(blk, Inst{Op: OpSetVar, Type: lv.Type, AuxIdx: int32(vi), Args: [3]ValID{cv, NoVal, NoVal}, NumArgs: 1, DeoptPC: pc})
				vals[k] = cv
			}
		}
		vs.curSlotObj[a] = oid
		vs.curObjVals[oid] = vals
		b.reg.VirtElimCount++
		b.reg.VirtCtorInlines++
		return true, true
	}
	if rt, ok := vs.pcReader[pc]; ok {
		if !b.emitVirtCalleeGuard(rt.target, a, pc) {
			return true, false
		}
		args := make([]ValID, len(rt.argObjIDs))
		argFields := make([]map[virtKey]ValID, len(rt.argObjIDs))
		for i, oid := range rt.argObjIDs {
			if oid >= 0 {
				vals := vs.curObjVals[oid]
				if vals == nil {
					return true, false
				}
				argFields[i] = vals
			} else {
				v, okV := b.readSlot(blk, a+1+uint8(i), TUnknown, pc)
				if !okV {
					return true, false
				}
				args[i] = v
			}
		}
		res, okI := b.inlineVirtReaderProto(blk, rt.proto, args, argFields, rt.retSlot, pc)
		if !okI {
			return true, false
		}
		delete(vs.curSlotObj, a)
		b.writeSlot(blk, a, res, pc)
		b.reg.VirtReaderInlines++
		return true, true
	}
	return false, true
}

func (b *loopBuilder) emitVirtCalleeGuard(tgt *InlineTarget, callSlot uint8, pc int) bool {
	slot := callSlot
	if tgt.FromLocal {
		if b.written[tgt.LocalSlot] {
			return false
		}
		slot = tgt.LocalSlot
	} else if b.written[callSlot] {
		return false
	}
	ck := calleeKey{fromLocal: true, idx: int(slot), protoIdx: tgt.ProtoIdx}
	if _, exists := b.calleeVal[ck]; exists {
		return true
	}
	cv := b.emitPreRaw(Inst{
		Op:       OpGuardCalleePro,
		Type:     TInt,
		Slot:     slot,
		UpvalIdx: -1,
		AuxU32:   tgt.ProtoIdx,
		DeoptPC:  pc,
	})
	b.calleeVal[ck] = cv
	return true
}

func (b *loopBuilder) readVirtRHS(blk *Block, w bytecode.Instruction, pc int) (ValID, bool) {
	if w.K() {
		k := b.p.Consts[w.C()]
		switch k.Kind {
		case bytecode.ConstInt:
			return b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int}), true
		case bytecode.ConstFloat:
			return b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)}), true
		case bytecode.ConstTrue:
			return b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 1}), true
		case bytecode.ConstFalse:
			return b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0}), true
		}
		return NoVal, false
	}
	return b.readSlot(blk, uint8(w.C()), TUnknown, pc)
}

func (b *loopBuilder) inlineVirtProto(blk *Block, lp *bytecode.Proto, args []ValID, argFields []map[virtKey]ValID, callPC int) (map[virtKey]ValID, bool) {
	curSlots := make(map[uint8]ValID, lp.MaxStackSize)
	for i, v := range args {
		if v != NoVal {
			curSlots[uint8(i)] = v
		}
	}
	code := lp.Code
	retPC := len(code) - 1
	if code[retPC].Op() == bytecode.OP_RETURN0 && retPC > 0 {
		retPC--
	}
	out := make(map[virtKey]ValID, 4)
	emitConst := func(kIdx int) (ValID, bool) {
		if kIdx < 0 || kIdx >= len(lp.Consts) {
			return NoVal, false
		}
		k := lp.Consts[kIdx]
		switch k.Kind {
		case bytecode.ConstInt:
			return b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int}), true
		case bytecode.ConstFloat:
			return b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)}), true
		case bytecode.ConstTrue:
			return b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 1}), true
		case bytecode.ConstFalse:
			return b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0}), true
		}
		return NoVal, false
	}
	for pc := 0; pc < retPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_NEWTABLE:
			pc++
		case bytecode.OP_MOVE:
			if v, ok := curSlots[uint8(w.B())]; ok {
				curSlots[a] = v
			}
		case bytecode.OP_LOADI:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SBx()), DeoptPC: callPC})
		case bytecode.OP_LOADF:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: callPC})
		case bytecode.OP_LOADTRUE:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 1, DeoptPC: callPC})
		case bytecode.OP_LOADFALSE:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: callPC})
		case bytecode.OP_LOADK:
			v, ok := emitConst(w.Bx())
			if !ok {
				return nil, false
			}
			curSlots[a] = v
		case bytecode.OP_SETFIELD:
			fk, okK := virtFieldKey(lp, w.B())
			if !okK {
				return nil, false
			}
			var v ValID
			var okV bool
			if w.K() {
				v, okV = emitConst(w.C())
			} else {
				v, okV = curSlots[uint8(w.C())]
			}
			if !okV {
				return nil, false
			}
			out[fk] = v
		case bytecode.OP_SETI:
			ik, okK := virtIntKey(w.B())
			if !okK {
				return nil, false
			}
			var v ValID
			var okV bool
			if w.K() {
				v, okV = emitConst(w.C())
			} else {
				v, okV = curSlots[uint8(w.C())]
			}
			if !okV {
				return nil, false
			}
			out[ik] = v
		case bytecode.OP_SETLIST:
			cnt := w.VB()
			for j := 1; j <= cnt; j++ {
				ik, okK := virtIntKey(j)
				if !okK {
					return nil, false
				}
				v, okV := curSlots[a+uint8(j)]
				if !okV {
					return nil, false
				}
				out[ik] = v
			}
		default:
			res, ok := b.emitVirtScalarOp(blk, curSlots, lp, w, callPC)
			if !ok {
				return nil, false
			}
			curSlots[a] = res
		}
	}
	return out, true
}

func (b *loopBuilder) inlineVirtReaderProto(blk *Block, lp *bytecode.Proto, args []ValID, argFields []map[virtKey]ValID, retSlot uint8, callPC int) (ValID, bool) {
	curSlots := make(map[uint8]ValID, lp.MaxStackSize)
	curFields := make(map[uint8]map[virtKey]ValID, len(argFields))
	for i := range args {
		if argFields[i] != nil {
			curFields[uint8(i)] = argFields[i]
		} else {
			curSlots[uint8(i)] = args[i]
		}
	}
	code := lp.Code
	retPC := len(code) - 1
	if code[retPC].Op() == bytecode.OP_RETURN0 && retPC > 0 {
		retPC--
	}
	emitConst := func(kIdx int) (ValID, bool) {
		if kIdx < 0 || kIdx >= len(lp.Consts) {
			return NoVal, false
		}
		k := lp.Consts[kIdx]
		switch k.Kind {
		case bytecode.ConstInt:
			return b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int}), true
		case bytecode.ConstFloat:
			return b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)}), true
		case bytecode.ConstTrue:
			return b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 1}), true
		case bytecode.ConstFalse:
			return b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: 0}), true
		}
		return NoVal, false
	}
	for pc := 0; pc < retPC; pc++ {
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		a := uint8(w.A())
		switch op {
		case bytecode.OP_MOVE:
			src := uint8(w.B())
			if fm, ok := curFields[src]; ok {
				curFields[a] = fm
				delete(curSlots, a)
			} else if v, ok := curSlots[src]; ok {
				curSlots[a] = v
				delete(curFields, a)
			} else {
				return NoVal, false
			}
		case bytecode.OP_LOADI:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SBx()), DeoptPC: callPC})
		case bytecode.OP_LOADF:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(w.SBx())), DeoptPC: callPC})
		case bytecode.OP_LOADTRUE:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 1, DeoptPC: callPC})
		case bytecode.OP_LOADFALSE:
			curSlots[a] = b.emitBody(blk, Inst{Op: OpConstBool, Type: TBool, ImmI: 0, DeoptPC: callPC})
		case bytecode.OP_LOADK:
			v, ok := emitConst(w.Bx())
			if !ok {
				return NoVal, false
			}
			curSlots[a] = v
		case bytecode.OP_GETFIELD:
			fm, ok := curFields[uint8(w.B())]
			if !ok {
				return NoVal, false
			}
			fk, okK := virtFieldKey(lp, w.C())
			if !okK {
				return NoVal, false
			}
			v, okV := fm[fk]
			if !okV {
				return NoVal, false
			}
			curSlots[a] = v
			delete(curFields, a)
		case bytecode.OP_GETI:
			fm, ok := curFields[uint8(w.B())]
			if !ok {
				return NoVal, false
			}
			ik, okK := virtIntKey(w.C())
			if !okK {
				return NoVal, false
			}
			v, okV := fm[ik]
			if !okV {
				return NoVal, false
			}
			curSlots[a] = v
			delete(curFields, a)
		default:
			res, ok := b.emitVirtScalarOp(blk, curSlots, lp, w, callPC)
			if !ok {
				return NoVal, false
			}
			curSlots[a] = res
		}
	}
	v, ok := curSlots[retSlot]
	return v, ok
}

func (b *loopBuilder) emitVirtScalarOp(blk *Block, curSlots map[uint8]ValID, lp *bytecode.Proto, w bytecode.Instruction, callPC int) (ValID, bool) {
	op := w.Op()
	switch op {
	case bytecode.OP_ADDI:
		v, ok := curSlots[uint8(w.B())]
		if !ok {
			return NoVal, false
		}
		sc := int64(w.SC())
		vt := b.valType(v)
		if vt == TInt {
			return b.emitBody(blk, Inst{Op: OpAddIImm, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, ImmI: sc, DeoptPC: callPC}), true
		}
		if vt == TFloat {
			kc := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(float64(sc))})
			b.markIntConstFloat(kc)
			return b.emitBody(blk, Inst{Op: OpAddF, Type: TFloat, Args: [3]ValID{v, kc, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
		}
	case bytecode.OP_UNM:
		v, ok := curSlots[uint8(w.B())]
		if !ok {
			return NoVal, false
		}
		vt := b.valType(v)
		if vt == TInt {
			return b.emitBody(blk, Inst{Op: OpNegI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC}), true
		}
		if vt == TFloat {
			return b.emitBody(blk, Inst{Op: OpNegF, Type: TFloat, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC}), true
		}
	case bytecode.OP_BNOT:
		v, ok := curSlots[uint8(w.B())]
		if !ok || b.valType(v) != TInt {
			return NoVal, false
		}
		return b.emitBody(blk, Inst{Op: OpBNotI, Type: TInt, Args: [3]ValID{v, NoVal, NoVal}, NumArgs: 1, DeoptPC: callPC}), true
	case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK:
		lv, ok := curSlots[uint8(w.B())]
		if !ok {
			return NoVal, false
		}
		k := lp.Consts[w.C()]
		if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat {
			return NoVal, false
		}
		lt := b.valType(lv)
		if lt != TInt && lt != TFloat {
			return NoVal, false
		}
		isF := op == bytecode.OP_DIVK || k.Kind == bytecode.ConstFloat || lt == TFloat
		if isF {
			lf, ok1 := b.coerceVal(blk, lv, TFloat, callPC)
			if !ok1 {
				return NoVal, false
			}
			kf := k.Float
			if k.Kind == bytecode.ConstInt {
				kf = float64(k.Int)
			}
			rf := b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(kf)})
			if k.Kind == bytecode.ConstInt {
				b.markIntConstFloat(rf)
			}
			return b.emitBody(blk, Inst{Op: mapArithFOp(op), Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
		}
		rf := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
		return b.emitBody(blk, Inst{Op: mapArithIOp(op), Type: TInt, Args: [3]ValID{lv, rf, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
	case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV, bytecode.OP_IDIV, bytecode.OP_MOD:
		lv, ok1 := curSlots[uint8(w.B())]
		rv, ok2 := curSlots[uint8(w.C())]
		if !ok1 || !ok2 {
			return NoVal, false
		}
		lt, rt := b.valType(lv), b.valType(rv)
		if (lt != TInt && lt != TFloat) || (rt != TInt && rt != TFloat) {
			return NoVal, false
		}
		isF := op == bytecode.OP_DIV || lt == TFloat || rt == TFloat
		if isF {
			lf, okL := b.coerceVal(blk, lv, TFloat, callPC)
			rf, okR := b.coerceVal(blk, rv, TFloat, callPC)
			if !okL || !okR {
				return NoVal, false
			}
			return b.emitBody(blk, Inst{Op: mapArithFOp(op), Type: TFloat, Args: [3]ValID{lf, rf, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
		}
		return b.emitBody(blk, Inst{Op: mapArithIOp(op), Type: TInt, Args: [3]ValID{lv, rv, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
	case bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
		lv, ok1 := curSlots[uint8(w.B())]
		rv, ok2 := curSlots[uint8(w.C())]
		if !ok1 || !ok2 || b.valType(lv) != TInt || b.valType(rv) != TInt {
			return NoVal, false
		}
		return b.emitBody(blk, Inst{Op: mapVirtBitIOp(op), Type: TInt, Args: [3]ValID{lv, rv, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
	case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
		lv, ok1 := curSlots[uint8(w.B())]
		if !ok1 || b.valType(lv) != TInt {
			return NoVal, false
		}
		k := lp.Consts[w.C()]
		if k.Kind != bytecode.ConstInt {
			return NoVal, false
		}
		rv := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
		return b.emitBody(blk, Inst{Op: mapVirtBitIOp(op), Type: TInt, Args: [3]ValID{lv, rv, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
	case bytecode.OP_SHLI, bytecode.OP_SHRI:
		lv, ok1 := curSlots[uint8(w.B())]
		if !ok1 || b.valType(lv) != TInt {
			return NoVal, false
		}
		rv := b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: int64(w.SC())})
		return b.emitBody(blk, Inst{Op: mapVirtBitIOp(op), Type: TInt, Args: [3]ValID{lv, rv, NoVal}, NumArgs: 2, DeoptPC: callPC}), true
	}
	return NoVal, false
}

func mapVirtBitIOp(op bytecode.OpCode) Op {
	switch op {
	case bytecode.OP_BAND, bytecode.OP_BANDK:
		return OpAndI
	case bytecode.OP_BOR, bytecode.OP_BORK:
		return OpOrI
	case bytecode.OP_BXOR, bytecode.OP_BXORK:
		return OpXorI
	case bytecode.OP_SHL, bytecode.OP_SHLI:
		return OpShlI
	case bytecode.OP_SHR, bytecode.OP_SHRI:
		return OpShrI
	default:
		return OpAndI
	}
}

func (b *loopBuilder) snapshotVirtExit(targetPC int) {
	if b.virt == nil {
		return
	}
	vs := b.virt
	if len(vs.curSlotObj) == 0 {
		return
	}
	so := make(map[uint8]int, len(vs.curSlotObj))
	maps.Copy(so, vs.curSlotObj)
	vs.exitSlotObj[targetPC] = so
	ov := make(map[int]map[virtKey]ValID, len(vs.curObjVals))
	for oid, m := range vs.curObjVals {
		nm := make(map[virtKey]ValID, len(m))
		maps.Copy(nm, m)
		ov[oid] = nm
	}
	vs.exitObjVals[targetPC] = ov
}

func (b *loopBuilder) restoreVirtEntry(startPC int) {
	if b.virt == nil {
		return
	}
	vs := b.virt
	vs.curBlkStartPC = startPC
	if so, ok := vs.exitSlotObj[startPC]; ok {
		vs.curSlotObj = make(map[uint8]int, len(so))
		maps.Copy(vs.curSlotObj, so)
	} else {
		vs.curSlotObj = make(map[uint8]int, 4)
	}
	if ov, ok := vs.exitObjVals[startPC]; ok {
		vs.curObjVals = make(map[int]map[virtKey]ValID, len(ov))
		for oid, m := range ov {
			nm := make(map[virtKey]ValID, len(m))
			maps.Copy(nm, m)
			vs.curObjVals[oid] = nm
		}
	} else {
		vs.curObjVals = make(map[int]map[virtKey]ValID, 4)
	}
}
