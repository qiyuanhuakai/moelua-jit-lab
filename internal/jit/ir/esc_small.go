package ir

import (
	"math"

	"github.com/yuchanns/moelua/bytecode"
)

// escSmallRec describes one provably safe loop-local small inline-slot record
// allocation (`local o = {k0 = v0[, k1 = v1]}` with vb <= 2) stored directly
// into an invariant arrGeneric table (`a[idx] = o`) with no other uses of `o`.
type escSmallRec struct {
	newPC      int
	tblSlot    uint8
	arrSlot    uint8
	nFields    int
	setPCs     [2]int
	valIsK     [2]bool
	valIdx     [2]int // reg slot when !valIsK, const index when valIsK
	fieldTypes [2]Type
	storePC    int
}

type escSmallState struct {
	recs     map[int]*escSmallRec // keyed by newPC
	skipPCs  map[int]bool         // EXTRAARG, SETFIELD PCs handled by OpNewTableSmall
	storeRec map[int]*escSmallRec // keyed by storePC (SETTABLE)
	tblRec   map[uint8]*escSmallRec
}

// analyzeEscSmallRec runs when analyzeVirtualTables rejects a loop because of
// an escaping NEWTABLE. It admits single-block counted LoopForInt regions where
// every NEWTABLE is a small inline-slot literal (1..2 non-nil scalar fields)
// stored directly into an invariant arrGeneric table with no other uses/escapes.
func (b *loopBuilder) analyzeEscSmallRec() (*escSmallState, bool) {
	if b.cand.Kind != LoopForInt || b.cand.Inner != nil || b.cand.InnerWhile != nil {
		return nil, false
	}
	if b.fb == nil || b.p == nil {
		return nil, false
	}
	if len(b.findBlockStarts()) != 1 {
		return nil, false
	}
	written := make(map[uint8]bool, 8)
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		switch w.Op() {
		case bytecode.OP_NEWTABLE, bytecode.OP_MOVE, bytecode.OP_ADDI, bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK,
			bytecode.OP_DIVK, bytecode.OP_IDIVK, bytecode.OP_MODK, bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK,
			bytecode.OP_SHLI, bytecode.OP_SHRI, bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV,
			bytecode.OP_IDIV, bytecode.OP_MOD, bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR,
			bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT, bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADK,
			bytecode.OP_LOADFALSE, bytecode.OP_LOADTRUE, bytecode.OP_GETTABLE, bytecode.OP_GETI, bytecode.OP_GETFIELD:
			written[uint8(w.A())] = true
		case bytecode.OP_EXTRAARG, bytecode.OP_SETFIELD, bytecode.OP_SETTABLE, bytecode.OP_SETI, bytecode.OP_MMBIN, bytecode.OP_MMBINI, bytecode.OP_MMBINK:
		default:
			return nil, false
		}
	}

	st := &escSmallState{
		recs:     make(map[int]*escSmallRec, 2),
		skipPCs:  make(map[int]bool, 6),
		storeRec: make(map[int]*escSmallRec, 2),
		tblRec:   make(map[uint8]*escSmallRec, 2),
	}
	for pc := b.cand.BodyPC; pc < b.cand.EndPC; pc++ {
		w := b.code[pc]
		if w.Op() != bytecode.OP_NEWTABLE {
			continue
		}
		if w.K() || w.VC() != 0 || w.VB() > 2 || pc+2 >= b.cand.EndPC || b.code[pc+1].Op() != bytecode.OP_EXTRAARG {
			return nil, false
		}
		tblSlot := uint8(w.A())
		if b.liveOut != nil && b.liveOut[tblSlot] {
			return nil, false
		}
		rec := &escSmallRec{
			newPC:   pc,
			tblSlot: tblSlot,
			setPCs:  [2]int{-1, -1},
		}
		p := pc + 2
		for j := 0; j < 2 && p < b.cand.EndPC; j++ {
			ws := b.code[p]
			if ws.Op() != bytecode.OP_SETFIELD || uint8(ws.A()) != tblSlot {
				break
			}
			rec.setPCs[j] = p
			if ws.K() {
				kIdx := ws.C()
				if kIdx < 0 || kIdx >= len(b.p.Consts) {
					return nil, false
				}
				switch b.p.Consts[kIdx].Kind {
				case bytecode.ConstInt:
					rec.fieldTypes[j] = TInt
				case bytecode.ConstFloat:
					rec.fieldTypes[j] = TFloat
				case bytecode.ConstTrue, bytecode.ConstFalse:
					rec.fieldTypes[j] = TBool
				default:
					return nil, false
				}
				rec.valIsK[j] = true
				rec.valIdx[j] = kIdx
			} else {
				vSlot := uint8(ws.C())
				if vSlot == tblSlot {
					return nil, false
				}
				rec.valIsK[j] = false
				rec.valIdx[j] = int(vSlot)
			}
			rec.nFields++
			st.skipPCs[p] = true
			p++
		}
		if rec.nFields == 0 {
			return nil, false
		}
		// Find the unique OP_SETTABLE a, idx, tblSlot before tblSlot is overwritten or loop ends.
		storePC := -1
		for q := p; q < b.cand.EndPC; q++ {
			wq := b.code[q]
			op := wq.Op()
			if op == bytecode.OP_SETTABLE && !wq.K() && uint8(wq.C()) == tblSlot && uint8(wq.A()) != tblSlot && uint8(wq.B()) != tblSlot {
				if storePC >= 0 {
					return nil, false
				}
				arrSlot := uint8(wq.A())
				if written[arrSlot] || b.fb.EmptyArrSlots[arrSlot] || arrKindToType(b.fb.ArrKinds[arrSlot]) != TArrGeneric {
					return nil, false
				}
				rec.arrSlot = arrSlot
				storePC = q
				continue
			}
			if b.instReadsSlot(wq, tblSlot) {
				return nil, false
			}
			if op != bytecode.OP_SETFIELD && op != bytecode.OP_SETTABLE && op != bytecode.OP_SETI &&
				op != bytecode.OP_EXTRAARG && op != bytecode.OP_MMBIN && op != bytecode.OP_MMBINI && op != bytecode.OP_MMBINK &&
				uint8(wq.A()) == tblSlot {
				break
			}
		}
		if storePC < 0 {
			return nil, false
		}
		for q := b.cand.BodyPC; q < pc; q++ {
			if b.instReadsSlot(b.code[q], tblSlot) {
				return nil, false
			}
		}
		rec.storePC = storePC
		st.recs[pc] = rec
		st.skipPCs[pc+1] = true
		st.storeRec[storePC] = rec
		st.tblRec[tblSlot] = rec
	}
	if len(st.recs) == 0 {
		return nil, false
	}
	return st, true
}

func (b *loopBuilder) checkEscSmallFieldTypes(st *escSmallState) bool {
	for _, rec := range st.recs {
		for j := 0; j < rec.nFields; j++ {
			if rec.valIsK[j] {
				continue
			}
			t := b.slotType[uint8(rec.valIdx[j])]
			if t != TInt && t != TFloat && t != TBool {
				return false
			}
			rec.fieldTypes[j] = t
		}
	}
	return true
}

func (b *loopBuilder) lowerEscSmallNew(blk *Block, rec *escSmallRec, pc int) bool {
	shapeV := b.emitPreRaw(Inst{
		Op:       OpGuardICAddChain,
		Type:     TInt,
		UpvalIdx: -1,
		AuxIdx:   int32(rec.setPCs[0]),
		ImmI:     int64(rec.setPCs[1]),
	})
	fvals := [2]ValID{NoVal, NoVal}
	for j := 0; j < rec.nFields; j++ {
		if rec.valIsK[j] {
			k := b.p.Consts[rec.valIdx[j]]
			switch rec.fieldTypes[j] {
			case TInt:
				fvals[j] = b.emitPre(Inst{Op: OpConstInt, Type: TInt, ImmI: k.Int})
			case TFloat:
				fvals[j] = b.emitPre(Inst{Op: OpConstFloat, Type: TFloat, ImmU: math.Float64bits(k.Float)})
			case TBool:
				var bv int64
				if k.Kind == bytecode.ConstTrue {
					bv = 1
				}
				fvals[j] = b.emitPre(Inst{Op: OpConstBool, Type: TBool, ImmI: bv})
			}
		} else {
			v, ok := b.readSlot(blk, uint8(rec.valIdx[j]), rec.fieldTypes[j], pc)
			if !ok {
				return false
			}
			fvals[j] = v
		}
	}
	numArgs := uint8(1 + rec.nFields)
	aux := int32(rec.nFields) | (int32(rec.fieldTypes[0]) << 4)
	if rec.nFields == 2 {
		aux |= int32(rec.fieldTypes[1]) << 8
	}
	tblV := b.emitBody(blk, Inst{
		Op:       OpNewTableSmall,
		Type:     TTable,
		Args:     [3]ValID{shapeV, fvals[0], fvals[1]},
		NumArgs:  numArgs,
		AuxIdx:   aux,
		UpvalIdx: -1,
		DeoptPC:  pc,
	})
	b.curSlot[rec.tblSlot] = tblV
	return true
}

func (b *loopBuilder) lowerEscSmallStore(blk *Block, rec *escSmallRec, pc int) bool {
	w := b.code[pc]
	arrV, ak, ok := b.resolveArrVal(blk, rec.arrSlot, pc)
	if !ok || ak != TArrGeneric {
		return false
	}
	idxV, ok := b.readSlot(blk, uint8(w.B()), TInt, pc)
	if !ok {
		return false
	}
	tblV, ok := b.curSlot[rec.tblSlot]
	if !ok || tblV == NoVal {
		return false
	}
	b.emitBody(blk, Inst{
		Op:       OpStoreArrTable,
		Type:     TUnknown,
		Args:     [3]ValID{arrV, idxV, tblV},
		NumArgs:  3,
		Slot:     rec.arrSlot,
		UpvalIdx: -1,
		DeoptPC:  pc,
	})
	return true
}
