package ir

import "github.com/yuchanns/moelua/bytecode"

// InnerForLoop describes a single-block step-1 counted for loop nested inside an outer LoopForInt.
type InnerForLoop struct {
	EntryPC int
	BodyPC  int
	EndPC   int
	ForBase uint8
}

// InnerWhileLoop describes a single-entry inner loop (repeat...until, while, or step-1 for)
// nested inside an outer LoopWhile or LoopForInt.
type InnerWhileLoop struct {
	BodyPC       int
	EndPC        int
	IsFor        bool  // true when inner loop is a step-1 OP_FORPREP/OP_FORLOOP
	EntryPC      int   // OP_FORPREP PC when IsFor == true
	ForBase      uint8 // A register of inner OP_FORPREP/OP_FORLOOP when IsFor == true
	ConstStep    int64 // step (1) when IsFor == true
	CondBackedge bool  // true when IsFor == false and inner loop uses conditional backedge (repeat...until)
	TailJmpPC    int   // > 0 when inner loop is Lua 5.5 `repeat ... until false` (EndPC=LOADFALSE, TailJmpPC=EndPC+2)
}

// LoopCandidate describes an innermost natural loop (or 2-level / multi-loop nested loop) found in bytecode.Proto.Code.
type LoopCandidate struct {
	Kind         LoopKind
	EntryPC      int   // OP_FORPREP PC (LoopForInt) or header PC (LoopWhile)
	BodyPC       int   // First instruction of loop body
	EndPC        int   // OP_FORLOOP PC or backward OP_JMP PC
	ExitPC       int   // EndPC + 1
	ForBase      uint8 // A register of OP_FORPREP/OP_FORLOOP
	HasConstStep bool
	ConstStep    int64
	CondBackedge bool             // True for repeat...until loops where code[EndPC-1] compares and code[EndPC] jumps back to BodyPC
	Inner        *InnerForLoop    // Optional single nested step-1 counted for loop
	InnerWhile   *InnerWhileLoop  // Optional single nested repeat...until loop
	InnerLoops   []InnerWhileLoop // Optional multi-loop pure numeric/array nest inside outer LoopWhile
}

// DiscoverLoops scans p.Code for innermost natural loops (both counted numeric `for`
// loops and single-backedge `while`/`repeat` loops) that contain no nested loops.
func DiscoverLoops(p *bytecode.Proto) []LoopCandidate {
	code := p.Code
	n := len(code)
	if n < 2 {
		return nil
	}

	var raw []LoopCandidate
	for pc := 0; pc < n; pc++ {
		w := code[pc]
		switch w.Op() {
		case bytecode.OP_FORLOOP:
			bodyPC := pc + 1 - w.Bx()
			entryPC := bodyPC - 1
			if entryPC < 0 || entryPC >= pc {
				continue
			}
			prep := code[entryPC]
			if prep.Op() != bytecode.OP_FORPREP || prep.A() != w.A() {
				continue
			}
			if entryPC+1+prep.Bx()+1 != pc+1 {
				// Non-matching FORPREP/FORLOOP pair
				continue
			}
			cand := LoopCandidate{
				Kind:    LoopForInt,
				EntryPC: entryPC,
				BodyPC:  bodyPC,
				EndPC:   pc,
				ExitPC:  pc + 1,
				ForBase: uint8(w.A()),
			}
			// Detect constant step loaded immediately before FORPREP (standard Lua `for i=a,b do`).
			if entryPC > 0 {
				prev := code[entryPC-1]
				if prev.Op() == bytecode.OP_LOADI && uint8(prev.A()) == cand.ForBase+2 {
					cand.HasConstStep = true
					cand.ConstStep = int64(prev.SBx())
				} else if prev.Op() == bytecode.OP_LOADK && uint8(prev.A()) == cand.ForBase+2 {
					bx := prev.Bx()
					if bx < len(p.Consts) && p.Consts[bx].Kind == bytecode.ConstInt {
						cand.HasConstStep = true
						cand.ConstStep = p.Consts[bx].Int
					}
				}
			}
			raw = append(raw, cand)

		case bytecode.OP_JMP:
			sj := w.SJ()
			if sj >= 0 {
				continue
			}
			target := pc + 1 + sj
			condBack := false
			endPC := pc
			if pc >= 2 && code[pc-1].Op() == bytecode.OP_TEST && !code[pc-1].K() &&
				code[pc-2].Op() == bytecode.OP_LOADFALSE && code[pc-2].A() == code[pc-1].A() {
				// Standard Lua 5.5 `repeat ... until false`:
				//   LOADFALSE a; TEST a, false; JMP target
				if target < 0 || target >= pc-2 {
					continue
				}
				if isMMBinOp(code[target].Op()) || (target > 0 && isCompareOrTestOp(code[target-1].Op())) {
					continue
				}
				enteredTail := false
				for scan := target; scan <= pc-3; scan++ {
					if code[scan].Op() == bytecode.OP_JMP {
						t := scan + 1 + code[scan].SJ()
						if t == pc-1 || t == pc {
							enteredTail = true
							break
						}
					}
				}
				if !enteredTail {
					endPC = pc - 2
				} else {
					condBack = true
				}
			} else if pc > 0 && isCompareOrTestOp(code[pc-1].Op()) {
				// Standard Lua `repeat ... until cond` emits a fused compare immediately
				// before the backward OP_JMP targeting the loop header.
				if target < 0 || target >= pc-1 {
					continue
				}
				if isMMBinOp(code[target].Op()) || (target > 0 && isCompareOrTestOp(code[target-1].Op())) {
					continue
				}
				condBack = true
			} else {
				if target < 0 || target >= pc {
					continue
				}
				// Require the loop header not to land in the middle of an MMBIN or fused JMP.
				if isMMBinOp(code[target].Op()) || (target > 0 && isCompareOrTestOp(code[target-1].Op())) {
					continue
				}
				// Merge multiple unconditional backward JMPs sharing the exact same LoopWhile
				// header (e.g. Lua 5.5 jump-threaded `while c do if p then ... else ... end end`).
				merged := false
				for ri := len(raw) - 1; ri >= 0; ri-- {
					prev := &raw[ri]
					if prev.Kind == LoopWhile && !prev.CondBackedge &&
						prev.EntryPC == target && prev.BodyPC == target &&
						prev.ExitPC == prev.EndPC+1 && prev.EndPC < pc {
						prev.EndPC = pc
						prev.ExitPC = pc + 1
						merged = true
						break
					}
				}
				if merged {
					continue
				}
			}
			raw = append(raw, LoopCandidate{
				Kind:         LoopWhile,
				EntryPC:      target,
				BodyPC:       target,
				EndPC:        endPC,
				ExitPC:       pc + 1,
				CondBackedge: condBack,
			})
		}
	}

	if len(raw) == 0 {
		return nil
	}

	// Filter to innermost loops with single entry (no external jump into the middle of the body,
	// no nested backedges inside [BodyPC, EndPC-1], and bounded size).
	var out []LoopCandidate
	for i, c := range raw {
		if c.EndPC-c.BodyPC > 160 {
			continue
		}
		if hasNestedLoop(raw, i) {
			if inner, ok := matchSimpleNestedFor(code, raw, i); ok {
				c.Inner = inner
			} else if iw, ok := matchSimpleNestedWhile(code, raw, i); ok {
				c.InnerWhile = iw
			} else if inners, ok := matchMultiNestedWhile(code, raw, i); ok {
				c.InnerLoops = inners
			} else {
				continue
			}
		} else if hasInternalBackedgeOrExternalEntry(code, c) {
			continue
		}
		// Avoid overlapping ranges with already-accepted candidates.
		// If c is a nested loop whose inner loop(s) were already added earlier
		// (since raw is ordered by ascending EndPC), replace them with c.
		if len(c.InnerLoops) > 0 {
			allContained := true
			for _, prev := range out {
				if c.EntryPC <= prev.EndPC && prev.EntryPC <= c.EndPC {
					if !(prev.EntryPC >= c.BodyPC && prev.EndPC < c.EndPC) || (len(c.InnerLoops) == 2 && prev.InnerWhile != nil) {
						allContained = false
						break
					}
				}
			}
			if !allContained {
				continue
			}
			kept := out[:0]
			for _, prev := range out {
				if !(prev.EntryPC >= c.BodyPC && prev.EndPC < c.EndPC) {
					kept = append(kept, prev)
				}
			}
			out = append(kept, c)
			continue
		}
		replaceIdx := -1
		overlap := false
		for k, prev := range out {
			if c.EntryPC <= prev.EndPC && prev.EntryPC <= c.EndPC {
				if c.Inner != nil && prev.EntryPC == c.Inner.EntryPC && prev.EndPC == c.Inner.EndPC && replaceIdx < 0 {
					replaceIdx = k
					continue
				}
				if c.InnerWhile != nil {
					innerEntry := c.InnerWhile.BodyPC
					if c.InnerWhile.IsFor {
						innerEntry = c.InnerWhile.EntryPC
					}
					if prev.EntryPC == innerEntry && prev.EndPC == c.InnerWhile.EndPC && replaceIdx < 0 {
						replaceIdx = k
						continue
					}
				}
				overlap = true
				break
			}
		}
		if overlap {
			continue
		}
		if replaceIdx >= 0 {
			out[replaceIdx] = c
		} else {
			out = append(out, c)
		}
	}
	return out
}

// matchSimpleNestedFor reports whether outer candidate raw[idx] is a step-1 LoopForInt
// containing exactly one straight-line step-1 inner LoopForInt with no branches, calls,
// or stores in its prefix or inner body, and no external entries.
func matchSimpleNestedFor(code []bytecode.Instruction, raw []LoopCandidate, idx int) (*InnerForLoop, bool) {
	c := raw[idx]
	if c.Kind != LoopForInt || !c.HasConstStep || c.ConstStep == 0 {
		return nil, false
	}
	innerIdx := -1
	for j, o := range raw {
		if j == idx {
			continue
		}
		if o.EntryPC >= c.BodyPC && o.EndPC <= c.EndPC {
			if innerIdx >= 0 {
				return nil, false
			}
			innerIdx = j
		}
	}
	if innerIdx < 0 {
		return nil, false
	}
	in := raw[innerIdx]
	if in.Kind != LoopForInt || !in.HasConstStep || in.ConstStep != 1 || in.ForBase <= c.ForBase+2 {
		return nil, false
	}
	// Ensure no jumps/branches/calls/allocs in outer prefix, inner body, or outer suffix.
	checkSeg := func(lo, hi int, allowStore bool) bool {
		for pc := lo; pc < hi; pc++ {
			op := code[pc].Op()
			if isMMBinOp(op) {
				continue
			}
			if isCompareOrTestOp(op) {
				return false
			}
			switch op {
			case bytecode.OP_JMP, bytecode.OP_FORPREP, bytecode.OP_FORLOOP,
				bytecode.OP_TFORPREP, bytecode.OP_TFORLOOP, bytecode.OP_TFORCALL,
				bytecode.OP_CALL, bytecode.OP_TAILCALL, bytecode.OP_RETURN, bytecode.OP_RETURN0, bytecode.OP_RETURN1,
				bytecode.OP_NEWTABLE, bytecode.OP_CLOSURE, bytecode.OP_CONCAT, bytecode.OP_CLOSE:
				return false
			case bytecode.OP_SETTABLE, bytecode.OP_SETI, bytecode.OP_SETFIELD, bytecode.OP_SETUPVAL, bytecode.OP_SETTABUP:
				if !allowStore {
					return false
				}
			}
		}
		return true
	}
	if !checkSeg(c.BodyPC, in.EntryPC, false) || !checkSeg(in.BodyPC, in.EndPC, true) || !checkSeg(in.EndPC+1, c.EndPC, true) {
		return nil, false
	}
	// Reject external jumps into the loop body (ignoring outer/inner FORPREPs).
	for pc := 0; pc < len(code); pc++ {
		w := code[pc]
		if w.Op() == bytecode.OP_JMP {
			target := pc + 1 + w.SJ()
			if target > c.EntryPC && target <= c.EndPC {
				return nil, false
			}
		}
	}
	return &InnerForLoop{
		EntryPC: in.EntryPC,
		BodyPC:  in.BodyPC,
		EndPC:   in.EndPC,
		ForBase: in.ForBase,
	}, true
}

// matchSimpleNestedWhile matches a LoopWhile or constant-step LoopForInt containing exactly one
// single-entry inner LoopWhile (repeat...until or while) or step-1 LoopForInt (with optional
// internal branches / early break), and no external entries.
func matchSimpleNestedWhile(code []bytecode.Instruction, raw []LoopCandidate, idx int) (*InnerWhileLoop, bool) {
	c := raw[idx]
	if c.Kind != LoopWhile && (c.Kind != LoopForInt || !c.HasConstStep || c.ConstStep == 0) {
		return nil, false
	}
	endLimit := c.EndPC
	if c.Kind == LoopWhile && c.CondBackedge {
		endLimit = c.EndPC - 1
	}
	innerIdx := -1
	for j, o := range raw {
		if j == idx {
			continue
		}
		if o.EntryPC >= c.BodyPC && o.EndPC <= c.EndPC {
			if innerIdx >= 0 {
				return nil, false
			}
			innerIdx = j
		}
	}
	if innerIdx < 0 {
		return nil, false
	}
	in := raw[innerIdx]
	isFor := false
	switch in.Kind {
	case LoopWhile:
		if in.BodyPC <= c.BodyPC || in.EndPC >= endLimit {
			return nil, false
		}
	case LoopForInt:
		if !in.HasConstStep || in.ConstStep != 1 || in.EntryPC <= c.BodyPC || in.EndPC >= endLimit {
			return nil, false
		}
		if c.Kind == LoopForInt && in.ForBase <= c.ForBase+2 {
			return nil, false
		}
		isFor = true
	default:
		return nil, false
	}
	innerEntry := in.BodyPC
	if isFor {
		innerEntry = in.EntryPC
	}
	// Ensure no other backward jumps, nested FOR/TFOR, allocations, or closures inside outer body.
	for pc := c.BodyPC; pc < endLimit; pc++ {
		if pc == in.EndPC || (isFor && pc == in.EntryPC) {
			continue
		}
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		if op == bytecode.OP_FORPREP || op == bytecode.OP_FORLOOP ||
			op == bytecode.OP_TFORPREP || op == bytecode.OP_TFORLOOP || op == bytecode.OP_TFORCALL ||
			op == bytecode.OP_NEWTABLE || op == bytecode.OP_CLOSURE || op == bytecode.OP_CONCAT {
			return nil, false
		}
		if op == bytecode.OP_JMP {
			target := pc + 1 + w.SJ()
			if target <= pc {
				// Allow multiple unconditional backedges targeting the inner LoopWhile header.
				if !isFor && !in.CondBackedge && pc >= in.BodyPC && pc < in.EndPC &&
					target == in.BodyPC && !(pc > in.BodyPC && isCompareOrTestOp(code[pc-1].Op())) {
					continue
				}
				return nil, false
			}
			if target < c.BodyPC {
				return nil, false
			}
			// Do not allow jumps from outside inner into the middle of inner.
			if (pc < innerEntry || pc > in.EndPC) && target > innerEntry && target <= in.EndPC {
				return nil, false
			}
		}
	}
	// Reject external jumps entering the middle of the outer loop body.
	for pc := 0; pc < len(code); pc++ {
		if pc >= c.BodyPC && pc < c.ExitPC {
			continue
		}
		w := code[pc]
		if w.Op() == bytecode.OP_JMP {
			target := pc + 1 + w.SJ()
			if target > c.EntryPC && target <= c.EndPC {
				return nil, false
			}
		}
	}
	return &InnerWhileLoop{
		BodyPC:       in.BodyPC,
		EndPC:        in.EndPC,
		IsFor:        isFor,
		EntryPC:      in.EntryPC,
		ForBase:      in.ForBase,
		ConstStep:    in.ConstStep,
		CondBackedge: in.CondBackedge,
	}, true
}

func matchMultiNestedWhile(code []bytecode.Instruction, raw []LoopCandidate, idx int) ([]InnerWhileLoop, bool) {
	c := raw[idx]
	if c.Kind != LoopWhile || c.CondBackedge || c.EndPC-c.BodyPC > 160 {
		return nil, false
	}
	var inners []InnerWhileLoop
	innerEntrySet := make(map[int]bool)
	innerEndSet := make(map[int]bool)
	for j, o := range raw {
		if j == idx {
			continue
		}
		if o.EntryPC >= c.BodyPC && o.EndPC < c.EndPC {
			iw := InnerWhileLoop{
				BodyPC:       o.BodyPC,
				EndPC:        o.EndPC,
				CondBackedge: o.CondBackedge,
			}
			switch o.Kind {
			case LoopForInt:
				if !o.HasConstStep || o.ConstStep != 1 {
					return nil, false
				}
				iw.IsFor = true
				iw.EntryPC = o.EntryPC
				iw.ForBase = o.ForBase
				iw.ConstStep = o.ConstStep
				innerEntrySet[o.EntryPC] = true
				innerEndSet[o.EndPC] = true
			case LoopWhile:
				if !o.CondBackedge && o.EndPC+2 < c.EndPC &&
					code[o.EndPC].Op() == bytecode.OP_LOADFALSE &&
					code[o.EndPC+1].Op() == bytecode.OP_TEST && !code[o.EndPC+1].K() &&
					code[o.EndPC+1].A() == code[o.EndPC].A() &&
					code[o.EndPC+2].Op() == bytecode.OP_JMP &&
					o.EndPC+3+code[o.EndPC+2].SJ() == o.BodyPC {
					iw.TailJmpPC = o.EndPC + 2
					innerEndSet[iw.TailJmpPC] = true
				} else {
					innerEndSet[o.EndPC] = true
				}
			default:
				return nil, false
			}
			inners = append(inners, iw)
		}
	}
	if len(inners) < 2 {
		return nil, false
	}
	// Verify proper nesting (no partial overlap between any two inner loops).
	span := func(iw InnerWhileLoop) (int, int) {
		lo := iw.BodyPC
		if iw.IsFor {
			lo = iw.EntryPC
		}
		hi := iw.EndPC
		if iw.TailJmpPC > 0 {
			hi = iw.TailJmpPC
		}
		return lo, hi
	}
	for a := 0; a < len(inners); a++ {
		loA, hiA := span(inners[a])
		for b := a + 1; b < len(inners); b++ {
			loB, hiB := span(inners[b])
			if loA <= hiB && loB <= hiA {
				// Must be strictly nested either A inside B or B inside A.
				aInB := loA > loB && hiA < hiB
				bInA := loB > loA && hiB < hiA
				if !aInB && !bInA {
					return nil, false
				}
				if aInB && inners[a].IsFor && inners[b].IsFor && inners[a].ForBase <= inners[b].ForBase+2 {
					return nil, false
				}
				if bInA && inners[a].IsFor && inners[b].IsFor && inners[b].ForBase <= inners[a].ForBase+2 {
					return nil, false
				}
			}
		}
	}
	// Ensure no disallowed ops, unexpected backedges, or jumps crossing inner-loop boundaries.
	for pc := c.BodyPC; pc < c.EndPC; pc++ {
		if innerEntrySet[pc] || innerEndSet[pc] {
			continue
		}
		w := code[pc]
		op := w.Op()
		if isMMBinOp(op) {
			continue
		}
		switch op {
		case bytecode.OP_FORPREP, bytecode.OP_FORLOOP,
			bytecode.OP_TFORPREP, bytecode.OP_TFORLOOP, bytecode.OP_TFORCALL,
			bytecode.OP_CALL, bytecode.OP_TAILCALL,
			bytecode.OP_NEWTABLE, bytecode.OP_CLOSURE, bytecode.OP_CONCAT, bytecode.OP_VARARG:
			return nil, false
		case bytecode.OP_JMP:
			target := pc + 1 + w.SJ()
			if target <= pc || target < c.BodyPC {
				return nil, false
			}
			for _, iw := range inners {
				lo, hi := span(iw)
				if (pc < lo || pc > hi) && target > lo && target <= hi {
					return nil, false
				}
			}
		}
	}
	// Reject external jumps entering the middle of the outer loop body.
	for pc := 0; pc < len(code); pc++ {
		if pc >= c.BodyPC && pc < c.ExitPC {
			continue
		}
		w := code[pc]
		if w.Op() == bytecode.OP_JMP {
			target := pc + 1 + w.SJ()
			if target > c.EntryPC && target <= c.EndPC {
				return nil, false
			}
		}
	}
	return inners, true
}

func hasNestedLoop(all []LoopCandidate, idx int) bool {
	c := all[idx]
	for j, o := range all {
		if j == idx {
			continue
		}
		if o.EntryPC >= c.BodyPC && o.EndPC <= c.EndPC {
			return true
		}
	}
	return false
}

func hasInternalBackedgeOrExternalEntry(code []bytecode.Instruction, c LoopCandidate) bool {
	for pc := 0; pc < len(code); pc++ {
		w := code[pc]
		op := w.Op()
		if op == bytecode.OP_JMP {
			target := pc + 1 + w.SJ()
			insideSrc := pc >= c.BodyPC && pc < c.EndPC
			if insideSrc {
				// Reject internal backward jumps (irreducible or nested loops),
				// except additional unconditional backedges to the header of a LoopWhile.
				if target <= pc {
					if c.Kind == LoopWhile && !c.CondBackedge && target == c.BodyPC &&
						!(pc > c.BodyPC && isCompareOrTestOp(code[pc-1].Op())) {
						continue
					}
					return true
				}
				// Forward jumps must either stay inside [BodyPC, EndPC] or exit cleanly past EndPC.
				if target < c.BodyPC {
					return true
				}
			} else if pc != c.EndPC {
				// External jump must not enter the middle of the loop body.
				if target > c.EntryPC && target <= c.EndPC {
					// Exception: the loop's own FORPREP skips to ExitPC (EndPC+1), which is > EndPC.
					return true
				}
			}
		} else if op == bytecode.OP_FORLOOP || op == bytecode.OP_TFORLOOP {
			if pc >= c.BodyPC && pc < c.EndPC {
				return true
			}
		}
	}
	return false
}

func isCompareOrTestOp(op bytecode.OpCode) bool {
	switch op {
	case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE,
		bytecode.OP_EQK, bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI,
		bytecode.OP_GTI, bytecode.OP_GEI, bytecode.OP_TEST, bytecode.OP_TESTSET:
		return true
	}
	return false
}

func isMMBinOp(op bytecode.OpCode) bool {
	return op == bytecode.OP_MMBIN || op == bytecode.OP_MMBINI || op == bytecode.OP_MMBINK
}
