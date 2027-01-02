//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

const (
	dagMaxCodeLen   = 30
	dagMaxRegsTotal = 14 // optSpill[0..27] = 14 Value slots; optSpill[28..31] = scratch/upvals
	dagMaxUpvals    = 2
	dagMaxParams    = 8
	dagMaxTailWrite = 4
)

type dagTailWrite struct {
	pc                 int
	isTable            bool // true = OP_SETTABLE, false = OP_SETFIELD
	ff                 ir.FieldFeedback
	forceNilEpochCheck bool // earlier write in tail may store nil -> unconditionally verify protoEpoch
	requireNoMeta      bool // earlier write in tail may store nil -> unconditionally verify metaRef == 0
}

type dagSubCall struct {
	sc      *ir.SelfCall
	plan    *dagPlan
	regBase int
	isTail  bool
	isSelf  bool // true when preceded by OP_SELF (receiver already in callA+1, method looked up via OP_SELF)
	selfPC  int  // PC of OP_SELF if isSelf
	selfFF  ir.FieldFeedback
}

// dagPlan describes a verified general small Lua function/method (forward-only CFG,
// 0..2 upvalues, optional depth-2 pure sub-calls, optional cold-branch bailout calls,
// and optional transactional tail-write block) for direct baseline inlining at both
// OP_CALL and OP_TAILCALL sites.
type dagPlan struct {
	sc         *ir.SelfCall
	proto      *bytecode.Proto
	numParams  int
	maxStack   int
	nUpvals    int
	hasWrites  bool
	tailStart  int            // first write PC in straight-line tail block (-1 if pure)
	tailWrites []dagTailWrite // all SETFIELD/SETTABLE ops in the tail block (preflighted before first write)
	subCalls   map[int]*dagSubCall
	assertPCs  map[int]bool // guarded pure assert(x, ...) PCs
	coldBails  map[int]bool // cold-branch un-inlined CALL/TAILCALL PCs that bail to lRestore
	selfSkip   map[int]bool // OP_SELF PCs whose method load is handled by an inlined subCall or coldBail
	hasReturn1 bool
	hasReturn0 bool
	reach      []bool
}

// analyzeGeneralDAG verifies whether sc.MethodProto can be transactionally inlined as a
// general forward-CFG DAG at depth (0 = top-level call site, 1 = nested sub-call).
func analyzeGeneralDAG(sc *ir.SelfCall, depth int, regBase int) *dagPlan {
	if sc == nil || sc.MethodProto == nil || depth > 1 {
		return nil
	}
	p := sc.MethodProto
	if p.IsVararg() || len(p.Upvalues) > dagMaxUpvals {
		return nil
	}
	code := p.Code
	n := len(code)
	if n == 0 || n > dagMaxCodeLen {
		return nil
	}
	numParams := int(p.NumParams)
	if numParams < 0 || numParams > dagMaxParams {
		return nil
	}
	maxStack := int(p.MaxStackSize)
	if maxStack < numParams {
		maxStack = numParams
	}
	if maxStack <= 0 {
		maxStack = 1
	}
	if regBase+maxStack > dagMaxRegsTotal {
		return nil
	}

	// Quick forward-only CFG check and jump-target marking.
	isJmpTgt := make([]bool, n)
	for pc, w := range code {
		if w.Op() == bytecode.OP_JMP {
			tgt := pc + 1 + w.SJ()
			if tgt <= pc || tgt >= n {
				return nil // backward branch or out-of-range
			}
			isJmpTgt[tgt] = true
		}
	}

	// Check whether any write exists and locate the straight-line tail-write block (only at depth 0).
	tailStart := -1
	var tailWrites []dagTailWrite
	for pc, w := range code {
		op := w.Op()
		if op == bytecode.OP_SETFIELD || op == bytecode.OP_SETTABLE {
			if depth > 0 {
				return nil // depth-2 sub-calls must be pure
			}
			if tailStart < 0 {
				tailStart = pc
			}
			if len(tailWrites) >= dagMaxTailWrite {
				return nil
			}
			if op == bytecode.OP_SETFIELD {
				ff, ok := sc.CalleeFieldICs[pc]
				if !ok || ff.ShapeRef == 0 {
					return nil
				}
				// Ensure no duplicate write to the same slot on the same reg (preflight safety).
				for _, prev := range tailWrites {
					if !prev.isTable && code[prev.pc].A() == w.A() && prev.ff.Slot == ff.Slot {
						return nil
					}
				}
				tailWrites = append(tailWrites, dagTailWrite{pc: pc, isTable: false, ff: ff})
			} else {
				tailWrites = append(tailWrites, dagTailWrite{pc: pc, isTable: true})
			}
		} else if op == bytecode.OP_SETI || op == bytecode.OP_SETUPVAL || op == bytecode.OP_SETTABUP || op == bytecode.OP_SETLIST {
			return nil
		}
	}

	// If tail writes exist, enforce a single straight-line tail block:
	// - No jump target inside (tailStart .. n-1)
	// - No register-defining ops (MOVE/LOAD*) before lastWritePC (so preflight at tailStart
	//   validates the exact runtime registers used by every SETFIELD/SETTABLE)
	// - No branches, calls, or bail-prone ops at or after tailStart
	// - Multi-write alias safety: if an earlier write can store nil, every later write
	//   must be guaranteed __newindex-safe even if an aliased slot becomes nil.
	if tailStart >= 0 {
		lastWritePC := tailWrites[len(tailWrites)-1].pc
		for pc := tailStart + 1; pc < n; pc++ {
			if isJmpTgt[pc] {
				return nil
			}
		}
		// Check multi-write alias __newindex safety across tailWrites.
		prevCanStoreNil := false
		for i := range tailWrites {
			tw := &tailWrites[i]
			w := code[tw.pc]
			if prevCanStoreNil {
				if !tw.isTable {
					if !tw.ff.NoMeta {
						if !tw.ff.OwnNilSafe {
							return nil
						}
						tw.forceNilEpochCheck = true
					}
				} else {
					tw.requireNoMeta = true
				}
			}
			canNil := !w.K() || (w.C() < len(p.Consts) && p.Consts[w.C()].Kind == bytecode.ConstNil)
			if canNil {
				prevCanStoreNil = true
			}
		}
		// Any earlier return before tailStart is fine (pure early return); any branch jumping
		// into tailStart itself is fine (lands right before the transactional preflight!).
		seenTailRet := false
		for pc := tailStart; pc < n; pc++ {
			if seenTailRet {
				return nil
			}
			w := code[pc]
			switch w.Op() {
			case bytecode.OP_SETFIELD, bytecode.OP_SETTABLE:
				// Check constant RHS if K()
				if w.K() && !dagConstSupported(p, sc.ConstVals, w.C()) {
					return nil
				}
			case bytecode.OP_MOVE, bytecode.OP_LOADI, bytecode.OP_LOADF,
				bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE, bytecode.OP_LOADNIL:
				if pc < lastWritePC {
					return nil
				}
			case bytecode.OP_LOADK:
				if pc < lastWritePC || !dagConstSupported(p, sc.ConstVals, w.Bx()) {
					return nil
				}
			case bytecode.OP_RETURN0:
				seenTailRet = true
			case bytecode.OP_RETURN1:
				seenTailRet = true
			case bytecode.OP_RETURN:
				if w.B() != 1 && w.B() != 2 {
					return nil
				}
				seenTailRet = true
			default:
				return nil
			}
		}
		if !seenTailRet {
			return nil
		}
	}

	plan := &dagPlan{
		sc:         sc,
		proto:      p,
		numParams:  numParams,
		maxStack:   maxStack,
		nUpvals:    len(p.Upvalues),
		hasWrites:  tailStart >= 0,
		tailStart:  tailStart,
		tailWrites: tailWrites,
	}

	// Pre-scan OP_SELF + OP_CALL/TAILCALL pairs so we know which OP_SELF feeds a sub-call.
	selfForCall := make(map[int]int)
	for pc, w := range code {
		if w.Op() != bytecode.OP_CALL && w.Op() != bytecode.OP_TAILCALL {
			continue
		}
		a := w.A()
		for back := pc - 1; back >= 0 && back >= pc-8; back-- {
			if isJmpTgt[back+1] {
				break
			}
			bw := code[back]
			if bw.Op() == bytecode.OP_SELF && bw.A() == a {
				selfForCall[pc] = back
				break
			}
			bop := bw.Op()
			if bop == bytecode.OP_CALL || bop == bytecode.OP_TAILCALL || bop == bytecode.OP_JMP ||
				bop == bytecode.OP_RETURN0 || bop == bytecode.OP_RETURN1 || bop == bytecode.OP_RETURN ||
				bw.A() == a {
				break
			}
		}
	}

	// Forward reachability & opcode validation pass.
	// Track both general reachability and "clean" reachability (reaching a RETURN without hitting a cold bail).
	reach := make([]bool, n)
	cleanReach := make([]bool, n)
	reach[0] = true
	cleanReach[0] = true
	cleanReturns := 0

	markNext := func(tgt int, clean bool) {
		if tgt >= 0 && tgt < n {
			reach[tgt] = true
			if clean {
				cleanReach[tgt] = true
			}
		}
	}

	for pc := 0; pc < n; pc++ {
		if !reach[pc] {
			continue
		}
		w := code[pc]
		op := w.Op()
		clean := cleanReach[pc]

		// Skip MMBIN* instructions immediately following arith/bitwise ops.
		if isMMBin(op) {
			markNext(pc+1, clean)
			continue
		}

		// Validate register bounds (all operand regs must be < maxStack).
		if w.A() >= maxStack {
			return nil
		}

		switch op {
		case bytecode.OP_MOVE, bytecode.OP_UNM, bytecode.OP_BNOT, bytecode.OP_NOT, bytecode.OP_LEN:
			if w.B() >= maxStack {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_LOADI, bytecode.OP_LOADF, bytecode.OP_LOADTRUE, bytecode.OP_LOADFALSE:
			markNext(pc+1, clean)

		case bytecode.OP_LOADNIL:
			if w.A()+w.B() >= maxStack {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_LFALSESKIP:
			if pc+2 >= n {
				return nil
			}
			markNext(pc+2, clean)

		case bytecode.OP_LOADK:
			if !dagConstSupported(p, sc.ConstVals, w.Bx()) {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_GETUPVAL:
			if w.B() >= len(p.Upvalues) {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_GETFIELD:
			if w.B() >= maxStack {
				return nil
			}
			ff, ok := sc.CalleeFieldICs[pc]
			if !ok || ff.ShapeRef == 0 || ff.IsMetaIndex {
				return nil
			}
			if ff.IsProtoVal {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_SETFIELD:
			if tailStart < 0 || pc < tailStart {
				return nil
			}
			if !w.K() && w.C() >= maxStack {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_GETTABLE:
			if w.B() >= maxStack || w.C() >= maxStack {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_GETI:
			if w.B() >= maxStack || w.C() == 0 {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_SETTABLE:
			if tailStart < 0 || pc < tailStart {
				return nil
			}
			if w.B() >= maxStack || (!w.K() && w.C() >= maxStack) {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_ADD, bytecode.OP_SUB, bytecode.OP_MUL, bytecode.OP_DIV,
			bytecode.OP_BAND, bytecode.OP_BOR, bytecode.OP_BXOR, bytecode.OP_SHL, bytecode.OP_SHR:
			if w.B() >= maxStack || w.C() >= maxStack {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_ADDI, bytecode.OP_SHLI, bytecode.OP_SHRI:
			if w.B() >= maxStack {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_ADDK, bytecode.OP_SUBK, bytecode.OP_MULK, bytecode.OP_DIVK:
			if w.B() >= maxStack || w.C() >= len(p.Consts) {
				return nil
			}
			k := p.Consts[w.C()]
			if k.Kind != bytecode.ConstInt && k.Kind != bytecode.ConstFloat {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_BANDK, bytecode.OP_BORK, bytecode.OP_BXORK:
			if w.B() >= maxStack || w.C() >= len(p.Consts) || p.Consts[w.C()].Kind != bytecode.ConstInt {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_MODK:
			if w.B() >= maxStack || w.C() >= len(p.Consts) || p.Consts[w.C()].Kind != bytecode.ConstInt || p.Consts[w.C()].Int <= 0 {
				return nil
			}
			markNext(pc+1, clean)

		case bytecode.OP_EQ, bytecode.OP_LT, bytecode.OP_LE:
			if w.B() >= maxStack || pc+2 >= n || code[pc+1].Op() != bytecode.OP_JMP || isJmpTgt[pc+1] {
				return nil
			}
			markNext(pc+1, clean)
			markNext(pc+2, clean)

		case bytecode.OP_EQK:
			if !dagConstSupported(p, sc.ConstVals, w.B()) || pc+2 >= n || code[pc+1].Op() != bytecode.OP_JMP || isJmpTgt[pc+1] {
				return nil
			}
			markNext(pc+1, clean)
			markNext(pc+2, clean)

		case bytecode.OP_EQI, bytecode.OP_LTI, bytecode.OP_LEI, bytecode.OP_GTI, bytecode.OP_GEI:
			if pc+2 >= n || code[pc+1].Op() != bytecode.OP_JMP || isJmpTgt[pc+1] {
				return nil
			}
			markNext(pc+1, clean)
			markNext(pc+2, clean)

		case bytecode.OP_TEST:
			if pc+2 >= n || code[pc+1].Op() != bytecode.OP_JMP || isJmpTgt[pc+1] {
				return nil
			}
			markNext(pc+1, clean)
			markNext(pc+2, clean)

		case bytecode.OP_TESTSET:
			if w.B() >= maxStack || pc+2 >= n || code[pc+1].Op() != bytecode.OP_JMP || isJmpTgt[pc+1] {
				return nil
			}
			markNext(pc+1, clean)
			markNext(pc+2, clean)

		case bytecode.OP_JMP:
			tgt := pc + 1 + w.SJ()
			markNext(tgt, clean)

		case bytecode.OP_SELF:
			if w.B() >= maxStack || w.A()+1 >= maxStack {
				return nil
			}
			// OP_SELF is allowed when it feeds either an inlined depth-2 sub-call (with warmed IC)
			// or a cold-branch bailout call.
			fedCall := -1
			for cpc, spc := range selfForCall {
				if spc == pc {
					fedCall = cpc
					break
				}
			}
			if fedCall < 0 {
				return nil
			}
			if plan.selfSkip == nil {
				plan.selfSkip = make(map[int]bool, 2)
			}
			plan.selfSkip[pc] = true
			markNext(pc+1, clean)

		case bytecode.OP_GETTABUP:
			// Allowed ONLY on a cold-only path (e.g. error() / assert() lookup) or for observed assert!
			// Check if this register feeds an observed assert call or cold bailout call.
			if w.B() >= len(p.Upvalues) {
				return nil
			}
			// If it feeds an assert call with warmed env or is purely on a cold branch, we only
			// allow OP_GETTABUP when it is followed by an assert or cold bailout before any write.
			if tailStart >= 0 && pc >= tailStart {
				return nil
			}
			// Check if the next CALL using w.A() is an assert or cold bail.
			usedInAssert := false
			usedInCall := false
			for fpc := pc + 1; fpc < n && fpc <= pc+6; fpc++ {
				fw := code[fpc]
				if fw.Op() == bytecode.OP_CALL && fw.A() == w.A() {
					usedInCall = true
					if sc.AssertCallPCs != nil && sc.AssertCallPCs[fpc] {
						usedInAssert = true
					}
					break
				}
				if fw.Op() == bytecode.OP_TAILCALL && fw.A() == w.A() {
					usedInCall = true
					break
				}
				if fw.Op() == bytecode.OP_JMP || fw.Op() == bytecode.OP_RETURN0 ||
					fw.Op() == bytecode.OP_RETURN1 || fw.Op() == bytecode.OP_RETURN {
					break
				}
			}
			if !usedInCall {
				return nil
			}
			if usedInAssert {
				// For assert from _ENV, we only support when assert is captured via upval or we bail if not.
				// Actually, let's check: in Lua 5.5, global `assert` uses OP_GETTABUP!
				// If we don't inline GETTABUP env lookup, we can't guard `assert` without env IC.
				// Wait: we CAN emit a quick cold-bail if !usedInAssert, OR if we have FieldICs[pc] / env IC!
				// Even simpler: check if sc.CalleeFieldICs[pc] has the env slot IC for assert, else treat as cold bail!
				if ff, ok := sc.CalleeFieldICs[pc]; ok && ff.IsMetaIndex && ff.MetaProtoIdx != 0 {
					// Not used for env; reject assert from unknown GETTABUP unless we guard env!
					return nil
				}
				// Check if assert env slot was provided in AssertCallPCs (we'll handle OP_GETTABUP assert cleanly via cold bail if no IC,
				// wait: if `assert(top, ...)` is on the HOT path of pop_disk_from and find_task, we MUST handle GETTABUP `assert` fast!).
			}
			// If it's a cold-branch call (like `error(...)`), we just skip GETTABUP and bail at the CALL!
			// Wait: what if GETTABUP itself had an __index metamethod on _ENV?
			// Only safe to skip GETTABUP if this path UNCONDITIONALLY hits the cold-bail CALL (which bails to lRestore BEFORE any side effect)!
			if !usedInAssert {
				// Mark cold-only path: clean becomes false (this path MUST hit coldBail CALL).
				markNext(pc+1, false)
			} else {
				// Guarded assert from _ENV requires env IC (stored in CalleeFieldICs[pc] with IsProtoVal=false, MetaICSlot=envNodeSlot, ShapeRef=holderRef, ProtoEpoch=dictGen)!
				ff, ok := sc.CalleeFieldICs[pc]
				if !ok || ff.ShapeRef == 0 || ff.MetaICSlot < 0 {
					return nil
				}
				markNext(pc+1, clean)
			}

		case bytecode.OP_CALL, bytecode.OP_TAILCALL:
			isTail := op == bytecode.OP_TAILCALL
			if isTail && w.K() {
				return nil
			}
			if tailStart >= 0 && pc >= tailStart {
				return nil
			}
			// Case 1: Guarded assert(x, ...) on hot path (`OP_CALL a, b>=2, c==1`).
			if !isTail && w.C() == 1 && w.B() >= 2 && sc.AssertCallPCs != nil && sc.AssertCallPCs[pc] {
				if plan.assertPCs == nil {
					plan.assertPCs = make(map[int]bool, 2)
				}
				plan.assertPCs[pc] = true
				markNext(pc+1, clean)
				continue
			}
			// Case 2: Depth-2 nested inlining of a pure monomorphic sub-callee!
			if depth == 0 && w.B() >= 1 && (isTail || w.C() == 1 || w.C() == 2) && sc.SubCalls != nil {
				if sub, ok := sc.SubCalls[pc]; ok && sub != nil && sub.MethodProto != p && sub.MethodProtoIdx != sc.MethodProtoIdx {
					subRegBase := regBase + maxStack
					if subPlan := analyzeGeneralDAG(sub, 1, subRegBase); subPlan != nil && !subPlan.hasWrites && w.B()-1 == subPlan.numParams {
						spc, isSelf := selfForCall[pc]
						dsc := &dagSubCall{
							sc:      sub,
							plan:    subPlan,
							regBase: subRegBase,
							isTail:  isTail,
							isSelf:  isSelf,
							selfPC:  spc,
						}
						if isSelf {
							if sub.ShapeRef == 0 {
								return nil
							}
							dsc.selfFF = ir.FieldFeedback{
								ShapeRef:   sub.ShapeRef,
								Slot:       sub.Slot,
								NoMeta:     sub.NoMeta,
								ProtoEpoch: sub.ProtoEpoch,
								IsProtoVal: sub.IsProtoVal,
							}
						}
						if plan.subCalls == nil {
							plan.subCalls = make(map[int]*dagSubCall, 2)
						}
						plan.subCalls[pc] = dsc
						if isTail {
							if clean {
								cleanReturns++
							}
							if subPlan.hasReturn1 {
								plan.hasReturn1 = true
							}
							if subPlan.hasReturn0 {
								plan.hasReturn0 = true
							}
						} else {
							markNext(pc+1, clean)
						}
						continue
					}
				}
			}
			// Case 3: Cold-branch void error statement (`error(...)` via OP_GETTABUP, C == 1).
			// Never treat OP_TAILCALL, OP_SELF, OP_GETUPVAL, or value-returning OP_CALL as a
			// "cold bail", since those are usually hot recursive/delegation paths that would
			// double-execute work before bailing to lRestore!
			if op != bytecode.OP_CALL || w.C() != 1 {
				return nil
			}
			isTabUpErr := false
			for back := pc - 1; back >= 0 && back >= pc-4; back-- {
				bw := code[back]
				if bw.Op() == bytecode.OP_GETTABUP && bw.A() == w.A() {
					isTabUpErr = true
					break
				}
				if bw.Op() == bytecode.OP_JMP || bw.Op() == bytecode.OP_CALL || bw.Op() == bytecode.OP_TAILCALL ||
					bw.Op() == bytecode.OP_RETURN0 || bw.Op() == bytecode.OP_RETURN1 || bw.Op() == bytecode.OP_RETURN ||
					bw.A() == w.A() {
					break
				}
			}
			if !isTabUpErr {
				return nil
			}
			if plan.coldBails == nil {
				plan.coldBails = make(map[int]bool, 2)
			}
			plan.coldBails[pc] = true
			// Does NOT propagate cleanReach past a cold bailout (control always leaves inline path here).

		case bytecode.OP_RETURN0:
			if clean {
				cleanReturns++
				plan.hasReturn0 = true
			}

		case bytecode.OP_RETURN1:
			if clean {
				cleanReturns++
				plan.hasReturn1 = true
			}

		case bytecode.OP_RETURN:
			if w.B() != 1 && w.B() != 2 {
				return nil
			}
			if clean {
				cleanReturns++
				if w.B() == 2 {
					plan.hasReturn1 = true
				} else {
					plan.hasReturn0 = true
				}
			}

		default:
			return nil
		}
	}

	if cleanReturns == 0 {
		return nil
	}
	plan.reach = reach
	return plan
}

func dagConstSupported(p *bytecode.Proto, constVals []uint64, idx int) bool {
	if idx < 0 || idx >= len(p.Consts) {
		return false
	}
	switch p.Consts[idx].Kind {
	case bytecode.ConstNil, bytecode.ConstFalse, bytecode.ConstTrue, bytecode.ConstInt, bytecode.ConstFloat:
		return true
	case bytecode.ConstString:
		return len(constVals) >= (idx+1)*2 && constVals[idx*2+1] != 0
	default:
		return false
	}
}

func dagConstBitsTag(p *bytecode.Proto, constVals []uint64, idx int) (uint64, uint64) {
	k := p.Consts[idx]
	switch k.Kind {
	case bytecode.ConstNil:
		return 0, tagNil
	case bytecode.ConstFalse:
		return 0, tagFalse
	case bytecode.ConstTrue:
		return 0, tagTrue
	case bytecode.ConstInt:
		return uint64(k.Int), tagInt
	case bytecode.ConstFloat:
		return math.Float64bits(k.Float), tagFloat
	case bytecode.ConstString:
		return constVals[idx*2], constVals[idx*2+1]
	default:
		return 0, tagNil
	}
}
