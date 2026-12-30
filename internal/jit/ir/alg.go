package ir

import (
	"fmt"
	"strings"
	"time"
)

// AlgFlags controls the SSA algorithmic optimization framework and individual rules.
type AlgFlags uint32

const (
	AlgEnabled    AlgFlags = 1 << iota // Master switch for algorithmic loop rewrites
	AlgR1ArithRed                      // R1: exact 64-bit integer arithmetic progression reduction O(1)/chunk
	AlgR2Affine                        // R2: single-state affine recurrence via binary exponentiation O(log(k+1))/chunk
	AlgR3LinRec2                       // R3: 2-state affine linear recurrence via binary exponentiation O(log(k+1))/chunk
	AlgR4FloatExact                    // R4: exact IEEE-754 dyadic/integer float reductions (#58/#60)
	AlgR5ArrRed                        // R5: read-only dense integer array repeated reduction O(nm) -> O(n) per chunk
	AlgR6DeadStore                     // R6: periodic dead-overwrite ring-store prefix skip (wrap-safe suffix)
	AlgR7PeriodicSeq                   // R7: generalized periodic sequence reduction (str/arrInt, any P, stride, sum/xor/min/max)
	AlgDryRun                          // Analyze & record telemetry only; do not attach AlgPlan or emit fast path
	AlgTrace                           // Emit runtime execution/fallback counter updates (diagnostic mode)

	AlgDefault = AlgEnabled | AlgR1ArithRed | AlgR2Affine | AlgR3LinRec2 | AlgR4FloatExact | AlgR5ArrRed | AlgR6DeadStore | AlgR7PeriodicSeq
)

// ParseAlgFlags parses MOELUA_JIT_ALG ("", "all", "default", "off", "0", "dry", "r1", "r2", "r3", "r4", "floatred", "r5", "arrred", "r6", "deadstore", "r7", "periodic",
// or comma-separated combinations like "r1,dry") plus optional diagnostic trace mode.
func ParseAlgFlags(spec string, diag bool) AlgFlags {
	s := strings.TrimSpace(strings.ToLower(spec))
	var f AlgFlags
	switch s {
	case "", "all", "default":
		f = AlgDefault
	case "off", "0", "none", "false":
		f = 0
	default:
		for _, tok := range strings.Split(s, ",") {
			switch strings.TrimSpace(tok) {
			case "", "all", "default":
				f |= AlgDefault
			case "off", "0", "none", "false":
				f = 0
			case "r1":
				f |= AlgEnabled | AlgR1ArithRed
			case "r2":
				f |= AlgEnabled | AlgR2Affine
			case "r3":
				f |= AlgEnabled | AlgR3LinRec2
			case "r4", "floatred":
				f |= AlgEnabled | AlgR4FloatExact
			case "r5", "arrred":
				f |= AlgEnabled | AlgR5ArrRed
			case "r6", "deadstore":
				f |= AlgEnabled | AlgR6DeadStore
			case "r7", "periodic":
				f |= AlgEnabled | AlgR7PeriodicSeq
			case "dry", "dryrun":
				f |= AlgDryRun
			case "trace", "diag":
				f |= AlgTrace
			}
		}
		if f&AlgDryRun != 0 && f&(AlgR1ArithRed|AlgR2Affine|AlgR3LinRec2|AlgR4FloatExact|AlgR5ArrRed|AlgR6DeadStore|AlgR7PeriodicSeq) == 0 {
			f |= AlgDefault
		}
	}
	if diag {
		f |= AlgTrace
	}
	return f
}

// AlgKind identifies an SSA-derived algorithmic loop replacement rule.
type AlgKind uint8

const (
	AlgNone AlgKind = iota
	AlgR1IntArithRed
	AlgR2AffineRecur
	AlgR3LinRec2Recur
	AlgR4ExactFloatRed
	AlgR5DenseIntArrRed
	AlgR6PeriodicDeadStore
	AlgR7PeriodicSeqRed
)

func (k AlgKind) String() string {
	switch k {
	case AlgR1IntArithRed:
		return "R1"
	case AlgR2AffineRecur:
		return "R2"
	case AlgR3LinRec2Recur:
		return "R3"
	case AlgR4ExactFloatRed:
		return "R4"
	case AlgR5DenseIntArrRed:
		return "R5"
	case AlgR6PeriodicDeadStore:
		return "R6"
	case AlgR7PeriodicSeqRed:
		return "R7"
	default:
		return "none"
	}
}

// AlgR4SubKind identifies the exact IEEE-754 float reduction sub-pattern carried by AlgPlan.
type AlgR4SubKind uint8

const (
	AlgR4None AlgR4SubKind = iota
	AlgR4PureAddFInv
	AlgR4PureAddFIdx
	AlgR4SlotAddFInv
	AlgR4PredAddFInv
	AlgR4SwapAddF
)

// AlgRejectReason records why a loop was declined or fell back by the algorithmic optimizer.
type AlgRejectReason uint8

const (
	AlgRejectNone AlgRejectReason = iota
	AlgRejectDisabled
	AlgRejectDryRun
	AlgRejectNotSingleBlockFor
	AlgRejectSideEffectOrOp
	AlgRejectStateShape
	AlgRejectNonlinear
	AlgRejectUnsupportedMask
	AlgRejectRegPressure
	AlgRejectUnrecognized
)

func (r AlgRejectReason) String() string {
	switch r {
	case AlgRejectNone:
		return "none"
	case AlgRejectDisabled:
		return "disabled"
	case AlgRejectDryRun:
		return "dry_run"
	case AlgRejectNotSingleBlockFor:
		return "not_single_block_for"
	case AlgRejectSideEffectOrOp:
		return "side_effect_or_unsupported_op"
	case AlgRejectStateShape:
		return "unsupported_state_shape"
	case AlgRejectNonlinear:
		return "nonlinear_expr"
	case AlgRejectUnsupportedMask:
		return "unsupported_mask"
	case AlgRejectRegPressure:
		return "reg_pressure"
	case AlgRejectUnrecognized:
		return "unrecognized"
	default:
		return "unknown"
	}
}

// AlgPlan is a backend-shared, read-only mathematical replacement plan attached to LoopRegion.
// Both AMD64 and ARM64 emitters consume the exact same proven plan.
type AlgPlan struct {
	Kind         AlgKind
	IdxVar       int
	StateVar     int
	HasConstStep bool
	ConstStep    int64
	StepVal      ValID

	// R1: s' = s + k*(a*i0 + b) + a*d*T(k), T(k) = k*(k-1)/2 (exact 64-bit wrapping ring math).
	R1AConst bool
	R1AImm   int64
	R1AVal   ValID
	R1BConst bool
	R1BImm   int64
	R1BVal   ValID

	// R2: x' = (a^k * x + c*(a^k - 1)/(a - 1)) [& mask] (computed via binary exponentiation mod 2^64).
	R2AConst    bool
	R2AImm      int64
	R2AVal      ValID
	R2CConst    bool
	R2CImm      int64
	R2CVal      ValID
	R2HasMask   bool
	R2MaskConst bool
	R2MaskImm   uint64
	R2MaskVal   ValID

	// R3: (x', y') = (a*x + b*y + e, c*x + d*y + f) mod 2^64 via binary exponentiation.
	// StateVar holds xVar; R3StateVar2 holds yVar.
	R3StateVar2 int
	R3HasAffine bool
	R3AConst    bool
	R3AImm      int64
	R3AVal      ValID
	R3BConst    bool
	R3BImm      int64
	R3BVal      ValID
	R3CConst    bool
	R3CImm      int64
	R3CVal      ValID
	R3DConst    bool
	R3DImm      int64
	R3DVal      ValID
	R3EConst    bool
	R3EImm      int64
	R3EVal      ValID
	R3FConst    bool
	R3FImm      int64
	R3FVal      ValID

	// R4: exact IEEE-754 dyadic/integer float reductions (#58/#60).
	R4Kind   AlgR4SubKind
	R4AccVar int
	R4InvVal ValID
	R4Offset int64
	R4Slot   SlotAddFInv

	// Predicated periodic reduction (R1 int or R4 float):
	// if (idx & PredMask) == PredTarget (PredMod == 0) or (idx % PredMod) == PredTarget.
	PredPeriodic bool
	PredShift    uint8
	PredMask     int64
	PredMod      int64
	PredTarget   int64
	PredInvConst bool
	PredInvImm   int64
	PredInvVal   ValID
	PredIsSlot   bool
	PredTblVal   ValID
	PredShape    uint32
	PredSlotIdx  int32

	// K-periodic TTable cyclic rotation reduction (R4SwapAddF, 2 <= SwapK <= 4):
	// s = s + t_0.x; t_0,...,t_{K-1} = t_1,...,t_{K-1},t_0.
	SwapTblA  int
	SwapTblB  int
	SwapTbls  [4]int
	SwapK     int
	SwapShape uint32
	SwapSlot  int32

	// R5: read-only dense integer array repeated reduction O(nm) -> O(n) per chunk.
	R5ArrVal     ValID
	R5LoVal      ValID
	R5HiVal      ValID
	R5ScaleConst bool
	R5ScaleImm   int64
	R5ScaleVal   ValID

	// R6: periodic dead-overwrite ring-store prefix skip (wrap-safe suffix).
	R6ArrSlot uint8
	R6Period  int64
	R6Base    int64

	MinSteps int64
	Trace    bool
	Summary  string
}

// R3Subring reports whether a homogeneous constant 2x2 R3 plan lies in the commutative
// subring u*I + v*J where J = [[0,1],[1,1]] (or swapped [[1,1],[1,0]]), allowing zero-spill
// modular exponentiation with 3 fewer multiplies per squaring step.
func (p *AlgPlan) R3Subring() (u, v int64, swap bool, ok bool) {
	if p == nil || p.Kind != AlgR3LinRec2Recur || p.R3HasAffine {
		return 0, 0, false, false
	}
	if !p.R3AConst || !p.R3BConst || !p.R3CConst || !p.R3DConst {
		return 0, 0, false, false
	}
	if p.R3BImm != p.R3CImm {
		return 0, 0, false, false
	}
	if p.R3DImm == p.R3AImm+p.R3BImm {
		return p.R3AImm, p.R3BImm, false, true
	}
	if p.R3AImm == p.R3DImm+p.R3BImm {
		return p.R3DImm, p.R3BImm, true, true
	}
	return 0, 0, false, false
}

// AlgRuleStats collects compile-time and optional runtime telemetry for one rule.
type AlgRuleStats struct {
	Identified uint64
	Emitted    uint64
	Executed   uint64
	Fallbacks  uint64
	CodeBytes  uint64
	CompileNs  uint64
	Rejected   map[AlgRejectReason]uint64
}

func (s *AlgRuleStats) addReject(r AlgRejectReason) {
	if s.Rejected == nil {
		s.Rejected = make(map[AlgRejectReason]uint64, 4)
	}
	s.Rejected[r]++
}

// AlgDecision logs one loop analysis outcome for traceability and SSA decision reports.
type AlgDecision struct {
	LineDefined int
	EntryPC     int
	Kind        AlgKind
	Accepted    bool
	Reason      AlgRejectReason
	Summary     string
	CodeBytes   int
	CompileNs   int64
}

// AlgReport aggregates rule statistics and decisions for a State.
type AlgReport struct {
	Flags     AlgFlags
	R1        AlgRuleStats
	R2        AlgRuleStats
	R3        AlgRuleStats
	R4        AlgRuleStats
	R5        AlgRuleStats
	R6        AlgRuleStats
	R7        AlgRuleStats
	Decisions []AlgDecision
}

// RecordDecision records a decision in r and updates the corresponding rule stats.
func (r *AlgReport) RecordDecision(d AlgDecision) {
	if r == nil {
		return
	}
	r.Decisions = append(r.Decisions, d)
	if !d.Accepted && d.Reason != AlgRejectNone {
		switch d.Kind {
		case AlgR1IntArithRed:
			r.R1.addReject(d.Reason)
		case AlgR2AffineRecur:
			r.R2.addReject(d.Reason)
		case AlgR3LinRec2Recur:
			r.R3.addReject(d.Reason)
		case AlgR4ExactFloatRed:
			r.R4.addReject(d.Reason)
		case AlgR5DenseIntArrRed:
			r.R5.addReject(d.Reason)
		case AlgR6PeriodicDeadStore:
			r.R6.addReject(d.Reason)
		case AlgR7PeriodicSeqRed:
			r.R7.addReject(d.Reason)
		default:
			r.R1.addReject(d.Reason)
			r.R2.addReject(d.Reason)
			r.R3.addReject(d.Reason)
			r.R4.addReject(d.Reason)
			r.R5.addReject(d.Reason)
			r.R6.addReject(d.Reason)
			r.R7.addReject(d.Reason)
		}
	}
}

// RecordEmit records backend code emission bytes for an accepted plan.
func (r *AlgReport) RecordEmit(kind AlgKind, codeBytes int, rej AlgRejectReason) {
	if r == nil {
		return
	}
	var st *AlgRuleStats
	switch kind {
	case AlgR1IntArithRed:
		st = &r.R1
	case AlgR2AffineRecur:
		st = &r.R2
	case AlgR3LinRec2Recur:
		st = &r.R3
	case AlgR4ExactFloatRed:
		st = &r.R4
	case AlgR5DenseIntArrRed:
		st = &r.R5
	case AlgR6PeriodicDeadStore:
		st = &r.R6
	case AlgR7PeriodicSeqRed:
		st = &r.R7
	default:
		return
	}
	if rej != AlgRejectNone {
		st.addReject(rej)
		return
	}
	st.Emitted++
	if codeBytes > 0 {
		st.CodeBytes += uint64(codeBytes)
	}
}

// invExpr represents a pure, side-effect-free loop-invariant integer expression tree
// that can be constant-folded symbolically and materialized into reg.Preheader only if accepted.
type invExpr struct {
	isConst bool
	imm     int64
	isVal   bool
	val     ValID
	op      Op
	lhs     *invExpr
	rhs     *invExpr
}

func invConst(c int64) *invExpr { return &invExpr{isConst: true, imm: c} }
func invVal(v ValID) *invExpr   { return &invExpr{isVal: true, val: v} }

func (e *invExpr) isZero() bool { return e == nil || (e.isConst && e.imm == 0) }
func (e *invExpr) isOne() bool  { return e != nil && e.isConst && e.imm == 1 }

func invBin(op Op, a, b *invExpr) *invExpr {
	if a == nil {
		a = invConst(0)
	}
	if b == nil {
		b = invConst(0)
	}
	if a.isConst && b.isConst {
		switch op {
		case OpAddI:
			return invConst(a.imm + b.imm)
		case OpSubI:
			return invConst(a.imm - b.imm)
		case OpMulI:
			return invConst(a.imm * b.imm)
		case OpAndI:
			return invConst(a.imm & b.imm)
		case OpOrI:
			return invConst(a.imm | b.imm)
		case OpXorI:
			return invConst(a.imm ^ b.imm)
		case OpShlI:
			if b.imm >= 0 && b.imm < 64 {
				return invConst(a.imm << uint(b.imm))
			} else if b.imm < 0 && b.imm > -64 {
				return invConst(int64(uint64(a.imm) >> uint(-b.imm)))
			}
			return invConst(0)
		case OpShrI:
			if b.imm >= 0 && b.imm < 64 {
				return invConst(int64(uint64(a.imm) >> uint(b.imm)))
			} else if b.imm < 0 && b.imm > -64 {
				return invConst(a.imm << uint(-b.imm))
			}
			return invConst(0)
		}
	}
	switch op {
	case OpAddI:
		if a.isZero() {
			return b
		}
		if b.isZero() {
			return a
		}
	case OpSubI:
		if b.isZero() {
			return a
		}
		if a.isZero() {
			return invNeg(b)
		}
	case OpMulI:
		if a.isZero() || b.isZero() {
			return invConst(0)
		}
		if a.isOne() {
			return b
		}
		if b.isOne() {
			return a
		}
		if a.isConst && a.imm == -1 {
			return invNeg(b)
		}
		if b.isConst && b.imm == -1 {
			return invNeg(a)
		}
	case OpShlI:
		if b.isZero() {
			return a
		}
		if a.isZero() {
			return invConst(0)
		}
	}
	return &invExpr{op: op, lhs: a, rhs: b}
}

func invNeg(a *invExpr) *invExpr {
	if a.isZero() {
		return invConst(0)
	}
	if a.isConst {
		return invConst(-a.imm)
	}
	if a.op == OpNegI && a.lhs != nil {
		return a.lhs
	}
	return &invExpr{op: OpNegI, lhs: a}
}

// linForm represents sCoeff*state + iCoeff*idx + cTerm (mod 2^64), where all three
// coefficients are pure loop-invariant integer expressions.
type linForm struct {
	sCoeff *invExpr
	iCoeff *invExpr
	cTerm  *invExpr
}

func linZero() linForm { return linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(0)} }
func (l linForm) isInvariant() bool {
	return l.sCoeff.isZero() && l.iCoeff.isZero()
}

func linAdd(a, b linForm) linForm {
	return linForm{
		sCoeff: invBin(OpAddI, a.sCoeff, b.sCoeff),
		iCoeff: invBin(OpAddI, a.iCoeff, b.iCoeff),
		cTerm:  invBin(OpAddI, a.cTerm, b.cTerm),
	}
}

func linSub(a, b linForm) linForm {
	return linForm{
		sCoeff: invBin(OpSubI, a.sCoeff, b.sCoeff),
		iCoeff: invBin(OpSubI, a.iCoeff, b.iCoeff),
		cTerm:  invBin(OpSubI, a.cTerm, b.cTerm),
	}
}

func linNeg(a linForm) linForm {
	return linForm{
		sCoeff: invNeg(a.sCoeff),
		iCoeff: invNeg(a.iCoeff),
		cTerm:  invNeg(a.cTerm),
	}
}

func linScale(k *invExpr, a linForm) linForm {
	return linForm{
		sCoeff: invBin(OpMulI, k, a.sCoeff),
		iCoeff: invBin(OpMulI, k, a.iCoeff),
		cTerm:  invBin(OpMulI, k, a.cTerm),
	}
}

func materializeInv(reg *LoopRegion, e *invExpr) (isConst bool, imm int64, val ValID) {
	if e == nil || e.isZero() {
		return true, 0, NoVal
	}
	if e.isConst {
		return true, e.imm, NoVal
	}
	if e.isVal {
		return false, 0, e.val
	}
	emitArg := func(child *invExpr) ValID {
		ic, cimm, cv := materializeInv(reg, child)
		if !ic {
			return cv
		}
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpConstInt && pi.ImmI == cimm {
				return pi.ID
			}
		}
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpConstInt,
			Type:     TInt,
			ImmI:     cimm,
			UpvalIdx: -1,
		})
		return id
	}
	if e.op == OpNegI {
		lv := emitArg(e.lhs)
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpNegI,
			Type:     TInt,
			Args:     [3]ValID{lv, NoVal, NoVal},
			NumArgs:  1,
			UpvalIdx: -1,
		})
		return false, 0, id
	}
	lv := emitArg(e.lhs)
	rv := emitArg(e.rhs)
	id := reg.newVal()
	reg.Preheader = append(reg.Preheader, Inst{
		ID:       id,
		Op:       e.op,
		Type:     TInt,
		Args:     [3]ValID{lv, rv, NoVal},
		NumArgs:  2,
		UpvalIdx: -1,
	})
	return false, 0, id
}

func isValidContiguousMask(m int64) bool {
	if uint64(m) == ^uint64(0) {
		return true
	}
	return m > 0 && (uint64(m)&(uint64(m)+1)) == 0
}

func sameInvExpr(a, b *invExpr) bool {
	if a == nil || b == nil {
		return a == b
	}
	if a.isConst && b.isConst {
		return a.imm == b.imm
	}
	if a.isVal && b.isVal {
		return a.val == b.val
	}
	if a.op != 0 && a.op == b.op {
		return sameInvExpr(a.lhs, b.lhs) && sameInvExpr(a.rhs, b.rhs)
	}
	return false
}

func formatInv(e *invExpr) string {
	if e == nil || e.isZero() {
		return "0"
	}
	if e.isConst {
		return fmt.Sprintf("%d", e.imm)
	}
	if e.isVal {
		return fmt.Sprintf("v%d", e.val)
	}
	if e.op == OpNegI {
		return "(-" + formatInv(e.lhs) + ")"
	}
	return fmt.Sprintf("(%s op%d %s)", formatInv(e.lhs), e.op, formatInv(e.rhs))
}

type algCtx struct {
	reg      *LoopRegion
	idxVar   int
	stateVar int
	preDefs  map[ValID]*Inst
	bodyDefs map[ValID]*Inst
}

func (c *algCtx) evalLinear(id ValID, stripMask *invExpr, depth int) (linForm, AlgRejectReason) {
	if depth > 64 {
		return linZero(), AlgRejectNonlinear
	}
	if pi, ok := c.preDefs[id]; ok {
		if pi.Op == OpConstInt {
			return linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(pi.ImmI)}, AlgRejectNone
		}
		if pi.Type == TInt {
			return linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invVal(pi.ID)}, AlgRejectNone
		}
		return linZero(), AlgRejectSideEffectOrOp
	}
	in, ok := c.bodyDefs[id]
	if !ok || in == nil {
		return linZero(), AlgRejectSideEffectOrOp
	}
	switch in.Op {
	case OpConstInt:
		return linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(in.ImmI)}, AlgRejectNone
	case OpGetVar:
		if int(in.AuxIdx) == c.idxVar {
			return linForm{sCoeff: invConst(0), iCoeff: invConst(1), cTerm: invConst(0)}, AlgRejectNone
		}
		if int(in.AuxIdx) == c.stateVar {
			return linForm{sCoeff: invConst(1), iCoeff: invConst(0), cTerm: invConst(0)}, AlgRejectNone
		}
		return linZero(), AlgRejectStateShape
	case OpAddIImm:
		l, rej := c.evalLinear(in.Args[0], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		return linAdd(l, linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(in.ImmI)}), AlgRejectNone
	case OpNegI:
		l, rej := c.evalLinear(in.Args[0], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		return linNeg(l), AlgRejectNone
	case OpAddI, OpSubI:
		l, rej := c.evalLinear(in.Args[0], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		r, rej := c.evalLinear(in.Args[1], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		if in.Op == OpAddI {
			return linAdd(l, r), AlgRejectNone
		}
		return linSub(l, r), AlgRejectNone
	case OpMulI:
		l, rej := c.evalLinear(in.Args[0], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		r, rej := c.evalLinear(in.Args[1], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		if l.isInvariant() {
			return linScale(l.cTerm, r), AlgRejectNone
		}
		if r.isInvariant() {
			return linScale(r.cTerm, l), AlgRejectNone
		}
		return linZero(), AlgRejectNonlinear
	case OpShlI, OpShrI:
		l, rej := c.evalLinear(in.Args[0], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		r, rej := c.evalLinear(in.Args[1], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		if l.isInvariant() && r.isInvariant() {
			return linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invBin(in.Op, l.cTerm, r.cTerm)}, AlgRejectNone
		}
		if r.isInvariant() && r.cTerm.isConst {
			sh := r.cTerm.imm
			if in.Op == OpShrI {
				sh = -sh
			}
			if sh >= 0 && sh <= 63 {
				return linScale(invConst(int64(uint64(1)<<uint(sh))), l), AlgRejectNone
			}
		}
		return linZero(), AlgRejectNonlinear
	case OpAndI, OpOrI, OpXorI:
		l, rej := c.evalLinear(in.Args[0], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		r, rej := c.evalLinear(in.Args[1], stripMask, depth+1)
		if rej != AlgRejectNone {
			return linZero(), rej
		}
		if l.isInvariant() && r.isInvariant() {
			return linForm{sCoeff: invConst(0), iCoeff: invConst(0), cTerm: invBin(in.Op, l.cTerm, r.cTerm)}, AlgRejectNone
		}
		if in.Op == OpAndI && stripMask != nil {
			if r.isInvariant() && sameInvExpr(r.cTerm, stripMask) {
				return l, AlgRejectNone
			}
			if l.isInvariant() && sameInvExpr(l.cTerm, stripMask) {
				return r, AlgRejectNone
			}
		}
		return linZero(), AlgRejectNonlinear
	default:
		return linZero(), AlgRejectSideEffectOrOp
	}
}

// AnalyzeAlgPlan inspects reg using pure SSA dataflow and attaches a read-only AlgPlan
// when a provably equivalent R1/R2/R3/R4 replacement applies. Safe under DryRun and AlgFlags==0.
func AnalyzeAlgPlan(reg *LoopRegion, flags AlgFlags, sink *AlgReport) {
	if reg == nil {
		return
	}
	if flags&AlgEnabled == 0 || flags&(AlgR1ArithRed|AlgR2Affine|AlgR3LinRec2|AlgR4FloatExact|AlgR5ArrRed|AlgR6DeadStore|AlgR7PeriodicSeq) == 0 {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectDisabled})
		}
		return
	}
	t0 := time.Now()
	if reg.Kind == LoopForInt && reg.HasInnerFor && !reg.HasInnerWhile && len(reg.Blocks) == 4 {
		if flags&AlgR5ArrRed != 0 {
			tryAnalyzeR5(reg, flags, sink, t0)
		}
		return
	}
	if reg.Kind == LoopForInt && !reg.HasInnerFor && !reg.HasInnerWhile && len(reg.Blocks) == 3 && reg.Vec == nil {
		if tryAnalyzeR7PeriodicSeq(reg, flags, sink, t0) {
			return
		}
		if pp, ok := MatchPredPeriodicAdd(reg); ok {
			idxVar := 0
			for i, lv := range reg.Vars {
				if lv.IsForIdx {
					idxVar = i
					break
				}
			}
			if pp.IsFloat && flags&AlgR4FloatExact != 0 {
				summary := fmt.Sprintf("R4(PredAddFInv): if (idx&%d)==%d then v%d += inv (slot=%v)", pp.Mask, pp.Target, pp.AccVar, pp.IsSlot)
				if sink != nil {
					sink.R4.Identified++
				}
				if flags&AlgDryRun != 0 {
					dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR4ExactFloatRed, Accepted: false, Reason: AlgRejectDryRun, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
					reg.AlgDiag = dec
					if sink != nil {
						sink.RecordDecision(*dec)
						sink.R4.CompileNs += uint64(dec.CompileNs)
					}
					return
				}
				reg.Alg = &AlgPlan{
					Kind: AlgR4ExactFloatRed, R4Kind: AlgR4PredAddFInv,
					IdxVar: idxVar, R4AccVar: pp.AccVar, R4InvVal: pp.InvVal,
					HasConstStep: reg.HasConstStep, ConstStep: reg.ConstStep,
					PredPeriodic: true, PredShift: pp.Shift, PredMask: pp.Mask, PredMod: pp.Mod, PredTarget: pp.Target,
					PredIsSlot: pp.IsSlot, PredTblVal: pp.TblVal, PredShape: pp.ShapeRef, PredSlotIdx: pp.SlotIdx,
					MinSteps: 4, Trace: flags&AlgTrace != 0, Summary: summary,
				}
				dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR4ExactFloatRed, Accepted: true, Reason: AlgRejectNone, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
				reg.AlgDiag = dec
				if sink != nil {
					sink.RecordDecision(*dec)
					sink.R4.CompileNs += uint64(dec.CompileNs)
				}
				return
			}
			if !pp.IsFloat && flags&AlgR1ArithRed != 0 {
				summary := fmt.Sprintf("R1(PredPeriodic): if (idx&%d)==%d then v%d += inv", pp.Mask, pp.Target, pp.AccVar)
				if sink != nil {
					sink.R1.Identified++
				}
				if flags&AlgDryRun != 0 {
					dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Accepted: false, Reason: AlgRejectDryRun, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
					reg.AlgDiag = dec
					if sink != nil {
						sink.RecordDecision(*dec)
						sink.R1.CompileNs += uint64(dec.CompileNs)
					}
					return
				}
				reg.Alg = &AlgPlan{
					Kind: AlgR1IntArithRed, IdxVar: idxVar, StateVar: pp.AccVar,
					HasConstStep: reg.HasConstStep, ConstStep: reg.ConstStep,
					PredPeriodic: true, PredShift: pp.Shift, PredMask: pp.Mask, PredMod: pp.Mod, PredTarget: pp.Target,
					PredInvConst: pp.InvConst, PredInvImm: pp.InvImm, PredInvVal: pp.InvVal,
					MinSteps: 2, Trace: flags&AlgTrace != 0, Summary: summary,
				}
				dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Accepted: true, Reason: AlgRejectNone, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
				reg.AlgDiag = dec
				if sink != nil {
					sink.RecordDecision(*dec)
					sink.R1.CompileNs += uint64(dec.CompileNs)
				}
				return
			}
		}
	}
	if reg.Kind != LoopForInt || reg.HasInnerFor || reg.HasInnerWhile || len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectNotSingleBlockFor})
		}
		return
	}
	if reg.Vec == nil && isZeroBodyLoopAlg(reg) {
		if flags&AlgR1ArithRed != 0 {
			summary := "R1(ZeroBody): empty counted loop"
			if sink != nil {
				sink.R1.Identified++
			}
			if flags&AlgDryRun != 0 {
				dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Accepted: false, Reason: AlgRejectDryRun, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
				reg.AlgDiag = dec
				if sink != nil {
					sink.RecordDecision(*dec)
					sink.R1.CompileNs += uint64(dec.CompileNs)
				}
				return
			}
			reg.ZeroBody = true
			reg.ZeroBodyTrace = flags&AlgTrace != 0
			dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Accepted: true, Reason: AlgRejectNone, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
			reg.AlgDiag = dec
			if sink != nil {
				sink.RecordDecision(*dec)
				sink.R1.CompileNs += uint64(dec.CompileNs)
			}
		} else if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Reason: AlgRejectDisabled})
		}
		return
	}
	if reg.Vec == nil {
		if idemp := matchIdempSlotStore(reg); idemp != nil {
			summary := fmt.Sprintf("IdempSlotStore: slot[%d] (shape=%d)", idemp.SlotIdx, idemp.ShapeRef)
			if flags&AlgDryRun != 0 {
				dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgNone, Accepted: false, Reason: AlgRejectDryRun, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
				reg.AlgDiag = dec
				if sink != nil {
					sink.RecordDecision(*dec)
				}
				return
			}
			idemp.Trace = flags&AlgTrace != 0
			reg.IdempStore = idemp
			dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgNone, Accepted: true, Reason: AlgRejectNone, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
			reg.AlgDiag = dec
			if sink != nil {
				sink.RecordDecision(*dec)
			}
			return
		}
		if tryAnalyzeR6DeadStore(reg, flags, sink, t0) {
			return
		}
		if flags&AlgR1ArithRed != 0 {
			if mni := matchMetaNewIndexInc(reg); mni != nil {
				summary := fmt.Sprintf("R1(MetaNewIndexInc): slot=%d delta=%d", mni.Slot, mni.Delta)
				if sink != nil {
					sink.R1.Identified++
				}
				if flags&AlgDryRun != 0 {
					dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Accepted: false, Reason: AlgRejectDryRun, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
					reg.AlgDiag = dec
					if sink != nil {
						sink.RecordDecision(*dec)
						sink.R1.CompileNs += uint64(dec.CompileNs)
					}
					return
				}
				mni.Trace = flags&AlgTrace != 0
				reg.MetaNewInc = mni
				dec := &AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR1IntArithRed, Accepted: true, Reason: AlgRejectNone, Summary: summary, CompileNs: time.Since(t0).Nanoseconds()}
				reg.AlgDiag = dec
				if sink != nil {
					sink.RecordDecision(*dec)
					sink.R1.CompileNs += uint64(dec.CompileNs)
				}
				return
			}
		}
	}
	if reg.Vec == nil && len(reg.Vars) == 2 {
		if tryAnalyzePeriodicStrByte(reg, flags, sink, t0) {
			return
		}
		if tryAnalyzeR7PeriodicSeq(reg, flags, sink, t0) {
			return
		}
		if flags&AlgR4FloatExact != 0 && tryAnalyzePeriodicAddFArr(reg, flags, sink, t0) {
			return
		}
	}
	if flags&AlgR4FloatExact != 0 && reg.Vec == nil {
		if tryAnalyzeR4(reg, flags, sink, t0) {
			return
		}
	}
	if flags&AlgR1ArithRed != 0 && reg.Vec == nil {
		if pp, ok := MatchPredPeriodicAdd(reg); ok && !pp.IsFloat {
			summary := fmt.Sprintf("R1(PredPeriodic): if (idx&%d)==%d then v%d += inv", pp.Mask, pp.Target, pp.AccVar)
			if sink != nil {
				sink.R1.Identified++
			}
			if flags&AlgDryRun != 0 {
				dec := &AlgDecision{
					EntryPC:   reg.EntryPC,
					Kind:      AlgR1IntArithRed,
					Accepted:  false,
					Reason:    AlgRejectDryRun,
					Summary:   summary,
					CompileNs: time.Since(t0).Nanoseconds(),
				}
				reg.AlgDiag = dec
				if sink != nil {
					sink.RecordDecision(*dec)
					sink.R1.CompileNs += uint64(dec.CompileNs)
				}
				return
			}
			idxVar := 0
			for i, lv := range reg.Vars {
				if lv.IsForIdx {
					idxVar = i
					break
				}
			}
			reg.Alg = &AlgPlan{
				Kind:         AlgR1IntArithRed,
				IdxVar:       idxVar,
				StateVar:     pp.AccVar,
				HasConstStep: reg.HasConstStep,
				ConstStep:    reg.ConstStep,
				PredPeriodic: true,
				PredShift:    pp.Shift,
				PredMask:     pp.Mask,
				PredMod:      pp.Mod,
				PredTarget:   pp.Target,
				PredInvConst: pp.InvConst,
				PredInvImm:   pp.InvImm,
				PredInvVal:   pp.InvVal,
				MinSteps:     2,
				Trace:        flags&AlgTrace != 0,
				Summary:      summary,
			}
			dec := &AlgDecision{
				EntryPC:   reg.EntryPC,
				Kind:      AlgR1IntArithRed,
				Accepted:  true,
				Reason:    AlgRejectNone,
				Summary:   summary,
				CompileNs: time.Since(t0).Nanoseconds(),
			}
			reg.AlgDiag = dec
			if sink != nil {
				sink.RecordDecision(*dec)
				sink.R1.CompileNs += uint64(dec.CompileNs)
			}
			return
		}
	}
	if len(reg.Vars) >= 3 {
		if flags&AlgR3LinRec2 == 0 {
			if sink != nil {
				sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Kind: AlgR3LinRec2Recur, Reason: AlgRejectDisabled})
			}
			return
		}
		tryAnalyzeR3(reg, flags, sink, t0)
		return
	}
	if flags&(AlgR1ArithRed|AlgR2Affine) == 0 {
		return
	}
	if len(reg.Vars) != 2 {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectStateShape})
		}
		return
	}
	idxVar, stateVar := -1, -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			idxVar = i
			continue
		}
		if lv.Type != TInt || !lv.Written || lv.ZeroInit {
			if sink != nil {
				sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectStateShape})
			}
			return
		}
		stateVar = i
	}
	if idxVar < 0 || stateVar < 0 {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectStateShape})
		}
		return
	}

	preDefs := make(map[ValID]*Inst, len(reg.Preheader))
	stepVal := NoVal
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		preDefs[pi.ID] = pi
		if pi.Op == OpLoopStep {
			stepVal = pi.ID
		}
	}
	if !reg.HasConstStep && stepVal == NoVal {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectStateShape})
		}
		return
	}

	blk := reg.Blocks[0]
	bodyDefs := make(map[ValID]*Inst, len(blk.Insts))
	var setInst *Inst
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpConstInt, OpGetVar, OpAddIImm, OpAddI, OpSubI, OpMulI, OpNegI, OpAndI, OpOrI, OpXorI, OpShlI, OpShrI:
			bodyDefs[in.ID] = in
		case OpSetVar:
			if int(in.AuxIdx) != stateVar || setInst != nil {
				if sink != nil {
					sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectStateShape})
				}
				return
			}
			setInst = in
		default:
			if sink != nil {
				sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectSideEffectOrOp})
			}
			return
		}
	}
	if setInst == nil {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectStateShape})
		}
		return
	}

	ctx := &algCtx{
		reg:      reg,
		idxVar:   idxVar,
		stateVar: stateVar,
		preDefs:  preDefs,
		bodyDefs: bodyDefs,
	}

	// Hook points for R1 (p66) and R2 (p67).
	if flags&AlgR1ArithRed != 0 {
		if tryAnalyzeR1(ctx, setInst, stepVal, flags, sink, t0) {
			return
		}
	}
	if flags&AlgR2Affine != 0 {
		if tryAnalyzeR2(ctx, setInst, stepVal, flags, sink, t0) {
			return
		}
	}
	_ = ctx
}

func matchMetaNewIndexInc(reg *LoopRegion) *MetaNewIndexPlan {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || reg.HasInnerFor || reg.HasInnerWhile {
		return nil
	}
	if len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return nil
	}
	if !reg.HasConstStep || (reg.ConstStep != 1 && reg.ConstStep != -1) || len(reg.Vars) != 1 || !reg.Vars[0].IsForIdx {
		return nil
	}
	preTbl := make(map[ValID]bool, 4)
	preType := make(map[ValID]Type, 8)
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		preType[pi.ID] = pi.Type
		if pi.Op == OpUnboxTable {
			preTbl[pi.ID] = true
		}
	}
	var mni *Inst
	for i := range reg.Blocks[0].Insts {
		in := &reg.Blocks[0].Insts[i]
		if in.Dead {
			continue
		}
		if in.Op != OpGuardMetaNewIndexInc || mni != nil {
			return nil
		}
		mni = in
	}
	if mni == nil || !preTbl[mni.Args[0]] {
		return nil
	}
	valID := NoVal
	valIsFloat := false
	if mni.NumArgs >= 2 && mni.Args[1] != NoVal {
		vt := preType[mni.Args[1]]
		if vt != TFloat && vt != TInt {
			return nil
		}
		valID = mni.Args[1]
		valIsFloat = vt == TFloat
	}
	return &MetaNewIndexPlan{
		TblVal:     mni.Args[0],
		Val:        valID,
		ValIsFloat: valIsFloat,
		ShapeRef:    mni.AuxU32,
		OwnShapeRef: uint32(uint64(mni.ImmI2) >> 32),
		ICSlot:      mni.AuxIdx,
		Slot:        int32(mni.ImmI),
		ProtoIdx:    uint32(mni.ImmI2),
		Delta:       int64(mni.ImmU),
	}
}

func isZeroBodyLoopAlg(reg *LoopRegion) bool {
	if reg == nil || reg.Kind != LoopForInt || reg.Vec != nil || len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		return false
	}
	for i := range reg.Blocks[0].Insts {
		if !reg.Blocks[0].Insts[i].Dead {
			return false
		}
	}
	return true
}

func tryAnalyzePeriodicStrByte(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	ps := matchPeriodicStrByte(reg)
	if ps == nil {
		return false
	}
	var kind AlgKind
	var rule *AlgRuleStats
	var enabled bool
	if ps.IsFloat {
		kind = AlgR4ExactFloatRed
		enabled = flags&AlgR4FloatExact != 0
		if sink != nil {
			rule = &sink.R4
		}
	} else {
		kind = AlgR1IntArithRed
		enabled = flags&AlgR1ArithRed != 0
		if sink != nil {
			rule = &sink.R1
		}
	}
	if !enabled {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Kind: kind, Reason: AlgRejectDisabled})
		}
		return true
	}
	summary := fmt.Sprintf("PeriodicStrByte(period=%d, float=%v)", ps.Period, ps.IsFloat)
	if rule != nil {
		rule.Identified++
	}
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      kind,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			rule.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	ps.Trace = flags&AlgTrace != 0
	reg.PeriodicStrByte = ps
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      kind,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		rule.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

func tryAnalyzePeriodicAddFArr(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	pa, ok := MatchPeriodicAddFArr(reg)
	if !ok {
		return false
	}
	summary := fmt.Sprintf("R4(PeriodicAddFArr): period=%d, tblField=%v", pa.Period, pa.IsTableField)
	if sink != nil {
		sink.R4.Identified++
	}
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      AlgR4ExactFloatRed,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R4.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	pa.Trace = flags&AlgTrace != 0
	reg.PeriodicAdd = &pa
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      AlgR4ExactFloatRed,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R4.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

func tryAnalyzeR1(ctx *algCtx, setInst *Inst, stepVal ValID, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	lf, rej := ctx.evalLinear(setInst.Args[0], nil, 0)
	if rej != AlgRejectNone {
		if sink != nil {
			sink.RecordDecision(AlgDecision{
				EntryPC:   ctx.reg.EntryPC,
				Kind:      AlgR1IntArithRed,
				Reason:    rej,
				CompileNs: time.Since(t0).Nanoseconds(),
			})
		}
		return false
	}
	if !lf.sCoeff.isOne() {
		return false
	}
	if sink != nil {
		sink.R1.Identified++
	}
	summary := fmt.Sprintf("R1: s' = s + k*(%s*i0 + %s) + %s*d*T(k)",
		formatInv(lf.iCoeff), formatInv(lf.cTerm), formatInv(lf.iCoeff))
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   ctx.reg.EntryPC,
			Kind:      AlgR1IntArithRed,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		ctx.reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R1.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	aConst, aImm, aVal := materializeInv(ctx.reg, lf.iCoeff)
	bConst, bImm, bVal := materializeInv(ctx.reg, lf.cTerm)
	plan := &AlgPlan{
		Kind:         AlgR1IntArithRed,
		IdxVar:       ctx.idxVar,
		StateVar:     ctx.stateVar,
		HasConstStep: ctx.reg.HasConstStep,
		ConstStep:    ctx.reg.ConstStep,
		StepVal:      stepVal,
		R1AConst:     aConst,
		R1AImm:       aImm,
		R1AVal:       aVal,
		R1BConst:     bConst,
		R1BImm:       bImm,
		R1BVal:       bVal,
		MinSteps:     4,
		Trace:        flags&AlgTrace != 0,
		Summary:      summary,
	}
	ctx.reg.Alg = plan
	dec := &AlgDecision{
		EntryPC:   ctx.reg.EntryPC,
		Kind:      AlgR1IntArithRed,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	ctx.reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R1.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

func tryAnalyzeR2(ctx *algCtx, setInst *Inst, stepVal ValID, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	rhsID := setInst.Args[0]
	hasMask := false
	var maskExpr *invExpr
	if rhs := ctx.bodyDefs[rhsID]; rhs != nil && rhs.Op == OpAndI {
		l, lrej := ctx.evalLinear(rhs.Args[0], nil, 0)
		r, rrej := ctx.evalLinear(rhs.Args[1], nil, 0)
		if lrej == AlgRejectNone && l.isInvariant() && (rrej != AlgRejectNone || !r.isInvariant()) {
			hasMask = true
			maskExpr = l.cTerm
			rhsID = rhs.Args[1]
		} else if rrej == AlgRejectNone && r.isInvariant() && (lrej != AlgRejectNone || !l.isInvariant()) {
			hasMask = true
			maskExpr = r.cTerm
			rhsID = rhs.Args[0]
		}
	}
	if hasMask && maskExpr.isConst && !isValidContiguousMask(maskExpr.imm) {
		if sink != nil {
			sink.RecordDecision(AlgDecision{
				EntryPC:   ctx.reg.EntryPC,
				Kind:      AlgR2AffineRecur,
				Reason:    AlgRejectUnsupportedMask,
				Summary:   fmt.Sprintf("R2 rejected: non-contiguous mask %#x", uint64(maskExpr.imm)),
				CompileNs: time.Since(t0).Nanoseconds(),
			})
		}
		return false
	}
	var strip *invExpr
	if hasMask {
		strip = maskExpr
	}
	lf, rej := ctx.evalLinear(rhsID, strip, 0)
	if rej != AlgRejectNone {
		if sink != nil {
			sink.RecordDecision(AlgDecision{
				EntryPC:   ctx.reg.EntryPC,
				Kind:      AlgR2AffineRecur,
				Reason:    rej,
				CompileNs: time.Since(t0).Nanoseconds(),
			})
		}
		return false
	}
	if !lf.iCoeff.isZero() || (!hasMask && lf.sCoeff.isOne()) || lf.sCoeff.isZero() {
		return false
	}
	if sink != nil {
		sink.R2.Identified++
	}
	summary := fmt.Sprintf("R2: x' = (%s*x + %s)", formatInv(lf.sCoeff), formatInv(lf.cTerm))
	if hasMask {
		summary += fmt.Sprintf(" & %s", formatInv(maskExpr))
	}
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   ctx.reg.EntryPC,
			Kind:      AlgR2AffineRecur,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		ctx.reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R2.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	aConst, aImm, aVal := materializeInv(ctx.reg, lf.sCoeff)
	cConst, cImm, cVal := materializeInv(ctx.reg, lf.cTerm)
	var mConst bool
	var mImm uint64
	mVal := NoVal
	if hasMask {
		var mi int64
		mConst, mi, mVal = materializeInv(ctx.reg, maskExpr)
		mImm = uint64(mi)
		if mConst && mImm == ^uint64(0) {
			hasMask = false
			mConst = false
			mImm = 0
		}
	}
	plan := &AlgPlan{
		Kind:         AlgR2AffineRecur,
		IdxVar:       ctx.idxVar,
		StateVar:     ctx.stateVar,
		HasConstStep: ctx.reg.HasConstStep,
		ConstStep:    ctx.reg.ConstStep,
		StepVal:      stepVal,
		R2AConst:     aConst,
		R2AImm:       aImm,
		R2AVal:       aVal,
		R2CConst:     cConst,
		R2CImm:       cImm,
		R2CVal:       cVal,
		R2HasMask:    hasMask,
		R2MaskConst:  mConst,
		R2MaskImm:    mImm,
		R2MaskVal:    mVal,
		MinSteps:     8,
		Trace:        flags&AlgTrace != 0,
		Summary:      summary,
	}
	ctx.reg.Alg = plan
	dec := &AlgDecision{
		EntryPC:   ctx.reg.EntryPC,
		Kind:      AlgR2AffineRecur,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	ctx.reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R2.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

// lin2Form represents xCoeff*x + yCoeff*y + iCoeff*idx + cTerm (mod 2^64), where all four
// coefficients are pure loop-invariant integer expressions.
type lin2Form struct {
	xCoeff *invExpr
	yCoeff *invExpr
	iCoeff *invExpr
	cTerm  *invExpr
}

func lin2Zero() lin2Form {
	return lin2Form{xCoeff: invConst(0), yCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(0)}
}

func lin2Const(c int64) lin2Form {
	return lin2Form{xCoeff: invConst(0), yCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(c)}
}

func (l lin2Form) isInvariant() bool {
	return l.xCoeff.isZero() && l.yCoeff.isZero() && l.iCoeff.isZero()
}

func lin2Add(a, b lin2Form) lin2Form {
	return lin2Form{
		xCoeff: invBin(OpAddI, a.xCoeff, b.xCoeff),
		yCoeff: invBin(OpAddI, a.yCoeff, b.yCoeff),
		iCoeff: invBin(OpAddI, a.iCoeff, b.iCoeff),
		cTerm:  invBin(OpAddI, a.cTerm, b.cTerm),
	}
}

func lin2Sub(a, b lin2Form) lin2Form {
	return lin2Form{
		xCoeff: invBin(OpSubI, a.xCoeff, b.xCoeff),
		yCoeff: invBin(OpSubI, a.yCoeff, b.yCoeff),
		iCoeff: invBin(OpSubI, a.iCoeff, b.iCoeff),
		cTerm:  invBin(OpSubI, a.cTerm, b.cTerm),
	}
}

func lin2Neg(a lin2Form) lin2Form {
	return lin2Form{
		xCoeff: invNeg(a.xCoeff),
		yCoeff: invNeg(a.yCoeff),
		iCoeff: invNeg(a.iCoeff),
		cTerm:  invNeg(a.cTerm),
	}
}

func lin2Scale(k *invExpr, a lin2Form) lin2Form {
	return lin2Form{
		xCoeff: invBin(OpMulI, k, a.xCoeff),
		yCoeff: invBin(OpMulI, k, a.yCoeff),
		iCoeff: invBin(OpMulI, k, a.iCoeff),
		cTerm:  invBin(OpMulI, k, a.cTerm),
	}
}

func invExprDepth(e *invExpr) int {
	if e == nil || e.isConst || e.isVal {
		return 0
	}
	dl := invExprDepth(e.lhs)
	dr := invExprDepth(e.rhs)
	if dr > dl {
		dl = dr
	}
	return dl + 1
}

func tryAnalyzeR3(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	reject := func(r AlgRejectReason) bool {
		if sink != nil {
			sink.RecordDecision(AlgDecision{
				EntryPC:   reg.EntryPC,
				Kind:      AlgR3LinRec2Recur,
				Reason:    r,
				CompileNs: time.Since(t0).Nanoseconds(),
			})
		}
		return false
	}

	blk := reg.Blocks[0]

	// Classify loop vars: exactly 1 index var, any number of kill-before-use
	// non-live-out loop-local TInt temporaries, and exactly 2 loop-carried TInt state vars.
	firstOp := make(map[int]Op, len(reg.Vars))
	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		if in.Op == OpGetVar || in.Op == OpSetVar {
			vi := int(in.AuxIdx)
			if _, seen := firstOp[vi]; !seen {
				firstOp[vi] = in.Op
			}
		}
	}

	idxVar := -1
	var stateVars [2]int
	nState := 0
	isTemp := make(map[int]bool, len(reg.Vars))
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			if idxVar >= 0 {
				return reject(AlgRejectStateShape)
			}
			idxVar = i
			continue
		}
		if lv.Type != TInt || !lv.Written {
			return reject(AlgRejectStateShape)
		}
		if !lv.LiveOut && firstOp[i] == OpSetVar {
			isTemp[i] = true
			continue
		}
		if lv.ZeroInit || nState >= 2 {
			return reject(AlgRejectStateShape)
		}
		stateVars[nState] = i
		nState++
	}
	if idxVar < 0 || nState != 2 {
		return reject(AlgRejectStateShape)
	}
	xVar, yVar := stateVars[0], stateVars[1]

	preDefs := make(map[ValID]*Inst, len(reg.Preheader))
	stepVal := NoVal
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		preDefs[pi.ID] = pi
		if pi.Op == OpLoopStep {
			stepVal = pi.ID
		}
	}
	if !reg.HasConstStep && stepVal == NoVal {
		return reject(AlgRejectStateShape)
	}

	vals := make(map[ValID]lin2Form, len(blk.Insts))
	lookup := func(id ValID) (lin2Form, AlgRejectReason) {
		if lf, ok := vals[id]; ok {
			return lf, AlgRejectNone
		}
		if pi, ok := preDefs[id]; ok {
			if pi.Op == OpConstInt {
				return lin2Const(pi.ImmI), AlgRejectNone
			}
			if pi.Type == TInt {
				return lin2Form{xCoeff: invConst(0), yCoeff: invConst(0), iCoeff: invConst(0), cTerm: invVal(pi.ID)}, AlgRejectNone
			}
			return lin2Zero(), AlgRejectSideEffectOrOp
		}
		return lin2Zero(), AlgRejectSideEffectOrOp
	}
	checkDepth := func(lf lin2Form) bool {
		return invExprDepth(lf.xCoeff) <= 64 &&
			invExprDepth(lf.yCoeff) <= 64 &&
			invExprDepth(lf.iCoeff) <= 64 &&
			invExprDepth(lf.cTerm) <= 64
	}

	// Sequential symbolic execution handles simultaneous updates, temp locals,
	// commuted expressions, and in-place sequential updates (e.g. x=x+y; y=y+x).
	curX := lin2Form{xCoeff: invConst(1), yCoeff: invConst(0), iCoeff: invConst(0), cTerm: invConst(0)}
	curY := lin2Form{xCoeff: invConst(0), yCoeff: invConst(1), iCoeff: invConst(0), cTerm: invConst(0)}
	tempForm := make(map[int]lin2Form, len(isTemp))
	tempSet := make(map[int]bool, len(isTemp))
	var wroteX, wroteY bool

	for i := range blk.Insts {
		in := &blk.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpConstInt:
			vals[in.ID] = lin2Const(in.ImmI)
		case OpGetVar:
			vi := int(in.AuxIdx)
			if vi == idxVar {
				vals[in.ID] = lin2Form{xCoeff: invConst(0), yCoeff: invConst(0), iCoeff: invConst(1), cTerm: invConst(0)}
			} else if vi == xVar {
				vals[in.ID] = curX
			} else if vi == yVar {
				vals[in.ID] = curY
			} else if isTemp[vi] {
				if !tempSet[vi] {
					return reject(AlgRejectStateShape)
				}
				vals[in.ID] = tempForm[vi]
			} else {
				return reject(AlgRejectStateShape)
			}
		case OpAddIImm:
			l, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			res := lin2Add(l, lin2Const(in.ImmI))
			if !checkDepth(res) {
				return reject(AlgRejectNonlinear)
			}
			vals[in.ID] = res
		case OpNegI:
			l, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			res := lin2Neg(l)
			if !checkDepth(res) {
				return reject(AlgRejectNonlinear)
			}
			vals[in.ID] = res
		case OpAddI, OpSubI:
			l, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			r, rej := lookup(in.Args[1])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			var res lin2Form
			if in.Op == OpAddI {
				res = lin2Add(l, r)
			} else {
				res = lin2Sub(l, r)
			}
			if !checkDepth(res) {
				return reject(AlgRejectNonlinear)
			}
			vals[in.ID] = res
		case OpMulI:
			l, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			r, rej := lookup(in.Args[1])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			var res lin2Form
			if l.isInvariant() {
				res = lin2Scale(l.cTerm, r)
			} else if r.isInvariant() {
				res = lin2Scale(r.cTerm, l)
			} else {
				return reject(AlgRejectNonlinear)
			}
			if !checkDepth(res) {
				return reject(AlgRejectNonlinear)
			}
			vals[in.ID] = res
		case OpShlI, OpShrI:
			l, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			r, rej := lookup(in.Args[1])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			if l.isInvariant() && r.isInvariant() {
				res := lin2Form{xCoeff: invConst(0), yCoeff: invConst(0), iCoeff: invConst(0), cTerm: invBin(in.Op, l.cTerm, r.cTerm)}
				if !checkDepth(res) {
					return reject(AlgRejectNonlinear)
				}
				vals[in.ID] = res
			} else if r.isInvariant() && r.cTerm.isConst {
				sh := r.cTerm.imm
				if in.Op == OpShrI {
					sh = -sh
				}
				if sh < 0 || sh > 63 {
					return reject(AlgRejectNonlinear)
				}
				res := lin2Scale(invConst(int64(uint64(1)<<uint(sh))), l)
				if !checkDepth(res) {
					return reject(AlgRejectNonlinear)
				}
				vals[in.ID] = res
			} else {
				return reject(AlgRejectNonlinear)
			}
		case OpAndI, OpOrI, OpXorI:
			l, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			r, rej := lookup(in.Args[1])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			if !l.isInvariant() || !r.isInvariant() {
				return reject(AlgRejectNonlinear)
			}
			res := lin2Form{xCoeff: invConst(0), yCoeff: invConst(0), iCoeff: invConst(0), cTerm: invBin(in.Op, l.cTerm, r.cTerm)}
			if !checkDepth(res) {
				return reject(AlgRejectNonlinear)
			}
			vals[in.ID] = res
		case OpSetVar:
			v, rej := lookup(in.Args[0])
			if rej != AlgRejectNone {
				return reject(rej)
			}
			dst := int(in.AuxIdx)
			if dst == xVar {
				curX = v
				wroteX = true
			} else if dst == yVar {
				curY = v
				wroteY = true
			} else if isTemp[dst] {
				tempForm[dst] = v
				tempSet[dst] = true
			} else {
				return reject(AlgRejectStateShape)
			}
		default:
			return reject(AlgRejectSideEffectOrOp)
		}
	}

	if !wroteX || !wroteY {
		return reject(AlgRejectStateShape)
	}
	if !curX.iCoeff.isZero() || !curY.iCoeff.isZero() {
		return reject(AlgRejectUnrecognized)
	}

	if sink != nil {
		sink.R3.Identified++
	}
	summary := fmt.Sprintf("R3: (x',y') = (%s*x + %s*y + %s, %s*x + %s*y + %s)",
		formatInv(curX.xCoeff), formatInv(curX.yCoeff), formatInv(curX.cTerm),
		formatInv(curY.xCoeff), formatInv(curY.yCoeff), formatInv(curY.cTerm))
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      AlgR3LinRec2Recur,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R3.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}

	aConst, aImm, aVal := materializeInv(reg, curX.xCoeff)
	bConst, bImm, bVal := materializeInv(reg, curX.yCoeff)
	eConst, eImm, eVal := materializeInv(reg, curX.cTerm)
	cConst, cImm, cVal := materializeInv(reg, curY.xCoeff)
	dConst, dImm, dVal := materializeInv(reg, curY.yCoeff)
	fConst, fImm, fVal := materializeInv(reg, curY.cTerm)
	hasAffine := !eConst || eImm != 0 || !fConst || fImm != 0

	plan := &AlgPlan{
		Kind:         AlgR3LinRec2Recur,
		IdxVar:       idxVar,
		StateVar:     xVar,
		R3StateVar2:  yVar,
		HasConstStep: reg.HasConstStep,
		ConstStep:    reg.ConstStep,
		StepVal:      stepVal,
		R3HasAffine:  hasAffine,
		R3AConst:     aConst,
		R3AImm:       aImm,
		R3AVal:       aVal,
		R3BConst:     bConst,
		R3BImm:       bImm,
		R3BVal:       bVal,
		R3CConst:     cConst,
		R3CImm:       cImm,
		R3CVal:       cVal,
		R3DConst:     dConst,
		R3DImm:       dImm,
		R3DVal:       dVal,
		R3EConst:     eConst,
		R3EImm:       eImm,
		R3EVal:       eVal,
		R3FConst:     fConst,
		R3FImm:       fImm,
		R3FVal:       fVal,
		MinSteps:     8,
		Trace:        flags&AlgTrace != 0,
		Summary:      summary,
	}
	reg.Alg = plan
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      AlgR3LinRec2Recur,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R3.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

func tryAnalyzeR4(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	var plan *AlgPlan
	var summary string
	if accVar, invVal, ok := MatchPureAddFInv(reg); ok {
		summary = fmt.Sprintf("R4(PureAddFInv): v%d += v%d (exact dyadic guard)", accVar, invVal)
		plan = &AlgPlan{
			Kind:         AlgR4ExactFloatRed,
			R4Kind:       AlgR4PureAddFInv,
			R4AccVar:     accVar,
			R4InvVal:     invVal,
			HasConstStep: reg.HasConstStep,
			ConstStep:    reg.ConstStep,
			MinSteps:     4,
			Trace:        flags&AlgTrace != 0,
			Summary:      summary,
		}
	} else if accVar, c, ok := MatchPureAddFIdx(reg); ok {
		summary = fmt.Sprintf("R4(PureAddFIdx): v%d += float(idx%+d) (exact int guard)", accVar, c)
		plan = &AlgPlan{
			Kind:         AlgR4ExactFloatRed,
			R4Kind:       AlgR4PureAddFIdx,
			R4AccVar:     accVar,
			R4Offset:     c,
			HasConstStep: reg.HasConstStep,
			ConstStep:    reg.ConstStep,
			MinSteps:     4,
			Trace:        flags&AlgTrace != 0,
			Summary:      summary,
		}
	} else if sa, ok := MatchSlotAddFInv(reg); ok {
		summary = fmt.Sprintf("R4(SlotAddFInv): slot[%d] += v%d (shape=%d, exact dyadic guard)", sa.SlotIdx, sa.InvVal, sa.ShapeRef)
		plan = &AlgPlan{
			Kind:         AlgR4ExactFloatRed,
			R4Kind:       AlgR4SlotAddFInv,
			R4Slot:       sa,
			HasConstStep: reg.HasConstStep,
			ConstStep:    reg.ConstStep,
			MinSteps:     4,
			Trace:        flags&AlgTrace != 0,
			Summary:      summary,
		}
	} else if pp, ok := MatchPredPeriodicAdd(reg); ok && pp.IsFloat {
		summary = fmt.Sprintf("R4(PredAddFInv): if (idx%%%d)==%d then v%d += v%d", pp.Mod, pp.Target, pp.AccVar, pp.InvVal)
		if pp.Mod == 0 {
			summary = fmt.Sprintf("R4(PredAddFInv): if (idx&%d)==%d then v%d += v%d", pp.Mask, pp.Target, pp.AccVar, pp.InvVal)
		}
		plan = &AlgPlan{
			Kind:         AlgR4ExactFloatRed,
			R4Kind:       AlgR4PredAddFInv,
			R4AccVar:     pp.AccVar,
			R4InvVal:     pp.InvVal,
			PredPeriodic: true,
			PredShift:    pp.Shift,
			PredMask:     pp.Mask,
			PredMod:      pp.Mod,
			PredTarget:   pp.Target,
			HasConstStep: reg.HasConstStep,
			ConstStep:    reg.ConstStep,
			MinSteps:     4,
			Trace:        flags&AlgTrace != 0,
			Summary:      summary,
		}
	} else if sw, ok := MatchTableSwapAddF(reg); ok {
		summary = fmt.Sprintf("R4(SwapAddF): v%d += v%d.slot[%d]; rot%d", sw.AccVar, sw.TblVarA, sw.SlotIdx, sw.NumTbls)
		plan = &AlgPlan{
			Kind:         AlgR4ExactFloatRed,
			R4Kind:       AlgR4SwapAddF,
			R4AccVar:     sw.AccVar,
			SwapTblA:     sw.TblVarA,
			SwapTblB:     sw.TblVarB,
			SwapTbls:     sw.TblVars,
			SwapK:        sw.NumTbls,
			SwapShape:    sw.ShapeRef,
			SwapSlot:     sw.SlotIdx,
			HasConstStep: reg.HasConstStep,
			ConstStep:    reg.ConstStep,
			MinSteps:     int64(sw.NumTbls),
			Trace:        flags&AlgTrace != 0,
			Summary:      summary,
		}
	}
	if plan == nil {
		// Record explicit rejection telemetry when the loop involves float state or float slot writes.
		hasFloatVar := false
		for _, lv := range reg.Vars {
			if !lv.IsForIdx && lv.Type == TFloat {
				hasFloatVar = true
				break
			}
		}
		hasSlotFloatStore := false
		hasDisallowed := false
		slotStores := 0
		for i := range reg.Blocks[0].Insts {
			in := &reg.Blocks[0].Insts[i]
			if in.Dead {
				continue
			}
			switch in.Op {
			case OpStoreSlotFloat:
				hasSlotFloatStore = true
				slotStores++
				if slotStores > 1 {
					hasDisallowed = true
				}
			case OpGetVar, OpSetVar, OpAddF, OpIntToFloat, OpAddIImm, OpAddI, OpSubI, OpGuardShape, OpLoadSlotFloat:
			default:
				hasDisallowed = true
			}
		}
		if hasFloatVar || hasSlotFloatStore {
			if sink != nil {
				rej := AlgRejectStateShape
				if hasDisallowed || (hasFloatVar && hasSlotFloatStore) {
					rej = AlgRejectSideEffectOrOp
				}
				sink.RecordDecision(AlgDecision{
					EntryPC:   reg.EntryPC,
					Kind:      AlgR4ExactFloatRed,
					Reason:    rej,
					CompileNs: time.Since(t0).Nanoseconds(),
				})
			}
			return true
		}
		return false
	}
	if sink != nil {
		sink.R4.Identified++
	}
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      AlgR4ExactFloatRed,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R4.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	reg.Alg = plan
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      AlgR4ExactFloatRed,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R4.CompileNs += uint64(dec.CompileNs)
	}
	return true
}

// tryAnalyzeR5 recognizes a read-only dense integer array repeated reduction inside a
// 2-level nested LoopForInt:
//
//	for i = lo1, hi1, st1 do
//	  for j = lo2, hi2, 1 do
//	    s = s + scale * a[j]
//	  end
//	end
//
// with zero writes/calls/side effects, dense TArrInt (metaRef==0, non-weak, no holes),
// loop-invariant lo2/hi2/scale, and non-ZeroInit integer accumulator s.
func tryAnalyzeR5(reg *LoopRegion, flags AlgFlags, sink *AlgReport, t0 time.Time) bool {
	reject := func(r AlgRejectReason) bool {
		if sink != nil {
			sink.RecordDecision(AlgDecision{
				EntryPC:   reg.EntryPC,
				Kind:      AlgR5DenseIntArrRed,
				Reason:    r,
				CompileNs: time.Since(t0).Nanoseconds(),
			})
		}
		return false
	}
	if len(reg.Vars) != 4 {
		return reject(AlgRejectStateShape)
	}
	outerIdxVar := -1
	for i, lv := range reg.Vars {
		if lv.IsForIdx {
			outerIdxVar = i
		} else if lv.Synthetic || lv.Type != TInt {
			return reject(AlgRejectStateShape)
		}
	}
	if outerIdxVar < 0 {
		return reject(AlgRejectStateShape)
	}

	preDefs := make(map[ValID]*Inst, len(reg.Preheader))
	stepVal := NoVal
	for i := range reg.Preheader {
		pi := &reg.Preheader[i]
		if pi.Dead {
			continue
		}
		preDefs[pi.ID] = pi
		if pi.Op == OpLoopStep {
			stepVal = pi.ID
		}
	}
	if !reg.HasConstStep && stepVal == NoVal {
		return reject(AlgRejectStateShape)
	}

	b0, b1, b2, b3 := reg.Blocks[0], reg.Blocks[1], reg.Blocks[2], reg.Blocks[3]
	// b3 (outer suffix) must be empty backedge.
	if b3.Term.Kind != TermBackedge {
		return reject(AlgRejectStateShape)
	}
	for i := range b3.Insts {
		if !b3.Insts[i].Dead {
			return reject(AlgRejectSideEffectOrOp)
		}
	}

	// b0 (outer prefix): only constants, sets to innerIdx/innerHi (taking last write per var),
	// and a single OpCmpI(lo, hi, CmpLE).
	var loVal, hiVal ValID = NoVal, NoVal
	var cmpID ValID = NoVal
	var cmpInst *Inst
	b0Consts := make(map[ValID]*Inst, 2)
	b0LastSet := make(map[int]*Inst, 2)
	for i := range b0.Insts {
		in := &b0.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpConstInt:
			b0Consts[in.ID] = in
		case OpSetVar:
			b0LastSet[int(in.AuxIdx)] = in
		case OpCmpI:
			if in.AuxCond != CmpLE || cmpID != NoVal {
				return reject(AlgRejectSideEffectOrOp)
			}
			cmpID = in.ID
			cmpInst = in
		default:
			return reject(AlgRejectSideEffectOrOp)
		}
	}
	if len(b0LastSet) != 2 {
		return reject(AlgRejectStateShape)
	}
	// Resolve which of b0LastSet is innerIdx and which is innerHi.
	var b0Sets []*Inst
	for _, s := range b0LastSet {
		b0Sets = append(b0Sets, s)
	}
	s0, s1 := b0Sets[0], b0Sets[1]
	innerIdxVar, innerHiVar := -1, -1
	if cmpInst != nil {
		if b0.Term.Kind != TermCondBr || b0.Term.Succ[0] != 1 || b0.Term.Succ[1] != 3 || b0.Term.CondVal != cmpID {
			return reject(AlgRejectStateShape)
		}
		if s0.Args[0] == cmpInst.Args[0] && s1.Args[0] == cmpInst.Args[1] {
			innerIdxVar, innerHiVar = int(s0.AuxIdx), int(s1.AuxIdx)
			loVal, hiVal = s0.Args[0], s1.Args[0]
		} else if s1.Args[0] == cmpInst.Args[0] && s0.Args[0] == cmpInst.Args[1] {
			innerIdxVar, innerHiVar = int(s1.AuxIdx), int(s0.AuxIdx)
			loVal, hiVal = s1.Args[0], s0.Args[0]
		} else {
			return reject(AlgRejectStateShape)
		}
	} else {
		// runSuperopt/runRelOpt can fold constant lo <= hi and collapse b0.Term to TermJump(1).
		if b0.Term.Kind != TermJump || b0.Term.Succ[0] != 1 {
			return reject(AlgRejectStateShape)
		}
		b2PreDefs := make(map[ValID]*Inst, len(b2.Insts))
		for i := range b2.Insts {
			in := &b2.Insts[i]
			if !in.Dead {
				b2PreDefs[in.ID] = in
			}
		}
		v0, v1 := int(s0.AuxIdx), int(s1.AuxIdx)
		for i := range b2.Insts {
			in := &b2.Insts[i]
			if in.Dead || in.Op != OpSetVar {
				continue
			}
			v := int(in.AuxIdx)
			if v != v0 && v != v1 {
				continue
			}
			if inc := b2PreDefs[in.Args[0]]; inc != nil && inc.Op == OpAddIImm && inc.ImmI == 1 {
				if innerIdxVar >= 0 {
					return reject(AlgRejectStateShape)
				}
				innerIdxVar = v
			}
		}
		if innerIdxVar == v0 {
			innerHiVar = v1
			loVal, hiVal = s0.Args[0], s1.Args[0]
		} else if innerIdxVar == v1 {
			innerHiVar = v0
			loVal, hiVal = s1.Args[0], s0.Args[0]
		} else {
			return reject(AlgRejectStateShape)
		}
		constOf := func(id ValID) (int64, bool) {
			if c := b0Consts[id]; c != nil {
				return c.ImmI, true
			}
			if p := preDefs[id]; p != nil && p.Op == OpConstInt {
				return p.ImmI, true
			}
			return 0, false
		}
		loC, okLo := constOf(loVal)
		hiC, okHi := constOf(hiVal)
		if !okLo || !okHi || loC > hiC {
			return reject(AlgRejectStateShape)
		}
	}
	if innerIdxVar == innerHiVar || innerIdxVar == outerIdxVar || innerHiVar == outerIdxVar {
		return reject(AlgRejectStateShape)
	}
	loPre := preDefs[loVal]
	loB0 := b0Consts[loVal]
	if (loPre == nil || loPre.Type != TInt) && loB0 == nil {
		return reject(AlgRejectStateShape)
	}
	hiPre := preDefs[hiVal]
	hiB0 := b0Consts[hiVal]
	if (hiPre == nil || hiPre.Type != TInt) && hiB0 == nil {
		return reject(AlgRejectStateShape)
	}

	// Identify the sole remaining LoopVar: the integer accumulator stateVar.
	stateVar := -1
	for i := range reg.Vars {
		if i != outerIdxVar && i != innerIdxVar && i != innerHiVar {
			stateVar = i
			break
		}
	}
	if stateVar < 0 {
		return reject(AlgRejectStateShape)
	}
	sv := reg.Vars[stateVar]
	if sv.Type != TInt || !sv.Written || sv.ZeroInit || sv.Synthetic {
		return reject(AlgRejectStateShape)
	}

	// b1 (inner prep): only OpGetVar(innerIdx/innerHi), OpGuardInnerPoll(ImmI==0), OpGuardDynamicRange.
	if b1.Term.Kind != TermJump || b1.Term.Succ[0] != 2 {
		return reject(AlgRejectStateShape)
	}
	var arrVal ValID = NoVal
	sawPoll := false
	for i := range b1.Insts {
		in := &b1.Insts[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpGetVar:
			if int(in.AuxIdx) != innerIdxVar && int(in.AuxIdx) != innerHiVar {
				return reject(AlgRejectSideEffectOrOp)
			}
		case OpGuardInnerPoll:
			if in.ImmI != 0 {
				return reject(AlgRejectSideEffectOrOp)
			}
			sawPoll = true
		case OpGuardDynamicRange:
			if arrVal != NoVal {
				return reject(AlgRejectStateShape)
			}
			arrVal = in.Args[0]
		default:
			return reject(AlgRejectSideEffectOrOp)
		}
	}
	if !sawPoll || arrVal == NoVal {
		return reject(AlgRejectStateShape)
	}
	piArr, okArr := preDefs[arrVal]
	if !okArr || piArr.Type != TArrInt {
		return reject(AlgRejectStateShape)
	}

	// b2 (inner body): pure single-array reduction `s = s + scale * a[j]` + `j = j + 1`.
	if b2.Term.Kind != TermCondBr || b2.Term.Succ[0] != 2 || b2.Term.Succ[1] != 3 {
		return reject(AlgRejectStateShape)
	}
	b2Defs := make(map[ValID]*Inst, len(b2.Insts))
	var elemLoad, stateSet, idxSet, b2Cmp *Inst
	for i := range b2.Insts {
		in := &b2.Insts[i]
		if in.Dead {
			continue
		}
		b2Defs[in.ID] = in
		switch in.Op {
		case OpConstInt, OpGetVar, OpAddIImm, OpAddI, OpSubI, OpMulI, OpNegI, OpShlI, OpShrI:
		case OpLoadArrInt:
			if elemLoad != nil || !in.BCE || in.Args[0] != arrVal {
				return reject(AlgRejectSideEffectOrOp)
			}
			elemLoad = in
		case OpSetVar:
			switch int(in.AuxIdx) {
			case stateVar:
				if stateSet != nil {
					return reject(AlgRejectStateShape)
				}
				stateSet = in
			case innerIdxVar:
				if idxSet != nil {
					return reject(AlgRejectStateShape)
				}
				idxSet = in
			default:
				return reject(AlgRejectStateShape)
			}
		case OpCmpI:
			if in.AuxCond != CmpLE || b2Cmp != nil {
				return reject(AlgRejectSideEffectOrOp)
			}
			b2Cmp = in
		default:
			return reject(AlgRejectSideEffectOrOp)
		}
	}
	if elemLoad == nil || stateSet == nil || idxSet == nil || b2Cmp == nil {
		return reject(AlgRejectStateShape)
	}
	// Verify load index is innerIdxVar.
	li := b2Defs[elemLoad.Args[1]]
	if li == nil || li.Op != OpGetVar || int(li.AuxIdx) != innerIdxVar {
		return reject(AlgRejectStateShape)
	}
	// Verify innerIdx' = innerIdx + 1.
	inc := b2Defs[idxSet.Args[0]]
	if inc == nil || inc.Op != OpAddIImm || inc.ImmI != 1 {
		return reject(AlgRejectStateShape)
	}
	incBase := b2Defs[inc.Args[0]]
	if incBase == nil || incBase.Op != OpGetVar || int(incBase.AuxIdx) != innerIdxVar {
		return reject(AlgRejectStateShape)
	}
	// Verify b2 loop condition is CmpLE(innerIdx', innerHiVar).
	if b2.Term.CondVal != b2Cmp.ID || b2Cmp.Args[0] != inc.ID {
		return reject(AlgRejectStateShape)
	}
	hiRead := b2Defs[b2Cmp.Args[1]]
	if hiRead == nil || hiRead.Op != OpGetVar || int(hiRead.AuxIdx) != innerHiVar {
		return reject(AlgRejectStateShape)
	}

	// Symbolically evaluate stateSet.Args[0] as sCoeff*s + eCoeff*elem + cTerm (mod 2^64).
	type elemLin struct {
		sCoeff *invExpr
		eCoeff *invExpr
		cTerm  *invExpr
	}
	elZero := elemLin{invConst(0), invConst(0), invConst(0)}
	isInv := func(e elemLin) bool { return e.sCoeff.isZero() && e.eCoeff.isZero() }
	var evalElem func(id ValID, depth int) (elemLin, AlgRejectReason)
	evalElem = func(id ValID, depth int) (elemLin, AlgRejectReason) {
		if depth > 64 {
			return elZero, AlgRejectNonlinear
		}
		if pi, ok := preDefs[id]; ok {
			if pi.Op == OpConstInt {
				return elemLin{invConst(0), invConst(0), invConst(pi.ImmI)}, AlgRejectNone
			}
			if pi.Type == TInt {
				return elemLin{invConst(0), invConst(0), invVal(pi.ID)}, AlgRejectNone
			}
			return elZero, AlgRejectSideEffectOrOp
		}
		in := b2Defs[id]
		if in == nil {
			return elZero, AlgRejectSideEffectOrOp
		}
		if in == elemLoad {
			return elemLin{invConst(0), invConst(1), invConst(0)}, AlgRejectNone
		}
		switch in.Op {
		case OpConstInt:
			return elemLin{invConst(0), invConst(0), invConst(in.ImmI)}, AlgRejectNone
		case OpGetVar:
			if int(in.AuxIdx) == stateVar {
				return elemLin{invConst(1), invConst(0), invConst(0)}, AlgRejectNone
			}
			return elZero, AlgRejectStateShape
		case OpAddIImm:
			l, rej := evalElem(in.Args[0], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			return elemLin{l.sCoeff, l.eCoeff, invBin(OpAddI, l.cTerm, invConst(in.ImmI))}, AlgRejectNone
		case OpNegI:
			l, rej := evalElem(in.Args[0], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			return elemLin{invNeg(l.sCoeff), invNeg(l.eCoeff), invNeg(l.cTerm)}, AlgRejectNone
		case OpAddI, OpSubI:
			l, rej := evalElem(in.Args[0], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			r, rej := evalElem(in.Args[1], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			op := in.Op
			return elemLin{
				invBin(op, l.sCoeff, r.sCoeff),
				invBin(op, l.eCoeff, r.eCoeff),
				invBin(op, l.cTerm, r.cTerm),
			}, AlgRejectNone
		case OpMulI:
			l, rej := evalElem(in.Args[0], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			r, rej := evalElem(in.Args[1], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			if isInv(l) {
				return elemLin{
					invBin(OpMulI, l.cTerm, r.sCoeff),
					invBin(OpMulI, l.cTerm, r.eCoeff),
					invBin(OpMulI, l.cTerm, r.cTerm),
				}, AlgRejectNone
			}
			if isInv(r) {
				return elemLin{
					invBin(OpMulI, r.cTerm, l.sCoeff),
					invBin(OpMulI, r.cTerm, l.eCoeff),
					invBin(OpMulI, r.cTerm, l.cTerm),
				}, AlgRejectNone
			}
			return elZero, AlgRejectNonlinear
		case OpShlI, OpShrI:
			l, rej := evalElem(in.Args[0], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			r, rej := evalElem(in.Args[1], depth+1)
			if rej != AlgRejectNone {
				return elZero, rej
			}
			if isInv(l) && isInv(r) {
				return elemLin{invConst(0), invConst(0), invBin(in.Op, l.cTerm, r.cTerm)}, AlgRejectNone
			}
			if isInv(r) && r.cTerm.isConst {
				sh := r.cTerm.imm
				if in.Op == OpShrI {
					sh = -sh
				}
				if sh >= 0 && sh <= 63 {
					k := invConst(int64(uint64(1) << uint(sh)))
					return elemLin{
						invBin(OpMulI, k, l.sCoeff),
						invBin(OpMulI, k, l.eCoeff),
						invBin(OpMulI, k, l.cTerm),
					}, AlgRejectNone
				}
			}
			return elZero, AlgRejectNonlinear
		default:
			return elZero, AlgRejectSideEffectOrOp
		}
	}
	ef, rej := evalElem(stateSet.Args[0], 0)
	if rej != AlgRejectNone {
		return reject(rej)
	}
	if !ef.sCoeff.isOne() || !ef.cTerm.isZero() || ef.eCoeff.isZero() {
		return reject(AlgRejectStateShape)
	}

	if sink != nil {
		sink.R5.Identified++
	}
	summary := fmt.Sprintf("R5: s' = s + m * %s * sum(a[v%d..v%d])", formatInv(ef.eCoeff), loVal, hiVal)
	if flags&AlgDryRun != 0 {
		dec := &AlgDecision{
			EntryPC:   reg.EntryPC,
			Kind:      AlgR5DenseIntArrRed,
			Accepted:  false,
			Reason:    AlgRejectDryRun,
			Summary:   summary,
			CompileNs: time.Since(t0).Nanoseconds(),
		}
		reg.AlgDiag = dec
		if sink != nil {
			sink.RecordDecision(*dec)
			sink.R5.CompileNs += uint64(dec.CompileNs)
		}
		return true
	}
	scConst, scImm, scVal := materializeInv(reg, ef.eCoeff)
	hoistConst := func(c int64) ValID {
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpConstInt && pi.ImmI == c {
				return pi.ID
			}
		}
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{ID: id, Op: OpConstInt, Type: TInt, ImmI: c, UpvalIdx: -1})
		return id
	}
	if loPre == nil && loB0 != nil {
		loVal = hoistConst(loB0.ImmI)
	}
	if hiPre == nil && hiB0 != nil {
		hiVal = hoistConst(hiB0.ImmI)
	}
	plan := &AlgPlan{
		Kind:         AlgR5DenseIntArrRed,
		IdxVar:       outerIdxVar,
		StateVar:     stateVar,
		HasConstStep: reg.HasConstStep,
		ConstStep:    reg.ConstStep,
		StepVal:      stepVal,
		R5ArrVal:     arrVal,
		R5LoVal:      loVal,
		R5HiVal:      hiVal,
		R5ScaleConst: scConst,
		R5ScaleImm:   scImm,
		R5ScaleVal:   scVal,
		MinSteps:     2,
		Trace:        flags&AlgTrace != 0,
		Summary:      summary,
	}
	reg.Alg = plan
	dec := &AlgDecision{
		EntryPC:   reg.EntryPC,
		Kind:      AlgR5DenseIntArrRed,
		Accepted:  true,
		Reason:    AlgRejectNone,
		Summary:   summary,
		CompileNs: time.Since(t0).Nanoseconds(),
	}
	reg.AlgDiag = dec
	if sink != nil {
		sink.RecordDecision(*dec)
		sink.R5.CompileNs += uint64(dec.CompileNs)
	}
	return true
}
