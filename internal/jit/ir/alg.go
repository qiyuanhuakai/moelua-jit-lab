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
	AlgDryRun                          // Analyze & record telemetry only; do not attach AlgPlan or emit fast path
	AlgTrace                           // Emit runtime execution/fallback counter updates (diagnostic mode)

	AlgDefault = AlgEnabled | AlgR1ArithRed | AlgR2Affine
)

// ParseAlgFlags parses MOELUA_JIT_ALG ("", "all", "default", "off", "0", "dry", "r1", "r2",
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
			case "dry", "dryrun":
				f |= AlgDryRun
			case "trace", "diag":
				f |= AlgTrace
			}
		}
		if f&AlgDryRun != 0 && f&(AlgR1ArithRed|AlgR2Affine) == 0 {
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
)

func (k AlgKind) String() string {
	switch k {
	case AlgR1IntArithRed:
		return "R1"
	case AlgR2AffineRecur:
		return "R2"
	default:
		return "none"
	}
}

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

	MinSteps int64
	Trace    bool
	Summary  string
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
		default:
			r.R1.addReject(d.Reason)
			r.R2.addReject(d.Reason)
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
// when a provably equivalent R1/R2 replacement applies. Safe under DryRun and AlgFlags==0.
func AnalyzeAlgPlan(reg *LoopRegion, flags AlgFlags, sink *AlgReport) {
	if reg == nil {
		return
	}
	if flags&AlgEnabled == 0 || flags&(AlgR1ArithRed|AlgR2Affine) == 0 {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectDisabled})
		}
		return
	}
	t0 := time.Now()
	if reg.Kind != LoopForInt || reg.HasInnerFor || reg.HasInnerWhile || len(reg.Blocks) != 1 || reg.Blocks[0].Term.Kind != TermBackedge {
		if sink != nil {
			sink.RecordDecision(AlgDecision{EntryPC: reg.EntryPC, Reason: AlgRejectNotSingleBlockFor})
		}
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
