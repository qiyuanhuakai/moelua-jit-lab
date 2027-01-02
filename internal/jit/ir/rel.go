package ir

import (
	"math"
	"math/bits"
	"sync"
)

// RelStats records proofs and eliminations performed by the relational abstract interpreter.
type RelStats struct {
	ArrBoundsEliminated int // Array loads/stores proven in-bounds (1 <= idx <= arrLen)
	DivZeroEliminated   int // OpIDivI/OpModI proven divisor != 0
	CmpsFolded          int // OpCmpI proven always true/false
	BranchesEliminated  int // TermCondBr collapsed to TermJump
}

const (
	relMaxVars   = 48
	relMaxFinite = int64(1) << 56
	relMinFinite = -(int64(1) << 56)
	relInf       = int64(1) << 60
	relMaxArrLen = int64(math.MaxUint32)
)

// dbm is a Difference-Bound Matrix over nodes 0..n-1 where node 0 is the zero sentinel Z.
// Entry d[u*n + v] stores an upper bound c on (u - v <= c).
// Value relInf denotes +infinity (no constraint).
type dbm struct {
	n      int
	d      []int64
	active uint64 // superset of nodes with any finite off-diagonal constraint (relMaxVars <= 64)
	unsat  bool
}

type dbmSlab struct {
	buf []int64
	pos int
}

var dbmSlabPool = sync.Pool{
	New: func() any {
		b := make([]int64, 4096)
		return &b
	},
}

func acquireDBMSlab() (dbmSlab, *[]int64) {
	p := dbmSlabPool.Get().(*[]int64)
	return dbmSlab{buf: *p}, p
}

func releaseDBMSlab(s *dbmSlab, p *[]int64) {
	if cap(s.buf) <= 65536 {
		*p = s.buf[:cap(s.buf)]
		dbmSlabPool.Put(p)
	}
}

func (s *dbmSlab) alloc(n int) []int64 {
	sz := n * n
	if s.pos+sz > len(s.buf) {
		capSz := sz * 8
		if capSz < 4096 {
			capSz = 4096
		}
		s.buf = make([]int64, capSz)
		s.pos = 0
	}
	sl := s.buf[s.pos : s.pos+sz]
	s.pos += sz
	return sl
}

func newDBMWith(n int, slab *dbmSlab) *dbm {
	var d []int64
	if slab != nil {
		d = slab.alloc(n)
	} else {
		d = make([]int64, n*n)
	}
	m := &dbm{n: n, d: d, active: 1}
	for i := range m.d {
		m.d[i] = relInf
	}
	for i := 0; i < n; i++ {
		m.d[i*n+i] = 0
	}
	return m
}

func newDBM(n int) *dbm {
	return newDBMWith(n, nil)
}

func (m *dbm) cloneWith(slab *dbmSlab) *dbm {
	var d []int64
	if slab != nil {
		d = slab.alloc(m.n)
	} else {
		d = make([]int64, len(m.d))
	}
	copy(d, m.d)
	return &dbm{n: m.n, d: d, active: m.active, unsat: m.unsat}
}

func (m *dbm) clone() *dbm {
	return m.cloneWith(nil)
}

func (m *dbm) join(other *dbm) {
	if other == nil || other.unsat {
		return
	}
	if m.unsat {
		copy(m.d, other.d)
		m.active = other.active
		m.unsat = false
		return
	}
	for i := range m.d {
		if other.d[i] > m.d[i] {
			m.d[i] = other.d[i]
		}
	}
	m.active |= other.active
}

func relAddBound(a, b int64) int64 {
	if a >= relInf || b >= relInf {
		return relInf
	}
	sum := a + b
	if sum >= relMaxFinite || sum <= relMinFinite {
		return relInf
	}
	return sum
}

func relConstOK(c int64) bool {
	return c >= relMinFinite && c <= relMaxFinite
}

// addConstraint enforces (u - v <= c) and incrementally closes the DBM in O(n^2).
func (m *dbm) addConstraint(u, v int, c int64) {
	if m.unsat || u < 0 || v < 0 || u >= m.n || v >= m.n || !relConstOK(c) {
		return
	}
	n := m.n
	if c >= m.d[u*n+v] {
		return
	}
	if u == v {
		if c < 0 {
			m.unsat = true
		}
		return
	}
	// Check contradiction against existing reverse bound (v - u <= d[v,u]).
	if rev := m.d[v*n+u]; rev < relInf {
		if sum := relAddBound(c, rev); sum < 0 && c+rev < 0 {
			m.unsat = true
			return
		}
	}
	m.d[u*n+v] = c
	m.active |= (uint64(1) << uint(u)) | (uint64(1) << uint(v))
	// Incremental closure over active nodes only: d[i,j] = min(d[i,j], d[i,u] + c + d[v,j]).
	active := m.active
	vRow := v * n
	for im := active; im != 0; im &= im - 1 {
		i := bits.TrailingZeros64(im)
		row := i * n
		diu := m.d[row+u]
		if diu >= relInf {
			continue
		}
		iuPlusC := relAddBound(diu, c)
		if iuPlusC >= relInf {
			continue
		}
		for jm := active; jm != 0; jm &= jm - 1 {
			j := bits.TrailingZeros64(jm)
			dvj := m.d[vRow+j]
			if dvj >= relInf {
				continue
			}
			cand := relAddBound(iuPlusC, dvj)
			if cand < m.d[row+j] {
				if i == j && cand < 0 {
					m.unsat = true
					return
				}
				m.d[row+j] = cand
			}
		}
	}
}

func (m *dbm) setBounds(x int, lo, hi int64) {
	if relConstOK(lo) {
		m.addConstraint(0, x, -lo)
	}
	if relConstOK(hi) {
		m.addConstraint(x, 0, hi)
	}
}

func (m *dbm) setEq(x int, c int64) {
	m.setBounds(x, c, c)
}

func (m *dbm) setEqVar(x, y int) {
	if x == y {
		return
	}
	m.addConstraint(x, y, 0)
	m.addConstraint(y, x, 0)
}

// bounds returns proven [lo, hi] for node x.
func (m *dbm) bounds(x int) (lo, hi int64, hasLo, hasHi bool) {
	if m.unsat || x < 0 || x >= m.n {
		return 0, 0, false, false
	}
	if x == 0 {
		return 0, 0, true, true
	}
	if d0x := m.d[x]; d0x < relInf {
		lo = -d0x
		hasLo = true
	}
	if dx0 := m.d[x*m.n]; dx0 < relInf {
		hi = dx0
		hasHi = true
	}
	return lo, hi, hasLo, hasHi
}

// diff returns proven upper bound on (x - y).
func (m *dbm) diff(x, y int) (int64, bool) {
	if m.unsat || x < 0 || y < 0 || x >= m.n || y >= m.n {
		return 0, false
	}
	if x == y {
		return 0, true
	}
	c := m.d[x*m.n+y]
	if c >= relInf {
		return 0, false
	}
	return c, true
}

func (m *dbm) clearNode(x int) {
	if x <= 0 || x >= m.n {
		return
	}
	n := m.n
	for i := 0; i < n; i++ {
		if i == x {
			m.d[x*n+x] = 0
		} else {
			m.d[x*n+i] = relInf
			m.d[i*n+x] = relInf
		}
	}
}

func (m *dbm) copyNode(dst, src int) {
	if dst <= 0 || dst >= m.n || src < 0 || src >= m.n || dst == src {
		return
	}
	m.clearNode(dst)
	if m.unsat {
		return
	}
	m.addConstraint(dst, src, 0)
	m.addConstraint(src, dst, 0)
}

func (m *dbm) proveInBounds(idx, arrLen int) bool {
	if m.unsat || idx < 0 || arrLen < 0 || idx >= m.n || arrLen >= m.n {
		return false
	}
	// 1 <= idx  <=>  Z - idx <= -1
	dLo, okLo := m.diff(0, idx)
	if !okLo || dLo > -1 {
		return false
	}
	// idx <= arrLen  <=>  idx - arrLen <= 0
	dHi, okHi := m.diff(idx, arrLen)
	return okHi && dHi <= 0
}

func (m *dbm) proveNonZero(x int) bool {
	if m.unsat || x < 0 || x >= m.n {
		return false
	}
	lo, hi, hasLo, hasHi := m.bounds(x)
	return (hasLo && lo >= 1) || (hasHi && hi <= -1)
}

func (m *dbm) proveCmp(x, y int, cond CmpCond) (result bool, known bool) {
	if m.unsat || x < 0 || y < 0 || x >= m.n || y >= m.n {
		return false, false
	}
	xy, hasXY := m.diff(x, y) // x - y <= xy
	yx, hasYX := m.diff(y, x) // y - x <= yx
	switch cond {
	case CmpEQ:
		if hasXY && hasYX && xy <= 0 && yx <= 0 {
			return true, true
		}
		if (hasXY && xy <= -1) || (hasYX && yx <= -1) {
			return false, true
		}
	case CmpNE:
		if (hasXY && xy <= -1) || (hasYX && yx <= -1) {
			return true, true
		}
		if hasXY && hasYX && xy <= 0 && yx <= 0 {
			return false, true
		}
	case CmpLT:
		if hasXY && xy <= -1 {
			return true, true
		}
		if hasYX && yx <= 0 {
			return false, true
		}
	case CmpLE:
		if hasXY && xy <= 0 {
			return true, true
		}
		if hasYX && yx <= -1 {
			return false, true
		}
	case CmpGT:
		if hasYX && yx <= -1 {
			return true, true
		}
		if hasXY && xy <= 0 {
			return false, true
		}
	case CmpGE:
		if hasYX && yx <= 0 {
			return true, true
		}
		if hasXY && xy <= -1 {
			return false, true
		}
	}
	return false, false
}

func (m *dbm) refineCmp(x, y int, cond CmpCond) {
	if m.unsat || x < 0 || y < 0 || x >= m.n || y >= m.n {
		return
	}
	switch cond {
	case CmpEQ:
		m.addConstraint(x, y, 0)
		m.addConstraint(y, x, 0)
	case CmpLT:
		m.addConstraint(x, y, -1)
	case CmpLE:
		m.addConstraint(x, y, 0)
	case CmpGT:
		m.addConstraint(y, x, -1)
	case CmpGE:
		m.addConstraint(y, x, 0)
	case CmpNE:
		// Can tighten only when x == lo or x == hi (or y is a constant at the boundary).
		loX, hiX, hasLoX, hasHiX := m.bounds(x)
		loY, hiY, hasLoY, hasHiY := m.bounds(y)
		if hasLoY && hasHiY && loY == hiY {
			c := loY
			if hasLoX && loX == c && relConstOK(c+1) {
				m.addConstraint(0, x, -(c + 1))
			} else if hasHiX && hiX == c && relConstOK(c-1) {
				m.addConstraint(x, 0, c-1)
			}
		} else if hasLoX && hasHiX && loX == hiX {
			c := loX
			if hasLoY && loY == c && relConstOK(c+1) {
				m.addConstraint(0, y, -(c + 1))
			} else if hasHiY && hiY == c && relConstOK(c-1) {
				m.addConstraint(y, 0, c-1)
			}
		}
	}
}

func relAddNoWrap(a, b int64) bool {
	if b > 0 && a > math.MaxInt64-b {
		return false
	}
	if b < 0 && a < math.MinInt64-b {
		return false
	}
	return true
}

func relSubNoWrap(a, b int64) bool {
	if b == math.MinInt64 {
		return false
	}
	return relAddNoWrap(a, -b)
}

func isArrAccessOp(op Op) bool {
	switch op {
	case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool, OpLoadArrTable, OpLoadArrClosure, OpLoadUniformClosureUV,
		OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
		return true
	}
	return false
}

// runRelOpt runs relational abstract interpretation (Difference-Bound Matrix) across reg,
// proving & eliminating redundant array bounds checks, div/mod zero checks, constant-folding
// provable integer comparisons, and collapsing infeasible conditional branches.
func runRelOpt(reg *LoopRegion) RelStats {
	var stats RelStats
	if reg == nil || len(reg.Blocks) == 0 {
		return stats
	}

	// Zero-alloc fast-path: skip DBM construction if there is no unchecked array access,
	// unchecked div/mod, or integer comparison left to prove or fold.
	hasTarget := false
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			if (isArrAccessOp(in.Op) && !in.BCE) ||
				((in.Op == OpIDivI || in.Op == OpModI) && !in.BCE) ||
				in.Op == OpCmpI {
				hasTarget = true
				break
			}
		}
		if hasTarget {
			break
		}
	}
	if !hasTarget {
		return stats
	}

	valToNode := make(map[ValID]int, 32)
	arrLenNode := make(map[ValID]int, 8)
	varNode := make(map[int]int, 8)
	constInt := make(map[ValID]int64, 16)
	defs := make(map[ValID]*Inst, 64)
	nextNode := 1

	allocNode := func() int {
		if nextNode >= relMaxVars {
			return -1
		}
		id := nextNode
		nextNode++
		return id
	}
	getValNode := func(v ValID) int {
		if v == NoVal {
			return -1
		}
		if n, ok := valToNode[v]; ok {
			return n
		}
		n := allocNode()
		if n >= 0 {
			valToNode[v] = n
		}
		return n
	}
	getArrLenNode := func(arrV ValID) int {
		if arrV == NoVal {
			return -1
		}
		if n, ok := arrLenNode[arrV]; ok {
			return n
		}
		n := allocNode()
		if n >= 0 {
			arrLenNode[arrV] = n
		}
		return n
	}

	// Collect definitions and allocate nodes for preheader arrays and LoopVars;
	// defer OpConstInt node allocation until we know which constants are actually interesting.
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		if in.Op == OpConstInt {
			constInt[in.ID] = in.ImmI
			if in.ImmI == 0 {
				valToNode[in.ID] = 0
			}
		} else if in.Op == OpGuardTableArr || in.Op == OpGuardValArr {
			getArrLenNode(in.ID)
		} else if in.Op == OpLoadArrLen {
			ln := getArrLenNode(in.Args[0])
			if ln >= 0 {
				valToNode[in.ID] = ln
			}
		} else if in.Op == OpLoopIdx || in.Op == OpLoopCnt || in.Op == OpLoopStep {
			getValNode(in.ID)
		}
	}

	for vi, lv := range reg.Vars {
		if lv.Type == TInt {
			if n := allocNode(); n >= 0 {
				varNode[vi] = n
			}
		}
	}

	// Identify values worth tracking in body blocks (array indices, divisors, comparisons, OpGetVar/OpSetVar).
	interesting := make(map[ValID]bool, 32)
	markInteresting := func(v ValID) {
		if v != NoVal {
			interesting[v] = true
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
			switch in.Op {
			case OpConstInt:
				constInt[in.ID] = in.ImmI
			case OpGetVar:
				if in.Type == TInt {
					markInteresting(in.ID)
				}
			case OpSetVar:
				if in.Type == TInt {
					markInteresting(in.Args[0])
				}
			case OpIDivI, OpModI:
				markInteresting(in.Args[1])
			case OpCmpI:
				markInteresting(in.Args[0])
				markInteresting(in.Args[1])
			case OpGuardDynamicRange:
				getArrLenNode(in.Args[0])
				markInteresting(in.Args[1])
				markInteresting(in.Args[2])
			case OpGuardDynamicRangeLen:
				markInteresting(in.Args[0])
				markInteresting(in.Args[1])
				markInteresting(in.Args[2])
			case OpLoadArrLen:
				getArrLenNode(in.Args[0])
				markInteresting(in.ID)
			case OpGuardValArr:
				getArrLenNode(in.ID)
			default:
				if isArrAccessOp(in.Op) {
					getArrLenNode(in.Args[0])
					markInteresting(in.Args[1])
				}
			}
		}
	}
	// Pull in operand dependencies of interesting TInt values so relational chains stay connected.
	for pass := 0; pass < 4; pass++ {
		changed := false
		for _, blk := range reg.Blocks {
			if blk == nil {
				continue
			}
			for i := range blk.Insts {
				in := &blk.Insts[i]
				if in.Dead || !interesting[in.ID] {
					continue
				}
				switch in.Op {
				case OpAddIImm, OpSarI, OpAbsI:
					if !interesting[in.Args[0]] {
						interesting[in.Args[0]] = true
						changed = true
					}
				case OpAddI, OpSubI, OpAndI, OpShrI:
					if _, isC := constInt[in.Args[0]]; !isC && !interesting[in.Args[0]] {
						interesting[in.Args[0]] = true
						changed = true
					}
					if _, isC := constInt[in.Args[1]]; !isC && !interesting[in.Args[1]] {
						interesting[in.Args[1]] = true
						changed = true
					}
				case OpSelectI:
					for k := 1; k <= 2; k++ {
						if !interesting[in.Args[k]] {
							interesting[in.Args[k]] = true
							changed = true
						}
					}
				}
			}
		}
		if !changed {
			break
		}
	}
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if !in.Dead && in.Op == OpConstInt && in.ImmI != 0 && interesting[in.ID] && relConstOK(in.ImmI) {
			getValNode(in.ID)
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead || !interesting[in.ID] {
				continue
			}
			if in.Op == OpConstInt && in.ImmI == 0 {
				valToNode[in.ID] = 0
			} else if in.Op == OpLoadArrLen {
				if ln, ok := arrLenNode[in.Args[0]]; ok {
					valToNode[in.ID] = ln
				}
			} else {
				getValNode(in.ID)
			}
		}
	}

	if nextNode <= 1 {
		return stats
	}

	// Build initial preheader DBM using pooled slab storage.
	slab, slabPtr := acquireDBMSlab()
	defer releaseDBMSlab(&slab, slabPtr)
	pre := newDBMWith(nextNode, &slab)
	for _, ln := range arrLenNode {
		pre.setBounds(ln, 0, relMaxArrLen)
	}
	for v, c := range constInt {
		if n, ok := valToNode[v]; ok && n > 0 && relConstOK(c) {
			pre.setEq(n, c)
		}
	}

	forIdxVal := NoVal
	uvRange := make(map[ValID][2]int64, 4)
	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		switch in.Op {
		case OpLoopIdx:
			forIdxVal = in.ID
		case OpLoopCnt:
			if n, ok := valToNode[in.ID]; ok {
				pre.addConstraint(0, n, 0) // cnt >= 0
			}
		case OpGuardArrMinLen:
			if ln, ok := arrLenNode[in.Args[0]]; ok && in.ImmI >= 0 {
				pre.addConstraint(0, ln, -in.ImmI)
			}
		case OpGuardMaskBound:
			if ln, ok := arrLenNode[in.Args[0]]; ok && in.ImmI >= 0 {
				pre.addConstraint(0, ln, -(in.ImmI + 1))
			}
		case OpGuardIntRange:
			uvRange[in.Args[0]] = [2]int64{in.ImmI, in.ImmI2}
		case OpGuardRange:
			if in.NumArgs == 1 && forIdxVal != NoVal {
				ln, okL := arrLenNode[in.Args[0]]
				idxN, okI := valToNode[forIdxVal]
				if okL && okI {
					// 1 <= forIdx + minDelta  =>  forIdx >= 1 - minDelta
					// forIdx + maxDelta <= len =>  forIdx - len <= -maxDelta
					pre.addConstraint(0, idxN, -(1 - in.ImmI))
					pre.addConstraint(idxN, ln, -in.ImmI2)
				}
			}
		}
	}
	// Link LoopIdx var to OpLoopIdx only when step == 0 or constant step? Wait:
	// LoopIdx changes each iteration, so only OpGuardRange bounds (loop-invariant!) hold on all iterations.
	for vi, lv := range reg.Vars {
		if lv.IsForIdx && forIdxVal != NoVal && lv.InitVal == forIdxVal {
			// For counted loops with OpGuardRange on forIdxVal, every iteration's forIdx
			// satisfies the exact same range invariant!
			if vn, okV := varNode[vi]; okV {
				if fn, okF := valToNode[forIdxVal]; okF {
					lo, hi, hasLo, hasHi := pre.bounds(fn)
					if hasLo && hasHi {
						pre.setBounds(vn, lo, hi)
					} else if hasLo {
						pre.addConstraint(0, vn, -lo)
					}
					for _, ln := range arrLenNode {
						if d, ok := pre.diff(fn, ln); ok {
							pre.addConstraint(vn, ln, d)
						}
					}
				}
			}
		}
	}

	// Build CFG predecessors and detect loop headers.
	numBlk := len(reg.Blocks)
	preds := make([][]int, numBlk)
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		addEdge := func(to int) {
			if to >= 0 && to < numBlk {
				preds[to] = append(preds[to], bi)
			}
		}
		switch blk.Term.Kind {
		case TermJump:
			addEdge(blk.Term.Succ[0])
		case TermCondBr:
			addEdge(blk.Term.Succ[0])
			addEdge(blk.Term.Succ[1])
		}
	}
	// Mark loop-header blocks: Block 0, InnerWhileHeadBlk, and any block with a backedge (pred >= bi).
	isLoopHeader := make([]bool, numBlk)
	isLoopHeader[0] = true
	if reg.HasInnerWhile && reg.InnerWhileHeadBlk >= 0 && reg.InnerWhileHeadBlk < numBlk {
		isLoopHeader[reg.InnerWhileHeadBlk] = true
	}
	for bi := 0; bi < numBlk; bi++ {
		for _, p := range preds[bi] {
			if p >= bi {
				isLoopHeader[bi] = true
			}
		}
	}

	// Helper to propagate an instruction's relational effect into DBM m.
	transferInst := func(m *dbm, in *Inst) {
		switch in.Op {
		case OpConstInt:
			if n, ok := valToNode[in.ID]; ok && n > 0 && relConstOK(in.ImmI) {
				m.setEq(n, in.ImmI)
			}
		case OpLoadClosedInt:
			if n, ok := valToNode[in.ID]; ok {
				if rg, okR := uvRange[in.Args[0]]; okR {
					m.setBounds(n, rg[0], rg[1])
				}
			}
		case OpGetVar:
			if n, ok := valToNode[in.ID]; ok {
				if vn, okV := varNode[int(in.AuxIdx)]; okV {
					m.setEqVar(n, vn)
				}
			}
		case OpSetVar:
			if vn, okV := varNode[int(in.AuxIdx)]; okV {
				if srcN, okS := valToNode[in.Args[0]]; okS {
					m.copyNode(vn, srcN)
				} else {
					m.clearNode(vn)
				}
			}
		case OpLoadArrLen:
			ln := arrLenNode[in.Args[0]]
			if dstN, ok := valToNode[in.ID]; ok && ln >= 0 {
				m.setBounds(ln, 0, relMaxArrLen)
				m.setEqVar(dstN, ln)
			}
		case OpGuardDynamicRange:
			ln, okL := arrLenNode[in.Args[0]]
			loN, okLo := valToNode[in.Args[1]]
			hiN, okHi := valToNode[in.Args[2]]
			if okL && okLo {
				m.addConstraint(0, loN, -1)
				m.addConstraint(loN, ln, 0)
			}
			if okL && okHi {
				m.addConstraint(0, hiN, -1)
				m.addConstraint(hiN, ln, 0)
			}
		case OpGuardDynamicRangeLen:
			ln, okL := valToNode[in.Args[0]]
			loN, okLo := valToNode[in.Args[1]]
			hiN, okHi := valToNode[in.Args[2]]
			if okL && okLo {
				m.addConstraint(0, loN, -1)
				m.addConstraint(loN, ln, 0)
			}
			if okL && okHi {
				m.addConstraint(0, hiN, -1)
				m.addConstraint(hiN, ln, 0)
			}
		case OpAddIImm:
			dstN, okD := valToNode[in.ID]
			srcN, okS := valToNode[in.Args[0]]
			if okD && okS && relConstOK(in.ImmI) {
				lo, hi, hasLo, hasHi := m.bounds(srcN)
				if hasLo && hasHi && relAddNoWrap(lo, in.ImmI) && relAddNoWrap(hi, in.ImmI) &&
					relConstOK(lo+in.ImmI) && relConstOK(hi+in.ImmI) {
					m.addConstraint(dstN, srcN, in.ImmI)
					m.addConstraint(srcN, dstN, -in.ImmI)
				}
			}
		case OpAddI:
			dstN, okD := valToNode[in.ID]
			if !okD {
				break
			}
			srcV, c := ValID(NoVal), int64(0)
			okC := false
			if cv, ok := constInt[in.Args[1]]; ok {
				srcV, c, okC = in.Args[0], cv, true
			} else if cv, ok := constInt[in.Args[0]]; ok {
				srcV, c, okC = in.Args[1], cv, true
			}
			if okC && relConstOK(c) {
				if srcN, okS := valToNode[srcV]; okS {
					lo, hi, hasLo, hasHi := m.bounds(srcN)
					if hasLo && hasHi && relAddNoWrap(lo, c) && relAddNoWrap(hi, c) &&
						relConstOK(lo+c) && relConstOK(hi+c) {
						m.addConstraint(dstN, srcN, c)
						m.addConstraint(srcN, dstN, -c)
					}
				}
			}
		case OpSubI:
			dstN, okD := valToNode[in.ID]
			if !okD {
				break
			}
			if c, okC := constInt[in.Args[1]]; okC && c != math.MinInt64 && relConstOK(-c) {
				if srcN, okS := valToNode[in.Args[0]]; okS {
					lo, hi, hasLo, hasHi := m.bounds(srcN)
					if hasLo && hasHi && relSubNoWrap(lo, c) && relSubNoWrap(hi, c) &&
						relConstOK(lo-c) && relConstOK(hi-c) {
						m.addConstraint(dstN, srcN, -c)
						m.addConstraint(srcN, dstN, c)
					}
				}
			}
		case OpAndI:
			dstN, okD := valToNode[in.ID]
			if !okD {
				break
			}
			mask := int64(-1)
			if c, ok := constInt[in.Args[1]]; ok && c >= 0 {
				mask = c
			} else if c, ok := constInt[in.Args[0]]; ok && c >= 0 {
				mask = c
			}
			if mask >= 0 {
				m.setBounds(dstN, 0, mask)
			}
		case OpSarI:
			dstN, okD := valToNode[in.ID]
			srcN, okS := valToNode[in.Args[0]]
			if okD && okS && in.ImmI >= 1 && in.ImmI <= 63 {
				lo, hi, hasLo, hasHi := m.bounds(srcN)
				if hasLo && hasHi {
					m.setBounds(dstN, lo>>uint(in.ImmI), hi>>uint(in.ImmI))
				}
			}
		case OpShrI:
			dstN, okD := valToNode[in.ID]
			if okD {
				if sh, ok := constInt[in.Args[1]]; ok && sh >= 1 && sh <= 63 {
					hi := int64(uint64(math.MaxInt64) >> uint(sh-1))
					if hi > relMaxFinite {
						hi = relMaxFinite
					}
					m.setBounds(dstN, 0, hi)
				}
			}
		case OpAbsI:
			dstN, okD := valToNode[in.ID]
			srcN, okS := valToNode[in.Args[0]]
			if okD && okS {
				lo, hi, hasLo, hasHi := m.bounds(srcN)
				if hasLo && hasHi && lo > math.MinInt64 && hi < math.MaxInt64 {
					alo := lo
					if alo < 0 {
						alo = -alo
					}
					ahi := hi
					if ahi < 0 {
						ahi = -ahi
					}
					if ahi > alo {
						alo = ahi
					}
					m.setBounds(dstN, 0, alo)
				}
			}
		case OpSelectI:
			dstN, okD := valToNode[in.ID]
			tN, okT := valToNode[in.Args[1]]
			fN, okF := valToNode[in.Args[2]]
			if okD && okT && okF {
				loT, hiT, hasLoT, hasHiT := m.bounds(tN)
				loF, hiF, hasLoF, hasHiF := m.bounds(fN)
				if hasLoT && hasLoF {
					lo := loT
					if loF < lo {
						lo = loF
					}
					m.addConstraint(0, dstN, -lo)
				}
				if hasHiT && hasHiF {
					hi := hiT
					if hiF > hi {
						hi = hiF
					}
					m.addConstraint(dstN, 0, hi)
				}
			}
		}
	}

	// Outgoing edge DBMs: edgeOut[pred][0/1] for succ 0/1.
	edgeOut := make([][2]*dbm, numBlk)
	// For nested 2-level loops, record inner-loop invariant bounds from b1 -> b2.
	var nestedB2Inv *dbm
	remap := make(map[ValID]ValID, 8)
	constBoolVal := func(b bool) ValID {
		imm := int64(0)
		if b {
			imm = 1
		}
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpConstBool && pi.ImmI == imm {
				return pi.ID
			}
		}
		cid := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       cid,
			Op:       OpConstBool,
			Type:     TBool,
			ImmI:     imm,
			UpvalIdx: -1,
		})
		return cid
	}

	// Only reuse nestedB2Inv when block 1 is the sole non-backedge entry to block 2.
	nestedB2SoleEntry := false
	if reg.HasInnerFor && numBlk >= 3 {
		nestedB2SoleEntry = true
		for _, p := range preds[2] {
			if p != 1 && p < 2 {
				nestedB2SoleEntry = false
				break
			}
		}
	}

	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		var m *dbm
		switch {
		case bi == 0:
			m = pre.cloneWith(&slab)
		case reg.HasInnerFor && bi == 2 && nestedB2SoleEntry && nestedB2Inv != nil:
			m = nestedB2Inv.cloneWith(&slab)
		case isLoopHeader[bi]:
			// Loop header: only sound to retain loop-invariant preheader facts.
			m = pre.cloneWith(&slab)
		default:
			for _, p := range preds[bi] {
				pb := reg.Blocks[p]
				var em *dbm
				if pb.Term.Kind == TermJump && pb.Term.Succ[0] == bi {
					em = edgeOut[p][0]
				} else if pb.Term.Kind == TermCondBr {
					if pb.Term.Succ[0] == bi {
						em = edgeOut[p][0]
					} else if pb.Term.Succ[1] == bi {
						em = edgeOut[p][1]
					}
				}
				if em == nil || em.unsat {
					continue
				}
				if m == nil {
					m = em.cloneWith(&slab)
				} else {
					m.join(em)
				}
			}
			if m == nil {
				m = pre.cloneWith(&slab)
			}
		}

		// Save inner-loop invariant DBM when leaving b1 for nested LoopForInt.
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			rewriteArgs(in, remap)

			// 1. Check redundant array bounds checks.
			if isArrAccessOp(in.Op) && !in.BCE {
				ln, okL := arrLenNode[in.Args[0]]
				idxN, okI := valToNode[in.Args[1]]
				if okL && okI {
					if m.proveInBounds(idxN, ln) {
						in.BCE = true
						stats.ArrBoundsEliminated++
					} else {
						// Checked access itself proves 1 <= idx <= len(arr) for dominated uses!
						m.addConstraint(0, idxN, -1)
						m.addConstraint(idxN, ln, 0)
					}
				}
				continue
			}

			// 2. Check redundant div/mod zero checks.
			if (in.Op == OpIDivI || in.Op == OpModI) && !in.BCE {
				if dn, okD := valToNode[in.Args[1]]; okD && m.proveNonZero(dn) {
					in.BCE = true
					stats.DivZeroEliminated++
				}
				continue
			}

			// 3. Check constant-foldable integer comparisons.
			if in.Op == OpCmpI {
				xn, okX := valToNode[in.Args[0]]
				yn, okY := valToNode[in.Args[1]]
				if okX && okY {
					if res, known := m.proveCmp(xn, yn, in.AuxCond); known {
						remap[in.ID] = constBoolVal(res)
						in.Dead = true
						stats.CmpsFolded++
						continue
					}
				}
				continue
			}

			transferInst(m, in)
		}

		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			if r, ok := remap[blk.Term.CondVal]; ok {
				blk.Term.CondVal = r
			}
		}

		// Record outgoing edge DBMs and fold provable branches.
		switch blk.Term.Kind {
		case TermJump:
			edgeOut[bi][0] = m
			if reg.HasInnerFor && bi == 1 && blk.Term.Succ[0] == 2 {
				nestedB2Inv = m.cloneWith(&slab)
				// Clear any variable written in the inner loop (blocks >= 2)
				// since b2 executes repeatedly on the inner backedge.
				for bj := 2; bj < numBlk; bj++ {
					ib := reg.Blocks[bj]
					if ib == nil {
						continue
					}
					for k := range ib.Insts {
						ii := &ib.Insts[k]
						if !ii.Dead && ii.Op == OpSetVar {
							if vn, okV := varNode[int(ii.AuxIdx)]; okV {
								nestedB2Inv.clearNode(vn)
							}
						}
					}
				}
			}
		case TermCondBr:
			condInst := defs[blk.Term.CondVal]
			var canRefine bool
			var xn, yn int
			var cond CmpCond
			var isConstBool bool
			var constBoolValB bool
			if condInst != nil && !condInst.Dead && condInst.Op == OpCmpI {
				var okX, okY bool
				xn, okX = valToNode[condInst.Args[0]]
				yn, okY = valToNode[condInst.Args[1]]
				if okX && okY {
					canRefine = true
					cond = condInst.AuxCond
				}
			} else if condInst != nil && condInst.Op == OpConstBool {
				isConstBool = true
				constBoolValB = condInst.ImmI != 0
			}
			if !isConstBool {
				// Check if CondVal was remapped to a constant bool.
				for i := range reg.Preheader {
					pi := &reg.Preheader[i]
					if !pi.Dead && pi.ID == blk.Term.CondVal && pi.Op == OpConstBool {
						isConstBool = true
						constBoolValB = pi.ImmI != 0
						break
					}
				}
			}
			if isConstBool {
				if constBoolValB {
					target := blk.Term.Succ[0]
					blk.Term.Kind = TermJump
					blk.Term.CondVal = NoVal
					blk.Term.Succ = [2]int{target, -1}
					edgeOut[bi][0] = m
					stats.BranchesEliminated++
				} else {
					target := blk.Term.Succ[1]
					blk.Term.Kind = TermJump
					blk.Term.CondVal = NoVal
					blk.Term.Succ = [2]int{target, -1}
					edgeOut[bi][0] = m
					stats.BranchesEliminated++
				}
			} else if !canRefine {
				edgeOut[bi][0] = m
				edgeOut[bi][1] = m
			} else {
				mTrue := m.cloneWith(&slab)
				mFalse := m.cloneWith(&slab)
				mTrue.refineCmp(xn, yn, cond)
				mFalse.refineCmp(xn, yn, cond.Invert())
				if mTrue.unsat && !mFalse.unsat {
					target := blk.Term.Succ[1]
					blk.Term.Kind = TermJump
					blk.Term.CondVal = NoVal
					blk.Term.Succ = [2]int{target, -1}
					edgeOut[bi][0] = mFalse
					stats.BranchesEliminated++
				} else if mFalse.unsat && !mTrue.unsat {
					target := blk.Term.Succ[0]
					blk.Term.Kind = TermJump
					blk.Term.CondVal = NoVal
					blk.Term.Succ = [2]int{target, -1}
					edgeOut[bi][0] = mTrue
					stats.BranchesEliminated++
				} else {
					edgeOut[bi][0] = mTrue
					edgeOut[bi][1] = mFalse
				}
			}
		}
	}

	if len(remap) > 0 {
		applyRemap(reg, remap)
	}
	return stats
}
