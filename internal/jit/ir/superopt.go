package ir

import "math"

// SuperoptStats records rewrites applied by the tiered SSA superoptimization pass.
type SuperoptStats struct {
	ConstFolded        int // Operations folded to constants
	IdentitiesApplied  int // Exact algebraic/bitwise identities simplified
	StrengthReduced    int // Cost-guided strength reductions (e.g. x*2->x+x, add/sub->AddIImm, div 2^k->mul 2^-k)
	MasksMerged        int // Redundant nested masks/shifts/negations folded
	LoadAfterStoreFwds int // Redundant loads forwarded from provably-same preceding store
	BranchValsFolded   int // Values substituted from dominating equality branch guards
}

func evalLuaShl(a, b int64) int64 {
	if b >= 64 || b <= -64 {
		return 0
	}
	if b < 0 {
		return int64(uint64(a) >> uint(-b))
	}
	return a << uint(b)
}

func evalLuaShr(a, b int64) int64 {
	if b >= 64 || b <= -64 {
		return 0
	}
	if b < 0 {
		return a << uint(-b)
	}
	return int64(uint64(a) >> uint(b))
}

func evalLuaIDiv(a, b int64) (int64, bool) {
	if b == 0 {
		return 0, false
	}
	if a == math.MinInt64 && b == -1 {
		return math.MinInt64, true
	}
	q := a / b
	r := a % b
	if r != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q, true
}

func evalLuaMod(a, b int64) (int64, bool) {
	if b == 0 {
		return 0, false
	}
	if b == -1 {
		return 0, true
	}
	r := a % b
	if r != 0 && (r < 0) != (b < 0) {
		r += b
	}
	return r, true
}

func evalCmpI(a, b int64, cond CmpCond) bool {
	switch cond {
	case CmpEQ:
		return a == b
	case CmpNE:
		return a != b
	case CmpLT:
		return a < b
	case CmpLE:
		return a <= b
	case CmpGT:
		return a > b
	case CmpGE:
		return a >= b
	}
	return false
}

// isExactNormalPow2Float returns true if f is a positive exact power of two 2^k
// such that both f and 1/f are normal IEEE-754 float64 values (-1022 <= k <= 1022).
// For all such divisors, x / f == x * (1/f) is bit-exact for every float64 (including
// subnormals, -0.0, +0.0, ±Inf, and NaN).
func isExactNormalPow2Float(bits uint64) (recipBits uint64, ok bool) {
	if bits&(1<<63) != 0 {
		return 0, false // negative or -0.0
	}
	frac := bits & ((1 << 52) - 1)
	if frac != 0 {
		return 0, false // not a power of two
	}
	exp := int((bits >> 52) & 0x7ff)
	// Normal biased exponent range: [1, 2046]. Unbiased k = exp - 1023.
	// Reciprocal biased exponent: 2046 - exp must also be in [1, 2046].
	if exp < 1 || exp > 2045 {
		return 0, false
	}
	recipExp := uint64(2046 - exp)
	return recipExp << 52, true
}

func fitsInt32(v int64) bool {
	return v >= math.MinInt32 && v <= math.MaxInt32
}

// runSuperopt performs sound, cost-guided SSA algebraic peepholes, constant folding,
// strength reductions, branch-implied equality substitutions, and alias-safe
// load-after-store forwarding while strictly preserving Lua 5.5.1 64-bit integer
// wraparound and bit-exact IEEE-754 floating-point semantics (no float reassociation,
// no unsound x*0/x+0/x-x float rewrites).
func runSuperopt(reg *LoopRegion) SuperoptStats {
	var stats SuperoptStats
	if reg == nil || len(reg.Blocks) == 0 {
		return stats
	}

	constInt := make(map[ValID]int64, 16)
	constFlt := make(map[ValID]uint64, 16)
	constBool := make(map[ValID]int64, 8)
	defs := make(map[ValID]*Inst, 64)
	remap := make(map[ValID]ValID, 16)

	getPreConstInt := func(c int64) ValID {
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpConstInt && pi.ImmI == c {
				return pi.ID
			}
		}
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpConstInt,
			Type:     TInt,
			ImmI:     c,
			UpvalIdx: -1,
		})
		constInt[id] = c
		defs[id] = &reg.Preheader[len(reg.Preheader)-1]
		return id
	}
	getPreConstFlt := func(bits uint64) ValID {
		for i := range reg.Preheader {
			pi := &reg.Preheader[i]
			if !pi.Dead && pi.Op == OpConstFloat && pi.ImmU == bits {
				return pi.ID
			}
		}
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpConstFloat,
			Type:     TFloat,
			ImmU:     bits,
			UpvalIdx: -1,
		})
		constFlt[id] = bits
		defs[id] = &reg.Preheader[len(reg.Preheader)-1]
		return id
	}
	getPreConstBool := func(b bool) ValID {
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
		id := reg.newVal()
		reg.Preheader = append(reg.Preheader, Inst{
			ID:       id,
			Op:       OpConstBool,
			Type:     TBool,
			ImmI:     imm,
			UpvalIdx: -1,
		})
		constBool[id] = imm
		defs[id] = &reg.Preheader[len(reg.Preheader)-1]
		return id
	}

	// Build single-predecessor equality facts for branch-implied constant/value folding.
	numBlk := len(reg.Blocks)
	predCount := make([]int, numBlk)
	solePred := make([]int, numBlk)
	for i := range solePred {
		solePred[i] = -1
	}
	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		add := func(to int) {
			if to >= 0 && to < numBlk {
				predCount[to]++
				solePred[to] = bi
			}
		}
		switch blk.Term.Kind {
		case TermJump:
			add(blk.Term.Succ[0])
		case TermCondBr:
			add(blk.Term.Succ[0])
			add(blk.Term.Succ[1])
		}
	}

	for i := range reg.Preheader {
		in := &reg.Preheader[i]
		if in.Dead {
			continue
		}
		defs[in.ID] = in
		switch in.Op {
		case OpConstInt:
			constInt[in.ID] = in.ImmI
		case OpConstFloat:
			constFlt[in.ID] = in.ImmU
		case OpConstBool:
			constBool[in.ID] = in.ImmI
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead {
				defs[in.ID] = in
				switch in.Op {
				case OpConstInt:
					constInt[in.ID] = in.ImmI
				case OpConstFloat:
					constFlt[in.ID] = in.ImmU
				case OpConstBool:
					constBool[in.ID] = in.ImmI
				}
			}
		}
	}

	// Count uses of each ValID so chain fusions (e.g. (x+c1)+c2 -> x+(c1+c2)) only fire
	// when the intermediate result is single-use and won't extend register lifetimes.
	useCount := make(map[ValID]int, 64)
	for i := range reg.Vars {
		if reg.Vars[i].InitVal != NoVal {
			useCount[reg.Vars[i].InitVal]++
		}
	}
	for _, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			useCount[blk.Term.CondVal]++
		}
		for i := range blk.Insts {
			in := &blk.Insts[i]
			if !in.Dead {
				for k := uint8(0); k < in.NumArgs; k++ {
					if in.Args[k] != NoVal {
						useCount[in.Args[k]]++
					}
				}
			}
		}
	}

	resolveRemap := func(id ValID) ValID {
		for seen := 0; seen < 8; seen++ {
			r, ok := remap[id]
			if !ok {
				break
			}
			id = r
		}
		return id
	}

	type storeKey struct {
		obj    ValID
		idx    ValID
		auxIdx int32
		typ    Type
	}

	for bi, blk := range reg.Blocks {
		if blk == nil {
			continue
		}
		// Compute local branch-implied TInt equality substitution map if bi has a sole predecessor.
		var branchEq map[ValID]ValID
		if predCount[bi] == 1 && solePred[bi] >= 0 && solePred[bi] < bi {
			pb := reg.Blocks[solePred[bi]]
			if pb != nil && pb.Term.Kind == TermCondBr {
				if ci := defs[resolveRemap(pb.Term.CondVal)]; ci != nil && !ci.Dead && ci.Op == OpCmpI {
					takeTrue := pb.Term.Succ[0] == bi && pb.Term.Succ[1] != bi
					takeFalse := pb.Term.Succ[1] == bi && pb.Term.Succ[0] != bi
					isEq := (takeTrue && ci.AuxCond == CmpEQ) || (takeFalse && ci.AuxCond == CmpNE)
					if isEq {
						a0, a1 := resolveRemap(ci.Args[0]), resolveRemap(ci.Args[1])
						if _, ok1 := constInt[a1]; ok1 {
							branchEq = map[ValID]ValID{a0: a1}
						} else if _, ok0 := constInt[a0]; ok0 {
							branchEq = map[ValID]ValID{a1: a0}
						}
					}
				}
			}
		}

		// Alias-safe per-block load-after-store forwarding maps (allocated lazily).
		// On any store, clear all previous entries and record ONLY the exact (obj, idx) stored
		// so distinct Lua registers aliasing the same backing table can never mis-forward!
		var arrStores map[storeKey]ValID
		var slotStores map[storeKey]ValID

		for i := range blk.Insts {
			in := &blk.Insts[i]
			if in.Dead {
				continue
			}
			rewriteArgs(in, remap)
			if len(branchEq) > 0 {
				for k := uint8(0); k < in.NumArgs; k++ {
					if r, ok := branchEq[in.Args[k]]; ok {
						in.Args[k] = r
						stats.BranchValsFolded++
					}
				}
			}

			// Alias-safe load-after-store forwarding.
			switch in.Op {
			case OpStoreArrInt, OpStoreArrFlt, OpStoreArrGenericFlt, OpStoreArrBool:
				if arrStores == nil {
					arrStores = make(map[storeKey]ValID, 2)
				} else {
					clear(arrStores)
				}
				var elemT Type
				switch in.Op {
				case OpStoreArrInt:
					elemT = TInt
				case OpStoreArrFlt, OpStoreArrGenericFlt:
					elemT = TFloat
				case OpStoreArrBool:
					elemT = TBool
				}
				arrStores[storeKey{obj: in.Args[0], idx: in.Args[1], typ: elemT}] = in.Args[2]
				continue
			case OpLoadArrInt, OpLoadArrFloat, OpLoadArrGenericFloat, OpLoadArrBool:
				if arrStores != nil {
					if val, ok := arrStores[storeKey{obj: in.Args[0], idx: in.Args[1], typ: in.Type}]; ok {
						remap[in.ID] = val
						in.Dead = true
						stats.LoadAfterStoreFwds++
						continue
					}
				}
				continue
			case OpStoreSlotFloat, OpStoreSlotInt:
				if slotStores == nil {
					slotStores = make(map[storeKey]ValID, 2)
				} else {
					clear(slotStores)
				}
				slotStores[storeKey{obj: in.Args[0], auxIdx: in.AuxIdx, typ: in.Type}] = in.Args[1]
				continue
			case OpLoadSlotFloat, OpLoadSlotInt:
				if slotStores != nil {
					if val, ok := slotStores[storeKey{obj: in.Args[0], auxIdx: in.AuxIdx, typ: in.Type}]; ok {
						remap[in.ID] = val
						in.Dead = true
						stats.LoadAfterStoreFwds++
						continue
					}
				}
				continue
			}

			switch in.Op {
			case OpConstInt:
				constInt[in.ID] = in.ImmI
			case OpConstFloat:
				constFlt[in.ID] = in.ImmU
			case OpConstBool:
				constBool[in.ID] = in.ImmI

			case OpIntToFloat:
				if c, ok := constInt[in.Args[0]]; ok {
					remap[in.ID] = getPreConstFlt(math.Float64bits(float64(c)))
					in.Dead = true
					stats.ConstFolded++
				}

			case OpNegI:
				if c, ok := constInt[in.Args[0]]; ok {
					remap[in.ID] = getPreConstInt(-c)
					in.Dead = true
					stats.ConstFolded++
				} else if d := defs[in.Args[0]]; d != nil && d.Op == OpNegI {
					remap[in.ID] = d.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpBNotI:
				if c, ok := constInt[in.Args[0]]; ok {
					remap[in.ID] = getPreConstInt(^c)
					in.Dead = true
					stats.ConstFolded++
				} else if d := defs[in.Args[0]]; d != nil && d.Op == OpBNotI {
					remap[in.ID] = d.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpAbsI:
				if c, ok := constInt[in.Args[0]]; ok {
					if c < 0 {
						c = -c
					}
					remap[in.ID] = getPreConstInt(c)
					in.Dead = true
					stats.ConstFolded++
				}

			case OpNotB:
				if b, ok := constBool[in.Args[0]]; ok {
					remap[in.ID] = getPreConstBool(b == 0)
					in.Dead = true
					stats.ConstFolded++
				} else if d := defs[in.Args[0]]; d != nil && d.Op == OpNotB {
					remap[in.ID] = d.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpSelectI:
				if b, ok := constBool[in.Args[0]]; ok {
					if b != 0 {
						remap[in.ID] = in.Args[1]
					} else {
						remap[in.ID] = in.Args[2]
					}
					in.Dead = true
					stats.ConstFolded++
				} else if in.Args[1] == in.Args[2] {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpAddIImm:
				if in.ImmI == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if c, ok := constInt[in.Args[0]]; ok {
					remap[in.ID] = getPreConstInt(c + in.ImmI)
					in.Dead = true
					stats.ConstFolded++
				} else if d := defs[in.Args[0]]; d != nil && d.Op == OpAddIImm && useCount[d.ID] == 1 {
					sum := d.ImmI + in.ImmI
					if sum == 0 {
						remap[in.ID] = d.Args[0]
						in.Dead = true
						stats.IdentitiesApplied++
					} else if fitsInt32(sum) {
						in.Args[0] = d.Args[0]
						in.ImmI = sum
						stats.IdentitiesApplied++
					}
				}

			case OpAddI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(c0 + c1)
					in.Dead = true
					stats.ConstFolded++
				} else if ok1 && c1 == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && c0 == 0 {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && fitsInt32(c1) {
					src := in.Args[0]
					if d := defs[src]; d != nil && d.Op == OpAddIImm && useCount[d.ID] == 1 && fitsInt32(d.ImmI+c1) {
						sum := d.ImmI + c1
						if sum == 0 {
							remap[in.ID] = d.Args[0]
							in.Dead = true
							stats.IdentitiesApplied++
							break
						}
						src = d.Args[0]
						c1 = sum
					}
					in.Op = OpAddIImm
					in.Args[0] = src
					in.Args[1] = NoVal
					in.NumArgs = 1
					in.ImmI = c1
					stats.StrengthReduced++
				} else if ok0 && fitsInt32(c0) {
					src := in.Args[1]
					if d := defs[src]; d != nil && d.Op == OpAddIImm && useCount[d.ID] == 1 && fitsInt32(d.ImmI+c0) {
						sum := d.ImmI + c0
						if sum == 0 {
							remap[in.ID] = d.Args[0]
							in.Dead = true
							stats.IdentitiesApplied++
							break
						}
						src = d.Args[0]
						c0 = sum
					}
					in.Op = OpAddIImm
					in.Args[0] = src
					in.Args[1] = NoVal
					in.NumArgs = 1
					in.ImmI = c0
					stats.StrengthReduced++
				}

			case OpSubI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(c0 - c1)
					in.Dead = true
					stats.ConstFolded++
				} else if in.Args[0] == in.Args[1] {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && c0 == 0 {
					in.Op = OpNegI
					in.Args[0] = in.Args[1]
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.IdentitiesApplied++
				} else if ok1 && c1 != math.MinInt32 && fitsInt32(-c1) {
					src := in.Args[0]
					delta := -c1
					if d := defs[src]; d != nil && d.Op == OpAddIImm && useCount[d.ID] == 1 && fitsInt32(d.ImmI+delta) {
						sum := d.ImmI + delta
						if sum == 0 {
							remap[in.ID] = d.Args[0]
							in.Dead = true
							stats.IdentitiesApplied++
							break
						}
						src = d.Args[0]
						delta = sum
					}
					in.Op = OpAddIImm
					in.Args[0] = src
					in.Args[1] = NoVal
					in.NumArgs = 1
					in.ImmI = delta
					stats.StrengthReduced++
				}

			case OpMulI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(c0 * c1)
					in.Dead = true
					stats.ConstFolded++
				} else if (ok0 && c0 == 0) || (ok1 && c1 == 0) {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == 1 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && c0 == 1 {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == -1 {
					in.Op = OpNegI
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.StrengthReduced++
				} else if ok0 && c0 == -1 {
					in.Op = OpNegI
					in.Args[0] = in.Args[1]
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.StrengthReduced++
				} else if ok1 && c1 == 2 {
					in.Op = OpAddI
					in.Args[1] = in.Args[0]
					stats.StrengthReduced++
				} else if ok0 && c0 == 2 {
					in.Op = OpAddI
					in.Args[0] = in.Args[1]
					stats.StrengthReduced++
				}

			case OpIDivI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					if q, ok := evalLuaIDiv(c0, c1); ok {
						remap[in.ID] = getPreConstInt(q)
						in.Dead = true
						stats.ConstFolded++
					}
				} else if ok1 && c1 == 1 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == -1 {
					in.Op = OpNegI
					in.Args[1] = NoVal
					in.NumArgs = 1
					in.BCE = true
					stats.StrengthReduced++
				}

			case OpModI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					if r, ok := evalLuaMod(c0, c1); ok {
						remap[in.ID] = getPreConstInt(r)
						in.Dead = true
						stats.ConstFolded++
					}
				} else if ok1 && (c1 == 1 || c1 == -1) {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpAndI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(c0 & c1)
					in.Dead = true
					stats.ConstFolded++
				} else if (ok0 && c0 == 0) || (ok1 && c1 == 0) {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == -1 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && c0 == -1 {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if in.Args[0] == in.Args[1] {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 || ok0 {
					x, m := in.Args[0], c1
					if ok0 {
						x, m = in.Args[1], c0
					}
					if d := defs[x]; d != nil && d.Op == OpAndI {
						var dm int64
						var dx ValID
						hasDM := false
						if c, ok := constInt[d.Args[1]]; ok {
							dx, dm, hasDM = d.Args[0], c, true
						} else if c, ok := constInt[d.Args[0]]; ok {
							dx, dm, hasDM = d.Args[1], c, true
						}
						if hasDM {
							merged := m & dm
							if merged == dm {
								remap[in.ID] = x
								in.Dead = true
								stats.MasksMerged++
							} else {
								in.Args[0] = dx
								in.Args[1] = getPreConstInt(merged)
								stats.MasksMerged++
							}
						}
					}
				}

			case OpOrI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(c0 | c1)
					in.Dead = true
					stats.ConstFolded++
				} else if ok1 && c1 == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && c0 == 0 {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if (ok0 && c0 == -1) || (ok1 && c1 == -1) {
					remap[in.ID] = getPreConstInt(-1)
					in.Dead = true
					stats.IdentitiesApplied++
				} else if in.Args[0] == in.Args[1] {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpXorI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(c0 ^ c1)
					in.Dead = true
					stats.ConstFolded++
				} else if in.Args[0] == in.Args[1] {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && c0 == 0 {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && c1 == -1 {
					in.Op = OpBNotI
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.IdentitiesApplied++
				} else if ok0 && c0 == -1 {
					in.Op = OpBNotI
					in.Args[0] = in.Args[1]
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.IdentitiesApplied++
				}

			case OpShlI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(evalLuaShl(c0, c1))
					in.Dead = true
					stats.ConstFolded++
				} else if ok1 && c1 == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if (ok1 && (c1 >= 64 || c1 <= -64)) || (ok0 && c0 == 0) {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpShrI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstInt(evalLuaShr(c0, c1))
					in.Dead = true
					stats.ConstFolded++
				} else if ok1 && c1 == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if (ok1 && (c1 >= 64 || c1 <= -64)) || (ok0 && c0 == 0) {
					remap[in.ID] = getPreConstInt(0)
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpSarI:
				if in.ImmI == 0 {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if c, ok := constInt[in.Args[0]]; ok && in.ImmI >= 0 && in.ImmI <= 63 {
					remap[in.ID] = getPreConstInt(c >> uint(in.ImmI))
					in.Dead = true
					stats.ConstFolded++
				}

			case OpCmpI:
				c0, ok0 := constInt[in.Args[0]]
				c1, ok1 := constInt[in.Args[1]]
				if ok0 && ok1 {
					remap[in.ID] = getPreConstBool(evalCmpI(c0, c1, in.AuxCond))
					in.Dead = true
					stats.ConstFolded++
				} else if in.Args[0] == in.Args[1] {
					res := in.AuxCond == CmpEQ || in.AuxCond == CmpLE || in.AuxCond == CmpGE
					remap[in.ID] = getPreConstBool(res)
					in.Dead = true
					stats.IdentitiesApplied++
				}

			// Bit-exact IEEE-754 float64 identities ONLY (preserves -0.0, +0.0, ±Inf, NaN).
			case OpNegF:
				if bits, ok := constFlt[in.Args[0]]; ok {
					remap[in.ID] = getPreConstFlt(bits ^ (1 << 63))
					in.Dead = true
					stats.ConstFolded++
				} else if d := defs[in.Args[0]]; d != nil && d.Op == OpNegF {
					remap[in.ID] = d.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				}

			case OpAbsF:
				if d := defs[in.Args[0]]; d != nil && (d.Op == OpAbsF || d.Op == OpNegF) {
					if d.Op == OpAbsF {
						remap[in.ID] = in.Args[0]
						in.Dead = true
					} else {
						in.Args[0] = d.Args[0]
					}
					stats.IdentitiesApplied++
				}

			case OpMulF:
				b0, ok0 := constFlt[in.Args[0]]
				b1, ok1 := constFlt[in.Args[1]]
				posOne := math.Float64bits(1.0)
				negOne := math.Float64bits(-1.0)
				if ok1 && b1 == posOne {
					remap[in.ID] = in.Args[0]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok0 && b0 == posOne {
					remap[in.ID] = in.Args[1]
					in.Dead = true
					stats.IdentitiesApplied++
				} else if ok1 && b1 == negOne {
					in.Op = OpNegF
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.StrengthReduced++
				} else if ok0 && b0 == negOne {
					in.Op = OpNegF
					in.Args[0] = in.Args[1]
					in.Args[1] = NoVal
					in.NumArgs = 1
					stats.StrengthReduced++
				}

			case OpDivF:
				b1, ok1 := constFlt[in.Args[1]]
				if ok1 {
					if b1 == math.Float64bits(1.0) {
						remap[in.ID] = in.Args[0]
						in.Dead = true
						stats.IdentitiesApplied++
					} else if b1 == math.Float64bits(-1.0) {
						in.Op = OpNegF
						in.Args[1] = NoVal
						in.NumArgs = 1
						stats.StrengthReduced++
					} else if recip, ok := isExactNormalPow2Float(b1); ok {
						in.Op = OpMulF
						in.Args[1] = getPreConstFlt(recip)
						stats.StrengthReduced++
					}
				}
			}
		}

		if blk.Term.Kind == TermCondBr && blk.Term.CondVal != NoVal {
			if r, ok := remap[blk.Term.CondVal]; ok {
				blk.Term.CondVal = r
			}
		}
	}

	if len(remap) > 0 {
		applyRemap(reg, remap)
	}
	return stats
}
