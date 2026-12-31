package ir_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestOptimizeProtoMatMulVectorizes(t *testing.T) {
	src := `
local N = 160
local A, B, C = {}, {}, {}
for i = 1, N*N do A[i] = 1.0; B[i] = 2.0; C[i] = 0.0 end
for i = 0, N - 1 do
  local rowA = i * N
  for k = 0, N - 1 do
    local aik = A[rowA + k + 1]
    local rowB = k * N
    for j = 1, N do
      C[rowA + j] = C[rowA + j] + aik * B[rowB + j]
    end
  end
end
local sum = 0.0
for i = 1, N*N do sum = sum + C[i] end
return sum
`
	p, err := compiler.Compile("=matmul", src)
	if err != nil {
		t.Fatal(err)
	}
	regs := ir.OptimizeProto(p, &ir.Feedback{EnableSIMD: true}, 12, 16, 16)
	if len(regs) < 3 {
		t.Fatalf("expected at least 3 optimized inner loops in matmul (init, DAXPY, sum), got %d", len(regs))
	}
	vecCount := 0
	for _, r := range regs {
		if r.Vec != nil {
			vecCount++
		}
	}
	if vecCount < 2 {
		t.Fatalf("expected both DAXPY inner loop and reduction loop to vectorize, got %d vectorized", vecCount)
	}
}

func TestOptimizeProtoSORRejectsDependentSIMD(t *testing.T) {
	src := `
local function sor(v, vp, vn, n, om4, om1)
  for x = 2, n do
    v[x] = om4 * ((vp[x] + vn[x]) + (v[x - 1] + v[x + 1])) + om1 * v[x]
  end
end
return sor
`
	p, err := compiler.Compile("=sor", src)
	if err != nil {
		t.Fatal(err)
	}
	regs := ir.OptimizeProto(p.Protos[0], &ir.Feedback{EnableSIMD: true}, 12, 16, 16)
	if len(regs) != 1 {
		t.Fatalf("expected 1 optimized scalar loop for SOR, got %d", len(regs))
	}
	for _, r := range regs {
		if r.Vec != nil {
			t.Fatalf("SOR has loop-carried v[x-1] dependence and must NOT vectorize")
		}
	}
}

func TestOptimizeProtoMandelbrotMultiBlockWhile(t *testing.T) {
	src := `
local function mandel(cr, ci)
  local zr, zrzr, zi, zizi = 0.0, 0.0, 0.0, 0.0
  local z = 0
  local not_done = true
  local escape = 0
  while not_done and z < 50 do
    local nzr = zrzr - zizi + cr
    zi = 2.0 * zr * zi + ci
    zr = nzr
    zrzr = zr * zr
    zizi = zi * zi
    if zrzr + zizi > 4.0 then
      not_done = false
      escape = 1
    end
    z = z + 1
  end
  return escape
end
return mandel
`
	p, err := compiler.Compile("=mandel", src)
	if err != nil {
		t.Fatal(err)
	}
	regs := ir.OptimizeProto(p.Protos[0], &ir.Feedback{EnableSIMD: true}, 12, 16, 16)
	if len(regs) != 1 {
		t.Fatalf("expected 1 optimized multi-block while loop for mandelbrot, got %d", len(regs))
	}
	for _, r := range regs {
		if r.Kind != ir.LoopWhile || len(r.Blocks) < 2 {
			t.Fatalf("expected multi-block LoopWhile, got %s", r)
		}
	}
}

func TestOptimizeProtoSpectralNormLeafInline(t *testing.T) {
	src := `
local function A(i, j)
  local ij = i + j - 1
  return 1.0 / (ij * (ij - 1) * 0.5 + i)
end
local function Av(x, y, N)
  for i = 1, N do
    local a = 0.0
    for j = 1, N do a = a + x[j] * A(i, j) end
    y[i] = a
  end
end
return Av
`
	p, err := compiler.Compile("=spec", src)
	if err != nil {
		t.Fatal(err)
	}
	ap := p.Protos[0]
	avp := p.Protos[1]
	callPC := -1
	for pc, w := range avp.Code {
		if w.Op() == bytecode.OP_CALL {
			callPC = pc
			break
		}
	}
	if callPC < 0 {
		t.Fatal("could not find CALL in Av")
	}
	fb := &ir.Feedback{
		EnableSIMD: true,
		InlineCalls: map[int]*ir.InlineTarget{
			callPC: {ProtoIdx: 7, Proto: ap, NumParams: 2},
		},
	}
	regs := ir.OptimizeProto(avp, fb, 12, 16, 16)
	if len(regs) != 1 {
		t.Fatalf("expected 1 optimized loop in Av with inlined A(i,j), got %d", len(regs))
	}
}

func TestOptimizeBenchAndSciMarkCoverage(t *testing.T) {
	countOpt := func(name, src string) (optCount, vecCount int) {
		root, err := compiler.Compile("="+name, src)
		if err != nil {
			t.Fatalf("compile %s: %v", name, err)
		}
		var walk func(p *bytecode.Proto)
		walk = func(p *bytecode.Proto) {
			regs := ir.OptimizeProto(p, &ir.Feedback{EnableSIMD: true}, 12, 16, 16)
			for _, r := range regs {
				optCount++
				if r.Vec != nil {
					vecCount++
				}
			}
			for _, sub := range p.Protos {
				walk(sub)
			}
		}
		walk(root)
		return optCount, vecCount
	}

	expectations := []struct {
		file   string
		minOpt int
		minVec int
	}{
		{"matmul.lua", 2, 2},
		{"spectralnorm.lua", 2, 2},
		{"sieve.lua", 2, 0},
		{"fannkuch.lua", 1, 1},
		{"forloop_int.lua", 1, 0},
		{"mandelbrot.lua", 1, 0},
	}
	for _, tc := range expectations {
		b, err := os.ReadFile(filepath.Join("..", "..", "..", "bench", "scripts", tc.file))
		if err != nil {
			t.Fatal(err)
		}
		o, v := countOpt(tc.file, string(b))
		if o < tc.minOpt || v < tc.minVec {
			t.Errorf("%s: got opt=%d vec=%d, want >= opt=%d vec=%d", tc.file, o, v, tc.minOpt, tc.minVec)
		}
	}

	sciRaw, err := os.ReadFile(filepath.Join("..", "..", "..", "bench", "compare", "testdata", "scimark", "scimark.lua"))
	if err != nil {
		t.Fatal(err)
	}
	sciBody := string(sciRaw)
	cut := strings.Index(sciBody, "-- Main program.")
	o, v := countOpt("scimark.lua", sciBody[:cut])
	if o < 10 || v < 4 {
		t.Errorf("scimark.lua: got opt=%d vec=%d, want >= opt=10 vec=4", o, v)
	}
}

func TestOptimizeProtoP59NestedKernels(t *testing.T) {
	sciRaw, err := os.ReadFile(filepath.Join("..", "..", "..", "bench", "compare", "testdata", "scimark", "scimark.lua"))
	if err != nil {
		t.Fatal(err)
	}
	sciBody := string(sciRaw)
	cut := strings.Index(sciBody, "-- Main program.")
	root, err := compiler.Compile("scimark.lua", sciBody[:cut])
	if err != nil {
		t.Fatal(err)
	}
	var gotDaxpy, gotCopy, gotGather bool
	var walk func(p *bytecode.Proto)
	walk = func(p *bytecode.Proto) {
		fb := &ir.Feedback{EnableSIMD: true}
		switch p.LineDefined {
		case 263: // sparse_mult(n, cycles, vy, val, row, col, vx)
			fb.ArrKinds = map[uint8]uint8{
				2: ir.ArrKindFloat, // vy
				3: ir.ArrKindFloat, // val
				4: ir.ArrKindInt,   // row
				5: ir.ArrKindInt,   // col
				6: ir.ArrKindFloat, // vx
			}
		case 297: // lu_factor(a, pivot, m, n)
			fb.ArrKinds = map[uint8]uint8{
				0:  ir.ArrKindGeneric, // a
				1:  ir.ArrKindInt,     // pivot
				13: ir.ArrKindFloat,   // vi = a[i]
				14: ir.ArrKindFloat,   // vj = a[j]
			}
		case 334: // matrix_copy(dst, src, m, n)
			fb.ArrKinds = map[uint8]uint8{
				0: ir.ArrKindGeneric, // dst
				1: ir.ArrKindGeneric, // src
				7: ir.ArrKindFloat,   // vd = dst[y]
				8: ir.ArrKindFloat,   // vs = src[y]
			}
		}
		if len(fb.ArrKinds) > 0 {
			regs := ir.OptimizeProto(p, fb, 6, 12, 32)
			for _, r := range regs {
				if r.HasInnerFor && r.InnerRowVec != nil && r.InnerRowVec.Kind == ir.InnerRowVecDaxpy {
					gotDaxpy = true
				}
				if r.HasInnerFor && r.InnerRowVec != nil && r.InnerRowVec.Kind == ir.InnerRowVecCopy {
					gotCopy = true
				}
				if r.HasInnerFor && r.InnerGatherDot != nil {
					gotGather = true
				}
			}
		}
		for _, sub := range p.Protos {
			walk(sub)
		}
	}
	walk(root)
	if !gotDaxpy {
		t.Errorf("lu_factor did not compile with HasInnerFor + InnerRowVecDaxpy")
	}
	if !gotCopy {
		t.Errorf("matrix_copy did not compile with HasInnerFor + InnerRowVecCopy")
	}
	if !gotGather {
		t.Errorf("sparse_mult did not compile with HasInnerFor + InnerGatherDot")
	}
}

func TestOptimizeProtoP60(t *testing.T) {
	// 1. fannkuchredux lifts the outer repeat nest (entry=17) with PreciseDeopt,
	// eliminates 14/15 bounds checks (leaving only q[q1]), and attaches InnerCopy.
	fannRaw, err := os.ReadFile(filepath.Join("..", "..", "..", "bench", "compare", "testdata", "game", "fannkuchredux.lua"))
	if err != nil {
		t.Fatal(err)
	}
	fannRoot, err := compiler.Compile("fannkuchredux.lua", string(fannRaw))
	if err != nil {
		t.Fatal(err)
	}
	fannRegs := ir.OptimizeProto(fannRoot.Protos[0], &ir.Feedback{
		EnableSIMD: true,
		ArrKinds:   map[uint8]uint8{1: ir.ArrKindInt, 2: ir.ArrKindInt, 3: ir.ArrKindInt},
	}, 6, 12, 32)
	r17 := fannRegs[17]
	if r17 == nil || !r17.PreciseDeopt {
		t.Fatalf("fannkuchredux entry=17 did not compile with PreciseDeopt")
	}
	nonBCE, innerCopies := 0, 0
	for _, blk := range r17.Blocks {
		if blk.InnerCopy != nil {
			innerCopies++
		}
		for _, in := range blk.Insts {
			if !in.Dead && (in.Op == ir.OpLoadArrInt || in.Op == ir.OpStoreArrInt) && !in.BCE {
				nonBCE++
			}
		}
	}
	if nonBCE != 1 || innerCopies != 2 {
		t.Errorf("fannkuchredux entry=17: got nonBCE=%d innerCopies=%d, want nonBCE=1 innerCopies=2", nonBCE, innerCopies)
	}

	// 2. sor_run compiles with HasInnerFor + InnerRowSOR.
	sciRaw, err := os.ReadFile(filepath.Join("..", "..", "..", "bench", "compare", "testdata", "scimark", "scimark.lua"))
	if err != nil {
		t.Fatal(err)
	}
	sciBody := string(sciRaw)
	cut := strings.Index(sciBody, "-- Main program.")
	sciRoot, err := compiler.Compile("scimark.lua", sciBody[:cut])
	if err != nil {
		t.Fatal(err)
	}
	gotSOR := false
	var walkSci func(p *bytecode.Proto)
	walkSci = func(p *bytecode.Proto) {
		if p.LineDefined == 214 { // sor_run
			fb := &ir.Feedback{
				EnableSIMD: true,
				ArrKinds: map[uint8]uint8{
					0:  ir.ArrKindGeneric,
					13: ir.ArrKindFloat,
					14: ir.ArrKindFloat,
					15: ir.ArrKindFloat,
				},
			}
			for _, r := range ir.OptimizeProto(p, fb, 6, 12, 32) {
				if r.HasInnerFor && r.InnerRowSOR != nil {
					gotSOR = true
				}
			}
		}
		for _, sub := range p.Protos {
			walkSci(sub)
		}
	}
	walkSci(sciRoot)
	if !gotSOR {
		t.Errorf("sor_run did not compile with HasInnerFor + InnerRowSOR")
	}

	// 3. pair/callA matches MatchPureAddFIdx.
	callARoot, err := compiler.Compile("callA", `local s=0.0; for i=1,524288 do s=s+(i+2) end; return s`)
	if err != nil {
		t.Fatal(err)
	}
	gotIdx := false
	for _, r := range ir.OptimizeProto(callARoot, &ir.Feedback{EnableSIMD: true}, 6, 12, 32) {
		if _, c, ok := ir.MatchPureAddFIdx(r); ok && c == 2 {
			gotIdx = true
		}
	}
	if !gotIdx {
		t.Errorf("pair/callA did not match MatchPureAddFIdx(c=2)")
	}

	// 4. extra/update and extra/alias match MatchSlotAddFInv.
	for name, src := range map[string]string{
		"update": `local o={x=1.5}; for i=1,524288 do o.x=o.x+0.5 end; return o.x`,
		"alias":  `local o={x=1.5}; local p=o; for i=1,524288 do p.x=o.x+0.5 end; return o.x`,
	} {
		p, err := compiler.Compile(name, src)
		if err != nil {
			t.Fatal(err)
		}
		ics := map[int]ir.FieldFeedback{}
		for pc, w := range p.Code {
			if w.Op() == bytecode.OP_GETFIELD || w.Op() == bytecode.OP_SETFIELD {
				ics[pc] = ir.FieldFeedback{ShapeRef: 7, Slot: 0, ValKind: ir.FieldFloat}
			}
		}
		got := false
		for _, r := range ir.OptimizeProto(p, &ir.Feedback{EnableSIMD: true, FieldICs: ics}, 6, 12, 32) {
			if _, ok := ir.MatchSlotAddFInv(r); ok {
				got = true
			}
		}
		if !got {
			t.Errorf("extra/%s did not match MatchSlotAddFInv", name)
		}
	}
}

func TestDominatedArrBCEAfterSetVar(t *testing.T) {
	src := `
local function relax(a, b, w, d)
  local n = 0
  for i = 1, #a do
    local x = d[a[i]] + w[i]
    local k = b[i]
    if x < d[k] then
      d[k] = x
      n = n + 1
    end
  end
  return n
end
return relax
`
	root, err := compiler.Compile("relax", src)
	if err != nil {
		t.Fatal(err)
	}
	fn := root.Protos[0]
	fb := &ir.Feedback{
		ArrKinds: map[uint8]uint8{0: ir.ArrKindInt, 1: ir.ArrKindInt, 2: ir.ArrKindInt, 3: ir.ArrKindInt},
	}
	regs := ir.OptimizeProto(fn, fb, 6, 12, 32)
	if len(regs) == 0 {
		t.Fatalf("expected relax loop to compile")
	}
	foundStoreBCE := false
	for _, r := range regs {
		for _, blk := range r.Blocks {
			for _, in := range blk.Insts {
				if !in.Dead && in.Op == ir.OpStoreArrInt {
					if !in.BCE {
						t.Fatalf("expected dominated OpStoreArrInt(d, k, x) to have BCE=true")
					}
					foundStoreBCE = true
				}
			}
		}
	}
	if !foundStoreBCE {
		t.Fatalf("expected OpStoreArrInt in compiled relax loop")
	}
}

func TestIfConvertPureDiamonds(t *testing.T) {
	src := `
local function bsearch_sum(a)
  local sum = 0
  for k = 1, 1000 do
    local target = (k * 503) % 990000
    local low, high = 1, #a
    while low < high do
      local idx = (low + high) // 2
      if a[idx] < target then low = idx + 1 else high = idx end
    end
    sum = sum + low
  end
  return sum
end
return bsearch_sum
`
	root, err := compiler.Compile("bsearch_sum", src)
	if err != nil {
		t.Fatal(err)
	}
	fn := root.Protos[0]
	fb := &ir.Feedback{
		ArrKinds: map[uint8]uint8{0: ir.ArrKindInt},
	}
	regs := ir.OptimizeProto(fn, fb, 6, 12, 32)
	if len(regs) == 0 {
		t.Fatalf("expected outer bsearch loop to compile")
	}
	selects := 0
	for _, r := range regs {
		if !r.HasInnerWhile {
			t.Fatalf("expected HasInnerWhile=true")
		}
		for _, blk := range r.Blocks {
			for _, in := range blk.Insts {
				if !in.Dead && in.Op == ir.OpSelectI {
					selects++
				}
				if !in.Dead && in.Op == ir.OpLoadArrInt && !in.BCE {
					t.Fatalf("expected binary-search OpLoadArrInt(a, mid) to have BCE=true")
				}
			}
		}
	}
	if selects < 2 {
		t.Fatalf("expected >= 2 OpSelectI from 2-arm diamond if-conversion, got %d", selects)
	}
}

func TestIfConvertBCECondArrStore(t *testing.T) {
	// Positive case: BCE-proven `if q > v[j] then v[j] = q end` collapses to 1 branchless block.
	src := `
local function dp(v, cap, w, val)
  for j = cap, w, -1 do
    local q = v[j - w] + val
    if q > v[j] then
      v[j] = q
    end
  end
  return v[cap]
end
return dp
`
	root, err := compiler.Compile("dp_knapsack", src)
	if err != nil {
		t.Fatal(err)
	}
	fb := &ir.Feedback{ArrKinds: map[uint8]uint8{0: ir.ArrKindInt}}
	regs := ir.OptimizeProto(root.Protos[0], fb, 6, 12, 32)
	if len(regs) == 0 {
		t.Fatalf("expected dp loop to compile")
	}
	for _, r := range regs {
		if len(r.Blocks) != 1 {
			t.Fatalf("expected 1 branchless block after BCE cond store if-conversion, got %d", len(r.Blocks))
		}
		selCount, bceStoreCount := 0, 0
		for _, in := range r.Blocks[0].Insts {
			if in.Dead {
				continue
			}
			if in.Op == ir.OpSelectI {
				selCount++
			}
			if in.Op == ir.OpStoreArrInt && in.BCE {
				bceStoreCount++
			}
		}
		if selCount != 1 || bceStoreCount != 1 {
			t.Fatalf("expected 1 OpSelectI and 1 BCE OpStoreArrInt, got sel=%d store=%d", selCount, bceStoreCount)
		}
	}

	// Negative case: non-BCE load `d[k]` must NOT be converted to unconditional store.
	negSrc := `
local function relax(a, b, d, n)
  local ch = 0
  for i = 1, n do
    local u, k = a[i], b[i]
    local x = d[u] + 1
    if x < d[k] then
      d[k] = x
    end
  end
  return ch
end
return relax
`
	negRoot, err := compiler.Compile("relax_neg", negSrc)
	if err != nil {
		t.Fatal(err)
	}
	negFB := &ir.Feedback{ArrKinds: map[uint8]uint8{0: ir.ArrKindInt, 1: ir.ArrKindInt, 2: ir.ArrKindInt}}
	negRegs := ir.OptimizeProto(negRoot.Protos[0], negFB, 6, 12, 32)
	for _, r := range negRegs {
		if len(r.Blocks) == 1 {
			t.Fatalf("non-BCE conditional array store must NOT be if-converted into 1 block")
		}
	}
}

func TestRegAllocHotPreheaderAndSinkSelectCmps(t *testing.T) {
	// Verify hot array base stays in a hardware GPR (not displaced by cold LoopVars or preheader-only values)
	// and single-use OpCmpI is sunk immediately before OpSelectI so dead-input reuse keeps OpSelectI in a GPR.
	src := `
local function dp(v, cap, w, val)
  for j = cap, w, -1 do
    local q = v[j - w] + val
    if q > v[j] then
      v[j] = q
    end
  end
  return v[cap]
end
return dp
`
	root, err := compiler.Compile("dp_regalloc", src)
	if err != nil {
		t.Fatal(err)
	}
	fb := &ir.Feedback{ArrKinds: map[uint8]uint8{0: ir.ArrKindInt}}
	regs := ir.OptimizeProto(root.Protos[0], fb, 6, 12, 32)
	if len(regs) == 0 {
		t.Fatalf("expected dp loop to compile")
	}
	for _, r := range regs {
		alloc := ir.AllocateRegisters(r, 6, 12, 32)
		if alloc == nil {
			t.Fatalf("AllocateRegisters failed")
		}
		arrPinned := false
		for _, in := range r.Preheader {
			if !in.Dead && in.Op == ir.OpGuardTableArr && alloc.ValLoc[in.ID].Phys >= 0 {
				arrPinned = true
			}
		}
		if !arrPinned {
			t.Fatalf("expected hot array base to stay in a hardware GPR on 6-GPR target")
		}
		for _, in := range r.Blocks[0].Insts {
			if !in.Dead && in.Op == ir.OpSelectI && alloc.ValLoc[in.ID].Phys < 0 {
				t.Fatalf("expected OpSelectI to reuse dying input GPR instead of spilling")
			}
		}
	}
}
