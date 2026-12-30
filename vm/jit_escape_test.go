//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"runtime"
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
	"github.com/yuchanns/moelua/vm"
)

func TestJITEscapeAnalysisAndSRAParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{"pair_allocB", `
local x = 1.5
local s = 0.0
for i = 1, 100000 do
  local t = {x = x}
  s = s + t.x
end
return s`},
		{"multi_field_mutation_and_bool", `
local s = 0
for i = 1, 50000 do
  local p = {x = i, y = i + 1, ok = true}
  p.x = p.x + 2
  if p.ok then
    s = s + p.x * p.y
  end
end
return s`},
		{"array_tuple_setlist", `
local s = 0
for i = 1, 50000 do
  local pair = {i, i + 1, i * 2}
  s = s + pair[1] + pair[2] + pair[3]
end
return s`},
		{"local_alias", `
local s = 0
for i = 1, 50000 do
  local p = {x = i, y = 3}
  local q = p
  q.x = q.x + 1
  s = s + p.x * q.y
end
return s`},
		{"branch_read_dominating_virt", `
local s = 0.0
for i = 1, 50000 do
  local p = {x = 1.5, y = 2.5}
  if i % 2 == 0 then
    s = s + p.x
  else
    s = s + p.y
  end
end
return s`},
		{"inlined_ctor_and_reader", `
local function make_vec(x, y)
  return {x = x, y = y}
end
local function norm2(v)
  return v.x * v.x + v.y * v.y
end
local function run(n)
  local s = 0
  for i = 1, n do
    local v = make_vec(i, i + 1)
    s = s + norm2(v)
  end
  return s
end
return run(2000)..","..run(20000)`},
		{"escape_into_table", `
local a = {}
for i = 1, 10000 do
  local o = {x = i}
  a[i % 256 + 1] = o
end
local s = 0
for i = 1, 256 do s = s + a[i].x end
return s`},
		{"escape_via_upvalue", `
local saved
for i = 1, 10000 do
  local t = {x = i}
  saved = t
end
return saved.x`},
		{"escape_via_tostring_call", `
local s = 0
for i = 1, 5000 do
  local t = {x = i}
  if i == 5000 then
    return tostring(type(t))..":"..t.x
  end
  s = s + t.x
end
return s`},
		{"escape_pointer_identity", `
local eq = 0
for i = 1, 5000 do
  local a = {x = 1}
  local b = {x = 1}
  if a == b then eq = eq + 1 end
  if a == a then eq = eq + 10 end
end
return eq`},
		{"escape_missing_field_nil", `
local nils = 0
for i = 1, 5000 do
  local t = {x = i}
  if t.y == nil then nils = nils + 1 end
end
return nils`},
		{"escape_metatable_newindex_gc", `
local hits = 0
local mt = {__newindex = function(t, k, v) hits = hits + 1; rawset(t, k, v) end}
for i = 1, 5000 do
  local t = setmetatable({}, mt)
  t.x = i
end
return hits`},
		{"escape_ctor_rebound_between_calls", `
local make = function(x, y) return {x = x, y = y} end
local function run(n)
  local s = 0
  for i = 1, n do
    local v = make(i, i + 1)
    s = s + v.x + v.y
  end
  return s
end
local r1 = run(10000)
make = function(x, y) return {x = x * 2, y = y * 3} end
local r2 = run(10000)
return r1..","..r2`},
		{"mixed_loops_exact", `
local N = 65536
local s = 0.0
for i = 1, N // 16 do
  local t = {x = 1.5}
  s = s + t.x
end
local o = {x = 2.5}
for i = 1, N do
  s = s + o.x
end
return s`},
		{"mid_loop_deopt_array_type_change", `
local function run(a, n)
  local s = 0
  for i = 1, n do
    local t = {x = a[i]}
    s = s + t.x
  end
  return s
end
local a = {}
for i = 1, 10000 do a[i] = i end
local r1 = run(a, 10000)
a[5000] = 1.5
local r2 = run(a, 10000)
return tostring(r1)..","..string.format("%.1f", r2)`},
		{"hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local s = 0
for i = 1, 2000 do
  local t = {x = i}
  s = s + t.x
end
debug.sethook()
return s..":"..(hits > 0 and "ok" or "miss")`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			on, _ := runWithAlgFlags(t, tc.src, true, ir.AlgDefault)
			puc := runPUCLua(t, tc.src)
			if off != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
			}
		})
	}
}

func firstLoopReg(regs map[int]*ir.LoopRegion) *ir.LoopRegion {
	for _, r := range regs {
		return r
	}
	return nil
}

func TestJITEscapeIRVirtualizationCounts(t *testing.T) {
	// 1. Direct NEWTABLE scalarization (`pair/allocB`).
	pAlloc, err := compiler.Compile("@allocB", `
local x = 1.5
local s = 0.0
for i = 1, 100000 do
  local t = {x = x}
  s = s + t.x
end
return s`)
	if err != nil {
		t.Fatal(err)
	}
	rAlloc := firstLoopReg(ir.OptimizeProto(pAlloc, &ir.Feedback{EnableSIMD: true, AlgFlags: ir.AlgDefault}, 6, 12, 32))
	if rAlloc == nil || rAlloc.VirtElimCount != 1 || rAlloc.VirtFieldOpsElim < 2 {
		t.Fatalf("expected pair/allocB virtualized (1 alloc, >=2 field ops), got %+v", rAlloc)
	}
	if rAlloc.Alg == nil || rAlloc.Alg.Kind != ir.AlgR4ExactFloatRed {
		t.Fatalf("expected scalarized pair/allocB to fold into R4, got alg=%+v", rAlloc.Alg)
	}

	// 2. Integer struct -> scalarized into R1!
	pInt, err := compiler.Compile("@intStruct", `
local s = 0
for i = 1, 100000 do
  local p = {x = i, y = i + 1}
  s = s + p.x + p.y
end
return s`)
	if err != nil {
		t.Fatal(err)
	}
	rInt := firstLoopReg(ir.OptimizeProto(pInt, &ir.Feedback{EnableSIMD: true, AlgFlags: ir.AlgDefault}, 6, 12, 32))
	if rInt == nil || rInt.VirtElimCount != 1 {
		t.Fatalf("expected intStruct virtualized, got %+v", rInt)
	}
	if rInt.Alg == nil || rInt.Alg.Kind != ir.AlgR1IntArithRed {
		t.Fatalf("expected scalarized intStruct to fold into R1, got alg=%+v", rInt.Alg)
	}

	// 3. Cross-function constructor + reader inlining!
	pCtor, err := compiler.Compile("@ctor", `
local function make_vec(x, y) return {x = x, y = y} end
local function norm2(v) return v.x * v.x + v.y * v.y end
local s = 0
for i = 1, 100000 do
  local v = make_vec(i, i + 1)
  s = s + norm2(v)
end
return s`)
	if err != nil {
		t.Fatal(err)
	}
	makeP := pCtor.Protos[0]
	normP := pCtor.Protos[1]
	inlines := map[int]*ir.InlineTarget{}
	for pc, w := range pCtor.Code {
		if w.Op() == bytecode.OP_CALL {
			if len(inlines) == 0 {
				inlines[pc] = &ir.InlineTarget{Proto: makeP, ProtoIdx: 1, NumParams: 2, FromLocal: true, LocalSlot: 0}
			} else {
				inlines[pc] = &ir.InlineTarget{Proto: normP, ProtoIdx: 2, NumParams: 1, FromLocal: true, LocalSlot: 1}
			}
		}
	}
	rCtor := firstLoopReg(ir.OptimizeProto(pCtor, &ir.Feedback{EnableSIMD: true, AlgFlags: ir.AlgDefault, InlineCalls: inlines}, 6, 12, 32))
	if rCtor == nil || rCtor.VirtCtorInlines != 1 || rCtor.VirtReaderInlines != 1 || rCtor.VirtElimCount != 1 {
		t.Fatalf("expected ctor+reader virtualization, got %+v", rCtor)
	}

	// 4. Escaping table MUST NOT virtualize!
	pEsc, err := compiler.Compile("@esc", `
local a = {}
for i = 1, 10000 do
  local o = {x = i}
  a[i % 256 + 1] = o
end
return a[1].x`)
	if err != nil {
		t.Fatal(err)
	}
	regsEsc := ir.OptimizeProto(pEsc, &ir.Feedback{EnableSIMD: true}, 6, 12, 32)
	if len(regsEsc) != 0 {
		t.Fatalf("expected escaping loop rejected from virtualization, got %d regions", len(regsEsc))
	}
}

func TestJITEscapeZeroAllocLoop(t *testing.T) {
	src := `
return function(n)
  local x = 1.5
  local s = 0.0
  for i = 1, n do
    local t = {x = x}
    s = s + t.x
  end
  return s
end`
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		t.Fatal(err)
	}
	s.SetJITEnabled(true)
	p, err := compiler.Compile("@zero_alloc", src)
	if err != nil {
		t.Fatal(err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatal(err)
	}
	res, err := s.Call(vm.ClosureValue(cl))
	if err != nil {
		t.Fatal(err)
	}
	fn := res[0]
	// Warm up JIT.
	if _, err := s.Call(fn, vm.IntValue(10000)); err != nil {
		t.Fatal(err)
	}
	var m0, m1 runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&m0)
	out, err := s.Call(fn, vm.IntValue(500000))
	if err != nil {
		t.Fatal(err)
	}
	runtime.ReadMemStats(&m1)
	if out[0].Float() != 750000.0 {
		t.Fatalf("got %v, want 750000.0", out[0])
	}
	// 500k iterations of virtualized `{x = x}` should trigger zero Go heap growth for Lua tables.
	if delta := m1.TotalAlloc - m0.TotalAlloc; delta > 4096 {
		t.Fatalf("expected near-zero Go heap alloc on virtualized 500k-iter loop, got %d bytes", delta)
	}
}
