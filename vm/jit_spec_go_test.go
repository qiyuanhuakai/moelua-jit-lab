//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/vm"
)

func runSpecCase(t *testing.T, src string, jitOn bool) string {
	t.Helper()
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		t.Fatalf("OpenLibs: %v", err)
	}
	s.SetJITEnabled(jitOn)
	p, err := compiler.Compile("@jit_spec", src)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	res, err := s.Call(vm.ClosureValue(cl))
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if len(res) == 0 {
		return ""
	}
	return s.FormatValue(res[0])
}

func assertSpecParity(t *testing.T, name, src string) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		off := runSpecCase(t, src, false)
		on := runSpecCase(t, src, true)
		puc := runPUCLua(t, src)
		if off != on || on != puc {
			t.Fatalf("parity mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", name, puc, off, on)
		}
	})
}

func TestJITSpecEQParity(t *testing.T) {
	assertSpecParity(t, "short_strings_hot_loop", `
local chars = {"{", "}", "[", "]", ":", ",", "\"", "a", "b", "0", " ", "z"}
local function scan(s)
  local n = #s
  local hit, miss = 0, 0
  for i = 1, n do
    local ch = s:sub(i, i)
    if ch ~= "}" then miss = miss + 1 else hit = hit + 1 end
    if ch == ":" then hit = hit + 2 end
    if ch == "a" then hit = hit + 3 end
    if ch ~= ch then miss = miss + 100 end
  end
  return hit .. ":" .. miss
end
local parts = {}
for i = 1, 600 do parts[i] = chars[(i % #chars) + 1] end
local buf = table.concat(parts)
local acc = ""
for r = 1, 5 do acc = scan(buf) end
return acc`)

	assertSpecParity(t, "frozen_and_long_strings", `
local a = "abc"
local b = table.concat({"a", "b", "c"})
local c = table.concat({"a", "b", "d"})
local l1 = string.rep("0123456789abcdef", 20)
local l2 = string.rep("0123456789abcdef", 19) .. "0123456789abcdef"
local l3 = string.rep("0123456789abcdef", 19) .. "0123456789abcdeg"
local e1, e2 = "", table.concat({})
local eq, neq = 0, 0
for i = 1, 500 do
  if a == b then eq = eq + 1 end
  if a ~= c then neq = neq + 1 end
  if l1 == l2 then eq = eq + 1 end
  if l1 ~= l3 then neq = neq + 1 end
  if e1 == e2 then eq = eq + 1 end
  if "x" ~= string.char(120) then neq = neq + 100 end
end
return eq .. ":" .. neq`)

	assertSpecParity(t, "numbers_nan_signed_zero_precision", `
local nan = 0 / 0
local pz, nz = 0.0, -0.0
local bigI = 9007199254740993
local bigF = 9007199254740992.0
local vals = {nan, pz, nz, 0, 1, 1.0, -1, -1.0, bigI, bigF, math.maxinteger, math.mininteger, math.huge, -math.huge, "1", true, false, nil}
local function eqBits()
  local eq, neq = 0, 0
  for i = 1, #vals do
    for j = 1, #vals do
      if vals[i] == vals[j] then eq = eq + 1 else neq = neq + 1 end
    end
  end
  return eq .. ":" .. neq
end
local out
for r = 1, 40 do out = eqBits() end
return out`)

	assertSpecParity(t, "tables_and_eq_metamethod", `
local t1, t2 = {}, {}
local mtEq = { __eq = function(a, b) return a.v == b.v end }
local mtFalse = { __eq = function() return false end }
local mtNil = { __eq = function() return nil end }
local mtNum = { __eq = function() return 0 end }
local a = setmetatable({v = 42}, mtEq)
local b = setmetatable({v = 42}, mtEq)
local c = setmetatable({v = 99}, mtEq)
local d = setmetatable({v = 42}, mtFalse)
local e = setmetatable({v = 42}, mtNil)
local f = setmetatable({v = 42}, mtNum)
local function check(x, y)
  local r = 0
  for i = 1, 300 do
    if x == y then r = r + 1 end
    if x ~= y then r = r + 2 end
  end
  return r
end
local s1 = check(t1, t1) .. "," .. check(t1, t2) .. "," .. check(a, b) .. "," .. check(a, c) .. "," .. check(a, d) .. "," .. check(a, e) .. "," .. check(a, f)
setmetatable(t2, mtEq)
t1.v, t2.v = 7, 7
local s2 = check(t1, t2)
setmetatable(t2, nil)
local s3 = check(t1, t2)
return s1 .. "|" .. s2 .. "|" .. s3`)
}

func TestJITSpecVarargParity(t *testing.T) {
	assertSpecParity(t, "fixed_open_single_zero", `
local function v0(...) end
local function v1(...) local x = ...; return tostring(x) end
local function v3(...) local a, b, c = ...; return tostring(a)..","..tostring(b)..","..tostring(c) end
local function vopen(...) return select("#", ...), ... end
local function vp2(p, q, ...)
  local a, b = ...
  return tostring(p)..","..tostring(q)..","..select("#", ...)..","..tostring(a)..","..tostring(b)
end
local out = {}
for i = 1, 300 do
  v0(); v0(1, 2, 3)
  if i == 300 then
    out[#out+1] = v1()
    out[#out+1] = v1(42, 99)
    out[#out+1] = v3()
    out[#out+1] = v3(1)
    out[#out+1] = v3(1, 2, 3, 4)
    local n, x, y, z = vopen(10, nil, 30)
    out[#out+1] = n..":"..tostring(x)..":"..tostring(y)..":"..tostring(z)
    out[#out+1] = vp2()
    out[#out+1] = vp2("a")
    out[#out+1] = vp2("a", "b")
    out[#out+1] = vp2("a", "b", "c", "d", "e")
  else
    v1(i, i+1)
    v3(i, i+1, i+2, i+3)
    vopen(i, nil, i+2)
    vp2("a", "b", i, i+1)
  end
end
return table.concat(out, "|")`)

	assertSpecParity(t, "many_fixed_params_and_extra", `
local function f10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,...)
  local n = select("#", ...)
  local s = (a1 or 0) + (a5 or 0) + (a10 or 0)
  for i = 1, n do s = s + (select(i, ...) or 0) end
  return n .. ":" .. s
end
local function f35(p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15,p16,p17,p18,p19,p20,p21,p22,p23,p24,p25,p26,p27,p28,p29,p30,p31,p32,p33,p34,p35,...)
  return (p1 or -1) .. "," .. (p32 or -1) .. "," .. (p35 or -1) .. "," .. select("#", ...) .. "," .. tostring((select(1, ...)))
end
local acc = ""
for i = 1, 250 do
  acc = f10(1,2,3,4,5) .. "|" .. f10(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15) .. "|" ..
        f35(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,99,100) .. "|" ..
        f35(1,2,3)
end
return acc`)

	assertSpecParity(t, "named_vararg_table_fallback", `
local function vt(a, ...t)
  local s = a or 0
  for i = 1, t.n do s = s + (t[i] or 0) end
  return t.n .. ":" .. s
end
local out = ""
for i = 1, 300 do
  out = vt(1, 2, 3, nil, 5) .. "," .. vt(7)
end
return out`)

	assertSpecParity(t, "nested_io_write_pattern", `
local buf = {}
local function mywrite(...)
  for i = 1, select("#", ...) do
    buf[#buf+1] = tostring((select(i, ...)))
  end
end
for i = 1, 400 do
  mywrite("x", i, ":", i % 7, ";")
end
return #buf .. ":" .. buf[#buf-2] .. ":" .. buf[#buf]`)

	assertSpecParity(t, "large_vararg_stack_growth_and_hook", `
local function sum(...)
  local t = {...}
  local s = 0
  for i = 1, #t do s = s + t[i] end
  return s
end
local big = {}
for i = 1, 300 do big[i] = i end
local r1 = 0
for i = 1, 100 do r1 = sum(table.unpack(big)) end

local calls = 0
local function v(a, ...) return (a or 0) + select("#", ...) end
debug.sethook(function() calls = calls + 1 end, "c")
local r2 = 0
for i = 1, 50 do r2 = r2 + v(i, 1, 2, 3) end
debug.sethook()
return r1 .. ":" .. r2 .. ":" .. (calls >= 50 and "ok" or "miss")`)
}

func TestJITSpecGetTabUpInvalidation(t *testing.T) {
	assertSpecParity(t, "global_and_upval_mutation", `
G = 1
local u = 10
local function get()
  return G + u
end
local acc = 0
for i = 1, 300 do
  acc = acc + get()
end
G = 5
u = 20
for i = 1, 300 do
  acc = acc + get()
end
G = nil
setmetatable(_ENV, { __index = function(_, k) if k == "G" then return 100 end end })
for i = 1, 300 do
  acc = acc + get()
end
setmetatable(_ENV, nil)
return acc`)
}

func loadGlobalFn(t testing.TB, s *vm.State, src, name string) vm.Value {
	t.Helper()
	p, err := compiler.Compile("@"+name, src)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if _, err := s.Call(vm.ClosureValue(cl)); err != nil {
		t.Fatalf("Call init: %v", err)
	}
	return s.GetGlobal(name)
}

func TestGoEmbedZeroAllocCall(t *testing.T) {
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		t.Fatalf("OpenLibs: %v", err)
	}
	s.SetJITEnabled(true)

	fn0 := loadGlobalFn(t, s, `cnt = 0; function f0() cnt = cnt + 1 end`, "f0")
	fnInt := loadGlobalFn(t, s, `function fi(x) return x + 7 end`, "fi")
	fnFloat := loadGlobalFn(t, s, `function ff(x) return x * 1.5 end`, "ff")
	fnFloatFromInt := loadGlobalFn(t, s, `function ffi(x) return 42 end`, "ffi")
	fnBad := loadGlobalFn(t, s, `function fbad() return "nope" end`, "fbad")
	fnMulti := loadGlobalFn(t, s, `function fm(a, b) return a + b, a - b, a * b end`, "fm")
	fnZero := loadGlobalFn(t, s, `function fz() end`, "fz")

	// Warm up JIT.
	for i := 0; i < 100; i++ {
		if err := s.Call0(fn0); err != nil {
			t.Fatalf("Call0 warmup: %v", err)
		}
		v, err := s.Call1Int(fnInt, int64(i))
		if err != nil || v != int64(i)+7 {
			t.Fatalf("Call1Int warmup: got %d, %v", v, err)
		}
		fv, err := s.Call1Float(fnFloat, 2.0)
		if err != nil || fv != 3.0 {
			t.Fatalf("Call1Float warmup: got %g, %v", fv, err)
		}
	}

	// Correctness checks for edge cases.
	if got, err := s.Call1Float(fnFloatFromInt, 0); err != nil || got != 42.0 {
		t.Fatalf("Call1Float(int return): got %g, %v", got, err)
	}
	if _, err := s.Call1Int(fnBad, 0); err == nil || !strings.Contains(err.Error(), "integer") {
		t.Fatalf("Call1Int(string return): expected integer error, got %v", err)
	}
	if _, err := s.Call1Float(fnBad, 0); err == nil || !strings.Contains(err.Error(), "number") {
		t.Fatalf("Call1Float(string return): expected number error, got %v", err)
	}
	if _, err := s.Call1Int(fnFloat, 1); err == nil || !strings.Contains(err.Error(), "integer") {
		t.Fatalf("Call1Int(float return): expected integer error, got %v", err)
	}
	if got, err := s.CallInto(nil, fnMulti, vm.IntValue(10), vm.IntValue(3)); err != nil || len(got) != 3 ||
		got[0].Int() != 13 || got[1].Int() != 7 || got[2].Int() != 30 {
		t.Fatalf("CallInto(grow): got %v, %v", got, err)
	}
	dst := make([]vm.Value, 0, 4)
	if got, err := s.CallInto(dst, fnZero); err != nil || len(got) != 0 {
		t.Fatalf("CallInto(zero): got %v, %v", got, err)
	}
	var args2 [2]vm.Value
	args2[0] = vm.IntValue(10)
	args2[1] = vm.IntValue(3)
	if got, err := s.CallInto(dst, fnMulti, args2[:]...); err != nil || len(got) != 3 ||
		got[0].Int() != 13 || got[1].Int() != 7 || got[2].Int() != 30 {
		t.Fatalf("CallInto(reuse): got %v, %v", got, err)
	}
	if got := s.GetGlobal("cnt").Int(); got != 100 {
		t.Fatalf("Call0 cnt = %d, want 100", got)
	}

	// Zero-allocation assertions.
	if allocs := testing.AllocsPerRun(1000, func() {
		if err := s.Call0(fn0); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("Call0 allocs/op = %g, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(1000, func() {
		if _, err := s.Call1(fnInt, vm.IntValue(5)); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("Call1 allocs/op = %g, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(1000, func() {
		if _, err := s.Call1Int(fnInt, 5); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("Call1Int allocs/op = %g, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(1000, func() {
		if _, err := s.Call1Float(fnFloat, 2.0); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("Call1Float allocs/op = %g, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(1000, func() {
		var err error
		dst, err = s.CallInto(dst[:0], fnMulti, args2[:]...)
		if err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("CallInto allocs/op = %g, want 0", allocs)
	}
}

func BenchmarkGoEmbedZeroAllocCall(b *testing.B) {
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		b.Fatalf("OpenLibs: %v", err)
	}
	s.SetJITEnabled(true)

	fn0 := loadGlobalFn(b, s, `function f0() end`, "f0")
	fnInt := loadGlobalFn(b, s, `function fi(x) return x + 7 end`, "fi")
	fnFloat := loadGlobalFn(b, s, `function ff(x) return x * 1.5 end`, "ff")
	fnMulti := loadGlobalFn(b, s, `function fm(a, b) return a + b, a - b, a * b end`, "fm")

	for i := 0; i < 64; i++ {
		_ = s.Call0(fn0)
		_, _ = s.Call1Int(fnInt, int64(i))
		_, _ = s.Call1Float(fnFloat, float64(i))
	}

	b.Run("Call0", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if err := s.Call0(fn0); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Call1", func(b *testing.B) {
		b.ReportAllocs()
		arg := vm.IntValue(5)
		for i := 0; i < b.N; i++ {
			if _, err := s.Call1(fnInt, arg); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Call1Int", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := s.Call1Int(fnInt, int64(i)); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Call1Float", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := s.Call1Float(fnFloat, float64(i)); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("CallInto", func(b *testing.B) {
		b.ReportAllocs()
		dst := make([]vm.Value, 0, 4)
		var args2 [2]vm.Value
		args2[0] = vm.IntValue(10)
		args2[1] = vm.IntValue(3)
		for i := 0; i < b.N; i++ {
			var err error
			dst, err = s.CallInto(dst[:0], fnMulti, args2[:]...)
			if err != nil {
				b.Fatal(err)
			}
		}
	})
}
