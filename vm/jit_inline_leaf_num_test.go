//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"bytes"
	"os"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/vm"
)

func runLua3WayFull(t *testing.T, name, src string) string {
	t.Helper()
	p, err := compiler.Compile("="+name, src)
	if err != nil {
		t.Fatalf("%s compile: %v", name, err)
	}
	runMode := func(jit, simd bool) (string, error) {
		s := vm.NewState()
		defer s.Close()
		s.OpenLibs(vm.LibAll)
		if jit {
			s.SetJITEnabled(true)
			if !s.JITEnabled() {
				t.Fatalf("%s: JIT unavailable", name)
			}
			s.SetJITSIMDEnabled(simd)
		}
		var out bytes.Buffer
		s.SetOutput(&out)
		cl, err := s.Load(p)
		if err != nil {
			return "", err
		}
		_, err = s.Call(vm.ClosureValue(cl))
		return out.String(), err
	}
	outNo, errNo := runMode(false, false)
	outSc, errSc := runMode(true, false)
	outSi, errSi := runMode(true, true)
	if (errNo == nil) != (errSc == nil) || (errNo == nil) != (errSi == nil) {
		t.Fatalf("%s error mismatch:\n  noJIT: %v\n  scal:  %v\n  simd:  %v", name, errNo, errSc, errSi)
	}
	if outNo != outSc || outNo != outSi {
		t.Fatalf("%s output mismatch:\n  noJIT: %q\n  scal:  %q\n  simd:  %q", name, outNo, outSc, outSi)
	}
	return outNo
}

func TestJITInlinePureNumericLeaves(t *testing.T) {
	t.Run("2arg_3arg_temps_arith_mod_idiv", func(t *testing.T) {
		src := `
local function f1(x)
  local t = x + 3
  return (t - 1) * 2
end
local function f2(i, j)
  local ij = i + j - 1
  return 1.0 / (ij * (ij - 1) * 0.5 + i)
end
local function f3(a, b, c)
  local q = (a + b) // (c % 5 + 1)
  local r = (a * 3 - b) % 7
  return q + r - 2
end
local s1, s2, s3 = 0, 0.0, 0
for i = 1, 200 do
  s1 = s1 + f1(i)
  s2 = s2 + f2(i, (i % 13) + 1)
  s3 = s3 + f3(i, i + 7, i + 2)
end
print(s1, string.format("%.12g", s2), s3)
`
		runLua3WayFull(t, "2arg_3arg_temps_arith_mod_idiv", src)
	})

	t.Run("int_float_promotion_and_divzero", func(t *testing.T) {
		src := `
local function ratio(a, b)
  local t = a + 1.5
  return t / b
end
local function zero_div(x, y)
  return x / (y - y)
end
local s = 0.0
for i = 1, 100 do
  s = s + ratio(i, i + 1)
end
local pinf, ninf, nan = 0.0, 0.0, 0.0
for i = 1, 20 do
  pinf = zero_div(1.0, i)
  ninf = zero_div(-1.0, i)
  nan = zero_div(0.0, i)
end
print(string.format("%.12g", s), tostring(pinf), tostring(ninf), tostring(nan ~= nan))
`
		runLua3WayFull(t, "int_float_promotion_and_divzero", src)
	})

	t.Run("runtime_mod_divzero_deopt", func(t *testing.T) {
		src := `
local function mod_dyn(a, b)
  return a % b
end
local function idiv_dyn(a, b)
  return a // b
end
local function run(fn)
  local s = 0
  for i = 1, 60 do
    local d = (i == 50) and 0 or 3
    s = s + fn(i, d)
  end
  return s
end
local ok1, e1 = pcall(run, mod_dyn)
local ok2, e2 = pcall(run, idiv_dyn)
print(ok1, e1 ~= nil, ok2, e2 ~= nil)
`
		runLua3WayFull(t, "runtime_mod_divzero_deopt", src)
	})

	t.Run("runtime_callee_swap", func(t *testing.T) {
		src := `
local function add2(a, b) return a + b end
local function mul2(a, b) return a * b end
local f = add2
local s = 0
for i = 1, 120 do
  if i == 80 then f = mul2 end
  s = s + f(i, 3)
end
print(s)
`
		runLua3WayFull(t, "runtime_callee_swap", src)
	})

	t.Run("closure_upvalue_mismatch_guard", func(t *testing.T) {
		src := `
local function make(k)
  return function(x, y)
    return (x + y) * k
  end
end
local fn = make(2)
local fn2 = make(5)
local s = 0
for i = 1, 120 do
  if i == 70 then fn = fn2 end
  s = s + fn(i, 1)
end
print(s)
`
		runLua3WayFull(t, "closure_upvalue_mismatch_guard", src)
	})

	t.Run("nested_widened_accum_edge_N", func(t *testing.T) {
		src := `
local function A(i, j)
  local ij = i + j - 1
  return 1.0 / (ij * (ij - 1) * 0.5 + i)
end
local function runN(N)
  local x, y = {}, {}
  for i = 1, N do x[i] = 1.0; y[i] = 0.0 end
  for i = 1, N do
    local a = 0
    for j = 1, N do a = a + x[j] * A(i, j) end
    y[i] = a
  end
  local s = 0.0
  for i = 1, N do s = s + y[i] end
  return s
end
print(runN(0), string.format("%.12g", runN(1)), string.format("%.12g", runN(40)))
`
		runLua3WayFull(t, "nested_widened_accum_edge_N", src)
	})

	t.Run("game_spectralnorm_parity", func(t *testing.T) {
		src, err := os.ReadFile("../bench/compare/testdata/game/spectralnorm.lua")
		if err != nil {
			t.Fatal(err)
		}
		got := runLua3WayFull(t, "game_spectralnorm_parity", "io.write = function(s) print((s:gsub('\\n$', ''))) end\n"+string(src))
		if got != "1.274219991\n" {
			t.Fatalf("unexpected spectralnorm output: %q", got)
		}
	})

	t.Run("moving_box_and_polymorphic_methods_modk", func(t *testing.T) {
		src := `
local function run_box()
  local Box = {}
  Box.__index = Box
  function Box:slide(v)
    self.x = (self.x + v) % 1031
    return self.x
  end
  local a = {}
  for i = 1, 50 do a[i] = setmetatable({x = i}, Box) end
  local s = 0
  for i = 1, 4000 do
    local o = a[i % 50 + 1]
    s = s + o:slide(i % 11)
  end
  return s
end
local function run_poly()
  local m1, m2 = {}, {}
  function m1:apply(v) return (v + self.a) % 7919 end
  function m2:apply(v) return (v * self.b + 1) % 7919 end
  local entries = {}
  for k = 1, 128 do
    local m = (k % 3 == 1) and m1 or m2
    entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
  end
  local v = 0
  for i = 1, 4000 do
    v = entries[i % 128 + 1]:apply(v)
  end
  return v
end
print(run_box(), run_box(), run_poly(), run_poly())
`
		runLua3WayFull(t, "moving_box_and_polymorphic_methods_modk", src)
	})
}
