//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/vm"
)

func runStrPCallCase(t *testing.T, src string, jitOn bool) string {
	t.Helper()
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		t.Fatalf("OpenLibs: %v", err)
	}
	s.SetJITEnabled(jitOn)
	p, err := compiler.Compile("@strpcall", src)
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

func assertStrPCallParity(t *testing.T, name, src string) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		off := runStrPCallCase(t, src, false)
		on := runStrPCallCase(t, src, true)
		puc := runPUCLua(t, src)
		if off != on || on != puc {
			t.Fatalf("parity mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", name, puc, off, on)
		}
	})
}

func TestJITStrPCallSelectToStringParity(t *testing.T) {
	assertStrPCallParity(t, "select_and_tostring_hot", `
local out = {}
local function w(...)
  for i = 1, select("#", ...) do
    out[#out+1] = tostring((select(i, ...)))
  end
end
for i = 1, 200 do
  w("a", i, nil, "b", true, "long_" .. string.rep("x", 45))
end
local ok0, err0 = pcall(function() return select(0, 1, 2) end)
local neg = tostring((select(-1, "x", "y", "z")))
local oob = tostring((select(99, "x", "y")))
return #out .. ":" .. out[#out-4] .. ":" .. out[#out-3] .. ":" .. tostring(ok0) .. ":" .. neg .. ":" .. oob`)

	assertStrPCallParity(t, "tostring_metatable_mutation", `
local function ts(x) return tostring(x) end
local a = {}
for i = 1, 200 do a[i] = ts("hello") end
local mt = getmetatable("")
mt.__tostring = function(s) return "[" .. s .. "]" end
for i = 201, 220 do a[i] = ts("world") end
mt.__tostring = nil
for i = 221, 240 do a[i] = ts("done") end
return a[100] .. "|" .. a[210] .. "|" .. a[230]`)

	assertStrPCallParity(t, "sub_and_byte_edges", `
local s = "abcdefghijklmnop"
local sub, byte = string.sub, string.byte
local acc = 0
local last = ""
for i = 1, 250 do
  local k = (i - 1) % #s + 1
  local c = sub(s, k, k)
  acc = acc + byte(c)
  last = c
end
local neg = byte(s, -1)
local oob = tostring((byte(s, 99)))
local emp = sub(s, 5, 2)
return acc .. ":" .. last .. ":" .. neg .. ":" .. oob .. ":" .. #emp`)
}

func TestJITStrPCallTier2FusionAndPeriodicParity(t *testing.T) {
	assertStrPCallParity(t, "sliceA_float_and_int", `
local t = "abcdefghijklmnop"
local byte = string.byte
local sf = 0.0
local si = 0
for i = 1, 65536 do
  local k = (i - 1) % 16 + 1
  sf = sf + byte(t, k)
  si = si + byte(t, k)
end
return string.format("%.1f:%d", sf, si)`)

	assertStrPCallParity(t, "sliceB_fused_byte_sub", `
local t = "abcdefghijklmnop"
local byte, sub = string.byte, string.sub
local s = 0.0
for i = 1, 65536 do
  local k = (i - 1) % 16 + 1
  s = s + byte(sub(t, k, k))
end
return string.format("%.1f", s)`)

	assertStrPCallParity(t, "non_pow2_period_and_tails", `
local t = "0123456789abc"
local byte, sub = string.byte, string.sub
local function run(n)
  local s = 0.0
  for i = 1, n do
    local k = (i - 1) % 13 + 1
    s = s + byte(sub(t, k, k))
  end
  return s
end
return run(0) .. "," .. run(1) .. "," .. run(12) .. "," .. run(13) .. "," .. run(14) .. "," .. run(50000)`)

	assertStrPCallParity(t, "float_edges_negzero_nan_near_2p53", `
local t = "abcd"
local byte = string.byte
local function run(init, n)
  local s = init
  for i = 1, n do
    local k = (i - 1) % 4 + 1
    s = s + byte(t, k)
  end
  return s
end
local nz = run(-0.0, 200)
local nn = run(0/0, 200)
local big = run(9007199254740990.0, 200)
local inf = run(math.huge, 200)
return string.format("%g:%s:%.1f:%s", nz, tostring(nn ~= nn), big, tostring(inf))`)

	assertStrPCallParity(t, "string_replaced_and_shortened_deopt", `
local byte = string.byte
local function run(t, n)
  local s = 0
  for i = 1, n do
    local k = (i - 1) % 8 + 1
    s = s + (byte(t, k) or 0)
  end
  return s
end
local r1 = run("abcdefgh", 10000)
local r2 = run("ab", 1000)
return r1 .. ":" .. r2`)
}

func TestJITStrPCallPurePCallInlineParity(t *testing.T) {
	assertStrPCallParity(t, "pcall_pure_leaf_r1", `
local function f(x) return x + 3 end
local s = 0
for i = 1, 16384 do
  local ok, v = pcall(f, i)
  if ok then s = s + v end
end
return s`)

	assertStrPCallParity(t, "pcall_two_arg_and_single_ret", `
local function f(a, b) return a * 3 + b end
local s = 0
local oks = 0
for i = 1, 4000 do
  local ok, v = pcall(f, i, i % 7)
  if ok then s = s + v end
  if pcall(f, i, 1) then oks = oks + 1 end
end
return s .. ":" .. oks`)

	assertStrPCallParity(t, "pcall_deopt_on_bad_arg_and_replacement", `
local function f(x) return x + 3 end
local function run(fn, n, badAt)
  local s, errs = 0, 0
  for i = 1, n do
    local arg = (i == badAt) and "nope" or i
    local ok, v = pcall(fn, arg)
    if ok then s = s + v else errs = errs + 1 end
  end
  return s .. ":" .. errs
end
local r1 = run(f, 5000, 3000)
local r2 = run(function(x) error("boom") end, 500, -1)
return r1 .. "|" .. r2`)

	assertStrPCallParity(t, "pcall_global_replaced", `
local function f(x) return x + 1 end
local function run(n)
  local s = 0
  for i = 1, n do
    local ok, v = pcall(f, i)
    if ok then s = s + v end
  end
  return s
end
local r1 = run(2000)
local saved = pcall
pcall = function(fn, x) return true, fn(x) * 2 end
local r2 = run(200)
pcall = saved
return r1 .. ":" .. r2`)
}
