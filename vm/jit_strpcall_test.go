//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
	"github.com/yuchanns/moelua/vm"
)

func runStrPCallCaseWithAlg(t *testing.T, src string, jitOn bool, algFlags ir.AlgFlags) (string, ir.AlgReport) {
	t.Helper()
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		t.Fatalf("OpenLibs: %v", err)
	}
	s.SetJITEnabled(jitOn)
	if jitOn {
		s.SetJITAlgFlags(algFlags)
	}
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
		return "", s.JITAlgReport()
	}
	return s.FormatValue(res[0]), s.JITAlgReport()
}

func assertStrPCallAllModesParity(t *testing.T, name, src string, expectAlgExec bool) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		puc := runPUCLua(t, src)
		interp, _ := runStrPCallCaseWithAlg(t, src, false, 0)
		allOut, allRep := runStrPCallCaseWithAlg(t, src, true, ir.AlgDefault|ir.AlgTrace)
		offOut, offRep := runStrPCallCaseWithAlg(t, src, true, ir.AlgTrace)
		dryOut, dryRep := runStrPCallCaseWithAlg(t, src, true, ir.AlgDefault|ir.AlgDryRun|ir.AlgTrace)
		if interp != puc || allOut != puc || offOut != puc || dryOut != puc {
			t.Fatalf("parity mismatch on %s:\n  puc   =%q\n  interp=%q\n  all   =%q\n  off   =%q\n  dry   =%q",
				name, puc, interp, allOut, offOut, dryOut)
		}
		offExec := offRep.R1.Executed + offRep.R2.Executed + offRep.R3.Executed + offRep.R4.Executed + offRep.R5.Executed
		offEmit := offRep.R1.Emitted + offRep.R2.Emitted + offRep.R3.Emitted + offRep.R4.Emitted + offRep.R5.Emitted
		dryExec := dryRep.R1.Executed + dryRep.R2.Executed + dryRep.R3.Executed + dryRep.R4.Executed + dryRep.R5.Executed
		dryEmit := dryRep.R1.Emitted + dryRep.R2.Emitted + dryRep.R3.Emitted + dryRep.R4.Emitted + dryRep.R5.Emitted
		if offExec != 0 || offEmit != 0 {
			t.Fatalf("%s: expected off emitted/executed == 0, got emit=%d exec=%d", name, offEmit, offExec)
		}
		if dryExec != 0 || dryEmit != 0 {
			t.Fatalf("%s: expected dry emitted/executed == 0, got emit=%d exec=%d", name, dryEmit, dryExec)
		}
		if expectAlgExec {
			allExec := allRep.R1.Executed + allRep.R2.Executed + allRep.R3.Executed + allRep.R4.Executed + allRep.R5.Executed
			if allExec == 0 {
				t.Fatalf("%s: expected all executed > 0, got %+v", name, allRep)
			}
		}
	})
}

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

func TestJITPeriodicStrByteIEEE754EdgesAndAlgGating(t *testing.T) {
	assertFracFallback := func(t *testing.T, name, src string, allowLaterExec bool) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			puc := runPUCLua(t, src)
			interp, _ := runStrPCallCaseWithAlg(t, src, false, 0)
			allOut, allRep := runStrPCallCaseWithAlg(t, src, true, ir.AlgDefault|ir.AlgTrace)
			offOut, offRep := runStrPCallCaseWithAlg(t, src, true, ir.AlgTrace)
			dryOut, dryRep := runStrPCallCaseWithAlg(t, src, true, ir.AlgDefault|ir.AlgDryRun|ir.AlgTrace)
			if interp != puc || allOut != puc || offOut != puc || dryOut != puc {
				t.Fatalf("parity mismatch on %s:\n  puc   =%q\n  interp=%q\n  all   =%q\n  off   =%q\n  dry   =%q",
					name, puc, interp, allOut, offOut, dryOut)
			}
			if allRep.R4.Emitted == 0 || allRep.R4.Fallbacks == 0 || (!allowLaterExec && allRep.R4.Executed != 0) {
				t.Fatalf("%s: unexpected R4 telemetry for fractional acc (allowLaterExec=%v): %+v", name, allowLaterExec, allRep.R4)
			}
			if offRep.R4.Emitted != 0 || offRep.R4.Executed != 0 || offRep.R1.Emitted != 0 || offRep.R1.Executed != 0 {
				t.Fatalf("%s: expected off emitted/executed == 0, got R1=%+v R4=%+v", name, offRep.R1, offRep.R4)
			}
			if dryRep.R4.Emitted != 0 || dryRep.R4.Executed != 0 || dryRep.R1.Emitted != 0 || dryRep.R1.Executed != 0 {
				t.Fatalf("%s: expected dry emitted/executed == 0, got R1=%+v R4=%+v", name, dryRep.R1, dryRep.R4)
			}
		})
	}

	assertFracFallback(t, "decimal_branch", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=0.01
for i=1,1200 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return s > 125400.01 and 1 or 0`, false)

	assertFracFallback(t, "frac_1200_0.01", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=0.01
for i=1,1200 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return string.format("%.17g", s)`, false)

	assertFracFallback(t, "byte_sub_16", `
local t="abcdefghijklmnop"
local byte,sub=string.byte,string.sub
local s=0.01
for i=1,1200 do
  local k=(i-1)%16+1
  s=s+byte(sub(t,k,k))
end
return string.format("%.17g", s)`, false)

	assertFracFallback(t, "byte_sub_32", `
local t="abcdefghijklmnopabcdefghijklmnop"
local byte,sub=string.byte,string.sub
local s=0.01
for i=1,1200 do
  local k=(i-1)%32+1
  s=s+byte(sub(t,k,k))
end
return string.format("%.17g", s)`, false)

	assertFracFallback(t, "frac_10000_0.001", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=0.001
for i=1,10000 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return string.format("%.17g", s)`, false)

	assertFracFallback(t, "frac_10000_0x1.1p-34", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=0x1.1p-34
for i=1,10000 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return string.format("%.17g:%d", s, s == 1045000 and 1 or 0)`, true)

	assertFracFallback(t, "frac_10000_1e-9", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=1e-9
for i=1,10000 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return string.format("%.17g", s)`, false)

	assertFracFallback(t, "frac_1600_1.23", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=1.23
for i=1,1600 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return string.format("%.17g", s)`, false)

	assertStrPCallAllModesParity(t, "exact_float_periodic_fast_path_and_gating", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=0.0
for i=1,70003 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return string.format("%.17g", s)`, true)

	assertStrPCallAllModesParity(t, "fused_byte_sub_exact_fast_path_and_gating", `
local t="abcdefghijklmnop"
local byte,sub=string.byte,string.sub
local s=0.0
for i=1,70003 do
  local k=(i-1)%16+1
  s=s+byte(sub(t,k,k))
end
return string.format("%.17g", s)`, true)

	assertStrPCallAllModesParity(t, "negzero_nan_inf_exact_int_cross_chunk_tail", `
local t="abcdefghijklmnop"
local byte=string.byte
local function run(init, n)
  local s = init
  for i=1,n do
    local k=(i-1)%16+1
    s=s+byte(t,k)
  end
  return s
end
local nz = run(-0.0, 20000)
local nn = run(0/0, 20000)
local pi = run(math.huge, 20000)
local ni = run(-math.huge, 20000)
local ex = run(0.0, 70003)
local exNeg = run(-1000.0, 70003)
local near = run(9007199254740990.0, 4099)
local sgn = (1/nz < 0) and "-" or "+"
return string.format("%s%g:%s:%s:%s:%.17g:%.17g:%.17g", sgn, nz, tostring(nn ~= nn), tostring(pi), tostring(ni), ex, exNeg, near)`, false)

	assertStrPCallAllModesParity(t, "int_periodic_cross_chunk_gating", `
local t="abcdefghijklmnop"
local byte=string.byte
local s=0
for i=1,70005 do
  local k=(i-1)%16+1
  s=s+byte(t,k)
end
return s`, false)

	assertStrPCallAllModesParity(t, "zero_body_and_periodic_arr_gating", `
local s = 0
for i=1,100000 do end
local a = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0}
local sf = 0.0
for i=1,65536 do
  sf = sf + a[((i - 1) & 7) + 1]
end
return string.format("%d:%.17g", s, sf)`, false)
}

func TestJITPCallPureLeafGeneralized(t *testing.T) {
	assertStrPCallAllModesParity(t, "empty_local_c1_c2", `
local pcall = pcall
local function f() end
local oks = 0
for i = 1, 20000 do
  pcall(f)
  if pcall(f) then oks = oks + 1 end
end
return oks`, false)

	assertStrPCallAllModesParity(t, "empty_global_and_upval", `
local function empty() end
local function run(n)
  local oks = 0
  for i = 1, n do
    pcall(empty)
    if pcall(empty) then oks = oks + 1 end
  end
  return oks
end
local r1 = run(10000)
local saved = pcall
pcall = function(fn) return false end
local r2 = run(200)
pcall = saved
return r1 .. ":" .. r2`, false)

	assertStrPCallAllModesParity(t, "zero_to_three_args_and_extra", `
local function f0() return 7 end
local function f1(a) return a + 3 end
local function f2(a, b) return a * 2 + b end
local function f3(a, b, c) return a + b * 3 - c end
local s = 0
for i = 1, 8000 do
  local o0, v0 = pcall(f0)
  local o1, v1 = pcall(f1, i)
  local o2, v2 = pcall(f2, i, i % 5)
  local o3, v3 = pcall(f3, i, i % 7, i % 3)
  local oe, ve = pcall(f1, i, "ignored")
  if o0 and o1 and o2 and o3 and oe then
    s = s + v0 + v1 + v2 + v3 + ve
  end
end
return s`, false)

	assertStrPCallAllModesParity(t, "bad_arg_c2_c3_and_replaced_callee", `
local function f(x) return x + 1 end
local function run(fn, n, badAt)
  local s, bad2, bad3 = 0, 0, 0
  for i = 1, n do
    local arg = (i == badAt) and "nope" or i
    if not pcall(fn, arg) then bad2 = bad2 + 1 end
    local ok, v = pcall(fn, arg)
    if ok then s = s + v else bad3 = bad3 + 1 end
  end
  return s .. ":" .. bad2 .. ":" .. bad3
end
local r1 = run(f, 5000, 2500)
local r2 = run(function(x) return x * 2 end, 2000, 1000)
return r1 .. "|" .. r2`, false)
}

func TestJITNativePCallErrorFastPathParity(t *testing.T) {
	assertStrPCallAllModesParity(t, "pcall_error_c1_c2_c3_all_types", `
local pcall, error = pcall, error
local tbl = {}
local a, b, c, d, e, f, g, h, k, l
local n1, n2, n3, n4, n5, n6, n7, n8, n9 = 0,0,0,0,0,0,0,0,0
local o1, o2, ok2 = 0, 0, false
for i = 1, 5000 do
  pcall(error, "x")
  pcall(error)
  ok2 = pcall(error, "y")
  if not ok2 then o1 = o1 + 1 end
  ok2 = pcall(error, nil)
  if not ok2 then o2 = o2 + 1 end
  a, b = pcall(error)
  c, d = pcall(error, nil)
  e, f = pcall(error, 42)
  g, h = pcall(error, false)
  k, l = pcall(error, tbl)
  local m1, m2 = pcall(error, "msg")
  local z1, z2 = pcall(error, "")
  if a == false and b == "<no error object>" then n1 = n1 + 1 end
  if c == false and d == "<no error object>" then n2 = n2 + 1 end
  if e == false and f == 42 then n3 = n3 + 1 end
  if g == false and h == false then n4 = n4 + 1 end
  if k == false and l == tbl then n5 = n5 + 1 end
  if m1 == false and type(m2) == "string" and m2:sub(-3) == "msg" then n6 = n6 + 1 end
  if z1 == false and type(z2) == "string" then n7 = n7 + 1 end
  local okIn, vIn = pcall(function() pcall(error, "inner") return 9 end)
  if okIn and vIn == 9 then n8 = n8 + 1 end
  local s303 = string.rep("a", 303)
  if i % 100 == 0 then
    local lo, lv = pcall(error, s303)
    if lo == false and lv == s303 then n9 = n9 + 1 end
  end
end
return string.format("%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d", o1, o2, n1, n2, n3, n4, n5, n6, n7, n8, n9)`, false)

	assertStrPCallAllModesParity(t, "pcall_error_replaced", `
local function run(p, e, n)
  local fails = 0
  local last = ""
  for i = 1, n do
    p(e, "boom")
    local ok, msg = p(e, nil)
    if not ok then fails = fails + 1; last = tostring(msg) end
  end
  return fails .. ":" .. last
end
local r1 = run(pcall, error, 1000)
local r2 = run(pcall, function(x) return "noterr:" .. tostring(x) end, 100)
local r3 = run(function(fn, x) return false, "custom:" .. tostring(x) end, error, 100)
return r1 .. "|" .. r2 .. "|" .. r3`, false)
}

func TestJITLeafCallGeneralized(t *testing.T) {
	assertStrPCallAllModesParity(t, "empty_local_and_upval_c1", `
local function empty() end
local function run(fn, n)
  for _ = 1, n do fn() end
  for _ = 1, n do empty() end
  return n
end
return run(empty, 20000) .. ":" .. run(function() end, 5000)`, false)

	assertStrPCallAllModesParity(t, "pure_leaf_0_to_3_args_c1_c2_extra", `
local function f0() return 11 end
local function f1(a) return a + 2 end
local function f2(a, b) return a * 3 + b end
local function f3(a, b, c) return a + b - c end
local function run(n)
  local s = 0
  for i = 1, n do
    f0()
    f1(i)
    f2(i, 5)
    f3(i, 7, 3)
    s = s + f0() + f1(i, "extra") + f2(i, i % 5, "extra") + f3(i, i % 7, i % 3)
  end
  return s
end
return run(10000)`, false)

	assertStrPCallAllModesParity(t, "upval_callee_and_discarded_error_deopt", `
local function f(x) return x + 1 end
local function run(n, badAt)
  local s, errs = 0, 0
  for i = 1, n do
    local ok = pcall(function()
      local arg = (i == badAt) and "bad" or i
      f(arg)
    end)
    if ok then s = s + 1 else errs = errs + 1 end
  end
  return s .. ":" .. errs
end
local r1 = run(2000, 1500)
local saved = f
f = function(x) return x * 10 end
local r2 = saved(3)
return r1 .. ":" .. r2`, false)

	assertStrPCallAllModesParity(t, "upval_leaf_hot_loop_replaced", `
local f = function(a, b) return a + b * 2 end
local function run(n)
  local s = 0
  for i = 1, n do
    s = s + f(i, i % 4)
  end
  return s
end
local r1 = run(10000)
f = function(a, b) return a - b end
local r2 = run(500)
return r1 .. ":" .. r2`, false)
}
