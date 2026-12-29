//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITAlgR5ParityAndTelemetry(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		wantExec bool
		wantNoEm bool
	}{
		{"dense_int_basic_and_nonzero_init", `
local function sumrep(a, m, n)
  local s = 17
  for i = 1, m do
    for j = 1, n do
      s = s + a[j]
    end
  end
  return s
end
local a = {}
for j = 1, 100 do a[j] = j * 3 - 50 end
return sumrep(a, 1, 100)..","..sumrep(a, 10, 100)..","..sumrep(a, 5000, 100)`, true, false},
		{"dense_int_tail_sizes", `
local function sumrep(a, m, n)
  local s = 7
  for i = 1, m do
    for j = 1, n do
      s = s + a[j]
    end
  end
  return s
end
local function mk(n)
  local t = {}
  for i = 1, n do t[i] = i end
  return t
end
return sumrep(mk(1), 5000, 1)..","..sumrep(mk(2), 5000, 2)..","..sumrep(mk(3), 5000, 3)..","..sumrep(mk(4), 5000, 4)..","..sumrep(mk(5), 5000, 5)..","..sumrep(mk(7), 5000, 7)..","..sumrep(mk(63), 5000, 63)`, true, false},
		{"zero_outer_pass_never_accesses_array", `
local function sumrep(a, m, n)
  local s = 42
  for i = 1, m do
    for j = 1, n do
      s = s + a[j]
    end
  end
  return s
end
local bad = setmetatable({}, {__index = function() error("must not access") end})
local empty = {}
local ok = {}
for j = 1, 100 do ok[j] = j end
return sumrep(nil, 0, 10)..","..sumrep(empty, 0, 10)..","..sumrep(bad, 0, 10)..","..sumrep(ok, 5000, 100)`, true, false},
		{"zero_inner_pass", `
local function sumrep(a, m, lo, hi)
  local s = 99
  for i = 1, m do
    for j = lo, hi do
      s = s + a[j]
    end
  end
  return s
end
local bad = setmetatable({}, {__index = function() error("must not access") end})
local ok = {}
for j = 1, 100 do ok[j] = j * 10 end
return sumrep(ok, 5000, 5, 2)..","..sumrep(ok, 5000, 1, 0)..","..sumrep(bad, 0, 1, 3)..","..sumrep(ok, 5000, 1, 100)`, true, false},
		{"scale_const_dyn_neg", `
local function fconst(a, m, n)
  local s = 11
  for i = 1, m do
    for j = 1, n do s = s + 3 * a[j] end
  end
  return s
end
local function fsub(a, m, n)
  local s = 11
  for i = 1, m do
    for j = 1, n do s = s - a[j] end
  end
  return s
end
local function fdyn(a, m, n, k)
  local s = 5
  for i = 1, m do
    for j = 1, n do s = s + k * a[j] end
  end
  return s
end
local a = {}
for j = 1, 100 do a[j] = (j % 7) - 3 end
return fconst(a, 5000, 100)..","..fsub(a, 5000, 100)..","..fdyn(a, 5000, 100, -4)..","..fdyn(a, 5000, 100, 0)`, true, false},
		{"wraparound_64bit", `
local function sumrep(a, m, n)
  local s = 9223372036854775800
  for i = 1, m do
    for j = 1, n do s = s + a[j] end
  end
  return s
end
local a = {}
for j = 1, 10 do a[j] = j end
a[1] = math.maxinteger
a[2] = math.mininteger
a[3] = 12345678901234567
a[4] = -987654321098765
a[5] = 42
return sumrep(a, 10000, 10)..","..sumrep(a, 70000, 10)`, true, false},
		{"poll_boundaries", `
local function sumrep(a, m, n)
  local s = 3
  for i = 1, m do
    for j = 1, n do s = s + a[j] end
  end
  return s
end
local a = {}
for j = 1, 10 do a[j] = j * 2 end
return sumrep(a, 65535, 10)..","..sumrep(a, 65536, 10)..","..sumrep(a, 65537, 10)..","..sumrep(a, 140000, 10)`, true, false},
		{"holes_nil_float_mixed_metatable_weak", `
local function sumrep(a, m, n)
  local s = 0
  for i = 1, m do
    for j = 1, n do s = s + a[j] end
  end
  return s
end
local hole = {1, 2, 3, 4}
hole[3] = nil
setmetatable(hole, {__index = function() return 10 end})
local flt = {1.5, 2.5, 3.0, 4.0}
local mix = {1, 2.5, 3, 4}
local wk = setmetatable({1, 2, 3, 4}, {__mode = "v"})
return sumrep(hole, 50, 4)..","..sumrep(flt, 50, 4)..","..sumrep(mix, 50, 4)..","..sumrep(wk, 50, 4)`, false, false},
		{"alias_write_rejected", `
local function f(a, b, m, n)
  local s = 0
  for i = 1, m do
    for j = 1, n do
      b[j] = b[j] + 1
      s = s + a[j]
    end
  end
  return s
end
local a = {1, 2, 3, 4, 5}
return f(a, a, 20, 5)`, false, true},
		{"hook_mutation_safe", `
local a = {1, 2, 3, 4, 5}
local hits = 0
debug.sethook(function()
  hits = hits + 1
  if hits == 2 then a[3] = 100 end
end, "", 50)
local s = 0
for i = 1, 200 do
  for j = 1, 5 do s = s + a[j] end
end
debug.sethook()
return s..":"..(hits > 0 and "ok" or "miss")`, false, false},
		{"random_sizes_and_values", `
local function sumrep(a, m, n)
  local s = 12345
  for i = 1, m do
    for j = 1, n do s = s + a[j] end
  end
  return s
end
local seed = 987654321
local function rnd()
  seed = (seed * 6364136223846793005 + 1442695040888963407)
  return seed
end
local out = {}
for k = 1, 10 do
  local n = (rnd() & 127) + 1
  local m = (rnd() & 63) + 200
  local t = {}
  for j = 1, n do t[j] = (rnd() >> 32) end
  out[k] = tostring(sumrep(t, m, n))
end
return table.concat(out, ",")`, true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			noAlg, repOff := runWithAlgFlags(t, tc.src, true, 0)
			on, rep := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR5ArrRed|ir.AlgTrace)
			puc := runPUCLua(t, tc.src)
			if off != on || noAlg != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc  =%q\n  off  =%q\n  noAlg=%q\n  on   =%q", tc.name, puc, off, noAlg, on)
			}
			if repOff.R5.Emitted != 0 || repOff.R5.Executed != 0 {
				t.Fatalf("expected R5 disabled under flags=0, got %+v", repOff.R5)
			}
			if tc.wantExec && (rep.R5.Executed == 0 || rep.R5.CodeBytes == 0 || rep.R5.Emitted == 0) {
				t.Fatalf("expected R5 Emitted/CodeBytes/Executed > 0 for %s, got %+v", tc.name, rep.R5)
			}
			if tc.wantNoEm && rep.R5.Emitted != 0 {
				t.Fatalf("expected R5.Emitted == 0 for %s, got %+v", tc.name, rep.R5)
			}
		})
	}
}

func TestJITAlgR5DryRunAndSpeedup(t *testing.T) {
	src := `
local function sumrep(a, m, n)
  local s = 17
  for i = 1, m do
    for j = 1, n do s = s + a[j] end
  end
  return s
end
local a = {}
for j = 1, 2000 do a[j] = j * 7 - 3 end
return sumrep(a, 5000, 2000)`
	puc := runPUCLua(t, src)
	dryOut, dryRep := runWithAlgFlags(t, src, true, ir.AlgEnabled|ir.AlgR5ArrRed|ir.AlgDryRun)
	if dryOut != puc {
		t.Fatalf("dry run mismatch: got %q, want %q", dryOut, puc)
	}
	if dryRep.R5.Identified == 0 || dryRep.R5.Emitted != 0 || dryRep.R5.Rejected[ir.AlgRejectDryRun] == 0 {
		t.Fatalf("unexpected dry-run R5 stats: %+v", dryRep.R5)
	}
	r1Out, r1Rep := runWithAlgFlags(t, src, true, ir.AlgEnabled|ir.AlgR1ArithRed|ir.AlgTrace)
	if r1Out != puc {
		t.Fatalf("r1-only mismatch: got %q, want %q", r1Out, puc)
	}
	if r1Rep.R5.Identified != 0 || r1Rep.R5.Emitted != 0 || r1Rep.R5.Executed != 0 {
		t.Fatalf("expected R5 silent under r1-only, got %+v", r1Rep.R5)
	}

	onOut, onRep := runWithAlgFlags(t, src, true, ir.AlgEnabled|ir.AlgR5ArrRed|ir.AlgTrace)
	if onOut != puc {
		t.Fatalf("r5 trace mismatch: got %q, want %q", onOut, puc)
	}
	t.Logf("R5 trace stats on 5000x2000: %+v", onRep.R5)
	if onRep.R5.Executed == 0 || onRep.R5.Emitted == 0 || onRep.R5.CodeBytes == 0 {
		t.Fatalf("expected R5 Executed/Emitted/CodeBytes > 0 on 5000x2000, got %+v", onRep.R5)
	}
}
