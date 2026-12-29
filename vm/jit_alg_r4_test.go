//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITAlgR4ParseFlags(t *testing.T) {
	if f := ir.ParseAlgFlags("r4", false); f != ir.AlgEnabled|ir.AlgR4FloatExact {
		t.Fatalf("ParseAlgFlags(r4) = %v, want AlgEnabled|AlgR4FloatExact", f)
	}
	if f := ir.ParseAlgFlags("floatred", false); f != ir.AlgEnabled|ir.AlgR4FloatExact {
		t.Fatalf("ParseAlgFlags(floatred) = %v, want AlgEnabled|AlgR4FloatExact", f)
	}
	if f := ir.ParseAlgFlags("r4,dry", false); f != ir.AlgEnabled|ir.AlgR4FloatExact|ir.AlgDryRun {
		t.Fatalf("ParseAlgFlags(r4,dry) = %v", f)
	}
	if f := ir.ParseAlgFlags("r4,trace", false); f != ir.AlgEnabled|ir.AlgR4FloatExact|ir.AlgTrace {
		t.Fatalf("ParseAlgFlags(r4,trace) = %v", f)
	}
	if f := ir.ParseAlgFlags("off", false); f != 0 {
		t.Fatalf("ParseAlgFlags(off) = %v, want 0", f)
	}
	if f := ir.ParseAlgFlags("default", false); f&ir.AlgR4FloatExact == 0 {
		t.Fatalf("ParseAlgFlags(default) missing AlgR4FloatExact: %v", f)
	}
	if f := ir.ParseAlgFlags("dry", false); f&ir.AlgR4FloatExact == 0 || f&ir.AlgDryRun == 0 {
		t.Fatalf("ParseAlgFlags(dry) should enable default rules including R4: %v", f)
	}
}

func TestJITAlgR4ParityAndTelemetry(t *testing.T) {
	cases := []struct {
		name         string
		src          string
		wantExec     bool
		wantFallback bool
		wantNoEmit   bool
		wantRejOp    bool
	}{
		{"pure_add_inv_exact_and_boundaries", `
local function f(n, init, step)
  local s = 0.0
  local x = 0.5
  if init == 1 then s = 1.5 end
  if step == 1 then x = -0.25 end
  for i = 1, n do s = s + x end
  return s
end
return f(0,1,0)..","..f(1,1,0)..","..f(3,1,0)..","..f(4,1,0)..","..f(4095,0,0)..","..f(4096,0,0)..","..f(4097,0,0)..","..f(10000,0,1)`, true, true, false, false},
		{"pure_add_inv_neg_step", `
local function f(n, init, step)
  local s = 0.0
  local x = 0.5
  if init == 1 then s = 2.0 end
  if step == 1 then x = -0.5 end
  for i = n, 1, -1 do s = s + x end
  return s
end
return f(10000, 0, 0)..","..f(65537, 1, 1)..","..f(3, 0, 0)`, true, true, false, false},
		{"pure_add_inv_exact_cancel_pos_zero", `
local function f(n, init, step)
  local s = 2.0
  local x = -0.5
  if init == 1 then s = -2.0 elseif init == 2 then s = 50.0 end
  if step == 1 then x = 0.5 end
  for i = 1, n do s = s + x end
  return tostring(s)..":"..tostring(1/s)
end
return f(4, 0, 0)..","..f(4, 1, 1)..","..f(100, 2, 0)`, true, false, false, false},
		{"pure_add_inv_signed_zero", `
local function f(n, sm, xm)
  local s = 0.0
  if sm == 1 then s = -0.0 end
  local x = 0.5
  if xm == 1 then x = -0.0 elseif xm == 2 then x = 0.0 end
  for i = 1, n do s = s + x end
  return tostring(s)..":"..tostring(1/s)
end
return f(5000, 1, 1)..","..f(5000, 1, 2)..","..f(5000, 1, 0)..","..f(5000, 0, 1)..","..f(5000, 0, 2)`, false, true, false, false},
		{"pure_add_inv_decimal_0_1_fallback", `
local function f(n, sm, xm)
  local s = 0.0
  if sm == 1 then s = 0.1 end
  local x = 0.1
  if xm == 1 then x = 0.5 end
  for i = 1, n do s = s + x end
  return string.format("%.17g", s)
end
return f(5000, 0, 0)..","..f(5000, 1, 1)..","..f(5000, 1, 0)`, false, true, false, false},
		{"pure_add_inv_nan_inf_fallback", `
local function fmt(v)
  if v ~= v then return "nan" end
  return tostring(v)
end
local function f(n, sm, xm)
  local s = 0.0
  if sm == 1 then s = 0/0 elseif sm == 2 then s = 1/0 elseif sm == 3 then s = -1/0 end
  local x = 0.5
  if xm == 1 then x = 0/0 elseif xm == 2 then x = 1/0 elseif xm == 3 then x = -1/0 end
  for i = 1, n do s = s + x end
  return fmt(s)
end
return f(5000, 1, 0)..","..f(5000, 0, 1)..","..f(5000, 2, 0)..","..f(5000, 3, 0)..","..f(5000, 0, 2)..","..f(5000, 0, 3)..","..f(5000, 2, 3)`, false, true, false, false},
		{"pure_add_idx_exact_and_neg_step", `
local function fa(n)
  local s = 0.0
  for i = 1, n do s = s + (i + 2) end
  return s
end
local function fb(n)
  local s = 0.0
  for i = n, 1, -1 do s = s + (i - 3) end
  return s
end
return fa(0)..","..fa(3)..","..fa(4)..","..fa(4096)..","..fa(4097)..","..fa(10000)..","..fb(10000)`, true, true, false, false},
		{"pure_add_idx_signed_zero_nan_inf", `
local function fmt(v)
  if v ~= v then return "nan" end
  return tostring(v)
end
local function f(n, sm)
  local s = 0.0
  if sm == 1 then s = -0.0 elseif sm == 2 then s = 0/0 elseif sm == 3 then s = 1/0 elseif sm == 4 then s = -1/0 end
  for i = 1, n do s = s + (i + 0) end
  return fmt(s)..":"..fmt(1/s)
end
return f(0, 1)..","..f(5000, 1)..","..f(5000, 2)..","..f(5000, 3)..","..f(5000, 4)`, false, true, false, false},
		{"slot_add_inv_exact_and_alias", `
local function upd(o, n, x)
  for i = 1, n do o.x = o.x + x end
  return o.x
end
local function ali(o, p, n, x)
  for i = 1, n do p.x = o.x + x end
  return o.x
end
local a = {x = 1.5}
local b = {x = 1.5}
return upd(a, 10000, 0.5)..","..ali(b, b, 10000, 0.5)`, true, false, false, false},
		{"slot_add_inv_non_alias_fallback", `
local function ali(o, p, n, x)
  for i = 1, n do p.x = o.x + x end
  return p.x
end
local a = {x = 1.5}
local b = {x = 2.5}
return ali(a, b, 5000, 0.5)..","..ali(a, b, 5000, 0.5)`, false, true, false, false},
		{"slot_add_inv_field_decimal_fallback", `
local function upd(o, n, x)
  for i = 1, n do o.x = o.x + x end
  return string.format("%.17g", o.x)
end
local a = {x = 0.0}
local b = {x = 0.1}
return upd(a, 5000, 0.1)..","..upd(b, 5000, 0.5)`, false, true, false, false},
		{"slot_add_inv_signed_zero_nan_inf", `
local function fmt(v)
  if v ~= v then return "nan" end
  return tostring(v)
end
local function upd(o, n, x)
  for i = 1, n do o.x = o.x + x end
  return fmt(o.x)..":"..fmt(1/o.x)
end
local a = {x = -0.0}
local b = {x = -0.0}
local c = {x = -0.0}
local d = {x = 0/0}
local e = {x = 1/0}
return upd(a, 5000, -0.0)..","..upd(b, 5000, 0.0)..","..upd(c, 5000, 0.5)..","..upd(d, 5000, 0.5)..","..upd(e, 5000, -0.5)`, false, true, false, false},
		{"slot_add_inv_metatable_fallback", `
local mt = {__newindex = function(t, k, v) rawset(t, k, v) end}
local function upd(o, n, x)
  for i = 1, n do o.x = o.x + x end
  return o.x
end
local a = setmetatable({x = 1.5}, mt)
return upd(a, 5000, 0.5)..","..upd(a, 5000, 0.5)`, false, true, false, false},
		{"write_live_rejected", `
local function f1(o, n)
  local s = 0.0
  for i = 1, n do
    o.x = o.x + 0.5
    s = s + o.x
  end
  return s
end
local function f2(o, log, n)
  for i = 1, n do
    o.x = o.x + 0.5
    log[i] = o.x
  end
  return log[n]
end
local o1 = {x = 0.0}
local o2 = {x = 0.0}
local log = {}
return f1(o1, 5000)..","..f2(o2, log, 5000)`, false, false, true, true},
		{"multi_slot_write_rejected", `
local function f(o, n)
  for i = 1, n do
    o.x = o.x + 0.5
    o.y = o.y + 0.5
  end
  return o.x + o.y
end
local o = {x = 0.0, y = 0.0}
return f(o, 5000)..","..f(o, 5000)`, false, false, true, true},
		{"pure_add_inv_large_exponent_gap_fallback", `
local function f(n, sm, xm)
  local s = 0.0
  if sm == 1 then s = 2^52 elseif sm == 2 then s = 2^-500 end
  local x = 0.5
  if xm == 1 then x = 2^-500 end
  for i = 1, n do s = s + x end
  return string.format("%.17g", s)
end
return f(5000, 1, 0)..","..f(5000, 2, 1)..","..f(5000, 0, 1)`, false, true, false, false},
		{"hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local s = 0.0
for i = 1, 2000 do s = s + 0.5 end
debug.sethook()
return s..":"..(hits > 0 and "ok" or "miss")`, false, false, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			noAlg, repOff := runWithAlgFlags(t, tc.src, true, 0)
			on, rep := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR4FloatExact|ir.AlgTrace)
			puc := runPUCLua(t, tc.src)
			if off != on || noAlg != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc  =%q\n  off  =%q\n  noAlg=%q\n  on   =%q", tc.name, puc, off, noAlg, on)
			}
			if repOff.R4.Emitted != 0 || repOff.R4.Executed != 0 {
				t.Fatalf("expected R4 disabled under flags=0, got %+v", repOff.R4)
			}
			if tc.wantExec && (rep.R4.Executed == 0 || rep.R4.CodeBytes == 0 || rep.R4.Emitted == 0) {
				t.Fatalf("expected R4 Emitted/CodeBytes/Executed > 0 for %s, got %+v", tc.name, rep.R4)
			}
			if tc.wantFallback && rep.R4.Fallbacks == 0 {
				t.Fatalf("expected R4.Fallbacks > 0 for %s, got %+v", tc.name, rep.R4)
			}
			if tc.wantNoEmit && rep.R4.Emitted != 0 {
				t.Fatalf("expected R4.Emitted == 0 for %s, got %+v", tc.name, rep.R4)
			}
			if tc.wantRejOp && rep.R4.Rejected[ir.AlgRejectSideEffectOrOp] == 0 {
				t.Fatalf("expected R4 Rejected[SideEffectOrOp] > 0 for %s, got %+v", tc.name, rep.R4)
			}
		})
	}
}

func TestJITAlgR4DryRunAndIsolation(t *testing.T) {
	src := `
local function f(n)
  local s = 0.0
  for i = 1, n do s = s + 0.5 end
  return s
end
return f(10000)`
	puc := runPUCLua(t, src)
	dryOut, dryRep := runWithAlgFlags(t, src, true, ir.AlgEnabled|ir.AlgR4FloatExact|ir.AlgDryRun)
	if dryOut != puc {
		t.Fatalf("dry run parity mismatch: got %q, want %q", dryOut, puc)
	}
	if dryRep.R4.Identified == 0 || dryRep.R4.Emitted != 0 || dryRep.R4.Rejected[ir.AlgRejectDryRun] == 0 {
		t.Fatalf("unexpected dry run R4 stats: %+v", dryRep.R4)
	}

	r1Out, r1Rep := runWithAlgFlags(t, src, true, ir.AlgEnabled|ir.AlgR1ArithRed|ir.AlgTrace)
	if r1Out != puc {
		t.Fatalf("r1-only parity mismatch: got %q, want %q", r1Out, puc)
	}
	if r1Rep.R4.Identified != 0 || r1Rep.R4.Emitted != 0 || r1Rep.R4.Executed != 0 {
		t.Fatalf("expected R4 completely silent when only R1 enabled, got %+v", r1Rep.R4)
	}
}
