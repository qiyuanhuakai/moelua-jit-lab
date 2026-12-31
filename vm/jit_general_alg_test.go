//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"bytes"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
	"github.com/yuchanns/moelua/vm"
)

func runWithAlgMode(t *testing.T, name, src, alg string) (string, ir.AlgReport) {
	t.Helper()
	p, err := compiler.Compile("="+name, src)
	if err != nil {
		t.Fatalf("%s compile: %v", name, err)
	}
	s := vm.NewTestState()
	defer s.Close()
	s.SetJITEnabled(true)
	s.SetJITAlgFlags(ir.ParseAlgFlags(alg, false))
	var out bytes.Buffer
	s.SetOutput(&out)
	s.SetErrOutput(&out)
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("%s load: %v", name, err)
	}
	res, err := s.Call(vm.ClosureValue(cl))
	if err != nil {
		t.Fatalf("%s call (%s): %v", name, alg, err)
	}
	for i, v := range res {
		if i > 0 {
			out.WriteByte('\t')
		}
		out.WriteString(s.FormatValue(v))
	}
	return strings.TrimSpace(out.String()), s.JITAlgReport()
}

func verifyAlgModesAndPUC(t *testing.T, name, src string, expectR1Exec, expectR4Exec, expectR4Fallback bool) {
	t.Helper()
	gotAll, repAll := runWithAlgMode(t, name, src, "all,trace")
	gotOff, repOff := runWithAlgMode(t, name, src, "off,trace")
	gotDry, repDry := runWithAlgMode(t, name, src, "dry,trace")
	gotInterp, err := runLuaProgram(t, src, false)
	if err != nil {
		t.Fatalf("%s interp: %v", name, err)
	}
	gotInterp = strings.TrimSpace(gotInterp)
	if gotAll != gotInterp || gotOff != gotInterp || gotDry != gotInterp {
		t.Fatalf("%s mode mismatch:\n  interp=%q\n  all   =%q\n  off   =%q\n  dry   =%q", name, gotInterp, gotAll, gotOff, gotDry)
	}
	if repOff.R1.Executed != 0 || repOff.R4.Executed != 0 {
		t.Fatalf("%s off executed alg fast path: R1=%+v R4=%+v", name, repOff.R1, repOff.R4)
	}
	if repDry.R1.Executed != 0 || repDry.R4.Executed != 0 {
		t.Fatalf("%s dry executed alg fast path: R1=%+v R4=%+v", name, repDry.R1, repDry.R4)
	}
	if expectR1Exec && repAll.R1.Executed == 0 {
		t.Fatalf("%s expected R1.Executed > 0, got %+v", name, repAll.R1)
	}
	if expectR4Exec && repAll.R4.Executed == 0 {
		t.Fatalf("%s expected R4.Executed > 0, got %+v", name, repAll.R4)
	}
	if expectR4Fallback && repAll.R4.Fallbacks == 0 {
		t.Fatalf("%s expected R4.Fallbacks > 0, got %+v", name, repAll.R4)
	}
	if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
		wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+src+"\nend)())").CombinedOutput()
		if err != nil {
			t.Fatalf("%s lua55 failed: %v\n%s", name, err, string(wantOut))
		}
		if gotAll != strings.TrimSpace(string(wantOut)) {
			t.Fatalf("%s PUC mismatch:\n  got:  %q\n  want: %q", name, gotAll, strings.TrimSpace(string(wantOut)))
		}
	}
}

func TestJITTrack3PredModGeneralParityAndGating(t *testing.T) {
	cases := []struct {
		name      string
		src       string
		r1Exec    bool
		r4Exec    bool
		r4Fallbk  bool
	}{
		{
			name: "int_mod7_mod3_mod10_pos_neg_step",
			src: `
local function f(lo, hi, step, d)
  local s = 0
  if step == 1 then
    for i = lo, hi, 1 do
      if i % 7 == 3 then s = s + d end
    end
  else
    for i = lo, hi, -1 do
      if i % 3 == 2 then s = s + d end
    end
  end
  return s
end
local function g(n)
  local s = 0
  for i = -n, n do
    if (i + 2) % 10 == 0 then s = s + 5 end
  end
  return s
end
return string.format("%d,%d,%d,%d,%d", f(1, 20000, 1, 3), f(-5000, 5000, 1, -2), f(20000, 1, -1, 4), f(50, -20000, -1, 7), g(10000))`,
			r1Exec: true,
		},
		{
			name: "float_mod7_exact_and_neg_step",
			src: `
local function f(lo, hi, step)
  local s = 0.0
  local x = 0.5
  if step == 1 then
    for i = lo, hi, 1 do
      if i % 7 == 4 then s = s + x end
    end
  else
    for i = lo, hi, -1 do
      if i % 3 == 1 then s = s + x end
    end
  end
  return s
end
return string.format("%.17g,%.17g,%.17g", f(1, 20000, 1), f(-10000, 10000, 1), f(15000, -100, -1))`,
			r4Exec: true,
		},
		{
			name: "float_mod5_decimal_fallback",
			src: `
local function f(n)
  local s = 0.0
  local x = 0.1
  for i = 1, n do
    if i % 5 == 2 then s = s + x end
  end
  return s
end
return string.format("%.17g", f(20000))`,
			r4Fallbk: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			verifyAlgModesAndPUC(t, tc.name, tc.src, tc.r1Exec, tc.r4Exec, tc.r4Fallbk)
		})
	}
}

func TestJITTrack3TableRotKParityAndGating(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		r4Exec   bool
	}{
		{
			name: "rot3_exact_and_all_tails",
			src: `
local function rot3(n, x0, x1, x2)
  local a, b, c = {x = x0}, {x = x1}, {x = x2}
  local s = 0.0
  for _ = 1, n do
    s = s + a.x
    a, b, c = b, c, a
  end
  return string.format("%.17g,%.17g,%.17g,%.17g", s, a.x, b.x, c.x)
end
local out = {}
for _, n in ipairs({0, 1, 2, 3, 4, 5, 6, 7, 10000, 10001, 10002}) do
  out[#out + 1] = rot3(n, 0.5, 0.25, 0.75)
end
return table.concat(out, "|")`,
			r4Exec: true,
		},
		{
			name: "rot4_exact_and_all_tails",
			src: `
local function rot4(n, x0, x1, x2, x3)
  local a, b, c, d = {x = x0}, {x = x1}, {x = x2}, {x = x3}
  local s = 0.0
  for _ = 1, n do
    s = s + a.x
    a, b, c, d = b, c, d, a
  end
  return string.format("%.17g,%.17g,%.17g,%.17g,%.17g", s, a.x, b.x, c.x, d.x)
end
local out = {}
for _, n in ipairs({0, 1, 2, 3, 4, 5, 6, 7, 8, 10000, 10001, 10002, 10003}) do
  out[#out + 1] = rot4(n, 0.5, 1.0, 0.25, 0.75)
end
return table.concat(out, "|")`,
			r4Exec: true,
		},
		{
			name: "rot3_rot4_special_floats_and_decimal",
			src: `
local function fmt(v)
  if v ~= v then return "nan" end
  if v == 0.0 and 1.0 / v < 0 then return "-0" end
  return string.format("%.17g", v)
end
local function rot3(n, x0, x1, x2, s0)
  local a, b, c = {x = x0}, {x = x1}, {x = x2}
  local s = s0
  for _ = 1, n do
    s = s + a.x
    a, b, c = b, c, a
  end
  return fmt(s) .. "," .. fmt(a.x)
end
local function rot4(n, x0, x1, x2, x3)
  local a, b, c, d = {x = x0}, {x = x1}, {x = x2}, {x = x3}
  local s = 0.0
  for _ = 1, n do
    s = s + a.x
    a, b, c, d = b, c, d, a
  end
  return fmt(s) .. "," .. fmt(a.x)
end
return rot3(100, 0.1, 0.2, 0.3, 0.0) .. "|" ..
       rot3(10, -0.0, -0.0, -0.0, -0.0) .. "|" ..
       rot3(10, 1.0, math.huge, 2.0, 0.0) .. "|" ..
       rot3(10, 1.0, 0.0 / 0.0, 2.0, 0.0) .. "|" ..
       rot4(101, 0.1, 0.2, 0.3, 0.4)`,
			r4Exec: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			verifyAlgModesAndPUC(t, tc.name, tc.src, false, tc.r4Exec, false)
		})
	}
}
