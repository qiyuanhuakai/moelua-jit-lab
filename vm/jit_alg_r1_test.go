//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
	"github.com/yuchanns/moelua/vm"
)

func runWithAlgFlags(t *testing.T, src string, jitOn bool, flags ir.AlgFlags) (string, ir.AlgReport) {
	t.Helper()
	s := vm.NewState()
	defer s.Close()
	if err := s.OpenLibs(vm.LibAll); err != nil {
		t.Fatalf("OpenLibs: %v", err)
	}
	s.SetJITEnabled(jitOn)
	if jitOn {
		s.SetJITAlgFlags(flags)
	}
	p, err := compiler.Compile("@alg_r1", src)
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
	var out string
	if len(res) > 0 {
		out = s.FormatValue(res[0])
	}
	return out, s.JITAlgReport()
}

func runPUCLua(t *testing.T, src string) string {
	t.Helper()
	cmd := exec.Command(`D:\moeluajitlab\work35\lua55.exe`, "-e", "print((function() "+src+" end)())")
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("lua55 failed: %v\n%s", err, string(b))
	}
	return strings.TrimSpace(string(b))
}

func TestJITAlgR1ParityAndTelemetry(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		wantExec bool
	}{
		{"empty_and_short", `
local function f(lo, hi, st) local s=7; for i=lo,hi,st do s=s+3*i+5 end; return s end
return f(1,0,1)..","..f(10,1,1)..","..f(1,10,-1)..","..f(1,1,1)..","..f(1,3,1)..","..f(1,4,1)`, true},
		{"poll_boundaries", `
local function f(n) local s=0; for i=1,n do s=s+7*i-3 end; return s end
return f(4095)..","..f(4096)..","..f(4097)..","..f(65535)..","..f(65536)..","..f(65537)..","..f(200000)`, true},
		{"wraparound_extremes", `
local function fmax(lo,hi,st,a,b) local s=9223372036854775807; for i=lo,hi,st do s=s+(a*i+b) end; return s end
local function fmin(lo,hi,st,a,b) local s=-9223372036854775808; for i=lo,hi,st do s=s+(a*i+b) end; return s end
local function fzero(lo,hi,st,a,b) local s=0; for i=lo,hi,st do s=s+(a*i+b) end; return s end
local mx, mn = math.maxinteger, math.mininteger
return fzero(mx-5000,mx,1,1,0)..","..fmax(mn,mn+5000,1,1,0)..","..fmax(1,10000,13,0x123456789ABCDEF,0x7FEDCBA98765432)..","..fmin(1,10001,1,1<<40,1<<30)`, true},
		{"equivalent_rewrites", `
local function f1(n) local s=0; for i=1,n do s=i+s end; return s end
local function f2(n,a,b) local s=0; for i=1,n do s=s-(a*i-b) end; return s end
local function f3(n,a,c) local s=0; for i=1,n do local t=(i+c)*a; s=s+t end; return s end
local function f4(n,b) local s=0; for i=1,n do s=s+(i<<2)+b end; return s end
local function f5(n,b) local s=11; for i=1,n do s=s+b end; return s end
return f1(5000)..","..f2(5000,9,-17)..","..f3(5000,-3,13)..","..f4(5000,29)..","..f5(50000,-7)`, true},
		{"neg_and_large_step", `
local function f(lo,hi,st,a,b) local s=123; for i=lo,hi,st do s=s+a*i+b end; return s end
return f(50000,1,-7,11,3)..","..f(0,1<<55,1<<45,3,5)`, true},
		{"type_drift_float", `
local function f(n,a) local s=0; for i=1,n do s=s+a*i end; return math.type(s)..":"..tostring(s) end
return f(100,1)..","..f(100,2)..","..f(100,0.5)`, true},
		{"hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local s = 0
for i = 1, 2000 do s = s + i end
debug.sethook()
return s..":"..(hits > 0 and "ok" or "miss")`, false},
		{"reject_counterexamples", `
local function nl(n) local s=0; for i=1,n do s=s+i*i end; return s end
local function dv(n) local s=0; for i=1,n do s=s+(i//2) end; return s end
local function lo(n) local s,t=0,0; for i=1,n do t=i; s=s+t end; return s+t end
return nl(500)..","..dv(500)..","..lo(500)`, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			noAlg, _ := runWithAlgFlags(t, tc.src, true, 0)
			on, rep := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR1ArithRed|ir.AlgTrace)
			puc := runPUCLua(t, tc.src)
			if off != on || noAlg != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc  =%q\n  off  =%q\n  noAlg=%q\n  on   =%q", tc.name, puc, off, noAlg, on)
			}
			if tc.wantExec && rep.R1.Executed == 0 {
				t.Fatalf("expected R1.Executed > 0 for %s, got %+v", tc.name, rep.R1)
			}
			if tc.name == "reject_counterexamples" && rep.R1.Emitted != 0 {
				t.Fatalf("expected R1.Emitted == 0 on counterexamples, got %+v", rep.R1)
			}
		})
	}
}
