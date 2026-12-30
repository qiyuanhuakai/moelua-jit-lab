//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITAlgR3ParityAndTelemetry(t *testing.T) {
	cases := []struct {
		name         string
		src          string
		wantExec     bool
		wantFallback bool
	}{
		{"fibonacci_and_steps", `
local function fib(n) local x,y=0,1; for i=1,n do x,y=y,x+y end; return x..":"..y end
return fib(0)..","..fib(1)..","..fib(7)..","..fib(8)..","..fib(10)..","..fib(92)..","..fib(93)..","..fib(1000)`, true, true},
		{"lucas_and_pell", `
local function lucas(n) local x,y=2,1; for i=1,n do x,y=y,x+y end; return x..":"..y end
local function pell(n) local x,y=0,1; for i=1,n do x,y=y,x+2*y end; return x..":"..y end
return lucas(0)..","..lucas(7)..","..lucas(10)..","..lucas(5000)..","..pell(0)..","..pell(7)..","..pell(10)..","..pell(5000)`, true, true},
		{"temp_local_and_commuted", `
local function f1(n) local x,y=0,1; for i=1,n do local t=x+y; x=y; y=t end; return x..":"..y end
local function f2(n) local x,y=3,5; for i=1,n do local t=y+x; x=y; y=t end; return x..":"..y end
return f1(1000)..","..f2(1000)`, true, false},
		{"sequential_inplace", `
local function f1(n) local x,y=1,1; for i=1,n do x=x+y; y=y+x end; return x..":"..y end
local function f2(n,a,b,c,d,e,f) local x,y=7,-11; for i=1,n do x=a*x+b*y+e; y=c*x+d*y+f end; return x..":"..y end
return f1(5000)..","..f2(5000,3,-5,7,11,13,-17)`, true, false},
		{"poll_boundaries", `
local function f(n) local x,y=2,3; for i=1,n do x,y=3*x+5*y+7,-2*x+11*y-13 end; return x..":"..y end
return f(4095)..","..f(4096)..","..f(4097)..","..f(65535)..","..f(65536)..","..f(65537)..","..f(200000)`, true, false},
		{"affine_runtime_and_zero_neg", `
local function f(n,a,b,c,d,e,f0) local x,y=5,9; for i=1,n do x,y=a*x+b*y+e,c*x+d*y+f0 end; return x..":"..y end
return f(1000,0,0,0,0,17,-23)..","..f(1000,1,0,0,1,0,0)..","..f(1000,2,0,0,-3,1,-1)..","..f(1000,-1,-2,-3,-4,5,-6)..","..f(1000,0,1,1,0,7,11)`, true, false},
		{"wraparound_extremes", `
local function f(n,a,b,c,d,e,f0)
  local x,y=9223372036854775807,(1<<63)
  for i=1,n do x,y=a*x+b*y+e,c*x+d*y+f0 end
  return x..":"..y
end
local mx, mn = math.maxinteger, math.mininteger
return f(10000,0x123456789ABCDEF,0x7FEDCBA98765432,0x333333333333333,-0x555555555555555,mx,mn)`, true, false},
		{"non_default_steps", `
local function f(lo,hi,st) local x,y=1,2; for i=lo,hi,st do x,y=2*x+y+1,x-3*y+2 end; return x..":"..y end
return f(50000,1,-5)..","..f(1,50000,3)..","..f(10,1,1)..","..f(1,10,-1)`, true, false},
		{"reject_third_liveout", `
local function f(n) local x,y,t=0,1,0; for i=1,n do t=x+y; x=y; y=t end; return x..":"..y..":"..t end
return f(500)`, false, false},
		{"reject_side_effect", `
local a = {}
local function f(n) local x,y=0,1; for i=1,n do a[i]=x; x,y=y,x+y end; return x..":"..y..":"..a[n] end
return f(200)`, false, false},
		{"hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local x, y = 0, 1
for i = 1, 2000 do x, y = y, x + y end
debug.sethook()
return x..":"..y..":"..(hits > 0 and "ok" or "miss")`, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			noAlg, _ := runWithAlgFlags(t, tc.src, true, 0)
			on, rep := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR3LinRec2|ir.AlgTrace)
			puc := runPUCLua(t, tc.src)
			if off != on || noAlg != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc  =%q\n  off  =%q\n  noAlg=%q\n  on   =%q", tc.name, puc, off, noAlg, on)
			}
			if tc.wantExec {
				if rep.R3.Identified == 0 || rep.R3.Emitted == 0 || rep.R3.Executed == 0 || rep.R3.CodeBytes == 0 {
					t.Fatalf("expected R3 telemetry > 0 for %s, got %+v", tc.name, rep.R3)
				}
			}
			if tc.wantFallback && rep.R3.Fallbacks == 0 {
				t.Fatalf("expected R3.Fallbacks > 0 for %s, got %+v", tc.name, rep.R3)
			}
			if (tc.name == "reject_third_liveout" || tc.name == "reject_side_effect") && rep.R3.Emitted != 0 {
				t.Fatalf("expected R3.Emitted == 0 on %s, got %+v", tc.name, rep.R3)
			}
		})
	}
}

func TestJITAlgR3RandomAffineMatrices(t *testing.T) {
	rng := rand.New(rand.NewSource(20261229))
	for i := 0; i < 12; i++ {
		a := rng.Int63() - (1 << 62)
		b := rng.Int63() - (1 << 62)
		c := rng.Int63() - (1 << 62)
		d := rng.Int63() - (1 << 62)
		e := rng.Int63() - (1 << 62)
		f0 := rng.Int63() - (1 << 62)
		x0 := rng.Int63() - (1 << 62)
		y0 := rng.Int63() - (1 << 62)
		steps := 8 + rng.Intn(500)
		src := fmt.Sprintf(`
local function run(n,a,b,c,d,e,f)
  local x,y = %d,%d
  for i=1,n do x,y = a*x+b*y+e, c*x+d*y+f end
  return x..":"..y
end
return run(%d,%d,%d,%d,%d,%d,%d)`, x0, y0, steps, a, b, c, d, e, f0)
		off, _ := runWithAlgFlags(t, src, false, 0)
		on, rep := runWithAlgFlags(t, src, true, ir.AlgEnabled|ir.AlgR3LinRec2|ir.AlgTrace)
		puc := runPUCLua(t, src)
		if off != on || on != puc {
			t.Fatalf("random case %d mismatch:\n  puc=%q\n  off=%q\n  on =%q", i, puc, off, on)
		}
		if rep.R3.Executed == 0 {
			t.Fatalf("random case %d expected R3.Executed > 0, got %+v", i, rep.R3)
		}
	}
}

func TestJITAlgR3TempLocalStepsAndGating(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		wantExec bool
	}{
		{"temp_local_pos_and_neg_steps", `
local function fib_pos(n)
  local a, b = 0, 1
  for i = 1, n, 1 do
    local tmp = a + b
    a = b
    b = tmp
  end
  return a..":"..b
end
local function fib_neg(n)
  local a, b = 0, 1
  for i = n, 2, -1 do
    local tmp = a + b
    a = b
    b = tmp
  end
  return a..":"..b
end
local function fib_nonzero(n)
  local a, b = 5, 11
  for i = n, 2, -1 do
    local tmp = a + b
    a = b
    b = tmp
  end
  return a..":"..b
end
return fib_pos(0)..","..fib_pos(1)..","..fib_pos(200)..","..fib_neg(1)..","..fib_neg(2)..","..fib_nonzero(200)..","..fib_neg(100000)`, true},
		{"temp_outer_dead_and_wraparound", `
local function f(n)
  local a, b, tmp = 9223372036854775807, (1<<63), 0
  for i = n, 2, -1 do
    tmp = a + b
    a = b
    b = tmp
  end
  return a..":"..b
end
return f(10000)`, true},
		{"temp_liveout_rejected", `
local function f(n)
  local a, b, tmp = 0, 1, 0
  for i = n, 2, -1 do
    tmp = a + b
    a = b
    b = tmp
  end
  return a..":"..b..":"..tmp
end
return f(500)`, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			puc := runPUCLua(t, tc.src)
			interp, _ := runWithAlgFlags(t, tc.src, false, 0)
			off, repOff := runWithAlgFlags(t, tc.src, true, ir.AlgTrace)
			dry, repDry := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR3LinRec2|ir.AlgDryRun|ir.AlgTrace)
			on, repOn := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR3LinRec2|ir.AlgTrace)
			if interp != puc || off != puc || dry != puc || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc=%q\n  interp=%q\n  off=%q\n  dry=%q\n  on=%q", tc.name, puc, interp, off, dry, on)
			}
			if repOff.R3.Emitted != 0 || repOff.R3.Executed != 0 {
				t.Fatalf("%s: expected off emitted/executed=0, got %+v", tc.name, repOff.R3)
			}
			if repDry.R3.Emitted != 0 || repDry.R3.Executed != 0 {
				t.Fatalf("%s: expected dry emitted/executed=0, got %+v", tc.name, repDry.R3)
			}
			if tc.wantExec && (repOn.R3.Emitted == 0 || repOn.R3.Executed == 0) {
				t.Fatalf("%s: expected R3 emitted/executed>0, got %+v", tc.name, repOn.R3)
			}
			if !tc.wantExec && repOn.R3.Emitted != 0 {
				t.Fatalf("%s: expected R3 emitted=0, got %+v", tc.name, repOn.R3)
			}
		})
	}
}
