//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITAlgR2ParityAndTelemetry(t *testing.T) {
	cases := []struct {
		name         string
		src          string
		wantExec     bool
		wantFallback bool
	}{
		{"zero_trip_preserves_unmasked", `
local function f(n) local x=0x12345; for i=1,n do x=(x*31+19)&0xFF end; return x end
return f(0)..","..f(1)..","..f(7)..","..f(8)..","..f(1000)`, true, true},
		{"poll_boundaries", `
local function f(n) local x=42; for i=1,n do x=x*6364136223846793005+1442695040888963407 end; return x end
return f(4095)..","..f(4096)..","..f(4097)..","..f(65535)..","..f(65536)..","..f(65537)..","..f(200000)`, true, false},
		{"contiguous_masks", `
local function fm(n,m) local x=0x13579; for i=1,n do x=(x*17+29)&m end; return x end
return fm(5000,1)..","..fm(5000,3)..","..fm(5000,7)..","..fm(5000,15)..","..fm(5000,0xFF)..","..fm(5000,0xFFFF)..","..fm(5000,0x7FFFFFFF)..","..fm(5000,0xFFFFFFFF)..","..fm(5000,0x7FFFFFFFFFFFFFFF)..","..fm(5000,-1)`, true, false},
		{"dynamic_mask_invalid_fallback", `
local function fm(n,m) local x=0x1234; for i=1,n do x=(x*31+19)&m end; return x end
return fm(5000,0x3FF)..","..fm(5000,-1)..","..fm(5000,0x55)..","..fm(5000,0)..","..fm(5000,-2)..","..fm(5000,0xF0F0)`, true, true},
		{"unmasked_extremes_and_neg_coeffs", `
local function f(n,a,c) local x=9223372036854775807; for i=1,n do x=a*x+c end; return x end
return f(10000,-5,-17)..","..f(10000,0,42)..","..f(10000,2,1)..","..f(10000,-1,7)..","..f(10000,1234567891,987654321)`, true, false},
		{"masked_intermediate", `
local function f1(n) local x=123; for i=1,n do x=(((x*31)&0xFFFF)+19)&0xFFFF end; return x end
return f1(50000)`, true, false},
		{"masked_add_counter", `
local function fc(n) local x=7; for i=1,n do x=(x+17)&0xFF end; return x end
return fc(0)..","..fc(7)..","..fc(8)..","..fc(50000)`, true, true},
		{"non_default_steps", `
local function f2(lo,hi,st) local x=99; for i=lo,hi,st do x=x*11+3 end; return x end
return f2(50000,1,-5)..","..f2(1,50000,3)`, true, false},
		{"const_invalid_masks_rejected", `
local function m1(n) local x=7; for i=1,n do x=(x*31+19)&0x55 end; return x end
local function m2(n) local x=7; for i=1,n do x=(x*31+19)&0xFF00 end; return x end
local function m3(n) local x=7; for i=1,n do x=(x*31+19)&0 end; return x end
local function m4(n) local x=7; for i=1,n do x=(x*31+19)&(-2) end; return x end
return m1(500)..","..m2(500)..","..m3(500)..","..m4(500)`, false, false},
		{"hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local x = 7
for i = 1, 2000 do x = (x * 17 + 23) & 0xFFFF end
debug.sethook()
return x..":"..(hits > 0 and "ok" or "miss")`, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			noAlg, _ := runWithAlgFlags(t, tc.src, true, 0)
			on, rep := runWithAlgFlags(t, tc.src, true, ir.AlgEnabled|ir.AlgR2Affine|ir.AlgTrace)
			puc := runPUCLua(t, tc.src)
			if off != on || noAlg != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc  =%q\n  off  =%q\n  noAlg=%q\n  on   =%q", tc.name, puc, off, noAlg, on)
			}
			if tc.wantExec && rep.R2.Executed == 0 {
				t.Fatalf("expected R2.Executed > 0 for %s, got %+v", tc.name, rep.R2)
			}
			if tc.wantFallback && rep.R2.Fallbacks == 0 {
				t.Fatalf("expected R2.Fallbacks > 0 for %s, got %+v", tc.name, rep.R2)
			}
			if tc.name == "const_invalid_masks_rejected" && rep.R2.Emitted != 0 {
				t.Fatalf("expected R2.Emitted == 0 on invalid masks, got %+v", rep.R2)
			}
		})
	}
}
