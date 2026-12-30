//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"fmt"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestAlgR6ParseFlags(t *testing.T) {
	if f := ir.ParseAlgFlags("r6", false); f != ir.AlgEnabled|ir.AlgR6DeadStore {
		t.Fatalf("ParseAlgFlags(r6) = %v, want AlgEnabled|AlgR6DeadStore", f)
	}
	if f := ir.ParseAlgFlags("deadstore", false); f != ir.AlgEnabled|ir.AlgR6DeadStore {
		t.Fatalf("ParseAlgFlags(deadstore) = %v, want AlgEnabled|AlgR6DeadStore", f)
	}
	if f := ir.ParseAlgFlags("r6,dry", false); f != ir.AlgEnabled|ir.AlgR6DeadStore|ir.AlgDryRun {
		t.Fatalf("ParseAlgFlags(r6,dry) = %v", f)
	}
	if f := ir.ParseAlgFlags("default", false); f&ir.AlgR6DeadStore == 0 {
		t.Fatalf("ParseAlgFlags(default) missing AlgR6DeadStore: %v", f)
	}
	if f := ir.ParseAlgFlags("off", false); f&ir.AlgR6DeadStore != 0 {
		t.Fatalf("ParseAlgFlags(off) should clear AlgR6DeadStore: %v", f)
	}
}

func TestJITAlgR6DeadStoreParityAndTelemetry(t *testing.T) {
	runCase := func(name, src string, wantEmit, wantExec bool) {
		t.Run(name, func(t *testing.T) {
			pucOut := runPUCLua(t, src)
			interpOut, _ := runWithAlgFlags(t, src, false, 0)
			if interpOut != pucOut {
				t.Fatalf("interp mismatch:\n got: %q\nwant: %q", interpOut, pucOut)
			}
			offOut, offRep := runWithAlgFlags(t, src, true, 0)
			if offOut != pucOut {
				t.Fatalf("alg=off mismatch:\n got: %q\nwant: %q", offOut, pucOut)
			}
			if offRep.R6.Emitted != 0 || offRep.R6.Executed != 0 {
				t.Fatalf("expected R6 off=0, got %+v", offRep.R6)
			}
			dryOut, dryRep := runWithAlgFlags(t, src, true, ir.AlgDefault|ir.AlgDryRun|ir.AlgTrace)
			if dryOut != pucOut {
				t.Fatalf("alg=dry mismatch:\n got: %q\nwant: %q", dryOut, pucOut)
			}
			if dryRep.R6.Emitted != 0 || dryRep.R6.Executed != 0 {
				t.Fatalf("expected R6 dry=0, got %+v", dryRep.R6)
			}
			onOut, onRep := runWithAlgFlags(t, src, true, ir.AlgDefault|ir.AlgTrace)
			if onOut != pucOut {
				t.Fatalf("alg=on mismatch:\n got: %q\nwant: %q", onOut, pucOut)
			}
			if wantEmit && onRep.R6.Emitted == 0 {
				t.Fatalf("expected R6 Emitted > 0 for %s, got %+v", name, onRep.R6)
			}
			if !wantEmit && onRep.R6.Emitted != 0 {
				t.Fatalf("expected R6 Emitted == 0 for %s, got %+v", name, onRep.R6)
			}
			if wantExec && onRep.R6.Executed == 0 {
				t.Fatalf("expected R6 Executed > 0 for %s, got %+v", name, onRep.R6)
			}
			if !wantExec && onRep.R6.Executed != 0 {
				t.Fatalf("expected R6 Executed == 0 for %s, got %+v", name, onRep.R6)
			}
		})
	}

	// Table record ring stores across P = 1, 7, 16, 256 and N < P, == P, == P+1, > 65536.
	for _, P := range []int{1, 7, 16, 256} {
		for _, N := range []int{P - 1, P, P + 1, 1000} {
			if N <= 0 {
				continue
			}
			src := fmt.Sprintf(`
local a = {}
for i = 1, %d do a[i] = {x = 0} end
for i = 1, %d do
  local o = {x = i}
  a[(i %% %d) + 1] = o
end
local s = 0
for i = 1, %d do s = s + a[i].x end
return s`, P, N, P, P)
			// Only emit/exec when N is large enough to trigger Tier-2 or multi-chunk.
			name := fmt.Sprintf("rec_P%d_N%d", P, N)
			t.Run(name, func(t *testing.T) {
				pucOut := runPUCLua(t, src)
				onOut, _ := runWithAlgFlags(t, src, true, ir.AlgDefault|ir.AlgTrace)
				if onOut != pucOut {
					t.Fatalf("%s mismatch:\n got: %q\nwant: %q", name, onOut, pucOut)
				}
			})
		}
	}

	// Multi-chunk (> 65536) table record ring store matching alloc_escape shape (initially empty).
	runCase("rec_empty_P256_N131072", `
local a = {}
for i = 1, 131072 do
  local o = {x = i}
  a[(i % 256) + 1] = o
end
local s = 0
for i = 1, 256 do s = s + a[i].x end
return s`, true, true)

	// Pre-allocated non-power-of-2 P=7, multi-chunk scalar int ring store (forward + negative step).
	runCase("int_P7_N150000_fwd", `
local a = {}
for i = 1, 7 do a[i] = 0 end
for i = 1, 150000 do
  a[(i % 7) + 1] = i * 3 + 1
end
local s = 0
for i = 1, 7 do s = s + a[i] * i end
return s`, true, true)

	runCase("int_P16_N150000_negstep", `
local a = {}
for i = 1, 16 do a[i] = 0 end
for i = 150000, 1, -1 do
  a[((i - 1) % 16) + 1] = i + 5
end
local s = 0
for i = 1, 16 do s = s + a[i] * i end
return s`, true, true)

	runCase("rec_P16_N150000_negstep", `
local a = {}
for i = 1, 16 do a[i] = {x = 0} end
for i = 150000, 1, -1 do
  local o = {x = i}
  a[((i + 5) % 16) + 1] = o
end
local s = 0
for i = 1, 16 do s = s + a[i].x * i end
return s`, true, true)

	// The final P positions are not a permutation across signed wrap.
	runCase("shift_wrap_P3", `
local a = {}
for j = 1, 3 do a[j] = 0 end
local offset = math.maxinteger - 9998
for i = 1, 10000 do a[(i + offset) % 3 + 1] = i end
return table.concat(a, ",")`, true, true)

	runCase("shift_wrap_P7_reverse", `
local a = {}
for j = 1, 7 do a[j] = 0 end
local offset = math.mininteger + 9998
for i = -1, -10000, -1 do a[(i + offset) % 7 + 1] = i end
return table.concat(a, ",")`, true, true)

	runCase("int_P1_N100000", `
local a = {}
for i = 1, 1 do a[i] = 0 end
for i = 1, 100000 do
  a[(i % 1) + 1] = i
end
return a[1]`, true, true)

	// Rejections: metatable __newindex (runtime guard), existing hash keys (runtime guard),
	// and escaping table o (static rejection).
	runCase("reject_metatable_newindex", `
local calls = 0
local mt = {__newindex = function(t, k, v) calls = calls + 1; rawset(t, k, v) end}
local a = setmetatable({}, mt)
for i = 1, 20000 do
  a[(i % 16) + 1] = i
end
local s = calls
for i = 1, 16 do s = s + a[i] end
return s`, true, false)

	runCase("reject_existing_hash_keys", `
local a = {[1000000] = 42}
for i = 1, 16 do a[i] = 0 end
for i = 1, 100000 do
  a[(i % 16) + 1] = i
end
local s = a[1000000]
for i = 1, 16 do s = s + a[i] end
return s`, true, false)

	runCase("reject_escaping_table", `
local a = {}
for i = 1, 16 do a[i] = {x = 0} end
local last
for i = 1, 100000 do
  local o = {x = i}
  a[(i % 16) + 1] = o
  last = o
end
local s = last.x
for i = 1, 16 do s = s + a[i].x end
return s`, false, false)
}

func TestJITAlgR6DoesNotBreakDownstreamMixedLoop(t *testing.T) {
	src := `
local s = 0.0
for i = 1, 32768 do
  local t = {x = 1.5}
  s = s + t.x
end
local o = {x = 2.5}
for i = 1, 524288 do
  s = s + o.x
end
return s`
	pucOut := runPUCLua(t, src)
	onOut, rep := runWithAlgFlags(t, src, true, ir.AlgDefault|ir.AlgTrace)
	if onOut != pucOut {
		t.Fatalf("mixed_loops mismatch: got %q want %q", onOut, pucOut)
	}
	if rep.R4.Emitted == 0 || rep.R4.Executed == 0 {
		t.Fatalf("expected downstream GETFIELD loop in mixed_loops to still defer and hit R4, got %+v", rep.R4)
	}
}
