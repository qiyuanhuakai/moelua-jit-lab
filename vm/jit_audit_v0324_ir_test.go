//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"math"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func runAuditLuaAllModes(t *testing.T, name, src string) diffResult {
	t.Helper()
	interp, _, _, err := runMoeLuaDiffCase(src, false, 0, nil, false, false)
	if err != nil {
		t.Fatalf("%s interp error: %v", name, err)
	}
	if !interp.ok {
		t.Fatalf("%s interp failed: %+v", name, interp)
	}
	jOff, _, _, err := runMoeLuaDiffCase(src, true, 0, nil, true, false)
	if err != nil {
		t.Fatalf("%s jit(off) error: %v", name, err)
	}
	jAll, _, _, err := runMoeLuaDiffCase(src, true, ir.AlgDefault|ir.AlgTrace, nil, true, false)
	if err != nil {
		t.Fatalf("%s jit(all) error: %v", name, err)
	}
	if jOff != interp || jAll != interp {
		t.Fatalf("%s mismatch: interp=%+v jit(off)=%+v jit(all)=%+v", name, interp, jOff, jAll)
	}
	return interp
}

func runAuditLuaExpectErr(t *testing.T, name, src, wantSubstr string) {
	t.Helper()
	modes := []struct {
		label string
		jit   bool
		flags ir.AlgFlags
	}{
		{"interp", false, 0},
		{"jit(off)", true, 0},
		{"jit(all)", true, ir.AlgDefault | ir.AlgTrace},
	}
	for _, m := range modes {
		s, err := NewStateWithLibs(LibBase|LibMath|LibString|LibTable, true, 0, nil)
		if err != nil {
			t.Fatalf("%s [%s]: NewStateWithLibs: %v", name, m.label, err)
		}
		s.SetJITEnabled(m.jit)
		if m.jit {
			s.SetJITAlgFlags(m.flags)
		}
		cl, err := s.loadChunkString(src, "=audit", "t", NilValue(), false, false)
		if err != nil {
			s.Close()
			t.Fatalf("%s [%s]: loadChunkString: %v", name, m.label, err)
		}
		vals, callErr := s.Call(cl)
		s.Close()
		if callErr == nil {
			t.Fatalf("%s [%s]: expected error containing %q, got success (%d vals)", name, m.label, wantSubstr, len(vals))
		}
		if !strings.Contains(callErr.Error(), wantSubstr) {
			t.Fatalf("%s [%s]: expected error containing %q, got %q", name, m.label, wantSubstr, callErr.Error())
		}
	}
}

// TestAuditV0324IR_C3_FPSetVarCoalesce verifies that FP SetVar destination coalescing
// does not clobber an earlier non-OpGetVar instruction that was already coalesced into
// the same pinned FP register and is still live past the second arithmetic instruction.
func TestAuditV0324IR_C3_FPSetVarCoalesce(t *testing.T) {
	// 1. Direct IR regalloc unit test reproducing the exact hazard:
	//    v7 = AddF(GetVar(y), 3.0) -> coalesced into VarLoc[x] (setIdx = SetVar(x, v7), lu = 4)
	//    v8 = MulF(v7, 2.0)        -> feeds SetVar(x, v8) at idx 5, while v7 is still live at idx 4!
	//    Must NOT coalesce v8 into VarLoc[x], or idx 4 reads v8 instead of v7.
	t.Run("ir_regalloc_direct", func(t *testing.T) {
		reg := &ir.LoopRegion{
			Kind:         ir.LoopForInt,
			HasConstStep: true,
			ConstStep:    1,
			NextVal:      20,
			Vars: []ir.LoopVar{
				{Slot: 0, Type: ir.TInt, IsForIdx: true, LiveOut: false},
				{Slot: 1, Type: ir.TFloat, Written: true, LiveOut: true, InitVal: 1}, // var 1 = x
				{Slot: 2, Type: ir.TFloat, Written: true, LiveOut: true, InitVal: 2}, // var 2 = y
			},
			Preheader: []ir.Inst{
				{ID: 1, Op: ir.OpConstFloat, Type: ir.TFloat, ImmU: math.Float64bits(0.0)},
				{ID: 2, Op: ir.OpConstFloat, Type: ir.TFloat, ImmU: math.Float64bits(0.0)},
				{ID: 3, Op: ir.OpConstFloat, Type: ir.TFloat, ImmU: math.Float64bits(3.0)},
				{ID: 4, Op: ir.OpConstFloat, Type: ir.TFloat, ImmU: math.Float64bits(2.0)},
				{ID: 5, Op: ir.OpLoopCnt, Type: ir.TInt},
			},
			Blocks: []*ir.Block{
				{
					ID: 0,
					Insts: []ir.Inst{
						{ID: 6, Op: ir.OpGetVar, Type: ir.TFloat, AuxIdx: 2},                                           // 0: y
						{ID: 7, Op: ir.OpAddF, Type: ir.TFloat, NumArgs: 2, Args: [3]ir.ValID{6, 3}},                   // 1: t = y + 3.0 (coalesces into x)
						{ID: ir.NoVal, Op: ir.OpSetVar, Type: ir.TFloat, AuxIdx: 1, NumArgs: 1, Args: [3]ir.ValID{7}},  // 2: x = t
						{ID: 8, Op: ir.OpMulF, Type: ir.TFloat, NumArgs: 2, Args: [3]ir.ValID{7, 4}},                   // 3: u = t * 2.0 (MUST NOT coalesce into x!)
						{ID: ir.NoVal, Op: ir.OpSetVar, Type: ir.TFloat, AuxIdx: 2, NumArgs: 1, Args: [3]ir.ValID{7}},  // 4: y = t (last use of t = 7)
						{ID: ir.NoVal, Op: ir.OpSetVar, Type: ir.TFloat, AuxIdx: 1, NumArgs: 1, Args: [3]ir.ValID{8}},  // 5: x = u
					},
					Term: ir.Term{Kind: ir.TermBackedge},
				},
			},
		}
		alloc := ir.AllocateRegisters(reg, 6, 12, 32)
		if alloc == nil {
			t.Fatal("AllocateRegisters returned nil")
		}
		if alloc.ValLoc[7] == alloc.ValLoc[8] {
			t.Fatalf("C3 hazard: v7 (t) and v8 (u) share FP reg %+v while v7 is still live at idx 4", alloc.ValLoc[7])
		}
	})

	// 2. End-to-end Lua PoC: exact 600.0, 300.0 under JIT matching interpreter & PUC Lua 5.5.1.
	t.Run("poc_600_300", func(t *testing.T) {
		src := `
local function run(n)
	local x = 0.0
	local y = 0.0
	for i = 1, n do
		local t = y + 3.0
		x = t
		local u = t * 2.0
		y = t
		x = u
	end
	return x, y
end
local rx, ry
for k = 1, 200 do
	rx, ry = run(100)
end
return string.format("%.1f, %.1f", rx, ry)`
		got := runAuditLuaAllModes(t, "c3_poc_600_300", src)
		if got.typ != "string" || got.val != "600.0, 300.0" {
			t.Fatalf("got %+v, want string \"600.0, 300.0\"", got)
		}
	})

	// 3. Variant with self-add (u = t + t) producing 600.0, 300.0.
	t.Run("poc_self_add_600_300", func(t *testing.T) {
		src := `
local function run(n)
	local x = 0.0
	local y = 0.0
	for i = 1, n do
		local t = y + 3.0
		x = t
		local u = t + t
		y = t
		x = u
	end
	return x, y
end
local rx, ry
for k = 1, 200 do
	rx, ry = run(100)
end
return string.format("%.1f, %.1f", rx, ry)`
		got := runAuditLuaAllModes(t, "c3_poc_self_add_600_300", src)
		if got.typ != "string" || got.val != "600.0, 300.0" {
			t.Fatalf("got %+v, want string \"600.0, 300.0\"", got)
		}
	})

	// 4. Multiple reassignments & nested arithmetic variants (SubF, MulF, DivF, NegF).
	t.Run("multi_reassign_and_nested", func(t *testing.T) {
		src := `
local function chain(n)
	local x = 1.0
	local y = 0.0
	local z = 0.0
	local w = 0.0
	for i = 1, n do
		local a = y + 1.5
		x = a
		local b = a * 2.0 - 0.5
		y = a
		x = b
		local c = b / 2.0 + 1.0
		z = z + a + b
		x = c
		w = w + (-c) + b
	end
	return x, y, z, w
end
local rx, ry, rz, rw
for k = 1, 150 do
	rx, ry, rz, rw = chain(80)
end
return string.format("%.4f|%.4f|%.4f|%.4f", rx, ry, rz, rw)`
		runAuditLuaAllModes(t, "c3_multi_reassign", src)
	})

	// 5. Nested loop with FP SetVar coalescing in the inner loop.
	t.Run("nested_loop_fp_coalesce", func(t *testing.T) {
		src := `
local function nested(outer, inner)
	local total = 0.0
	for o = 1, outer do
		local x = 0.0
		local y = 0.0
		for i = 1, inner do
			local t = y + 3.0
			x = t
			local u = t + t
			y = t
			x = u
		end
		total = total + x + y
	end
	return total
end
local r = nested(200, 100)
return string.format("%.1f", r)`
		got := runAuditLuaAllModes(t, "c3_nested_loop", src)
		if got.typ != "string" || got.val != "180000.0" {
			t.Fatalf("got %+v, want string \"180000.0\"", got)
		}
	})
}

// TestAuditV0324IR_H2_R7UnmatchedModZero verifies that AlgR7 rejects loops containing
// unmatched non-BCE OpModI instructions (preserving Lua's "attempt to perform 'n%0'"
// error when the divisor is 0) across single-block, diamond min/max, and 2-sequence
// loops, while positive cases still optimize and execute accurately.
func TestAuditV0324IR_H2_R7UnmatchedModZero(t *testing.T) {
	// 1. Single-block sum with dead `i % d` where d == 0.
	t.Run("single_block_dead_mod_zero", func(t *testing.T) {
		src := `
local function run(a, d)
	local s = 0
	for i = 1, 50000 do
		local _ = i % d
		s = s + a[((i - 1) % 7) + 1]
	end
	return s
end
local a = {}
for i = 1, 7 do a[i] = i * 10 end
-- Warm up with d = 3 so the loop compiles to Tier-2 JIT, then invoke with d = 0.
run(a, 3)
run(a, 3)
return run(a, 0)`
		runAuditLuaExpectErr(t, "h2_single_block_dead_mod_zero", src, "attempt to perform 'n%0'")
	})

	// 2. Single-block sum with bitmask index `& 7` and dead `i % d` where d == 0.
	t.Run("single_block_mask_dead_mod_zero", func(t *testing.T) {
		src := `
local function run(a, d)
	local s = 0
	for i = 1, 50000 do
		local _ = i % d
		s = s + a[((i - 1) & 7) + 1]
	end
	return s
end
local a = {}
for i = 1, 8 do a[i] = i end
run(a, 5)
run(a, 5)
return run(a, 0)`
		runAuditLuaExpectErr(t, "h2_single_block_mask_dead_mod_zero", src, "attempt to perform 'n%0'")
	})

	// 3. Diamond min/max with dead `i % d` where d == 0.
	t.Run("diamond_minmax_dead_mod_zero", func(t *testing.T) {
		src := `
local function run(a, d)
	local best = 1000000
	for i = 1, 50000 do
		local _ = i % d
		local v = a[((i - 1) % 7) + 1]
		if v < best then
			best = v
		end
	end
	return best
end
local a = {}
for i = 1, 7 do a[i] = (i * 37) % 100 + 1 end
run(a, 3)
run(a, 3)
return run(a, 0)`
		runAuditLuaExpectErr(t, "h2_diamond_minmax_dead_mod_zero", src, "attempt to perform 'n%0'")
	})

	// 4. 2-sequence single-block sum with dead `i % d` where d == 0.
	t.Run("seq2_single_block_dead_mod_zero", func(t *testing.T) {
		src := `
local function run(a, b, d)
	local s = 0
	for i = 1, 50000 do
		local _ = i % d
		s = s + (a[((i - 1) % 5) + 1] + b[((i - 1) % 7) + 1])
	end
	return s
end
local a, b = {}, {}
for i = 1, 5 do a[i] = i end
for i = 1, 7 do b[i] = i * 10 end
run(a, b, 3)
run(a, b, 3)
return run(a, b, 0)`
		runAuditLuaExpectErr(t, "h2_seq2_single_block_dead_mod_zero", src, "attempt to perform 'n%0'")
	})

	// 5. 2-sequence diamond max with dead `i % d` where d == 0.
	t.Run("seq2_diamond_minmax_dead_mod_zero", func(t *testing.T) {
		src := `
local function run(a, b, d)
	local best = -1000000
	for i = 1, 50000 do
		local _ = i % d
		local v = a[((i - 1) % 5) + 1] ~ b[((i - 1) % 7) + 1]
		if v > best then
			best = v
		end
	end
	return best
end
local a, b = {}, {}
for i = 1, 5 do a[i] = i * 11 end
for i = 1, 7 do b[i] = i * 7 end
run(a, b, 3)
run(a, b, 3)
return run(a, b, 0)`
		runAuditLuaExpectErr(t, "h2_seq2_diamond_minmax_dead_mod_zero", src, "attempt to perform 'n%0'")
	})

	// 6. Direct runtime period p == 0 (guarded by R7's runtime 1 <= P <= 4096 check).
	t.Run("runtime_period_zero_fallback", func(t *testing.T) {
		src := `
local function run(a, p)
	local s = 0
	for i = 1, 50000 do
		s = s + a[((i - 1) % p) + 1]
	end
	return s
end
local a = {}
for i = 1, 7 do a[i] = i * 10 end
run(a, 7)
run(a, 7)
return run(a, 0)`
		runAuditLuaExpectErr(t, "h2_runtime_period_zero", src, "attempt to perform 'n%0'")
	})

	// 7. Positive cases: valid R7 single-block, diamond min/max, and 2-sequence loops
	//    with runtime period > 0 still emit & execute R7 accurately.
	t.Run("positive_valid_r7_still_optimizes", func(t *testing.T) {
		r7CompareCase(t, "single_block_runtime_p", `
local function run(a, p)
	local s = 0
	for i = 1, 50000 do
		s = s + a[((i - 1) % p) + 1]
	end
	return s
end
local a = {}
for i = 1, 16 do a[i] = i * 10 end
return run(a, 7) + run(a, 5)`, true, true)

		r7CompareCase(t, "diamond_minmax_runtime_p", `
local function run(a, p)
	local best = 1000000
	for i = 1, 50000 do
		local v = a[((i - 1) % p) + 1]
		if v < best then
			best = v
		end
	end
	return best
end
local a = {}
for i = 1, 16 do a[i] = (i * 37) % 100 + 1 end
return run(a, 7) + run(a, 5)`, true, true)

		r7CompareCase(t, "seq2_single_block_runtime_p", `
local function run(a, b, p1, p2)
	local s = 0
	for i = 1, 50000 do
		s = s + (a[((i - 1) % p1) + 1] + b[((i - 1) % p2) + 1])
	end
	return s
end
local a, b = {}, {}
for i = 1, 16 do a[i] = i; b[i] = i * 10 end
return run(a, b, 5, 7) + run(a, b, 3, 4)`, true, true)

		r7CompareCase(t, "seq2_diamond_max_runtime_p", `
local function run(a, b, p1, p2)
	local best = -1000000
	for i = 1, 50000 do
		local v = a[((i - 1) % p1) + 1] ~ b[((i - 1) % p2) + 1]
		if v > best then
			best = v
		end
	end
	return best
end
local a, b = {}, {}
for i = 1, 16 do a[i] = i * 11; b[i] = i * 7 end
return run(a, b, 5, 7) + run(a, b, 3, 4)`, true, true)
	})

	// 8. Positive accuracy when dead `i % d` has d > 0 (R7 conservatively rejects, scalar loop exact).
	t.Run("positive_dead_mod_nonzero_accurate", func(t *testing.T) {
		r7CompareCase(t, "h2_dead_mod_nonzero", `
local a, b = {}, {}
for i = 1, 7 do a[i] = i * 10 end
for i = 1, 5 do b[i] = i end
local function f1(a, d)
	local s = 0
	for i = 1, 50000 do
		local _ = i % d
		s = s + a[((i - 1) % 7) + 1]
	end
	return s
end
local function f2(a, d)
	local best = 1000000
	for i = 1, 50000 do
		local _ = i % d
		local v = a[((i - 1) % 7) + 1]
		if v < best then best = v end
	end
	return best
end
local function f3(a, b, d)
	local s = 0
	for i = 1, 50000 do
		local _ = i % d
		s = s + (a[((i - 1) % 7) + 1] + b[((i - 1) % 5) + 1])
	end
	return s
end
return f1(a, 3) + f1(a, 4) + f2(a, 5) + f2(a, 6) + f3(a, b, 7) + f3(a, b, 8)`, false, false)
	})
}

// TestAuditV0324IR_H2_SiblingPeriodicModZero verifies that sibling periodic loop
// shortcuts (matchPredPeriodicAdd in opt.go and matchPeriodicStrByte in str_pcall.go)
// reject unmatched non-BCE OpModI instructions (preserving "attempt to perform 'n%0'"
// when d == 0) while continuing to optimize valid constant-modulus loops.
func TestAuditV0324IR_H2_SiblingPeriodicModZero(t *testing.T) {
	// 1. matchPredPeriodicAdd 3-block diamond bitmask + dead `i % d` (d == 0).
	t.Run("pred_periodic_diamond_bitmask_mod_zero", func(t *testing.T) {
		src := `
local function run(d)
	local acc = 0
	for i = 1, 50000 do
		local _ = i % d
		if (i & 7) == 0 then acc = acc + 1 end
	end
	return acc
end
run(3)
run(3)
return run(0)`
		runAuditLuaExpectErr(t, "pred_diamond_bitmask_mod0", src, "attempt to perform 'n%0'")
	})

	// 2. matchPredPeriodicAdd 3-block diamond mod + dead `i % d` (d == 0).
	t.Run("pred_periodic_diamond_mod_mod_zero", func(t *testing.T) {
		src := `
local function run(d)
	local acc = 0
	for i = 1, 50000 do
		local _ = i % d
		if (i % 7) == 0 then acc = acc + 1 end
	end
	return acc
end
run(3)
run(3)
return run(0)`
		runAuditLuaExpectErr(t, "pred_diamond_mod_mod0", src, "attempt to perform 'n%0'")
	})

	// 3. matchPredPeriodicAdd 3-block diamond float + dead `i % d` (d == 0).
	t.Run("pred_periodic_diamond_float_mod_zero", func(t *testing.T) {
		src := `
local function run(d)
	local acc = 0.0
	for i = 1, 50000 do
		local _ = i % d
		if (i & 7) == 0 then acc = acc + 1.0 end
	end
	return acc
end
run(3)
run(3)
return run(0)`
		runAuditLuaExpectErr(t, "pred_diamond_float_mod0", src, "attempt to perform 'n%0'")
	})

	// 4. matchPredPeriodicAdd 1-block OpSelectI + dead `i % d` (d == 0).
	t.Run("pred_periodic_select_mod_zero", func(t *testing.T) {
		src := `
local function run(d)
	local acc = 0
	for i = 1, 50000 do
		local _ = i % d
		if (i & 7) == 0 then acc = acc + 1 else acc = acc end
	end
	return acc
end
run(3)
run(3)
return run(0)`
		runAuditLuaExpectErr(t, "pred_select_mod0", src, "attempt to perform 'n%0'")
	})

	// 5. matchPeriodicStrByte (str_pcall.go) with dead `i % d` (d == 0), using TFloat acc
	//    so StrVal stays in a GPR and PeriodicStrByte would emit & execute without the fix.
	t.Run("periodic_strbyte_mask_mod_zero", func(t *testing.T) {
		src := `
local byte = string.byte
local function run(s, d)
	local acc = 0.0
	for i = 1, 50000 do
		local _ = i % d
		acc = acc + byte(s, ((i - 1) & 15) + 1)
	end
	return acc
end
local s = "0123456789ABCDEF"
for k = 1, 20 do run(s, 3) end
return run(s, 0)`
		runAuditLuaExpectErr(t, "periodic_strbyte_mask_mod0", src, "attempt to perform 'n%0'")
	})

	t.Run("periodic_strbyte_mod_mod_zero", func(t *testing.T) {
		src := `
local byte = string.byte
local function run(s, d)
	local acc = 0.0
	for i = 1, 50000 do
		local _ = i % d
		acc = acc + byte(s, ((i - 1) % 16) + 1)
	end
	return acc
end
local s = "0123456789ABCDEF"
for k = 1, 20 do run(s, 3) end
return run(s, 0)`
		runAuditLuaExpectErr(t, "periodic_strbyte_mod_mod0", src, "attempt to perform 'n%0'")
	})

	// 6. Positive checks: valid PredPeriodicAdd (`i % 7 == 0`, `(i & 7) == 0`, float, select)
	//    and valid PeriodicStrByte (`byte(s, ((i - 1) % 16) + 1)`) still optimize & match interp.
	t.Run("positive_valid_siblings_still_optimize", func(t *testing.T) {
		runAuditLuaAllModes(t, "pred_periodic_mod7_valid", `
local function run(n)
	local acc = 0
	for i = 1, n do
		if (i % 7) == 0 then acc = acc + 1 end
	end
	return acc
end
return run(50000) + run(30000)`)

		runAuditLuaAllModes(t, "pred_periodic_float_valid", `
local function run(n)
	local acc = 0.0
	for i = 1, n do
		if (i & 7) == 0 then acc = acc + 1.0 end
	end
	return acc
end
return run(50000) + run(30000)`)

		runAuditLuaAllModes(t, "pred_periodic_select_valid", `
local function run(n)
	local acc = 0
	for i = 1, n do
		if (i % 7) == 0 then acc = acc + 3 else acc = acc end
	end
	return acc
end
return run(50000) + run(30000)`)

		// Verify valid PeriodicStrByte still emits & executes fast path (reported under R4 for TFloat).
		srcStr := `
local s = "0123456789ABCDEF"
local byte = string.byte
local acc = 0.0
for i = 1, 70003 do
	acc = acc + byte(s, ((i - 1) % 16) + 1)
end
return acc`
		interp, _, _, err := runMoeLuaDiffCase(srcStr, false, 0, nil, false, false)
		if err != nil {
			t.Fatalf("periodic_strbyte_valid interp: %v", err)
		}
		jAll, rep, _, err := runMoeLuaDiffCase(srcStr, true, ir.AlgDefault|ir.AlgTrace, nil, true, false)
		if err != nil {
			t.Fatalf("periodic_strbyte_valid jit(all): %v", err)
		}
		if jAll != interp {
			t.Fatalf("periodic_strbyte_valid mismatch: interp=%+v jit=%+v", interp, jAll)
		}
		if rep.R4.Emitted == 0 || rep.R4.Executed == 0 {
			t.Fatalf("periodic_strbyte_valid expected PeriodicStrByte R4.Emitted/Executed > 0, got %+v", rep.R4)
		}
	})
}

// TestAuditV0324IR_L2_FindUnusedFusedCmpConstBatchPoll verifies that
// findUnusedFusedCmpConst refuses to elide an OpConstInt when its ValID is
// referenced by blk.Term.BatchPollCnt or blk.Term.BatchPollLo.
func TestAuditV0324IR_L2_FindUnusedFusedCmpConstBatchPoll(t *testing.T) {
	makeBlk := func(term ir.Term) *ir.Block {
		return &ir.Block{
			ID: 0,
			Insts: []ir.Inst{
				{ID: 1, Op: ir.OpGetVar, Type: ir.TInt, AuxIdx: 0},
				{ID: 2, Op: ir.OpConstInt, Type: ir.TInt, ImmI: 42},
				{ID: 3, Op: ir.OpCmpI, Type: ir.TBool, NumArgs: 2, Args: [3]ir.ValID{1, 2}, AuxCond: ir.CmpLT},
			},
			Term: term,
		}
	}

	// Baseline: only consumed by OpCmpI at idx 2 -> returns constIdx 1.
	bBase := makeBlk(ir.Term{Kind: ir.TermCondBr, CondVal: 3})
	if got := findUnusedFusedCmpConst(bBase, 2, -100, 100); got != 1 {
		t.Fatalf("baseline: got %d, want 1", got)
	}

	// BatchPollPC > 0 with BatchPollCnt == rID (2) -> must return -1.
	bCnt := makeBlk(ir.Term{Kind: ir.TermCondBr, CondVal: 3, BatchPollPC: 10, BatchPollCnt: 2, BatchPollLo: 99})
	if got := findUnusedFusedCmpConst(bCnt, 2, -100, 100); got != -1 {
		t.Fatalf("BatchPollCnt == rID: got %d, want -1", got)
	}

	// BatchPollPC > 0 with BatchPollLo == rID (2) -> must return -1.
	bLo := makeBlk(ir.Term{Kind: ir.TermCondBr, CondVal: 3, BatchPollPC: 10, BatchPollCnt: 99, BatchPollLo: 2})
	if got := findUnusedFusedCmpConst(bLo, 2, -100, 100); got != -1 {
		t.Fatalf("BatchPollLo == rID: got %d, want -1", got)
	}

	// BatchPollPC > 0 with unrelated BatchPollCnt/BatchPollLo -> still elidable (returns 1).
	bOther := makeBlk(ir.Term{Kind: ir.TermCondBr, CondVal: 3, BatchPollPC: 10, BatchPollCnt: 98, BatchPollLo: 99})
	if got := findUnusedFusedCmpConst(bOther, 2, -100, 100); got != 1 {
		t.Fatalf("BatchPoll unrelated IDs: got %d, want 1", got)
	}

	// BatchPollPC == 0 (inactive) -> still elidable (returns 1).
	bInactive := makeBlk(ir.Term{Kind: ir.TermCondBr, CondVal: 3, BatchPollPC: 0, BatchPollCnt: 2, BatchPollLo: 2})
	if got := findUnusedFusedCmpConst(bInactive, 2, -100, 100); got != 1 {
		t.Fatalf("BatchPollPC == 0: got %d, want 1", got)
	}
}
