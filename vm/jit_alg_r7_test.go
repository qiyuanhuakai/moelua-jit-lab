//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestAlgR7ParseFlags(t *testing.T) {
	if f := ir.ParseAlgFlags("r7", false); f != ir.AlgEnabled|ir.AlgR7PeriodicSeq {
		t.Fatalf("ParseAlgFlags(r7) = %v, want AlgEnabled|AlgR7PeriodicSeq", f)
	}
	if f := ir.ParseAlgFlags("periodic", false); f != ir.AlgEnabled|ir.AlgR7PeriodicSeq {
		t.Fatalf("ParseAlgFlags(periodic) = %v, want AlgEnabled|AlgR7PeriodicSeq", f)
	}
	if f := ir.ParseAlgFlags("r7,dry", false); f != ir.AlgEnabled|ir.AlgR7PeriodicSeq|ir.AlgDryRun {
		t.Fatalf("ParseAlgFlags(r7,dry) = %v", f)
	}
	if f := ir.ParseAlgFlags("default", false); f&ir.AlgR7PeriodicSeq == 0 {
		t.Fatalf("ParseAlgFlags(default) missing AlgR7PeriodicSeq: %v", f)
	}
	if f := ir.ParseAlgFlags("off", false); f&ir.AlgR7PeriodicSeq != 0 {
		t.Fatalf("ParseAlgFlags(off) should clear AlgR7PeriodicSeq: %v", f)
	}
	if f := ir.ParseAlgFlags("dry", false); f&ir.AlgR7PeriodicSeq == 0 || f&ir.AlgDryRun == 0 {
		t.Fatalf("ParseAlgFlags(dry) should include AlgR7PeriodicSeq: %v", f)
	}
}

func r7CompareCase(t *testing.T, name, src string, wantEmit, wantExec bool) {
	t.Helper()
	interp, _, _, err := runMoeLuaDiffCase(src, false, 0, nil, false, false)
	if err != nil {
		t.Fatalf("%s interp error: %v", name, err)
	}
	jOff, offRep, _, err := runMoeLuaDiffCase(src, true, 0, nil, true, false)
	if err != nil {
		t.Fatalf("%s jit(off) error: %v", name, err)
	}
	if offRep.R7.Emitted != 0 || offRep.R7.Executed != 0 {
		t.Fatalf("%s jit(off) emitted/executed R7: %+v", name, offRep.R7)
	}
	jDry, dryRep, _, err := runMoeLuaDiffCase(src, true, ir.AlgDefault|ir.AlgDryRun|ir.AlgTrace, nil, true, false)
	if err != nil {
		t.Fatalf("%s jit(dry) error: %v", name, err)
	}
	if dryRep.R7.Emitted != 0 || dryRep.R7.Executed != 0 {
		t.Fatalf("%s jit(dry) emitted/executed R7: %+v", name, dryRep.R7)
	}
	jAll, rep, _, err := runMoeLuaDiffCase(src, true, ir.AlgDefault|ir.AlgTrace, nil, true, false)
	if err != nil {
		t.Fatalf("%s jit(all) error: %v", name, err)
	}
	if jOff != interp || jDry != interp || jAll != interp {
		t.Fatalf("%s mismatch: interp=%+v off=%+v dry=%+v all=%+v", name, interp, jOff, jDry, jAll)
	}
	if wantEmit && rep.R7.Emitted == 0 {
		t.Fatalf("%s expected R7.Emitted > 0, got %+v", name, rep.R7)
	}
	if wantExec && rep.R7.Executed == 0 {
		t.Fatalf("%s expected R7.Executed > 0, got %+v", name, rep.R7)
	}
	if !wantEmit && rep.R7.Emitted != 0 {
		t.Fatalf("%s expected R7.Emitted == 0, got %+v", name, rep.R7)
	}
}

func TestJITAlgR7PeriodicSeqParityAndTelemetry(t *testing.T) {
	// 1. Non-power-of-two and power-of-two StrByte sum (forward, reverse, stride).
	for _, p := range []int{1, 3, 4, 5, 7, 11, 16, 31, 32, 251} {
		t.Run(fmt.Sprintf("strbyte_sum_P%d", p), func(t *testing.T) {
			src := fmt.Sprintf(`
local s = string.rep("AbCdEfGhIjKlMnOpQrStUvWxYz0123456789", 10)
local acc = 0
for i = 1, 20000 do
	acc = acc + string.byte(s, ((i - 1) %% %d) + 1)
end
return acc`, p)
			// Note: pow2/const base=1 step=1 sum matches existing PeriodicStrByte first; non-pow2 or custom cases hit R7.
			r7CompareCase(t, fmt.Sprintf("str_P%d", p), src, false, false)
		})
	}

	// 2. ArrInt with non-pow2 P (3,5,7,11,31,251), pow2 P (1,4,16,32), forward/reverse/stride.
	cases := []struct {
		name string
		src  string
		emit bool
	}{
		{"arr_sum_P7_fwd", `
local a = {}
for i = 1, 7 do a[i] = i * 13 - 5 end
local s = 0
for i = 1, 50000 do s = s + a[((i - 1) % 7) + 1] end
return s`, true},
		{"arr_sum_P11_rev", `
local a = {}
for i = 1, 11 do a[i] = i * 7 - 20 end
local s = 0
for i = 50000, 1, -1 do s = s + a[((i - 1) % 11) + 1] end
return s`, true},
		{"arr_sum_P31_stride3", `
local a = {}
for i = 1, 31 do a[i] = (i * 19) % 97 - 40 end
local s = 0
for i = 1, 50000, 3 do s = s + a[((i - 1) % 31) + 1] end
return s`, true},
		{"arr_sum_P16_negstride3", `
local a = {}
for i = 1, 16 do a[i] = i * 11 - 100 end
local s = 0
for i = 50000, 1, -3 do s = s + a[((i - 1) & 15) + 1] end
return s`, true},
		{"arr_sum_P251_fwd", `
local a = {}
for i = 1, 251 do a[i] = (i * 37) % 1000 - 500 end
local s = 0
for i = 1, 80000 do s = s + a[((i - 1) % 251) + 1] end
return s`, true},
		{"arr_sum_P1_const", `
local a = {}
for i = 1, 2 do a[i] = 42 end
local s = 0
for i = 1, 20000 do s = s + a[((i - 1) % 1) + 1] end
return s`, false},
		{"arr_sum_runtime_P", `
local function run(a, p, n)
	local s = 0
	for i = 1, n do s = s + a[((i - 1) % p) + 1] end
	return s
end
local a = {}
for i = 1, 32 do a[i] = i * 3 - 10 end
return run(a, 13, 50000) + run(a, 7, 30000)`, true},
		{"arr_xor_P5_fwd", `
local a = {}
for i = 1, 5 do a[i] = (1 << i) * 3 - 1 end
local x = 12345
for i = 1, 50001 do x = x ~ a[((i - 1) % 5) + 1] end
return x`, true},
		{"arr_xor_P4_rev", `
local a = {}
for i = 1, 4 do a[i] = i * 11 end
local x = 0
for i = 40000, 1, -1 do x = x ~ a[((i - 1) & 3) + 1] end
return x`, true},
		{"arr_min_P7_if", `
local a = {}
for i = 1, 7 do a[i] = (i * 19) % 41 - 20 end
local m = 999
for i = 1, 50000 do
	local v = a[((i - 1) % 7) + 1]
	if v < m then m = v end
end
return m`, true},
		{"arr_max_P7_if", `
local a = {}
for i = 1, 7 do a[i] = (i * 19) % 41 - 20 end
local m = -999
for i = 1, 50000 do
	local v = a[((i - 1) % 7) + 1]
	if v > m then m = v end
end
return m`, true},
		{"strbyte_xor_P7_rev", `
local s = "HelloR7!"
local sb = string.byte
local x = 0
for i = 50000, 1, -1 do x = x ~ sb(s, ((i - 1) % 7) + 1) end
return x`, true},
		{"strbyte_min_P5_stride3", `
local s = "zQeAb!"
local sb = string.byte
local m = 255
for i = 1, 50000, 3 do
	local v = sb(s, ((i - 1) % 5) + 1)
	if v < m then m = v end
end
return m`, true},
		{"strbyte_max_P5_fwd", `
local s = "aZeBc!"
local sb = string.byte
local m = 0
for i = 1, 50000 do
	local v = sb(s, ((i - 1) % 5) + 1)
	if v > m then m = v end
end
return m`, true},
		{"arr_float_sum_exact_P7", `
local a = {}
for i = 1, 7 do a[i] = (i % 2 == 0) and -i or i end
local s = 0.0
for i = 1, 50000 do s = s + a[((i - 1) % 7) + 1] end
return s`, true},
		{"arr_float_sum_negzero_fallback", `
local a = {}
for i = 1, 7 do a[i] = 0 end
local s = -0.0
for i = 1, 20000 do s = s + a[((i - 1) % 7) + 1] end
return string.format("%q", tostring(s))`, true},
		{"arr_float_sum_gt2p53_fallback", `
local a = {}
for i = 1, 3 do a[i] = 1000000000000000 end
local s = 0.0
for i = 1, 2000 do s = s + a[((i - 1) % 3) + 1] end
return s`, true},
		{"arr_int_wraparound_nonpow2_fallback", `
local a = {}
for i = 1, 7 do a[i] = i end
local s = 0
local lo = math.maxinteger - 5000
local hi = math.maxinteger
for i = lo, hi do s = s + a[((i - 1) % 7) + 1] end
return s`, true},
		{"arr_int_wraparound_pow2_exact", `
local a = {}
for i = 1, 8 do a[i] = i end
local s = 0
local lo = math.maxinteger - 5000
local hi = math.maxinteger
for i = lo, hi do s = s + a[((i - 1) & 7) + 1] end
return s`, true},
		{"arr_int_mininteger_float_fallback", `
local a = {}
a[1] = math.mininteger
a[2] = 1
a[3] = 2
local s = 0.0
for i = 1, 1000 do s = s + a[((i - 1) % 3) + 1] end
return s`, true},
		{"arr_base_offset_P5", `
local a = {}
for i = 1, 7 do a[i] = i * 10 end
local s = 0
for i = 1, 50000 do s = s + a[((i - 1) % 5) + 3] end
return s`, true},
		// Counterexamples: must NEVER miscompile and must match interpreter.
		{"neg_metatable_arr", `
local mt = {__index = function() return 7 end}
local a = setmetatable({1, 2, 3}, mt)
local s = 0
for i = 1, 5000 do s = s + a[((i - 1) % 5) + 1] end
return s`, true},
		{"neg_decimal_float_arr", `
local a = {0.1, 0.2, 0.3, 0.4, 0.5}
local s = 0.0
for i = 1, 5000 do s = s + a[((i - 1) % 5) + 1] end
return s`, true},
		{"neg_side_effect_call", `
local a = {1, 2, 3, 4, 5}
local c = 0
local function f(x) c = c + 1; return x end
local s = 0
for i = 1, 5000 do s = s + f(a[((i - 1) % 5) + 1]) end
return s + c`, false},
		{"neg_runtime_P_zero_oob_fallback", `
local a = {1, 2, 3, 4, 5}
local function run(p)
	local s = 0
	for i = 1, 1000 do s = s + a[((i - 1) % p) + 1] end
	return s
end
return run(5000) or 0`, true},
		// --- Stage 2: dense TArrFloat ---
		{"flt_sum_P7_exact_signed", `
local a = {}
local a0 = {1.0, -5.0, 3.0, -2.0, 7.0, 0.0, -1.0}
for k = 1, #a0 do a[k] = a0[k] end
local s = 0.0
for i = 1, 50000 do s = s + a[((i - 1) % 7) + 1] end
return s`, true},
		{"flt_sum_P8_mask_rev", `
local a = {}
local a0 = {2.0, -1.0, 4.0, -3.0, 6.0, -5.0, 8.0, -7.0}
for k = 1, #a0 do a[k] = a0[k] end
local s = 10.0
for i = 50000, 1, -1 do s = s + a[((i - 1) & 7) + 1] end
return s`, true},
		{"flt_sum_runtime_P13_stride3", `
local function run(a, p, n)
	local s = 0.0
	for i = 1, n, 3 do s = s + a[((i - 1) % p) + 1] end
	return s
end
local a = {}
for i = 1, 16 do a[i] = (i % 2 == 0) and (i * 1.0) or (-i * 1.0) end
return run(a, 13, 50000)`, true},
		{"flt_min_P7_nonpow2", `
local a = {}
local a0 = {3.5, -1.25, 9.75, -4.5, 2.0, 0.5, 7.125}
for k = 1, #a0 do a[k] = a0[k] end
local m = 100.0
for i = 1, 50000 do
	local idx = ((i - 1) % 7) + 1
	local v = a[idx]
	if v < m then m = v end
end
return m`, true},
		{"flt_max_P7_stride_neg2", `
local a = {}
local a0 = {3.5, -1.25, 9.75, -4.5, 2.0, 0.5, 7.125}
for k = 1, #a0 do a[k] = a0[k] end
local m = -100.0
for i = 50000, 1, -2 do
	local idx = ((i - 1) % 7) + 1
	local v = a[idx]
	if v > m then m = v end
end
return m`, true},
		{"flt_min_with_inf", `
local a = {}
local a0 = {1.5, math.huge, -math.huge, 2.5, 3.5}
for k = 1, #a0 do a[k] = a0[k] end
local m = 10.0
for i = 1, 5000 do
	local idx = ((i - 1) % 5) + 1
	local v = a[idx]
	if v < m then m = v end
end
return m`, true},
		{"flt_sum_neg_zero_arr_fallback", `
local a = {}
local a0 = {1.0, -0.0, 2.0, 3.0, 4.0}
for k = 1, #a0 do a[k] = a0[k] end
local s = 0.0
for i = 1, 5000 do s = s + a[((i - 1) % 5) + 1] end
return s`, true},
		{"flt_sum_neg_zero_acc_fallback", `
local a = {}
local a0 = {0.0, 0.0, 0.0, 0.0, 0.0}
for k = 1, #a0 do a[k] = a0[k] end
local s = -0.0
for i = 1, 5000 do s = s + a[((i - 1) % 5) + 1] end
return (1.0 / s < 0) and "-0" or "+0"`, true},
		{"flt_min_nan_fallback", `
local nan = 0.0 / 0.0
local a = {}
local a0 = {1.0, nan, 2.0, -5.0, 3.0}
for k = 1, #a0 do a[k] = a0[k] end
local m = 10.0
for i = 1, 5000 do
	local idx = ((i - 1) % 5) + 1
	local v = a[idx]
	if v < m then m = v end
end
return m`, true},
		{"flt_min_neg_zero_fallback", `
local a = {}
local a0 = {1.0, -0.0, 0.0, 2.0, 3.0}
for k = 1, #a0 do a[k] = a0[k] end
local m = 0.0
for i = 1, 5000 do
	local idx = ((i - 1) % 5) + 1
	local v = a[idx]
	if v < m then m = v end
end
return (1.0 / m < 0) and "-0" or "+0"`, true},
		{"flt_max_neg_zero_le_ambiguity_fallback", `
local a = {}
local a0 = {0.0, -0.0, -1.0, -2.0, -3.0}
for k = 1, #a0 do a[k] = a0[k] end
local m = -0.0
for i = 1, 5000 do
	local idx = ((i - 1) % 5) + 1
	local v = a[idx]
	if v >= m then m = v end
end
return (1.0 / m < 0) and "-0" or "+0"`, true},
		// --- Stage 2: lut[src[...]] composition ---
		{"lut_int_strbyte_sum_P7", `
local s = "abcdefg!"
local sb = string.byte
local lut = {}
for i = 1, 128 do lut[i] = (i * 7) % 31 - 15 end
local acc = 0
for i = 1, 50000 do acc = acc + lut[sb(s, ((i - 1) % 7) + 1)] end
return acc`, true},
		{"lut_int_strbyte_xor_P5_rev", `
local s = "HelloWorld"
local sb = string.byte
local lut = {}
for i = 1, 128 do lut[i] = i * 3 + 5 end
local acc = 42
for i = 50000, 1, -1 do acc = acc ~ lut[sb(s, ((i - 1) % 5) + 1)] end
return acc`, true},
		{"lut_int_strbyte_flt_sum_neg_P7", `
local s = "abcdefg"
local sb = string.byte
local lut = {}
for i = 1, 128 do lut[i] = (i % 2 == 0) and -i or i end
local acc = 0.0
for i = 1, 50000 do acc = acc + lut[sb(s, ((i - 1) % 7) + 1)] end
return acc`, true},
		{"lut_int_arr_sum_P11_stride3", `
local src, lut = {}, {}
local s0 = {2, 5, 1, 4, 3, 6, 2, 1, 5, 3, 4}
local l0 = {10, -20, 30, -40, 50, -60}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
local acc = 0
for i = 1, 50000, 3 do acc = acc + lut[src[((i - 1) % 11) + 1]] end
return acc`, true},
		{"lut_int_arr_min_P7", `
local src, lut = {}, {}
local s0 = {2, 5, 1, 4, 3, 6, 2}
local l0 = {10, -20, 30, -40, 50, -60}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
local m = 999
for i = 1, 50000 do
	local idx = ((i - 1) % 7) + 1
	local v = lut[src[idx]]
	if v < m then m = v end
end
return m`, true},
		{"lut_flt_arr_sum_exact_P7", `
local src, lut = {}, {}
local s0 = {2, 5, 1, 4, 3, 6, 2}
local l0 = {10.0, -20.0, 30.0, -40.0, 50.0, -60.0}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
local acc = 0.0
for i = 1, 50000 do acc = acc + lut[src[((i - 1) % 7) + 1]] end
return acc`, true},
		{"lut_flt_strbyte_min_P7", `
local s = "abcdefg"
local sb = string.byte
local lut = {}
for i = 1, 128 do lut[i] = i * 0.5 - 50.0 end
local m = 999.0
for i = 1, 50000 do
	local idx = ((i - 1) % 7) + 1
	local k = sb(s, idx)
	local v = lut[k]
	if v < m then m = v end
end
return m`, true},
		{"lut_oob_key_fallback", `
local src, lut = {}, {}
local s0 = {1, 2, 0, 1, 2}
local l0 = {10, 20, 30}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
local acc = 0
for i = 1, 5000 do
	local v = lut[src[((i - 1) % 5) + 1]]
	acc = acc + (v or 0)
end
return acc`, false},
		{"lut_metatable_fallback", `
local src = {}
local s0 = {1, 2, 9, 1, 2}
for k = 1, #s0 do src[k] = s0[k] end
local lut = setmetatable({10, 20}, {__index = function() return 7 end})
local acc = 0
for i = 1, 5000 do acc = acc + lut[src[((i - 1) % 5) + 1]] end
return acc`, true},
		{"lut_flt_decimal_fallback", `
local src, lut = {}, {}
local s0 = {1, 2, 3, 1, 2}
local l0 = {0.1, 0.2, 0.3}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
local acc = 0.0
for i = 1, 5000 do acc = acc + lut[src[((i - 1) % 5) + 1]] end
return acc`, true},
		{"lut_self_alias_arr_sum_P5", `
local a = {}
local a0 = {2, 3, 4, 5, 1}
for k = 1, #a0 do a[k] = a0[k] end
local acc = 0
for i = 1, 50000 do acc = acc + a[a[((i - 1) % 5) + 1]] end
return acc`, true},
		{"lut_runtime_P13_arr_max", `
local function run(src, lut, p, n)
	local m = -999
	for i = 1, n do
		local idx = ((i - 1) % p) + 1
		local v = lut[src[idx]]
		if v > m then m = v end
	end
	return m
end
local src, lut = {}, {}
local s0 = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4}
local l0 = {5, 11, -3, 29, 7, 17}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
return run(src, lut, 13, 50000)`, true},
		// --- Stage 3: 2-sequence pointwise composition f(seq1(i), seq2(i)) with lcm(P1, P2) ---
		{"seq2_add_coprime_P3_P5", `
local a, b = {}, {}
local a0, b0 = {3, -7, 11}, {2, 5, -1, 8, -4}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 50000 do
	s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_sub_shared_P6_P10", `
local a, b = {}, {}
local a0, b0 = {10, -3, 7, 2, -9, 4}, {1, 8, -5, 3, 6, -2, 11, -4, 0, 5}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 50000 do
	s = s + (a[((i - 1) % 6) + 1] - b[((i - 1) % 10) + 1])
end
return s`, true},
		{"seq2_sub_order_rev_P6_P10", `
local a, b = {}, {}
local a0, b0 = {10, -3, 7, 2, -9, 4}, {1, 8, -5, 3, 6, -2, 11, -4, 0, 5}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 50000 do
	s = s + (b[((i - 1) % 10) + 1] - a[((i - 1) % 6) + 1])
end
return s`, true},
		{"seq2_mul_P3_P5_stride3", `
local a, b = {}, {}
local a0, b0 = {2, -3, 5}, {7, -11, 13, -17, 19}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 50000, 3 do
	s = s + (a[((i - 1) % 3) + 1] * b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_xor_arr_xor_P5_P7", `
local a, b = {}, {}
local a0, b0 = {3, 17, 29, 41, 53}, {7, 13, 23, 37, 47, 59, 71}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local x = 1234
for i = 1, 50001 do
	x = x ~ (a[((i - 1) % 5) + 1] ~ b[((i - 1) % 7) + 1])
end
return x`, true},
		{"seq2_and_sum_P4_P6_rev", `
local a, b = {}, {}
local a0, b0 = {0xFF, 0x0F, 0xF0, 0x55}, {0x33, 0x77, 0xAA, 0xCC, 0x1E, 0xE1}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 50000, 1, -1 do
	s = s + (a[((i - 1) & 3) + 1] & b[((i - 1) % 6) + 1])
end
return s`, true},
		{"seq2_or_xor_P3_P4_negstride2", `
local a, b = {}, {}
local a0, b0 = {1, 4, 16}, {2, 8, 32, 64}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local x = 0
for i = 50000, 1, -2 do
	x = x ~ (a[((i - 1) % 3) + 1] | b[((i - 1) & 3) + 1])
end
return x`, true},
		{"seq2_str_str_add_P3_P5", `
local s1, s2 = "AbC!", "12345!"
local sb = string.byte
local acc = 0
for i = 1, 50000 do
	acc = acc + (sb(s1, ((i - 1) % 3) + 1) + sb(s2, ((i - 1) % 5) + 1))
end
return acc`, true},
		{"seq2_arr_str_xor_P5_P7", `
local a = {}
local a0 = {11, 22, 33, 44, 55}
for k = 1, #a0 do a[k] = a0[k] end
local s = "MoeLua!"
local sb = string.byte
local x = 77
for i = 1, 50001 do
	x = x ~ (a[((i - 1) % 5) + 1] ~ sb(s, ((i - 1) % 7) + 1))
end
return x`, true},
		{"seq2_str_arr_sub_P5_P3", `
local s = "zYxWv!"
local sb = string.byte
local b = {}
local b0 = {10, 20, 30}
for k = 1, #b0 do b[k] = b0[k] end
local acc = 0
for i = 1, 50000 do
	acc = acc + (sb(s, ((i - 1) % 5) + 1) - b[((i - 1) % 3) + 1])
end
return acc`, true},
		{"seq2_min_P3_P5_if", `
local a, b = {}, {}
local a0, b0 = {10, -5, 7}, {3, 12, -8, 1, 6}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local m = 9999
for i = 1, 50000 do
	local idx1 = ((i - 1) % 3) + 1
	local idx2 = ((i - 1) % 5) + 1
	local v = a[idx1] - b[idx2]
	if v < m then m = v end
end
return m`, true},
		{"seq2_max_P6_P10_if", `
local a, b = {}, {}
local a0, b0 = {2, -4, 6, -8, 10, -12}, {1, 3, -5, 7, -9, 11, -13, 15, -17, 19}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local m = -9999
for i = 1, 50000 do
	local idx1 = ((i - 1) % 6) + 1
	local idx2 = ((i - 1) % 10) + 1
	local v = a[idx1] + b[idx2]
	if v > m then m = v end
end
return m`, true},
		{"seq2_offsets_bases_P3_P5", `
local a, b = {}, {}
local a0, b0 = {99, 1, 2, 3, 99}, {88, 77, 4, 5, 6, 7, 8}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 50000 do
	s = s + (a[((i + 2) % 3) + 2] + b[((i - 4) % 5) + 3])
end
return s`, true},
		{"seq2_runtime_coprime_P7_P9", `
local function run(a, b, p1, p2, n)
	local s = 0
	for i = 1, n do
		s = s + (a[((i - 1) % p1) + 1] * b[((i - 1) % p2) + 1])
	end
	return s
end
local a, b = {}, {}
for i = 1, 16 do a[i] = i - 8; b[i] = (i * 3) - 20 end
return run(a, b, 7, 9, 50000)`, true},
		{"seq2_runtime_shared_P6_P10", `
local function run(a, b, p1, p2, n)
	local s = 0
	for i = 1, n do
		s = s + (a[((i - 1) % p1) + 1] - b[((i - 1) % p2) + 1])
	end
	return s
end
local a, b = {}, {}
for i = 1, 16 do a[i] = i * 5 - 30; b[i] = (i * 2) - 10 end
return run(a, b, 6, 10, 50000)`, true},
		{"seq2_mixed_const_runtime_P4_P7", `
local function run(a, b, p2, n)
	local s = 0
	for i = 1, n do
		s = s + (a[((i - 1) & 3) + 1] + b[((i - 1) % p2) + 1])
	end
	return s
end
local a, b = {}, {}
for i = 1, 16 do a[i] = i * 7; b[i] = i * -3 end
return run(a, b, 7, 50000)`, true},
		{"seq2_float_sum_exact_P3_P5", `
local a, b = {}, {}
local a0, b0 = {1, -2, 3}, {4, -5, 6, -7, 2}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0.0
for i = 1, 50000 do
	s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_float_sum_negzero_fallback", `
local a, b = {}, {}
local a0, b0 = {0, 0, 0}, {0, 0, 0, 0, 0}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = -0.0
for i = 1, 5000 do
	s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1])
end
return (1.0 / s < 0) and "-0" or "+0"`, true},
		{"seq2_float_sum_mul_ovf_fallback", `
local a, b = {}, {}
local a0, b0 = {math.mininteger, 1, 2}, {-1, 1, 1, 1, 1}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0.0
for i = 1, 5000 do
	s = s + (a[((i - 1) % 3) + 1] * b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_float_sum_add_ovf_fallback", `
local a, b = {}, {}
local a0, b0 = {math.maxinteger, 0, 0}, {1, 0, 0, 0, 0}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0.0
for i = 1, 5000 do
	s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_wraparound_seq1_nonpow2_fallback", `
local a, b = {}, {}
local a0, b0 = {1, 2, 3}, {10, 20, 30, 40}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
local lo = math.maxinteger - 5000
local hi = math.maxinteger
for i = lo, hi do
	s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) & 3) + 1])
end
return s`, true},
		{"seq2_wraparound_seq2_nonpow2_fallback", `
local a, b = {}, {}
local a0, b0 = {1, 2, 3, 4}, {10, 20, 30, 40, 50}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
local lo = math.mininteger
local hi = math.mininteger + 5000
for i = lo, hi do
	s = s + (a[((i - 1) & 3) + 1] + b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_wraparound_both_pow2_exact", `
local a, b = {}, {}
local a0, b0 = {1, 2, 3, 4}, {10, 20, 30, 40, 50, 60, 70, 80}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
local lo = math.maxinteger - 5000
local hi = math.maxinteger
for i = lo, hi do
	s = s + (a[((i - 1) & 3) + 1] + b[((i - 1) & 7) + 1])
end
return s`, true},
		{"seq2_lcm_gt_4096_const_reject", `
local a, b = {}, {}
for i = 1, 65 do a[i] = i; b[i] = i * 2 end
local s = 0
for i = 1, 20000 do
	s = s + (a[((i - 1) % 64) + 1] + b[((i - 1) % 65) + 1])
end
return s`, false},
		{"seq2_lcm_gt_4096_runtime_fallback", `
local function run(a, b, p1, p2, n)
	local s = 0
	for i = 1, n do
		s = s + (a[((i - 1) % p1) + 1] + b[((i - 1) % p2) + 1])
	end
	return s
end
local a, b = {}, {}
for i = 1, 80 do a[i] = i; b[i] = i * 2 end
return run(a, b, 67, 71, 20000)`, true},
		{"seq2_neg_metatable_seq2", `
local a = {}
local a0 = {1, 2, 3}
for k = 1, #a0 do a[k] = a0[k] end
local b = setmetatable({10, 20}, {__index = function() return 9 end})
local s = 0
for i = 1, 5000 do
	s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1])
end
return s`, true},
		{"seq2_self_alias_sum_P3_P5", `
local a = {}
local a0 = {3, -1, 4, 1, -5, 9}
for k = 1, #a0 do a[k] = a0[k] end
local s = 0
for i = 1, 50000 do
	s = s + (a[((i - 1) % 3) + 1] + a[(i % 5) + 1])
end
return s`, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if strings.Contains(tc.name, "oob_fallback") {
				// Expected runtime error or nil index; skip parity harness.
				return
			}
			wantExec := tc.emit &&
				!strings.Contains(tc.name, "wraparound_nonpow2") &&
				!strings.Contains(tc.name, "nonpow2_fallback") &&
				!strings.Contains(tc.name, "neg_metatable") &&
				!strings.Contains(tc.name, "neg_decimal_float_arr") &&
				!strings.Contains(tc.name, "fallback") &&
				!strings.Contains(tc.name, "gt2p53_fallback") &&
				!strings.Contains(tc.name, "mininteger_float_fallback")
			r7CompareCase(t, tc.name, tc.src, tc.emit, wantExec)
		})
	}
}

func TestJITAlgR7SpeedupSmoke(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{"arr_sum_P7", `
local a = {}
for i = 1, 7 do a[i] = i * 3 + 1 end
local s = 0
for i = 1, 20000000 do s = s + a[((i - 1) % 7) + 1] end
return s`},
		{"arr_sum_runtime_P13", `
local function run(a, p, n)
	local s = 0
	for i = 1, n do s = s + a[((i - 1) % p) + 1] end
	return s
end
local a = {}
for i = 1, 16 do a[i] = i * 5 - 3 end
return run(a, 13, 20000000)`},
		{"arr_xor_P5", `
local a = {}
for i = 1, 5 do a[i] = i * 11 + 3 end
local x = 0
for i = 1, 20000000 do x = x ~ a[((i - 1) % 5) + 1] end
return x`},
		{"arr_min_P7", `
local a = {}
for i = 1, 7 do a[i] = (i * 19) % 41 - 20 end
local m = 999
for i = 1, 20000000 do
	local v = a[((i - 1) % 7) + 1]
	if v < m then m = v end
end
return m`},
		{"strbyte_xor_P7", `
local s = "PeriodicR7Test!"
local sb = string.byte
local x = 0
for i = 1, 20000000 do x = x ~ sb(s, ((i - 1) % 7) + 1) end
return x`},
		{"arr_flt_sum_P7", `
local a = {}
local a0 = {1.0, -5.0, 3.0, -2.0, 7.0, 0.0, -1.0}
for k = 1, #a0 do a[k] = a0[k] end
local s = 0.0
for i = 1, 20000000 do s = s + a[((i - 1) % 7) + 1] end
return s`},
		{"arr_flt_min_P7", `
local a = {}
local a0 = {3.5, -1.25, 9.75, -4.5, 2.0, 0.5, 7.125}
for k = 1, #a0 do a[k] = a0[k] end
local m = 100.0
for i = 1, 20000000 do
	local idx = ((i - 1) % 7) + 1
	local v = a[idx]
	if v < m then m = v end
end
return m`},
		{"lut_int_strbyte_sum_P7", `
local s = "abcdefg!"
local sb = string.byte
local lut = {}
for i = 1, 128 do lut[i] = (i * 7) % 31 - 15 end
local acc = 0
for i = 1, 20000000 do acc = acc + lut[sb(s, ((i - 1) % 7) + 1)] end
return acc`},
		{"lut_flt_arr_sum_P11", `
local src, lut = {}, {}
local s0 = {2, 5, 1, 4, 3, 6, 2, 1, 5, 3, 4}
local l0 = {10.0, -20.0, 30.0, -40.0, 50.0, -60.0}
for k = 1, #s0 do src[k] = s0[k] end
for k = 1, #l0 do lut[k] = l0[k] end
local acc = 0.0
for i = 1, 20000000 do acc = acc + lut[src[((i - 1) % 11) + 1]] end
return acc`},
		{"seq2_add_P3_P5", `
local a, b = {}, {}
local a0, b0 = {3, -7, 11}, {2, 5, -1, 8, -4}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 20000000 do s = s + (a[((i - 1) % 3) + 1] + b[((i - 1) % 5) + 1]) end
return s`},
		{"seq2_sub_P6_P10", `
local a, b = {}, {}
local a0, b0 = {10, -3, 7, 2, -9, 4}, {1, 8, -5, 3, 6, -2, 11, -4, 0, 5}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local s = 0
for i = 1, 20000000 do s = s + (a[((i - 1) % 6) + 1] - b[((i - 1) % 10) + 1]) end
return s`},
		{"seq2_mul_runtime_P7_P9", `
local function run(a, b, p1, p2, n)
	local s = 0
	for i = 1, n do s = s + (a[((i - 1) % p1) + 1] * b[((i - 1) % p2) + 1]) end
	return s
end
local a, b = {}, {}
for i = 1, 16 do a[i] = i - 8; b[i] = (i * 3) - 20 end
return run(a, b, 7, 9, 20000000)`},
		{"seq2_str_arr_xor_P5_P7", `
local s = "MoeLua!"
local sb = string.byte
local a = {}
local a0 = {11, 22, 33, 44, 55}
for k = 1, #a0 do a[k] = a0[k] end
local x = 77
for i = 1, 20000000 do x = x ~ (a[((i - 1) % 5) + 1] ~ sb(s, ((i - 1) % 7) + 1)) end
return x`},
		{"seq2_min_P3_P5", `
local a, b = {}, {}
local a0, b0 = {10, -5, 7}, {3, 12, -8, 1, 6}
for k = 1, #a0 do a[k] = a0[k] end
for k = 1, #b0 do b[k] = b0[k] end
local m = 9999
for i = 1, 20000000 do
	local idx1 = ((i - 1) % 3) + 1
	local idx2 = ((i - 1) % 5) + 1
	local v = a[idx1] - b[idx2]
	if v < m then m = v end
end
return m`},
	}
	for _, tc := range cases {
		var offDur, r7Dur time.Duration
		var offVal, r7Val string
		for _, mode := range []struct {
			name  string
			flags ir.AlgFlags
			dst   *time.Duration
			val   *string
		}{
			{"off", 0, &offDur, &offVal},
			{"r7", ir.AlgEnabled | ir.AlgR7PeriodicSeq | ir.AlgTrace, &r7Dur, &r7Val},
		} {
			s := NewTestState()
			s.SetJITEnabled(true)
			s.SetJITAlgFlags(mode.flags)
			cl, err := s.LoadChunk([]byte(tc.src), tc.name)
			if err != nil {
				s.Close()
				t.Fatal(err)
			}
			t0 := time.Now()
			res, err := s.Call(cl)
			*mode.dst = time.Since(t0)
			if err != nil {
				s.Close()
				t.Fatal(err)
			}
			*mode.val = s.FormatValue(res[0])
			rep := s.JITAlgReport()
			s.Close()
			if mode.name == "r7" && (rep.R7.Emitted == 0 || rep.R7.Executed == 0) {
				t.Fatalf("%s expected R7 emitted & executed > 0, got %+v", tc.name, rep.R7)
			}
		}
		if offVal != r7Val {
			t.Fatalf("%s mismatch off=%s r7=%s", tc.name, offVal, r7Val)
		}
		sp := offDur.Seconds() / max(r7Dur.Seconds(), 1e-6)
		t.Logf("R7_BENCH %-22s off=%8.3fms  r7=%8.3fms  speedup=%.1fx", tc.name, offDur.Seconds()*1e3, r7Dur.Seconds()*1e3, sp)
	}
}

func TestJITAlgR7DyadicFloatSumParity(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		wantEmit bool
		wantExec bool
	}{
		{"modk_p7_half_dyadic", `
local a = {1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5}
local s = 0.0
for i = 1, 200000 do s = s + a[((i - 1) % 7) + 1] end
return s`, true, true},
		{"dyadic_mixed_signs_and_fractions", `
local a = {0.5, -0.25, 1.75, -0.125, 0.0625, 0.0, 1.0 / 65536.0}
local s = 0.25
for i = 1, 200000 do s = s + a[((i - 1) % 7) + 1] end
return s`, true, true},
		{"dyadic_multi_chunk_fractional_acc_carry", `
local a = {1.5, 2.25, -0.75}
local s = -1.5
for i = 1, 300000 do s = s + a[((i - 1) % 3) + 1] end
return s`, true, true},
		{"large_exact_integers_fallback_to_scale1", `
local a = {100000000000.0, 200000000000.0, -50000000000.0}
local s = 0.0
for i = 1, 30000 do s = s + a[((i - 1) % 3) + 1] end
return s`, true, true},
		{"non_dyadic_0_1_exact_ieee754_fallback", `
local a = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7}
local s = 0.0
for i = 1, 50000 do s = s + a[((i - 1) % 7) + 1] end
return s`, true, false},
		{"neg_zero_and_sub_2_16_fallback", `
local a = {-0.0, 0.5, 1.5}
local s = 0.0
for i = 1, 50000 do s = s + a[((i - 1) % 3) + 1] end
local b = {1.0 / 131072.0, 0.5, 1.5}
local t = 0.0
for i = 1, 50000 do t = t + b[((i - 1) % 3) + 1] end
return s + t`, true, false},
		{"nan_and_inf_fallback", `
local a = {1.5, 0.0 / 0.0, 2.5}
local s = 0.0
for i = 1, 50000 do s = s + a[((i - 1) % 3) + 1] end
local b = {1.5, 1.0 / 0.0, 2.5}
local u = 0.0
for i = 1, 50000 do u = u + b[((i - 1) % 3) + 1] end
return tostring(s) .. "|" .. tostring(u)`, true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r7CompareCase(t, tc.name, tc.src, tc.wantEmit, tc.wantExec)
		})
	}
}
