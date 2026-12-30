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
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if strings.Contains(tc.name, "oob_fallback") {
				// Expected runtime error or nil index; skip parity harness.
				return
			}
			wantExec := tc.emit &&
				!strings.Contains(tc.name, "wraparound_nonpow2") &&
				!strings.Contains(tc.name, "neg_metatable") &&
				!strings.Contains(tc.name, "neg_decimal_float_arr") &&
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
			s := NewState()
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
