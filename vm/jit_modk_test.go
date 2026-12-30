//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"strings"
	"testing"
)

func TestJITModKFloorParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}

	cases := []struct {
		name string
		src  string
	}{
		{
			name: "tier1_const_modk_edge_matrix",
			src: `
local vals = { math.mininteger, math.mininteger + 1, -2147483648, -2147483647, -100, -4, -3, -2, -1, 0, 1, 2, 3, 4, 100, 2147483647, 2147483648, math.maxinteger - 1, math.maxinteger }
local function fmt(v) return math.type(v) .. ":" .. tostring(v) end
local function m1(x) return x % 1 end
local function m2(x) return x % 2 end
local function m3(x) return x % 3 end
local function m4(x) return x % 4 end
local function m7(x) return x % 7 end
local function m2147(x) return x % 2147483647 end
local function mpow31(x) return x % 2147483648 end
local function mpow62(x) return x % 4611686018427387904 end
local function mn1(x) return x % -1 end
local function mn3(x) return x % -3 end
local out = {}
for rep = 1, 20 do
  out = {}
  for _, v in ipairs(vals) do
    out[#out+1] = fmt(m1(v))
    out[#out+1] = fmt(m2(v))
    out[#out+1] = fmt(m3(v))
    out[#out+1] = fmt(m4(v))
    out[#out+1] = fmt(m7(v))
    out[#out+1] = fmt(m2147(v))
    out[#out+1] = fmt(mpow31(v))
    out[#out+1] = fmt(mpow62(v))
    out[#out+1] = fmt(mn1(v))
    out[#out+1] = fmt(mn3(v))
  end
end
return table.concat(out, ",")`,
		},
		{
			name: "tier2_loop_modk_pos_pow2_and_prime",
			src: `
local function run(n)
  local s1, s2, s3, s4, s5, s6 = 0, 0, 0, 0, 0, 0
  for i = -n, n do
    s1 = s1 + (i % 1)
    s2 = s2 + (i % 2)
    s3 = s3 + (i % 3)
    s4 = s4 + (i % 8)
    s5 = s5 + (i % 2147483647)
    s6 = s6 + (i % 4611686018427387904)
  end
  return s1 .. ":" .. s2 .. ":" .. s3 .. ":" .. s4 .. ":" .. s5 .. ":" .. s6
end
local r
for rep = 1, 30 do r = run(250) end
return r`,
		},
		{
			name: "tier2_loop_modk_int64_min_and_max",
			src: `
local function run(base)
  local s1, s2, s3, s4, s5 = 0, 0, 0, 0, 0
  for i = 0, 200 do
    local x = base + i
    s1 = s1 + (x % 1)
    s2 = s2 + (x % 2)
    s3 = s3 + (x % 3)
    s4 = s4 + (x % 2147483647)
    s5 = s5 + (x % 4611686018427387904)
  end
  return s1 .. ":" .. s2 .. ":" .. s3 .. ":" .. s4 .. ":" .. s5
end
local a = run(math.mininteger)
local b = run(math.maxinteger - 200)
local c = run(-100)
return a .. "|" .. b .. "|" .. c`,
		},
		{
			name: "tier1_float_modk_and_scimark_pow31",
			src: `
local function f1(x) return x % 2 end
local function f2(x) return x % 2147483648.0 end
local function rand_init(seed)
  local Rm = {}
  for i = 17, 1, -1 do
    seed = (seed * 9069) % (2^31)
    Rm[i] = seed
  end
  return Rm[1], Rm[17]
end
local out = {}
for rep = 1, 30 do
  out[1] = math.type(f1(5.5)) .. ":" .. tostring(f1(5.5))
  out[2] = math.type(f1(-5.5)) .. ":" .. tostring(f1(-5.5))
  out[3] = math.type(f1(5)) .. ":" .. tostring(f1(5))
  out[4] = math.type(f2(101010.0 * 9069)) .. ":" .. tostring(f2(101010.0 * 9069))
  local a, b = rand_init(101010)
  out[5] = math.type(a) .. ":" .. tostring(a) .. ":" .. math.type(b) .. ":" .. tostring(b)
end
return table.concat(out, "|")`,
		},
		{
			name: "modk_zero_divisor_error",
			src: `
local function m0(x) return x % 0 end
local ok1, e1 = pcall(m0, 5)
local ok2, e2 = pcall(m0, 5.5)
local ok3, e3 = pcall(function(x) return x % 0 end, 0)
return tostring(ok1) .. ":" .. tostring(e1 ~= nil) .. ":" .. tostring(ok2) .. ":" .. tostring(math.type(e2)) .. ":" .. tostring(e2 ~= e2) .. ":" .. tostring(ok3) .. ":" .. tostring(e3 ~= nil)`,
		},
		{
			name: "modk_zero_divisor_uncaught_errors",
			src: `
local function m0(x) return x % 0 end
for i = 1, 20 do m0(5) end
return "bad"`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, errOff := runLuaProgram(t, tc.src, false)
			on, errOn := runLuaProgram(t, tc.src, true)
			if tc.name == "modk_zero_divisor_uncaught_errors" {
				if errOff == nil || errOn == nil {
					t.Fatalf("expected error on mod by 0: errOff=%v errOn=%v", errOff, errOn)
				}
				if !strings.Contains(errOn.Error(), "n%0") && !strings.Contains(errOn.Error(), "modulo by zero") {
					t.Fatalf("unexpected error text: %v", errOn)
				}
				return
			}
			if errOff != nil {
				t.Fatalf("off failed: %v", errOff)
			}
			if errOn != nil {
				t.Fatalf("on failed: %v", errOn)
			}
			if off != on {
				t.Fatalf("JIT mismatch on %s:\n  off=%q\n  on =%q", tc.name, off, on)
			}
			if hasPUC {
				puc := runPUCLua(t, tc.src)
				if on != puc {
					t.Fatalf("PUC Lua 5.5.1 mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
				}
			}
		})
	}
}
