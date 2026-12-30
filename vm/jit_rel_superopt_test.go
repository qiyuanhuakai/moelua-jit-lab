//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITRelSuperoptPUCParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}

	cases := []struct {
		name string
		src  string
	}{
		{"relational_bounds_and_neighbors", `
local a = {}
for i = 1, 256 do a[i] = i * 3 - 7 end
local s = 0
for i = 1, #a do
  if i > 1 then s = s + a[i-1] end
  if i < #a then s = s + a[i+1] end
  s = s + a[i]
end
return s`},
		{"div_mod_nonzero_and_overflow", `
local function f(n)
  local s = 0
  for i = 1, n do
    local d = (i & 7) + 1
    s = s + (i // d) + (i % d) + (i // 1) + (i // -1) + (i % 1) + (i % -1)
  end
  return s
end
local min = math.mininteger
local max = math.maxinteger
local w = (min // -1) .. "," .. (min % -1) .. "," .. (max * 2) .. "," .. (min * 2) .. "," .. ((max + 3) - 3)
return f(2000) .. ":" .. w`},
		{"int_algebraic_and_mask_folding", `
local function f(n, x0)
  local x = x0
  for i = 1, n do
    local y = ((x + 3) + 5) * 2
    y = ((y & 0xFF) & 0x0F) ~ 0
    y = (y | 0) + (y - y) + (y * 0) + (y * 1) + (-(-y)) + (~~y)
    x = (y + x * -1) + i
  end
  return x
end
return f(5000, 123) .. "," .. f(5000, math.mininteger) .. "," .. f(5000, math.maxinteger)`},
		{"ieee754_negzero_nan_inf_preserved", `
local function fmt(v)
  if v ~= v then return "NaN" end
  local b = string.pack(">d", v)
  return string.format("%02x%02x%02x%02x%02x%02x%02x%02x", string.byte(b, 1, 8))
end
local function run(x0)
  local x = x0
  local r1, r2, r3, r4, r5 = 0.0, 0.0, 0.0, 0.0, 0.0
  for i = 1, 500 do
    r1 = x + 0.0
    r2 = x * 0.0
    r3 = x - x
    r4 = x / 2.0
    r5 = -(-x)
  end
  return fmt(r1)..","..fmt(r2)..","..fmt(r3)..","..fmt(r4)..","..fmt(r5)
end
return run(-0.0) .. "|" .. run(0.0) .. "|" .. run(-1.0) .. "|" .. run(math.huge) .. "|" .. run(0.0/0.0)`},
		{"load_after_store_aliasing_safety", `
local function f(a, b, n)
  local s = 0
  for i = 1, n do
    a[i] = i * 2
    b[i] = i * 5 + 1
    s = s + a[i] + b[i]
  end
  return s
end
local t1, t2, t3 = {}, {}, {}
for i = 1, 200 do t1[i], t2[i], t3[i] = 0, 0, 0 end
return f(t1, t2, 200) .. "," .. f(t3, t3, 200)`},
		{"branch_eq_const_and_int_to_float", `
local function f(n)
  local s = 0
  local fs = 0.0
  for i = 1, n do
    local k = i & 3
    if k == 2 then
      s = s + k * 7 + (k << 1)
    else
      s = s + k
    end
    fs = fs + 1.0 / 4.0 + (2 / 4.0)
  end
  return s .. ":" .. string.format("%.6f", fs)
end
return f(5000)`},
		{"off_by_one_oob_and_shifts", `
local a = {}
for i = 1, 64 do a[i] = i end
local function f(n)
  local s = 0
  for i = 1, n do
    local idx = ((i - 1) & 63) + 1
    s = s + a[idx] + (i << 0) + (i >> 0) + (i << 64) + (i >> -64)
  end
  return s
end
return f(2000)`},
		{"periodic_stride2_mul_and_add_self", `
local a = {}
for i = 1, 2048 do
  a[i] = (i % 17 - 8) * 0.125
end
a[1] = -0.0
local function run_mul(n)
  local s = 0.0
  for i = 1, n do
    s = s + a[((i - 1) * 2) % 2048 + 1]
  end
  return s
end
local function run_add(n)
  local s = 0.0
  for i = 1, n do
    s = s + a[((i - 1) + (i - 1)) % 2048 + 1]
  end
  return s
end
local function fmt(v)
  if v ~= v then return "NaN" end
  local b = string.pack(">d", v)
  return string.format("%02x%02x%02x%02x%02x%02x%02x%02x", string.byte(b, 1, 8))
end
local r1 = fmt(run_mul(524288))
local r2 = fmt(run_add(524288))
-- Edge float values: -0.0 and NaN / Inf in stride-2 periodic array
local b = {}
for i = 1, 2048 do b[i] = 0.0 end
b[1] = -0.0
b[3] = math.huge
local function run_edge(arr, n)
  local s = -0.0
  for i = 1, n do
    s = s + arr[((i - 1) * 2) % 2048 + 1]
  end
  return fmt(s)
end
local r3 = run_edge(b, 1)
b[3] = 0.0 / 0.0
local r4 = run_edge(b, 4)
return r1 .. "|" .. r2 .. "|" .. r3 .. "|" .. r4`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, err := runLuaProgram(t, tc.src, false)
			if err != nil {
				t.Fatalf("off failed: %v", err)
			}
			on, err := runLuaProgram(t, tc.src, true)
			if err != nil {
				t.Fatalf("on failed: %v", err)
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
