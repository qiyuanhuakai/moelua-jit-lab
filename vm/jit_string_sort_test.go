//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"
)

func TestSortFastPathPUCParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{"int_pure_asc_desc", `
local function check(cmp)
  local a = {}
  local x = 42
  for i = 1, 2000 do
    x = (x * 16807) % 2147483647
    a[i] = x - 1073741824
  end
  a[10] = math.maxinteger
  a[20] = math.mininteger
  a[30] = a[10]
  a[40] = a[20]
  table.sort(a, cmp)
  local h = 0
  for i = 1, #a do
    h = (h * 131 + a[i] + i) & 0xFFFFFFFFFFFF
  end
  return h
end
local r1 = check(function(x, y) return x < y end)
local r2 = check(function(x, y) return x > y end)
local r3 = check(function(x, y) return y < x end)
local r4 = check(function(x, y) return y > x end)
return r1..","..r2..","..r3..","..r4`},
		{"float_radix_pure_asc_desc", `
local function make()
  local a, x = {}, 42
  for i = 1, 2000 do
    x = (x * 16807) % 2147483647
    a[i] = (x / 2147483647) - 0.5
  end
  a[1] = math.huge
  a[2] = -math.huge
  a[3] = 0.0
  a[4] = -0.0
  a[5] = 1e-300
  a[6] = -1e-300
  a[7] = 1e300
  a[8] = -1e300
  return a
end
local function okOrder(a, desc)
  for i = 2, #a do
    if desc then
      if a[i-1] < a[i] then return false end
    else
      if a[i-1] > a[i] then return false end
    end
  end
  return true
end
local a1 = make(); table.sort(a1)
local a2 = make(); table.sort(a2, function(x, y) return x < y end)
local a3 = make(); table.sort(a3, function(x, y) return x > y end)
local a4 = make(); table.sort(a4, function(x, y) return y < x end)
local a5 = make(); table.sort(a5, function(x, y) return y > x end)
return tostring(okOrder(a1,false))..","..tostring(okOrder(a2,false))..","..tostring(okOrder(a3,true))..","..tostring(okOrder(a4,true))..","..tostring(okOrder(a5,true))..","..tostring(a1[1])..","..tostring(a1[#a1])..","..tostring(a3[1])..","..tostring(a3[#a3])`},
		{"small_and_dups", `
local a = {}
table.sort(a, function(x, y) return x > y end)
local b = {7}
table.sort(b, function(x, y) return x > y end)
local c = {5, 5, 5, 5, 5}
table.sort(c, function(x, y) return x > y end)
local d = {3, 1, 4, 1, 5, 9, 2, 6}
table.sort(d, function(x, y) return x > y end)
return #a..","..b[1]..","..table.concat(c,":")..","..table.concat(d,":")`},
		{"reject_le_and_negated_lt", `
local a = {}
for i = 1, 50 do a[i] = 1 end
local ok1 = pcall(table.sort, a, function(x, y) return x <= y end)
local b = {}
for i = 1, 50 do b[i] = 1 end
local ok2 = pcall(table.sort, b, function(x, y) return not (x < y) end)
local c = {3, 1, 2}
local ok3 = pcall(table.sort, c, function(x, y) return x < 2 end)
return tostring(ok1)..","..tostring(ok2)..","..tostring(ok3)`},
		{"side_effect_and_mutate_mid_sort", `
local a = {}
for i = 1, 200 do a[i] = (i * 37) % 101 end
local cnt = 0
table.sort(a, function(x, y) cnt = cnt + 1; return y < x end)
local sorted = true
for i = 2, #a do if a[i-1] < a[i] then sorted = false end end

local m = {10, 2, 8, 4, 6, 1, 9, 3, 7, 5}
local fired = false
table.sort(m, function(x, y)
  if not fired then
    fired = true
    m[1] = "str"
    pcall(function() setmetatable(m, {}) end)
  end
  return tostring(x) < tostring(y)
end)
return tostring(sorted)..","..tostring(cnt > 0)..","..tostring(fired)`},
		{"hook_preserved_on_pure_cmp", `
local hits = 0
local a = {}
for i = 1, 300 do a[i] = (i * 97) % 251 end
debug.sethook(function() hits = hits + 1 end, "c")
table.sort(a, function(x, y) return x > y end)
debug.sethook()
local ok = true
for i = 2, #a do if a[i-1] < a[i] then ok = false end end
return tostring(ok)..":"..(hits > 0 and "ok" or "miss")`},
		{"float_nan_falls_back_safely", `
local a = {1.0, 0/0, 2.0, -1.0}
local ok = pcall(table.sort, a, function(x, y) return x > y end)
return type(ok)`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			on, _ := runWithAlgFlags(t, tc.src, true, 0)
			puc := runPUCLua(t, tc.src)
			if off != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
			}
		})
	}
}
