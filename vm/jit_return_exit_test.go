//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITReturnExitAndFannkuchParity(t *testing.T) {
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
			name: "return0_early_exit",
			src: `
local function f(a, n, target)
  for i = 1, n do
    if a[i] == target then return end
  end
  return 99
end
local a = {}
for i = 1, 50 do a[i] = i end
local out = {}
for r = 1, 40 do
  local v1 = f(a, 50, 25)
  out[1] = tostring(v1)
  local v2 = f(a, 50, 999)
  out[2] = tostring(v2)
end
return out[1] .. ":" .. out[2]`,
		},
		{
			name: "return1_index_and_computed",
			src: `
local function find(a, n, target)
  for i = 1, n do
    if a[i] == target then return i end
  end
  return -1
end
local function acc(n, stop)
  local s = 0
  for i = 1, n do
    s = s + i
    if i == stop then return s end
  end
  return s
end
local a = {}
for i = 1, 100 do a[i] = i * 3 end
local out = {}
for r = 1, 40 do
  out[1] = find(a, 100, 123)
  out[2] = find(a, 100, 7)
  out[3] = acc(100, 37)
  out[4] = acc(10, 50)
end
return table.concat(out, ":")`,
		},
		{
			name: "return_multi_values_int_and_float",
			src: `
local function f(n, stop)
  local s = 0
  local m = 0.5
  for i = 1, n do
    s = s + i
    m = m + 1.5
    if i == stop then return s, m, i end
  end
  return s, m, -1
end
local out = {}
for r = 1, 40 do
  local a, b, c = f(100, 17)
  out[1] = math.type(a) .. ":" .. a .. ":" .. math.type(b) .. ":" .. b .. ":" .. c
  local d, e, g = f(10, 99)
  out[2] = d .. ":" .. e .. ":" .. g
end
return out[1] .. "|" .. out[2]`,
		},
		{
			name: "return_closes_open_upvalue",
			src: `
local function outer(n, stop)
  local x = 10
  local getter = function() return x end
  for i = 1, n do
    x = x + i
    if i == stop then return getter, x end
  end
  return getter, x
end
local out = {}
for r = 1, 40 do
  local g, v = outer(50, 12)
  out[1] = g() .. ":" .. v
  local g2, v2 = outer(10, 99)
  out[2] = g2() .. ":" .. v2
end
return out[1] .. "|" .. out[2]`,
		},
		{
			name: "repeat_until_break_and_return",
			src: `
local function f(n, stop, brk)
  local i = 0
  local s = 0
  repeat
    i = i + 1
    s = s + i
    if i == stop then return s, i end
    if i == brk then break end
  until i >= n
  return -s, i
end
local out = {}
for r = 1, 40 do
  local a, b = f(100, 23, 50)
  out[1] = a .. ":" .. b
  local c, d = f(100, 80, 19)
  out[2] = c .. ":" .. d
  local e, g = f(10, 99, 99)
  out[3] = e .. ":" .. g
end
return table.concat(out, "|")`,
		},
		{
			name: "fannkuchredux_n4_to_n8",
			src: `
local function fannkuch(n)
  local p, q, s, sign, maxflips, sum = {}, {}, {}, 1, 0, 0
  for i=1,n do p[i] = i; q[i] = i; s[i] = i end
  repeat
    local q1 = p[1]
    if q1 ~= 1 then
      for i=2,n do q[i] = p[i] end
      local flips = 1
      repeat
        local qq = q[q1]
        if qq == 1 then
          sum = sum + sign*flips
          if flips > maxflips then maxflips = flips end
          break
        end
        q[q1] = q1
        if q1 >= 4 then
          local i, j = 2, q1 - 1
          repeat q[i], q[j] = q[j], q[i]; i = i + 1; j = j - 1; until i >= j
        end
        q1 = qq; flips = flips + 1
      until false
    end
    if sign == 1 then
      p[2], p[1] = p[1], p[2]; sign = -1
    else
      p[2], p[3] = p[3], p[2]; sign = 1
      for i=3,n do
        local sx = s[i]
        if sx ~= 1 then s[i] = sx-1; break end
        if i == n then return sum, maxflips end
        s[i] = i
        local t = p[1]; for j=1,i do p[j] = p[j+1] end; p[i+1] = t
      end
    end
  until false
end
local parts = {}
for n = 4, 8 do
  local sum, flips = fannkuch(n)
  parts[#parts+1] = n .. ":" .. tostring(sum) .. ":" .. tostring(flips)
end
return table.concat(parts, ",")`,
		},
		{
			name: "precise_deopt_gettable_mid_nest_oob",
			src: `
local function run(n, badIter)
  local p, q, s, sign, maxflips, sum = {}, {}, {}, 1, 0, 0
  for i=1,n do p[i] = i; q[i] = i; s[i] = i end
  setmetatable(q, { __index = function(t, k) return 1 end })
  local iter = 0
  repeat
    iter = iter + 1
    local q1 = p[1]
    if iter == badIter then q1 = n + 5 end
    if q1 ~= 1 then
      for i=2,n do q[i] = p[i] end
      local flips = 1
      repeat
        local qq = q[q1]
        if qq == 1 then
          sum = sum + sign*flips
          if flips > maxflips then maxflips = flips end
          break
        end
        q[q1] = q1
        if q1 >= 4 then
          local i, j = 2, q1 - 1
          repeat q[i], q[j] = q[j], q[i]; i = i + 1; j = j - 1; until i >= j
        end
        q1 = qq; flips = flips + 1
      until false
    end
    if sign == 1 then
      p[2], p[1] = p[1], p[2]; sign = -1
    else
      p[2], p[3] = p[3], p[2]; sign = 1
      for i=3,n do
        local sx = s[i]
        if sx ~= 1 then s[i] = sx-1; break end
        if i == n then return sum, maxflips, p[1], p[2] end
        s[i] = i
        local t = p[1]; for j=1,i do p[j] = p[j+1] end; p[i+1] = t
      end
    end
  until false
end
local parts = {}
for _, b in ipairs({0, 50, 200, 9999}) do
  local a, m, p1, p2 = run(6, b)
  parts[#parts+1] = b .. ":" .. a .. ":" .. m .. ":" .. p1 .. ":" .. p2
end
return table.concat(parts, "|")`,
		},
		{
			name: "precise_deopt_inner_copy_and_rotate_sizes",
			src: `
local function test_sz(n)
  local p, q, s = {}, {}, {}
  for i=1,n do p[i] = i; q[i] = 0; s[i] = i end
  local sign, acc = 1, 0
  local iter = 0
  repeat
    iter = iter + 1
    if iter > 200 then return acc, p[1], q[n] end
    for i=2,n do q[i] = p[i] end
    if n >= 4 then
      local i, j = 2, n - 1
      repeat q[i], q[j] = q[j], q[i]; i = i + 1; j = j - 1; until i >= j
    end
    acc = acc + q[n] + sign * p[1]
    if sign == 1 then
      if n >= 2 then p[2], p[1] = p[1], p[2] end
      sign = -1
    else
      if n >= 3 then p[2], p[3] = p[3], p[2] end
      sign = 1
      for i=3,n do
        local sx = s[i]
        if sx ~= 1 then s[i] = sx-1; break end
        if i == n then return acc, p[1], q[n] end
        s[i] = i
        local t = p[1]; for j=1,i do p[j] = p[j+1] end; p[i+1] = t
      end
    end
  until false
end
local parts = {}
for _, n in ipairs({3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) do
  local a, p1, qn = test_sz(n)
  parts[#parts+1] = n .. ":" .. a .. ":" .. p1 .. ":" .. qn
end
return table.concat(parts, "|")`,
		},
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
