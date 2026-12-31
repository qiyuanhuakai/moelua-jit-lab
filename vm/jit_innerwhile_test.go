//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITInnerWhileFallthroughAndFPNaNParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "mandelbrot_while_nested_flag",
			src: `
local function mandel(size)
  local sum, byte_acc, bit_num, y = 0, 0, 0, 0
  while y < size do
    local ci = (2.0 * y / size) - 1.0
    local x = 0
    while x < size do
      local zrzr, zizi, zi = 0.0, 0.0, 0.0
      local cr = (2.0 * x / size) - 1.5
      local z, not_done, escape = 0, true, 0
      while not_done and z < 50 do
        local zr = zrzr - zizi + cr
        zi = 2.0 * zr * zi + ci
        zrzr = zr * zr
        zizi = zi * zi
        if zrzr + zizi > 4.0 then
          not_done = false
          escape = 1
        end
        z = z + 1
      end
      byte_acc = (byte_acc << 1) + escape
      bit_num = bit_num + 1
      if bit_num == 8 then
        sum = sum ~ byte_acc
        byte_acc, bit_num = 0, 0
      elseif x == size - 1 then
        byte_acc = byte_acc << (8 - bit_num)
        sum = sum ~ byte_acc
        byte_acc, bit_num = 0, 0
      end
      x = x + 1
    end
    y = y + 1
  end
  return sum
end
return mandel(1) .. "," .. mandel(16) .. "," .. mandel(64)`,
		},
		{
			name: "bounded_nested_for_const_iters_and_break",
			src: `
local function run(N)
  local M, acc = 2.0 / N, 0
  for y = 0, N - 1 do
    local Ci = y * M - 1.0
    for x = 0, N - 1 do
      local Cr = x * M - 1.5
      local Zr, Zi, Zrq, Ziq = Cr, Ci, Cr * Cr, Ci * Ci
      local hit = 0
      for i = 1, 49 do
        Zi = Zr * Zi * 2.0 + Ci
        Zr = Zrq - Ziq + Cr
        Ziq = Zi * Zi
        Zrq = Zr * Zr
        if Zrq + Ziq > 4.0 then hit = 1; break end
      end
      acc = acc + hit
    end
  end
  return acc
end
return run(1) .. "," .. run(40) .. "," .. run(64)`,
		},
		{
			name: "fp_cmp_fallthrough_nan_all_conds",
			src: `
local nan = 0.0 / 0.0
local a = {1.0, 2.0, nan, 3.0, -0.0, 0.0}
local s_gt, s_ge, s_lt, s_le, s_eq, s_ne = 0, 0, 0, 0, 0, 0
for r = 1, 200 do
  for i = 1, #a do
    local x = a[i]
    if x > 1.5 then s_gt = s_gt + 1 else s_gt = s_gt + 100 end
    if x >= 2.0 then s_ge = s_ge + 1 else s_ge = s_ge + 100 end
    if x < 1.5 then s_lt = s_lt + 1 else s_lt = s_lt + 100 end
    if x <= 2.0 then s_le = s_le + 1 else s_le = s_le + 100 end
    if x == 0.0 then s_eq = s_eq + 1 else s_eq = s_eq + 100 end
    if x ~= 0.0 then s_ne = s_ne + 1 else s_ne = s_ne + 100 end
  end
end
return table.concat({s_gt, s_ge, s_lt, s_le, s_eq, s_ne}, ",")`,
		},
		{
			name: "mul2_signed_zero_nan_inf_and_bounded_flag_exit",
			src: `
local function check(n)
  local neg0, pos0, inf, ninf, nan = -0.0, 0.0, math.huge, -math.huge, 0.0 / 0.0
  local r1, r2, r3, r4, r5, acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0
  for outer = 1, n do
    local x, y, i, ok = neg0, pos0, 0, true
    while ok and i < 50 do
      x = neg0 * 2.0
      y = pos0 * 2.0
      if outer % 7 == 0 and i == 3 then
        ok = false
        acc = acc + 1
      end
      i = i + 1
    end
    r1 = x
    r2 = y
    r3 = 2.0 * inf
    r4 = ninf * 2.0
    r5 = nan * 2.0
    for k = 1, 10 do
      acc = acc + 0
    end
  end
  local s1 = (1.0 / r1 < 0) and "-0" or "+0"
  local s2 = (1.0 / r2 > 0) and "+0" or "-0"
  local s5 = (r5 ~= r5) and "nan" or "bad"
  return s1 .. "," .. s2 .. "," .. tostring(r3) .. "," .. tostring(r4) .. "," .. s5 .. "," .. acc
end
return check(50)`,
		},
		{
			name: "multi_backedge_binary_search_while",
			src: `
local a = {}
for i = 1, 256 do a[i] = i * i end
local sum = 0
for k = 1, 500 do
  local target = (k * 503) % 65000
  local low, high = 1, #a
  while low < high do
    local idx = (low + high) // 2
    if a[idx] < target then low = idx + 1 else high = idx end
  end
  sum = sum + low
end
-- Also standalone multi-backedge while loop with if/else
local lo, hi = 1, #a
while lo < hi do
  local mid = (lo + hi) // 2
  if a[mid] < 12345 then lo = mid + 1 else hi = mid end
end
return sum .. "," .. lo`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			runLua3Way(t, tc.name, tc.src)
			if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
				wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+tc.src+"\nend)())").CombinedOutput()
				if err != nil {
					t.Fatalf("%s lua55 failed: %v\n%s", tc.name, err, string(wantOut))
				}
				got, err := runLuaProgram(t, tc.src, true)
				if err != nil {
					t.Fatalf("%s jit failed: %v", tc.name, err)
				}
				if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
					t.Fatalf("%s PUC mismatch:\ngot:  %q\nwant: %q", tc.name, strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
				}
			}
		})
	}
}
