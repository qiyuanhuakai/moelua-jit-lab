//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITBranchlessSelectFloatAndCmpFusionParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "float_select_nan_signed_zero_all_conds",
			src: `
local nan = 0.0 / 0.0
local a = { -2.5, -0.0, 0.0, 1.5, nan, math.huge, -math.huge, 2.5 }
local function run(arr)
  local s_lt, s_le, s_gt, s_ge, s_eq, s_ne = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
  local c_lt, c_le, c_gt, c_ge = 0, 0, 0, 0
  local neg0_seen = 0
  for r = 1, 200 do
    for i = 1, #arr do
      local x = arr[i]
      local v = x
      if x < 0.0 then v = x + 10.0 end
      if v == v then s_lt = s_lt + v end
      local v2 = 1.0
      if x <= 0.0 then v2 = -0.0 else v2 = 2.0 end
      if 1.0 / v2 < 0 then neg0_seen = neg0_seen + 1 end
      s_le = s_le + v2
      local v3 = 3.0
      if x > 1.0 then v3 = 7.0 end
      s_gt = s_gt + v3
      local v4 = 4.0
      if x >= 1.5 then v4 = 8.0 end
      s_ge = s_ge + v4
      local v5 = 1.0
      if x == 0.0 then v5 = 5.0 end
      s_eq = s_eq + v5
      local v6 = 1.0
      if x ~= 0.0 then v6 = 6.0 end
      s_ne = s_ne + v6
      if x < 1.5 then c_lt = c_lt + 1 end
      if x <= 1.5 then c_le = c_le + 1 end
      if x > 1.5 then c_gt = c_gt + 1 end
      if x >= 1.5 then c_ge = c_ge + 1 end
    end
  end
  local s_lt_str = (s_lt ~= s_lt) and "nan" or string.format("%.12g", s_lt)
  return string.format("%s,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d,%d,%d,%d",
    s_lt_str, s_le, s_gt, s_ge, s_eq, s_ne, c_lt, c_le, c_gt, c_ge, neg0_seen)
end
return run(a)`,
		},
		{
			name: "lagged_fib_float_array_mc_parity",
			src: `
local Rm, Rj = {}, 1
local seed = 101009
for i = 1, 17 do Rm[i] = 0 end
for i = 17, 1, -1 do
  seed = (seed * 9069) % (2^31)
  Rm[i] = seed
end
local function rand()
  local j, m = Rj, Rm
  local h = j - 5
  if h < 1 then h = h + 17 end
  local k = m[h] - m[j]
  if k < 0 then k = k + 2147483647 end
  m[j] = k
  if j < 17 then Rj = j + 1 else Rj = 1 end
  return k * (1.0 / 2147483647.0)
end
local function mc(n)
  local under = 0
  local r = rand
  for i = 1, n do
    local x = r()
    local y = r()
    if x * x + y * y <= 1.0 then under = under + 1 end
  end
  return under
end
local a = mc(5000)
local b = mc(20000)
return a .. "," .. b .. "," .. Rj`,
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
