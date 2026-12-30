//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITTrack3PowKParity(t *testing.T) {
	src := `
local function fmt(v)
  if v ~= v then return "nan" end
  if v == 0.0 and 1.0 / v < 0 then return "-0" end
  return string.format("%.17g", v)
end
local function test_all(vals)
  local out = {}
  for _, x in ipairs(vals) do
    out[#out + 1] = fmt(x ^ 0) .. "," .. fmt(x ^ 1) .. "," .. fmt(x ^ 2) .. "," ..
                    fmt(x ^ 3) .. "," .. fmt(x ^ -1) .. "," .. fmt(x ^ 0.5) .. "," ..
                    fmt(x ^ 0.0) .. "," .. fmt(x ^ 2.0)
  end
  return table.concat(out, "|")
end
local vals = {
  0, 1, -1, 2, -2, 3, -3, 131072, -131072, 131073, -131073,
  0.0, -0.0, 0.5, -0.5, 1.1, -1.1, 2.5, math.huge, -math.huge, 0.0 / 0.0,
}
local last
for _ = 1, 50 do
  last = test_all(vals)
end
-- Also verify FFT-style a^2 loop matches bit-for-bit across Go and PUC Lua 5.5.1.
local s = 0.0
for i = 1, 2000 do
  local a = (i % 7) * 0.125 - 0.5
  s = s + 2.0 * (a ^ 2)
end
return last .. "#" .. fmt(s)`
	runLua3Way(t, "powk_parity", src)
	if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
		wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+src+"\nend)())").CombinedOutput()
		if err != nil {
			t.Fatalf("lua55 failed: %v\n%s", err, string(wantOut))
		}
		got, err := runLuaProgram(t, src, true)
		if err != nil {
			t.Fatalf("jit failed: %v", err)
		}
		if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
			t.Fatalf("PUC mismatch:\ngot:  %q\nwant: %q", strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
		}
	}
}
