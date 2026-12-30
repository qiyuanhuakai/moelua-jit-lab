//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITStringCharUnpackFastPathParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "dense_int_char_unpack_sizes",
			src: `
local char, unpack = string.char, table.unpack
local buf = {}
for i = 1, 2100 do buf[i] = (i * 37) & 255 end
local acc = {}
for r = 1, 40 do
  acc[#acc + 1] = #char(unpack(buf, 1, 0))
  acc[#acc + 1] = char(unpack(buf, 1, 1))
  acc[#acc + 1] = char(unpack(buf, 1, 25))
  acc[#acc + 1] = char(unpack(buf, 1, 256))
  acc[#acc + 1] = #char(unpack(buf, 1, 2074))
  acc[#acc + 1] = char(unpack(buf, 10, 14))
  acc[#acc + 1] = char(unpack(buf))
end
local out = {}
for i = 1, 10 do
  local s = acc[i]
  if type(s) == "string" then
    local h = 0
    for k = 1, #s do h = (h * 31 + string.byte(s, k)) & 0x7fffffff end
    out[#out + 1] = #s .. ":" .. h
  else
    out[#out + 1] = tostring(s)
  end
end
return table.concat(out, ",")`,
		},
		{
			name: "generic_and_float_and_errors_and_meta",
			src: `
local char, unpack = string.char, table.unpack
local g = {65, 66.0, 67, "x"}
local ok1, r1 = pcall(function() return char(unpack(g, 1, 3)) end)
local g2 = {65, 66.5, 67}
local ok2, r2 = pcall(function() return char(unpack(g2, 1, 3)) end)
local g3 = {65, 256, 67}
local ok3, r3 = pcall(function() return char(unpack(g3, 1, 3)) end)
local g4 = {65, -1, 67}
local ok4, r4 = pcall(function() return char(unpack(g4, 1, 3)) end)
local mt = setmetatable({65, 66}, {__index = function(_, k) return 64 + k end, __len = function() return 4 end})
local r5 = char(unpack(mt, 1, 4))
local s6 = ""
for r = 1, 30 do s6 = char(unpack(mt)) end
local f = {1.5, 2.5, 3.5}
local function sum3(a, b, c) return a + b + c end
local s7 = 0.0
for r = 1, 30 do s7 = s7 + sum3(unpack(f, 1, 3)) end
local s8 = ""
for r = 1, 30 do s8 = char(65, 66, 67, 68, 69) end
return table.concat({tostring(ok1), tostring(r1), tostring(ok2), tostring(ok3), tostring(ok4), r5, s6, string.format("%.1f", s7), s8}, ",")`,
		},
		{
			name: "runtime_replacement_and_p_eq_0",
			src: `
local char, unpack = string.char, table.unpack
local buf = {72, 73}
local res = {}
for i = 1, 30 do
  if i == 15 then
    char = function(...) return "REP:" .. select("#", ...) end
  end
  local p = (i % 3 == 0) and 0 or 2
  res[#res + 1] = char(unpack(buf, 1, p))
end
return table.concat(res, "|")`,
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
