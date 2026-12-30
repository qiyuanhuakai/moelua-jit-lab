//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITStringCharFastPathParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "bytes_0_to_255_and_warm_loop",
			src: `
local char, byte = string.char, string.byte
local sum = 0
for r = 1, 20 do
  for b = 0, 255 do
    local s = char(b)
    sum = sum + byte(s)
  end
end
return sum .. "," .. #char(0) .. "," .. byte(char(0)) .. "," .. byte(char(255)) .. "," .. char(65)`,
		},
		{
			name: "out_of_range_and_float_and_multiarg",
			src: `
local char = string.char
local ok1 = pcall(char, -1)
local ok2 = pcall(char, 256)
local ok3, s3 = pcall(char, 65.0)
local ok4, s4 = pcall(char, 65.5)
local s5 = char(65, 66, 67)
return tostring(ok1) .. "," .. tostring(ok2) .. "," .. tostring(ok3) .. ":" .. tostring(s3) .. "," .. tostring(ok4) .. "," .. s5`,
		},
		{
			name: "runtime_replacement_and_gc_survival",
			src: `
local char = string.char
local a = {}
for i = 1, 500 do a[i] = char(65 + (i % 26)) end
collectgarbage("collect")
local b = {}
for i = 1, 500 do b[i] = char(65 + (i % 26)) end
local orig = string.char
string.char = function(x) return "X" .. tostring(x) end
local rep = string.char(65)
string.char = orig
return a[1] .. a[500] .. "," .. b[1] .. b[500] .. "," .. rep .. "," .. string.char(65)`,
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
