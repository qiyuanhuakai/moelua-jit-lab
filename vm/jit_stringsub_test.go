//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func runLuaComparePUC(t *testing.T, name, src string) {
	t.Helper()
	p, err := compiler.Compile("="+name, src)
	if err != nil {
		t.Fatalf("%s compile: %v", name, err)
	}
	runMode := func(jitOn bool) string {
		s := NewState()
		defer s.Close()
		s.OpenLibs(LibAll)
		s.SetJITEnabled(jitOn)
		cl, err := s.Load(p)
		if err != nil {
			t.Fatalf("%s load (jit=%v): %v", name, jitOn, err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatalf("%s call (jit=%v): %v", name, jitOn, err)
		}
		if len(res) != 1 {
			t.Fatalf("%s results (jit=%v): got %d want 1", name, jitOn, len(res))
		}
		return s.strVal(res[0])
	}
	interpOut := runMode(false)
	jitOut := runMode(true)
	if jitOut != interpOut {
		t.Fatalf("%s JIT vs interp mismatch:\n  interp: %q\n  jit:    %q", name, interpOut, jitOut)
	}
	if puc := `D:\moeluajitlab\work35\lua55.exe`; fileExists(puc) {
		tmp := filepath.Join(t.TempDir(), name+".lua")
		if err := os.WriteFile(tmp, []byte("io.write((function()\n"+src+"\nend)())"), 0o600); err != nil {
			t.Fatalf("%s write puc tmp: %v", name, err)
		}
		out, err := exec.Command(puc, tmp).Output()
		if err != nil {
			t.Fatalf("%s puc run: %v", name, err)
		}
		pucOut := string(out)
		if jitOut != pucOut {
			t.Fatalf("%s JIT vs PUC 5.5.1 mismatch:\n  puc: %q\n  jit: %q", name, pucOut, jitOut)
		}
	}
}


func TestJITStringSubFastPathParity(t *testing.T) {
	src := `
local sub = string.sub
local out = {}
local function add(v) out[#out+1] = tostring(v) end
local s = "abcdef"
local empty = ""
local one = "Z"
local long = string.rep("0123456789ABCDEF", 20)
local function step(str, i, j)
  return sub(str, i, j)
end
-- Warm past jitNativeHintThreshold (64) to trigger Tier-2 upgrade.
for k = 1, 100 do
  local p = ((k - 1) % #s) + 1
  add(step(s, p, p))
  add(step(s, -p, -p))
  add(step(s, 0, 0))
  add(step(s, 0, 3))
  add(step(s, 4, 2))
  add(step(s, 10, 20))
  add(step(s, 2, 20))
  add(step(s, -3, -1))
  add(step(s, -100, 2))
  add(step(empty, 1, 1))
  add(step(empty, 0, 0))
  add(step(empty, -1, -1))
  add(step(one, 1, 1))
  add(step(one, -1, -1))
  add(step(long, p, p))
  add(step(long, p, p + 19))
end
-- Open-return C=0 case.
local function wrap(x) return x end
for k = 1, 80 do
  add(wrap(sub(s, 2, 5)))
  add(wrap(sub(s, -1, -1)))
end
-- Non-int float arg (exact integer float).
add(step(s, 2.0, 4.0))
-- Override string metatable __index.sub temporarily.
local mt = getmetatable("")
local oldIdx = mt.__index
mt.__index = { sub = function(a, i, j) return "override:" .. i .. ":" .. j end }
add(s:sub(1, 3))
mt.__index = oldIdx
-- Direct method call on loop-free proto (exercises deferred OP_SELF upgrade retry).
local obj = { input = long, idx = 1 }
function obj:read_char()
  if self.idx <= #self.input then
    return self.input:sub(self.idx, self.idx)
  else
    return self:missing_unused()
  end
end
for k = 1, 100 do
  obj.idx = ((k - 1) % #long) + 1
  add(obj:read_char())
end
return table.concat(out, "|")
`
	runLuaComparePUC(t, "stringsub", strings.TrimSpace(src))
}
