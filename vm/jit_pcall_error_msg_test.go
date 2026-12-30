//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITTryFastPCallErrorUnprefixedMsg(t *testing.T) {
	src := `
local pcall, error = pcall, error
local function inner()
	local s1, e1, s2, e2, s3, e3, s4, e4, s5, e5, s6, e6
	local long = string.rep("a", 303)
	for _ = 1, 3000 do
		s1, e1 = pcall(error, "boom")
		s2, e2 = pcall(error)
		s3, e3 = pcall(error, nil)
		s4, e4 = pcall(error, 42)
		s5, e5 = pcall(error, "")
		s6, e6 = pcall(error, long)
	end
	return string.format("%s:%s|%s:%s|%s:%s|%s:%s|%s:%s|%s:%s",
		tostring(s1), tostring(e1),
		tostring(s2), tostring(e2),
		tostring(s3), tostring(e3),
		tostring(s4), tostring(e4),
		tostring(s5), tostring(e5),
		tostring(s6), tostring(e6 == long))
end
return inner()`
	puc := runPUCLua(t, src)
	interp, _ := runWithAlgFlags(t, src, false, 0)
	all, _ := runWithAlgFlags(t, src, true, ir.AlgDefault)
	off, _ := runWithAlgFlags(t, src, true, 0)
	if interp != puc || all != puc || off != puc {
		t.Fatalf("pcall(error, msg) parity mismatch:\n  puc=%q\n  interp=%q\n  all=%q\n  off=%q", puc, interp, all, off)
	}
}
