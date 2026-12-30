//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os"
	"os/exec"
	"strings"
	"testing"
	"unsafe"

	"github.com/yuchanns/moelua/compiler"
)

func runLuaComparePUC6(t *testing.T, script string) string {
	t.Helper()
	p, err := compiler.Compile("=test", script)
	if err != nil {
		t.Fatalf("compile error: %v", err)
	}
	runOne := func(jit bool) string {
		s := NewState()
		defer s.Close()
		s.OpenLibs(LibAll)
		s.SetJITEnabled(jit)
		cl, err := s.Load(p)
		if err != nil {
			t.Fatalf("load(jit=%v) error: %v", jit, err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatalf("call(jit=%v) error: %v", jit, err)
		}
		str, err := s.CheckString(res, 1)
		if err != nil {
			t.Fatalf("expected string return (jit=%v): %v", jit, err)
		}
		return str
	}
	interpOut := runOne(false)
	jitOut := runOne(true)
	if interpOut != jitOut {
		t.Fatalf("interp vs jit mismatch:\ninterp: %q\njit:    %q", interpOut, jitOut)
	}
	if luaExe := `D:\moeluajitlab\work35\lua55.exe`; oopgenFileExists(luaExe) {
		cmd := exec.Command(luaExe, "-e", "print((function() "+script+" end)())")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("PUC lua55 error: %v\nout: %s", err, string(out))
		}
		puc := strings.TrimSuffix(strings.ReplaceAll(string(out), "\r\n", "\n"), "\n")
		if puc != jitOut {
			t.Fatalf("PUC vs jit mismatch:\npuc: %q\njit: %q", puc, jitOut)
		}
	}
	return jitOut
}

func oopgenFileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func TestOOPGenStateSizeBound(t *testing.T) {
	if sz := unsafe.Sizeof(State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d > 880", sz)
	}
}

func TestICOwnSlotSurvivesGCWithMetatable(t *testing.T) {
	script := `
local Proto = { fallback = 42 }
local function make(x, y)
    return setmetatable({ x = x, y = y }, { __index = Proto })
end
local function sumXY(o)
    return o.x + o.y
end
local objs = {}
for i = 1, 50 do
    objs[i] = make(i, i * 2)
end
local total = 0
for round = 1, 20 do
    for i = 1, #objs do
        total = total + sumXY(objs[i])
    end
    collectgarbage("collect")
end
-- Mutate own slot to nil and verify metatable __index still fires cleanly.
objs[1].x = nil
local after = objs[1].x
Proto.x = 777
local inherited = objs[1].x
-- Mutate prototype table to bump protoEpoch and verify non-nil own slots remain exact.
Proto.extra = 99
local postEpoch = sumXY(objs[2])
return string.format("%d:%s:%s:%d", total, tostring(after), tostring(inherited), postEpoch)
`
	runLuaComparePUC6(t, script)

	// Directly assert that an icOwnSlot (protoAbsent=false, noMeta=false, epoch=0)
	// survives gcSweepInlineCaches when s.protoEpoch > 0 and shapeRef is live.
	p, err := compiler.Compile("=ic_survive", `
local Proto = { fallback = 1 }
local o = setmetatable({ x = 10 }, { __index = Proto })
local function getx(t) return t.x end
local s = 0
for i = 1, 10 do s = s + getx(o) end
Proto.bump = 2 -- ensures protoEpoch > 0
collectgarbage("collect")
return s + getx(o)
`)
	if err != nil {
		t.Fatal(err)
	}
	s := NewState()
	defer s.Close()
	s.OpenLibs(LibAll)
	s.SetJITEnabled(true)
	cl, err := s.Load(p)
	if err != nil {
		t.Fatal(err)
	}
	res, err := s.Call(ClosureValue(cl))
	if err != nil {
		t.Fatal(err)
	}
	if res[0].Int() != 110 {
		t.Fatalf("got %d, want 110", res[0].Int())
	}
	if s.protoEpoch == 0 {
		t.Fatalf("expected protoEpoch > 0")
	}
	found := false
	for idx := 1; idx < len(s.protos); idx++ {
		bp := s.protos[idx]
		if bp == nil {
			continue
		}
		for i := range bp.ic {
			ic := &bp.ic[i]
			if ic.kind == icOwnSlot && !ic.noMeta && !ic.protoAbsent {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("expected non-nil metatable icOwnSlot to survive GC sweep")
	}
}
