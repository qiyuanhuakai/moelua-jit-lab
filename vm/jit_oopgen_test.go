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

func TestGrowArrInlineGCAndParity(t *testing.T) {
	script := `
local out = {}
for _, mode in ipairs({"incremental", "generational"}) do
    collectgarbage(mode)
    local ints, flts, bools, gens = {}, {}, {}, {}
    local holder = {}
    for k = 1, 20 do
        local ti, tf, tb, tg = {}, {}, {}, {}
        for i = 1, 200 do
            ti[i] = i * 3 + k
            tf[i] = i * 0.5 + k
            tb[i] = (i + k) % 2 == 0
            tg[i] = { v = i * 10 + k }
        end
        ints[k], flts[k], bools[k], gens[k] = ti, tf, tb, tg
        if k == 10 then
            collectgarbage("collect")
        end
    end
    -- Also grow a black arrGeneric table containing young GC objects.
    local black = { { v = 1 } }
    for i = 2, 4 do black[i] = { v = i } end
    collectgarbage("collect")
    collectgarbage("collect")
    for i = 5, 130 do
        black[i] = { v = i * 7 }
        if i % 16 == 0 then collectgarbage("step", 100) end
    end
    collectgarbage("collect")
    local si, sf, sb, sg, sblk = 0, 0.0, 0, 0, 0
    for k = 1, 20 do
        for i = 1, 200 do
            si = si + ints[k][i]
            sf = sf + flts[k][i]
            if bools[k][i] then sb = sb + 1 end
            sg = sg + gens[k][i].v
        end
    end
    for i = 1, 130 do sblk = sblk + black[i].v end
    out[#out + 1] = string.format("%s:%d:%.1f:%d:%d:%d", mode, si, sf, sb, sg, sblk)
end
return table.concat(out, "\n")
`
	runLuaComparePUC6(t, script)
}

func TestAffineBinRecParity(t *testing.T) {
	script := `
local out = {}
local function emit(...)
    local t = {}
    for i = 1, select("#", ...) do t[i] = tostring(select(i, ...)) end
    out[#out + 1] = table.concat(t, "\t")
end

-- Leonardo numbers: L(n) = L(n-1) + L(n-2) + 1
local function leo(n)
    if n < 2 then return 1 end
    return leo(n - 1) + leo(n - 2) + 1
end
for _, i in ipairs({0, 1, 2, 3, 4, 5, 10, 15, 20, 24}) do
    emit("leo", i, leo(i))
end
emit("leo_f", leo(5.0), leo(1.5))

-- Non-const base with negative offset
local function fibm(n)
    if n < 2 then return n end
    return fibm(n - 1) + fibm(n - 2) - 1
end
for i = 0, 15 do emit("fibm", i, fibm(i)) end

-- SUB / MUL with additive offset
local function subm(n)
    if n <= 1 then return 2 end
    return subm(n - 1) - subm(n - 2) + 3
end
for i = 0, 14 do emit("subm", i, subm(i)) end

local function mulm(n)
    if n < 2 then return 2 end
    return mulm(n - 1) * mulm(n - 2) + 5
end
for i = 0, 6 do emit("mulm", i, mulm(i)) end

-- Increasing recurrence with offset
local function upm(n)
    if n > 8 then return 1 end
    return upm(n + 1) + upm(n + 2) + 2
end
for i = 0, 10 do emit("upm", i, upm(i)) end

-- Rebind self upvalue after warmup
local g
g = function(n)
    if n < 2 then return 1 end
    return g(n - 1) + g(n - 2) + 1
end
emit("g1", g(18))
local orig = g
g = function(n) return n + 50 end
emit("g2", orig(5))

-- Debug hook parity
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 150)
local hv = leo(12)
debug.sethook()
emit("hook", hv, hits > 0)

return table.concat(out, "\n")
`
	out := runLuaComparePUC6(t, script)
	if !strings.Contains(out, "leo\t24\t150049") {
		t.Fatalf("unexpected leo output:\n%s", out)
	}
}
