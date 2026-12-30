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

func runLuaStrComparePUC(t *testing.T, script string) string {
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
		if len(res) == 0 || !res[0].IsString() {
			t.Fatalf("expected string return (jit=%v), got %v", jit, res)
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
	if luaExe := `D:\moeluajitlab\work35\lua55.exe`; fileExists(luaExe) {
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

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func TestOOPCallStateSizeBound(t *testing.T) {
	if sz := unsafe.Sizeof(State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d > 880", sz)
	}
}

func TestPureBinRecParity(t *testing.T) {
	script := `
local out = {}
local function emit(...)
    local t = {}
    for i = 1, select("#", ...) do t[i] = tostring(select(i, ...)) end
    out[#out + 1] = table.concat(t, "\t")
end

local function fib(n)
    if n < 2 then return n end
    return fib(n - 1) + fib(n - 2)
end
for _, i in ipairs({0, 1, 2, 3, 4, 5, 10, 15, 20, 24, 26}) do
    emit("fib", i, fib(i))
end
emit("fib_f", fib(5.0), fib(1.5))
emit("fib_min", fib(math.mininteger))

local function subrec(n)
    if n <= 1 then return 1 end
    return subrec(n - 1) - subrec(n - 2)
end
for i = 0, 12 do
    emit("sub", i, subrec(i))
end

local function mulrec(n)
    if n < 2 then return 2 end
    return mulrec(n - 1) * mulrec(n - 2)
end
for i = 0, 6 do
    emit("mul", i, mulrec(i))
end

local function up(n)
    if n > 8 then return 1 end
    return up(n + 1) + up(n + 2)
end
for i = 0, 10 do
    emit("up", i, up(i))
end
emit("up_max", up(math.maxinteger))

local g
g = function(n)
    if n < 2 then return n end
    return g(n - 1) + g(n - 2)
end
emit("g1", g(20))
local orig = g
g = function(n) return n + 100 end
emit("g2", orig(5))

local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local hv = fib(12)
debug.sethook()
emit("hook", hv, hits > 0)

return table.concat(out, "\n")
`
	out := runLuaStrComparePUC(t, script)
	if !strings.Contains(out, "fib\t26\t121393") {
		t.Fatalf("unexpected fib output:\n%s", out)
	}
}

func TestBarrierBackGCStress(t *testing.T) {
	script := `
local out = {}
for _, mode in ipairs({"incremental", "generational"}) do
    collectgarbage(mode)
    local roots = {}
    for i = 1, 200 do
        roots[i] = { a = 1, b = 2 }
    end
    collectgarbage("collect")
    collectgarbage("collect")
    for round = 1, 40 do
        for i = 1, #roots do
            local t = roots[i]
            -- SETFIELD icOwnSlot (black -> young)
            t.a = { v = round * 1000 + i }
            -- SETFIELD icAddSlot (black -> young)
            if round == 1 then
                t.c = { w = i + 7 }
            end
            -- SETTABLE arrGeneric
            t[1] = { x = round + i }
            -- SETTABLE sparse in-cap
            t[3] = { y = round - i }
            -- SETTABLE int-hash
            t[1000 + round] = { z = round * 3 + i }
        end
        if round % 5 == 0 then
            collectgarbage("step", 200)
        end
    end
    collectgarbage("collect")
    local sum = 0
    for i = 1, #roots do
        local t = roots[i]
        sum = sum + t.a.v + t.c.w + t[1].x + t[3].y + t[1040].z
    end
    out[#out + 1] = mode .. ":" .. tostring(sum)
end
return table.concat(out, "\n")
`
	runLuaStrComparePUC(t, script)
}

func TestOPCallLeafInlineParity(t *testing.T) {
	script := `
local out = {}
local function emit(...)
    local t = {}
    for i = 1, select("#", ...) do t[i] = tostring(select(i, ...)) end
    out[#out + 1] = table.concat(t, "\t")
end

local function cmp3(a, b)
    if a == b then return 0
    elseif a < b then return -1
    elseif a > b then return 1
    elseif a == a then return 1
    else return -1 end
end
local function sub2(a, b) return a - b end
local function add2(a, b) return a + b end
local function mul2(a, b) return a * b end
local function getx(t) return t.x end

local nan = 0 / 0
local inf = math.huge
local function run_cmp(fn, xs, ys)
    local s = 0
    for i = 1, 200 do
        s = s + fn(xs[(i % #xs) + 1], ys[(i % #ys) + 1])
    end
    return s
end
emit("cmp_i", run_cmp(cmp3, {-5, 0, 1, 5, 10}, {-5, 0, 2, 5, 9}))
emit("cmp_f", run_cmp(cmp3, {-0.0, 0.0, 1.5, -2.5, nan, inf, -inf}, {0.0, -0.0, 1.5, 2.5, nan, -inf, inf}))
emit("cmp_mix", run_cmp(cmp3, {1, 1.0, 2, 2.5, (1<<53)+1}, {1.0, 1, 2.5, 2, float_or_int or ((1<<53)+0.0)}))
emit("cmp_alt", run_cmp(function(a, b) return 42 end, {1, 2}, {3, 4}))

local function run_ar(fn, a, b)
    local s = 0
    for i = 1, 200 do s = s + fn(a, b) end
    return s
end
emit("ar_i", run_ar(sub2, 10, 3), run_ar(add2, 10, 3), run_ar(mul2, 10, 3))
emit("ar_wrap", sub2(math.mininteger, 1), add2(math.maxinteger, 1), mul2(1<<40, 1<<30))
emit("ar_f", sub2(1.5, 0.25), add2(-0.0, -0.0), mul2(2.5, 4.0))

local Proto = { fallback = 99 }
local mt = { __index = Proto }
local obj1 = setmetatable({ x = 11 }, mt)
local obj2 = setmetatable({ x = 22, y = 33 }, mt)
local obj3 = setmetatable({}, mt)
local function run_get(fn, o)
    local s = 0
    for i = 1, 200 do
        local v = fn(o)
        if v then s = s + v end
    end
    return s
end
emit("get", run_get(getx, obj1), run_get(getx, obj2), run_get(getx, obj3))
Proto.x = 77
emit("get_after", run_get(getx, obj3))
return table.concat(out, "\n")
`
	runLuaStrComparePUC(t, script)
}

func TestProxyShapeWalkParity(t *testing.T) {
	script := `
local Proto = { tag = 55 }
local function make(mask)
    local o = { a = 1, b = 2, c = 3 }
    if (mask & 1) ~= 0 then o.d = 10 end
    if (mask & 2) ~= 0 then o.e = 20 end
    if (mask & 4) ~= 0 then o.f = 30 end
    if (mask & 8) ~= 0 then o.g = 40 end
    return setmetatable(o, { __index = Proto })
end
local objs = {}
for m = 0, 15 do objs[#objs + 1] = make(m) end
local sum = 0
local nils = 0
for r = 1, 50 do
    for i = 1, #objs do
        local o = objs[i]
        local d = o.d
        local e = o.e
        local f = o.f
        local g = o.g
        local tg = o.tag
        local miss = o.nope
        if d then sum = sum + d else nils = nils + 1 end
        if e then sum = sum + e else nils = nils + 1 end
        if f then sum = sum + f else nils = nils + 1 end
        if g then sum = sum + g else nils = nils + 1 end
        if tg then sum = sum + tg end
        if miss then sum = sum + 1 else nils = nils + 1 end
    end
    if r == 25 then Proto.nope = 7 end
end
return sum .. ":" .. nils
`
	runLuaStrComparePUC(t, script)
}
