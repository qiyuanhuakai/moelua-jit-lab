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

func checkOOPParity(t *testing.T, name, body string) {
	t.Helper()
	run := func(jit bool) string {
		s := NewState()
		s.SetJITEnabled(jit)
		defer s.Close()
		if err := s.OpenLibs(LibAll); err != nil {
			t.Fatalf("%s OpenLibs: %v", name, err)
		}
		p, err := compiler.Compile("@"+name, body)
		if err != nil {
			t.Fatalf("%s Compile: %v", name, err)
		}
		cl, err := s.Load(p)
		if err != nil {
			t.Fatalf("%s Load: %v", name, err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatalf("%s Call(jit=%v): %v", name, jit, err)
		}
		if len(res) != 1 {
			t.Fatalf("%s expected 1 result, got %d", name, len(res))
		}
		return s.FormatValue(res[0])
	}
	want := run(false)
	got := run(true)
	if got != want {
		t.Fatalf("%s: jit=%q != interp=%q", name, got, want)
	}
	luaPath := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaPath); err == nil {
		tmp := filepath.Join(t.TempDir(), name+".lua")
		if err := os.WriteFile(tmp, []byte(body), 0644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(luaPath, "-e", "print(dofile([["+tmp+"]]))")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s puc failed: %v (%s)", name, err, out)
		}
		puc := strings.TrimSpace(string(out))
		if got != puc {
			t.Fatalf("%s: jit=%q != puc=%q", name, got, puc)
		}
	}
}

func TestJITCallSetMetaAndAssertDiscardParity(t *testing.T) {
	cases := []struct{ name, body string }{
		{
			"call_setmeta_return_and_discard",
			`local P = { base = 10 }
function P:get() return self.v + self.base end
local function mk(v)
	local o = setmetatable({ v = v }, { __index = P })
	return o
end
local function mk2(v)
	local o = { v = v }
	setmetatable(o, { __index = P })
	return o
end
local s = 0
for i = 1, 2000 do
	s = s + mk(i):get() + mk2(i):get()
end
return tostring(s)`,
		},
		{
			"call_setmeta_swap_and_poison_proxy",
			`local P1 = { f = function() return 1 end }
local P2 = { f = function() return 2 end }
local function wrap(x, mt)
	local o = setmetatable({}, mt)
	o.x = x
	return o
end
local mt1 = { __index = P1 }
local mt2 = { __index = P2 }
local s = 0
for i = 1, 200 do
	local mt = (i <= 100) and mt1 or mt2
	if i == 150 then mt1.__newindex = function(t, k, v) rawset(t, k, v + 10) end end
	local o = wrap(i, mt)
	s = s + o:f() + o.x
end
return tostring(s)`,
		},
		{
			"call_setmeta_self_and_existing_meta",
			`local ok_all = true
local function test_self()
	local t = {}
	setmetatable(t, t)
	return getmetatable(t) == t
end
local function test_protected()
	local t = setmetatable({}, { __metatable = "locked" })
	local ok, err = pcall(setmetatable, t, {})
	return (not ok) and type(err) == "string"
end
local function test_same_shape_gc()
	local cnt = 0
	local mt = { __gc = function() cnt = cnt + 1 end }
	for i = 1, 10 do
		local o = setmetatable({}, mt)
		_ = o
	end
	collectgarbage()
	return cnt >= 1
end
ok_all = test_self() and test_protected() and test_same_shape_gc()
return tostring(ok_all)`,
		},
		{
			"call_setmeta_poll_and_poly",
			`local P = { tag = 7 }
local function make(kind, i)
	local o = (kind == 0) and {} or { extra = i }
	local r = setmetatable(o, { __index = P })
	return r
end
local s = 0
for i = 1, 20000 do
	local o = make(i % 2, i)
	s = s + o.tag + (o.extra or 0)
end
return tostring(s)`,
		},
		{
			"assert_discard_truthy_and_falsy_errors",
			`local function run_ok(n)
	local s = 0
	for i = 1, n do
		assert(i ~= 0, "never")
		assert(true)
		assert("ok", i)
		s = s + 1
	end
	return s
end
local s = run_ok(2000)
local ok1, e1 = pcall(function() local f = false; assert(f, "boom") end)
local ok2, e2 = pcall(function() local n = nil; assert(n) end)
local ok3, e3 = pcall(function() assert(false, 42) end)
return string.format("%d:%s:%s:%s:%s:%s:%s", s,
	tostring(ok1), tostring(string.find(e1, "boom") ~= nil),
	tostring(ok2), tostring(string.find(e2, "assertion failed") ~= nil),
	tostring(ok3), tostring(e3))`,
		},
		{
			"assert_discard_with_hook",
			`local calls = 0
debug.sethook(function() calls = calls + 1 end, "c")
for i = 1, 50 do
	assert(i > 0, "ok")
end
debug.sethook()
return tostring(calls >= 50)`,
		},
	}
	for _, tc := range cases {
		checkOOPParity(t, tc.name, tc.body)
	}
}
