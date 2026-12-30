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

func checkOOPBarParity(t *testing.T, name, body string) {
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

func TestJITDictGetFieldAndBlackSetFieldParity(t *testing.T) {
	cases := []struct{ name, body string }{
		{
			"dict_array_n_hot_getfield",
			`local function mk(cap)
	local t = {}
	for i = 1, cap do t[i] = i end
	t.n = cap
	-- Force hash/dict mode by adding and removing keys
	for i = 1, 20 do t["k" .. i] = i end
	for i = 1, 20 do t["k" .. i] = nil end
	return t
end
local a = mk(32)
local b = { n = 100 }
local s = 0
local function read(x) return x.n end
for i = 1, 10000 do
	s = s + read(a) + read(b)
end
return tostring(s)`,
		},
		{
			"dict_collisions_rehash_and_nil_meta",
			`local mt = { __index = { fallback = 42, absent = 99 } }
local d = {}
for i = 1, 120 do d["field_" .. i] = i end
d.alpha = 11
d.beta = 22
d.gamma = nil
setmetatable(d, mt)
local s = 0
for i = 1, 2000 do
	s = s + d.alpha + d.beta + (d.gamma or 0) + d.fallback + d.absent + d.field_77
end
-- Now clear a key and verify meta lookup still triggers
d.alpha = nil
mt.__index.alpha = 777
s = s + d.alpha
return tostring(s)`,
		},
		{
			"dict_large_hash_table",
			`local d = {}
for i = 1, 1200 do d["k_" .. i] = i end
d.target = 12345
local s = 0
for i = 1, 1000 do
	s = s + d.target
end
return tostring(s)`,
		},
		{
			"dict_self_method_call",
			`local mt = { __index = { get = function(self) return self.v * 2 end } }
local d = { v = 21 }
for i = 1, 30 do d["x" .. i] = i end
setmetatable(d, mt)
local s = 0
for i = 1, 2000 do
	s = s + d:get()
end
return tostring(s)`,
		},
		{
			"setfield_black_gc_barrier_incremental",
			`collectgarbage("incremental")
local root = { child = { v = 0 }, tag = "init" }
local poly1 = { a = 1, child = { v = 1 } }
local poly2 = { b = 2, child = { v = 2 } }
local function set_child(o, c) o.child = c end
local total = 0
for i = 1, 400 do
	collectgarbage("step", 2)
	local fresh = { v = i }
	set_child(root, fresh)
	if i % 2 == 0 then set_child(poly1, fresh) else set_child(poly2, fresh) end
	-- Allocate garbage so any missing barrier would sweep fresh
	for j = 1, 20 do local _ = { j, j + 1 } end
	collectgarbage("step", 2)
	total = total + root.child.v
end
collectgarbage("collect")
return tostring(total) .. ":" .. tostring(root.child.v)`,
		},
		{
			"setfield_black_gc_barrier_generational",
			`collectgarbage("generational")
local root = { child = { v = 0 } }
collectgarbage("collect")
collectgarbage("collect")
local function set_child(o, c) o.child = c end
for i = 1, 200 do
	local fresh = { v = i, s = "val_" .. i }
	set_child(root, fresh)
	for j = 1, 30 do local _ = { x = j, y = j + 1 } end
	if i % 20 == 0 then collectgarbage("step", 1) end
end
collectgarbage("collect")
return tostring(root.child.v) .. ":" .. root.child.s`,
		},
		{
			"setfield_black_nil_slot_newindex_and_proto",
			`local hits = 0
local mt = { __newindex = function(t, k, v) hits = hits + 1; rawset(t, k, v) end }
local o = setmetatable({ x = 1 }, mt)
collectgarbage("collect")
o.x = nil
local function wr(t, v) t.x = v end
for i = 1, 5 do
	collectgarbage("collect")
	wr(o, i)
	if i < 5 then o.x = nil end
end
-- Also mutate a proto table while black and ensure GETFIELD sees the new value
local P = { val = 10 }
local inst = setmetatable({}, { __index = P })
local function get(x) return x.val end
local s = 0
for i = 1, 100 do s = s + get(inst) end
collectgarbage("collect")
P.val = 99
for i = 1, 100 do s = s + get(inst) end
return tostring(hits) .. ":" .. tostring(o.x) .. ":" .. tostring(s)`,
		},
	}
	for _, tc := range cases {
		checkOOPBarParity(t, tc.name, tc.body)
	}
}
