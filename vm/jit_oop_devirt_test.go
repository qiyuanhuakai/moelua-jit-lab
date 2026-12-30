//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func TestJITOOPReceiverReuseAndDevirtParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "getfield_chain_and_overwrite",
			src: `
local function sum3(o)
  return o.a + o.b + o.c
end
local function walk(o)
  o = o.next
  return o.val
end
local t = {a = 10, b = 20, c = 30}
local n2 = {val = 99}
local n1 = {val = 42, next = n2}
local acc = 0
for i = 1, 200 do
  acc = acc + sum3(t) + walk(n1)
end
return tostring(acc)
`,
		},
		{
			name: "setfield_chain_addslot_and_gc",
			src: `
local function init3(o, x, y, z)
  o.a = x
  o.b = y
  o.c = z
  return o.a + o.b + o.c
end
local acc = 0
for i = 1, 200 do
  local o = {}
  acc = acc + init3(o, i, i + 1, i + 2)
  if i % 30 == 0 then collectgarbage("step", 4) end
end
return tostring(acc)
`,
		},
		{
			name: "setfield_chain_metatable_and_proto",
			src: `
local log = 0
local mt = {
  __newindex = function(t, k, v)
    log = log + v
    rawset(t, k, v)
  end,
  __index = function(t, k)
    return 7
  end,
}
local function touch(o, v)
  o.a = v
  o.b = v + 1
  local x = o.missing
  local y = o.a
  return x + y
end
local acc = 0
for i = 1, 150 do
  local o = setmetatable({a = 1, b = 2}, mt)
  if i == 80 then o = setmetatable({}, mt) end
  acc = acc + touch(o, i)
end
return tostring(acc) .. ":" .. tostring(log)
`,
		},
		{
			name: "self_call_poly_and_epoch_invalidation",
			src: `
local A = {}
A.__index = A
function A:get() return self.v end
function A:tailget() return self:get() end

local B = {}
B.__index = B
function B:get() return self.v * 2 end
function B:tailget() return self:get() end

local C = {}
C.__index = C
function C:get() return self.v * 3 end
function C:tailget() return self:get() end

local function callget(o) return o:get() end
local function calltail(o) return o:tailget() end

local objs = {
  setmetatable({v = 1}, A),
  setmetatable({v = 2}, B),
  setmetatable({v = 3}, C),
}
local acc = 0
for i = 1, 200 do
  local o = objs[(i % 3) + 1]
  acc = acc + callget(o) + calltail(o)
  if i == 100 then
    function B:get() return self.v * 10 end
  end
end
local s = "abc"
for i = 1, 50 do
  acc = acc + #s:upper()
end
return tostring(acc)
`,
		},
		{
			name: "self_call_metamethod_and_callable_table",
			src: `
local callable = setmetatable({k = 5}, {
  __call = function(self, obj) return self.k + obj.v end
})
local M = { __index = { run = callable } }
local obj = setmetatable({v = 11}, M)
local function go(o) return o:run() end
local acc = 0
for i = 1, 150 do
  acc = acc + go(obj)
end
return tostring(acc)
`,
		},
		{
			name: "self_call_recursive_and_nil_field_fallback",
			src: `
local Node = {}
Node.__index = Node
function Node:sum()
  if self.n <= 0 then return 0 end
  self.n = self.n - 1
  return 1 + self:sum()
end
local function run(o) return o:sum() end
local acc = 0
for i = 1, 60 do
  acc = acc + run(setmetatable({n = 5}, Node))
end
return tostring(acc)
`,
		},
	}

	luaBin := `D:\moeluajitlab\work35\lua55.exe`
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVM := func(jit bool) string {
				s := NewState()
				s.SetJITEnabled(jit)
				defer s.Close()
				if err := s.OpenLibs(LibAll); err != nil {
					t.Fatalf("OpenLibs: %v", err)
				}
				p, err := compiler.Compile("@"+tc.name, tc.src)
				if err != nil {
					t.Fatalf("Compile: %v", err)
				}
				cl, err := s.Load(p)
				if err != nil {
					t.Fatalf("Load: %v", err)
				}
				res, err := s.Call(ClosureValue(cl))
				if err != nil {
					t.Fatalf("Call(jit=%v): %v", jit, err)
				}
				if len(res) != 1 {
					t.Fatalf("expected 1 result, got %d", len(res))
				}
				return s.FormatValue(res[0])
			}
			gotInterp := runVM(false)
			gotJIT := runVM(true)
			if gotJIT != gotInterp {
				t.Fatalf("JIT=%q != interp=%q", gotJIT, gotInterp)
			}
			out, err := exec.Command(luaBin, "-e", "print("+tc.src+")").CombinedOutput()
			if err != nil {
				// Run directly via return->print wrapper.
				wrapped := "print((function()\n" + tc.src + "\nend)())"
				out, err = exec.Command(luaBin, "-e", wrapped).CombinedOutput()
				if err != nil {
					t.Fatalf("PUC lua failed: %v (%s)", err, string(out))
				}
			}
			want := strings.TrimSpace(string(out))
			if gotJIT != want {
				t.Fatalf("JIT=%q != PUC=%q", gotJIT, want)
			}
		})
	}
}
