//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITCallICAndOpenArgParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}

	cases := []struct {
		name string
		src  string
	}{
		{"open_arg_call_c0_c1_c2_c3", `
local function zero() end
local function one(x) return x + 1 end
local function two(x) return x + 1, x * 2 end
local function three(x) return x + 1, x + 2, x + 3 end
local function sink1(a) return (a or -1) end
local function sink2(a, b) return (a or -1) * 10 + (b or -1) end
local acc = 0
local function add(a, b) acc = acc + (a or 0) + (b or 0) end
local function fwd(...) return ... end
local function wrap_c0(x) return sink2(two(x)) end
local sum = 0
for i = 1, 2000 do
  add(two(i))
  sum = sum + sink1(one(i))
  sum = sum + sink1(zero())
  sum = sum + sink2(two(i))
  sum = sum + sink2(three(i))
  sum = sum + wrap_c0(i)
  local a, b = fwd(two(i))
  sum = sum + a + b
end
return sum .. ":" .. acc`},
		{"open_arg_method_append_style", `
local Vec = {}
Vec.__index = Vec
function Vec.new() return setmetatable({n = 0, s = 0}, Vec) end
function Vec:append(x)
  self.n = self.n + 1
  self.s = self.s + (x or -7)
end
local Node = {}
function Node:out() return self.v end
function Node:pair() return self.v, self.v + 1 end
function Node:none() end
local nodes = {}
for i = 1, 20 do nodes[i] = setmetatable({v = i}, {__index = Node}) end
local v = Vec.new()
for i = 1, 5000 do
  local nd = nodes[i % 20 + 1]
  v:append(nd:out())
  if i % 10 == 0 then v:append(nd:none()) end
  if i % 15 == 0 then v:append(nd:pair()) end
end
return v.n .. ":" .. v.s`},
		{"open_arg_vararg_and_nil_fill", `
local function va(...) local t = {...}; return #t, t[1] or 0 end
local function fix3(a, b, c) return (a or 1) + (b or 2) + (c or 3) end
local function none() end
local function one(x) return x end
local function four(x) return x, x+1, x+2, x+3 end
local s = 0
for i = 1, 1000 do
  local n, v = va(four(i))
  s = s + n + v
  s = s + fix3(none())
  s = s + fix3(one(i))
  s = s + fix3(four(i))
end
return s`},
		{"open_arg_string_byte_sub_preserved", `
local src = "abcdefghijklmnopqrstuvwxyz0123456789"
local s = 0
for i = 1, 5000 do
  local k = (i % #src) + 1
  s = s + string.byte(string.sub(src, k, k))
end
return s`},
		{"open_arg_hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local function f(x) return x + 1 end
local function g(x) return x end
local s = 0
for i = 1, 2000 do s = s + f(g(i)) end
debug.sethook()
return s .. ":" .. (hits > 0 and "ok" or "miss")`},
		{"subclass_proxy_metatable_replace", `
local Base = {}
function Base.new(v) return setmetatable({v = v, extra = 1}, {__index = Base}) end
function Base:get() return self.v end
local Sub = setmetatable({}, {__index = Base})
function Sub.new(v)
  local obj = Base.new(v)
  return setmetatable(obj, {__index = Sub})
end
function Sub:get() return self.v * 2 end
local Sub2 = setmetatable({}, {__index = Base})
function Sub2.new(v)
  local obj = {v = v, other = 3}
  setmetatable(obj, {__index = Base})
  return setmetatable(obj, {__index = Sub2})
end
function Sub2:get() return self.v * 3 end
local s = 0
for i = 1, 3000 do
  local o = Sub.new(i)
  s = s + o:get()
  if i % 500 == 0 then collectgarbage("step", 1) end
end
for i = 1, 1000 do
  local o = Sub2.new(i)
  s = s + o:get()
end
return s`},
		{"subclass_proxy_metatable_guards", `
local P = {}
function P.new(v) return setmetatable({v = v}, {__index = P}) end
local C = {}
function C.replace(o) return setmetatable(o, {__index = C}) end
-- Warm up fast replace path.
local ok_cnt = 0
for i = 1, 100 do
  local o = C.replace(P.new(i))
  if getmetatable(o).__index == C then ok_cnt = ok_cnt + 1 end
end
-- 1. Protected __metatable must still error.
local prot = setmetatable({v = 1}, {__metatable = "locked", __index = P})
local ok1, err1 = pcall(C.replace, prot)
-- 2. Old metatable mutated to add __metatable must still error.
local mt_mut = {__index = P}
local mut_obj = setmetatable({v = 2}, mt_mut)
mt_mut.__metatable = "now_locked"
local ok2, err2 = pcall(C.replace, mut_obj)
-- 3. Old metatable with extra key (__gc) must fall back cleanly.
local gced = 0
local gc_obj = setmetatable({v = 3}, {__index = P, __gc = function() gced = gced + 1 end})
C.replace(gc_obj)
local mt3 = getmetatable(gc_obj).__index == C
-- 4. Self metatable (t == mt).
local sm = {}
local ok4 = pcall(setmetatable, sm, sm)
return ok_cnt .. ":" .. tostring(ok1) .. ":" .. tostring(err1 ~= nil) .. ":" .. tostring(ok2) .. ":" .. tostring(mt3) .. ":" .. tostring(ok4)`},
		{"indirect_polymorphic_calls", `
local handlers = {}
for t = 1, 6 do
  local k = t
  handlers[t] = function(x) return (x * k + t) % 131071 end
end
local x, total = 37, 0
for i = 1, 10000 do
  x = handlers[(x + i) % 6 + 1](x)
  total = total + x
end
local m1, m2 = {}, {}
function m1:apply(v) return (v + self.a) % 7919 end
function m2:apply(v) return (v * self.b + 1) % 7919 end
local entries = {}
for k = 1, 32 do
  local m = (k % 3 == 1) and m1 or m2
  entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
end
local v = 0
for i = 1, 10000 do v = entries[i % 32 + 1]:apply(v) end
return total .. ":" .. v`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, err := runLuaProgram(t, tc.src, false)
			if err != nil {
				t.Fatalf("off failed: %v", err)
			}
			on, err := runLuaProgram(t, tc.src, true)
			if err != nil {
				t.Fatalf("on failed: %v", err)
			}
			if off != on {
				t.Fatalf("JIT mismatch on %s:\n  off=%q\n  on =%q", tc.name, off, on)
			}
			if hasPUC {
				puc := runPUCLua(t, tc.src)
				if on != puc {
					t.Fatalf("PUC Lua 5.5.1 mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
				}
			}
		})
	}
}
