//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"
)

func TestJITOOPDAGInlineParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "dag_depth2_upvals_bitwise_tailcall",
			src: `
local mask = 65535
local function band(a, b) return a & b end
local function bxor(a, b) return a ~ b end
local function rshift(a, b) return a >> b end

local Box = {}
Box.__index = Box
function Box:raw_key()
	return self.k
end
function Box:mix_hash(x)
	local h = self:raw_key()
	if h == nil then
		return 0
	end
	local t = bxor(h + x, rshift(h, 4))
	return band(t, mask)
end
function Box:tail_mix(x)
	return self:mix_hash(x)
end

local b1 = setmetatable({ k = 12345 }, Box)
local b2 = setmetatable({ k = 67890 }, Box)
local bnil = setmetatable({ k = nil, extra = 1 }, Box)
local sum = 0
for i = 1, 5000 do
	sum = sum + b1:mix_hash(i) + b2:tail_mix(i * 3)
	if i % 500 == 0 then
		mask = mask ~ 1
		sum = sum + bnil:mix_hash(i)
	end
end
return sum
`,
		},
		{
			name: "dag_guarded_assert_and_cold_error",
			src: `
local Stack = {}
Stack.__index = Stack
function Stack:pop_checked(flag)
	if flag < 0 then
		error("negative flag")
	end
	local v = self.top
	assert(v, "empty stack")
	self.top = v - 1
	return v
end

local s = setmetatable({ top = 6000 }, Stack)
local acc = 0
for i = 1, 4500 do
	acc = acc + s:pop_checked(1)
end
local ok1, err1 = pcall(function() return s:pop_checked(-1) end)
s.top = nil
local ok2, err2 = pcall(function() return s:pop_checked(1) end)
return tostring(acc) .. "|" .. tostring(ok1) .. ":" .. tostring(s.top) .. "|" .. tostring(ok2) .. ":" .. tostring(err1 ~= nil) .. ":" .. tostring(err2 ~= nil)
`,
		},
		{
			name: "dag_transactional_tail_writes_and_gc_barrier",
			src: `
local Node = {}
Node.__index = Node
function Node:update(arr, idx, val)
	if idx <= 0 then
		return -1
	end
	arr[idx] = val
	self.last = val
	self.count = self.count + 1
	return self.count
end

local n = setmetatable({ last = 0, count = 0 }, Node)
local arr = { 0, 0, 0, 0 }
local total = 0
for i = 1, 4500 do
	local slot = (i % 4) + 1
	if i % 200 == 0 then
		collectgarbage("step", 1)
		total = total + n:update(arr, slot, { v = i })
	else
		total = total + n:update(arr, slot, i)
	end
end
-- Trigger OOB SETTABLE fallback cleanly (must NOT mutate self.last/self.count twice).
local cBefore = n.count
local rOOB = n:update(arr, 10, 999)
return tostring(total) .. "|" .. tostring(cBefore) .. "|" .. tostring(rOOB) .. "|" .. tostring(n.count) .. "|" .. tostring(arr[10])
`,
		},
		{
			name: "dag_tail_preflight_no_stale_reg_overwrite",
			src: `
local M = {}
M.__index = M
function M:write_two(other)
	local x = self
	self.a = 1
	x = other
	x.b = 99
end
local o1 = setmetatable({ a = 0, b = 1 }, M)
local o2 = setmetatable({ b = 1, c = 2 }, M)
for i = 1, 4500 do
	o1:write_two(o1)
end
o1:write_two(o2)
return tostring(o2.b) .. "|" .. tostring(o2.c)
`,
		},
		{
			name: "dag_tail_multi_write_alias_newindex",
			src: `
local sfHits = 0
local M = {}
M.__index = M
M.__newindex = function(t, k, v)
	sfHits = sfHits + 1
	rawset(t, k, v)
end
function M:alias_sf(other)
	self.x = nil
	other.x = 77
end

local o = setmetatable({ x = 1 }, M)
local o2 = setmetatable({ x = 1 }, M)
for i = 1, 4500 do
	o:alias_sf(o2)
end
o:alias_sf(o)

local stHits = 0
local MT = {
	__newindex = function(t, k, v)
		stHits = stHits + 1
		rawset(t, k, v)
	end,
}
local Helper = {}
Helper.__index = Helper
function Helper:alias_st(arr, i, j)
	arr[i] = nil
	arr[j] = 77
end
local h = setmetatable({ k = 1 }, Helper)
local arr = setmetatable({ 10, 20 }, MT)
for i = 1, 4500 do
	arr[1], arr[2] = 10, 20
	h:alias_st(arr, 1, 2)
end
arr[1], arr[2] = 10, 20
h:alias_st(arr, 1, 1)

return tostring(sfHits) .. "|" .. tostring(o.x) .. "|" .. tostring(stHits) .. "|" .. tostring(arr[1])
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want := runLeafInlineLua(t, false, tc.src)
			got := runLeafInlineLua(t, true, tc.src)
			if got != want {
				t.Fatalf("JIT mismatch:\n got: %s\nwant: %s", got, want)
			}
		})
	}
}

func TestJITOOPPolyAltShapesParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "four_shapes_leaf_and_dag_methods",
			src: `
local Task = {}
Task.__index = Task
function Task:is_ready()
	return (not self.held) and self.pkt
end
function Task:get_pri()
	return self.pri
end
function Task:cmp_pri(other_pri)
	return self.pri < other_pri
end
function Task:bump(v)
	self.pri = v
	self.held = false
	return self
end
function Task:score(x)
	local p = self.pri
	if self.held then
		return p - x
	end
	return p + x
end
function Task:set_score(v)
	local old = self.pri
	self.pri = old + v
	return self.pri
end

-- Four distinct shapes with fields in different orders / optional keys present.
local t1 = setmetatable({ pri = 1, held = false, pkt = true }, Task)
local t2 = setmetatable({ link = 10, pri = 2, held = true, pkt = true }, Task)
local t3 = setmetatable({ extra = "x", pkt = false, pri = 3, held = false }, Task)
local t4 = setmetatable({ a = 1, b = 2, held = false, pkt = true, pri = 4 }, Task)
local list = { t1, t2, t3, t4 }

local acc = 0
local readyCnt = 0
for i = 1, 6000 do
	local obj = list[(i % 4) + 1]
	if obj:is_ready() then
		readyCnt = readyCnt + 1
	end
	acc = acc + obj:get_pri() + obj:score(i % 7)
	if obj:cmp_pri(50) then
		obj:set_score(1)
	else
		obj:bump(1)
	end
end
-- 5th shape fallback + method replacement epoch invalidation.
local t5 = setmetatable({ z = 9, y = 8, x = 7, pri = 100, held = false, pkt = true }, Task)
acc = acc + t5:score(5)
Task.get_pri = function(self) return self.pri * 10 end
acc = acc + t1:get_pri() + t2:get_pri()
return tostring(acc) .. "|" .. tostring(readyCnt)
`,
		},
		{
			name: "poly_shape_nil_slot_meta_index_fallback",
			src: `
local defaultHits = 0
local Base = {}
local MT = {
	__index = function(t, k)
		if Base[k] ~= nil then
			return Base[k]
		end
		defaultHits = defaultHits + 1
		return 77
	end,
}
function Base:read_x()
	return self.x + 1
end

local a = setmetatable({ x = 1 }, MT)
local b = setmetatable({ y = 2, x = 3 }, MT)
local sum = 0
for i = 1, 4500 do
	local obj = (i % 2 == 0) and a or b
	if i == 4000 then
		b.x = nil
	end
	sum = sum + obj:read_x()
end
return tostring(sum) .. "|" .. tostring(defaultHits)
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want := runLeafInlineLua(t, false, tc.src)
			got := runLeafInlineLua(t, true, tc.src)
			if got != want {
				t.Fatalf("JIT mismatch:\n got: %s\nwant: %s", got, want)
			}
		})
	}
}

