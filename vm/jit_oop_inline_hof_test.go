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

func TestJITOOPHOFFusionParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "hof_has_some_direct_and_delegator_arr_kinds",
			src: `
local Vec = {}
Vec.__index = Vec
function Vec.new(has_storage)
	return setmetatable({
		storage = has_storage and {} or nil,
		first_idx = 1,
		last_idx = 1,
	}, Vec)
end
function Vec:append(v)
	if self.storage == nil then
		self.storage = {}
	end
	self.storage[self.last_idx] = v
	self.last_idx = self.last_idx + 1
end
function Vec:has_some(fn)
	for i = self.first_idx, self.last_idx - 1 do
		if fn(self.storage[i]) then
			return true
		end
	end
	return false
end
function Vec:each(fn)
	for i = self.first_idx, self.last_idx - 1 do
		fn(self.storage[i])
	end
end

local Set = {}
Set.__index = Set
function Set.new(has_storage)
	return setmetatable({ items = Vec.new(has_storage) }, Set)
end
function Set:has_some(fn)
	return self.items:has_some(fn)
end
function Set:each(fn)
	self.items:each(fn)
end
function Set:contains(obj)
	return self:has_some(function(it) return it == obj end)
end

-- Test arrInt, arrFloat, arrGeneric (tables), empty-no-storage shape, and int==float parity.
local vInt = Vec.new(true)
local vFlt = Vec.new(true)
local vTbl = Set.new(true)
local vEmpty = Set.new(false)
local objs = {}
for i = 1, 8 do
	vInt:append(i * 10)
	vFlt:append(i * 1.5)
	objs[i] = { id = i }
	vTbl.items:append(objs[i])
end

local hits = 0
local eachSum = 0
for i = 1, 4500 do
	local targetInt = (i % 10) * 10
	if vInt:has_some(function(x) return x == targetInt end) then
		hits = hits + 1
	end
	local targetFlt = ((i % 10) * 1.5)
	if vFlt:has_some(function(x) return x == targetFlt end) then
		hits = hits + 1
	end
	local targetObj = objs[(i % 10) + 1] or { id = 999 }
	if vTbl:contains(targetObj) then
		hits = hits + 1
	end
	if vEmpty:contains(targetObj) then
		hits = hits + 1000
	end
	vEmpty:each(function(x) eachSum = eachSum + 1 end)
	if i % 500 == 0 then
		vInt:each(function(x) eachSum = eachSum + x end)
	end
end

-- int == float cross-type equality fallback must match PUC Lua 5.5 (10.0 == 10 is true!).
local cross1 = vInt:has_some(function(x) return x == 20.0 end)
local cross2 = vFlt:has_some(function(x) return x == 3 end)

-- Table with __eq metatable must NOT be bypassed by raw identity comparison!
local eqMT = { __eq = function(a, b) return a.id == b.id end }
local vEq = Set.new(true)
vEq.items:append(setmetatable({ id = 42 }, eqMT))
local probe = setmetatable({ id = 42 }, eqMT)
local eqHits = 0
for i = 1, 4500 do
	if vEq:contains(probe) then
		eqHits = eqHits + 1
	end
end

return tostring(hits) .. "|" .. tostring(eachSum) .. "|" .. tostring(cross1) .. "|" .. tostring(cross2) .. "|" .. tostring(eqHits)
`,
		},
		{
			name: "hof_tailcall_tbc_and_open_upval_safety",
			src: `
local Vec = {}
Vec.__index = Vec
function Vec.new()
	return setmetatable({ storage = { 10, 20, 30 }, first_idx = 1, last_idx = 4 }, Vec)
end
function Vec:has_some(fn)
	for i = self.first_idx, self.last_idx - 1 do
		if fn(self.storage[i]) then
			return true
		end
	end
	return false
end

local closed = 0
local tbcMT = { __close = function() closed = closed + 1 end }

-- Function with <close> local + OP_TAILCALL(K=1) into HOF: must still run __close!
local function check_with_tbc(v, target)
	local guard <close> = setmetatable({}, tbcMT)
	return v:has_some(function(it) return it == target end)
end

-- Function with another open upvalue escaped before OP_TAILCALL(K=1): must close it!
local getters = {}
local function check_with_open_uv(v, target, idx)
	local captured = idx * 7
	getters[idx] = function() return captured end
	return v:has_some(function(it) return it == target end)
end

local v = Vec.new()
local hits = 0
for i = 1, 4500 do
	if check_with_tbc(v, (i % 4) * 10) then
		hits = hits + 1
	end
	if i <= 10 then
		if check_with_open_uv(v, 20, i) then
			hits = hits + 1
		end
	end
end
local uvSum = 0
for i = 1, 10 do
	uvSum = uvSum + getters[i]()
end
return tostring(hits) .. "|" .. tostring(closed) .. "|" .. tostring(uvSum)
`,
		},
		{
			name: "hof_method_replacement_invalidation",
			src: `
local Vec = {}
Vec.__index = Vec
function Vec.new()
	return setmetatable({ storage = { 1, 2, 3 }, first_idx = 1, last_idx = 4 }, Vec)
end
function Vec:has_some(fn)
	for i = self.first_idx, self.last_idx - 1 do
		if fn(self.storage[i]) then
			return true
		end
	end
	return false
end
function Vec:each(fn)
	for i = self.first_idx, self.last_idx - 1 do
		fn(self.storage[i])
	end
end

local v = Vec.new()
local vEmpty = setmetatable({ storage = nil, first_idx = 1, last_idx = 1 }, Vec)
local hits = 0
local calls = 0
for i = 1, 5000 do
	if i == 4000 then
		Vec.has_some = function(self, fn) return false end
		Vec.each = function(self, fn) calls = calls + 1 end
	end
	if v:has_some(function(x) return x == 2 end) then
		hits = hits + 1
	end
	vEmpty:each(function(x) calls = calls + 100 end)
end
return tostring(hits) .. "|" .. tostring(calls)
`,
		},
		{
			name: "hof_extra_slice_subclass_override_and_plain_table_error",
			src: `
local Vec = {}
Vec.__index = Vec
function Vec.new()
	return setmetatable({ storage = nil, first_idx = 1, last_idx = 1 }, Vec)
end
function Vec:each(fn)
	for i = self.first_idx, self.last_idx - 1 do
		fn(self.storage[i])
	end
end

local subHits = 0
local SubVec = setmetatable({}, { __index = Vec })
SubVec.__index = SubVec
function SubVec.new()
	return setmetatable({ storage = nil, first_idx = 1, last_idx = 1, extra = 1 }, SubVec)
end
function SubVec:each(fn)
	subHits = subHits + 1
	return Vec.each(self, fn)
end

local plain = { storage = nil, first_idx = 1, last_idx = 1, p = 2 }
local v = Vec.new()
local sv = SubVec.new()

-- Record SubVec and plain shapes in Vec.each's first GETFIELD IC!
for i = 1, 10 do
	sv:each(function(x) end)
	Vec.each(plain, function(x) end)
end
subHits = 0

local function driver(obj)
	obj:each(function(x) end)
end

for i = 1, 4500 do
	driver(v)
end
for i = 1, 10 do
	driver(sv)
end
local okPlain = pcall(driver, plain)
return tostring(subHits) .. "|" .. tostring(okPlain)
`,
		},
		{
			name: "hof_delegator_return_arity_parity",
			src: `
local Vec = {}
Vec.__index = Vec
function Vec.new(vals)
	return setmetatable({ storage = vals, first_idx = 1, last_idx = (vals and #vals + 1 or 1) }, Vec)
end
function Vec:has_some(fn)
	for i = self.first_idx, self.last_idx - 1 do
		if fn(self.storage[i]) then
			return true
		end
	end
	return false
end
function Vec:each(fn)
	for i = self.first_idx, self.last_idx - 1 do
		fn(self.storage[i])
	end
end

local Set = {}
Set.__index = Set
function Set.new(vals)
	return setmetatable({ vec = Vec.new(vals) }, Set)
end
function Set:check_void(fn)
	self.vec:has_some(fn)
end
function Set:run_ret1(fn)
	local r = self.vec:each(fn)
	return r
end

local function call_void(s, target)
	return s:check_void(function(x) return x == target end)
end
local function call_ret1(s)
	return s:run_ret1(function(x) end)
end

local s1 = Set.new({ 1, 2, 3 })
local sEmpty = Set.new(nil)
local nVoid, vVoid, nRet1 = 0, nil, 0
for i = 1, 4500 do
	nVoid = select("#", call_void(s1, 2))
	vVoid = call_void(s1, 2)
	nRet1 = select("#", call_ret1(sEmpty))
end
return tostring(nVoid) .. "|" .. tostring(vVoid) .. "|" .. tostring(nRet1)
`,
		},
		{
			name: "cross_track_virtual_proxy_and_inline_arr",
			src: `
local Node = {}
function Node.new(id)
	return setmetatable({ id = id }, { __index = Node })
end
function Node:same_or_gt(other)
	if self == other then
		return 1
	elseif self.id > other.id then
		return 2
	else
		return 0
	end
end

local Vec = {}
function Vec.new(arr)
	if arr then
		return setmetatable({ first_idx = 1, last_idx = #arr + 1, storage = arr }, { __index = Vec })
	end
	return setmetatable({ first_idx = 1, last_idx = 1 }, { __index = Vec })
end
function Vec:has_some(fn)
	for i = self.first_idx, self.last_idx - 1 do
		if fn(self.storage[i]) then
			return true
		end
	end
	return false
end
function Vec:set_and_get(idx, v)
	local old = self.storage[idx]
	self.storage[idx] = v
	return old
end

local SubVec = setmetatable({}, { __index = Vec })
function SubVec.new(arr)
	return setmetatable({ first_idx = 1, last_idx = #arr + 1, storage = arr }, { __index = SubVec })
end

local function contains(v, target)
	return v:has_some(function(x) return x == target end)
end

local n1, n2, n3 = Node.new(1), Node.new(2), Node.new(3)
local vNodes = Vec.new({ n1, n2 })
local vInlineInt = SubVec.new({ 10, 20, 30 })
local vInlineFlt = Vec.new({ 1.5, 2.5 })

local sum, hits = 0, 0
for i = 1, 5000 do
	sum = sum + n1:same_or_gt(n1) + n2:same_or_gt(n1) + n1:same_or_gt(n3)
	if contains(vNodes, n2) then hits = hits + 1 end
	if contains(vNodes, n3) then hits = hits + 100 end
	if contains(vInlineInt, 20) then hits = hits + 1 end
	if contains(vInlineInt, 99) then hits = hits + 100 end
	if contains(vInlineFlt, 2.5) then hits = hits + 1 end
	local prev = vInlineInt:set_and_get(2, 20)
	sum = sum + prev
end
return tostring(sum) .. "|" .. tostring(hits)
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
