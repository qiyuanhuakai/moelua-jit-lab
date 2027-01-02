//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"fmt"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func runTrack4Lua(t *testing.T, jitOn bool, src string) (string, error) {
	t.Helper()
	s := NewTestState()
	s.SetJITEnabled(jitOn)
	defer s.Close()
	p, err := compiler.Compile("@track4", src)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	res, err := s.Call(ClosureValue(cl))
	if err != nil {
		return "", err
	}
	if len(res) == 0 {
		return "", nil
	}
	if res[0].IsString() {
		return s.StringData(s.asString(res[0])), nil
	}
	if res[0].IsInt() {
		return fmt.Sprintf("%d", res[0].Int()), nil
	}
	return fmt.Sprintf("%v", res[0]), nil
}

func assertJITMatchesInterp(t *testing.T, name, src string) {
	t.Helper()
	want, wantErr := runTrack4Lua(t, false, src)
	got, gotErr := runTrack4Lua(t, true, src)
	if (wantErr == nil) != (gotErr == nil) {
		t.Fatalf("%s: err mismatch: interp=%v jit=%v", name, wantErr, gotErr)
	}
	if wantErr == nil && got != want {
		t.Fatalf("%s: result mismatch: interp=%q jit=%q", name, want, got)
	}
}

func TestJITFusedSelfLeafSemantics(t *testing.T) {
	// Tests fused OP_SELF + pure-args + leaf CALL (own-slot & proto-val methods),
	// shape mutation bailout, method reassignment bailout, polymorphic receiver bailout,
	// out-of-bounds array bailout, and constant bool/int arg forwarding.
	cases := map[string]string{
		"own_slot_bool_and_mut_swap": `
local obj = {
	a = {true, true, true, true},
	b = {true, true, true, true},
	v = {10, 20, 30, 40},
}
function obj:check(i, j)
	return self.a[i] and self.b[j]
end
function obj:mark(i, j, val)
	self.a[i] = val
	self.b[j] = val
end
function obj:swap(i, j)
	local tmp = self.v[i]
	self.v[i] = self.v[j]
	self.v[j] = tmp
end
function obj:run(n)
	local hits = 0
	for k = 1, n do
		local i = (k % 4) + 1
		local j = ((k + 1) % 4) + 1
		if self:check(i, j) then
			hits = hits + 1
			self:mark(i, j, false)
			self:swap(i, j)
			self:mark(i, j, true)
		end
	end
	-- Mutate method mid-run to verify own-slot closure protoIdx guard bails out cleanly.
	local old_check = self.check
	self.check = function() return false end
	if self:check(1, 2) then hits = hits + 1000 end
	self.check = old_check
	-- Trigger OOB array bailout on swap.
	self:swap(1, 5)
	return hits * 10000 + (self.v[1] or 0) + (self.v[2] or 0) + (self.v[5] or 0)
end
return obj:run(300)
`,
		"proto_val_polymorphic_and_epoch": `
local Base = {}
function Base:get_flag() return self.flag and not self.hold end
function Base:set_flag(v) self.flag = v end
local A = setmetatable({flag = true, hold = false}, {__index = Base})
local B = setmetatable({extra = 1, flag = false, hold = false}, {__index = Base})
local function driver(objs, n)
	local s = 0
	for i = 1, n do
		local o = objs[(i % 2) + 1]
		if o:get_flag() then s = s + 1 end
		o:set_flag(i % 3 == 0)
	end
	return s
end
local r1 = driver({A, B}, 200)
Base.get_flag = function() return true end
local r2 = driver({A, B}, 50)
return r1 * 1000 + r2
`,
	}
	for name, src := range cases {
		assertJITMatchesInterp(t, name, src)
	}
}

func TestJITFastSelfRecSemantics(t *testing.T) {
	// Tests hardware CALL/RET shadow-stack self-recursion:
	// 1. Deep recursion > jitFastRecMax (24) exercising lSelfFlush + unlimited depth.
	// 2. Stack overflow raises exact Lua error (respecting framesCap).
	// 3. Error + debug.traceback inside deep fastRec produces exact frame trace.
	// 4. Mid-recursion GC + SetMemoryLimit + non-self callee materialization.
	cases := map[string]string{
		"deep_rec_over_max_and_multi_site": `
local function f(n)
	if n <= 0 then return 1 end
	if n == 1 then return 2 end
	if n > 40 then
		return 1 + f(n - 1)
	end
	return f(n - 20) + f(n - 21)
end
local s = 0
for i = 1, 5 do
	s = s + f(80)
end
return s
`,
		"void_multi_site_rec": `
local obj = {count = 0}
function obj:walk(n)
	self.count = self.count + 1
	if n > 0 then
		self:walk(n - 1)
		if n <= 6 then
			self:walk(n - 1)
		end
	end
end
for _ = 1, 10 do
	obj:walk(35)
end
return obj.count
`,
		"error_traceback_depth_in_fastrec": `
local function boom(n)
	if n == 0 then
		error("kaboom")
	end
	return 1 + boom(n - 1)
end
-- Warm up first so boom is JIT-compiled.
local function ok(n)
	if n <= 0 then return 0 end
	return 1 + ok(n - 1)
end
for _ = 1, 6 do ok(10) end
local depth = 0
local function rec(n, fail)
	if n == 0 then
		if fail then error("hit_zero") end
		return 0
	end
	return 1 + rec(n - 1, fail)
end
for _ = 1, 6 do rec(15, false) end
local status, msg = xpcall(function() return rec(30, true) end, function(e)
	local tb = debug.traceback(e, 1)
	local lines = 0
	for _ in string.gmatch(tb, "rec") do lines = lines + 1 end
	depth = lines
	return e
end)
return tostring(status) .. ":" .. tostring(depth) .. ":" .. tostring(string.find(msg, "hit_zero") ~= nil)
`,
		"stack_overflow_exact": `
local function inf(n)
	return 1 + inf(n + 1)
end
local ok, err = pcall(inf, 0)
return tostring(ok) .. ":" .. tostring(string.find(tostring(err), "stack overflow") ~= nil)
`,
		"alloc_and_gc_inside_fastrec": `
local function build(d)
	if d <= 0 then return {} end
	local l, r = build(d - 1), build(d - 1)
	return {l, r}
end
local function count(t)
	if t[1] then return 1 + count(t[1]) + count(t[2]) end
	return 1
end
local sum = 0
for _ = 1, 12 do
	local tr = build(10)
	sum = sum + count(tr)
	collectgarbage("step", 4)
end
return sum
`,
		"meta_index_and_newindex_inside_fastrec": `
local log = 0
local mt = {
	__index = function(t, k)
		if k == "x" then return t._v + 10 end
		return nil
	end,
	__newindex = function(t, k, v)
		log = log + v
	end,
}
local obj = setmetatable({_v = 5}, mt)
local function rec_idx(n, o)
	if n <= 0 then return o.x end
	return n + rec_idx(n - 1, o)
end
local function rec_newidx(n, o)
	if n <= 0 then
		o.y = 7
		return 1
	end
	return n + rec_newidx(n - 1, o)
end
local s1, s2 = 0, 0
for _ = 1, 50 do
	s1 = s1 + rec_idx(5, obj)
	s2 = s2 + rec_newidx(5, obj)
end
return tostring(s1) .. ":" .. tostring(s2) .. ":" .. tostring(log)
`,
		"virtual_proxy_setmetatable_inside_fastrec": `
local P = {val = 10}
local function make(n, proto)
	if n <= 0 then
		return setmetatable({}, {__index = proto})
	end
	local c = make(n - 1, proto)
	return {val = c.val + n}
end
local sum = 0
for _ = 1, 100 do
	sum = sum + make(5, P).val
end
return sum
`,
		"newtable_top_and_gc_liveness_inside_fastrec": `
local function alloc_rec(n)
	local keep1 = {n, n + 1}
	local keep2 = {a = n, b = n + 2, c = n + 3, d = n + 4}
	if n <= 0 then
		return keep1[1] + keep2.d
	end
	local sub = alloc_rec(n - 1)
	if n == 8 then collectgarbage("collect") end
	return sub + keep1[2] + keep2.a + keep2.b + keep2.c + keep2.d
end
local s = 0
for _ = 1, 20 do
	s = s + alloc_rec(10)
end
return s
`,
		"fastrec_with_dag_call_and_tailcall": `
local Helper = {}
Helper.__index = Helper
function Helper:step(x)
	if x > 3 then
		return self.base + x * 2
	else
		return self.base + x
	end
end
function Helper:finish(x)
	if x <= 0 then
		return self.base
	end
	return self.base + x + 1
end
local h = setmetatable({ base = 10 }, Helper)
local function rec_tail(n, obj)
	if n <= 0 then
		return obj:finish(n)
	end
	local a = obj:step(n)
	local b = rec_tail(n - 1, obj)
	return a + b
end
local tot = 0
for i = 1, 80 do
	tot = tot + rec_tail(6, h)
end
return tot
`,
	}
	for name, src := range cases {
		assertJITMatchesInterp(t, name, src)
	}
}

func TestJITTreeBinRecSemantics(t *testing.T) {
	// Verify analyzeTreeBinRec recognizes general patterns AND bails cleanly on every adversarial edge case.
	cases := map[string]string{
		"arbitrary_indices_and_consts": `
local function mk(d)
	if d <= 0 then return {} end
	local t = {false, false, mk(d - 1), false, false, false, mk(d - 1)}
	return t
end
local function score(node)
	if node[3] then
		return 5 + score(node[3]) + score(node[7])
	else
		return 2
	end
end
local tr = mk(8)
local s = 0
for _ = 1, 6 do s = s + score(tr) end
return s
`,
		"base_on_nil_and_negative_const": `
local function mk(d)
	if d <= 0 then return nil end
	return {mk(d - 1), mk(d - 1)}
end
local function check(t)
	if t == nil then return 3 end
	return check(t[1]) + check(t[2]) - 1
end
local tr = mk(8)
local s = 0
for _ = 1, 6 do s = s + check(tr) end
return s
`,
		"metatable_index_bailout": `
local function check(t)
	if t[1] then return 1 + check(t[1]) + check(t[2]) else return 1 end
end
local normal = {{}, {}}
for _ = 1, 6 do check(normal) end
local leaf_mt = setmetatable({}, {__index = function(_, k)
	if k == 1 or k == 2 then return {} end
end})
return check(leaf_mt)
`,
		"cyclic_tree_stack_overflow": `
local function check(t)
	if t[1] then return 1 + check(t[1]) + check(t[2]) else return 1 end
end
local normal = {{}, {}}
for _ = 1, 6 do check(normal) end
local cyc = {}
cyc[1] = cyc
cyc[2] = cyc
local ok, err = pcall(check, cyc)
return tostring(ok) .. ":" .. tostring(string.find(tostring(err), "stack overflow") ~= nil)
`,
		"deep_skewed_tree_over_64_bailout": `
local function check(t)
	if t[1] then return 1 + check(t[1]) + check(t[2]) else return 1 end
end
local tr = {}
for _ = 1, 75 do tr = {tr, {}} end
local s = 0
for _ = 1, 6 do s = s + check(tr) end
return s
`,
		"upval_reassignment_and_non_table_bailout": `
local function check(t)
	if t[1] then return 1 + check(t[1]) + check(t[2]) else return 1 end
end
local tr = {{}, {}}
for _ = 1, 6 do check(tr) end
local ok1 = pcall(check, 42)
local orig = check
check = function() return 77 end
local r2 = orig(tr)
return tostring(ok1) .. ":" .. tostring(r2)
`,
		"hash_stored_int_keys_non_nil_and_nil_base": `
local function check1(t)
	if t[100] then return 1 + check1(t[100]) + check1(t[200]) else return 1 end
end
local function check2(t)
	if t == nil then return 3 end
	return 2 + check2(t[1]) + check2(t[100])
end
local function check3(t)
	if not t then return 3 end
	return 2 + check3(t[100]) + check3(t[200])
end
-- Warm up on normal array trees first.
local arr1 = {}
arr1[100] = {}
arr1[200] = {}
local arr2 = {{}, {}}
for _ = 1, 6 do
	check1(arr1)
	check2(arr2)
	check3(arr1)
end
local leaf = {}
local h1 = {[100] = {[100] = leaf, [200] = leaf}, [200] = leaf}
local h2 = {false, [100] = {[100] = leaf, [200] = leaf}, [200] = leaf}
local h3 = {[1] = {[1] = leaf, [100] = leaf}, [100] = {[1] = leaf, [100] = leaf}}
local h4 = {[100] = leaf, [200] = leaf}
return tostring(check1(h1)) .. ":" .. tostring(check1(h2)) .. ":" .. tostring(check2(h3)) .. ":" .. tostring(check3(h4))
`,
	}
	for name, src := range cases {
		assertJITMatchesInterp(t, name, src)
	}
}
